"""Ultron's voice: local Kokoro TTS (CPU) + Applio RVC conversion, with metallic
DSP fallback and offline espeak-ng backup (cloud Edge TTS disabled by default).

Used by the desktop app, the HUD (/v1/ultron/speak) and Telegram voice notes.
ponytail: plain numpy/scipy filters (comb + doubling + ring mod), no DSP library.
Tune with ULTRON_RVC_URL / ULTRON_FX (0 = clean, 1 = default, 2 = heavy).
Set ULTRON_ALLOW_EDGE_TTS=1 only if you explicitly want cloud Edge TTS fallback.
"""

from __future__ import annotations

import asyncio
import functools
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from ultron import languages

log = logging.getLogger("ultron.voice")

VOICE = os.environ.get("ULTRON_VOICE", "en-US-ChristopherNeural")
PITCH = os.environ.get("ULTRON_PITCH", "-12Hz")
RATE = os.environ.get("ULTRON_RATE", "-6%")
# Hindi (Devanagari) read by an English voice comes out mangled: it gets a Hindi voice.
HINDI_VOICE = os.environ.get("ULTRON_HINDI_VOICE", languages.get("hi")["tts_voice"])
# Hindi in Latin letters ("haan sir, koi aur baat") too: the model often writes it that
# way, and the Hindi voice reads it far better (Whisper check: 0.97 vs 0.78 match).
# ponytail: a word list, not a language model; grow it from what Ultron actually says.
_HINGLISH = set(languages.get("hi")["latin_words"])

KOKORO_VOICE = "am_adam"
KOKORO_SPEED = 1.0
KOKORO_SR = 24000
DEFAULT_RVC_URL = "http://127.0.0.1:5005/convert"

_KOKORO_PIPELINE: Any = None
_KOKORO_LOCK = threading.Lock()
_RVC_LOCK = threading.Lock()


def is_hindi(text: str) -> bool:
    """Devanagari, or mostly Hindi words written in Latin letters."""
    if re.search(languages.get("hi")["script"], text):
        return True
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(w in _HINGLISH for w in words)
    return hits >= 2 and hits >= 0.25 * len(words)


def fx(audio: np.ndarray, sr: int, amount: float | None = None) -> np.ndarray:
    """Metallic resonance + a second, slightly late voice + a faint digital buzz."""
    from scipy.signal import butter, lfilter

    k = float(os.environ.get("ULTRON_FX", "1")) if amount is None else amount
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if k <= 0:
        return x
    d = int(sr * 0.0085)  # ~118 Hz comb = hollow metal-mask ring
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.5
    comb = lfilter([1.0], a, x)
    late = np.concatenate([np.zeros(int(sr * 0.021), np.float32), x])[
        : len(x)
    ]  # layered "many voices"
    b, a2 = butter(2, 260 / (sr / 2))
    low = lfilter(b, a2, x)
    t = np.arange(len(x)) / sr
    ring = x * np.sin(2 * np.pi * 46 * t)
    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


def trim(audio: np.ndarray, sr: int) -> np.ndarray:
    """Cut the silence around a sentence down to a breath: Edge adds about a second,
    which was heard as Ultron being slow, before and between its sentences."""
    loud = np.flatnonzero(
        np.abs(audio if audio.ndim == 1 else audio.mean(axis=1)) > 0.01
    )
    if not len(loud):
        return audio
    return audio[max(0, loud[0] - int(sr * 0.03)) : loud[-1] + int(sr * 0.2)]


def _edge_allowed() -> bool:
    return os.environ.get("ULTRON_ALLOW_EDGE_TTS", "").strip() == "1"


def warm() -> None:
    """Import the voice libraries in the background so the first reply isn't late.

    scipy.signal alone took ~40 s to import on a busy PC, and the HUD waited on
    it before speaking the first sentence after every server start.
    """

    def load() -> None:
        try:
            import scipy.signal  # noqa: F401
        except ImportError:
            pass
        try:
            import soundfile  # noqa: F401
        except ImportError:
            pass
        if _edge_allowed():
            try:
                import edge_tts  # noqa: F401
            except ImportError:
                pass

    threading.Thread(target=load, name="ultron-voice-warm", daemon=True).start()


def _read_wav(source: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Read a WAV file or bytes into a 1-D mono float32 array and sample rate."""
    try:
        import soundfile as sf

        target = io.BytesIO(source) if isinstance(source, bytes) else str(source)
        data, sr = sf.read(target, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32, copy=False), int(sr)
    except ImportError:
        pass

    target_in = io.BytesIO(source) if isinstance(source, bytes) else str(source)
    with wave.open(target_in, "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm.astype(np.float32, copy=False), int(sr)


def _write_wav_file(path: str, audio: np.ndarray, sr: int) -> None:
    """Write mono float32 audio to *path* as a WAV file."""
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    mono = mono.astype(np.float32, copy=False)
    try:
        import soundfile as sf

        sf.write(path, mono, sr, format="WAV")
        return
    except ImportError:
        pass

    pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _get_kokoro_pipeline() -> Any:
    """Lazily initialize Kokoro KPipeline once on CPU (preserves GPU VRAM)."""
    global _KOKORO_PIPELINE
    if _KOKORO_PIPELINE is not None:
        return _KOKORO_PIPELINE
    with _KOKORO_LOCK:
        if _KOKORO_PIPELINE is None:
            from kokoro import KPipeline

            _KOKORO_PIPELINE = KPipeline(lang_code="a", device="cpu")
        return _KOKORO_PIPELINE


def _synth_kokoro_rvc(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    """Synthesize dry audio with Kokoro on CPU, convert via local Applio RVC if up,
    otherwise apply the local metallic effect to the dry Kokoro audio."""
    pipeline = _get_kokoro_pipeline()
    kokoro_voice = (
        voice if (voice and re.match(r"^[abzjfiphe][mf]_", voice)) else KOKORO_VOICE
    )
    chunks: list[np.ndarray] = []
    with _KOKORO_LOCK:
        for _, _, audio in pipeline(text, voice=kokoro_voice, speed=KOKORO_SPEED):
            if audio is None:
                continue
            arr = (
                audio.detach().cpu().numpy()
                if hasattr(audio, "detach")
                else np.asarray(audio)
            )
            flat = arr.reshape(-1).astype(np.float32, copy=False)
            if len(flat):
                chunks.append(flat)

    if not chunks:
        return np.zeros(0, dtype=np.float32), KOKORO_SR

    dry = np.concatenate(chunks).astype(np.float32, copy=False)
    rvc_url = (
        os.environ.get("ULTRON_RVC_URL", DEFAULT_RVC_URL).strip() or DEFAULT_RVC_URL
    )

    with _RVC_LOCK:
        dry_fd, dry_tmp = tempfile.mkstemp(prefix="ultron_dry_", suffix=".wav")
        os.close(dry_fd)
        out_fd, out_tmp = tempfile.mkstemp(prefix="ultron_rvc_", suffix=".wav")
        os.close(out_fd)
        abs_dry_wav = os.path.abspath(dry_tmp)
        abs_out_wav = os.path.abspath(out_tmp)
        try:
            Path(abs_out_wav).unlink(missing_ok=True)
            _write_wav_file(abs_dry_wav, dry, KOKORO_SR)
            resp = httpx.post(
                rvc_url,
                json={"input_path": abs_dry_wav, "output_path": abs_out_wav},
                timeout=30.0,
            )
            if (
                resp.status_code == 200
                and os.path.isfile(abs_out_wav)
                and os.path.getsize(abs_out_wav) > 44
            ):
                rvc_audio, rvc_sr = _read_wav(abs_out_wav)
                return rvc_audio, rvc_sr
            log.debug("Applio RVC returned status %s without output WAV", resp.status_code)
        except Exception as exc:
            log.debug(
                "Applio RVC unavailable (%s); using Kokoro + metallic fx",
                type(exc).__name__,
            )
        finally:
            for tmp_path in (abs_dry_wav, abs_out_wav):
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass

    return fx(trim(dry, KOKORO_SR), KOKORO_SR), KOKORO_SR


def _find_espeak() -> str | None:
    """Locate espeak-ng / espeak on PATH or its default Windows install folder."""
    found = shutil.which("espeak-ng") or shutil.which("espeak")
    if found:
        return found
    win_default = Path(r"C:\Program Files\eSpeak NG\espeak-ng.exe")
    return str(win_default) if win_default.is_file() else None


def _synth_espeak(text: str) -> tuple[np.ndarray, int]:
    """Offline fallback using espeak-ng when kokoro is not installed."""
    espeak = _find_espeak()
    if not espeak:
        raise RuntimeError("espeak-ng is not installed")
    fd, tmp_wav = tempfile.mkstemp(prefix="ultron_espeak_", suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            [espeak, "--stdin", "-w", tmp_wav],
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data, sr = _read_wav(tmp_wav)
    finally:
        try:
            Path(tmp_wav).unlink(missing_ok=True)
        except OSError:
            pass
    return fx(trim(data, sr), sr), sr


def _synth_edge(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    """Opt-in cloud Edge TTS fallback (only when ULTRON_ALLOW_EDGE_TTS=1)."""
    import edge_tts

    async def grab() -> bytes:
        buf = b""
        async for chunk in edge_tts.Communicate(
            text,
            HINDI_VOICE if is_hindi(text) else voice or VOICE,
            rate=RATE,
            pitch=PITCH,
        ).stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]
        return buf

    import soundfile as sf

    data, sr = sf.read(io.BytesIO(asyncio.run(grab())), dtype="float32")
    return fx(trim(data, sr), sr), sr


def synth(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    """Text -> (mono float32 audio, sample rate) via local Kokoro + Applio RVC."""
    if len(text) <= 60:
        return _short(text, voice)
    return _synth(text, voice)


@functools.lru_cache(maxsize=64)
def _short(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    audio, sr = _synth(text, voice)
    audio.flags.writeable = False  # shared by every later caller
    return audio, sr


def _synth(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    try:
        return _synth_kokoro_rvc(text, voice)
    except ImportError:
        log.warning("kokoro package not installed; falling back to offline espeak-ng")
    try:
        return _synth_espeak(text)
    except Exception as espeak_exc:
        if _edge_allowed():
            log.warning(
                "Local espeak-ng failed (%s); using opt-in Edge TTS",
                type(espeak_exc).__name__,
            )
            return _synth_edge(text, voice)
        raise


def wav_bytes(
    audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None
) -> bytes:
    try:
        import soundfile as sf

        out = io.BytesIO()
        sf.write(out, audio, sr, format=fmt, subtype=subtype)
        return out.getvalue()
    except ImportError:
        if fmt.upper() != "WAV":
            raise
        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        pcm16 = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return out.getvalue()


if __name__ == "__main__":
    import sys

    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.5
    y = fx(tone, sr)
    assert (
        y.shape == tone.shape and np.max(np.abs(y)) <= 0.91 and not np.allclose(y, tone)
    )
    assert np.allclose(fx(tone, sr, 0), tone)
    assert is_hindi("Haan, sir, Vishal sir ne kiya hai. Koi aur baat?")
    assert is_hindi(
        "Aaj Hyderabad mein clear sky hai, temperature 23.7°C aur feels like 24.9°C."
    )
    assert is_hindi("नमस्ते सर")
    assert not is_hindi("It's 12:26 AM. Your latest email is from GitHub.")
    assert not is_hindi("Open my email and read the latest message to me.")
    print("ultron fx ok")
    if len(sys.argv) > 1:  # python -m ultron.ultron_voice out.wav "text"
        a, r = synth(
            sys.argv[2] if len(sys.argv) > 2 else "I am Ultron. How can I help, sir?"
        )
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])
