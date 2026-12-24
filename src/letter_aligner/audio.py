"""Audio decoding and log-mel feature extraction (numpy only)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
N_MELS = 80
FRAME = 400  # 25 ms
HOP = 160  # 10 ms
N_FFT = 512
FMIN = 20.0
FMAX = 7800.0
MODEL_HOP = HOP * 2  # conv stride 2 -> 20 ms per model frame


def ffmpeg_binary() -> str:
    """Find ffmpeg: env override, PATH, then the copy bundled with the app."""
    env = os.environ.get("LETTER_FFMPEG", "").strip()
    if env:
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found

    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates: list[Path] = []
    roots = [Path.cwd()]
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        roots.insert(0, Path(sys._MEIPASS))
        roots.insert(0, Path(sys.executable).resolve().parent)
    resource = os.environ.get("LETTER_RESOURCE_DIR")
    if resource:
        roots.insert(0, Path(resource))
    for root in roots:
        candidates += [root / "bin" / exe, root / exe]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return "ffmpeg"


def decode_audio(src: Path, dst: Path, sr: int = SAMPLE_RATE) -> None:
    """Decode any format ffmpeg understands into 16-bit mono wav."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_binary(), "-y", "-loglevel", "error",
            "-i", str(src),
            "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16",
            str(dst),
        ],
        check=True,
    )


def load_wav(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        raise ValueError(f"expected {sr} Hz, got {file_sr} in {path}")
    return np.ascontiguousarray(wav)


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        rising = (freqs - left) / max(center - left, 1e-9)
        falling = (right - freqs) / max(right - center, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


_FB: np.ndarray | None = None
_WINDOW: np.ndarray | None = None


def _get_fb() -> np.ndarray:
    global _FB
    if _FB is None:
        _FB = mel_filterbank()
    return _FB


def _get_window() -> np.ndarray:
    global _WINDOW
    if _WINDOW is None:
        _WINDOW = np.hanning(FRAME).astype(np.float32)
    return _WINDOW


def logmel(wav: np.ndarray, cmvn: bool = True) -> np.ndarray:
    """(T, 80) float32 log-mel with optional per-utterance mean/var norm."""
    if wav.size < FRAME:
        wav = np.pad(wav, (0, FRAME - wav.size))
    n_frames = 1 + (wav.size - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = wav[idx] * _get_window()[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ _get_fb().T
    feats = np.log(mel + 1e-6)
    if cmvn:
        mean = feats.mean(axis=0, keepdims=True)
        std = feats.std(axis=0, keepdims=True)
        feats = (feats - mean) / (std + 1e-5)
    return feats.astype(np.float32)


def duration_of(path: Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate
