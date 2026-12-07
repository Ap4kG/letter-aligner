"""Compare a local track with a short preview: best envelope correlation and lag."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from letter_aligner import audio


def envelope(path: Path, tmp: Path) -> np.ndarray:
    if path.suffix.lower() != ".wav":
        dst = tmp / (path.stem + ".16k.wav")
        audio.decode_audio(path, dst)
        path = dst
    wav = audio.load_wav(path)
    feats = audio.logmel(wav, cmvn=False)
    env = feats.mean(axis=1).astype(np.float64)
    return (env - env.mean()) / (env.std() + 1e-9)


def best_match(long_env: np.ndarray, short_env: np.ndarray) -> tuple[float, float]:
    n = len(long_env) + len(short_env) - 1
    size = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(long_env, size) * np.conj(np.fft.rfft(short_env, size)), size)
    corr = corr[:n]
    lag = int(np.argmax(corr)) - (len(short_env) - 1)
    lo = max(0, lag)
    hi = min(len(long_env), lag + len(short_env))
    if hi <= lo:
        return 0.0, lag * 0.01
    a = long_env[lo:hi]
    b = short_env[lo - lag : hi - lag]
    r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else 0.0
    return r, lag * 0.01


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare local track with preview")
    parser.add_argument("--local", required=True)
    parser.add_argument("--preview", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cmp_preview_") as tmp:
        long_env = envelope(Path(args.local), Path(tmp))
        short_env = envelope(Path(args.preview), Path(tmp))
    r, lag = best_match(long_env, short_env)
    print(f"best r={r:.3f} at lag={lag:+.2f}s (preview length {len(short_env) * 0.01:.1f}s)")


if __name__ == "__main__":
    main()
