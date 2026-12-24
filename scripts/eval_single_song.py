"""Align one song and compare line starts with its LRC timestamps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from letter_aligner.model import load_checkpoint
from letter_aligner.song import align_song
from letter_aligner.songs import parse_lrc
from letter_aligner.text import normalize


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one song against LRC")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--lrclib", required=True, help="path to LRCLIB JSON record")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None, help="optional JSON output path")
    args = parser.parse_args()

    record = json.loads(Path(args.lrclib).read_text(encoding="utf-8"))
    synced = record.get("syncedLyrics") or ""
    stamped = [(t, text.strip()) for t, text in parse_lrc(synced)]
    stamped = [(t, text) for t, text in stamped if normalize(text)[0].strip()]
    text = "\n".join(text for _, text in stamped)

    device = torch.device("cpu")
    model, _ = load_checkpoint(Path(args.model), device)
    result = align_song(Path(args.audio), text, model, device)

    errors = []
    for (start, _), line in zip(stamped, result["lines"]):
        if line["t0"] is None:
            continue
        errors.append(line["t0"] - start)
    errors_np = np.abs(np.asarray(errors))
    print(f"lines={len(errors)} duration={result['duration']:.1f}s confidence={result['confidence']:.3f}")
    print(
        f"median={np.median(errors_np):.2f}s p90={np.percentile(errors_np, 90):.2f}s "
        f"within0.5s={(errors_np <= 0.5).mean() * 100:.0f}% within1s={(errors_np <= 1.0).mean() * 100:.0f}%"
    )
    worst = np.argsort(-errors_np)[:8]
    print("worst lines (index, start, predicted, delta):")
    for i in worst:
        line = result["lines"][i]
        start = stamped[i][0]
        print(f"  {i:3d} {start:7.2f} {line['t0']:7.2f} {errors[i]:+7.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
