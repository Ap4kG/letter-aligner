"""Evaluate full-song alignment against LRCLIB line timestamps."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .model import load_checkpoint
from .song import align_song


def load_rows(path: Path) -> dict[str, list[dict]]:
    songs: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("song_audio") and row.get("line_start") is not None:
                songs[row["song_audio"]].append(row)
    for rows in songs.values():
        rows.sort(key=lambda r: r["line_start"])
    return songs


def resolve_audio_path(raw: str, audio_dir: Path | None) -> Path | None:
    """Find the real audio file for a manifest path, tolerating moved files.

    Manifests made on another machine keep absolute paths like
    ``C:\\Users\\...\\song.flac``; on Linux the file can still be found by its
    basename inside ``--audio-dir``.
    """
    posix = raw.replace("\\", "/")
    candidates = [Path(posix)]
    if audio_dir is not None:
        candidates.append(Path(audio_dir) / Path(posix).name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def evaluate(
    manifest: Path,
    model_path: Path,
    limit: int | None,
    audio_dir: Path | None = None,
) -> None:
    songs = load_rows(manifest)
    items = list(songs.items())
    if limit:
        items = items[:limit]
    device = torch.device("cpu")
    model, _ = load_checkpoint(model_path, device)

    all_errors: list[float] = []
    for audio_path, rows in items:
        audio_file = resolve_audio_path(audio_path, audio_dir)
        if audio_file is None:
            print(f"skip {audio_path}: audio file not found (use --audio-dir)")
            continue
        text = "\n".join(row["text"] for row in rows)
        try:
            result = align_song(audio_file, text, model, device)
        except Exception as exc:  # noqa: BLE001 - keep evaluating other songs
            print(f"skip {audio_path}: {exc}")
            continue
        errors = []
        for row, line in zip(rows, result["lines"]):
            if line["t0"] is None:
                continue
            errors.append(line["t0"] - row["line_start"])
        if not errors:
            continue
        errors_np = np.asarray(errors)
        abs_np = np.abs(errors_np)
        all_errors.extend(abs_np.tolist())
        name = audio_file.name
        print(
            f"{name[:50]:50s} lines={len(errors):3d} "
            f"median={np.median(abs_np):.2f}s "
            f"p90={np.percentile(abs_np, 90):.2f}s "
            f"within1s={(abs_np <= 1).mean() * 100:.0f}%"
        )

    if all_errors:
        arr = np.asarray(all_errors)
        print(
            f"\nall lines: {len(arr)}, median={np.median(arr):.2f}s, "
            f"p90={np.percentile(arr, 90):.2f}s, "
            f"within0.5s={(arr <= 0.5).mean() * 100:.1f}%, "
            f"within1s={(arr <= 1).mean() * 100:.1f}%"
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate song line alignment")
    parser.add_argument("--manifest", default="data/songs/manifest.jsonl")
    parser.add_argument("--model", default="checkpoints/base.pt")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--audio-dir",
        default=None,
        help="folder to look up audio files by basename when manifest paths are not local",
    )
    args = parser.parse_args(argv)
    evaluate(
        Path(args.manifest),
        Path(args.model),
        args.limit,
        Path(args.audio_dir) if args.audio_dir else None,
    )


if __name__ == "__main__":
    main()
