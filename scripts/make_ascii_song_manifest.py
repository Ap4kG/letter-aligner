"""Rewrite the song dataset with ASCII-only ids and feature filenames.

The song slug contains Cyrillic, which does not survive tar transfer to
Windows reliably. Training only needs ids, so map them to song_XX_YYY.
"""

from __future__ import annotations

import json
import shutil
from collections import OrderedDict
from pathlib import Path

SRC_MANIFEST = Path("data/songs/manifest.jsonl")
SRC_FEATS = Path("data/feats_songs")
OUT_FEATS = Path("data/feats_songs_ascii")
TRAIN_OUT = Path("data/songs/train_ascii.jsonl")
HOLDOUT_OUT = Path("data/songs/holdout_ascii.jsonl")


def main() -> None:
    rows = [json.loads(line) for line in open(SRC_MANIFEST, encoding="utf-8") if line.strip()]
    by_song: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        by_song.setdefault(row["song_audio"], []).append(row)
    songs = sorted(by_song)
    holdout_songs = {songs[4], songs[8]}

    OUT_FEATS.mkdir(parents=True, exist_ok=True)
    train: list[dict] = []
    holdout: list[dict] = []
    copied = 0
    for song_index, song in enumerate(songs):
        for line_index, row in enumerate(by_song[song]):
            new_id = f"song_{song_index:02d}_{line_index:03d}"
            src = SRC_FEATS / (row["id"] + ".npy")
            if not src.exists():
                raise SystemExit(f"missing feature: {src}")
            shutil.copyfile(src, OUT_FEATS / (new_id + ".npy"))
            copied += 1
            new_row = dict(row)
            new_row["id"] = new_id
            (holdout if song in holdout_songs else train).append(new_row)

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(HOLDOUT_OUT, "w", encoding="utf-8") as f:
        for row in holdout:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"songs={len(songs)} features={copied} train={len(train)} holdout={len(holdout)}")
    print("holdout:", [Path(s).name.encode("unicode_escape").decode() for s in sort_holdout(holdout_songs)])


def sort_holdout(paths: set[str]) -> list[str]:
    return sorted(paths)


if __name__ == "__main__":
    main()
