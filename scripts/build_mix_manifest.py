"""Combine the TTS manifest with repeated real-song segments for fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a mixed TTS + songs manifest")
    parser.add_argument("--tts", default="data/tts/manifest.jsonl")
    parser.add_argument("--songs", nargs="+", required=True)
    parser.add_argument("--song-repeat", type=int, default=4)
    parser.add_argument("--out", default="data/mix_manifest.jsonl")
    args = parser.parse_args()

    tts = read_manifest(Path(args.tts))
    songs: list[dict] = []
    for path in args.songs:
        songs.extend(read_manifest(Path(path)))
    repeat = max(1, args.song_repeat)
    rows = tts + songs * repeat
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"tts={len(tts)} songs={len(songs)} x{repeat} -> {len(rows)} rows, {out}"
    )


if __name__ == "__main__":
    main()
