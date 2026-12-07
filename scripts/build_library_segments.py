"""Cut every library song that has Spicy syllable lyrics into training segments.

Wraps make_sp_segments.build for each song in the library manifest, keeps a
per-song manifest next to the wavs (so reruns skip finished songs), and writes
one combined manifest.  Songs are processed in parallel: each one is an
independent directory and the combined manifest is assembled at the end.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from make_sp_segments import build, slugify


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_body(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("Body", payload)


def process_one(task: tuple[int, str, str, str, str, str]) -> tuple[str, str, int, list[dict]]:
    number, audio, spicy, title, artist, out_dir = task
    out_path = Path(out_dir)
    slug = f"{number:02d}_{slugify(title)}"
    manifest_path = out_path / slug / "manifest.jsonl"
    if manifest_path.exists():
        rows = read_jsonl(manifest_path)
        return slug, "cached", number, rows
    try:
        build(
            Path(spicy),
            Path(audio),
            number,
            title,
            artist,
            out_path,
            manifest_path,
            0.2,
            0.2,
            12.0,
        )
    except SystemExit as exc:
        return slug, f"skip: {exc}", number, []
    return slug, "done", number, read_jsonl(manifest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut all library SP songs into segments")
    parser.add_argument("--manifest", default="data/songs/music_for_learning.jsonl")
    parser.add_argument("--index", default="data/sp_lyrics/index.json")
    parser.add_argument("--spicy-dir", default="data/sp_lyrics")
    parser.add_argument("--out-dir", default="data/songs")
    parser.add_argument("--out", default="data/songs/mf_manifest.jsonl")
    parser.add_argument("--start", type=int, default=101)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    songs = read_jsonl(Path(args.manifest))
    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    spicy_dir = Path(args.spicy_dir)

    tasks: list[tuple[int, str, str, str, str, str]] = []
    for row in songs:
        entry = index.get(row["song_audio"]) or {}
        spotify_id = entry.get("spotify_id")
        if not spotify_id:
            continue
        spicy_path = spicy_dir / f"{spotify_id}.json"
        if not spicy_path.exists():
            continue
        body = load_body(spicy_path)
        if body.get("Type") != "Syllable":
            continue
        if not any((line.get("Lead") or {}).get("Syllables") for line in body.get("Content") or []):
            continue
        number = args.start + len(tasks)
        title = entry.get("title") or Path(row["song_audio"]).stem
        artist = entry.get("artist") or ""
        tasks.append((number, row["song_audio"], str(spicy_path), title, artist, args.out_dir))

    all_rows: list[dict] = []
    cut = cached = skipped = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_one, task): task for task in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            slug, status, _number, rows = future.result()
            if status == "cached":
                cached += 1
            elif status == "done":
                cut += 1
            else:
                skipped += 1
            all_rows.extend(rows)
            print(f"[{i}/{len(tasks)}] {status} {slug}: {len(rows)} segments", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"songs={len(tasks)} cut={cut} cached={cached} skipped={skipped} segments={len(all_rows)} -> {out}")


if __name__ == "__main__":
    main()
