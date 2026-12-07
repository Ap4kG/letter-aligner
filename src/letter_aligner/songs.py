"""Build a fine-tuning dataset from local songs and LRCLIB synced lyrics.

Each synced lyric line becomes an audio segment (line start - pad .. next
line start). CTC then learns to align singing within the segment; the
segment boundaries come from LRCLIB, not from our model.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from .text import normalize

AUDIO_EXT = {".mp3", ".flac", ".m4a", ".ogg", ".opus", ".wav", ".aac"}
USER_AGENT = "letter-aligner/0.1 (personal training data)"
LRC_LINE = re.compile(r"^\[(\d+):(\d+(?:[.:]\d+)?)\](.*)$")
LRC_META = re.compile(r"^\[(ar|ti|al|by|offset|re|ve|length):", re.IGNORECASE)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(path: Path) -> dict:
    proc = run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:format_tags=title,artist",
            "-of", "json", str(path),
        ]
    )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    fmt = data.get("format") or {}
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    return {
        "title": tags.get("title") or path.stem,
        "artist": tags.get("artist") or "",
        "duration": float(fmt.get("duration") or 0.0),
    }


def clean_title(title: str) -> str:
    t = re.sub(r"[\(\[]([^)\]]*)[\)\]]", " ", title)
    t = re.sub(r"(?i)(muzfold|mp3teka|audset|\.net|\.com|\.ru|original|оригинал|качество)", " ", t)
    return " ".join(t.split()).strip(" -_")


def _lrclib_request(params: dict) -> list[dict]:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"https://lrclib.net/api/search?{query}", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.load(resp)
    except Exception as exc:
        print(f"lrclib request failed: {exc}", file=sys.stderr)
        return []


def pick_result(results: list[dict], duration: float) -> dict | None:
    for item in results:
        if not item.get("syncedLyrics"):
            continue
        if duration and item.get("duration"):
            if abs(float(item["duration"]) - duration) > 10.0:
                continue
        return item
    return None


def lrclib_search(title: str, artist: str, duration: float, cache: dict, cache_path: Path) -> dict | None:
    key = f"{artist} - {title}"
    if key in cache:
        return cache[key]
    short = clean_title(title)
    attempts = [
        {"track_name": title, "artist_name": artist},
        {"track_name": short, "artist_name": artist},
        {"q": f"{artist} {short}"},
        {"q": short},
    ]
    best = None
    for params in attempts:
        best = pick_result(_lrclib_request(params), duration)
        if best:
            break
    cache[key] = best
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return best


def parse_lrc(text: str) -> list[tuple[float, str]]:
    lines: list[tuple[float, str]] = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or LRC_META.match(raw):
            continue
        stamps = []
        rest = raw
        while True:
            match = LRC_LINE.match(rest)
            if not match:
                break
            minutes = int(match.group(1))
            seconds = float(match.group(2).replace(":", "."))
            stamps.append(minutes * 60 + seconds)
            rest = match.group(3).strip()
        if not stamps:
            continue
        for t in stamps:
            lines.append((t, rest))
    lines.sort(key=lambda x: x[0])
    return lines


def slugify(name: str, index: int) -> str:
    cleaned = re.sub(r"[^\w]+", "-", name, flags=re.UNICODE).strip("-")
    return f"{index:02d}_{cleaned[:40]}" if cleaned else f"{index:02d}"


def build_song_dataset(
    audio_dir: Path,
    out_dir: Path,
    pad_before: float = 0.25,
    pad_after: float = 0.0,
    max_segment: float = 12.0,
    limit: int | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(
        p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT
    )
    if limit:
        audio_files = audio_files[:limit]
    if not audio_files:
        raise SystemExit(f"no audio files in {audio_dir}")

    cache_path = out_dir / "lrclib_cache.json"
    cache: dict = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}

    manifest = out_dir / "manifest.jsonl"
    rows: list[dict] = []
    for index, audio_file in enumerate(audio_files):
        meta = probe(audio_file)
        title, artist, duration = meta["title"], meta["artist"], meta["duration"]
        if duration < 60:
            print(f"[{index + 1}/{len(audio_files)}] skip short: {audio_file.name}")
            continue
        print(f"[{index + 1}/{len(audio_files)}] {artist} - {title} ({duration:.0f}s)")
        item = lrclib_search(title, artist, duration, cache, cache_path)
        if not item:
            print("  no synced lyrics")
            continue
        lines = parse_lrc(item["syncedLyrics"])
        if len(lines) < 5:
            print("  too few lyric lines")
            continue
        song_slug = slugify(title, index)
        song_dir = out_dir / song_slug
        song_dir.mkdir(parents=True, exist_ok=True)
        made = 0
        for li, (start, text) in enumerate(lines):
            line_text = text.strip()
            norm, _ = normalize(line_text)
            if len(norm) < 5:
                continue
            next_starts = [t for t, _ in lines[li + 1 :] if t > start + 0.2]
            end = min(next_starts[0] - pad_after, start + max_segment) if next_starts else start + max_segment
            seg_start = max(0.0, start - pad_before)
            seg_end = min(duration, end) if duration else end
            if seg_end - seg_start < max(0.5, len(norm) * 0.055):
                continue
            wav_path = song_dir / f"{li:03d}.wav"
            proc = run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-ss", f"{seg_start:.3f}", "-to", f"{seg_end:.3f}",
                    "-i", str(audio_file),
                    "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                    str(wav_path),
                ]
            )
            if proc.returncode != 0 or not wav_path.exists():
                print(f"  ffmpeg failed at line {li}")
                continue
            rows.append(
                {
                    "id": f"song_{song_slug}_{li:03d}",
                    "lang": "mixed",
                    "voice": f"{artist} - {title}",
                    "text": line_text,
                    "wav": str(wav_path),
                    "dur": round(seg_end - seg_start, 3),
                    "src_start": round(seg_start, 3),
                    "line_start": round(start, 3),
                    "song_audio": str(audio_file),
                    "hit": True,
                }
            )
            made += 1
        print(f"  {made} line segments")
        with open(manifest, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"total segments: {len(rows)} -> {manifest}")
    return manifest


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build song fine-tuning data")
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--out-dir", default="data/songs")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pad-before", type=float, default=0.25)
    parser.add_argument("--max-segment", type=float, default=12.0)
    args = parser.parse_args(argv)
    build_song_dataset(
        Path(args.audio_dir),
        Path(args.out_dir),
        pad_before=args.pad_before,
        max_segment=args.max_segment,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
