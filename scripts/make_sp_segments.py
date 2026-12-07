"""Cut precise song segments using Spicy Lyrics syllable timings.

Unlike songs.py (LRCLIB line timestamps), this uses the per-syllable timings
from a community SL, so each training segment contains exactly the sung line
and not the neighbouring one.  Output rows match src/letter_aligner/songs.py.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from letter_aligner.text import normalize


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        return float((json.loads(proc.stdout).get("format") or {}).get("duration") or 0.0)
    except json.JSONDecodeError:
        return 0.0


def syllables_text(syllables: list[dict]) -> str:
    parts: list[str] = []
    for i, syllable in enumerate(syllables):
        parts.append(syllable.get("Text", ""))
        if i < len(syllables) - 1 and syllable.get("IsPartOfWord") is not True:
            parts.append(" ")
    return "".join(parts).strip()


def sp_lines(body: dict) -> list[dict]:
    lines: list[dict] = []
    for line in body.get("Content") or []:
        lead = line.get("Lead") or {}
        syllables = lead.get("Syllables") or []
        text = syllables_text(syllables)
        if not syllables or not normalize(text)[0].strip():
            continue
        lines.append(
            {
                "text": text,
                "start": float(lead.get("StartTime") or 0.0),
                "end": float(lead.get("EndTime") or 0.0),
            }
        )
    return lines


def slugify(name: str) -> str:
    cleaned = re.sub(r"[^\w]+", "-", name, flags=re.UNICODE).strip("-")
    return cleaned[:40] or "song"


def run_ffmpeg(src: Path, dst: Path, start: float, end: float) -> bool:
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", str(src),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            str(dst),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        print(f"ffmpeg failed: {start:.3f}-{end:.3f}: {proc.stderr.strip()[:200]}", file=sys.stderr)
        return False
    return dst.exists()


def build(
    spicy_path: Path,
    audio_path: Path,
    index: int,
    title: str,
    artist: str,
    out_dir: Path,
    manifest_path: Path,
    pad_before: float,
    pad_after: float,
    max_segment: float,
) -> Path:
    payload = json.loads(spicy_path.read_text(encoding="utf-8"))
    body = payload.get("Body", payload)
    lines = sp_lines(body)
    duration = probe_duration(audio_path)
    if not lines:
        raise SystemExit(f"no syllable lines in {spicy_path}")
    song_slug = f"{index:02d}_{slugify(title)}"
    song_dir = out_dir / song_slug
    song_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for li, line in enumerate(lines):
        norm, _ = normalize(line["text"])
        if len(norm) < 3:
            continue
        start = max(0.0, line["start"] - pad_before)
        end = line["end"] + pad_after
        if li + 1 < len(lines):
            next_start = lines[li + 1]["start"]
            if next_start > line["start"] + 0.1:
                end = min(end, next_start - 0.02)
        end = min(duration, end) if duration else end
        end = min(end, start + max_segment)
        if end - start < max(0.4, len(norm) * 0.045):
            print(f"skip line {li}: too short ({end - start:.2f}s for {len(norm)} chars)")
            continue
        wav_path = song_dir / f"{li:03d}.wav"
        if not run_ffmpeg(audio_path, wav_path, start, end):
            continue
        rows.append(
            {
                "id": f"song_{song_slug}_{li:03d}",
                "lang": "mixed",
                "voice": f"{artist} - {title}",
                "text": line["text"],
                "wav": str(wav_path),
                "dur": round(end - start, 3),
                "src_start": round(start, 3),
                "line_start": round(line["start"], 3),
                "song_audio": str(audio_path),
                "hit": True,
            }
        )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{audio_path.name}: {len(lines)} SP lines, {len(rows)} segments -> {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut song segments from Spicy Lyrics syllable timings")
    parser.add_argument("--spicy", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--index", type=int, required=True, help="song number for ids/paths")
    parser.add_argument("--title", required=True)
    parser.add_argument("--artist", required=True)
    parser.add_argument("--out-dir", default="data/songs")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pad-before", type=float, default=0.2)
    parser.add_argument("--pad-after", type=float, default=0.2)
    parser.add_argument("--max-segment", type=float, default=12.0)
    args = parser.parse_args()
    build(
        Path(args.spicy),
        Path(args.audio),
        args.index,
        args.title,
        args.artist,
        Path(args.out_dir),
        Path(args.manifest),
        args.pad_before,
        args.pad_after,
        args.max_segment,
    )


if __name__ == "__main__":
    main()
