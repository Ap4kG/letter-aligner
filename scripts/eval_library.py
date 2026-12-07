"""Evaluate the aligner on library songs with per-line SP windows.

Mirrors the server/addon path: every lead line is aligned inside its own
Spicy Lyrics window.  Prints per-song metrics and a pooled summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from letter_aligner.model import load_checkpoint
from letter_aligner.song import align_song
from letter_aligner.text import normalize


def syllables_text(syllables: list[dict]) -> str:
    parts: list[str] = []
    for i, syllable in enumerate(syllables):
        parts.append(syllable.get("Text", ""))
        if i < len(syllables) - 1 and syllable.get("IsPartOfWord") is not True:
            parts.append(" ")
    return "".join(parts).strip()


def build_inputs(body: dict):
    lines: list[str] = []
    windows: list[dict] = []
    spans: list[tuple[int, int, float]] = []
    for line in body.get("Content") or []:
        lead = line.get("Lead") or {}
        syllables = lead.get("Syllables") or []
        if not syllables:
            continue
        text = syllables_text(syllables)
        if not normalize(text)[0].strip():
            continue
        start = lead.get("StartTime")
        end = lead.get("EndTime")
        if start is None or end is None or float(end) <= float(start):
            continue
        line_index = len(lines)
        lines.append(text)
        windows.append({"start": float(start), "end": float(end)})
        offset = 0
        for i, syllable in enumerate(syllables):
            chunk = syllable.get("Text", "")
            syllable_start = syllable.get("StartTime")
            if syllable_start is not None and normalize(chunk)[0].strip():
                spans.append((line_index, offset, float(syllable_start)))
            offset += len(chunk)
            if i < len(syllables) - 1 and syllable.get("IsPartOfWord") is not True:
                offset += 1
    return lines, windows, spans


def eval_song(spicy_path: Path, audio_path: Path, model, device) -> list[float] | None:
    payload = json.loads(Path(spicy_path).read_text(encoding="utf-8"))
    body = payload.get("Body", payload)
    lines, windows, spans = build_inputs(body)
    if not lines:
        return None
    result = align_song(Path(audio_path), "\n".join(lines), model, device, windows=windows)
    errors: list[float] = []
    for line_index, offset, start in spans:
        if line_index >= len(result["lines"]):
            continue
        times = result["lines"][line_index].get("times") or []
        lead_ws = len(lines[line_index]) - len(lines[line_index].lstrip())
        offset = max(0, offset - lead_ws)
        predicted = None
        for pos in range(offset, min(offset + 4, len(times))):
            if times[pos] is not None:
                predicted = times[pos][0]
                break
        if predicted is not None:
            errors.append(predicted - start)
    return errors or None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate library songs against SP syllable timings")
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--index", default="data/sp_lyrics/index.json")
    parser.add_argument("--spicy-dir", default="data/sp_lyrics")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    paths: list[str] = []
    overrides: dict[str, str] = {}
    for manifest in args.manifest:
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = row.get("song_audio")
            if not audio:
                continue
            if audio not in paths:
                paths.append(audio)
            if row.get("spotify_id"):
                overrides[audio] = row["spotify_id"]

    device = torch.device("cpu")
    model, _ = load_checkpoint(Path(args.model), device)

    report: list[str] = []
    all_errors: list[float] = []
    done = 0
    for audio in sorted(paths):
        entry = index.get(audio) or {}
        spotify_id = overrides.get(audio) or entry.get("spotify_id")
        if not spotify_id:
            continue
        spicy_path = Path(args.spicy_dir) / f"{spotify_id}.json"
        if not spicy_path.exists():
            continue
        errors = eval_song(spicy_path, Path(audio), model, device)
        if not errors:
            continue
        done += 1
        all_errors.extend(errors)
        err = np.abs(np.asarray(errors))
        signed = np.asarray(errors)
        name = Path(audio).stem
        report.append(
            f"{name}\t n={len(err)}\t med={np.median(err):.3f}\t p90={np.percentile(err, 90):.3f}\t"
            f" ≤200={(err <= 0.2).mean() * 100:.0f}%\t ≤500={(err <= 0.5).mean() * 100:.0f}%\t"
            f" signed={np.median(signed):+.3f}"
        )
        print(f"[{done}] {name}: med={np.median(err):.3f} p90={np.percentile(err, 90):.3f}", flush=True)

    if all_errors:
        err = np.abs(np.asarray(all_errors))
        signed = np.asarray(all_errors)
        report.append("")
        report.append(
            f"ВСЕГО\t n={len(err)}\t med={np.median(err):.3f}\t p90={np.percentile(err, 90):.3f}\t"
            f" ≤200={(err <= 0.2).mean() * 100:.0f}%\t ≤500={(err <= 0.5).mean() * 100:.0f}%\t"
            f" signed={np.median(signed):+.3f}"
        )
    text = "\n".join(report)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
