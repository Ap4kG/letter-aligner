"""Evaluate predicted syllable onsets against Spicy Lyrics timings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from letter_aligner.model import load_checkpoint
from letter_aligner.song import align_song
from letter_aligner.text import normalize


def syllables_text(syllables: list[dict]) -> str:
    """Join SP syllables into words. IsPartOfWord=True glues to the next syllable."""
    parts: list[str] = []
    for i, syllable in enumerate(syllables):
        parts.append(syllable.get("Text", ""))
        if i < len(syllables) - 1 and syllable.get("IsPartOfWord") is not True:
            parts.append(" ")
    return "".join(parts).strip()


def syllable_targets(body: dict):
    lines: list[str] = []
    spans: list[tuple[int, int, float]] = []  # line index, char offset, syllable start
    for line in body.get("Content") or []:
        lead = line.get("Lead") or {}
        syllables = lead.get("Syllables") or []
        if not syllables:
            continue
        text = syllables_text(syllables)
        if not normalize(text)[0].strip():
            continue
        line_index = len(lines)
        lines.append(text)
        offset = 0
        for i, syllable in enumerate(syllables):
            chunk = syllable.get("Text", "")
            start = syllable.get("StartTime")
            if start is not None and normalize(chunk)[0].strip():
                spans.append((line_index, offset, float(start)))
            offset += len(chunk)
            if i < len(syllables) - 1 and syllable.get("IsPartOfWord") is not True:
                offset += 1
    return lines, spans


def main() -> None:
    parser = argparse.ArgumentParser(description="Syllable onset evaluation against SP lyrics")
    parser.add_argument("--spicy", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    payload = json.loads(Path(args.spicy).read_text(encoding="utf-8"))
    body = payload.get("Body", payload)
    lines, spans = syllable_targets(body)
    text = "\n".join(lines)

    device = torch.device("cpu")
    model, _ = load_checkpoint(Path(args.model), device)
    result = align_song(Path(args.audio), text, model, device)

    pairs: list[tuple[float, float]] = []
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
            pairs.append((start, predicted - start))
    errors = [err for _, err in pairs]

    err = np.abs(np.asarray(errors))
    signed = np.asarray(errors)
    print(f"syllables compared: {len(err)}")
    print(
        f"median={np.median(err):.3f}s p90={np.percentile(err, 90):.3f}s "
        f"within50ms={(err <= 0.05).mean() * 100:.0f}% "
        f"within100ms={(err <= 0.1).mean() * 100:.0f}% "
        f"within200ms={(err <= 0.2).mean() * 100:.0f}% "
        f"within500ms={(err <= 0.5).mean() * 100:.0f}%"
    )
    shift = float(np.median(signed))
    print(f"signed median={shift:+.3f}s; after constant shift median={np.median(np.abs(signed - shift)):.3f}s")
    starts = np.asarray([start for start, _ in pairs])
    if len(starts):
        lo, hi = starts.min(), starts.max()
        for label, mask in (
            ("first third", starts < lo + (hi - lo) / 3),
            ("middle third", (starts >= lo + (hi - lo) / 3) & (starts < lo + 2 * (hi - lo) / 3)),
            ("last third", starts >= lo + 2 * (hi - lo) / 3),
        ):
            part = err[mask]
            if len(part):
                print(f"  {label}: median={np.median(part):.3f}s p90={np.percentile(part, 90):.3f}s n={len(part)}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
