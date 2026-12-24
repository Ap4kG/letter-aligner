"""Line-aware song alignment with duet sides and backing vocals.

Text markup (at line start, repeated tags allowed):
    [L] or [1]  - line is shown on the left
    [R] or [2]  - line is shown on the right
    [BG]        - backing vocals: smaller, muted, aligned separately
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .align import (
    FRAME_SEC,
    align_text_from_log_probs,
    compute_log_probs,
    ctc_forced_align,
    fill_short_gaps,
    min_frames,
)
from .text import CHAR_TO_IDX, normalize, normalize_and_encode

TAG_RE = re.compile(r"^\s*\[([^\]]{1,24})\]\s*")
MAX_BG_WINDOW = 12.0
# The model spreads the line over the whole anchored window, so a wide pad
# skews every syllable after the first one late by the pad's share.
ANCHOR_PAD = 0.1
MAX_ANCHOR_PAD = 2.0
MAX_START_SNAP = 0.4


def parse_lines(text: str) -> list[dict]:
    lines: list[dict] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        side = "center"
        bg = False
        while True:
            match = TAG_RE.match(s)
            if not match:
                break
            tag = match.group(1).strip().lower()
            if tag in {"l", "1"}:
                side = "left"
            elif tag in {"r", "2"}:
                side = "right"
            elif tag == "c":
                side = "center"
            elif tag == "bg":
                bg = True
            # other bracketed labels (e.g. [Припев]) are section markers
            s = s[match.end():]
        s = s.strip()
        if not s:
            continue
        lines.append({"text": s, "side": side, "bg": bg, "times": None})
    return lines


def line_span(times) -> tuple[float, float] | None:
    vals = [t for t in (times or []) if t]
    if not vals:
        return None
    return min(v[0] for v in vals), max(v[1] for v in vals)


def window_bounds(window) -> tuple[float, float]:
    if isinstance(window, dict):
        return float(window.get("start")), float(window.get("end"))
    if isinstance(window, (list, tuple)) and len(window) >= 2:
        return float(window[0]), float(window[1])
    raise ValueError("window must be {start, end} or [start, end]")


def align_lines_anchored(
    log_probs,
    duration: float,
    lines: list[dict],
    lead_idx: list[int],
    windows: list,
) -> tuple[float, bool]:
    """Align every lead line inside its own timing window.

    Returns (confidence, success).  The caller falls back to a global CTC pass
    when a window turns out to be unusable for the line text.
    """
    if len(windows) != len(lead_idx):
        return 0.0, False
    confidences: list[float] = []
    for line_index, window in zip(lead_idx, windows):
        line_text = lines[line_index]["text"]
        try:
            start, end = window_bounds(window)
        except (TypeError, ValueError):
            return 0.0, False
        if not (end > start):
            return 0.0, False
        pad = ANCHOR_PAD
        aligned = None
        while pad <= MAX_ANCHOR_PAD:
            f0 = max(0, int(max(0.0, start - pad) / FRAME_SEC))
            f1 = min(log_probs.shape[0], int(min(duration, end + pad) / FRAME_SEC))
            if f1 - f0 >= min_frames(normalize_and_encode(line_text)):
                try:
                    times, conf, _ = align_text_from_log_probs(
                        log_probs[f0:f1], line_text, frame_offset=f0
                    )
                    aligned = (times, conf)
                    break
                except ValueError:
                    pass
            pad *= 2
        if aligned is None:
            return 0.0, False
        times, conf = aligned
        # The line anchor is the best local truth for the sung onset (when
        # the window comes from lyric timings it marks the first syllable).
        # The model may start slightly before or after it; within
        # MAX_START_SNAP move the whole line so the first letter starts at the
        # anchor.  Larger gaps are left alone in case the window is coarse.
        first = next((t[0] for t in times if t is not None), None)
        if first is not None:
            diff = start - first
            if abs(diff) <= MAX_START_SNAP:
                for t in times:
                    if t is not None:
                        t[0] = round(t[0] + diff, 3)
                        t[1] = round(t[1] + diff, 3)
            elif diff > 0:
                shift = MAX_START_SNAP
                for t in times:
                    if t is not None:
                        t[0] = round(t[0] + shift, 3)
                        t[1] = round(t[1] + shift, 3)
        lines[line_index]["times"] = times
        confidences.append(conf)
    return (sum(confidences) / max(1, len(confidences))), True


def align_lines_global(log_probs, lines: list[dict], lead_idx: list[int]) -> float:
    """Align all lead lines in one CTC pass and map char times back per line.

    Lines are split into per-line times by normalized-char ownership instead
    of slicing the joined text by raw line lengths: punctuation-only lines,
    stray whitespace or tags would otherwise shift every following line.
    """
    ids: list[int] = []
    owners: list[tuple[int, int] | None] = []
    for i in lead_idx:
        norm, src = normalize(lines[i]["text"])
        if norm and ids:
            ids.append(CHAR_TO_IDX[" "])
            owners.append(None)
        for ch, orig in zip(norm, src):
            ids.append(CHAR_TO_IDX[ch])
            owners.append((i, orig))

    times_by_line = {i: [None] * len(lines[i]["text"]) for i in lead_idx}
    if not ids:
        for i in lead_idx:
            lines[i]["times"] = times_by_line[i]
        return 0.0

    need = min_frames(ids)
    if log_probs.shape[0] < need:
        raise ValueError(
            f"audio is too short for this text: "
            f"{log_probs.shape[0]} frames vs {need} needed"
        )
    spans, confidence = ctc_forced_align(log_probs, ids)
    starts = spans[:, 0] * FRAME_SEC
    ends = spans[:, 1] * FRAME_SEC
    for j, owner in enumerate(owners):
        if owner is None:
            continue
        i, orig = owner
        times_by_line[i][orig] = [round(float(starts[j]), 3), round(float(ends[j]), 3)]
    for i in lead_idx:
        lines[i]["times"] = times_by_line[i]
    return confidence


def align_song(
    audio_path: Path,
    text: str,
    model,
    device,
    windows: list | None = None,
    precomputed: tuple[np.ndarray, float] | None = None,
) -> dict:
    lines = parse_lines(text)
    if not lines:
        raise ValueError("no lines to align")

    lead_idx = [i for i, line in enumerate(lines) if not line["bg"]]
    if not lead_idx:
        for line in lines:
            line["bg"] = False
        lead_idx = list(range(len(lines)))

    if precomputed is None:
        log_probs, duration = compute_log_probs(audio_path, model, device)
    else:
        # (log_probs, duration) already computed for this audio (e.g. served
        # from the server's cache); skip decoding and the model pass.
        log_probs, duration = precomputed
    confidence, anchored = align_lines_anchored(log_probs, duration, lines, lead_idx, windows or [])
    if not anchored:
        confidence = align_lines_global(log_probs, lines, lead_idx)

    lead_spans = {i: line_span(lines[i]["times"]) for i in lead_idx}

    for i, line in enumerate(lines):
        if not line["bg"]:
            span = lead_spans.get(i)
        else:
            prev_span = None
            next_span = None
            for j in range(i - 1, -1, -1):
                if j in lead_spans and lead_spans[j]:
                    prev_span = lead_spans[j]
                    break
            for j in range(i + 1, len(lines)):
                if j in lead_spans and lead_spans[j]:
                    next_span = lead_spans[j]
                    break
            if prev_span and next_span:
                start = max(0.0, prev_span[0] - 1.5)
                end = min(duration, max(next_span[1], prev_span[1]) + 2.0)
            elif prev_span:
                start = max(0.0, prev_span[0] - 1.5)
                end = min(duration, prev_span[1] + MAX_BG_WINDOW)
            elif next_span:
                start = max(0.0, next_span[0] - MAX_BG_WINDOW)
                end = min(duration, next_span[1] + 2.0)
            else:
                start, end = 0.0, duration
            f0 = max(0, int(start / FRAME_SEC))
            f1 = min(log_probs.shape[0], int(end / FRAME_SEC))
            try:
                times, _, _ = align_text_from_log_probs(
                    log_probs[f0:f1], line["text"], frame_offset=f0
                )
                line["times"] = times
            except ValueError:
                line["times"] = [None] * len(line["text"])
            span = line_span(line["times"])

        fill_short_gaps(line["times"])
        if span:
            line["t0"], line["t1"] = round(span[0], 3), round(span[1], 3)
        else:
            line["t0"], line["t1"] = None, None

    return {
        "duration": round(duration, 3),
        "confidence": round(float(confidence), 4),
        "anchored": bool(anchored),
        "lines": lines,
    }
