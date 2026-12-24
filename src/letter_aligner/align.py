"""CTC forced alignment: given known text, find the frame span of every char."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import audio
from .audio import MODEL_HOP, SAMPLE_RATE
from .text import BLANK, VOCAB, normalize, normalize_and_encode

FRAME_SEC = MODEL_HOP / SAMPLE_RATE  # 0.02 s

# Inference-time tuning knobs (no model retraining).  Can be overridden by
# environment variables, mainly for A/B evaluation on a holdout set.
DEFAULT_MIN_CHAR_FRAMES = 2
DEFAULT_BLANK_BIAS = 0.0
DEFAULT_SMOOTH_FRAMES = 3
DEFAULT_CHUNK_SEC = 12.0
DEFAULT_GAP_FILL_SEC = 0.08

MIN_CHAR_FRAMES_LIMIT = 10


def _env_number(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def resolve_min_char_frames(value: int | None = None) -> int:
    """Minimum frames per target character (1 frame = 20 ms)."""
    if value is None:
        value = int(round(_env_number("LETTER_MIN_CHAR_FRAMES", DEFAULT_MIN_CHAR_FRAMES)))
    return max(1, min(int(value), MIN_CHAR_FRAMES_LIMIT))


def resolve_blank_bias(value: float | None = None) -> float:
    """Bias added to the CTC blank log-probability before Viterbi decoding."""
    if value is None:
        value = _env_number("LETTER_BLANK_BIAS", DEFAULT_BLANK_BIAS)
    return float(value)


def resolve_smooth_frames(value: int | None = None) -> int:
    """Odd length of the temporal emission smoothing kernel (1 = off)."""
    if value is None:
        value = int(round(_env_number("LETTER_SMOOTH_FRAMES", float(DEFAULT_SMOOTH_FRAMES))))
    value = max(1, min(int(value), 21))
    if value % 2 == 0:
        value += 1
    return value


def smooth_log_probs(log_probs: np.ndarray, frames: int) -> np.ndarray:
    """Triangular moving average of emissions across time (zero phase)."""
    if frames <= 1 or log_probs.shape[0] < 2:
        return log_probs
    half = frames // 2
    weights = np.asarray(
        [half + 1 - abs(i) for i in range(-half, half + 1)], dtype=np.float32
    )
    weights /= weights.sum()
    T = log_probs.shape[0]
    padded = np.pad(log_probs, ((half, half), (0, 0)), mode="edge")
    out = np.zeros_like(log_probs, dtype=np.float32)
    for k, w in enumerate(weights):
        out += float(w) * padded[k : k + T]
    return out


def min_frames(target_ids: list[int], min_char_frames: int = 1) -> int:
    """Minimum CTC output frames needed to emit target_ids.

    Every character occupies at least ``min_char_frames`` frames; equal
    consecutive characters additionally need a blank frame between them.
    """
    d = max(1, int(min_char_frames))
    n = len(target_ids)
    return n * d + sum(1 for a, b in zip(target_ids, target_ids[1:]) if a == b)


def ctc_forced_align(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank: int = BLANK,
    min_char_frames: int | None = None,
    blank_bias: float | None = None,
    smooth_frames: int | None = None,
) -> tuple[np.ndarray, float]:
    """Semi-Markov Viterbi alignment of target_ids through CTC states.

    Every character state must be occupied for at least ``min_char_frames``
    frames (1 frame = 20 ms), which removes 1-frame spikes and stabilises word
    boundaries.  ``blank_bias`` is added to the CTC blank log-probability,
    which changes the blank/token balance without retraining.

    log_probs: (T, V) float32 log-probabilities.
    Returns (spans, confidence): spans is (S, 2) in model frames [start, end),
    confidence is the mean per-frame probability along the best path.
    """
    T = log_probs.shape[0]
    S = len(target_ids)
    if S == 0:
        return np.zeros((0, 2), dtype=np.float32), 0.0

    d = resolve_min_char_frames(min_char_frames)
    bias = resolve_blank_bias(blank_bias)
    need = min_frames(target_ids, d)
    if T < need:
        raise ValueError(
            f"audio window is too short for this text: {T} frames vs {need} needed"
        )
    orig_log_probs = log_probs
    smooth = resolve_smooth_frames(smooth_frames)
    if smooth > 1:
        log_probs = smooth_log_probs(log_probs, smooth)

    ids = np.asarray(target_ids, dtype=np.int64)
    # Skip char j-1 -> char j (without a blank) only when the chars differ.
    skip_ok = np.zeros(S, dtype=bool)
    if S > 1:
        skip_ok[1:] = ids[1:] != ids[:-1]

    neg = np.float32(-1e30)
    # A_b[k] / A_c[j]: best score covering frames [0, t) and ending in a
    # saturated (minimum dwell complete) blank state k or char state j.
    A_b = np.full(S + 1, neg, dtype=np.float32)
    A_c = np.full(S, neg, dtype=np.float32)
    # Choices: 0 = stay, 1 = (re)enter from a saturated predecessor.
    # In choice_c bit 2 marks that the predecessor of prev_c was char j-1
    # (skip transition) rather than blank j.
    choice_b = np.zeros((T + 1, S + 1), dtype=np.uint8)
    choice_c = np.zeros((T + 1, S), dtype=np.uint8)

    R = d + 1
    ring_prev_b = np.full((R, S + 1), neg, dtype=np.float32)
    ring_prev_c = np.full((R, S), neg, dtype=np.float32)
    ring_e_c = np.zeros((R, S), dtype=np.float32)
    # Start states at time 0: blank state 0 or first char state.
    ring_prev_b[0, 0] = 0.0
    ring_prev_c[0, 0] = 0.0
    # Note: prev_b[k] for k>0 = A_c[k-1]; prev_c[j] = max(A_b[j], skip? A_c[j-1]).
    run_c = np.zeros(S, dtype=np.float32)

    for t in range(1, T + 1):
        f = t - 1
        e_blank = np.float32(log_probs[f, blank] + bias)
        e_char = log_probs[f, ids].astype(np.float32, copy=False)

        # Sum of char emissions over the last d frames (for exact-d entries).
        run_c = run_c + e_char
        old = t - 1 - d
        if old >= 0:
            run_c = run_c - ring_e_c[old % R]
        ring_e_c[f % R] = e_char

        stay_b = A_b + e_blank
        stay_c = A_c + e_char

        # Blank entries (cap = 1): only from prev blank (t-1).
        prev_b_prev = ring_prev_b[(t - 1) % R]
        entry_b = prev_b_prev + e_blank
        take_b = entry_b > stay_b
        A_b = np.where(take_b, entry_b, stay_b)
        choice_b[t] = take_b.astype(np.uint8)

        # Char entries (cap = d): entry commits the char to d frames.
        if t >= d:
            prev_c_prev = ring_prev_c[(t - d) % R]
            entry_c = prev_c_prev + run_c
            take_c = entry_c > stay_c
            A_c = np.where(take_c, entry_c, stay_c)
            choice_c[t] = take_c.astype(np.uint8)
        else:
            A_c = stay_c
            choice_c[t] = 0

        # Precompute predecessors for entries at time t.
        if t < T:
            prev_b_new = np.full(S + 1, neg, dtype=np.float32)
            prev_b_new[1:] = A_c
            prev_c_new = A_b[:S].copy()
            if S > 1:
                skip_cand = A_c[:-1]
                take_skip = skip_ok[1:] & (skip_cand > prev_c_new[1:])
                prev_c_new[1:] = np.where(take_skip, skip_cand, prev_c_new[1:])
                choice_c[t, 1:][take_skip] |= 4
            ring_prev_b[t % R] = prev_b_new
            ring_prev_c[t % R] = prev_c_new

    final_blank = float(A_b[S])
    final_char = float(A_c[S - 1])
    if final_blank >= final_char:
        state_is_char = False
        state_idx = S          # blank k = S
    else:
        state_is_char = True
        state_idx = S - 1      # char j = S-1

    spans = np.full((S, 2), -1, dtype=np.float32)
    prob_sum = 0.0
    t = T
    ids_list = ids.tolist()
    while t > 0:
        if not state_is_char:
            code = int(choice_b[t, state_idx]) & 3
            f = t - 1
            prob_sum += float(np.exp(orig_log_probs[f, blank]))
            if code == 0:  # stay
                t = f
            else:          # entry at time t from char k-1 (or start)
                k = state_idx
                t = f
                if k == 0:
                    break
                state_is_char = True
                state_idx = k - 1
        else:
            j = state_idx
            code = int(choice_c[t, j]) & 3
            if code == 0:  # stay one more frame in the saturated run
                f = t - 1
                if spans[j, 0] < 0 or f < spans[j, 0]:
                    spans[j, 0] = f
                if f + 1 > spans[j, 1]:
                    spans[j, 1] = f + 1
                prob_sum += float(np.exp(orig_log_probs[f, ids_list[j]]))
                t = f
            else:
                v = t - d
                for ff in range(v, t):
                    prob_sum += float(np.exp(orig_log_probs[ff, ids_list[j]]))
                if spans[j, 0] < 0 or v < spans[j, 0]:
                    spans[j, 0] = v
                if t > spans[j, 1]:
                    spans[j, 1] = t
                take_skip = bool(int(choice_c[v, j]) & 4)
                t = v
                if take_skip and j > 0:
                    state_is_char = True
                    state_idx = j - 1
                else:
                    state_is_char = False
                    state_idx = j

    # Every char must have been visited; guard against pathological paths.
    if np.any(spans[:, 0] < 0):
        visited = spans[:, 0] >= 0
        last_end = 0.0
        for j in range(S):
            if not visited[j]:
                spans[j, 0] = last_end
                spans[j, 1] = last_end + 1
            last_end = spans[j, 1]

    confidence = prob_sum / T
    return spans, confidence

def resolve_gap_fill_sec(value: float | None = None) -> float:
    """Max tiny blank gap (seconds) between letters to glue for smooth UI."""
    if value is None:
        value = _env_number("LETTER_GAP_FILL_SEC", DEFAULT_GAP_FILL_SEC)
    return max(0.0, min(float(value), 0.5))


def fill_short_gaps(times: list[list[float] | None], max_gap: float | None = None) -> None:
    """Close sub-frame blanks between consecutive timed characters in place.

    Only the end of the previous character moves; character start times stay
    untouched, so alignment accuracy is unchanged while karaoke highlighting
    stops stalling on tiny CTC blank gaps.
    """
    gap_limit = resolve_gap_fill_sec(max_gap)
    if gap_limit <= 0:
        return
    prev = None
    for span in times:
        if span is None:
            continue
        if prev is not None:
            gap = float(span[0]) - float(prev[1])
            if 0.0 < gap <= gap_limit:
                prev[1] = span[0]
        prev = span


def spans_to_original(
    text: str,
    spans: np.ndarray,
) -> tuple[str, list[list[float] | None], list[int]]:
    """Map character spans back onto the original text indices.

    Returns (normalized_text, times, src_idx) where times[i] is
    [start, end] for original char i or None for punctuation/dropped chars.
    """
    norm, src_idx = normalize(text)
    times: list[list[float] | None] = [None] * len(text)
    starts = spans[:, 0] * FRAME_SEC
    ends = spans[:, 1] * FRAME_SEC
    for j, orig_i in enumerate(src_idx):
        times[orig_i] = [round(float(starts[j]), 3), round(float(ends[j]), 3)]
    return norm, times, src_idx


def _forward_log_probs(feats: np.ndarray, model, device) -> np.ndarray:
    import torch

    x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).unsqueeze(0)
    if device is not None:
        x = x.to(device)
    lengths = torch.tensor([feats.shape[0]], dtype=torch.long, device=x.device)
    with torch.no_grad():
        log_probs = model(x, lengths)
        out_len = int(model.output_lengths(lengths)[0])
    return log_probs[0, :out_len].cpu().numpy()


def _chunked_log_probs(
    wav: np.ndarray,
    model,
    device,
    chunk_sec: float,
    overlap_sec: float,
) -> np.ndarray:
    """Run the encoder on overlapping locally-normalized chunks."""
    raw = audio.logmel(wav, cmvn=False)
    n_feat = raw.shape[0]
    chunk = max(16, int(round(chunk_sec * 100.0)) // 2 * 2)
    overlap = max(0, int(round(overlap_sec * 100.0)) // 2 * 2)
    overlap = min(overlap, chunk - 16)
    step = chunk - overlap
    if n_feat <= chunk:
        feats = (raw - raw.mean(0, keepdims=True)) / (raw.std(0, keepdims=True) + 1e-5)
        return _forward_log_probs(feats.astype(np.float32), model, device)
    out_total = (n_feat + 1) // 2
    acc = None
    counts = np.zeros(out_total, dtype=np.float32)
    for start in range(0, n_feat, step):
        end = min(n_feat, start + chunk)
        if end - start < 16:
            break
        seg = raw[start:end]
        seg = (seg - seg.mean(0, keepdims=True)) / (seg.std(0, keepdims=True) + 1e-5)
        lp = _forward_log_probs(seg.astype(np.float32), model, device)
        if acc is None:
            acc = np.zeros((out_total, lp.shape[1]), dtype=np.float32)
        off = start // 2
        take = min(lp.shape[0], out_total - off)
        acc[off : off + take] += lp[:take]
        counts[off : off + take] += 1.0
        if end >= n_feat:
            break
    acc /= np.maximum(counts[:, None], 1.0)
    return acc


def _pitch_shift_wav(src: Path, dst: Path, semitones: float) -> bool:
    """Pitch-shift a wav in place (duration preserved) with rubberband."""
    try:
        subprocess.run(
            ["rubberband", f"-p{semitones:g}", str(src), str(dst)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return dst.exists()


def _fit_length(log_probs: np.ndarray, T: int) -> np.ndarray:
    if log_probs.shape[0] == T:
        return log_probs
    if abs(log_probs.shape[0] - T) <= 2:
        if log_probs.shape[0] > T:
            return log_probs[:T]
        pad = np.repeat(log_probs[-1:], T - log_probs.shape[0], axis=0)
        return np.concatenate([log_probs, pad], axis=0)
    idx = np.linspace(0, log_probs.shape[0] - 1, T)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, log_probs.shape[0] - 1)
    w = (idx - lo).astype(np.float32)[:, None]
    return log_probs[lo] * (1 - w) + log_probs[hi] * w


def _tta_pitches() -> list[float]:
    raw = os.environ.get("LETTER_TTA_PITCH", "").strip()
    if not raw:
        return []
    out = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            v = float(part)
        except ValueError:
            continue
        if abs(v) >= 0.05:
            out.append(v)
    return out


def compute_log_probs(audio_path: Path, model, device) -> tuple[np.ndarray, float]:
    """Decode audio and run the acoustic model once (plus optional TTA)."""
    with tempfile.TemporaryDirectory(prefix="letter-aligner-") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio.wav"
        audio.decode_audio(audio_path, wav_path)
        wav = audio.load_wav(wav_path)
        duration = len(wav) / SAMPLE_RATE

        chunk_sec = _env_number("LETTER_CHUNK_SEC", DEFAULT_CHUNK_SEC)
        overlap_sec = _env_number("LETTER_CHUNK_OVERLAP_SEC", 2.0)
        if chunk_sec > 0:
            base_lp = _chunked_log_probs(wav, model, device, chunk_sec, overlap_sec)
        else:
            feats = audio.logmel(wav)
            base_lp = _forward_log_probs(feats, model, device)

        pitches = _tta_pitches()
        if not pitches:
            return base_lp.astype(np.float32, copy=False), duration

        runs = [base_lp]
        for i, pitch in enumerate(pitches):
            shifted = tmp_dir / f"pitch{i}.wav"
            if not _pitch_shift_wav(wav_path, shifted, pitch):
                continue
            swav = audio.load_wav(shifted)
            if chunk_sec > 0:
                lp = _chunked_log_probs(swav, model, device, chunk_sec, overlap_sec)
            else:
                lp = _forward_log_probs(audio.logmel(swav), model, device)
            runs.append(lp)
        T = min(r.shape[0] for r in runs)
        mode = os.environ.get("LETTER_TTA_MODE", "logp").strip().lower()
        fitted = [_fit_length(r, T) for r in runs]
        if mode == "prob":
            probs = np.mean([np.exp(r) for r in fitted], axis=0)
            out = np.log(np.maximum(probs, 1e-12)).astype(np.float32)
        else:
            out = np.mean(fitted, axis=0).astype(np.float32)
        return out, duration


def align_text_from_log_probs(
    log_probs: np.ndarray,
    text: str,
    frame_offset: int = 0,
) -> tuple[list[list[float] | None], float, str]:
    ids = normalize_and_encode(text)
    if not ids:
        return [None] * len(text), 0.0, ""
    need = min_frames(ids)
    if log_probs.shape[0] < need:
        raise ValueError(
            f"audio window is too short for this text: "
            f"{log_probs.shape[0]} frames vs {need} needed"
        )
    spans, confidence = ctc_forced_align(log_probs, ids)
    if frame_offset:
        spans = spans + frame_offset
    norm, times, _ = spans_to_original(text, spans)
    return times, confidence, norm


def align_file(
    audio_path: Path,
    text: str,
    model,
    device,
) -> dict:
    """Align text to an audio file and return a JSON-ready result."""
    log_probs, duration = compute_log_probs(audio_path, model, device)
    ids = normalize_and_encode(text)
    if not ids:
        raise ValueError("text has no recognizable letters")
    need = min_frames(ids)
    if log_probs.shape[0] < need:
        raise ValueError(
            f"audio is too short for this text: "
            f"{log_probs.shape[0]} frames vs {need} needed"
        )
    times, confidence, norm = align_text_from_log_probs(log_probs, text)
    fill_short_gaps(times)
    return {
        "duration": round(duration, 3),
        "text": text,
        "times": times,
        "norm_text": norm,
        "confidence": round(float(confidence), 4),
    }
