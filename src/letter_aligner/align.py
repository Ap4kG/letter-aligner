"""CTC forced alignment: given known text, find the frame span of every char."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from . import audio
from .audio import MODEL_HOP, SAMPLE_RATE
from .text import BLANK, normalize, normalize_and_encode

FRAME_SEC = MODEL_HOP / SAMPLE_RATE  # 0.02 s


def ctc_forced_align(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank: int = BLANK,
) -> tuple[np.ndarray, float]:
    """Viterbi alignment of target_ids through CTC states.

    log_probs: (T, V) float32 log-probabilities.
    Returns (spans, confidence): spans is (S, 2) in model frames [start, end),
    confidence is the mean per-frame probability along the best path.
    """
    T = log_probs.shape[0]
    S = len(target_ids)
    if S == 0:
        return np.zeros((0, 2), dtype=np.float32), 0.0

    n_states = 2 * S + 1
    # state labels: even -> blank, odd -> target char
    labels = np.full(n_states, blank, dtype=np.int64)
    labels[1::2] = np.asarray(target_ids, dtype=np.int64)

    # skip transition (s-2 -> s) allowed only onto a char state whose
    # preceding char differs (otherwise the mandatory blank is required)
    skip_mask = np.zeros(n_states, dtype=bool)
    for s in range(3, n_states, 2):
        skip_mask[s] = target_ids[(s - 1) // 2] != target_ids[(s - 3) // 2]

    neg = np.float32(-1e30)
    dp = np.full(n_states, neg, dtype=np.float32)
    choices = np.zeros((T, n_states), dtype=np.uint8)

    dp[0] = log_probs[0, blank]
    if n_states > 1:
        dp[1] = log_probs[0, labels[1]]

    for t in range(1, T):
        stay = dp
        prev1 = np.empty_like(dp)
        prev1[0] = neg
        prev1[1:] = dp[:-1]
        prev2 = np.empty_like(dp)
        prev2[:2] = neg
        prev2[2:] = dp[:-2]
        prev2[~skip_mask] = neg

        stacked = np.stack((stay, prev1, prev2))
        choice = np.argmax(stacked, axis=0).astype(np.uint8)
        best = np.max(stacked, axis=0)
        choices[t] = choice
        dp = best + log_probs[t, labels]

    end_state = n_states - 1 if dp[n_states - 1] >= dp[n_states - 2] else n_states - 2
    path = np.empty(T, dtype=np.int64)
    s = end_state
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t == 0:
            break
        s = s - int(choices[t, s])

    spans = np.full((S, 2), -1, dtype=np.float32)
    prob_sum = 0.0
    for t in range(T):
        st = int(path[t])
        prob_sum += float(np.exp(log_probs[t, labels[st]]))
        if st % 2 == 1:
            j = (st - 1) // 2
            if spans[j, 0] < 0:
                spans[j, 0] = t
            spans[j, 1] = t + 1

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


def compute_log_probs(audio_path: Path, model, device) -> tuple[np.ndarray, float]:
    """Decode audio and run the acoustic model once."""
    import torch

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        audio.decode_audio(audio_path, wav_path)
        wav = audio.load_wav(wav_path)
        feats = audio.logmel(wav)
        x = torch.from_numpy(feats).unsqueeze(0)
        lengths = torch.tensor([feats.shape[0]], dtype=torch.long)
        with torch.no_grad():
            log_probs = model(x, lengths)
            out_len = int(model.output_lengths(lengths)[0])
        return log_probs[0, :out_len].cpu().numpy(), len(wav) / SAMPLE_RATE
    finally:
        wav_path.unlink(missing_ok=True)


def align_text_from_log_probs(
    log_probs: np.ndarray,
    text: str,
    frame_offset: int = 0,
) -> tuple[list[list[float] | None], float, str]:
    ids = normalize_and_encode(text)
    if not ids:
        return [None] * len(text), 0.0, ""
    if log_probs.shape[0] < len(ids) + 1:
        raise ValueError(
            f"audio window is too short for this text: "
            f"{log_probs.shape[0]} frames vs {len(ids)} chars"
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
    if log_probs.shape[0] < len(ids) + 1:
        raise ValueError(
            f"audio is too short for this text: "
            f"{log_probs.shape[0]} frames vs {len(ids)} chars"
        )
    times, confidence, norm = align_text_from_log_probs(log_probs, text)
    return {
        "duration": round(duration, 3),
        "text": text,
        "times": times,
        "norm_text": norm,
        "confidence": round(float(confidence), 4),
    }
