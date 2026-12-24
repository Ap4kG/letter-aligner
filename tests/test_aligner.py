"""Offline unit tests for alignment, song splitting and manifest paths.

Run with:  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from letter_aligner.align import (
    ctc_forced_align,
    fill_short_gaps,
    min_frames,
    smooth_log_probs,
)
from letter_aligner.dataset import normalize_manifest_paths, read_manifest
from letter_aligner.evaluate import resolve_audio_path
from letter_aligner.song import align_lines_global, parse_lines
from letter_aligner.text import CHAR_TO_IDX, VOCAB, BLANK, encode, normalize


def peak_log_probs(T: int, peaks: dict[int, str]) -> np.ndarray:
    """(T, V) log-probs with a strong peak for a char at the given frame."""
    logp = np.full((T, len(VOCAB)), -50.0, dtype=np.float32)
    logp[:, BLANK] = -0.2
    for frame, ch in peaks.items():
        logp[frame, :] = -50.0
        logp[frame, CHAR_TO_IDX[ch]] = 0.0
    return logp


class TextTests(unittest.TestCase):
    def test_normalize_maps_original_indices(self) -> None:
        norm, src = normalize("Привет,  мир!")
        self.assertEqual(norm, "привет мир")
        self.assertEqual(len(norm), len(src))
        self.assertEqual(src[0], 0)
        # space comes from the comma, extra spaces collapse
        self.assertEqual(src[norm.index(" ")], 6)

    def test_yo_folds_to_e(self) -> None:
        self.assertEqual(normalize("Ёжик")[0], "ежик")


class ViterbiTests(unittest.TestCase):
    def test_spans_follow_peaks(self) -> None:
        ids = encode("аб")
        logp = peak_log_probs(6, {0: "а", 1: "б"})
        spans, confidence = ctc_forced_align(
            logp, ids, min_char_frames=1, blank_bias=0, smooth_frames=1
        )
        self.assertEqual(spans.shape, (2, 2))
        self.assertAlmostEqual(spans[0, 0], 0.0)
        self.assertAlmostEqual(spans[1, 0], 1.0)
        self.assertGreater(confidence, 0.5)

    def test_repeated_chars_need_a_blank(self) -> None:
        ids = encode("аа")
        self.assertEqual(min_frames(ids, 1), 3)
        self.assertEqual(min_frames(ids, 2), 5)
        with self.assertRaises(ValueError):
            ctc_forced_align(peak_log_probs(2, {0: "а"}), ids, min_char_frames=1, smooth_frames=1)
        spans, _ = ctc_forced_align(
            peak_log_probs(4, {0: "а", 2: "а"}), ids,
            min_char_frames=1, smooth_frames=1,
        )
        self.assertEqual(spans[0, 0], 0.0)
        self.assertEqual(spans[1, 0], 2.0)

    def test_empty_target(self) -> None:
        spans, confidence = ctc_forced_align(
            peak_log_probs(3, {}), [], min_char_frames=1, smooth_frames=1
        )
        self.assertEqual(spans.shape, (0, 2))
        self.assertEqual(confidence, 0.0)


class SongTests(unittest.TestCase):
    def test_parse_tags(self) -> None:
        lines = parse_lines("[L] Привет\n[R] Пока\n[BG] Эхо\n[Припев] Ла-ла\n[1][BG] Ааа")
        self.assertEqual([l["text"] for l in lines], ["Привет", "Пока", "Эхо", "Ла-ла", "Ааа"])
        self.assertEqual([l["side"] for l in lines], ["left", "right", "center", "center", "left"])
        self.assertEqual([l["bg"] for l in lines], [False, False, True, False, True])

    @patch.dict(os.environ, {"LETTER_MIN_CHAR_FRAMES": "1", "LETTER_SMOOTH_FRAMES": "1"})
    def test_global_pass_survives_punctuation_only_line(self) -> None:
        lines = parse_lines("Аб!\n!!!\nВ")
        # target normalized chars: а, б, ' ', в
        logp = peak_log_probs(7, {0: "а", 2: "б", 4: " ", 6: "в"})
        confidence = align_lines_global(logp, lines, [0, 1, 2])
        self.assertGreater(confidence, 0.0)
        # "Аб!" -> а at frame 0, б at frame 2, "!" unstamped
        self.assertAlmostEqual(lines[0]["times"][0][0], 0.0, places=3)
        self.assertAlmostEqual(lines[0]["times"][1][0], 0.04, places=3)
        self.assertIsNone(lines[0]["times"][2])
        # punctuation-only line must not shift the last line
        self.assertEqual(lines[1]["times"], [None, None, None])
        self.assertAlmostEqual(lines[2]["times"][0][0], 0.12, places=3)

    @patch.dict(os.environ, {"LETTER_MIN_CHAR_FRAMES": "1", "LETTER_SMOOTH_FRAMES": "1"})
    def test_global_pass_leading_punctuation(self) -> None:
        lines = parse_lines("«Аб»\nВ")
        logp = peak_log_probs(7, {0: "а", 2: "б", 4: " ", 6: "в"})
        align_lines_global(logp, lines, [0, 1])
        self.assertIsNone(lines[0]["times"][0])
        self.assertAlmostEqual(lines[0]["times"][1][0], 0.0, places=3)
        self.assertAlmostEqual(lines[0]["times"][2][0], 0.04, places=3)
        self.assertIsNone(lines[0]["times"][3])
        self.assertAlmostEqual(lines[1]["times"][0][0], 0.12, places=3)


class SmoothingTests(unittest.TestCase):
    def test_min_char_frames_enforced(self) -> None:
        # Two different chars have single-frame peaks; d=2 must stretch them.
        ids = encode("аб")
        logp = peak_log_probs(6, {1: "а", 3: "б"})
        spans, _ = ctc_forced_align(
            logp, ids, min_char_frames=2, blank_bias=0, smooth_frames=1
        )
        self.assertEqual(spans.shape, (2, 2))
        self.assertGreaterEqual(int(spans[0, 1] - spans[0, 0]), 2)
        self.assertGreaterEqual(int(spans[1, 1] - spans[1, 0]), 2)
        self.assertLessEqual(spans[0, 1], spans[1, 0])

    def test_min_char_frames_too_long_raises(self) -> None:
        ids = encode("аб")
        with self.assertRaises(ValueError):
            ctc_forced_align(peak_log_probs(3, {}), ids, min_char_frames=2, smooth_frames=1)

    def test_smooth_log_probs_shape_and_effect(self) -> None:
        np.random.seed(0)
        logp = np.random.randn(9, 5).astype(np.float32)
        out = smooth_log_probs(logp, 3)
        self.assertEqual(out.shape, logp.shape)
        self.assertFalse(np.allclose(out, logp))
        # Edge padding preserves constant signals exactly.
        const = np.full((4, 2), 0.25, dtype=np.float32)
        self.assertTrue(np.allclose(smooth_log_probs(const, 3), const))

    def test_fill_short_gaps_moves_only_ends(self) -> None:
        times = [[0.0, 0.10], None, [0.12, 0.20], [0.50, 0.60]]
        fill_short_gaps(times, max_gap=0.08)
        self.assertEqual(times[0], [0.0, 0.12])
        self.assertIsNone(times[1])
        self.assertEqual(times[2], [0.12, 0.20])
        self.assertEqual(times[3], [0.50, 0.60])


class ManifestPathTests(unittest.TestCase):
    def test_backslashes_are_normalized(self) -> None:
        row = normalize_manifest_paths(
            {"wav": r"data\songs\01\x.wav", "song_audio": r"C:\Users\me\a.flac", "text": r"a\b"}
        )
        self.assertEqual(row["wav"], "data/songs/01/x.wav")
        self.assertEqual(row["song_audio"], "C:/Users/me/a.flac")
        self.assertEqual(row["text"], r"a\b")

    def test_read_manifest_normalizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            path.write_text(
                json.dumps({"id": "x", "wav": r"data\songs\x.wav", "text": "привет"}) + "\n",
                encoding="utf-8",
            )
            rows = read_manifest(path)
        self.assertEqual(rows[0]["wav"], "data/songs/x.wav")

    def test_resolve_audio_by_basename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "song.flac"
            audio.write_bytes(b"")
            resolved = resolve_audio_path(r"C:\Users\other\Downloads\song.flac", Path(tmp))
            self.assertEqual(resolved, audio)
            self.assertIsNone(resolve_audio_path(r"C:\missing\other.flac", Path(tmp)))


if __name__ == "__main__":
    unittest.main()
