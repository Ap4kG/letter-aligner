"""Unit tests for runtime helpers (cache, upload cleanup) and cached alignment."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from letter_aligner.runtime import LogProbCache, cleanup_uploads
from letter_aligner.song import align_song
from letter_aligner.text import BLANK, CHAR_TO_IDX, VOCAB


class LogProbCacheTests(unittest.TestCase):
    def test_lru_eviction_by_entries(self) -> None:
        cache = LogProbCache(max_entries=2, max_bytes=1000)
        cache.put("a", (np.zeros((1, 2)), 0.1), nbytes=10)
        cache.put("b", (np.zeros((1, 2)), 0.1), nbytes=10)
        self.assertIsNotNone(cache.get("a"))  # "a" becomes most recent
        cache.put("c", (np.zeros((1, 2)), 0.1), nbytes=10)
        self.assertIsNone(cache.get("b"))
        self.assertIsNotNone(cache.get("a"))
        self.assertIsNotNone(cache.get("c"))
        stats = cache.stats()
        self.assertEqual(stats["entries"], 2)
        self.assertEqual(stats["hits"], 3)  # get a, get b (miss), get a, get c
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["bytes"], 20)

    def test_eviction_by_bytes_and_oversized_skip(self) -> None:
        cache = LogProbCache(max_entries=10, max_bytes=100)
        cache.put("a", 1, nbytes=60)
        cache.put("b", 2, nbytes=60)  # evicts "a"
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), 2)
        cache.put("huge", 3, nbytes=101)
        cache.put("empty", 4, nbytes=0)
        self.assertIsNone(cache.get("huge"))
        self.assertIsNone(cache.get("empty"))
        self.assertEqual(cache.get("b"), 2)

    def test_replace_same_key_updates_size(self) -> None:
        cache = LogProbCache(max_entries=2, max_bytes=100)
        cache.put("a", 1, nbytes=70)
        cache.put("a", 2, nbytes=30)
        stats = cache.stats()
        self.assertEqual(stats["entries"], 1)
        self.assertEqual(stats["bytes"], 30)
        self.assertEqual(cache.get("a"), 2)

    def test_disabled_cache(self) -> None:
        cache = LogProbCache(max_entries=0, max_bytes=100)
        cache.put("a", 1, nbytes=10)
        self.assertIsNone(cache.get("a"))
        self.assertFalse(cache.stats()["enabled"])


class CleanupUploadsTests(unittest.TestCase):
    def _touch(self, path: Path, ts: float, data: bytes = b"") -> None:
        if data or path.suffix:
            path.write_bytes(data)
        os.utime(path, (ts, ts))

    def test_removes_only_expired_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = time.time()
            old = now - 48 * 3600

            old_dir = root / "old_dir"
            old_dir.mkdir()
            self._touch(old_dir / "audio.mp3", old, b"x" * 100)
            os.utime(old_dir, (old, old))

            new_dir = root / "new_dir"
            new_dir.mkdir()
            self._touch(new_dir / "audio.mp3", now, b"y" * 50)
            os.utime(new_dir, (now, now))

            keep_dir = root / "keep_dir"
            keep_dir.mkdir()
            self._touch(keep_dir / "audio.mp3", old, b"z" * 10)
            os.utime(keep_dir, (old, old))

            old_file = root / "stray.bin"
            old_file.write_bytes(b"s" * 7)
            os.utime(old_file, (old, old))

            # A fresh directory holding an old file must survive: mtime of
            # the directory itself is recent.
            mixed_dir = root / "mixed_dir"
            mixed_dir.mkdir()
            self._touch(mixed_dir / "audio.mp3", old, b"m" * 5)
            os.utime(mixed_dir, (now, now))

            # Symlinks are never followed or deleted.
            with tempfile.TemporaryDirectory() as outside_tmp:
                outside = Path(outside_tmp) / "old_target"
                outside.mkdir()
                link = root / "link_dir"
                try:
                    link.symlink_to(outside, target_is_directory=True)
                    os.utime(link, (old, old), follow_symlinks=False)
                except (OSError, NotImplementedError):
                    link = None
                if link is not None:
                    self.assertEqual(
                        cleanup_uploads(root, 24, now=now, keep={"keep_dir"}),
                        (2, 100 + 7),
                    )
                    self.assertTrue(link.is_symlink())
                    self.assertTrue(outside.exists())
                    link.unlink()
                else:
                    self.assertEqual(
                        cleanup_uploads(root, 24, now=now, keep={"keep_dir"}),
                        (2, 100 + 7),
                    )
            self.assertFalse(old_dir.exists())
            self.assertFalse(old_file.exists())
            self.assertTrue(new_dir.exists())
            self.assertTrue(keep_dir.exists())
            self.assertTrue(mixed_dir.exists())

            # Idempotent: nothing left to delete.
            self.assertEqual(cleanup_uploads(root, 24, now=now, keep={"keep_dir"}), (0, 0))

    def test_disabled_and_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = root / "d"
            old_dir.mkdir()
            self._touch(old_dir / "a", time.time() - 999 * 3600, b"1")
            os.utime(old_dir, (time.time() - 999 * 3600,) * 2)
            self.assertEqual(cleanup_uploads(root, 0), (0, 0))
            self.assertTrue(old_dir.exists())
            self.assertEqual(
                cleanup_uploads(root.parent / "does-not-exist" / "x", 24), (0, 0)
            )


class PrecomputedAlignTests(unittest.TestCase):
    def test_align_song_uses_precomputed_features(self) -> None:
        T = 30
        log_probs = np.full((T, len(VOCAB)), -50.0, dtype=np.float32)
        log_probs[:, BLANK] = -0.2
        for frame, ch in ((5, "а"), (15, "б")):
            log_probs[frame, :] = -50.0
            log_probs[frame, CHAR_TO_IDX[ch]] = 0.0
        result = align_song(
            Path("/nonexistent/audio.mp3"),
            "аб",
            model=None,
            device=None,
            precomputed=(log_probs, T * 0.02),
        )
        self.assertEqual(result["duration"], 0.6)
        self.assertGreater(result["confidence"], 0.0)
        times = result["lines"][0]["times"]
        self.assertIsNotNone(times[0])
        self.assertIsNotNone(times[1])
        self.assertLess(times[0][0], times[1][0])
        self.assertAlmostEqual(times[0][0], 5 * 0.02, delta=0.03)


if __name__ == "__main__":
    unittest.main()
