"""Runtime helpers for the demo server: log-prob cache and upload cleanup."""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path


class LogProbCache:
    """Thread-safe LRU cache for acoustic-model outputs ``(log_probs, duration)``.

    Entries are keyed by a hash of the audio (and model tag), so re-aligning
    the same track with different text or line windows skips decoding and the
    neural network pass entirely.
    """

    def __init__(self, max_entries: int = 8, max_bytes: int = 256 * 1024 * 1024):
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._items: OrderedDict[str, tuple[object, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.max_bytes > 0

    def get(self, key: str):
        with self._lock:
            item = self._items.get(key)
            if item is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return item[0]

    def put(self, key: str, value, nbytes: int | None = None) -> None:
        if not self.enabled:
            return
        size = int(nbytes if nbytes is not None else 0)
        # Oversized single entries would immediately evict everything else
        # and still exceed the memory budget: don't cache them.
        if size <= 0 or size > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._items[key] = (value, size)
            self._bytes += size
            while len(self._items) > self.max_entries or self._bytes > self.max_bytes:
                _, (_, evicted_size) = self._items.popitem(last=False)
                self._bytes -= evicted_size

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "entries": len(self._items),
                "max_entries": self.max_entries,
                "bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


def _newest_mtime(path: Path) -> tuple[float, int]:
    """Return (newest mtime, total bytes) of a file or directory tree."""
    try:
        st = path.lstat()
    except OSError:
        return 0.0, 0
    if path.is_symlink() or not path.is_dir():
        return st.st_mtime, st.st_size
    newest = st.st_mtime
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
        for name in files:
            try:
                fst = (Path(root) / name).lstat()
            except OSError:
                continue
            total += fst.st_size
            if fst.st_mtime > newest:
                newest = fst.st_mtime
        try:
            dst = Path(root).lstat()
        except OSError:
            continue
        if dst.st_mtime > newest:
            newest = dst.st_mtime
    return newest, total


def cleanup_uploads(
    upload_dir: Path,
    max_age_hours: float,
    now: float | None = None,
    keep: set[str] | None = None,
) -> tuple[int, int]:
    """Delete upload files/directories older than ``max_age_hours``.

    ``max_age_hours <= 0`` disables cleanup.  Returns (removed, freed_bytes).
    Only direct children of ``upload_dir`` are touched; symlinks are skipped.
    """
    if max_age_hours <= 0:
        return 0, 0
    current = time.time() if now is None else float(now)
    cutoff = current - float(max_age_hours) * 3600.0
    keep = keep or set()
    removed = 0
    freed = 0
    try:
        entries = list(upload_dir.iterdir())
    except OSError:
        return 0, 0
    for entry in entries:
        if entry.name in keep:
            continue
        try:
            if entry.is_symlink():
                continue
            if not entry.exists():
                continue
            newest, size = _newest_mtime(entry)
            if newest >= cutoff:
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
            removed += 1
            freed += size
        except OSError:
            continue
    return removed, freed
