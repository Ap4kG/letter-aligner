"""Manifest handling, feature precomputation and batching."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
try:
    from tqdm import tqdm
except ImportError:  # optional: progress bars are not needed for alignment
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

from . import audio
from .text import normalize_and_encode


_PATH_KEYS = ("wav", "feat", "song_audio")


def normalize_manifest_paths(row: dict) -> dict:
    """Convert backslashes in path fields so manifests work on POSIX too."""
    for key in _PATH_KEYS:
        value = row.get(key)
        if isinstance(value, str):
            row[key] = value.replace("\\", "/")
    return row


def read_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(normalize_manifest_paths(json.loads(line)))
    return rows


def _extract_one(task: tuple[str, str]) -> tuple[str, int]:
    wav_path, feat_path = task
    wav = audio.load_wav(Path(wav_path))
    feats = audio.logmel(wav)
    np.save(feat_path, feats.astype(np.float16))
    return feat_path, feats.shape[0]


def prepare_features(
    manifest_path: Path,
    feat_dir: Path,
    workers: int = 6,
) -> list[dict]:
    rows = read_manifest(manifest_path)
    feat_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for row in rows:
        feat_path = feat_dir / (row["id"] + ".npy")
        row["feat"] = str(feat_path)
        if not feat_path.exists():
            tasks.append((row["wav"], str(feat_path)))
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in tqdm(pool.map(_extract_one, tasks), total=len(tasks), desc="features"):
                pass

    usable = []
    dropped_short = 0
    for row in rows:
        feat_path = Path(row["feat"])
        if not feat_path.exists():
            continue
        n_frames = int(np.load(feat_path, mmap_mode="r").shape[0])
        n_out = (n_frames + 1) // 2
        n_chars = len(normalize_and_encode(row["text"]))
        if n_chars == 0:
            continue
        if n_out < n_chars + 2:
            dropped_short += 1
            continue
        row["frames"] = n_frames
        row["n_chars"] = n_chars
        usable.append(row)
    print(f"usable utterances: {len(usable)}, dropped too short: {dropped_short}")
    return usable


class UtteranceDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        feats = np.load(row["feat"]).astype(np.float32)
        ids = normalize_and_encode(row["text"])
        return feats, ids, row["id"]


def make_batches(rows: list[dict], max_frames: int, max_batch: int) -> list[list[dict]]:
    ordered = sorted(rows, key=lambda r: r["frames"])
    batches: list[list[dict]] = []
    cur: list[dict] = []
    for row in ordered:
        candidate_max = max((r["frames"] for r in cur), default=0)
        candidate_max = max(candidate_max, row["frames"])
        if cur and (
            len(cur) >= max_batch
            or (len(cur) + 1) * candidate_max > max_frames
        ):
            batches.append(cur)
            cur = []
        cur.append(row)
    if cur:
        batches.append(cur)
    return batches


def collate(rows: list[dict]):
    feats = [np.load(r["feat"]).astype(np.float32) for r in rows]
    ids = [normalize_and_encode(r["text"]) for r in rows]
    n_mels = feats[0].shape[1]
    max_t = max(f.shape[0] for f in feats)
    batch = np.zeros((len(feats), max_t, n_mels), dtype=np.float32)
    for i, f in enumerate(feats):
        batch[i, : f.shape[0]] = f
    lengths = np.asarray([f.shape[0] for f in feats], dtype=np.int64)
    targets = np.concatenate(ids).astype(np.int64)
    target_lengths = np.asarray([len(x) for x in ids], dtype=np.int64)
    return (
        torch.from_numpy(batch),
        torch.from_numpy(lengths),
        torch.from_numpy(targets),
        torch.from_numpy(target_lengths),
    ), ids
