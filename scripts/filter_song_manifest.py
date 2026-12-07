"""Keep only song segments the base model already aligns plausibly.

Compute per-segment CTC loss with a checkpoint, sort, and write a filtered
manifest. Fine-tuning on the easiest segments avoids fitting music/ad-libs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from letter_aligner.dataset import read_manifest
from letter_aligner.model import load_checkpoint
from letter_aligner.text import normalize_and_encode


def segment_loss(model, feat_path: Path, text: str, device: torch.device) -> float:
    feats = np.load(feat_path).astype(np.float32)
    x = torch.from_numpy(feats).unsqueeze(0).to(device)
    lengths = torch.tensor([feats.shape[0]], device=device)
    ids = normalize_and_encode(text)
    targets = torch.tensor(ids, dtype=torch.long, device=device)
    target_lengths = torch.tensor([len(ids)], device=device)
    with torch.no_grad():
        logp = model(x, lengths)
        out_lengths = model.output_lengths(lengths)
        loss = nn.functional.ctc_loss(
            logp.transpose(0, 1),
            targets,
            out_lengths,
            target_lengths,
            blank=0,
            reduction="none",
            zero_infinity=True,
        )
    return float(loss[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter song segments by CTC loss")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--feat-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep", type=float, default=0.6, help="fraction of easiest rows")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model, _ = load_checkpoint(Path(args.model), device)
    model.eval()

    rows = read_manifest(Path(args.manifest))
    scored = []
    for i, row in enumerate(rows):
        feat = Path(args.feat_dir) / (row["id"] + ".npy")
        loss = segment_loss(model, feat, row["text"], device)
        scored.append((loss, i, row))
        if (i + 1) % 50 == 0:
            print(f"scored {i + 1}/{len(rows)}")

    scored.sort(key=lambda item: item[0])
    keep_n = max(1, int(len(scored) * args.keep))
    kept = scored[:keep_n]
    losses = np.asarray([s[0] for s in scored])
    print(
        f"loss min={losses.min():.2f} p25={np.percentile(losses, 25):.2f} "
        f"median={np.median(losses):.2f} p75={np.percentile(losses, 75):.2f} "
        f"max={losses.max():.2f}"
    )
    print(f"keep {keep_n}/{len(scored)} rows (threshold {kept[-1][0]:.2f})")

    out_rows = [row for _, _, row in kept]
    with open(args.out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
