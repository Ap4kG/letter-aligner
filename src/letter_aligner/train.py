"""Training loop for the character CTC model."""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
try:
    from tqdm import tqdm
except ImportError:  # optional: training still works without progress bars
    class tqdm:
        def __init__(self, iterable=None, *args, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, *args, **kwargs):
            pass

        def close(self):
            pass

from .dataset import collate, make_batches, prepare_features, read_manifest
from .model import build_model, load_checkpoint, save_checkpoint
from .text import VOCAB, decode


def greedy_decode(log_probs: torch.Tensor) -> list[int]:
    ids = log_probs.argmax(dim=-1).tolist()
    out: list[int] = []
    prev = None
    for i in ids:
        if i != 0 and i != prev:
            out.append(i)
        prev = i
    return out


def levenshtein(a: list[int], b: list[int]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def spec_augment(x: torch.Tensor, lengths: torch.Tensor, rng: random.Random) -> None:
    B, T, Fdim = x.shape
    for i in range(B):
        tlen = int(lengths[i])
        for _ in range(2):
            f0 = rng.randrange(Fdim)
            fw = rng.randint(0, 8)
            x[i, :, f0 : f0 + fw] = 0.0
            t0 = rng.randrange(max(1, tlen))
            tw = rng.randint(0, 15)
            x[i, t0 : min(tlen, t0 + tw), :] = 0.0
    x.add_(torch.randn_like(x) * 0.03)


def evaluate(model, rows, device, max_frames: int = 8000) -> tuple[float, float]:
    model.eval()
    criterion = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    batches = make_batches(rows, max_frames=max_frames, max_batch=16)
    total_loss = 0.0
    edit_dist = 0
    ref_len = 0
    with torch.no_grad():
        for batch_rows in batches:
            (x, lengths, targets, target_lengths), ids = collate(batch_rows)
            x = x.to(device)
            lengths = lengths.to(device)
            logp = model(x, lengths)
            out_lengths = model.output_lengths(lengths)
            loss = criterion(
                logp.transpose(0, 1), targets.to(device), out_lengths, target_lengths.to(device)
            )
            total_loss += float(loss) * len(batch_rows)
            if len(batches) <= 40:
                for i in range(len(batch_rows)):
                    hyp = greedy_decode(logp[i, : int(out_lengths[i])])
                    edit_dist += levenshtein(hyp, ids[i])
                    ref_len += len(ids[i])
    model.train()
    cer = edit_dist / max(1, ref_len)
    return total_loss / max(1, len(rows)), cer


def train(args: argparse.Namespace) -> None:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    else:
        # Batch shapes differ every step, so cudnn re-tunes on each new shape.
        torch.backends.cudnn.benchmark = False
    print(f"device: {device}")
    torch.manual_seed(1337)
    random.seed(1337)
    rng = random.Random(1337)

    manifest = Path(args.manifest)
    rows = prepare_features(manifest, Path(args.feat_dir), workers=args.workers)
    if not rows:
        raise SystemExit("no usable utterances")

    rows_sorted = sorted(rows, key=lambda r: r["id"])
    val_count = max(1, min(args.val_size, len(rows_sorted) // 5))
    val_step = max(1, len(rows_sorted) // val_count)
    val_rows = rows_sorted[::val_step][:val_count]
    val_ids = {r["id"] for r in val_rows}
    train_rows = [r for r in rows if r["id"] not in val_ids]
    if not train_rows:
        raise SystemExit("not enough utterances for a train/val split")
    print(f"train {len(train_rows)} / val {len(val_rows)} utterances")

    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    start_epoch = 0
    best_val = float("inf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"
    best_path = out_dir / "base.pt"

    if last_path.exists() and not args.fresh:
        model, ckpt = load_checkpoint(last_path, device)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        print(f"resumed from {last_path} at epoch {start_epoch}, best_val={best_val:.4f}")
    elif args.init:
        ckpt = torch.load(args.init, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"initialized weights from {args.init}")
    model.train()

    criterion = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    epoch_batches = make_batches(train_rows, args.max_frames, args.max_batch)
    steps_per_epoch = len(epoch_batches)
    total_steps = steps_per_epoch * args.epochs
    if args.warmup is not None:
        warmup = max(1, args.warmup)
    else:
        warmup = max(50, int(total_steps * 0.03))
    global_step = start_epoch * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return max(1e-3, step / warmup)
        p = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(global_step):
        scheduler.step()

    print(
        f"{steps_per_epoch} batches/epoch, max_frames={args.max_frames}, "
        f"lr={args.lr}, epochs={args.epochs}"
    )
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        random.shuffle(train_rows)
        batches = make_batches(train_rows, args.max_frames, args.max_batch)
        random.shuffle(batches)
        running = 0.0
        pbar = tqdm(batches, desc=f"epoch {epoch + 1}/{args.epochs}", unit="batch")
        for step, batch_rows in enumerate(pbar):
            (x, lengths, targets, target_lengths), _ = collate(batch_rows)
            x = x.to(device)
            lengths = lengths.to(device)
            if args.augment:
                spec_augment(x, lengths, rng)

            optimizer.zero_grad(set_to_none=True)
            logp = model(x, lengths)
            out_lengths = model.output_lengths(lengths)
            loss = criterion(
                logp.transpose(0, 1),
                targets.to(device),
                out_lengths,
                target_lengths.to(device),
            )
            if not torch.isfinite(loss):
                print("non-finite loss, skipping batch")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            running += float(loss.detach())
            if step % 20 == 0:
                pbar.set_postfix(
                    loss=f"{running / (step + 1):.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )
        train_loss = running / max(1, len(batches))
        val_loss, val_cer = evaluate(model, val_rows, device)
        elapsed = (time.time() - t0) / 60
        print(
            f"epoch {epoch + 1}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_cer={val_cer:.3f} ({elapsed:.1f} min)"
        )
        ckpt_extra = {
            "epoch": epoch,
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "best_val": min(best_val, val_loss),
            "val_cer": val_cer,
        }
        save_checkpoint(last_path, model, ckpt_extra)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(best_path, model, {**ckpt_extra, "best_val": best_val})
            print(f"saved best -> {best_path}")

    print("done")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train the char CTC model")
    parser.add_argument("--manifest", default="data/tts/manifest.jsonl")
    parser.add_argument("--feat-dir", default="data/feats")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-frames", type=int, default=12000)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--init", default=None, help="checkpoint to initialize weights from")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=None, help="LR warmup steps")
    args = parser.parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
