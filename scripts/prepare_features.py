"""Precompute log-mel features for a manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from letter_aligner.dataset import prepare_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute features")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--feat-dir", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows = prepare_features(Path(args.manifest), Path(args.feat_dir), workers=args.workers)
    print(f"prepared {len(rows)} utterances")


if __name__ == "__main__":
    main()
