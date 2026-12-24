"""Command line entry point: python -m letter_aligner <command>."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _resource_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parents[2]


ROOT = _resource_root()


def default_model_path() -> str:
    """Pick the best checkpoint shipped in the repo.

    gpu_base.pt is the song-tuned base model and is much more accurate on
    singing than an early base.pt; fall back to base.pt for fresh trainings.
    """
    for base in (Path.cwd(), ROOT):
        for name in ("checkpoints/gpu_base.pt", "checkpoints/base.pt"):
            candidate = base / name
            if candidate.is_file():
                return str(candidate)
    return "checkpoints/base.pt"


def cmd_synth(args: argparse.Namespace) -> None:
    from .synth import main as synth_main

    argv = [
        "--lang", args.lang,
        "--count", str(args.count),
        "--data-dir", args.data_dir,
        "--voice-dir", args.voice_dir,
        "--workers", str(args.workers),
        "--seed", str(args.seed),
    ]
    synth_main(argv)


def cmd_train(args: argparse.Namespace) -> None:
    from .train import main as train_main

    argv = [
        "--manifest", args.manifest,
        "--feat-dir", args.feat_dir,
        "--out-dir", args.out_dir,
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--max-frames", str(args.max_frames),
        "--max-batch", str(args.max_batch),
        "--val-size", str(args.val_size),
        "--threads", str(args.threads),
        "--workers", str(args.workers),
        "--device", args.device,
    ]
    if args.fresh:
        argv.append("--fresh")
    if args.init:
        argv += ["--init", args.init]
    if args.warmup is not None:
        argv += ["--warmup", str(args.warmup)]
    train_main(argv)


def cmd_align(args: argparse.Namespace) -> None:
    import torch

    from .align import align_file
    from .model import load_checkpoint

    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text:
        raise SystemExit("provide --text or --text-file")
    if any(ch.isdigit() for ch in text):
        print("warning: digits in text are ignored; write numbers as words")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.model, device)
    result = align_file(Path(args.audio), text, model, device)
    out = Path(args.out) if args.out else Path(args.audio).with_suffix(".times.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"{args.audio}: {result['duration']:.1f}s, "
        f"confidence {result['confidence']:.3f} -> {out}"
    )


def cmd_songs(args: argparse.Namespace) -> None:
    from .songs import main as songs_main

    argv = [
        "--audio-dir", args.audio_dir,
        "--out-dir", args.out_dir,
        "--pad-before", str(args.pad_before),
        "--max-segment", str(args.max_segment),
    ]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    songs_main(argv)


def cmd_align_song(args: argparse.Namespace) -> None:
    import torch

    from .model import load_checkpoint
    from .song import align_song

    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text:
        raise SystemExit("provide --text or --text-file")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.model, device)
    result = align_song(Path(args.audio), text, model, device)
    out = Path(args.out) if args.out else Path(args.audio).with_suffix(".lines.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"{args.audio}: {result['duration']:.1f}s, "
        f"{len(result['lines'])} lines, confidence {result['confidence']:.3f} -> {out}"
    )


def cmd_eval_songs(args: argparse.Namespace) -> None:
    from .evaluate import main as eval_main

    argv = ["--manifest", args.manifest, "--model", args.model]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.audio_dir:
        argv += ["--audio-dir", args.audio_dir]
    eval_main(argv)


def _load_server_module():
    # In a PyInstaller build server.py is a bundled module, so a normal
    # import works.  Source runs load it from the repository root.
    try:
        import server as server_module

        return server_module
    except ImportError:
        pass

    import importlib.util

    candidates = [ROOT / "server.py", Path.cwd() / "server.py"]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("letter_aligner_server", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise SystemExit("server.py not found: run from the repository root")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    if args.model:
        os.environ["LETTER_MODEL"] = str(Path(args.model).resolve())
    server = _load_server_module()
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="info")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="letter_aligner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_synth = sub.add_parser("synth", help="generate TTS training data")
    p_synth.add_argument("--lang", choices=["ru", "en", "both"], default="both")
    p_synth.add_argument("--count", type=int, default=3000)
    p_synth.add_argument("--data-dir", default="data")
    p_synth.add_argument("--voice-dir", default="data/voices")
    p_synth.add_argument("--workers", type=int, default=2)
    p_synth.add_argument("--seed", type=int, default=42)
    p_synth.set_defaults(func=cmd_synth)

    p_train = sub.add_parser("train", help="train the CTC model")
    p_train.add_argument("--manifest", default="data/tts/manifest.jsonl")
    p_train.add_argument("--feat-dir", default="data/feats")
    p_train.add_argument("--out-dir", default="checkpoints")
    p_train.add_argument("--epochs", type=int, default=12)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--max-frames", type=int, default=12000)
    p_train.add_argument("--max-batch", type=int, default=32)
    p_train.add_argument("--val-size", type=int, default=200)
    p_train.add_argument("--threads", type=int, default=8)
    p_train.add_argument("--workers", type=int, default=6)
    p_train.add_argument("--fresh", action="store_true")
    p_train.add_argument("--init", default=None)
    p_train.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_train.add_argument("--warmup", type=int, default=None)
    p_train.set_defaults(func=cmd_train)

    p_songs = sub.add_parser("songs", help="build fine-tuning data from songs")
    p_songs.add_argument("--audio-dir", required=True)
    p_songs.add_argument("--out-dir", default="data/songs")
    p_songs.add_argument("--limit", type=int, default=None)
    p_songs.add_argument("--pad-before", type=float, default=0.25)
    p_songs.add_argument("--max-segment", type=float, default=12.0)
    p_songs.set_defaults(func=cmd_songs)

    p_align_song = sub.add_parser("align-song", help="align line-tagged song text")
    p_align_song.add_argument("--audio", required=True)
    p_align_song.add_argument("--text")
    p_align_song.add_argument("--text-file")
    p_align_song.add_argument("--model", default=default_model_path())
    p_align_song.add_argument("--out")
    p_align_song.set_defaults(func=cmd_align_song)

    p_eval = sub.add_parser("eval-songs", help="evaluate line timing against LRC")
    p_eval.add_argument("--manifest", default="data/songs/manifest.jsonl")
    p_eval.add_argument("--model", default=default_model_path())
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument(
        "--audio-dir",
        default=None,
        help="folder to find audio files by basename if manifest paths are from another machine",
    )
    p_eval.set_defaults(func=cmd_eval_songs)

    p_align = sub.add_parser("align", help="align text to audio")
    p_align.add_argument("--audio", required=True)
    p_align.add_argument("--text")
    p_align.add_argument("--text-file")
    p_align.add_argument("--model", default=default_model_path())
    p_align.add_argument("--out")
    p_align.set_defaults(func=cmd_align)

    p_serve = sub.add_parser("serve", help="run the demo web app")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--model", default=None, help="checkpoint path (default: auto)")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
