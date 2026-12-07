"""Download the Piper voices used by the TTS dataset generator."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

VOICES = [
    "ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium",
    "ru/ru_RU/irina/medium/ru_RU-irina-medium",
    "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium",
    "en/en_US/lessac/medium/en_US-lessac-medium",
    "en/en_US/amy/medium/en_US-amy-medium",
    "en/en_GB/alan/medium/en_GB-alan-medium",
]
BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
OUT = Path(__file__).resolve().parent.parent / "data" / "voices"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"exists: {dest.name}")
        return
    print(f"downloading: {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for voice in VOICES:
        name = Path(voice).name
        for suffix in (".onnx", ".onnx.json"):
            download(f"{BASE}/{voice}{suffix}", OUT / f"{name}{suffix}")
    print("done")


if __name__ == "__main__":
    sys.exit(main())
