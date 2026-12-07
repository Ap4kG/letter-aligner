#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "Сначала установите зависимости: uv sync"
    exit 1
fi

export LETTER_MODEL=checkpoints/gpu_base.pt
exec .venv/bin/python -m letter_aligner serve --port "${PORT:-8765}"
