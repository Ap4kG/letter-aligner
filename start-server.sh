#!/usr/bin/env bash
# Start the demo web app (Linux / macOS). Extra arguments go to `serve`.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")"

if [ -x .venv/bin/python ]; then
    PY=.venv/bin/python
elif command -v uv >/dev/null 2>&1; then
    exec uv run python -m letter_aligner serve "$@"
else
    PY="${PYTHON:-python3}"
fi

if [ -z "${LETTER_MODEL:-}" ] && [ -f checkpoints/gpu_base.pt ]; then
    export LETTER_MODEL=checkpoints/gpu_base.pt
fi
exec "$PY" -m letter_aligner serve "$@"
