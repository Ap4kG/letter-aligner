#!/usr/bin/env bash
# Create .venv and install the project on Linux / macOS.
# Default: CPU-only torch wheel (much smaller). Pass --cuda for the default
# CUDA-enabled torch build.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")"

PY="${PYTHON:-python3}"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [ "${1:-}" = "--cuda" ]; then
    .venv/bin/pip install "torch>=2.5"
else
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -e .

echo
echo "Готово. Запуск демо: ./start-server.sh"
echo "CLI: .venv/bin/python -m letter_aligner align --audio ... --text ..."
