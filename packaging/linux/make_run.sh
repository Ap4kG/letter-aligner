#!/usr/bin/env bash
# Build the self-extracting Linux installer from a PyInstaller onedir bundle.
# Usage: make_run.sh <bundle-dir> <version> <output.run>
set -euo pipefail

BUNDLE="${1:?bundle dir}"
VERSION="${2:?version}"
OUT="${3:?output file}"

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
HEADER="$HERE/installer-header.sh"

[ -x "$BUNDLE/letter-aligner" ] || { echo "no executable in $BUNDLE" >&2; exit 1; }
[ -f "$HEADER" ] || { echo "missing $HEADER" >&2; exit 1; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/letter-aligner-run.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/stage" "$(dirname "$OUT")"
cp -a "$BUNDLE" "$TMP/stage/letter-aligner"
tar -C "$TMP/stage" -cJf "$TMP/payload.tar.xz" letter-aligner

sed "s/__APP_VERSION__/${VERSION}/g" "$HEADER" > "$OUT"
cat "$TMP/payload.tar.xz" >> "$OUT"
chmod +x "$OUT"
echo "built $OUT ($(du -h "$OUT" | cut -f1))"
