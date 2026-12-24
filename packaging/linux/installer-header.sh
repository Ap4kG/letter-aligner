#!/usr/bin/env bash
# Letter Aligner — self-extracting Linux installer.
# Installs a standalone bundle into ~/.local/opt/letter-aligner, adds the
# `letter-aligner` command and an application menu entry.
set -euo pipefail

APP_ID="letter-aligner"
APP_NAME="Letter Aligner"
APP_VERSION="__APP_VERSION__"

PREFIX="${LETTER_INSTALL_PREFIX:-$HOME/.local/opt/$APP_ID}"
BIN_DIR="${LETTER_BIN_DIR:-$HOME/.local/bin}"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$DATA_HOME/applications"
ICON_DIR="$DATA_HOME/icons/hicolor/512x512/apps"

DO_ADDON=1
DO_START=0

usage() {
    cat <<EOF
Установка $APP_NAME $APP_VERSION (Linux x86_64)

Использование: ./$(basename "$0") [опции]

  --prefix DIR     куда установить приложение (по умолчанию ~/.local/opt/letter-aligner)
  --no-addon       не устанавливать аддон «Свои тексты» в PulseSync
  --start          запустить Letter Aligner сразу после установки
  --help           эта справка

После установки приложение появится в меню приложений («Letter Aligner»),
а команда letter-aligner — в ~/.local/bin. Удаление:
  ~/.local/opt/letter-aligner/uninstall.sh
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)
            [ $# -ge 2 ] || { echo "Ошибка: --prefix требует путь." >&2; exit 2; }
            PREFIX="$2"; shift 2 ;;
        --prefix=*) PREFIX="${1#*=}"; shift ;;
        --no-addon) DO_ADDON=0; shift ;;
        --start) DO_START=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$PREFIX" in
    /*) ;;
    *) PREFIX="$PWD/$PREFIX" ;;
esac

if [ "$(uname -s)" != "Linux" ]; then
    echo "Ошибка: этот установщик предназначен для Linux." >&2
    exit 1
fi
if [ "$(uname -m)" != "x86_64" ]; then
    echo "Внимание: сборка рассчитана на x86_64, у вас $(uname -m)." >&2
fi
if ! command -v tar >/dev/null 2>&1 || ! command -v xz >/dev/null 2>&1; then
    echo "Ошибка: нужны tar и xz (пакет xz-utils / xz)." >&2
    exit 1
fi

echo "== $APP_NAME $APP_VERSION =="

ARCHIVE_LINE=$(awk '/^__ARCHIVE_BELOW__$/{print NR + 1; exit 0}' "$0")
if [ -z "$ARCHIVE_LINE" ]; then
    echo "Ошибка: повреждён установщик (нет архива)." >&2
    exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/letter-aligner-install.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "Распаковываю приложение..."
tail -n +"$ARCHIVE_LINE" "$0" | tar -xJf - -C "$TMP"

if [ ! -x "$TMP/$APP_ID/$APP_ID" ]; then
    echo "Ошибка: в архиве нет исполняемого файла $APP_ID." >&2
    exit 1
fi

echo "Устанавливаю в $PREFIX ..."
mkdir -p "$(dirname "$PREFIX")"
rm -rf "$PREFIX"
mkdir -p "$PREFIX"
cp -a "$TMP/$APP_ID/." "$PREFIX/"
chmod +x "$PREFIX/$APP_ID"
if [ -d "$PREFIX/_internal/bin" ]; then
    chmod +x "$PREFIX/_internal/bin/"* 2>/dev/null || true
fi

# ── Команда в PATH ────────────────────────────────────────────────────────
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/letter-aligner" <<EOF
#!/usr/bin/env bash
exec "$PREFIX/letter-aligner" "\$@"
EOF
chmod +x "$BIN_DIR/letter-aligner"

# ── Пункт меню и иконка ───────────────────────────────────────────────────
mkdir -p "$APPS_DIR" "$ICON_DIR"
ICON_SRC="$(find "$PREFIX" -path '*/icons/icon.png' -type f -print -quit 2>/dev/null || true)"
if [ -n "$ICON_SRC" ] && [ -f "$ICON_SRC" ]; then
    cp -f "$ICON_SRC" "$ICON_DIR/$APP_ID.png"
fi
cat > "$APPS_DIR/$APP_ID.desktop" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=Letter Aligner
Comment=Локальная побуквенная синхронизация текста с аудио
Exec="$PREFIX/letter-aligner"
Icon=$APP_ID
Terminal=true
Categories=AudioVideo;Audio;Utility;
StartupNotify=true
EOF
chmod 644 "$APPS_DIR/$APP_ID.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t "$DATA_HOME/icons/hicolor" >/dev/null 2>&1 || true
command -v kbuildsycoca6 >/dev/null 2>&1 && kbuildsycoca6 >/dev/null 2>&1 || true
command -v kbuildsycoca5 >/dev/null 2>&1 && kbuildsycoca5 >/dev/null 2>&1 || true

# ── Удаление ──────────────────────────────────────────────────────────────
cat > "$PREFIX/uninstall.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
rm -f "$BIN_DIR/letter-aligner" "$APPS_DIR/$APP_ID.desktop" "$ICON_DIR/$APP_ID.png"
rm -rf "$PREFIX"
echo "Letter Aligner удалён. Аддон «Свои тексты» и загруженные файлы в ~/.local/share/letter-aligner оставлены."
EOF
chmod +x "$PREFIX/uninstall.sh"

# ── Аддон PulseSync ───────────────────────────────────────────────────────
if [ "$DO_ADDON" = 1 ]; then
    "$PREFIX/letter-aligner" --install-addon || true
fi

echo
echo "Готово. $APP_NAME установлен в $PREFIX."
echo "  Запуск из меню приложений: Letter Aligner"
if case ":$PATH:" in *":$BIN_DIR:"*) true ;; *) false ;; esac; then
    echo "  Запуск из терминала:       letter-aligner"
else
    echo "  Запуск из терминала:       $BIN_DIR/letter-aligner"
    echo "  (добавьте $BIN_DIR в PATH, если ещё не добавлен)"
fi
echo "  Удаление:                  $PREFIX/uninstall.sh"
echo

if [ "$DO_START" = 1 ]; then
    exec "$PREFIX/letter-aligner"
fi

exit 0
__ARCHIVE_BELOW__
