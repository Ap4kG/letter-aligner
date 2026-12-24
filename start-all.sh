#!/usr/bin/env bash
# Всё одной командой (Linux): окружение Python, аддон «Свои тексты» в PulseSync,
# сервер letter-aligner и запуск PulseSync (+ Яндекс Музыка).
#
# Идемпотентно: повторный запуск ничего не ломает и переиспользует уже
# запущенные сервер / PulseSync / Яндекс Музыку.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")"
ROOT="$PWD"

PORT=8765
NO_PULSE=0
NO_SERVER=0
NO_ADDON=0
NO_MUSIC=0
RESTART_PULSE=0
URL_OPEN=0

usage() {
    cat <<'EOF'
Использование: ./start-all.sh [опции]

Опции:
  --port N         порт сервера выравнивания (по умолчанию 8765)
  --no-pulse       не запускать PulseSync (сервер всё равно работает)
  --no-server      не запускать сервер выравнивания
  --no-addon       не трогать аддон «Свои тексты» в PulseSync
  --no-music       не запускать Яндекс Музыку
  --restart-pulse  перезапустить запущенный PulseSync, если аддон ещё не включён
  -h, --help       эта справка

Переменные окружения:
  LETTER_PORT, LETTER_UPLOAD_TTL_HOURS (по умолчанию 24),
  LETTER_CACHE_SIZE (8), LETTER_CACHE_MAX_MB (256), LETTER_MODEL.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --port)
            [ $# -ge 2 ] || { echo "Ошибка: --port требует номер порта." >&2; exit 2; }
            PORT="$2"; shift 2 ;;
        --port=*) PORT="${1#*=}"; shift ;;
        --no-pulse) NO_PULSE=1; shift ;;
        --no-server) NO_SERVER=1; shift ;;
        --no-addon) NO_ADDON=1; shift ;;
        --no-music) NO_MUSIC=1; shift ;;
        --restart-pulse) RESTART_PULSE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$PORT" in
    ''|*[!0-9]*) echo "Ошибка: порт должен быть числом: $PORT" >&2; exit 2 ;;
esac
if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
    echo "Ошибка: порт вне диапазона 1..65535: $PORT" >&2
    exit 2
fi
if [ "$PORT" != 8765 ]; then
    echo "Внимание: аддон «Свои тексты» по умолчанию обращается к http://127.0.0.1:8765."
    echo "Для другого порта поправьте neuralAlignUrl в настройках аддона (и allowedUrls в metadata.json)."
fi

mkdir -p data/logs

# ---------------------------------------------------------------------------
# 1. Python-окружение
# ---------------------------------------------------------------------------
echo "== 1/4. Python-окружение =="
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import torch, fastapi, uvicorn, letter_aligner" >/dev/null 2>&1; then
    echo "Создаю .venv и ставлю зависимости (нужен интернет; это разовая операция)..."
    ./setup-linux.sh
fi
PY="$ROOT/.venv/bin/python"
if ! "$PY" -c "import torch, fastapi, uvicorn, letter_aligner" >/dev/null 2>&1; then
    echo "Ошибка: окружение .venv не готово. Запустите ./setup-linux.sh и повторите." >&2
    exit 1
fi
echo "Окружение готово: $("$PY" --version 2>&1)"

# ---------------------------------------------------------------------------
# 2. Аддон «Свои тексты» в PulseSync
# ---------------------------------------------------------------------------
echo "== 2/4. Аддон «Свои тексты» в PulseSync =="
PULSE_CONFIG="${PULSESYNC_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/PulseSync}"
# Проверка по имени процесса без зомби (pgrep учитывает и defunct-процессы).
proc_running() {
    ps -eo stat=,comm= | awk -v n="$1" '$2 == n && $1 !~ /^Z/ { found = 1 } END { exit !found }'
}
pulse_running() { proc_running pulsesync; }
music_running() { proc_running yandexmusic; }

stop_pulse() {
    pkill -TERM -x pulsesync 2>/dev/null || true
    for _ in $(seq 1 50); do
        pulse_running || return 0
        sleep 0.2
    done
    return 1
}

stop_music() {
    pkill -TERM -x yandexmusic 2>/dev/null || true
    for _ in $(seq 1 15); do
        music_running || return 0
        sleep 0.2
    done
    pkill -KILL -x yandexmusic 2>/dev/null || true
    for _ in $(seq 1 10); do
        music_running || return 0
        sleep 0.2
    done
    return 1
}

if [ "$NO_ADDON" = 1 ]; then
    echo "Пропускаю (--no-addon)."
elif [ ! -d "$PULSE_CONFIG" ]; then
    echo "PulseSync не найден ($PULSE_CONFIG отсутствует) — установку аддона пропускаю."
    echo "Установите PulseSync и запустите ./start-all.sh ещё раз."
elif ! pulse_running; then
    "$PY" scripts/install_pulse_addon.py
else
    # PulseSync уже открыт.  Файлы аддона он подхватывает на лету, а вот
    # настройки (addons.scripts) правим только при закрытом PulseSync.
    "$PY" scripts/install_pulse_addon.py --no-enable
    if "$PY" scripts/install_pulse_addon.py --check >/dev/null 2>&1; then
        echo "Аддон установлен и включён."
    elif [ "$RESTART_PULSE" = 1 ]; then
        echo "Перезапускаю PulseSync, чтобы включить аддон..."
        if stop_pulse; then
            if "$PY" scripts/install_pulse_addon.py; then
                RESTARTED_PULSE=1
            else
                echo "Ошибка установки аддона — перезапущу PulseSync как есть." >&2
                RESTARTED_PULSE=1
            fi
        else
            echo "Внимание: PulseSync не закрылся за 10 с — настройки не трогаю." >&2
            echo "Закройте его вручную и запустите ./start-all.sh снова." >&2
        fi
    else
        echo "Внимание: PulseSync запущен, но аддон ещё не включён в его настройках."
        echo "Закройте PulseSync и запустите ./start-all.sh снова (или с --restart-pulse)."
    fi
fi

# ---------------------------------------------------------------------------
# 3. Сервер выравнивания
# ---------------------------------------------------------------------------
echo "== 3/4. Сервер выравнивания =="
BASE_URL="http://127.0.0.1:${PORT}"
http_get() {
    "$PY" - "$1" <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=3) as resp:
        sys.stdout.write(resp.read().decode("utf-8", "replace"))
except Exception:
    sys.exit(1)
PY
}
server_ready() { http_get "$BASE_URL/api/status" >/dev/null 2>&1; }

if [ "$NO_SERVER" = 1 ]; then
    echo "Пропускаю (--no-server)."
elif server_ready; then
    echo "Сервер уже запущен: $BASE_URL"
else
    SERVER_LOG="$ROOT/data/logs/server.log"
    echo "Запускаю сервер на порту $PORT (лог: data/logs/server.log)..."
    nohup ./start-server.sh --port "$PORT" >>"$SERVER_LOG" 2>&1 < /dev/null &
    SERVER_PID=$!
    SERVER_UP=0
    for _ in $(seq 1 160); do
        if server_ready; then SERVER_UP=1; break; fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
        sleep 0.5
    done
    if [ "$SERVER_UP" != 1 ]; then
        echo "Ошибка: сервер не поднялся на $BASE_URL." >&2
        if [ -f "$SERVER_LOG" ]; then
            echo "--- последние строки $SERVER_LOG ---" >&2
            tail -n 20 "$SERVER_LOG" >&2 || true
        fi
        exit 1
    fi
    STATUS="$(http_get "$BASE_URL/api/status" || true)"
    echo "Сервер готов: $BASE_URL"
    "$PY" - "$STATUS" <<'PY' || true
import json, sys
try:
    s = json.loads(sys.argv[1])
except Exception:
    sys.exit(0)
print("  модель:", s.get("model"))
print("  модель на диске:", "да" if s.get("model_exists") else "НЕТ")
print("  кэш аудио:", "вкл, до %s треков / %d МБ" % (
    s.get("cache", {}).get("max_entries"),
    s.get("cache", {}).get("max_bytes", 0) // (1024 * 1024),
) if s.get("cache", {}).get("enabled") else "выкл")
print("  автоочистка загрузок:", ("через %g ч" % s["upload_ttl_hours"]) if s.get("upload_ttl_hours") else "выкл")
PY
fi

# ---------------------------------------------------------------------------
# 4. PulseSync и Яндекс Музыка
# ---------------------------------------------------------------------------
echo "== 4/4. PulseSync =="
if [ "$NO_PULSE" = 1 ]; then
    echo "PulseSync не запускаю (--no-pulse)."
    echo "Готово. Сервер: $BASE_URL (демо: откройте $BASE_URL в браузере)"
    exit 0
fi

PULSE_BIN=""
if [ -x "$HOME/.local/bin/pulsesync" ]; then
    PULSE_BIN="$HOME/.local/bin/pulsesync"
elif command -v pulsesync >/dev/null 2>&1; then
    PULSE_BIN="$(command -v pulsesync)"
fi
HAS_DISPLAY=0
if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
    HAS_DISPLAY=1
fi

PULSE_LAUNCHED=0
if pulse_running; then
    echo "PulseSync уже запущен."
elif [ -z "$PULSE_BIN" ]; then
    echo "PulseSync не найден — пропускаю запуск (сервер работает: $BASE_URL)."
elif [ "$HAS_DISPLAY" != 1 ]; then
    echo "Нет графического дисплея — PulseSync не запускаю. Сервер работает: $BASE_URL"
elif [ "${RESTARTED_PULSE:-0}" = 1 ]; then
    echo "PulseSync перезапущен для включения аддона."
    nohup "$PULSE_BIN" >>"$ROOT/data/logs/pulsesync-launch.log" 2>&1 < /dev/null &
    for _ in $(seq 1 20); do
        pulse_running && break
        sleep 0.5
    done
    if pulse_running; then
        PULSE_LAUNCHED=1
    else
        echo "Внимание: PulseSync не появился в процессах, смотрите data/logs/pulsesync-launch.log" >&2
    fi
else
    echo "Запускаю PulseSync (лог: data/logs/pulsesync-launch.log)..."
    nohup "$PULSE_BIN" >>"$ROOT/data/logs/pulsesync-launch.log" 2>&1 < /dev/null &
    for _ in $(seq 1 30); do
        pulse_running && break
        sleep 0.5
    done
    if pulse_running; then
        echo "PulseSync запущен."
        PULSE_LAUNCHED=1
    else
        echo "Внимание: PulseSync не запустился, смотрите data/logs/pulsesync-launch.log" >&2
    fi
fi

if [ "$NO_MUSIC" = 1 ]; then
    :
else
    MUSIC_BIN=""
    if [ -x /usr/bin/yandex-music ]; then
        MUSIC_BIN=/usr/bin/yandex-music
    elif command -v yandex-music >/dev/null 2>&1; then
        MUSIC_BIN="$(command -v yandex-music)"
    fi
    if [ "$HAS_DISPLAY" != 1 ] || [ -z "$MUSIC_BIN" ]; then
        :
    else
        if music_running; then
            if [ "$PULSE_LAUNCHED" = 1 ]; then
                # PulseSync подключается к уже запущенной Яндекс Музыке
                # ненадёжно: перезапускаем её, чтобы аддон точно применился.
                echo "Перезапускаю Яндекс Музыку, чтобы PulseSync подключил аддон..."
                stop_music || true
                sleep 1
            else
                echo "Яндекс Музыка уже запущена."
            fi
        fi
        if ! music_running; then
            MUSIC_LOG="$ROOT/data/logs/yandex-music-launch.log"
            MUSIC_LOG_LINES=0
            [ -f "$MUSIC_LOG" ] && MUSIC_LOG_LINES=$(wc -l < "$MUSIC_LOG")
            # Небольшая пауза, чтобы PulseSync успел подняться до подключения плеера.
            sleep 3
            nohup "$MUSIC_BIN" >>"$MUSIC_LOG" 2>&1 < /dev/null &
            for _ in $(seq 1 24); do
                music_running && break
                sleep 0.5
            done
            if music_running; then
                echo "Яндекс Музыка запущена, жду подключения аддона..."
                MUSIC_ADDON_OK=0
                for _ in $(seq 1 40); do
                    # без grep -q: при pipefail ранний выход grep даёт SIGPIPE у tail
                    if tail -n +$((MUSIC_LOG_LINES + 1)) "$MUSIC_LOG" 2>/dev/null \
                        | grep -a "Applying script: Свои тексты" >/dev/null 2>&1; then
                        MUSIC_ADDON_OK=1
                        break
                    fi
                    sleep 0.5
                done
                if [ "$MUSIC_ADDON_OK" = 1 ]; then
                    echo "Аддон «Свои тексты» применён в Яндекс Музыке."
                else
                    echo "Внимание: в логе Яндекс Музыки пока нет «Applying script: Свои тексты»." >&2
                    echo "Проверьте, что аддон включён в PulseSync (Настройки → Аддоны)." >&2
                fi
            else
                echo "Яндекс Музыка пока не запустилась (лог: data/logs/yandex-music-launch.log)."
            fi
        fi
    fi
fi

echo
echo "Готово."
echo "  Демо в браузере:      $BASE_URL"
echo "  Сервер для PulseSync: $BASE_URL/api/status"
if [ "$NO_ADDON" != 1 ] && [ -d "$PULSE_CONFIG" ]; then
    if "$PY" scripts/install_pulse_addon.py --check >/dev/null 2>&1; then
        echo "  Аддон «Свои тексты»:  установлен и включён."
    else
        echo "  Аддон «Свои тексты»:  НЕ включён — см. предупреждение выше."
    fi
fi
