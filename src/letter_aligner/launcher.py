"""Desktop launcher for Letter Aligner (standalone Windows / Linux builds).

One click starts the local server, installs/updates the PulseSync addon when
PulseSync is present and opens the web UI in the default browser.  The
launcher is also used from source (``python -m letter_aligner.launcher``) by
packaging tests and by the Linux installer.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_PORT = 8765


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Read-only bundle directory: web/, checkpoints/, pulse-addon/, bin/."""
    env = os.environ.get("LETTER_RESOURCE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if _frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parents[2]


def _bin_dirs(root: Path) -> list[Path]:
    exe_dir = Path(sys.executable).resolve().parent
    dirs = [
        exe_dir / "bin",
        root / "bin",
        exe_dir / "_internal" / "bin",
        root / "_internal" / "bin",
    ]
    seen: list[Path] = []
    for path in dirs:
        if path not in seen:
            seen.append(path)
    return seen


def prepare_environment(root: Path) -> None:
    """Point the server at bundled model/ffmpeg and keep PATH usable."""
    os.environ.setdefault("LETTER_RESOURCE_DIR", str(root))
    for path in _bin_dirs(root):
        if path.is_dir():
            entries = os.environ.get("PATH", "").split(os.pathsep)
            if str(path) not in entries:
                os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")
            break

    if not os.environ.get("LETTER_FFMPEG"):
        exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        for path in _bin_dirs(root):
            candidate = path / exe
            if candidate.is_file():
                os.environ["LETTER_FFMPEG"] = str(candidate)
                break

    if not os.environ.get("LETTER_MODEL"):
        for name in ("gpu_base.pt", "base.pt", "last.pt"):
            candidate = root / "checkpoints" / name
            if candidate.is_file():
                os.environ["LETTER_MODEL"] = str(candidate)
                break


def parse_port(default: int = DEFAULT_PORT) -> int:
    raw = os.environ.get("LETTER_PORT", "").strip()
    if not raw:
        return default
    try:
        port = int(raw)
    except ValueError:
        return default
    return port if 1 <= port <= 65535 else default


def base_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def fetch_status(port: int, timeout: float = 1.5) -> dict | None:
    try:
        with urllib.request.urlopen(f"{base_url(port)}/api/status", timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None
    if isinstance(data, dict) and "model_exists" in data and "cache" in data:
        return data
    return None


def port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _pulsesync_running() -> bool:
    if os.name == "nt":
        try:
            kwargs: dict = {}
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            out = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq PulseSync.exe", "/NH"],
                capture_output=True, text=True, timeout=6, **kwargs,
            ).stdout.lower()
            return "pulsesync.exe" in out
        except Exception:
            return False
    try:
        result = subprocess.run(
            ["pgrep", "-x", "pulsesync"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


def _addon_module():
    scripts = resource_root() / "scripts"
    if scripts.is_dir() and str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import install_pulse_addon

    return install_pulse_addon


def install_addon(root: Path, *, enable: bool = True) -> str:
    """Copy the bundled addon into PulseSync and enable it when possible.

    Returns one of: ``disabled``, ``no-source``, ``no-pulsesync``,
    ``enabled``, ``synced-running``, ``synced``, ``error:<text>``.
    """
    source = root / "pulse-addon"
    if not (source / "metadata.json").is_file():
        return "no-source"
    try:
        addon = _addon_module()
    except Exception as exc:  # noqa: BLE001
        return f"error:{exc}"

    config = addon.default_config_dir()
    if not config.is_dir():
        return "no-pulsesync"

    try:
        addon.install_files(source, config / "addons" / addon.ADDON_DIR_NAME)
    except Exception as exc:  # noqa: BLE001
        return f"error:{exc}"
    if not enable:
        return "synced"

    settings = config / "pulsesync_settings.json"
    if addon.is_enabled(settings, addon.ADDON_DIR_NAME):
        return "enabled"
    if _pulsesync_running():
        # PulseSync keeps its settings in memory and writes them on exit, so
        # writing addons.scripts while it is open would be overwritten.
        return "synced-running"
    try:
        addon.enable_addon(settings, addon.ADDON_DIR_NAME)
    except Exception as exc:  # noqa: BLE001
        return f"error:{exc}"
    return "enabled"


def describe_addon(state: str) -> str:
    return {
        "disabled": "установка аддона отключена (--no-addon)",
        "no-source": "в сборке нет папки pulse-addon",
        "no-pulsesync": "PulseSync не найден — аддон не устанавливался",
        "enabled": "аддон «Свои тексты» установлен и включён в PulseSync",
        "synced-running": (
            "файлы аддона «Свои тексты» обновлены; PulseSync сейчас запущен, "
            "поэтому для включения закройте его и запустите Letter Aligner ещё раз"
        ),
        "synced": "файлы аддона «Свои тексты» обновлены",
    }.get(state, f"не удалось установить аддон: {state.removeprefix('error:')}")


def _open_browser_when_ready(port: int, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if fetch_status(port, timeout=1.0) is not None:
            try:
                webbrowser.open(base_url(port))
            except Exception:
                pass
            return
        time.sleep(0.4)


def _version() -> str:
    env = os.environ.get("LETTER_VERSION", "").strip()
    if env:
        return env
    try:
        from importlib.metadata import version

        return version("letter-aligner")
    except Exception:
        return "dev"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="letter-aligner",
        description="Letter Aligner: локальный сервер побуквенной синхронизации текста.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="адрес сервера (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=parse_port(), help=f"порт (по умолчанию {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    parser.add_argument("--no-addon", action="store_true", help="не устанавливать аддон PulseSync")
    parser.add_argument("--install-addon", action="store_true", help="установить/обновить аддон и выйти")
    parser.add_argument("--version", action="store_true", help="показать версию и выйти")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    if args.version:
        print(f"Letter Aligner {_version()}")
        return 0

    root = resource_root()
    prepare_environment(root)

    if args.install_addon:
        state = install_addon(root, enable=not args.no_addon)
        print(describe_addon(state))
        return 1 if state.startswith("error:") else 0

    if not (1 <= args.port <= 65535):
        print(f"Ошибка: порт вне диапазона 1..65535: {args.port}", file=sys.stderr)
        return 2

    url = base_url(args.port)
    if fetch_status(args.port) is not None:
        print(f"Letter Aligner уже запущен: {url}")
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        return 0
    if port_in_use(args.port):
        print(
            f"Ошибка: порт {args.port} занят другой программой. "
            f"Запустите с другим портом: letter-aligner --port {args.port + 1}",
            file=sys.stderr,
        )
        return 2

    state = "disabled" if args.no_addon else install_addon(root, enable=True)
    print(f"PulseSync: {describe_addon(state)}")

    # server.py is bundled as a module in PyInstaller builds and lives in the
    # repository root in source runs.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import uvicorn

    import server

    print()
    print("  Letter Aligner")
    print(f"  Демо в браузере: {url}")
    print("  Сервер работает, пока открыто это окно. Закройте окно, чтобы остановить.")
    print()

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready, args=(args.port,), daemon=True
        ).start()

    uvicorn.run(
        server.app,
        host=args.host,
        port=args.port,
        log_level="info",
        loop="asyncio",
        http="h11",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
