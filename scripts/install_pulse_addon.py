#!/usr/bin/env python3
"""Install the PulseSync addon "Свои тексты" and enable it.

PulseSync stores addons in ``<config>/PulseSync/addons/<dir>`` and keeps the
list of enabled script addons in its settings file
``<config>/PulseSync/pulsesync_settings.json``.  That file is encrypted by
electron-store with a static key (AES-256-CBC, PBKDF2-HMAC-SHA512).

This script is self-contained (stdlib only):
  1. copies the addon files into the PulseSync addons directory (idempotent);
  2. adds the directory name to ``addons.scripts`` in the settings file
     (decrypting and re-encrypting it, with a backup next to the original).

Run it while PulseSync is closed (``start-all.sh`` restarts PulseSync for you).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

STORE_KEY = b"pulsesync"
STORE_ITERATIONS = 10_000
STORE_ALGO = "sha512"
ADDON_DIR_NAME = "custom-lyrics"
IGNORED_NAMES = {
    ".git",
    ".gitignore",
    ".gitattributes",
    "__pycache__",
    "node_modules",
}


# ---------------------------------------------------------------------------
# Minimal AES-256-CBC (PKCS#7) — matches electron-store's encrypted format.
# ---------------------------------------------------------------------------

def _xtime(a: int) -> int:
    a <<= 1
    if a & 0x100:
        a ^= 0x11B
    return a & 0xFF


def _gmul(a: int, b: int) -> int:
    p = 0
    while b:
        if b & 1:
            p ^= a
        a = _xtime(a)
        b >>= 1
    return p


def _gf_inv(a: int) -> int:
    if a == 0:
        return 0
    result, base, exp = 1, a, 254
    while exp:
        if exp & 1:
            result = _gmul(result, base)
        base = _gmul(base, base)
        exp >>= 1
    return result


def _rotl8(x: int, s: int) -> int:
    return ((x << s) | (x >> (8 - s))) & 0xFF


def _make_sbox() -> bytes:
    out = []
    for i in range(256):
        b = _gf_inv(i)
        out.append(
            b ^ _rotl8(b, 1) ^ _rotl8(b, 2) ^ _rotl8(b, 3) ^ _rotl8(b, 4) ^ 0x63
        )
    return bytes(out)


SBOX = _make_sbox()
INV_SBOX = bytes(SBOX.index(i) for i in range(256))


def _expand_key_256(key: bytes) -> list[list[int]]:
    if len(key) != 32:
        raise ValueError("AES-256 requires a 32-byte key")
    w = [list(key[4 * i:4 * i + 4]) for i in range(8)]
    rcon = 1
    for i in range(8, 60):
        temp = w[i - 1][:]
        if i % 8 == 0:
            temp = [
                SBOX[temp[1]] ^ rcon,
                SBOX[temp[2]],
                SBOX[temp[3]],
                SBOX[temp[0]],
            ]
            rcon = _xtime(rcon)
        elif i % 8 == 4:
            temp = [SBOX[b] for b in temp]
        w.append([w[i - 8][j] ^ temp[j] for j in range(4)])
    return w


def _add_round_key(s: list[int], w: list[list[int]], rnd: int) -> None:
    for j in range(4):
        word = w[4 * rnd + j]
        base = 4 * j
        s[base] ^= word[0]
        s[base + 1] ^= word[1]
        s[base + 2] ^= word[2]
        s[base + 3] ^= word[3]


def _mix_columns(s: list[int]) -> list[int]:
    out = [0] * 16
    for c in range(4):
        i = 4 * c
        a0, a1, a2, a3 = s[i], s[i + 1], s[i + 2], s[i + 3]
        out[i] = _gmul(a0, 2) ^ _gmul(a1, 3) ^ a2 ^ a3
        out[i + 1] = a0 ^ _gmul(a1, 2) ^ _gmul(a2, 3) ^ a3
        out[i + 2] = a0 ^ a1 ^ _gmul(a2, 2) ^ _gmul(a3, 3)
        out[i + 3] = _gmul(a0, 3) ^ a1 ^ a2 ^ _gmul(a3, 2)
    return out


def _inv_mix_columns(s: list[int]) -> list[int]:
    out = [0] * 16
    for c in range(4):
        i = 4 * c
        a0, a1, a2, a3 = s[i], s[i + 1], s[i + 2], s[i + 3]
        out[i] = (
            _gmul(a0, 14) ^ _gmul(a1, 11) ^ _gmul(a2, 13) ^ _gmul(a3, 9)
        )
        out[i + 1] = (
            _gmul(a0, 9) ^ _gmul(a1, 14) ^ _gmul(a2, 11) ^ _gmul(a3, 13)
        )
        out[i + 2] = (
            _gmul(a0, 13) ^ _gmul(a1, 9) ^ _gmul(a2, 14) ^ _gmul(a3, 11)
        )
        out[i + 3] = (
            _gmul(a0, 11) ^ _gmul(a1, 13) ^ _gmul(a2, 9) ^ _gmul(a3, 14)
        )
    return out


def _shift_rows(s: list[int]) -> list[int]:
    return [
        s[0], s[5], s[10], s[15],
        s[4], s[9], s[14], s[3],
        s[8], s[13], s[2], s[7],
        s[12], s[1], s[6], s[11],
    ]


def _inv_shift_rows(s: list[int]) -> list[int]:
    return [
        s[0], s[13], s[10], s[7],
        s[4], s[1], s[14], s[11],
        s[8], s[5], s[2], s[15],
        s[12], s[9], s[6], s[3],
    ]


def _encrypt_block(block: bytes, w: list[list[int]]) -> bytes:
    s = list(block)
    _add_round_key(s, w, 0)
    for rnd in range(1, 14):
        s = [SBOX[b] for b in s]
        s = _shift_rows(s)
        s = _mix_columns(s)
        _add_round_key(s, w, rnd)
    s = [SBOX[b] for b in s]
    s = _shift_rows(s)
    _add_round_key(s, w, 14)
    return bytes(s)


def _decrypt_block(block: bytes, w: list[list[int]]) -> bytes:
    s = list(block)
    _add_round_key(s, w, 14)
    for rnd in range(13, 0, -1):
        s = _inv_shift_rows(s)
        s = [INV_SBOX[b] for b in s]
        _add_round_key(s, w, rnd)
        s = _inv_mix_columns(s)
    s = _inv_shift_rows(s)
    s = [INV_SBOX[b] for b in s]
    _add_round_key(s, w, 0)
    return bytes(s)


def encrypt_cbc(key: bytes, iv: bytes, data: bytes) -> bytes:
    if len(iv) != 16:
        raise ValueError("IV must be 16 bytes")
    w = _expand_key_256(key)
    pad = 16 - (len(data) % 16)
    data = data + bytes([pad]) * pad
    out = bytearray()
    prev = iv
    for off in range(0, len(data), 16):
        block = bytes(a ^ b for a, b in zip(data[off:off + 16], prev))
        enc = _encrypt_block(block, w)
        out.extend(enc)
        prev = enc
    return bytes(out)


def decrypt_cbc(key: bytes, iv: bytes, data: bytes) -> bytes:
    if len(iv) != 16 or len(data) == 0 or len(data) % 16:
        raise ValueError("invalid ciphertext")
    w = _expand_key_256(key)
    out = bytearray()
    prev = iv
    for off in range(0, len(data), 16):
        block = data[off:off + 16]
        dec = _decrypt_block(block, w)
        out.extend(a ^ b for a, b in zip(dec, prev))
        prev = block
    pad = out[-1]
    if pad < 1 or pad > 16 or any(b != pad for b in out[-pad:]):
        raise ValueError("invalid padding")
    return bytes(out[:-pad])


# ---------------------------------------------------------------------------
# electron-store settings helpers.
# ---------------------------------------------------------------------------

def _derive_key(iv: bytes) -> bytes:
    return hashlib.pbkdf2_hmac(STORE_ALGO, STORE_KEY, iv, STORE_ITERATIONS, 32)


def load_settings(path: Path) -> tuple[dict, bool]:
    """Return (settings, encrypted).  Handles plain JSON as a fallback."""
    raw = path.read_bytes()
    stripped = raw.lstrip()
    if stripped.startswith(b"{"):
        return json.loads(raw.decode("utf-8")), False
    if len(raw) < 17 or raw[16:17] != b":":
        raise ValueError(
            f"{path}: неизвестный формат настроек PulseSync (не JSON и не electron-store)"
        )
    iv, ct = raw[:16], raw[17:]
    plain = decrypt_cbc(_derive_key(iv), iv, ct)
    return json.loads(plain.decode("utf-8")), True


def save_settings(path: Path, data: dict, encrypted: bool = True) -> None:
    text = json.dumps(data, ensure_ascii=False, indent="\t")
    plain = text.encode("utf-8")
    if encrypted:
        iv = os.urandom(16)
        blob = iv + b":" + encrypt_cbc(_derive_key(iv), iv, plain)
    else:
        blob = plain
    mode = 0o644
    try:
        mode = path.stat().st_mode & 0o777
    except FileNotFoundError:
        pass
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def default_config_dir() -> Path:
    env = os.environ.get("PULSESYNC_CONFIG_DIR")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "PulseSync"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "PulseSync"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "PulseSync"


def default_source_dir() -> Path:
    env = os.environ.get("LETTER_ADDON_SOURCE")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "pulse-addon"


def iter_source_files(source: Path):
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source)
        if any(part in IGNORED_NAMES for part in rel.parts):
            continue
        yield rel, path


def install_files(source: Path, target: Path) -> tuple[list[str], list[str], list[str]]:
    """Sync regular files from source to target.  Returns (added, updated, removed)."""
    added: list[str] = []
    updated: list[str] = []
    removed: list[str] = []
    wanted: set[Path] = set()
    target.mkdir(parents=True, exist_ok=True)
    for rel, src in iter_source_files(source):
        wanted.add(rel)
        dst = target / rel
        data = src.read_bytes()
        old = dst.read_bytes() if dst.is_file() else None
        if old == data:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        if old is None:
            added.append(str(rel))
        else:
            updated.append(str(rel))
    for path in sorted(target.rglob("*"), reverse=True):
        if path.is_file() and path.relative_to(target) not in wanted:
            path.unlink()
            removed.append(str(path.relative_to(target)))
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return added, updated, removed


def is_enabled(settings_path: Path, directory_name: str) -> bool:
    """True if the settings file exists and lists the addon as enabled."""
    try:
        data, _ = load_settings(settings_path)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    addons = data.get("addons")
    if not isinstance(addons, dict):
        return False
    scripts = addons.get("scripts")
    return isinstance(scripts, list) and directory_name in scripts


def files_in_sync(source: Path, target: Path) -> bool:
    """True if target contains exactly the files from source (no writes)."""
    if not target.is_dir():
        return False
    wanted: set[Path] = set()
    try:
        for rel, src in iter_source_files(source):
            wanted.add(rel)
            dst = target / rel
            if not dst.is_file() or dst.read_bytes() != src.read_bytes():
                return False
        for path in target.rglob("*"):
            if path.is_file() and path.relative_to(target) not in wanted:
                return False
    except OSError:
        return False
    return True


def enable_addon(settings_path: Path, directory_name: str) -> str:
    """Make sure ``addons.scripts`` contains the addon.  Returns a status word:
    ``enabled``, ``already`` or ``created``."""
    if not settings_path.exists():
        data = {"addons": {"theme": "Default", "scripts": [directory_name]}}
        save_settings(settings_path, data, encrypted=True)
        return "created"

    data, encrypted = load_settings(settings_path)
    if not isinstance(data, dict):
        raise ValueError(f"{settings_path}: ожидался JSON-объект")
    addons = data.get("addons")
    if not isinstance(addons, dict):
        addons = {}
        data["addons"] = addons
    scripts = addons.get("scripts")
    if not isinstance(scripts, list):
        scripts = []
    if directory_name in scripts:
        return "already"

    backup = settings_path.with_name(
        settings_path.name + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
    )
    shutil.copy2(settings_path, backup)
    os.chmod(backup, 0o600)

    addons["scripts"] = [*scripts, directory_name]
    # Always write the encrypted flavour electron-store expects.
    save_settings(settings_path, data, encrypted=True)
    return "enabled"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Установить аддон «Свои тексты» в PulseSync и включить его."
    )
    parser.add_argument(
        "--source", type=Path, default=default_source_dir(),
        help="папка с файлами аддона (по умолчанию pulse-addon рядом с проектом)",
    )
    parser.add_argument(
        "--config-dir", type=Path, default=default_config_dir(),
        help="папка конфигурации PulseSync (по умолчанию ~/.config/PulseSync)",
    )
    parser.add_argument(
        "--no-enable", action="store_true",
        help="только скопировать файлы, не трогать настройки PulseSync",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="ничего не менять: проверить, что аддон установлен и включён",
    )
    args = parser.parse_args(argv)

    source: Path = args.source
    if not (source / "metadata.json").is_file():
        print(f"Ошибка: в {source} нет metadata.json аддона.", file=sys.stderr)
        return 1
    try:
        meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Ошибка: не удалось прочитать metadata.json: {exc}", file=sys.stderr)
        return 1

    config_dir: Path = args.config_dir
    addons_dir = config_dir / "addons"
    name = ADDON_DIR_NAME
    target = addons_dir / name

    if args.check:
        synced = files_in_sync(source, target)
        enabled = is_enabled(config_dir / "pulsesync_settings.json", name)
        if synced and enabled:
            print(f"Аддон «{meta.get('name', name)}» установлен и включён.")
            return 0
        if not synced and not enabled:
            print(f"Аддон «{meta.get('name', name)}» не установлен (или файлы устарели) и не включён.")
        elif not synced:
            print(f"Файлы аддона «{meta.get('name', name)}» устарели.")
        else:
            print(f"Аддон «{meta.get('name', name)}» установлен, но не включён в PulseSync.")
        return 1

    added, updated, removed = install_files(source, target)
    if added or updated or removed:
        print(
            f"Аддон «{meta.get('name', name)}» {meta.get('version', '')}: "
            f"файлов добавлено {len(added)}, обновлено {len(updated)}, удалено {len(removed)}."
        )
    else:
        print(
            f"Аддон «{meta.get('name', name)}» {meta.get('version', '')} "
            f"уже актуален: {target}"
        )

    if args.no_enable:
        return 0

    if not config_dir.is_dir():
        print(
            f"Внимание: папка {config_dir} не найдена — похоже, PulseSync ещё не запускался.\n"
            f"Аддон установлен в {target}; включите его в PulseSync → «Аддоны».",
            file=sys.stderr,
        )
        return 0

    try:
        result = enable_addon(config_dir / "pulsesync_settings.json", name)
    except Exception as exc:  # noqa: BLE001 - report and fail clearly
        print(f"Ошибка включения аддона: {exc}", file=sys.stderr)
        return 1

    if result == "already":
        print(f"Аддон уже включён в PulseSync (addons.scripts содержит {name}).")
    elif result == "created":
        print(f"Создан новый pulsesync_settings.json с включённым аддоном {name}.")
    else:
        print(
            f"Аддон включён в PulseSync (addons.scripts += {name}), "
            "резервная копия настроек сохранена рядом (*.bak-*)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
