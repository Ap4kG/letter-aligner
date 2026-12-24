"""Demo web server: upload audio + lyrics, get per-letter timings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from letter_aligner.runtime import LogProbCache, cleanup_uploads


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _resource_dir() -> Path:
    """Directory with web/, checkpoints/ and other read-only bundle files."""
    env = os.environ.get("LETTER_RESOURCE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if _frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS).resolve()
    return Path(__file__).resolve().parent


def _data_dir() -> Path:
    """Writable directory for uploads.

    Source runs keep data/ next to server.py as before.  Installed desktop
    builds use the per-user data directory so the app folder can stay
    read-only (Program Files, /opt, AppImage-style bundles) and uploads
    survive updates.
    """
    env = os.environ.get("LETTER_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if not _frozen():
        return Path(__file__).resolve().parent / "data"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "letter-aligner"


BASE = _resource_dir()
DATA_DIR = _data_dir()
UPLOAD_DIR = DATA_DIR / "uploads"
WEB_DIR = BASE / "web"
MAX_UPLOAD = 150 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

logger = logging.getLogger("uvicorn.error")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r: ожидалось число, использую %s", name, raw, default)
        return default
    if value < 0:
        return default
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r: ожидалось целое, использую %s", name, raw, default)
        return default
    if value < 0:
        return default
    return value


def _default_model_path() -> Path:
    env = os.environ.get("LETTER_MODEL")
    if env:
        return Path(env).expanduser().resolve()
    for name in ("gpu_base.pt", "base.pt", "last.pt"):
        candidate = BASE / "checkpoints" / name
        if candidate.is_file():
            return candidate
    return BASE / "checkpoints" / "base.pt"


MODEL_PATH = _default_model_path()


def _model_paths() -> list[Path]:
    raw = os.environ.get("LETTER_MODELS", "").strip()
    if not raw:
        return [MODEL_PATH]
    parts = [p.strip() for p in raw.replace(";", ",").replace(os.pathsep, ",").split(",") if p.strip()]
    return [Path(p).expanduser().resolve() for p in parts] or [MODEL_PATH]


MODEL_PATHS = _model_paths()

# Repeated /api/align calls for the same track (different text/windows, e.g.
# re-aligning after editing lyrics in PulseSync) reuse the model output.
CACHE = LogProbCache(
    _env_int("LETTER_CACHE_SIZE", 8),
    int(_env_float("LETTER_CACHE_MAX_MB", 256.0) * 1024 * 1024),
)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _upload_ttl_hours() -> float:
    """Hours to keep finished uploads; 0 disables automatic cleanup."""
    return _env_float("LETTER_UPLOAD_TTL_HOURS", 24.0)


def _run_cleanup(reason: str) -> None:
    ttl = _upload_ttl_hours()
    if ttl <= 0:
        return
    removed, freed = cleanup_uploads(UPLOAD_DIR, ttl)
    if removed:
        logger.info(
            "Очистка загрузок (%s): удалено %d, освобождено %.1f МБ "
            "(старше %.1f ч)",
            reason, removed, freed / (1024 * 1024), ttl,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _run_cleanup("старт")
    stop = threading.Event()
    interval = max(60.0, _env_float("LETTER_CLEANUP_INTERVAL_MIN", 60.0) * 60.0)

    def cleanup_loop() -> None:
        while not stop.wait(interval):
            _run_cleanup("периодически")

    thread = threading.Thread(target=cleanup_loop, name="upload-cleanup", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(title="Letter Align", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_private_network=True,
)

_model = None
_device = None


def get_model():
    global _model, _device
    if _model is None:
        import torch

        from letter_aligner.model import load_checkpoint, load_models

        missing = [p for p in MODEL_PATHS if not p.exists()]
        if missing:
            raise RuntimeError(
                f"модель не найдена: {missing[0]}. Сначала обучите её: "
                "python -m letter_aligner train"
            )
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if len(MODEL_PATHS) == 1:
            _model, _ = load_checkpoint(MODEL_PATHS[0], _device)
        else:
            _model = load_models(MODEL_PATHS, _device)
    return _model, _device


def _model_tag() -> str:
    parts = []
    for path in MODEL_PATHS:
        try:
            st = path.stat()
            parts.append(f"{path}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append(str(path))
    return "|".join(parts)


def _alignment_settings() -> dict:
    from letter_aligner.align import (
        resolve_blank_bias,
        resolve_gap_fill_sec,
        resolve_min_char_frames,
        resolve_smooth_frames,
    )

    chunk = _env_float("LETTER_CHUNK_SEC", 12.0)
    return {
        "chunk_sec": chunk,
        "chunk_overlap_sec": _env_float("LETTER_CHUNK_OVERLAP_SEC", 2.0),
        "min_char_frames": resolve_min_char_frames(),
        "smooth_frames": resolve_smooth_frames(),
        "blank_bias": resolve_blank_bias(),
        "gap_fill_sec": resolve_gap_fill_sec(),
        "tta_pitch": os.environ.get("LETTER_TTA_PITCH", "").strip(),
    }


@app.get("/api/status")
def status() -> dict:
    return {
        "model": str(MODEL_PATHS[0]),
        "models": [str(p) for p in MODEL_PATHS],
        "ensemble": len(MODEL_PATHS) > 1,
        "model_exists": all(p.exists() for p in MODEL_PATHS),
        "loaded": _model is not None,
        "cache": CACHE.stats(),
        "upload_ttl_hours": _upload_ttl_hours(),
        "alignment": _alignment_settings(),
    }


@app.post("/api/align")
async def align(
    audio: UploadFile = File(...),
    text: str = Form(...),
    windows: str | None = Form(None),
) -> JSONResponse:
    if not text.strip():
        raise HTTPException(status_code=400, detail="Вставьте текст песни.")

    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in {
        ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac",
        ".opus", ".webm", ".mp4", ".aiff", ".wma",
    }:
        suffix = ".audio"

    uid = uuid.uuid4().hex[:12]
    folder = UPLOAD_DIR / uid
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"audio{suffix}"
    keep_folder = False
    try:
        # Stream to disk in chunks instead of buffering the whole upload in
        # memory, enforcing the size limit as we go and hashing for the cache.
        hasher = hashlib.sha256()
        size = 0
        with dest.open("wb") as fh:
            while True:
                chunk = await audio.read(CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(
                        status_code=413,
                        detail="Файл слишком большой (максимум 150 МБ).",
                    )
                hasher.update(chunk)
                fh.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл.")

        anchors = None
        if windows:
            try:
                parsed = json.loads(windows)
                if isinstance(parsed, list) and parsed:
                    anchors = parsed
            except json.JSONDecodeError:
                anchors = None

        try:
            from letter_aligner.align import compute_log_probs
            from letter_aligner.song import align_song

            model, device = get_model()
            cache_key = f"{_model_tag()}:{hasher.hexdigest()}"
            features = CACHE.get(cache_key)
            if features is None:
                features = compute_log_probs(dest, model, device)
                CACHE.put(cache_key, features, int(features[0].nbytes))
            result = align_song(
                dest, text, model, device, windows=anchors, precomputed=features
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - surface the reason to the UI
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        result["audio_url"] = f"/media/{uid}/audio{suffix}"
        keep_folder = True
        return JSONResponse(result)
    finally:
        if not keep_folder:
            shutil.rmtree(folder, ignore_errors=True)


app.mount("/media", StaticFiles(directory=UPLOAD_DIR), name="media")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
