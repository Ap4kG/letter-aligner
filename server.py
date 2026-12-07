"""Demo web server: upload audio + lyrics, get per-letter timings."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "data" / "uploads"
WEB_DIR = BASE / "web"
MODEL_PATH = Path(os.environ.get("LETTER_MODEL", BASE / "checkpoints" / "gpu_base.pt"))
MAX_UPLOAD = 150 * 1024 * 1024

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Letter Align")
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

        from letter_aligner.model import load_checkpoint

        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"модель не найдена: {MODEL_PATH}. Сначала обучите её: "
                "python -m letter_aligner train"
            )
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model, _ = load_checkpoint(MODEL_PATH, _device)
    return _model, _device


@app.get("/api/status")
def status() -> dict:
    return {
        "model": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "loaded": _model is not None,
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
    data = await audio.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="Файл слишком большой (максимум 150 МБ).")
    if not data:
        raise HTTPException(status_code=400, detail="Пустой аудиофайл.")
    dest.write_bytes(data)

    anchors = None
    if windows:
        try:
            parsed = json.loads(windows)
            if isinstance(parsed, list) and parsed:
                anchors = parsed
        except json.JSONDecodeError:
            anchors = None

    try:
        from letter_aligner.song import align_song

        model, device = get_model()
        result = align_song(dest, text, model, device, windows=anchors)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - surface the reason to the UI
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["audio_url"] = f"/media/{uid}/audio{suffix}"
    return JSONResponse(result)


app.mount("/media", StaticFiles(directory=UPLOAD_DIR), name="media")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
