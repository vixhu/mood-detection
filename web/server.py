"""Small local API: one image in, face moods out."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mood.detector import MoodDetector

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(detector: MoodDetector) -> FastAPI:
    app = FastAPI(title="Mood detection", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/api/detect")
    async def detect(frame: UploadFile = File(...)) -> dict:
        raw = await frame.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image.")
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Could not read that image.")
        started = time.perf_counter()
        faces = detector.detect(image)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return {
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "inference_ms": round(elapsed_ms, 1),
            "faces": [face.to_dict() for face in faces],
        }

    return app
