"""Locate the face and emotion networks, downloading them on first use."""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

YUNET_NAME = "face_detection_yunet_2023mar.onnx"
EMOTION_NAME = "emotion-ferplus-8.onnx"

YUNET_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
)
EMOTION_URLS = (
    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    "https://github.com/onnx/models/raw/main/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
)

_USER_AGENT = "mood-detection/1.0"


@dataclass(frozen=True)
class ModelFiles:
    yunet: Path
    emotion: Path


def ensure_models(directory: Path | None = None) -> ModelFiles:
    """Return local model paths, downloading any file that is missing."""
    folder = directory or MODELS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    yunet = _ensure(folder / YUNET_NAME, YUNET_URLS, min_bytes=100_000)
    emotion = _ensure(folder / EMOTION_NAME, EMOTION_URLS, min_bytes=1_000_000)
    return ModelFiles(yunet=yunet, emotion=emotion)


def _ensure(path: Path, urls: tuple[str, ...], min_bytes: int) -> Path:
    if _valid_onnx(path, min_bytes):
        return path
    if path.exists():
        path.unlink()
    errors: list[str] = []
    for url in urls:
        print(f"Downloading {path.name}...")
        try:
            _download(url, path)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url} ({exc})")
            if path.exists():
                path.unlink()
            continue
        if _valid_onnx(path, min_bytes):
            print(f"Saved {path} ({path.stat().st_size // 1024} KB)")
            return path
        errors.append(f"{url} (file was incomplete or not an ONNX model)")
        path.unlink(missing_ok=True)
    joined = "\n".join(f"  - {error}" for error in errors)
    raise RuntimeError(
        f"Could not download {path.name}. Place the ONNX file at {path} yourself.\n{joined}"
    )


def _valid_onnx(path: Path, min_bytes: int) -> bool:
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    head = path.read_bytes()[:120]
    # GitHub sometimes returns a Git LFS pointer instead of the model.
    if b"git-lfs" in head or head.startswith(b"version https://git-lfs"):
        return False
    return True


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
