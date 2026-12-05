"""Run mood detection on a webcam, an image, a video, or in the browser.

Examples:
    python app.py
    python app.py --image photo.jpg --save outputs/photo.jpg
    python app.py --source clip.mp4 --save outputs/clip.mp4
    python app.py --web
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from mood.detector import MoodDetector
from mood.models import ensure_models
from mood.visualize import draw_overlay

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.web and args.image:
        print("Choose either --web or --image.", file=sys.stderr)
        return 2

    print("Loading models (first run downloads about 35 MB)...")
    try:
        files = ensure_models()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.download:
        print(f"Face model: {files.yunet}")
        print(f"Emotion model: {files.emotion}")
        return 0

    detector = MoodDetector(files, score_threshold=args.threshold)
    if args.web:
        return _run_web(detector, args.host, args.port)
    if args.image:
        return _run_image(detector, Path(args.image), _save_path(args.save), show=not args.no_show)
    source = args.source or "0"
    if source.isdigit():
        return _run_camera(detector, source)
    return _run_video(detector, source, _save_path(args.save), show=not args.no_show)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect facial mood from a camera, image, or video.")
    parser.add_argument("--source", help="Camera index (default 0) or a video file.")
    parser.add_argument("--image", help="Score one still image and exit.")
    parser.add_argument("--save", help="Where to write the annotated image or video.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a preview window.")
    parser.add_argument("--web", action="store_true", help="Serve the local browser app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threshold", type=float, default=0.75, help="Minimum face detection score.")
    parser.add_argument("--download", action="store_true", help="Download models and exit.")
    return parser.parse_args(argv)


def _run_web(detector: MoodDetector, host: str, port: int) -> int:
    import uvicorn

    from web.server import create_app

    print(f"Open http://{host}:{port}")
    uvicorn.run(create_app(detector), host=host, port=port, log_level="info")
    return 0


def _run_image(detector: MoodDetector, path: Path, save_path: Path | None, show: bool) -> int:
    frame = cv2.imread(str(path))
    if frame is None:
        print(f"Could not read image {path}.", file=sys.stderr)
        return 1
    faces = detector.detect(frame)
    _print_faces(faces)
    draw_overlay(frame, faces)
    destination = save_path or OUTPUTS / f"{path.stem}-mood.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), frame)
    print(f"Saved {destination}")
    if show:
        _show("Mood detection", frame)
    return 0


def _run_camera(detector: MoodDetector, source: str) -> int:
    capture = _open_capture(source)
    window = "Mood detection"
    previous = time.perf_counter()
    fps = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera stopped producing frames.", file=sys.stderr)
                return 1
            faces = detector.detect(frame)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - previous, 1e-6))
            previous = now
            draw_overlay(frame, faces, fps=fps)
            if not _show(window, frame):
                print("No display available. Re-run with --web, or with --image.", file=sys.stderr)
                return 1
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("s"):
                saved = _snapshot_path()
                cv2.imwrite(str(saved), frame)
                print(f"Saved {saved}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


def _run_video(detector: MoodDetector, source: str, save_path: Path | None, show: bool) -> int:
    capture = _open_capture(source)
    writer = None
    previous = time.perf_counter()
    fps_readout = 0.0
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            faces = detector.detect(frame)
            now = time.perf_counter()
            fps_readout = 0.9 * fps_readout + 0.1 * (1.0 / max(now - previous, 1e-6))
            previous = now
            draw_overlay(frame, faces, fps=fps_readout)
            if save_path is not None:
                if writer is None:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(save_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        source_fps,
                        (width, height),
                    )
                writer.write(frame)
            if show and not _show("Mood detection", frame):
                show = False
            if show and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
        if save_path is not None:
            print(f"Saved {save_path}")
        return 0
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def _open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        index = int(source)
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        capture = cv2.VideoCapture(index, api)
        if not capture.isOpened():
            capture = cv2.VideoCapture(index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        path = Path(source)
        if not path.is_file():
            raise SystemExit(f"Video file not found: {source}")
        capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(
            f"Could not open {source!r}. If this is a webcam, close other apps that are using it."
        )
    return capture


def _show(window: str, frame) -> bool:
    try:
        cv2.imshow(window, frame)
        return True
    except cv2.error:
        return False


def _print_faces(faces) -> None:
    if not faces:
        print("No face found.")
        return
    for index, face in enumerate(faces, start=1):
        print(f"{index}. {face.headline} ({face.confidence:.0%})")
        runners = ", ".join(f"{item['label']} {item['score']:.0%}" for item in face.scores[:3])
        print(f"   {runners}")


def _save_path(value: str | None) -> Path | None:
    if not value:
        return None
    return Path(value)


def _snapshot_path() -> Path:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return OUTPUTS / f"mood-{stamp}.jpg"


if __name__ == "__main__":
    raise SystemExit(main())
