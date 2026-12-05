"""Detect faces with YuNet and score their expression with FER+."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

from mood.emotions import EMOTIONS, headline
from mood.models import ModelFiles


@dataclass
class FaceMood:
    x: int
    y: int
    w: int
    h: int
    mood: str
    label: str
    headline: str
    confidence: float
    color: str
    bgr: tuple[int, int, int]
    scores: list[dict]

    def to_dict(self) -> dict:
        return {
            "box": [self.x, self.y, self.w, self.h],
            "mood": self.mood,
            "label": self.label,
            "headline": self.headline,
            "confidence": round(self.confidence, 4),
            "color": self.color,
            "scores": self.scores,
        }


class MoodDetector:
    """Find every face in a BGR frame and estimate one of eight moods."""

    def __init__(
        self,
        files: ModelFiles,
        score_threshold: float = 0.75,
        margin: float = 0.25,
    ) -> None:
        self.margin = margin
        self.face_detector = cv2.FaceDetectorYN.create(
            str(files.yunet),
            "",
            (320, 320),
            score_threshold,
            0.3,
            5000,
        )
        self.session = ort.InferenceSession(
            str(files.emotion),
            providers=["CPUExecutionProvider"],
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self._want_uint8 = "uint8" in model_input.type
        shape = model_input.shape
        self._fixed_batch = shape[0] == 1
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> list[FaceMood]:
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        height, width = frame.shape[:2]
        infer, scale = downscale(frame, max_width=1280)
        infer_height, infer_width = infer.shape[:2]
        if (infer_width, infer_height) != self._input_size:
            self.face_detector.setInputSize((infer_width, infer_height))
            self._input_size = (infer_width, infer_height)

        detected = self.face_detector.detect(infer)
        faces = detected[1] if isinstance(detected, tuple) else detected
        if faces is None or len(faces) == 0:
            return []

        crops: list[np.ndarray] = []
        boxes: list[tuple[int, int, int, int]] = []
        for face in faces:
            raw_x, raw_y, raw_w, raw_h = (float(value) for value in face[:4])
            x = int(round(raw_x / scale))
            y = int(round(raw_y / scale))
            w = int(round(raw_w / scale))
            h = int(round(raw_h / scale))
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            w = max(1, min(w, width - x))
            h = max(1, min(h, height - y))
            bounds = square_crop_bounds(x, y, w, h, width, height, self.margin)
            if bounds is None:
                continue
            left, top, right, bottom = bounds
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            crops.append(preprocess_face(crop, uint8=self._want_uint8))
            boxes.append((x, y, w, h))

        if not crops:
            return []

        probabilities = self._score_crops(crops)
        results = [
            face_from_probabilities(x, y, w, h, probs)
            for (x, y, w, h), probs in zip(boxes, probabilities)
        ]
        results.sort(key=lambda item: item.w * item.h, reverse=True)
        return results

    def _score_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        if not self._fixed_batch and len(crops) > 1:
            try:
                return to_probabilities(self._run(np.concatenate(crops, axis=0)))
            except Exception:
                pass
        rows = [self._run(crop) for crop in crops]
        stacked = np.concatenate([np.reshape(row, (1, -1)) for row in rows], axis=0)
        return to_probabilities(stacked)

    def _run(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: tensor})[0]


def downscale(frame: np.ndarray, max_width: int = 1280) -> tuple[np.ndarray, float]:
    """Shrink wide frames before face detection. Emotion crops stay full size."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame, 1.0
    scale = max_width / float(width)
    resized = cv2.resize(
        frame,
        (max_width, max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def square_crop_bounds(
    x: int,
    y: int,
    w: int,
    h: int,
    frame_w: int,
    frame_h: int,
    margin: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """Square around the face, padded, then shifted so it stays inside the frame."""
    if w <= 1 or h <= 1:
        return None
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    side = max(w, h) * (1.0 + margin)
    left = center_x - side / 2.0
    top = center_y - side / 2.0
    right = left + side
    bottom = top + side

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > frame_w:
        left -= right - frame_w
        right = frame_w
    if bottom > frame_h:
        top -= bottom - frame_h
        bottom = frame_h

    left = max(0.0, left)
    top = max(0.0, top)
    right = min(float(frame_w), right)
    bottom = min(float(frame_h), bottom)
    if right - left < 24 or bottom - top < 24:
        return None
    return int(left), int(top), int(round(right)), int(round(bottom))


def preprocess_face(bgr: np.ndarray, uint8: bool = False) -> np.ndarray:
    """FER+ input: one 64x64 grayscale face, shape (1, 1, 64, 64), pixels 0-255."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    tensor = small.astype(np.uint8 if uint8 else np.float32)
    return tensor.reshape(1, 1, 64, 64)


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores.astype(np.float64) - np.max(scores)
    exp = np.exp(shifted)
    total = np.sum(exp)
    if total == 0:
        return np.full_like(shifted, 1.0 / shifted.size)
    return exp / total


def to_probabilities(raw: np.ndarray) -> np.ndarray:
    """Accept logits or an existing probability row and return shape (N, 8)."""
    scores = np.array(raw, dtype=np.float64)
    scores = np.squeeze(scores)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    else:
        scores = scores.reshape(scores.shape[0], -1)
    if scores.shape[1] != len(EMOTIONS):
        raise RuntimeError(
            f"Emotion model returned {scores.shape[1]} values, expected {len(EMOTIONS)}."
        )
    rows = []
    for row in scores:
        if np.all(np.isfinite(row)) and np.all(row >= -1e-6) and abs(float(row.sum()) - 1.0) < 0.08:
            total = float(row.sum()) or 1.0
            rows.append(row / total)
        else:
            rows.append(softmax(row))
    return np.stack(rows)


def face_from_probabilities(
    x: int,
    y: int,
    w: int,
    h: int,
    probabilities: np.ndarray,
) -> FaceMood:
    order = np.argsort(probabilities)[::-1]
    scores = []
    for index in order:
        emotion = EMOTIONS[int(index)]
        scores.append(
            {
                "mood": emotion.key,
                "label": emotion.label,
                "score": round(float(probabilities[index]), 4),
                "color": emotion.hex,
            }
        )
    top = EMOTIONS[int(order[0])]
    confidence = float(probabilities[int(order[0])])
    return FaceMood(
        x=x,
        y=y,
        w=w,
        h=h,
        mood=top.key,
        label=top.label,
        headline=headline(top.label, confidence),
        confidence=confidence,
        color=top.hex,
        bgr=top.bgr,
        scores=scores,
    )
