"""Draw face brackets and a short readout on a BGR frame."""

from __future__ import annotations

import cv2
import numpy as np

from mood.detector import FaceMood


def draw_overlay(
    frame: np.ndarray,
    faces: list[FaceMood],
    fps: float | None = None,
) -> np.ndarray:
    """Annotate `frame` in place and return it."""
    for face in faces:
        _draw_face(frame, face)
    _draw_hud(frame, faces, fps)
    return frame


def _draw_face(frame: np.ndarray, face: FaceMood) -> None:
    height, width = frame.shape[:2]
    x = int(np.clip(face.x, 0, width - 1))
    y = int(np.clip(face.y, 0, height - 1))
    w = int(np.clip(face.w, 1, width - x))
    h = int(np.clip(face.h, 1, height - y))
    color = face.bgr
    _brackets(frame, x, y, w, h, color)

    text = f"{face.headline}  {face.confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    label_top = y - text_h - baseline - 10
    if label_top < 4:
        label_top = min(height - text_h - baseline - 8, y + h + 6)
    label_left = x
    if label_left + text_w + 12 > width:
        label_left = max(4, width - text_w - 16)
    cv2.rectangle(
        frame,
        (label_left, label_top),
        (label_left + text_w + 12, label_top + text_h + baseline + 8),
        color,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (label_left + 6, label_top + text_h + 4),
        font,
        scale,
        (20, 18, 16),
        thickness,
        cv2.LINE_AA,
    )


def _brackets(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
) -> None:
    length = int(max(12, min(w, h) * 0.22))
    thickness = 2
    x2, y2 = x + w, y + h
    corners = (
        ((x, y), (x + length, y), (x, y + length)),
        ((x2, y), (x2 - length, y), (x2, y + length)),
        ((x, y2), (x + length, y2), (x, y2 - length)),
        ((x2, y2), (x2 - length, y2), (x2, y2 - length)),
    )
    for corner, horizontal, vertical in corners:
        cv2.line(frame, corner, horizontal, color, thickness, cv2.LINE_AA)
        cv2.line(frame, corner, vertical, color, thickness, cv2.LINE_AA)


def _draw_hud(frame: np.ndarray, faces: list[FaceMood], fps: float | None) -> None:
    height, width = frame.shape[:2]
    if height < 48 or width < 160:
        return
    if faces:
        primary = faces[0]
        title = primary.headline
        detail = f"{primary.confidence:.0%}  ·  {len(faces)} face{'s' if len(faces) != 1 else ''}"
    else:
        title = "No face"
        detail = "Look toward the camera"
    if fps is not None:
        detail = f"{detail}  ·  {fps:.0f} fps"

    font = cv2.FONT_HERSHEY_SIMPLEX
    (title_w, title_h), _ = cv2.getTextSize(title, font, 0.7, 2)
    (detail_w, detail_h), _ = cv2.getTextSize(detail, font, 0.45, 1)
    panel_w = min(width - 16, max(title_w, detail_w) + 28)
    panel_h = title_h + detail_h + 28
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (22, 20, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.putText(frame, title, (20, 18 + title_h), font, 0.7, (236, 230, 220), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        detail,
        (20, 26 + title_h + detail_h),
        font,
        0.45,
        (186, 176, 160),
        1,
        cv2.LINE_AA,
    )
    footer = "Q quit    S save snapshot"
    cv2.putText(frame, footer, (17, height - 15), font, 0.45, (20, 18, 16), 3, cv2.LINE_AA)
    cv2.putText(frame, footer, (16, height - 16), font, 0.45, (236, 230, 220), 1, cv2.LINE_AA)
