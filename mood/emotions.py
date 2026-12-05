"""FER+ emotion labels, in the order the model emits them.

The ONNX FER+ network returns eight scores:
neutral, happiness, surprise, sadness, anger, disgust, fear, contempt.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Emotion:
    key: str
    label: str
    bgr: tuple[int, int, int]

    @property
    def hex(self) -> str:
        blue, green, red = self.bgr
        return f"#{red:02x}{green:02x}{blue:02x}"


# Index matches the FER+ output table from the ONNX Model Zoo.
EMOTIONS: tuple[Emotion, ...] = (
    Emotion("neutral", "Neutral", (196, 190, 176)),
    Emotion("happiness", "Happy", (110, 196, 132)),
    Emotion("surprise", "Surprised", (70, 200, 240)),
    Emotion("sadness", "Sad", (220, 150, 90)),
    Emotion("anger", "Angry", (80, 80, 220)),
    Emotion("disgust", "Disgusted", (50, 150, 170)),
    Emotion("fear", "Afraid", (196, 110, 186)),
    Emotion("contempt", "Contempt", (160, 140, 210)),
)

EMOTIONS_BY_KEY = {emotion.key: emotion for emotion in EMOTIONS}


def headline(label: str, confidence: float) -> str:
    """Soften the wording when the model is not confident."""
    if confidence < 0.45:
        return f"Maybe {label.lower()}"
    return label
