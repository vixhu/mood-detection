"""Unit checks for cropping, probabilities, and the face pipeline."""

from __future__ import annotations

import unittest
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from mood.detector import (
    MoodDetector,
    preprocess_face,
    softmax,
    square_crop_bounds,
    to_probabilities,
)
from mood.emotions import EMOTIONS, headline
from mood.models import ensure_models
from mood.visualize import draw_overlay

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "face.jpg"
FACE_URL = "https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/lena.jpg"


class MoodMathTests(unittest.TestCase):
    def test_softmax_is_a_distribution(self) -> None:
        probs = softmax(np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(probs)), 2)

    def test_logits_and_probabilities_both_normalize(self) -> None:
        logits = to_probabilities(np.array([[0.2, 0.1, 0.0, 0.0, 3.0, 0.0, 0.0, 0.1]]))
        ready = to_probabilities(np.array([[0.1, 0.7, 0.05, 0.05, 0.025, 0.025, 0.025, 0.025]]))
        self.assertEqual(logits.shape, (1, 8))
        self.assertAlmostEqual(float(logits.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(ready[0, 1]), 0.7, places=2)
        self.assertEqual(int(np.argmax(logits[0])), 4)

    def test_square_crop_stays_inside_and_rejects_tiny_faces(self) -> None:
        left, top, right, bottom = square_crop_bounds(40, 50, 80, 90, 200, 180, margin=0.2)
        self.assertGreaterEqual(left, 0)
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(right, 200)
        self.assertLessEqual(bottom, 180)
        self.assertGreater(right - left, 80)
        self.assertIsNone(square_crop_bounds(0, 0, 8, 8, 100, 100))

    def test_preprocess_face_shape(self) -> None:
        image = np.zeros((90, 70, 3), dtype=np.uint8)
        tensor = preprocess_face(image)
        self.assertEqual(tensor.shape, (1, 1, 64, 64))
        self.assertEqual(tensor.dtype, np.float32)

    def test_uncertain_wording(self) -> None:
        self.assertEqual(headline("Happy", 0.8), "Happy")
        self.assertEqual(headline("Happy", 0.2), "Maybe happy")
        self.assertEqual(len(EMOTIONS), 8)

    def test_overlay_draws_without_changing_shape(self) -> None:
        from mood.detector import face_from_probabilities

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        face = face_from_probabilities(30, 40, 100, 120, np.array([0.05, 0.8, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02]))
        drawn = draw_overlay(frame, [face], fps=12.0)
        self.assertIs(drawn, frame)
        self.assertEqual(frame.shape, (240, 320, 3))
        self.assertGreater(int(frame.sum()), 0)


class MoodPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.files = ensure_models()
        cls.detector = MoodDetector(cls.files)

    def test_blank_frame_has_no_face(self) -> None:
        blank = np.full((480, 640, 3), 32, dtype=np.uint8)
        self.assertEqual(self.detector.detect(blank), [])

    def test_real_face_gets_one_of_eight_moods(self) -> None:
        image = _load_face_fixture()
        faces = self.detector.detect(image)
        self.assertGreaterEqual(len(faces), 1)
        self.assertIn(faces[0].mood, {emotion.key for emotion in EMOTIONS})
        self.assertAlmostEqual(sum(item["score"] for item in faces[0].scores), 1.0, places=2)
        self.assertGreater(faces[0].confidence, 0.2)


def _load_face_fixture() -> np.ndarray:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    if not FIXTURE.is_file() or FIXTURE.stat().st_size < 1000:
        request = urllib.request.Request(FACE_URL, headers={"User-Agent": "mood-detection-tests/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            FIXTURE.write_bytes(response.read())
    image = cv2.imread(str(FIXTURE))
    if image is None:
        raise unittest.SkipTest(f"Could not read {FIXTURE}")
    return image


if __name__ == "__main__":
    unittest.main()
