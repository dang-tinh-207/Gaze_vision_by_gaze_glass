"""The sub-image pupil detector must give exactly what the full-frame JEO computation gives."""
from __future__ import annotations

import unittest
from dataclasses import astuple

import cv2
import numpy as np

from src.config import ROOT, load_config
from src.jeo_pupil import PupilParams, detect_pupil

from tests import synth

JEO_VIDEO = ROOT / "third_party" / "jeo" / "eye_test.mp4"


class FastPathIsIdentical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = PupilParams.from_config(load_config()["pupil_detector"])

    def assert_identical(self, frames):
        for i, f in enumerate(frames):
            self.assertEqual(astuple(detect_pupil(f, self.p)), astuple(detect_pupil(f, self.p, fast=False)), f"frame {i}")

    def test_synthetic_eyes(self):
        rng = np.random.default_rng(4)
        frames = [synth.eye_image(synth.unit([*rng.uniform(-0.9, 0.9, 2), 1.0]), rng, closed=(i % 7 == 0))
                  for i in range(150)]
        frames.append(np.full((240, 320, 3), 128, np.uint8))                       # nothing to find
        frames.append(cv2.copyMakeBorder(frames[1][:, 40:], 0, 0, 0, 40, cv2.BORDER_REPLICATE))  # pupil near an edge
        self.assert_identical(frames)

    @unittest.skipUnless(JEO_VIDEO.exists(), "third_party/jeo/eye_test.mp4 không có")
    def test_jeo_eye_video(self):
        cap = cv2.VideoCapture(str(JEO_VIDEO))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        self.assertGreater(len(frames), 0)
        self.assert_identical(frames[::3])


if __name__ == "__main__":
    unittest.main()
