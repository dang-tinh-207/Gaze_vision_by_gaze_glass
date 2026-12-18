"""Mirror LivePipeline.add_pupil without constructing LivePipeline or its scene models."""

import numpy as np
from src.gaze_pipeline import GazeMapper, load_gaze_calibration
from src.jeo_pupil import PupilParams, detect_pupil
from src.scene_camera import SceneCamera


class JEO:
    def __init__(self, cfg):
        self.camera = SceneCamera.load(cfg)
        self.calibration = load_gaze_calibration(cfg)
        self.mapper = GazeMapper(cfg, self.calibration)
        self.params = PupilParams.from_config(cfg["pupil_detector"])
        old = self.calibration["intrinsics"]
        if (
            self.camera.image_size != tuple(self.calibration["scene_image_size"])
            or not np.allclose(old["K"], self.camera.K)
            or not np.allclose(np.ravel(old["dist"]), self.camera.dist)
        ):
            raise ValueError("Intrinsics không khớp calibration JEO.")
        if self.camera.meta.get("nominal"):
            print("CẢNH BÁO: K danh nghĩa. Sai số mm và góc phụ thuộc mô hình camera ước tính.")

    def sample(self, image):
        pupil = detect_pupil(image, self.params)
        valid, norm = self.mapper.map(pupil)
        raw = self.camera.project(norm)[0] if valid else (np.nan, np.nan)
        return pupil.conf, bool(valid), *raw


def synchronize(pupil_s, scene_s, offset_s):
    """Match each arrival to the closest latency-adjusted scene time, earlier frame on ties."""
    p = np.asarray(pupil_s, float)
    s = np.asarray(scene_s, float) - offset_s
    if not s.size or not np.isfinite(s).all() or not np.isfinite(p).all():
        raise ValueError("Missing or invalid timestamps")
    if np.any(np.diff(s) <= 0) or np.any(np.diff(p) <= 0):
        raise ValueError("Timestamps must increase strictly")
    hi = np.searchsorted(s, p).clip(0, len(s) - 1)
    lo = np.maximum(0, hi - 1)
    idx = np.where(np.abs(p - s[lo]) <= np.abs(p - s[hi]), lo, hi)
    return idx, p - s[idx]
