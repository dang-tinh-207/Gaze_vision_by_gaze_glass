"""Scene-camera intrinsics (K + distortion) from a real checkerboard calibration.

Replaces JEO's hard-coded EXT_FX = 600 / 60° FOV. All gaze geometry works in *normalized
undistorted* coordinates (x/z, y/z of the camera ray): undistort once, and the tray homography
and the pupil→scene calibration both become plain projective maps.

Coordinate names used across the project:
- raw px         : pixel in the frame as the camera delivers it (distorted)
- normalized     : undistorted ray (x/z, y/z)
- undistorted px : K @ [normalized, 1]  (the 'gaze_img_x/y' columns of raw.csv)
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np

from .config import ConfigError, calib_path, load_yaml, save_yaml

MODELS = ("pinhole", "rational", "fisheye")


class SceneCamera:
    def __init__(self, K, dist, image_size, model: str, max_iter: int, eps: float, meta: dict | None = None):
        if model not in MODELS:
            raise ConfigError(f"intrinsics.model='{model}' không hợp lệ; chọn một trong {MODELS}")
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(dist, dtype=np.float64).ravel()
        self.image_size = (int(image_size[0]), int(image_size[1]))   # (width, height)
        self.model = model
        self.max_iter = int(max_iter)
        self.eps = float(eps)
        self.meta = meta or {}

    # ---- persistence ---------------------------------------------------
    @classmethod
    def load(cls, cfg: dict, path=None) -> "SceneCamera":
        p = Path(path) if path else calib_path(cfg, "intrinsics")
        if not p.exists():
            raise ConfigError(f"chưa có intrinsics camera cảnh ({p}). Chạy: python -m src.calib_intrinsics")
        d = load_yaml(p)
        ic = cfg["intrinsics"]
        if d.get("nominal") and not getattr(cls, "_warned_nominal", False):
            cls._warned_nominal = True
            print("CẢNH BÁO: đang dùng intrinsics DANH NGHĨA (calib_intrinsics --nominal), chưa calibrate bàn cờ: "
                  "điểm xa tâm ảnh camera cảnh sẽ lệch.", file=sys.stderr)
        return cls(d["K"], d["dist"], d["image_size"], d["model"], ic["undistort_max_iter"], ic["undistort_eps"], d)

    def save(self, path, extra: dict | None = None) -> None:
        data = {"created": dt.datetime.now().isoformat(timespec="seconds"), "model": self.model,
                "image_size": list(self.image_size), "K": self.K, "dist": self.dist}
        data.update(extra or {})
        save_yaml(path, data)

    def check_frame(self, frame_shape, role="scene") -> None:
        h, w = frame_shape[:2]
        if (w, h) != self.image_size:
            raise ConfigError(f"[{role}] frame {w}x{h} khác kích thước lúc calibrate intrinsics "
                              f"{self.image_size[0]}x{self.image_size[1]}: calibrate lại hoặc đổi cameras.scene.width/height")

    # ---- points ----------------------------------------------------------
    def undistort_points(self, px) -> np.ndarray:
        """raw px (N,2) → normalized (N,2)."""
        pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        if pts.shape[0] == 0:
            return np.zeros((0, 2))
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, self.max_iter, self.eps)
        if self.model == "fisheye":
            out = cv2.fisheye.undistortPoints(pts, self.K, self.dist, criteria=crit)
        else:
            out = cv2.undistortPointsIter(pts, self.K, self.dist, None, None, crit)
        return out.reshape(-1, 2)

    def project(self, normalized) -> np.ndarray:
        """normalized (N,2) → raw px (N,2)."""
        n = np.asarray(normalized, dtype=np.float64).reshape(-1, 2)
        if n.shape[0] == 0:
            return np.zeros((0, 2))
        obj = np.hstack([n, np.ones((len(n), 1))])
        zero = np.zeros(3)
        if self.model == "fisheye":
            px, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), zero, zero, self.K, self.dist)
        else:
            px, _ = cv2.projectPoints(obj, zero, zero, self.K, self.dist)
        return px.reshape(-1, 2)

    def to_undistorted_px(self, normalized, K=None) -> np.ndarray:
        K = self.K if K is None else K
        n = np.asarray(normalized, dtype=np.float64).reshape(-1, 2)
        return np.column_stack([K[0, 0] * n[:, 0] + K[0, 2], K[1, 1] * n[:, 1] + K[1, 2]])

    def from_undistorted_px(self, px, K=None) -> np.ndarray:
        K = self.K if K is None else K
        p = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        return np.column_stack([(p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1]])

    # ---- images ----------------------------------------------------------
    def undistort_maps(self, alpha: float):
        """(map1, map2, newK) for cv2.remap: an undistorted view of the whole frame, for display."""
        size = self.image_size
        if self.model == "fisheye":
            newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                self.K, self.dist, size, np.eye(3), balance=float(alpha))
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(self.K, self.dist, np.eye(3), newK, size, cv2.CV_16SC2)
        else:
            newK, _ = cv2.getOptimalNewCameraMatrix(self.K, self.dist, size, float(alpha), size)
            m1, m2 = cv2.initUndistortRectifyMap(self.K, self.dist, None, newK, size, cv2.CV_16SC2)
        return m1, m2, newK

    def angle_deg(self, n1, n2) -> np.ndarray:
        """Angle between the camera rays of two normalized points (arrays of shape (N,2))."""
        a = np.hstack([np.asarray(n1, float).reshape(-1, 2), np.ones((len(np.atleast_2d(n1)), 1))])
        b = np.hstack([np.asarray(n2, float).reshape(-1, 2), np.ones((len(np.atleast_2d(n2)), 1))])
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        return np.degrees(np.arctan2(cross, np.sum(a * b, axis=1)))


def calibration_flags(model: str) -> int:
    if model == "rational":
        return cv2.CALIB_RATIONAL_MODEL
    if model == "fisheye":
        return cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    return 0
