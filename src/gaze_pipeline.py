"""Pha 4: pupil sample → gaze point → tray point → aoi, one raw.csv row per pupil sample.

The two cameras run at different rates. Each pupil sample is matched with the scene frame closest
in time, and raw.csv records that offset (scene_dt = t_pupil − t_scene, seconds). With
aoi.interpolate_pose the tray point is interpolated in time between the scene frames just before
and just after the sample (the head moves between two scene frames); otherwise the closest frame
alone is used.

With aoi.mode hybrid there is no tray point: the raw gaze pixel is looked up in the dish masks of the
closest scene frame (hybrid_aoi.HybridScene takes the place of TrayPose).
"""
from __future__ import annotations

import bisect
import csv
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .aoi import LABEL_INVALID, LABEL_UNKNOWN, TrayPose, aoi_mode
from .config import ConfigError, calib_path, load_yaml, require
from .jeo_gaze import GazeCalibration, compute_gaze_vector, fit_warning

RAW_COLUMNS = ["t", "pupil_x", "pupil_y", "pupil_conf", "valid", "gaze_img_x", "gaze_img_y",
               "tray_X_mm", "tray_Y_mm", "aoi", "n_tags", "scene_dt",
               "seq", "scene_index", "gaze_raw_x", "gaze_raw_y"]


def load_gaze_calibration(cfg: dict, path=None) -> dict:
    p = Path(path) if path else calib_path(cfg, "gaze_calibration")
    if not p.exists():
        raise ConfigError(f"chưa có calibration điểm nhìn ({p}). Chạy: python -m src.calib_gaze")
    data = load_yaml(p)
    warning = fit_warning(data.get("fit") or {}, cfg["gaze_calibration"])
    if warning:
        print(f"CẢNH BÁO: {p} — {warning} Nên chạy lại calib_gaze.")
    return data


class GazeMapper:
    """Pupil result → normalized undistorted scene point, with the locked eye model and the 5-point calibration."""

    def __init__(self, cfg: dict, gaze_calib: dict, valid_threshold: float | None = None):
        pd = cfg["pupil_detector"]
        if valid_threshold is None:
            valid_threshold = pd.get("valid_conf_threshold")
        if valid_threshold is None:                    # null in config.yaml: the one measured by calib_gaze
            valid_threshold = (gaze_calib.get("pupil") or {}).get("valid_conf_threshold_used")
            if valid_threshold is None or not math.isfinite(float(valid_threshold)):
                require(pd, "valid_conf_threshold", "pupil_detector")
        self.threshold = float(valid_threshold)
        self.work = (int(pd["work_width"]), int(pd["work_height"]))
        self.gm = cfg["gaze_model"]
        recorded = gaze_calib.get("pupil", {})
        flip_now = cfg["cameras"]["pupil"].get("flip", "none")
        if recorded.get("flip", flip_now) != flip_now:
            raise ConfigError(f"calibration làm với cameras.pupil.flip={recorded.get('flip')} nhưng config đang là "
                              f"{flip_now}: calibrate lại hoặc trả flip về như cũ")
        if tuple(recorded.get("work_size", self.work)) != self.work:
            raise ConfigError("calibration làm với pupil_detector.work_width/height khác hiện tại: calibrate lại")
        self.eye_center = tuple(float(v) for v in gaze_calib["eye_model"]["center"])
        self.calibration = GazeCalibration.from_dict(gaze_calib["calibration"])

    def direction(self, cx, cy) -> np.ndarray:
        return compute_gaze_vector(cx, cy, self.eye_center[0], self.eye_center[1], self.gm, *self.work)

    def map(self, pupil):
        """(valid, normalized point (2,) or None)."""
        if pupil is None or not pupil.found or pupil.conf < self.threshold:
            return False, None
        n = self.calibration.map(self.direction(pupil.cx, pupil.cy))
        return (n is not None), n


@dataclass
class SceneState:
    t: float                 # time used for matching (arrival − timing.scene_latency_offset_s)
    index: int               # frame index in the session's scene video (or a running count live)
    pose: TrayPose           # or HybridScene (aoi.mode hybrid)


class SceneTimeline:
    """Scene states ordered by time; nearest(t) finds the closest one. Thread-safe (live use)."""

    def __init__(self, maxlen: int | None = None):
        self.maxlen = maxlen
        self._t: list = []
        self._s: list = []
        self._lock = threading.Lock()

    def add(self, state: SceneState):
        with self._lock:
            if self._t and state.t < self._t[-1]:
                i = bisect.bisect_right(self._t, state.t)
                self._t.insert(i, state.t)
                self._s.insert(i, state)
            else:
                self._t.append(state.t)
                self._s.append(state)
            if self.maxlen and len(self._t) > 2 * self.maxlen:
                del self._t[:-self.maxlen]
                del self._s[:-self.maxlen]

    def nearest(self, t: float):
        with self._lock:
            if not self._t:
                return None, None
            i = bisect.bisect_left(self._t, t)
            cands = [j for j in (i - 1, i) if 0 <= j < len(self._t)]
            j = min(cands, key=lambda k: abs(self._t[k] - t))
            return self._s[j], t - self._t[j]

    def neighbors(self, t: float):
        """(last state at or before t, first state after t); either may be None."""
        with self._lock:
            i = bisect.bisect_right(self._t, t)
            return (self._s[i - 1] if i > 0 else None), (self._s[i] if i < len(self._s) else None)

    def latest(self):
        with self._lock:
            return self._s[-1] if self._s else None

    def __len__(self):
        return len(self._t)


def _f(v, nd=4):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


class RawBuilder:
    def __init__(self, cfg: dict, scene_cam, classifier, timeline: SceneTimeline):
        self.cam = scene_cam
        self.classifier = classifier
        self.timeline = timeline
        self.max_dt = float(require(cfg["aoi"], "max_scene_dt_s", "aoi"))
        self.interpolate = bool(cfg["aoi"].get("interpolate_pose", False))
        self.hybrid = aoi_mode(cfg) == "hybrid"

    def tray_point(self, t: float, n: np.ndarray, nearest: SceneState) -> np.ndarray:
        """Tray mm of the normalized gaze point n at time t. With aoi.interpolate_pose the results through the
        scene frames just before and just after t are interpolated linearly in time (the head moves between
        scene frames); otherwise, or without a usable pair, the nearest frame alone is used."""
        if self.interpolate:
            b, a = self.timeline.neighbors(t)
            if (b is not None and a is not None and b.pose.ok and a.pose.ok
                    and t - b.t <= self.max_dt and a.t - t <= self.max_dt and a.t > b.t):
                mb, ma = b.pose.to_mm(n)[0], a.pose.to_mm(n)[0]
                return mb + (ma - mb) * ((t - b.t) / (a.t - b.t))
        return nearest.pose.to_mm(n)[0]

    def row(self, t: float, seq: int, pupil, valid: bool, norm) -> dict:
        r = {k: "" for k in RAW_COLUMNS}
        r["t"] = f"{t:.6f}"
        r["seq"] = seq
        if pupil is not None and pupil.found:
            r["pupil_x"], r["pupil_y"], r["pupil_conf"] = _f(pupil.cx, 3), _f(pupil.cy, 3), _f(pupil.conf, 4)
        r["valid"] = int(bool(valid))
        state, dt = self.timeline.nearest(t)
        if state is not None:
            r["n_tags"], r["scene_dt"], r["scene_index"] = state.pose.n_tags, f"{dt:.4f}", state.index
        else:
            r["n_tags"] = 0
        if not valid:
            r["aoi"] = LABEL_INVALID
            return r
        n = np.asarray(norm, dtype=np.float64).reshape(1, 2)
        gi = self.cam.to_undistorted_px(n)[0]
        gr = self.cam.project(n)[0]
        r["gaze_img_x"], r["gaze_img_y"] = _f(gi[0], 2), _f(gi[1], 2)
        r["gaze_raw_x"], r["gaze_raw_y"] = _f(gr[0], 2), _f(gr[1], 2)
        if self.hybrid:
            r["aoi"] = LABEL_UNKNOWN if state is None or abs(dt) > self.max_dt else state.pose.classify(*gr)
            return r
        if state is None or not state.pose.ok or abs(dt) > self.max_dt:
            r["aoi"] = LABEL_UNKNOWN
            return r
        X, Y = self.tray_point(t, n, state)
        r["tray_X_mm"], r["tray_Y_mm"] = _f(X, 2), _f(Y, 2)
        r["aoi"] = self.classifier.classify(X, Y)
        return r


class RawWriter:
    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=RAW_COLUMNS)
        self.w.writeheader()

    def write(self, row: dict):
        self.w.writerow(row)

    def close(self):
        self.f.close()


def num(v, default=math.nan) -> float:
    """raw.csv cell → float (empty → default)."""
    return float(v) if v not in ("", None) else default
