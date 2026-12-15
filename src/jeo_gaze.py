"""Eye model, 3D gaze direction and five-point pupil→scene calibration from JEOresearch/EyeTracker.

Source: third_party/jeo/FrontCameraTracker/Orlosky3DEyeTrackerFrontCamera.py
        (https://github.com/JEOresearch/EyeTracker, commit b1fbb66)
License of the copied code:

    MIT License

    Copyright (c) 2024 JEOresearch

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Copied: compute_average_intersection, find_line_intersection, update_and_average_point,
prune_intersections (→ EyeModel), compute_gaze_vector, project_gaze_to_tangent,
build_camera_calibration, current_gaze_camera_point (→ GazeCalibration.map).

Changes against the source:
- No globals, drawing or file writes. Constants come from config.yaml (eye_model, gaze_model,
  gaze_calibration); JEO's random choice of rays uses a seeded generator.
- Eye centre and intersections stay float (JEO rounds them to int).
- The eye model is locked explicitly before calibration and never adapts while recording.
- Calibration targets are inputs (normalized, undistorted scene coordinates) instead of fixed
  pixels on a 640x480 frame. With model 'jeo' the CENTER sample maps exactly onto the CENTER
  target, as in JEO, where that target was the image centre.
- Optional 'affine' model: 2x2 matrix plus offset, fitted on all five points.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

TARGET_NAMES = ("CENTER", "TOP", "BOTTOM", "LEFT", "RIGHT")

# Numerical guards of the source (not tunable parameters).
_PARALLEL_EPS = 1e-6
_ZERO_LENGTH_EPS = 1e-8


# ---- eyeball centre ----------------------------------------------------------

def find_line_intersection(ellipse1, ellipse2):
    """Intersection of the two lines through each ellipse centre along its minor-axis direction (JEO)."""
    (cx1, cy1), (_, minor_axis1), angle1 = ellipse1
    (cx2, cy2), (_, minor_axis2), angle2 = ellipse2
    a1, a2 = np.deg2rad(angle1), np.deg2rad(angle2)
    dx1, dy1 = (minor_axis1 / 2) * np.cos(a1), (minor_axis1 / 2) * np.sin(a1)
    dx2, dy2 = (minor_axis2 / 2) * np.cos(a2), (minor_axis2 / 2) * np.sin(a2)
    A = np.array([[dx1, -dx2], [dy1, -dy2]])
    B = np.array([cx2 - cx1, cy2 - cy1])
    if np.linalg.det(A) == 0:
        return None
    t1, _ = np.linalg.solve(A, B)
    return float(cx1 + t1 * dx1), float(cy1 + t1 * dy1)


class EyeModel:
    """JEO's eyeball-centre estimate: intersections of pupil-ellipse normals, averaged over time."""

    def __init__(self, params: dict, frame_size):
        self.p = params
        self.width, self.height = frame_size
        self.rng = random.Random(params["random_seed"])
        self.rays: list = []
        self.stored: list = []
        self.centers: list = []
        self.pupil_positions: list = []
        self.center: tuple | None = None
        self.source: str | None = None
        self.locked = False

    def update(self, ellipse, conf: float):
        """Feed one pupil result (ellipse or None). Returns the current centre estimate or None."""
        if self.locked:
            return self.center
        if ellipse is not None:
            self.pupil_positions.append(ellipse[0])
            if conf >= self.p["ray_conf_threshold"]:
                self.rays.append(ellipse)
                if len(self.rays) > self.p["max_rays"]:
                    self.rays = self.rays[-self.p["max_rays"]:]
        c = self._average_intersection()
        if c is not None:
            self.centers.append(c)
            if len(self.centers) > self.p["center_average_count"]:
                self.centers.pop(0)
            self.center = (float(np.mean([q[0] for q in self.centers])), float(np.mean([q[1] for q in self.centers])))
            self.source = "estimated"
        return self.center

    def _average_intersection(self):
        n = int(self.p["intersection_ray_count"])
        if len(self.rays) < 2 or n < 2:
            return None
        selected = self.rng.sample(self.rays, min(n, len(self.rays)))
        inters = []
        for i in range(len(selected) - 1):
            l1, l2 = selected[i], selected[i + 1]
            if abs(l1[2] - l2[2]) >= self.p["min_intersection_angle_deg"]:
                pt = find_line_intersection(l1, l2)
                if pt and 0 <= pt[0] < self.width and 0 <= pt[1] < self.height:
                    inters.append(pt)
        if not inters:
            return None
        accept = True
        if len(inters) >= 2:
            for i in range(len(inters)):
                for j in range(i + 1, len(inters)):
                    if math.hypot(inters[i][0] - inters[j][0], inters[i][1] - inters[j][1]) > self.p["intersection_pixel_limit"]:
                        accept = False
                        break
                    # As in JEO: compares the rays at the same indexes as the intersections.
                    if abs(selected[i][2] - selected[j][2]) < self.p["intersection_angle_threshold_deg"]:
                        accept = False
                        break
                if not accept:
                    break
        if accept:
            self.stored.extend(inters)
        if len(self.stored) > self.p["max_stored_intersections"]:
            self.stored = self.stored[-self.p["max_stored_intersections"]:]
        if not self.stored:
            return None
        ax = float(np.mean([q[0] for q in self.stored]))
        ay = float(np.mean([q[1] for q in self.stored]))
        return None if (math.isnan(ax) or math.isnan(ay)) else (ax, ay)

    def finalize(self) -> bool:
        """Lock the model. Without an estimate, fall back to the median pupil position if allowed."""
        if self.center is None and self.p.get("allow_fallback") and self.pupil_positions:
            pts = np.asarray(self.pupil_positions, dtype=float)
            self.center = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])))
            self.source = "fallback_median_pupil"
        self.locked = self.center is not None
        return self.locked


# ---- 3D gaze direction ---------------------------------------------------------

def compute_gaze_vector(x, y, center_x, center_y, gm: dict, screen_width, screen_height) -> np.ndarray:
    """Unit 3D gaze direction from the pupil centre and the eye centre in the eye image (JEO model)."""
    vw, vh = float(screen_width), float(screen_height)
    camera_position = np.array([0.0, 0.0, float(gm["camera_z"])])
    far_clip = float(gm["far_clip"])
    half_height_far = np.tan(np.radians(gm["fov_y_deg"]) / 2) * far_clip
    half_width_far = half_height_far * (vw / vh)

    ndc_x = (2.0 * x) / vw - 1.0
    ndc_y = 1.0 - (2.0 * y) / vh
    far_point = np.array([ndc_x * half_width_far, ndc_y * half_height_far, camera_position[2] - far_clip])
    ray_direction = far_point - camera_position
    ray_direction /= np.linalg.norm(ray_direction)
    ray_direction = -ray_direction

    inner_radius = 1.0 / float(gm["inner_radius_divisor"])
    s = float(gm["sphere_offset_scale"])
    sphere_center = np.array([((center_x / vw) * 2.0 - 1.0) * s, (1.0 - (center_y / vh) * 2.0) * s, 0.0])

    origin, direction = camera_position, -ray_direction
    L = origin - sphere_center
    a = np.dot(direction, direction)
    b = 2 * np.dot(direction, L)
    c = np.dot(L, L) - inner_radius ** 2
    disc = b ** 2 - 4 * a * c
    if disc < 0:
        t = -np.dot(direction, L) / np.dot(direction, direction)
    else:
        sq = np.sqrt(disc)
        positives = [v for v in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)) if v > 0]
        t = min(positives) if positives else -np.dot(direction, L) / np.dot(direction, direction)

    local = origin + t * direction - sphere_center
    nrm = np.linalg.norm(local)
    target_direction = np.array([0.0, 0.0, 1.0]) if nrm < _PARALLEL_EPS else local / nrm

    ring = np.array([0.0, 0.0, inner_radius])
    ring /= np.linalg.norm(ring)
    axis = np.cross(ring, target_direction)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < _PARALLEL_EPS:
        axis, axis_norm = np.array([1.0, 0.0, 0.0]), 1.0
    axis /= axis_norm
    angle = np.arccos(np.clip(np.dot(ring, target_direction), -1.0, 1.0))
    cs, sn = np.cos(angle), np.sin(angle)
    tt = 1 - cs
    x_, y_, z_ = axis
    R = np.array([
        [tt * x_ * x_ + cs, tt * x_ * y_ - sn * z_, tt * x_ * z_ + sn * y_],
        [tt * x_ * y_ + sn * z_, tt * y_ * y_ + cs, tt * y_ * z_ - sn * x_],
        [tt * x_ * z_ - sn * y_, tt * y_ * z_ + sn * x_, tt * z_ * z_ + cs],
    ])
    gaze = R @ np.array([0.0, 0.0, inner_radius])
    return gaze / np.linalg.norm(gaze)


# ---- five-point calibration ----------------------------------------------------

def fit_warning(fit: dict, gc: dict) -> str:
    """A configurable fit warning, independent of the optional validation measurements."""
    limit = gc.get("warn_fit_rms_deg")
    rms = fit.get("rms_deg")
    if limit is None or rms is None or float(rms) <= float(limit):
        return ""
    return f"Sai số khớp 5 điểm RMS {float(rms):.2f}° vượt ngưỡng cảnh báo {float(limit):g}°."


def project_gaze_to_tangent(direction, basis, min_depth: float) -> np.ndarray:
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("No valid gaze direction.")
    norm = np.linalg.norm(direction)
    if norm < _ZERO_LENGTH_EPS:
        raise ValueError("Gaze direction has zero length.")
    direction = direction / norm
    forward, right, up = basis
    depth = np.dot(direction, forward)
    if depth <= min_depth:
        raise ValueError("Gaze points away from the calibration plane.")
    return np.array([np.dot(direction, right), np.dot(direction, up)]) / depth


@dataclass
class GazeCalibration:
    model: str
    basis: np.ndarray      # rows: forward, right, up
    matrix: np.ndarray     # 2x2: tangent coords → normalized scene coords (relative to offset)
    offset: np.ndarray     # normalized scene coords of the tangent origin (CENTER target for 'jeo')
    min_depth: float

    def map(self, direction):
        """Gaze direction → normalized undistorted scene point (2,), or None (JEO current_gaze_camera_point)."""
        try:
            m = project_gaze_to_tangent(direction, self.basis, self.min_depth)
        except ValueError:
            return None
        p = self.offset + self.matrix @ m
        return p if np.isfinite(p).all() else None

    def to_dict(self) -> dict:
        return {"model": self.model, "basis": self.basis, "matrix": self.matrix, "offset": self.offset,
                "min_depth": self.min_depth}

    @classmethod
    def from_dict(cls, d: dict) -> "GazeCalibration":
        return cls(d["model"], np.asarray(d["basis"], float), np.asarray(d["matrix"], float),
                   np.asarray(d["offset"], float), float(d["min_depth"]))


def build_calibration(directions, targets, model: str, gc: dict):
    """JEO build_camera_calibration, with targets as inputs.

    directions: (5,3) gaze directions for CENTER, TOP, BOTTOM, LEFT, RIGHT.
    targets   : (5,2) the matching target points, normalized undistorted scene coordinates.
    Returns (GazeCalibration, residuals (5,2) in normalized units). Raises ValueError like JEO.
    """
    directions = np.asarray(directions, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if directions.shape != (5, 3) or not np.isfinite(directions).all():
        raise ValueError("Five valid gaze samples are required.")
    if targets.shape != (5, 2) or not np.isfinite(targets).all():
        raise ValueError("Five valid targets are required.")
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms < _ZERO_LENGTH_EPS):
        raise ValueError("A gaze sample has zero length.")
    directions = directions / norms[:, None]
    forward = directions[0]
    up = directions[1] - np.dot(directions[1], forward) * forward
    if np.linalg.norm(up) < gc["min_up_norm"]:
        raise ValueError("CENTER and TOP rays are too similar; repeat calibration.")
    up /= np.linalg.norm(up)
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    basis = np.array([forward, right, up])
    measured = np.array([project_gaze_to_tangent(d, basis, gc["min_depth"]) for d in directions])
    sv = np.linalg.svd(measured[1:], compute_uv=False)
    if sv[-1] < gc["min_singular_value"] or sv[0] / sv[-1] > gc["max_singular_ratio"]:
        raise ValueError("Outer gaze samples do not span two reliable axes; repeat calibration.")
    if model == "jeo":
        offset = targets[0].copy()
        coef, *_ = np.linalg.lstsq(measured[1:], targets[1:] - offset, rcond=None)
        matrix = coef.T
    elif model == "affine":
        A = np.hstack([measured, np.ones((5, 1))])
        coef, *_ = np.linalg.lstsq(A, targets, rcond=None)
        matrix, offset = coef[:2].T, coef[2]
    else:
        raise ValueError(f"gaze_calibration.model '{model}' không hợp lệ (jeo | affine)")
    if np.linalg.matrix_rank(matrix) < 2 or np.linalg.cond(matrix) > gc["max_matrix_condition"]:
        raise ValueError("Target mapping is degenerate; repeat calibration.")
    cal = GazeCalibration(model, basis, matrix, offset, float(gc["min_depth"]))
    residuals = (offset + measured @ matrix.T) - targets
    return cal, residuals
