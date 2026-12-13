"""Pha 3: tray pose from ArUco tags, and gaze point → area of interest (dish / tray / none).

Each scene frame is handled on its own: the tags on the tray give a homography from the
(undistorted, normalized) image to the tray plane in mm. Because the tray does not move when
the head moves, a gaze point mapped through that homography lands in fixed tray coordinates,
whatever the head-mounted scene camera is doing.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import ConfigError, require

LABEL_TRAY = "tray"
LABEL_NONE = "none"
LABEL_UNKNOWN = "unknown"     # gaze is valid but the tray pose is not (too few tags / no scene frame close in time)
LABEL_INVALID = "invalid"     # pupil lost (blink, bad detection)
MODES = ("tray", "hybrid")    # aoi.mode: this module (tags on the tray) | hybrid_aoi.py (YOLOE + one tag per dish)


def aoi_mode(cfg: dict) -> str:
    mode = str(cfg["aoi"].get("mode", "tray"))         # configs of older sessions have no mode
    if mode not in MODES:
        raise ConfigError(f"aoi.mode='{mode}' không hợp lệ; chọn một trong {MODES}")
    return mode


def require_tray_mode(cfg: dict, tool: str) -> None:
    if aoi_mode(cfg) != "tray":
        raise ConfigError(f"{tool} chỉ chạy với aoi.mode: tray. Chế độ hybrid hiện dùng: python -m src.run_live")


def dish_tag_names(cfg: dict) -> dict:
    """{tag_id: dish name} from hybrid.dish_tags."""
    names = {int(k): str(v) for k, v in (cfg["hybrid"].get("dish_tags") or {}).items()}
    if not names:
        raise ConfigError("config.yaml: hybrid.dish_tags chưa có tag nào")
    if len(set(names.values())) != len(names) or set(names.values()) & {LABEL_TRAY, LABEL_NONE, LABEL_UNKNOWN, LABEL_INVALID}:
        raise ConfigError(f"hybrid.dish_tags: tên đĩa phải khác nhau và khác tray/none/unknown/invalid: {names}")
    if int(cfg["aruco"]["calib_marker_id"]) in names:
        raise ConfigError("hybrid.dish_tags không được dùng ID của thẻ calibration (aruco.calib_marker_id)")
    return names


def aruco_dictionary(name: str):
    if not hasattr(cv2.aruco, name):
        raise ConfigError(f"aruco.dictionary='{name}' không có trong cv2.aruco")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_detector(cfg: dict, overrides: dict | None = None):
    a = cfg["aruco"]
    params = cv2.aruco.DetectorParameters()
    for k, v in {**(a.get("detector") or {}), **(overrides or {})}.items():
        if not hasattr(params, k):
            raise ConfigError(f"aruco.detector: '{k}' không phải thuộc tính của cv2.aruco.DetectorParameters")
        setattr(params, k, v)
    return cv2.aruco.ArucoDetector(aruco_dictionary(a["dictionary"]), params)


def tag_corners_mm(center, size_mm: float, rotation_deg: float = 0.0) -> np.ndarray:
    """Tag corners on the tray in OpenCV's order (top-left, top-right, bottom-right, bottom-left of the
    tag itself). Tray frame: X right, Y towards the user; positive rotation = clockwise seen from above."""
    h = size_mm / 2.0
    local = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float64)
    th = np.radians(rotation_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.asarray(center[:2], dtype=np.float64) + local @ R.T


def _placement(k, v, size: float) -> np.ndarray:
    if not isinstance(v, (list, tuple)) or len(v) not in (2, 3) or any(isinstance(x, (list, tuple)) for x in v):
        raise ConfigError(f"aruco.tray_tags.{k}: mỗi vị trí phải là [x, y] hoặc [x, y, góc_độ]")
    return tag_corners_mm(v[:2], size, float(v[2]) if len(v) == 3 else 0.0)


def _is_multi(v) -> bool:
    """[[x, y], [x, y]] or [null, null]: one id glued at several places."""
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(x is None or isinstance(x, (list, tuple)) for x in v)


def tag_copies(cfg: dict) -> dict:
    """{tag_id: how many times it is glued on the tray}, from the shape of aruco.tray_tags (values may be null)."""
    tags = cfg["aruco"].get("tray_tags") or {}
    if not tags:
        raise ConfigError("config.yaml: aruco.tray_tags không có ID nào")
    return {int(k): (len(v) if _is_multi(v) else 1) for k, v in tags.items()}


def tray_tag_layout(cfg: dict) -> dict:
    """{tag_id: [(4,2) corners in mm, ...]} from aruco.tray_tags and aruco.tag_size_mm.

    A tag id normally sits at one place ([x, y] or [x, y, angle]). The same id may be glued at several
    places: give a list of positions ([[x, y], [x, y]]); TrayLocator then works out which is which."""
    a = cfg["aruco"]
    size = float(require(a, "tag_size_mm", "aruco"))
    tags = a.get("tray_tags") or {}
    missing = [k for k, v in tags.items() if v is None or (isinstance(v, (list, tuple)) and any(x is None for x in v))]
    if not tags or missing:
        raise ConfigError(f"config.yaml: aruco.tray_tags chưa có vị trí tag {missing or '(trống)'} "
                          "(chạy python -m src.calib_tray hoặc đo tay)")
    layout = {}
    for k, v in tags.items():
        layout[int(k)] = [_placement(k, x, size) for x in v] if _is_multi(v) else [_placement(k, v, size)]
    return layout


def apply_h(H, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if p.shape[0] == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


@dataclass
class TrayPose:
    H: np.ndarray | None                      # normalized undistorted image → tray mm
    n_tags: int = 0
    ids: list = field(default_factory=list)   # tray tag ids used
    corners_px: list = field(default_factory=list)   # raw px (4,2) per tray tag, same order as ids
    reproj_mm: float = float("nan")           # RMS of tag corners mapped through H vs their true mm position

    @property
    def ok(self) -> bool:
        return self.H is not None

    def to_mm(self, normalized) -> np.ndarray:
        return apply_h(self.H, normalized)

    def to_normalized(self, mm) -> np.ndarray:
        return apply_h(np.linalg.inv(self.H), mm)


def assign_placements(layout: dict, use, norms, ambiguity_ratio: float):
    """For tag ids glued at several places: which detection is at which place.

    Every possible assignment is scored by the reprojection error of a camera pose (solvePnP on the
    normalized points, so K = I) fitted to all visible tag corners; a homography would fit a wrong
    assignment of two tags exactly, a rigid camera pose cannot. Returns the placement index per
    detection, or None when the best assignment is not clearly better than the next one."""
    by_id = {}
    for n, (i, _) in enumerate(use):
        by_id.setdefault(i, []).append(n)
    choices = []
    for i, dets in by_id.items():
        places = range(len(layout[i]))
        if len(dets) > len(layout[i]):
            return None                      # more copies of this id in view than were glued: not the tray
        choices.append([list(zip(dets, perm)) for perm in itertools.permutations(places, len(dets))])
    combos = list(itertools.product(*choices))
    if len(combos) == 1:
        return dict(sum(combos[0], []))
    scores = []
    for combo in combos:
        pick = dict(sum(combo, []))
        obj = np.vstack([layout[use[n][0]][pick[n]] for n in range(len(use))])
        obj = np.column_stack([obj, np.zeros(len(obj))])
        img = np.vstack(norms)
        ok, rvec, tvec = cv2.solvePnP(obj, img, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok or tvec[2, 0] <= 0:
            scores.append(np.inf)
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, np.eye(3), None)
        scores.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1)))))
    order = np.argsort(scores)
    best, second = scores[order[0]], scores[order[1]]
    if not np.isfinite(best) or (np.isfinite(second) and second < ambiguity_ratio * best):
        return None
    return dict(sum(combos[order[0]], []))


class TrayLocator:
    def __init__(self, cfg: dict, scene_cam):
        self.cam = scene_cam
        self.layout = tray_tag_layout(cfg)
        a = cfg["aruco"]
        self.min_tags = int(require(a, "min_tags", "aruco"))
        self.ransac_mm = a.get("homography_ransac_mm")
        self.detector = make_detector(cfg)
        self.has_duplicates = any(len(v) > 1 for v in self.layout.values())
        self.ambiguity_ratio = (float(require(a, "duplicate_ambiguity_ratio", "aruco"))
                                if self.has_duplicates else None)

    def detect(self, image):
        """All markers in a raw frame: (ids list, corners list of (4,2) raw px)."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return [], []
        return [int(i) for i in ids.ravel()], [c.reshape(4, 2).astype(np.float64) for c in corners]

    def locate(self, image=None, detections=None) -> TrayPose:
        ids, corners = detections if detections is not None else self.detect(image)
        use = [(i, c) for i, c in zip(ids, corners) if i in self.layout]
        pose = TrayPose(None, len(use), [i for i, _ in use], [c for _, c in use])
        if len(use) < self.min_tags:
            return pose
        norms = [self.cam.undistort_points(c) for _, c in use]
        if self.has_duplicates:
            pick = assign_placements(self.layout, use, norms, self.ambiguity_ratio)
            if pick is None:
                return pose
        else:
            pick = {n: 0 for n in range(len(use))}
        norm = np.vstack(norms)
        mm = np.vstack([self.layout[i][pick[n]] for n, (i, _) in enumerate(use)])
        if self.ransac_mm is not None:
            H, mask = cv2.findHomography(norm, mm, cv2.RANSAC, float(self.ransac_mm))
        else:
            H, mask = cv2.findHomography(norm, mm, 0)
        if H is None or not np.isfinite(H).all():
            return pose
        inl = mask.ravel().astype(bool) if mask is not None else np.ones(len(mm), bool)
        err = np.linalg.norm(apply_h(H, norm[inl]) - mm[inl], axis=1)
        pose.H = H
        pose.reproj_mm = float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan")
        return pose


def marker_center_normalized(corners_px, scene_cam) -> np.ndarray:
    """Centre of a marker as the intersection of its diagonals, in normalized undistorted coordinates."""
    n = scene_cam.undistort_points(corners_px)
    p = np.hstack([n, np.ones((4, 1))])
    l1, l2 = np.cross(p[0], p[2]), np.cross(p[1], p[3])
    x = np.cross(l1, l2)
    return x[:2] / x[2] if abs(x[2]) > 0 else n.mean(axis=0)


class AoiClassifier:
    def __init__(self, cfg: dict):
        dishes = cfg.get("dishes") or []
        if not dishes:
            raise ConfigError("config.yaml: chưa khai báo đĩa nào trong 'dishes'")
        todo = [d.get("name") for d in dishes if d.get("center_mm") is None or d.get("radius_mm") is None]
        if todo:
            raise ConfigError(f"config.yaml: đĩa {todo} chưa có center_mm/radius_mm (TODO). Chạy: python -m src.setup_dishes")
        names = [str(d["name"]) for d in dishes]
        if len(set(names)) != len(names) or set(names) & {LABEL_TRAY, LABEL_NONE, LABEL_UNKNOWN, LABEL_INVALID}:
            raise ConfigError(f"tên đĩa phải khác nhau và khác tray/none/unknown/invalid: {names}")
        self.names = names
        self.centers = np.array([d["center_mm"] for d in dishes], dtype=np.float64)
        self.radii = np.array([d["radius_mm"] for d in dishes], dtype=np.float64)
        self.margin = float(cfg["aoi"]["dish_margin_mm"])
        poly = (cfg.get("tray") or {}).get("polygon_mm")
        if poly is None or len(poly) < 3:
            raise ConfigError("config.yaml: tray.polygon_mm chưa có (TODO). Chạy: python -m src.setup_dishes")
        self.polygon = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)

    def classify(self, X: float, Y: float) -> str:
        d = np.hypot(self.centers[:, 0] - X, self.centers[:, 1] - Y)
        inside = d <= self.radii + self.margin
        if inside.any():
            k = np.flatnonzero(inside)
            return self.names[int(k[np.argmin(d[k] / self.radii[k])])]
        if cv2.pointPolygonTest(self.polygon, (float(X), float(Y)), False) >= 0:
            return LABEL_TRAY
        return LABEL_NONE


def dish_names(cfg: dict) -> list:
    if aoi_mode(cfg) == "hybrid":
        return list(dish_tag_names(cfg).values())
    return [str(d["name"]) for d in (cfg.get("dishes") or [])]
