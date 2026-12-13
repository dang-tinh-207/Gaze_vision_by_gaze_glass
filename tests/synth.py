"""Synthetic data for the tests (test-only numbers, nothing here is a measurement of the real glasses).

World = the tray frame of the project: origin at the far-left tray corner, X to the user's right,
Y towards the user, Z down into the table. The scene camera is head-mounted: it moves and turns
with the head. The gaze of a sample is the ray from the scene camera to a point on the tray (no
eye/camera parallax), and the eye image shows a pupil ellipse that follows that ray.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config, save_yaml
from src.scene_camera import SceneCamera

# ---- scene camera: 1280x720, ~116° horizontal, rational model (Padé approximation of an f-theta lens)
W, H = 1280, 720
K = np.array([[600.0, 0, 639.5], [0, 600.0, 359.5], [0, 0, 1]])
DIST = np.array([0.2667, 0, 0, 0, 0, 0.6, 0, 0])

# ---- tray
TRAY_MM = (400.0, 300.0)
TAG_MM = 50.0
TAGS = {0: [35.0, 35.0], 1: [365.0, 35.0], 2: [35.0, 265.0], 3: [365.0, 265.0]}
DISHES = [("A", (90.0, 150.0), 50.0), ("B", (200.0, 150.0), 50.0), ("C", (310.0, 150.0), 50.0)]
PPM = 3.0                 # texture px per mm
MARGIN_MM = 300.0         # table around the tray in the texture
TABLE = (70, 100, 130)

# ---- eye camera: 320x240
EYE_W, EYE_H = 320, 240
EYE_C = np.array([165.0, 118.0])    # eyeball centre in the eye image
EYE_R = 70.0                        # px: pupil centre travels on a sphere of this radius
PUPIL_R = 17.0
IRIS_R = 38.0


def scene_camera(cfg) -> SceneCamera:
    ic = cfg["intrinsics"]
    return SceneCamera(K, DIST, (W, H), "rational", ic["undistort_max_iter"], ic["undistort_eps"])


def save_intrinsics(cfg, path):
    scene_camera(cfg).save(path, {"rms_px": 0.0, "n_views": 0, "synthetic": True})


def make_config(tmp: Path) -> dict:
    cfg = load_config()
    tmp = Path(tmp)
    cfg["paths"] = {"output_dir": str(tmp / "outputs"), "calib_dir": str(tmp / "calib"),
                    "test_results_dir": str(tmp / "test_results"), "markers_dir": str(tmp / "markers")}
    cfg["aoi"]["mode"] = "tray"                       # test_hybrid.py switches to hybrid
    cfg["aruco"]["tag_size_mm"] = TAG_MM
    cfg["aruco"]["tray_tags"] = {k: list(v) for k, v in TAGS.items()}
    cfg["tray"] = {"polygon_mm": [[0.0, 0.0], [TRAY_MM[0], 0.0], [TRAY_MM[0], TRAY_MM[1]], [0.0, TRAY_MM[1]]]}
    cfg["dishes"] = [{"name": n, "center_mm": list(c), "radius_mm": r} for n, c, r in DISHES]
    cfg["checkerboard"]["square_mm"] = 25.0
    cfg["cameras"]["scene"].update({"width": W, "height": H, "flip": "none"})
    cfg["cameras"]["pupil"]["flip"] = "none"          # synthetic eye images are drawn the right way up
    cfg["gaze_calibration"]["target_mode"] = "marker"
    return cfg


def write_config(cfg, path) -> Path:
    save_yaml(path, cfg)
    return Path(path)


# ---- geometry ---------------------------------------------------------------------

def rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def look_at(C, target, up=(0.0, 0.0, -1.0)):
    """World → camera rotation (rows: camera x right, y down, z forward)."""
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def head_pose(t: float, still=False):
    """(R, tvec) of the scene camera at time t: x_cam = R @ X_world + tvec. The head sways and turns."""
    C0 = np.array([200.0, 520.0, -380.0])
    target = np.array([200.0, 140.0, 0.0])
    if still:
        R = look_at(C0, target)
    else:
        C = C0 + np.array([25 * math.sin(2 * math.pi * 0.35 * t), 15 * math.sin(2 * math.pi * 0.5 * t + 0.4),
                           10 * math.sin(2 * math.pi * 0.45 * t + 1.1)])
        R = (rot("y", 8 * math.sin(2 * math.pi * 0.4 * t)) @ rot("x", 6 * math.sin(2 * math.pi * 0.55 * t + 1.0))
             @ rot("z", 3 * math.sin(2 * math.pi * 0.3 * t + 2.0)) @ look_at(C, target))
        C0 = C
    return R, -R @ C0


def plane_to_norm(R, tvec) -> np.ndarray:
    """Homography: tray (X, Y) mm → normalized image point."""
    return np.column_stack([R[:, 0], R[:, 1], tvec])


def gaze_norm(R, tvec, tray_xy) -> np.ndarray:
    """Normalized scene point of the gaze ray hitting tray_xy."""
    p = plane_to_norm(R, tvec) @ np.array([tray_xy[0], tray_xy[1], 1.0])
    return p[:2] / p[2]


# ---- textures and rendering ----------------------------------------------------------

def tray_texture(hide_tags=(), placements=None):
    """placements: [(tag_id, (x, y)), ...] in tray mm; default TAGS. hide_tags: ids (or indices into placements
    given as ('#', k)) left off the tray."""
    from src.aoi import aruco_dictionary

    w = int(round((TRAY_MM[0] + 2 * MARGIN_MM) * PPM))
    h = int(round((TRAY_MM[1] + 2 * MARGIN_MM) * PPM))
    rng = np.random.default_rng(1)
    tex = np.empty((h, w, 3), np.uint8)
    tex[:] = TABLE
    tex = cv2.add(tex, rng.integers(0, 12, tex.shape, dtype=np.uint8))

    def px(x, y):
        return int(round((x + MARGIN_MM) * PPM)), int(round((y + MARGIN_MM) * PPM))

    cv2.rectangle(tex, px(0, 0), px(*TRAY_MM), (200, 200, 205), -1)
    food = [(40, 140, 230), (60, 170, 60), (60, 60, 200)]
    for (name, c, r), col in zip(DISHES, food):
        cv2.circle(tex, px(*c), int(r * PPM), (235, 235, 235), -1, cv2.LINE_AA)
        cv2.circle(tex, px(*c), int(0.6 * r * PPM), col, -1, cv2.LINE_AA)
    d = aruco_dictionary("DICT_4X4_50")
    side = int(round(TAG_MM * PPM))
    for k, (tid, (x, y)) in enumerate(placements if placements is not None else list(TAGS.items())):
        if tid in hide_tags or ("#", k) in hide_tags:
            continue
        m = cv2.cvtColor(cv2.aruco.generateImageMarker(d, tid, side, borderBits=1), cv2.COLOR_GRAY2BGR)
        x0, y0 = px(x - TAG_MM / 2, y - TAG_MM / 2)
        q = int(0.2 * side)
        cv2.rectangle(tex, (x0 - q, y0 - q), (x0 + side + q, y0 + side + q), (255, 255, 255), -1)
        tex[y0:y0 + side, x0:x0 + side] = m
    return cv2.GaussianBlur(tex, (0, 0), 0.8)


# ---- hybrid mode: dishes lying anywhere on a bare table, each with its own tag glued to the rim
HYBRID_DISH_R = 75.0
HYBRID_TAG_MM = 36.0
PLATE_COLOR = (240, 240, 240)         # only the plates have this colour (TAG_PAPER is darker): see plate_masks()
TAG_PAPER = (215, 215, 215)


def table_texture(dishes, tags=None):
    """dishes: {name: (x, y)} centres in table mm. tags: {name: tag id or None}; default A 0, B 1, C 2."""
    from src.aoi import aruco_dictionary

    tags = {"A": 0, "B": 1, "C": 2} if tags is None else tags
    w = int(round((TRAY_MM[0] + 2 * MARGIN_MM) * PPM))
    h = int(round((TRAY_MM[1] + 2 * MARGIN_MM) * PPM))
    tex = np.empty((h, w, 3), np.uint8)
    tex[:] = TABLE

    def px(x, y):
        return int(round((x + MARGIN_MM) * PPM)), int(round((y + MARGIN_MM) * PPM))

    d = aruco_dictionary("DICT_4X4_50")
    side, q = int(round(HYBRID_TAG_MM * PPM)), int(round(0.17 * HYBRID_TAG_MM * PPM))
    for x, y in dishes.values():
        cv2.circle(tex, px(x, y), int(HYBRID_DISH_R * PPM), PLATE_COLOR, -1, cv2.LINE_AA)
    for name, (x, y) in dishes.items():
        if tags.get(name) is None:
            continue
        m = cv2.aruco.generateImageMarker(d, tags[name], side, borderBits=1)
        m = cv2.cvtColor(np.minimum(m, TAG_PAPER[0]), cv2.COLOR_GRAY2BGR)
        x0, y0 = px(x - HYBRID_TAG_MM / 2, y + HYBRID_DISH_R - HYBRID_TAG_MM / 2)      # on the rim nearest the user
        cv2.rectangle(tex, (x0 - q, y0 - q), (x0 + side + q, y0 + side + q), TAG_PAPER, -1)
        tex[y0:y0 + side, x0:x0 + side] = m
    return cv2.GaussianBlur(tex, (0, 0), 0.8)


class ColorSegmenter:
    """Stands in for YOLOE in the tests: every blob of the plate colour is one detection."""
    info = "mock"

    def __init__(self, delay_s=0.0):
        self.delay_s, self.calls = delay_s, 0

    def warmup(self, image_size, n=5):
        pass

    def segment(self, image):
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        n, lab, st, _ = cv2.connectedComponentsWithStats((image.min(axis=2) > 228).astype(np.uint8))
        return [((lab == i).astype(np.uint8), 0.9) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 1500], self.delay_s


class PlaneRenderer:
    """Renders a textured plane through the distorted camera: every output pixel's ray is intersected with the plane."""

    def __init__(self, cam: SceneCamera, texture, origin_mm, ppm, background):
        ys, xs = np.mgrid[0:H, 0:W]
        n = cam.undistort_points(np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64))
        self.rays = np.column_stack([n, np.ones(len(n))]).T          # (3, N)
        self.tex, self.origin, self.ppm, self.bg = texture, np.asarray(origin_mm, float), float(ppm), background

    def render(self, Hpn, rng=None, noise=2.0, texture=None):
        tex = self.tex if texture is None else texture
        P = np.linalg.inv(Hpn) @ self.rays
        valid = P[2] > 1e-9
        X = np.where(valid, P[0] / np.where(valid, P[2], 1), -1e6)
        Y = np.where(valid, P[1] / np.where(valid, P[2], 1), -1e6)
        mx = ((X - self.origin[0]) * self.ppm).reshape(H, W).astype(np.float32)
        my = ((Y - self.origin[1]) * self.ppm).reshape(H, W).astype(np.float32)
        img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=self.bg)
        if rng is not None and noise:
            img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        return img


# The user's tray: ID 0 top-right, ID 2 bottom-left, ID 1 twice on the main diagonal (top-left, bottom-right).
DIAGONAL_PLACEMENTS = [(1, TAGS[0]), (0, TAGS[1]), (2, TAGS[2]), (1, TAGS[3])]
DIAGONAL_TRAY_TAGS = {0: list(TAGS[1]), 1: [list(TAGS[0]), list(TAGS[3])], 2: list(TAGS[2])}
DIAGONAL_HIDES = [(), (), (("#", 0),), (0,), (2, ("#", 3)), (), (("#", 3),)]   # a hand over some tags


def diagonal_tray_frames(cam, n=21, duration_s=6.0):
    """Scene frames of the diagonal layout while the head moves; some frames miss one or two tags."""
    r = tray_renderer(cam)
    out = []
    for k, t in enumerate(np.linspace(0.0, duration_s, n)):
        R, tv = head_pose(t)
        tex = tray_texture(hide_tags=DIAGONAL_HIDES[k % len(DIAGONAL_HIDES)], placements=DIAGONAL_PLACEMENTS)
        out.append(r.render(plane_to_norm(R, tv), texture=tex))
    return out


def tray_renderer(cam):
    return PlaneRenderer(cam, tray_texture(), (-MARGIN_MM, -MARGIN_MM), PPM, TABLE)


CHECKER_POSITIONS = [(x, y) for y in (-0.28, 0.0, 0.28) for x in (-0.95, -0.5, 0.0, 0.5, 0.95)]


def checkerboard_views(cam, positions=None, inner=(9, 6), square=25.0, rng=None, distance=390.0):
    """Checkerboard images through the camera: one per normalized position, tilted differently each time."""
    ppm, margin = 4.0, 15.0
    bw, bh = (inner[0] + 1) * square, (inner[1] + 1) * square
    tex = np.full((int((bh + 2 * margin) * ppm), int((bw + 2 * margin) * ppm), 3), 255, np.uint8)
    for r in range(inner[1] + 1):
        for c in range(inner[0] + 1):
            if (r + c) % 2 == 0:
                x0, y0 = int((margin + c * square) * ppm), int((margin + r * square) * ppm)
                tex[y0:y0 + int(square * ppm), x0:x0 + int(square * ppm)] = 0
    renderer = PlaneRenderer(cam, cv2.GaussianBlur(tex, (0, 0), 1.0), (-margin, -margin), ppm, (90, 90, 90))
    rng = rng if rng is not None else np.random.default_rng(5)
    out = []
    for k, (nx, ny) in enumerate(positions or CHECKER_POSITIONS):
        tilt = rot("x", 25 * ((k % 3) - 1)) @ rot("y", 25 * (((k // 3) % 3) - 1))
        T = unit([nx, ny, 1.0]) * distance - tilt @ np.array([bw / 2, bh / 2, 0.0])
        out.append(renderer.render(np.column_stack([tilt[:, 0], tilt[:, 1], T]), rng, noise=1.5))
    return out


# ---- eye ------------------------------------------------------------------------------------

def eye_image(g, rng, closed=False):
    """Eye camera frame for a unit gaze direction g (scene camera frame). closed: eyelid shut."""
    img = np.full((EYE_H, EYE_W), 150, np.float32)
    if closed:
        pts = np.array([[60, 125], [120, 135], [200, 136], [260, 126]], np.int32)
        cv2.polylines(img, [pts], False, 70, 3, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (int(EYE_C[0]), int(EYE_C[1])), (115, 62), 0, 0, 360, 215, -1, cv2.LINE_AA)
        d = np.array([-g[0], g[1]])                        # the eye camera faces the user: left-right mirrored
        cos_t = float(np.clip(g[2], 0.05, 1.0))
        c = EYE_C + EYE_R * d
        ang = math.degrees(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 1e-9 else 0.0
        cc = (float(c[0]), float(c[1]))
        cv2.ellipse(img, (cc, (2 * IRIS_R * cos_t, 2 * IRIS_R), ang), 95, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cc, (2 * PUPIL_R * cos_t, 2 * PUPIL_R), ang), 22, -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 3.0, img.shape)
    g8 = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def gaze_dir_from_norm(n):
    return unit([n[0], n[1], 1.0])


# ---- a gaze scenario on the tray --------------------------------------------------------------

DISH = {n: np.array(c) for n, c, _ in DISHES}
TRAY_SPOT = np.array([150.0, 250.0])
TRAY_MID = np.array([200.0, 250.0])
OUTSIDE = np.array([200.0, 420.0])        # on the table, in front of the tray

# (t_start, t_end, kind, a, b): 'hold' at a, 'move' from a to b
SCENARIO = [
    (0.00, 0.40, "hold", TRAY_SPOT, None),
    (0.40, 1.60, "hold", DISH["A"], None),
    (1.60, 1.65, "move", DISH["A"], DISH["B"]),
    (1.65, 2.80, "hold", DISH["B"], None),          # blink inside
    (2.80, 2.84, "move", DISH["B"], DISH["C"]),
    (2.84, 2.94, "hold", DISH["C"], None),          # a glance at C
    (2.94, 2.97, "move", DISH["C"], TRAY_MID),
    (2.97, 3.25, "hold", TRAY_MID, None),           # rests on the tray: C → A becomes a gaze shift via the tray
    (3.25, 3.30, "move", TRAY_MID, DISH["A"]),
    (3.30, 4.60, "hold", DISH["A"], None),
    (4.60, 4.65, "move", DISH["A"], DISH["C"]),     # crosses B for ~20 ms: no dwell, shows up in 'via'
    (4.65, 5.80, "hold", DISH["C"], None),          # tags hidden inside
    (5.80, 6.20, "hold", OUTSIDE, None),
]
DURATION = 6.2
BLINK = (2.10, 2.22)           # eyes closed: pupil invalid (inside the B fixation, shorter than BLINK_MAX)
OCCLUSION = (5.00, 5.18)       # a hand hides three tags: tray pose unknown (inside the C fixation)
# (dish, first sample on the dish, last sample on the dish, type): from the scenario geometry (dish radius 50 mm)
EXPECTED_DWELLS = [("A", 0.400, 1.623, "fixation"), ("B", 1.627, 2.818, "fixation"), ("C", 2.822, 2.950, "glance"),
                   ("A", 3.283, 4.611, "fixation"), ("C", 4.639, 5.800, "fixation")]
EXPECTED_TRANSITIONS = [("A", "B", "saccade"), ("B", "C", "saccade"), ("C", "A", "gaze_shift"), ("A", "C", "saccade")]
# Calibration targets around the tray, like the card held over it (tray mm)
CALIB_TARGETS_MM = [DISH["B"], (200.0, 15.0), (200.0, 290.0), (15.0, 150.0), (385.0, 150.0)]


def gaze_target(t: float, rng=None) -> np.ndarray:
    for t0, t1, kind, a, b in SCENARIO:
        if t0 <= t < t1 or (t1 == SCENARIO[-1][1] and t >= t1):
            p = a if kind == "hold" else a + (b - a) * (t - t0) / (t1 - t0)
            break
    p = np.array(p, float)
    if rng is not None:
        p = p + rng.normal(0, 1.0, 2)          # fixational jitter, mm
    return p


def timestamps(rate_hz, duration, jitter, rng, start=0.0):
    n = int(duration * rate_hz)
    t = start + np.arange(n) / rate_hz + rng.normal(0, jitter, n)
    return np.sort(np.clip(t, 0, None))
