"""Pha 6: visual check of a processed session.

- Live sessions without tray tracking: gaze_render.mp4 shows the recent 2D path in camera pixels.
- Tray sessions: the scene video with the gaze point, a trail, the dish circles and the current
  aoi/event; next to it a top-down tray map. The scene camera moves with the head, so the dish
  circles and the trail are re-projected into every frame through that frame's tray homography;
  on the tray map nothing moves except the gaze.
- gaze_path_tray.png: the whole gaze path in tray coordinates, fixations numbered.

    python -m src.overlay <session_folder> [--no-video] [--no-png]
"""
from __future__ import annotations

import argparse
import bisect
import math
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .aoi import LABEL_INVALID, LABEL_NONE, LABEL_TRAY, LABEL_UNKNOWN, dish_names, tray_tag_layout
from .config import ConfigError, apply_runtime, load_config
from .events import read_events, read_rows
from .gaze_pipeline import num
from .process import load_calibrations, read_tracking
from .report import number_dwells
from .session import SessionReader

# Presentation only (BGR).
DISH_COLORS = [(0, 140, 255), (255, 120, 0), (40, 180, 40), (180, 50, 180), (0, 200, 200), (120, 120, 255)]
LABEL_COLORS = {LABEL_TRAY: (150, 150, 150), LABEL_NONE: (90, 90, 90), LABEL_UNKNOWN: (0, 0, 220), LABEL_INVALID: (0, 0, 0)}
ARROW_BULGE = 0.22          # tray-map PNG: curve height / distance between the two dwells
ARROW_BULGE_STEP = 0.10     #   extra height for each repeat of the same dish pair
ARROW_HEAD_PX = 11
LABEL_STEP_PX = 16
LEGEND_ITEM_PX = 190
DRAW_BOUND_MARGIN = 1.2     # video: tray points re-projected beyond this × the frame's own extent are not drawn


def text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def label_color(label, dishes):
    if label in dishes:
        return DISH_COLORS[dishes.index(label) % len(DISH_COLORS)]
    return LABEL_COLORS.get(label, (255, 255, 255))


def circle_mm(center, r, n=64):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)])


class TrayCanvas:
    """Top-down tray map: tray coordinates (mm) → pixels."""

    def __init__(self, cfg: dict, px_per_mm: float | None = None, height: int | None = None):
        rc = cfg["render"]
        self.dishes = cfg["dishes"]
        self.names = dish_names(cfg)
        self.polygon = np.asarray(cfg["tray"]["polygon_mm"], dtype=float)
        try:
            self.tags = tray_tag_layout(cfg)
        except ConfigError:
            self.tags = {}
        pts = [self.polygon] + [circle_mm(d["center_mm"], d["radius_mm"], 16) for d in self.dishes]
        pts += [c for places in self.tags.values() for c in places]
        allp = np.vstack(pts)
        m = float(rc["tray_margin_mm"])
        self.mn = allp.min(axis=0) - m
        mx = allp.max(axis=0) + m
        span = mx - self.mn
        self.scale = float(px_per_mm) if px_per_mm else float(height) / span[1]
        self.size = (int(math.ceil(span[0] * self.scale)), int(math.ceil(span[1] * self.scale)))
        self.grid = float(rc["tray_grid_mm"])
        self._base = None

    def px(self, mm) -> np.ndarray:
        return np.round((np.asarray(mm, float).reshape(-1, 2) - self.mn) * self.scale).astype(np.int32)

    def base(self) -> np.ndarray:
        if self._base is None:
            w, h = self.size
            img = np.full((h, w, 3), 255, np.uint8)
            g0 = np.floor(self.mn / self.grid) * self.grid
            for x in np.arange(g0[0], self.mn[0] + w / self.scale, self.grid):
                X = int(round((x - self.mn[0]) * self.scale))
                cv2.line(img, (X, 0), (X, h), (235, 235, 235), 1)
            for y in np.arange(g0[1], self.mn[1] + h / self.scale, self.grid):
                Y = int(round((y - self.mn[1]) * self.scale))
                cv2.line(img, (0, Y), (w, Y), (235, 235, 235), 1)
            cv2.fillPoly(img, [self.px(self.polygon)], (225, 225, 225))
            cv2.polylines(img, [self.px(self.polygon)], True, (120, 120, 120), 2, cv2.LINE_AA)
            for tid, c in ((tid, c) for tid, places in self.tags.items() for c in places):
                cv2.fillPoly(img, [self.px(c)], (70, 70, 70))
                cv2.putText(img, str(tid), tuple(self.px(c.mean(axis=0))[0] + np.array([-5, 5])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            for i, d in enumerate(self.dishes):
                col = DISH_COLORS[i % len(DISH_COLORS)]
                ring = self.px(circle_mm(d["center_mm"], d["radius_mm"]))
                ov = img.copy()
                cv2.fillPoly(ov, [ring], col)
                img = cv2.addWeighted(ov, 0.18, img, 0.82, 0)
                cv2.polylines(img, [ring], True, col, 2, cv2.LINE_AA)
                c = self.px(d["center_mm"])[0]
                cv2.putText(img, str(d["name"]), (int(c[0]) - 8, int(c[1]) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2,
                            cv2.LINE_AA)
            self._base = img
        return self._base.copy()


class GazeSamples:
    """Gaze pixels and events already computed during a live or offline session."""

    def __init__(self, folder, cfg):
        self.folder = Path(folder)
        self.rows = read_rows(self.folder / "raw.csv")
        self.events = read_events(self.folder / "events.csv")
        self.dishes = dish_names(cfg)
        r = self.rows
        self.t = np.array([float(x["t"]) for x in r])
        self.valid = np.array([x["valid"] == "1" for x in r])
        self.aoi = [x["aoi"] for x in r]
        self.raw_px = np.array([[num(x["gaze_raw_x"]), num(x["gaze_raw_y"])] for x in r]).reshape(-1, 2)
        self.dt_med = float(np.median(np.diff(self.t))) if len(self.t) > 1 else 0.0
        self.dwells = number_dwells(self.events, self.dishes)

    def sample_at(self, t):
        i = bisect.bisect_left(self.t, t)
        cands = [j for j in (i - 1, i) if 0 <= j < len(self.t)]
        if not cands:
            return None
        j = min(cands, key=lambda k: abs(self.t[k] - t))
        return j if abs(self.t[j] - t) <= 2 * self.dt_med + 1e-9 else None

    def event_at(self, t):
        for k, ev in self.dwells:
            if ev.start <= t <= ev.end:
                return f"{ev.type} {k}: dia {ev.aoi_or_from} ({ev.duration:.2f} s)"
        for ev in self.events:
            if not ev.is_dwell and ev.start <= t <= ev.end:
                return f"{ev.type}: {ev.aoi_or_from} -> {ev.to} ({ev.duration:.2f} s)"
        return ""


class SessionData(GazeSamples):
    """Additional geometry for sessions with tray tracking."""

    def __init__(self, folder, cfg: dict, use_current_calib=False):
        super().__init__(folder, cfg)
        self.cfg = cfg
        self.reader = SessionReader(self.folder)
        self.cam, _, _ = load_calibrations(cfg, self.reader, use_current_calib)
        self.tracking = read_tracking(self.folder / "scene_tracking.csv")
        self.tray = np.array([[num(x["tray_X_mm"]), num(x["tray_Y_mm"])] for x in self.rows]).reshape(-1, 2)
        self.centroids = {}
        for k, ev in self.dwells:
            m = (self.t >= ev.start) & (self.t <= ev.end) & np.array([a == ev.aoi_or_from for a in self.aoi])
            m &= np.isfinite(self.tray[:, 0])
            if m.any():
                self.centroids[id(ev)] = self.tray[m].mean(axis=0)
        # normalized bound of the visible image, to avoid drawing wildly distorted far-away points
        w, h = self.cam.image_size
        corners = self.cam.undistort_points(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1],
                                                      [w / 2, 0], [w / 2, h - 1], [0, h / 2], [w - 1, h / 2]]))
        self.norm_bound = float(np.abs(corners).max()) * DRAW_BOUND_MARGIN

    def project_mm(self, pose, mm) -> np.ndarray | None:
        """Tray mm → raw px of the frame with this pose (NaN where outside the visible bound)."""
        if pose is None or not pose.ok:
            return None
        n = pose.to_normalized(mm)
        px = self.cam.project(n)
        px[np.abs(n).max(axis=1) > self.norm_bound] = np.nan
        return px


def draw_polyline_px(img, px, color, closed, scale, thick=2):
    if px is None:
        return
    p = px * scale
    ok = np.isfinite(p).all(axis=1)
    if ok.sum() < 2:
        return
    # split into runs of visible points
    runs, cur = [], []
    for q, good in zip(p, ok):
        if good:
            cur.append(q)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    if closed and ok.all():
        cv2.polylines(img, [np.round(p).astype(np.int32)], True, color, thick, cv2.LINE_AA)
        return
    for r in runs:
        if len(r) >= 2:
            cv2.polylines(img, [np.round(np.array(r)).astype(np.int32)], False, color, thick, cv2.LINE_AA)


def time_colors(tt, t0, t1):
    v = np.clip((np.asarray(tt) - t0) / max(1e-9, t1 - t0), 0, 1)
    return cv2.applyColorMap(np.round(v * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


def render_path_png(data: SessionData, out_path: Path) -> Path:
    cfg = data.cfg
    canvas = TrayCanvas(cfg, px_per_mm=cfg["render"]["tray_px_per_mm"])
    img = canvas.base()
    t0, t1 = (data.t[0], data.t[-1]) if len(data.t) else (0.0, 1.0)
    good = np.isfinite(data.tray[:, 0])
    tt, pts = data.t[good], data.tray[good]
    br = float(cfg["events"]["BLINK_MAX"])
    if len(pts) >= 2:
        P = canvas.px(pts)
        cols = time_colors(tt, t0, t1)
        for i in range(len(P) - 1):
            if tt[i + 1] - tt[i] <= br:
                cv2.line(img, tuple(map(int, P[i])), tuple(map(int, P[i + 1])), tuple(int(c) for c in cols[i]), 2,
                         cv2.LINE_AA)
    radius = {id(ev): int(6 + 10 * math.sqrt(max(ev.duration, 0))) for _, ev in data.dwells}
    # transitions as curved arrows between dwell centroids (bulging to the left of the direction of travel)
    by_end = {round(ev.end, 4): ev for _, ev in data.dwells}
    by_start = {round(ev.start, 4): ev for _, ev in data.dwells}
    pair_count = {}
    for ev in data.events:
        if ev.is_dwell:
            continue
        a, b = by_end.get(round(ev.start, 4)), by_start.get(round(ev.end, 4))
        if a is None or b is None or id(a) not in data.centroids or id(b) not in data.centroids:
            continue
        pa, pb = canvas.px(data.centroids[id(a)])[0], canvas.px(data.centroids[id(b)])[0]
        key = (a.aoi_or_from, b.aoi_or_from)
        n_prev = pair_count.get(key, 0)
        pair_count[key] = n_prev + 1
        apex = draw_curved_arrow(img, pa, pb, ARROW_BULGE + ARROW_BULGE_STEP * n_prev, radius[id(a)], radius[id(b)],
                                 (40, 40, 40))
        if apex is not None:
            text(img, f"{ev.duration:.2f}s", (int(apex[0]) - 18, int(apex[1]) - 6), 0.45, (255, 255, 255))
    shown = [(k, ev, canvas.px(data.centroids[id(ev)])[0]) for k, ev in data.dwells if id(ev) in data.centroids]
    for k, ev, p in shown:
        r = radius[id(ev)]
        col = label_color(ev.aoi_or_from, data.dishes)
        if ev.type == "fixation":
            cv2.circle(img, tuple(map(int, p)), r, col, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(map(int, p)), r, (20, 20, 20), 2, cv2.LINE_AA)
        else:
            cv2.circle(img, tuple(map(int, p)), r, col, 2, cv2.LINE_AA)
    placed = []                      # text boxes (x0, y0, x1, y1) already drawn
    for k, ev, p in shown:
        r = radius[id(ev)]
        s = f"{'F' if ev.type == 'fixation' else 'g'}{k}"
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x, y = int(p[0] + r + 3), int(p[1] + 5)
        # labels of dwells at the same place are stacked instead of drawn on top of each other
        while any(x < b[2] and b[0] < x + tw and y - th < b[3] and b[1] < y + 2 for b in placed):
            y += LABEL_STEP_PX
        placed.append((x, y - th, x + tw, y + 2))
        text(img, s, (x, y), 0.5)
    # time colour bar and legend
    legend = [f"{'F' if ev.type == 'fixation' else 'g'}{k} {ev.aoi_or_from} {ev.start:.2f}-{ev.end:.2f}s"
              for k, ev in data.dwells]
    per_line = max(1, img.shape[1] // LEGEND_ITEM_PX)
    leg_lines = [" | ".join(legend[i:i + per_line]) for i in range(0, len(legend), per_line)]
    h, w = img.shape[:2]
    bar_h = 64 + 18 * len(leg_lines)
    out = np.full((h + bar_h, w, 3), 255, np.uint8)
    out[:h] = img
    x0, x1 = 20, w - 20
    ramp = time_colors(np.linspace(t0, t1, max(2, x1 - x0)), t0, t1)
    for i, c in enumerate(ramp):
        cv2.line(out, (x0 + i, h + 25), (x0 + i, h + 40), tuple(int(v) for v in c), 1)
    cv2.putText(out, f"{t0:.1f} s", (x0, h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, f"{t1:.1f} s", (x1 - 50, h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, "F = fixation, g = glance, mui ten = chuyen dia + thoi gian (toa do khay, mm)", (x0, h + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    for i, s in enumerate(leg_lines):
        cv2.putText(out, s, (x0, h + 76 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), out)
    return out_path


def draw_curved_arrow(img, p0, p1, bulge, r0, r1, color, thick=2):
    """Quadratic curve p0 → p1 with an arrow head, trimmed to the circles of radius r0/r1. Returns the apex."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.hypot(*d))
    if L < 1:
        return None
    nrm = np.array([d[1], -d[0]]) / L
    c = (p0 + p1) / 2 + nrm * bulge * L
    s = np.linspace(0, 1, 40)[:, None]
    pts = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * c + s ** 2 * p1
    keep = (np.hypot(*(pts - p0).T) > r0 + 2) & (np.hypot(*(pts - p1).T) > r1 + 2)
    pts = pts[keep]
    if len(pts) < 2:
        return None
    cv2.polylines(img, [np.round(pts).astype(np.int32)], False, color, thick, cv2.LINE_AA)
    tip, prev = pts[-1], pts[-2]
    u = (tip - prev) / max(1e-9, float(np.hypot(*(tip - prev))))
    for ang in (np.radians(150), np.radians(-150)):
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        q = tip + (R @ u) * ARROW_HEAD_PX
        cv2.line(img, tuple(int(v) for v in np.round(tip)), tuple(int(v) for v in np.round(q)), color, thick, cv2.LINE_AA)
    return (1 - 0.5) ** 2 * p0 + 2 * 0.25 * c + 0.25 * p1


def render_video(data: SessionData, out_path: Path, panel: bool = True) -> Path:
    cfg = data.cfg
    rc = cfg["render"]
    fps, speed = float(rc["fps"]), float(rc["speed"])
    W, H = data.cam.image_size
    scale = float(rc["scene_width"]) / W if rc.get("scene_width") else 1.0
    sw, sh = int(round(W * scale)), int(round(H * scale))
    canvas = TrayCanvas(cfg, height=sh) if panel else None
    out_w = sw + (canvas.size[0] if canvas else 0)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*rc["fourcc"]), fps, (out_w, sh))
    if not writer.isOpened():
        raise RuntimeError(f"không tạo được {out_path} với codec {rc['fourcc']}")
    track_t = [s.t for s in data.tracking]
    cap = cv2.VideoCapture(str(data.reader.video_path("scene")))
    cur_i, cur_img = -1, np.zeros((H, W, 3), np.uint8)
    trail_s = float(rc["trail_s"])
    dish_rings = [circle_mm(d["center_mm"], d["radius_mm"]) for d in cfg["dishes"]]
    poly = np.asarray(cfg["tray"]["polygon_mm"], float)
    t_end = float(data.t[-1]) if len(data.t) else 0.0
    t_start = min(float(data.t[0]) if len(data.t) else 0.0, track_t[0] if track_t else 0.0)
    k = 0
    try:
        while True:
            t = t_start + k * speed / fps
            if t > t_end:
                break
            k += 1
            while cur_i + 1 < len(track_t) and track_t[cur_i + 1] <= t:
                ok, img = cap.read()
                if not ok:
                    break
                cur_i += 1
                cur_img = img
            pose = data.tracking[cur_i].pose if cur_i >= 0 else None
            frame = cv2.resize(cur_img, (sw, sh)) if scale != 1.0 else cur_img.copy()
            for i, ring in enumerate(dish_rings):
                draw_polyline_px(frame, data.project_mm(pose, ring), DISH_COLORS[i % len(DISH_COLORS)], True, scale)
            draw_polyline_px(frame, data.project_mm(pose, poly if len(poly) else np.zeros((0, 2))), (200, 200, 200),
                             True, scale, 1)
            # trail: tray points re-projected into this frame (stays on the tray while the head moves)
            m = (data.t >= t - trail_s) & (data.t <= t) & np.isfinite(data.tray[:, 0])
            if m.any() and pose is not None and pose.ok:
                draw_polyline_px(frame, data.project_mm(pose, data.tray[m]), (0, 255, 255), False, scale, 2)
            j = data.sample_at(t)
            aoi = data.aoi[j] if j is not None else ""
            if j is not None and data.valid[j] and np.isfinite(data.raw_px[j]).all():
                p = tuple(int(v) for v in np.round(data.raw_px[j] * scale))
                cv2.circle(frame, p, 12, label_color(aoi, data.dishes), 3, cv2.LINE_AA)
                cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
            n_tags = pose.n_tags if pose is not None else 0
            text(frame, f"t = {t:5.2f} s   aoi: {aoi or '-'}   tag: {n_tags}", (10, 28), 0.7,
                 label_color(aoi, data.dishes) if aoi in data.dishes else (255, 255, 255), 2)
            ev = data.event_at(t)
            if ev:
                text(frame, ev, (10, 58), 0.65, (255, 255, 255), 1)
            if canvas is not None:
                pan = canvas.base()
                if m.any():
                    P = canvas.px(data.tray[m])
                    cv2.polylines(pan, [P], False, (0, 200, 255), 2, cv2.LINE_AA)
                for kk, dw in data.dwells:
                    c = data.centroids.get(id(dw))
                    if c is not None and dw.start <= t:
                        q = canvas.px(c)[0]
                        cv2.circle(pan, tuple(map(int, q)), 9, label_color(dw.aoi_or_from, data.dishes), -1, cv2.LINE_AA)
                        text(pan, f"{'F' if dw.type == 'fixation' else 'g'}{kk}", (int(q[0]) + 8, int(q[1]) - 8), 0.45)
                if j is not None and np.isfinite(data.tray[j]).all():
                    q = canvas.px(data.tray[j])[0]
                    cv2.circle(pan, tuple(map(int, q)), 8, (0, 0, 255), -1, cv2.LINE_AA)
                text(pan, "ban do khay (co dinh)", (8, 20), 0.5, (255, 255, 255))
                frame = np.hstack([frame, pan])
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    return out_path


def draw_scene_gaze(frame, data, t, scale, trail_s, start):
    """Draw the latest continuous run of raw camera pixels. Never join across blinks or dropped samples."""
    j = data.sample_at(t)
    gap = min(0.1, 3 * data.dt_med)
    if j is None or abs(t - data.t[j]) > gap or not data.valid[j] or not np.isfinite(data.raw_px[j]).all():
        return "NO GAZE"
    h, w = frame.shape[:2]
    i = min(j, bisect.bisect_left(data.t, max(start, t - trail_s)))
    px = data.raw_px[i:j + 1] * scale
    good = data.valid[i:j + 1] & ((px >= 0) & (px < (w, h))).all(axis=1)
    if not good[-1]:
        return "OFF SCREEN"
    breaks = np.flatnonzero(~good[:-1] | (np.diff(data.t[i:j + 1]) > gap))
    points = np.rint(px[breaks[-1] + 1 if len(breaks) else 0:]).astype(np.int32)
    ink, cyan, red = (28, 20, 16), (240, 232, 35), (72, 54, 255)
    if len(points) > 1:
        cv2.polylines(frame, [points], False, ink, 6, cv2.LINE_AA)
        cv2.polylines(frame, [points], False, cyan, 3, cv2.LINE_AA)
    center = tuple(points[-1])
    cv2.circle(frame, center, 14, ink, 6, cv2.LINE_AA)
    cv2.circle(frame, center, 14, red, 3, cv2.LINE_AA)
    cv2.circle(frame, center, 5, ink, -1, cv2.LINE_AA)
    cv2.circle(frame, center, 3, (255, 255, 255), -1, cv2.LINE_AA)
    return f"AOI  {data.aoi[j]}    {data.event_at(t)}"


def render_scene_video(reader, cfg):
    """Resample scene frames by capture time, independent of the AVI frame rate or YOLO throughput."""
    folder = reader.folder
    if not (folder / "scene_frames.csv").is_file():
        raise ConfigError(f"{folder}: phiên này chưa ghi cảnh. Chạy lại src.run_live với --gaze-video.")
    for name in ("raw.csv", "events.csv"):
        if not (folder / name).is_file():
            raise ConfigError(f"{folder}: thiếu {name} để dựng video điểm nhìn.")
    recorded = reader.meta.get("config") or cfg
    data = GazeSamples(folder, recorded)
    if not len(data.t):
        raise ConfigError("raw.csv chưa có mẫu mắt để dựng video.")
    offset = float(recorded["timing"]["scene_latency_offset_s"])
    max_dt = float(recorded["aoi"]["max_scene_dt_s"])
    rc = cfg["render"]
    fps, speed, trail = float(rc["fps"]), float(rc["speed"]), float(rc["trail_s"])
    if not (fps > 0 and speed > 0 and trail >= 0):
        raise ConfigError("render.fps và render.speed phải dương, render.trail_s không được âm.")
    step = speed / fps
    out = folder / "gaze_render.mp4"
    with closing(reader.frames("scene")) as frames, TemporaryDirectory(dir=folder) as tmp:
        current = next(frames, None)
        if current is None:
            raise ConfigError("Phiên chưa có khung hình cảnh.")
        h, w = current[1].shape[:2]
        sw = int(rc.get("scene_width") or w) // 2 * 2
        sh = round(h * sw / w / 2) * 2
        scale = np.array([sw / w, sh / h])
        temp = Path(tmp) / out.name
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*rc["fourcc"]), fps, (sw, sh + 48))
        if not writer.isOpened():
            raise RuntimeError(f"Không tạo được {out} với codec {rc['fourcc']}")
        t0 = start = current[0]["t"] - offset
        k = 0
        try:
            while current is not None:
                row, image = current
                scene_t = row["t"] - offset
                current = next(frames, None)
                if current is None:
                    end = float(reader.meta.get("duration_s", scene_t + step)) - offset
                    until = max(scene_t + 1e-9, min(end, scene_t + max_dt))
                else:
                    # Each scene owns the interval up to the midpoint to the next capture.
                    until = (scene_t + current[0]["t"] - offset) / 2
                base = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
                while t0 + k * step < until:
                    t = t0 + k * step
                    frame = np.full((sh + 48, sw, 3), (33, 24, 17), np.uint8)
                    if abs(t - scene_t) <= max_dt:
                        frame[:sh] = base
                        status = draw_scene_gaze(frame[:sh], data, t, scale, trail, start)
                    else:
                        status = "NO SCENE"
                        start = t + step
                    text(frame, f"{t:6.2f} s    {status}", (14, sh + 31), min(0.62, sw / 1250))
                    writer.write(frame)
                    k += 1
        finally:
            writer.release()
        temp.replace(out)
    return out


def render_all(folder, cfg: dict, video=True, png=True, use_current_calib=False, panel=None) -> list:
    reader = SessionReader(folder)
    mode = reader.meta.get("aoi_mode", reader.meta.get("config", {}).get("aoi", {}).get("mode"))
    if mode == "hybrid" or (reader.meta.get("kind") == "run_live" and not (reader.folder / "scene_tracking.csv").exists()):
        if not video:
            raise ConfigError("Phiên này chỉ có thể dựng video 2D, không có tọa độ khay để vẽ PNG.")
        return [render_scene_video(reader, cfg)]
    data = SessionData(folder, cfg, use_current_calib)
    out = []
    if png:
        out.append(render_path_png(data, Path(folder) / "gaze_path_tray.png"))
    if video:
        out.append(render_video(data, Path(folder) / "gaze_render.mp4",
                                cfg["render"]["panel"] if panel is None else panel))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 6: render video điểm nhìn + bản đồ khay")
    ap.add_argument("session")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--no-panel", action="store_true", help="không ghép bản đồ khay cạnh video")
    ap.add_argument("--use-current-calib", action="store_true")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        for p in render_all(args.session, cfg, not args.no_video, not args.no_png, args.use_current_calib,
                            False if args.no_panel else None):
            print(f"→ {p}")
    except (ConfigError, RuntimeError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
