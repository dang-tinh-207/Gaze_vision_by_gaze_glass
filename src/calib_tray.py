"""Pha 3a: measure where the tray tags are glued, with the scene camera → config.yaml (block 'calib_tray').

    python -m src.calib_tray                 # live: look at the tray and move the head slowly
    python -m src.calib_tray --video FILE    # a recorded scene video
    python -m src.calib_tray --images DIR    # saved scene images (same resolution as the intrinsics)

Needs the scene intrinsics (calib_intrinsics), aruco.tag_size_mm (measured on the print) and the ids in
aruco.tray_tags (an id glued twice: [null, null]). Positions are not needed: that is what this measures.

Live keys: ENTER solve and show the result | S save (after ENTER) | C clear the collected frames | Q / ESC quit.
A frame is collected every calib_tray.sample_interval_s while at least calib_tray.min_tags_per_frame tray
tags are visible. Look at the tray from a few directions and distances; every tag should be seen often.

How: the printed size of a tag fixes the scale. Each frame gives a homography from the image to the tray
plane; each tag position is the rigid fit of its four corners mapped through those homographies. The two
are refined in turn until they agree (a small bundle adjustment on the plane). An id glued at several
places is told apart the same way TrayLocator does it at run time.

Output frame: tags upright on average (their top edges give the far direction, so glue them upright),
origin at the far-left corner of the rectangle around all tags, X to the right, Y towards the user.
The dish positions are expressed in this frame: run setup_dishes again after this.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ui
from .aoi import apply_h, assign_placements, make_detector, tag_copies, tag_corners_mm, require_tray_mode
from .capture import start_cameras, stop_cameras
from .config import (ConfigError, DEFAULT_CONFIG, apply_runtime, load_config, project_path,
                     replace_config_block, require)
from .scene_camera import SceneCamera

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")
# Levenberg–Marquardt internals (numerical method, not measurements)
LM_LAMBDA0, LM_LAMBDA_FACTOR, LM_LAMBDA_MAX = 1e-3, 10.0, 1e12
LM_STEP = 1e-6            # relative finite-difference step for the Jacobian
LM_DIAG_FLOOR = 1e-12     # keeps the damping term positive for parameters with a zero diagonal
LOOSE_FACTOR = 100.0      # the first stage only needs to be this much coarser than calib_tray.converge_mm


# ---- geometry ---------------------------------------------------------------------------------

def rigid_fit(local, world):
    """(centre (2,), angle_deg) of the rotation + translation taking tag-local corners onto world corners
    (least squares, no scale: the printed size is known). Angle convention as tag_corners_mm."""
    ml, mw = local.mean(axis=0), world.mean(axis=0)
    A = (local - ml).T @ (world - mw)
    th = math.atan2(A[0, 1] - A[1, 0], A[0, 0] + A[1, 1])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return mw - R @ ml, math.degrees(th)


def circular_mean_deg(angles) -> float:
    a = np.radians(np.asarray(angles, float))
    return float(math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class TrayTagSolver:
    """frames: list of [(tag_id, (4,2) normalized undistorted corners), ...] (tray ids only)."""

    def __init__(self, copies: dict, size_mm: float, settings: dict, ambiguity_ratio: float):
        self.copies = dict(copies)
        self.size = float(size_mm)
        self.local = tag_corners_mm((0.0, 0.0), self.size, 0.0)
        self.max_iter = int(require(settings, "max_iterations", "calib_tray"))
        self.converge = float(require(settings, "converge_mm", "calib_tray"))
        self.min_views = int(require(settings, "min_views_per_tag", "calib_tray"))
        self.ratio = float(ambiguity_ratio) if any(n > 1 for n in self.copies.values()) else None
        self.slots = [(i, k) for i in sorted(self.copies) for k in range(self.copies[i])]

    # -- helpers
    def corners(self, pose) -> np.ndarray:
        return tag_corners_mm(pose[:2], self.size, pose[2])

    def layout(self, poses) -> dict:
        return {i: [self.corners(poses[(i, k)]) for k in range(self.copies[i])] for i in self.copies}

    def frame_homography(self, frame, poses):
        """(H normalized → mm, slot per detection) for one frame with the current positions, or (None, None)."""
        if self.ratio is not None and any(self.copies[i] > 1 for i, _ in frame):
            pick = assign_placements(self.layout(poses), frame, [c for _, c in frame], self.ratio)
            if pick is None:
                return None, None
        else:
            pick = {n: 0 for n in range(len(frame))}
        slots = [(i, pick[n]) for n, (i, _) in enumerate(frame)]
        H, _ = cv2.findHomography(np.vstack([c for _, c in frame]),
                                  np.vstack([self.corners(poses[s]) for s in slots]), 0)
        if H is None or not np.isfinite(H).all():
            return None, None
        return H, slots

    # -- first guess
    def initial(self, frames) -> tuple:
        seen = defaultdict(int)
        for fr in frames:
            for i in {i for i, _ in fr}:
                seen[i] += 1
        unique = [i for i in self.copies if self.copies[i] == 1 and seen[i] > 0]
        if not unique:
            raise ConfigError("cần ít nhất một ID tag khay chỉ dán một chỗ và có xuất hiện trong các frame")
        ref = max(unique, key=lambda i: seen[i])
        poses = {(ref, 0): (0.0, 0.0, 0.0)}
        for _ in range(len(self.slots)):
            if len(poses) == len(self.slots):
                break
            cand = defaultdict(list)
            for fr in frames:
                known = [(i, c) for i, c in fr if self.copies[i] == 1 and (i, 0) in poses]
                if not known:
                    continue
                H, _ = cv2.findHomography(np.vstack([c for _, c in known]),
                                          np.vstack([self.corners(poses[(i, 0)]) for i, _ in known]), 0)
                if H is None:
                    continue
                for i, c in fr:
                    if all((i, k) in poses for k in range(self.copies[i])):
                        continue
                    centre, ang = rigid_fit(self.local, apply_h(H, c))
                    cand[i].append((centre[0], centre[1], ang))
            if not cand:
                break
            for i, obs in cand.items():
                obs = np.array(obs)
                n = self.copies[i]
                if n == 1:
                    poses[(i, 0)] = (float(np.median(obs[:, 0])), float(np.median(obs[:, 1])),
                                     circular_mean_deg(obs[:, 2]))
                    continue
                if len(obs) < n:
                    continue
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, self.max_iter, self.converge)
                _, lab, _ = cv2.kmeans(obs[:, :2].astype(np.float32), n, None, crit, n + 1, cv2.KMEANS_PP_CENTERS)
                lab = lab.ravel()
                for k in range(n):
                    g = obs[lab == k]
                    if len(g):
                        poses[(i, k)] = (float(np.median(g[:, 0])), float(np.median(g[:, 1])),
                                         circular_mean_deg(g[:, 2]))
        missing = [s for s in self.slots if s not in poses]
        if missing:
            raise ConfigError(f"không định vị được tag {missing}: tag đó chưa lần nào lọt vào cùng frame với một "
                              "tag chỉ dán một chỗ đã định vị. Nhìn sao cho thấy nó cùng các tag khác.")
        return ref, poses

    # -- refinement
    def solve(self, frames) -> dict:
        if not frames:
            raise ConfigError("chưa có frame nào")
        ref, poses = self.initial(frames)
        # 1) a few rounds of: homography per frame ↔ rigid fit per tag, to get every copy of a repeated id
        #    on its own place and everything roughly right
        for _ in range(self.max_iter):
            acc = defaultdict(list)
            for fr in frames:
                H, slots = self.frame_homography(fr, poses)
                if H is None:
                    continue
                for s, (_, c) in zip(slots, fr):
                    acc[s].append(apply_h(H, c))
            new = dict(poses)
            for s, mapped in acc.items():
                if s != (ref, 0):
                    centre, ang = rigid_fit(np.tile(self.local, (len(mapped), 1)), np.vstack(mapped))
                    new[s] = (float(centre[0]), float(centre[1]), ang)
            moved = max(float(np.abs(self.corners(new[s]) - self.corners(poses[s])).max()) for s in self.slots)
            poses = new
            if moved < LOOSE_FACTOR * self.converge:
                break
        # 2) bundle adjustment: camera pose per frame + tag positions, error measured in the image
        poses, iterations = self.bundle(frames, poses, ref)
        return self.finish(frames, poses, iterations)

    def bundle(self, frames, poses, ref):
        obs = []                                    # (slot list, (k*4, 2) observed normalized corners, rvec, tvec)
        for fr in frames:
            H, slots = self.frame_homography(fr, poses)
            if H is None:
                continue
            img = np.vstack([c for _, c in fr])
            obj = np.vstack([self.corners(poses[s]) for s in slots])
            ok, rvec, tvec = cv2.solvePnP(np.column_stack([obj, np.zeros(len(obj))]), img, np.eye(3), None,
                                          flags=cv2.SOLVEPNP_IPPE)
            if ok and tvec[2, 0] > 0:
                obs.append((slots, img, rvec.ravel(), tvec.ravel()))
        free = [s for s in self.slots if s != (ref, 0)]
        nt = 3 * len(free)

        def unpack(x):
            ps = dict(poses)
            for j, s in enumerate(free):
                ps[s] = tuple(x[3 * j:3 * j + 3])
            return ps

        def residuals(x):
            ps = unpack(x)
            out = []
            for f, (slots, img, _, _) in enumerate(obs):
                obj = np.vstack([self.corners(ps[s]) for s in slots])
                q = x[nt + 6 * f:nt + 6 * f + 6]
                proj, _ = cv2.projectPoints(np.column_stack([obj, np.zeros(len(obj))]), q[:3], q[3:], np.eye(3), None)
                out.append((proj.reshape(-1, 2) - img).ravel())
            return np.concatenate(out)

        x = np.concatenate([np.ravel([poses[s] for s in free])] + [np.r_[rv, tv] for _, _, rv, tv in obs])
        lam, r = LM_LAMBDA0, residuals(x)
        cost = float(r @ r)
        it = 0
        for it in range(1, self.max_iter + 1):
            J = np.empty((len(r), len(x)))
            for j in range(len(x)):
                dx = np.zeros_like(x)
                dx[j] = LM_STEP * max(1.0, abs(x[j]))
                J[:, j] = (residuals(x + dx) - r) / dx[j]
            A, g = J.T @ J, J.T @ r
            improved = False
            while lam < LM_LAMBDA_MAX:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A) + LM_DIAG_FLOOR), -g)
                r_new = residuals(x + step)
                if float(r_new @ r_new) < cost:
                    x, r, cost, lam, improved = x + step, r_new, float(r_new @ r_new), lam / LM_LAMBDA_FACTOR, True
                    break
                lam *= LM_LAMBDA_FACTOR
            if not improved:
                break
            moved = max((float(np.abs(self.corners(unpack(x)[s]) - self.corners(unpack(x - step)[s])).max())
                         for s in free), default=0.0)
            if moved < self.converge:
                break
        return unpack(x), it

    def finish(self, frames, poses, iterations) -> dict:
        views, resid, used = defaultdict(int), defaultdict(list), 0
        for fr in frames:
            H, slots = self.frame_homography(fr, poses)
            if H is None:
                continue
            used += 1
            for s, (_, c) in zip(slots, fr):
                views[s] += 1
                resid[s].append(np.linalg.norm(apply_h(H, c) - self.corners(poses[s]), axis=1))
        few = {s: views[s] for s in self.slots if views[s] < self.min_views}
        if few:
            raise ConfigError(f"tag thấy quá ít frame {few} (cần ≥ calib_tray.min_views_per_tag = {self.min_views})")
        # tray frame: tags upright on average, origin at the far-left corner of the box around all tags
        rot = circular_mean_deg([poses[s][2] for s in self.slots])
        th = math.radians(-rot)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        turned = {s: (R @ np.array(poses[s][:2]), wrap_deg(poses[s][2] - rot)) for s in self.slots}
        allc = np.vstack([tag_corners_mm(c, self.size, a) for c, a in turned.values()])
        origin = allc.min(axis=0)
        out = {s: (float(c[0] - origin[0]), float(c[1] - origin[1]), float(a)) for s, (c, a) in turned.items()}
        return {"poses": out, "views": dict(views), "used_frames": used, "frames": len(frames),
                "iterations": iterations,
                "rms_mm": {s: float(np.sqrt(np.mean(np.concatenate(resid[s]) ** 2))) for s in self.slots}}


# ---- output ------------------------------------------------------------------------------------

def block_text(result: dict, copies: dict) -> str:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    fmt = lambda p: f"[{p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}]"
    out = [f"  tray_tags:                     # calib_tray {stamp}: {result['used_frames']} frame; [x, y, góc]"]
    for i in sorted(copies):
        ps = [result["poses"][(i, k)] for k in range(copies[i])]
        val = fmt(ps[0]) if copies[i] == 1 else "[" + ", ".join(fmt(p) for p in ps) + "]"
        rms = max(result["rms_mm"][(i, k)] for k in range(copies[i]))
        out.append(f"    {i}: {val}{' ' * max(1, 30 - len(str(i)) - len(val))}# sai số {rms:.2f} mm")
    return "\n".join(out) + "\n"


def summarize(result: dict, copies: dict) -> str:
    rows = [f"Dùng {result['used_frames']}/{result['frames']} frame, {result['iterations']} vòng tinh chỉnh.",
            "  ID  bản   x (mm)   y (mm)   góc (°)  số frame  sai số RMS (mm)"]
    for i in sorted(copies):
        for k in range(copies[i]):
            x, y, a = result["poses"][(i, k)]
            rows.append(f"  {i:>2}  {k + 1:>3}  {x:7.1f}  {y:7.1f}  {a:8.1f}  {result['views'][(i, k)]:8d}"
                        f"  {result['rms_mm'][(i, k)]:8.2f}")
    return "\n".join(rows)


def draw_top_view(result: dict, size_mm: float, px_per_mm: float) -> np.ndarray:
    corners = {s: tag_corners_mm(p[:2], size_mm, p[2]) for s, p in result["poses"].items()}
    allc = np.vstack(list(corners.values()))
    pad = size_mm
    w = int(math.ceil((allc[:, 0].max() + 2 * pad) * px_per_mm))
    h = int(math.ceil((allc[:, 1].max() + 2 * pad) * px_per_mm))
    img = np.full((h, w, 3), 255, np.uint8)
    px = lambda p: np.round((np.asarray(p) + pad) * px_per_mm).astype(np.int32)
    cv2.arrowedLine(img, tuple(px([0, -pad / 2])), tuple(px([pad, -pad / 2])), (0, 0, 200), 2, tipLength=0.2)
    cv2.putText(img, "X", tuple(px([pad * 1.1, -pad / 2.5])), ui.FONT, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.arrowedLine(img, tuple(px([-pad / 2, 0])), tuple(px([-pad / 2, pad])), (0, 150, 0), 2, tipLength=0.2)
    cv2.putText(img, "Y (ve phia nguoi ngoi)", tuple(px([-pad / 2.5, pad * 1.3])), ui.FONT, 0.45, (0, 150, 0), 1,
                cv2.LINE_AA)
    for (i, k), c in corners.items():
        cv2.fillPoly(img, [px(c)], (60, 60, 60))
        cv2.line(img, tuple(px(c[0])), tuple(px(c[1])), (0, 200, 255), 2)       # top edge of the tag
        x, y, a = result["poses"][(i, k)]
        cv2.putText(img, f"ID {i}", tuple(px([x - size_mm / 3, y + 5])), ui.FONT, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.putText(img, f"({x:.0f}, {y:.0f})", tuple(px([x - size_mm / 2, y + size_mm * 0.8])), ui.FONT, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ---- sources -----------------------------------------------------------------------------------

class Collector:
    def __init__(self, cfg: dict, cam: SceneCamera):
        self.cam = cam
        self.detector = make_detector(cfg)
        self.copies = tag_copies(cfg)
        self.min_tags = int(require(cfg["calib_tray"], "min_tags_per_frame", "calib_tray"))
        self.frames = []

    def detect(self, image):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return [], []
        keep = [(int(i), c.reshape(4, 2).astype(np.float64)) for i, c in zip(ids.ravel(), corners)
                if int(i) in self.copies]
        return keep, corners

    def add(self, image) -> int:
        """Adds the frame if it shows enough tray tags; returns the number of tray tags seen."""
        self.cam.check_frame(image.shape)
        tags, _ = self.detect(image)
        if len(tags) >= self.min_tags:
            self.frames.append([(i, self.cam.undistort_points(c)) for i, c in tags])
        return len(tags)


def make_solver(cfg: dict) -> TrayTagSolver:
    a = cfg["aruco"]
    copies = tag_copies(cfg)
    ratio = require(a, "duplicate_ambiguity_ratio", "aruco") if any(n > 1 for n in copies.values()) else None
    return TrayTagSolver(copies, float(require(a, "tag_size_mm", "aruco")), cfg["calib_tray"], ratio)


def save(cfg: dict, result: dict, config_path=None) -> Path:
    copies = tag_copies(cfg)
    replace_config_block("calib_tray", block_text(result, copies), config_path)
    out = project_path(cfg["paths"]["calib_dir"]) / "calib_tray.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_top_view(result, float(cfg["aruco"]["tag_size_mm"]),
                                        float(require(cfg["calib_tray"], "preview_px_per_mm", "calib_tray"))))
    print(f"→ đã ghi aruco.tray_tags vào {config_path or DEFAULT_CONFIG} (khối calib_tray), sơ đồ: {out}")
    print("Toạ độ khay đã đổi: chạy lại python -m src.setup_dishes để khai báo lại vị trí đĩa.")
    return out


def from_files(cfg: dict, video=None, images=None, config_path=None, write=True) -> int:
    cam = SceneCamera.load(cfg)
    col = Collector(cfg, cam)
    interval = float(require(cfg["calib_tray"], "sample_interval_s", "calib_tray"))
    if images:
        files = sorted(p for p in Path(project_path(images)).iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not files:
            raise ConfigError(f"không có ảnh nào trong {images}")
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                raise ConfigError(f"không đọc được ảnh {f}")
            col.add(img)
        total = len(files)
    else:
        cap = cv2.VideoCapture(str(project_path(video)))
        if not cap.isOpened():
            raise ConfigError(f"không mở được video {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            raise ConfigError(f"video {video} không ghi fps")
        step, total, n = max(1, int(round(fps * interval))), 0, 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if n % step == 0:
                col.add(img)
                total += 1
            n += 1
        cap.release()
    print(f"{len(col.frames)}/{total} frame thấy ≥ {col.min_tags} tag khay.")
    result = make_solver(cfg).solve(col.frames)
    print(summarize(result, col.copies))
    if write:
        save(cfg, result, config_path)
    return 0


def live(cfg: dict, config_path=None) -> int:
    cam = SceneCamera.load(cfg)
    col = Collector(cfg, cam)
    solver = make_solver(cfg)
    interval = float(require(cfg["calib_tray"], "sample_interval_s", "calib_tray"))
    px_per_mm = float(require(cfg["calib_tray"], "preview_px_per_mm", "calib_tray"))
    cams = start_cameras(cfg, ["scene"], queue_len_override=0)
    win, top_win = "calib_tray", "calib_tray: so do tag"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    last_t, last_seq, result = -1e9, None, None
    print(__doc__)
    try:
        while True:
            fr = cams["scene"].latest()
            if fr is None:
                ui.key(10)
                continue
            seen, raw = col.detect(fr.image)
            if fr.seq != last_seq and time.perf_counter() - last_t >= interval:
                last_seq = fr.seq
                if col.add(fr.image) >= col.min_tags:
                    last_t = time.perf_counter()
            vis = fr.image.copy()
            if raw:
                cv2.aruco.drawDetectedMarkers(vis, raw)
            vis, _ = ui.fit_width(vis, cfg["display"]["max_width"])
            counts = defaultdict(int)
            for f in col.frames:
                for i, _ in f:
                    counts[i] += 1
            ui.lines(vis, [f"tag khay dang thay: {len(seen)}   frame da lay: {len(col.frames)}",
                           "so lan thay moi ID: " + "  ".join(f"{i}:{counts[i]}" for i in sorted(col.copies)),
                           "Nhin khay tu vai huong, cu dong dau cham | ENTER: tinh | S: luu | C: xoa | Q: thoat"],
                     (10, 28), 0.6, ui.GREEN if len(seen) >= col.min_tags else ui.RED)
            cv2.imshow(win, vis)
            k = ui.key(10)
            if k in ui.KEY_ENTER:
                try:
                    result = solver.solve(col.frames)
                    print(summarize(result, col.copies))
                    cv2.imshow(top_win, draw_top_view(result, solver.size, px_per_mm))
                except ConfigError as exc:
                    result = None
                    print(f"Chưa tính được: {exc}")
            elif k == ord("s"):
                if result is None:
                    print("Bấm ENTER để tính trước khi lưu.")
                else:
                    save(cfg, result, config_path)
                    break
            elif k == ord("c"):
                col.frames.clear()
                result = None
            elif k in (ord("q"), ui.KEY_ESC) or ui.window_closed(win):
                print("Không lưu gì.")
                break
    finally:
        stop_cameras(cams)
        cv2.destroyAllWindows()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 3a: đo vị trí tag khay bằng camera cảnh → config.yaml")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", help="video camera cảnh đã quay (thay cho camera)")
    src.add_argument("--images", help="thư mục ảnh camera cảnh (thay cho camera)")
    ap.add_argument("--no-save", action="store_true", help="chỉ in kết quả, không ghi config.yaml")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        require_tray_mode(cfg, "calib_tray")
        if args.video or args.images:
            return from_files(cfg, args.video, args.images, args.config, write=not args.no_save)
        return live(cfg, args.config)
    except (ConfigError, RuntimeError, TimeoutError, cv2.error) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
