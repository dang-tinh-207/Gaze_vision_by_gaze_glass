"""Pha 3b: mark the tray outline and the dishes on a scene image → config.yaml (block 'setup_dishes').

    python -m src.setup_dishes                  # live: SPACE freezes the current scene frame
    python -m src.setup_dishes --image FILE     # a saved scene image (same resolution as the intrinsics)

On the frozen frame (at least aruco.min_tags tray tags visible):
  1. click the corners of the tray, in order, then ENTER
  2. for each dish of config.yaml 'dishes': click its centre, then a point on its rim where it
     touches the tray
BACKSPACE undo | R start again | SPACE (live) unfreeze | S or ENTER (at the end) save | Q / ESC quit without saving.
Clicks are mapped to tray millimetres through the homography of that frame, so the camera does not
have to stay where it was.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import cv2
import numpy as np

from . import ui
from .aoi import TrayLocator, dish_names, require_tray_mode
from .capture import start_cameras, stop_cameras
from .config import ConfigError, DEFAULT_CONFIG, apply_runtime, load_config, project_path, replace_config_block
from .scene_camera import SceneCamera

CIRCLE_POINTS = 72


class DishSetup:
    """Click sequence: tray polygon (any number ≥ 3, closed with finish_polygon()), then centre + rim per dish."""

    def __init__(self, names):
        self.names = list(names)
        self.reset()

    def reset(self):
        self.polygon: list = []
        self.polygon_done = False
        self.dishes: list = []              # [name, center (2,), radius or None]

    @property
    def done(self) -> bool:
        return self.polygon_done and len(self.dishes) == len(self.names) and self.dishes[-1][2] is not None

    def prompt(self) -> str:
        if not self.polygon_done:
            return f"Click cac GOC khay theo thu tu ({len(self.polygon)} diem), ENTER khi xong (>= 3)"
        if self.done:
            return "Xong. S hoac ENTER: luu vao config.yaml | BACKSPACE: sua | Q: thoat khong luu"
        if not self.dishes or self.dishes[-1][2] is not None:
            return f"Dia {self.names[len(self.dishes)]}: click TAM dia"
        return f"Dia {self.dishes[-1][0]}: click MEP dia (cho cham khay)"

    def click(self, mm) -> None:
        mm = np.asarray(mm, float).reshape(2)
        if not self.polygon_done:
            self.polygon.append(mm)
        elif self.done:
            return
        elif not self.dishes or self.dishes[-1][2] is not None:
            self.dishes.append([self.names[len(self.dishes)], mm, None])
        else:
            self.dishes[-1][2] = float(np.linalg.norm(mm - self.dishes[-1][1]))

    def finish_polygon(self) -> bool:
        if not self.polygon_done and len(self.polygon) >= 3:
            self.polygon_done = True
        return self.polygon_done

    def undo(self) -> None:
        if self.dishes:
            if self.dishes[-1][2] is not None:
                self.dishes[-1][2] = None
            else:
                self.dishes.pop()
        elif self.polygon_done:
            self.polygon_done = False
        elif self.polygon:
            self.polygon.pop()

    def block_text(self) -> str:
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        poly = "[" + ", ".join(f"[{p[0]:.1f}, {p[1]:.1f}]" for p in self.polygon) + "]"
        out = ["tray:", f"  polygon_mm: {poly}   # setup_dishes {stamp}",
               "dishes:                          # tên, tâm (mm), bán kính (mm). Đổi số đĩa/tên ở đây rồi chạy setup_dishes."]
        for name, c, r in self.dishes:
            out.append(f"  - {{name: {json.dumps(str(name), ensure_ascii=False)}, center_mm: [{c[0]:.1f}, {c[1]:.1f}], "
                       f"radius_mm: {r:.1f}}}")
        return "\n".join(out) + "\n"


def mm_to_px(pose, cam, mm) -> np.ndarray:
    return cam.project(pose.to_normalized(np.asarray(mm, float).reshape(-1, 2)))


def draw(img, pose, cam, st: DishSetup, scale):
    vis = img.copy()
    for c in pose.corners_px:
        cv2.polylines(vis, [np.round(c).astype(np.int32)], True, ui.GREEN, 2, cv2.LINE_AA)
    if st.polygon:
        P = np.round(mm_to_px(pose, cam, np.array(st.polygon))).astype(np.int32)
        cv2.polylines(vis, [P], st.polygon_done, ui.YELLOW, 2, cv2.LINE_AA)
        for p in P:
            cv2.circle(vis, tuple(map(int, p)), 4, ui.YELLOW, -1, cv2.LINE_AA)
    for name, c, r in st.dishes:
        p = mm_to_px(pose, cam, c)[0]
        ui.draw_cross(vis, p, ui.ORANGE)
        if r is not None:
            a = np.linspace(0, 2 * np.pi, CIRCLE_POINTS, endpoint=False)
            ring = np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])
            cv2.polylines(vis, [np.round(mm_to_px(pose, cam, ring)).astype(np.int32)], True, ui.ORANGE, 2, cv2.LINE_AA)
        ui.text(vis, f"{name}" + (f" r={r:.0f}mm" if r is not None else ""), (p[0] + 8, p[1] - 8), 0.7, ui.ORANGE, 2)
    vis, _ = (cv2.resize(vis, None, fx=scale, fy=scale), scale) if scale != 1.0 else (vis, 1.0)
    ui.lines(vis, [st.prompt(), f"tag thay: {pose.n_tags}  sai so tag: {pose.reproj_mm:.1f} mm",
                   "BACKSPACE: undo | R: lam lai | SPACE: bo dong bang (live) | Q: thoat"], (10, 28), 0.6)
    return vis


def summarize(st: DishSetup) -> str:
    lines = [f"Khay: {len(st.polygon)} đỉnh"]
    for name, c, r in st.dishes:
        lines.append(f"  đĩa {name}: tâm ({c[0]:.1f}, {c[1]:.1f}) mm, bán kính {r:.1f} mm")
    return "\n".join(lines)


def run(cfg: dict, image=None, config_path=None) -> int:
    cam = SceneCamera.load(cfg)
    locator = TrayLocator(cfg, cam)
    names = dish_names(cfg)
    if not names:
        raise ConfigError("config.yaml: 'dishes' chưa có đĩa nào (cần ít nhất tên đĩa)")
    st = DishSetup(names)
    cams = None
    if image is None:
        cams = start_cameras(cfg, ["scene"], queue_len_override=0)
    win = "setup_dishes"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    frozen, pose, scale = None, None, 1.0
    if image is not None:
        frozen = cv2.imread(str(project_path(image)))
        if frozen is None:
            raise ConfigError(f"không đọc được ảnh {image}")
    clicks = []
    cv2.setMouseCallback(win, lambda ev, x, y, *_: clicks.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    saved = False
    print(__doc__)
    try:
        while True:
            if frozen is None:
                fr = cams["scene"].latest()
                if fr is None:
                    ui.key(10)
                    continue
                cam.check_frame(fr.image.shape)
                live_pose = locator.locate(fr.image)
                vis, scale = ui.fit_width(fr.image.copy(), cfg["display"]["max_width"])
                ui.lines(vis, [f"tag khay thay: {live_pose.n_tags} (can >= {locator.min_tags})",
                               "SPACE: dong bang khung hinh nay de click | Q: thoat"], (10, 28), 0.7,
                         ui.GREEN if live_pose.ok else ui.RED)
                cv2.imshow(win, vis)
                k = ui.key(10)
                if k == ui.KEY_SPACE and live_pose.ok:
                    frozen, pose = fr.image.copy(), live_pose
                    clicks.clear()
            else:
                if pose is None:
                    cam.check_frame(frozen.shape)
                    pose = locator.locate(frozen)
                    if not pose.ok:
                        raise ConfigError(f"ảnh chỉ thấy {pose.n_tags} tag khay, cần ít nhất {locator.min_tags}")
                    _, scale = ui.fit_width(frozen, cfg["display"]["max_width"])
                while clicks:
                    x, y = clicks.pop(0)
                    raw = np.array([[x / scale, y / scale]])
                    st.click(pose.to_mm(cam.undistort_points(raw))[0])
                cv2.imshow(win, draw(frozen, pose, cam, st, scale))
                k = ui.key(20)
                if k == ui.KEY_BACKSPACE:
                    st.undo()
                elif k == ord("r"):
                    st.reset()
                elif k == ui.KEY_SPACE and image is None:
                    frozen, pose = None, None
                    continue
                elif k in ui.KEY_ENTER and not st.polygon_done:
                    st.finish_polygon()
                elif (k == ord("s") or k in ui.KEY_ENTER) and st.done:
                    replace_config_block("setup_dishes", st.block_text(), config_path)
                    out = project_path(cfg["paths"]["calib_dir"]) / "setup_dishes.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out), draw(frozen, pose, cam, st, 1.0))
                    print(summarize(st))
                    print(f"→ đã ghi vào {config_path or DEFAULT_CONFIG} (khối setup_dishes), ảnh: {out}")
                    saved = True
                    break
            if k in (ord("q"), ui.KEY_ESC) or ui.window_closed(win):
                break
    finally:
        if cams:
            stop_cameras(cams)
        cv2.destroyAllWindows()
    if not saved:
        print("Không lưu gì.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 3b: click khay + đĩa → config.yaml")
    ap.add_argument("--image", help="ảnh scene đã lưu (thay cho camera)")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        require_tray_mode(cfg, "setup_dishes")
        return run(cfg, args.image, args.config)
    except (ConfigError, RuntimeError, TimeoutError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
