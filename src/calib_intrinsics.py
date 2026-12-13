"""Pha 2a: scene-camera intrinsics (K + distortion) from the printed checkerboard.

    python -m src.calib_intrinsics                  # live, from cameras.scene
    python -m src.calib_intrinsics --images DIR     # from saved images (e.g. a calib/intrinsics_images/<time> folder)
    python -m src.calib_intrinsics --nominal        # TEMPORARY, no checkerboard: pinhole from intrinsics.nominal_fov_deg,
                                                    # no distortion. Tray points far from the image centre will be off.

Live keys: SPACE capture | A auto-capture on/off | C calibrate + save | U undistorted view on/off
           BACKSPACE drop the last capture | Q / ESC quit
Show the board close and far, tilted, and above all in the CORNERS of the frame: a 110° lens
bends most at the edges, and views that never reach the edges cannot measure that.
Result: calib/<intrinsics.file> (K, dist, image_size, model, rms_px, ...).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import ui
from .capture import start_cameras, stop_cameras
from .config import ConfigError, apply_runtime, calib_path, load_config, project_path, require
from .scene_camera import MODELS, SceneCamera, calibration_flags

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def board_object_points(inner, square_mm) -> np.ndarray:
    cols, rows = (int(v) for v in inner)
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return g


def find_corners(gray, inner, max_width=None, accurate=False):
    """Checkerboard inner corners (N,1,2) float32 in full-resolution px, or None.

    accurate=False: on a copy downscaled to max_width (fast, for the preview).
    accurate=True : full resolution with OpenCV's sub-pixel 'accuracy' mode (for captured views)."""
    pattern = tuple(int(v) for v in inner)
    if accurate:
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        return c.astype(np.float32).reshape(-1, 1, 2) if ok else None
    s = 1.0
    small = gray
    if max_width and gray.shape[1] > max_width:
        s = float(max_width) / gray.shape[1]
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCornersSB(small, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return (c.reshape(-1, 1, 2) / s).astype(np.float32) if ok else None


def calibrate(obj_points, img_points, image_size, model: str) -> dict:
    """K, dist, rms_px and per-view RMS (px). image_size = (width, height)."""
    if model not in MODELS:
        raise ConfigError(f"intrinsics.model='{model}' không hợp lệ; chọn một trong {MODELS}")
    flags = calibration_flags(model)
    if model == "fisheye":
        obj = [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_points]
        img = [i.reshape(-1, 1, 2).astype(np.float64) for i in img_points]
        rms, K, dist, rvecs, tvecs = cv2.fisheye.calibrate(obj, img, tuple(image_size), np.zeros((3, 3)),
                                                           np.zeros((4, 1)), flags=flags)
        proj = [cv2.fisheye.projectPoints(o, r, t, K, dist)[0] for o, r, t in zip(obj, rvecs, tvecs)]
    else:
        obj = [o.astype(np.float32) for o in obj_points]
        img = [i.astype(np.float32) for i in img_points]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, tuple(image_size), None, None, flags=flags)
        proj = [cv2.projectPoints(o, r, t, K, dist)[0] for o, r, t in zip(obj, rvecs, tvecs)]
    per_view = [float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1))))
                for p, i in zip(proj, img)]
    return {"K": K, "dist": np.asarray(dist).ravel(), "rms_px": float(rms), "per_view_rms_px": per_view}


def field_of_view(cam: SceneCamera) -> dict:
    """Angles between the rays of opposite frame edges (deg), measured through the calibrated lens."""
    w, h = cam.image_size
    e = np.array([[0, (h - 1) / 2], [w - 1, (h - 1) / 2], [(w - 1) / 2, 0], [(w - 1) / 2, h - 1],
                  [0, 0], [w - 1, h - 1]], dtype=np.float64)
    n = cam.undistort_points(e)
    a = cam.angle_deg(n[[0, 2, 4]], n[[1, 3, 5]])
    return {"horizontal": float(a[0]), "vertical": float(a[1]), "diagonal": float(a[2])}


def run_calibration(cfg: dict, views: list, image_size, images_dir=None) -> tuple:
    """views: list of corner arrays. Saves the intrinsics file; returns (SceneCamera, result dict, path)."""
    ic, cb = cfg["intrinsics"], cfg["checkerboard"]
    square = float(require(cb, "square_mm", "checkerboard"))
    obj = board_object_points(cb["inner_corners"], square)
    res = calibrate([obj] * len(views), views, image_size, ic["model"])
    cam = SceneCamera(res["K"], res["dist"], image_size, ic["model"], ic["undistort_max_iter"], ic["undistort_eps"])
    fov = field_of_view(cam)
    path = calib_path(cfg, "intrinsics")
    cam.save(path, {"rms_px": res["rms_px"], "n_views": len(views), "per_view_rms_px": res["per_view_rms_px"],
                    "inner_corners": list(cb["inner_corners"]), "square_mm": square, "fov_deg": fov,
                    "images_dir": str(images_dir) if images_dir else None})
    return cam, res, path, fov


def nominal(cfg: dict) -> int:
    """Stand-in intrinsics without a checkerboard: pinhole, principal point at the image centre, focal length
    from the lens's nominal field of view, zero distortion. Marked nominal: true in the file."""
    ic, sc = cfg["intrinsics"], cfg["cameras"]["scene"]
    fov = float(require(ic, "nominal_fov_deg", "intrinsics"))
    axis = require(ic, "nominal_fov_axis", "intrinsics")
    w, h = int(require(sc, "width", "cameras.scene")), int(require(sc, "height", "cameras.scene"))
    span = {"horizontal": w, "vertical": h, "diagonal": float(np.hypot(w, h))}.get(axis)
    if span is None:
        raise ConfigError("intrinsics.nominal_fov_axis phải là horizontal | vertical | diagonal")
    f = (span / 2.0) / np.tan(np.radians(fov) / 2.0)
    K = np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1]])
    cam = SceneCamera(K, np.zeros(5), (w, h), "pinhole", ic["undistort_max_iter"], ic["undistort_eps"])
    path = calib_path(cfg, "intrinsics")
    path.parent.mkdir(parents=True, exist_ok=True)
    fovs = field_of_view(cam)
    cam.save(path, {"nominal": True, "nominal_fov_deg": fov, "nominal_fov_axis": axis, "fov_deg": fovs})
    print(f"Intrinsics DANH NGHĨA (chưa calibrate bàn cờ): {w}x{h}, f={f:.1f} px, không méo, "
          f"góc nhìn ngang {fovs['horizontal']:.1f}°, chéo {fovs['diagonal']:.1f}°")
    print("CẢNH BÁO: ống kính góc rộng có méo; điểm xa tâm ảnh sẽ lệch. Làm calib_intrinsics thật khi có bàn cờ.")
    print(f"→ {path}")
    return 0


def print_result(res, fov, path, n):
    print(f"\nIntrinsics từ {n} ảnh: RMS reprojection {res['rms_px']:.3f} px")
    worst = np.argsort(res["per_view_rms_px"])[::-1][:3]
    print("  ảnh lệch nhất: " + ", ".join(f"#{i} {res['per_view_rms_px'][i]:.2f} px" for i in worst))
    K = res["K"]
    print(f"  fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}")
    print(f"  dist={np.array2string(res['dist'], precision=4)}")
    print(f"  góc nhìn đo được: ngang {fov['horizontal']:.1f}°, dọc {fov['vertical']:.1f}°, chéo {fov['diagonal']:.1f}°")
    print(f"→ {path}")


def from_images(cfg: dict, folder) -> int:
    folder = project_path(folder)
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"LỖI: {folder} không có ảnh", file=sys.stderr)
        return 1
    views, size = [], None
    for p in files:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if size is None:
            size = (g.shape[1], g.shape[0])
        elif (g.shape[1], g.shape[0]) != size:
            print(f"LỖI: {p.name} khác kích thước các ảnh khác", file=sys.stderr)
            return 1
        c = find_corners(g, cfg["checkerboard"]["inner_corners"], accurate=True)
        print(f"  {p.name}: {'OK' if c is not None else 'không thấy bàn cờ'}")
        if c is not None:
            views.append(c)
    if len(views) < int(cfg["intrinsics"]["min_views"]):
        print(f"LỖI: chỉ {len(views)} ảnh có bàn cờ, cần ít nhất intrinsics.min_views={cfg['intrinsics']['min_views']}",
              file=sys.stderr)
        return 1
    cam, res, path, fov = run_calibration(cfg, views, size, folder)
    print_result(res, fov, path, len(views))
    return 0


def live(cfg: dict) -> int:
    ic, cb = cfg["intrinsics"], cfg["checkerboard"]
    require(cb, "square_mm", "checkerboard")
    inner = cb["inner_corners"]
    min_views = int(ic["min_views"])
    img_dir = project_path(cfg["paths"]["calib_dir"]) / "intrinsics_images" / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    img_dir.mkdir(parents=True, exist_ok=True)
    cams = start_cameras(cfg, ["scene"], queue_len_override=0)
    cam_th = cams["scene"]
    win = "calib_intrinsics"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    views, files, hulls = [], [], []
    auto, show_undist = False, False
    last_auto_t, last_auto_c = 0.0, None
    calibrated, maps = None, None
    last_seq = -1
    corners = None
    msg = ""
    pacer = ui.Pacer(cfg["display"]["fps"])
    print(__doc__)
    try:
        while True:
            fr = cam_th.latest()
            if cam_th.finished:
                raise RuntimeError(f"camera cảnh đã dừng: {cam_th.error}")
            if fr is None or fr.seq == last_seq:
                if ui.key(5) in (ord("q"), ui.KEY_ESC):
                    break
                continue
            last_seq = fr.seq
            img = fr.image
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = (img.shape[1], img.shape[0])
            corners = find_corners(gray, inner, ic["detect_max_width"])

            capture = False
            if auto and corners is not None and time.perf_counter() - last_auto_t >= float(ic["auto_capture_interval_s"]):
                moved = (np.inf if last_auto_c is None else
                         float(np.mean(np.linalg.norm(corners.reshape(-1, 2) - last_auto_c.reshape(-1, 2), axis=1))))
                capture = moved >= float(ic["auto_capture_min_move_px"])

            if not pacer.due() and not capture:
                k = ui.key(1)
            else:
                vis = img.copy()
                if show_undist and maps is not None:
                    vis = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)
                else:
                    if hulls:
                        ov = vis.copy()
                        for h in hulls:
                            cv2.fillPoly(ov, [h], ui.GREEN)
                        vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)
                    if corners is not None:
                        cv2.drawChessboardCorners(vis, tuple(inner), corners, True)
                rows = [f"anh: {len(views)}/{min_views}   tu chup (A): {'BAT' if auto else 'tat'}   "
                        f"{'thay ban co' if corners is not None else 'KHONG thay ban co'}",
                        "SPACE chup | C calibrate+luu | U xem anh khu meo | BACKSPACE bo anh cuoi | Q thoat",
                        "Vung xanh = da co anh. Can phu ca cac GOC khung hinh."]
                if calibrated:
                    rows.append(calibrated)
                if msg:
                    rows.append(msg)
                ui.lines(vis, rows, (10, 28), 0.6)
                vis, _ = ui.fit_width(vis, cfg["display"]["max_width"])
                cv2.imshow(win, vis)
                k = ui.key(1)

            if k in (ord("q"), ui.KEY_ESC) or ui.window_closed(win):
                break
            if k == ord("a"):
                auto = not auto
            elif k == ord("u"):
                show_undist = not show_undist and maps is not None
            elif k == ui.KEY_BACKSPACE and views:
                views.pop()
                hulls.pop()
                Path(files.pop()).unlink(missing_ok=True)
                msg = f"da bo anh cuoi, con {len(views)}"
            elif k == ord("c"):
                if len(views) < min_views:
                    msg = f"can it nhat {min_views} anh (intrinsics.min_views)"
                else:
                    cam, res, path, fov = run_calibration(cfg, views, size, img_dir)
                    print_result(res, fov, path, len(views))
                    m1, m2, _ = cam.undistort_maps(float(ic["undistort_alpha"]))
                    maps = (m1, m2)
                    calibrated = (f"DA LUU: RMS {res['rms_px']:.3f} px, FOV ngang {fov['horizontal']:.0f} do, "
                                  f"doc {fov['vertical']:.0f} do (U: xem anh khu meo)")
            if k == ui.KEY_SPACE or capture:
                c = find_corners(gray, inner, accurate=True)
                if c is None:
                    msg = "khong lay duoc goc chinh xac o do phan giai goc: giu yen ban co roi chup lai"
                else:
                    p = img_dir / f"view_{len(files):03d}.png"
                    cv2.imwrite(str(p), img)
                    views.append(c)
                    files.append(p)
                    hulls.append(cv2.convexHull(c.reshape(-1, 2).astype(np.int32)))
                    last_auto_t, last_auto_c = time.perf_counter(), c
                    msg = f"da chup anh {len(views)}"
    except KeyboardInterrupt:
        pass
    finally:
        stop_cameras(cams)
        cv2.destroyAllWindows()
    if not calibrated:
        print(f"Chưa calibrate (cần phím C). Ảnh đã chụp: {img_dir} → có thể chạy: python -m src.calib_intrinsics --images {img_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 2a: intrinsics camera cảnh bằng bàn cờ")
    ap.add_argument("--images", help="thư mục ảnh bàn cờ đã chụp (thay cho camera)")
    ap.add_argument("--nominal", action="store_true",
                    help="TẠM: không cần bàn cờ, dùng góc nhìn danh nghĩa intrinsics.nominal_fov_deg, coi như không méo")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        if args.nominal:
            return nominal(cfg)
        return from_images(cfg, args.images) if args.images else live(cfg)
    except (ConfigError, RuntimeError, TimeoutError, cv2.error) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
