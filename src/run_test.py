"""The experiment: record test.duration_s seconds with both cameras, then process everything into
test_results/<YYYYmmdd_HHMMSS>/:

    report.txt            fixation k: đĩa A: giây thứ ...: số frame ... | gaze shift: đĩa A → đĩa B: ... s
    events.csv raw.csv    machine-readable results (Pha 4/5 formats)
    gaze_path_tray.png    the gaze path on the tray map, fixations numbered
    gaze_render.mp4       scene video with gaze, dishes and events + tray map
    pupil.avi scene.avi *_frames.csv scene_tracking.csv session.yaml calib/   (raw material, re-processable)

    python -m src.run_test                      # countdown test.countdown_s, then record test.duration_s
    python -m src.run_test --seconds 8
    python -m src.run_test --reprocess test_results/20261210_153000   # only process/report/render again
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
from .aoi import AoiClassifier, TrayLocator, dish_names, require_tray_mode, tray_tag_layout
from .capture import format_report, start_cameras, stop_cameras
from .config import ConfigError, apply_runtime, load_config, output_dir, require
from .events import EventDetector
from .gaze_pipeline import GazeMapper, load_gaze_calibration
from .jeo_pupil import PupilParams, crop_to_aspect_ratio, detect_pupil
from .overlay import render_all
from .process import process_session
from .report import write_report
from .scene_camera import SceneCamera
from .session import SessionRecorder


def check_prerequisites(cfg: dict) -> list:
    """Everything a test needs, checked before the cameras open. Returns the list of problems."""
    problems = []

    def check(fn):
        try:
            return fn()
        except (ConfigError, KeyError, TypeError, ValueError) as exc:
            problems.append(str(exc))
            return None

    cam = check(lambda: SceneCamera.load(cfg))
    gcal = check(lambda: load_gaze_calibration(cfg))
    check(lambda: tray_tag_layout(cfg))
    check(lambda: AoiClassifier(cfg))
    check(lambda: EventDetector(cfg["events"], dish_names(cfg)))
    if gcal is not None:
        check(lambda: GazeMapper(cfg, gcal))
    sc = cfg["cameras"]["scene"]
    if cam is not None and isinstance(sc.get("index"), int) and (sc.get("width"), sc.get("height")) != cam.image_size:
        problems.append(f"cameras.scene đang đặt {sc.get('width')}x{sc.get('height')} nhưng intrinsics calibrate ở "
                        f"{cam.image_size[0]}x{cam.image_size[1]}: calibrate lại hoặc đổi lại kích thước")
    return problems


class LivePreview:
    """Light preview before recording: tags seen, pupil, and where the gaze lands right now."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cam = SceneCamera.load(cfg)
        self.locator = TrayLocator(cfg, self.cam)
        self.classifier = AoiClassifier(cfg)
        self.mapper = GazeMapper(cfg, load_gaze_calibration(cfg))
        self.params = PupilParams.from_config(cfg["pupil_detector"])
        self.work = self.mapper.work

    def draw(self, cams, banner: str, analyse: bool):
        pf, sf = cams["pupil"].latest(), cams["scene"].latest()
        if pf is None or sf is None:
            return None
        scene = sf.image.copy()
        eye = ui.to_bgr(crop_to_aspect_ratio(pf.image, *self.work)).copy()
        info = []
        if analyse:
            pose = self.locator.locate(sf.image)
            for c in pose.corners_px:
                cv2.polylines(scene, [np.round(c).astype(np.int32)], True, ui.GREEN, 2, cv2.LINE_AA)
            pr = detect_pupil(pf.image, self.params)
            valid, n = self.mapper.map(pr)
            if pr.found:
                cv2.ellipse(eye, pr.ellipse, ui.GREEN if valid else ui.RED, 2)
            aoi = "invalid"
            if valid:
                q = self.cam.project(n)[0]
                if np.isfinite(q).all():
                    cv2.circle(scene, tuple(int(v) for v in q), 14, ui.CYAN, 3, cv2.LINE_AA)
                aoi = self.classifier.classify(*pose.to_mm(n)[0]) if pose.ok else "unknown"
            info = [f"tag khay: {pose.n_tags} (can >= {self.locator.min_tags})   dong tu: "
                    f"{'OK' if valid else 'MAT'} (conf {pr.conf:.2f})   dang nhin: {aoi}"]
        vis = ui.hstack([scene, eye], height=scene.shape[0])
        ui.lines(vis, [banner] + info, (10, 35), 0.9, ui.YELLOW)
        vis, _ = ui.fit_width(vis, self.cfg["display"]["max_width"])
        return vis


def record(cfg: dict, folder: Path, seconds: float, preview: bool) -> dict:
    cams = start_cameras(cfg, ["pupil", "scene"])
    win = "run_test"
    try:
        for th in cams.values():
            print(format_report(th.report))
        pv = LivePreview(cfg) if preview else None
        pacer = ui.Pacer(cfg["record"]["preview_fps"])
        countdown = float(cfg["test"]["countdown_s"])
        t_go = time.perf_counter() + countdown
        print(f"Bắt đầu ghi sau {countdown:g} s. Nhìn lần lượt các đĩa như kịch bản của bạn.")
        while time.perf_counter() < t_go:
            if pv and pacer.due():
                vis = pv.draw(cams, f"BAT DAU GHI SAU {t_go - time.perf_counter():.1f} s", analyse=True)
                if vis is not None:
                    cv2.imshow(win, vis)
            if ui.key(5) in (ord("q"), ui.KEY_ESC):
                raise KeyboardInterrupt
            for role, th in cams.items():
                if th.finished:
                    raise RuntimeError(f"camera {role} đã dừng: {th.error}")
        for th in cams.values():
            th.clear_queue()
        stats0 = {r: th.stats() for r, th in cams.items()}
        t0 = time.perf_counter()
        rec = SessionRecorder(cfg, folder, cams, t0)
        rec.start()
        print(f"ĐANG GHI {seconds:g} s ...", flush=True)
        t_end = t0 + seconds
        ended = []
        while time.perf_counter() < t_end and not ended:
            if pv and pacer.due():
                vis = pv.draw(cams, f"REC {time.perf_counter() - t0:4.1f} / {seconds:g} s", analyse=False)
                if vis is not None:
                    cv2.imshow(win, vis)
            ui.key(5)
            ended = [r for r, th in cams.items() if th.finished]
            for role in ended:
                if cams[role].report.get("backend") != "file" or cams[role].error is not None:
                    raise RuntimeError(f"camera {role} đã dừng khi đang ghi: {cams[role].error}")
        if ended:
            print(f"Video nguồn ({', '.join(ended)}) đã hết trước {seconds:g} s: dừng ghi sớm.")
        t_stop = time.perf_counter()
        dropped = {r: th.stats()["dropped"] - stats0[r]["dropped"] for r, th in cams.items()}
        meta = rec.stop(t_stop, {"kind": "run_test", "dropped_while_recording": dropped})
        print(f"Đã ghi: {meta['frames_written']} frame (scene bỏ {meta['scene_duplicates_skipped']} frame lặp)")
        if any(dropped.values()):
            print(f"CẢNH BÁO: mất frame vì hàng đợi đầy: {dropped}")
        return meta
    finally:
        stop_cameras(cams)
        cv2.destroyAllWindows()


def process_all(folder: Path, cfg: dict, render=True, use_current_calib=False) -> str:
    print("Xử lý ...")
    process_session(folder, cfg, use_current_calib)
    text = write_report(folder, cfg)
    if render:
        print("Render ...")
        for p in render_all(folder, cfg, use_current_calib=use_current_calib):
            print(f"  → {p}")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Thực nghiệm: ghi vài giây rồi xuất fixation / chuyển đĩa vào test_results/")
    ap.add_argument("--seconds", type=float, help="ghi đè test.duration_s")
    ap.add_argument("--reprocess", help="thư mục kết quả đã ghi: chỉ xử lý lại (sau khi đổi tham số)")
    ap.add_argument("--use-current-calib", action="store_true", help="khi --reprocess: dùng calib/ hiện tại")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        require_tray_mode(cfg, "run_test")
        if args.reprocess:
            folder = Path(args.reprocess)
        else:
            problems = check_prerequisites(cfg)
            if problems:
                print("CHƯA CHẠY ĐƯỢC, còn thiếu:", file=sys.stderr)
                for p in problems:
                    print(f"  - {p}", file=sys.stderr)
                return 1
            seconds = float(args.seconds if args.seconds is not None else require(cfg["test"], "duration_s", "test"))
            folder = output_dir(cfg, dt.datetime.now().strftime("%Y%m%d_%H%M%S"), key="test_results_dir")
            record(cfg, folder, seconds, preview=bool(cfg["record"]["preview"]) and not args.no_preview)
        text = process_all(folder, cfg, not args.no_render, args.use_current_calib)
    except KeyboardInterrupt:
        print("Đã huỷ.")
        return 1
    except (ConfigError, RuntimeError, TimeoutError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    print("\n" + text)
    print(f"Thư mục kết quả: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
