"""Pha 7: realtime. Prints the dish being looked at and every finished event while running, and
writes raw.csv + events.csv (and with live.record_video the two videos) into outputs/sessions/<time>/.

    python -m src.run_live
    python -m src.run_live --gaze-video   # record scene and render gaze_render.mp4 on exit
Keys: D display on/off | Q quit | A/B/C mark a known gaze target | SPACE pause scoring.

Each pupil sample waits until a scene frame at or after its time has been analysed (or until
aoi.max_scene_dt_s has passed), so it is matched like in offline processing. The printed aoi
therefore lags the eye by up to that much plus the processing time.

With aoi.mode hybrid the scene thread runs ArUco + YOLOE (hybrid_aoi.py) on the newest camera frame and
skips older waiting ones, so a slow model lowers the scene rate but never builds up delay. The speed of
every step is printed at the end and saved in session.yaml ('benchmark').
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import math
import sys
import threading
import time

import cv2
import numpy as np

from . import ui
from .annotate import marks_to_segments, write_gt
from .aoi import AoiClassifier, TrayLocator, aoi_mode, dish_names
from .capture import FpsMeter, format_report, start_cameras, stop_cameras
from .config import ConfigError, apply_runtime, load_config, output_dir, require, save_yaml
from .events import EVENT_COLUMNS, EventDetector, label_of
from .evaluate import evaluate
from .gaze_pipeline import GazeMapper, RawBuilder, RawWriter, SceneState, SceneTimeline, load_gaze_calibration
from .hybrid_aoi import STAGES, HybridLocator, draw_scene, mean_p95
from .jeo_pupil import PupilParams, crop_to_aspect_ratio, detect_pupil
from .overlay import DISH_COLORS, circle_mm, render_all
from .scene_camera import SceneCamera
from .session import copy_calibrations, session_meta, writer_for

# The scene timeline keeps this many matching windows (aoi.max_scene_dt_s) of frames.
TIMELINE_WINDOWS = 4


class Speed:
    """Processing times and rates. Scene fields are written by the scene thread, pupil fields by the main one."""

    def __init__(self, window_s: float):
        self.scene_ms = {}                                  # stage → [ms, ...]
        self.scene_latency_ms, self.pupil_ms, self.pupil_latency_ms = [], [], []
        self.unique = self.superseded = 0                   # scene frames: not duplicates / skipped for a newer one
        self.unique_fps, self.scene_fps, self.pupil_fps = FpsMeter(window_s), FpsMeter(window_s), FpsMeter(window_s)
        self.last_yolo_ms = None

    def scene_arrived(self, t_capture):
        self.unique += 1
        self.unique_fps.add(t_capture)

    def scene_done(self, t0, t1, t_capture, stages: dict):
        for k, v in {**stages, "total": 1000.0 * (t1 - t0)}.items():
            self.scene_ms.setdefault(k, []).append(v)
        self.scene_latency_ms.append(1000.0 * (t1 - t_capture))
        self.scene_fps.add(t1)
        self.last_yolo_ms = stages.get("yolo")

    def pupil_done(self, t0, t1, t_capture):
        self.pupil_ms.append(1000.0 * (t1 - t0))
        self.pupil_latency_ms.append(1000.0 * (t1 - t_capture))
        self.pupil_fps.add(t1)

    def summary(self, duration_s: float, stats: dict, pupil_skipped: int) -> dict:
        n = len(self.scene_latency_ms)
        total = mean_p95(self.scene_ms.get("total", []))
        return {"duration_s": duration_s,
                "fps": {"pupil_capture": stats["pupil"]["frames"] / duration_s,
                        "pupil_processed": len(self.pupil_ms) / duration_s,
                        "scene_capture": stats["scene"]["frames"] / duration_s,
                        "scene_unique": self.unique / duration_s,
                        "scene_processed": n / duration_s,
                        "scene_capacity_while_running": 1000.0 / total["mean"] if total else None},
                "scene_ms": {k: mean_p95(v) for k, v in self.scene_ms.items()},
                "scene_latency_ms": mean_p95(self.scene_latency_ms),
                "pupil_ms": mean_p95(self.pupil_ms), "pupil_latency_ms": mean_p95(self.pupil_latency_ms),
                "dropped": {"scene_superseded": self.superseded, "scene_queue_full": stats["scene"]["dropped"],
                            "pupil_queue_full": stats["pupil"]["dropped"], "pupil_lag": pupil_skipped}}


def format_speed(b: dict) -> str:
    f, d = b["fps"], b["dropped"]
    cap = f["scene_capacity_while_running"]
    rows = [f"TỐC ĐỘ trong {b['duration_s']:.1f} s",
            f"  mắt : camera {f['pupil_capture']:.1f} fps → xử lý {f['pupil_processed']:.1f} fps",
            f"  cảnh: camera {f['scene_capture']:.1f} fps, ảnh thật {f['scene_unique']:.1f} fps → xử lý "
            f"{f['scene_processed']:.1f} fps" + (f" (năng lực {cap:.1f} fps)" if cap else "")]
    named = [(f"cảnh/{k}", b["scene_ms"][k]) for k in STAGES if k in b["scene_ms"]]
    named += [("cảnh: trễ từ lúc chụp", b["scene_latency_ms"]), ("mắt: xử lý", b["pupil_ms"]),
              ("mắt: trễ từ lúc chụp", b["pupil_latency_ms"])]
    rows += [f"  {n:22s} trung bình {v['mean']:7.2f} ms | P95 {v['p95']:7.2f} ms" for n, v in named if v]
    rows.append(f"  frame bỏ: cảnh {d['scene_superseded']} (có ảnh mới hơn) + {d['scene_queue_full']} (hàng đợi đầy) | "
                f"mắt {d['pupil_lag']} (trễ) + {d['pupil_queue_full']} (hàng đợi đầy)")
    return "\n".join(rows)


def match_window_hint(b: dict, max_dt: float) -> str | None:
    """A pupil sample is decided max_dt after its capture, with the scenes finished by then. Scenes arriving
    later than that (latency + interval > 2 * max_dt) leave samples without a match: unknown."""
    if not b["scene_latency_ms"] or not b["fps"]["scene_processed"]:
        return None
    need = (b["scene_latency_ms"]["p95"] / 1000.0 + 1.0 / b["fps"]["scene_processed"]) / 2.0
    if need <= max_dt:
        return None
    return (f"  ⚠ xử lý cảnh quá chậm so với aoi.max_scene_dt_s = {max_dt:g}: một phần mẫu bị 'unknown'. "
            f"Tăng tốc, hoặc đặt ≥ {math.ceil(need * 20) / 20:g} (nhãn trễ hơn và kém chính xác khi đầu/đĩa chuyển động)")


def score_gaze(folder, cfg, marks, end):
    """Use only explicitly marked time ranges. SPACE starts a gap between targets."""
    segments = [(s, e, label) for s, e, label in marks_to_segments(marks, end) if label is not None]
    if not segments:
        return None
    write_gt(folder / "gt.csv", segments)
    result = evaluate(folder, cfg)
    n = result["n"]
    correct = int(np.trace(result["confusion"]))
    return {"correct": correct, "samples": n, "accuracy": correct / n if n else None,
            "exclude_invalid": bool(cfg["evaluate"]["exclude_invalid"])}


def describe(ev) -> str:
    if ev.is_dwell:
        return (f"{ev.type}: {ev.aoi_or_from} từ giây {ev.start:.2f}, {ev.duration:.2f} s, "
                f"{ev.n_samples} frame pupil")
    return f"{ev.type}: đĩa {ev.aoi_or_from} → đĩa {ev.to}, {ev.duration:.2f} s (qua {ev.via or '-'})"


class LivePipeline:
    """Pupil samples → raw rows → events, matched with the scene timeline filled by another thread."""

    def __init__(self, cfg: dict, folder, t0: float, locator=None):
        self.cfg, self.folder, self.t0 = cfg, folder, t0
        self.cam = SceneCamera.load(cfg)
        self.hybrid = aoi_mode(cfg) == "hybrid"
        self.mapper = GazeMapper(cfg, load_gaze_calibration(cfg))
        self.max_dt = float(cfg["aoi"]["max_scene_dt_s"])
        scene_fps = float(cfg["cameras"]["scene"]["fps"])
        self.timeline = SceneTimeline(maxlen=max(2, math.ceil(TIMELINE_WINDOWS * self.max_dt * scene_fps)))
        self.builder = RawBuilder(cfg, self.cam, None if self.hybrid else AoiClassifier(cfg), self.timeline)
        self.detector = EventDetector(cfg["events"], dish_names(cfg))
        self.params = PupilParams.from_config(cfg["pupil_detector"])
        self.offset = float(cfg["timing"]["scene_latency_offset_s"])
        # last of the settings: in hybrid mode this loads the model (seconds)
        self.locator = locator or (HybridLocator(cfg) if self.hybrid else TrayLocator(cfg, self.cam))
        self.raw = RawWriter(folder / "raw.csv")
        self._ev_f = open(folder / "events.csv", "w", newline="", encoding="utf-8")
        self._ev_w = csv.DictWriter(self._ev_f, fieldnames=EVENT_COLUMNS)
        self._ev_w.writeheader()
        self.pending = collections.deque()
        self.events = []
        self.last_row = None
        self.last_pupil = None          # (Frame, PupilResult, valid, norm)
        self.n_rows = 0
        self.speed = Speed(float(cfg["capture"]["fps_window_s"]))

    # scene thread
    def add_scene(self, image, t_abs: float, seq: int):
        if self.hybrid:
            self.cam.check_frame(image.shape)         # the gaze pixel and the masks must share one image
        t = time.perf_counter()
        pose = self.locator.locate(image)
        self.timeline.add(SceneState(t_abs - self.t0 - self.offset, seq, pose))     # time of capture, not of now
        self.speed.scene_done(t, time.perf_counter(), t_abs, getattr(pose, "ms", {}))
        return pose

    # main thread
    def add_pupil(self, frame):
        t = time.perf_counter()
        pr = detect_pupil(frame.image, self.params)
        valid, norm = self.mapper.map(pr)
        self.speed.pupil_done(t, time.perf_counter(), frame.t)
        self.pending.append((frame.t - self.t0, frame.seq, pr, valid, norm))
        self.last_pupil = (frame, pr, valid, norm)

    def drain(self, now_rel: float, force=False) -> list:
        """Build the rows whose scene match is settled; returns the events that finished."""
        out = []
        latest = self.timeline.latest()
        while self.pending:
            t = self.pending[0][0]
            if not (force or (latest is not None and latest.t >= t) or now_rel - t >= self.max_dt):
                break
            t, seq, pr, valid, norm = self.pending.popleft()
            row = self.builder.row(t, seq, pr, valid, norm)
            self.raw.write(row)
            self.last_row = row
            self.n_rows += 1
            out += self.detector.push(t, label_of({"aoi": row["aoi"], "valid": str(row["valid"])}))
        if force:
            out += self.detector.flush()
        for ev in out:
            self._ev_w.writerow(ev.row())
        if out:
            self._ev_f.flush()
        self.events += out
        return out

    def close(self):
        self.raw.close()
        self._ev_f.close()


def console_key():
    """A key pressed in the console window (Windows), lower case; None if none."""
    try:
        import msvcrt
    except ImportError:
        return None
    if msvcrt.kbhit():
        ch = msvcrt.getwch()
        return ch.lower()
    return None


def draw_hybrid(pipe: LivePipeline, scene_state, cfg):
    sf, scene = scene_state
    img, scale = ui.fit_width(sf.image, cfg["live"]["display_width"])
    if scale == 1.0:
        img = img.copy()
    lp, cur, sp = pipe.last_pupil, pipe.detector.current(), pipe.speed
    aoi = pipe.last_row["aoi"] if pipe.last_row else "-"
    draw_scene(img, scene, aoi, scale)
    if lp is not None and lp[2]:
        q = pipe.cam.project(lp[3])[0] * scale
        if np.isfinite(q).all() and np.abs(q).max() < 1e5:
            cv2.circle(img, tuple(int(v) for v in q), 12, ui.CYAN, 3, cv2.LINE_AA)
    if lp is not None:
        eye = ui.to_bgr(crop_to_aspect_ratio(lp[0].image, *pipe.mapper.work)).copy()
        if lp[1].found:
            cv2.ellipse(eye, lp[1].ellipse, ui.GREEN if lp[2] else ui.RED, 2)
        eye = cv2.resize(eye, (img.shape[1] // 4, img.shape[1] // 4 * eye.shape[0] // eye.shape[1]))
        img[-eye.shape[0]:, -eye.shape[1]:] = eye
    ui.lines(img, [f"DANG NHIN: {aoi}", f"dwell: {cur[0]} {pipe.detector.last_valid_t - cur[1]:.1f} s" if cur else "dwell: -"],
             (10, 30), 0.8, ui.YELLOW)
    yolo = f"{sp.last_yolo_ms:.0f} ms" if sp.last_yolo_ms is not None else "-"
    ui.lines(img, [f"canh: that {sp.unique_fps.fps():.1f} fps, xu ly {sp.scene_fps.fps():.1f} fps, YOLO {yolo}",
                   f"mat: xu ly {sp.pupil_fps.fps():.0f} fps"], (10, img.shape[0] - 35), 0.55, ui.WHITE)
    return img


def draw(pipe: LivePipeline, scene_state, cfg):
    if pipe.hybrid:
        return draw_hybrid(pipe, scene_state, cfg)
    sf, pose = scene_state
    img = sf.image.copy()
    cam = pipe.cam
    if pose is not None and pose.ok:
        for i, d in enumerate(cfg["dishes"]):
            n = pose.to_normalized(circle_mm(d["center_mm"], d["radius_mm"]))
            cv2.polylines(img, [np.round(cam.project(n)).astype(np.int32)], True,
                          DISH_COLORS[i % len(DISH_COLORS)], 2, cv2.LINE_AA)
    lp = pipe.last_pupil
    aoi = pipe.last_row["aoi"] if pipe.last_row else "-"
    if lp is not None and lp[2]:
        q = cam.project(lp[3])[0]
        if np.isfinite(q).all():
            cv2.circle(img, tuple(int(v) for v in q), 14, ui.CYAN, 3, cv2.LINE_AA)
    cur = pipe.detector.current()
    rows = [f"dang nhin: {aoi}   tag: {pose.n_tags if pose is not None else 0}",
            f"dwell: {cur[0]} tu {cur[1]:.2f} s" if cur else "dwell: -"]
    if pipe.events:
        ev = pipe.events[-1]
        rows.append(f"event cuoi: {ev.type} {ev.aoi_or_from}{(' -> ' + ev.to) if ev.to else ''} {ev.duration:.2f} s")
    if lp is not None:
        eye = ui.to_bgr(crop_to_aspect_ratio(lp[0].image, *pipe.mapper.work)).copy()
        if lp[1].found:
            cv2.ellipse(eye, lp[1].ellipse, ui.GREEN if lp[2] else ui.RED, 2)
        eye = cv2.resize(eye, (img.shape[1] // 4, img.shape[1] // 4 * eye.shape[0] // eye.shape[1]))
        img[-eye.shape[0]:, -eye.shape[1]:] = eye
    ui.lines(img, rows, (10, 35), 0.9, ui.YELLOW)
    img, _ = ui.fit_width(img, cfg["live"]["display_width"])
    return img


def run(cfg: dict, *, gaze_video=False) -> int:
    # every setting and calibration is checked before a camera opens
    lc = cfg["live"]
    display = bool(require(lc, "display", "live"))
    display_fps = float(require(lc, "display_fps", "live"))
    print_every = float(require(lc, "print_interval_s", "live"))
    max_lag = float(require(lc, "max_lag_s", "live"))
    record_video = bool(require(lc, "record_video", "live"))
    roles = ("pupil", "scene") if record_video else ("scene",) if gaze_video else ()
    skip_dup = bool(require(cfg["record"], "skip_scene_duplicates", "record"))
    folder = output_dir(cfg, "sessions", dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    try:
        pipe = LivePipeline(cfg, folder, 0.0)          # t0 is set once the cameras run
    except Exception:
        if not any(folder.iterdir()):
            folder.rmdir()
        raise
    try:
        if pipe.hybrid:
            print(f"Model: {pipe.locator.segmenter.info}. Đang warm-up ...", flush=True)
            pipe.locator.segmenter.warmup(pipe.cam.image_size)
        cams = start_cameras(cfg, ["pupil", "scene"])
    except BaseException:
        pipe.close()
        raise
    try:
        if gaze_video:
            print("Đang ghi cảnh. Bấm Q để kết thúc và dựng video điểm nhìn.", flush=True)
        status = _run_loop(cfg, folder, pipe, cams, display, display_fps, print_every, max_lag, roles, skip_dup)
    finally:
        stop_cameras(cams)
        cv2.destroyAllWindows()
    if status == 0 and gaze_video:
        print("Đang dựng video điểm nhìn ...", flush=True)
        for path in render_all(folder, cfg, png=False):
            print(f"→ {path}")
    return status


def _run_loop(cfg, folder, pipe, cams, display, display_fps, print_every, max_lag, roles, skip_dup) -> int:
    for th in cams.values():
        print(format_report(th.report))
        th.clear_queue()
    stats0 = {r: th.stats() for r, th in cams.items()}
    t0 = time.perf_counter()
    pipe.t0 = t0
    copy_calibrations(cfg, folder)
    writers = {r: writer_for(cfg, folder, r, t0) for r in roles}
    stop = threading.Event()
    latest_scene = [None]
    scene_error = []

    def scene_loop():
        th = cams["scene"]
        try:
            while not stop.is_set():
                got = [th.get(timeout=0.2)]
                if got[0] is None:
                    if th.finished:
                        break
                    continue
                while pipe.hybrid and (more := th.get(timeout=0.0)) is not None:
                    got.append(more)                   # everything that waited while the model was busy
                frames = [f for f in got if not (f.duplicate and skip_dup)]
                for f in frames:
                    if not f.duplicate:
                        pipe.speed.scene_arrived(f.t)
                    if "scene" in writers:
                        writers["scene"].write(f.image, f.t, f.seq, f.duplicate)
                if not frames:
                    continue
                pipe.speed.superseded += len(frames) - 1
                fr = frames[-1]
                latest_scene[0] = (fr, pipe.add_scene(fr.image, fr.t, fr.seq))
        except Exception as exc:
            scene_error.append(exc)

    worker = threading.Thread(target=scene_loop, name="scene-worker", daemon=True)
    worker.start()
    win = "run_live"
    pacer = ui.Pacer(display_fps)
    next_print = time.perf_counter()
    skipped = 0
    dishes = dish_names(cfg)
    keys = cfg.get("annotate", {}).get("keys", {})
    targets = {str(k).lower(): str(v) for k, v in keys.items()
               if str(v) in dishes and str(k).lower() not in ("q", "d", " ")}
    marks = []
    print(f"Đang chạy → {folder}\nD: bật/tắt cửa sổ | Q: dừng (gõ trong cửa sổ hoặc console)")
    if targets:
        hint_keys = "  ".join(f"{k.upper()}={v}" for k, v in targets.items())
        print(f"Khi nhìn ổn định, bấm phím đánh dấu đĩa thật ({hint_keys}). SPACE tạm dừng chấm điểm.")
    try:
        while True:
            f = cams["pupil"].get(timeout=0.05)
            if f is not None:
                if "pupil" in writers:
                    writers["pupil"].write(f.image, f.t, f.seq, f.duplicate)
                if time.perf_counter() - f.t > max_lag:
                    skipped += 1                       # too old: the machine is behind, stay realtime
                else:
                    pipe.add_pupil(f)
            now = time.perf_counter()
            for ev in pipe.drain(now - t0):
                print(f"  ● {describe(ev)}", flush=True)
            if scene_error:
                raise RuntimeError(f"luồng scene lỗi: {scene_error[0]}")
            ended = [r for r, th in cams.items() if th.finished]
            if ended:
                if all(cams[r].report.get("backend") == "file" and cams[r].error is None for r in ended):
                    print("Video nguồn đã hết.")
                    break
                raise RuntimeError(f"camera {ended[0]} đã dừng: {cams[ended[0]].error}")
            if now >= next_print:
                next_print = now + print_every
                cur = pipe.detector.current()
                aoi = pipe.last_row["aoi"] if pipe.last_row else "-"
                print(f"t={now - t0:7.2f} s | đang nhìn: {aoi:8s} | dwell: "
                      f"{(cur[0] + ' từ ' + format(cur[1], '.2f') + ' s') if cur else '-':22s} | "
                      f"chờ ghép: {len(pipe.pending)}" + (f" | bỏ qua (máy chậm): {skipped}" if skipped else ""),
                      flush=True)
            k = None
            if display and latest_scene[0] is not None and pacer.due():
                image = draw(pipe, latest_scene[0], cfg)
                if marks and marks[-1][1] is not None:
                    ui.text(image, f"DANG CHAM: {marks[-1][1]}   SPACE: tam dung", (10, 96), 0.65, ui.GREEN)
                cv2.imshow(win, image)
                kk = ui.key(1)
                k = chr(kk) if 0 <= kk < 256 else None
            ck = console_key()
            k = ck or k
            if k == "q":
                break
            if k in targets or k == " ":
                target = targets.get(k)
                if target != (marks[-1][1] if marks else None):
                    marks.append((time.perf_counter() - t0, target))
                    print(f"Đang chấm đĩa {target}" if target else "Tạm dừng chấm điểm.", flush=True)
            if k == "d":
                display = not display
                if not display:
                    cv2.destroyAllWindows()
    except KeyboardInterrupt:
        pass
    finally:
        score_end = time.perf_counter() - t0
        stop.set()
        worker.join(timeout=2.0)
        t_end = time.perf_counter()
        stats = {r: {k: v - (stats0[r][k] if k != "queued" else 0) for k, v in th.stats().items()}
                 for r, th in cams.items()}
        speed = pipe.speed.summary(t_end - t0, stats, skipped)
        while True:                                    # frames already received are processed, not dropped
            f = cams["pupil"].get(timeout=0.0)
            if f is None:
                break
            if "pupil" in writers:
                writers["pupil"].write(f.image, f.t, f.seq, f.duplicate)
            pipe.add_pupil(f)
        for ev in pipe.drain(t_end - t0, force=True):
            print(f"  ● {describe(ev)}")
        pipe.close()
        for w in writers.values():
            w.close()
        speed["gaze"] = score_gaze(folder, cfg, marks, score_end)
        meta = session_meta(cfg, t_end - t0, {r: w.written for r, w in writers.items()},
                            {r: th.report for r, th in cams.items()})
        meta.update({"kind": "run_live", "raw_rows": pipe.n_rows, "events": len(pipe.events), "camera_stats": stats,
                     "pupil_frames_skipped_lag": skipped, "aoi_mode": aoi_mode(cfg), "benchmark": speed})
        if pipe.hybrid:
            meta["hybrid_model"] = pipe.locator.segmenter.info
        save_yaml(folder / "session.yaml", meta)
        print(f"Đã lưu {pipe.n_rows} mẫu, {len(pipe.events)} event → {folder}"
              + (f" | bỏ qua {skipped} frame mắt vì máy không kịp (live.max_lag_s)" if skipped else ""))
        print(format_speed(speed))
        gaze = speed["gaze"]
        if gaze and gaze["samples"]:
            print(f"Nhìn đúng đĩa {100 * gaze['accuracy']:.1f}% ({gaze['correct']}/{gaze['samples']} mẫu đã chấm)")
        else:
            print("Độ chính xác nhìn đĩa N/A vì chưa có mẫu mắt kèm nhãn tham chiếu.")
        hint = match_window_hint(speed, pipe.max_dt)
        if hint:
            print(hint)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 7: chạy realtime, in đĩa đang nhìn và event")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--gaze-video", action="store_true", help="ghi camera cảnh và dựng gaze_render.mp4 khi dừng")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    if args.no_display:
        cfg["live"]["display"] = False
    try:
        return run(cfg, gaze_video=args.gaze_video)
    except (ConfigError, RuntimeError, TimeoutError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
