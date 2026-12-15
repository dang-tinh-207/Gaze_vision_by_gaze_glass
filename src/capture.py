"""Pha 1: threaded camera capture with a timestamp on every frame.

Each camera is read by its own thread. A frame's timestamp is time.perf_counter() taken
immediately after cap.read() returns: the moment the frame reached this program. Exposure
happened earlier by the USB/driver latency, which is not measured here.

    python -m src.capture --list                # find camera indexes
    python -m src.capture                       # open both cameras from config.yaml, print measured fps
    python -m src.capture --only pupil --no-preview

cameras.<role>.index may also be the path of a video file (for trying the tools without the
glasses). Frames are then delivered at the pace of the file: from <name>_frames.csv next to it
when it exists (a recorded session plays back with its real timing), else at the file's fps.
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import ConfigError, apply_runtime, load_config, project_path, require

BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
FLIP_CODES = {"none": None, "vertical": 0, "horizontal": 1, "both": -1}
ROLES = ("pupil", "scene")


@dataclass
class Frame:
    image: np.ndarray
    t: float          # time.perf_counter() right after cap.read() returned
    read_s: float     # how long cap.read() blocked
    seq: int          # per-camera count of successfully read frames, from 0
    duplicate: bool   # identical to the previous frame on the check grid (driver repeated a buffer)


def fourcc_to_str(value) -> str:
    v = int(value)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if v and s.isprintable() else str(v)


def _backend(name: str) -> int:
    if name not in BACKENDS:
        raise ConfigError(f"backend '{name}' không hợp lệ; chọn một trong {list(BACKENDS)}")
    return BACKENDS[name]


def _prop_id(name: str) -> int:
    if not name.startswith("CAP_PROP_") or not hasattr(cv2, name):
        raise ConfigError(f"extra_props: '{name}' không phải thuộc tính OpenCV (cần dạng CAP_PROP_...)")
    return getattr(cv2, name)


def is_file_source(index) -> bool:
    return isinstance(index, str) and not index.strip().lstrip("-").isdigit()


def _file_schedule(path: Path):
    """Frame times (s, from 0) of a recorded stream, from <stem>_frames.csv next to the video; None if absent."""
    p = path.with_name(f"{path.stem}_frames.csv")
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        t = [float(r["t"]) for r in csv.DictReader(f)]
    return [v - t[0] for v in t] if t else None


def _open_file(cam: dict, role: str, index: str):
    path = project_path(index)
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"[{role}] không đọc được video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    cap = cv2.VideoCapture(str(path))         # reopen so the first frame is delivered too
    nan = float("nan")
    report = {
        "role": role, "index": str(path), "backend": "file", "backend_name": "file",
        "requested": {k: cam.get(k) for k in ("fourcc", "width", "height", "fps", "buffer_size")}
                     | {"exposure": {}, "extra_props": {}},
        "set_accepted": {},
        "driver_reports": {"fourcc": fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)), "width": float(frame.shape[1]),
                           "height": float(frame.shape[0]), "fps": fps, "auto_exposure": nan, "exposure": nan,
                           "buffer_size": nan},
        "frame_shape": list(frame.shape),
        "schedule": _file_schedule(path),
    }
    return cap, report


def open_camera(cam: dict, role: str):
    """Open and configure one camera from its config section.

    Returns (cap, report). The report holds what was requested, whether the driver accepted
    each set() call, and what the driver reports afterwards. Driver-reported fps is often
    wrong: only fps measured from timestamps counts.
    """
    index = require(cam, "index", f"cameras.{role}")
    # Linux may renumber /dev/videoN when two USB cameras reconnect in a different order.
    if isinstance(index, str) and index.startswith(("/dev/v4l/by-id/", "/dev/v4l/by-path/")):
        device = Path(index).resolve()
        number = str(device).removeprefix("/dev/video")
        if not number.isdigit() or not device.is_char_device():
            raise ConfigError(f"[{role}] không tìm thấy camera {index}. Kiểm tra ls -l /dev/v4l/by-id/")
        index = int(number)
    if is_file_source(index):
        return _open_file(cam, role, index)
    backend = cam.get("backend", "any")
    cap = cv2.VideoCapture(int(index), _backend(backend))
    if not cap.isOpened():
        raise RuntimeError(f"[{role}] không mở được camera index {index} với backend {backend}")

    accepted = {}

    def setp(name, prop, value):
        accepted[name] = bool(cap.set(prop, value))

    # FOURCC is set both first and last. OpenCV's DirectShow backend restarts the device when
    # size or fps is set and falls back to the default subtype (YUY2): measured 2026-12-09 on the
    # GC0308, fourcc->w->h->fps gave YUY2 at 30.7 fps, adding fourcc at the end gave MJPG at 120.6 fps.
    fourcc = cv2.VideoWriter_fourcc(*str(cam["fourcc"])) if cam.get("fourcc") else None
    if fourcc is not None:
        setp("fourcc", cv2.CAP_PROP_FOURCC, fourcc)
    for key, prop in (("width", cv2.CAP_PROP_FRAME_WIDTH),
                      ("height", cv2.CAP_PROP_FRAME_HEIGHT),
                      ("fps", cv2.CAP_PROP_FPS)):
        if cam.get(key) is not None:
            setp(key, prop, float(cam[key]))
    if fourcc is not None:
        setp("fourcc", cv2.CAP_PROP_FOURCC, fourcc)
    if cam.get("buffer_size") is not None:
        setp("buffer_size", cv2.CAP_PROP_BUFFERSIZE, float(cam["buffer_size"]))

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"[{role}] mở được camera {index} nhưng không đọc được frame nào")

    # Exposure and other controls after the stream runs: some drivers reset them on start.
    exp = cam.get("exposure") or {}
    if exp.get("auto") is True:
        setp("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, float(require(exp, "auto_mode_value", f"cameras.{role}.exposure")))
    elif exp.get("auto") is False:
        setp("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, float(require(exp, "manual_mode_value", f"cameras.{role}.exposure")))
        setp("exposure", cv2.CAP_PROP_EXPOSURE, float(require(exp, "value", f"cameras.{role}.exposure")))
    for name, value in (cam.get("extra_props") or {}).items():
        setp(name, _prop_id(name), float(value))
    if cam.get("show_driver_settings"):
        cap.set(cv2.CAP_PROP_SETTINGS, 1)

    report = {
        "role": role,
        "index": int(index),
        "backend": backend,
        "backend_name": cap.getBackendName(),
        "requested": {k: cam.get(k) for k in ("fourcc", "width", "height", "fps", "buffer_size")}
                     | {"exposure": dict(exp), "extra_props": dict(cam.get("extra_props") or {})},
        "set_accepted": accepted,
        "driver_reports": {
            "fourcc": fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
            "width": cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "auto_exposure": cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
            "exposure": cap.get(cv2.CAP_PROP_EXPOSURE),
            "buffer_size": cap.get(cv2.CAP_PROP_BUFFERSIZE),
        },
        "frame_shape": list(frame.shape),
    }
    return cap, report


def format_report(r: dict) -> str:
    req, drv = r["requested"], r["driver_reports"]
    refused = [k for k, v in r["set_accepted"].items() if not v]
    h, w = r["frame_shape"][:2]
    lines = [
        f"[{r['role']}] camera {r['index']} qua {r['backend_name']}",
        f"    yêu cầu  : {req['fourcc']} {req['width']}x{req['height']} @ {req['fps']} fps",
        f"    driver báo: {drv['fourcc']} {drv['width']:.0f}x{drv['height']:.0f} @ {drv['fps']:.2f} fps"
        f" | auto_exposure={drv['auto_exposure']:g} exposure={drv['exposure']:g}",
        f"    frame thật: {w}x{h}" + (f" | driver TỪ CHỐI set: {', '.join(refused)}" if refused else ""),
    ]
    return "\n".join(lines)


class CameraThread(threading.Thread):
    """Reads one camera as fast as it delivers. Consumers use latest(), get() or pop_timestamps()."""

    def __init__(self, role: str, cam_cfg: dict, capture_cfg: dict,
                 queue_len: int | None = None, record_timestamps: bool = False):
        super().__init__(name=f"cam-{role}", daemon=True)
        self.role = role
        self.cam_cfg = cam_cfg
        flip = str(cam_cfg.get("flip", "none"))
        if flip not in FLIP_CODES:
            raise ConfigError(f"cameras.{role}.flip='{flip}' không hợp lệ; chọn một trong {list(FLIP_CODES)}")
        self.flip_code = FLIP_CODES[flip]
        self.queue_len = int(cam_cfg.get("queue_len") or 0) if queue_len is None else int(queue_len)
        self.max_failures = int(require(capture_cfg, "max_consecutive_failures", "capture"))
        self.dup_stride = capture_cfg.get("duplicate_check_stride")
        self.record_timestamps = record_timestamps

        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._queue: collections.deque[Frame] = collections.deque()
        self._frame_log: list[tuple[int, float, float, bool]] = []   # (seq, t, read_s, duplicate)
        self._failure_log: list[float] = []                          # t of failed reads
        self._stop_event = threading.Event()
        self._ready = threading.Event()
        self._finished = False
        self.report: dict | None = None
        self.error: BaseException | None = None
        self.frames = self.failures = self.dropped = self.duplicates = 0

    # ---- thread body -------------------------------------------------------
    def run(self):
        try:
            cap, self.report = open_camera(self.cam_cfg, self.role)
        except BaseException as exc:      # report to the thread that waits in wait_ready()
            self.error = exc
            self._ready.set()
            return
        is_file = self.report.get("backend") == "file"
        schedule = self.report.pop("schedule", None) if is_file else None
        file_fps = self.report["driver_reports"]["fps"] if is_file else 0.0
        self._ready.set()
        prev_sig = None
        seq = 0
        consecutive_failures = 0
        stride = int(self.dup_stride) if self.dup_stride else 0
        t_start = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                if is_file:                        # deliver like a camera would
                    if schedule is not None:
                        if seq >= len(schedule):
                            break
                        due = t_start + schedule[seq]
                    else:
                        due = t_start + (seq / file_fps if file_fps and file_fps > 0 else 0.0)
                    wait = due - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                t0 = time.perf_counter()
                ok, img = cap.read()
                t = time.perf_counter()
                if is_file and (not ok or img is None):
                    break                          # end of the file
                if not ok or img is None:
                    consecutive_failures += 1
                    with self._cond:
                        self.failures += 1
                        if self.record_timestamps:
                            self._failure_log.append(t)
                    if consecutive_failures >= self.max_failures:
                        self.error = RuntimeError(f"[{self.role}] {consecutive_failures} lần read() lỗi liên tiếp")
                        break
                    continue
                consecutive_failures = 0
                dup = False
                if stride:
                    sig = img[::stride, ::stride].copy()
                    dup = prev_sig is not None and np.array_equal(sig, prev_sig)
                    prev_sig = sig
                if self.flip_code is not None:
                    img = cv2.flip(img, self.flip_code)
                frame = Frame(img, t, t - t0, seq, dup)
                seq += 1
                with self._cond:
                    self.frames += 1
                    self.duplicates += dup
                    self._latest = frame
                    if self.queue_len:
                        if len(self._queue) >= self.queue_len:
                            self._queue.popleft()
                            self.dropped += 1
                        self._queue.append(frame)
                    if self.record_timestamps:
                        self._frame_log.append((frame.seq, t, frame.read_s, dup))
                    self._cond.notify_all()
        finally:
            cap.release()
            with self._cond:
                self._finished = True
                self._cond.notify_all()

    # ---- consumer API ------------------------------------------------------
    def wait_ready(self, timeout: float) -> dict:
        if not self._ready.wait(timeout):
            raise TimeoutError(f"[{self.role}] mở camera quá {timeout} s")
        if self.error:
            raise self.error
        return self.report

    def latest(self) -> Frame | None:
        with self._cond:
            return self._latest

    def get(self, timeout: float | None = None) -> Frame | None:
        """Oldest queued frame (every frame, in order). None on timeout or when the thread ended."""
        with self._cond:
            self._cond.wait_for(lambda: self._queue or self._finished, timeout)
            return self._queue.popleft() if self._queue else None

    def clear_queue(self) -> int:
        """Discard queued frames (e.g. those that piled up while other cameras were opening)."""
        with self._cond:
            n = len(self._queue)
            self._queue.clear()
            return n

    def pop_timestamps(self):
        """Return and clear (frame_log, failure_log) recorded since the last call."""
        with self._cond:
            frames, fails = self._frame_log, self._failure_log
            self._frame_log, self._failure_log = [], []
            return frames, fails

    def stats(self) -> dict:
        with self._cond:
            return {"frames": self.frames, "failures": self.failures,
                    "dropped": self.dropped, "duplicates": self.duplicates, "queued": len(self._queue)}

    @property
    def finished(self) -> bool:
        return self._finished

    def stop(self, timeout: float = 5.0):
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout)


def start_cameras(cfg: dict, roles, record_timestamps=False, queue_len_override=None) -> dict:
    """Start one CameraThread per role (they open in parallel) and wait until every camera delivers frames.

    queue_len_override: None = use config, an int for all cameras, or a dict {role: int | None}.
    """
    capture_cfg = cfg["capture"]
    threads = {}
    try:
        for role in roles:
            if role not in cfg["cameras"]:
                raise ConfigError(f"không có cameras.{role} trong config.yaml")
            q = queue_len_override.get(role) if isinstance(queue_len_override, dict) else queue_len_override
            th = CameraThread(role, cfg["cameras"][role], capture_cfg,
                              queue_len=q, record_timestamps=record_timestamps)
            th.start()
            threads[role] = th
        for th in threads.values():
            th.wait_ready(float(capture_cfg["open_timeout_s"]))
    except BaseException:
        stop_cameras(threads)
        raise
    return threads


def stop_cameras(threads: dict):
    for th in threads.values():
        th.stop()


class FpsMeter:
    """fps over the last window_s seconds, from frame timestamps."""

    def __init__(self, window_s: float):
        self.window_s = float(window_s)
        self._t: collections.deque[float] = collections.deque()

    def add(self, t: float):
        self._t.append(t)
        while self._t and self._t[0] < t - self.window_s:
            self._t.popleft()

    def fps(self) -> float:
        if len(self._t) < 2 or self._t[-1] <= self._t[0]:
            return math.nan
        return (len(self._t) - 1) / (self._t[-1] - self._t[0])


def list_cameras(cfg: dict):
    c = cfg["capture"]
    print("index | backend | khung hình | driver báo fps | fourcc")
    for backend in c["list_backends"]:
        for i in range(int(c["list_max_index"]) + 1):
            cap = cv2.VideoCapture(i, _backend(backend))
            if not cap.isOpened():
                continue
            ok, img = cap.read()
            shape = f"{img.shape[1]}x{img.shape[0]}" if ok and img is not None else "không đọc được"
            print(f"{i:5d} | {backend:7s} | {shape:10s} | {cap.get(cv2.CAP_PROP_FPS):14.2f} | "
                  f"{fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))}")
            cap.release()
    print("Mẹo: index của DirectShow và MSMF có thể khác nhau. Rút/cắm từng camera để biết camera nào là index nào.")


def open_driver_settings(cfg: dict, role: str):
    """Open the DirectShow property dialog of a camera (exposure, low-light compensation, ...).

    Opened through DirectShow even when the camera's backend is msmf: only DirectShow has this
    dialog. Most UVC cameras keep the values in the device until it is unplugged; check with
    test_fps --probe afterwards.
    """
    index = require(cfg["cameras"][role], "index", f"cameras.{role}")
    cap = cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"[{role}] không mở được camera {index} qua DirectShow")
    cap.read()
    print(f"[{role}] đang mở hộp thoại driver. Đóng hộp thoại (OK) để kết thúc.")
    cap.set(cv2.CAP_PROP_SETTINGS, 1)
    # The dialog runs on its own; keep the stream alive until the user closes this program.
    try:
        print("Nhấn Ctrl+C ở đây sau khi đã đóng hộp thoại.")
        while True:
            cap.read()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 1: đọc camera bằng thread riêng, in fps đo từ timestamp")
    ap.add_argument("--config", help="đường dẫn config.yaml (mặc định gaze_events/config.yaml)")
    ap.add_argument("--list", action="store_true", help="liệt kê camera đang có rồi thoát")
    ap.add_argument("--driver-settings", choices=ROLES, help="mở hộp thoại cài đặt driver của một camera")
    ap.add_argument("--only", choices=ROLES, help="chỉ mở một camera")
    ap.add_argument("--no-preview", action="store_true", help="không mở cửa sổ xem trước")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    apply_runtime(cfg)
    if args.list:
        list_cameras(cfg)
        return 0
    if args.driver_settings:
        open_driver_settings(cfg, args.driver_settings)
        return 0

    c = cfg["capture"]
    roles = [args.only] if args.only else list(ROLES)
    preview = bool(c["preview"]["enabled"]) and not args.no_preview
    try:
        cams = start_cameras(cfg, roles, record_timestamps=True, queue_len_override=0)
    except (ConfigError, RuntimeError, TimeoutError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    for th in cams.values():
        print(format_report(th.report))
    print("Ctrl+C" + (" hoặc phím q trong cửa sổ xem trước" if preview else "") + " để dừng.\n")

    meters = {r: FpsMeter(c["fps_window_s"]) for r in roles}
    print_every = float(c["print_interval_s"])
    draw_every = 1.0 / float(c["preview"]["max_fps"])
    scale = float(c["preview"]["scale"])
    next_print = time.perf_counter() + print_every
    try:
        while True:
            for role, th in cams.items():
                frames, _ = th.pop_timestamps()
                for _, t, _, _ in frames:
                    meters[role].add(t)
                if th.finished:
                    raise RuntimeError(f"[{role}] camera đã dừng: {th.error}")
            now = time.perf_counter()
            if now >= next_print:
                parts = []
                for role, th in cams.items():
                    s = th.stats()
                    parts.append(f"{role}: {meters[role].fps():6.1f} fps (đo) | lặp {s['duplicates']} | lỗi đọc {s['failures']}")
                print("  ||  ".join(parts), flush=True)
                next_print = now + print_every
            if preview:
                for role, th in cams.items():
                    f = th.latest()
                    if f is None:
                        continue
                    img = f.image if scale == 1.0 else cv2.resize(f.image, None, fx=scale, fy=scale)
                    img = img.copy() if img is f.image else img
                    cv2.putText(img, f"{role} {meters[role].fps():.1f} fps", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow(f"preview {role}", img)
                if (cv2.waitKey(max(1, int(draw_every * 1000))) & 0xFF) in (ord("q"), 27):
                    break
            else:
                time.sleep(draw_every)
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_cameras(cams)
        if preview:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
