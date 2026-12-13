"""Recording sessions (both cameras → video + per-frame timestamps) and reading them back.

Session folder:
    session.yaml            start time, duration, camera reports, config snapshot
    pupil.avi  pupil_frames.csv   (index, seq, t, duplicate); pupil video is lossless (FFV1)
    scene.avi  scene_frames.csv
    calib/                  copies of the calibration files in use when recording
    raw.csv events.csv scene_tracking.csv ...   (written by processing)
t in the CSV files = seconds since the session start (time.perf_counter() − t0).
"""
from __future__ import annotations

import csv
import datetime as dt
import shutil
import threading
from pathlib import Path

import cv2

from .config import ConfigError, calib_path, load_yaml, save_yaml

FRAME_COLUMNS = ["index", "seq", "t", "duplicate"]


class FrameWriter:
    """One camera stream of a session: <name>.<container> + <name>_frames.csv (t relative to t0)."""

    def __init__(self, folder: Path, name: str, fourcc: str, fps: float, t0: float, quality=None, container="avi"):
        self.name = name
        self.video_path = Path(folder) / f"{name}.{container}"
        self.csv_path = Path(folder) / f"{name}_frames.csv"
        self.fourcc, self.fps, self.quality, self.t0 = fourcc, float(fps), quality, t0
        self.written = 0
        self._writer = None
        self._f = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=FRAME_COLUMNS)
        self._w.writeheader()

    def write(self, image, t: float, seq: int, duplicate: bool = False) -> None:
        if self._writer is None:
            h, wd = image.shape[:2]
            self._writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*self.fourcc),
                                           self.fps, (wd, h), isColor=image.ndim == 3)
            if not self._writer.isOpened():
                raise RuntimeError(f"không tạo được video {self.video_path} với codec {self.fourcc}")
            if self.quality is not None:
                self._writer.set(cv2.VIDEOWRITER_PROP_QUALITY, float(self.quality))
        self._writer.write(image)
        self._w.writerow({"index": self.written, "seq": seq, "t": f"{t - self.t0:.6f}", "duplicate": int(duplicate)})
        self.written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if not self._f.closed:
            self._f.close()


def writer_for(cfg: dict, folder: Path, role: str, t0: float) -> FrameWriter:
    """FrameWriter for a camera role with the codecs of config.record."""
    rc = cfg["record"]
    if role == "pupil":
        return FrameWriter(folder, "pupil", rc["pupil_codec"], cfg["cameras"]["pupil"]["fps"], t0,
                           container=rc["container"])
    return FrameWriter(folder, "scene", rc["scene_codec"], cfg["cameras"]["scene"]["fps"], t0,
                       quality=rc.get("scene_quality"), container=rc["container"])


class VideoSink(threading.Thread):
    """Writes the frames of one CameraThread queue with t in [t0, t_end] through a FrameWriter."""

    def __init__(self, cam, writer: FrameWriter, skip_duplicates=False):
        super().__init__(name=f"sink-{writer.name}", daemon=True)
        self.cam, self.writer, self.name = cam, writer, writer.name
        self.t0 = writer.t0
        self.t_end = None
        self.skip_duplicates = skip_duplicates
        self.skipped_duplicates = 0
        self.error = None
        self._stop_event = threading.Event()
        self.latest = None          # last written Frame, for previews

    @property
    def written(self) -> int:
        return self.writer.written

    def run(self):
        try:
            while True:
                fr = self.cam.get(timeout=0.2)
                if fr is None:
                    if self._stop_event.is_set() or self.cam.finished:
                        break
                    continue
                if fr.t < self.t0:
                    continue
                if self.t_end is not None and fr.t > self.t_end:
                    break
                if fr.duplicate and self.skip_duplicates:
                    self.skipped_duplicates += 1
                    continue
                self.writer.write(fr.image, fr.t, fr.seq, fr.duplicate)
                self.latest = fr
        except Exception as exc:          # reported by SessionRecorder.stop()
            self.error = exc
        finally:
            self.writer.close()

    def stop(self, t_end: float):
        self.t_end = t_end
        self._stop_event.set()


class SessionRecorder:
    def __init__(self, cfg: dict, folder: Path, cams: dict, t0: float):
        self.cfg, self.folder, self.cams, self.t0 = cfg, Path(folder), cams, t0
        self.folder.mkdir(parents=True, exist_ok=True)
        skip = bool(cfg["record"]["skip_scene_duplicates"])
        self.sinks = {role: VideoSink(cam, writer_for(cfg, self.folder, role, t0), skip and role == "scene")
                      for role, cam in cams.items()}
        copy_calibrations(cfg, self.folder)

    def start(self):
        for s in self.sinks.values():
            s.start()

    def stop(self, t_end: float, extra_meta: dict | None = None) -> dict:
        for s in self.sinks.values():
            s.stop(t_end)
        for s in self.sinks.values():
            s.join()
        errors = [f"{s.name}: {s.error}" for s in self.sinks.values() if s.error]
        meta = session_meta(self.cfg, t_end - self.t0, {r: s.written for r, s in self.sinks.items()},
                            {r: c.report for r, c in self.cams.items()},
                            self.sinks["scene"].skipped_duplicates if "scene" in self.sinks else 0)
        meta.update(extra_meta or {})
        save_yaml(self.folder / "session.yaml", meta)
        if errors:
            raise RuntimeError("lỗi khi ghi video: " + "; ".join(errors))
        return meta


def session_meta(cfg: dict, duration_s: float, frames_written: dict, camera_reports: dict,
                 scene_duplicates_skipped: int = 0) -> dict:
    return {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(float(duration_s), 4),
        "frames_written": frames_written,
        "scene_duplicates_skipped": scene_duplicates_skipped,
        "camera_reports": camera_reports,
        "config": cfg,
    }


def copy_calibrations(cfg: dict, folder: Path) -> None:
    dst = Path(folder) / "calib"
    dst.mkdir(parents=True, exist_ok=True)
    for section in ("intrinsics", "gaze_calibration"):
        p = calib_path(cfg, section)
        if p.exists():
            shutil.copy2(p, dst / p.name)


class SessionReader:
    def __init__(self, folder):
        self.folder = Path(folder)
        if not (self.folder / "session.yaml").exists():
            raise ConfigError(f"{self.folder} không phải thư mục phiên (thiếu session.yaml)")
        self.meta = load_yaml(self.folder / "session.yaml")

    def table(self, name: str) -> list:
        with open(self.folder / f"{name}_frames.csv", encoding="utf-8") as f:
            return [{"index": int(r["index"]), "seq": int(r["seq"]), "t": float(r["t"]),
                     "duplicate": int(r["duplicate"])} for r in csv.DictReader(f)]

    def video_path(self, name: str) -> Path:
        hits = sorted(self.folder.glob(f"{name}.*"))
        hits = [h for h in hits if h.suffix.lower() in (".avi", ".mkv", ".mp4")]
        if not hits:
            raise ConfigError(f"{self.folder}: không có video {name}")
        return hits[0]

    def frames(self, name: str):
        """Yield (table row, image) in recording order."""
        rows = self.table(name)
        cap = cv2.VideoCapture(str(self.video_path(name)))
        try:
            for r in rows:
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError(f"{name}: video ngắn hơn bảng thời gian (dừng ở frame {r['index']})")
                yield r, img
        finally:
            cap.release()

    def calib_file(self, cfg: dict, section: str) -> Path | None:
        p = self.folder / "calib" / cfg[section]["file"]
        return p if p.exists() else None
