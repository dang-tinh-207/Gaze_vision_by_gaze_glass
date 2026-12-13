"""Offline processing of a recorded session: scene tracking, pupil → gaze → aoi (raw.csv), events.csv.

    python -m src.process <session_folder> [--use-current-calib]

By default the calibration files copied into the session when it was recorded are used, so a
session can be re-processed later with new event/aoi parameters but the same calibration.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from .aoi import AoiClassifier, TrayLocator, TrayPose, require_tray_mode
from .config import ConfigError, apply_runtime, load_config
from .events import detect_events, write_events
from .gaze_pipeline import GazeMapper, RawBuilder, RawWriter, SceneState, SceneTimeline, load_gaze_calibration
from .jeo_pupil import PupilParams, detect_pupil
from .scene_camera import SceneCamera
from .session import SessionReader

TRACK_COLUMNS = ["index", "t", "n_tags", "ids", "reproj_mm"] + [f"h{i}{j}" for i in range(3) for j in range(3)]


def load_calibrations(cfg: dict, reader: SessionReader | None, use_current: bool):
    """(SceneCamera, gaze-calibration dict, source description)."""
    intr = None if (use_current or reader is None) else reader.calib_file(cfg, "intrinsics")
    gaze = None if (use_current or reader is None) else reader.calib_file(cfg, "gaze_calibration")
    cam = SceneCamera.load(cfg, intr)
    gcal = load_gaze_calibration(cfg, gaze)
    src = "bản sao trong phiên" if (intr and gaze) else "calib/ hiện tại"
    return cam, gcal, src


def track_scene(frames, locator: TrayLocator, latency_offset: float, cam: SceneCamera, out_csv: Path | None = None):
    """Tray pose for every scene frame. frames: iterable of (table row, image)."""
    states = []
    f = w = None
    if out_csv is not None:
        f = open(out_csv, "w", newline="", encoding="utf-8")
        w = csv.DictWriter(f, fieldnames=TRACK_COLUMNS)
        w.writeheader()
    try:
        checked = False
        for row, img in frames:
            if not checked:
                cam.check_frame(img.shape)
                checked = True
            pose = locator.locate(img)
            st = SceneState(row["t"] - latency_offset, row["index"], pose)
            states.append(st)
            if w:
                rec = {"index": row["index"], "t": f"{st.t:.6f}", "n_tags": pose.n_tags,
                       "ids": " ".join(map(str, pose.ids)),
                       "reproj_mm": "" if np.isnan(pose.reproj_mm) else f"{pose.reproj_mm:.3f}"}
                for i in range(3):
                    for j in range(3):
                        rec[f"h{i}{j}"] = "" if pose.H is None else repr(float(pose.H[i, j]))
                w.writerow(rec)
    finally:
        if f:
            f.close()
    return states


def read_tracking(path) -> list:
    """scene_tracking.csv → list of SceneState (corners are not stored)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            H = None
            if r["h00"] != "":
                H = np.array([[float(r[f"h{i}{j}"]) for j in range(3)] for i in range(3)])
            ids = [int(x) for x in r["ids"].split()] if r["ids"] else []
            pose = TrayPose(H, int(r["n_tags"]), ids, [], float(r["reproj_mm"]) if r["reproj_mm"] else float("nan"))
            out.append(SceneState(float(r["t"]), int(r["index"]), pose))
    return out


def process_session(folder, cfg: dict, use_current_calib=False, log=print) -> dict:
    require_tray_mode(cfg, "process")
    folder = Path(folder)
    reader = SessionReader(folder)
    cam, gcal, src = load_calibrations(cfg, reader, use_current_calib)
    locator = TrayLocator(cfg, cam)
    classifier = AoiClassifier(cfg)
    offset = float(cfg["timing"]["scene_latency_offset_s"])

    t_a = time.perf_counter()
    states = track_scene(reader.frames("scene"), locator, offset, cam, folder / "scene_tracking.csv")
    timeline = SceneTimeline()
    for s in states:
        timeline.add(s)
    n_ok = sum(s.pose.ok for s in states)
    log(f"  scene: {len(states)} frame, {n_ok} frame có homography (≥{locator.min_tags} tag) "
        f"[{time.perf_counter() - t_a:.1f} s]")

    t_b = time.perf_counter()
    mapper = GazeMapper(cfg, gcal)
    builder = RawBuilder(cfg, cam, classifier, timeline)
    params = PupilParams.from_config(cfg["pupil_detector"])
    rows = []
    writer = RawWriter(folder / "raw.csv")
    try:
        for row, img in reader.frames("pupil"):
            pr = detect_pupil(img, params)
            valid, norm = mapper.map(pr)
            r = builder.row(row["t"], row["seq"], pr, valid, norm)
            writer.write(r)
            rows.append(r)
    finally:
        writer.close()
    log(f"  pupil: {len(rows)} mẫu → raw.csv [{time.perf_counter() - t_b:.1f} s]")

    events = detect_events(rows, cfg)
    write_events(folder / "events.csv", events)
    log(f"  events: {len(events)} → events.csv (calibration: {src})")
    return {"n_scene": len(states), "n_scene_ok": n_ok, "n_pupil": len(rows), "n_events": len(events),
            "calibration_source": src}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Xử lý offline một phiên đã ghi → raw.csv, events.csv")
    ap.add_argument("session")
    ap.add_argument("--use-current-calib", action="store_true", help="dùng calib/ hiện tại thay vì bản sao trong phiên")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        process_session(args.session, cfg, args.use_current_calib)
    except (ConfigError, RuntimeError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
