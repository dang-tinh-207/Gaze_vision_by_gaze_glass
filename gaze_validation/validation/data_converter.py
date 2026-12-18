"""JEO capture -> glassesTools Generic, with a single clock for both streams."""

import json
import shutil

import av
import cv2
import numpy as np
import pandas as pd
import yaml

from ..acquisition.gaze_adapter import synchronize


def check_camera(camera):
    if camera["model"] not in ("pinhole", "rational"):
        raise ValueError("Generic cần distortion OpenCV pinhole hoặc rational.")
    K = np.asarray(camera["K"], float)
    dist = np.asarray(camera["dist"], float).ravel()
    # OpenCV rational calibration can append unused zeros. FULL_OPENCV takes eight.
    if len(dist) in (12, 14) and not dist[8:].any():
        dist = dist[:8]
    if (
        K.shape != (3, 3)
        or len(dist) not in (4, 5, 8)
        or not np.isfinite(K).all()
        or not np.isfinite(dist).all()
        or min(K[0, 0], K[1, 1]) <= 0
    ):
        raise ValueError("Intrinsics không hợp lệ.")
    return K, dist


def convert(session, folder):
    meta, raw = session / "metadata", session / "raw"
    camera = yaml.safe_load((meta / "intrinsics.yaml").read_text(encoding="utf8"))
    K, dist = check_camera(camera)
    timing = json.loads((meta / "acquisition.json").read_text(encoding="utf8"))
    frames = pd.read_csv(raw / "frame_timestamps.csv", float_precision="round_trip")
    gaze = pd.read_csv(raw / "gaze.csv", float_precision="round_trip")
    rounds = pd.read_csv(raw / "intervals.csv", float_precision="round_trip")
    offset = timing["scene_latency_offset_s"]
    idx, delta = synchronize(gaze.t_s, frames.t_s, offset)
    if (
        not np.array_equal(frames.scene_index, np.arange(len(frames)))
        or not np.array_equal(idx, gaze.scene_index)
        or not np.allclose(delta, gaze.scene_dt_s, atol=1e-8)
    ):
        raise ValueError("Chỉ số frame hoặc độ lệch timestamp sai.")
    folder.mkdir()
    with av.open(str(raw / "scene.mp4")) as video:
        stream = video.streams.video[0]
        codec = stream.codec_context
        if [codec.width, codec.height] != camera["image_size"] or stream.frames != len(frames):
            raise ValueError("Video không khớp intrinsics hoặc frame timestamps.")
    shutil.copyfile(raw / "scene.mp4", folder / "worldCamera.mp4")
    fs = cv2.FileStorage(str(folder / "calibration.xml"), cv2.FILE_STORAGE_WRITE)
    fs.write("resolution", np.asarray(camera["image_size"], np.int32))
    fs.write("cameraMatrix", K)
    fs.write("distCoeff", dist)
    fs.release()
    origin = frames.t_s.iloc[0]
    times = pd.DataFrame({"frame_idx": frames.scene_index, "timestamp": (frames.t_s - origin) * 1000})
    times.to_csv(folder / "frameTimestamps.tsv", sep="\t", index=False, float_format="%.6f")
    gaze["timestamp"] = ((gaze.t_s - (origin - offset)) * 1000).round(3)
    if gaze.timestamp.duplicated().any():
        raise ValueError("Trùng gaze timestamp ở độ phân giải microsecond.")
    gaze["frame_idx"] = idx
    gaze["sync_ok"] = abs(delta) <= timing["max_scene_dt_s"]
    gaze["usable"] = gaze.valid & gaze.sync_ok & np.isfinite(gaze[["x_px", "y_px"]]).all(axis=1)
    data = gaze[["timestamp", "frame_idx"]].copy()
    for axis in "xy":
        data["gaze_pos_vid_" + axis] = gaze[axis + "_px"].where(gaze.usable)
    data.to_csv(folder / "gazeData.tsv", sep="\t", index=False, na_rep="nan")
    if rounds.empty:
        raise ValueError("Chưa có vòng nào kết thúc.")
    gaze["round_id"] = 0
    intervals = {}
    last = -np.inf
    for r in rounds.itertuples():
        if not last <= r.start_s < r.end_s < np.inf or r.round_id != len(intervals) + 1:
            raise ValueError("Kiểm tra thứ tự và ranh giới vòng.")
        last = r.end_s
        select = (gaze.t_s >= r.start_s) & (gaze.t_s < r.end_s)
        gaze.loc[select, "round_id"] = r.round_id
        ids = idx[select]
        intervals[r.round_id] = [int(ids[0]), int(ids[-1])] if len(ids) else None
    return gaze[gaze.round_id > 0].copy(), intervals, timing
