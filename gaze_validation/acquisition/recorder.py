"""Capture raw frames and JEO samples on the repo's perf_counter clock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from time import perf_counter

import av
import numpy as np
import pandas as pd
from src import capture, config

from ..common import OUTPUT, environment, experiment_id, hashes, write_json
from ..validation.data_converter import check_camera
from ..validation.poster import check_markers, scale_factor
from .gaze_adapter import JEO, synchronize


@contextmanager
def video_writer(path, fps):
    tick = Fraction(1, 1_000_000)
    with av.open(str(path), "w") as file:
        stream = file.add_stream("libx264", rate=int(fps))
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {"preset": "ultrafast", "crf": "12", "tune": "zerolatency"}
        stream.time_base = stream.codec_context.time_base = tick
        first = None

        def write(image, t):
            nonlocal first
            if first is None:
                first = t
                stream.codec_context.height, stream.codec_context.width = image.shape[:2]
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = round((t - first) / tick)
            frame.time_base = tick
            for packet in stream.encode(frame):
                file.mux(packet)

        yield write
        if first is not None:
            for packet in stream.encode():
                file.mux(packet)


def next_frame(cam):
    frame = cam.get(timeout=2.0)
    if frame is None:
        raise RuntimeError(f"{cam.role} không có frame mới. {cam.error or ''}")
    return frame


def preflight(cams, jeo, poster):
    for cam in cams.values():
        print(capture.format_report(cam.report))
        cam.clear_queue()
    eye = next_frame(cams["pupil"])
    spec = cams["pupil"].cam_cfg
    if eye.image.shape[:2] != (spec["height"], spec["width"]):
        raise ValueError("Kích thước camera mắt khác cấu hình.")
    print("JEO (confidence, valid, x_px, y_px)", jeo.sample(eye.image))

    def images():
        for _ in range(poster["check_frames"]):
            frame = next_frame(cams["scene"])
            jeo.camera.check_frame(frame.image.shape)
            yield frame.image

    return check_markers(images(), poster)


def stream_rows(cam, path, zero, stop, jeo=None):
    rows = []
    writer = video_writer(path, cam.cam_cfg["fps"]) if path else nullcontext()
    shape = cam.latest().image.shape
    with writer as write:
        while True:
            frame = next_frame(cam)
            if frame.t >= stop[0]:
                break
            if frame.t < zero:
                continue
            if frame.image.shape != shape:
                raise ValueError(f"{cam.role} đổi độ phân giải khi thu.")
            if write:
                write(frame.image, frame.t)
            row = (frame.t - zero, frame.seq, frame.duplicate)
            rows.append(row + jeo.sample(frame.image) if jeo else row)
    if len(rows) < 2:
        raise ValueError(f"Quá ít frame {cam.role}.")
    columns = ["t_s", "seq", "duplicate"]
    if jeo:
        columns += ["pupil_conf", "valid", "x_px", "y_px"]
    return pd.DataFrame(rows, columns=columns)


def record(cfg, pipeline, cams, jeo, counts):
    session = OUTPUT / experiment_id()
    session.mkdir(parents=True)
    raw, meta = session / "raw", session / "metadata"
    raw.mkdir()
    meta.mkdir()
    print("Session", session)
    for name, data in [
        ("config", cfg),
        ("pipeline", pipeline),
        ("calibration", jeo.calibration),
        ("intrinsics", jeo.camera.meta),
    ]:
        config.save_yaml(meta / f"{name}.yaml", data)
    write_json(meta / "environment.json", environment())
    print(f"Nhìn 1→9, trái sang phải, trên xuống dưới, {cfg['target_seconds']} giây/điểm.")
    if input("Enter bắt đầu vòng 1, q để hủy > ").strip().lower() == "q":
        raise RuntimeError("Đã hủy trước khi thu.")
    intervals = []
    for cam in cams.values():
        cam.clear_queue()
    stats = {k: c.stats() for k, c in cams.items()}
    zero, stop = perf_counter(), [np.inf]
    eye = raw / "pupil.mp4" if cfg["eye_video"] else None
    with ThreadPoolExecutor(max_workers=2) as pool:
        scene = pool.submit(stream_rows, cams["scene"], raw / "scene.mp4", zero, stop)
        pupil = pool.submit(stream_rows, cams["pupil"], eye, zero, stop, jeo)
        try:
            for rid in range(1, cfg["rounds"] + 1):
                if (
                    rid > 1
                    and input(f"Enter bắt đầu vòng {rid}, q để lưu và dừng > ").strip().lower() == "q"
                ):
                    break
                start = perf_counter() - zero if rid > 1 else 0.0
                input(f"Vòng {rid}/{cfg['rounds']} đang thu. Enter kết thúc vòng > ")
                intervals.append({"round_id": rid, "start_s": start, "end_s": perf_counter() - zero})
                for job in [scene, pupil]:
                    if job.done():
                        job.result()
        finally:
            stop[0] = perf_counter()
    frames, gaze = scene.result(), pupil.result()
    frames["scene_index"] = np.arange(len(frames))
    offset = pipeline["timing"]["scene_latency_offset_s"]
    gaze["scene_index"], gaze["scene_dt_s"] = synchronize(gaze.t_s, frames.t_s, offset)
    frames.to_csv(raw / "frame_timestamps.csv", index=False)
    gaze.to_csv(raw / "gaze.csv", index=False)
    pd.DataFrame(intervals).to_csv(raw / "intervals.csv", index=False)
    for role, df in [("scene", frames), ("pupil", gaze)]:
        current = cams[role].stats()
        stats[role] = {
            "actual_fps": (len(df) - 1) / (df.t_s.iloc[-1] - df.t_s.iloc[0]),
            "stored": len(df),
            "duplicates": int(df.duplicate.sum()),
            "seq_gaps": int(np.sum(np.diff(df.seq) - 1)),
            "queue_drops": current["dropped"] - stats[role]["dropped"],
            "failures": current["failures"] - stats[role]["failures"],
        }
    acquisition = {
        "source": "JEO",
        "nominal": bool(jeo.camera.meta.get("nominal")),
        "valid_conf_threshold": jeo.mapper.threshold,
        "image_sizes": {k: c.latest().image.shape[1::-1] for k, c in cams.items()},
        "clock": "perf_counter seconds relative to first round start",
        "scene_latency_offset_s": offset,
        "max_scene_dt_s": pipeline["aoi"]["max_scene_dt_s"],
        "preflight_marker_counts": counts,
        "streams": stats,
    }
    print(stats)
    write_json(meta / "acquisition.json", acquisition)
    write_json(session / "manifest.json", hashes(session))
    return session


def acquire(cfg, check_only):
    pipeline = config.load_config(config.project_path(cfg["pipeline"]))
    config.apply_runtime(pipeline)
    jeo = JEO(pipeline)
    check_camera(jeo.camera.meta)
    av.codec.Codec("libx264", "w")
    if check_only and not cfg["poster"]["grid_width_mm"]:
        print("Thiếu grid_width_mm. Cần đo trước khi record.")
    else:
        scale_factor(cfg["poster"])
    cams = capture.start_cameras(pipeline, ("scene", "pupil"), queue_len_override={"scene": 32})
    try:
        counts = preflight(cams, jeo, cfg["poster"])
        if not check_only:
            return record(cfg, pipeline, cams, jeo, counts)
    finally:
        capture.stop_cameras(cams)
