"""Save three scene camera frames and their corresponding Gaze segmentation overlays.

    python -m src.test_scene
    python -m src.test_scene --config outputs/ubuntu.yaml --device cuda:0 --expected 3
    python -m src.test_scene --dataset ../Plate_Segmentation/datasets/plates/test.txt

Only the scene camera is opened. No gaze calibration is needed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
import time
from pathlib import Path

import cv2

from .capture import Frame, start_cameras, stop_cameras
from .config import ConfigError, apply_runtime, load_config, output_dir
from .hybrid_aoi import HybridLocator, draw_scene
from .scene_metrics import labeled_frames, observation, report


def capture_three(cfg: dict, warmup: float, interval: float) -> tuple[list[Frame], dict]:
    """Collect the frames first so inference speed cannot change their spacing."""
    timeout = float(cfg["capture"]["open_timeout_s"])
    queue_len = cfg["cameras"]["scene"].get("queue_len") or 3
    cams = start_cameras(cfg, ["scene"], queue_len_override=queue_len, record_timestamps=True)
    camera = cams["scene"]
    frames = []
    try:
        due = None
        deadline = time.perf_counter() + warmup + timeout
        while len(frames) < 3:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"Camera cảnh chỉ có {len(frames)}/3 frame mới. Kiểm tra camera hoặc cáp USB.")
            frame = camera.get(timeout=remaining)
            if frame is None:
                if camera.error:
                    raise camera.error
                if camera.finished:
                    raise RuntimeError(f"Nguồn ảnh đã hết sau {len(frames)}/3 frame. Giảm --warmup hoặc --interval.")
                continue
            if due is None:
                due = frame.t + warmup
            if frame.t < due or frame.duplicate:
                continue
            frames.append(frame)
            print(f"Đã lấy {len(frames)}/3, frame {frame.seq}", flush=True)
            due = frame.t + interval
            deadline = due + timeout
    finally:
        stop_cameras(cams)
    first, last = frames[0], frames[-1]
    elapsed = last.t - first.t
    if elapsed <= 0:
        raise RuntimeError("Timestamp camera không tăng, không đo được FPS.")
    # Read all timestamps, including frames outside the queue and driver repeats.
    log, _ = camera.pop_timestamps()
    repeats = sum(dup for seq, _, _, dup in log if first.seq < seq <= last.seq)
    intervals = last.seq - first.seq
    return frames, {"seconds": elapsed, "fps": intervals / elapsed,
                    "unique_fps": (intervals - repeats) / elapsed, "repeats": repeats}


def save_png(path: Path, image) -> None:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Không mã hoá được {path}")
    path.write_bytes(data.tobytes())  # also supports Unicode paths on Windows


def run(cfg: dict, warmup: float, interval: float, expected=None, rounds=10) -> Path:
    if not all(math.isfinite(t) and t >= 0 for t in (warmup, interval)):
        raise ConfigError("--warmup và --interval phải là số giây hữu hạn, không âm.")
    if rounds < 1 or (expected is not None and expected < 0):
        raise ConfigError("--rounds phải ≥ 1 và --expected phải ≥ 0.")
    locator = HybridLocator(cfg)
    print(f"Model: {locator.segmenter.info}", flush=True)
    print(f"Camera cảnh {cfg['cameras']['scene']['index']}, chờ {warmup:g} s rồi lấy 3 frame cách nhau {interval:g} s.",
          flush=True)
    frames, camera = capture_three(cfg, warmup, interval)
    folder = output_dir(cfg, "scene_test", dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    print(f"Thư mục ảnh: {folder}", flush=True)
    locator.segmenter.warmup(frames[0].image.shape[1::-1])
    timings, rows = [], []
    for i, frame in enumerate(frames, 1):
        save_png(folder / f"{i:02d}_before.png", frame.image)
        scene = locator.locate(frame.image)
        timings.append(scene.ms)
        row = observation(f"{i:02d}_before.png", scene, expected)
        row.update(seq=frame.seq, time_s=frame.t - frames[0].t)
        rows.append(row)
        overlay = frame.image.copy()
        draw_scene(overlay, scene)
        save_png(folder / f"{i:02d}_after.png", overlay)
        names = ", ".join(d.name or "?" for d in scene.dishes)
        print(f"{i:02d} · frame {frame.seq} · {len(scene.dishes)} đĩa {names}".rstrip())
    if not any(r["detected"] for r in rows):
        print("Không phát hiện đĩa trong cả 3 ảnh. Kiểm tra hướng camera và ánh sáng rồi thử lại.")
    for _ in range(rounds - 1):
        for frame in frames:
            timings.append(locator.locate(frame.image).ms)
    report(folder, locator.segmenter.info, rows, timings, camera)
    return folder


def benchmark_dataset(cfg: dict, split: Path) -> Path:
    cam = cfg["cameras"]["scene"]
    size = (int(cam["width"]), int(cam["height"]))
    locator = HybridLocator(cfg)
    print(f"Model: {locator.segmenter.info} · {split}", flush=True)
    locator.segmenter.warmup(size)
    timings, rows = [], []
    for name, image, targets in labeled_frames(split, size):
        scene = locator.locate(image)
        timings.append(scene.ms)
        rows.append(observation(name, scene, targets=targets))
    folder = output_dir(cfg, "plate_benchmark", dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    report(folder, locator.segmenter.info, rows, timings)
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lưu 3 cặp ảnh camera cảnh trước và sau khi tách đĩa.")
    ap.add_argument("--config", help="đường dẫn config.yaml")
    ap.add_argument("--warmup", type=float, default=2.0, help="bỏ qua số giây đầu để camera ổn định")
    ap.add_argument("--interval", type=float, default=1.0, help="khoảng cách tối thiểu giữa các ảnh, tính bằng giây")
    ap.add_argument("--device", help="ghi đè hybrid.device cho lần thử này, ví dụ cuda:0 hoặc cpu")
    ap.add_argument("--rounds", type=int, default=10, help="số vòng đo FPS trên 3 ảnh camera (mặc định 10)")
    labels = ap.add_mutually_exclusive_group()
    labels.add_argument("--expected", type=int, help="số đĩa thật trong mỗi frame camera để chấm độ chính xác đếm")
    labels.add_argument("--dataset", type=Path, help="đo trên test.txt có nhãn polygon YOLO, không mở camera")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        apply_runtime(cfg)
        if args.device:
            cfg["hybrid"]["device"] = args.device
        if args.dataset:
            benchmark_dataset(cfg, args.dataset)
        else:
            run(cfg, args.warmup, args.interval, args.expected, args.rounds)
        return 0
    except (ConfigError, RuntimeError, OSError, ValueError, cv2.error) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
