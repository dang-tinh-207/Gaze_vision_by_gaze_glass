"""Count accuracy, one-to-one plate mask matching and timing for the Gaze scene pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import ConfigError
from .hybrid_aoi import letterbox, mean_p95


def labeled_frames(split: Path, size):
    """Yield one YOLO segmentation test image at a time, in the same coordinates as Gaze."""
    for line in split.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        path = split.parent / line.strip()
        label = path.parent.parent / "labels" / (path.stem + ".txt")
        image = cv2.imread(str(path))
        if image is None or not label.is_file():
            raise ConfigError(f"Thiếu ảnh {path} hoặc nhãn {label}")
        h, w = image.shape[:2]
        targets = []
        for row in label.read_text(encoding="utf-8").splitlines():
            fields = row.split()
            if not fields:
                continue
            if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 == 0:
                raise ConfigError(f"{label} cần polygon YOLO của lớp 0 (đĩa)")
            polygon = np.asarray(fields[1:], dtype=float).reshape(-1, 2)
            if not np.all((polygon >= 0) & (polygon <= 1)):
                raise ConfigError(f"Toạ độ polygon ngoài khoảng 0–1 trong {label}")
            mask = np.zeros((h, w), dtype=np.uint8)
            # Gaze fills each dish's convex hull. Threshold away the grey (114) letterbox.
            points = np.rint(polygon * (w, h)).astype(np.int32)
            cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
            targets.append((letterbox(mask, size) >= 128).astype(np.uint8))
        yield path.name, letterbox(image, size), targets


def match_masks(dishes, targets):
    """Match highest-confidence dishes first. A reference mask can score only once."""
    remaining = list(targets)
    tp = 0
    for dish in sorted(dishes, key=lambda d: -d.conf):
        if not remaining:
            break
        scores = []
        for mask in remaining:
            intersection = cv2.countNonZero(cv2.bitwise_and(dish.mask, mask))
            union = cv2.countNonZero(cv2.bitwise_or(dish.mask, mask))
            scores.append(intersection / union if union else 0.0)
        best = int(np.argmax(scores))
        if scores[best] >= 0.5:
            remaining.pop(best)
            tp += 1
    return {"tp": tp, "fp": len(dishes) - tp, "fn": len(targets) - tp}


def observation(name, scene, expected=None, targets=None):
    row = {"image": name, "detected": len(scene.dishes), "ids": [d.name for d in scene.dishes],
           "expected": len(targets) if targets is not None else expected}
    if targets is not None:
        row.update(match_masks(scene.dishes, targets))
    return row


def ratio(a, b):
    return a / b if b else None


def percent(value):
    return f"{100 * value:.1f}%" if value is not None else "N/A"


def mask_summary(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ("tp", "fp", "fn"))
    exact = sum(r["fp"] == r["fn"] == 0 for r in rows)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "correct_frames": exact, "frame_accuracy": ratio(exact, len(rows))}


def report(folder, model, rows, timings, camera=None):
    """Timing may include repeated passes. Accuracy uses each source frame exactly once."""
    total = mean_p95(t["total"] for t in timings)
    if not total:
        raise ConfigError("Không có frame để đo")
    if total["mean"] <= 0:
        raise ConfigError("Thời gian xử lý không hợp lệ")
    fps = 1000 / total["mean"]
    labeled = [r for r in rows if r["expected"] is not None]
    correct = sum(r["detected"] == r["expected"] for r in labeled)
    count_accuracy = ratio(correct, len(labeled))
    metrics = {"model": model, "camera": camera, "scene_capacity_fps": fps, "scene_ms": total,
               "yolo_ms": mean_p95(t["yolo"] for t in timings), "count_accuracy": count_accuracy,
               "count_correct": correct, "count_labeled": len(labeled), "masks_iou50": None, "frames": rows}
    if camera:
        print(f"Camera {camera['fps']:.2f} FPS · sau lọc trùng {camera['unique_fps']:.2f} FPS "
              f"trong {camera['seconds']:.2f} s")
    print(f"Xử lý cảnh {fps:.2f} FPS · trung bình {total['mean']:.2f} ms · P95 {total['p95']:.2f} ms "
          f"({total['n']} lượt, bỏ qua warm-up và ghi ảnh)")
    if labeled:
        print(f"Đếm đúng số đĩa {correct}/{len(labeled)} ảnh ({percent(count_accuracy)})")
    else:
        print("Độ chính xác đếm đĩa N/A. Dùng --expected với số đĩa thật trong mỗi ảnh.")
    if rows and all("tp" in r for r in rows):
        masks = mask_summary(rows)
        metrics["masks_iou50"] = masks
        print(f"Mask IoU ≥ 0.50 · precision {percent(masks['precision'])} · recall {percent(masks['recall'])} "
              f"· F1 {percent(masks['f1'])}")
        print(f"Khớp toàn bộ đĩa, không thừa hay thiếu {masks['correct_frames']}/{len(rows)} ảnh "
              f"({percent(masks['frame_accuracy'])})")
    path = folder / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"→ {path}")
