"""Hybrid AOI (aoi.mode: hybrid): YOLOE finds the dishes, the ArUco tag on each dish says which one it is.

Everything happens in raw scene pixels, per frame: no tray homography, no tag size, no dish positions.
    image → YOLOE masks + ArUco tags → one tag per dish → is the gaze pixel inside a dish mask?

    python -m src.hybrid_aoi --prepare                       # check local weights or prepare pretrained YOLOE
    python -m src.hybrid_aoi --benchmark SOURCE [--seconds 60] [--save out.jpg]
SOURCE = an image, a folder of images or a video. The benchmark runs the complete scene processing as fast as
it can (no camera limit) and prints mean / P95 of each step.

ultralytics and torch are imported only when the model is built, so the tray mode runs without them.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .aoi import LABEL_NONE, LABEL_UNKNOWN, dish_tag_names, make_detector
from .config import ConfigError, apply_runtime, load_config, project_path, require

MODELS_DIR = "models"
DUPLICATE_IOU = 0.7        # two detections overlapping more than this are the same dish: the more confident stays
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")
STAGES = ("aruco", "yolo", "mask", "match", "total")


# ---- one scene frame ------------------------------------------------------------------------------

@dataclass
class Dish:
    mask: np.ndarray                 # (H, W) uint8 0/1, raw scene px, inside of the dish filled
    contour: np.ndarray              # (N, 1, 2) int32 outline of the mask
    bbox: tuple                      # x, y, w, h
    center: tuple                    # centroid
    conf: float
    size: float                      # diameter (px) of the circle with the same area
    tag_id: int | None = None
    name: str | None = None          # None: the dish is seen but not identified


@dataclass
class HybridScene:
    """What one scene frame shows. Takes the place of TrayPose in SceneState."""
    dishes: list = field(default_factory=list)
    tags: list = field(default_factory=list)          # [(tag_id, (4,2) corners px)], dish tags only
    lost_tags: list = field(default_factory=list)     # tags in view without any dish mask near them
    ms: dict = field(default_factory=dict)            # processing time per stage

    @property
    def n_tags(self) -> int:
        return len(self.tags)

    def classify(self, x: float, y: float) -> str:
        """Dish name under the raw pixel, none, or unknown when the identity cannot be decided."""
        if not (np.isfinite(x) and np.isfinite(y)):
            return LABEL_UNKNOWN
        xi, yi = int(round(x)), int(round(y))
        hits = [d for d in self.dishes
                if 0 <= yi < d.mask.shape[0] and 0 <= xi < d.mask.shape[1] and d.mask[yi, xi]]
        names = {d.name for d in hits if d.name is not None}
        if len(names) == 1:                           # an unidentified mask on top (e.g. the tray) does not matter
            return names.pop()
        if hits or self.lost_tags:                    # unidentified dish / two dishes / a dish whose mask is missing
            return LABEL_UNKNOWN
        return LABEL_NONE


def make_dish(mask: np.ndarray, conf: float) -> Dish | None:
    """Detector mask → Dish. Dishes are convex, so the convex hull of the largest outline is the whole dish,
    also when only the rim was segmented or when the tag covers a piece of it."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    m = cv2.moments(hull)
    if m["m00"] <= 0:
        return None
    full = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(full, hull, 1)
    return Dish(full, hull, cv2.boundingRect(hull), (m["m10"] / m["m00"], m["m01"] / m["m00"]), float(conf),
                2.0 * float(np.sqrt(m["m00"] / np.pi)))


def _iou(a: Dish, b: Dish) -> float:
    ax, ay, aw, ah = a.bbox
    bx, by, bw, bh = b.bbox
    x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = np.count_nonzero(a.mask[y0:y1, x0:x1] & b.mask[y0:y1, x0:x1])
    total = np.count_nonzero(a.mask[ay:ay + ah, ax:ax + aw]) + np.count_nonzero(b.mask[by:by + bh, bx:bx + bw])
    return inter / max(1, total - inter)


def drop_duplicates(dishes: list) -> list:
    kept = []
    for d in sorted(dishes, key=lambda d: -d.conf):
        if all(_iou(d, k) <= DUPLICATE_IOU for k in kept):
            kept.append(d)
    return kept


def associate(tags: list, dishes: list, names: dict, max_ratio: float, margin: float) -> list:
    """One-to-one tag ↔ dish; sets dish.tag_id / dish.name and returns the tags without a dish near them.

    Cost = distance from the tag centre to the dish OUTLINE / dish size. The outline, not the area: a tray
    detected as a 'plate' contains every tag, but none of them sits on its edge. All one-to-one assignments
    are compared (three tags, few dishes); leaving a tag alone costs max_ratio. When moving a tag to another
    dish would be nearly as good (total cost within margin), that tag identifies nothing."""
    cands = []
    for _, c in tags:
        x, y = np.asarray(c, float).mean(axis=0)
        d = [abs(cv2.pointPolygonTest(k.contour, (float(x), float(y)), True)) / k.size for k in dishes]
        cands.append({j: v for j, v in enumerate(d) if v <= max_ratio})

    options = []                                      # (total cost, dish index or None per tag)

    def extend(i, used, cost, pick):
        if i == len(tags):
            options.append((cost, pick))
            return
        extend(i + 1, used, cost + max_ratio, pick + (None,))
        for j, v in cands[i].items():
            if j not in used:
                extend(i + 1, used | {j}, cost + v, pick + (j,))

    extend(0, frozenset(), 0.0, ())
    best_cost, best = min(options, key=lambda o: o[0])
    ids = [t for t, _ in tags]
    for i, (tag_id, _) in enumerate(tags):
        j = best[i]
        if j is None or ids.count(tag_id) > 1:        # the same id twice in view identifies nothing
            continue
        other = min((c for c, p in options if p[i] is not None and p[i] != j), default=np.inf)
        if other - best_cost < margin:
            continue
        dishes[j].tag_id, dishes[j].name = tag_id, names[tag_id]
    return [t for t, c in zip(ids, cands) if not c]


# ---- YOLOE ----------------------------------------------------------------------------------------

class PlateSegmenter:
    """YOLOE with a fixed plate class or a cached text prompt. Use from one thread at a time."""

    def __init__(self, cfg: dict, prepare=False):
        h = cfg["hybrid"]
        self.imgsz = int(require(h, "imgsz", "hybrid"))
        self.conf = float(require(h, "confidence", "hybrid"))
        mode = h.get("model_mode", "pretrained")  # configs from before fine-tuning used a prompt
        if mode not in ("finetuned", "pretrained"):
            raise ConfigError("hybrid.model_mode phải là finetuned hoặc pretrained")
        key = "finetuned_model" if mode == "finetuned" else "model"
        weights = project_path(MODELS_DIR) / require(h, key, "hybrid")
        ready = weights.is_file()
        if mode == "finetuned":
            if not ready:
                raise ConfigError(f"Thiếu {weights}. Chép checkpoint đã fine-tune vào đây "
                                  "hoặc đổi hybrid.model_mode thành pretrained.")
        else:
            prompt = str(require(h, "prompt", "hybrid"))
            prompt_file = weights.with_name(f"{weights.stem}_{re.sub(r'[^a-z0-9]+', '-', prompt.lower())}.npz")
            ready = ready and prompt_file.is_file()
            if not ready and not prepare:
                raise ConfigError(f"chưa có {weights.name} hoặc prompt '{prompt}' đã mã hoá trong {weights.parent}. "
                                  "Chạy một lần khi có mạng: python -m src.hybrid_aoi --prepare")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")     # it would pull opencv-python and numpy 2.x
        if ready:
            os.environ.setdefault("YOLO_OFFLINE", "true")      # no update check, no usage statistics
        try:
            import torch
            from ultralytics import YOLOE
        except ImportError as exc:
            raise ConfigError(f"aoi.mode hybrid cần torch + ultralytics ({exc}). Dùng môi trường .venv-hybrid, "
                              "xem README mục 'Chế độ hybrid'; hoặc đặt aoi.mode: tray") from exc
        self.torch = torch
        device = str(h.get("device") or "auto")
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.cuda = self.device.startswith("cuda")
        if self.cuda and not torch.cuda.is_available():
            raise ConfigError(f"hybrid.device={device} nhưng PyTorch không thấy CUDA (torch {torch.__version__})")
        self.half = bool(h.get("half")) and self.cuda
        if not ready:
            weights.parent.mkdir(parents=True, exist_ok=True)
        # Only the pretrained download needs Ultralytics to run inside the weights directory.
        with contextlib.nullcontext() if ready else contextlib.chdir(weights.parent):
            self.model = YOLOE(str(weights))
            self.model.to(self.device)
            if mode == "finetuned":
                if self.model.task != "segment" or self.model.names != {0: "plate"}:
                    raise ConfigError(f"{weights.name} phải là model segmentation chỉ có lớp 0 'plate'.")
            elif ready:
                self.model.load_prompt_embeddings(prompt_file)
            else:
                self.model.set_classes([prompt])
                self.model.save_prompt_embeddings(prompt_file)
        gpu = f" ({torch.cuda.get_device_name(0)})" if self.cuda else ""
        label = mode if mode == "finetuned" else f"{mode} '{prompt}'"
        self.info = f"{weights.name} ({label}) {self.imgsz}px, {self.device}{gpu}, {'FP16' if self.half else 'FP32'}"

    def warmup(self, image_size, n=5):
        w, h = image_size
        for _ in range(n):
            self.segment(np.zeros((h, w, 3), np.uint8))

    def segment(self, image):
        """([(mask (H,W) uint8 in raw image px, confidence), ...], seconds in the network)."""
        t0 = time.perf_counter()
        r = self.model.predict(source=image, imgsz=self.imgsz, device=self.device, conf=self.conf,
                               quantize=16 if self.half else None, retina_masks=True, verbose=False)[0]
        if self.cuda:
            self.torch.cuda.synchronize()                      # CUDA runs asynchronously: wait before reading the clock
        t1 = time.perf_counter()
        if r.masks is None:
            return [], t1 - t0
        masks = r.masks.data.byte().cpu().numpy()              # retina_masks: already at the size of the input image
        return list(zip(masks, r.boxes.conf.float().cpu().numpy())), t1 - t0


class HybridLocator:
    """Scene image → HybridScene. segmenter: anything with segment(image) (tests use a fake one)."""

    def __init__(self, cfg: dict, segmenter=None):
        h = cfg["hybrid"]
        self.names = dish_tag_names(cfg)
        self.max_ratio = float(require(h, "max_tag_distance_ratio", "hybrid"))
        self.margin = float(require(h, "min_tag_margin_ratio", "hybrid"))
        self.detector = make_detector(cfg, h.get("aruco_detector"))
        self.pool = ThreadPoolExecutor(1, "aruco") if h.get("parallel_aruco") else None
        self.segmenter = segmenter if segmenter is not None else PlateSegmenter(cfg)

    def tags(self, image) -> tuple:
        """([(tag id, (4,2) corners), ...] of the dish tags, seconds)."""
        t0 = time.perf_counter()
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        tags = [] if ids is None else [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)
                                       if int(i) in self.names]
        return tags, time.perf_counter() - t0

    def locate(self, image) -> HybridScene:
        t0 = time.perf_counter()
        job = self.pool.submit(self.tags, image) if self.pool else None      # OpenCV and CUDA both release the GIL
        tags, aruco_s = self.tags(image) if job is None else (None, 0.0)
        t1 = time.perf_counter()
        found, net_s = self.segmenter.segment(image)
        dishes = drop_duplicates([d for d in (make_dish(m, c) for m, c in found) if d is not None])
        mask_s = time.perf_counter() - t1 - net_s
        if job is not None:
            tags, aruco_s = job.result()
        t2 = time.perf_counter()
        lost = associate(tags, dishes, self.names, self.max_ratio, self.margin)
        t3 = time.perf_counter()
        ms = {"aruco": aruco_s, "yolo": net_s, "mask": mask_s, "match": t3 - t2, "total": t3 - t0}
        return HybridScene(dishes, tags, lost, {k: 1000.0 * v for k, v in ms.items()})


# ---- prepare / benchmark --------------------------------------------------------------------------

def mean_p95(values) -> dict:
    v = np.asarray(list(values), float)
    return {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "n": int(v.size)} if v.size else {}


def read_frames(source, limit=200) -> list:
    p = project_path(source)
    if p.is_dir():
        frames = [cv2.imread(str(f)) for f in sorted(p.iterdir()) if f.suffix.lower() in IMAGE_EXT][:limit]
    elif p.suffix.lower() in IMAGE_EXT:
        frames = [cv2.imread(str(p))]
    else:
        cap, frames = cv2.VideoCapture(str(p)), []
        while len(frames) < limit:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(img)
        cap.release()
    frames = [f for f in frames if f is not None]
    if not frames:
        raise ConfigError(f"không đọc được ảnh/video nào từ {p}")
    return frames


def letterbox(img, size):
    """Scaled to fit size (w, h) without distortion, grey borders: a portrait phone photo keeps its round dishes."""
    w, h = size
    k = min(w / img.shape[1], h / img.shape[0])
    if k != 1.0:
        img = cv2.resize(img, (max(1, round(k * img.shape[1])), max(1, round(k * img.shape[0]))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    dx, dy = w - img.shape[1], h - img.shape[0]
    return cv2.copyMakeBorder(img, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT, value=(114,) * 3)


def benchmark(cfg: dict, source, seconds: float, save=None) -> int:
    from .gaze_pipeline import SceneState, SceneTimeline

    size = (int(cfg["cameras"]["scene"]["width"]), int(cfg["cameras"]["scene"]["height"]))
    frames = [letterbox(f, size) for f in read_frames(source)]
    loc = HybridLocator(cfg)
    print(f"Model: {loc.segmenter.info}\n{len(frames)} frame {size[0]}x{size[1]}, chạy lặp {seconds:g} s, không giới hạn tốc độ")
    loc.segmenter.warmup(size)
    timeline, ms, names = SceneTimeline(maxlen=12), {k: [] for k in STAGES}, {}
    t_start = time.perf_counter()
    n = 0
    while time.perf_counter() - t_start < seconds or n < len(frames):
        t0 = time.perf_counter()
        scene = loc.locate(frames[n % len(frames)])
        timeline.add(SceneState(t0, n, scene))
        scene.ms["total"] = 1000.0 * (time.perf_counter() - t0)      # with publishing
        for k in STAGES:
            ms[k].append(scene.ms[k])
        if n < len(frames):
            key = (len(scene.dishes), "".join(sorted(d.name for d in scene.dishes if d.name)) or "-")
            names[key] = names.get(key, 0) + 1
            if n == 0 and save:
                img = frames[0].copy()
                draw_scene(img, scene)
                cv2.imwrite(str(save), img)
        n += 1
    fps = n / (time.perf_counter() - t_start)
    for k in STAGES:
        s = mean_p95(ms[k])
        print(f"  {k:6s} trung bình {s['mean']:7.2f} ms | P95 {s['p95']:7.2f} ms")
    print(f"Năng lực xử lý scene: {fps:.1f} frame/s")
    for (nd, nm), c in sorted(names.items()):
        print(f"  {c} frame: thấy {nd} đĩa, định danh được: {nm}")
    return 0


def draw_scene(img, scene: HybridScene, looked=None, scale=1.0) -> None:
    """Masks, outlines, names and tags onto img (= raw frame × scale). The dish being looked at stands out."""
    from . import ui
    from .overlay import DISH_COLORS

    fill = img.copy()
    shapes = []
    for d in scene.dishes:
        pts = np.round(d.contour.astype(np.float32) * scale).astype(np.int32)
        color = DISH_COLORS[d.tag_id % len(DISH_COLORS)] if d.name else (160, 160, 160)
        hot = d.name is not None and d.name == looked
        cv2.fillPoly(fill, [pts], ui.YELLOW if hot else color)
        shapes.append((d, pts, ui.YELLOW if hot else color, hot))
    if shapes:
        cv2.addWeighted(fill, 0.35, img, 0.65, 0, dst=img)
    for d, pts, color, hot in shapes:
        cv2.polylines(img, [pts], True, color, 6 if hot else 2, cv2.LINE_AA)
        ui.text(img, d.name or "?", (d.center[0] * scale - 10, d.center[1] * scale + 10), 1.4 if hot else 1.0, color, 2)
    for tag_id, c in scene.tags:
        pts = np.round(np.asarray(c) * scale).astype(np.int32)
        cv2.polylines(img, [pts], True, ui.GREEN, 2, cv2.LINE_AA)
        ui.text(img, f"ID{tag_id}", pts[0] - (0, 6), 0.5, ui.GREEN)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chế độ hybrid: chuẩn bị model / đo tốc độ xử lý camera cảnh")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", action="store_true", help="kiểm tra model fine-tune hoặc chuẩn bị weights và prompt pretrained")
    g.add_argument("--benchmark", metavar="SOURCE", help="ảnh, thư mục ảnh hoặc video")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--save", help="ghi ảnh kết quả của frame đầu tiên")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        if args.prepare:
            print(f"Sẵn sàng: {PlateSegmenter(cfg, prepare=True).info}")
            return 0
        return benchmark(cfg, args.benchmark, args.seconds, args.save)
    except (ConfigError, RuntimeError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
