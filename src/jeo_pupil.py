"""Pupil detection from JEOresearch/EyeTracker, without the GUI.

Source: third_party/jeo/FrontCameraTracker/Orlosky3DEyeTrackerFrontCamera.py
        (https://github.com/JEOresearch/EyeTracker, commit b1fbb66)
License of the copied code:

    MIT License

    Copyright (c) 2024 JEOresearch

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Changes against the source. The fitted ellipse is meant to stay identical; run
`python -m src.jeo_pupil --compare-jeo VIDEO` to check that frame by frame against JEO itself.
- No GUI, cv2.imshow, global state or per-frame file writes. Constants come from config.yaml.
- Returns the pupil confidence JEO computes but only prints (best_ratio_under_ellipse).
- Pupil centre stays float (JEO casts it to int).
- get_darkest_area and optimize_contours_by_angle are vectorised with numpy, and pixel counts use
  cv2.countNonZero instead of np.sum (same output, ~2x faster overall).
- Threshold = int(darkest pixel) + offset, as numpy<2 computes it in JEO (numpy 2 would wrap at 255).
- Dead code removed: an unused arccos, an extra dilate/findContours, per-threshold fitEllipse.
- Thresholding, dilation, contours and the goodness masks are computed on the sub-image that can hold
  non-zero pixels (mask square + dilation margin, fitted-ellipse box + outline width) instead of the
  whole frame: identical results (all PupilResult fields, 1033/1033 frames of eye_test.mp4 and JEO's own
  output, checked 2026-12-10), 7.0 → 4.2 ms per frame. detect_pupil(..., fast=False) = full-frame path.

Benchmark on a video:
    python -m src.jeo_pupil --video third_party/jeo/eye_test.mp4 [--show]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, fields

import cv2
import numpy as np

from .config import ConfigError, load_config


@dataclass(frozen=True)
class PupilParams:
    work_width: int
    work_height: int
    darkest_ignore_bounds: int
    darkest_image_skip: int
    darkest_search_area: int
    darkest_internal_skip: int
    threshold_offsets: tuple
    mask_size: int
    dilate_kernel: int
    dilate_iterations: int
    min_contour_area: float
    max_aspect_ratio: float
    angle_spacing_divisor: float
    angle_cos_threshold_deg: float
    goodness_thick_px: int
    goodness_thin_px: int

    @classmethod
    def from_config(cls, section: dict) -> "PupilParams":
        names = [f.name for f in fields(cls)]
        missing = [n for n in names if section.get(n) is None]
        if missing:
            raise ConfigError(f"config.yaml: pupil_detector thiếu/trống: {', '.join(missing)}")
        kw = {n: section[n] for n in names}
        kw["threshold_offsets"] = tuple(int(v) for v in kw["threshold_offsets"])
        return cls(**kw)


@dataclass
class PupilResult:
    found: bool
    cx: float = math.nan            # pupil centre, float, in the work_width x work_height frame
    cy: float = math.nan
    axis_a: float = math.nan        # cv2.fitEllipse size (full axes, not semi-axes)
    axis_b: float = math.nan
    angle_deg: float = math.nan
    conf: float = 0.0               # JEO best_ratio_under_ellipse, 0..1; 0 when not found
    goodness: float = 0.0           # JEO score used to choose the threshold
    threshold_offset: int | None = None
    darkest: tuple | None = None    # (x, y) of the darkest area

    @property
    def ellipse(self):
        """((cx, cy), (axis_a, axis_b), angle_deg), the cv2.RotatedRect form JEO uses; None if not found."""
        if not self.found:
            return None
        return (self.cx, self.cy), (self.axis_a, self.axis_b), self.angle_deg


# ---- functions copied from JEO -------------------------------------------------

def crop_to_aspect_ratio(image, width, height):
    """Crop to width:height, then resize to (width, height). Unchanged from JEO."""
    current_height, current_width = image.shape[:2]
    desired_ratio = width / height
    current_ratio = current_width / current_height
    if current_ratio > desired_ratio:
        new_width = int(desired_ratio * current_height)
        offset = (current_width - new_width) // 2
        cropped = image[:, offset:offset + new_width]
    else:
        new_height = int(current_width / desired_ratio)
        offset = (current_height - new_height) // 2
        cropped = image[offset:offset + new_height, :]
    return cv2.resize(cropped, (width, height))


def get_darkest_area(gray, p: PupilParams):
    """Grid search for the darkest square (sum of sampled pixels). Vectorised JEO loop, same result:
    sums only in-image samples, and keeps the first minimum in row-major (y, then x) order."""
    h, w = gray.shape[:2]
    ib, skip = p.darkest_ignore_bounds, p.darkest_image_skip
    area, inner = p.darkest_search_area, p.darkest_internal_skip
    ys = np.arange(ib, h - ib, skip)
    xs = np.arange(ib, w - ib, skip)
    if ys.size == 0 or xs.size == 0:
        return None
    padded = np.zeros((h + area, w + area), np.int32)   # out-of-image samples add 0, like JEO's break
    padded[:h, :w] = gray
    total = np.zeros((ys.size, xs.size), np.int32)
    for dy in range(0, area, inner):
        for dx in range(0, area, inner):
            total += padded[ys[0] + dy: ys[-1] + dy + 1: skip, xs[0] + dx: xs[-1] + dx + 1: skip]
    iy, ix = divmod(int(np.argmin(total)), xs.size)
    return int(xs[ix] + area // 2), int(ys[iy] + area // 2)


def mask_outside_square(image, center, size):
    x, y = center
    half_size = size // 2
    mask = np.zeros_like(image)
    top_left_x = max(0, x - half_size)
    top_left_y = max(0, y - half_size)
    bottom_right_x = min(image.shape[1], x + half_size)
    bottom_right_y = min(image.shape[0], y + half_size)
    mask[top_left_y:bottom_right_y, top_left_x:bottom_right_x] = 255
    return cv2.bitwise_and(image, mask)


def filter_contours_by_area_and_return_largest(contours, pixel_thresh, ratio_thresh):
    max_area = 0
    largest_contour = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= pixel_thresh:
            x, y, w, h = cv2.boundingRect(contour)
            length_to_width_ratio = max(w / h, h / w)
            if length_to_width_ratio <= ratio_thresh and area > max_area:
                max_area = area
                largest_contour = contour
    return [largest_contour] if largest_contour is not None else []


def check_contour_pixels(contour, image_shape, thick_px, thin_px):
    """(contour-border pixels under a thick ellipse, fraction of border pixels under a thin ellipse)."""
    contour_mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.drawContours(contour_mask, [contour], -1, (255), 1)
    ellipse_mask_thick = np.zeros(image_shape, dtype=np.uint8)
    ellipse_mask_thin = np.zeros(image_shape, dtype=np.uint8)
    ellipse = cv2.fitEllipse(contour)
    cv2.ellipse(ellipse_mask_thick, ellipse, (255), thick_px)
    cv2.ellipse(ellipse_mask_thin, ellipse, (255), thin_px)
    # cv2.countNonZero gives the same counts as JEO's np.sum(... > 0), several times faster
    absolute_pixel_total_thick = cv2.countNonZero(cv2.bitwise_and(contour_mask, ellipse_mask_thick))
    absolute_pixel_total_thin = cv2.countNonZero(cv2.bitwise_and(contour_mask, ellipse_mask_thin))
    total_border_pixels = cv2.countNonZero(contour_mask)
    ratio = absolute_pixel_total_thin / total_border_pixels if total_border_pixels > 0 else 0
    return absolute_pixel_total_thick, ratio


def check_ellipse_goodness(binary_image, contour):
    """Fraction of the filled fitted ellipse covered by white pixels (JEO ellipse_goodness[0])."""
    ellipse = cv2.fitEllipse(contour)
    mask = np.zeros_like(binary_image)
    cv2.ellipse(mask, ellipse, (255), -1)
    # Both images hold only 0/255, so these counts equal JEO's np.sum(mask == 255) and
    # np.sum((binary_image == 255) & (mask == 255)).
    ellipse_area = cv2.countNonZero(mask)
    if ellipse_area == 0:
        return 0
    covered_pixels = cv2.countNonZero(cv2.bitwise_and(binary_image, mask))
    return covered_pixels / ellipse_area


def optimize_contours_by_angle(contours, p: PupilParams):
    """Keep contour points whose neighbours open towards the centroid. Vectorised JEO loop, same result."""
    if len(contours) < 1:
        return None
    pts = np.concatenate(contours[0], axis=0)          # (n, 2) int32, as in JEO
    n = len(pts)
    spacing = int(n / p.angle_spacing_divisor)
    idx = np.arange(n)
    prev_idx = np.where(idx - spacing >= 0, idx - spacing, (-spacing) % n)   # JEO: all_contours[-spacing]
    next_idx = np.where(idx + spacing < n, idx + spacing, spacing)
    vec1 = pts[prev_idx] - pts
    vec2 = pts[next_idx] - pts
    centroid = np.mean(pts, axis=0)
    to_centroid = centroid - pts
    score = to_centroid[:, 0] * ((vec1 + vec2) / 2)[:, 0] + to_centroid[:, 1] * ((vec1 + vec2) / 2)[:, 1]
    keep = score >= np.cos(np.radians(p.angle_cos_threshold_deg))
    return np.ascontiguousarray(pts[keep], dtype=np.int32).reshape((-1, 1, 2))


# ---- the same computations on a sub-image -------------------------------------------
# Every non-zero pixel JEO works with lies inside the mask square (plus what dilation adds) or inside
# the box of the fitted ellipse (plus the outline thickness). Working on that region only gives the
# same numbers several times faster; drawing and contour tracing in OpenCV are translation invariant
# for integer shifts. detect_pupil(..., fast=False) keeps the full-frame path to compare against.

def _square_dilated(gray, darkest, value, p: PupilParams, kernel):
    """threshold + mask_outside_square + dilate + findContours, on the square and a dilation margin."""
    h, w = gray.shape[:2]
    half = p.mask_size // 2
    x, y = darkest
    sx0, sy0, sx1, sy1 = max(0, x - half), max(0, y - half), min(w, x + half), min(h, y + half)
    m = p.dilate_kernel * p.dilate_iterations            # ≥ how far dilation can grow the white area
    rx0, ry0, rx1, ry1 = max(0, sx0 - m), max(0, sy0 - m), min(w, sx1 + m), min(h, sy1 + m)
    canvas = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
    if sx1 > sx0 and sy1 > sy0:
        _, sq = cv2.threshold(gray[sy0:sy1, sx0:sx1], value, 255, cv2.THRESH_BINARY_INV)
        canvas[sy0 - ry0:sy1 - ry0, sx0 - rx0:sx1 - rx0] = sq
    dilated = cv2.dilate(canvas, kernel, iterations=p.dilate_iterations)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(rx0, ry0))
    return dilated, (rx0, ry0), contours


def _contour_scores(dilated, origin, contour, image_shape, p: PupilParams):
    """(check_ellipse_goodness, check_contour_pixels...) on a sub-image; None if the ellipse is not finite."""
    ellipse = cv2.fitEllipse(contour)
    box = cv2.boxPoints(ellipse)
    if not np.isfinite(box).all():
        return None
    h, w = image_shape[:2]
    pad = max(p.goodness_thick_px, p.goodness_thin_px) + 2
    ox, oy = origin
    x0 = max(0, min(ox, int(np.floor(box[:, 0].min())) - pad))
    y0 = max(0, min(oy, int(np.floor(box[:, 1].min())) - pad))
    x1 = min(w, max(ox + dilated.shape[1], int(np.ceil(box[:, 0].max())) + pad + 1))
    y1 = min(h, max(oy + dilated.shape[0], int(np.ceil(box[:, 1].max())) + pad + 1))
    shape = (y1 - y0, x1 - x0)
    binary = np.zeros(shape, np.uint8)
    binary[oy - y0:oy - y0 + dilated.shape[0], ox - x0:ox - x0 + dilated.shape[1]] = dilated
    shifted = ((ellipse[0][0] - x0, ellipse[0][1] - y0), ellipse[1], ellipse[2])
    c = contour - np.array([[[x0, y0]]], dtype=contour.dtype)
    # check_ellipse_goodness
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, shifted, (255), -1)
    area = cv2.countNonZero(mask)
    covered = cv2.countNonZero(cv2.bitwise_and(binary, mask)) / area if area else 0
    # check_contour_pixels
    contour_mask = np.zeros(shape, np.uint8)
    cv2.drawContours(contour_mask, [c], -1, (255), 1)
    thick_mask = np.zeros(shape, np.uint8)
    thin_mask = np.zeros(shape, np.uint8)
    cv2.ellipse(thick_mask, shifted, (255), p.goodness_thick_px)
    cv2.ellipse(thin_mask, shifted, (255), p.goodness_thin_px)
    thick = cv2.countNonZero(cv2.bitwise_and(contour_mask, thick_mask))
    thin = cv2.countNonZero(cv2.bitwise_and(contour_mask, thin_mask))
    border = cv2.countNonZero(contour_mask)
    return covered, thick, (thin / border if border > 0 else 0)


def detect_pupil(image, p: PupilParams, fast: bool = True) -> PupilResult:
    """JEO process_frame + process_frames, pupil part only. image: BGR or gray eye frame.
    fast=False: the full-frame computation, exactly as JEO writes it (reference for checks)."""
    frame = crop_to_aspect_ratio(image, p.work_width, p.work_height)
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    darkest = get_darkest_area(gray, p)
    if darkest is None or not (0 <= darkest[0] < gray.shape[1] and 0 <= darkest[1] < gray.shape[0]):
        return PupilResult(False)
    darkest_value = int(gray[darkest[1], darkest[0]])

    kernel = np.ones((p.dilate_kernel, p.dilate_kernel), np.uint8)
    best_goodness, best_ratio, best_contours, best_offset = 0, 0.0, [], None
    for offset in p.threshold_offsets:
        scores = None
        if fast:
            dilated, origin, contours = _square_dilated(gray, darkest, darkest_value + offset, p, kernel)
        else:
            _, binary = cv2.threshold(gray, darkest_value + offset, 255, cv2.THRESH_BINARY_INV)
            binary = mask_outside_square(binary, darkest, p.mask_size)
            dilated = cv2.dilate(binary, kernel, iterations=p.dilate_iterations)
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        reduced = filter_contours_by_area_and_return_largest(contours, p.min_contour_area, p.max_aspect_ratio)
        if not reduced or len(reduced[0]) <= 5:
            continue
        if fast:
            scores = _contour_scores(dilated, origin, reduced[0], gray.shape, p)
            if scores is None:                      # degenerate ellipse: full-frame path, as JEO
                full = np.zeros(gray.shape[:2], np.uint8)
                full[origin[1]:origin[1] + dilated.shape[0], origin[0]:origin[0] + dilated.shape[1]] = dilated
                dilated = full
        if scores is not None:
            covered, thick, ratio = scores
        else:
            covered = check_ellipse_goodness(dilated, reduced[0])
            thick, ratio = check_contour_pixels(reduced[0], dilated.shape, p.goodness_thick_px, p.goodness_thin_px)
        goodness = covered * thick * thick * ratio
        if goodness > 0 and goodness > best_goodness:
            best_goodness, best_ratio, best_contours, best_offset = goodness, ratio, reduced, offset

    points = optimize_contours_by_angle(best_contours, p)
    if points is None or len(points) < 5:
        return PupilResult(False, goodness=float(best_goodness), threshold_offset=best_offset, darkest=darkest)
    (cx, cy), (a, b), angle = cv2.fitEllipse(points)
    return PupilResult(True, float(cx), float(cy), float(a), float(b), float(angle),
                       conf=float(best_ratio), goodness=float(best_goodness),
                       threshold_offset=best_offset, darkest=darkest)


# ---- command line ------------------------------------------------------------

def _load_jeo_module():
    """Import JEO's FrontCamera tracker read-only, with its windows and file writes disabled."""
    import importlib.util
    import os
    import tempfile
    from .config import ROOT

    path = ROOT / "third_party" / "jeo" / "FrontCameraTracker" / "Orlosky3DEyeTrackerFrontCamera.py"
    spec = importlib.util.spec_from_file_location("jeo_frontcam", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.cv2 = type("cv2_no_gui", (), {})()          # JEO's own cv2 handle, with imshow/waitKey as no-ops
    for name in dir(cv2):
        if not name.startswith("__"):
            setattr(mod.cv2, name, getattr(cv2, name))
    mod.cv2.imshow = lambda *a, **k: None
    mod.cv2.waitKey = lambda *a, **k: -1
    os.chdir(tempfile.mkdtemp(prefix="jeo_cmp_"))   # compute_gaze_vector writes gaze_vector.txt in cwd
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chạy detector đồng tử (copy từ JEO) trên video, đo thời gian")
    ap.add_argument("--config")
    ap.add_argument("--video", help="video mắt (vd third_party/jeo/eye_test.mp4)")
    ap.add_argument("--compare-jeo", metavar="VIDEO", help="so từng frame với hàm gốc của JEO")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)
    p = PupilParams.from_config(load_config(args.config)["pupil_detector"])

    if args.compare_jeo:
        import os
        video = os.path.abspath(args.compare_jeo)
        jeo = _load_jeo_module()
        cap = cv2.VideoCapture(video)
        def flat(e):
            return None if e is None else (e[0][0], e[0][1], e[1][0], e[1][1], e[2])

        n = same = 0
        max_center_diff = 0.0
        while args.max_frames is None or n < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ref = flat(jeo.process_frame(frame.copy()))
            mine = flat(detect_pupil(frame, p).ellipse)
            n += 1
            if ref == mine:
                same += 1
                continue
            if ref is not None and mine is not None:
                max_center_diff = max(max_center_diff, abs(ref[0] - mine[0]), abs(ref[1] - mine[1]))
            print(f"frame {n - 1}: JEO={ref} | src={mine}")
        print(f"{same}/{n} frame giống hệt JEO (so sánh ==, không dung sai); "
              f"lệch tâm lớn nhất ở các frame khác: {max_center_diff:.6f} px")
        return 0 if same == n else 1

    if not args.video:
        ap.error("cần --video hoặc --compare-jeo")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"không mở được {args.video}", file=sys.stderr)
        return 1
    times, confs, found = [], [], 0
    while args.max_frames is None or len(times) < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        r = detect_pupil(frame, p)
        times.append(time.perf_counter() - t0)
        found += r.found
        if r.found:
            confs.append(r.conf)
        if args.show:
            vis = crop_to_aspect_ratio(frame, p.work_width, p.work_height)
            if r.found:
                cv2.ellipse(vis, r.ellipse, (0, 255, 255), 2)
                cv2.putText(vis, f"conf {r.conf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("jeo_pupil", vis)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    if args.show:
        cv2.destroyAllWindows()
    if not times:
        print("video không có frame nào", file=sys.stderr)
        return 1
    ms = np.array(times) * 1000
    print(f"{len(ms)} frame | tìm thấy đồng tử {found}/{len(ms)} ({100 * found / len(ms):.1f}%)")
    print(f"thời gian/frame (ms): trung vị {np.median(ms):.2f} | p95 {np.percentile(ms, 95):.2f} | "
          f"max {ms.max():.2f}  → trần ~{1000 / np.median(ms):.0f} frame/s nếu chỉ chạy detector")
    if confs:
        print(f"conf: trung vị {np.median(confs):.3f} | p5 {np.percentile(confs, 5):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
