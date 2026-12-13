"""Human-readable report of a processed session: fixations/glances per dish, dish-to-dish transitions.

    python -m src.report <session_folder>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .aoi import LABEL_INVALID, LABEL_NONE, LABEL_TRAY, LABEL_UNKNOWN, dish_names
from .config import apply_runtime, load_config, load_yaml
from .events import read_events, read_rows


def _scene_times(folder: Path) -> np.ndarray:
    p = folder / "scene_tracking.csv"
    if not p.exists():
        return np.array([])
    with open(p, encoding="utf-8") as f:
        return np.array([float(r["t"]) for r in csv.DictReader(f)])


def number_dwells(events, dishes) -> list:
    """Dish dwells in time order with their per-type number: [(k, Event)]."""
    counters, out = {}, []
    for ev in sorted((e for e in events if e.is_dwell and e.aoi_or_from in dishes), key=lambda e: e.start):
        counters[ev.type] = counters.get(ev.type, 0) + 1
        out.append((counters[ev.type], ev))
    return out


def number_transitions(events) -> list:
    counters, out = {}, []
    for ev in sorted((e for e in events if not e.is_dwell), key=lambda e: e.start):
        counters[ev.type] = counters.get(ev.type, 0) + 1
        out.append((counters[ev.type], ev))
    return out


TYPE_NAME = {"fixation": "fixation", "glance": "glance", "saccade": "saccade", "gaze_shift": "gaze shift"}


def make_report(folder, cfg: dict) -> str:
    folder = Path(folder)
    rows = read_rows(folder / "raw.csv")
    events = read_events(folder / "events.csv")
    meta = load_yaml(folder / "session.yaml") if (folder / "session.yaml").exists() else {}
    dishes = dish_names(cfg)
    ev_cfg = cfg["events"]
    scene_t = _scene_times(folder)

    t = np.array([float(r["t"]) for r in rows])
    valid = np.array([r["valid"] == "1" for r in rows])
    aoi = np.array([r["aoi"] for r in rows])
    n = len(rows)
    span = float(t[-1] - t[0]) if n > 1 else 0.0
    rate = (n - 1) / span if span > 0 else float("nan")
    dt_med = float(np.median(np.diff(t))) if n > 1 else 0.0
    scene_rate = (len(scene_t) - 1) / (scene_t[-1] - scene_t[0]) if len(scene_t) > 1 else float("nan")
    with_h = np.isin(aoi, dishes + [LABEL_TRAY, LABEL_NONE])

    L = []
    L.append(f"KẾT QUẢ THỰC NGHIỆM | {meta.get('created', '')} | {folder}")
    L.append(f"Thời lượng {meta.get('duration_s', span):.2f} s | mẫu pupil {n} ({rate:.1f} Hz) | "
             f"frame scene thật {len(scene_t)} ({scene_rate:.1f} Hz)")
    if n:
        L.append(f"Mẫu hợp lệ (thấy đồng tử): {100 * valid.mean():.1f}% | trong số đó có homography "
                 f"(≥{cfg['aruco']['min_tags']} tag, frame scene đủ gần): "
                 f"{100 * with_h.sum() / max(1, valid.sum()):.1f}%")
    L.append(f"Tham số: T_MIN={ev_cfg['T_MIN']} s, T1={ev_cfg['T1']} s, T2={ev_cfg['T2']} s, "
             f"BLINK_MAX={ev_cfg['BLINK_MAX']} s. 'giây thứ' tính từ lúc bắt đầu ghi.")
    L.append("")

    dw = number_dwells(events, dishes)
    L.append("NHÌN ĐĨA (fixation: >= T1, glance: ngắn hơn)")
    if not dw:
        L.append("  (không có)")
    for k, ev in dw:
        n_scene = int(np.sum((scene_t >= ev.start) & (scene_t <= ev.end))) if len(scene_t) else 0
        L.append(f"  {TYPE_NAME[ev.type]} {k}: đĩa {ev.aoi_or_from}: giây thứ {ev.start:.2f}: "
                 f"{ev.n_samples} frame pupil ({ev.n_on_aoi} mẫu trên đĩa), {n_scene} frame scene | "
                 f"kéo dài {ev.duration:.2f} s (đến giây {ev.end:.2f})")
    L.append("")

    tr = number_transitions(events)
    L.append("CHUYỂN ĐĨA (saccade: < T2, gaze shift: >= T2)")
    if not tr:
        L.append("  (không có)")
    for k, ev in tr:
        L.append(f"  {TYPE_NAME[ev.type]} {k}: đĩa {ev.aoi_or_from} → đĩa {ev.to}: {ev.duration:.2f} s "
                 f"(giây {ev.start:.2f} → {ev.end:.2f}) | đi qua: {ev.via or '-'}")
    L.append("")

    L.append("THỜI GIAN THEO VÙNG (số mẫu × chu kỳ mẫu trung vị)")
    parts = []
    for lab in dishes + [LABEL_TRAY, LABEL_NONE, LABEL_UNKNOWN, LABEL_INVALID]:
        c = int(np.sum(aoi == lab))
        if c:
            parts.append(f"{lab}: {c * dt_med:.2f} s ({100 * c / n:.0f}%)")
    L.append("  " + " | ".join(parts) if parts else "  (không có mẫu)")

    other = [e for e in events if e.is_dwell and e.aoi_or_from not in dishes]
    if other:
        L.append("  dwell ngoài đĩa: " + ", ".join(f"{e.aoi_or_from} {e.start:.2f}–{e.end:.2f} s" for e in other))

    gq = []
    for name, key in (("gaze_calibration", "fit"), ("intrinsics", None)):
        p = folder / "calib" / cfg[name]["file"]
        if p.exists():
            d = load_yaml(p)
            if key and d.get(key):
                f = d[key]
                gq.append(f"calibration điểm nhìn: RMS {f.get('rms_deg', float('nan')):.2f}° "
                          f"({f.get('rms_px', float('nan')):.1f} px) trên các điểm fit")
                if d.get("validation_mean_deg") is not None:
                    gq.append(f"kiểm tra trên điểm khác: trung bình {d['validation_mean_deg']:.2f}°")
            elif key is None and d.get("rms_px") is not None:
                gq.append(f"intrinsics: RMS reprojection {d['rms_px']:.3f} px")
    if gq:
        L.append("")
        L.append("CHẤT LƯỢNG CALIBRATION: " + " | ".join(gq))
    return "\n".join(L) + "\n"


def write_report(folder, cfg: dict) -> str:
    text = make_report(folder, cfg)
    (Path(folder) / "report.txt").write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Báo cáo fixation / chuyển đĩa của một phiên đã xử lý")
    ap.add_argument("session")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    print(write_report(args.session, cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
