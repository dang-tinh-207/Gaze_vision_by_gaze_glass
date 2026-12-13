"""Pha 1: measure the real capture fps over time, to see whether it drops.

    python -m src.test_fps                              # duration and cameras from config.yaml
    python -m src.test_fps --minutes 10 --cams pupil
    python -m src.test_fps --cams pupil --with-detector # also run pupil detection on every pupil frame
    python -m src.test_fps --probe pupil                # try every mode in cameras.pupil.probe_modes

Writes to outputs/fps/<YYYYmmdd_HHMMSS>/:
    fps_windows.csv     one row per camera per window (test_fps.window_s), fps from timestamps
    frames.csv          one row per frame (if test_fps.save_frame_timestamps)
    detector.csv        one row per processed pupil frame (--with-detector)
    camera_report.yaml  what was requested vs what the driver reports
    summary.txt         the summary printed at the end
    probe.csv           (--probe) one row per mode tried
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
import time

import numpy as np
import yaml

from .capture import CameraThread, ROLES, format_report, start_cameras, stop_cameras
from .config import ConfigError, apply_runtime, load_config, output_dir


class WindowCounter:
    """Splits one camera's frame timestamps into fixed windows [t0 + k*w, t0 + (k+1)*w)."""

    def __init__(self, role, t0, window_s, writer):
        self.role, self.t0, self.w, self.writer = role, t0, window_s, writer
        self.k = 0
        self.prev_t = None
        self.last_row = None
        self.fps_list = []
        self._reset()

    def _reset(self):
        self.n = self.dups = self.fails = 0
        self.dts = []

    def add_frame(self, t, dup):
        self._advance(t)
        self.n += 1
        self.dups += dup
        if self.prev_t is not None:
            self.dts.append(t - self.prev_t)
        self.prev_t = t

    def add_failure(self, t):
        self._advance(t)
        self.fails += 1

    def _advance(self, t):
        while t >= self.t0 + (self.k + 1) * self.w:
            self._emit()

    def close_until(self, now):
        """Emit windows that ended at least one window ago (late timestamps can no longer arrive)."""
        while now >= self.t0 + (self.k + 2) * self.w:
            self._emit()

    def _emit(self):
        dts = np.array(self.dts) * 1000 if self.dts else np.array([math.nan])
        row = {
            "t_end_s": round((self.k + 1) * self.w, 3), "camera": self.role, "frames": self.n,
            "fps": round(self.n / self.w, 2),
            "dt_mean_ms": round(float(np.mean(dts)), 3), "dt_max_ms": round(float(np.max(dts)), 3),
            "duplicates": self.dups, "read_failures": self.fails,
        }
        self.writer.writerow(row)
        self.last_row = row
        self.fps_list.append(row["fps"])
        self.k += 1
        self._reset()


def _csv(path, fields):
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return f, w


def summarize(role, ts, dup_flags, fails, win_fps, warmup_s, gap_factor, window_s) -> list[str]:
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return [f"[{role}] không nhận được frame nào"]
    keep = ts >= ts[0] + warmup_s
    t = ts[keep]
    dup = np.asarray(dup_flags, dtype=bool)[keep]
    if t.size < 3:
        return [f"[{role}] quá ít frame sau warmup ({t.size})"]
    dt_ms = np.diff(t) * 1000
    med = float(np.median(dt_ms))
    gaps = int(np.sum(dt_ms > gap_factor * med))
    dups = int(dup.sum())
    tu = t[~dup]
    unique_fps = (tu.size - 1) / (tu[-1] - tu[0]) if tu.size > 1 and tu[-1] > tu[0] else math.nan
    win = np.asarray(win_fps[int(math.ceil(warmup_s / window_s)):] or [math.nan])
    lines = [
        f"[{role}] {t.size} frame trong {t[-1] - t[0]:.1f} s (sau {warmup_s:g} s warmup)",
        f"    fps trung bình (từ timestamp): {(t.size - 1) / (t[-1] - t[0]):.2f}"
        f" | fps THẬT (bỏ frame lặp): {unique_fps:.2f}",
        f"    fps theo cửa sổ {window_s:g} s: min {np.nanmin(win):.1f} | trung vị {np.nanmedian(win):.1f} | max {np.nanmax(win):.1f}",
        f"    khoảng giữa 2 frame (ms): trung vị {med:.2f} | p95 {np.percentile(dt_ms, 95):.2f} | "
        f"p99 {np.percentile(dt_ms, 99):.2f} | max {dt_ms.max():.2f}",
        f"    gap > {gap_factor:g}× trung vị: {gaps} | frame lặp (driver gửi lại buffer cũ): {dups} | read() lỗi: {fails}",
    ]
    span = t[-1] - t[0]
    if span >= 120:
        first = t[t < t[0] + 60]
        last = t[t >= t[-1] - 60]
        f1 = (first.size - 1) / (first[-1] - first[0])
        f2 = (last.size - 1) / (last[-1] - last[0])
        lines.append(f"    phút đầu {f1:.2f} fps → phút cuối {f2:.2f} fps ({100 * (f2 - f1) / f1:+.1f}%)")
    return lines


def run_test(cfg, args) -> int:
    tc = cfg["test_fps"]
    roles = args.cams or list(tc["cameras"])
    minutes = float(args.minutes if args.minutes is not None else tc["duration_min"])
    window_s, warmup_s = float(tc["window_s"]), float(tc["warmup_s"])
    out = output_dir(cfg, "fps", dt.datetime.now().strftime("%Y%m%d_%H%M%S"))

    detector = None
    if args.with_detector:
        if "pupil" not in roles:
            raise ConfigError("--with-detector cần camera pupil trong --cams")
        from .jeo_pupil import PupilParams, detect_pupil
        params = PupilParams.from_config(cfg["pupil_detector"])
        detector = lambda img: detect_pupil(img, params)  # noqa: E731

    # Without a detector nobody consumes frames, so the queues stay off.
    queues = {r: (None if (detector and r == "pupil") else 0) for r in roles}
    cams = start_cameras(cfg, roles, record_timestamps=True, queue_len_override=queues)
    reports = {r: th.report for r, th in cams.items()}
    with open(out / "camera_report.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(reports, f, allow_unicode=True, sort_keys=False)
    for th in cams.values():
        print(format_report(th.report))

    fw, win_writer = _csv(out / "fps_windows.csv",
                          ["t_end_s", "camera", "frames", "fps", "dt_mean_ms", "dt_max_ms", "duplicates", "read_failures"])
    ff = frames_writer = None
    if tc["save_frame_timestamps"]:
        ff, frames_writer = _csv(out / "frames.csv", ["camera", "seq", "t", "read_ms", "duplicate"])
    fd = det_writer = None
    if detector:
        fd, det_writer = _csv(out / "detector.csv",
                              ["seq", "t", "proc_ms", "latency_ms", "found", "conf", "cx", "cy"])

    for th in cams.values():      # drop frames that arrived while the other cameras were still opening
        th.pop_timestamps()
        th.clear_queue()
    stats0 = {r: th.stats() for r, th in cams.items()}
    t0 = time.perf_counter()
    t_end = t0 + minutes * 60
    counters = {r: WindowCounter(r, t0, window_s, win_writer) for r in roles}
    all_t = {r: [] for r in roles}
    all_dup = {r: [] for r in roles}
    n_fail = {r: 0 for r in roles}
    proc_ms, det_found, det_conf = [], 0, []
    poll = float(tc["poll_interval_s"])
    print(f"\nĐang đo {minutes:g} phút → {out}\nCtrl+C để dừng sớm (vẫn ghi kết quả).\n")

    def collect(now, check=True):
        for role, th in cams.items():
            frames, fails = th.pop_timestamps()
            c = counters[role]
            for seq, t, read_s, dup in frames:
                c.add_frame(t, dup)
                all_t[role].append(t)
                all_dup[role].append(dup)
                if frames_writer:
                    frames_writer.writerow({"camera": role, "seq": seq, "t": f"{t - t0:.6f}",
                                            "read_ms": f"{read_s * 1000:.3f}", "duplicate": int(dup)})
            for t in fails:
                c.add_failure(t)
                n_fail[role] += 1
            c.close_until(now)
            if check and th.finished:
                raise RuntimeError(f"[{role}] camera đã dừng: {th.error}")

    next_collect, next_print = t0 + poll, t0 + window_s
    try:
        while True:
            now = time.perf_counter()
            if now >= t_end:
                break
            if detector:
                frame = cams["pupil"].get(timeout=poll)
                if frame is not None:
                    a = time.perf_counter()
                    r = detector(frame.image)
                    b = time.perf_counter()
                    proc_ms.append((b - a) * 1000)
                    det_found += r.found
                    if r.found:
                        det_conf.append(r.conf)
                    det_writer.writerow({"seq": frame.seq, "t": f"{frame.t - t0:.6f}",
                                         "proc_ms": f"{(b - a) * 1000:.3f}",
                                         "latency_ms": f"{(b - frame.t) * 1000:.3f}",
                                         "found": int(r.found), "conf": f"{r.conf:.4f}",
                                         "cx": f"{r.cx:.3f}", "cy": f"{r.cy:.3f}"})
            else:
                time.sleep(max(0.0, next_collect - now))
            now = time.perf_counter()
            if now < next_collect:
                continue
            collect(now)
            next_collect = now + poll
            if now >= next_print:
                next_print = now + window_s
                parts = [f"{r}: {counters[r].last_row['fps']:6.1f} fps (dt max {counters[r].last_row['dt_max_ms']:.1f} ms)"
                         for r in roles if counters[r].last_row]
                if detector:
                    s = cams["pupil"].stats()
                    parts.append(f"detector: hàng đợi {s['queued']} | bỏ {s['dropped'] - stats0['pupil']['dropped']}")
                print(f"t={now - t0:7.1f}s  " + "  ||  ".join(parts), flush=True)
    except KeyboardInterrupt:
        print("\nDừng sớm theo yêu cầu.")
    except RuntimeError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
    finally:
        t_stop = time.perf_counter()
        stats = {r: {k: v - stats0[r][k] if k != "queued" else v for k, v in th.stats().items()}
                 for r, th in cams.items()}
        stop_cameras(cams)
        # Flush remaining timestamps; close only windows that ended before the stop (drop the partial last one).
        collect(t_stop + window_s, check=False)
        for f in (fw, ff, fd):
            if f:
                f.close()

    lines = [f"test_fps {dt.datetime.now():%Y-%m-%d %H:%M} | {out}"]
    for role in roles:
        lines += summarize(role, all_t[role], all_dup[role], n_fail[role], counters[role].fps_list,
                           warmup_s, float(tc["gap_warn_factor"]), window_s)
    if detector:
        s = stats["pupil"]
        lines.append(f"[detector] xử lý {len(proc_ms)} / {s['frames']} frame pupil | bỏ do hàng đợi đầy: {s['dropped']}"
                     f" | còn trong hàng đợi lúc dừng: {s['queued']}")
        if proc_ms:
            pm = np.array(proc_ms)
            lines.append(f"    thời gian xử lý (ms): trung vị {np.median(pm):.2f} | p95 {np.percentile(pm, 95):.2f} | "
                         f"max {pm.max():.2f} | tìm thấy đồng tử {100 * det_found / len(pm):.1f}%"
                         + (f" | conf trung vị {np.median(det_conf):.3f}" if det_conf else ""))
    text = "\n".join(lines)
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return 0


def run_probe(cfg, role) -> int:
    tc = cfg["test_fps"]
    cam = cfg["cameras"][role]
    modes = cam.get("probe_modes") or []
    if not modes:
        raise ConfigError(f"cameras.{role}.probe_modes đang trống")
    out = output_dir(cfg, "fps", dt.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_probe_{role}")
    warmup_s, seconds = float(tc["warmup_s"]), float(tc["probe_seconds"])
    fields = ["fourcc", "width", "height", "fps_requested", "driver_fourcc", "driver_size", "driver_fps",
              "frame_size", "fps_measured", "dt_max_ms", "duplicates", "read_failures", "error"]
    f, w = _csv(out / "probe.csv", fields)
    rows = []
    for mode in modes:
        c = dict(cam) | dict(mode)
        row = {"fourcc": c.get("fourcc"), "width": c.get("width"), "height": c.get("height"),
               "fps_requested": c.get("fps")}
        print(f"→ thử {row['fourcc']} {row['width']}x{row['height']} @ {row['fps_requested']} ...", flush=True)
        th = CameraThread(role, c, cfg["capture"], queue_len=0, record_timestamps=True)
        th.start()
        try:
            rep = th.wait_ready(float(cfg["capture"]["open_timeout_s"]))
            time.sleep(warmup_s)
            th.pop_timestamps()
            time.sleep(seconds)
            frames, fails = th.pop_timestamps()
            d = rep["driver_reports"]
            ts = np.array([t for _, t, _, _ in frames])
            row |= {"driver_fourcc": d["fourcc"], "driver_size": f"{d['width']:.0f}x{d['height']:.0f}",
                    "driver_fps": round(d["fps"], 2),
                    "frame_size": f"{rep['frame_shape'][1]}x{rep['frame_shape'][0]}",
                    "fps_measured": round((ts.size - 1) / (ts[-1] - ts[0]), 2) if ts.size > 1 else 0,
                    "dt_max_ms": round(float(np.diff(ts).max() * 1000), 2) if ts.size > 1 else "",
                    "duplicates": sum(dup for *_, dup in frames), "read_failures": len(fails), "error": ""}
        except Exception as exc:   # one mode failing should not stop the probe
            row["error"] = str(exc)
        finally:
            th.stop()
        w.writerow(row)
        f.flush()
        rows.append(row)
    f.close()
    print(f"\nKết quả ({seconds:g} s mỗi chế độ, sau {warmup_s:g} s warmup) → {out / 'probe.csv'}")
    print(f"{'yêu cầu':28s} | {'frame thật':10s} | {'fps đo':>7s} | {'driver báo':>10s} | lặp | lỗi")
    for r in sorted(rows, key=lambda r: -(r.get("fps_measured") or 0)):
        req = f"{r['fourcc']} {r['width']}x{r['height']}@{r['fps_requested']}"
        if r["error"]:
            print(f"{req:28s} | LỖI: {r['error']}")
        else:
            print(f"{req:28s} | {r['frame_size']:10s} | {r['fps_measured']:7.2f} | {r['driver_fps']:10.2f} | "
                  f"{r['duplicates']:3d} | {r['read_failures']}")
    print("Lưu ý: 'frame thật' khác 'yêu cầu' nghĩa là driver không nhận chế độ đó và tự chọn chế độ khác.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 1: đo fps thật theo thời gian, ghi CSV")
    ap.add_argument("--config")
    ap.add_argument("--minutes", type=float, help="ghi đè test_fps.duration_min")
    ap.add_argument("--cams", nargs="+", choices=ROLES, help="ghi đè test_fps.cameras")
    ap.add_argument("--with-detector", action="store_true", help="chạy detector đồng tử trên mọi frame pupil")
    ap.add_argument("--probe", choices=ROLES, help="thử lần lượt các chế độ trong cameras.<cam>.probe_modes")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        return run_probe(cfg, args.probe) if args.probe else run_test(cfg, args)
    except (ConfigError, RuntimeError, TimeoutError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
