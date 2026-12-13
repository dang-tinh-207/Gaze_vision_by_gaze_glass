"""Pha 6: manual ground truth for a recorded session → gt.csv (start, end, label).

    python -m src.annotate <session_folder>

Plays the scene video (with the eye video in a corner) at annotate.speed. A label key (annotate.keys,
default A/B/C/N) sets the label from the current frame on, until the next key.
Keys: label keys | SPACE pause/play | , and . one frame back/forward | [ and ] one second back/forward
      BACKSPACE remove the last mark | S save | Q save and quit | ESC quit without saving
An existing gt.csv is loaded, so annotation can be continued.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from . import ui
from .config import ConfigError, apply_runtime, load_config
from .events import read_rows
from .gaze_pipeline import num
from .session import SessionReader

GT_COLUMNS = ["start", "end", "label"]
CACHE_FRAMES = 64


class FrameSource:
    """Random access to the frames of a video, with a small cache for stepping back."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ConfigError(f"không mở được {path}")
        self.pos = 0
        self.cache = OrderedDict()

    def get(self, i: int):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        if i != self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.cap.read()
        self.pos = i + 1
        if not ok:
            return None
        self.cache[i] = img
        if len(self.cache) > CACHE_FRAMES:
            self.cache.popitem(last=False)
        return img

    def close(self):
        self.cap.release()


def marks_to_segments(marks, t_end: float) -> list:
    """[(t, label)] → [(start, end, label)], consecutive equal labels merged."""
    marks = sorted(marks)
    segs = []
    for i, (t, lab) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else t_end
        if end <= t:
            continue
        if segs and segs[-1][2] == lab and abs(segs[-1][1] - t) < 1e-9:
            segs[-1] = (segs[-1][0], end, lab)
        else:
            segs.append((t, end, lab))
    return segs


def write_gt(path, segments) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(GT_COLUMNS)
        for s, e, lab in segments:
            w.writerow([f"{s:.4f}", f"{e:.4f}", lab])


def read_gt(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [(float(r["start"]), float(r["end"]), r["label"]) for r in csv.DictReader(f)]


def run(cfg: dict, folder) -> int:
    ac = cfg["annotate"]
    keymap = {str(k).lower(): str(v) for k, v in ac["keys"].items()}
    reader = SessionReader(folder)
    folder = reader.folder
    scene_t = [r["t"] for r in reader.table("scene")]
    if not scene_t:
        raise ConfigError("phiên không có frame scene")
    scene = FrameSource(reader.video_path("scene"))
    pupil, pupil_t = None, []
    try:
        pupil = FrameSource(reader.video_path("pupil"))
        pupil_t = [r["t"] for r in reader.table("pupil")]
    except (ConfigError, FileNotFoundError):
        pass
    gaze = None
    if ac.get("show_gaze") and (folder / "raw.csv").exists():
        rows = read_rows(folder / "raw.csv")
        gaze = (np.array([float(r["t"]) for r in rows]),
                np.array([[num(r["gaze_raw_x"]), num(r["gaze_raw_y"])] for r in rows]))
    gt_path = folder / "gt.csv"
    marks = [(s, lab) for s, _, lab in read_gt(gt_path)] if gt_path.exists() else []
    history = []
    speed = float(ac["speed"])
    t_end = scene_t[-1] + (scene_t[-1] - scene_t[-2] if len(scene_t) > 1 else 0.0)
    i, playing, saved = 0, False, True
    win = "annotate"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    print(__doc__)
    try:
        while True:
            t = scene_t[i]
            img = scene.get(i)
            vis = img.copy() if img is not None else np.zeros((480, 640, 3), np.uint8)
            if pupil is not None and pupil_t:
                j = min(max(bisect.bisect_left(pupil_t, t), 0), len(pupil_t) - 1)
                eye = pupil.get(j)
                if eye is not None:
                    w = vis.shape[1] // 4
                    eye = cv2.resize(ui.to_bgr(eye), (w, w * eye.shape[0] // eye.shape[1]))
                    vis[-eye.shape[0]:, -eye.shape[1]:] = eye
            if gaze is not None:
                k = int(np.argmin(np.abs(gaze[0] - t)))
                if np.isfinite(gaze[1][k]).all():
                    cv2.circle(vis, tuple(int(v) for v in gaze[1][k]), 12, ui.CYAN, 2, cv2.LINE_AA)
            lab = next((l for tm, l in sorted(marks, reverse=True) if tm <= t + 1e-9), "-")
            keys_txt = " ".join(f"{k.upper()}={v}" for k, v in keymap.items())
            ui.lines(vis, [f"t = {t:6.2f} s  frame {i + 1}/{len(scene_t)}  nhan hien tai: {lab}  "
                           f"{'PLAY' if playing else 'PAUSE'}  x{speed:g}",
                           f"{keys_txt} | SPACE play/pause | , . frame | [ ] 1 s | BACKSPACE xoa | S luu | Q luu+thoat"],
                     (10, 30), 0.7, ui.YELLOW)
            vis, _ = ui.fit_width(vis, cfg["display"]["max_width"])
            cv2.imshow(win, vis)
            wait = 1
            if playing and i + 1 < len(scene_t):
                wait = max(1, int(round(1000 * (scene_t[i + 1] - t) / speed)))
            k = ui.key(wait)
            ch = chr(k) if 0 <= k < 256 else ""
            if k == ui.KEY_ESC or ui.window_closed(win):
                break
            if ch == "q":
                write_gt(gt_path, marks_to_segments(marks, t_end))
                saved = True
                break
            if ch in keymap:
                marks = [m for m in marks if abs(m[0] - t) > 1e-9] + [(t, keymap[ch])]
                history.append(t)
                saved = False
            elif k == ui.KEY_BACKSPACE and history:
                tt = history.pop()
                marks = [m for m in marks if abs(m[0] - tt) > 1e-9]
                saved = False
            elif ch == "s":
                write_gt(gt_path, marks_to_segments(marks, t_end))
                saved = True
                print(f"→ {gt_path}")
            elif k == ui.KEY_SPACE:
                playing = not playing
            elif ch == ",":
                i, playing = max(0, i - 1), False
            elif ch == ".":
                i, playing = min(len(scene_t) - 1, i + 1), False
            elif ch == "[":
                i = max(0, bisect.bisect_left(scene_t, t - 1.0))
            elif ch == "]":
                i = min(len(scene_t) - 1, bisect.bisect_left(scene_t, t + 1.0))
            elif playing:
                if i + 1 < len(scene_t):
                    i += 1
                else:
                    playing = False
    finally:
        scene.close()
        if pupil:
            pupil.close()
        cv2.destroyAllWindows()
    if saved and gt_path.exists():
        print(f"→ {gt_path}")
    elif not saved:
        print("Thoát không lưu.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 6: gán nhãn tay → gt.csv")
    ap.add_argument("session")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        return run(cfg, args.session)
    except ConfigError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
