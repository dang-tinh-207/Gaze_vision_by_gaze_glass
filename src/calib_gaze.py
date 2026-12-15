"""Pha 2b: pupil → scene calibration (JEO's five-point method), on undistorted scene coordinates.

    python -m src.calib_gaze

Steps (wear the glasses, scene camera looking at the tray):
  1. SPACE, then look in different directions with the head still. No plates are needed.
     The eyeball centre is estimated from the pupil ellipses (JEO), then locked.
  2. SPACE, then close the eyes for eyes_closed_s (two tones signal when to open them): the pupil
     confidence with and without a pupil gives a suggested pupil_detector.valid_conf_threshold.
  3. Five targets CENTER, TOP, BOTTOM, LEFT, RIGHT. Keep the head still, look at the target, SPACE.
     target_mode marker: hold the calibration card on the tray edge on the side of the shown spot
                         (CENTER: the middle of the tray) and look at its red dot. The target is
                         where the card is detected, so the five targets span the tray itself.
     target_mode screen: align a fingertip with the red dot in the scene preview, then look at the real fingertip.
  4. Check fit error. A large error requires S to save. T: retry just the five targets.
     V: check on other points. R: start again. Q / ESC: quit. B: test the audio before step 2.
Result: calib/<gaze_calibration.file>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from . import ui
from .aoi import make_detector, marker_center_normalized
from .capture import start_cameras, stop_cameras
from .config import ConfigError, apply_runtime, calib_path, load_config, require, save_yaml
from .jeo_gaze import TARGET_NAMES, EyeModel, build_calibration, compute_gaze_vector, fit_warning
from .jeo_pupil import PupilParams, crop_to_aspect_ratio, detect_pupil
from .scene_camera import SceneCamera

MODES = ("marker", "screen")


def suggest_threshold(open_conf, closed_conf):
    """Threshold on pupil confidence that best separates eyes open (pupil) from eyes closed (no pupil):
    the maximum of balanced accuracy over all cut points. None without both kinds of samples."""
    o, c = np.asarray(open_conf, float), np.asarray(closed_conf, float)
    if o.size == 0 or c.size == 0:
        return None
    v = np.unique(np.concatenate([o, c]))
    cands = (v[:-1] + v[1:]) / 2 if v.size > 1 else v
    best = None
    for th in cands:
        tpr, tnr = float(np.mean(o >= th)), float(np.mean(c < th))
        score = (tpr + tnr) / 2
        if best is None or score > best["balanced_accuracy"]:
            best = {"threshold": float(th), "open_kept": tpr, "closed_rejected": tnr, "balanced_accuracy": score}
    best.update({"n_open": int(o.size), "n_closed": int(c.size),
                 "open_conf_median": float(np.median(o)), "closed_conf_median": float(np.median(c))})
    return best


def screen_points(image_size, fractions) -> np.ndarray:
    w, h = image_size
    return np.array([[fx * (w - 1), fy * (h - 1)] for fx, fy in fractions], dtype=np.float64)


def five_point_fractions(margin: float):
    m = float(margin)
    return [(0.5, 0.5), (0.5, m), (0.5, 1 - m), (m, 0.5), (1 - m, 0.5)]          # CENTER TOP BOTTOM LEFT RIGHT


def grid_fractions(grid, margin: float):
    nx, ny = (int(v) for v in grid)
    xs = np.linspace(margin, 1 - margin, nx) if nx > 1 else [0.5]
    ys = np.linspace(margin, 1 - margin, ny) if ny > 1 else [0.5]
    return [(float(x), float(y)) for y in ys for x in xs]


class GazeCalibrator:
    """Data and computations of the calibration, independent of cameras and windows."""

    def __init__(self, cfg: dict, cam: SceneCamera):
        self.cfg, self.cam = cfg, cam
        self.gc = cfg["gaze_calibration"]
        pd = cfg["pupil_detector"]
        self.work = (int(pd["work_width"]), int(pd["work_height"]))
        self.cfg_threshold = pd.get("valid_conf_threshold")
        self.mode = str(self.gc["target_mode"])
        if self.mode not in MODES:
            raise ConfigError(f"gaze_calibration.target_mode='{self.mode}' không hợp lệ; chọn một trong {MODES}")
        self.model = str(self.gc["model"])
        self.margin = float(self.gc["screen_target_margin"])
        self.reset()

    def reset(self):
        self.eye = EyeModel(self.cfg["eye_model"], self.work)
        self.open_conf, self.closed_conf = [], []
        self.suggestion = None
        self.threshold = None
        self.reset_targets()

    def reset_targets(self):
        """Repeat the point measurements while retaining this wearing's eye centre and threshold."""
        self.samples = [None] * len(TARGET_NAMES)
        self.calibration = None
        self.residuals = None
        self.fit = None
        self.validation = []

    # ---- steps 1-2: eye model and confidence ------------------------------
    def feed_look(self, pr):
        self.eye.update(pr.ellipse, pr.conf)
        if pr.found:
            self.open_conf.append(pr.conf)

    def feed_closed(self, pr):
        self.closed_conf.append(pr.conf if pr.found else 0.0)

    def finish_eye_steps(self):
        """Suggest the confidence threshold and lock the eye model. Returns (ok, message)."""
        self.suggestion = suggest_threshold(self.open_conf, self.closed_conf)
        if self.cfg_threshold is not None:
            self.threshold = float(self.cfg_threshold)
        elif self.suggestion is not None:
            self.threshold = self.suggestion["threshold"]
        if not self.eye.finalize():
            return False, "khong uoc luong duoc tam mat (khong thay dong tu): R de lam lai"
        if self.threshold is None:
            return False, "khong co mau dong tu nao khi mo mat: R de lam lai"
        return True, ""

    # ---- step 3: targets -------------------------------------------------------
    def direction(self, cx, cy) -> np.ndarray:
        return compute_gaze_vector(cx, cy, self.eye.center[0], self.eye.center[1], self.cfg["gaze_model"], *self.work)

    def measure(self, pupils):
        """Median pupil of a sampling window → (measurement dict, '') or (None, reason)."""
        valid = [p for p in pupils if p.found and p.conf >= self.threshold]
        need = int(self.gc["min_samples_per_point"])
        if len(valid) < need:
            return None, f"chi co {len(valid)} mau dong tu hop le (can {need}): lay lai diem nay"
        cx = float(np.median([p.cx for p in valid]))
        cy = float(np.median([p.cy for p in valid]))
        return {"pupil_median": [cx, cy], "direction": self.direction(cx, cy),
                "n_samples": len(valid), "n_total": len(pupils)}, ""

    def target_from_markers(self, centers):
        need = int(self.gc["min_marker_detections"])
        if len(centers) < need:
            return None, f"chi thay the {len(centers)} lan (can {need}): dua the vao khung hinh roi lay lai"
        return np.median(np.asarray(centers, float), axis=0), ""

    def target_screen(self, k: int) -> np.ndarray:
        px = screen_points(self.cam.image_size, [five_point_fractions(self.margin)[k]])
        return self.cam.undistort_points(px)[0]

    def set_sample(self, k: int, meas: dict, target_norm):
        self.samples[k] = dict(meas, target_norm=np.asarray(target_norm, float))

    def build(self):
        """Fit the calibration from the five samples. Returns (ok, message)."""
        dirs = np.array([s["direction"] for s in self.samples])
        targets = np.array([s["target_norm"] for s in self.samples])
        try:
            cal, res = build_calibration(dirs, targets, self.model, self.gc)
        except ValueError as exc:
            self.samples = [None] * len(TARGET_NAMES)
            return False, f"calibration loi: {exc} -> lay lai 5 diem"
        self.calibration, self.residuals = cal, res
        pred = targets + res
        deg = self.cam.angle_deg(pred, targets)
        px = np.hypot(res[:, 0] * self.cam.K[0, 0], res[:, 1] * self.cam.K[1, 1])
        self.fit = {"rms_deg": float(np.sqrt(np.mean(deg ** 2))), "rms_px": float(np.sqrt(np.mean(px ** 2))),
                    "max_deg": float(deg.max()), "per_point_deg": deg, "per_point_px": px}
        return True, ""

    def predict(self, pr):
        """Normalized scene point of one pupil result, or None."""
        if self.calibration is None or pr is None or not pr.found or pr.conf < self.threshold:
            return None
        return self.calibration.map(self.direction(pr.cx, pr.cy))

    # ---- step 4: validation ----------------------------------------------------
    def add_validation(self, meas: dict, target_norm):
        pred = self.calibration.map(meas["direction"])
        if pred is None:
            return None
        deg = float(self.cam.angle_deg(pred, target_norm)[0])
        self.validation.append({"target_norm": np.asarray(target_norm, float), "predicted_norm": pred,
                                "error_deg": deg, "n_samples": meas["n_samples"]})
        return deg

    # ---- output --------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "target_mode": self.mode,
            "model": self.model,
            "scene_image_size": list(self.cam.image_size),
            "intrinsics": {"created": self.cam.meta.get("created"), "K": self.cam.K, "dist": self.cam.dist},
            "pupil": {"flip": self.cfg["cameras"]["pupil"].get("flip", "none"), "work_size": list(self.work),
                      "valid_conf_threshold_used": self.threshold,
                      "valid_conf_threshold_in_config": self.cfg_threshold,
                      "suggested_conf_threshold": self.suggestion},
            "eye_model": {"center": list(self.eye.center), "source": self.eye.source, "n_rays": len(self.eye.rays),
                          "n_estimates": len(self.eye.centers)},
            "calibration": self.calibration.to_dict(),
            "targets": [{"name": n, "target_norm": s["target_norm"],
                         "target_undistorted_px": self.cam.to_undistorted_px(s["target_norm"])[0],
                         "pupil_median": s["pupil_median"], "direction": s["direction"],
                         "n_samples": s["n_samples"], "n_total": s["n_total"]}
                        for n, s in zip(TARGET_NAMES, self.samples)],
            "fit": self.fit,
        }
        if self.validation:
            d["validation"] = self.validation
            d["validation_mean_deg"] = float(np.mean([v["error_deg"] for v in self.validation]))
        return d

    def save(self, path=None):
        p = path or calib_path(self.cfg, "gaze_calibration")
        save_yaml(p, self.to_dict())
        return p


def print_fit(cal: GazeCalibrator, path):
    f = cal.fit
    print(f"\nCalibration điểm nhìn ({cal.model}, {cal.mode}): RMS {f['rms_deg']:.2f}° ({f['rms_px']:.1f} px ảnh đã khử méo), "
          f"lớn nhất {f['max_deg']:.2f}°")
    for n, d, p in zip(TARGET_NAMES, f["per_point_deg"], f["per_point_px"]):
        print(f"  {n:6s}: {d:5.2f}° ({p:5.1f} px)")
    if cal.model == "jeo":
        print("  (model jeo: điểm CENTER khớp tuyệt đối theo cách làm của JEO, sai số thật xem bằng phím V)")
    print(f"  tâm mắt: ({cal.eye.center[0]:.1f}, {cal.eye.center[1]:.1f}) px [{cal.eye.source}]")
    s = cal.suggestion
    if s:
        print(f"  đề xuất pupil_detector.valid_conf_threshold = {s['threshold']:.3f} "
              f"(mở mắt giữ {100 * s['open_kept']:.0f}%, nhắm mắt loại {100 * s['closed_rejected']:.0f}%; "
              f"conf trung vị mở {s['open_conf_median']:.2f} / nhắm {s['closed_conf_median']:.2f})")
        if cal.cfg_threshold is None:
            print("  → config.yaml đang để trống: các lệnh sau tự dùng giá trị này từ file calibration")
    if path is not None:
        print(f"→ {path}")


def beep() -> bool:
    """Play two short tones even in terminals that ignore the ASCII bell."""
    if sys.platform == "win32":
        try:
            import winsound
            winsound.Beep(880, 160)
            winsound.Beep(1175, 160)
            return True
        except (ImportError, OSError, RuntimeError):
            pass
    elif sys.platform.startswith("linux"):
        rate = 44100
        t = np.arange(int(0.16 * rate)) / rate
        envelope = 7000 * np.minimum(1, np.minimum(t, t[-1] - t) / 0.008)
        tones = [envelope * np.sin(2 * np.pi * f * t) for f in (880, 1175)]
        pcm = np.concatenate([tones[0], np.zeros(rate // 12), tones[1]]).astype("<i2").tobytes()
        for command in (["paplay", "--raw", "--format=s16le", "--channels=1", f"--rate={rate}"],
                        ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(rate)]):
            try:
                subprocess.run(command, input=pcm, check=True, timeout=3, stderr=subprocess.PIPE)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    print("\aKhông phát được âm báo. Kiểm tra loa hoặc đếm thời gian nhắm mắt.", file=sys.stderr, flush=True)
    return False


def finish_targets(cal):
    """Keep the previous file intact while the user reviews a poor fit."""
    ok, msg = cal.build()
    if not ok:
        return "targets", msg
    warning = fit_warning(cal.fit, cal.gc)
    if warning:
        print_fit(cal, None)
        print(f"CẢNH BÁO: {warning} Chưa lưu. Bấm T để đo lại 5 điểm, S nếu vẫn muốn lưu.")
        return "review", f"RMS {cal.fit['rms_deg']:.1f} do ({cal.fit['rms_px']:.0f} px). CHUA LUU."
    path = cal.save()
    print_fit(cal, path)
    return "done", f"DA LUU. RMS {cal.fit['rms_deg']:.2f} do"


def run(cfg: dict) -> int:
    cam = SceneCamera.load(cfg)
    cal = GazeCalibrator(cfg, cam)
    gc = cfg["gaze_calibration"]
    params = PupilParams.from_config(cfg["pupil_detector"])
    detector = make_detector(cfg) if cal.mode == "marker" else None
    marker_id = int(require(cfg["aruco"], "calib_marker_id", "aruco")) if cal.mode == "marker" else None
    delay, window = float(gc["sample_delay_s"]), float(gc["sample_window_s"])
    look_s, closed_s = float(gc["look_around_s"]), float(gc["eyes_closed_s"])
    five_px = screen_points(cam.image_size, five_point_fractions(cal.margin))
    val_px = screen_points(cam.image_size, grid_fractions(gc["validation_grid"], cal.margin))

    cams = start_cameras(cfg, ["pupil", "scene"], queue_len_override={"pupil": None, "scene": 0})
    win = "calib_gaze"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    pacer = ui.Pacer(cfg["display"]["fps"])
    state, t_state, k, val_k = "start", 0.0, 0, 0
    sampling, buf_p, buf_m = None, [], []
    last_pupil = (None, None)          # (Frame, PupilResult)
    last_pupil_t = -np.inf
    scene_img, scene_seq, checked = None, -1, False
    marker_px, marker_n = None, None
    msg = ""
    print(__doc__)
    try:
        while True:
            # ---- pupil frames: every one, in order
            while True:
                f = cams["pupil"].get(timeout=0.0)
                if f is None:
                    break
                pr = detect_pupil(f.image, params)
                last_pupil, last_pupil_t = (f, pr), f.t
                if state == "look":
                    cal.feed_look(pr)
                elif state == "closed":
                    cal.feed_closed(pr)
                elif sampling is not None and sampling + delay <= f.t <= sampling + delay + window:
                    buf_p.append(pr)
            for role, th in cams.items():
                if th.finished:
                    raise RuntimeError(f"camera {role} đã dừng: {th.error}")
            now = time.perf_counter()
            if state == "look" and now - t_state >= look_s:
                state, msg = "closed_ready", ""
            elif state == "closed" and now - t_state >= closed_s:
                threading.Thread(target=beep, daemon=True).start()
                ok, msg = cal.finish_eye_steps()
                if ok:
                    state, k = "targets", 0
                    msg = "MO MAT. Giu dau yen trong ca 5 diem."
                    s = cal.suggestion
                    print(f"Bước 2 xong. Tâm mắt ({cal.eye.center[0]:.1f}, {cal.eye.center[1]:.1f}) [{cal.eye.source}], "
                          f"ngưỡng conf dùng {cal.threshold:.3f}" +
                          (f" (đề xuất {s['threshold']:.3f})" if s else ""))
                    if cal.eye.source != "estimated":
                        print("  CẢNH BÁO: không ước lượng được tâm mắt từ ellipse, đang dùng vị trí đồng tử trung vị")
                else:
                    cal.reset()
                    state = "start"

            # ---- scene frame (latest only)
            fr = cams["scene"].latest()
            if fr is not None and fr.seq != scene_seq:
                scene_seq, scene_img = fr.seq, fr.image
                if not checked:
                    cam.check_frame(scene_img.shape)
                    checked = True
                if detector is not None and state in ("targets", "validate", "done"):
                    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(scene_img, cv2.COLOR_BGR2GRAY))
                    marker_px = marker_n = None
                    if ids is not None:
                        for i, c in zip(ids.ravel(), corners):
                            if int(i) == marker_id:
                                marker_px = c.reshape(4, 2)
                                marker_n = marker_center_normalized(marker_px, cam)
                    if sampling is not None and marker_n is not None and sampling + delay <= fr.t <= sampling + delay + window:
                        buf_m.append(marker_n)

            # ---- end of a sampling window
            if sampling is not None and (last_pupil_t >= sampling + delay + window or now >= sampling + delay + 2 * window):
                meas, msg = cal.measure(buf_p)
                target = None
                if meas is not None:
                    if cal.mode == "marker":
                        target, msg = cal.target_from_markers(buf_m)
                    elif state == "targets":
                        target = cal.target_screen(k)
                    else:
                        target = cam.undistort_points(val_px[val_k:val_k + 1])[0]
                if meas is not None and target is not None:
                    if state == "targets":
                        cal.set_sample(k, meas, target)
                        msg = f"{TARGET_NAMES[k]}: {meas['n_samples']} mau"
                        k += 1
                        if k == len(TARGET_NAMES):
                            state, msg = finish_targets(cal)
                            if state == "targets":
                                k = 0
                    else:
                        deg = cal.add_validation(meas, target)
                        msg = f"kiem tra diem {len(cal.validation)}: sai {deg:.2f} do" if deg is not None else "loi"
                        val_k += 1
                        if cal.mode == "screen" and val_k >= len(val_px):
                            state = "done"
                sampling, buf_p, buf_m = None, [], []
                if state == "done" and cal.validation and (cal.mode == "screen" and val_k >= len(val_px)):
                    path = cal.save()
                    mean = np.mean([v["error_deg"] for v in cal.validation])
                    print(f"Kiểm tra {len(cal.validation)} điểm: sai số trung bình {mean:.2f}° → {path}")
                    val_k = 0

            # ---- display
            if pacer.due():
                f, pr = last_pupil
                eye = (crop_to_aspect_ratio(f.image, *cal.work) if f is not None
                       else np.zeros((cal.work[1], cal.work[0], 3), np.uint8))
                eye = ui.to_bgr(eye).copy()
                if pr is not None and pr.found:
                    good = cal.threshold is None or pr.conf >= cal.threshold
                    cv2.ellipse(eye, pr.ellipse, ui.GREEN if good else ui.RED, 2)
                    ui.text(eye, f"conf {pr.conf:.2f}", (10, eye.shape[0] - 15), 0.7)
                if cal.eye.center is not None:
                    ui.draw_cross(eye, cal.eye.center, ui.CYAN, 12)
                sc = scene_img.copy() if scene_img is not None else np.zeros((cam.image_size[1], cam.image_size[0], 3), np.uint8)
                if state == "targets":
                    p = five_px[k]
                    if cal.mode == "screen":
                        cv2.circle(sc, tuple(map(int, p)), 10, ui.RED, -1, cv2.LINE_AA)
                    else:
                        cv2.circle(sc, tuple(map(int, p)), int(0.08 * sc.shape[0]), ui.YELLOW, 2, cv2.LINE_AA)
                    ui.text(sc, TARGET_NAMES[k], (p[0] + 14, p[1] - 14), 0.8, ui.YELLOW, 2)
                if state == "validate" and cal.mode == "screen" and val_k < len(val_px):
                    cv2.circle(sc, tuple(map(int, val_px[val_k])), 10, ui.RED, -1, cv2.LINE_AA)
                if marker_px is not None and state in ("targets", "validate", "done"):
                    cv2.polylines(sc, [np.round(marker_px).astype(np.int32)], True, ui.GREEN, 2, cv2.LINE_AA)
                    ui.draw_cross(sc, cam.project(marker_n)[0], ui.GREEN)
                if state in ("done", "validate"):
                    g = cal.predict(pr)
                    if g is not None:
                        q = cam.project(g)[0]
                        if np.isfinite(q).all():
                            cv2.circle(sc, tuple(int(v) for v in q), 14, ui.CYAN, 3, cv2.LINE_AA)
                prompt = {
                    "start": f"Buoc 1: SPACE de do tam mat ({look_s:g} s). Giu dau yen, nhin nhieu huong. B: thu am",
                    "look": f"Giu dau yen, dao mat len, xuong, trai, phai... con {max(0.0, look_s - (now - t_state)):.1f} s",
                    "closed_ready": f"Buoc 2: SPACE roi NHAM MAT {closed_s:g} s. Nghe 2 tieng bip thi mo mat. B: thu am",
                    "closed": f"NHAM MAT... con {max(0.0, closed_s - (now - t_state)):.1f} s",
                    "targets": (f"Buoc 3 ({k + 1}/5) {TARGET_NAMES[k]}: " +
                                ("the o mep khay phia vong vang (CENTER: giua khay), nhin cham do, SPACE"
                                 if cal.mode == "marker"
                                 else "dat ngon tay trung cham do, nhin ngon tay that, SPACE")) if k < len(TARGET_NAMES) else "",
                    "review": "Sai so lon! T: do lai 5 diem | R: tu dau | S: van luu | Q: thoat khong luu",
                    "done": "Xong. V: kiem tra | T: do lai 5 diem | R: tu dau | Q: thoat",
                    "validate": ("Kiem tra: " + ("dat the bat ky dau, nhin cham do, SPACE; ENTER khi xong"
                                                 if cal.mode == "marker" else f"nhin cham do ({val_k + 1}/{len(val_px)}), SPACE")),
                }[state]
                if sampling is not None:
                    prompt = "DANG LAY MAU: nhin yen vao diem..."
                vis = ui.hstack([eye, sc], height=sc.shape[0])
                ui.lines(vis, [prompt] + ([msg] if msg else []), (10, 30), 0.8,
                         ui.YELLOW if state == "review" else ui.WHITE)
                vis, _ = ui.fit_width(vis, cfg["display"]["max_width"])
                cv2.imshow(win, vis)
            key = ui.key(1)

            if key in (ord("q"), ui.KEY_ESC) or ui.window_closed(win):
                break
            if key == ord("r"):
                cal.reset()
                state, k, val_k, sampling, msg = "start", 0, 0, None, ""
            elif key == ord("b") and state in ("start", "closed_ready"):
                threading.Thread(target=beep, daemon=True).start()
            elif key == ord("t") and state in ("targets", "review", "done", "validate"):
                cal.reset_targets()
                state, k, val_k, sampling, msg = "targets", 0, 0, None, "Do lai 5 diem. Giu dau yen."
            elif key == ord("s") and state == "review":
                path = cal.save()
                print(f"Đã lưu theo yêu cầu → {path}")
                state, msg = "done", f"DA LUU. RMS {cal.fit['rms_deg']:.2f} do"
            elif key == ui.KEY_SPACE and sampling is None:
                if state == "start":
                    state, t_state = "look", time.perf_counter()
                elif state == "closed_ready":
                    state, t_state = "closed", time.perf_counter()
                elif state in ("targets", "validate"):
                    sampling, buf_p, buf_m = time.perf_counter(), [], []
            elif key == ord("v") and state == "done":
                cal.validation, val_k, state, msg = [], 0, "validate", ""
            elif key in ui.KEY_ENTER and state == "validate" and cal.mode == "marker":
                state = "done"
                if cal.validation:
                    path = cal.save()
                    mean = np.mean([v["error_deg"] for v in cal.validation])
                    print(f"Kiểm tra {len(cal.validation)} điểm: sai số trung bình {mean:.2f}° → {path}")
    except KeyboardInterrupt:
        pass
    finally:
        stop_cameras(cams)
        cv2.destroyAllWindows()
    if state == "review":
        print("Đã thoát mà không lưu bản hiệu chuẩn có sai số lớn.")
    elif cal.calibration is None:
        print("Chưa có calibration mới (chưa đủ 5 điểm).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pha 2b: calibration điểm nhìn 5 điểm (JEO)")
    ap.add_argument("--config")
    ap.add_argument("--test-beep", action="store_true", help="thử âm báo, không mở camera")
    args = ap.parse_args(argv)
    if args.test_beep:
        return 0 if beep() else 1
    cfg = load_config(args.config)
    apply_runtime(cfg)
    try:
        return run(cfg)
    except (ConfigError, RuntimeError, TimeoutError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
