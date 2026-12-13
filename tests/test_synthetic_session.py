"""End-to-end on a synthetic session with a MOVING head-mounted scene camera.

Built like a real one: synthetic eye frames (120 Hz) and distorted wide-angle scene frames
(~18.6 Hz, head swaying and turning all the time) are written as a session folder, then the
real pipeline runs on it: JEO pupil detector → locked eye model + 5-point calibration →
ArUco homography per scene frame → tray mm → aoi → events → report → renders.
The scenario (tests/synth.py) has fixations on A, B, C, a glance, a blink, a gaze shift via the
tray and a moment where a hand hides three of the four tags.

    python -m unittest tests.test_synthetic_session -v
"""
from __future__ import annotations

import re
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.calib_gaze import GazeCalibrator
from src.capture import Frame
from src.config import calib_path
from src.events import read_events, read_rows
from src.gaze_pipeline import num
from src.jeo_pupil import PupilParams, detect_pupil
from src.overlay import render_all
from src.process import process_session
from src.report import write_report
from src.run_live import LivePipeline
from src.config import save_yaml
from src.session import FrameWriter, copy_calibrations, session_meta

from tests import synth

TOL_S = 0.03          # event boundary tolerance (s): a few samples


def calibrate(cfg, cam, rng):
    """The calib_gaze procedure with synthetic eyes; targets held around the tray (marker mode)."""
    cal = GazeCalibrator(cfg, cam)
    p = PupilParams.from_config(cfg["pupil_detector"])
    R, tv = synth.head_pose(0.0, still=True)
    for n in rng.uniform([-0.5, -0.3], [0.5, 0.4], (300, 2)):                 # step 1: look around the tray
        cal.feed_look(detect_pupil(synth.eye_image(synth.gaze_dir_from_norm(n), rng), p))
    for _ in range(int(cfg["gaze_calibration"]["eyes_closed_s"] * 120)):     # step 2: eyes closed
        cal.feed_closed(detect_pupil(synth.eye_image([0, 0, 1], rng, closed=True), p))
    ok, msg = cal.finish_eye_steps()
    assert ok, msg
    for k, mm in enumerate(synth.CALIB_TARGETS_MM):                           # step 3: five targets
        target = synth.gaze_norm(R, tv, mm)
        prs = [detect_pupil(synth.eye_image(synth.gaze_dir_from_norm(target + rng.normal(0, 0.002, 2)), rng), p)
               for _ in range(int(cfg["gaze_calibration"]["sample_window_s"] * 120))]
        meas, msg = cal.measure(prs)
        assert meas is not None, msg
        centers = [target + rng.normal(0, 0.001, 2) for _ in range(10)]       # marker detections
        tn, msg = cal.target_from_markers(centers)
        cal.set_sample(k, meas, tn)
    ok, msg = cal.build()
    assert ok, msg
    cal.save()
    return cal


def record_session(cfg, cam, folder: Path, rng):
    """Write a session folder like SessionRecorder does; returns the per-sample truth."""
    folder.mkdir(parents=True, exist_ok=True)
    renderer = synth.tray_renderer(cam)
    occluded = synth.tray_texture(hide_tags=(1, 2, 3))
    pw = FrameWriter(folder, "pupil", cfg["record"]["pupil_codec"], cfg["cameras"]["pupil"]["fps"], 0.0)
    sw = FrameWriter(folder, "scene", cfg["record"]["scene_codec"], cfg["cameras"]["scene"]["fps"], 0.0,
                     quality=cfg["record"]["scene_quality"])
    truth = []
    for i, t in enumerate(synth.timestamps(120.0, synth.DURATION, 0.0005, rng)):
        target = synth.gaze_target(t, rng)
        blink = synth.BLINK[0] <= t < synth.BLINK[1]
        R, tv = synth.head_pose(t)
        g = synth.gaze_dir_from_norm(synth.gaze_norm(R, tv, target))
        pw.write(synth.eye_image(g, rng, closed=blink), t, i)
        truth.append((t, target, blink))
    pw.close()
    for j, t in enumerate(synth.timestamps(18.6, synth.DURATION, 0.003, rng)):
        R, tv = synth.head_pose(t)
        occ = synth.OCCLUSION[0] <= t < synth.OCCLUSION[1]
        sw.write(renderer.render(synth.plane_to_norm(R, tv), texture=occluded if occ else None), t, j)
    sw.close()
    save_yaml(folder / "session.yaml", session_meta(cfg, synth.DURATION, {"pupil": pw.written, "scene": sw.written},
                                                    {}))
    copy_calibrations(cfg, folder)
    return truth


class SyntheticMovingHeadSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="gaze_synth_"))
        rng = np.random.default_rng(7)
        cfg = synth.make_config(cls.tmp)
        cam = synth.scene_camera(cfg)
        synth.save_intrinsics(cfg, calib_path(cfg, "intrinsics"))
        cls.cal = calibrate(cfg, cam, rng)
        cfg["pupil_detector"]["valid_conf_threshold"] = cls.cal.suggestion["threshold"]   # the user copies it
        cls.cfg, cls.cam = cfg, cam
        cls.folder = cls.tmp / "session"
        cls.truth = record_session(cfg, cam, cls.folder, rng)
        cls.summary = process_session(cls.folder, cfg, log=lambda *_: None)
        cls.report = write_report(cls.folder, cfg)
        cls.renders = render_all(cls.folder, cfg)
        cls.rows = read_rows(cls.folder / "raw.csv")
        cls.events = read_events(cls.folder / "events.csv")
        cls.dishes = ["A", "B", "C"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def dish_dwells(self, events=None):
        return [e for e in (events or self.events) if e.is_dwell and e.aoi_or_from in self.dishes]

    def test_calibration_is_accurate(self):
        self.assertEqual(self.cal.eye.source, "estimated")
        self.assertLess(self.cal.fit["rms_deg"], 1.0)

    def test_tray_point_is_fixed_while_the_head_moves(self):
        t = np.array([float(r["t"]) for r in self.rows])
        mm = np.array([[num(r["tray_X_mm"]), num(r["tray_Y_mm"])] for r in self.rows])
        img = np.array([[num(r["gaze_img_x"]), num(r["gaze_img_y"])] for r in self.rows])
        true = np.array([tr[1] for tr in self.truth])
        ok = np.isfinite(mm[:, 0])
        err = np.linalg.norm(mm[ok] - true[ok], axis=1)
        self.assertLess(np.median(err), 6.0, "tray point error (mm)")
        self.assertLess(np.percentile(err, 95), 15.0)
        # during the long fixation on A the image point moves a lot (head), the tray point does not
        m = (t > 3.4) & (t < 4.5) & ok
        self.assertGreater(np.ptp(img[m, 0]), 60.0, "the head did not move enough for this test to mean anything")
        self.assertLess(np.std(mm[m, 0]), 3.0)
        self.assertLess(np.std(mm[m, 1]), 3.0)

    def test_blink_is_invalid_and_occlusion_is_unknown(self):
        t = np.array([float(r["t"]) for r in self.rows])
        aoi = np.array([r["aoi"] for r in self.rows])
        b = (t > synth.BLINK[0] + 0.01) & (t < synth.BLINK[1] - 0.01)
        self.assertTrue(np.all(aoi[b] == "invalid"))
        o = (t > synth.OCCLUSION[0] + 0.06) & (t < synth.OCCLUSION[1] - 0.06)
        self.assertTrue(np.all(aoi[o] == "unknown"), set(aoi[o]))

    def test_dwells_match_the_scenario(self):
        got = self.dish_dwells()
        self.assertEqual([(e.aoi_or_from, e.type) for e in got],
                         [(d, typ) for d, _, _, typ in synth.EXPECTED_DWELLS], self.report)
        for e, (d, s, en, _) in zip(got, synth.EXPECTED_DWELLS):
            self.assertAlmostEqual(e.start, s, delta=TOL_S, msg=f"start of {d}")
            self.assertAlmostEqual(e.end, en, delta=TOL_S, msg=f"end of {d}")
        # the blink in B and the hidden tags in C did not split those fixations
        b, c2 = got[1], got[4]
        self.assertLess(b.start, synth.BLINK[0])
        self.assertGreater(b.end, synth.BLINK[1])
        self.assertLess(c2.start, synth.OCCLUSION[0])
        self.assertGreater(c2.end, synth.OCCLUSION[1])
        self.assertGreater(b.n_samples, b.n_on_aoi)               # blink samples counted in, not on the dish

    def test_transitions(self):
        tr = [e for e in self.events if not e.is_dwell]
        self.assertEqual([(e.aoi_or_from, e.to, e.type) for e in tr], synth.EXPECTED_TRANSITIONS, self.report)
        self.assertIn("tray", tr[2].via)
        self.assertIn("B", tr[3].via.split(">"))                  # A → C crosses B too fast for a dwell
        dw = self.dish_dwells()
        for e, (a, b) in zip(tr, zip(dw, dw[1:])):
            self.assertAlmostEqual(e.duration, b.start - a.end, places=3)

    def test_report_format(self):
        self.assertRegex(self.report, r"fixation 1: đĩa A: giây thứ 0\.\d\d: \d+ frame pupil")
        self.assertRegex(self.report, r"glance 1: đĩa C: giây thứ 2\.\d\d")
        self.assertRegex(self.report, r"gaze shift 1: đĩa C → đĩa A: 0\.\d\d s")
        self.assertIn("saccade 1: đĩa A → đĩa B", self.report)
        m = re.search(r"fixation 1: đĩa A: giây thứ [\d.]+: (\d+) frame pupil", self.report)
        self.assertGreater(int(m.group(1)), 120)                 # ~1.2 s at 120 Hz

    def test_renders(self):
        png = self.folder / "gaze_path_tray.png"
        mp4 = self.folder / "gaze_render.mp4"
        self.assertTrue(png.exists() and png.stat().st_size > 0)
        cap = cv2.VideoCapture(str(mp4))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        self.assertAlmostEqual(n, synth.DURATION * self.cfg["render"]["fps"], delta=self.cfg["render"]["fps"])

    def test_live_pipeline_gives_the_same_events(self):
        """Pha 7 logic on the same frames, fed in arrival order: same dwells and transitions as offline."""
        out = self.tmp / "live"
        out.mkdir()
        from src.session import SessionReader
        reader = SessionReader(self.folder)
        frames = [(r["t"], "scene", r, img) for r, img in reader.frames("scene")]
        frames += [(r["t"], "pupil", r, img) for r, img in reader.frames("pupil")]
        frames.sort(key=lambda x: x[0])
        pipe = LivePipeline(self.cfg, out, 0.0)
        for t, kind, r, img in frames:
            if kind == "scene":
                pipe.add_scene(img, t, r["index"])
            else:
                pipe.add_pupil(Frame(img, t, 0.0, r["seq"], False))
            pipe.drain(t)
        pipe.drain(frames[-1][0], force=True)
        pipe.close()
        live = read_events(out / "events.csv")
        self.assertEqual([(e.type, e.aoi_or_from, e.to) for e in live],
                         [(e.type, e.aoi_or_from, e.to) for e in self.events])
        for a, b in zip(live, self.events):
            self.assertAlmostEqual(a.start, b.start, places=3)
            self.assertAlmostEqual(a.end, b.end, places=3)


if __name__ == "__main__":
    unittest.main()
