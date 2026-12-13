"""Scene camera model, intrinsics calibration, tray homography, aoi, gaze calibration math, config writing,
threshold suggestion, evaluation and marker files."""
from __future__ import annotations

import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.aoi import AoiClassifier, TrayLocator
from src.annotate import marks_to_segments
from src.calib_gaze import suggest_threshold
from src.calib_tray import Collector, make_solver
from src.calib_intrinsics import calibrate, find_corners, board_object_points, field_of_view
from src.config import DEFAULT_CONFIG, replace_config_block
from src.evaluate import cohen_kappa, match_dwells
from src.events import Event
from src.jeo_gaze import build_calibration
from src.make_markers import write_png_dpi
from src.scene_camera import SceneCamera
from src.setup_dishes import DishSetup

from tests import synth


class SceneCameraModel(unittest.TestCase):
    def test_undistort_project_round_trip(self):
        cam = synth.scene_camera(synth.make_config(tempfile.gettempdir()))
        ys, xs = np.mgrid[0:synth.H:40, 0:synth.W:40]
        px = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
        back = cam.project(cam.undistort_points(px))
        self.assertLess(np.abs(back - px).max(), 1e-3)

    def test_field_of_view_is_wide(self):
        fov = field_of_view(synth.scene_camera(synth.make_config(tempfile.gettempdir())))
        self.assertGreater(fov["horizontal"], 100)


class IntrinsicsFromCheckerboard(unittest.TestCase):
    """Checkerboard views rendered through the distorted synthetic lens → calibrate → compare with the truth."""

    def test_recovers_the_lens(self):
        cfg = synth.make_config(tempfile.gettempdir())
        true = synth.scene_camera(cfg)
        inner, sq = (9, 6), 25.0
        views = []
        for img in synth.checkerboard_views(true, inner=inner, square=sq):
            c = find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), inner, accurate=True)
            if c is not None:
                views.append(c)
        self.assertGreaterEqual(len(views), 12)
        obj = board_object_points(inner, sq)
        res = calibrate([obj] * len(views), views, (synth.W, synth.H), "rational")
        self.assertLess(res["rms_px"], 0.5)
        self.assertAlmostEqual(res["K"][0, 0] / synth.K[0, 0], 1.0, delta=0.02)
        est = SceneCamera(res["K"], res["dist"], (synth.W, synth.H), "rational", 50, 1e-9)
        # compare the two lens models over the area the views covered
        pts = np.vstack([v.reshape(-1, 2) for v in views])
        err_px = np.linalg.norm(est.undistort_points(pts) - true.undistort_points(pts), axis=1) * synth.K[0, 0]
        self.assertLess(np.median(err_px), 1.0)


class TrayHomographyAndAoi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = synth.make_config(tempfile.gettempdir())
        cls.cam = synth.scene_camera(cls.cfg)
        cls.renderer = synth.tray_renderer(cls.cam)

    def test_moving_head_maps_to_the_same_tray_point(self):
        loc = TrayLocator(self.cfg, self.cam)
        for t in (0.0, 0.9, 2.3, 3.7):
            R, tv = synth.head_pose(t)
            pose = loc.locate(self.renderer.render(synth.plane_to_norm(R, tv)))
            self.assertTrue(pose.ok)
            for mm in ([90, 150], [310, 150], [200, 280]):
                got = pose.to_mm(synth.gaze_norm(R, tv, mm))[0]
                self.assertLess(np.linalg.norm(got - mm), 1.5)

    def test_too_few_tags_gives_no_pose(self):
        loc = TrayLocator(self.cfg, self.cam)
        R, tv = synth.head_pose(0.0)
        tex = synth.tray_texture(hide_tags=(1, 2, 3))
        pose = loc.locate(self.renderer.render(synth.plane_to_norm(R, tv), texture=tex))
        self.assertEqual(pose.n_tags, 1)
        self.assertFalse(pose.ok)

    def test_same_tag_id_at_two_corners(self):
        """Tag 1 glued twice on the main diagonal, 0 top-right, 2 bottom-left: each copy is placed right,
        whichever tags are in view."""
        cfg = dict(self.cfg, aruco=dict(self.cfg["aruco"], tray_tags=synth.DIAGONAL_TRAY_TAGS))
        placements = synth.DIAGONAL_PLACEMENTS
        loc = TrayLocator(cfg, self.cam)
        for hide in ((), (0, 2), (0, ("#", 0)), (2, ("#", 3))):
            tex = synth.tray_texture(hide_tags=hide, placements=placements)
            for t in (0.0, 2.3):
                R, tv = synth.head_pose(t)
                pose = loc.locate(self.renderer.render(synth.plane_to_norm(R, tv), texture=tex))
                self.assertTrue(pose.ok, hide)
                for mm in ([90, 150], [310, 150]):
                    got = pose.to_mm(synth.gaze_norm(R, tv, mm))[0]
                    self.assertLess(np.linalg.norm(got - mm), 5.0, hide)

    def test_calib_tray_measures_the_tag_layout(self):
        """Tags measured from moving-head frames match where they were glued, up to the scale error that
        comes from the tag size (the rendered tags look 0.6 % small to the detector)."""
        cfg = dict(self.cfg, aruco=dict(self.cfg["aruco"], tray_tags={0: None, 1: [None, None], 2: None}))
        col = Collector(cfg, self.cam)
        for img in synth.diagonal_tray_frames(self.cam):
            col.add(img)
        res = make_solver(cfg).solve(col.frames)
        b = sorted([res["poses"][(1, 0)], res["poses"][(1, 1)]])
        got = np.array([res["poses"][(0, 0)][:2], res["poses"][(2, 0)][:2], b[0][:2], b[1][:2]])
        T = synth.TAGS
        true = np.array([T[1], T[2], T[0], T[3]]) - (min(min(v) for v in T.values()) - synth.TAG_MM / 2)
        self.assertLess(np.abs(got - true).max(), 3.0)
        scale = (np.linalg.norm(got - got.mean(0), axis=1).sum() / np.linalg.norm(true - true.mean(0), axis=1).sum())
        self.assertLess(np.abs((got - got.mean(0)) / scale - (true - true.mean(0))).max(), 0.5)
        for p in res["poses"].values():
            self.assertLess(abs(p[2]), 0.5)
        self.assertLess(max(res["rms_mm"].values()), 1.0)

    def test_classifier(self):
        c = AoiClassifier(self.cfg)
        self.assertEqual(c.classify(90, 150), "A")
        self.assertEqual(c.classify(139, 150), "A")
        self.assertEqual(c.classify(145, 150), "tray")
        self.assertEqual(c.classify(200, 199), "B")
        self.assertEqual(c.classify(200, 320), "none")
        cfg = dict(self.cfg, aoi=dict(self.cfg["aoi"], dish_margin_mm=10.0))
        self.assertEqual(AoiClassifier(cfg).classify(145, 150), "A")      # nearest by d/r among the enlarged dishes


class GazeCalibrationMath(unittest.TestCase):
    GC = {"min_up_norm": 0.001, "min_singular_value": 0.001, "max_singular_ratio": 100,
          "max_matrix_condition": 100, "min_depth": 0.0001}

    def dirs(self, tangent):
        return np.array([synth.unit([u, v, 1.0]) for u, v in tangent])

    def test_affine_recovers_a_linear_map(self):
        tangent = np.array([[0, 0], [0, 0.3], [0, -0.3], [-0.4, 0], [0.4, 0]], float)
        A = np.array([[1.3, 0.1], [-0.05, 0.9]])
        b = np.array([0.02, -0.03])
        # the tangent basis of build_calibration: forward = CENTER ray, up from TOP; check through map()
        d = self.dirs(tangent)
        cal0, _ = build_calibration(d, tangent, "affine", self.GC)
        measured = np.array([cal0.map(x) for x in d])           # identity-like reference frame
        targets = measured @ A.T + b
        cal, res = build_calibration(d, targets, "affine", self.GC)
        self.assertLess(np.abs(res).max(), 1e-9)
        probe = synth.unit([0.2, -0.1, 1.0])
        self.assertTrue(np.allclose(cal.map(probe), A @ cal0.map(probe) + b, atol=1e-9))

    def test_jeo_model_center_is_exact(self):
        tangent = np.array([[0, 0], [0, 0.3], [0, -0.3], [-0.4, 0], [0.4, 0]], float)
        targets = tangent * 1.1 + np.array([0.05, 0.0]) + np.random.default_rng(1).normal(0, 0.01, (5, 2))
        cal, res = build_calibration(self.dirs(tangent), targets, "jeo", self.GC)
        self.assertTrue(np.allclose(res[0], 0))

    def test_degenerate_samples_raise(self):
        tangent = np.array([[0, 0], [0, 0.3], [0, 0.6], [0, -0.3], [0, 0.9]], float)   # all on one line
        with self.assertRaises(ValueError):
            build_calibration(self.dirs(tangent), tangent, "jeo", self.GC)

    def test_threshold_suggestion_separates(self):
        rng = np.random.default_rng(0)
        s = suggest_threshold(rng.uniform(0.8, 1.0, 300), np.r_[np.zeros(80), rng.uniform(0.2, 0.5, 20)])
        self.assertTrue(0.5 <= s["threshold"] <= 0.8)
        self.assertEqual(s["balanced_accuracy"], 1.0)
        self.assertIsNone(suggest_threshold([], [0.0]))


class ConfigWriting(unittest.TestCase):
    def test_setup_dishes_block_keeps_the_rest_of_the_file(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            p = tmp / "config.yaml"
            shutil.copy(DEFAULT_CONFIG, p)
            before = p.read_text(encoding="utf-8")
            st = DishSetup(["A", "B", "C"])
            for mm in ([0, 0], [400, 0], [400, 300], [0, 300]):
                st.click(mm)
            self.assertTrue(st.finish_polygon())
            for c in ([90, 150], [200, 150], [310, 150]):
                st.click(c)
                st.click([c[0] + 50, c[1]])
            st.undo()
            self.assertFalse(st.done)
            st.click([360, 150])
            self.assertTrue(st.done)
            replace_config_block("setup_dishes", st.block_text(), p)
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertEqual(cfg["dishes"][2]["center_mm"], [310.0, 150.0])
            self.assertEqual(cfg["dishes"][2]["radius_mm"], 50.0)
            self.assertEqual(len(cfg["tray"]["polygon_mm"]), 4)
            AoiClassifier(cfg)
            after = p.read_text(encoding="utf-8")
            head = before.split("# >>> setup_dishes")[0]
            tail = before.split("# <<< setup_dishes")[1]
            self.assertTrue(after.startswith(head) and after.endswith(tail))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Evaluation(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(cohen_kappa(list("AABB"), list("AABB"), ["A", "B"]), 1.0)
        # po = 0.5, pe = 0.5 → 0
        self.assertAlmostEqual(cohen_kappa(list("AABB"), list("ABAB"), ["A", "B"]), 0.0)

    def test_dwell_matching(self):
        gt = [(0.0, 1.0, "A"), (1.2, 2.0, "B"), (3.0, 3.5, "C")]
        prog = [Event(0.1, 1.0, "fixation", "A"), Event(1.25, 2.1, "fixation", "B"), Event(2.5, 2.6, "glance", "A")]
        pairs, missing, extra = match_dwells(gt, prog, 0.5)
        self.assertEqual(len(pairs), 2)
        self.assertEqual([m[2] for m in missing], ["C"])
        self.assertEqual([e.aoi_or_from for e in extra], ["A"])

    def test_marks_to_segments(self):
        segs = marks_to_segments([(1.0, "B"), (0.0, "A"), (2.0, "B"), (3.0, "N")], 4.0)
        self.assertEqual(segs, [(0.0, 1.0, "A"), (1.0, 3.0, "B"), (3.0, 4.0, "N")])


class Markers(unittest.TestCase):
    def test_png_carries_its_dpi(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            p = tmp / "x.png"
            write_png_dpi(p, np.full((10, 10), 255, np.uint8), 300)
            data = p.read_bytes()
            i = data.index(b"pHYs")
            ppm_x, ppm_y, unit = struct.unpack(">IIB", data[i + 4:i + 13])
            self.assertEqual(unit, 1)
            self.assertAlmostEqual(ppm_x * 0.0254, 300, delta=0.1)
            self.assertIsNotNone(cv2.imread(str(p)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
