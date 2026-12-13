"""The command-line tools end to end, with recorded synthetic videos standing in for the cameras
(cameras.<role>.index = a video path). Covers capture threads, SessionRecorder, run_test and run_live,
calib_intrinsics on a folder of checkerboard images and calib_tray on a folder of scene images. Runs in real time (a few seconds per tool)."""
from __future__ import annotations

import copy
import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

from src import calib_intrinsics, calib_tray, run_live, run_test
from src.aoi import TrayLocator
from src.config import calib_path, load_config
from src.events import read_events
from src.scene_camera import SceneCamera

from tests import synth
from tests.test_synthetic_session import calibrate, record_session


class ToolsWithVideoSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="gaze_tools_"))
        rng = np.random.default_rng(11)
        cfg = synth.make_config(cls.tmp)
        cam = synth.scene_camera(cfg)
        synth.save_intrinsics(cfg, calib_path(cfg, "intrinsics"))
        cal = calibrate(cfg, cam, rng)
        cfg["pupil_detector"]["valid_conf_threshold"] = cal.suggestion["threshold"]
        src = cls.tmp / "source_session"
        record_session(cfg, cam, src, rng)
        cfg["cameras"]["pupil"]["index"] = str(src / "pupil.avi")
        cfg["cameras"]["scene"]["index"] = str(src / "scene.avi")
        cfg["test"].update({"duration_s": 4.0, "countdown_s": 0.5})
        cfg["record"]["preview"] = False
        cfg["live"].update({"display": False, "print_interval_s": 1.0})
        cls.cfg = cfg
        cls.config_path = synth.write_config(cfg, cls.tmp / "config.yaml")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_run_test(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = run_test.main(["--config", str(self.config_path), "--no-preview"])
        self.assertEqual(code, 0, out.getvalue())
        (folder,) = list((self.tmp / "test_results").iterdir())
        for name in ("report.txt", "events.csv", "raw.csv", "gaze_path_tray.png", "gaze_render.mp4",
                     "pupil.avi", "scene.avi", "pupil_frames.csv", "scene_frames.csv", "session.yaml"):
            self.assertTrue((folder / name).exists(), name)
        report = (folder / "report.txt").read_text(encoding="utf-8")
        self.assertRegex(report, r"fixation 1: đĩa A: giây thứ \d\.\d\d")
        self.assertIn("đĩa A → đĩa B", report)

    def test_run_live(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = run_live.main(["--config", str(self.config_path), "--no-display"])
        self.assertEqual(code, 0, out.getvalue())
        (folder,) = list((self.tmp / "outputs" / "sessions").iterdir())
        events = read_events(folder / "events.csv")
        dishes = [(e.aoi_or_from, e.type) for e in events if e.is_dwell and e.aoi_or_from in "ABC"]
        self.assertEqual(dishes, [(d, t) for d, _, _, t in synth.EXPECTED_DWELLS], out.getvalue())
        self.assertIn("fixation: A", out.getvalue())

    def test_calib_intrinsics_from_images(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["paths"]["calib_dir"] = str(self.tmp / "calib_from_images")      # keep the shared intrinsics untouched
        true = synth.scene_camera(cfg)
        folder = self.tmp / "checkerboard_images"
        folder.mkdir()
        views = synth.checkerboard_views(true, inner=tuple(cfg["checkerboard"]["inner_corners"]),
                                         square=cfg["checkerboard"]["square_mm"])
        for k, img in enumerate(views):
            cv2.imwrite(str(folder / f"view_{k:02d}.png"), img)
        cfg["intrinsics"]["min_views"] = len(views) - 3      # the steepest corner views may be missed
        path = synth.write_config(cfg, self.tmp / "config_intrinsics.yaml")
        out = io.StringIO()
        with redirect_stdout(out):
            code = calib_intrinsics.main(["--config", str(path), "--images", str(folder)])
        self.assertEqual(code, 0, out.getvalue())
        est = SceneCamera.load(cfg)
        self.assertEqual(tuple(est.image_size), (synth.W, synth.H))
        self.assertAlmostEqual(est.K[0, 0] / synth.K[0, 0], 1.0, delta=0.02)
        self.assertLess(est.meta["rms_px"], 0.5)
        self.assertGreater(est.meta["fov_deg"]["horizontal"], 100)

    def test_calib_tray_from_images(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["aruco"]["tray_tags"] = {0: None, 1: [None, None], 2: None}
        path = synth.write_config(cfg, self.tmp / "config_tray.yaml")
        # put the tray_tags lines between the block markers calib_tray writes into
        lines = path.read_text(encoding="utf-8").splitlines()
        a = lines.index("  tray_tags:")
        b = a + 1
        while lines[b].startswith("    "):
            b += 1
        lines = lines[:a] + ["# >>> calib_tray"] + lines[a:b] + ["# <<< calib_tray"] + lines[b:]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        folder = self.tmp / "tray_images"
        folder.mkdir()
        cam = synth.scene_camera(cfg)
        frames = synth.diagonal_tray_frames(cam)
        for k, img in enumerate(frames):
            cv2.imwrite(str(folder / f"scene_{k:02d}.png"), img)
        out = io.StringIO()
        with redirect_stdout(out):
            code = calib_tray.main(["--config", str(path), "--images", str(folder)])
        self.assertEqual(code, 0, out.getvalue())
        new = load_config(path)
        tags = new["aruco"]["tray_tags"]
        self.assertEqual(sorted(tags), [0, 1, 2])
        self.assertEqual(len(tags[1]), 2)
        self.assertTrue((Path(new["paths"]["calib_dir"]) / "calib_tray.png").exists())
        # the measured layout gives a tray pose on every frame, also those with a hand over some tags
        loc = TrayLocator(new, cam)
        self.assertTrue(all(loc.locate(img).ok for img in frames))


if __name__ == "__main__":
    unittest.main()
