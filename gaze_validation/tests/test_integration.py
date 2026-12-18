"""Headless verification with replay, ground truth and an optional upstream example."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from glassesTools.validation import Plane
from src import config
from src.jeo_pupil import PupilResult

from ..acquisition.gaze_adapter import JEO, synchronize
from ..acquisition.recorder import acquire, video_writer
from ..cli import analyze
from ..common import OUTPUT, hashes, read_config, write_json
from .example import prepare


def synthetic(session):
    raw, meta = session / "raw", session / "metadata"
    raw.mkdir()
    meta.mkdir()
    # 2 pixels/mm, head-on, fx=fy=1000 px, camera 500 mm from flat poster.
    plane = Plane(None)
    image = np.full((720, 960, 3), 255, np.uint8)
    image[56:664, 124:836] = cv2.resize(plane.get_ref_image(), (712, 608), interpolation=cv2.INTER_AREA)
    camera = {
        "K": [[1000, 0, 480], [0, 1000, 360], [0, 0, 1]],
        "image_size": [960, 720],
        "dist": [0.0] * 5,
        "model": "pinhole",
    }
    write_json(meta / "intrinsics.yaml", camera)
    cfg = read_config()
    cfg["poster"]["grid_width_mm"] = 356.102
    cfg["rounds"] = 2
    cfg["analysis"]["train_rounds"] = 1
    write_json(meta / "config.yaml", cfg)
    write_json(
        meta / "acquisition.json",
        {
            "source": "SYNTHETIC TEST",
            "nominal": False,
            "scene_latency_offset_s": 0,
            "max_scene_dt_s": 0.1,
        },
    )
    s = np.arange(200) / 10
    p = np.arange(1200) / 60
    rng = np.random.default_rng(4)
    with video_writer(raw / "scene.mp4", 10) as write:
        for t in s:
            write(image if t != 3 else image * 0, t)
    pp = np.stack([plane.targets[1 + min(int(t % 10), 8)].center for t in p])
    xy = (pp + [6, -4] + rng.normal(0, 0.55, pp.shape)) * 2 + [480, 360]
    idx, dt = synchronize(p, s, 0)
    pd.DataFrame({"t_s": s, "scene_index": range(len(s))}).to_csv(
        raw / "frame_timestamps.csv", index=False
    )
    pd.DataFrame(
        {
            "t_s": p,
            "seq": range(len(p)),
            "scene_index": idx,
            "scene_dt_s": dt,
            "x_px": xy[:, 0],
            "y_px": xy[:, 1],
            "valid": (p != 2.5),
        }
    ).to_csv(raw / "gaze.csv", index=False)
    pd.DataFrame({"round_id": [1, 2], "start_s": [0, 10], "end_s": [9, 19]}).to_csv(
        raw / "intervals.csv", index=False
    )
    write_json(session / "manifest.json", hashes(session))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        OUTPUT.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=OUTPUT)
        self.addCleanup(temp.cleanup)
        self.session = Path(temp.name)

    @unittest.skipUnless(
        os.environ.get("GV_EXAMPLE"), "set GV_EXAMPLE to official Pupil Invisible folder"
    )
    def test_official(self):
        prepare(Path(os.environ["GV_EXAMPLE"]), self.session)
        initial = hashes(self.session)
        run = analyze(self.session)
        total = json.loads((run / "analysis/summary.json").read_text())
        self.assertEqual((total["assigned"], total["n_deg"]), (9, 9))
        self.assertEqual(hashes(self.session), initial)
        self.assertEqual(len(list((run / "figures").glob("*.pdf"))), 8)
        self.assertFalse({"torch", "ultralytics", "segment_anything", "sam2"} & sys.modules.keys())

    def test_two_rounds(self):
        synthetic(self.session)
        run = analyze(self.session)
        q = json.loads((run / "analysis/summary.json").read_text())
        self.assertGreater(q["mapping_loss"], q["data_loss"])
        self.assertEqual(q["valid_samples"], 1079)
        self.assertEqual(q["assigned"], 18)
        result = json.loads((run / "analysis/bias_correction_results.json").read_text())
        np.testing.assert_allclose(result["bias_mm"], [6, -4], atol=0.6)
        self.assertLess(result["overall"]["after_mm"]["mean"], 0.6)
        self.assertEqual(result["overall"]["n"], 9)
        (self.session / "raw/intervals.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "manifest"):
            analyze(self.session)

    @unittest.skipUnless(os.environ.get("GV_REPLAY"), "requires local JEO calibration")
    def test_jeo_adapter_preserves_mapper_and_confidence(self):
        jeo = JEO(config.load_config())
        pupil = PupilResult(True, 320.0, 240.0, conf=1.0)
        ok, ray = jeo.mapper.map(pupil)
        self.assertTrue(ok)
        with patch("gaze_validation.acquisition.gaze_adapter.detect_pupil", return_value=pupil):
            confidence, valid, x, y = jeo.sample(None)
            self.assertTrue(valid)
            self.assertEqual(confidence, 1.0)
            np.testing.assert_allclose([x, y], jeo.camera.project(ray)[0])
            pupil.conf = jeo.mapper.threshold - 0.01
            _, valid, x, y = jeo.sample(None)
            self.assertFalse(valid)
            self.assertTrue(np.isnan([x, y]).all())

    @unittest.skipUnless(os.environ.get("GV_REPLAY"), "requires local JEO calibration")
    def test_camera_replay_no_valid_gaze(self):
        pipeline = config.load_config()
        cfg = read_config()
        cfg["rounds"] = 1
        cfg["poster"].update(grid_width_mm=356.102, check_frames=3)
        image = np.full((720, 1280, 3), 255, np.uint8)
        image[56:664, 284:996] = cv2.resize(Plane(None).get_ref_image(), (712, 608))
        for role, img in [("scene", image), ("pupil", np.zeros((240, 320, 3), np.uint8))]:
            path = self.session / f"{role}.mp4"
            with video_writer(path, 30) as write:
                for i in range(120):
                    write(img, i / 30)
            pipeline["cameras"][role]["index"] = str(path)
        cfg["pipeline"] = str(self.session / "pipeline.yaml")
        config.save_yaml(cfg["pipeline"], pipeline)

        def press(prompt):
            if "kết thúc" in prompt:
                time.sleep(0.65)
            return ""

        with (
            patch("builtins.input", press),
            patch("gaze_validation.acquisition.recorder.OUTPUT", self.session),
        ):
            session = acquire(cfg, False)
        run = analyze(session)
        q = json.loads((run / "analysis/summary.json").read_text())
        self.assertEqual((q["assigned"], q["missing"], q["data_loss"]), (0, 9, 1.0))
        self.assertTrue((session / "metadata/calibration.yaml").is_file())
