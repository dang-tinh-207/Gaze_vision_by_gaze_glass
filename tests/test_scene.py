"""Check frame pairing and camera release without access to the glasses."""
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src import capture, run_live, scene_metrics, test_scene
from src.config import ConfigError, load_config
from src.hybrid_aoi import make_dish
from tests.synth import ColorSegmenter


class SceneTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cam = mock.Mock(error=None, finished=False)
        patch = mock.patch.object(test_scene, "start_cameras", return_value={"scene": self.cam})
        self.start = patch.start()
        self.addCleanup(patch.stop)

    def test_three_originals_match_overlays_and_skip_duplicates(self):
        t = time.perf_counter()
        frames = []
        for i in range(8):
            image = np.full((120, 200, 3), 10 + i, np.uint8)
            cv2.circle(image, (35 + 15*i, 60), 25, (250, 250, 250), -1)
            frames.append(capture.Frame(image, t + i/2, 0, i, i == 4))
        self.cam.get.side_effect = frames
        self.cam.pop_timestamps.return_value = ([(f.seq, f.t, f.read_s, f.duplicate) for f in frames], [])
        with tempfile.TemporaryDirectory() as tmp, mock.patch("src.hybrid_aoi.PlateSegmenter", return_value=ColorSegmenter()):
            self.cfg["paths"]["output_dir"] = tmp
            with contextlib.redirect_stdout(io.StringIO()):
                folder = test_scene.run(self.cfg, warmup=1, interval=1, expected=1, rounds=2)
            self.assertEqual(self.start.call_args.args[1], ["scene"])
            self.cam.stop.assert_called_once()
            self.assertEqual(len(list(folder.glob("*.png"))), 6)
            stats = json.loads((folder / "metrics.json").read_text())
            self.assertAlmostEqual(stats["camera"]["fps"], 2)
            self.assertAlmostEqual(stats["camera"]["unique_fps"], 1.6)
            self.assertGreater(stats["scene_capacity_fps"], 0)
            self.assertEqual(stats["scene_ms"]["n"], 6)
            self.assertEqual(stats["count_labeled"], 3)
            self.assertEqual(stats["count_accuracy"], 1)
            self.assertIsNone(stats["masks_iou50"])
            for pair, seq in enumerate((2, 5, 7), 1):
                before = cv2.imread(str(folder / f"{pair:02d}_before.png"))
                after = cv2.imread(str(folder / f"{pair:02d}_after.png"))
                np.testing.assert_array_equal(before, frames[seq].image)
                np.testing.assert_array_equal(before[0], after[0])
                self.assertFalse(np.array_equal(before[60, 35 + 15*seq], after[60, 35 + 15*seq]))

    def test_stops_when_camera_ends_early(self):
        self.cam.get.return_value = None
        self.cam.finished = True
        with self.assertRaisesRegex(RuntimeError, "0/3"):
            test_scene.capture_three(self.cfg, 0, 0)
        self.cam.stop.assert_called_once()

    def test_missing_usb_camera_is_not_treated_as_a_recording(self):
        with self.assertRaisesRegex(ConfigError, "camera"):
            capture.open_camera({"index": "/dev/v4l/by-id/missing-test-camera"}, "scene")

    def test_mask_matching_is_one_to_one_and_requires_overlap(self):
        left = np.zeros((100, 200), np.uint8)
        left[10:90, 10:90] = 1
        right = np.fliplr(left).copy()
        predictions = [make_dish(left, 0.7), make_dish(left, 0.9)]
        match = scene_metrics.match_masks(predictions, [left, right])
        self.assertEqual(match, {"tp": 1, "fp": 1, "fn": 1})
        self.assertEqual(scene_metrics.mask_summary([match])["frame_accuracy"], 0)

    def test_labeled_benchmark_includes_false_positives_without_opening_camera(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("src.hybrid_aoi.PlateSegmenter", return_value=ColorSegmenter()):
            root = Path(tmp)
            self.cfg["paths"]["output_dir"] = tmp
            self.cfg["cameras"]["scene"].update(width=200, height=100)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            image = np.zeros((100, 100, 3), np.uint8)
            image[20:81, 20:81] = 255
            for name in ("a", "b"):
                cv2.imwrite(str(root / "images" / f"{name}.png"), image)
            (root / "labels/a.txt").write_text("0 .2 .2 .8 .2 .8 .8 .2 .8\n")
            (root / "labels/b.txt").write_text("")
            split = root / "test.txt"
            split.write_text("./images/a.png\n./images/b.png\n")
            with contextlib.redirect_stdout(io.StringIO()):
                folder = test_scene.benchmark_dataset(self.cfg, split)
            self.start.assert_not_called()
            stats = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(stats["count_accuracy"], 0.5)
            self.assertAlmostEqual(stats["masks_iou50"]["f1"], 2/3)
            self.assertIsNone(stats["camera"])

    def test_gaze_scores_only_explicit_labels_and_counts_invalid_as_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "raw.csv").write_text("t,aoi\n0,C\n1,A\n1.1,invalid\n2,C\n3,B\n3.1,unknown\n")
            (folder / "events.csv").write_text("")
            self.assertIsNone(run_live.score_gaze(folder, self.cfg, [], 4))
            self.assertFalse((folder / "gt.csv").exists())
            marks = [(1, "A"), (2, None), (3, "B")]
            score = run_live.score_gaze(folder, self.cfg, marks, 4)
            self.assertEqual((score["correct"], score["samples"], score["accuracy"]), (2, 4, 0.5))
