import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
import pandas as pd
from glassesTools import ocv
from glassesTools.validation import config
from src.scene_camera import SceneCamera

from ..acquisition.gaze_adapter import synchronize
from ..acquisition.recorder import video_writer
from ..common import OUTPUT, write_json
from ..validation.data_converter import convert
from ..validation.poster import build_poster, check_markers, scale_factor


class ConversionTests(unittest.TestCase):
    def setUp(self):
        OUTPUT.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=OUTPUT)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_raw_vs_normalized(self):
        K = [[700, 0, 320], [0, 710, 240], [0, 0, 1]]
        camera = SceneCamera(K, [-0.18, 0.02, 0, 0, 0], [640, 480], "pinhole", 50, 1e-9)
        ray = [[0.32, -0.23]]
        raw = camera.project(ray)
        self.assertLess(raw[0, 0], 320 + 700 * 0.32)
        np.testing.assert_allclose(camera.undistort_points(raw), ray, atol=1e-6)

    def test_sync(self):
        index, dt = synchronize([0, 0.024, 0.076, 0.1], [0.02, 0.07, 0.11], 0.02)
        np.testing.assert_equal(index, [0, 0, 2, 2])
        np.testing.assert_allclose(dt, [0, 0.024, -0.014, 0.01], atol=1e-10)
        self.assertEqual(synchronize([0.25], [0, 0.5], 0)[0][0], 0)
        with self.assertRaises(ValueError):
            synchronize([1], [0, 0], 0)

    def test_poster(self):
        settings = {"grid_width_mm": 178.051, "distance_mm": 650}
        folder = self.folder / "poster"
        targets = build_poster(folder, settings)
        np.testing.assert_allclose(targets[1], [-52.368, -45.822], atol=1e-4)
        np.testing.assert_allclose(targets[9], -targets[1], atol=1e-4)
        np.testing.assert_equal(targets[5], [0, 0])
        for key in ["gridCols", "gridRows", "markerSide", "targetDiameter"]:
            self.assertAlmostEqual(
                config.get_validation_setup(folder)[key], config.get_validation_setup(None)[key] / 2
            )
        self.assertAlmostEqual(config.get_validation_setup(folder)["distance"], 65)
        np.testing.assert_allclose(config.get_markers(folder).x, config.get_markers(None).x / 2)
        for update in [{"grid_width_mm": None}, {"grid_height_mm": 190}]:
            with self.assertRaises(ValueError):
                scale_factor(settings | update)
        with self.assertRaises(ValueError):
            check_markers([np.zeros((200, 200, 3), np.uint8)], {"warn_min_markers": 8})

    def test_generic_and_variable_frame_rate(self):
        raw, meta = self.folder / "raw", self.folder / "metadata"
        raw.mkdir()
        meta.mkdir()
        camera = {
            "K": [[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]],
            "image_size": [64, 48],
            "dist": [-0.1, 0, 0, 0, 0],
            "model": "pinhole",
        }
        write_json(meta / "intrinsics.yaml", camera)
        write_json(meta / "acquisition.json", {"scene_latency_offset_s": 0.01, "max_scene_dt_s": 0.02})
        s = [1.0, 1.03, 1.076, 1.101]
        p = [0.99, 1.0, 1.02, 1.042, 1.065, 1.09]
        idx, dt = synchronize(p, s, 0.01)
        pd.DataFrame({"t_s": s, "scene_index": range(4)}).to_csv(
            raw / "frame_timestamps.csv", index=False
        )
        pd.DataFrame(
            {
                "t_s": p,
                "scene_index": idx,
                "scene_dt_s": dt,
                "x_px": 18.0,
                "y_px": 31.0,
                "valid": [True, False, True, True, True, True],
            }
        ).to_csv(raw / "gaze.csv", index=False)
        pd.DataFrame({"round_id": [1, 2], "start_s": [0.99, 1.065], "end_s": [1.065, 1.09]}).to_csv(
            raw / "intervals.csv", index=False
        )
        with video_writer(raw / "scene.mp4", 30) as write:
            for t in s:
                write(np.zeros((48, 64, 3), np.uint8), t)
        generic = self.folder / "generic"
        data, ivs, _ = convert(self.folder, generic)
        self.assertEqual(ivs, {1: [0, 1], 2: [2, 2]})
        self.assertEqual(len(data), 5)
        with av.open(str(generic / "worldCamera.mp4")) as video:
            np.testing.assert_allclose(
                [f.time for f in video.decode(video=0)], np.array(s) - 1, atol=1e-6
            )
        gaze = pd.read_csv(generic / "gazeData.tsv", sep="\t")
        np.testing.assert_allclose(gaze.timestamp, [0, 10, 30, 52, 75, 100])
        np.testing.assert_allclose(gaze.gaze_pos_vid_x, [18, np.nan, 18, np.nan, 18, 18])
        np.testing.assert_equal(gaze.frame_idx.to_numpy(), idx)
        times = pd.read_csv(generic / "frameTimestamps.tsv", sep="\t")
        np.testing.assert_allclose(times.timestamp, [0, 30, 76, 101])
        cam = ocv.CameraParams.read_from_file(generic / "calibration.xml")
        np.testing.assert_allclose(cam.camera_mtx, camera["K"])
        np.testing.assert_allclose(cam.distort_coeffs, camera["dist"])
        np.testing.assert_equal(cam.resolution, [64, 48])

    def test_cpu_imports(self):
        from ..validation import glassesvalidator_adapter  # noqa: F401

        self.assertFalse({"torch", "ultralytics", "segment_anything", "sam2"} & sys.modules.keys())
