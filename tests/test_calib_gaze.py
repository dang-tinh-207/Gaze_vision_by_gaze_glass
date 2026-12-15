"""Five-point retry, save decisions and the audio cue, without opening either camera."""
import contextlib
import io
import tempfile
import unittest
from unittest import mock

import numpy as np

from src import calib_gaze
from src.config import calib_path, load_yaml
from tests import synth


class CalibrationFeedback(unittest.TestCase):
    def test_bad_fit_preserves_previous_file_then_retry_reuses_eye(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            cfg = synth.make_config(tmp)
            cfg["gaze_calibration"].update(target_mode="screen", warn_fit_rms_deg=5.0)
            path = calib_path(cfg, "gaze_calibration")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("previous")
            cal = calib_gaze.GazeCalibrator(cfg, synth.scene_camera(cfg))
            eye = cal.eye
            eye.center, eye.locked, cal.threshold = (320, 240), True, 0.48
            for retry in (False, True):
                for k in range(5):
                    target = cal.target_screen(k)
                    measured = target if retry or k != 3 else target * 0.1
                    cal.set_sample(k, dict(direction=synth.gaze_dir_from_norm(measured),
                                           pupil_median=[320, 240], n_samples=40, n_total=45), target)
                state, _ = calib_gaze.finish_targets(cal)
                if not retry:
                    self.assertEqual(state, "review")
                    self.assertEqual(path.read_text(), "previous")
                    cal.reset_targets()
                    self.assertIs(cal.eye, eye)
                    self.assertTrue(cal.eye.locked)
                    self.assertEqual(cal.threshold, 0.48)
                    self.assertIsNone(cal.fit)
                    self.assertEqual(cal.samples, [None] * 5)
                else:
                    self.assertEqual(state, "done")
                    self.assertLess(load_yaml(path)["fit"]["rms_deg"], 0.01)

    @mock.patch.object(calib_gaze.sys, "platform", "linux")
    @mock.patch.object(calib_gaze.subprocess, "run")
    def test_beep_cli_uses_pulse_and_falls_back_to_alsa(self, run):
        run.side_effect = [FileNotFoundError(), None]
        with mock.patch.object(calib_gaze, "start_cameras") as start:
            self.assertEqual(calib_gaze.main(["--test-beep"]), 0)
            start.assert_not_called()
        self.assertEqual([c.args[0][0] for c in run.call_args_list], ["paplay", "aplay"])
        pcm = np.frombuffer(run.call_args.kwargs["input"], dtype="<i2")
        self.assertGreater(np.max(np.abs(pcm)), 0)
        self.assertEqual(pcm[len(pcm) // 2], 0)
