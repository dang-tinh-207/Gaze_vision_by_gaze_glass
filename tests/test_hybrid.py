"""Hybrid AOI (aoi.mode hybrid): tag ↔ dish association, gaze → dish, and run_live end to end with moving dishes.

YOLOE is replaced by synth.ColorSegmenter (the plates have a colour of their own), so these tests check
everything except how well YOLOE finds real plates. RealModel runs the network when it is installed.

    python -m unittest tests.test_hybrid -v
"""
from __future__ import annotations

import importlib.util
import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import yaml

from src import overlay, run_live, run_test
from src.aoi import dish_names, make_detector
from src.capture import Frame
from src.config import ConfigError, calib_path, project_path, save_yaml
from src.events import detect_events, read_events, read_rows, write_events
from src.gaze_pipeline import GazeMapper, RawWriter, load_gaze_calibration
from src.hybrid_aoi import (MODELS_DIR, HybridLocator, HybridScene, PlateSegmenter, associate, draw_scene,
                            drop_duplicates, letterbox, make_dish)
from src.make_markers import dish_tags_page
from src.run_live import LivePipeline
from src.session import FrameWriter

from tests import synth
from tests.test_synthetic_session import calibrate

NAMES = {0: "A", 1: "B", 2: "C"}
RATIO, MARGIN = 0.35, 0.10


def hybrid_config(tmp) -> dict:
    """No tag size, no tag positions, no tray, no dish positions: none of them may be needed."""
    cfg = synth.make_config(tmp)
    cfg["aoi"]["mode"] = "hybrid"
    cfg["aruco"]["tag_size_mm"] = None
    cfg["aruco"]["tray_tags"] = None
    del cfg["tray"], cfg["dishes"], cfg["calib_tray"]
    cfg["pupil_detector"]["valid_conf_threshold"] = None          # comes from gaze_calib.yaml
    cfg["live"].update({"display": False, "print_interval_s": 1.0, "record_video": False})
    return cfg


def disc(cx, cy, r, shape=(720, 1280)):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (cx, cy), r, 1, -1)
    return m


def tag(tag_id, cx, cy, half=15):
    return tag_id, np.array([[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half], [cx - half, cy + half]],
                            float)


class Association(unittest.TestCase):
    def dishes(self, *discs):
        return [make_dish(disc(*d), 0.9) for d in discs]

    def test_each_tag_names_its_dish(self):
        d = self.dishes((300, 300, 100), (600, 300, 100), (900, 300, 100))
        lost = associate([tag(2, 300, 400), tag(0, 620, 405), tag(1, 900, 190)], d, NAMES, RATIO, MARGIN)
        self.assertEqual([x.name for x in d], ["C", "A", "B"])
        self.assertEqual(lost, [])

    def test_far_tag_is_not_forced(self):
        d = self.dishes((300, 300, 100))
        lost = associate([tag(0, 700, 300)], d, NAMES, RATIO, MARGIN)
        self.assertIsNone(d[0].name)
        self.assertEqual(lost, [0])
        scene = HybridScene(d, [tag(0, 700, 300)], lost)
        self.assertEqual(scene.classify(300, 300), "unknown")          # a dish, but which one?
        self.assertEqual(scene.classify(1000, 600), "unknown")         # dish A is somewhere, its mask is missing

    def test_tag_between_two_dishes_is_ambiguous(self):
        d = self.dishes((300, 300, 100), (560, 300, 100))
        associate([tag(0, 430, 300)], d, NAMES, RATIO, MARGIN)
        self.assertEqual([x.name for x in d], [None, None])

    def test_the_other_tags_resolve_a_close_call(self):
        """Tag 0 lies between the dishes, but the right dish has its own tag: one-to-one leaves the left one."""
        d = self.dishes((300, 300, 100), (560, 300, 100))
        associate([tag(0, 430, 300), tag(1, 560, 400)], d, NAMES, RATIO, MARGIN)
        self.assertEqual([x.name for x in d], ["A", "B"])

    def test_same_id_twice_identifies_nothing(self):
        d = self.dishes((300, 300, 100), (700, 300, 100))
        associate([tag(1, 300, 400), tag(1, 700, 400)], d, NAMES, RATIO, MARGIN)
        self.assertEqual([x.name for x in d], [None, None])

    def test_tray_detected_as_a_plate_does_not_take_the_tags(self):
        tray = np.zeros((720, 1280), np.uint8)
        tray[100:600, 100:1100] = 1
        d = [make_dish(tray, 0.95), *self.dishes((300, 300, 100), (800, 300, 100))]
        associate([tag(0, 300, 400), tag(1, 800, 400)], d, NAMES, RATIO, MARGIN)
        self.assertEqual([x.name for x in d], [None, "A", "B"])
        scene = HybridScene(d)
        self.assertEqual(scene.classify(300, 300), "A")
        self.assertEqual(scene.classify(550, 550), "unknown")

    def test_mask_covers_the_inside_and_duplicates_go(self):
        ring = disc(400, 300, 100) - disc(400, 300, 80)                # only the rim was segmented
        d = make_dish(ring, 0.5)
        self.assertEqual(d.mask[300, 400], 1)
        self.assertEqual(d.mask[300 - 99, 400 - 99], 0)                # inside the bbox, outside the dish
        kept = drop_duplicates([d, make_dish(disc(402, 300, 99), 0.8), make_dish(disc(800, 300, 99), 0.4)])
        self.assertEqual([k.conf for k in kept], [0.8, 0.4])

    def test_letterbox_keeps_the_proportions(self):
        photo = cv2.cvtColor(disc(500, 900, 400, (2048, 1536)) * 255, cv2.COLOR_GRAY2BGR)
        out = letterbox(photo, (1280, 720))
        self.assertEqual(out.shape, (720, 1280, 3))
        _, _, w, h = cv2.boundingRect((out[..., 0] > 200).astype(np.uint8))
        self.assertLessEqual(abs(w - h), 2)
        same = np.zeros((720, 1280, 3), np.uint8)
        np.testing.assert_array_equal(letterbox(same, (1280, 720)), same)

    def test_classify(self):
        d = self.dishes((300, 300, 100), (420, 300, 100))
        d[0].name, d[1].name = "A", "B"
        scene = HybridScene(d)
        self.assertEqual(scene.classify(250, 300), "A")
        self.assertEqual(scene.classify(360, 300), "unknown")          # inside both
        self.assertEqual(scene.classify(1000, 300), "none")
        self.assertEqual(scene.classify(-50, 5000), "none")            # looks outside the picture
        self.assertEqual(scene.classify(np.nan, 300), "unknown")


class SceneFrames(unittest.TestCase):
    """Rendered frames through the wide-angle camera while the head moves."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="gaze_hybrid_"))
        cls.cfg = hybrid_config(cls.tmp)
        cls.cam = synth.scene_camera(cls.cfg)
        cls.renderer = synth.PlaneRenderer(cls.cam, synth.table_texture({}), (-synth.MARGIN_MM,) * 2, synth.PPM,
                                           synth.TABLE)
        cls.loc = HybridLocator(cls.cfg, synth.ColorSegmenter())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def check(self, layout, t, loc=None):
        H = synth.plane_to_norm(*synth.head_pose(t))
        img = self.renderer.render(H, np.random.default_rng(3), texture=synth.table_texture(layout))
        scene = (loc or self.loc).locate(img)
        self.assertEqual(sorted(d.name or "?" for d in scene.dishes), sorted(layout), f"t={t}")
        for name, xy in layout.items():
            px = self.cam.project(synth.gaze_norm(*synth.head_pose(t), xy))[0]
            self.assertEqual(scene.classify(*px), name)
        px = self.cam.project(synth.gaze_norm(*synth.head_pose(t), (200, 330)))[0]
        self.assertEqual(scene.classify(*px), "none")
        return img, scene

    def test_dishes_placed_anywhere_moved_and_swapped(self):
        for k, layout in enumerate(({"A": (20, 110), "B": (200, 150), "C": (380, 110)},
                                    {"A": (20, 110), "B": (190, 60), "C": (370, 190)},          # moved
                                    {"C": (20, 110), "B": (200, 150), "A": (380, 110)})):       # A and C swapped
            for t in (0.0, 0.6 + 0.3 * k, 1.7):
                self.check(layout, t)

    def test_parallel_aruco_gives_the_same(self):
        cfg = dict(self.cfg, hybrid=dict(self.cfg["hybrid"], parallel_aruco=True))
        _, scene = self.check({"A": (20, 110), "B": (200, 150), "C": (380, 110)}, 0.5,
                              HybridLocator(cfg, synth.ColorSegmenter()))
        self.assertGreater(scene.ms["aruco"], 0)

    def test_missing_tag_or_dish_or_everything(self):
        layout = {"A": (20, 110), "B": (200, 150), "C": (380, 110)}
        H = synth.plane_to_norm(*synth.head_pose(0.0))
        img = self.renderer.render(H, texture=synth.table_texture(layout, {"A": 0, "B": None, "C": 2}))
        scene = self.loc.locate(img)
        px = self.cam.project(synth.gaze_norm(*synth.head_pose(0.0), layout["B"]))[0]
        self.assertEqual(scene.classify(*px), "unknown")
        self.assertEqual(sorted(d.name or "?" for d in scene.dishes), ["?", "A", "C"])
        empty = self.loc.locate(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual((empty.dishes, empty.tags, empty.classify(640, 360)), ([], [], "none"))
        blind = HybridLocator(self.cfg, mock.Mock(segment=lambda im: ([], 0.0)))
        self.assertEqual(blind.locate(img).classify(*px), "unknown")                # tags seen, no dish found
        for s in (scene, empty):
            draw_scene(img.copy(), s, "A", 1.0)

    def test_dish_tags_page_has_each_tag_once(self):
        _, ids, _ = make_detector(self.cfg).detectMarkers(dish_tags_page(self.cfg).img)
        self.assertEqual(sorted(ids.ravel().tolist()), [0, 1, 2])

    def test_config_errors(self):
        self.assertEqual(sorted(dish_names(self.cfg)), ["A", "B", "C"])
        bad = dict(self.cfg, hybrid=dict(self.cfg["hybrid"], dish_tags={0: "A", 10: "B"}))   # 10 = calibration card
        with self.assertRaises(ConfigError):
            HybridLocator(bad, synth.ColorSegmenter())


# ---- run_live on a synthetic meal -------------------------------------------------------------------

P1, P2, P3 = np.array([20.0, 110.0]), np.array([200.0, 150.0]), np.array([380.0, 110.0])
REST = np.array([200.0, 330.0])
DURATION = 5.6
SWAP_T = 2.6                       # A and C change places while the user looks at the table
MOVE = (4.0, 5.0)                  # C is pushed 90 mm while the user follows it


def layout_at(t):
    if t < SWAP_T:
        return {"A": P1, "B": P2, "C": P3}
    f = np.clip((t - MOVE[0]) / (MOVE[1] - MOVE[0]), 0, 1)
    return {"C": P1 + f * np.array([0.0, 90.0]), "B": P2, "A": P3}


def gaze_at(t):
    d = layout_at(t)
    return d["A"] if t < 1.2 else d["B"] if t < 2.2 else REST if t < 3.0 else d["C"]


EXPECTED = [("A", 0.0, 1.2), ("B", 1.2, 2.2), ("C", 3.0, DURATION)]


class LiveWithMovingDishes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="gaze_hybrid_live_"))
        rng = np.random.default_rng(21)
        cfg = hybrid_config(cls.tmp)
        cam = synth.scene_camera(cfg)
        synth.save_intrinsics(cfg, calib_path(cfg, "intrinsics"))
        cls.cal = calibrate(cfg, cam, rng)
        src = cls.tmp / "source"
        src.mkdir()
        renderer = synth.PlaneRenderer(cam, synth.table_texture({}), (-synth.MARGIN_MM,) * 2, synth.PPM, synth.TABLE)
        cls.frames = []
        pw = FrameWriter(src, "pupil", cfg["record"]["pupil_codec"], 120, 0.0)
        sw = FrameWriter(src, "scene", cfg["record"]["scene_codec"], 18.6, 0.0, quality=cfg["record"]["scene_quality"])
        for i, t in enumerate(synth.timestamps(120.0, DURATION, 0.0005, rng)):
            n = synth.gaze_norm(*synth.head_pose(t), gaze_at(t) + rng.normal(0, 1.0, 2))
            img = synth.eye_image(synth.gaze_dir_from_norm(n), rng)
            pw.write(img, t, i)
            cls.frames.append((t, "pupil", i, img))
        for j, t in enumerate(synth.timestamps(18.6, DURATION, 0.003, rng)):
            img = renderer.render(synth.plane_to_norm(*synth.head_pose(t)), rng, texture=synth.table_texture(layout_at(t)))
            sw.write(img, t, j)
            cls.frames.append((t, "scene", j, img))
        pw.close()
        sw.close()
        cls.n_pupil, cls.n_scene = pw.written, sw.written
        cls.frames.sort(key=lambda f: f[0])
        cfg["cameras"]["pupil"]["index"] = str(src / "pupil.avi")
        cfg["cameras"]["scene"]["index"] = str(src / "scene.avi")
        cls.cfg = cfg

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def check_dwells(self, events, tol):
        dwells = [e for e in events if e.is_dwell and e.aoi_or_from in "ABC"]
        self.assertEqual([e.aoi_or_from for e in dwells], [d for d, _, _ in EXPECTED])
        for e, (_, start, end) in zip(dwells, EXPECTED):
            self.assertAlmostEqual(e.start, start, delta=tol)
            self.assertAlmostEqual(e.end, end, delta=tol)

    def test_threshold_comes_from_the_calibration(self):
        m = GazeMapper(self.cfg, load_gaze_calibration(self.cfg))
        self.assertAlmostEqual(m.threshold, self.cal.suggestion["threshold"], places=4)

    def test_pipeline_follows_moving_and_swapped_dishes(self):
        out = self.tmp / "direct"
        out.mkdir()
        pipe = LivePipeline(self.cfg, out, 0.0, locator=HybridLocator(self.cfg, synth.ColorSegmenter()))
        for t, kind, seq, img in self.frames:
            if kind == "scene":
                pipe.add_scene(img, t, seq)
            else:
                pipe.add_pupil(Frame(img, t, 0.0, seq, False))
            pipe.drain(t)
        pipe.drain(DURATION, force=True)
        # the picture of the live window
        fr = next(f for f in self.frames if f[1] == "scene")
        scene = pipe.locator.locate(fr[3])
        img = run_live.draw(pipe, (Frame(fr[3], fr[0], 0.0, fr[2], False), scene), self.cfg)
        self.assertEqual(img.shape[1], min(1280, self.cfg["live"]["display_width"]))
        pipe.close()
        self.check_dwells(read_events(out / "events.csv"), 0.06)
        rows = read_rows(out / "raw.csv")
        # truth per sample, away from the moments where the target changes
        ok = [r["aoi"] == ("none" if 2.2 <= float(r["t"]) < 3.0 else next(d for d, a, b in EXPECTED if a <= float(r["t"]) < b or b == DURATION))
              for r in rows if min(abs(float(r["t"]) - s) for s in (1.2, 2.2, SWAP_T, 3.0)) > 0.06]
        self.assertGreater(np.mean(ok), 0.99)

    def run_live(self, delay_s, *args):
        out = io.StringIO()
        sessions = self.tmp / "outputs" / "sessions"
        shutil.rmtree(sessions, ignore_errors=True)
        config = synth.write_config(self.cfg, self.tmp / "config.yaml")
        with mock.patch.object(run_live, "HybridLocator",
                               lambda cfg: HybridLocator(cfg, synth.ColorSegmenter(delay_s))), redirect_stdout(out):
            code = run_live.main(["--config", str(config), *args])
        self.assertEqual(code, 0, out.getvalue())
        (folder,) = list(sessions.iterdir())
        self.assertFalse((folder / "pupil.avi").exists())
        for name in ("scene.avi", "scene_frames.csv", "gaze_render.mp4"):
            self.assertEqual((folder / name).exists(), "--gaze-video" in args)
        meta = yaml.safe_load((folder / "session.yaml").read_text(encoding="utf-8"))
        return out.getvalue(), read_events(folder / "events.csv"), meta["benchmark"]

    def test_run_live(self):
        keys = iter(["a"] + [None] * 45 + [" "])
        with mock.patch.object(run_live, "console_key", side_effect=lambda: next(keys, None)):
            text, events, b = self.run_live(0.02)
        self.check_dwells(events, 0.12)
        self.assertIn("TỐC ĐỘ", text)
        self.assertGreater(b["gaze"]["samples"], 0)
        self.assertLess(b["gaze"]["samples"], 120)
        self.assertIn("Nhìn đúng đĩa", text)
        self.assertEqual(set(b["scene_ms"]), {"aruco", "yolo", "mask", "match", "total"})
        self.assertGreater(b["scene_ms"]["total"]["mean"], 20)

    def test_gaze_video(self):
        text, _, _ = self.run_live(0.0, "--gaze-video")
        self.assertIn("gaze_render.mp4", text)
        video = next((self.tmp / "outputs" / "sessions").glob("*/gaze_render.mp4"))
        cap = cv2.VideoCapture(str(video))
        try:
            self.assertTrue(cap.read()[0])
            duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            self.assertAlmostEqual(duration, DURATION, delta=0.4)
        finally:
            cap.release()

    def test_slow_model_skips_old_frames_and_leaves_the_pupil_alone(self):
        text, _, b = self.run_live(0.2)                                 # 5 fps model on an 18.6 fps camera
        self.assertIsNone(b["gaze"])
        self.assertIn("aoi.max_scene_dt_s", text)
        self.assertGreater(b["dropped"]["scene_superseded"], 0.5 * self.n_scene)
        self.assertEqual(b["dropped"]["scene_queue_full"], 0)
        self.assertLess(b["scene_latency_ms"]["p95"], 450)             # waits for one analysis at most, no backlog
        self.assertEqual(b["dropped"]["pupil_queue_full"], 0)
        self.assertGreater(b["fps"]["pupil_processed"], 0.9 * b["fps"]["pupil_capture"])

    def test_tray_tools_say_so(self):
        err = io.StringIO()
        config = synth.write_config(self.cfg, self.tmp / "config_tools.yaml")
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            self.assertEqual(run_test.main(["--config", str(config), "--no-preview"]), 1)
        self.assertIn("aoi.mode", err.getvalue())


class GazeVideo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cfg = hybrid_config(self.folder)
        self.cfg["render"].update(fps=20, scene_width=320, speed=1)
        self.cfg["timing"]["scene_latency_offset_s"] = 0.05
        save_yaml(self.folder / "session.yaml", {"kind": "run_live", "config": self.cfg, "duration_s": 0.45})
        raw = RawWriter(self.folder / "raw.csv")
        for i in range(40):
            # A blink separates two distant groups. seq is independent of the AVI index.
            valid = not 9 <= i <= 11
            raw.write(dict(t=i / 100, seq=i, valid=int(valid), aoi="A" if valid else "invalid",
                           gaze_raw_x=60 if i < 10 else 260, gaze_raw_y=75, gaze_img_x=150, gaze_img_y=90))
        raw.close()
        rows = read_rows(self.folder / "raw.csv")
        write_events(self.folder / "events.csv", detect_events(rows, self.cfg))

    def test_no_scene_explains_how_to_record(self):
        with self.assertRaisesRegex(ConfigError, "--gaze-video"):
            overlay.render_all(self.folder, self.cfg)

    def test_scene_timing_and_blink(self):
        # Despite the 30 fps header, the first two captures are 150 ms apart.
        sw = FrameWriter(self.folder, "scene", "MJPG", 30, 0)
        for i, t in enumerate([0.05, 0.20, 0.30, 0.40]):
            sw.write(np.full((180, 320, 3), 20 + 50 * i, np.uint8), t, 12 + i * 2)
        sw.close()
        self.cfg["timing"]["scene_latency_offset_s"] = 0  # replay must use the saved offset
        (video,) = overlay.render_all(self.folder, self.cfg)
        cap = cv2.VideoCapture(str(video))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 20)
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 8)
            frames = [cap.read()[1] for _ in range(8)]
        finally:
            cap.release()
        for image, level in zip(frames[:4], (20, 20, 70, 70)):
            self.assertAlmostEqual(float(image[20, 20].mean()), level, delta=10)
        self.assertGreater(frames[0][75, 60].mean(), 190)
        self.assertLess(frames[2][:180].max(), 110)   # no marker during blink
        self.assertGreater(frames[3][75, 260].mean(), 190)
        self.assertLess(frames[3][70:80, 100:200].max(), 110)  # no line through the missing gaze


class ModelSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.weights = Path(tmp.name) / "custom.pt"
        self.weights.touch()
        self.cfg = {"hybrid": dict(imgsz=640, confidence=0.25, model_mode="finetuned",
                                   finetuned_model=str(self.weights), device="auto", half=True)}
        self.torch, self.ultra = mock.Mock(), mock.Mock()
        self.torch.cuda.is_available.return_value = False
        self.model = self.ultra.YOLOE.return_value
        self.model.task, self.model.names = "segment", {0: "plate"}
        for patch in (mock.patch.dict(os.environ),
                      mock.patch.dict("sys.modules", torch=self.torch, ultralytics=self.ultra)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_fixed_class_needs_no_prompt_even_during_prepare(self):
        seg = PlateSegmenter(self.cfg, prepare=True)
        self.ultra.YOLOE.assert_called_once_with(str(self.weights))
        self.model.to.assert_called_once_with("cpu")
        self.assertFalse(seg.half)
        self.model.load_prompt_embeddings.assert_not_called()
        self.model.set_classes.assert_not_called()
        self.model.save_prompt_embeddings.assert_not_called()

    def test_auto_selects_cuda_and_fp16_when_available(self):
        self.torch.cuda.is_available.return_value = True
        self.model.predict.return_value = [mock.Mock(masks=None)]
        seg = PlateSegmenter(self.cfg)
        seg.segment(np.zeros((64, 64, 3), np.uint8))
        args = self.model.predict.call_args.kwargs
        self.assertEqual((args["device"], args["quantize"]), ("cuda:0", 16))
        self.assertTrue(args["retina_masks"])

    def test_missing_checkpoint_never_downloads_or_falls_back(self):
        self.weights.unlink()
        for prepare in (False, True):
            with self.assertRaisesRegex(ConfigError, "custom.pt"):
                PlateSegmenter(self.cfg, prepare=prepare)
        self.ultra.YOLOE.assert_not_called()

    def test_rejects_wrong_task_class_or_mode(self):
        for task, name in (("detect", "plate"), ("segment", "person")):
            self.model.task, self.model.names = task, {0: name}
            with self.assertRaisesRegex(ConfigError, "plate"):
                PlateSegmenter(self.cfg)
        self.cfg["hybrid"]["model_mode"] = "typo"
        with self.assertRaisesRegex(ConfigError, "model_mode"):
            PlateSegmenter(self.cfg)

    def test_pretrained_and_legacy_configs_use_cached_prompt(self):
        prompt = self.weights.with_name("custom_plate.npz")
        prompt.touch()
        h = self.cfg["hybrid"]
        h.update(model_mode="pretrained", model=str(self.weights), prompt="plate")
        PlateSegmenter(self.cfg)
        del h["model_mode"]
        PlateSegmenter(self.cfg)
        self.assertEqual(self.model.load_prompt_embeddings.call_args_list, [mock.call(prompt)] * 2)
        self.model.set_classes.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "ultralytics is not installed")
class RealModel(unittest.TestCase):
    @unittest.skipUnless((project_path(MODELS_DIR) / "plate-26s-v1.pt").is_file(), "plate-26s-v1.pt is missing")
    def test_finetuned_plate_ids_on_sample_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = hybrid_config(tmp)
            cfg["hybrid"].update(model_mode="finetuned", finetuned_model="plate-26s-v1.pt",
                                 imgsz=640, confidence=0.25, dish_tags=NAMES)
            frame = letterbox(cv2.imread(str(project_path("anh.jpg"))), (1280, 720))
            scene = HybridLocator(cfg).locate(frame)
            self.assertCountEqual([d.name for d in scene.dishes], ["A", "B", "C"])
            for dish in scene.dishes:
                self.assertEqual(dish.mask.shape, frame.shape[:2])
                self.assertEqual(scene.classify(*dish.center), dish.name)

    def test_yoloe_runs_and_masks_are_in_raw_pixels(self):
        tmp = Path(tempfile.mkdtemp(prefix="gaze_yoloe_"))
        try:
            cfg = hybrid_config(tmp)
            h = cfg["hybrid"]
            if h.get("model_mode") == "finetuned":
                if not (project_path(MODELS_DIR) / h["finetuned_model"]).is_file():
                    self.skipTest("fine-tuned weights are not installed")
            elif not list(project_path(MODELS_DIR).glob("*.npz")):
                self.skipTest("pretrained prompt is not prepared")
            loc = HybridLocator(cfg)
            self.assertEqual(loc.locate(np.zeros((720, 1280, 3), np.uint8)).dishes, [])
            img = np.full((720, 1280, 3), (70, 100, 130), np.uint8)
            for r, v in ((150, 245), (105, 225), (100, 240)):                        # a plate from above
                cv2.circle(img, (400, 350), r, (v, v, v), -1, cv2.LINE_AA)
            for d in loc.locate(cv2.GaussianBlur(img, (0, 0), 2)).dishes:
                self.assertEqual(d.mask.shape, (720, 1280))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
