"""Test fixture only. Official Pupil Invisible export, never a JEO measurement."""

import json
import shutil

import numpy as np
import pandas as pd
import yaml

from ..acquisition.gaze_adapter import synchronize
from ..common import hashes, read_config, write_json


def prepare(folder, session):
    raw, meta = session / "raw", session / "metadata"
    raw.mkdir(parents=True)
    meta.mkdir()
    shutil.copyfile(next(folder.glob("*.mp4")), raw / "scene.mp4")
    scene = pd.read_csv(folder / "world_timestamps.csv")["timestamp [ns]"]
    pupil = pd.read_csv(folder / "gaze.csv")
    s, p = (scene - scene[0]) / 1e9, (pupil["timestamp [ns]"] - scene[0]) / 1e9
    idx, dt = synchronize(p, s, 0)
    pd.DataFrame({"t_s": s, "scene_index": np.arange(len(s))}).to_csv(
        raw / "frame_timestamps.csv", index=False
    )
    pd.DataFrame(
        {
            "t_s": p,
            "seq": np.arange(len(p)),
            "scene_index": idx,
            "scene_dt_s": dt,
            "valid": pupil.worn == 1,
            "x_px": pupil["gaze x [px]"],
            "y_px": pupil["gaze y [px]"],
        }
    ).to_csv(raw / "gaze.csv", index=False)
    first, last = pd.read_csv(folder / "markerInterval.tsv", sep="\t").iloc[0]
    pd.DataFrame(
        [{"round_id": 1, "start_s": (s[first - 1] + s[first]) / 2, "end_s": (s[last] + s[last + 1]) / 2}]
    ).to_csv(raw / "intervals.csv", index=False)
    c = json.loads((folder / "scene_camera.json").read_text())
    camera = {
        "K": c["camera_matrix"],
        "dist": c["dist_coefs"],
        "image_size": [1088, 1080],
        "model": "rational",
    }
    cfg = read_config()
    cfg["rounds"] = 1
    cfg["poster"]["grid_width_mm"] = 356.102
    cfg["conditions"] = "Official Pupil Invisible example ONLY"
    for name, data in [("config", cfg), ("intrinsics", camera)]:
        (meta / f"{name}.yaml").write_text(yaml.safe_dump(data))
    write_json(
        meta / "acquisition.json",
        {
            "scene_latency_offset_s": 0,
            "max_scene_dt_s": 0.1,
            "source": "Pupil Invisible example",
            "nominal": False,
        },
    )
    write_json(session / "manifest.json", hashes(session))
    return cfg
