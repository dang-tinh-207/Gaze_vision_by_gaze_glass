import hashlib
import importlib.metadata as packages
import json
import math
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
DEFAULT = ROOT / "config/default.yaml"


def read_config(file=DEFAULT):
    cfg = yaml.safe_load(Path(file).read_text(encoding="utf-8"))
    opts = cfg["analysis"]
    counts = [cfg["rounds"], opts["train_rounds"], cfg["poster"]["check_frames"]]
    if not all(type(k) is int and k > 0 for k in counts) or not 0 < cfg["target_seconds"] < math.inf:
        raise ValueError("Số vòng và thời gian mỗi điểm phải dương.")
    if cfg["poster"]["mode"] not in ("print", "monitor"):
        raise ValueError("Chọn mode monitor hoặc print.")
    if (
        not 0 < opts["assignment_max_distance_factor"] < math.inf
        or not 0 <= opts["seed"] < 2**32 - cfg["rounds"]
    ):
        raise ValueError("Kiểm tra khoảng cách ghép và seed.")
    return cfg


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.tolist())
        + "\n",
        encoding="utf-8",
    )


def experiment_id():
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")


def environment():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "utc": experiment_id(),
        "python": sys.version,
        "platform": platform.platform(),
        "commit": commit,
        "versions": {p.name: p.version for p in packages.distributions()},
        "source_sha256": {
            str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for pat in ["gaze_validation/*.py", "gaze_validation/*/*.py", "src/*.py"]
            for p in ROOT.parent.glob(pat)
        },
    }


def hashes(session):
    result = {}
    for group in ["raw", "metadata"]:
        for path in sorted((session / group).iterdir()):
            with path.open("rb") as f:
                result[path.relative_to(session).as_posix()] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    return result
