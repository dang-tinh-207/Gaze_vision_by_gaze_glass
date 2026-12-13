"""Load config.yaml. A value left as null is a TODO: code that needs it stops with a clear message."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


class ConfigError(Exception):
    pass


def load_config(path=None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def require(section: dict, key: str, where: str):
    """Return section[key]; refuse to continue if it is missing or still null (TODO)."""
    value = section.get(key) if isinstance(section, dict) else None
    if value is None:
        raise ConfigError(f"config.yaml: '{where}.{key}' đang trống (TODO). Hãy điền giá trị rồi chạy lại.")
    return value


def project_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def output_dir(cfg: dict, *parts: str, key: str = "output_dir") -> Path:
    d = project_path(cfg["paths"][key]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def calib_path(cfg: dict, section: str) -> Path:
    """Path of a calibration file named in cfg[section]['file'], inside paths.calib_dir."""
    return project_path(cfg["paths"]["calib_dir"]) / cfg[section]["file"]


def _plain(obj):
    """numpy values → plain Python, so yaml.safe_dump can write them."""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, (int, str)) else k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_yaml(path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_plain(data), f, allow_unicode=True, sort_keys=False, default_flow_style=None)


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def replace_config_block(name: str, new_text: str, path=None) -> None:
    """Replace the lines between '# >>> name' and '# <<< name' in config.yaml, keeping all other text
    (comments included). new_text is YAML without the marker lines."""
    p = Path(path) if path else DEFAULT_CONFIG
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l.startswith(f"# >>> {name}")), None)
    end = next((i for i, l in enumerate(lines) if l.startswith(f"# <<< {name}")), None)
    if start is None or end is None or end < start:
        raise ConfigError(f"config.yaml: không tìm thấy cặp dòng '# >>> {name}' ... '# <<< {name}'")
    block = new_text if new_text.endswith("\n") else new_text + "\n"
    out = "".join(lines[:start + 1]) + block + "".join(lines[end:])
    yaml.safe_load(out)                      # never write a config that no longer parses
    p.write_text(out, encoding="utf-8")


def apply_runtime(cfg: dict) -> None:
    import cv2

    # Vietnamese messages: piped/redirected output would otherwise use the ANSI code page and crash.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    rt = cfg.get("runtime") or {}
    if rt.get("gil_switch_interval_s") is not None:
        sys.setswitchinterval(float(rt["gil_switch_interval_s"]))
    level = rt.get("opencv_log_level")
    if level:
        # cv::utils::logging::LogLevel enum values
        levels = {"silent": 0, "fatal": 1, "error": 2, "warning": 3, "info": 4, "debug": 5, "verbose": 6}
        if str(level).lower() not in levels:
            raise ConfigError(f"runtime.opencv_log_level='{level}' không hợp lệ; chọn một trong {list(levels)}")
        cv2.setLogLevel(levels[str(level).lower()])
