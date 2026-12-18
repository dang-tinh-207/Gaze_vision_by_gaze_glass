import re
from importlib.resources import files

import cv2
import numpy as np
from glassesTools.validation import Plane, config, default_poster


def export_pdf(dest):
    pdf = files(default_poster).joinpath("poster.pdf").read_bytes()
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(pdf)
    elif dest.read_bytes() != pdf:
        raise FileExistsError(dest)


def scale_factor(settings):
    setup = config.get_validation_setup(None)
    width = float(settings["grid_width_mm"] or 0)
    height = settings.get("grid_height_mm")
    if not np.isfinite(width) or width <= 0 or not 0 < settings["distance_mm"] < np.inf:
        raise ValueError("Đo bề ngang lưới marker và đặt grid_width_mm hoặc --width-mm.")
    scale = width / (10 * setup["gridCols"])
    if height is not None and not abs(height / (10 * scale * setup["gridRows"]) - 1) <= 0.02:
        raise ValueError("Tỷ lệ ngang/dọc lệch quá 2%. Kiểm tra kích thước và zoom.")
    return scale


def build_poster(folder, settings):
    scale = scale_factor(settings)
    folder.mkdir()
    setup = config.get_validation_setup(None)
    template = files(default_poster).joinpath("validationSetup.txt").read_text(encoding="utf8")
    values = {key: setup[key] * scale for key in ["markerSide", "gridCols", "gridRows", "targetDiameter"]}
    values["distance"] = settings["distance_mm"] / 10
    for key, value in values.items():
        template = re.sub(rf"(?m)^{key}\s*=\s*\S+", f"{key} = {value:.12g}", template)
    (folder / "validationSetup.txt").write_text(template, encoding="utf8")
    for key, load in [("markerPosFile", config.get_markers), ("targetPosFile", config.get_targets)]:
        points = load(None).copy()
        points[["x", "y"]] *= scale
        points.to_csv(folder / setup[key])
    plane = Plane(folder)
    return {int(i): np.asarray(target.center, float) for i, target in plane.targets.items()}


def check_markers(images, settings):
    setup = config.get_validation_setup(None)
    params = cv2.aruco.DetectorParameters()
    params.markerBorderBits = setup["markerBorderBits"]
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(setup["arucoDictionary"]), params
    )
    expected = set(config.get_markers(None).index)
    counts = []
    for image in images:
        _, ids, _ = detector.detectMarkers(image)
        counts.append(len(expected.intersection(ids.ravel())) if ids is not None else 0)
    enough = np.mean(np.array(counts) >= setup["minNumMarkers"])
    print(f"Marker đúng ID, trung vị {np.median(counts):g}, đủ tối thiểu ở {enough:.0%} frame.")
    if enough == 0:
        raise ValueError("Không đủ marker. Phóng to poster hoặc đổi khoảng cách, ánh sáng.")
    if enough < 0.95 or np.median(counts) < settings["warn_min_markers"]:
        print("CẢNH BÁO: poster nhỏ, mờ hoặc bị che. Nên kiểm tra lại trước khi thu.")
    return counts
