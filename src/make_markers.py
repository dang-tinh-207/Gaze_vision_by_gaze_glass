"""Printable A4 pages (PNG, with the DPI written into the file):

    markers/dish_tags.png     aoi.mode hybrid: the tags of hybrid.dish_tags, each once with its dish name
    markers/tray_tags.png     aoi.mode tray: the tray tags (ids of aruco.tray_tags), cut lines, ids
    markers/calib_card.png    the gaze calibration card (aruco.calib_marker_id) with a centre dot
    markers/checkerboard.png  the checkerboard for calib_intrinsics.py (landscape)

Every page carries a ruler of markers.ruler_mm. Print at "Actual size" / 100 % (not "Fit to
page"), check the ruler, then MEASURE the printed tag and square sizes and put them into
aruco.tag_size_mm and checkerboard.square_mm. The sizes below are only what is asked of the printer.
The size of the dish tags does not matter to the program: nothing to measure there.

    python -m src.make_markers
"""
from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

from .aoi import aoi_mode, aruco_dictionary, dish_tag_names, tag_copies
from .config import ConfigError, apply_runtime, load_config, output_dir, require

MM_PER_INCH = 25.4
# ArUco needs a white quiet zone around the black square: one marker module at least. Here: 1/4 of the tag.
QUIET_FRACTION = 0.25
TEXT = (0, 0, 0)


def write_png_dpi(path: Path, img: np.ndarray, dpi: float) -> None:
    """PNG with a pHYs chunk, so printing at 100 % gives the intended size."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"không mã hoá được {path}")
    data = buf.tobytes()
    ppm = int(round(dpi / MM_PER_INCH * 1000))
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    ihdr_end = 8 + 4 + 4 + 13 + 4               # signature + IHDR (length, type, data, crc)
    Path(path).write_bytes(data[:ihdr_end] + chunk + data[ihdr_end:])


class Page:
    def __init__(self, size_mm, dpi):
        self.dpi = float(dpi)
        self.w_mm, self.h_mm = float(size_mm[0]), float(size_mm[1])
        self.img = np.full((self.px(self.h_mm), self.px(self.w_mm)), 255, np.uint8)

    def px(self, mm) -> int:
        return int(round(float(mm) / MM_PER_INCH * self.dpi))

    def text(self, s, x_mm, y_mm, height_mm=4.0, thick_mm=0.35):
        scale = self.px(height_mm) / 22.0          # Hershey simplex: cap height ≈ 22 px at scale 1
        cv2.putText(self.img, s, (self.px(x_mm), self.px(y_mm)), cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT,
                    max(1, self.px(thick_mm)), cv2.LINE_AA)

    def paste(self, sub: np.ndarray, x_mm, y_mm):
        x, y = self.px(x_mm), self.px(y_mm)
        self.img[y:y + sub.shape[0], x:x + sub.shape[1]] = sub

    def ruler(self, length_mm, x_mm, y_mm):
        x0, y0, x1 = self.px(x_mm), self.px(y_mm), self.px(x_mm + length_mm)
        t = max(1, self.px(0.3))
        cv2.line(self.img, (x0, y0), (x1, y0), 0, t)
        for k in range(int(length_mm) + 1):
            h = self.px(4 if k % 10 == 0 else (2.5 if k % 5 == 0 else 1.5))
            x = self.px(x_mm + k)
            cv2.line(self.img, (x, y0), (x, y0 - h), 0, t)
        self.text(f"{length_mm:g} mm: do thuoc nay sau khi in de kiem tra ti le (phai dung {length_mm:g} mm)",
                  x_mm, y_mm + 6, 3.2)

    def dashed_rect(self, x_mm, y_mm, w_mm, h_mm, dash_mm=3.0):
        pts = [(x_mm, y_mm), (x_mm + w_mm, y_mm), (x_mm + w_mm, y_mm + h_mm), (x_mm, y_mm + h_mm)]
        for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
            n = max(1, int(np.hypot(bx - ax, by - ay) / dash_mm))
            for i in range(0, n, 2):
                p = (self.px(ax + (bx - ax) * i / n), self.px(ay + (by - ay) * i / n))
                q = (self.px(ax + (bx - ax) * min(n, i + 1) / n), self.px(ay + (by - ay) * min(n, i + 1) / n))
                cv2.line(self.img, p, q, 160, 1)


def marker_image(dictionary, marker_id: int, side_px: int) -> np.ndarray:
    return cv2.aruco.generateImageMarker(dictionary, int(marker_id), int(side_px), borderBits=1)


def tray_tags_page(cfg) -> Page:
    copies = tag_copies(cfg)                     # an id glued at several places is printed that many times
    return _tags_page(cfg, [(i, f"ID {i}") for i in sorted(copies) for _ in range(copies[i])],
                      (f"Tag khay ({cfg['aruco']['dictionary']}): canh phan den = {cfg['markers']['tag_print_mm']:g} mm "
                       "neu in dung ti le.",
                       "Cat theo net dut, dan phang len khay, mep tren cua tag quay ve phia xa.",
                       "Do lai canh phan den -> aruco.tag_size_mm; vi tri tag: python -m src.calib_tray."))


def dish_tags_page(cfg) -> Page:
    return _tags_page(cfg, [(i, f"DIA {n} - ID {i}") for i, n in sorted(dish_tag_names(cfg).items())],
                      (f"Tag dia ({cfg['aruco']['dictionary']}): moi dia DUNG 1 tag. Khong can do kich thuoc.",
                       "Cat theo net dut (giu vien trang), dan phang o VANH dia hoac mep ngoai dia.",
                       "Huong xoay tag tuy y. Khong dan giua long dia."))


def _tags_page(cfg, tags, header) -> Page:
    m, a = cfg["markers"], cfg["aruco"]
    page = Page(m["page_mm"], m["dpi"])
    d = aruco_dictionary(a["dictionary"])
    tag = float(m["tag_print_mm"])
    cell = tag * (1 + 2 * QUIET_FRACTION) + 12          # tag + quiet zone + room for the label
    cols = max(1, int((page.w_mm - 20) // cell))
    rows = max(1, int((page.h_mm - 45) // cell))
    if len(tags) > cols * rows:
        raise ConfigError(f"{len(tags)} tag cỡ {tag} mm không vừa một trang; giảm markers.tag_print_mm")
    for i, s in enumerate(header):
        page.text(s, 10, 10 + 5.5 * i, 3.2)
    for k, (tid, label) in enumerate(tags):
        r, c = divmod(k, cols)
        x0, y0 = 10 + c * cell, 30 + r * cell
        q = tag * QUIET_FRACTION
        page.dashed_rect(x0, y0, tag + 2 * q, tag + 2 * q + 8)
        page.paste(marker_image(d, tid, page.px(tag)), x0 + q, y0 + q)
        page.text(label, x0 + q, y0 + tag + 2 * q + 5, 3.5)
    page.ruler(float(m["ruler_mm"]), 10, page.h_mm - 15)
    return page


def calib_card_page(cfg) -> Page:
    m, a = cfg["markers"], cfg["aruco"]
    page = Page(m["page_mm"], m["dpi"])
    d = aruco_dictionary(a["dictionary"])
    tag = float(m["calib_card_mm"])
    x0, y0 = (page.w_mm - tag) / 2, 60.0
    img = cv2.cvtColor(marker_image(d, int(a["calib_marker_id"]), page.px(tag)), cv2.COLOR_GRAY2BGR)
    # The centre of a 4x4 tag is a corner shared by four bit cells. A dot of diameter 0.2 cell stays inside
    # the margins OpenCV ignores when it reads the bits (perspectiveRemoveIgnoredMarginPerCell = 0.13).
    cells = d.markerSize + 2
    r = max(1, int(round(0.1 * img.shape[0] / cells)))
    c = img.shape[0] // 2
    cv2.circle(img, (c, c), r, (0, 0, 255), -1, cv2.LINE_AA)
    color_page = cv2.cvtColor(page.img, cv2.COLOR_GRAY2BGR)
    x, y = page.px(x0), page.px(y0)
    color_page[y:y + img.shape[0], x:x + img.shape[1]] = img
    # tick marks pointing at the centre, outside the quiet zone
    q, L = tag * 0.35, 8.0
    cx, cy = x0 + tag / 2, y0 + tag / 2
    for (ax, ay), (bx, by) in (((cx, y0 - q - L), (cx, y0 - q)), ((cx, y0 + tag + q), (cx, y0 + tag + q + L)),
                               ((x0 - q - L, cy), (x0 - q, cy)), ((x0 + tag + q, cy), (x0 + tag + q + L, cy))):
        cv2.line(color_page, (page.px(ax), page.px(ay)), (page.px(bx), page.px(by)), (0, 0, 255), page.px(0.6))
    page.img = color_page
    page.text(f"The calibration diem nhin: tag ID {a['calib_marker_id']}, {tag:g} mm. Dan len bia cung.", 10, 12, 3.5)
    page.text("Khi calibrate: cam the, nhin vao CHAM DO o tam tag.", 10, 18, 3.2)
    page.text("Giu trang trang quanh tag (khong cat sat mep den).", 10, 24, 3.2)
    page.ruler(float(m["ruler_mm"]), 10, page.h_mm - 15)
    return page


def checkerboard_page(cfg) -> Page:
    m = cfg["markers"]
    cols, rows = (int(v) for v in cfg["checkerboard"]["inner_corners"])
    sq = float(m["checker_square_print_mm"])
    portrait = [float(v) for v in m["page_mm"]]
    page = Page((portrait[1], portrait[0]), m["dpi"])            # landscape
    bw, bh = (cols + 1) * sq, (rows + 1) * sq
    if bw > page.w_mm - 20 or bh > page.h_mm - 35:
        raise ConfigError(f"bàn cờ {(cols + 1)}x{(rows + 1)} ô x {sq} mm không vừa trang; giảm markers.checker_square_print_mm")
    x0, y0 = (page.w_mm - bw) / 2, 18.0
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                cv2.rectangle(page.img, (page.px(x0 + c * sq), page.px(y0 + r * sq)),
                              (page.px(x0 + (c + 1) * sq) - 1, page.px(y0 + (r + 1) * sq) - 1), 0, -1)
    page.text(f"Ban co {cols}x{rows} goc trong, o {sq:g} mm khi in dung ti le. Dan phang len bia cung. "
              f"Do lai canh o -> checkerboard.square_mm", 10, 10, 3.2)
    page.ruler(float(m["ruler_mm"]), 10, page.h_mm - 8)
    return page


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tạo trang A4 để in: tag đĩa/khay, thẻ calibration, bàn cờ")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    apply_runtime(cfg)
    out = output_dir(cfg, key="markers_dir")
    try:
        dpi = float(require(cfg["markers"], "dpi", "markers"))
        tags = ("dish_tags", dish_tags_page) if aoi_mode(cfg) == "hybrid" else ("tray_tags", tray_tags_page)
        for name, fn in (tags, ("calib_card", calib_card_page),
                         ("checkerboard", checkerboard_page)):
            p = out / f"{name}.png"
            write_png_dpi(p, fn(cfg).img, dpi)
            print(f"→ {p}")
    except ConfigError as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1
    print("In ở chế độ 'Actual size' / 100%." + (" Tag đĩa không cần đo." if aoi_mode(cfg) == "hybrid" else
          " Đo lại thước trên trang, sau đó đo cạnh tag và cạnh ô rồi điền config.yaml."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
