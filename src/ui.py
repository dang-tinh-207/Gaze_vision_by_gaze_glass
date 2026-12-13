"""Small OpenCV window helpers shared by the interactive tools.

Text drawn with OpenCV must be unaccented: the Hershey fonts have no Vietnamese diacritics.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

# Presentation only (BGR).
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, RED, YELLOW, CYAN, ORANGE = (0, 220, 0), (0, 0, 255), (0, 255, 255), (255, 255, 0), (0, 140, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEY_ENTER = (13, 10)
KEY_ESC = 27
KEY_BACKSPACE = 8
KEY_SPACE = 32


def text(img, s, org, scale=0.6, color=WHITE, thick=1):
    """Text with a dark outline, readable on any background."""
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, s, org, FONT, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def lines(img, rows, org=(10, 25), scale=0.6, color=WHITE, step=None):
    step = step or int(32 * scale + 6)
    for i, s in enumerate(rows):
        text(img, s, (org[0], org[1] + i * step), scale, color)


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def fit_width(img, max_w):
    """Downscale to at most max_w wide; returns (image, scale)."""
    if not max_w or img.shape[1] <= max_w:
        return img, 1.0
    s = float(max_w) / img.shape[1]
    return cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s)))), s


def hstack(images, height=None):
    """Side by side at a common height (the first image's by default)."""
    images = [to_bgr(i) for i in images if i is not None]
    h = height or images[0].shape[0]
    out = [i if i.shape[0] == h else cv2.resize(i, (int(round(i.shape[1] * h / i.shape[0])), h)) for i in images]
    return np.hstack(out)


def draw_cross(img, p, color, size=10, thick=2):
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.line(img, (x - size, y), (x + size, y), color, thick, cv2.LINE_AA)
    cv2.line(img, (x, y - size), (x, y + size), color, thick, cv2.LINE_AA)


class Pacer:
    """Call due() in a loop: True at most `fps` times per second."""

    def __init__(self, fps):
        self.period = 1.0 / float(fps) if fps else 0.0
        self.next = 0.0

    def due(self) -> bool:
        now = time.perf_counter()
        if now >= self.next:
            self.next = now + self.period
            return True
        return False


def key(wait_ms=1) -> int:
    """cv2.waitKeyEx; -1 when no key. Letters are folded to lower case."""
    k = cv2.waitKeyEx(max(1, int(wait_ms)))
    if k == -1:
        return -1
    if 0 <= k < 256 and chr(k).isalpha():
        return ord(chr(k).lower())
    return k


def window_closed(name) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True
