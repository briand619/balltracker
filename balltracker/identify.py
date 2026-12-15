"""Appearance model for the ten balls used in 9-ball (cue + 1..9)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detection import Detection


@dataclass(frozen=True)
class BallSpec:
    number: int
    name: str
    bgr: tuple[int, int, int] | None  # main colour (None for cue)
    white: float  # expected white fraction of the visible face
    black: float
    colored: float
    stripe: bool = False

    @property
    def lab(self) -> np.ndarray | None:
        if self.bgr is None:
            return None
        return cv2.cvtColor(np.uint8([[self.bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


# Typical ball colours (BGR). Adjust for your ball set / lighting if needed.
BALLS: dict[int, BallSpec] = {
    0: BallSpec(0, "cue", None, 0.90, 0.0, 0.02),
    1: BallSpec(1, "1 yellow", (0, 200, 245), 0.08, 0.0, 0.88),
    2: BallSpec(2, "2 blue", (170, 60, 20), 0.08, 0.02, 0.85),
    3: BallSpec(3, "3 red", (30, 30, 210), 0.08, 0.0, 0.88),
    4: BallSpec(4, "4 purple", (120, 35, 90), 0.08, 0.05, 0.82),
    5: BallSpec(5, "5 orange", (20, 120, 250), 0.08, 0.0, 0.88),
    6: BallSpec(6, "6 green", (50, 100, 10), 0.08, 0.05, 0.82),
    7: BallSpec(7, "7 maroon", (30, 30, 120), 0.08, 0.15, 0.75),
    8: BallSpec(8, "8 black", (25, 25, 25), 0.06, 0.88, 0.04),
    9: BallSpec(9, "9 stripe", (0, 200, 245), 0.40, 0.0, 0.55, stripe=True),
}

_LABS = {n: s.lab for n, s in BALLS.items()}


def appearance_cost(det: Detection, number: int) -> float:
    """Lower is better. ~0 = perfect match, >2.5 = implausible."""
    s = BALLS[number]
    cost = 2.5 * abs(det.white_frac - s.white)
    cost += 2.5 * abs(det.black_frac - s.black)
    cost += 1.5 * abs(det.color_frac - s.colored)
    ref = _LABS[number]
    if ref is not None and number != 8:
        if det.color_lab is None:
            cost += 1.5
        else:
            # Weight chroma over lightness (lighting changes L most).
            d = det.color_lab - ref
            de = float(np.sqrt(0.3 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))
            cost += min(de / 20.0, 3.0)
    return cost
