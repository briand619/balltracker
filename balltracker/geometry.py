"""Canonical top-down table geometry.

All tracking happens in a rectified, top-down view of the *playing surface*
(cushion nose to cushion nose). A regulation table is 2:1, and a pool ball is
2.25" on a 100" (9 ft) table, so the ball radius is ~1.125% of the length.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

POCKET_NAMES = (
    "top-left",
    "top-side",
    "top-right",
    "bottom-left",
    "bottom-side",
    "bottom-right",
)


@dataclass(frozen=True)
class TableGeometry:
    width: int = 1000  # playing surface length in canonical px
    height: int = 500
    ball_radius: float = 11.0
    margin: int = 44  # px of rail/pocket area kept around the playing surface when rectifying
    pockets: dict[str, tuple[float, float]] = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.pockets is None:
            w, h = self.width, self.height
            object.__setattr__(
                self,
                "pockets",
                {
                    "top-left": (0.0, 0.0),
                    "top-side": (w / 2, 0.0),
                    "top-right": (float(w), 0.0),
                    "bottom-left": (0.0, float(h)),
                    "bottom-side": (w / 2, float(h)),
                    "bottom-right": (float(w), float(h)),
                },
            )

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def warped_size(self) -> tuple[int, int]:
        """(w, h) of the rectified image: playing surface plus margin on every side."""
        return self.width + 2 * self.margin, self.height + 2 * self.margin

    def on_surface(self, x: float, y: float, slack: float = 0.0) -> bool:
        return -slack <= x <= self.width + slack and -slack <= y <= self.height + slack

    def nearest_pocket(self, x: float, y: float) -> tuple[str, float]:
        best, best_d = "", float("inf")
        for name, (px, py) in self.pockets.items():
            d = float(np.hypot(x - px, y - py))
            if d < best_d:
                best, best_d = name, d
        return best, best_d

    def pocket_zone_radius(self, name: str) -> float:
        """How close (to the pocket centre) a ball must vanish to count as pocketed."""
        return self.ball_radius * (4.5 if "side" not in name else 3.5)

    def in_pocket_zone(self, x: float, y: float) -> str | None:
        name, d = self.nearest_pocket(x, y)
        return name if d <= self.pocket_zone_radius(name) else None
