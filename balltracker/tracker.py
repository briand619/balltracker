"""Identity tracking by ball number, and pocket / respot event detection.

Because every ball in 9-ball is unique, we skip generic multi-object tracking
and directly assign detections to ball numbers each frame (Hungarian
assignment over appearance + motion cost).

A ball is declared *pocketed* when it has been on the table, was moving, and
then disappeared inside a pocket zone for `pot_frames` consecutive frames.
Disappearing anywhere else (player's arm, cue) is treated as occlusion.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import Detection
from .geometry import TableGeometry
from .identify import BALLS, appearance_cost

UNSEEN, ON_TABLE, POTTED = "unseen", "on_table", "potted"
_BIG = 1e6


@dataclass
class BallState:
    number: int
    status: str = UNSEEN
    pos: np.ndarray | None = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_seen: int = -1
    streak: int = 0  # consecutive frames seen while unseen/potted (confirmation)
    history: deque = field(default_factory=lambda: deque(maxlen=20))  # (frame, x, y)


@dataclass
class TrackerConfig:
    fps: float = 30.0
    pot_seconds: float = 0.35  # missing this long near a pocket -> pocketed
    confirm_frames: int = 4  # frames to confirm a newly seen ball
    respot_seconds: float = 0.5  # potted ball seen this long -> back on table
    gate: float = 3.0  # max total assignment cost

    @property
    def pot_frames(self) -> int:
        return max(3, int(round(self.pot_seconds * self.fps)))

    @property
    def respot_frames(self) -> int:
        return max(3, int(round(self.respot_seconds * self.fps)))


class BallTracker:
    def __init__(self, geometry: TableGeometry, config: TrackerConfig | None = None, balls: tuple[int, ...] = tuple(range(10))):
        self.g = geometry
        self.cfg = config or TrackerConfig()
        self.balls = {n: BallState(n) for n in balls}
        self.max_step = 0.12 * geometry.width  # max plausible travel per frame (px)

    # ------------------------------------------------------------------ helpers
    def _predict(self, s: BallState, frame: int) -> np.ndarray:
        gap = min(frame - s.last_seen, 5)
        return s.pos + s.vel * gap

    def _cost(self, det: Detection, s: BallState, frame: int) -> float:
        cost = appearance_cost(det, s.number)
        R = self.g.ball_radius
        if s.status == ON_TABLE:
            gap = frame - s.last_seen
            d = float(np.hypot(*(np.array([det.x, det.y]) - self._predict(s, frame))))
            if d > self.max_step * gap + 3 * R:
                return _BIG
            cost += 0.6 * min(d / (3 * R), 2.5)
        elif s.status == UNSEEN:
            cost += 0.3
        else:  # potted: needs a clearly better match to come back
            cost += 0.8
        return cost if cost <= self.cfg.gate else _BIG

    def _moved_recently(self, s: BallState) -> bool:
        if len(s.history) < 2:
            return False
        pts = np.array([(x, y) for f, x, y in s.history if s.last_seen - f <= 15])
        if len(pts) < 2:
            return False
        return float(np.max(np.hypot(*(pts - pts[-1]).T))) > 0.5 * self.g.ball_radius

    # --------------------------------------------------------------------- main
    def update(self, frame: int, dets: list[Detection]) -> list[dict]:
        events: list[dict] = []
        states = list(self.balls.values())
        matched: dict[int, Detection] = {}
        # Stage 1: balls believed on the table (or not yet seen).
        # Stage 2: leftover detections vs pocketed balls. A pocketed ball only
        # comes back if there is an extra ball on the table that nothing explains.
        remaining = list(dets)
        for group in (
            [s for s in states if s.status != POTTED],
            [s for s in states if s.status == POTTED],
        ):
            if not remaining or not group:
                continue
            C = np.array([[self._cost(d, s, frame) for s in group] for d in remaining])
            rows, cols = linear_sum_assignment(C)
            used = set()
            for r, c in zip(rows, cols):
                if C[r, c] < _BIG:
                    matched[group[c].number] = remaining[r]
                    used.add(r)
            remaining = [d for i, d in enumerate(remaining) if i not in used]

        for s in states:
            d = matched.get(s.number)
            if d is not None:
                p = np.array([d.x, d.y])
                if s.status == ON_TABLE:
                    gap = max(frame - s.last_seen, 1)
                    v = (p - s.pos) / gap
                    s.vel = 0.5 * s.vel + 0.5 * v if gap == 1 else v
                    s.pos, s.last_seen = p, frame
                    s.history.append((frame, d.x, d.y))
                elif s.status == UNSEEN:
                    s.streak += 1
                    s.pos, s.last_seen = p, frame
                    s.history.append((frame, d.x, d.y))
                    if s.streak >= self.cfg.confirm_frames:
                        s.status, s.streak = ON_TABLE, 0
                        s.vel = np.zeros(2)
                else:  # POTTED
                    s.streak += 1
                    if s.streak >= self.cfg.respot_frames:
                        s.status, s.streak = ON_TABLE, 0
                        s.pos, s.vel, s.last_seen = p, np.zeros(2), frame
                        s.history.clear()
                        s.history.append((frame, d.x, d.y))
                        events.append(
                            {"type": "respot", "frame": frame - self.cfg.respot_frames + 1, "ball": s.number,
                             "x": round(d.x, 1), "y": round(d.y, 1)}
                        )
                continue

            # Not matched this frame.
            if s.status != ON_TABLE:
                s.streak = 0
                continue
            missing = frame - s.last_seen
            if missing == self.cfg.pot_frames:
                pocket = self.g.in_pocket_zone(*s.pos)
                if pocket and self._moved_recently(s):
                    s.status = POTTED
                    s.vel = np.zeros(2)
                    events.append(
                        {"type": "pocket", "frame": s.last_seen + 1, "ball": s.number, "pocket": pocket}
                    )
        return events

    # ------------------------------------------------------------------- views
    def on_table(self) -> list[int]:
        return [n for n, s in self.balls.items() if s.status == ON_TABLE]

    def visible_positions(self, frame: int) -> dict[int, np.ndarray]:
        return {n: s.pos for n, s in self.balls.items() if s.status == ON_TABLE and s.last_seen == frame}

    def label(self, n: int) -> str:
        return BALLS[n].name
