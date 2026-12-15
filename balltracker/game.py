"""9-ball game layer: shot segmentation, first contact, fouls, rack result."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tracker import BallTracker


@dataclass
class Shot:
    index: int
    start: int
    lowest_ball: int | None
    start_pos: dict[int, np.ndarray]
    end: int | None = None
    pocketed: list[dict] = field(default_factory=list)
    first_contact: int | None = None
    cue_moved_first: bool | None = None
    cue_travel: float = 0.0
    _last_cue: np.ndarray | None = None

    def to_event(self, fps: float, rack_won: bool, fouls: list[str]) -> dict:
        return {
            "type": "shot",
            "shot": self.index,
            "frame": self.start,
            "end_frame": self.end,
            "time": round(self.start / fps, 2),
            "end_time": round((self.end or self.start) / fps, 2),
            "lowest_ball": self.lowest_ball,
            "first_contact": self.first_contact,
            "pocketed": [p["ball"] for p in self.pocketed],
            "fouls": fouls,
            "rack_won": rack_won,
        }


class NineBallGame:
    def __init__(self, tracker: BallTracker, fps: float, still_seconds: float = 0.8):
        self.t = tracker
        self.fps = fps
        R = tracker.g.ball_radius
        self.motion_px = 0.2 * R
        self.contact_px = 0.6 * R
        self.min_cue_travel = 6 * R  # shorter cue-only "shots" are ball-in-hand adjustments
        self.still_frames = max(tracker.cfg.pot_frames + 3, int(round(still_seconds * fps)))
        self.prev: dict[int, np.ndarray] = {}
        self.shot: Shot | None = None
        self.shots: list[dict] = []
        self.last_motion = -1
        self.racks_won = 0
        self.rack_over = False
        self.potted: list[int] = []

    @property
    def lowest_on_table(self) -> int | None:
        balls = [n for n in self.t.on_table() if n != 0]
        return min(balls) if balls else None

    def update(self, frame: int, tracker_events: list[dict]) -> list[dict]:
        out: list[dict] = []
        cur = self.t.visible_positions(frame)
        common = [n for n in cur if n in self.prev]
        moving = [n for n in common if np.hypot(*(cur[n] - self.prev[n])) > self.motion_px]

        if moving:
            self.last_motion = frame
            if self.shot is None:
                start_pos = {n: s.pos.copy() for n, s in self.t.balls.items() if s.status == "on_table"}
                # positions from the previous frame are the true at-rest positions
                start_pos.update({n: p.copy() for n, p in self.prev.items()})
                self.shot = Shot(len(self.shots) + 1, frame, self.lowest_on_table, start_pos)
                self.shot._last_cue = start_pos.get(0)

        for ev in tracker_events:
            if ev["type"] == "pocket":
                self.potted.append(ev["ball"])
                if self.shot is not None:
                    self.shot.pocketed.append(ev)
                else:
                    ev = {**ev, "note": "pocketed outside a detected shot"}
            elif ev["type"] == "respot" and ev["ball"] in self.potted:
                self.potted.remove(ev["ball"])
            out.append({**ev, "time": round(ev["frame"] / self.fps, 2)})

        if self.shot is not None:
            self._track_contact(cur)
            if frame - self.last_motion >= self.still_frames:
                self.shot.end = self.last_motion
                ev = self._finish_shot()
                if ev:
                    out.append(ev)
                self.shot = None

        self.prev = cur
        return out

    def _track_contact(self, cur: dict[int, np.ndarray]) -> None:
        s = self.shot
        if 0 in cur and s._last_cue is not None:
            s.cue_travel += float(np.hypot(*(cur[0] - s._last_cue)))
        if 0 in cur:
            s._last_cue = cur[0]
        if s.first_contact is not None:
            return
        cue_moved = 0 in cur and 0 in s.start_pos and np.hypot(*(cur[0] - s.start_pos[0])) > self.contact_px
        def disp(n: int, p: np.ndarray) -> float:
            return float(np.hypot(*(p - s.start_pos[n])))

        moved = {n: disp(n, p) for n, p in cur.items() if n != 0 and n in s.start_pos}
        if moved and max(moved.values()) > self.contact_px:
            # Impulses travel through touching balls within a frame (e.g. the
            # break), so the far ball may move most. Among every ball that moved
            # at all, the one nearest the cue ball is the one it struck.
            hit = [n for n, d in moved.items() if d > self.motion_px * 1.2]
            ref = cur.get(0, s._last_cue)
            if ref is not None:
                hit.sort(key=lambda n: np.hypot(*(cur[n] - ref)))
            else:
                hit.sort(key=lambda n: -moved[n])
            s.first_contact = hit[0]
            s.cue_moved_first = bool(cue_moved)

    def _finish_shot(self) -> dict | None:
        s = self.shot
        if s.first_contact is None and not s.pocketed and s.cue_travel < self.min_cue_travel:
            return None  # ball-in-hand placement / small adjustment, not a shot
        fouls = []
        pocketed = [p["ball"] for p in s.pocketed]
        if 0 in pocketed:
            fouls.append("scratch")
        if s.first_contact is None:
            fouls.append("no_contact")
        elif s.lowest_ball is not None and s.first_contact != s.lowest_ball:
            fouls.append(f"wrong_ball_first (hit {s.first_contact}, lowest was {s.lowest_ball})")
        rack_won = 9 in pocketed and not fouls
        if rack_won:
            self.racks_won += 1
            self.rack_over = True
        ev = s.to_event(self.fps, rack_won, fouls)
        self.shots.append(ev)
        return ev

    def flush(self) -> list[dict]:
        if self.shot is None:
            return []
        self.shot.end = self.last_motion
        ev = self._finish_shot()
        self.shot = None
        return [ev] if ev else []
