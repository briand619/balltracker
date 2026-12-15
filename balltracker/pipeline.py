"""End-to-end video processing: calibrate -> detect -> track -> game events."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .calibration import TableCalibration, auto_calibrate
from .detection import BallDetector
from .game import NineBallGame
from .geometry import TableGeometry
from .identify import BALLS
from .tracker import BallTracker, TrackerConfig


@dataclass
class AnalysisResult:
    video: str
    fps: float
    frames: int
    corners: list[list[float]]
    events: list[dict] = field(default_factory=list)

    @property
    def pockets(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "pocket"]

    @property
    def shots(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "shot"]

    def summary(self) -> dict:
        potted: list[int] = []
        for e in self.events:
            if e["type"] == "pocket":
                potted.append(e["ball"])
            elif e["type"] == "respot" and e["ball"] in potted:
                potted.remove(e["ball"])
        return {
            "balls_pocketed": [e["ball"] for e in self.pockets],
            "currently_off_table": sorted(potted),
            "shots": len(self.shots),
            "fouls": sum(1 for s in self.shots if s["fouls"]),
            "rack_won": any(s["rack_won"] for s in self.shots),
        }

    def to_dict(self) -> dict:
        return {
            "video": self.video,
            "fps": self.fps,
            "frames": self.frames,
            "table_corners": self.corners,
            "summary": self.summary(),
            "events": self.events,
        }


def _ball_color(n: int) -> tuple[int, int, int]:
    bgr = BALLS[n].bgr
    return (235, 235, 235) if bgr is None else tuple(int(c) for c in bgr)


class Overlay:
    def __init__(self, calib: TableCalibration, fps: float):
        self.c = calib
        self.fps = fps
        self.banners: list[tuple[int, str, tuple[int, int, int]]] = []  # (until_frame, text, colour)

    def add_events(self, frame: int, events: list[dict]) -> None:
        hold = int(2.5 * self.fps)
        for e in events:
            if e["type"] == "pocket":
                col = (0, 0, 255) if e["ball"] == 0 else (0, 220, 0)
                txt = "SCRATCH! cue ball" if e["ball"] == 0 else f"{e['ball']}-ball"
                self.banners.append((frame + hold, f"{txt} in {e['pocket']} pocket", col))
            elif e["type"] == "respot":
                self.banners.append((frame + hold, f"{e['ball'] or 'cue'}-ball back on table", (0, 200, 255)))
            elif e["type"] == "shot":
                if e["rack_won"]:
                    self.banners.append((frame + 2 * hold, "9 DOWN - RACK WON!", (0, 215, 255)))
                elif e["fouls"]:
                    self.banners.append((frame + hold, f"Shot {e['shot']}: FOUL - {', '.join(e['fouls'])}", (0, 0, 255)))

    def draw(self, img: np.ndarray, frame: int, tracker: BallTracker, game: NineBallGame) -> np.ndarray:
        out = img.copy()
        g = self.c.geometry
        quad = self.c.corners.astype(np.int32)
        cv2.polylines(out, [quad], True, (255, 255, 0), 1, cv2.LINE_AA)
        for name, (px, py) in g.pockets.items():
            ring = [(px + g.pocket_zone_radius(name) * np.cos(a), py + g.pocket_zone_radius(name) * np.sin(a))
                    for a in np.linspace(0, 2 * np.pi, 24)]
            cv2.polylines(out, [self.c.to_camera(np.array(ring)).astype(np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)

        R = g.ball_radius
        for n, p in tracker.visible_positions(frame).items():
            c, e = self.c.to_camera(np.array([p, p + [R, 0]]))
            r = max(4, int(np.hypot(*(e - c)) * 1.4))
            cx, cy = int(c[0]), int(c[1])
            cv2.circle(out, (cx, cy), r, (255, 255, 255), 2, cv2.LINE_AA)
            label = "C" if n == 0 else str(n)
            cv2.putText(out, label, (cx + r, cy - r), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (cx + r, cy - r), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # HUD
        lowest = game.lowest_on_table
        lines = [
            f"t={frame / self.fps:6.2f}s  shot #{len(game.shots) + (1 if game.shot else 0)}"
            + ("  [in motion]" if game.shot else ""),
            "pocketed: " + (", ".join("cue" if b == 0 else str(b) for b in game.potted) or "-"),
            f"lowest ball on table: {lowest if lowest is not None else '-'}",
        ]
        cv2.rectangle(out, (8, 8), (420, 20 + 24 * len(lines)), (0, 0, 0), -1)
        for i, t in enumerate(lines):
            cv2.putText(out, t, (16, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        self.banners = [b for b in self.banners if b[0] >= frame]
        for i, (_, t, col) in enumerate(self.banners[-3:]):
            y = out.shape[0] - 30 - 40 * i
            cv2.putText(out, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(out, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)

        # Mini top-down map
        mw, mh = 240, 120
        sx, sy = mw / g.width, mh / g.height
        mini = np.full((mh + 8, mw + 8, 3), (40, 90, 30), np.uint8)
        for n, p in tracker.visible_positions(frame).items():
            ctr = (int(4 + p[0] * sx), int(4 + p[1] * sy))
            cv2.circle(mini, ctr, max(3, int(R * sx)), _ball_color(n), -1, cv2.LINE_AA)
        H, W = out.shape[:2]
        if H > mh + 20 and W > mw + 20:
            out[H - mh - 18 : H - 10, W - mw - 18 : W - 10] = mini
        return out


def analyze_video(
    path: str | Path,
    out_video: str | Path | None = None,
    corners: np.ndarray | None = None,
    geometry: TableGeometry | None = None,
    cushion_ratio: float = 0.018,
    max_frames: int | None = None,
    debug_dir: str | Path | None = None,
) -> AnalysisResult:
    geometry = geometry or TableGeometry()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, first = cap.read()
    if not ok:
        raise RuntimeError("video has no frames")

    calib = TableCalibration(corners, geometry) if corners is not None else auto_calibrate(first, geometry, cushion_ratio)
    detector = BallDetector.from_reference(geometry, calib.warp(first))
    tracker = BallTracker(geometry, TrackerConfig(fps=fps))
    game = NineBallGame(tracker, fps)
    overlay = Overlay(calib, fps)

    writer = None
    if out_video is not None:
        h, w = first.shape[:2]
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if debug_dir is not None:
        Path(debug_dir).mkdir(parents=True, exist_ok=True)

    result = AnalysisResult(str(path), fps, 0, calib.corners.round(1).tolist())
    frame_idx, img = 0, first
    while True:
        warped = calib.warp(img)
        dets, fg = detector.detect(warped)
        events = game.update(frame_idx, tracker.update(frame_idx, dets))
        result.events.extend(events)
        overlay.add_events(frame_idx, events)
        if writer is not None:
            writer.write(overlay.draw(img, frame_idx, tracker, game))
        if debug_dir is not None and frame_idx == 0:
            cv2.imwrite(str(Path(debug_dir) / "warped_first.png"), warped)
            cv2.imwrite(str(Path(debug_dir) / "foreground_first.png"), fg)
        frame_idx += 1
        if max_frames is not None and frame_idx >= max_frames:
            break
        ok, img = cap.read()
        if not ok:
            break
    result.events.extend(game.flush())
    order = {"pocket": 0, "respot": 1, "shot": 2}
    result.events.sort(key=lambda e: (e["frame"], order.get(e["type"], 9)))
    result.frames = frame_idx
    cap.release()
    if writer is not None:
        writer.release()
    return result
