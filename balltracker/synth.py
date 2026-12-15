"""Synthetic 9-ball video generator with ground truth.

Simulates a simple 2D physics game (friction, elastic collisions, cushions,
pockets) with an auto-player that aims ghost-ball shots at the lowest ball, and
renders it through a perspective camera with shading, rolling number spots /
stripes, shadows, sensor noise and an occasional arm reaching over the table.
Used to test the pipeline end-to-end without real footage.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import TableGeometry
from .identify import BALLS

FELT = (40, 115, 25)  # BGR
CUSHION = (35, 100, 22)
RAIL = (30, 55, 95)
SKIN = (120, 160, 210)


@dataclass
class SimBall:
    n: int
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    alive: bool = True
    orient: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # spot / stripe axis


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * np.dot(axis, v) * (1 - np.cos(angle))


class Table:
    def __init__(self, g: TableGeometry, rng: np.random.Generator):
        self.g = g
        self.rng = rng
        R = g.ball_radius
        self.decel = 0.25  # px / frame^2
        self.pocket_centers = {
            "top-left": (-0.6 * R, -0.6 * R, 1.9 * R),
            "top-side": (g.width / 2, -1.3 * R, 1.7 * R),
            "top-right": (g.width + 0.6 * R, -0.6 * R, 1.9 * R),
            "bottom-left": (-0.6 * R, g.height + 0.6 * R, 1.9 * R),
            "bottom-side": (g.width / 2, g.height + 1.3 * R, 1.7 * R),
            "bottom-right": (g.width + 0.6 * R, g.height + 0.6 * R, 1.9 * R),
        }
        self.balls: dict[int, SimBall] = {}

    # ----------------------------------------------------------------- setup
    def rack(self) -> None:
        g, R = self.g, self.g.ball_radius
        foot = np.array([0.75 * g.width, g.height / 2])
        dx, dy = np.sqrt(3) * (R + 0.2), 2 * R + 0.4
        rows = [1, 2, 3, 2, 1]
        spots = []
        for i, k in enumerate(rows):
            for j in range(k):
                spots.append(foot + [i * dx, (j - (k - 1) / 2) * dy])
        others = [2, 3, 4, 5, 6, 7, 8]
        self.rng.shuffle(others)
        order = [1] + others[:3] + [9] + others[3:]  # 1 at apex, 9 in the middle
        for n, p in zip(order, spots):
            self.balls[n] = SimBall(n, p + self.rng.normal(0, 0.15, 2), orient=self._rand_orient())
        self.balls[0] = SimBall(0, np.array([0.25 * g.width, g.height / 2 + self.rng.uniform(-60, 60)]))

    def _rand_orient(self) -> np.ndarray:
        v = self.rng.normal(size=3)
        v[2] = abs(v[2]) + 0.3
        return v / np.linalg.norm(v)

    def free_spot(self, p: np.ndarray) -> np.ndarray:
        R = self.g.ball_radius
        p = p.astype(float).copy()
        for _ in range(50):
            if all(np.hypot(*(b.pos - p)) > 2.2 * R for b in self.balls.values() if b.alive):
                return p
            p[0] += 2.5 * R
        return p

    # --------------------------------------------------------------- physics
    def moving(self) -> bool:
        return any(b.alive and np.hypot(*b.vel) > 1e-3 for b in self.balls.values())

    def step(self, substeps: int = 8) -> tuple[list[tuple[int, str]], list[tuple[int, int]]]:
        """Advance one frame. Returns (pocketed [(ball, pocket)], collisions [(a, b)])."""
        g, R = self.g, self.g.ball_radius
        W, H = g.width, g.height
        pocketed, collisions = [], []
        live = [b for b in self.balls.values() if b.alive]
        dt = 1.0 / substeps
        for _ in range(substeps):
            for b in live:
                if not b.alive:
                    continue
                sp = np.hypot(*b.vel)
                if sp > 0:
                    new_sp = max(0.0, sp - self.decel * dt)
                    b.vel *= new_sp / sp
                    step = b.vel * dt
                    b.pos = b.pos + step
                    dist = np.hypot(*step)
                    if dist > 0 and b.n != 0:
                        axis = np.array([-step[1], step[0], 0.0])
                        b.orient = _rotate(b.orient, axis, dist / R)
                x, y = b.pos
                for name, (px, py, pr) in self.pocket_centers.items():
                    if np.hypot(x - px, y - py) < pr:
                        b.alive, b.vel = False, np.zeros(2)
                        pocketed.append((b.n, name))
                        break
                if not b.alive:
                    continue
                in_corner = (x < 2.5 * R or x > W - 2.5 * R) and (y < 2.5 * R or y > H - 2.5 * R)
                in_side = abs(x - W / 2) < 1.7 * R
                lim = 1.6 * R  # how deep into a pocket mouth a ball may go before hitting a jaw
                xlo, xhi = (-lim, W + lim) if in_corner else (R, W - R)
                ylo, yhi = (-lim, H + lim) if (in_corner or in_side) else (R, H - R)
                if b.pos[0] < xlo:
                    b.pos[0], b.vel[0] = xlo, abs(b.vel[0]) * 0.8
                elif b.pos[0] > xhi:
                    b.pos[0], b.vel[0] = xhi, -abs(b.vel[0]) * 0.8
                if b.pos[1] < ylo:
                    b.pos[1], b.vel[1] = ylo, abs(b.vel[1]) * 0.8
                elif b.pos[1] > yhi:
                    b.pos[1], b.vel[1] = yhi, -abs(b.vel[1]) * 0.8
            live = [b for b in live if b.alive]
            for i in range(len(live)):
                for j in range(i + 1, len(live)):
                    a, c = live[i], live[j]
                    d = c.pos - a.pos
                    dist = np.hypot(*d)
                    if 0 < dist < 2 * R:
                        nrm = d / dist
                        rel = np.dot(a.vel - c.vel, nrm)
                        if rel > 0:
                            imp = 0.97 * rel
                            a.vel = a.vel - imp * nrm
                            c.vel = c.vel + imp * nrm
                            collisions.append((a.n, c.n))
                        overlap = 2 * R - dist
                        a.pos = a.pos - nrm * overlap / 2
                        c.pos = c.pos + nrm * overlap / 2
        return pocketed, collisions

    # -------------------------------------------------------------- auto-play
    def plan_shot(self, target: int, power: float = 1.0) -> np.ndarray:
        """Ghost-ball aim at `target` into the easiest pocket. Returns cue velocity."""
        g, R = self.g, self.g.ball_radius
        cue, obj = self.balls[0].pos, self.balls[target].pos
        best = None
        for name, (px, py, _) in self.pocket_centers.items():
            pk = np.array([px, py])
            # aim slightly inside the pocket centre
            to_p = pk - obj
            d2 = np.hypot(*to_p)
            u = to_p / d2
            ghost = obj - 2 * R * u
            to_g = ghost - cue
            d1 = np.hypot(*to_g)
            if d1 < 1e-6:
                continue
            cut = np.arccos(np.clip(np.dot(to_g / d1, u), -1, 1))
            if cut > np.radians(65):
                continue
            # crude blocker check along both legs
            if self._blocked(cue, ghost, {0, target}) or self._blocked(obj, pk, {0, target}):
                continue
            score = cut * 2 + (d1 + d2) / g.width
            if best is None or score < best[0]:
                best = (score, to_g / d1, d1, d2, cut)
        if best is None:  # no pot available: just hit it full
            d = obj - cue
            return d / np.hypot(*d) * 18 * power
        _, dirn, d1, d2, cut = best
        v_obj = np.sqrt(2 * self.decel * (d2 + 4 * R)) * 1.25
        v_contact = v_obj / max(np.cos(cut), 0.3)
        v0 = np.sqrt(v_contact**2 + 2 * self.decel * d1)
        return dirn * min(v0 * power, 32.0)

    def _blocked(self, a: np.ndarray, b: np.ndarray, ignore: set[int]) -> bool:
        R = self.g.ball_radius
        ab = b - a
        L = np.hypot(*ab)
        if L < 1e-6:
            return False
        u = ab / L
        for bl in self.balls.values():
            if not bl.alive or bl.n in ignore:
                continue
            t = np.dot(bl.pos - a, u)
            if 0 < t < L and abs(u[0] * (bl.pos[1] - a[1]) - u[1] * (bl.pos[0] - a[0])) < 2 * R:
                return True
        return False


class Renderer:
    def __init__(self, g: TableGeometry, cam_size=(1280, 720), cushion_ratio=0.018, rng=None):
        self.g = g
        self.rng = rng or np.random.default_rng(0)
        cv2.setRNGSeed(int(self.rng.integers(1 << 30)))
        R = g.ball_radius
        self.cush = int(round(cushion_ratio * g.width))
        self.rail = int(round(4 * R))
        self.m = self.cush + self.rail
        W, H = g.width + 2 * self.m, g.height + 2 * self.m
        self.world_size = (W, H)
        self.cam_size = cam_size
        cw, ch = cam_size
        world_q = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        cam_q = np.float32([[0.12 * cw, 0.12 * ch], [0.88 * cw, 0.12 * ch], [0.97 * cw, 0.93 * ch], [0.03 * cw, 0.93 * ch]])
        self.Hw2c = cv2.getPerspectiveTransform(world_q, cam_q)
        self.background = self._draw_static()
        self._yy, self._xx = np.mgrid[-int(R) - 1 : int(R) + 2, -int(R) - 1 : int(R) + 2].astype(np.float32)

    @property
    def playing_corners_camera(self) -> np.ndarray:
        m, g = self.m, self.g
        pts = np.float32([[m, m], [m + g.width, m], [m + g.width, m + g.height], [m, m + g.height]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hw2c).reshape(4, 2)

    def _w(self, x: float, y: float) -> tuple[int, int]:
        return int(round(x + self.m)), int(round(y + self.m))

    def _draw_static(self) -> np.ndarray:
        W, H = self.world_size
        img = np.full((H, W, 3), RAIL, np.uint8)
        # wood grain-ish noise
        img = cv2.add(img, (self.rng.normal(0, 6, (H, W, 1)).repeat(3, 2)).clip(0, 255).astype(np.uint8))
        r = self.rail
        cv2.rectangle(img, (r, r), (W - r - 1, H - r - 1), CUSHION, -1)
        m = self.m
        cv2.rectangle(img, (m, m), (m + self.g.width - 1, m + self.g.height - 1), FELT, -1)
        # subtle lighting falloff on the cloth
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        fall = 1.0 - 0.12 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        img = (img.astype(np.float32) * fall[..., None]).clip(0, 255).astype(np.uint8)
        R = self.g.ball_radius
        for name, (px, py) in self.g.pockets.items():
            off = 0.6 * R if "side" not in name else 1.3 * R
            ox = np.sign(px - self.g.width / 2) * (0.6 * R) if "side" not in name else 0
            oy = np.sign(py - self.g.height / 2) * off
            cv2.circle(img, self._w(px + ox, py + oy), int(1.9 * R if "side" not in name else 1.7 * R), (12, 12, 12), -1, cv2.LINE_AA)
        # diamonds
        for i in range(1, 8):
            if i == 4:
                continue
            x = self.m + self.g.width * i / 8
            for y in (r // 2, H - r // 2):
                cv2.circle(img, (int(x), y), 3, (220, 230, 235), -1, cv2.LINE_AA)
        return img

    def _ball_patch(self, b: SimBall) -> tuple[np.ndarray, np.ndarray]:
        R = self.g.ball_radius
        xx, yy = self._xx, self._yy
        rr = xx**2 + yy**2
        z = np.sqrt(np.clip(R * R - rr, 0, None))
        n = np.stack([xx, yy, z], -1) / R
        spec = BALLS[b.n]
        base = np.array(spec.bgr if spec.bgr is not None else (235, 235, 235), np.float32)
        col = np.broadcast_to(base, n.shape).copy()
        white = np.array([238, 238, 238], np.float32)
        if spec.stripe:
            col[np.abs(n @ b.orient) > 0.55] = white
        elif b.n != 0:
            col[n @ b.orient > 0.93] = white
        light = np.array([-0.35, -0.35, 0.87])
        lam = np.clip(n @ light, 0, 1)
        col = col * (0.45 + 0.6 * lam[..., None])
        col[(n @ light) > 0.985] = 255
        alpha = np.clip(R + 0.5 - np.sqrt(rr), 0, 1)  # anti-aliased edge
        return col.clip(0, 255), alpha

    def render(self, balls: dict[int, SimBall], arm: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        img = self.background.copy()
        R = self.g.ball_radius
        shadow = np.zeros(img.shape[:2], np.uint8)
        for b in balls.values():
            if b.alive:
                cx, cy = self._w(*b.pos)
                cv2.circle(shadow, (cx + 3, cy + 4), int(R), 255, -1, cv2.LINE_AA)
        f = img.astype(np.float32)
        f *= cv2.cvtColor(1 - 0.3 * (shadow.astype(np.float32) / 255), cv2.COLOR_GRAY2BGR)
        for b in balls.values():
            if not b.alive:
                continue
            col, a = self._ball_patch(b)
            cx, cy = b.pos[0] + self.m, b.pos[1] + self.m
            x0, y0 = int(round(cx)) - col.shape[1] // 2, int(round(cy)) - col.shape[0] // 2
            h, w = col.shape[:2]
            if x0 < 0 or y0 < 0 or x0 + w > f.shape[1] or y0 + h > f.shape[0]:
                continue
            roi = f[y0 : y0 + h, x0 : x0 + w]
            roi[:] = roi * (1 - a[..., None]) + col * a[..., None]
        img = f.astype(np.uint8)
        if arm is not None:
            p0, p1 = arm
            cv2.line(img, self._w(*p0), self._w(*p1), SKIN, int(5.5 * R), cv2.LINE_AA)
            cv2.circle(img, self._w(*p1), int(3.2 * R), SKIN, -1, cv2.LINE_AA)
        cam = cv2.warpPerspective(img, self.Hw2c, self.cam_size, borderValue=(45, 45, 50))
        cam = cv2.GaussianBlur(cam, (3, 3), 0.7)
        noise = np.empty(cam.shape, np.int16)
        cv2.randn(noise, 0, 2.5)
        return cv2.add(cam.astype(np.int16), noise).clip(0, 255).astype(np.uint8)


def generate(
    out_path: str | Path,
    seed: int = 1,
    fps: float = 30.0,
    max_shots: int = 30,
    max_seconds: float = 180.0,
    with_arm: bool = True,
) -> dict:
    """Render a synthetic game to `out_path`; returns (and writes alongside) ground truth."""
    rng = np.random.default_rng(seed)
    g = TableGeometry()
    table = Table(g, rng)
    table.rack()
    rend = Renderer(g, rng=rng)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, rend.cam_size)
    truth = {
        "fps": fps,
        "seed": seed,
        "table_corners": rend.playing_corners_camera.round(2).tolist(),
        "pockets": [],
        "respots": [],
        "shots": [],
        "occlusions": [],
    }
    frame = 0
    max_frames = int(max_seconds * fps)

    def emit(arm=None, n=1):
        nonlocal frame
        for _ in range(n):
            writer.write(rend.render(table.balls, arm))
            frame += 1

    emit(n=int(1.0 * fps))
    for shot_i in range(1, max_shots + 1):
        if frame >= max_frames:
            break
        alive = [n for n, b in table.balls.items() if b.alive and n != 0]
        if not alive:
            break
        lowest = min(alive)
        if shot_i == 1:  # break
            d = table.balls[1].pos - table.balls[0].pos
            v = d / np.hypot(*d) * 32.0
        else:
            v = table.plan_shot(lowest)
        table.balls[0].vel = v.astype(float)
        shot = {"shot": shot_i, "start_frame": frame, "lowest_ball": lowest, "first_contact": None, "pocketed": []}
        while table.moving() and frame < max_frames:
            pocketed, coll = table.step()
            frame_of_event = frame  # first frame rendered without the ball
            for a, b in coll:
                if shot["first_contact"] is None and 0 in (a, b):
                    shot["first_contact"] = b if a == 0 else a
            for n, name in pocketed:
                ev = {"frame": frame_of_event, "ball": n, "pocket": name}
                truth["pockets"].append(ev)
                shot["pocketed"].append(n)
            emit()
        foul = 0 in shot["pocketed"] or shot["first_contact"] != lowest
        shot["foul"] = foul
        shot["rack_won"] = 9 in shot["pocketed"] and not foul
        truth["shots"].append(shot)
        emit(n=int(0.6 * fps))
        if shot["rack_won"]:
            emit(n=int(1.5 * fps))
            break
        if 9 in shot["pocketed"] and foul:
            b9 = table.balls[9]
            b9.alive, b9.vel = True, np.zeros(2)
            b9.pos = table.free_spot(np.array([0.75 * g.width, g.height / 2]))
            truth["respots"].append({"frame": frame, "ball": 9})
        if 0 in shot["pocketed"]:
            cue = table.balls[0]
            cue.alive, cue.vel = True, np.zeros(2)
            cue.pos = table.free_spot(np.array([0.25 * g.width, g.height / 2]))
            truth["respots"].append({"frame": frame, "ball": 0})
        if with_arm and shot_i == 2:
            # Player reaches over the middle of the table (no pockets involved).
            start = frame
            p0 = np.array([g.width * 0.5, g.height + 6 * g.ball_radius])
            for k in range(int(1.2 * fps)):
                t = min(1.0, k / (0.4 * fps), (1.2 * fps - k) / (0.4 * fps))
                emit(arm=(p0, p0 + np.array([-60.0, -(g.height * 0.55) * t])))
            truth["occlusions"].append({"start": start, "end": frame})
        emit(n=int(0.9 * fps))
    writer.release()
    truth["frames"] = frame
    Path(str(out_path) + ".truth.json").write_text(json.dumps(truth, indent=2))
    return truth
