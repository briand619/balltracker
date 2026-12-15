"""Ball detection in the rectified top-down view."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import TableGeometry


@dataclass
class Detection:
    x: float
    y: float
    white_frac: float  # fraction of near-white pixels on the ball face
    black_frac: float  # fraction of near-black pixels
    color_frac: float  # fraction of saturated pixels
    color_lab: np.ndarray | None  # median Lab of the saturated pixels


class FeltModel:
    """Robust per-channel Lab model of the cloth, estimated from a warped frame."""

    def __init__(self, warped: np.ndarray, k: float = 5.0):
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        self.mean = np.median(lab, axis=0)
        mad = np.median(np.abs(lab - self.mean), axis=0) * 1.4826
        self.std = np.maximum(mad, np.float32([8.0, 3.0, 3.0]))
        self.k = k
        # Lightness varies with lighting/shadows; weight chroma more.
        self.weights = np.float32([0.25, 1.0, 1.0])

    def foreground(self, warped: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        z = (lab - self.mean) / self.std
        d2 = (z * z * self.weights).sum(axis=2)
        return (d2 > self.k * self.k).astype(np.uint8) * 255


class BallDetector:
    """Finds balls with a matched filter: mean colour-edge strength on a ring of
    the ball radius, gated by how much of the disc inside the ring is non-felt.
    This separates touching balls (e.g. a rack) where blob analysis cannot."""

    def __init__(self, geometry: TableGeometry, felt: FeltModel, min_ring_score: float = 50.0):
        self.g = geometry
        self.felt = felt
        self.min_ring_score = min_ring_score
        R = geometry.ball_radius
        self.ball_area = np.pi * R**2
        self._open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k = int(R) + 3
        yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
        rr = np.hypot(xx, yy)
        ring = (np.abs(rr - R) <= 1.0).astype(np.float32)
        disc = (rr <= R).astype(np.float32)
        self._ring = ring / ring.sum()
        self._disc = disc / disc.sum()
        self.bg_region = None  # where to use background subtraction instead of the felt model
        self.ref_lab = None

    @classmethod
    def from_reference(cls, geometry: TableGeometry, warped: np.ndarray, **kw) -> "BallDetector":
        """Build a detector from a rectified reference frame (usually the first)."""
        m = geometry.margin
        det = cls(geometry, FeltModel(warped[m:-m, m:-m] if m else warped), **kw)
        det.learn_static(warped)
        return det

    def learn_static(self, warped: np.ndarray) -> None:
        """Outside the cloth (rails, pocket holes) and on non-felt blobs touching
        the cushion line (pocket openings), detect balls by difference from this
        reference frame instead of by "not felt"."""
        g, m = self.g, self.g.margin
        h, w = warped.shape[:2]
        inner = np.zeros((h, w), np.uint8)
        inner[m : m + g.height, m : m + g.width] = 255
        fg = cv2.morphologyEx(self.felt.foreground(warped), cv2.MORPH_OPEN, self._open_k) & inner
        n, labels = cv2.connectedComponents(fg, connectivity=8)
        ring = labels[m : m + g.height, m : m + g.width]
        edge = np.unique(np.concatenate([ring[0], ring[-1], ring[:, 0], ring[:, -1]]))
        static = np.isin(labels, edge[edge > 0]).astype(np.uint8) * 255
        static = cv2.dilate(static, self._open_k, iterations=2)
        self.bg_region = (static > 0) | (inner == 0)
        self.ref_lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    def foreground(self, warped: np.ndarray) -> np.ndarray:
        fg = self.felt.foreground(warped)
        if self.bg_region is not None:
            lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
            d = lab - self.ref_lab
            diff = (0.25 * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2) > 20.0**2
            fg[self.bg_region] = np.where(diff[self.bg_region], 255, 0).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._open_k)
        return self._drop_non_ball_blobs(fg)

    def detect(self, warped: np.ndarray) -> tuple[list[Detection], np.ndarray]:
        R = self.g.ball_radius
        fg = self.foreground(warped)
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        labf = cv2.GaussianBlur(lab, (3, 3), 0).astype(np.float32)
        e2 = np.zeros(fg.shape, np.float32)
        for ch, wt in ((0, 0.5), (1, 1.0), (2, 1.0)):
            gx = cv2.Sobel(labf[..., ch], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(labf[..., ch], cv2.CV_32F, 0, 1, ksize=3)
            e2 += wt * (gx * gx + gy * gy)
        ring = cv2.filter2D(np.sqrt(e2), -1, self._ring, borderType=cv2.BORDER_CONSTANT)
        fill = cv2.filter2D(fg.astype(np.float32) / 255, -1, self._disc, borderType=cv2.BORDER_CONSTANT)
        score = ring * (fill >= 0.6)

        dets: list[Detection] = []
        for _ in range(30):
            _, maxv, _, (px, py) = cv2.minMaxLoc(score)
            if maxv < self.min_ring_score:
                break
            cv2.circle(score, (px, py), int(1.7 * R), 0, -1)  # balls can't overlap
            x, y = px - self.g.margin, py - self.g.margin
            # Off the playing surface a ball can only be hanging in a pocket mouth.
            if not self.g.on_surface(x, y) and not (
                self.g.on_surface(x, y, 1.6 * R) and self.g.in_pocket_zone(x, y)
            ):
                continue
            d = self._describe(lab, float(px), float(py))
            d.x, d.y = float(x), float(y)
            dets.append(d)
        return dets, fg

    def _drop_non_ball_blobs(self, fg: np.ndarray) -> np.ndarray:
        """Remove blobs that can't be balls: specks, blobs crossing the table edge
        over a long stretch (arms, cue, people leaning in), and huge thick blobs."""
        R = self.g.ball_radius
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n <= 1:
            return fg
        border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        border_count = np.bincount(border, minlength=n)
        area = stats[:, cv2.CC_STAT_AREA]
        bad = (area < 0.3 * self.ball_area) | (border_count > 3 * R)
        big = np.where(area > 15 * self.ball_area)[0]
        if len(big):
            dt = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
            for i in big:
                if i and dt[labels == i].max() > 2.5 * R:
                    bad[i] = True  # a large blob with a thick core: not a ball cluster
        bad[0] = False
        if not bad[1:].any():
            return fg
        out = fg.copy()
        out[bad[labels]] = 0
        return out

    def _describe(self, lab: np.ndarray, cx: float, cy: float) -> Detection:
        R = self.g.ball_radius
        r = 0.75 * R
        h, w = lab.shape[:2]
        x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
        patch = lab[y0:y1, x0:x1].astype(np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        px = patch[m]
        if len(px) == 0:
            return Detection(cx, cy, 0.0, 0.0, 0.0, None)
        L, a, b = px[:, 0], px[:, 1] - 128, px[:, 2] - 128
        chroma = np.hypot(a, b)
        white = (L > 185) & (chroma < 22)
        black = (L < 70) & (chroma < 18)
        colored = ~white & ~black & (chroma >= 18)
        n = float(len(px))
        color = np.median(px[colored], axis=0) if colored.sum() >= max(4, 0.08 * n) else None
        return Detection(cx, cy, white.sum() / n, black.sum() / n, colored.sum() / n, color)
