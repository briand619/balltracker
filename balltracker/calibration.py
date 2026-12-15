"""Find the table in a camera frame and build the camera -> top-down homography."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import TableGeometry


@dataclass
class TableCalibration:
    """Homography between camera pixels and the rectified top-down image.

    Table coordinates (to_table / to_camera) are relative to the playing
    surface's top-left corner; the rectified image adds `geometry.margin` px of
    rail/pocket area on each side so balls in the jaws stay visible."""

    corners: np.ndarray  # 4x2 float32, camera px, playing-surface corners TL, TR, BR, BL
    geometry: TableGeometry

    def __post_init__(self) -> None:
        w, h = self.geometry.size
        m = self.geometry.margin
        dst = np.float32([[m, m], [m + w, m], [m + w, m + h], [m, m + h]])
        self.H = cv2.getPerspectiveTransform(np.float32(self.corners), dst)
        self.H_inv = np.linalg.inv(self.H)

    def warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.warpPerspective(frame, self.H, self.geometry.warped_size, flags=cv2.INTER_LINEAR)

    def to_camera(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2) + self.geometry.margin
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)

    def to_table(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2) - self.geometry.margin


def parse_corners(text: str) -> np.ndarray:
    """Parse "x1,y1,x2,y2,x3,y3,x4,y4" (TL, TR, BR, BL of the playing surface)."""
    vals = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
    if len(vals) != 8:
        raise ValueError("expected 8 numbers: TL, TR, BR, BL corner x,y pairs")
    return np.float32(vals).reshape(4, 2)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points TL, TR, BR, BL (image coords) with TL->TR the long side."""
    pts = np.float32(pts).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise in image coords, starting near -pi (left)
    # Start from the point closest to the top-left (min x+y).
    start = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -start, axis=0)
    if np.linalg.norm(pts[1] - pts[0]) < np.linalg.norm(pts[3] - pts[0]):
        pts = np.roll(pts, -1, axis=0)  # table is portrait in the image: rotate labels
    return pts


def _line_intersection(l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    p, r = l1
    q, s = l2
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-9:
        return (p + q) / 2
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / denom
    return p + t * r


def felt_mask(frame: np.ndarray, felt_lab: np.ndarray | None = None, tol: float = 22.0) -> tuple[np.ndarray, np.ndarray]:
    """Mask of pixels whose chroma matches the felt. Felt colour is sampled from
    the centre of the frame when not given."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    if felt_lab is None:
        h, w = frame.shape[:2]
        patch = lab[int(h * 0.35) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)].reshape(-1, 3)
        felt_lab = np.median(patch, axis=0)
    d = np.hypot(lab[..., 1] - felt_lab[1], lab[..., 2] - felt_lab[2])
    # Lightness only loosely constrained (lighting falloff, shadows).
    d_l = np.abs(lab[..., 0] - felt_lab[0])
    mask = ((d < tol) & (d_l < 80)).astype(np.uint8) * 255
    return mask, felt_lab


def find_felt_quad(frame: np.ndarray) -> np.ndarray:
    """Return the 4 corners (TL, TR, BR, BL) of the felt area, including cushions.

    Fits lines to the 4 longest edges of the felt region's convex hull, so the
    notches cut by pockets don't pull the corners in.
    """
    mask, _ = felt_mask(frame)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)  # fill balls
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("could not find the table felt; pass corners manually")
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 0.05 * frame.shape[0] * frame.shape[1]:
        raise RuntimeError("felt region too small; pass corners manually")
    hull = cv2.convexHull(cnt)
    poly = cv2.approxPolyDP(hull, 0.005 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float64)
    if len(poly) < 4:
        raise RuntimeError("felt region is not quadrilateral; pass corners manually")
    edges = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        edges.append((np.linalg.norm(b - a), i, a, b))
    longest = sorted(edges, key=lambda e: -e[0])[:4]
    longest.sort(key=lambda e: e[1])  # restore hull order
    lines = [(a, (b - a) / max(np.linalg.norm(b - a), 1e-9)) for _, _, a, b in longest]
    corners = [_line_intersection(lines[i - 1], lines[i]) for i in range(4)]
    return order_corners(np.float32(corners))


def inset_quad(corners: np.ndarray, frac_x: float, frac_y: float) -> np.ndarray:
    """Shrink a quad (TL, TR, BR, BL) in its own projective frame by the given
    fractions of its length/width — used to go from felt edge to cushion nose."""
    src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(src, np.float32(corners))
    inner = np.float32(
        [[frac_x, frac_y], [1 - frac_x, frac_y], [1 - frac_x, 1 - frac_y], [frac_x, 1 - frac_y]]
    ).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(inner, H).reshape(4, 2)


def auto_calibrate(frame: np.ndarray, geometry: TableGeometry, cushion_ratio: float = 0.018) -> TableCalibration:
    """Detect the table automatically.

    cushion_ratio: cushion width (felt edge to cushion nose) as a fraction of the
    playing-surface length. ~2" on a 100" table.
    """
    quad = find_felt_quad(frame)
    # Felt quad spans playing length + 2 cushions.
    fx = cushion_ratio / (1 + 2 * cushion_ratio)
    aspect = geometry.width / geometry.height
    fy = cushion_ratio * aspect / (1 + 2 * cushion_ratio * aspect)
    return TableCalibration(inset_quad(quad, fx, fy), geometry)
