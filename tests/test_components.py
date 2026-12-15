import numpy as np
import pytest

from balltracker.calibration import auto_calibrate, order_corners, parse_corners
from balltracker.detection import BallDetector
from balltracker.geometry import TableGeometry
from balltracker.identify import BALLS, appearance_cost
from balltracker.synth import Renderer, Table


@pytest.fixture(scope="module")
def scene():
    g = TableGeometry()
    rng = np.random.default_rng(0)
    table = Table(g, rng)
    table.rack()
    rend = Renderer(g, rng=rng)
    return g, table, rend, rend.render(table.balls)


def test_parse_and_order_corners():
    c = parse_corners("10,10, 110,12, 112,62, 8,60")
    assert c.shape == (4, 2)
    shuffled = c[[2, 0, 3, 1]]
    assert np.allclose(order_corners(shuffled), c)
    # Portrait table in the image: long side must still come first.
    portrait = np.float32([[0, 0], [50, 0], [50, 100], [0, 100]])
    o = order_corners(portrait)
    assert np.linalg.norm(o[1] - o[0]) > np.linalg.norm(o[3] - o[0])


def test_auto_calibration_matches_truth(scene):
    g, _, rend, frame = scene
    calib = auto_calibrate(frame, g)
    err = np.linalg.norm(calib.corners - rend.playing_corners_camera, axis=1)
    assert err.max() < 6, err


def test_detects_and_identifies_racked_balls(scene):
    g, table, rend, frame = scene
    calib = auto_calibrate(frame, g)
    warped = calib.warp(frame)
    det = BallDetector.from_reference(g, warped)
    dets, _ = det.detect(warped)
    assert len(dets) == 10
    # Every true ball has a detection within a few px.
    for n, b in table.balls.items():
        d = min(dets, key=lambda d: np.hypot(d.x - b.pos[0], d.y - b.pos[1]))
        assert np.hypot(d.x - b.pos[0], d.y - b.pos[1]) < 4, n
    # Cue and 8 are unambiguous by appearance alone.
    for n in (0, 8):
        b = table.balls[n]
        d = min(dets, key=lambda d: np.hypot(d.x - b.pos[0], d.y - b.pos[1]))
        best = min(BALLS, key=lambda k: appearance_cost(d, k))
        assert best == n
