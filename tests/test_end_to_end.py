"""Render a short synthetic game, analyze it, and compare to ground truth."""
import json

import pytest

from balltracker import analyze_video
from balltracker.evaluate import match_pockets
from balltracker.synth import generate


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    video = d / "game.mp4"
    # Seed 1: break, then a shot that pockets the 6, then a player's arm
    # reaches across the table (must NOT produce pocket events).
    truth = generate(video, seed=1, max_shots=3)
    result = analyze_video(video)
    return truth, result


def test_pocket_events_match_truth(game):
    truth, result = game
    assert truth["pockets"], "scenario should pocket at least one ball"
    r = match_pockets(result.events, truth["pockets"])
    assert r["missed"] == [] and r["false_positives"] == [], json.dumps(r, indent=1, default=str)


def test_shots_and_first_contact(game):
    truth, result = game
    shots = result.shots
    assert len(shots) == len(truth["shots"])
    for t, d in zip(truth["shots"], shots):
        assert d["first_contact"] == t["first_contact"]
        assert d["pocketed"] == t["pocketed"]
        assert bool(d["fouls"]) == t["foul"]


def test_arm_occlusion_is_not_a_pocket(game):
    truth, result = game
    occ = truth["occlusions"][0]
    assert not [e for e in result.pockets if occ["start"] <= e["frame"] <= occ["end"] + 30]
    assert not [e for e in result.events if e["type"] == "respot"]
