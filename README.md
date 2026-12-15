# balltracker

A computer-vision MVP that watches video of a 9-ball game and reports **which balls were pocketed, in which pocket, and when**. It also includes a simple 9-ball referee: it splits the video into shots, works out which ball the cue ball hit first, and flags scratches and wrong-ball-first fouls.

It uses classical CV only (OpenCV + NumPy), so there's no model to train. It works with any fixed camera that sees the whole table: overhead or angled.

```
[  5.77s] POCKETED  6-ball -> bottom-right
[  5.10s] SHOT 2    lowest=1 first_hit=1 pocketed=6
[ 18.87s] SHOT 6    lowest=2 first_hit=3 pocketed=-  FOUL: wrong_ball_first (hit 3, lowest was 2)
[ 84.50s] POCKETED  CUE BALL (scratch) -> bottom-side
[ 85.57s] RESPOT    cue-ball back on table
[ 88.17s] POCKETED  9-ball -> top-right
[ 86.47s] SHOT 25   lowest=9 first_hit=9 pocketed=9  ** RACK WON **
```

## Quick start

```bash
pip install -e ".[dev]"

# Analyze a video: prints events, writes JSON and an annotated video
python -m balltracker analyze game.mp4 --events events.json --out annotated.mp4

# No footage? Render a synthetic game with ground truth and score the tracker on it
python -m balltracker synth demo.mp4 --seed 1
python -m balltracker analyze demo.mp4 --events events.json --out annotated.mp4
python -m balltracker evaluate events.json demo.mp4.truth.json

pytest
```

If auto-detection doesn't find the table (unusual cloth color, a busy background, a table that's mostly out of frame), pass the corners of the **playing surface** (the cushion noses) in camera pixels, in the order top-left, top-right, bottom-right, bottom-left:

```bash
python -m balltracker analyze game.mp4 --corners 212,140,1068,138,1190,650,90,655
```

Use `--debug-dir dbg/` to dump the rectified first frame and its foreground mask. That's the fastest way to check the calibration.

## How it works

```
frame ─► calibration ─► rectify ─► detect ─► identify + track ─► pocket events ─► 9-ball referee
         (once)         top-down   balls      (by ball number)     (tracker)         (game)
```

| Stage | Module | Method |
|---|---|---|
| Table calibration | `calibration.py` | Sample the cloth color at the frame center, segment the cloth, take its convex hull, fit lines to the 4 longest edges (so pocket notches don't pull the corners in), then inset by the cushion width. This gives a homography to a canonical 1000×500 px top-down view, plus a margin so the pocket mouths stay visible. |
| Foreground | `detection.py` | On the cloth: a robust Lab color model of the felt, weighted toward chroma so shadows and lighting falloff are tolerated. Over the rails and pocket holes: difference from a reference frame. Blobs that cross the image edge (arms, cue sticks) are dropped, and so are huge thick blobs. |
| Ball detection | `detection.py` | A matched filter: the mean color-edge strength on a ring of the known ball radius, gated by how much of the disc is foreground. Unlike blob analysis, this separates touching balls, including a full rack. |
| Identification | `identify.py` | Each ball face is summarized by its white, black and colored fractions and the median Lab color of the colored pixels, then compared with reference specs for the cue ball and balls 1–9. The stripe on the 9 is what separates it from the 1. |
| Tracking | `tracker.py` | Every ball in 9-ball is unique, so detections are assigned directly to ball numbers each frame. The assignment is Hungarian, over appearance plus a motion cost. Pocketed balls are matched only against detections that are left over after that assignment. |
| Pocket events | `tracker.py` | A ball counts as **pocketed** when it was moving and then vanished inside a pocket zone for 0.35 s. Vanishing anywhere else counts as occlusion. A pocketed ball that's seen again for 0.5 s gets a **respot** event (cue ball in hand, or the 9 spotted after a foul). |
| Game | `game.py` | Shot = motion start until 0.8 s of stillness. The first ball contacted is, among the balls that moved, the one nearest the cue ball. Fouls detected: `scratch`, `wrong_ball_first`, `no_contact`. The rack is won when the 9 drops on a shot with no foul. |

### Output (`--events`)

```json
{
  "summary": {"balls_pocketed": [6, 1, 2, 3, 4, 5, 7, 8, 0, 9], "shots": 25, "fouls": 6, "rack_won": true, ...},
  "events": [
    {"type": "pocket", "frame": 173, "time": 5.77, "ball": 6, "pocket": "bottom-right"},
    {"type": "shot", "shot": 2, "frame": 153, "end_frame": 205, "lowest_ball": 1, "first_contact": 1,
     "pocketed": [6], "fouls": [], "rack_won": false, ...},
    ...
  ]
}
```

Pocket names are `top-left`, `top-side`, `top-right`, `bottom-left`, `bottom-side` and `bottom-right`, as seen in the rectified view. "Top" is the long rail nearest the top of the camera image.

## Synthetic benchmark

`balltracker/synth.py` simulates a full rack. It runs 2D physics (friction, ball and cushion collisions, pocket jaws) with an auto-player that aims ghost-ball shots at the lowest ball. It renders shaded balls with rolling number spots and stripes, ball shadows, lighting falloff, sensor noise, perspective, and a player's arm reaching across the table. Ground truth is written next to the video as `*.truth.json`.

The end-to-end test in `tests/test_end_to_end.py` checks pocket events, shot count, first contact and fouls against that ground truth.

## Known limitations / next steps

This is an MVP. It's tuned on synthetic video and **has not yet been validated on real footage**. The most likely issues on real video, in rough priority order:

1. **Ball colors vary by set and lighting.** The reference colors live in `identify.BALLS`. A quick calibration step (click each ball once, or sample a known rack) would make identification much more robust. A small CNN classifier on ball crops is the natural upgrade.
2. **Camera must be fixed.** Calibration runs once, on the first frame. A handheld or moving camera would need per-frame re-calibration.
3. **Players occlude the table.** A ball hidden by a body *right next to a pocket while it's rolling* could be called pocketed. If it reappears, it's corrected with a `respot` event, but the false pocket is still reported first.
4. **Green or blue balls on matching cloth** (the 6 on green, the 2 on blue) have lower foreground contrast. The ring filter helps, but expect more misses for these.
5. **Netted pockets.** A ball that stays visible in a net just outside the cushion won't count as pocketed. Bar tables and drop pockets are fine.
6. **Fast motion blur.** At 30 fps a hard break blurs the balls, so expect some missed detections in the first few frames of a break. 60 fps footage helps.
7. **Rules coverage.** Push-outs, three-foul rules, balls jumping off the table and illegal breaks aren't handled.
8. **Speed.** About 16 fps on one CPU core at 720p. Downscaling the rectified view or running detection on alternate frames during still periods would give real-time performance.
