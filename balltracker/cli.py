"""Command line interface.

    python -m balltracker analyze game.mp4 --out annotated.mp4 --events events.json
    python -m balltracker synth demo.mp4 --seed 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .calibration import parse_corners


def _analyze(args: argparse.Namespace) -> int:
    from .pipeline import analyze_video

    t0 = time.time()
    corners = parse_corners(args.corners) if args.corners else None
    res = analyze_video(
        args.video,
        out_video=args.out,
        corners=corners,
        cushion_ratio=args.cushion_ratio,
        max_frames=args.max_frames,
        debug_dir=args.debug_dir,
    )
    dt = time.time() - t0
    for e in res.events:
        t = f"[{e['time']:7.2f}s]"
        if e["type"] == "pocket":
            who = "CUE BALL (scratch)" if e["ball"] == 0 else f"{e['ball']}-ball"
            print(f"{t} POCKETED  {who} -> {e['pocket']}")
        elif e["type"] == "respot":
            print(f"{t} RESPOT    {'cue' if e['ball'] == 0 else e['ball']}-ball back on table")
        elif e["type"] == "shot":
            fc = e["first_contact"] if e["first_contact"] is not None else "-"
            pot = ",".join(map(str, e["pocketed"])) or "-"
            flags = ("  FOUL: " + "; ".join(e["fouls"])) if e["fouls"] else ""
            won = "  ** RACK WON **" if e["rack_won"] else ""
            print(f"{t} SHOT {e['shot']:<3}  lowest={e['lowest_ball']} first_hit={fc} pocketed={pot}{flags}{won}")
    print(f"\n{res.frames} frames in {dt:.1f}s ({res.frames / max(dt, 1e-6):.1f} fps)")
    print("summary:", json.dumps(res.summary()))
    if args.events:
        with open(args.events, "w") as f:
            json.dump(res.to_dict(), f, indent=2)
        print(f"events written to {args.events}")
    if args.out:
        print(f"annotated video written to {args.out}")
    return 0


def _synth(args: argparse.Namespace) -> int:
    from .synth import generate

    truth = generate(args.output, seed=args.seed, max_shots=args.shots, max_seconds=args.seconds, with_arm=not args.no_arm)
    print(f"wrote {args.output} ({truth['frames']} frames) and {args.output}.truth.json")
    for p in truth["pockets"]:
        print(f"  frame {p['frame']:5d}: {p['ball']}-ball -> {p['pocket']}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .evaluate import match_pockets

    events = json.load(open(args.events))["events"]
    truth = json.load(open(args.truth))
    r = match_pockets(events, truth["pockets"], args.tol)
    print(f"pocket events: precision {r['precision']:.2f}  recall {r['recall']:.2f}")
    for m in r["missed"]:
        print("  MISSED   ", m)
    for f in r["false_positives"]:
        print("  FALSE POS", f)
    shots_t = truth.get("shots", [])
    shots_d = [e for e in events if e["type"] == "shot"]
    print(f"shots: detected {len(shots_d)} / truth {len(shots_t)}")
    return 0 if not r["missed"] and not r["false_positives"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="balltracker", description="Detect pocketed balls in 9-ball video.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze a video")
    a.add_argument("video")
    a.add_argument("--out", help="write annotated video (mp4)")
    a.add_argument("--events", help="write events JSON")
    a.add_argument(
        "--corners",
        help="playing-surface corners in camera px 'x1,y1,...,x4,y4' (TL,TR,BR,BL); auto-detected if omitted",
    )
    a.add_argument("--cushion-ratio", type=float, default=0.018,
                   help="cushion width / playing length, used with auto-detection (default 0.018)")
    a.add_argument("--max-frames", type=int)
    a.add_argument("--debug-dir", help="dump the rectified first frame and its foreground mask here")
    a.set_defaults(func=_analyze)

    s = sub.add_parser("synth", help="render a synthetic 9-ball video with ground truth")
    s.add_argument("output")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--shots", type=int, default=30)
    s.add_argument("--seconds", type=float, default=180)
    s.add_argument("--no-arm", action="store_true", help="don't simulate a player's arm over the table")
    s.set_defaults(func=_synth)

    e = sub.add_parser("evaluate", help="compare an events JSON with a ground-truth JSON")
    e.add_argument("events")
    e.add_argument("truth")
    e.add_argument("--tol", type=int, default=8, help="frame tolerance (default 8)")
    e.set_defaults(func=_evaluate)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
