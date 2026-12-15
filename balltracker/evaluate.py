"""Score detected pocket events against ground truth."""
from __future__ import annotations


def match_pockets(detected: list[dict], truth: list[dict], tol_frames: int = 8) -> dict:
    """Greedy match on (ball, pocket) within `tol_frames`. Returns precision/recall
    and the unmatched events on each side."""
    det = [e for e in detected if e.get("type", "pocket") == "pocket"]
    used: set[int] = set()
    matched, missed = [], []
    for t in truth:
        best = None
        for i, d in enumerate(det):
            if i in used or d["ball"] != t["ball"] or d["pocket"] != t["pocket"]:
                continue
            err = abs(d["frame"] - t["frame"])
            if err <= tol_frames and (best is None or err < best[1]):
                best = (i, err)
        if best is None:
            missed.append(t)
        else:
            used.add(best[0])
            matched.append({**t, "frame_error": det[best[0]]["frame"] - t["frame"]})
    false_pos = [d for i, d in enumerate(det) if i not in used]
    tp = len(matched)
    return {
        "precision": tp / len(det) if det else 1.0,
        "recall": tp / len(truth) if truth else 1.0,
        "matched": matched,
        "missed": missed,
        "false_positives": false_pos,
    }
