"""Measure how often the skateboard class is actually seen, full frame vs around the skater.

A skateboard is ~50 px wide when a 1280-wide broadcast is letterboxed to the model's fixed
640 input, so the class (COCO 36) fires rarely and 'sports ball' takes its place. This
prints, per strategy, how many frames yield a board and with what confidence, so the skate
profile is calibrated on numbers instead of hope.

uso: python scripts/probe_board.py <frames_dir> [--limit 40]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vidscan.core import COCO, detect, detect_roi, imread_bgr, load_model  # noqa: E402

BOARD = COCO.index("skateboard")
BALL = COCO.index("sports ball")
PERSON = COCO.index("person")
BOARD_CONF = 0.15


def long_box(d: dict) -> bool:
    """A 'sports ball' with a long box next to the feet is the board misread."""
    x1, y1, x2, y2 = d["box"]
    return max(1.0, x2 - x1) / max(1.0, y2 - y1) >= 2.0


def boards(dets: list[dict], loose: bool) -> list[dict]:
    return [d for d in dets if d["cls"] == BOARD or (loose and d["cls"] == BALL and long_box(d))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--conf", type=float, default=0.30)
    args = ap.parse_args()

    files = sorted(Path(args.frames).rglob("*.jpg"))
    step = max(1, len(files) // args.limit)
    files = files[::step][: args.limit]
    sess = load_model()

    rows = {"full, class 36": [], "full, class 36 + ball": [], "roi, class 36": [],
            "roi, class 36 + ball": [], "band, class 36": [], "band, class 36 + ball": []}
    for path in files:
        img = imread_bgr(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        full = detect(sess, img, conf=args.conf, conf_by_class={BOARD: BOARD_CONF})
        people = [d for d in full if d["cls"] == PERSON]
        for name, loose in (("full, class 36", False), ("full, class 36 + ball", True)):
            found = boards(full, loose)
            rows[name].append(max((d["conf"] for d in found), default=0.0))
        if not people:
            for name in ("roi, class 36", "roi, class 36 + ball", "band, class 36",
                         "band, class 36 + ball"):
                rows[name].append(0.0)
            continue
        skater = max(people, key=lambda d: (d["box"][3] - d["box"][1]) * d["conf"])
        roi = detect_roi(sess, img, skater["box"], conf=args.conf,
                         conf_by_class={BOARD: BOARD_CONF})
        for name, loose in (("roi, class 36", False), ("roi, class 36 + ball", True)):
            found = boards(roi, loose)
            rows[name].append(max((d["conf"] for d in found), default=0.0))
        # The board lives in the strip under the feet: crop tight and let 640 give it pixels.
        x1, y1, x2, y2 = skater["box"]
        ph = max(1.0, y2 - y1)
        bx1, bx2 = int(max(0, x1 - ph)), int(min(w, x2 + ph))
        by1, by2 = int(max(0, y2 - 0.25 * ph)), int(min(h, y2 + 0.35 * ph))
        band = detect_roi(sess, img, [bx1, by1, bx2, by2], conf=args.conf, pad=0.0,
                          conf_by_class={BOARD: BOARD_CONF})
        for name, loose in (("band, class 36", False), ("band, class 36 + ball", True)):
            found = boards(band, loose)
            rows[name].append(max((d["conf"] for d in found), default=0.0))

    n = len(files)
    print(f"{n} frames from {args.frames}")
    for name, confs in rows.items():
        seen = sum(1 for c in confs if c > 0)
        mean = round(float(np.mean([c for c in confs if c > 0])), 2) if seen else 0.0
        print(f"  {name:<24} {seen:>3}/{n} ({round(100 * seen / n):>3}%)  mean conf when seen {mean}")


if __name__ == "__main__":
    main()
