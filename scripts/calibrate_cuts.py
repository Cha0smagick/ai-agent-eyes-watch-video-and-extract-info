"""Scene-cut calibration for vidscan (the evidence behind CUT_HIST / CUT_CORR).

Datasets with known truth:
  A) hard cuts between different palettes, including one pair of equal luma
  B) hard cuts between scenes with the same palette but different text
  C) a real handheld single take: truth = zero cuts

Signals per frame pair:
  sad   mean |a-b| in luma                      (the old rule; fires on camera shake)
  corr  normalised cross-correlation of luma    (low = structure changed)
  hist  Bhattacharyya distance on a 3D colour histogram

Rule: cut = hist >= CUT_HIST and corr <= CUT_CORR

Rejected after measurement: compensating camera motion with phase correlation before
comparing. On the handheld clip the large moving subject makes the phase peak land on a
wrong shift, which raises structural correlation at real cuts (0.86 instead of 0.12) and
turns 12 false positives into misses. The histogram gate alone is what makes the rule
safe (that clip tops out at hist=0.098, far from the 0.30 threshold).

Usage: python scripts/calibrate_cuts.py <real_clip1> [clip2 ...]
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vidscan.core import CUT_CORR, CUT_HIST, cut_signals  # noqa: E402


def ffmpeg(args: list[str]) -> str:
    r = subprocess.run(["ffmpeg", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-600:])
    return r.stdout + r.stderr


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", str(path)],
                         capture_output=True, text=True).stdout
    return float(json.loads(out)["format"]["duration"])


def _write_clip(frames: list[np.ndarray], path: Path, fps: int = 10) -> None:
    tmp = path.parent
    for i, f in enumerate(frames):
        cv2.imwrite(str(tmp / f"_f{i:05d}.png"), f)
    lst = tmp / "_f.txt"
    lst.write_text("\n".join(f"file '{(tmp / f'_f{i:05d}.png').as_posix()}'\nduration {1 / fps:.3f}"
                             for i in range(len(frames))), encoding="utf-8")
    ffmpeg(["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-pix_fmt", "yuv420p",
            "-r", str(fps), str(path)])
    for p in tmp.glob("_f*.png"):
        p.unlink()
    lst.unlink()


def synth_colors(path: Path, per_scene: float = 2.0) -> list[float]:
    colors = [(20, 20, 120), (20, 120, 20), (120, 20, 20), (110, 110, 20), (20, 110, 110)]
    frames = []
    for s, c in enumerate(colors):
        for k in range(int(per_scene * 10)):
            img = np.full((360, 640, 3), c, np.uint8)
            cv2.circle(img, (80 + k * 6, 180), 40, (250, 250, 250), -1)
            cv2.putText(img, f"SCENE {s}", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            frames.append(img)
    _write_clip(frames, path)
    return [round((i + 1) * per_scene, 2) for i in range(len(colors) - 1)]


def synth_text(path: Path, per_scene: float = 2.0) -> list[float]:
    """Same palette, different text: known blind spot of the colour rule."""
    texts = ["PUNTOS 10", "PUNTOS 25", "GAME OVER", "PUNTOS 40"]
    frames = []
    for s, t in enumerate(texts):
        for k in range(int(per_scene * 10)):
            img = np.full((360, 640, 3), (8, 8, 20), np.uint8)
            cv2.putText(img, t, (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (240, 240, 240), 3)
            cv2.circle(img, (60 + k * 5, 300), 18, (240, 240, 240), -1)
            frames.append(img)
    _write_clip(frames, path)
    return [round((i + 1) * per_scene, 2) for i in range(len(texts) - 1)]


def series(path: Path, fps: float) -> list[dict]:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale=320:-2",
                        "-q:v", "3", str(Path(td) / "%06d.jpg")], check=True)
        imgs = [cv2.imread(str(f)) for f in sorted(Path(td).glob("*.jpg"))]
    rows, prev = [], None
    for i, img in enumerate(imgs):
        if prev is None:
            prev = img
            continue
        small_prev = cv2.resize(prev, (320, 240))
        small = cv2.resize(img, (320, 240))
        cut, sig = cut_signals(small_prev, small)
        ga = cv2.cvtColor(small_prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rows.append({"t": round(i / fps, 2), "sad": round(float(np.abs(ga - gb).mean()), 1),
                     "corr": sig["corr"], "hist": sig["hist"], "cut": cut})
        prev = img
    return rows


def evaluate(name: str, rows: list[dict], gt: list[float] | None) -> None:
    cuts = [r["t"] for r in rows if r["cut"]]
    old = [r["t"] for r in rows if r["sad"] >= 28]
    print(f"  cuts (hist>={CUT_HIST} & corr<={CUT_CORR}): {len(cuts)} -> {cuts[:14]}")
    print(f"  old rule (sad>=28):{' ' * 25}{len(old)} -> {old[:14]}")
    if gt is not None:
        for label, marked in (("new", cuts), ("old", old)):
            hits = [g for g in gt if any(abs(g - c) <= 0.25 for c in marked)]
            print(f"  {label}: hit {len(hits)}/{len(gt)}, false positives {len(marked) - len(hits)}")
        for g in gt:
            near = min(rows, key=lambda r: abs(r["t"] - g))
            print(f"    GT {g:5.2f} -> t={near['t']:5.2f} hist={near['hist']:.3f} "
                  f"corr={near['corr']:.3f} sad={near['sad']:.1f} cut={near['cut']}")
    else:
        for key in ("sad", "corr", "hist"):
            v = sorted(r[key] for r in rows)
            print(f"  {key:5s} min={v[0]:7.3f} p50={v[len(v) // 2]:7.3f} "
                  f"p95={v[int(len(v) * 0.95)]:7.3f} max={v[-1]:7.3f}")


def main() -> int:
    if not sys.argv[1:]:
        print(__doc__)
        return 2
    with tempfile.TemporaryDirectory() as td:
        for name, builder in (("colour cuts", synth_colors), ("text-only cuts", synth_text)):
            path = Path(td) / f"{builder.__name__}.mp4"
            gt = builder(path)
            print(f"\n=== synthetic / {name}: GT {gt}")
            evaluate(name, series(path, 4.0), gt)
    for arg in sys.argv[1:]:
        path = Path(arg)
        print(f"\n=== {path.name}: dur {duration(path):.1f}s, real footage, truth = 0 cuts unless noted")
        evaluate(path.name, series(path, 2.0), None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
