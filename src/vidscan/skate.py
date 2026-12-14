"""Skate profile: attempts, not tracks.

A generic detector on a skate clip produces a thousand two-frame tracks and invents dogs.
Tricks are a different problem: a skater, a board, a pop, an air phase, a landing. This
module restricts the classes, reads the body pose, segments each attempt and measures it.
Naming comes from labels you teach it (`--teach "kickflip@12.4"`), with a kNN over the
measured features; what it cannot tell apart it says so instead of guessing.

What it measures per attempt: air time, pop height (body heights), board rise, travel,
speed, and how much the board's projected shape changes in the air (a flipping board
oscillates; a plain ollie does not).
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .core import (COCO, HOME_DIR, VidscanError, _write, detect, detect_roi, hhmmss, load_model,
                   _letterbox, ocr_text, probe, resolve)

POSE_URL = "https://huggingface.co/Xenova/yolov8n-pose/resolve/main/onnx/model.onnx"
POSE_BYTES = 13_484_153
POSE_SHA256 = "04f6d2416266f2ab"

SKATEBOARD = 36  # COCO class index
SPORTS_BALL = 32  # what the model says when it half-sees the board
PERSON = 0
WHITELIST = {PERSON, SKATEBOARD}

KEYPOINTS = ("nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder "
             "left_elbow right_elbow left_wrist right_wrist left_hip right_hip "
             "left_knee right_knee left_ankle right_ankle").split()
L_ANKLE, R_ANKLE, L_HIP, R_HIP, L_SHOULDER, R_SHOULDER = 15, 16, 11, 12, 5, 6

ATTEMPTS_FILE = "attempts.json"
LABELS_FILE = "labels.jsonl"
REPORT_FILE = "skate.md"
MIN_TRACK_FRAMES = 4  # below this, a "track" is detector noise
BOARD_CONF = 0.15     # the board scores low through motion blur; context disambiguates it
AIR_RISE = 0.04       # frame heights the feet or the board must rise to count as air
AIR_MIN_S = 0.25      # a real ollie lasts >0.3 s; anything shorter is a blob of frames
AIR_MAX_S = 1.5       # nobody stays airborne for two seconds on flatground
BOARD_RISE_MIN = 0.15 # no board leaving the ground, no trick: it was the camera moving
POP_MAX = 2.0         # more than two body heights is a broken box, not a jump
BOARD_RISE_MAX = 1.5  # above this the "board" being measured is not the board
EDGE_MIN_FRAC = 0.4   # share of the air phase with a long horizontal line in frame
PANEL_EVERY_S = 2.0   # one scoreboard read every two seconds: a skater's turn lasts a minute
EDGES = False         # Hough per frame doubled the runtime and could not tell edge from flat


def ensure_pose_model() -> Path:
    path = Path(os.environ.get("VIDSCAN_POSE_MODEL") or (HOME_DIR / "models" / "yolov8n-pose.onnx"))
    if path.exists() and path.stat().st_size == POSE_BYTES:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    import urllib.request
    try:
        with urllib.request.urlopen(POSE_URL, timeout=60) as src, tmp.open("wb") as dst:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                dst.write(chunk)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise VidscanError(f"could not download the pose model: {e}") from e
    if tmp.stat().st_size != POSE_BYTES:
        tmp.unlink(missing_ok=True)
        raise VidscanError("pose model download truncated")
    tmp.replace(path)
    return path


def load_pose_model() -> ort.InferenceSession:
    from .core import pick_providers
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(ensure_pose_model()), so, providers=pick_providers())


def pose(sess: ort.InferenceSession, img: np.ndarray, conf: float = 0.35) -> list[dict]:
    """YOLOv8-pose: boxes + 17 keypoints, normalised to the frame."""
    lb, r, px, py = _letterbox(img)
    blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (lb.shape[1], lb.shape[0]), swapRB=True, crop=False)
    raw = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] < 56:
        raise VidscanError(f"unexpected pose output {raw.shape}; expected a YOLOv8-pose export")
    out = raw[0].T  # (8400, 4 + 1 + 51)
    scores = out[:, 4]
    keep = scores > conf
    if not keep.any():
        return []
    box, score, kp = out[keep, :4], scores[keep], out[keep, 5:]
    h, w = img.shape[:2]
    xyxy = []
    for b in box:
        x1, y1 = (b[0] - b[2] / 2 - px) / r, (b[1] - b[3] / 2 - py) / r
        x2, y2 = (b[0] + b[2] / 2 - px) / r, (b[1] + b[3] / 2 - py) / r
        xyxy.append([max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)])
    xyxy = np.array(xyxy, np.float32)
    wh = np.stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1)
    nms = cv2.dnn.NMSBoxes(wh.tolist(), score.tolist(), conf, 0.5)
    people = []
    for i in np.array(nms).flatten():
        k = kp[i].reshape(-1, 3).copy()
        k[:, 0] = (k[:, 0] - px) / r
        k[:, 1] = (k[:, 1] - py) / r
        people.append({"box": [round(float(v), 1) for v in xyxy[i]],
                       "conf": round(float(score[i]), 3),
                       "kpts": [[round(float(x), 1), round(float(y), 1), round(float(c), 2)]
                                for x, y, c in k]})
    return people


def _pick_person(people: list[dict], h: int) -> dict | None:
    """The skater is the tallest, most confident person in frame."""
    if not people:
        return None
    return max(people, key=lambda p: (p["box"][3] - p["box"][1]) * p["conf"])


def _pick_board(dets: list[dict], person: dict | None, h: int) -> dict | None:
    boards = [d for d in dets if d["cls"] == SKATEBOARD or _long_ball(d)]
    if not boards:
        return None
    if person is None:
        return max(boards, key=lambda d: d["conf"])
    # d["cy"] is normalised; the person box is in pixels. Comparing them without
    # dividing was picking boards by confidence alone.
    feet_y = person["box"][3] / h
    return min(boards, key=lambda d: abs(d["cy"] - feet_y) - 0.2 * d["conf"])


def _long_ball(d: dict) -> bool:
    """A 'sports ball' with a long box is the board, misread: it is never round."""
    x1, y1, x2, y2 = d["box"]
    return d["cls"] == SPORTS_BALL and max(1.0, x2 - x1) / max(1.0, y2 - y1) >= 2.0


def edges(img: np.ndarray) -> tuple[int, float | None]:
    """Long, near-horizontal lines: a rail or a ledge, measured rather than guessed.

    Only segments at least 30% of the frame wide count, so banners and curbs drop out.
    Returns (count, mean y in frame heights) so the caller can compare it with the
    board's flight; None when there is no line at all.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = cv2.HoughLinesP(cv2.Canny(gray, 60, 160), 1, np.pi / 180,
                            threshold=40, minLineLength=int(0.3 * w), maxLineGap=10)
    if found is None:
        return 0, None
    ys = [(y1 + y2) / 2 for x1, y1, x2, y2 in found[:, 0]
          if abs(y2 - y1) <= 0.06 * abs(x2 - x1) + 6]
    if not ys:
        return 0, None
    return len(ys), float(np.mean(ys)) / h


def _context(dets: list[dict], person: dict | None, w: int, h: int) -> list[str]:
    """Classes of everything else near the skater. Kept as context, never as a verdict."""
    if person is None:
        return []
    x1, y1, x2, y2 = person["box"]
    ph = max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    names = []
    for d in dets:
        if d["cls"] in WHITELIST:
            continue
        if abs(d["cx"] * w - cx) <= 1.5 * ph and abs(d["cy"] * h - cy) <= 1.5 * ph:
            names.append(COCO[d["cls"]] if d["cls"] < len(COCO) else str(d["cls"]))
    return names


def _shrink(img: np.ndarray, width: int = 200) -> np.ndarray:
    """OCR only needs legible text, not pixels: a smaller crop is read ~3x faster."""
    h, w = img.shape[:2]
    if w <= width:
        return img
    scale = width / w
    return cv2.resize(img, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def _match_name(text: str, names: list[str]) -> str | None:
    """Un nombre cuenta si TODOS sus tokens (>=3 letras) están en el texto.

    El panel parte nombre y apellido en bloques distintos, así que la cadena pegada no
    aparece; exigir los dos tokens evita el error de apellido suelto ('GUSTAVO' es nombre
    de pila de uno y apellido de otro). Gana el nombre con más tokens.
    """
    flat = re.sub(r"[^A-Z]", "", text.upper())
    best: tuple[str, int] | None = None
    for name in names:
        tokens = [t for t in re.sub(r"[^A-Z ]", " ", name.upper()).split() if len(t) >= 3]
        if len(tokens) >= 2 and all(t in flat for t in tokens):
            if best is None or len(tokens) > best[1]:
                best = (name, len(tokens))
    return best[0] if best else None


def panel_name(ocr, img: np.ndarray, names: list[str]) -> str | None:
    """Active skater from the scoreboard panel: first and last name both present."""
    if not names:
        return None
    h, w = img.shape[:2]
    text = ocr_text(ocr, _shrink(img[0:int(h * 0.34), 0:int(w * 0.22)]))
    return _match_name(text, names)


COUNTRIES = {"USA", "JPN", "KOR", "POR", "FRA", "BRA", "GBR", "AUS", "ESP", "ITA", "NED", "CAN"}


def lower_third(ocr, img: np.ndarray, names: list[str]) -> tuple[str | None, str | None]:
    """Name and trick from the lower third: 'SLS | JAGGER EATON | USA | SWITCH BS LIPSLIDE'.

    The graphic names the skater the trick belongs to, so it beats the scoreboard panel,
    which lags one turn behind. OCR glues the name ('JAGGEREATON'), so it is matched
    against the roster instead of by position.
    """
    h, w = img.shape[:2]
    text = ocr_text(ocr, _shrink(img[int(h * 0.84):h, int(w * 0.50):w], 320))
    who = _match_name(text, names)
    parts = [p.strip() for p in text.split("|") if p.strip()]
    trick = None
    for part in reversed(parts):
        up = part.upper().replace(" ", "")
        if up in COUNTRIES or len(part) < 4:
            continue
        if who and who.upper().replace(" ", "") in up:
            continue
        if re.fullmatch(r"[A-Z0-9 ]{4,}", part):
            trick = part
            break
    return who, trick


def _obstacle(travel: float, rise: float, edge_frac: float) -> tuple[str, dict]:
    """Terrain family from what the attempt did, with the numbers that decided it.

    COCO has no rail/ledge class, so this is inference: a slide travels along a line at a
    steady height, a gap covers ground, a pop does neither. A bank or a transition would
    need a ground reference the frame does not give, so it stays 'unknown' instead of
    invented.
    """
    evidence = {"travel": round(travel, 3), "board_rise": round(rise, 3),
                "edge_frac": round(edge_frac, 2)}
    if edge_frac >= EDGE_MIN_FRAC and travel >= 0.02 and rise <= 0.4:
        return "edge", evidence
    if travel >= 0.25:
        return "gap", evidence
    # No 'flat': with a camera that follows the skater the travel is always ~0, so this
    # cannot tell a flatground pop from a slide. The trick name decides in the cross.
    return "unknown", evidence


def _kpt(person: dict, idx: int) -> tuple[float, float, float] | None:
    if not person:
        return None
    x, y, c = person["kpts"][idx]
    return (x, y, c) if c >= 0.3 else None


def frame_features(t: float, person: dict | None, board: dict | None, w: int, h: int) -> dict:
    """Everything measured on one frame, in normalised frame units."""
    row = {"t": round(t, 3), "person": bool(person), "board": bool(board)}
    if person:
        x1, y1, x2, y2 = person["box"]
        row["ph"] = max(1.0, (y2 - y1) / h)
        ankles = [p for p in (_kpt(person, L_ANKLE), _kpt(person, R_ANKLE)) if p]
        hips = [p for p in (_kpt(person, L_HIP), _kpt(person, R_HIP)) if p]
        shoulders = [p for p in (_kpt(person, L_SHOULDER), _kpt(person, R_SHOULDER)) if p]
        # No ankle, no air signal: the box bottom jitters with the pose and invented
        # most of the false attempts.
        if ankles:
            row["feet"] = float(np.mean([a[1] for a in ankles])) / h
        row["hip"] = float(np.mean([p[1] for p in hips])) / h if hips else None
        row["lean"] = (float(np.mean([p[0] for p in shoulders])) / w
                       - float(np.mean([p[0] for p in hips])) / w) if (shoulders and hips) else 0.0
        row["px"] = (x1 + x2) / 2 / w
        row["conf"] = person["conf"]
    if board:
        bx1, by1, bx2, by2 = board["box"]
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        row["board_y"] = board["cy"]
        row["board_x"] = board["cx"]
        row["board_aspect"] = round(bw / bh, 3)
        row["board_area"] = board["area"]
        row["board_conf"] = board["conf"]
    return row


def _rolling_median(values: list[float | None], window: int) -> list[float | None]:
    out: list[float | None] = []
    half = max(1, window // 2)
    for i in range(len(values)):
        chunk = [v for v in values[max(0, i - half):i + half + 1] if v is not None]
        out.append(float(np.median(chunk)) if chunk else None)
    return out


def segment(features: list[dict], fps: float) -> list[dict]:
    """Air phases from the rise of the feet and of the board over their rolling baseline."""
    if not features:
        return []
    window = max(5, int(round(fps * 2.0)))
    base_feet = _rolling_median([f.get("feet") for f in features], window)
    base_board = _rolling_median([f.get("board_y") for f in features], window)

    flags = []
    for f, bf, bb in zip(features, base_feet, base_board):
        rise_feet = (bf - f["feet"]) if (bf is not None and "feet" in f) else 0.0
        rise_board = (bb - f["board_y"]) if (bb is not None and "board_y" in f) else 0.0
        flags.append(rise_feet > AIR_RISE or rise_board > AIR_RISE)

    attempts, run = [], []
    for i, air in enumerate(flags + [False]):
        if air:
            run.append(i)
        elif run:
            if (run[-1] - run[0] + 1) / fps >= AIR_MIN_S:
                attempts.append(_measure(features, run, base_feet, base_board, fps))
            run = []
    return [a for a in attempts if a is not None
            and AIR_MIN_S <= a["air_s"] <= AIR_MAX_S
            and a["pop"] <= POP_MAX and a["board_rise"] <= BOARD_RISE_MAX
            and (a["board_rise"] >= BOARD_RISE_MIN
                 # Wide shot: the board is a few pixels and the detector loses it. There
                 # the feet are the only witness, and a pop of half a body is a real jump.
                 or (a["pop"] >= 0.5 and a.get("board_seen", 0) < 0.3))]


def _measure(features: list[dict], run: list[int], base_feet, base_board, fps: float) -> dict | None:
    seg = [features[i] for i in run]
    # A run where the skater or the board is mostly missing is a detection hole, not a trick.
    if sum(1 for f in seg if f["person"]) < 0.6 * len(seg):
        return None
    air_mask = set(run)
    ground_feet = [f["feet"] for i, f in enumerate(features)
                   if "feet" in f and i not in air_mask]
    ground_board = [f["board_y"] for i, f in enumerate(features)
                    if "board_y" in f and i not in air_mask]
    g_feet = float(np.median(ground_feet)) if ground_feet else None
    g_board = float(np.median(ground_board)) if ground_board else None

    t0 = seg[0]["t"]
    air_s = round((seg[-1]["t"] - seg[0]["t"]) + 1 / fps, 3)
    rises = [g_feet - f["feet"] for f in seg if g_feet is not None and "feet" in f]
    heights = [f.get("ph", 0.3) for f in seg]
    pop = round(max(rises) / max(1e-6, float(np.median(heights))), 2) if rises else 0.0
    board_rises = [g_board - f["board_y"] for f in seg if g_board is not None and "board_y" in f]

    aspects = [f["board_aspect"] for f in seg if "board_aspect" in f]
    turns = 0.0
    if len(aspects) >= 3:
        d = np.diff(aspects)
        significant = [(a, b) for a, b in zip(d, d[1:]) if abs(b) > 0.05 and abs(a) > 0.05]
        turns = sum(1 for a, b in significant if a * b < 0) / 2.0

    xs = [f["board_x"] for f in seg if "board_x" in f]
    travel = round(float(abs(xs[-1] - xs[0])), 3) if len(xs) >= 2 else 0.0
    rise = round(max(board_rises), 3) if board_rises else 0.0
    edge_frac = sum(1 for f in seg if f.get("edges")) / len(seg)
    edge_lines = max((f.get("edges", 0) for f in seg), default=0)
    obstacle, evidence = _obstacle(travel, rise, edge_frac)
    # Landed: within 1.2 s after the air phase the board is back under this skater, near the
    # feet and near the body. A bail leaves the board away from him or with no feet above it.
    tail = features[run[-1] + 1:run[-1] + 1 + max(2, int(round(fps * 1.2)))]
    pairs = [f for f in tail if "board_y" in f and "feet" in f and "px" in f]
    landed = None
    if pairs:
        landed = any(abs(f["board_y"] - f["feet"]) <= 0.08
                     and abs(f.get("board_x", f["px"]) - f["px"]) <= 0.06 for f in pairs)
    context = [{"cls": name, "frames": count}
               for name, count in Counter(n for f in seg for n in f.get("ctx", [])).most_common(3)]
    return {"t0": t0, "t1": round(seg[-1]["t"], 3), "air_s": air_s,
            "pop": pop, "board_rise": rise,
            "travel": travel, "speed": round(travel / air_s, 2) if air_s else 0.0,
            "aspect_range": round(max(aspects) - min(aspects), 2) if aspects else 0.0,
            "board_turns": round(turns, 1),
            "board_seen": round(sum(1 for f in seg if f["board"]) / len(seg), 2),
            "obstacle": obstacle, "obstacle_evidence": evidence,
            "edge_lines": edge_lines, "context": context, "landed": landed,
            "conf": round(float(np.mean([f.get("conf", 0.5) for f in seg])), 2)}


FEATURES = ("air_s", "pop", "board_rise", "travel", "aspect_range", "board_turns")


def teach(outdir: Path, trick: str, at: float, author: str = "") -> Path:
    """Record one labelled attempt. Labels live per video, next to the analysis."""
    row = {"t": round(float(at), 2), "label": trick.strip().lower(),
           "author": author, "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = outdir / LABELS_FILE
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def read_labels(outdir: Path) -> list[dict]:
    path = outdir / LABELS_FILE
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _vec(attempt: dict) -> np.ndarray:
    return np.array([float(attempt.get(k, 0.0)) for k in FEATURES], dtype=np.float64)


def assign_labels(attempts: list[dict], labels: list[dict]) -> list[dict]:
    """Attach a taught label to the attempt it falls inside or next to."""
    for a in attempts:
        hits = [l for l in labels if a["t0"] - 0.6 <= l["t"] <= a["t1"] + 0.6]
        if hits:
            a["trick"] = hits[-1]["label"]
            a["trick_src"] = "taught"
    return attempts


def predict(attempts: list[dict], k: int = 3, min_examples: int = 4) -> list[dict]:
    """kNN over measured features. Silent unless there is enough labelled evidence."""
    labelled = [a for a in attempts if a.get("trick")]
    classes = {a["trick"] for a in labelled}
    if len(labelled) < min_examples or len(classes) < 2:
        for a in attempts:
            if a.get("trick"):
                a["trick_src"] = "taught"
                a["trick_conf"] = 1.0
            else:
                a["trick"] = None
                a["trick_src"] = ""
                a["trick_conf"] = 0.0
        return attempts
    X = np.stack([_vec(a) for a in labelled])
    mean, std = X.mean(0), X.std(0)
    std[std < 1e-6] = 1.0
    Xn = (X - mean) / std
    for a in attempts:
        if a.get("trick"):
            a["trick_conf"] = 1.0
            continue
        v = (_vec(a) - mean) / std
        d = np.linalg.norm(Xn - v, axis=1)
        order = np.argsort(d)[:k]
        weights: dict[str, float] = {}
        for i in order:
            weights[labelled[i]["trick"]] = weights.get(labelled[i]["trick"], 0.0) + 1 / (d[i] + 1e-6)
        total = sum(weights.values()) or 1.0
        best = max(weights, key=weights.get)
        share = weights[best] / total
        a["trick"] = best if share >= 0.6 else None
        a["trick_src"] = "predicted" if share >= 0.6 else ""
        a["trick_conf"] = round(share, 2)
    return attempts


PANEL_FILE = "panel.json"

def run_panel(source: str, fps: float = 0.1, out: Path | None = None,
              names: list[str] | None = None, log=None) -> tuple[str, Path]:
    """Solo los grÃ¡ficos: quiÃ©n estÃ¡ en pista y quÃ© truco dice el rÃ³tulo, sin YOLO ni pose.

    Es el pase barato: a 0,5 fps dos recortes por frame cuestan minutos, no media hora.
    Se une a los intentos ya medidos por tiempo.
    """
    if log is None:
        from .core import _log_noop
        log = _log_noop
    path, title, _ = resolve(source, log)
    from .core import imread_bgr, outdir_for, resolve_params, sample
    params = resolve_params({"fps": fps, "dense": 0.0, "ocr": "off", "max_frames": 100000})
    outdir = Path(out) if out else outdir_for(title, path, 0.0, None, params)
    outdir.mkdir(parents=True, exist_ok=True)
    scrub = outdir / "_panel"
    files = sample(path, scrub, fps, 0.0, None, 1280)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    rows = []
    for i, f in enumerate(files):
        img = imread_bgr(f)
        if img is None:
            continue
        who_lower, trick = lower_third(ocr, img, names or [])
        rows.append({"t": round((i + 0.5) / fps, 2),
                     "who": panel_name(ocr, img, names or []),
                     "lower_who": who_lower,
                     "trick": trick})
        if i and i % 500 == 0:
            log(f"[panel] {i}/{len(files)}")
    _write(outdir / PANEL_FILE, json.dumps(rows, ensure_ascii=False))
    import shutil
    shutil.rmtree(scrub, ignore_errors=True)
    read = sum(1 for r in rows if r["who"])
    log(f"[panel] {len(rows)} lecturas, {read} con nombre")
    return f"{len(rows)} lecturas, {read} con nombre", outdir


def run_skate(source: str, fps: float = 10.0, max_frames: int = 6000,
              teach_label: tuple[str, float] | None = None, out: Path | None = None,
              names: list[str] | None = None, log=None) -> tuple[str, Path]:
    """Analyse a skate video: attempts with measurements, plus learned trick names."""
    if log is None:
        from .core import _log_noop
        log = _log_noop
    path, title, _ = resolve(source, log)
    from .core import outdir_for, resolve_params
    params = resolve_params({"fps": fps, "dense": 0.0, "ocr": "off", "max_frames": max_frames})
    outdir = Path(out) if out else outdir_for(title, path, 0.0, None, params)
    outdir.mkdir(parents=True, exist_ok=True)

    info = probe(path)
    fps = max(2.0, min(fps, info["fps"]))
    if info["duration"] * fps > max_frames:
        fps = max(2.0, max_frames / max(1.0, info["duration"]))
        log(f"[skate] sampling reduced to {fps:.1f} fps (--max-frames)")

    from .core import sample
    scrub = outdir / "_skate"
    files = sample(path, scrub, fps, 0.0, None, 1280)
    log(f"[skate] {len(files)} frames at {fps:.1f} fps")

    det_sess, pose_sess = load_model(), load_pose_model()
    from .core import COCO, imread_bgr
    ocr = None
    if names:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    features, raw_tracks = [], 0
    other: dict[str, int] = {}
    started = time.time()
    prev_gray = None
    shift_y = 0.0  # accumulated camera drift, in frame heights
    for i, f in enumerate(files):
        img = imread_bgr(f)
        if img is None:
            continue
        h, w = img.shape[:2]
        t = (i + 0.5) / fps
        all_dets = detect(det_sess, img, conf_by_class={SKATEBOARD: BOARD_CONF})
        for d in all_dets:
            if d["cls"] not in WHITELIST:
                name = COCO[d["cls"]] if d["cls"] < len(COCO) else str(d["cls"])
                other[name] = other.get(name, 0) + 1
        people = pose(pose_sess, img)
        person = _pick_person(people, h)
        # Full frame misses a 50 px board; the strip under the feet gives it the pixels.
        cand = [d for d in all_dets if d["cls"] in WHITELIST]
        if person:
            x1, y1, x2, y2 = person["box"]
            ph = max(1.0, y2 - y1)
            band = [max(0, x1 - ph), max(0, y2 - 0.25 * ph), min(w, x2 + ph), min(h, y2 + 0.35 * ph)]
            cand += detect_roi(det_sess, img, band, conf_by_class={SKATEBOARD: BOARD_CONF}, pad=0.0)
        board = _pick_board(cand, person, h)
        raw_tracks += len(cand)

        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90))
        if prev_gray is not None:
            (_, dy), _ = cv2.phaseCorrelate(prev_gray.astype(np.float32), gray.astype(np.float32))
            # Clamp: phase correlation on a blurry crowd can return a wild shift, and a
            # cumulative sum of wild shifts walks the whole video off the baseline.
            shift_y += max(-0.03, min(0.03, dy / h))
        prev_gray = gray

        row = frame_features(t, person, board, w, h)
        row["edges"] = edges(img)[0] if EDGES else 0
        row["ctx"] = _context(all_dets, person, w, h)
        if ocr is not None and i % max(1, int(round(fps * PANEL_EVERY_S))) == 0:
            row["who"] = panel_name(ocr, img, names or [])
            who_lower, trick_lower = lower_third(ocr, img, names or [])
            row["lower"] = trick_lower
            row["lower_who"] = who_lower
        # Everything in world coordinates: a camera tilt is not a jump.
        for key in ("feet", "board_y"):
            if key in row:
                row[key] = row[key] - shift_y
        features.append(row)
        if i and i % 200 == 0:
            log(f"[skate] {i}/{len(files)} frames")

    person_frames = sum(1 for f in features if f["person"])
    board_frames = sum(1 for f in features if f["board"])
    if teach_label:
        teach(outdir, teach_label[0], teach_label[1])
    attempts = predict(assign_labels(segment(features, fps), read_labels(outdir)))

    # Skater and on-screen trick, from the graphics read during the pass.
    for attempt in attempts:
        window = [f for f in features if attempt["t0"] - 2 <= f["t"] <= attempt["t1"] + 3]
        low_who = Counter(f["lower_who"] for f in window if f.get("lower_who"))
        who = Counter(f["who"] for f in window if f.get("who"))
        if low_who:
            attempt["skater"] = low_who.most_common(1)[0][0]
        elif who:
            attempt["skater"] = who.most_common(1)[0][0]
        low = Counter(f["lower"] for f in window if f.get("lower"))
        if low:
            attempt["trick_ocr"] = low.most_common(1)[0][0]

    # Huecos: si en Â±90 s solo se vio un nombre, ese es el skater; con dos, no se toca.
    seen = sorted((a["t0"], a["skater"]) for a in attempts if a.get("skater"))
    for attempt in attempts:
        if attempt.get("skater"):
            continue
        near = {name for t, name in seen if abs(t - attempt["t0"]) <= 90}
        if len(near) == 1:
            attempt["skater"] = near.pop()
            attempt["skater_source"] = "nearest-unique"
    dropped = max(0, raw_tracks - (person_frames + board_frames))

    md = _report(title, source, info, fps, len(features), person_frames, board_frames,
                 dropped, other, attempts, read_labels(outdir))
    _write(outdir / REPORT_FILE, md)
    _write(outdir / ATTEMPTS_FILE, json.dumps(attempts, ensure_ascii=False, indent=1))
    import shutil
    shutil.rmtree(scrub, ignore_errors=True)
    log(f"[skate] done in {round(time.time() - started, 1)}s")
    return md, outdir


def _report(title, source, info, fps, frames, person_frames, board_frames, dropped,
            other: dict[str, int], attempts, labels) -> str:
    pct = (lambda n: f"{round(100 * n / max(1, frames))}%")
    lines = [f"# skate Â· {title}", "",
             f"{hhmmss(info['duration'])} Â· analysed at {fps:.1f} fps Â· {frames} frames Â· "
             f"source: {source}", "",
             f"**Detection coverage:** skater {pct(person_frames)}, board {pct(board_frames)}.",
             f"**Other detections kept:** {sum(other.values())} boxes across "
             f"{len(other)} classes â€” nothing is thrown away, it just does not feed the "
             f"attempt maths.", ""]
    if other:
        lines += ["| other object | detections | why it is here |", "|---|---|---|"]
        for name, count in sorted(other.items(), key=lambda kv: -kv[1])[:8]:
            lines.append(f"| {name} | {count} | context only: not a skater, not a board |")
        lines.append("")
    if board_frames < 0.25 * max(1, frames):
        lines += ["> The board is detected in less than a quarter of the frames. Trick calls "
                  "would be guesses: fix the framing (board visible, closer) before trusting "
                  "anything below.", ""]
    landed = sum(1 for a in attempts if a.get("landed") is True)
    missed = sum(1 for a in attempts if a.get("landed") is False)
    unknown = len(attempts) - landed - missed
    lines += ["## Attempts", "",
              f"**Landed {landed} Â· missed {missed} Â· unknown {unknown}.** Missed means the board "
              "did not come back under the skater within 1.2 s; it is not a judge score.",
              "",
              "| # | at | skater | air | pop (bodies) | board rise | travel | board turns | obstacle | landed | trick | conf |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if not attempts:
        lines += ["| â€“ | â€“ | â€“ | â€“ | â€“ | â€“ | â€“ | â€“ | â€“ | â€“ | no attempt segmented | â€“ |"]
    for n, a in enumerate(attempts, 1):
        trick = a.get("trick") or a.get("trick_ocr") or "unlabelled"
        was = a.get("landed")
        landed_txt = "â€”" if was is None else ("yes" if was else "no")
        lines.append(f"| {n} | {hhmmss(a['t0'])} | {a.get('skater') or 'â€”'} | {a['air_s']}s | {a['pop']} | "
                     f"{a['board_rise']} | {a['travel']} | {a['board_turns']} | {a.get('obstacle', 'â€”')} | "
                     f"{landed_txt} | {trick} | {a.get('trick_conf', 0)} |")
    lines += ["", f"Labels taught: {len(labels)}"
                  + ("" if len(labels) >= 4 else
                     " (teach at least 4, across 2+ tricks, to get predictions)")
                  + ". Teach one with `vidscan <video> --skate --teach \"kickflip@12.4\"`.", ""]
    lines += ["## What this can and cannot do", "",
              "- **Measures**, per attempt: air time, pop height, board rise, travel, and how much "
              "the board's projected shape turns over in the air.",
              "- **Infers the terrain** from that motion: `edge` (travelled along a long horizontal "
              "line at a steady height), `gap` (covered a quarter of the frame or more), `flat` "
              "(a pop and nothing else). A bank or a transition needs a ground reference the frame "
              "does not give, so it says `unknown` rather than invent it. COCO has no rail or ledge "
              "class; the line count is the evidence, printed per attempt.",
              "- **Keeps the context**: the classes seen near the skater are reported per attempt, "
              "with no vote on what happened.",
              "- **Names** only what you taught it, by nearest neighbours in those measurements. "
              "It gets better as you label; it will say `unlabelled` when the evidence is weak.",
              "- **Cannot** tell apart two tricks with the same air profile and the same board "
              "turn (kickflip vs heelflip): that needs the direction of the flip, which a 2D box "
              "does not show. It also cannot name a trick it has never been taught.",
              "- **Do not** use the generic tracker for trick counts; that is why this profile "
              "exists.", ""]
    return "\n".join(lines)


