#!/usr/bin/env python3
"""vidscan — ojos locales para agentes: objetos, trayectorias, movimiento y texto en video.

Coste de IA: 0. Todo el reconocimiento corre en la maquina (YOLOv8n sobre DirectML/CPU,
flujo optico DIS, OCR RapidOCR). El agente solo razona sobre la salida y, si hace
falta, abre los frames guardados con su propia vision.

Dos pases: barrido a `--fps` (def. 1) para situar la accion, y densificado a `--dense`
(def. 4) solo en las ventanas donde de verdad se mueve algo. Eso es lo que permite
seguir un balon, un speedrun o una pelea sin procesar la pelicula entera.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HOME_DIR = Path(os.environ.get("VIDSCAN_HOME") or (Path.home() / ".vidscan"))
MODEL_PATH = Path(os.environ.get("VIDSCAN_MODEL") or (HOME_DIR / "models" / "yolov8n.onnx"))
CACHE = HOME_DIR / "cache"
OUT_ROOT = Path(os.environ.get("VIDSCAN_OUT") or (Path.cwd() / "vidscan-out"))
MODEL_URL = ("https://huggingface.co/kshitijjjjjjjjjjjjjjjj/yolov8n-coco-onnx/resolve/main/yolov8n.onnx")
MODEL_BYTES = 12_851_145  # tamano exacto publicado; sirve de checksum barato

COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic light fire hydrant "
        "stop sign parking meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
        "backpack umbrella handbag tie suitcase frisbee skis snowboard sports ball kite baseball bat "
        "baseball glove skateboard surfboard tennis racket bottle wine glass cup fork knife spoon bowl "
        "banana apple sandwich orange broccoli carrot hot dog pizza donut cake chair couch potted plant "
        "bed dining table toilet tv laptop mouse remote keyboard cell phone microwave oven toaster sink "
        "refrigerator book clock vase scissors teddy bear hair drier toothbrush").split()


def sh(cmd: list[str]) -> str:
    exe = shutil.which(cmd[0])
    if not exe:
        raise RuntimeError(f"falta '{cmd[0]}' en el PATH. Instala ffmpeg y yt-dlp (ver README).")
    r = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} fallo: {r.stderr[-800:]}")
    return r.stdout


def ensure_model() -> Path:
    """Descarga el modelo YOLOv8n la primera vez (~12,8 MB) y lo cachea en VIDSCAN_HOME."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size == MODEL_BYTES:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    if tmp.stat().st_size != MODEL_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"descarga del modelo incompleta ({tmp} != {MODEL_BYTES} bytes)")
    tmp.replace(MODEL_PATH)
    return MODEL_PATH


def probe(path: Path) -> dict:
    j = json.loads(sh(["ffprobe", "-v", "error", "-print_format", "json",
                       "-show_format", "-show_streams", str(path)]))
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    return {"duration": float(j["format"].get("duration") or 0), "width": v["width"],
            "height": v["height"], "fps": num / (den or 1)}


def resolve(src: str) -> tuple[Path, str, dict]:
    if re.match(r"^https?://", src):
        CACHE.mkdir(parents=True, exist_ok=True)
        info = json.loads(sh(["yt-dlp", "--no-update", "--no-playlist", "-J", src]))
        dest = CACHE / f"{info['id']}.mp4"
        if not dest.exists():
            sh(["yt-dlp", "--no-update", "--no-playlist", "-f",
                "bv*[height<=720][ext=mp4]/b[height<=720]/b",
                "-o", str(CACHE / f"{info['id']}.%(ext)s"), src])
            made = [p for p in CACHE.glob(f"{info['id']}.*") if p.suffix != ".part"]
            if not made:
                raise RuntimeError("yt-dlp no produjo archivo")
            dest = made[0]
        return dest, info.get("title") or info["id"], info
    p = Path(src).expanduser().resolve()
    if not p.exists():
        raise SystemExit(f"no existe: {p}")
    return p, p.name, {}


def sample(src: Path, outdir: Path, fps: float, t0: float = 0.0, t1: float | None = None,
           width: int = 1280) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("*.jpg"):
        f.unlink()
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}"]
    if t1 is not None:
        cmd += ["-t", f"{max(0.1, t1 - t0):.3f}"]
    cmd += ["-i", str(src), "-vf", f"fps={fps},scale='min({width},iw)':-2", "-q:v", "3",
            str(outdir / "%06d.jpg")]
    sh(cmd)
    return sorted(outdir.glob("*.jpg"))


PROVIDERS = ("DmlExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider",
             "OpenVINOExecutionProvider", "CPUExecutionProvider")


def load_model() -> ort.InferenceSession:
    """Acelera con la primera GPU disponible; VIDSCAN_PROVIDER fuerza un backend concreto."""
    want = os.environ.get("VIDSCAN_PROVIDER")
    avail = ort.get_available_providers()
    if want:
        if want not in avail:
            raise RuntimeError(f"VIDSCAN_PROVIDER={want} no disponible. Hay: {avail}")
        provs = [want, "CPUExecutionProvider"] if want != "CPUExecutionProvider" else [want]
    else:
        provs = [p for p in PROVIDERS if p in avail] or ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(ensure_model()), so, providers=provs)


def _letterbox(img: np.ndarray, s: int = 640):
    h, w = img.shape[:2]
    r = min(s / w, s / h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    canvas = np.full((s, s, 3), 114, np.uint8)
    px, py = (s - nw) // 2, (s - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, r, px, py


def detect(sess: ort.InferenceSession, img: np.ndarray, conf: float = 0.30, iou: float = 0.45) -> list[dict]:
    lb, r, px, py = _letterbox(img)
    x = lb[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].T  # (8400, 84)
    scores, cls = out[:, 4:], out[:, 4:].argmax(1)
    sc = scores.max(1)
    m = sc > conf
    if not m.any():
        return []
    b, c, s = out[m, :4], cls[m], sc[m]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    xyxy = (xyxy - [px, py, px, py]) / r
    h, w = img.shape[:2]
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    wh = np.stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1)
    keep = cv2.dnn.NMSBoxes(wh.tolist(), s.tolist(), conf, iou)
    res = []
    for i in np.array(keep).flatten():
        x1, y1, x2, y2 = xyxy[i]
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        res.append({"cls": int(c[i]), "conf": round(float(s[i]), 3),
                    "box": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                    "cx": round(float((x1 + x2) / 2 / w), 4), "cy": round(float((y1 + y2) / 2 / h), 4),
                    "area": round(float((x2 - x1) * (y2 - y1) / (w * h)), 4)})
    return res


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Tracker:
    """Greedy IoU por clase, ventana temporal en segundos (sirve con muestreo irregular)."""
    def __init__(self, max_dt: float = 2.5):
        self.tracks: dict[int, dict] = {}
        self.done: list[dict] = []
        self.n = 0
        self.max_dt = max_dt

    def step(self, t: float, dets: list[dict]) -> list[dict]:
        for d in sorted(dets, key=lambda d: -d["conf"]):
            best, best_iou = None, 0.25
            for tid, tr in self.tracks.items():
                if tr["used"] == t or tr["cls"] != d["cls"] or (t - tr["last_t"]) > self.max_dt:
                    continue
                v = iou(tr["last"], d["box"])
                if v > best_iou:
                    best, best_iou = tid, v
            if best is None:
                self.n += 1
                best = self.n
                self.tracks[best] = {"cls": d["cls"], "first": t, "last_t": t, "used": t,
                                     "last": d["box"], "path": [], "max_area": 0.0, "conf": d["conf"]}
            tr = self.tracks[best]
            tr.update(last=d["box"], last_t=t, used=t, max_area=max(tr["max_area"], d["area"]))
            tr["path"].append((round(t, 2), d["cx"], d["cy"]))
            d["track"] = best
        for tid in [k for k, v in self.tracks.items() if (t - v["last_t"]) > self.max_dt]:
            tr = self.tracks.pop(tid)
            if len(tr["path"]) >= 2:
                self.done.append({**tr, "id": tid})
        return dets


def summarize(tr: dict) -> dict:
    p = tr["path"]
    span = max(1e-6, tr["last_t"] - tr["first"])
    dx = p[-1][1] - p[0][1]
    dy = p[-1][2] - p[0][2]
    horiz = "quieto" if abs(dx) < 0.05 else ("derecha" if dx > 0 else "izquierda")
    vert = "" if abs(dy) < 0.05 else ("/abajo" if dy > 0 else "/arriba")
    return {"id": tr["id"], "cls": COCO[tr["cls"]] if tr["cls"] < len(COCO) else str(tr["cls"]),
            "t0": round(tr["first"], 2), "t1": round(tr["last_t"], 2), "seg": round(span, 1),
            "frames": len(p), "dir": horiz + vert,
            "vel": round(float(np.hypot(dx, dy) / span), 3), "area": tr["max_area"],
            "conf": tr["conf"], "path": p}


def ahash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    bits = (small > small.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _ocr_text(ocr, img_path: str) -> str:
    """Solo texto latino/digitos con confianza alta: descarta ruido y CJK espurio."""
    r, _ = ocr(img_path)
    keep = [x[1] for x in (r or []) if float(x[2]) >= 0.6
            and re.search(r"[A-Za-z0-9ÁÉÍÓÚÜÑáéíóúüñ]", x[1])]
    return " | ".join(keep)


def perceive(files: list[Path], t_of, tag: str, sess, dis, ocr, ocr_mode: str, log=print) -> list[dict]:
    metas: list[dict] = []
    prev_gray = None
    last_hash = None
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            continue
        t = t_of(i)
        small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        flow, cut = {"dx": 0.0, "dy": 0.0, "mag": 0.0}, False
        if prev_gray is not None:
            d = np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16))
            cut = float(d.mean()) > 28
            fl = dis.calc(prev_gray, gray, None)
            med = np.median(fl.reshape(-1, 2), axis=0)
            flow = {"dx": round(float(med[0]), 2), "dy": round(float(med[1]), 2),
                    "mag": round(float(np.mean(np.abs(fl.reshape(-1, 2) - med))), 2)}
        prev_gray = gray
        texts = ""
        if ocr is not None and (ocr_mode == "all" or cut or i == 0):
            h = ahash(gray)
            if h != last_hash:
                texts = _ocr_text(ocr, str(f))
                last_hash = h
        metas.append({"t": round(t, 2), "file": f"{tag}/{f.name}", "dets": detect(sess, img),
                      "flow": flow, "cut": cut, "text": texts})
        if i and i % 100 == 0:
            log(f"[vidscan] {tag}: {i}/{len(files)} frames")
    return metas


def activity(frames_meta: list[dict], bucket: float = 5.0) -> list[dict]:
    out: dict[int, dict] = {}
    for f in frames_meta:
        k = int(f["t"] // bucket)
        b = out.setdefault(k, {"t0": k * bucket, "labels": {}, "motion": 0.0,
                               "pan": [0.0, 0.0], "n": 0, "cuts": 0})
        for name in {COCO[d["cls"]] if d["cls"] < len(COCO) else str(d["cls"]) for d in f["dets"]}:
            b["labels"][name] = b["labels"].get(name, 0) + 1
        b["motion"] += f["flow"]["mag"]
        b["pan"][0] += f["flow"]["dx"]
        b["pan"][1] += f["flow"]["dy"]
        b["n"] += 1
        b["cuts"] += int(f["cut"])
    res = []
    for k in sorted(out):
        b = out[k]
        n = max(1, b["n"])
        top = sorted(b["labels"].items(), key=lambda kv: -kv[1])[:6]
        res.append({"t0": b["t0"], "t1": b["t0"] + bucket,
                    "objetos": ", ".join(f"{k2} {round(100 * v / n)}%" for k2, v in top) or "-",
                    "mov": round(b["motion"] / n, 3),
                    "cam": "quieta" if np.hypot(b["pan"][0] / n, b["pan"][1] / n) < 0.4 else
                           f"pan {b['pan'][0]/n:+.1f},{b['pan'][1]/n:+.1f}",
                    "cortes": b["cuts"]})
    return res


def dense_windows(act: list[dict], cover: float, max_win: float = 45.0) -> list[tuple[float, float]]:
    """Ventanas donde hay accion: por encima de la mediana de movimiento, hasta `cover` del total."""
    cand = [a for a in act if a["mov"] > 0]
    if not cand:
        return []
    thr = float(np.median([a["mov"] for a in cand]))
    hot = [a for a in cand if a["mov"] > thr]
    hot.sort(key=lambda a: -a["mov"])
    picked, total = [], 0.0
    for a in hot:
        if total >= cover * max(1.0, act[-1]["t1"]):
            break
        picked.append(a)
        total += a["t1"] - a["t0"]
    picked.sort(key=lambda a: a["t0"])
    merged: list[tuple[float, float]] = []
    for a in picked:
        if merged and a["t0"] <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], a["t1"])
        else:
            merged.append((a["t0"], a["t1"]))
    return [(s, min(e, s + max_win)) for s, e in merged]


def harvest(path: Path, fps: float, t0: float, t1: float | None, ocr_mode: str,
            max_frames: int, dense: float = 0.0, cover: float = 0.25,
            width: int = 1280, scratch: Path | None = None, log=print) -> dict:
    info = probe(path)
    end = min(info["duration"], t1) if t1 else info["duration"]
    if (end - t0) * fps > max_frames:
        fps = max(0.1, max_frames / max(1.0, end - t0))
        log(f"[vidscan] muestreo ajustado a {fps:.2f} fps por --max-frames")
    scratch = scratch or (CACHE / "_frames")
    t_start = time.time()
    sess = load_model()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    ocr = None
    if ocr_mode != "off":
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()

    files = sample(path, scratch / "p1", fps, t0, end, width)
    log(f"[vidscan] pase 1: {len(files)} frames a {fps:.2f} fps")
    metas = perceive(files, lambda i: t0 + (i + 0.5) / fps, "p1", sess, dis, ocr, ocr_mode, log)

    windows = dense_windows(activity(metas), cover) if dense > fps else []
    if windows:
        log(f"[vidscan] pase 2: {len(windows)} ventanas de accion a {dense:.1f} fps")
        for w, (a, b) in enumerate(windows):
            fs = sample(path, scratch / f"p2_{w:02d}", dense, a, b, width)
            metas += perceive(fs, lambda i, a=a: a + (i + 0.5) / dense, f"p2_{w:02d}",
                              sess, dis, ocr, "off", log)
        metas.sort(key=lambda m: m["t"])

    tracker = Tracker(max_dt=max(2.5, 3.0 / max(fps, 0.1)))
    for m in metas:
        tracker.step(m["t"], m["dets"])
    allt = list(tracker.tracks.items()) + [(d["id"], d) for d in tracker.done]
    tracks = []
    for tid, tr in allt:
        if len(tr["path"]) >= 2:
            tr["id"] = tid
            tracks.append(summarize(tr))
    tracks.sort(key=lambda x: (x["t0"], x["id"]))
    log(f"[vidscan] {len(metas)} frames percibidos en {time.time()-t_start:.1f}s")
    return {"frames": metas, "tracks": tracks, "activity": activity(metas), "info": info,
            "fps": fps, "dense": dense if windows else 0, "windows": windows,
            "t0": t0, "t1": end, "elapsed": round(time.time() - t_start, 1), "scratch": scratch}


def hhmmss(t: float) -> str:
    t = max(0, int(t))
    return f"{t//3600:02d}:{t%3600//60:02d}:{t%60:02d}" if t >= 3600 else f"{t//60:02d}:{t%60:02d}"


def render(pkg: dict, title: str, source: str, outdir: Path) -> str:
    i = pkg["info"]
    d = pkg["dense"]
    lines = [f"# {title}", "",
             f"source: {source}",
             f"duracion: {hhmmss(i['duration'])} · {i['width']}x{i['height']} · "
             f"barrido {pkg['fps']:.2f} fps" + (f" + accion {d:.1f} fps" if d else "") +
             f" · tramo {hhmmss(pkg['t0'])}-{hhmmss(pkg['t1'])} · {len(pkg['frames'])} frames · "
             f"{pkg['elapsed']}s de proceso",
             ""]
    if d:
        lines += ["Ventanas densificadas: " +
                  ", ".join(f"{hhmmss(a)}-{hhmmss(b)}" for a, b in pkg["windows"]), ""]
    lines += ["## Actividad por ventanas (5 s)", "",
              "| tramo | objetos | movimiento | camara | cortes |", "|---|---|---|---|---|"]
    for a in pkg["activity"]:
        lines.append(f"| {hhmmss(a['t0'])} | {a['objetos']} | {a['mov']} | {a['cam']} | {a['cortes']} |")
    lines += ["", "## Trayectorias", "",
              "| id | objeto | desde | hasta | seg | frames | direccion | vel/ancho/s | area |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t in pkg["tracks"][:60]:
        lines.append(f"| {t['id']} | {t['cls']} | {hhmmss(t['t0'])} | {hhmmss(t['t1'])} | {t['seg']} | "
                     f"{t['frames']} | {t['dir']} | {t['vel']} | {t['area']} |")
    texts = [f for f in pkg["frames"] if f["text"]]
    if texts:
        lines += ["", "## Texto en pantalla (OCR)", ""]
        for f in texts[:120]:
            lines.append(f"- `{hhmmss(f['t'])}` {f['text']}")
    lines += ["", f"Detecciones frame a frame: `{outdir / 'detections.jsonl'}`",
              f"Frames: `{outdir / 'frames'}`"]
    return "\n".join(lines)


def slug_of(title: str | None, path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", (title or path.stem))[:60].strip("-") or "video"


def run(source: str, out: Path | None = None, fps: float = 1.0, t0: float = 0.0,
        t1: float | None = None, ocr_mode: str = "cuts", max_frames: int = 20000,
        dense: float = 4.0, cover: float = 0.25, quiet: bool = False) -> tuple[str, Path]:
    log = (lambda *a: None) if quiet else print
    path, title, _meta = resolve(source)
    outdir = out or (OUT_ROOT / slug_of(title, path))
    outdir.mkdir(parents=True, exist_ok=True)
    params = {"fps": fps, "t0": t0, "t1": t1, "ocr": ocr_mode,
              "max_frames": max_frames, "dense": dense, "cover": cover}
    (outdir / "meta.json").write_text(
        json.dumps({"source": source, "params": params}, ensure_ascii=False), encoding="utf-8")
    pkg = harvest(path, fps, t0, t1, ocr_mode, max_frames, dense, cover,
                  scratch=outdir / "_raw", log=log)
    md = render(pkg, title, source, outdir)
    (outdir / "index.md").write_text(md, encoding="utf-8")
    (outdir / "detections.jsonl").write_text(
        "\n".join(json.dumps(f, ensure_ascii=False) for f in pkg["frames"]), encoding="utf-8")
    (outdir / "tracks.json").write_text(json.dumps(pkg["tracks"], ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    fd = outdir / "frames"
    if fd.exists():
        for f in fd.rglob("*.jpg"):
            f.unlink()
    for f in pkg["frames"]:
        dst = fd / f["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        (pkg["scratch"] / f["file"]).replace(dst)
    for sub in sorted(pkg["scratch"].glob("*"), reverse=True):
        if sub.is_dir():
            sub.rmdir()
    pkg["scratch"].rmdir()
    return md, outdir


def secs(x: str) -> float:
    parts = [float(p) for p in x.split(":")]
    return sum(val * 60 ** i for i, val in enumerate(reversed(parts)))


def parse_range(spec: str | None) -> tuple[float, float | None]:
    """'mm:ss-mm:ss' -> (t0, t1). Vacio -> (0, None) = video completo."""
    if not spec:
        return 0.0, None
    m = re.match(r"([\d:.]+)\s*-\s*([\d:.]+)", spec)
    return (secs(m.group(1)), secs(m.group(2))) if m else (0.0, None)


def ensure(source: str, **kw) -> Path:
    """Construye el indice si hace falta y reutiliza el existente si los parametros no cambian."""
    defaults = {"fps": 1.0, "t0": 0.0, "t1": None, "ocr": "cuts",
                "max_frames": 20000, "dense": 4.0, "cover": 0.25}
    params = {**defaults, **kw}
    path, title, _ = resolve(source)
    slug = slug_of(title, path)
    if params["t0"] or params["t1"]:
        slug += f"_r{int(params['t0'])}-{int(params['t1'] or 0)}"
    outdir = OUT_ROOT / slug
    meta = outdir / "meta.json"
    if meta.exists() and (outdir / "index.md").exists():
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("params") == params:
                return outdir
        except json.JSONDecodeError:
            pass
    run(source, outdir, params["fps"], params["t0"], params["t1"], params["ocr"],
        params["max_frames"], params["dense"], params["cover"], quiet=True)
    return outdir


def selftest() -> int:
    """Autotest sin red: tracker (direccion/velocidad), modelo, OCR."""
    ok = []

    def check(name, cond, extra=""):
        ok.append(bool(cond))
        print(f"{'PASS' if cond else 'FAIL'} {name} {extra}")

    tr = Tracker()
    for i in range(11):
        tr.step(i * 1.0, [{"cls": 0, "conf": 0.9, "box": [100 + 20 * i, 100 + 10 * i, 180 + 20 * i, 180 + 10 * i],
                           "cx": 0.1 + 0.02 * i, "cy": 0.1 + 0.01 * i, "area": 0.01}])
    s = summarize({**tr.tracks[1], "id": 1})
    check("tracker: una trayectoria", len(tr.tracks) == 1, f"(tracks={len(tr.tracks)})")
    check("tracker: direccion derecha/abajo", s["dir"] == "derecha/abajo", f"({s['dir']})")
    check("tracker: velocidad ~0.022/s", 0.015 < s["vel"] < 0.03, f"({s['vel']})")

    from PIL import Image, ImageDraw, ImageFont
    tmp = CACHE / "_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    texts = ["FASE 1 inicio", "Coste 1.234,56 EUR", "Grafico subida 42%"]
    try:
        font = None
        for cand in (os.environ.get("VIDSCAN_FONT"), r"C:/Windows/Fonts/arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                     "/System/Library/Fonts/Helvetica.ttc"):
            if cand and Path(cand).exists():
                font = ImageFont.truetype(cand, 54)
                break
        font = font or ImageFont.load_default()
    except OSError:
        font = ImageFont.load_default()
    imgs = []
    for i, txt in enumerate(texts):
        im = Image.new("RGB", (1280, 720), (8, 8, 20))
        ImageDraw.Draw(im).text((70, 320), txt, fill="white", font=font)
        p = tmp / f"src{i}.png"
        im.save(p)
        imgs.append(p)
    lst = tmp / "list.txt"
    lst.write_text("\n".join(f"file '{p.as_posix()}'\nduration 2" for p in imgs), encoding="utf-8")
    vid = tmp / "selftest.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
        "-pix_fmt", "yuv420p", "-r", "5", str(vid)])

    sess = load_model()
    check("modelo: carga y decodifica", detect(sess, np.full((480, 640, 3), 20, np.uint8)) == [],
          f"({sess.get_providers()[0]})")

    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    files = sample(vid, tmp / "frames", 1.0)
    got = " ".join(_ocr_text(ocr, str(f)) for f in files).lower().replace(" ", "")
    hits = [t for t in texts if t.lower().replace(" ", "") in got]
    check("OCR: 3/3 textos del clip sintetico", len(hits) == 3, f"({len(hits)}/3 en {len(files)} frames)")
    print(f"\n{sum(ok)}/{len(ok)} comprobaciones OK")
    return 0 if all(ok) else 1
