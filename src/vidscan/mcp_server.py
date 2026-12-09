#!/usr/bin/env python3
"""Servidor MCP `vidscan` — ojos locales para agentes.

Reconocimiento 100% local (0 tokens de IA): YOLOv8n + DirectML/CUDA/CoreML/CPU,
flujo optico DIS y OCR RapidOCR. El agente pregunta; el video se procesa una vez y
queda cacheado en VIDSCAN_HOME.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import __version__
from . import core as v

srv = MCPServer(
    "vidscan",
    version=__version__,
    instructions=(
        "Percepcion de video local y gratuita. Para un link o archivo usa video_index "
        "primero (construye el indice la primera vez, puede tardar). Luego pregunta con "
        "video_text (texto en pantalla), video_tracks (quien/que se mueve, donde, hacia "
        "donde y cuando), video_events (detalle frame a frame de un tramo) y video_frames "
        "(rutas de imagenes para mirarlas con tu propia vision)."
    ),
)

CACHE: dict[str, Path] = {}


def _dir(source: str, fps: float = 1.0, dense: float = 4.0, time_range: str = "") -> Path:
    t0, t1 = v.parse_range(time_range)
    key = f"{source}|{fps}|{dense}|{t0}|{t1}"
    if key in CACHE:
        return CACHE[key]
    d = v.ensure(source, fps=fps, dense=dense, t0=t0, t1=t1)
    CACHE[key] = d
    return d


def _rows(d: Path):
    with (d / "detections.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _tracks(d: Path) -> list[dict]:
    p = d / "tracks.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@srv.tool()
def video_index(source: str, fps: float = 1.0, dense: float = 4.0, time_range: str = "") -> str:
    """Indice completo de un video (URL o ruta): objetos, trayectorias, actividad y texto.

    source: link http(s) o ruta de archivo. fps: barrido (1 = un frame por segundo).
    dense: fps extra en las ventanas con accion (0 desactiva). time_range: 'mm:ss-mm:ss'.
    """
    d = _dir(source, fps, dense, time_range)
    md = (d / "index.md").read_text(encoding="utf-8")
    return f"{md}\n\ncarpeta: {d}"


@srv.tool()
def video_text(source: str, pattern: str = "", time_range: str = "") -> str:
    """Texto leido en pantalla (OCR): HUD, marcadores, subtitulos quemados, titulos.

    pattern: regex opcional para filtrar lineas. time_range: 'mm:ss-mm:ss'.
    """
    d = _dir(source, 1.0, 4.0, time_range)
    t0, t1 = v.parse_range(time_range)
    end = t1 if t1 is not None else float("inf")
    rx = re.compile(pattern, re.I) if pattern else None
    lines = []
    for f in _rows(d):
        if f.get("text") and t0 <= f["t"] <= end and (rx is None or rx.search(f["text"])):
            lines.append(f"{v.hhmmss(f['t'])} {f['text']}")
    if not lines:
        return "Sin texto reconocido en ese tramo (o el OCR estaba en 'off')."
    return (f"{len(lines)} lineas con texto\n" + "\n".join(lines[:400])
            + ("\n..." if len(lines) > 400 else ""))


@srv.tool()
def video_tracks(source: str, label: str = "", min_seg: float = 1.5, max_tracks: int = 40) -> str:
    """Trayectorias: que objeto/persona, desde/hasta cuando, direccion, velocidad y area.

    label: filtra por clase COCO ('person', 'sports ball', 'car'...). min_seg: segundos minimos.
    """
    d = _dir(source)
    tr = [t for t in _tracks(d) if t["seg"] >= min_seg and (not label or t["cls"] == label)]
    if not tr:
        return f"Sin trayectorias con seg>={min_seg}" + (f" de '{label}'" if label else "") + "."
    tr.sort(key=lambda t: -t["seg"])
    out = [f"{len(tr)} trayectorias (seg>= {min_seg})",
           "id | objeto | desde-hasta | seg | frames | direccion | vel/ancho/s | area"]
    for t in tr[:max_tracks]:
        out.append(f"{t['id']} | {t['cls']} | {v.hhmmss(t['t0'])}-{v.hhmmss(t['t1'])} | {t['seg']} | "
                   f"{t['frames']} | {t['dir']} | {t['vel']} | {t['area']}")
    return "\n".join(out)


@srv.tool()
def video_events(source: str, t0: float = 0.0, t1: float = 0.0, label: str = "",
                 min_conf: float = 0.35, max_lines: int = 150) -> str:
    """Detalle por frame de un tramo: cada objeto con su posicion (x,y normalizado) y confianza.

    t0/t1 en segundos (t1=0 -> hasta el final). label: clase concreta ('sports ball').
    """
    d = _dir(source)
    end = t1 if t1 > 0 else float("inf")
    lines = []
    for f in _rows(d):
        if not (t0 <= f["t"] <= end):
            continue
        parts = []
        for det in f["dets"]:
            name = v.COCO[det["cls"]] if det["cls"] < len(v.COCO) else str(det["cls"])
            if det["conf"] < min_conf or (label and name != label):
                continue
            parts.append(f"{name}#{det.get('track', '?')} c{det['conf']} ({det['cx']},{det['cy']})")
        tag = "CORTE " if f.get("cut") else ""
        cam = f" cam({f['flow']['dx']},{f['flow']['dy']})" if f["flow"]["mag"] else ""
        lines.append(f"{v.hhmmss(f['t'])} {tag}{' | '.join(parts) or '-'}{cam}")
        if len(lines) >= max_lines:
            lines.append("... (corta el tramo o sube max_lines)")
            break
    return "\n".join(lines) or "Sin detecciones en ese tramo."


@srv.tool()
def video_frames(source: str, t0: float = 0.0, t1: float = 0.0, n: int = 6) -> str:
    """Rutas de n imagenes repartidas por el tramo, para mirarlas con tu propia vision."""
    d = _dir(source)
    end = t1 if t1 > 0 else float("inf")
    rows = [f for f in _rows(d) if t0 <= f["t"] <= end]
    if not rows:
        return "Sin frames en ese tramo."
    step = max(1, len(rows) // max(1, n))
    pick = rows[::step][:n]
    return "\n".join(f"{v.hhmmss(f['t'])} {d / 'frames' / f['file']}" for f in pick)


def main() -> None:
    srv.run()


if __name__ == "__main__":
    main()
