"""CLI de vidscan."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import __version__
from .core import (CACHE, HOME_DIR, MODEL_PATH, OUT_ROOT, ensure_model, load_model,
                   parse_range, run, selftest)


def doctor() -> int:
    """Comprueba que todo lo necesario esta en su sitio. Es lo primero a mirar si falla."""
    print(f"vidscan {__version__}")
    ok = True
    for binario in ("ffmpeg", "ffprobe", "yt-dlp"):
        p = shutil.which(binario)
        print(f"{'OK  ' if p else 'FALTA'} {binario}: {p or 'no esta en el PATH'}")
        ok &= bool(p)
    print(f"OK   python: {sys.version.split()[0]}")
    print(f"OK   VIDSCAN_HOME: {HOME_DIR}")
    print(f"OK   salida: {OUT_ROOT}")
    try:
        m = ensure_model()
        print(f"OK   modelo: {m} ({m.stat().st_size} bytes)")
    except Exception as e:
        ok = False
        print(f"FALTA modelo: {e}")
    try:
        s = load_model()
        print(f"OK   onnxruntime: {s.get_providers()}")
    except Exception as e:
        ok = False
        print(f"FALLA onnxruntime: {e}")
    try:
        import rapidocr_onnxruntime  # noqa: F401
        print("OK   rapidocr instalado")
    except Exception as e:
        ok = False
        print(f"FALTA rapidocr: {e}")
    print("OK" if ok else "HAY FALTAS: instala lo que marque FALTA y repite")
    return 0 if ok else 1


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(
        prog="vidscan",
        description="Percepcion local de video para agentes (0 tokens de IA)")
    ap.add_argument("source", nargs="?", help="URL http(s) o ruta de archivo")
    ap.add_argument("--out", type=Path, help=f"carpeta de salida (def. {OUT_ROOT})")
    ap.add_argument("--fps", type=float, default=1.0, help="barrido: frames por segundo (def. 1)")
    ap.add_argument("--dense", type=float, default=4.0,
                    help="fps extra en ventanas de accion (def. 4, 0 desactiva)")
    ap.add_argument("--cover", type=float, default=0.25, help="fraccion del video a densificar (def. 0.25)")
    ap.add_argument("--range", help="tramo mm:ss-mm:ss")
    ap.add_argument("--ocr", choices=["cuts", "all", "off"], default="cuts",
                    help="cuts: solo en cambios de escena (def.); all: todos los frames; off: sin OCR")
    ap.add_argument("--max-frames", type=int, default=20000)
    ap.add_argument("--selftest", action="store_true", help="autotest sin red (tracker, modelo, OCR)")
    ap.add_argument("--doctor", action="store_true", help="comprueba dependencias y modelo")
    ap.add_argument("--version", action="version", version=f"vidscan {__version__}")
    a = ap.parse_args()
    if a.doctor:
        return doctor()
    if a.selftest:
        return selftest()
    if not a.source:
        ap.print_help()
        return 2
    t0, t1 = parse_range(a.range)
    md, outdir = run(a.source, a.out, a.fps, t0, t1, a.ocr, a.max_frames, a.dense, a.cover)
    print(md)
    print(f"\n[vidscan] escrito en {outdir / 'index.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
