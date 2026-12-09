"""Evidencia de los disparadores de OCR sobre frames ya extraidos.

Compara tres politicas sobre el mismo clip: solo cortes, solo cambio de hash, y una
cadencia fija. Sirve para decidir `--ocr` y `--ocr-interval` con numeros, no a ojo.

Uso: python scripts/calibrate_ocr.py [carpeta_de_frames]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vidscan.core import ahash, cut_signals, hamming, imread_bgr, ocr_text  # noqa: E402


def main(folder: str, every: int = 3) -> None:
    files = sorted(Path(folder).glob("*.jpg"))
    if not files:
        print(f"no frames in {folder}")
        return
    prev = None
    last_hash = None
    triggers = {"cut": 0, "hash": 0, "cadence": 0}
    texts = {"cut": set(), "hash": set()}
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    for i, f in enumerate(files):
        img = imread_bgr(f)
        if img is None:
            continue
        small = np.asarray(img, dtype=np.uint8)[::2, ::2]
        h = ahash(small)
        is_cut = False
        if prev is not None:
            is_cut, _ = cut_signals(prev, small)
        hash_hit = last_hash is None or hamming(h, last_hash) > 4
        triggers["cut"] += int(is_cut)
        triggers["hash"] += int(hash_hit)
        triggers["cadence"] += int(i % every == 0)
        if is_cut or hash_hit:
            text = ocr_text(ocr, img)
            if text:
                texts["cut" if is_cut else "hash"].add(text[:40])
        if hash_hit:
            last_hash = h
        prev = small
    print(f"frames: {len(files)}")
    print("triggers:", triggers)
    for key in ("cut", "hash"):
        print(f"distinct texts via {key}: {len(texts[key])}")
        for t in sorted(texts[key])[:5]:
            print(f"   {key:4s} | {t}")
    print(f"union: {len(texts['cut'] | texts['hash'])}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vidscan-out")
