"""Cuenta disparadores de OCR sobre frames ya extraidos: cortes vs cambio de hash vs cadencia."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vidscan.core import CUT_CORR, CUT_HIST, ahash, cut_signals, hamming, ocr_text  # noqa: E402


def main(folder: str, every: int = 3) -> None:
    files = sorted(Path(folder).glob("*.jpg"))
    prev = None
    last_hash = None
    triggers = {"cut": 0, "hash": 0, "cadence": 0}
    texts = {"cut": set(), "hash": set()}
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        h = ahash(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        is_cut = False
        if prev is not None:
            is_cut, sig = cut_signals(prev, small)
        hash_hit = last_hash is None or hamming(h, last_hash) > 4
        if is_cut:
            triggers["cut"] += 1
        if hash_hit:
            triggers["hash"] += 1
        if i % every == 0:
            triggers["cadence"] += 1
        if is_cut or hash_hit:
            t = ocr_text(ocr, str(f))
            if t:
                texts["cut" if is_cut else "hash"].add(t[:40])
        if hash_hit:
            last_hash = h
        prev = small
    print(f"frames: {len(files)}")
    print("triggers:", triggers)
    print(f"textos distintos capturados por corte: {len(texts['cut'])}")
    for t in sorted(texts["cut"])[:6]:
        print("   cut |", t)
    print(f"textos distintos capturados por hash: {len(texts['hash'])}")
    for t in sorted(texts["hash"])[:6]:
        print("   hash|", t)
    print(f"union: {len(texts['cut'] | texts['hash'])}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vidscan-out/in-mp4/frames/p1")
