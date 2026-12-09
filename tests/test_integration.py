"""Integration: real ffmpeg, real model, no network. Skipped when ffmpeg is absent."""
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from vidscan.core import ensure, harvest, probe, sample

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                       reason="ffmpeg/ffprobe not installed"),
]


def make_clip(path: Path, seconds: float = 6.0, fps: int = 10) -> Path:
    """Two scenes with a moving square; hard cut in the middle."""
    d = path.parent / "_src"
    d.mkdir(exist_ok=True)
    entries = []
    n = 0
    for scene, color in enumerate([(40, 40, 160), (160, 40, 40)]):
        for k in range(int(seconds * fps / 2)):
            img = np.full((240, 320, 3), color, np.uint8)
            cv2.rectangle(img, (20 + k * 4, 100), (60 + k * 4, 140), (250, 250, 250), -1)
            p = d / f"{n:04d}.png"
            cv2.imwrite(str(p), img)
            entries.append(f"file '{p.as_posix()}'\nduration {1 / fps:.3f}")
            n += 1
    (d / "list.txt").write_text("\n".join(entries), encoding="utf-8")
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", str(d / "list.txt"), "-pix_fmt", "yuv420p", "-r", str(fps), str(path)],
                   check=True)
    shutil.rmtree(d)
    return path


def test_end_to_end_structure(tmp_path, monkeypatch):
    monkeypatch.setattr("vidscan.core.OUT_ROOT", tmp_path / "out")
    clip = make_clip(tmp_path / "clip.mp4")

    info = probe(clip)
    assert info["duration"] == pytest.approx(6.0, abs=0.3)
    assert (info["width"], info["height"]) == (320, 240)

    frames = sample(clip, tmp_path / "frames", 2.0)
    assert 10 <= len(frames) <= 14

    pkg = harvest(clip, fps=2.0, ocr_mode="off", dense=0.0,
                  scratch=tmp_path / "_scratch")
    assert len(pkg["frames"]) >= 10
    times = [f["t"] for f in pkg["frames"]]
    assert times == sorted(times), "frames must be in time order"
    cuts = [f["t"] for f in pkg["frames"] if f["cut"]]
    assert len(cuts) == 1, f"one hard cut expected, got {cuts}"
    assert 2.0 <= cuts[0] <= 4.0


def test_ensure_is_idempotent_and_writes_every_output(tmp_path, monkeypatch):
    monkeypatch.setattr("vidscan.core.OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr("vidscan.core.OUT_ROOT", tmp_path / "out")
    clip = make_clip(tmp_path / "clip.mp4")

    first = ensure(str(clip), fps=1.0, dense=0.0, ocr="off")
    for name in ("index.md", "detections.jsonl", "tracks.json", "meta.json"):
        assert (first / name).exists(), name
    assert list((first / "frames").rglob("*.jpg"))

    second = ensure(str(clip), fps=1.0, dense=0.0, ocr="off")
    assert second == first
    mtime = (first / "index.md").stat().st_mtime_ns
    ensure(str(clip), fps=1.0, dense=0.0, ocr="off")
    assert (first / "index.md").stat().st_mtime_ns == mtime, "cache hit must not rewrite"


def test_broken_file_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr("vidscan.core.OUT_ROOT", tmp_path / "out")
    bogus = tmp_path / "not-a-video.mp4"
    bogus.write_bytes(b"\x00" * 4096)
    from vidscan.core import VidscanError
    with pytest.raises(VidscanError):
        ensure(str(bogus), fps=1.0, dense=0.0, ocr="off")
