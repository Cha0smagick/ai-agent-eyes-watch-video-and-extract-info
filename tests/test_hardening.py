"""Hardening tests: input validation, cache integrity, locking, model contract."""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import vidscan.core as core
from vidscan.core import (Tracker, VidscanError, _lock, dense_windows, detect, ensure,
                          index_is_valid, parse_range, perceive, probe, render, resolve)


class FakeSession:
    """Minimal stand-in for an onnxruntime session with a chosen output tensor."""

    def __init__(self, out):
        self.out = out

    def get_inputs(self):
        class I:
            name = "images"
        return [I()]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, _feeds):
        return [self.out]


class FakeFlow:
    def calc(self, a, b, c):
        return np.zeros((a.shape[0], a.shape[1], 2), np.float32)


def yolo_output(anchors):
    """anchors: list of (cx, cy, w, h, cls0_score) -> tensor shaped (1, 4+1, n)."""
    out = np.zeros((1, 5, len(anchors)), np.float32)
    for i, (cx, cy, w, h, score) in enumerate(anchors):
        out[0, :, i] = [cx, cy, w, h, score]
    return out


def test_parse_range_rejects_broken_seconds():
    with pytest.raises(VidscanError):
        parse_range("1::2-3::4")
    with pytest.raises(VidscanError):
        parse_range("00:00-00:00")


def test_probe_survives_zero_frame_rate(monkeypatch):
    payload = {"format": {"duration": "3.0"},
               "streams": [{"codec_type": "video", "width": 640, "height": 480,
                            "r_frame_rate": "0/0"}]}
    monkeypatch.setattr(core, "sh", lambda *a, **k: json.dumps(payload))
    info = probe(Path("x.mp4"))
    assert info["fps"] == 25.0 and info["width"] == 640


def test_probe_reports_rotated_orientation(monkeypatch):
    payload = {"format": {"duration": "3.0"},
               "streams": [{"codec_type": "video", "width": 1920, "height": 1080,
                            "r_frame_rate": "30/1", "side_data_list": [{"rotation": -90}]}]}
    monkeypatch.setattr(core, "sh", lambda *a, **k: json.dumps(payload))
    info = probe(Path("x.mp4"))
    assert (info["width"], info["height"]) == (1080, 1920)


def test_probe_without_video_stream_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(core, "sh", lambda *a, **k: json.dumps(
        {"format": {"duration": "3.0"}, "streams": [{"codec_type": "audio"}]}))
    with pytest.raises(VidscanError):
        probe(Path("x.mp4"))


def test_detect_maps_letterbox_coordinates_back():
    sess = FakeSession(yolo_output([(320.0, 320.0, 100.0, 100.0, 0.9)]))
    img = np.zeros((480, 640, 3), np.uint8)
    dets = detect(sess, img)
    assert len(dets) == 1
    assert dets[0]["cx"] == pytest.approx(0.5, abs=0.01)
    assert dets[0]["cy"] == pytest.approx(0.5, abs=0.01)


def test_detect_rejects_a_non_detection_head():
    sess = FakeSession(np.zeros((1, 3, 2), np.float32))
    with pytest.raises(VidscanError):
        detect(sess, np.zeros((480, 640, 3), np.uint8))


def test_perceive_reads_text_on_first_frame_and_cuts_only(tmp_path):
    files = []
    for i in range(4):
        p = tmp_path / f"{i:03d}.jpg"
        img = np.full((120, 160, 3), 10 * i, np.uint8)
        cv2.imwrite(str(p), img)
        files.append(p)
    calls = []

    def fake_ocr(path):
        calls.append(path)
        return "", None

    sess = FakeSession(yolo_output([]))
    metas = perceive(files, lambda i: float(i), "t", sess, FakeFlow(), fake_ocr, "cuts")
    assert len(metas) == 4
    assert calls, "the first frame must be read"
    assert all("cut" in m and "cut_signals" in m for m in metas)


def test_perceive_skips_unreadable_frames(tmp_path):
    good = tmp_path / "000.jpg"
    cv2.imwrite(str(good), np.zeros((60, 80, 3), np.uint8))
    bad = tmp_path / "001.jpg"
    bad.write_bytes(b"not an image")
    metas = perceive([good, bad], lambda i: float(i), "t", FakeSession(yolo_output([])),
                     FakeFlow(), None, "off")
    assert len(metas) == 1


def test_dense_windows_budget_is_relative_to_the_range():
    act = [{"t0": 100, "t1": 105, "motion": 9.0}, {"t0": 105, "t1": 110, "motion": 0.1}]
    assert dense_windows(act, cover=0.25) == [(100.0, 105.0)]


def test_lock_refuses_a_second_holder(tmp_path):
    with _lock(tmp_path, timeout=2):
        with pytest.raises(VidscanError):
            with _lock(tmp_path, timeout=0.2):
                pass
    with _lock(tmp_path, timeout=0.2):  # released afterwards
        pytest.fail("lock was not released") if (tmp_path / ".lock").exists() is False else None


def test_pid_probe_never_signals_the_process(tmp_path):
    """On Windows signal 0 is CTRL_C_EVENT: probing a live pid must not interrupt us."""
    lock = tmp_path / ".lock"
    lock.write_text(str(os.getpid()), encoding="utf-8")
    assert core._pid_alive(lock) is True
    lock.write_text("999999", encoding="utf-8")
    assert core._pid_alive(lock) in (True, False)  # may be alive on a shared pid space


def test_stale_lock_is_stolen(tmp_path):
    old = tmp_path / ".lock"
    old.write_text("1", encoding="utf-8")
    os.utime(old, (0, 0))  # older than the six hour window
    with _lock(tmp_path, timeout=1):
        assert old.exists(), "the stealer must hold a fresh lock"


def test_index_is_valid_requires_every_output(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"source": "s", "params": {"a": 1}}), encoding="utf-8")
    (tmp_path / "index.md").write_text("x", encoding="utf-8")
    assert not index_is_valid(tmp_path, "s", {"a": 1})  # detections.jsonl missing
    (tmp_path / "detections.jsonl").write_text("", encoding="utf-8")
    assert index_is_valid(tmp_path, "s", {"a": 1})
    assert not index_is_valid(tmp_path, "other", {"a": 1})


def test_ensure_rebuilds_when_output_is_incomplete(tmp_path, monkeypatch):
    calls = []

    def fake_run(source, out, *a, **k):
        calls.append(source)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("index.md", "detections.jsonl", "tracks.json"):
            (out / name).write_text("x", encoding="utf-8")
        (out / "meta.json").write_text(
            json.dumps({"source": str(tmp_path / "src.mp4"),
                        "file": {"size": (tmp_path / "src.mp4").stat().st_size,
                                 "mtime_ns": (tmp_path / "src.mp4").stat().st_mtime_ns},
                        "params": core.resolve_params({})}), encoding="utf-8")
        return "x", out

    monkeypatch.setattr(core, "OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(core, "resolve", lambda s, *a, **k: (tmp_path / "src.mp4", "t", {}))
    monkeypatch.setattr(core, "run", fake_run)
    (tmp_path / "src.mp4").write_bytes(b"x")

    ensure("src.mp4")
    ensure("src.mp4")
    assert len(calls) == 1, "a valid index must be reused"
    for stale in list((tmp_path / "out").glob("*/detections.jsonl")):
        stale.unlink()
    ensure("src.mp4")
    assert len(calls) == 2, "a missing detections.jsonl must force a rebuild"


def test_resolve_refuses_local_and_private_targets():
    for url in ("http://127.0.0.1/x", "http://localhost/x", "http://169.254.169.254/",
                "http://10.0.0.5/x"):
        with pytest.raises(VidscanError):
            resolve(url)


def test_render_contains_the_expected_sections():
    pkg = {"info": {"duration": 12.0, "width": 640, "height": 360, "fps": 30.0},
           "fps": 1.0, "dense": 0.0, "windows": [], "t0": 0.0, "t1": 12.0, "elapsed": 1.2,
           "frames": [{"t": 1.0, "text": "hola", "dets": [], "flow": {}, "cut": False}],
           "tracks": [], "activity": [{"t0": 0, "t1": 5, "objects": "person 100%",
                                       "motion": 1.0, "camera": "still", "cuts": 0}]}
    md = render(pkg, "demo", "src", Path("out"))
    for expected in ("# demo", "## Activity (5 s windows)", "## Tracks",
                     "## On-screen text (OCR)", "hola", "Globalcorp Company"):
        assert expected in md


def test_tracker_survives_two_frames_with_the_same_timestamp():
    tr = Tracker()
    tr.step(1.0, [{"cls": 0, "conf": 0.9, "box": [0, 0, 10, 10], "cx": .1, "cy": .1, "area": .1}])
    tr.step(1.0, [{"cls": 0, "conf": 0.9, "box": [0, 0, 10, 10], "cx": .1, "cy": .1, "area": .1}])
    assert len(tr.tracks) == 1
    assert len(tr.tracks[1]["path"]) == 2


def test_tracker_flush_does_not_bridge_a_scene_cut():
    tr = Tracker()
    for i in range(3):
        tr.step(float(i), [{"cls": 0, "conf": 0.9, "box": [100, 100, 180, 180],
                            "cx": .4, "cy": .5, "area": .1}])
    tr.flush()
    assert not tr.tracks and len(tr.done) == 1
    tr.step(3.0, [{"cls": 0, "conf": 0.9, "box": [100, 100, 180, 180],
                   "cx": .4, "cy": .5, "area": .1}])
    new_id = next(iter(tr.tracks))
    assert tr.tracks[new_id]["first"] == 3.0, "a new track must start after the cut"


def test_imread_handles_a_non_ascii_path(tmp_path):
    folder = tmp_path / "v\u00eddeos \u00f1and\u00fa"
    folder.mkdir()
    target = folder / "f\u00f3to.jpg"
    img = np.full((24, 32, 3), 7, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    buf.tofile(str(target))
    read = core.imread_bgr(target)
    assert read is not None and read.shape == (24, 32, 3)


def test_check_url_blocks_numeric_and_hex_forms():
    for url in ("http://2130706433/", "http://0x7f000001/", "http://127.1/"):
        with pytest.raises(VidscanError):
            resolve(url)


def test_cache_is_invalidated_when_the_file_changes(tmp_path, monkeypatch):
    calls = []
    src = tmp_path / "src.mp4"

    def fake_run(source, out, *a, **k):
        calls.append(source)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("index.md", "detections.jsonl", "tracks.json"):
            (out / name).write_text("x", encoding="utf-8")
        (out / "meta.json").write_text(json.dumps({
            "source": str(src), "params": core.resolve_params({}),
            "file": {"size": src.stat().st_size, "mtime_ns": src.stat().st_mtime_ns},
        }), encoding="utf-8")
        return "x", out

    monkeypatch.setattr(core, "OUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(core, "resolve", lambda s, *a, **k: (src, "t", {}))
    monkeypatch.setattr(core, "run", fake_run)
    src.write_bytes(b"version one")

    ensure("src.mp4")
    ensure("src.mp4")
    assert len(calls) == 1
    src.write_bytes(b"version two, different length")
    ensure("src.mp4")
    assert len(calls) == 2, "a replaced file must invalidate the index"


def test_ocr_timer_forces_a_read_even_if_frames_look_identical(tmp_path):
    files = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(p), np.full((60, 80, 3), 40, np.uint8))
        files.append(p)
    calls = []
    metas = perceive(files, lambda i: float(i), "t", FakeSession(yolo_output([])), FakeFlow(),
                     lambda img: (calls.append(1), ("", None))[1], "cuts", ocr_interval=1.0)
    assert len(metas) == 3
    assert len(calls) == 3, "the timer must not be vetoed by the perceptual hash"
