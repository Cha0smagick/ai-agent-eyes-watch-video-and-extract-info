"""Logic tests: no network, no ffmpeg, no model download."""
import numpy as np
import pytest

from vidscan.core import (Tracker, VidscanError, activity, cut_signals, dense_windows,
                          hamming, hhmmss, parse_range, summarize)


def _move(i, dx=20, dy=10):
    return {"cls": 0, "conf": 0.9, "box": [100 + dx * i, 100 + dy * i, 180 + dx * i, 180 + dy * i],
            "cx": 0.1 + 0.02 * i, "cy": 0.1 + 0.01 * i, "area": 0.01}


def _frame(t, labels=(), conf=0.9, mag=1.0, cut=False):
    return {"t": t, "dets": [{"cls": c, "conf": conf} for c in labels],
            "flow": {"mag": mag, "dx": 0.0, "dy": 0.0}, "cut": cut, "text": ""}


def test_parse_range_ok():
    assert parse_range("") == (0.0, None)
    assert parse_range("01:30-02:00") == (90.0, 120.0)
    assert parse_range("00:01:10-00:02:00") == (70.0, 120.0)


def test_parse_range_rejects_garbage():
    with pytest.raises(VidscanError):
        parse_range("basura")
    with pytest.raises(VidscanError):
        parse_range("02:00-01:00")


def test_hhmmss():
    assert hhmmss(0) == "00:00"
    assert hhmmss(65) == "01:05"
    assert hhmmss(3600) == "01:00:00"


def test_tracker_keeps_one_track_and_reads_direction():
    tr = Tracker()
    for i in range(11):
        tr.step(float(i), [_move(i)])
    assert len(tr.tracks) == 1
    s = summarize({**tr.tracks[1], "id": 1})
    assert s["dir"] == "right/down"
    assert 0.015 < s["vel"] < 0.03


def test_tracker_archives_finished_tracks():
    tr = Tracker(max_dt=1.0)
    tr.step(0.0, [_move(0)])
    tr.step(1.0, [_move(1)])
    tr.step(10.0, [_move(20)])  # gap > max_dt: the first track must be archived
    assert len(tr.done) == 1 and tr.done[0]["path"]


def test_tracker_does_not_merge_different_classes():
    tr = Tracker()
    tr.step(0.0, [_move(0)])
    tr.step(1.0, [{**_move(1), "cls": 2}])
    assert len(tr.tracks) == 2


def test_activity_counts_frames_not_detections():
    frames = [_frame(0.5, [0], mag=1.0), _frame(1.5, [0], mag=1.0),
              _frame(2.5, [0], mag=1.0), _frame(3.5, [], mag=0.0, cut=True)]
    a = activity(frames)[0]
    assert "person 75%" in a["objects"]
    assert a["cuts"] == 1


def test_activity_ignores_low_confidence_noise():
    frames = [_frame(0.5, [0], conf=0.9), _frame(1.5, [7], conf=0.31)]
    assert activity(frames)[0]["objects"] == "person 50%"


def test_dense_windows_picks_busiest():
    act = [{"t0": 0, "t1": 5, "motion": 0.1}, {"t0": 5, "t1": 10, "motion": 9.0},
           {"t0": 10, "t1": 15, "motion": 8.0}]
    assert dense_windows(act, cover=0.25) == [(5.0, 10.0)]


def test_dense_windows_merges_adjacent():
    act = [{"t0": 0, "t1": 5, "motion": 9.0}, {"t0": 5, "t1": 10, "motion": 8.0},
           {"t0": 10, "t1": 15, "motion": 0.1}]
    assert dense_windows(act, cover=1.0) == [(0.0, 10.0)]


def test_hamming():
    assert hamming(0b1011, 0b1001) == 1


def test_cut_signals_ignores_handheld_jitter():
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    shifted = np.roll(base, 6, axis=1)  # same scene, camera moved
    cut, signals = cut_signals(base, shifted)
    assert not cut, signals


def test_cut_signals_flags_a_real_scene_change():
    rng = np.random.default_rng(11)
    a = rng.integers(0, 90, (360, 640, 3), dtype=np.uint8)
    b = rng.integers(150, 255, (360, 640, 3), dtype=np.uint8)
    cut, signals = cut_signals(a, b)
    assert cut, signals


def test_cut_signals_flags_equal_brightness_scenes():
    """The old luma-only rule missed this case; the colour histogram catches it."""
    a = np.full((360, 640, 3), (110, 110, 20), np.uint8)
    b = np.full((360, 640, 3), (20, 110, 110), np.uint8)
    cut, signals = cut_signals(a, b)
    assert cut, signals


def test_missing_file_is_rejected():
    from vidscan.core import resolve
    with pytest.raises(VidscanError):
        resolve("no-existe-este-video.mp4")


def test_directory_is_rejected(tmp_path):
    from vidscan.core import resolve
    with pytest.raises(VidscanError):
        resolve(str(tmp_path))
