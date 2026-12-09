"""Tests sin red, sin ffmpeg y sin modelo: la logica que puede romperse en silencio."""
import pytest

from vidscan.core import Tracker, activity, dense_windows, hhmmss, parse_range, summarize


def _move(i, dx=20, dy=10):
    return {"cls": 0, "conf": 0.9, "box": [100 + dx * i, 100 + dy * i, 180 + dx * i, 180 + dy * i],
            "cx": 0.1 + 0.02 * i, "cy": 0.1 + 0.01 * i, "area": 0.01}


def test_parse_range():
    assert parse_range("") == (0.0, None)
    assert parse_range("01:30-02:00") == (90.0, 120.0)
    assert parse_range("00:00:10-00:00:20") == (10.0, 20.0)
    assert parse_range("basura") == (0.0, None)


def test_hhmmss():
    assert hhmmss(0) == "00:00"
    assert hhmmss(65) == "01:05"
    assert hhmmss(3600) == "01:00:00"


def test_tracker_keeps_one_track_and_reads_direction():
    tr = Tracker()
    for i in range(11):
        tr.step(i * 1.0, [_move(i)])
    assert len(tr.tracks) == 1
    s = summarize({**tr.tracks[1], "id": 1})
    assert s["dir"] == "derecha/abajo"
    assert 0.015 < s["vel"] < 0.03


def test_tracker_archives_finished_tracks():
    tr = Tracker(max_dt=1.0)
    tr.step(0.0, [_move(0)])
    tr.step(1.0, [_move(1)])
    tr.step(10.0, [_move(20)])  # hueco > max_dt: la primera debe archivarse
    assert len(tr.done) == 1 and tr.done[0]["path"]


def test_activity_reports_percentage_of_frames():
    frames = [{"t": t, "dets": [{"cls": 0}], "flow": {"mag": 1.0, "dx": 0.0, "dy": 0.0}, "cut": False}
              for t in (0.5, 1.5, 2.5)]
    frames.append({"t": 3.5, "dets": [], "flow": {"mag": 0.0, "dx": 0.0, "dy": 0.0}, "cut": True})
    a = activity(frames)[0]
    assert "person 75%" in a["objetos"]
    assert a["cortes"] == 1


def test_dense_windows_picks_busiest():
    act = [{"t0": 0, "t1": 5, "mov": 0.1}, {"t0": 5, "t1": 10, "mov": 9.0},
           {"t0": 10, "t1": 15, "mov": 8.0}]
    assert dense_windows(act, cover=0.5) == [(5.0, 10.0)]


def test_missing_file_is_rejected():
    with pytest.raises(SystemExit):
        from vidscan.core import resolve
        resolve("no-existe-este-video.mp4")
