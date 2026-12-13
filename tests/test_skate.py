"""Skate profile: segmentation of attempts and the learned trick matcher."""
import json
from pathlib import Path

import numpy as np
import pytest

import vidscan.skate as sk


def _feature(t, feet=0.80, board=0.84, ph=0.5, person=True, board_seen=True, aspect=3.0, x=0.5):
    f = {"t": t, "person": person, "board": board_seen, "ph": ph, "conf": 0.9, "px": 0.5}
    if person:
        f["feet"] = feet
    if board_seen:
        f.update({"board_y": board, "board_x": x, "board_aspect": aspect, "board_area": 0.02})
    return f


def _air_sequence(frames=40, air_from=15, air_to=22, rise=0.25, fps=10.0, ph=0.5):
    out = []
    for i in range(frames):
        t = i / fps
        if air_from <= i < air_to:
            out.append(_feature(t, feet=0.80 - rise, board=0.84 - rise, ph=ph))
        else:
            out.append(_feature(t, ph=ph))
    return out


def test_segment_finds_one_attempt_with_its_air_time():
    attempts = sk.segment(_air_sequence(), 10.0)
    assert len(attempts) == 1
    a = attempts[0]
    assert a["air_s"] == pytest.approx(0.8, abs=0.15)
    assert a["pop"] > 0.3, a
    assert a["board_rise"] > 0.2, a


def test_segment_drops_a_measurement_that_cannot_be_a_jump():
    # A box that shrinks under the skater makes the pop explode: 2.5 body heights.
    attempts = sk.segment(_air_sequence(rise=0.25, ph=0.05), 10.0)
    assert attempts == []


def test_segment_ignores_a_blink():
    seq = [_feature(i / 10.0) for i in range(40)]  # riding, no air
    for f in seq[18:20]:  # two frames of noise: too short to be a trick
        f["feet"] = 0.60
        f["board_y"] = 0.64
    assert sk.segment(seq, 10.0) == []


def test_segment_skips_runs_without_a_skater():
    seq = _air_sequence()
    for i in range(15, 22):
        seq[i]["person"] = False
        seq[i].pop("feet", None)
    assert sk.segment(seq, 10.0) == []


def test_labels_are_per_video_and_survive(tmp_path):
    at = sk.teach(tmp_path, "Kickflip", 12.4, author="me")
    sk.teach(tmp_path, "ollie", 20.0)
    assert at.exists()
    labels = sk.read_labels(tmp_path)
    assert [l["label"] for l in labels] == ["kickflip", "ollie"]
    assert json.loads(at.read_text(encoding="utf-8").splitlines()[0])["t"] == 12.4


def test_a_taught_label_lands_on_the_attempt_it_names():
    attempts = [{"t0": 9.0, "t1": 9.8}, {"t0": 20.0, "t1": 20.5}]
    out = sk.assign_labels(attempts, [{"t": 9.3, "label": "ollie"}])
    assert out[0]["trick"] == "ollie" and "trick" not in out[1]


def test_no_prediction_without_enough_labels():
    attempts = [{"t0": 1.0, "t1": 1.5, "air_s": 0.5, "pop": 0.3}]
    out = sk.predict(attempts, min_examples=4)
    assert out[0]["trick"] is None and out[0]["trick_conf"] == 0.0


def test_taught_attempts_keep_full_confidence_even_without_a_model():
    attempts = [{"t0": 1.0, "t1": 1.5, "trick": "ollie"}]
    out = sk.predict(attempts, min_examples=4)
    assert out[0]["trick"] == "ollie" and out[0]["trick_conf"] == 1.0


def test_knn_learns_two_tricks_from_features():
    labelled = []
    for i in range(4):  # ollies: short air, little board turn
        labelled.append({"t0": i * 10.0, "t1": i * 10.0 + 0.4, "air_s": 0.40 + 0.01 * i,
                         "pop": 0.35, "board_rise": 0.30, "travel": 0.02,
                         "aspect_range": 0.10, "board_turns": 0.0, "trick": "ollie"})
    for i in range(4):  # flips: longer air, the board shape turns
        labelled.append({"t0": 100 + i * 10.0, "t1": 100 + i * 10.0 + 0.7,
                         "air_s": 0.70 + 0.01 * i, "pop": 0.55, "board_rise": 0.50,
                         "travel": 0.05, "aspect_range": 0.80, "board_turns": 2.0,
                         "trick": "kickflip"})
    unknown = [{"t0": 500.0, "t1": 500.7, "air_s": 0.72, "pop": 0.56, "board_rise": 0.49,
                "travel": 0.05, "aspect_range": 0.78, "board_turns": 2.0}]
    out = sk.predict(labelled + unknown)
    assert out[-1]["trick"] == "kickflip"
    assert out[-1]["trick_conf"] >= 0.6


def test_pick_board_prefers_the_one_under_the_feet():
    person = {"box": [100, 100, 200, 800], "conf": 0.9}
    near = {"cls": sk.SKATEBOARD, "cy": 0.79, "cx": 0.5, "conf": 0.6,
            "box": [100, 760, 200, 800], "area": 0.01}
    far = {"cls": sk.SKATEBOARD, "cy": 0.10, "cx": 0.5, "conf": 0.9,
           "box": [100, 20, 200, 80], "area": 0.01}
    assert sk._pick_board([far, near], person, 1000) is near


def test_pick_board_accepts_a_long_sports_ball_but_not_a_round_one():
    person = {"box": [100, 100, 200, 800], "conf": 0.9}
    board_as_ball = {"cls": sk.SPORTS_BALL, "cy": 0.80, "cx": 0.5, "conf": 0.5,
                     "box": [100, 770, 220, 800], "area": 0.01}
    round_ball = {"cls": sk.SPORTS_BALL, "cy": 0.60, "cx": 0.5, "conf": 0.9,
                  "box": [140, 590, 170, 620], "area": 0.001}
    assert sk._pick_board([round_ball, board_as_ball], person, 1000) is board_as_ball
    assert sk._pick_board([round_ball], person, 1000) is None


def test_obstacle_is_inferred_from_motion_and_lines():
    # Travelling along a line at a steady height is a slide/grind, not a jump.
    kind, ev = sk._obstacle(travel=0.06, rise=0.2, edge_frac=0.8)
    assert kind == "edge" and ev["edge_frac"] == 0.8
    # A quarter of the frame covered is a gap.
    assert sk._obstacle(travel=0.3, rise=0.5, edge_frac=0.0)[0] == "gap"
    # A pop in place: with a following camera this cannot be told from a slide, so the
    # profile says unknown and leaves the call to the trick name.
    assert sk._obstacle(travel=0.01, rise=0.3, edge_frac=0.0)[0] == "unknown"
    # No evidence either way: it says so instead of guessing a bank.
    assert sk._obstacle(travel=0.15, rise=0.5, edge_frac=0.1)[0] == "unknown"


def test_report_lists_the_obstacle_column():
    info = {"duration": 60.0, "width": 1280, "height": 720}
    attempt = {"t0": 3.0, "t1": 3.6, "air_s": 0.6, "pop": 0.5, "board_rise": 0.4,
               "travel": 0.05, "board_turns": 0.0, "obstacle": "edge"}
    md = sk._report("clip", "src", info, 10.0, 600, 590, 300, 0, {}, [attempt], [])
    assert "| obstacle |" in md and "| edge |" in md


def test_landed_is_measured_from_the_board_coming_back():
    back = _air_sequence()
    for f in back[22:]:
        f["board_x"] = 0.5
        f["board_y"] = f["feet"] + 0.02
    assert sk.segment(back, 10.0)[0]["landed"] is True

    away = _air_sequence()
    for f in away[22:]:
        f["board_x"] = 0.9  # the board slid away: a bail
    assert sk.segment(away, 10.0)[0]["landed"] is False


def test_report_separates_landed_from_missed():
    info = {"duration": 60.0, "width": 1280, "height": 720}
    base = {"t0": 3.0, "t1": 3.6, "air_s": 0.6, "pop": 0.5, "board_rise": 0.4,
            "travel": 0.05, "board_turns": 0.0, "obstacle": "flat"}
    md = sk._report("clip", "src", info, 10.0, 600, 590, 300, 0, {},
                    [{**base, "landed": True}, {**base, "t0": 9.0, "landed": False}], [])
    assert "Landed 1" in md and "missed 1" in md


def test_report_keeps_the_giraffe_and_warns_when_the_board_is_missing():
    info = {"duration": 60.0, "width": 1280, "height": 720}
    md = sk._report("clip", "src", info, 10.0, 600, 590, 60, 12,
                    {"sports ball": 300, "giraffe": 7, "dog": 3}, [], [])
    assert "board 10%" in md
    assert "giraffe" in md and "| 7 |" in md
    assert "less than a quarter" in md
