"""The knowledge layer: notes survive, digests are honest, the library is searchable."""
import json
from pathlib import Path

import pytest

import vidscan.core as core
import vidscan.library as lib


def _frame(t, labels=(), text="", conf=0.9, cut=False):
    return {"t": t, "file": f"p1/{t}.jpg", "dets": [{"cls": c, "conf": conf} for c in labels],
            "flow": {"dx": 0.0, "dy": 0.0, "mag": 0.0}, "cut": cut, "text": text}


def _summary(title="demo", duration=60.0):
    return {"title": title, "source": "src", "duration": duration, "width": 640, "height": 360,
            "frames": 10, "cuts": 1, "tracks": 2, "objects": {"person": 1.0},
            "ocr_lines": 2, "elapsed": 1.0, "processed_at": "2026-01-01T00:00:00"}


def test_dedupe_collapses_a_ticking_hud():
    lines = ["MARCADOR 10 - 2", "MARCADOR 11 - 2", "MARCADOR 12 - 3", "GAME OVER"]
    out = lib._dedupe_text(lines)
    assert len(out) == 2, out
    assert "MARCADOR 10 - 2" in out[0] and "(x3)" in out[0]
    assert out[1] == "GAME OVER"


def test_notes_are_appended_and_never_replaced(tmp_path):
    out = tmp_path / "vid"
    out.mkdir()
    lib.append_note(out, "  12:34   gol del local  ", author="agent-a")
    lib.append_note(out, "45:00 penalti fallado", author="agent-b")
    text = lib.read_notes(out)
    assert text.startswith("# Notes")
    assert "gol del local" in text and "penalti fallado" in text
    assert text.index("12:34") < text.index("45:00")
    assert text.count("- `") == 2


def test_empty_note_is_rejected(tmp_path):
    with pytest.raises(core.VidscanError):
        lib.append_note(tmp_path, "   ")


def test_context_includes_objects_movement_text_and_notes(tmp_path):
    out = tmp_path / "vid"
    out.mkdir()
    lib.append_note(out, "12:34 gol")
    frames = [_frame(0.5, [0], text="HUD 1:1"), _frame(1.5, [0], text="HUD 2:1")]
    tracks = [{"id": 1, "cls": "person", "t0": 0.0, "t1": 9.0, "seg": 9.0, "dir": "right",
               "vel": 0.5, "area": 0.2, "frames": 9, "conf": 0.9, "path": []}]
    md = lib.build_context(_summary(), tracks, frames, lib.read_notes(out))
    assert "**On screen:** person 100%" in md
    assert "00:00-00:09" in md and "right" in md
    assert "HUD 1:1" in md and "(x2)" in md
    assert "12:34 gol" in md


def test_context_respects_the_budget():
    frames = [_frame(i, [0], text=f"linea unica numero {i} " + "x" * 50) for i in range(400)]
    md = lib.build_context(_summary(), [], frames, "")
    assert len(md) <= lib.CONTEXT_BUDGET + 200


def test_summary_counts_only_confident_objects():
    pkg = {"frames": [_frame(0.5, [0], conf=0.9), _frame(1.5, [7], conf=0.31)],
           "tracks": [], "elapsed": 1.0, "info": {"duration": 2.0, "width": 10, "height": 10}}
    s = lib.summarize_pkg(pkg, "t", "s")
    assert s["objects"] == {"person": 0.5}


def test_library_rebuild_and_search(tmp_path, monkeypatch):
    out_root = tmp_path / "out"
    library_dir = tmp_path / "library"
    monkeypatch.setattr(core, "OUT_ROOT", out_root)
    monkeypatch.setattr(lib, "LIBRARY_DIR", library_dir)

    for slug, title, note in (("a-111111_x", "partido final", "12:34 gol"),
                              ("b-222222_y", "speedrun any%", "21:03 PB")):
        d = out_root / slug
        d.mkdir(parents=True)
        (d / lib.SUMMARY_FILE).write_text(json.dumps(_summary(title)), encoding="utf-8")
        lib.append_note(d, note, author="t")

    md = lib.rebuild_library().read_text(encoding="utf-8")
    assert "2 videos perceived" in md
    assert "partido final" in md and "speedrun any%" in md

    hits = lib.search_library("gol")
    assert len(hits) == 1 and hits[0]["title"] == "partido final"
    assert lib.search_library("PB")[0]["title"] == "speedrun any%"
    assert lib.search_library("nothing-here") == []


def test_library_log_is_append_only(tmp_path, monkeypatch):
    out_root = tmp_path / "out"
    monkeypatch.setattr(core, "OUT_ROOT", out_root)
    monkeypatch.setattr(lib, "LIBRARY_DIR", tmp_path / "library")
    d = out_root / "a-111111_x"
    d.mkdir(parents=True)
    (d / lib.SUMMARY_FILE).write_text(json.dumps(_summary()), encoding="utf-8")

    lib.rebuild_library()
    first = (tmp_path / "library" / "library.jsonl").read_text(encoding="utf-8")
    lib.rebuild_library()
    second = (tmp_path / "library" / "library.jsonl").read_text(encoding="utf-8")
    assert first == second, "a rebuild must not duplicate log entries"
