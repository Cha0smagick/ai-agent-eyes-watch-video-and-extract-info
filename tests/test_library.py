"""The knowledge layer: one memory per video, honest digests, searchable library."""
import json
from pathlib import Path

import pytest

import vidscan.core as core
import vidscan.library as lib


def _frame(t, labels=(), text="", conf=0.9, cut=False):
    return {"t": t, "file": f"p1/{t}.jpg", "dets": [{"cls": c, "conf": conf} for c in labels],
            "flow": {"dx": 0.0, "dy": 0.0, "mag": 0.0}, "cut": cut, "text": text}


def _summary(title="demo", duration=60.0, source="/videos/demo.mp4"):
    return {"title": title, "source": source, "duration": duration, "width": 640, "height": 360,
            "frames": 10, "cuts": 1, "tracks": 2, "objects": {"person": 1.0},
            "ocr_lines": 2, "elapsed": 1.0, "processed_at": "2026-01-01T00:00:00"}


@pytest.fixture(autouse=True)
def isolated_library(tmp_path, monkeypatch):
    monkeypatch.setattr(lib, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(lib, "NOTES_DIR", tmp_path / "library" / "notes")
    monkeypatch.setattr(core, "OUT_ROOT", tmp_path / "out")


def test_dedupe_collapses_a_ticking_hud():
    lines = ["MARCADOR 10 - 2", "MARCADOR 11 - 2", "MARCADOR 12 - 3", "GAME OVER"]
    out = lib._dedupe_text(lines)
    assert len(out) == 2, out
    assert "MARCADOR 10 - 2" in out[0] and "(x3)" in out[0]
    assert out[1] == "GAME OVER"


def test_notes_are_appended_per_video_not_per_parameter_set():
    key_a = lib.note_key(Path("/videos/partido.mp4"))
    key_b = lib.note_key(Path("/videos/otro.mp4"))
    lib.append_note(key_a, "  12:34   gol del local  ", author="agent-a")
    lib.append_note(key_a, "45:00 penalti fallado", author="agent-b")
    lib.append_note(key_b, "otra cosa")
    a, b = lib.read_notes(key_a), lib.read_notes(key_b)
    assert a.startswith("# Notes")
    assert "gol del local" in a and "penalti fallado" in a and "otra cosa" not in a
    assert a.count("- `") == 2 and b.count("- `") == 1
    assert lib.note_path(key_a).parent == lib.NOTES_DIR
    leftovers = [p for p in lib.NOTES_DIR.iterdir() if p.name.startswith(".lock")]
    assert not leftovers, f"lock files must be removed: {leftovers}"


def test_same_video_different_params_shares_one_memory():
    """The key comes from the source path, so fps/dense never split the notes."""
    assert lib.note_key(Path("/videos/partido.mp4")) == lib.note_key(Path("/videos/partido.mp4"))


def test_empty_note_is_rejected():
    with pytest.raises(core.VidscanError):
        lib.append_note("k", "   ")


def test_context_includes_objects_movement_text_and_notes():
    key = "demo"
    lib.append_note(key, "12:34 gol")
    frames = [_frame(0.5, [0], text="HUD 1:1"), _frame(1.5, [0], text="HUD 2:1")]
    tracks = [{"id": 1, "cls": "person", "t0": 0.0, "t1": 9.0, "seg": 9.0, "dir": "right",
               "vel": 0.5, "area": 0.2, "frames": 9, "conf": 0.9, "path": []}]
    md = lib.build_context(_summary(), tracks, frames, lib.read_notes(key))
    assert "**On screen:** person 100%" in md
    assert "00:00-00:09" in md and "right" in md
    assert "HUD 1:1" in md and "(x2)" in md
    assert "12:34 gol" in md


def test_refresh_context_picks_up_a_new_note(tmp_path):
    out = tmp_path / "out" / "vid"
    out.mkdir(parents=True)
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"x")
    (out / "meta.json").write_text(json.dumps({"source": str(source), "params": {}}), encoding="utf-8")
    (out / lib.SUMMARY_FILE).write_text(json.dumps(_summary(source=str(source))), encoding="utf-8")
    (out / "tracks.json").write_text("[]", encoding="utf-8")
    (out / "detections.jsonl").write_text(json.dumps(_frame(0.5, [0])) + "\n", encoding="utf-8")

    lib.refresh_context(out, force=True)
    assert "Notes" not in (out / lib.CONTEXT_FILE).read_text(encoding="utf-8")
    lib.append_note(lib.note_key(source), "00:05 gol")
    md = lib.refresh_context(out)
    assert "00:05 gol" in md


def test_context_carries_the_credit_line():
    md = lib.build_context(_summary(), [], [_frame(0.5, [0])], "")
    assert "Globalcorp Company" in md
    assert len(md) <= lib.CONTEXT_BUDGET + 200


def test_summary_counts_only_confident_objects():
    pkg = {"frames": [_frame(0.5, [0], conf=0.9), _frame(1.5, [7], conf=0.31)],
           "tracks": [], "elapsed": 1.0, "info": {"duration": 2.0, "width": 10, "height": 10}}
    assert lib.summarize_pkg(pkg, "t", "s")["objects"] == {"person": 0.5}


def _make_out(root: Path, slug: str, title: str, source: str, when: str) -> Path:
    d = root / slug
    d.mkdir(parents=True)
    summary = {**_summary(title, source=source), "processed_at": when}
    (d / lib.SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")
    return d


def test_library_groups_parameter_variants_into_one_row(tmp_path):
    out = tmp_path / "out"
    _make_out(out, "partido-a", "partido final", "/v/partido.mp4", "2026-01-01T10:00:00")
    _make_out(out, "partido-b", "partido final", "/v/partido.mp4", "2026-01-01T11:00:00")
    _make_out(out, "speedrun", "speedrun any%", "/v/speed.mp4", "2026-01-01T09:00:00")
    lib.append_note(lib.note_key(Path("/v/partido.mp4")), "12:34 gol")

    md = lib.rebuild_library().read_text(encoding="utf-8")
    assert "2 videos perceived" in md
    assert "(2 variants)" in md
    assert md.count("| partido final") == 1


def test_search_finds_notes_and_titles(tmp_path):
    out = tmp_path / "out"
    _make_out(out, "partido-a", "partido final", "/v/partido.mp4", "2026-01-01T10:00:00")
    _make_out(out, "speedrun", "speedrun any%", "/v/speed.mp4", "2026-01-01T09:00:00")
    lib.append_note(lib.note_key(Path("/v/partido.mp4")), "12:34 gol de tacón")
    lib.append_note(lib.note_key(Path("/v/speed.mp4")), "21:03 PB")

    hits = lib.search_library("gol")
    assert len(hits) == 1 and hits[0]["title"] == "partido final"
    assert hits[0]["note_matches"]
    assert lib.search_library("PB")[0]["title"] == "speedrun any%"
    assert lib.search_library("nothing-here") == []


def test_library_log_is_append_only(tmp_path):
    out = tmp_path / "out"
    _make_out(out, "uno", "uno", "/v/uno.mp4", "2026-01-01T10:00:00")
    lib.rebuild_library()
    first = (lib.LIBRARY_DIR / "library.jsonl").read_text(encoding="utf-8")
    lib.rebuild_library()
    second = (lib.LIBRARY_DIR / "library.jsonl").read_text(encoding="utf-8")
    assert first == second, "a rebuild must not duplicate log entries"
