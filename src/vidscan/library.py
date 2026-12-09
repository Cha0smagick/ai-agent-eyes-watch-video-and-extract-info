"""Persistent knowledge layer: what was seen becomes files other agents can read.

Three artifacts per video, all next to the index:
  context.md   compact digest (activity, tracks, deduplicated on-screen text, notes)
  notes.md     append-only findings written by agents; never overwritten by a re-run
  summary.json machine-readable stats, used to build the shared library

And one global library (VIDSCAN_LIBRARY, default $VIDSCAN_HOME/library):
  library.md     what has been seen, one row per video, with a note count
  library.jsonl  append-only log of every run, for machine searches
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .core import (ACTIVITY_CONF, COCO, HOME_DIR, VidscanError, _lock, _write, hhmmss)

CONTEXT_FILE = "context.md"
NOTES_FILE = "notes.md"
SUMMARY_FILE = "summary.json"
LIBRARY_DIR = Path(os.environ.get("VIDSCAN_LIBRARY") or (HOME_DIR / "library"))
CONTEXT_BUDGET = 8000  # characters; enough to be useful, small enough to paste


def notes_path(outdir: Path) -> Path:
    return outdir / NOTES_FILE


def append_note(outdir: Path, text: str, author: str = "") -> Path:
    """Append one finding to notes.md. Concurrent writers are serialised by a lock."""
    text = " ".join((text or "").split())
    if not text:
        raise VidscanError("empty note")
    path = notes_path(outdir)
    with _lock(outdir / ".notes", timeout=60):
        if not path.exists():
            _write(path, "# Notes\n\nFindings written by agents. Append-only.\n\n")
        stamp = time.strftime("%Y-%m-%d %H:%M")
        who = f" ({author})" if author else ""
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"- `{stamp}`{who} {text}\n")
    try:
        refresh_context(outdir)  # the digest must reflect the new finding
    except OSError:
        pass
    return path


def read_notes(outdir: Path) -> str:
    path = notes_path(outdir)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _dedupe_text(lines: list[str], keep_per_shape: int = 2) -> list[str]:
    """Collapse a HUD that ticks: same shape, different numbers -> one entry with a count.

    '1210 | E55.5 | 231.4' and '1219 | E55.5 | 231.6' share the shape '### | E##.# | ###.#'.
    """
    shapes: dict[str, dict] = {}
    order: list[str] = []
    for line in lines:
        shape = re.sub(r"\d+", "#", line)
        slot = shapes.get(shape)
        if slot is None:
            shapes[shape] = {"samples": [line], "count": 1}
            order.append(shape)
        else:
            slot["count"] += 1
            if len(slot["samples"]) < keep_per_shape and line not in slot["samples"]:
                slot["samples"].append(line)
    out = []
    for shape in order:
        slot = shapes[shape]
        sample = " / ".join(slot["samples"])
        out.append(sample + (f"   (x{slot['count']})" if slot["count"] > 1 else ""))
    return out


def summarize_pkg(pkg: dict, title: str, source: str) -> dict:
    frames = pkg["frames"]
    total = max(1, len(frames))
    labels: dict[str, int] = {}
    for f in frames:
        for name in {COCO[d["cls"]] if d["cls"] < len(COCO) else str(d["cls"])
                     for d in f["dets"] if d["conf"] >= ACTIVITY_CONF}:
            labels[name] = labels.get(name, 0) + 1
    objects = {k: round(v / total, 3) for k, v in sorted(labels.items(), key=lambda kv: -kv[1])}
    return {"title": title, "source": source, "duration": round(pkg["info"]["duration"], 2),
            "width": pkg["info"]["width"], "height": pkg["info"]["height"],
            "frames": len(frames), "cuts": sum(1 for f in frames if f["cut"]),
            "tracks": len(pkg["tracks"]), "objects": objects,
            "ocr_lines": sum(1 for f in frames if f["text"]), "elapsed": pkg["elapsed"],
            "processed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def build_context(summary: dict, tracks: list[dict], frames: list[dict], notes: str) -> str:
    """A digest an agent can paste as context: what is on screen, what moves, what it says."""
    lines = [f"# {summary['title']}",
             f"{hhmmss(summary['duration'])} · {summary['width']}x{summary['height']} · "
             f"{summary['frames']} frames · {summary['cuts']} cuts · "
             f"{summary['tracks']} tracks · source: {summary['source']}", ""]
    if summary["objects"]:
        top = ", ".join(f"{k} {round(100 * v)}%" for k, v in list(summary["objects"].items())[:8])
        lines += [f"**On screen:** {top}", ""]
    moving = [t for t in tracks if t["seg"] >= 3.0][:12]
    if moving:
        lines += ["**Movement:**"]
        for t in moving:
            lines.append(f"- {hhmmss(t['t0'])}-{hhmmss(t['t1'])} · {t['cls']} · {t['dir']} · "
                         f"{t['vel']}/width per s · {round(t['area'] * 100)}% of frame")
        lines.append("")
    texts = _dedupe_text([f["text"] for f in frames if f["text"]])
    if texts:
        lines += ["**On-screen text:**"]
        lines += [f"- {t}" for t in texts[:40]]
        lines.append("")
    if notes.strip():
        body = "\n".join(ln for ln in notes.splitlines() if ln.startswith("- "))
        if body:
            lines += ["**Notes:**", body, ""]
    out = "\n".join(lines)
    if len(out) > CONTEXT_BUDGET:
        out = out[:CONTEXT_BUDGET] + "\n... [truncated; full data in detections.jsonl]"
    return out


def refresh_context(outdir: Path, force: bool = False) -> str:
    """Regenerate context.md if the notes changed since it was written."""
    ctx = outdir / CONTEXT_FILE
    notes = notes_path(outdir)
    if not force and ctx.exists() and (not notes.exists()
                                       or ctx.stat().st_mtime >= notes.stat().st_mtime):
        return ctx.read_text(encoding="utf-8")
    summary_path, tracks_path = outdir / SUMMARY_FILE, outdir / "tracks.json"
    detections = outdir / "detections.jsonl"
    if not summary_path.exists() or not detections.exists():
        return ctx.read_text(encoding="utf-8") if ctx.exists() else ""
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tracks = json.loads(tracks_path.read_text(encoding="utf-8")) if tracks_path.exists() else []
    except (json.JSONDecodeError, OSError):
        return ctx.read_text(encoding="utf-8") if ctx.exists() else ""
    frames = []
    with detections.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                frames.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    text = build_context(summary, tracks, frames, read_notes(outdir))
    _write(ctx, text)
    return text


def write_context(outdir: Path, summary: dict, tracks: list[dict], frames: list[dict]) -> Path:
    text = build_context(summary, tracks, frames, read_notes(outdir))
    path = outdir / CONTEXT_FILE
    _write(path, text)
    return path


def rebuild_library() -> Path:
    """Scan every finished index and regenerate library.md + append new run records."""
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    from .core import OUT_ROOT  # read at call time: tests and users change it

    rows = []
    for summary_path in sorted(OUT_ROOT.glob("*/" + SUMMARY_FILE)):
        outdir = summary_path.parent
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        notes = notes_path(outdir)
        n_notes = 0
        if notes.exists():
            n_notes = sum(1 for ln in notes.read_text(encoding="utf-8").splitlines()
                          if ln.startswith("- "))
        rows.append({**summary, "folder": str(outdir), "notes": n_notes})
    rows.sort(key=lambda r: r.get("processed_at", ""), reverse=True)

    total = len(rows)
    lines = ["# vidscan library", "",
             f"{total} videos perceived. Anything here can be re-read without processing again.",
             "",
             "| video | duration | objects | cuts | tracks | notes | seen | folder |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        objects = ", ".join(list(r.get("objects", {}))[:3]) or "-"
        lines.append(f"| {r['title']} | {hhmmss(r['duration'])} | {objects} | {r['cuts']} | "
                     f"{r['tracks']} | {r['notes']} | {r['processed_at'][:16]} | `{r['folder']}` |")
    lines += ["", "Per video: `context.md` (digest), `index.md` (tables), `notes.md` (findings)."]
    _write(LIBRARY_DIR / "library.md", "\n".join(lines))

    log = LIBRARY_DIR / "library.jsonl"
    seen = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                seen.add(json.loads(line).get("folder"))
            except json.JSONDecodeError:
                continue
    with log.open("a", encoding="utf-8") as fh:
        for r in rows:
            if r["folder"] not in seen:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return LIBRARY_DIR / "library.md"


def search_library(query: str, limit: int = 40) -> list[dict]:
    """Find seen videos and findings by text. Covers titles, sources and notes."""
    q = (query or "").strip().lower()
    if not q:
        return []
    hits = []
    from .core import OUT_ROOT

    for summary_path in sorted(OUT_ROOT.glob("*/" + SUMMARY_FILE)):
        outdir = summary_path.parent
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        haystack = [str(summary.get("title", "")), str(summary.get("source", "")),
                    " ".join(summary.get("objects", {}))]
        notes = read_notes(outdir)
        haystack.append(notes)
        if any(q in part.lower() for part in haystack):
            hits.append({**summary, "folder": str(outdir),
                         "note_matches": [ln for ln in notes.splitlines() if q in ln.lower()][:5]})
        if len(hits) >= limit:
            break
    return hits
