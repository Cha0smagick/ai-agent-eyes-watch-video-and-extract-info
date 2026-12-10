"""Persistent knowledge layer: what was seen becomes files other agents can read.

Per video (next to its index):
  context.md   compact digest (activity, tracks, deduplicated on-screen text, notes)
  summary.json machine-readable stats, used to build the shared library

Per source (one memory, regardless of how many parameter sets were indexed):
  $VIDSCAN_LIBRARY/notes/<name>-<hash>.md   append-only findings

Global index:
  $VIDSCAN_LIBRARY/library.md     one row per video, with a note count
  $VIDSCAN_LIBRARY/library.jsonl  append-only log of every run
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from .core import ACTIVITY_CONF, COCO, HOME_DIR, VidscanError, _lock, _write, hhmmss

CONTEXT_FILE = "context.md"
SUMMARY_FILE = "summary.json"
LIBRARY_DIR = Path(os.environ.get("VIDSCAN_LIBRARY") or (HOME_DIR / "library"))
NOTES_DIR = LIBRARY_DIR / "notes"
CONTEXT_BUDGET = 8000  # characters; enough to be useful, small enough to paste
NOTE_LOCK = NOTES_DIR / ".lock"


def note_key(local_path: Path) -> str:
    """Identity of a source for its notes: independent of fps, dense or range."""
    digest = hashlib.sha1(str(local_path).encode("utf-8", "replace")).hexdigest()[:12]
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", local_path.stem)[:40].strip("-") or "video"
    return f"{base}-{digest}"


def note_path(key: str) -> Path:
    return NOTES_DIR / f"{key}.md"


def append_note(key: str, text: str, author: str = "") -> Path:
    """Append one finding. Serialised across processes; never rewritten."""
    text = " ".join((text or "").split())
    if not text:
        raise VidscanError("empty note")
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    path = note_path(key)
    with _lock(NOTES_DIR, timeout=60):  # one lock for the notes folder, not per file
        if not path.exists():
            _write(path, "# Notes\n\nFindings written by agents. Append-only.\n\n")
        stamp = time.strftime("%Y-%m-%d %H:%M")
        who = f" ({author})" if author else ""
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"- `{stamp}`{who} {text}\n")
    return path


def read_notes(key: str) -> str:
    path = note_path(key)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def note_lines(key: str) -> list[str]:
    return [ln for ln in read_notes(key).splitlines() if ln.startswith("- ")]


def _summary_source(outdir: Path) -> Path | None:
    meta = outdir / "meta.json"
    try:
        return Path(json.loads(meta.read_text(encoding="utf-8"))["source"])
    except (OSError, KeyError, ValueError):
        return None


def source_of(outdir: Path) -> Path | None:
    """The local file an output folder belongs to (read from its meta.json)."""
    return _summary_source(outdir)


def _dedupe_text(lines: list[str], keep_per_shape: int = 2) -> list[str]:
    """Collapse a HUD that ticks: same shape, different numbers -> one entry with a count.

    'MARCADOR 10 - 2' and 'MARCADOR 11 - 2' share the shape 'MARCADOR ## - #'.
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
    body = "\n".join(ln for ln in notes.splitlines() if ln.startswith("- "))
    if body.strip():
        lines += ["**Notes:**", body, ""]
    out = "\n".join(lines)
    out += "\n\n— vidscan · Globalcorp Company"
    if len(out) > CONTEXT_BUDGET:
        out = out[:CONTEXT_BUDGET] + "\n... [truncated; full data in detections.jsonl]"
    return out


def write_context(outdir: Path, summary: dict, tracks: list[dict], frames: list[dict],
                  notes_key: str) -> Path:
    text = build_context(summary, tracks, frames, read_notes(notes_key))
    path = outdir / CONTEXT_FILE
    _write(path, text)
    return path


def refresh_context(outdir: Path, force: bool = False) -> str:
    """Regenerate context.md when the notes changed since it was written."""
    ctx = outdir / CONTEXT_FILE
    source = _summary_source(outdir)
    notes = read_notes(note_key(source)) if source else ""
    notes_file = note_path(note_key(source)) if source else None
    if (not force and ctx.exists()
            and (notes_file is None or not notes_file.exists()
                 or ctx.stat().st_mtime >= notes_file.stat().st_mtime)):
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
    text = build_context(summary, tracks, frames, notes)
    _write(ctx, text)
    return text


def _rows_by_source() -> dict[str, dict]:
    """One entry per video: the newest index wins, variants are counted."""
    from .core import OUT_ROOT

    entries: dict[str, dict] = {}
    for summary_path in sorted(OUT_ROOT.glob("*/" + SUMMARY_FILE)):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        source = str(summary.get("source", ""))
        key = summary.get("key") or note_key(Path(source))
        slot = entries.get(key)
        if slot is None or summary.get("processed_at", "") > slot["summary"].get("processed_at", ""):
            entries[key] = {"summary": summary, "folder": str(summary_path.parent),
                            "variants": (slot["variants"] + 1) if slot else 1, "key": key}
        else:
            slot["variants"] += 1
    for slot in entries.values():
        slot["notes"] = len(note_lines(slot["key"]))
    return entries


def rebuild_library() -> Path:
    """Scan every finished index and regenerate library.md + append new run records."""
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    entries = sorted(_rows_by_source().values(),
                     key=lambda r: r["summary"].get("processed_at", ""), reverse=True)
    lines = ["# vidscan library", "",
             f"{len(entries)} videos perceived. Anything here can be re-read without "
             f"processing again.", "",
             "| video | duration | objects | cuts | tracks | notes | seen | folder |",
             "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        s = e["summary"]
        objects = ", ".join(list(s.get("objects", {}))[:3]) or "-"
        tag = f" ({e['variants']} variants)" if e["variants"] > 1 else ""
        lines.append(f"| {s['title']}{tag} | {hhmmss(s['duration'])} | {objects} | {s['cuts']} | "
                     f"{s['tracks']} | {e['notes']} | {s['processed_at'][:16]} | `{e['folder']}` |")
    lines += ["", "Per video: `context.md` (digest), `index.md` (tables). "
                  "Findings live in the library, one file per video, shared by every agent."]
    _write(LIBRARY_DIR / "library.md", "\n".join(lines))

    log = LIBRARY_DIR / "library.jsonl"
    seen = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                seen.add(json.loads(line).get("source"))
            except json.JSONDecodeError:
                continue
    with log.open("a", encoding="utf-8") as fh:
        for e in entries:
            if e["summary"]["source"] not in seen:
                fh.write(json.dumps({**e["summary"], "folder": e["folder"],
                                     "notes": e["notes"]}, ensure_ascii=False) + "\n")
    return LIBRARY_DIR / "library.md"


def search_library(query: str, limit: int = 40) -> list[dict]:
    """Find seen videos and findings by text. Covers titles, sources, objects and notes."""
    q = (query or "").strip().lower()
    if not q:
        return []
    hits = []
    for e in sorted(_rows_by_source().values(),
                    key=lambda r: r["summary"].get("processed_at", ""), reverse=True):
        s = e["summary"]
        haystack = [str(s.get("title", "")), str(s.get("source", "")),
                    " ".join(s.get("objects", {}))]
        notes = read_notes(e["key"])
        haystack.append(notes)
        if any(q in part.lower() for part in haystack):
            hits.append({**s, "folder": e["folder"], "notes": e["notes"],
                         "note_matches": [ln for ln in notes.splitlines() if q in ln.lower()][:5]})
        if len(hits) >= limit:
            break
    return hits
