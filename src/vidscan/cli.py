"""Command line entry point."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

from .core import (HOME_DIR, MODEL_PATH, OUT_ROOT, VidscanError, __version__,
                   ensure, ensure_model, hhmmss, load_model, parse_range, run, secs, selftest)


def doctor() -> int:
    """Check every dependency. First thing to run when something fails."""
    print(f"vidscan {__version__} Â· Globalcorp Company")
    ok = True

    def line(good: bool, label: str, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"{'OK  ' if good else 'MISS'} {label}{': ' + detail if detail else ''}")

    for binary in ("ffmpeg", "ffprobe", "yt-dlp"):
        found = shutil.which(binary)
        line(bool(found), binary, found or "not in PATH (needed for downloads and frames)")
    line(True, "python", sys.version.split()[0])
    line(True, "VIDSCAN_HOME", str(HOME_DIR))
    line(True, "output", str(OUT_ROOT))
    try:
        model = ensure_model()
        line(True, "model", f"{model} ({model.stat().st_size} bytes)")
    except VidscanError as e:
        line(False, "model", str(e))
    try:
        providers = load_model().get_providers()
        line(True, "onnxruntime", str(providers))
        if providers[0] == "CPUExecutionProvider":
            print("     note: running on CPU. For speed install onnxruntime-directml (Windows) "
                  "or onnxruntime-gpu (NVIDIA); see README.")
    except VidscanError as e:
        line(False, "onnxruntime", str(e))
    try:
        import rapidocr_onnxruntime  # noqa: F401
        line(True, "rapidocr")
    except ImportError as e:
        line(False, "rapidocr", str(e))
    print("\nall good" if ok else "\ninstall what is marked MISS and run again")
    return 0 if ok else 1


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(
        prog="vidscan",
        description="Local, zero-token video perception: objects, tracks, motion, on-screen text.",
        epilog="Examples:\n"
               "  vidscan https://youtu.be/XXXX --dense 4\n"
               "  vidscan match.mp4 --fps 0.5 --dense 5 --cover 0.4\n"
               "  vidscan film.mp4 --range 12:30-15:00 --ocr cuts\n"
               "  vidscan --doctor | --selftest",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="http(s) URL or video file")
    ap.add_argument("--out", type=Path, help=f"output folder (default: {OUT_ROOT}/<slug>)")
    ap.add_argument("--fps", type=float, default=None,
                    help="scan rate in frames per second (default 1; 10 with --skate)")
    ap.add_argument("--dense", type=float, default=4.0,
                    help="extra rate inside action windows, 0 disables (default 4)")
    ap.add_argument("--cover", type=float, default=0.25,
                    help="fraction of the video to densify, 0-1 (default 0.25)")
    ap.add_argument("--range", help="only this segment, mm:ss-mm:ss")
    ap.add_argument("--ocr", choices=["cuts", "all", "off"], default="cuts",
                    help="cuts: only on scene changes (default); all: every frame; off: no OCR")
    ap.add_argument("--ocr-interval", type=float, default=0.0,
                    help="also read text every N seconds (0 = only on cuts). Useful for HUDs.")
    ap.add_argument("--max-frames", type=int, default=20000,
                    help="hard cap on sampled frames (default 20000)")
    ap.add_argument("--context", action="store_true",
                    help="print context.md (compact digest to paste as context) and exit")
    ap.add_argument("--skate", action="store_true",
                    help="skate profile: attempts with air time and pop, plus learned trick names")
    ap.add_argument("--panel", action="store_true",
                    help="only the broadcast graphics: who is on course and the trick label")
    ap.add_argument("--teach", metavar="TRICK@mm:ss",
                    help="label an attempt for the skate profile, e.g. 'kickflip@12.4'")
    ap.add_argument("--names", metavar="A,B,C",
                    help="event skater surnames, to read who is on course from the scoreboard")
    ap.add_argument("--note", metavar="TEXT", help="append a finding to notes.md and exit")
    ap.add_argument("--notes", action="store_true", help="print notes.md for the video")
    ap.add_argument("--library", action="store_true", help="print the shared library index")
    ap.add_argument("--find", metavar="TEXT", help="search the library by title, source or note")
    ap.add_argument("--selftest", action="store_true", help="offline self-check (tracker, cuts, model, OCR)")
    ap.add_argument("--doctor", action="store_true", help="check dependencies and model")
    ap.add_argument("--version", action="version", version=f"vidscan {__version__}")
    args = ap.parse_args()

    if args.doctor:
        return doctor()
    if args.selftest:
        return selftest()
    if args.library:
        from .library import LIBRARY_DIR, rebuild_library
        print(rebuild_library().read_text(encoding="utf-8"))
        print(f"\nlibrary: {LIBRARY_DIR}")
        return 0
    if args.find:
        from .library import search_library
        hits = search_library(args.find)
        if not hits:
            print("nothing in the library matches that")
            return 1
        for h in hits:
            print(f"{h['title']} Â· {hhmmss(h['duration'])} Â· {h['cuts']} cuts Â· {h['folder']}")
            for line in h.get("note_matches", []):
                print(f"    {line.strip()}")
        return 0
    if not args.source:
        ap.print_help()
        return 2
    try:
        if args.panel:
            from .skate import run_panel
            summary, outdir = run_panel(args.source, fps=0.1, out=args.out,
                                        names=[n.strip() for n in (args.names or "").split(",") if n.strip()],
                                        log=print)
            print(summary)
            print(f"\n[panel] written to {outdir / 'panel.json'}")
            return 0
        if args.skate or args.teach:
            from .skate import run_skate
            label = None
            if args.teach:
                m = re.match(r"(.+?)@([\d:.]+)$", args.teach.strip())
                if not m:
                    print("error: --teach expects TRICK@mm:ss (e.g. kickflip@12.4)", file=sys.stderr)
                    return 2
                label = (m.group(1), secs(m.group(2)))
            report, outdir = run_skate(args.source, fps=args.fps or 10.0,
                                       max_frames=args.max_frames, teach_label=label,
                                       out=args.out,
                                       names=[n.strip() for n in (args.names or "").split(",") if n.strip()],
                                       log=print)
            print(report)
            print(f"\n[skate] written to {outdir / 'skate.md'}")
            return 0
        from .library import (append_note, note_key, note_path, note_lines, read_notes,
                              rebuild_library, refresh_context, source_of)
        if args.note or args.notes or args.context:
            outdir = ensure(args.source, fps=args.fps or 1.0, dense=args.dense, t0=0.0, t1=None,
                            ocr=args.ocr, ocr_interval=args.ocr_interval)
            local = source_of(outdir)
            key = note_key(local) if local else outdir.name
            if args.note:
                author = os.environ.get("OPENCODE_AGENT", "")
                path = append_note(key, args.note, author)
                print(f"nota aÃ±adida a {path}")
                rebuild_library()
                return 0
            if args.notes:
                print(read_notes(key) or f"sin notas todavÃ­a: {note_path(key)}")
                return 0
            print(refresh_context(outdir))
            return 0
        t0, t1 = parse_range(args.range)
        markdown, outdir = run(args.source, args.out, args.fps or 1.0, t0, t1, args.ocr,
                               args.max_frames, args.dense, args.cover, args.ocr_interval)
    except VidscanError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    print(markdown)
    print(f"\n[vidscan] written to {outdir / 'index.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

