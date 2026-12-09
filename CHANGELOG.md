# Changelog

## Unreleased — calibrating the skate eyes

Measured on a 14-minute SLS finals broadcast (1280×590, static and handheld cameras): the
profile reported **313 attempts where the night had 63**, and every class name above index 8
was wrong.

**Fixed**
- `COCO` was built with `"…".split()`, so two-word names became two entries: 95 labels for 80
  classes. Everything from `traffic light` on was offset — a giraffe was reported as `cow`,
  and the skateboard (`36`) as `sports`. Now the canonical 80-name tuple, with an `assert`.
- `_pick_board` compared a pixel `y` divided by 1000 against a normalised `cy`, so it chose
  the board by confidence instead of by proximity to the feet.
- `--out` was ignored by `--skate`; the report always landed in `~/.vidscan/out`.

**Changed**
- The board is detected on the strip under the skater's feet, at native pixels (the export's
  input is a fixed 640), merged with the full-frame pass; a long `sports ball` box counts as
  the board. Per-class thresholds: board from 0.15, the rest from 0.30.
- Camera drift between frames is subtracted before measuring, and the accumulated shift is
  clamped: a tilt was being read as a jump.
- An attempt now needs evidence: the board left the ground by 0.15 frame heights, or (wide
  shot, board under 30% coverage) the feet cleared half a body height, with air time between
  0.25 s and 1.5 s. The old fallback that used the box bottom as the feet when no ankle was
  visible is gone: that jitter invented most of the false attempts.
- The report keeps every other class: a table of what else was detected, with real names.
  Nothing is thrown away; it just does not feed the attempt maths.

**Measured result**: 313 → 67 attempts (83 with the wide-shot fallback). On the 10 tricks the
broadcast names on screen, 5 have an attempt within a few seconds. The last third of the
video still yields none: with a camera that follows the skater vertically, the feet do not
move in frame, and the profile has no ground reference to measure against. That is the next
piece of work, not a tuning knob.

## 0.5.0 — skate profile: attempts, not tracks

A generic detector on skate footage produced ~1000 two-frame tracks, read the board as
`sports ball` and invented dogs, bears and giraffes. That is not a tuning problem, so the
skate clip gets its own pipeline.

**Added**
- `--skate`: only `person` and `skateboard` survive; every other class is counted and
  discarded, and the report names them.
- A pose model (`yolov8n-pose`, downloaded once) gives feet, hips and shoulders. Feet above
  their resting ground line segment one attempt; the board's rise confirms it.
- Per attempt: air time, pop height in body heights, board rise, travel, speed, and how much
  the board's projected shape turns in the air.
- `--teach "kickflip@12.4"`: labels an attempt. Labels persist per video
  (`labels.jsonl`) and a kNN over the measured features names similar attempts. Below four
  labels, or across fewer than two tricks, it returns `unlabelled` instead of guessing.
- `video_skate(source, teach, fps)` in MCP.
- Tests for segmentation, label matching, the learned matcher and the bad-framing warning.

**Honest limits, stated in the report itself**
- Kickflip vs heelflip cannot be separated: it needs flip direction, which a 2D box does
  not show.
- Slow motion inflates air time in video seconds.
- Under 25 % board coverage the report tells you the framing is wrong and to trust nothing.

## 0.4.0 — runs anywhere MCP runs

**Added**
- `--transport streamable-http` (and `sse`) with `--host`/`--port`/`--path`, for clients that
  connect over the network instead of spawning a process. Loopback by default, with a loud
  warning if you bind anything else.
- `docs/clients.md`: config blocks for opencode, Claude Desktop (three OS paths), Claude
  Code, Cursor, Windsurf, Cline, Zed, generic JSON and HTTP, plus verification commands and
  a symptom→cause table.
- Progress heartbeats on `video_index` for clients that show progress; a silent no-op
  everywhere else.
- `scripts/check_http.py` and `scripts/check_clean_install.py`: the HTTP transport end to
  end, and a wheel installed into a clean venv then called from another directory.
- Compatibility tests: `Context` never appears as a client parameter, every tool returns
  text, tool schemas survive a JSON round trip.

**Verified with**
- the Python SDK client over stdio and HTTP;
- the official **MCP Inspector** (`tools/list` shows the ten tools, `ctx` absent);
- an installed wheel in a fresh venv, invoked from a different working directory.

**Known compatibility limits**
- Text only: no MCP image content (frames are returned as paths), because not every client
  renders images.
- No prompts or resources, deliberately: the most conservative server shape.
- Long calls are not cancellable from most clients; use `time_range` to bound the work.

## 0.3.0 — what was seen becomes a library

The output stopped being a report and became context: markdown that outlives the run and
that a second agent can read without watching the video again.

**Added**
- `context.md` per video: digest of objects, movement, deduplicated on-screen text and
  notes, capped at 8 000 characters. `video_context` serves it over MCP.
- `notes.md` per video: append-only findings, `- [date] (author) text`. Re-indexing never
  touches it. `append_note` refreshes the digest so notes appear immediately.
- `summary.json` per video and a global library at `VIDSCAN_LIBRARY`:
  `library.md` (one row per video, note count) + `library.jsonl` (append-only log).
- CLI: `--context`, `--note`, `--notes`, `--library`, `--find`.
- MCP grows to ten tools: `video_context`, `video_note`, `video_notes`, `library_list`,
  `library_search`.
- HUD deduplication: `MARCADOR 10 - 2`, `11 - 2`, `12 - 3` collapse into one shape with a
  count instead of flooding the digest.
- OpenCode integration shipped in the repo: `skills/vidscan/SKILL.md` (when to use it, the
  loop, recipes for a match and a speedrun) and three commands: `/ver-video`,
  `/nota-video`, `/biblioteca`.

**Changed**
- Default output moved from `./vidscan-out` to `$VIDSCAN_HOME/out`, so every agent and
  project shares one corpus. `--out` and `VIDSCAN_OUT` still override it.
- A run also refreshes the library table; failing to do so never fails the run.

## 0.2.1 — audit round two

Three failure modes that produced a perfect-looking answer with false content.

**Fixed (would break)**
- **Non-ASCII paths produced an empty index.** OpenCV's `imread`/`imwrite` use ANSI paths
  on Windows, so `C:\Users\José\...` or `D:\VÍDEOS\...` silently failed on every frame and
  cached an index with no objects and no text. Frames now go through
  `imdecode`/`encode`+`tofile`, OCR receives the decoded array, and a run that cannot
  decode any frame fails loudly instead of writing an empty index.
- **A replaced video returned the old index.** Validity now includes the source's size and
  mtime, not just its path.
- **Tracks were bridged across scene cuts**, inventing a trajectory between two unrelated
  subjects standing in the same place. The tracker is flushed on every cut.

**Fixed (would cost)**
- `_is_playable` no longer deletes a good download when only `ffprobe` is missing.
- Ctrl-C cleans its scratch directory (`BaseException`, not `Exception`), and stale
  `_raw-*` folders are purged at the start of a run.
- The lock records its pid, is refreshed every 100 frames, and is only considered stale
  after six hours or when the process is gone.
- Re-indexing while a frame is open returns an actionable error instead of a traceback and
  a half-written output folder.
- The output folder now carries a digest of the parameters, so `video_index(fps=2)` and
  `video_tracks()` cannot overwrite each other; cached folders are revalidated.
- On-screen text on a timer is no longer suppressed by the perceptual hash (a one-digit
  HUD change barely moves an 8x8 hash).
- MCP reply sizes have hard ceilings (`max_lines` 2000, `max_tracks` 200, frames 20).
- Truncation in `index.md` is labelled instead of looking complete.

**Minor**
- NMS is per class (`NMSBoxesBatched`), so a chair under a person survives.
- SSRF guard also rejects decimal/hex/short IPv4 literals.
- Download cache recognises any container extension, not just `.mp4`.
- `probe` reports the shown orientation for rotated videos.
- OCR no longer runs in the dense pass when OCR is disabled.

## 0.2.0 — calibration and hardening

Measured, not guessed. The scene-cut detector was rebuilt after it produced 11 false
positives on a handheld single take.

**Changed**
- Scene cuts are now `colour-histogram distance >= 0.30 AND structural correlation <= 0.55`.
  On the calibration set: 4/4 hard cuts, 0 false positives on handheld footage (the old
  luma-only rule got 3/4 and 11 false positives). Evidence: `scripts/calibrate_cuts.py`.
- Floors with no structure (black screen, loading slide) no longer read as "same scene".
- Activity tables only count detections above 0.40 confidence, so low-confidence noise
  stops appearing as if it were an object on screen.
- New `--ocr-interval SECONDS`: read on-screen text on a cadence, independent of cuts.
  Useful for HUDs, timers and scoreboards that change without a scene cut.
- OCR results are deduplicated with a perceptual hash (Hamming <= 4) instead of exact
  equality, so a one-bit change no longer triggers a second full read.
- Per-frame output now records the cut signals (`corr`, `hist`) that justified each
  decision, so a wrong cut can be explained instead of guessed at.

**Added**
- `vidscan --doctor`: dependency, model and onnxruntime provider check.
- Model auto-download into `VIDSCAN_HOME`, verified by **SHA-256** and fetched with a
  timeout (remote weights are code that onnxruntime parses).
- Provider auto-selection: DirectML, CUDA, CoreML, OpenVINO, CPU. `VIDSCAN_PROVIDER`
  forces one.
- Configurable paths: `VIDSCAN_HOME`, `VIDSCAN_OUT`, `VIDSCAN_MODEL`.
- A per-output-folder lock (cross-process) and a per-run scratch directory, so concurrent
  runs cannot delete each other's frames.
- Atomic writes, and `index.md`/`meta.json` written **last**: a crashed run can no longer
  be mistaken for a good index.
- MCP tools run in a worker thread and are serialised per source; `video_index` truncates
  its reply with `max_chars`.
- The model output shape is validated: a segmentation or pose export fails loudly instead
  of producing plausible garbage.
- SSRF guard: loopback, private and link-local URLs are refused before yt-dlp runs
  (`VIDSCAN_ALLOW_PRIVATE=1` opts out).
- Truncated downloads are detected with ffprobe and discarded instead of being reused
  forever.
- `tests/` now has 34 tests: 31 logic (no network, no ffmpeg) plus 3 integration tests
  that build their own clip and skip without ffmpeg.
- `.github/workflows/ci.yml`: Ubuntu and Windows, Python 3.10 and 3.12, plus a Linux job
  with ffmpeg, the cached model, `--selftest` and a real MCP handshake.
- `constraints.txt` pins the versions actually tested.

**Performance**
- Detector pre-processing through `cv2.dnn.blobFromImage`: 15.3 → 12.0 ms per frame
  (−22 %, identical detections).
- Pass 2 no longer runs OCR when it is disabled (it was reading text again after pass 1).
- `video_text` with a time range no longer rebuilds the whole index just to filter it.
- A URL source is resolved once per run instead of twice (two `yt-dlp` startups).

**Fixed**
- `ffmpeg 9` compatibility: `-vsync` was removed upstream.
- Windows-only font path in the self-test.
- Cached results are invalidated when the engine version changes.

**Known limitations (unchanged)**
- A hard cut between two frames with the same palette and layout is not flagged as a
  cut. `--ocr-interval` still captures the text change.
- No speech-to-text of its own; YouTube subtitles only.
- Tiny fast objects are still lost at low sampling rates.

## 0.1.0 — first working version

Local perception pipeline (YOLOv8n + DIS optical flow + RapidOCR), two-pass sampling,
`index.md` / `detections.jsonl` / `tracks.json`, and an MCP server with five tools.
