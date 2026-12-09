# Changelog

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
