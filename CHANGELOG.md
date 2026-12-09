# Changelog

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
