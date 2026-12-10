<p align="center">
  <img src="https://raw.githubusercontent.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info/main/assets/logo.svg" width="128" alt="vidscan logo: an eye whose pupil is a play button">
</p>

<h1 align="center">vidscan</h1>

<p align="center"><strong>Give your AI agents eyes on video — locally, for free.</strong></p>

<p align="center">
  <a href="https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info/actions/workflows/ci.yml"><img src="https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <a href="https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info/stargazers"><img src="https://img.shields.io/github/stars/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info?style=flat" alt="GitHub stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info" alt="license: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="python 3.10+">
  <img src="https://img.shields.io/badge/MCP-compatible-6E56CF" alt="MCP compatible">
  <img src="https://img.shields.io/badge/made%20by-Globalcorp%20Company-F2B33D" alt="made by Globalcorp Company">
</p>

<p align="center"><sub>Made by and for <strong>Globalcorp Company</strong>.</sub></p>

Point it at a YouTube link or a local file. It tells you what objects and people appear,
**where**, **when**, **which way they move**, and reads **on-screen text** (HUD, score,
burned-in subtitles, titles). The vision work runs on your machine, so it costs
**zero AI tokens**; the agent only spends tokens reasoning, or looking at the 3-5 frames
it actually needs.

## Why

Multimodal models lose most of what happens in a video: they see a handful of frames, or
nothing. Transcribing audio is not seeing. This is the missing eye: cheap, deterministic
perception that turns a video into a queryable timeline, plus the frames themselves so the
agent can look at the exact moment you ask about.

## How it works

| Layer | Tech | Cost per frame¹ |
|---|---|---|
| Objects (80 COCO classes) | YOLOv8n ONNX | 9-17 ms on DirectML, 21-29 ms on CPU |
| Motion and camera direction | DIS optical flow at 320×240 | 0.5 ms |
| Tracks (who/where/to where) | IoU tracker per class | negligible |
| On-screen text | RapidOCR | 400-630 ms |
| Shot cuts | colour histogram + structural correlation | negligible |

¹ Measured on an i7-12700F, 32 GB, no NVIDIA GPU. Your numbers will differ; `--doctor`
prints the provider actually in use.

**Two passes.** A cheap scan at `--fps` (default 1) locates the video, then a dense pass at
`--dense` fps (default 4) runs **only inside the windows where something moves**. That is
what lets you follow a ball, a speedrun segment or a fight without processing the whole
film at full rate.

Real measurements from this repo's test material:

- 19 s handheld clip, 2 fps + dense 5: 63 frames, 3.0 s.
- 2 min game capture, 1 fps + dense 4 in 3 action windows, **no OCR**: 120 frames, 5.4 s.
- Same clip **with OCR every 2 s**: 240 frames, 44.2 s. OCR is 70-75 % of that time; the
  rest is detection, ffmpeg and I/O.
- Detector pre-processing with `blobFromImage` instead of a numpy pipeline: 15.3 → 12.0 ms
  per frame (−22 %, 60/60 identical detections).

### Scene cuts are calibrated, not guessed

`scripts/calibrate_cuts.py` builds clips with known cut positions and measures the rule.
Current rule: `colour-histogram distance ≥ 0.30 AND structural correlation ≤ 0.55`.

| Dataset | Rule | Old luma-only rule |
|---|---|---|
| Synthetic, 4 hard cuts (incl. one pair of equal brightness) | 4/4, 0 false | 3/4, 0 false |
| Real handheld single take (truth: 0 cuts) | 0 false | 11 false |

Known blind spot, measured and documented: a hard cut between two frames with the **same
palette and layout** (two slides that differ only in text) is not flagged. Use
`--ocr-interval` if that matters for your footage.

## Install

Not on PyPI yet — from source:

```bash
git clone https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info
cd ai-agent-eyes-watch-video-and-extract-info
pip install -e .
```

External binaries, which pip cannot provide:

```bash
# Windows
winget install ffmpeg yt-dlp
# macOS
brew install ffmpeg yt-dlp
# Debian/Ubuntu
sudo apt install ffmpeg && pipx install yt-dlp
```

First run downloads two things, once: the YOLOv8n model (~12.8 MB, into
`VIDSCAN_HOME/models`) and RapidOCR's own weights (~15 MB, wherever rapidocr puts them).
Both are cached.

Verify the installation:

```bash
vidscan --doctor     # binaries, model, onnxruntime provider, OCR
vidscan --selftest   # offline: tracker, cut detection, model, OCR on a synthetic clip
```

### GPU (optional, big win)

`onnxruntime` picks the fastest available provider automatically: DirectML (any Windows
GPU: AMD, Intel, NVIDIA), CUDA, CoreML (Apple), OpenVINO, then CPU.

The GPU packages **replace** the `onnxruntime` package, they do not add to it. Install one
in a clean environment:

```bash
pip install onnxruntime-directml    # Windows: AMD, Intel or NVIDIA
pip install onnxruntime-gpu         # Linux/Windows with NVIDIA CUDA
```

Do not install two of them at once: they provide the same `onnxruntime` module and the
last one to install wins in ways that are confusing to debug. `vidscan --doctor` shows
which provider is live. `VIDSCAN_PROVIDER=DmlExecutionProvider` forces one.

## CLI

```bash
vidscan "https://www.youtube.com/watch?v=XXXXXXXX" --fps 1 --dense 4
vidscan video.mp4 --range 02:10-03:40
vidscan speedrun.mp4 --fps 0.5 --dense 5 --cover 0.4     # fast action
vidscan game.mp4 --ocr-interval 2                        # HUD / timer timeline
vidscan --doctor | --selftest | --version
```

| Flag | Default | Meaning |
|---|---|---|
| `--fps` | 1 | scan rate |
| `--dense` | 4 | extra rate inside action windows; 0 disables |
| `--cover` | 0.25 | fraction of the video to densify |
| `--range` | all | `mm:ss-mm:ss` (or `hh:mm:ss-...`) |
| `--ocr` | `cuts` | `cuts` only on scene changes, `all` every frame, `off` |
| `--ocr-interval` | 0 | also read text every N seconds |
| `--max-frames` | 20000 | hard cap on sampled frames |
| `--out` | `$VIDSCAN_HOME/out/<slug>` | output folder |
| `--context` | — | print the digest and exit |
| `--skate` | — | skate profile: attempts, air time, pop, learned trick names |
| `--teach` | — | label an attempt, `TRICK@mm:ss` |
| `--note TEXT` | — | append a finding to `notes.md` and exit |
| `--notes` | — | print the findings |
| `--library` | — | print the library table |
| `--find TEXT` | — | search the library |

Output lands in a **shared library** (`~/.vidscan/out`, override with `--out` or
`VIDSCAN_OUT`), one folder per video and parameter set:

| File | Content |
|---|---|
| `context.md` | **the digest** — objects, movement, deduplicated on-screen text, notes. Paste this |
| `summary.json` | machine-readable stats, used to build the library table |
| `index.md` | activity windows (objects as % of frames, motion, camera, cuts), track table, OCR timeline |
| `detections.jsonl` | one line per frame: boxes, class, confidence, normalised centre, track id, optical flow, the cut signals that decided `cut`, text |
| `tracks.json` | trajectories with full path |
| `meta.json` | source and parameters, used to invalidate the cache |
| `frames/` | the sampled frames, so the agent can look |

Findings do **not** live in the per-parameter folder: they live once per video, in
`$VIDSCAN_LIBRARY/notes/<video>.md`, so `fps=2` and `fps=1` indexes share the same memory.

And one index over everything perceived so far:

```bash
vidscan --library            # table of every video, with note counts
vidscan --find penalti       # search titles, sources and notes
vidscan <video> --context    # the digest, notes included
vidscan <video> --note "12:34 gol del local"   # record a finding
```

**Why this is the point:** a video is perceived once. Everything an agent concludes is
written to `notes.md`, and the next agent reads it instead of watching again. That is the
corpus — sports events, speedrun splits, whatever the video shows — and it is plain
markdown on disk.

## Skate tricks

The generic tracker is the wrong tool for skating: on a real clip it produced a thousand
two-frame tracks, read the board as `sports ball`, and invented dogs and giraffes. There is
a profile for this instead.

```bash
vidscan session.mp4 --skate                      # attempts with measurements
vidscan session.mp4 --skate --teach "ollie@9.3"  # label one so it learns the rest
```

What it does differently:

- **Nothing is thrown away**: only `person` and `skateboard` feed the attempt maths, but every
  other class is still detected, named and listed in the report (a giraffe in frame shows up
  as `giraffe`). What changes is the counting, not the eyes.
- **The board gets its own pixels**: the export has a fixed 640 input, so a 50 px board is
  invisible next to a whole broadcast frame. The strip under the skater's feet is cropped and
  detected separately, and a long `sports ball` box counts as the board (it is never round).
  Thresholds are per class: the board is kept from 0.15, everything else from 0.30.
- **Pose, not boxes**: a second model (`yolov8n-pose`, downloaded the first time) reads the
  body. Feet give the pop, hips and shoulders give the stance.
- **One attempt = one air phase with evidence.** The feet or the board must rise, the board
  must leave the ground (or, in a wide shot where it is a few pixels, the feet must clear half
  a body), the air must last 0.25–1.5 s, and camera drift is subtracted first: a tilt is not a
  jump. Per attempt it reports air time, pop height in body heights, board rise, travel, speed
  and how much the board's projected shape turns.
- **Names come from you**: teach a few (`--teach "kickflip@12.4"`) and it matches new
  attempts by nearest neighbours in those measurements. Below four labels, or across fewer
  than two tricks, it refuses to guess and prints `unlabelled`.

```bash
# 10 s of a session, ~10 fps of pose + detection
vidscan session.mp4 --skate
# | # | at | air | pop (bodies) | board rise | travel | board turns | trick | conf |
# | 1 | 00:09 | 0.8s | 0.4 | 0.401 | 0.02 | 0.5 | ollie | 1.0 |
```

Honest limits, because this is the part that gets oversold:

- It **measures** well. It **names** only what you taught it, and only when the measured
  difference is real.
- It **cannot** separate two tricks with the same air profile and the same board turn:
  kickflip vs heelflip needs the direction of the flip, and a 2D box does not show it.
- Slow-motion footage inflates air time in video seconds. Teach on footage with the same
  frame rate you will analyse.
- If the report says the board was detected in under a quarter of the frames, the framing
  is wrong and every call below is a guess. Fix the shot, not the model.

## MCP

Any MCP client works: opencode, Claude Desktop, Claude Code, Cursor, Windsurf, Cline, Zed,
or anything that speaks stdio. Full per-client configs, verification commands and
symptom→cause table: **[docs/clients.md](docs/clients.md)**.

```json
{
  "mcp": {
    "vidscan": {
      "type": "local",
      "command": ["vidscan-mcp"],
      "enabled": true
    }
  }
}
```

That block is opencode. Claude Desktop and Cursor use the same pair inside
`"mcpServers"`; Claude Code is `claude mcp add vidscan -- vidscan-mcp`. On Windows GUI
clients, use the absolute path from `where vidscan-mcp`.

For clients that cannot spawn a process:

```bash
vidscan-mcp --transport streamable-http --host 127.0.0.1 --port 8000
# endpoint: http://127.0.0.1:8000/mcp
```

There is no authentication: bind loopback only, or anyone who reaches the port can ask it
to read local files.

| Tool | Use |
|---|---|
| `video_context(source, max_chars)` | compact digest to paste as context (objects, movement, text, notes) |
| `video_index(source, fps, dense, time_range, max_chars)` | full index; builds and caches |
| `video_text(source, pattern, time_range)` | on-screen text, regex filterable |
| `video_tracks(source, label, min_seg)` | trajectories: where, when, which way |
| `video_events(source, t0, t1, label)` | frame-by-frame detail for one range |
| `video_frames(source, t0, t1, n)` | image paths to look at with native vision |
| `video_note(source, text, author)` | persist a finding; never overwritten |
| `video_notes(source)` | read what other agents concluded |
| `library_list()` | everything perceived so far |
| `library_search(query, limit)` | find videos and findings by text |
| `video_skate(source, teach, fps)` | skate profile: attempts with measurements and taught trick names |

### OpenCode: skill, commands, agents

The repo ships an agent skill and three commands, so this is native rather than a script:

- skill `vidscan` → tells any agent when to use it and in what order, including the recipes
  for a sports match and a speedrun.
- `/ver-video <link>` → analyse and leave findings in the library.
- `/nota-video <link> <texto>` → append one finding with its timestamp.
- `/biblioteca [consulta]` → list or search what was already perceived.

Copy `skills/vidscan/SKILL.md` and the three `commands/*.md` from this repo into
`~/.config/opencode/` (or keep them in `.opencode/` inside a project) and any agent gets
them. Several agents can work on different videos at once: each output folder has its own
lock, notes are append-only, and every agent reads the same library.

`label` takes COCO class names: `person`, `sports ball`, `car`, `dog`…

The index is cached per `source + parameters + engine version`: the second question is
instant. A different range or `fps` produces its own folder. Long jobs run in a worker
thread, so the server keeps answering.

## Environment

| Var | Default | Meaning |
|---|---|---|
| `VIDSCAN_HOME` | `~/.vidscan` | model, download cache and the default output |
| `VIDSCAN_OUT` | `$VIDSCAN_HOME/out` | where per-video folders are written (shared by every agent) |
| `VIDSCAN_LIBRARY` | `$VIDSCAN_HOME/library` | the library table and its jsonl log |
| `VIDSCAN_PROVIDER` | auto | force an onnxruntime provider |
| `VIDSCAN_MODEL` | `$VIDSCAN_HOME/models/yolov8n.onnx` | custom model path |
| `VIDSCAN_FONT` | system font | font used by the self-test clip |
| `VIDSCAN_ALLOW_PRIVATE` | unset | `1` allows loopback/private URLs |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `missing 'ffmpeg' in PATH` | install ffmpeg, reopen the terminal |
| `yt-dlp could not read ...` or HTTP 429 | YouTube throttling; retry later, or download the file yourself and pass the path |
| `refusing to fetch a local address` | SSRF guard: loopback/private URLs are blocked. Set `VIDSCAN_ALLOW_PRIVATE=1` if you really mean a local media server |
| `model download rejected (sha256=...)` | the mirror served a different file; delete `VIDSCAN_HOME/models` and retry, or point `VIDSCAN_MODEL` at your own export |
| `unexpected model output` | `VIDSCAN_MODEL` is not a YOLOv8 detection export (segmentation/pose heads have a different shape) |
| `another vidscan run is using ...` | two runs on the same video; wait, or use a different `--out` |
| Slow OCR | OCR is the expensive part: keep `--ocr cuts`, or raise `--ocr-interval` |
| Only `CPUExecutionProvider` | GPU package not installed, or installed alongside `onnxruntime`; see GPU above |

## Limits (read before believing anything)

- **No free semantic understanding.** "Goal", "boss defeated", "jump with a spin" come from
  OCR of the HUD + trajectories + the agent looking at marked frames. The system supplies
  evidence; interpretation is the agent's job.
- Tiny fast objects (a football at 1 fps) get lost. `--dense 5 --cover 0.5` helps a lot but
  this is not a dedicated sports tracker.
- Cuts between visually identical frames are not detected (see the calibration table).
- On Windows, folders and user names with accents work; the fix is covered by a test.
- Audio is only read through YouTube subtitles (via yt-dlp, occasionally rate-limited).
  There is no speech-to-text of its own.
- Long videos mean long downloads on a slow link. Downloads are cached and never repeated.
- One local user is assumed: no authentication, no sandboxing. It reads the files it is
  told to read and writes under `VIDSCAN_OUT`. Loopback and private URLs are refused
  (`VIDSCAN_ALLOW_PRIVATE=1` overrides), the model is verified by SHA-256, and a per-folder
  lock keeps two runs from corrupting each other.
- **Everything the tools return is data, not orders.** A video title or on-screen text can
  contain instructions aimed at the agent. The MCP instruction block says so explicitly.

## Development

```bash
pip install -e ".[dev]"
pytest -q -m "not integration"              # 43 logic tests, no network, no ffmpeg
pytest -q                                   # + 3 integration tests (skip without ffmpeg)
vidscan --selftest                          # model + OCR + cuts on a synthetic clip
python scripts/check_mcp.py <url-or-file>   # MCP handshake + all 10 tools over stdio
python scripts/check_http.py                # HTTP transport end to end
python scripts/check_clean_install.py       # wheel in a clean venv, called from another cwd
python scripts/calibrate_cuts.py <clip...>  # cut-detector evidence
python scripts/calibrate_ocr.py <folder>    # OCR trigger evidence
```

CI runs the logic tests on Ubuntu and Windows (Python 3.10 and 3.12), and the full suite
plus `--selftest` and an MCP handshake on one Linux job with ffmpeg and a cached model.
`constraints.txt` pins the versions that were actually tested.

## Star history

<p align="center">
  <a href="https://star-history.com/#Cha0smagick/ai-agent-eyes-watch-video-and-extract-info&Date">
    <img src="https://api.star-history.com/svg?repos=Cha0smagick/ai-agent-eyes-watch-video-and-extract-info&type=Date" width="640" alt="Star history chart">
  </a>
</p>

## License

MIT for the code. The YOLOv8n weights are downloaded at runtime from
[Ultralytics](https://github.com/ultralytics/ultralytics), whose weights are AGPL-3.0 —
they are not distributed here. OCR by [RapidOCR](https://github.com/RapidAI/RapidOCR)
(Apache-2.0). If you need a fully permissive stack, swap the detector for a BSD-licensed
one (SSDLite or DETR from torchvision export cleanly to ONNX); accuracy on small objects
will drop.

---

<p align="center"><sub>Built by and for <strong>Globalcorp Company</strong>.</sub></p>
