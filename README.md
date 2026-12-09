# vidscan

**Give your AI agents eyes on video — locally, for free.**

Point it at a YouTube link or a local file. It tells you what objects and people appear,
**where**, **when**, **which way they move**, and reads **on-screen text** (HUD, score,
burned-in subtitles, titles). The vision work runs on your machine, so it costs
**zero AI tokens**; the agent only spends tokens reasoning, or looking at the 3-5 frames
it actually needs.

[![ci](https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info/actions/workflows/ci.yml/badge.svg)](https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

## Why

Multimodal models lose most of what happens in a video: they see a handful of frames, or
nothing. Transcribing audio is not seeing. This is the missing eye: cheap, deterministic
perception that turns a video into a queryable timeline, plus the frames themselves so
the agent can look at the exact moment you ask about.

## How it works

| Layer | Tech | Measured on an i7-12700F (no NVIDIA) |
|---|---|---|
| Object detection (80 COCO classes) | YOLOv8n ONNX | **9-17 ms/frame** (DirectML) |
| Motion and camera direction | DIS optical flow (ultrafast) | **0.5 ms/frame** |
| Tracks (who/where/to where) | IoU tracker per class | negligible |
| On-screen text | RapidOCR (onnxruntime) | 370-630 ms/frame |
| Shot cuts | frame diff on downscaled frames | negligible |

**Two passes.** A cheap scan at `--fps` (default 1) locates the video, then a dense pass at
`--dense` fps (default 4) runs **only inside the windows where something moves**. That is
what lets you follow a ball, a speedrun segment or a fight without processing the whole
film at full rate.

A 2-minute test clip: 240 frames, detection + tracks + OCR in **~37 s, 0 € of AI**.

## Install

Not on PyPI yet — build from source:

```bash
git clone https://github.com/Cha0smagick/ai-agent-eyes-watch-video-and-extract-info
cd ai-agent-eyes-watch-video-and-extract-info
pip install -e .
```

External binaries (not pip-installable):

```bash
# Windows
winget install ffmpeg yt-dlp
# macOS
brew install ffmpeg yt-dlp
# Debian/Ubuntu
sudo apt install ffmpeg && pipx install yt-dlp
```

The YOLOv8n model (~12.8 MB) downloads on first run into `~/.vidscan/models`.
Verify everything:

```bash
vidscan --doctor
```

### GPU (optional, big win)

`onnxruntime` picks the fastest available backend automatically: DirectML (any DX12 GPU,
Windows), CUDA, CoreML (Apple), OpenVINO, then CPU.

```bash
pip install onnxruntime-directml   # Windows, AMD/Intel/NVIDIA
pip uninstall -y onnxruntime       # DirectML package replaces it
pip install onnxruntime-gpu        # Linux/Windows NVIDIA
```

Force a backend with `VIDSCAN_PROVIDER=DmlExecutionProvider`.

## CLI

```bash
vidscan "https://www.youtube.com/watch?v=XXXXXXXX" --fps 1 --dense 4
vidscan video.mp4 --range 02:10-03:40
vidscan speedrun.mp4 --fps 0.5 --dense 5 --cover 0.4    # fast action
vidscan --selftest                                     # 5 checks, no network
```

Output in `vidscan-out/<slug>/`:

| File | Content |
|---|---|
| `index.md` | activity windows (objects as % of frames, motion, camera, cuts), track table, OCR timeline |
| `detections.jsonl` | one line per frame: boxes, class, confidence, normalized center, track id, flow, text |
| `tracks.json` | trajectories with full path |
| `frames/` | the sampled frames, so the agent can look |

## MCP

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

That block works in `opencode.json`. For Claude Desktop use
`"command": "vidscan-mcp", "args": []` under `mcpServers`. Windows and venvs where the
entry point is not on PATH: put the absolute path to `vidscan-mcp.exe` (`where vidscan-mcp`)
inside `command`.

| Tool | Use |
|---|---|
| `video_index(source, fps, dense, time_range)` | full index; builds and caches |
| `video_text(source, pattern, time_range)` | on-screen text, regex filterable |
| `video_tracks(source, label, min_seg)` | trajectories: where, when, which way |
| `video_events(source, t0, t1, label)` | frame-by-frame detail for one range |
| `video_frames(source, t0, t1, n)` | image paths to look at with native vision |

`label` takes COCO class names: `person`, `sports ball`, `car`, `dog`…

The index is cached per `source + parameters`: the second question is instant. A different
`time_range` or `fps` produces its own folder.

## Environment

| Var | Default | Meaning |
|---|---|---|
| `VIDSCAN_HOME` | `~/.vidscan` | models and download cache |
| `VIDSCAN_OUT` | `./vidscan-out` | where indexes are written |
| `VIDSCAN_PROVIDER` | auto | force an onnxruntime provider |
| `VIDSCAN_MODEL` | `$VIDSCAN_HOME/models/yolov8n.onnx` | custom model path |

## Limits (read before believing anything)

- **No free semantic understanding.** "Goal", "boss defeated", "jump with a spin" come from
  OCR of the HUD + trajectories + the agent looking at marked frames. The system supplies
  evidence; interpretation is the agent's job.
- Tiny fast objects (a football at 1 fps) get lost. `--dense 5 --cover 0.5` helps a lot but
  this is not a dedicated sports tracker.
- Audio is only read through YouTube subtitles (via yt-dlp, occasionally rate-limited).
  There is no speech-to-text of its own.
- Long videos mean slow downloads on a slow link. Downloads are cached and never repeated.

## Development

```bash
pip install -e ".[dev]"
pytest -q                     # logic tests, no network
vidscan --selftest            # model + OCR + tracker on a synthetic clip
python scripts/check_mcp.py <url-or-file>   # real MCP handshake + all 5 tools
```

## License

MIT. Model: YOLOv8n via [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
exported to ONNX; OCR by [RapidOCR](https://github.com/RapidAI/RapidOCR).
