# Connecting vidscan to your client

One install, then a small config block per client. The server speaks standard MCP over
**stdio** (what desktop clients spawn) or **streamable HTTP** (for clients that connect
over the network). It exposes ten tools and nothing else — no prompts, no resources — which
is the most compatible shape a server can have.

## 1. Install once

```bash
pip install vidscan-mcp          # once published
# or, from a clone:
pip install -e .
vidscan --doctor                 # binaries, model, provider, OCR
```

`vidscan --doctor` must end with `all good`. The first run also downloads the YOLO model
(~12.8 MB) into `VIDSCAN_HOME`.

> **Windows, GUI clients:** a desktop app often has a different `PATH` than your terminal.
> If the server fails to start, use the absolute path. Get it with `where vidscan-mcp`
> (usually `C:\Users\<you>\AppData\Local\Programs\Python\Python312\Scripts\vidscan-mcp.exe`).

## 2. The block every client understands

Most clients want the same shape; only the key and the file change.

```json
{
  "command": "vidscan-mcp",
  "args": []
}
```

With environment, if you want a separate library or a forced provider:

```json
{
  "command": "vidscan-mcp",
  "args": [],
  "env": {
    "VIDSCAN_HOME": "D:\\vidscan",
    "VIDSCAN_PROVIDER": "DmlExecutionProvider"
  }
}
```

## 3. Per client

### opencode

`opencode.json` (project or `~/.config/opencode/`):

```json
{
  "mcp": {
    "vidscan": { "type": "local", "command": ["vidscan-mcp"], "enabled": true }
  }
}
```

### Claude Desktop

| OS | File |
|---|---|
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |
| macOS | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Linux | `~/.config/Claude/claude_desktop_config.json` |

```json
{
  "mcpServers": {
    "vidscan": { "command": "vidscan-mcp", "args": [] }
  }
}
```

Restart the app completely (quit from the tray, not just close the window). Then ask it to
watch a video.

### Claude Code

```bash
claude mcp add vidscan -- vidscan-mcp
```

### Cursor

`.cursor/mcp.json` in the project, or `~/.cursor/mcp.json` globally:

```json
{
  "mcpServers": {
    "vidscan": { "command": "vidscan-mcp", "args": [] }
  }
}
```

### Windsurf

`~/.codeium/windsurf/mcp_config.json`, same `mcpServers` shape as Cursor.

### Cline (VS Code)

Cline panel → **MCP Servers** → **Configure MCP Servers**. It opens a JSON file whose path
changes between versions; paste the `mcpServers` block above.

### Zed

`settings.json` (command palette → "zed: open settings"). Field names for context servers
have changed across Zed releases; if `context_servers` is not accepted, check the version's
docs and use the same `command`/`args` pair.

```json
{
  "context_servers": {
    "vidscan": { "command": "vidscan-mcp", "args": [] }
  }
}
```

### Any client that needs HTTP

For web connectors, remote agents, or clients that cannot spawn a process:

```bash
vidscan-mcp --transport streamable-http --host 127.0.0.1 --port 8000
# endpoint: http://127.0.0.1:8000/mcp
```

`--transport sse` is also available for older HTTP clients.

> Binding to anything other than `127.0.0.1` exposes **file-reading** tools to whoever can
> reach the port. The server prints a warning; the SDK's DNS-rebinding protection stays on.
> There is no authentication: do not expose it to an untrusted network.

## 4. Check it before blaming the client

```bash
python scripts/check_mcp.py                 # handshake + all ten tools over stdio
python scripts/check_mcp.py <video>         # same, with real data
python scripts/check_http.py                # HTTP transport end to end
python scripts/check_clean_install.py       # installs a wheel in a clean venv and calls it
```

All four are run in this repo; the last two are the ones that catch client-side problems.

## 5. Symptoms and causes

| Symptom | Cause |
|---|---|
| Client shows the server but no tools | it started with another Python; set the absolute path |
| `spawn vidscan-mcp ENOENT` | not on the GUI's `PATH`; use the full path |
| First call "hangs" for minutes | it is indexing a long video; it is cached afterwards |
| Tools return `error: missing 'ffmpeg'` | install ffmpeg on the `PATH` of the **client's** environment |
| `model download rejected` | mirror served a different file; delete `VIDSCAN_HOME/models` |
| Progress bar never appears | the client does not support progress notifications; harmless |
| Only CPU provider | GPU package missing; `pip install onnxruntime-directml` (Windows) |

## Known compatibility limits

- Text content only: the tools return strings (paths for frames), never MCP image content,
  because not every client renders it. Open the paths with your client's own file tools.
- No prompts or resources: some clients list them; there are none to list.
- Long calls are not cancellable from the client's side in most clients. Prefer a
  `time_range` to bound the work.
- Verified here against: the Python SDK client (stdio and HTTP), an installed wheel in a
  clean venv, opencode's MCP loader, and the MCP Inspector CLI. Not verified against
  Claude Desktop itself (no GUI in this environment).
