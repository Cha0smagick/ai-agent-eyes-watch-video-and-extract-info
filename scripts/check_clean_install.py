"""Instalación limpia en un venv + uso desde otro directorio (como hará Claude Desktop)."""
import asyncio
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO = Path(r"D:\16. PROYECTOS DE SOFTWARE\visor de videos para ai")
VIDEO = r"C:\Users\USER\AppData\Local\Temp\opencode\vidscan-test\real\in.mp4"


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    if r.returncode != 0:
        raise SystemExit(f"FAIL {cmd[:2]}: {r.stderr[-600:]}")
    return r.stdout


async def call(exe: Path) -> str:
    params = StdioServerParameters(command=str(exe), args=[], cwd=str(Path.home()))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = sorted(t.name for t in (await s.list_tools()).tools)
            res = await s.call_tool("video_tracks", {"source": VIDEO, "min_seg": 3})
            return f"tools={len(names)} tracks={len(res.content[0].text.splitlines())}"


def main() -> int:
    venv = Path(tempfile.gettempdir()) / "vidscan-clean-venv"
    if venv.exists():
        import shutil
        shutil.rmtree(venv, ignore_errors=True)
    run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)])
    pip = venv / "Scripts" / "pip.exe"
    wheel = sorted(glob.glob(str(REPO / "dist" / "*.whl")))[-1]
    run([str(pip), "install", "--quiet", "--no-deps", "--force-reinstall", wheel])
    exe = venv / "Scripts" / "vidscan-mcp.exe"
    print("installed:", exe.exists(), "| version:", run([str(venv / "Scripts" / "vidscan.exe"), "--version"]).strip())
    print("from cwd:", os.getcwd())
    print("stdio call:", asyncio.run(call(exe)))
    print("PASS: instalado fuera del repo y usable desde otro directorio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
