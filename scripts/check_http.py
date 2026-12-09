"""Prueba del transporte HTTP: arranca el servidor y lo usa como haría un cliente web."""
import asyncio
import subprocess
import sys
import time

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = "http://127.0.0.1:8931/mcp"


async def call_once() -> str:
    async with streamable_http_client(URL) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = sorted(t.name for t in (await s.list_tools()).tools)
            res = await s.call_tool("library_list", {})
            return f"tools={len(names)} first={names[0]} library={len(res.content[0].text)} chars"


async def main() -> int:
    proc = subprocess.Popen([sys.executable, "-m", "vidscan.mcp_server", "--transport",
                             "streamable-http", "--port", "8931"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(60):
            await asyncio.sleep(0.5)
            if proc.poll() is not None:
                print("server died:", proc.stderr.read()[-800:])
                return 1
            try:
                print("HTTP PASS:", await asyncio.wait_for(call_once(), timeout=20))
                return 0
            except Exception:
                continue
        print("HTTP FAIL: no response in 30s")
        return 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
