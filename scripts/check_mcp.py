"""Prueba de integracion real: arranca el servidor MCP por stdio y usa sus herramientas.

Uso:  python scripts/check_mcp.py [url-o-archivo-de-video]
Sin argumento verifica el handshake y tools/list.
"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED = {"video_index", "video_text", "video_tracks", "video_events", "video_frames",
            "video_context", "video_note", "video_notes", "library_list", "library_search",\n            "video_skate"}


async def main() -> int:
    video = sys.argv[1] if len(sys.argv) > 1 else ""
    params = StdioServerParameters(command=sys.executable, args=["-m", "vidscan.mcp_server"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            print("tools:", sorted(names))
            assert names == EXPECTED, f"faltan herramientas: {EXPECTED - names}"
            if not video:
                print("PASS handshake + tools/list")
                return 0
            calls = [("video_index", {"source": video, "dense": 0}),
                     ("video_text", {"source": video}),
                     ("video_tracks", {"source": video}),
                     ("video_events", {"source": video, "t0": 1, "t1": 3}),
                     ("video_frames", {"source": video, "t0": 0, "t1": 20, "n": 3}),
                     ("video_context", {"source": video}),
                     ("video_note", {"source": video, "text": "check_mcp: nota de prueba",
                                     "author": "check_mcp"}),
                     ("video_notes", {"source": video}),
                     ("library_list", {}),
                     ("library_search", {"query": "check_mcp"})]
            for name, args in calls:
                res = await s.call_tool(name, args)
                txt = res.content[0].text if res.content else ""
                assert txt.strip(), f"{name} devolvio vacio"
                print(f"PASS {name}: {len(txt)} chars | {txt.splitlines()[0][:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
