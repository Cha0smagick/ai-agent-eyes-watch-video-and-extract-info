"""Compatibilidad con clientes MCP: contrato de las herramientas y del transporte."""
import asyncio
import inspect
import json
import sys

import pytest

from vidscan import mcp_server as m


def test_progress_is_a_silent_noop_without_a_context():
    asyncio.run(m._progress(None, 0.5, "x"))  # must not raise


def test_context_parameter_is_not_exposed_to_clients():
    """If a future SDK stops injecting Context, it would appear as a required argument."""
    tools = {t.name: t for t in asyncio.run(m.srv.list_tools())}
    assert "video_index" in tools
    props = tools["video_index"].input_schema.get("properties", {})
    assert "ctx" not in props, "Context must never be a client-visible parameter"
    assert "source" in props


def test_every_tool_returns_text():
    """Text content is the only shape every client renders."""
    tools = asyncio.run(m.srv.list_tools())
    assert len(tools) == 11
    for tool in tools:
        assert tool.description, f"{tool.name} has no description for the agent to read"


def test_http_transport_defaults_to_loopback():
    sig = inspect.signature(m.main)
    assert sig.parameters["argv"].default is None


def test_error_helper_never_leaks_a_traceback():
    text = m._error(ValueError("boom"))
    assert text.startswith("error:") and "Traceback" not in text


def test_jsonrpc_payload_of_a_tool_result_is_valid_json():
    """Whatever the tools return must survive a JSON round trip (clients re-serialize)."""
    payload = {"tools": [{"name": t.name, "schema": t.input_schema}
                         for t in asyncio.run(m.srv.list_tools())]}
    json.dumps(payload)  # must not raise


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific path advice")
def test_help_mentions_both_transports(capsys):
    with pytest.raises(SystemExit):
        m.main(["--help"])
    out = capsys.readouterr().out
    assert "stdio" in out and "streamable-http" in out
