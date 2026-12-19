import asyncio
import json
import sys

import pytest


def test_mcp_server_exposes_tools(monkeypatch):
    from conftest import FIX
    monkeypatch.setenv("RAREGNOSIS_DATA_DIR", str(FIX))
    monkeypatch.setenv("RAREGNOSIS_LITERATURE", "0")
    from raregnosis_ai import mcp_server
    mcp_server._box.cache_clear()
    names = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    assert {"lookup_hpo", "rank_diseases", "get_disease", "rank_genes", "search_literature", "guard_check"} <= names
    out = json.loads(mcp_server.guard_check(["HP:0002069"], "OMIM:100001", tau=0.5))
    assert out["decision"] in {"supported", "insufficient"}
    assert json.loads(mcp_server.rank_diseases(["HP:0000501"], 1))[0]["disease_id"] == "OMIM:100002"
    with pytest.raises(ValueError):
        mcp_server.search_literature("x")  # literature disabled


def test_mcp_client_over_real_stdio():
    """Starts this repo's MCP server as a subprocess and calls it through MCPToolSource,
    the same path BioLit MCP takes in a real run."""
    import sys
    from conftest import FIX
    from raregnosis_ai.mcp_client import MCPToolSource
    src = MCPToolSource([sys.executable, "-m", "raregnosis_ai.mcp_server"], prefix="u_", allow=("rank_diseases",),
                        env={"RAREGNOSIS_DATA_DIR": str(FIX), "RAREGNOSIS_LITERATURE": "0"}, label="raregnosis")
    with src:
        assert [t["name"] for t in src.tools] == ["u_rank_diseases"]
        assert src.owns("u_rank_diseases") and not src.owns("rank_diseases")
        out = src.call("u_rank_diseases", {"hpo_ids": ["HP:0000501"], "top_k": 1})
    assert out.startswith('<untrusted_tool_output source="raregnosis">') and "OMIM:100002" in out


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path parsing")
def test_from_env_keeps_windows_backslashes(monkeypatch):
    from raregnosis_ai.mcp_client import MCPToolSource
    monkeypatch.setenv("BIOLIT_MCP_COMMAND", r'"C:\Program Files\py\python.exe" -m biolit_mcp')
    assert MCPToolSource.from_env().command == [r"C:\Program Files\py\python.exe", "-m", "biolit_mcp"]
    monkeypatch.setenv("BIOLIT_MCP_COMMAND", r"C:\venv\python.exe C:\biolit\server.py")
    assert MCPToolSource.from_env().command == [r"C:\venv\python.exe", r"C:\biolit\server.py"]


def test_toolbox_routes_to_external_source(kb):
    from raregnosis_ai.tools import ToolBox

    class Stub:
        tools = [{"name": "biolit_search_pubmed", "description": "x", "input_schema": {"type": "object"}}]
        def owns(self, n): return n == "biolit_search_pubmed"
        def call(self, n, a): return "<untrusted_tool_output>ok</untrusted_tool_output>"

    box = ToolBox(kb, use_literature=True, external=Stub())
    names = [t["name"] for t in box.definitions]
    assert "biolit_search_pubmed" in names and "search_literature" not in names and names[-1] == "submit_answer"
    assert "ok" in box.call("biolit_search_pubmed", {"query": "q"})
