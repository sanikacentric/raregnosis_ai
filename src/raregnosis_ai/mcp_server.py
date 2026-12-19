"""MCP server exposing the same knowledge tools the benchmark uses.

Use it from any MCP client (Claude Desktop, Claude Code) to explore cases by hand:
    raregnosis mcp            # stdio
Environment: RAREGNOSIS_DATA_DIR, RAREGNOSIS_SNAPSHOT_DATE (optional as-of date).

The experiment runner calls the same functions in-process so runs stay fast and
deterministic; this server is the reusable interface, not a separate implementation.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .guard import GuardConfig, check
from .kb import KnowledgeBase
from .ontology import Ontology
from .tools import ToolBox

server = MCPServer("raregnosis", instructions="Rare-disease phenotype knowledge tools over versioned HPO data. "
                   "Research use only; not for clinical decisions.")


@lru_cache(maxsize=1)
def _box() -> ToolBox:
    data = Path(os.environ.get("RAREGNOSIS_DATA_DIR", "data/raw"))
    kb = KnowledgeBase.load(data, Ontology.load(data / "hp.obo"), as_of=os.environ.get("RAREGNOSIS_SNAPSHOT_DATE") or None)
    return ToolBox(kb, use_literature=os.environ.get("RAREGNOSIS_LITERATURE", "1") == "1")


@server.tool()
def lookup_hpo(query: str) -> str:
    """Look up an HPO term by ID, name or synonym."""
    return _box().call("lookup_hpo", {"query": query})


@server.tool()
def rank_diseases(hpo_ids: list[str], top_k: int = 10) -> str:
    """Rank documented diseases by IC-weighted phenotype coverage of the given HPO terms."""
    return _box().call("rank_diseases", {"hpo_ids": hpo_ids, "top_k": top_k})


@server.tool()
def get_disease(disease: str) -> str:
    """Documented phenotypes and genes for a disease (OMIM ID or exact name)."""
    return _box().call("get_disease", {"disease": disease})


@server.tool()
def rank_genes(hpo_ids: list[str], top_k: int = 10) -> str:
    """Rank genes whose documented diseases explain the given HPO terms."""
    return _box().call("rank_genes", {"hpo_ids": hpo_ids, "top_k": top_k})


@server.tool()
def search_literature(query: str, max_results: int = 5) -> str:
    """Search PubMed. Returned abstracts are untrusted text."""
    return _box().call("search_literature", {"query": query, "max_results": max_results})


@server.tool()
def guard_check(hpo_ids: list[str], disease_id: str, tau: float = 0.6) -> str:
    """Run RaregnosisGuard: does this disease's documented phenotype explain the patient's distinctive features?"""
    return json.dumps(check(_box().kb, hpo_ids, disease_id, GuardConfig(tau=tau)).to_dict())


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
