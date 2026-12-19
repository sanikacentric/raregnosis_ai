"""A no-LLM stand-in for the Anthropic client: `raregnosis run --model offline-ranker`.

It calls rank_diseases once and submits the top hit, with the coverage score as its
confidence. Two uses: checking an installation without spending API credit, and a
control baseline that answers "does Claude add anything over the phenotype ranker?"
Without tools (config A) it has no knowledge and always abstains.
"""

from __future__ import annotations

import itertools
import json
import re
from types import SimpleNamespace

_HP = re.compile(r"HP:\d{7}")
_ids = itertools.count()


def _block(name: str, inp: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"off_{next(_ids)}", name=name, input=inp)


def _resp(block: SimpleNamespace) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=0, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    return SimpleNamespace(content=[block], stop_reason="tool_use", usage=usage)


def _submit(status: str, cands: list[dict], conf: float) -> SimpleNamespace:
    return _resp(_block("submit_answer", {
        "status": status, "candidates": [{"disease_id": c["disease_id"], "name": c["name"]} for c in cands[:5]],
        "confidence": conf, "candidate_genes": [], "unexplained_features": [], "evidence_summary": "offline ranker"}))


class OfflineClient:
    def __init__(self, abstain_below: float = 0.5):
        self.abstain_below = abstain_below
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        tools = {t["name"] for t in kw.get("tools", [])}
        msgs = kw["messages"]
        if "rank_diseases" not in tools:
            return _submit("possibly_unlisted", [], 0.0)
        last = msgs[-1]["content"]
        if isinstance(last, list) and last and isinstance(last[0], dict) and last[0].get("type") == "tool_result":
            ranked = json.loads(last[0]["content"]) if not last[0].get("is_error") else []
            conf = ranked[0]["score"] if ranked else 0.0
            status = "diagnosis" if conf >= self.abstain_below else "possibly_unlisted"
            return _submit(status, ranked, conf)
        terms = _HP.findall(msgs[0]["content"] if isinstance(msgs[0]["content"], str) else "")
        patient = list(dict.fromkeys(terms))
        return _resp(_block("rank_diseases", {"hpo_ids": patient, "top_k": 5}))
