from pathlib import Path
from types import SimpleNamespace

import pytest

from raregnosis_ai.kb import KnowledgeBase
from raregnosis_ai.ontology import Ontology

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def ont():
    return Ontology.load(FIX / "hp.obo")


@pytest.fixture(scope="session")
def kb(ont):
    return KnowledgeBase.load(FIX, ont)


@pytest.fixture(scope="session")
def kb_2025(ont):
    return KnowledgeBase.load(FIX, ont, as_of="2025-12-31")


def tool_use(name, inp, i="t1"):
    return SimpleNamespace(type="tool_use", id=i, name=name, input=inp)


def response(*blocks, stop="tool_use"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


class FakeClient:
    """Replays scripted responses and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.requests.append(kw)
        item = self.script.pop(0)
        return item(kw) if callable(item) else item


def answer(status="diagnosis", did="OMIM:100001", name="Alpha syndrome", conf=0.9, genes=("GENEA",)):
    return {"status": status, "candidates": [{"disease_id": did, "name": name}], "confidence": conf,
            "candidate_genes": list(genes), "unexplained_features": [], "evidence_summary": "test"}
