"""Runs the four configurations over a cohort and writes one JSONL record per (case, config, repeat).

A  Claude alone (only submit_answer)
B  Claude + knowledge tools on a snapshot frozen at the model's knowledge cutoff
   (for temporal cases this hides the disease: the find/characterize-without-it test)
C  Claude + knowledge tools on the current release + literature (BioLit MCP or built-in PubMed)
D  C followed by RaregnosisGuard and at most one targeted retry. D reuses C's first
   answer for the same case and repeat, so D - C measures verification, not retrieval.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import guard as G
from .agent import AgentResult, Answer, run_case
from .cohorts import Case
from .config import Settings, prices_for
from .kb import KnowledgeBase
from .tools import ToolBox

CONFIGS = ("A", "B", "C", "D")


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, cap_usd: float):
        self.cap, self.spent, self._lock = cap_usd, 0.0, threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.spent >= self.cap:
                raise BudgetExceeded(f"budget of ${self.cap:.2f} reached (spent ${self.spent:.2f})")

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent += usd


def cost_usd(model: str, usage: dict[str, int]) -> float:
    p = prices_for(model)
    return (usage.get("input_tokens", 0) * p["input"] + usage.get("output_tokens", 0) * p["output"]
            + usage.get("cache_read_input_tokens", 0) * p["cache_read"]
            + usage.get("cache_creation_input_tokens", 0) * p["cache_write"]) / 1e6


def resolve_id(kb: KnowledgeBase, ans: Answer | None) -> str | None:
    """Map Claude's first candidate to a disease ID in the knowledge base, if possible."""
    if not ans or not ans.candidates:
        return None
    c = ans.candidates[0]
    did = c.disease_id.strip().upper()
    if did in kb.diseases:
        return did
    hits = kb.search(c.name, limit=1)
    return hits[0]["disease_id"] if hits else (did or None)


@dataclass
class Experiment:
    client: Any
    settings: Settings
    kb_current: KnowledgeBase
    kb_snapshot: KnowledgeBase
    guard_cfg: G.GuardConfig
    out_path: Path
    use_literature: bool = True       # built-in NCBI search for C/D
    literature_source: Any = None     # external MCP source (BioLit); takes precedence
    run_id: str = "run"

    def __post_init__(self):
        self.budget = Budget(self.settings.budget_usd)
        self._lock = threading.Lock()
        self.out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- helpers ----------
    def _current_box(self) -> ToolBox:
        return ToolBox(self.kb_current, use_literature=self.use_literature, external=self.literature_source)

    def _labels(self, terms: list[str]) -> dict[str, str]:
        return {t: self.kb_current.ont.label(t) for t in terms}

    def _call(self, case: Case, toolbox: ToolBox, note: str = "") -> AgentResult:
        self.budget.check()
        s = self.settings
        res = run_case(self.client, s.model, case.hpo_terms, self._labels(case.hpo_terms), toolbox,
                       max_turns=s.max_tool_turns, max_tokens=s.max_tokens, effort=s.effort, note=note)
        self.budget.add(cost_usd(s.model, res.usage))
        return res

    def _record(self, case: Case, config: str, repeat: int, res: AgentResult, final_status: str,
                verified: bool | None, answer: Answer | None, extra: dict | None = None) -> dict:
        top_id = resolve_id(self.kb_current, answer)
        posthoc = G.check(self.kb_current, case.hpo_terms, top_id, self.guard_cfg) if answer else None
        return {
            "run_id": self.run_id, "case_id": case.case_id, "cohort": case.cohort, "split": case.split,
            "config": config, "repeat": repeat, "model": self.settings.model,
            "source": case.source, "patient_ref": case.patient_ref,
            "hpo_terms": case.hpo_terms, "labels": case.labels, "label_names": case.label_names, "label_genes": case.genes,
            "final_status": final_status, "verified": verified,
            "candidates": [c.model_dump() for c in answer.candidates] if answer else [],
            "top1_resolved": top_id, "confidence": answer.confidence if answer else None,
            "claude_status": answer.status if answer else None,
            "candidate_genes": answer.candidate_genes[:10] if answer else [],
            # Gene shortlist from knowledge frozen at the cutoff: the "characterize" test for temporal cases.
            "tool_genes": [g["gene"] for g in self.kb_snapshot.rank_genes(case.hpo_terms, 10)] if config == "B" else [],
            "evidence_summary": answer.evidence_summary if answer else "",
            "posthoc_guard": posthoc.to_dict() if posthoc else None,
            "tool_calls": res.tool_calls, "usage": res.usage, "cost_usd": round(cost_usd(self.settings.model, res.usage), 5),
            "latency_s": round(res.latency_s, 2), "turns": res.turns, "error": res.error, **(extra or {}),
        }

    # ---------- configurations ----------
    def _simple(self, case: Case, config: str, repeat: int) -> tuple[dict, AgentResult]:
        tb = {"A": ToolBox(None),
              "B": ToolBox(self.kb_snapshot, use_literature=False),
              "C": self._current_box()}[config]
        res = self._call(case, tb)
        a = res.answer
        status = "error" if a is None else ("abstained" if a.status == "possibly_unlisted" else "answered")
        return self._record(case, config, repeat, res, status, None, a), res

    def _guarded(self, case: Case, repeat: int, c_res: AgentResult) -> dict:
        a = c_res.answer
        if a is None:
            return self._record(case, "D", repeat, c_res, "error", None, None)
        if a.status == "possibly_unlisted":
            return self._record(case, "D", repeat, c_res, "abstained", None, a, {"guard": None, "retried": False})
        g1 = G.check(self.kb_current, case.hpo_terms, resolve_id(self.kb_current, a), self.guard_cfg)
        if g1.decision != "insufficient":
            return self._record(case, "D", repeat, c_res, "answered", g1.decision == "supported", a,
                                {"guard": g1.to_dict(), "retried": False})
        labels = self._labels(g1.unexplained)
        note = ("A verifier found that your previous top candidate "
                f"({a.candidates[0].name}) does not explain these distinctive features: "
                + ", ".join(f"{t} {labels[t]}" for t in g1.unexplained)
                + ". Reconsider once. If no documented disease explains them, use status 'possibly_unlisted'.")
        r2 = self._call(case, self._current_box(), note=note)
        usage = {k: c_res.usage.get(k, 0) + r2.usage.get(k, 0) for k in set(c_res.usage) | set(r2.usage)}
        merged = AgentResult(answer=r2.answer, tool_calls=c_res.tool_calls + r2.tool_calls, usage=usage,
                             latency_s=c_res.latency_s + r2.latency_s, turns=c_res.turns + r2.turns, error=r2.error)
        a2 = r2.answer
        if a2 is None or a2.status == "possibly_unlisted":
            return self._record(case, "D", repeat, merged, "abstained", None, a2 or a,
                                {"guard": g1.to_dict(), "guard_retry": None, "retried": True})
        g2 = G.check(self.kb_current, case.hpo_terms, resolve_id(self.kb_current, a2), self.guard_cfg)
        status = "abstained" if g2.decision == "insufficient" else "answered"
        return self._record(case, "D", repeat, merged, status, g2.decision == "supported" if status == "answered" else None,
                            a2, {"guard": g1.to_dict(), "guard_retry": g2.to_dict(), "retried": True,
                                 "retry_usage": r2.usage})

    def run_unit(self, case: Case, repeat: int, configs: tuple[str, ...], done: set) -> list[dict]:
        out, c_res = [], None
        for cfg in ("A", "B", "C"):
            need_c_for_d = cfg == "C" and "D" in configs and (case.case_id, "D", repeat) not in done
            if (cfg in configs and (case.case_id, cfg, repeat) not in done) or need_c_for_d:
                rec, res = self._simple(case, cfg, repeat)
                if cfg in configs and (case.case_id, cfg, repeat) not in done:
                    out.append(rec)
                if cfg == "C":
                    c_res = res
        if "D" in configs and (case.case_id, "D", repeat) not in done and c_res is not None:
            out.append(self._guarded(case, repeat, c_res))
        return out

    def write(self, records: list[dict]) -> None:
        with self._lock, self.out_path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def run(self, cases: list[Case], configs: tuple[str, ...] = CONFIGS, repeats: int = 1, workers: int = 4) -> dict:
        done = completed_keys(self.out_path)
        units = [(c, r) for r in range(repeats) for c in cases]
        stats = {"units": len(units), "records": 0, "errors": 0, "stopped": None}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.run_unit, c, r, configs, done): (c.case_id, r) for c, r in units}
            for fut in as_completed(futures):
                try:
                    recs = fut.result()
                except BudgetExceeded as e:
                    stats["stopped"] = str(e)
                    continue
                except Exception as e:  # keep going; record the failure
                    stats["errors"] += 1
                    cid, r = futures[fut]
                    recs = [{"run_id": self.run_id, "case_id": cid, "repeat": r, "config": "?", "final_status": "error",
                             "error": f"{type(e).__name__}: {e}"}]
                self.write(recs)
                stats["records"] += len(recs)
        stats["spent_usd"] = round(self.budget.spent, 4)
        return stats


def completed_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("final_status") != "error":
                keys.add((r["case_id"], r["config"], r["repeat"]))
    return keys
