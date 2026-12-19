import json

from conftest import FakeClient, answer, response, tool_use
from raregnosis_ai.agent import run_case
from raregnosis_ai.cohorts import Case
from raregnosis_ai.config import Settings
from raregnosis_ai.guard import GuardConfig
from raregnosis_ai.runner import Budget, BudgetExceeded, Experiment, cost_usd
from raregnosis_ai.tools import ToolBox

CASE = Case(case_id="known-x", cohort="known", split="eval", hpo_terms=["HP:0002069", "HP:0000252"],
            labels=["OMIM:100001"], label_names=["Alpha syndrome"], genes=["GENEA"])


def test_loop_executes_tools_then_submits(kb):
    client = FakeClient([response(tool_use("rank_diseases", {"hpo_ids": ["HP:0002069"], "top_k": 3})),
                         response(tool_use("submit_answer", answer(), "t2"))])
    res = run_case(client, "claude-sonnet-5-5", CASE.hpo_terms, {}, ToolBox(kb))
    assert res.answer.top1_id == "OMIM:100001"
    assert [c["name"] for c in res.tool_calls] == ["rank_diseases"]
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "Alpha syndrome" in tool_result["content"]
    assert client.requests[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t.get("strict") for t in client.requests[0]["tools"])


def test_tool_errors_are_returned_not_raised(kb):
    client = FakeClient([response(tool_use("nonexistent_tool", {})),
                         response(tool_use("submit_answer", answer(), "t2"))])
    res = run_case(client, "m", CASE.hpo_terms, {}, ToolBox(kb))
    assert res.tool_calls[0]["ok"] is False
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_turn_budget_forces_answer(kb):
    loop = [response(tool_use("lookup_hpo", {"query": "seizure"}, f"t{i}")) for i in range(3)]
    client = FakeClient(loop + [response(tool_use("submit_answer", answer(), "z"))])
    res = run_case(client, "m", CASE.hpo_terms, {}, ToolBox(kb), max_turns=3)
    assert res.answer is not None
    last_user = client.requests[-1]["messages"][-1]["content"]
    assert any(isinstance(b, dict) and "Tool budget exhausted" in b.get("text", "") for b in last_user)


def test_cost_and_budget():
    assert cost_usd("claude-sonnet-5-5", {"input_tokens": 1_000_000, "output_tokens": 100_000}) == 3.0
    b = Budget(1.0)
    b.add(1.2)
    try:
        b.check()
        assert False
    except BudgetExceeded:
        pass


def _experiment(kb, client, tmp_path, guard=GuardConfig(tau=0.6, distinctive_ic=0.5)):
    return Experiment(client=client, settings=Settings(budget_usd=5, effort=None), kb_current=kb, kb_snapshot=kb,
                      guard_cfg=guard, out_path=tmp_path / "runs.jsonl", use_literature=False)


def test_config_d_reuses_c_and_supports_correct_answer(kb, tmp_path):
    client = FakeClient([response(tool_use("submit_answer", answer(), "a"))])
    exp = _experiment(kb, client, tmp_path)
    stats = exp.run([CASE], configs=("C", "D"), workers=1)
    recs = [json.loads(l) for l in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert stats["records"] == 2 and len(client.requests) == 1   # D did not call Claude again
    d = next(r for r in recs if r["config"] == "D")
    assert d["final_status"] == "answered" and d["verified"] is True and d["retried"] is False


def test_config_d_retries_then_abstains_on_misfit(kb, tmp_path):
    case = CASE.model_copy(update={"case_id": "chimera-x", "cohort": "chimera", "hpo_terms": ["HP:0002069", "HP:0000501"]})
    guard = GuardConfig(tau=0.95, distinctive_ic=0.5, max_unexplained=0)
    client = FakeClient([response(tool_use("submit_answer", answer(), "a")),
                         response(tool_use("submit_answer", answer(status="possibly_unlisted"), "b"))])
    exp = _experiment(kb, client, tmp_path, guard)
    exp.run([case], configs=("D",), workers=1)
    d = json.loads((tmp_path / "runs.jsonl").read_text().splitlines()[-1])
    assert d["config"] == "D" and d["retried"] is True and d["final_status"] == "abstained"
    assert "HP:0000501" in client.requests[1]["messages"][0]["content"]  # unexplained term sent back


def test_resume_skips_completed(kb, tmp_path):
    client = FakeClient([response(tool_use("submit_answer", answer(), "a"))])
    exp = _experiment(kb, client, tmp_path)
    exp.run([CASE], configs=("A",), workers=1)
    exp.run([CASE], configs=("A",), workers=1)
    assert len(client.requests) == 1


def test_offline_ranker_end_to_end(kb, tmp_path):
    from raregnosis_ai.offline import OfflineClient
    exp = _experiment(kb, OfflineClient(), tmp_path)
    exp.run([CASE], configs=("A", "B", "C", "D"), workers=1)
    recs = {json.loads(l)["config"]: json.loads(l) for l in (tmp_path / "runs.jsonl").read_text().splitlines()}
    assert recs["A"]["final_status"] == "abstained"
    assert recs["C"]["candidates"][0]["disease_id"] == "OMIM:100001"
    assert recs["B"]["tool_genes"][0] == "GENEA"
