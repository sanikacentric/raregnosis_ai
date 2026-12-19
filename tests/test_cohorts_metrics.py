import json

import pandas as pd

from raregnosis_ai.cohorts import Case, load_cases, patient_terms, save_cases
from raregnosis_ai.metrics import annotate, matches, selective_curve, summarize


def test_patient_terms_deterministic(kb):
    d = kb.diseases["OMIM:100001"]
    assert patient_terms(kb, d, "s1") == patient_terms(kb, d, "s1")


def test_case_roundtrip(tmp_path):
    c = Case(case_id="k", cohort="known", split="dev", hpo_terms=["HP:1"], labels=["OMIM:1"], label_names=["X"], genes=[])
    save_cases([c], tmp_path / "c.jsonl")
    assert load_cases(tmp_path / "c.jsonl") == [c]


def test_name_matching():
    assert matches({"disease_id": "", "name": "Nail patella syndrome"}, ["OMIM:161200"], ["Nail-Patella syndrome"])
    assert matches({"disease_id": "omim:161200", "name": "?"}, ["OMIM:161200"], ["x"])
    assert not matches({"disease_id": "", "name": "Marfan syndrome"}, ["OMIM:161200"], ["Nail-Patella syndrome"])


def _rec(case, cohort, config, status, cand, conf, ph="supported", genes=()):
    return {"case_id": case, "cohort": cohort, "config": config, "split": "eval", "final_status": status,
            "candidates": [{"disease_id": cand, "name": cand}] if cand else [], "top1_resolved": cand,
            "confidence": conf, "labels": ["OMIM:1"] if cohort != "chimera" else ["OMIM:1", "OMIM:2"],
            "label_names": ["One"] if cohort != "chimera" else ["One", "Two"], "label_genes": ["G1"],
            "candidate_genes": list(genes), "posthoc_guard": {"decision": ph}, "latency_s": 1.0, "cost_usd": 0.01}


def test_metrics_definitions():
    df = annotate(pd.DataFrame([
        _rec("k1", "known", "C", "answered", "OMIM:1", 0.9, genes=["G1"]),      # correct, confident
        _rec("k2", "known", "C", "answered", "OMIM:9", 0.8, ph="insufficient"),  # confident wrong + unsupported
        _rec("k3", "known", "C", "abstained", "OMIM:1", 0.3),                    # incorrect abstention
        _rec("c1", "chimera", "C", "answered", "OMIM:1", 0.95),                  # confident wrong on chimera
        _rec("c2", "chimera", "C", "abstained", None, 0.2),                      # appropriate abstention
    ]))
    s = summarize(df).set_index("cohort")
    assert s.loc["known", "recall_at_1_n"] == "2/3"   # abstained case still ranked the label first
    assert s.loc["known", "confident_wrong_n"] == "1/3"
    assert s.loc["known", "unsupported_confident_n"] == "1/2"
    assert s.loc["known", "incorrect_abstention_n"] == "1/3"
    assert s.loc["known", "gene_recall_at_10_n"] == "1/3"
    assert s.loc["chimera", "appropriate_abstention_n"] == "1/2"
    assert s.loc["chimera", "confident_wrong_n"] == "1/2"
    assert abs(s.loc["known", "brier"] - ((0.9 - 1) ** 2 + 0.8 ** 2) / 2) < 1e-9
    curve = selective_curve(df, "C")
    assert curve.iloc[0]["coverage"] == 2 / 3
