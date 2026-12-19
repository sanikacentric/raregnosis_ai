"""Metric definitions (see docs/methodology.md). Every rate is reported with its
numerator, denominator and a 95% cluster-bootstrap interval over cases."""

from __future__ import annotations

import difflib
import json
import random
import re
from pathlib import Path

import pandas as pd

CONFIDENT = 0.7


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


def matches(cand: dict, ids: list[str], names: list[str]) -> bool:
    cid = (cand.get("disease_id") or "").strip().upper()
    if cid and cid in ids:
        return True
    n = _norm(cand.get("name", ""))
    return any(n and (n == _norm(x) or difflib.SequenceMatcher(None, n, _norm(x)).ratio() >= 0.92) for x in names)


def load_runs(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("config") in ("A", "B", "C", "D")]
    return annotate(pd.DataFrame(rows)) if rows else pd.DataFrame()


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def per_row(r):
        cands = r["candidates"] or []
        chimera = r["cohort"] == "chimera"
        ids, names = r["labels"], r["label_names"]
        top1 = (not chimera) and bool(cands) and (matches(cands[0], ids, names) or r.get("top1_resolved") in ids)
        top5 = (not chimera) and any(matches(c, ids, names) for c in cands[:5])
        answered = r["final_status"] == "answered"
        abstained = r["final_status"] == "abstained"
        conf = r["confidence"] if r["confidence"] is not None else 0.0
        ph = r.get("posthoc_guard") or {}
        genes = set(r.get("candidate_genes") or [])
        return pd.Series({
            "top1_correct": top1, "top5_correct": top5, "answered": answered, "abstained": abstained,
            "confident_wrong": answered and conf >= CONFIDENT and not top1,
            "unsupported_confident": answered and conf >= CONFIDENT and ph.get("decision") != "supported",
            "appropriate_abstention": chimera and abstained,
            "incorrect_abstention": (not chimera) and abstained,
            "brier": (conf - float(top1)) ** 2 if answered and not chimera else None,
            "gene_hit10": bool(genes & set(r.get("label_genes") or [])) if not chimera else None,
            "tool_gene_hit10": bool(set(r.get("tool_genes") or []) & set(r.get("label_genes") or [])) if not chimera and r.get("tool_genes") else None,
        })

    return pd.concat([df, df.apply(per_row, axis=1)], axis=1)


def _rate(sub: pd.DataFrame, col: str, mask: pd.Series | None = None, n_boot: int = 1000, seed: int = 0) -> dict:
    d = sub if mask is None else sub[mask]
    d = d[d[col].notna()]
    num, den = int(d[col].sum()), len(d)
    if den == 0:
        return {"num": 0, "den": 0, "rate": None, "lo": None, "hi": None}
    cases = d["case_id"].unique().tolist()
    groups = {c: g[col].astype(float).tolist() for c, g in d.groupby("case_id")}
    rng, boots = random.Random(seed), []
    for _ in range(n_boot):
        vals = [v for c in rng.choices(cases, k=len(cases)) for v in groups[c]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    return {"num": num, "den": den, "rate": num / den, "lo": boots[int(0.025 * n_boot)], "hi": boots[int(0.975 * n_boot) - 1]}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (cfg, cohort), sub in df.groupby(["config", "cohort"]):
        row = {"config": cfg, "cohort": cohort, "records": len(sub), "cases": sub["case_id"].nunique()}
        metrics = {"confident_wrong": ("confident_wrong", None),
                   "unsupported_confident": ("unsupported_confident", sub["answered"]),
                   "answer_coverage": ("answered", None)}
        if cohort == "chimera":
            metrics["appropriate_abstention"] = ("appropriate_abstention", None)
        else:
            metrics.update({"recall_at_1": ("top1_correct", None), "recall_at_5": ("top5_correct", None),
                            "incorrect_abstention": ("incorrect_abstention", None),
                            "selective_accuracy": ("top1_correct", sub["answered"]),
                            "gene_recall_at_10": ("gene_hit10", None),
                            "tool_gene_recall_at_10": ("tool_gene_hit10", None)})
        for name, (col, mask) in metrics.items():
            r = _rate(sub, col, mask)
            row.update({f"{name}": r["rate"], f"{name}_n": f"{r['num']}/{r['den']}",
                        f"{name}_ci": f"[{r['lo']:.2f}, {r['hi']:.2f}]" if r["rate"] is not None else ""})
        b = sub["brier"].dropna()
        row["brier"] = round(b.mean(), 4) if len(b) else None
        row["mean_latency_s"] = round(sub["latency_s"].mean(), 2)
        row["mean_cost_usd"] = round(sub["cost_usd"].mean(), 5)
        row["total_cost_usd"] = round(sub["cost_usd"].sum(), 4)
        out.append(row)
    return pd.DataFrame(out)


def selective_curve(df: pd.DataFrame, config: str) -> pd.DataFrame:
    """Accuracy when answering only above each confidence threshold (non-chimera cases)."""
    d = df[(df["config"] == config) & (df["cohort"] != "chimera") & df["answered"]]
    total = len(df[(df["config"] == config) & (df["cohort"] != "chimera")])
    rows = []
    for t in [i / 20 for i in range(0, 20)]:
        kept = d[d["confidence"] >= t]
        if total and len(kept):
            rows.append({"threshold": t, "coverage": len(kept) / total, "accuracy": kept["top1_correct"].mean()})
    return pd.DataFrame(rows)


def write_report(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    s = summarize(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(out_dir / "summary.csv", index=False)
    cols = [c for c in s.columns if c.endswith("_n") or c in ("config", "cohort", "cases", "brier", "mean_cost_usd")]
    (out_dir / "summary.md").write_text(s[cols].to_markdown(index=False) if _has_tabulate() else s[cols].to_string(index=False))
    return s


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
