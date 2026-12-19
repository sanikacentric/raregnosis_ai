"""Command line: raregnosis <command>. Run `raregnosis -h` for the full list."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import RELIABLE_CUTOFF, TRAINING_CUTOFF, Settings


def _kb(settings: Settings, as_of: str | None = None):
    from .kb import KnowledgeBase
    from .ontology import Ontology
    ont = Ontology.load(settings.data_dir / "hp.obo")
    return KnowledgeBase.load(settings.data_dir, ont, as_of=as_of)


def cmd_fetch(a, s: Settings):
    from .data import fetch
    print(json.dumps(fetch(s.data_dir, a.release, None if a.no_phenopackets else "latest"), indent=2))


def _patients(s: Settings):
    from . import phenopackets
    path = s.data_dir / "all_phenopackets.zip"
    return phenopackets.load(path) if path.exists() else None


def cmd_build(a, s: Settings):
    from . import phenopackets
    from .cohorts import build_chimera, build_known, build_temporal, save_cases, verified_temporal
    kb = _kb(s)
    patients = _patients(s) if a.source == "real" else None
    if a.source == "real" and patients is None:
        sys.exit("Real patients need data/raw/all_phenopackets.zip: run `raregnosis fetch-data` (or use --source synthetic).")
    if patients:
        known = phenopackets.build_known(kb, patients, a.known, a.seed)
        temporal = phenopackets.build_temporal(kb, patients, verified_temporal(Path(a.temporal_csv)), a.seed)
    else:
        known = build_known(kb, a.known, a.seed)
        temporal = build_temporal(kb, Path(a.temporal_csv), a.seed)
    cases = known + build_chimera(kb, a.chimera, a.seed) + temporal
    out = Path(a.out)
    save_cases(cases, out)
    by = {}
    for c in cases:
        by[(c.cohort, c.split)] = by.get((c.cohort, c.split), 0) + 1
    print(f"wrote {len(cases)} cases to {out}: " + ", ".join(f"{k[0]}/{k[1]}={v}" for k, v in sorted(by.items())))
    if not temporal:
        print("temporal cohort is empty: run `raregnosis temporal-candidates` then `raregnosis verify-dates` first.")


def cmd_candidates(a, s: Settings):
    from .cohorts import temporal_candidates, write_csv
    model = a.model or s.model
    patients = _patients(s)
    counts: dict[str, int] = {}
    for p in patients or []:
        counts[p.disease_id] = counts.get(p.disease_id, 0) + 1
    rows = temporal_candidates(_kb(s), a.curated_after or TRAINING_CUTOFF.get(model, "2025-07-31"), real_counts=counts)
    write_csv(rows, Path(a.out))
    real = sum(1 for r in rows if r["real_patients"])
    print(f"wrote {len(rows)} candidates ({real} with real published patients) to {a.out}. "
          f"Next: raregnosis verify-dates --csv {a.out} --model {model}")


def cmd_verify(a, s: Settings):
    from .literature import publication_dates
    model = a.model or s.model
    cutoff = TRAINING_CUTOFF.get(model)
    if not cutoff:
        sys.exit(f"no training cutoff configured for {model}")
    path = Path(a.csv)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    fields = list(rows[0].keys()) if rows else []
    for i, r in enumerate(rows):
        pmids = [p.replace("PMID:", "") for p in r["pmids"].split(";") if p]
        dates = publication_dates(pmids)
        # The disease's first description is its earliest cited paper.
        r["pub_date"] = min(dates.values()) if dates else ""
        r["eligible"] = "yes" if r["pub_date"] and r["pub_date"] > cutoff else "no"
        print(f"[{i + 1}/{len(rows)}] {r['disease_id']} {r['pub_date'] or '?'} -> {r['eligible']}", flush=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    n = sum(r["eligible"] == "yes" for r in rows)
    print(f"{n} eligible (first publication after {cutoff}). Review names/aliases by hand before building.")


def cmd_run(a, s: Settings):
    import anthropic
    from .cohorts import load_cases
    from .guard import GuardConfig
    from .runner import Experiment
    settings = Settings(data_dir=s.data_dir, results_dir=s.results_dir, model=a.model or s.model,
                        budget_usd=a.budget or s.budget_usd, max_tool_turns=s.max_tool_turns,
                        max_tokens=s.max_tokens, effort=None if a.effort == "none" else (a.effort or s.effort))
    if settings.model.startswith("claude-haiku-4-5") and not a.effort:
        # Older models may not accept the effort parameter; omit it unless asked for explicitly.
        settings = Settings(**{**settings.__dict__, "effort": None})
    cases = [c for c in load_cases(Path(a.cases)) if c.split == a.split and (not a.cohort or c.cohort in a.cohort)]
    if a.limit:
        cases = cases[: a.limit]
    snap = a.snapshot_date or RELIABLE_CUTOFF.get(settings.model, "2025-02-28")
    guard_path = settings.results_dir / "guard.json"
    if "D" in a.configs and a.split == "eval" and not guard_path.exists() and settings.model != "offline-ranker":
        sys.exit("No calibrated guard found. Run dev first: `raregnosis run --split dev --configs C` then `raregnosis calibrate`.")
    run_id = a.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = settings.results_dir / run_id / "runs.jsonl"
    if settings.model == "offline-ranker":
        from .offline import OfflineClient
        client = OfflineClient()
    else:
        client = anthropic.Anthropic(max_retries=4)
    source = None
    if a.literature == "biolit" and any(c in a.configs for c in ("C", "D")):
        from .mcp_client import MCPToolSource
        source = MCPToolSource.from_env().start()
        print(f"BioLit MCP connected: {[t['name'] for t in source.tools]}")
    exp = Experiment(client=client, settings=settings, kb_current=_kb(settings),
                     kb_snapshot=_kb(settings, as_of=snap), guard_cfg=GuardConfig.load(guard_path),
                     out_path=out, use_literature=a.literature == "ncbi", literature_source=source, run_id=run_id)
    (out.parent / "run_config.json").write_text(json.dumps({
        "model": settings.model, "snapshot_as_of": snap, "split": a.split, "configs": a.configs, "repeats": a.repeats,
        "literature": a.literature, "guard": json.loads(guard_path.read_text()) if guard_path.exists() else "default",
        "effort": settings.effort, "budget_usd": settings.budget_usd, "n_cases": len(cases)}, indent=2))
    print(f"running {len(cases)} cases x {a.configs} x {a.repeats} on {settings.model} -> {out}")
    try:
        print(json.dumps(exp.run(cases, tuple(a.configs), a.repeats, a.workers), indent=2))
    finally:
        if source:
            source.close()


def cmd_calibrate(a, s: Settings):
    from .guard import GuardConfig, calibrate
    from .metrics import load_runs
    df = load_runs(Path(a.runs))
    d = df[(df["config"] == "C") & (df["split"] == "dev") & df["answered"]]
    pts = [(g["coverage"], g["unexplained"], bool(y)) for g, y in zip(d["posthoc_guard"], d["top1_correct"])
           if g and g.get("coverage") is not None]
    if len(pts) < 5:
        sys.exit(f"only {len(pts)} usable dev points; run more dev cases first")
    cfg = calibrate(pts)
    cfg.save(s.results_dir / "guard.json")
    print(f"calibrated on {len(pts)} dev answers -> tau={cfg.tau} (saved {s.results_dir / 'guard.json'})")


def cmd_report(a, s: Settings):
    from .metrics import load_runs, write_report
    path = Path(a.runs)
    df = load_runs(path)
    if df.empty:
        sys.exit("no records")
    summary = write_report(df, path.parent)
    cols = [c for c in summary.columns if c.endswith("_n") or c in ("config", "cohort")]
    print(summary[cols].to_string(index=False))
    print(f"\nfull table: {path.parent / 'summary.csv'}")


def cmd_mcp(a, s: Settings):
    from .mcp_server import main as serve
    serve()


def main(argv: list[str] | None = None) -> None:
    s = Settings()
    p = argparse.ArgumentParser(prog="raregnosis", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch-data", help="download HPO files and write MANIFEST.json")
    f.add_argument("--release", default="latest", help="HPO release tag, e.g. v2026-12-09")
    f.add_argument("--no-phenopackets", action="store_true", help="skip the phenopacket-store download")
    f.set_defaults(fn=cmd_fetch)

    b = sub.add_parser("build-cohorts", help="build known, chimera and temporal cases")
    b.add_argument("--source", choices=["real", "synthetic"], default="real",
                   help="known/temporal patients: real published cases (phenopacket-store) or synthetic")
    b.add_argument("--known", type=int, default=24)
    b.add_argument("--chimera", type=int, default=20)
    b.add_argument("--temporal-csv", default="data/temporal_candidates.csv")
    b.add_argument("--seed", default="unlisted-v1")  # original seed: changing it changes the cases
    b.add_argument("--out", default="data/cases.jsonl")
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("temporal-candidates", help="list diseases curated after the model's training cutoff")
    c.add_argument("--model")
    c.add_argument("--curated-after")
    c.add_argument("--out", default="data/temporal_candidates.csv")
    c.set_defaults(fn=cmd_candidates)

    v = sub.add_parser("verify-dates", help="fill publication dates from PubMed and mark eligible rows")
    v.add_argument("--csv", default="data/temporal_candidates.csv")
    v.add_argument("--model")
    v.set_defaults(fn=cmd_verify)

    r = sub.add_parser("run", help="run configurations A-D")
    r.add_argument("--cases", default="data/cases.jsonl")
    r.add_argument("--split", choices=["dev", "eval"], default="dev")
    r.add_argument("--cohort", nargs="*", choices=["known", "chimera", "temporal"])
    r.add_argument("--configs", nargs="+", default=["A", "B", "C", "D"], choices=["A", "B", "C", "D"])
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int)
    r.add_argument("--model")
    r.add_argument("--budget", type=float)
    r.add_argument("--effort", choices=["low", "medium", "high", "none"])
    r.add_argument("--snapshot-date", help="as-of date for config B (default: model's reliable cutoff)")
    r.add_argument("--literature", choices=["biolit", "ncbi", "none"], default="biolit",
                   help="literature tools for C/D: BioLit MCP (BIOLIT_MCP_COMMAND), built-in NCBI, or none")
    r.add_argument("--run-id")
    r.set_defaults(fn=cmd_run)

    k = sub.add_parser("calibrate", help="set the guard threshold from dev runs only")
    k.add_argument("--runs", required=True)
    k.set_defaults(fn=cmd_calibrate)

    rep = sub.add_parser("report", help="compute metrics for a run")
    rep.add_argument("--runs", required=True)
    rep.set_defaults(fn=cmd_report)

    m = sub.add_parser("mcp", help="serve the knowledge tools over MCP (stdio)")
    m.set_defaults(fn=cmd_mcp)

    a = p.parse_args(argv)
    a.fn(a, s)


if __name__ == "__main__":
    main()
