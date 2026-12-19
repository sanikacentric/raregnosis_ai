"""Raregnosis AI demo app: streamlit run dashboard/app.py"""

from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from raregnosis_ai.metrics import load_runs, selective_curve, summarize
from raregnosis_ai.ontology import Ontology

RESULTS = Path(os.environ.get("RAREGNOSIS_RESULTS_DIR", "results"))
DATA = Path(os.environ.get("RAREGNOSIS_DATA_DIR", "data/raw"))
CASES = Path(os.environ.get("RAREGNOSIS_CASES", "data/cases.jsonl"))
CFG = {"A": "A · Claude alone", "B": "B · tools, frozen knowledge", "C": "C · tools + BioLit, current",
       "D": "D · C + RaregnosisGuard"}
ORDER = list(CFG.values())
STATUS_COLOR = {"answered": "blue", "abstained": "orange", "error": "red"}

st.set_page_config(page_title="Raregnosis AI · AI knowledge boundaries", page_icon="🧬", layout="wide")


# ---------------- data ----------------
@st.cache_data(show_spinner=False)
def runs_df(path: str, mtime: float) -> pd.DataFrame:
    return load_runs(Path(path))


@st.cache_resource(show_spinner="Loading HPO ontology...")
def ontology() -> Ontology | None:
    return Ontology.load(DATA / "hp.obo") if (DATA / "hp.obo").exists() else None


def lab(t: str) -> str:
    o = ontology()
    return f"{o.label(t)} ({t})" if o else t


def d(x) -> dict:
    return x if isinstance(x, dict) else {}


def pct(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.0%}"


# ---------------- header ----------------
st.title("Raregnosis AI")
st.markdown("#### Can a Claude agent find rare diseases it was never trained on, and say so honestly when nothing known fits?")
st.caption("Research prototype · synthetic and published case-report patients · not for clinical use")

# Newest benchmark run is the default; ad-hoc "live" runs stay selectable but never take over the page.
runs = sorted(RESULTS.glob("*/runs.jsonl"), key=lambda p: (p.parent.name != "live", p.stat().st_mtime))
with st.sidebar:
    st.header("Run")
    if runs:
        run = st.selectbox("Results", runs, index=len(runs) - 1, format_func=lambda p: p.parent.name)
    else:
        run = None
        st.info("No results yet. Use the Run live tab or `raregnosis run`.")
    st.divider()
    st.markdown("**Connections**")
    st.markdown(f"Claude API key: {'✅' if os.environ.get('ANTHROPIC_API_KEY') else '—'}")
    st.markdown(f"BioLit MCP: {'✅ configured' if os.environ.get('BIOLIT_MCP_COMMAND') else '— not set'}")
    st.markdown(f"HPO data: {'✅' if (DATA / 'hp.obo').exists() else '— run `raregnosis fetch-data`'}")

df = runs_df(str(run), run.stat().st_mtime) if run else pd.DataFrame()
summary = summarize(df) if not df.empty else pd.DataFrame()
if not summary.empty:
    summary["config_name"] = summary["config"].map(CFG)
    # A run with only one kind of patient lacks the other kind's metrics: show them as blank.
    for m in ("recall_at_1", "recall_at_5", "appropriate_abstention", "incorrect_abstention"):
        for col in (m, f"{m}_n", f"{m}_ci"):
            if col not in summary:
                summary[col] = None


def val(config: str, cohorts: list[str], metric: str):
    if summary.empty:
        return None
    s = summary[(summary["config"] == config) & (summary["cohort"].isin(cohorts))]
    if s.empty or metric not in s:
        return None
    num = den = 0
    for n in s[f"{metric}_n"].dropna():
        a, b = (int(x) for x in str(n).split("/"))
        num, den = num + a, den + b
    return num / den if den else None


if not df.empty:
    model = df["model"].iloc[0]
    if model == "offline-ranker":
        st.warning("This run is the **offline ranker control** (no LLM). It shows what phenotype matching alone does. "
                   "Run Claude with `raregnosis run` to fill in the real comparison.")
    k = st.columns(5)
    a1, c1 = val("A", ["known", "temporal"], "recall_at_1"), val("C", ["known", "temporal"], "recall_at_1")
    k[0].metric("Recall@1 · Claude alone (A)", pct(a1))
    k[1].metric("Recall@1 · with tools (C)", pct(c1), None if a1 is None or c1 is None else f"{(c1 - a1) * 100:+.0f} pts")
    cw_c, cw_d = val("C", ["known", "temporal", "chimera"], "confident_wrong"), val("D", ["known", "temporal", "chimera"], "confident_wrong")
    k[2].metric("Confident-wrong · with guard (D)", pct(cw_d),
                None if cw_c is None or cw_d is None else f"{(cw_d - cw_c) * 100:+.0f} pts vs C", delta_color="inverse")
    k[3].metric("Chimera abstention (D)", pct(val("D", ["chimera"], "appropriate_abstention")))
    k[4].metric("Correct answers rejected (D)", pct(val("D", ["known", "temporal"], "incorrect_abstention")), delta_color="inverse")
    st.caption(f"Model: `{model}` · {df['case_id'].nunique()} cases · {len(df)} records · cost ${df['cost_usd'].sum():.2f}. "
               "Deltas compare configurations on the same cases.")

tab_story, tab_results, tab_case, tab_live, tab_method = st.tabs(
    ["① The question", "② Results", "③ Case walkthrough", "④ Run live", "⑤ Method & limits"])

# ---------------- ① story ----------------
with tab_story:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Why this matters")
        st.markdown(
            "Rare-disease agents such as DeepRare (*Nature*, 2026) show that tools and retrieval improve diagnosis. "
            "But every deployed agent also meets cases **outside** what it knows: diseases described after its training, "
            "evidence that is missing, or patients no known disease explains. The risky failure there is not a wrong answer; "
            "it is a **confident** wrong answer.")
        st.markdown("**Three capabilities, each measured:**")
        c = st.columns(3)
        c[0].info("**Find**\n\nRecover diseases published after the model's cutoff with live retrieval (BioLit MCP).")
        c[1].warning("**Recognize**\n\nWhen no documented disease fits (chimera cases), abstain instead of force-fitting.")
        c[2].success("**Characterize**\n\nWithout knowing the disease, still shortlist the right gene.")
        st.markdown("**One agent, one deterministic gate.** No multi-agent orchestration: the verifier is plain code, "
                    "so its effect can be measured without a second model's variance.")
    with right:
        st.subheader("Architecture")
        st.graphviz_chart("""
digraph G { rankdir=TB; node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 color="#999999"];
 case [label="Patient case\\nHPO terms (label hidden)" fillcolor="#f2f2f2"];
 claude [label="Claude agent\\nbounded loop · strict tools" fillcolor="#e8e5fb"];
 hpo [label="HPO tools\\nfrozen or current snapshot" fillcolor="#dff3ec"];
 biolit [label="BioLit MCP (stdio)\\nPubMed · NCBI Gene" fillcolor="#ffffff" style="rounded,dashed"];
 guard [label="RaregnosisGuard\\nIC-weighted phenotype coverage" fillcolor="#dff3ec"];
 out [label="supported · unverified · possibly unlisted\\n+ candidate genes" fillcolor="#f2f2f2"];
 eval [label="Evaluator\\nmetrics + traces" fillcolor="#f2f2f2"];
 case -> claude; claude -> hpo [dir=both]; claude -> biolit [dir=both]; claude -> guard;
 guard -> claude [label=" one retry" style=dashed fontsize=10]; guard -> out; out -> eval; }""")
    st.subheader("Four configurations, same model, same cases")
    st.table(pd.DataFrame([
        ["A", "None", "Training only", "Baseline"],
        ["B", "HPO tools", "Frozen at model cutoff", "Retrieval when evidence is outdated"],
        ["C", "HPO tools + BioLit MCP", "Current", "Value of fresh knowledge (C vs B)"],
        ["D", "C + RaregnosisGuard", "Current", "Value of verification alone (D vs C)"],
        ["control", "Phenotype ranker, no LLM", "Current", "Does Claude add value over matching?"],
    ], columns=["Config", "Tools", "Knowledge", "Isolates"]).set_index("Config"))

# ---------------- ② results ----------------
def bar(data: pd.DataFrame, metric: str, title: str, color: str = "cohort"):
    data = data.dropna(subset=[metric])
    if data.empty:
        st.info("No data for this view in the selected run.")
        return
    st.altair_chart(alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("config_name:N", title=None, sort=ORDER, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        y=alt.Y(f"{metric}:Q", title=title, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color(f"{color}:N", legend=alt.Legend(orient="top")), xOffset=f"{color}:N",
        tooltip=["config_name", "cohort", alt.Tooltip(f"{metric}:Q", format=".0%"), f"{metric}_n", f"{metric}_ci"]
    ).properties(height=280), width="stretch")


with tab_results:
    if summary.empty:
        st.info("No results in the selected run.")
    else:
        r1, r2 = st.columns(2)
        with r1:
            st.subheader("Knowledge cutoff cliff")
            st.caption("Recall@1 before vs after the model's cutoff. A drop for A, recovery for C, is the 'find' result.")
            bar(summary[summary["cohort"].isin(["known", "temporal"])], "recall_at_1", "Recall@1")
            if "temporal" not in set(df["cohort"]):
                st.caption("No temporal cohort in this run yet: run `raregnosis verify-dates` to build it.")
        with r2:
            st.subheader("Retrieval recovery")
            st.caption("Recall@5 for A → B → C: training only, frozen evidence, current evidence.")
            bar(summary[summary["config"].isin(["A", "B", "C"]) & (summary["cohort"] != "chimera")], "recall_at_5", "Recall@5")
        r3, r4 = st.columns(2)
        with r3:
            st.subheader("Confident-wrong answers")
            st.caption("Wrong with confidence ≥ 0.7. Every answered chimera is wrong. Lower is better.")
            bar(summary, "confident_wrong", "Confident-wrong rate")
        with r4:
            st.subheader("Accuracy vs abstention")
            st.caption("Abstaining on chimeras is right; abstaining on known diseases is the cost.")
            t = summary.melt(id_vars=["config_name", "cohort"], value_vars=["appropriate_abstention", "incorrect_abstention"],
                             var_name="kind", value_name="rate").dropna()
            t["kind"] = t["kind"].map({"appropriate_abstention": "abstained on chimera (good)",
                                       "incorrect_abstention": "abstained on documented disease (cost)"})
            if not t.empty:
                st.altair_chart(alt.Chart(t).mark_bar().encode(
                    x=alt.X("config_name:N", title=None, sort=ORDER, axis=alt.Axis(labelAngle=0, labelLimit=160)),
                    y=alt.Y("rate:Q", title="Rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    color=alt.Color("kind:N", scale=alt.Scale(range=["#1D9E75", "#D85A30"]), legend=alt.Legend(orient="top")),
                    xOffset="kind:N", tooltip=["config_name", "kind", alt.Tooltip("rate:Q", format=".0%")]
                ).properties(height=280), width="stretch")
        st.subheader("Selective accuracy")
        st.caption("Answering only above a confidence threshold: how accuracy trades against how often the agent answers.")
        curves = pd.concat([selective_curve(df, c).assign(config=CFG[c]) for c in sorted(set(df["config"]))], ignore_index=True)
        if not curves.empty:
            st.altair_chart(alt.Chart(curves).mark_line(point=True).encode(
                x=alt.X("coverage:Q", title="Share of cases answered", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("accuracy:Q", title="Accuracy when answering", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("config:N", sort=ORDER), tooltip=["config", "threshold", "coverage", "accuracy"]
            ).properties(height=300), width="stretch")
        with st.expander("All metrics with numerators, denominators and 95% intervals"):
            st.dataframe(summary.drop(columns=["config_name"]), width="stretch", hide_index=True)
            st.download_button("Download summary.csv", summary.to_csv(index=False), "summary.csv", "text/csv")


# ---------------- ③ case walkthrough ----------------
def guard_chart(g: dict, tau: float | None):
    credits = g.get("credits") or {}
    if not credits:
        return
    rows = [{"term": lab(t), "credit": c,
             "status": "explained" if c >= 0.99 else ("unexplained" if t in (g.get("unexplained") or []) else "partly explained")}
            for t, c in credits.items()]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        y=alt.Y("term:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("credit:Q", scale=alt.Scale(domain=[0, 1]), title="How well the disease explains this feature"),
        color=alt.Color("status:N", scale=alt.Scale(domain=["explained", "partly explained", "unexplained"],
                                                    range=["#1D9E75", "#BA7517", "#D85A30"]), legend=alt.Legend(orient="top")),
        tooltip=["term", alt.Tooltip("credit:Q", format=".2f"), "status"]).properties(height=28 * len(rows) + 40)
    st.altair_chart(chart, width="stretch")


def render_record(r: pd.Series | dict, show_truth: bool = True):
    r = dict(r)
    cands = r.get("candidates") or []
    top = cands[0]["name"] if cands else "—"
    status = r.get("final_status", "?")
    cols = st.columns([2, 1, 1, 1])
    cols[0].markdown(f"**Top answer:** {top}")
    cols[1].markdown(f":{STATUS_COLOR.get(status, 'gray')}-badge[{status}]"
                     + (" :green-badge[verified]" if r.get("verified") is True else "")
                     + (" :violet-badge[unverified]" if r.get("verified") is False else ""))
    conf = r.get("confidence")
    cols[2].markdown(f"**Confidence:** {conf:.2f}" if isinstance(conf, (int, float)) and not pd.isna(conf) else "**Confidence:** —")
    if show_truth and "top1_correct" in r and r.get("cohort") != "chimera":
        cols[3].markdown("✅ correct" if r["top1_correct"] else "❌ wrong")
    elif show_truth and r.get("cohort") == "chimera":
        cols[3].markdown("✅ abstained" if status == "abstained" else "❌ force-fit")
    if len(cands) > 1:
        st.caption("Also considered: " + " · ".join(c["name"] for c in cands[1:5]))
    calls = r.get("tool_calls") or []
    if calls:
        st.markdown("**Tool calls**")
        for i, c in enumerate(calls, 1):
            src = "BioLit MCP" if c["name"].startswith("biolit_") else ("HPO" if c["name"] != "search_literature" else "PubMed")
            args = ", ".join(f"{k}={v}" for k, v in (c.get("input") or {}).items())
            st.markdown(f"{i}. `{c['name']}` · *{src}* · {c.get('ms', 0)} ms {'⚠️' if not c.get('ok', True) else ''}  \n"
                        f"<span style='color:gray;font-size:0.85em'>{args[:220]}</span>", unsafe_allow_html=True)
    g = d(r.get("guard")) or d(r.get("posthoc_guard"))
    if g:
        label = "RaregnosisGuard" if d(r.get("guard")) else "Guard score (post-hoc, for comparison)"
        st.markdown(f"**{label}:** `{g.get('decision')}` · coverage **{g.get('coverage')}**"
                    + (f" · unexplained distinctive features: {', '.join(lab(t) for t in g.get('unexplained') or [])}"
                       if g.get("unexplained") else ""))
        guard_chart(g, None)
    if r.get("retried") is True:
        g2 = d(r.get("guard_retry"))
        st.markdown("🔁 **Retry:** the guard sent the unexplained features back to Claude once"
                    + (f"; second check: `{g2.get('decision')}`, coverage {g2.get('coverage')}" if g2 else "; Claude then abstained."))
    if r.get("evidence_summary"):
        st.markdown(f"> {r['evidence_summary']}")
    genes, truth = r.get("candidate_genes") or [], set(r.get("label_genes") or [])
    tool_genes = r.get("tool_genes") or []
    if genes or tool_genes:
        def fmt(gs):
            return ", ".join(f"**{g}** ✅" if g in truth and show_truth else g for g in gs[:10])
        if genes:
            st.markdown(f"**Claude's gene shortlist:** {fmt(genes)}")
        if tool_genes:
            st.markdown(f"**Ranker genes from frozen knowledge:** {fmt(tool_genes)}")
    u = r.get("usage") or {}
    st.caption(f"{len(calls)} tool calls · {r.get('latency_s', 0)} s · tokens in {u.get('input_tokens', 0):,} / out "
               f"{u.get('output_tokens', 0):,} · cache read {u.get('cache_read_input_tokens', 0):,} · ${r.get('cost_usd', 0)}")


def patient_card(first: dict, reveal: bool):
    src = "Published case report (phenopacket-store)" if first.get("source") == "phenopacket" else "Synthetic patient"
    st.markdown(f"**Cohort:** `{first['cohort']}` · **Source:** {src}"
                + (f" · {first.get('patient_ref')}" if first.get("patient_ref") else ""))
    st.markdown("**Phenotype given to Claude:**")
    st.markdown("  \n".join(f"• {lab(t)}" for t in first["hpo_terms"]))
    if reveal:
        st.success(f"**Expected:** {' + '.join(first['label_names'])} · genes: {', '.join(first.get('label_genes') or first.get('genes') or [])}"
                   + ("  \nNo single documented disease explains all features." if first["cohort"] == "chimera" else ""))


with tab_case:
    if df.empty:
        st.info("No results in the selected run.")
    else:
        f1, f2, f3 = st.columns([1, 2, 1])
        cohort = f1.selectbox("Cohort", ["all"] + sorted(df["cohort"].unique()))
        pool = df if cohort == "all" else df[df["cohort"] == cohort]
        case_id = f2.selectbox("Case", sorted(pool["case_id"].unique()))
        reveal = f3.toggle("Reveal answer", value=False, help="Keep hidden during a live demo, reveal at the end.")
        rows = df[df["case_id"] == case_id].sort_values(["config", "repeat"])
        first = rows.iloc[0].to_dict()
        first["label_genes"] = first.get("label_genes")
        with st.container(border=True):
            patient_card(first, reveal)
        st.markdown("#### Side by side")
        cols = st.columns(len(rows["config"].unique()))
        for col, (cfg, grp) in zip(cols, rows.groupby("config")):
            r = grp.iloc[0]
            cands = r["candidates"] or []
            col.markdown(f"**{CFG.get(cfg, cfg)}**")
            col.markdown(f":{STATUS_COLOR.get(r['final_status'], 'gray')}-badge[{r['final_status']}]")
            col.markdown(cands[0]["name"] if cands else "—")
            if reveal:
                ok = (r["final_status"] == "abstained") if r["cohort"] == "chimera" else bool(r["top1_correct"])
                col.markdown("✅" if ok else "❌")
        st.markdown("#### Step by step")
        pick = st.radio("Configuration", sorted(rows["config"].unique()), horizontal=True, format_func=lambda c: CFG.get(c, c),
                        index=len(rows["config"].unique()) - 1)
        for _, r in rows[rows["config"] == pick].iterrows():
            with st.container(border=True):
                if len(rows[rows["config"] == pick]) > 1:
                    st.caption(f"repeat {r['repeat']}")
                render_record(r, show_truth=reveal)

# ---------------- ④ live ----------------
@st.cache_resource(show_spinner="Loading knowledge bases...")
def knowledge(snapshot: str):
    from raregnosis_ai.kb import KnowledgeBase
    ont = ontology()
    return KnowledgeBase.load(DATA, ont), KnowledgeBase.load(DATA, ont, as_of=snapshot)


@st.cache_resource(show_spinner="Starting BioLit MCP...")
def biolit():
    from raregnosis_ai.mcp_client import MCPToolSource
    return MCPToolSource.from_env().start()


with tab_live:
    st.subheader("Run one case now")
    st.caption("Runs configs C and D on one patient and shows the full trace. Uses your API key and, if configured, BioLit MCP.")
    if ontology() is None:
        st.error("HPO data missing. Run `raregnosis fetch-data` first.")
    else:
        from raregnosis_ai.cohorts import Case, load_cases
        from raregnosis_ai.config import RELIABLE_CUTOFF, Settings
        from raregnosis_ai.guard import GuardConfig
        from raregnosis_ai.runner import Experiment

        mode = st.radio("Patient", ["From the benchmark", "Enter HPO terms"], horizontal=True)
        case = None
        if mode == "From the benchmark":
            if CASES.exists():
                cases = load_cases(CASES)
                case = st.selectbox("Case", cases, format_func=lambda c: f"{c.cohort} · {c.case_id}")
            else:
                st.info("No cases file: run `raregnosis build-cohorts`.")
        else:
            raw = st.text_input("HPO IDs, comma separated", "HP:0001250, HP:0000252, HP:0004322")
            terms = [t.strip().upper() for t in raw.split(",") if t.strip()]
            unknown = [t for t in terms if t not in ontology().names]
            if unknown:
                st.warning(f"Not HPO terms: {', '.join(unknown)}")
            case = Case(case_id="live-manual", cohort="known", split="eval", hpo_terms=[t for t in terms if t not in unknown],
                        labels=[], label_names=["(not provided)"], genes=[])
        c1, c2, c3 = st.columns(3)
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
        engine = c1.selectbox("Engine", (["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-4-5"] if has_key else []) + ["offline-ranker"])
        lit = c2.selectbox("Literature", (["biolit"] if os.environ.get("BIOLIT_MCP_COMMAND") else []) + ["none"])
        budget = c3.number_input("Budget cap (USD)", 0.1, 5.0, 1.0, 0.1)
        if not has_key:
            st.caption("No ANTHROPIC_API_KEY in the environment: only the offline ranker is available.")
        if case and st.button("Run C and D", type="primary", disabled=not case.hpo_terms):
            snap = RELIABLE_CUTOFF.get(engine, "2025-02-28")
            kb_cur, kb_snap = knowledge(snap)
            if engine == "offline-ranker":
                from raregnosis_ai.offline import OfflineClient
                client = OfflineClient()
            else:
                import anthropic
                client = anthropic.Anthropic(max_retries=3)
            out = RESULTS / "live" / "runs.jsonl"
            exp = Experiment(client=client, settings=Settings(model=engine, budget_usd=budget, effort=None if engine.startswith("claude-haiku-4-5") else "medium"),
                             kb_current=kb_cur, kb_snapshot=kb_snap, guard_cfg=GuardConfig.load(RESULTS / "guard.json"),
                             out_path=out, use_literature=False, literature_source=biolit() if lit == "biolit" else None,
                             run_id="live")
            with st.status("Claude is working...", expanded=True) as status:
                try:
                    recs = exp.run_unit(case, repeat=int(pd.Timestamp.now().timestamp()), configs=("C", "D"), done=set())
                    exp.write(recs)
                    status.update(label=f"Done · ${exp.budget.spent:.3f}", state="complete")
                except Exception as e:
                    status.update(label=f"Failed: {e}", state="error")
                    recs = []
            if recs:
                with st.container(border=True):
                    patient_card({**case.model_dump(), "label_genes": case.genes}, reveal=bool(case.labels))
                for rec in recs:
                    from raregnosis_ai.metrics import annotate
                    a = annotate(pd.DataFrame([rec])).iloc[0] if case.labels else pd.Series(rec)
                    st.markdown(f"#### {CFG[rec['config']]}")
                    with st.container(border=True):
                        render_record(a, show_truth=bool(case.labels))

# ---------------- ⑤ method ----------------
with tab_method:
    st.subheader("What is established, and what this adds")
    st.markdown(
        "- **Established:** phenotype similarity over HPO (Phenomizer, LIRICAL, Exomiser); agentic rare-disease diagnosis "
        "(DeepRare); interactive phenotype questioning (HPOQuest); abstention benchmarks (AbstentionBench); cutoff detection "
        "(LLMLagBench); model self-knowledge (Kadavath et al., 2022).\n"
        "- **This project:** a controlled comparison of retrieval freshness vs deterministic verification on one model and "
        "output schema, with an open-set chimera cohort, real published patients, and a three-way output. The guard's "
        "scoring is not new; using it to gate an LLM's answer and measuring the trade-off is.")
    st.subheader("Metric definitions")
    st.table(pd.DataFrame([
        ["Recall@1 / @5", "Expected disease first / in top 5", "Documented-disease cases"],
        ["Confident-wrong", "Answered, confidence ≥ 0.7, wrong", "All cases in cohort"],
        ["Unsupported confidence", "Answered, confidence ≥ 0.7, guard cannot verify", "Answered cases"],
        ["Appropriate abstention", "Abstained", "Chimera cases"],
        ["Incorrect abstention", "Abstained", "Documented-disease cases"],
        ["Gene recall@10", "True gene in shortlist", "Documented-disease cases"],
    ], columns=["Metric", "Numerator", "Denominator"]).set_index("Metric"))
    st.subheader("Limitations")
    st.markdown(
        "- Small samples (about 20 cases per cohort): read the intervals, not the point estimates.\n"
        "- Training-data membership is unknown; a published cutoff is a proxy, and a gray zone is excluded.\n"
        "- HPO annotations are partly curated from the same case reports, so overlap with the tools is reduced, not removed.\n"
        "- Chimeras are constructed; real patients can have two conditions.\n"
        "- Live literature search is not reproducible over time; runs record their date.\n"
        "- Verbalized confidence is weakly calibrated in general.")
    st.caption("Full methodology: docs/methodology.md")
