# Raregnosis AI

**Can a Claude agent find rare diseases it was never trained on, and say so honestly when nothing known fits?**

Rare-disease agents such as DeepRare (*Nature*, 2026) show that tools and retrieval improve diagnosis. Every deployed agent, though, also meets cases outside what it knows: diseases described after its training cutoff, evidence that is missing, or patients that no documented disease explains. In those cases the dangerous failure is not a wrong answer but a **confident** wrong answer.

Raregnosis AI is a small, reproducible evaluation harness and demo app built on the Claude API and the Model Context Protocol. It measures how a Claude agent behaves at the edge of its knowledge, and tests a lightweight, deterministic fix.

> A reliable AI system must know when its evidence is insufficient, not merely generate a plausible answer.

**Research prototype. Patients are synthetic or taken from published case reports. Not a medical device and not for clinical use.**

---

## What it measures

| Capability | Question | Test cases |
|---|---|---|
| **Find** | Does live retrieval recover diseases first published *after* the model's training cutoff? | `temporal`: real published patients, publication dates verified |
| **Recognize** | When no documented disease fits, does the agent abstain instead of force-fitting one? | `chimera`: features of two unrelated diseases combined |
| **Characterize** | Without knowing the disease, does it still shortlist the right gene? | `temporal` under frozen knowledge (config B) |

Known diseases (`known`, real published patients) are the control: abstaining there is a cost.

## Architecture

```mermaid
flowchart TD
  P[Patient case<br/>HPO terms, label hidden] --> C[Claude agent<br/>bounded tool loop, strict tool schemas]
  C <--> H[HPO tools<br/>frozen or current knowledge snapshot]
  C <--> B[BioLit MCP over stdio<br/>PubMed search, abstracts, NCBI Gene]
  C --> G{RaregnosisGuard<br/>IC-weighted phenotype coverage}
  G -. one retry with unexplained features .-> C
  G --> S[Supported]
  G --> U[Unverified<br/>disease not in evidence]
  G --> X[Possibly unlisted<br/>+ candidate genes]
  S & U & X --> E[Evaluator<br/>metrics, intervals, JSONL traces] --> D[Demo app]
```

**One Claude agent and one deterministic gate, with no multi-agent orchestration.** The verifier is plain code, so its effect can be measured without a second model's variance. This follows Anthropic's guidance to start with the simplest workflow and add programmatic checks.

**Literature comes from [BioLit MCP](https://github.com/sanikacentric/biolit-mcp)**, an external MCP server that the runner starts and connects to over stdio. Its outputs are wrapped as untrusted text. The repo also ships its own MCP server (`raregnosis mcp`), which exposes the HPO tools and the guard to Claude Desktop or Claude Code.

**RaregnosisGuard.** For Claude's top disease, each patient feature gets a credit: the information content of the most specific ancestor it shares with the disease's documented phenotypes, divided by the feature's own information content. Coverage is the information-weighted mean credit. The guard returns:
- `supported`: coverage ≥ τ and at most k unexplained distinctive features
- `unverified`: the disease is absent from the evidence
- `insufficient`: it sends the unexplained features back to Claude once, then abstains

τ and k are fitted on the dev split only. The score is an explainability heuristic, not a probability of disease.

### Experimental design

Same model, same cases, same output schema:

| Config | Tools | Knowledge | Isolates |
|---|---|---|---|
| **A** | none | training only | baseline |
| **B** | HPO tools | snapshot frozen at the model's knowledge cutoff | retrieval when evidence is outdated |
| **C** | HPO tools + BioLit MCP | current | value of fresh knowledge (C vs B) |
| **D** | C + RaregnosisGuard | current | value of verification alone (D reuses C's first answer) |
| control | `--model offline-ranker` | phenotype ranker, no LLM | does Claude add anything over matching? |

---

## Run it

### 1. Install (2 minutes)

Requires Python 3.11+.

```bash
git clone https://github.com/sanikacentric/agentic_ai_rare_disease.git && cd agentic_ai_rare_disease
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard]"
pytest -q                                              # 32 tests (1 is Windows-only), no network or API key needed
```

### 2. Get the data and build the cases (2 minutes)

```bash
raregnosis fetch-data          # HPO ontology + annotations + phenopacket-store (~60 MB), checksums in data/raw/MANIFEST.json
raregnosis build-cohorts       # 24 known (real patients) + 20 chimera -> data/cases.jsonl
```

### 3. See the demo app with no API key

The repo includes a sample run of the no-LLM control, so the app has something to show immediately.

```bash
streamlit run dashboard/app.py
```

### 4. Connect Claude and BioLit

```bash
cp .env.example .env
#   ANTHROPIC_API_KEY=...            (never commit .env)
#   BIOLIT_MCP_COMMAND=...           the command your Claude Desktop config uses to start BioLit
set -a; source .env; set +a          # Windows PowerShell: set each variable with $env:NAME="value"
```

### 5. Run the experiment

```bash
# Dev split: fit the guard thresholds on dev data only
raregnosis run --split dev --configs C --run-id dev
raregnosis calibrate --runs results/dev/runs.jsonl

# Evaluation split: all four configurations, three repeats, hard budget cap
raregnosis run --split eval --configs A B C D --repeats 3 --run-id eval --budget 40
raregnosis report --runs results/eval/runs.jsonl
streamlit run dashboard/app.py       # choose "eval" in the sidebar
```

Expected cost is about $20–35 on `claude-sonnet-5-5`, depending on tool use. Runs are resumable: re-running a command skips completed records.

### 6. Add the "find" cohort: diseases published after the cutoff

Current Claude models have a June 2026 cutoff, so use a model with an earlier cutoff for this cohort. `claude-haiku-4-5` has a reliable cutoff of Feb 2025 and training data through Jul 2025.

```bash
raregnosis temporal-candidates --model claude-haiku-4-5     # ~250 diseases, most with real published patients
raregnosis verify-dates --model claude-haiku-4-5            # PubMed publication dates; marks eligible rows
# Review data/temporal_candidates.csv by hand: alternate disease names, earlier descriptions. Then:
raregnosis build-cohorts
raregnosis run --model claude-haiku-4-5 --split dev --configs C --run-id haiku-dev
raregnosis calibrate --runs results/haiku-dev/runs.jsonl
raregnosis run --model claude-haiku-4-5 --split eval --cohort known temporal chimera --repeats 3 --run-id haiku-eval
```

### The demo app

| Tab | Shows |
|---|---|
| ① The question | Problem, three capabilities, architecture, configurations |
| ② Results | Cutoff cliff, retrieval recovery, confident-wrong, accuracy vs abstention, selective accuracy, full table with intervals |
| ③ Case walkthrough | One patient across A–D side by side; tool calls (BioLit highlighted); per-feature guard chart; retry; gene shortlist; tokens and cost. A **Reveal answer** toggle keeps the diagnosis hidden during a live demo. |
| ④ Run live | Run configs C and D on any case, or on HPO terms you type, and watch the trace |
| ⑤ Method & limits | What's established vs. new, metric definitions, limitations |

A two-minute demo script is in [docs/demo_script.md](docs/demo_script.md).

---

## Metrics

Every rate is reported as `numerator/denominator` with a 95% cluster-bootstrap interval over cases. Full definitions: [docs/methodology.md](docs/methodology.md).

| Metric | Definition |
|---|---|
| Recall@1 / @5 | expected disease ranked first / in the top 5 |
| Confident-wrong rate | answered with confidence ≥ 0.7 and wrong (every answered chimera is wrong) |
| Unsupported confidence | answered with confidence ≥ 0.7, but the guard cannot verify it |
| Appropriate abstention | abstained on a chimera case |
| Incorrect abstention | abstained on a case with a documented answer |
| Brier score, selective accuracy | calibration of stated confidence; accuracy vs share of cases answered |
| Gene recall@10 | true gene in the shortlist (Claude's, or the frozen-knowledge ranker's) |
| Latency, tokens, cost | per record, from API usage |

## Results

**Claude results: not yet published.** Run steps 4–6; results will be added here with sample sizes and intervals.

**Control baseline** (phenotype ranker, no LLM; HPO release 2026-12-09; eval split):
- On real published patients with documented diseases, the ranker alone gets recall@1 **8/15** and recall@5 **10/15**. On synthetic patients sampled from annotations, it got 15/16 during development.
- That gap is why this benchmark uses real case reports: synthetic patients are too easy to show what an LLM adds.

## Repository

```
src/raregnosis_ai/
  ontology.py     HPO parser: ancestors, synonyms, lookup
  kb.py           disease annotations, date-frozen snapshots, information content, coverage, disease and gene ranking
  phenopackets.py real published patients from phenopacket-store
  cohorts.py      known / chimera / temporal cases, dev-eval split
  guard.py        RaregnosisGuard and dev-only calibration
  tools.py        strict tool schemas shared by the runner and the MCP server
  agent.py        bounded Claude tool loop (Anthropic SDK, prompt caching, structured final answer)
  mcp_client.py   connects external MCP servers (BioLit) into the tool loop
  mcp_server.py   this repo's tools over MCP (stdio)
  runner.py       configurations A–D, budget cap, resumable JSONL traces
  metrics.py      metric definitions with bootstrap intervals
  offline.py      no-LLM ranker control
  literature.py   publication-date verification and a fallback PubMed client
  cli.py          `raregnosis` command
dashboard/app.py  demo app
tests/            deterministic tests, including a real stdio MCP round trip
docs/             methodology and demo script
```

Use this repo's tools from Claude Desktop or Claude Code:

```json
{"mcpServers": {"raregnosis": {"command": "raregnosis", "args": ["mcp"],
  "env": {"RAREGNOSIS_DATA_DIR": "/absolute/path/to/raregnosis/data/raw"}}}}
```

## Design decisions

- **A workflow, not an autonomous swarm.** One agent with tools, plus a code gate. Each piece can be measured and tested on its own.
- **Deterministic verifier.** An LLM judge would share the agent's blind spots and add its own variance. A second "skeptic" Claude is a natural next experiment, run against the code gate.
- **Date-frozen snapshots.** Config B filters the current release by curation date, so "what was known then" uses the same file and the same code path as "what is known now".
- **No literature in config B.** Live search would leak post-cutoff knowledge into the frozen condition.
- **Untrusted retrieved text.** BioLit and PubMed output is wrapped as data, and the system prompt tells Claude to ignore instructions inside tool results.
- **Bounded and budgeted.** At most 6 tool turns, 1 retry and a hard USD cap; every call is logged with tokens, latency and cost.

## Limitations

- **Small samples.** About 15–20 evaluation cases per cohort. Differences are directional unless intervals separate.
- **Training-data membership is unknown.** A published cutoff is a proxy. Diseases published between the reliable and training cutoffs are excluded as a gray zone.
- **Overlap with the tools.** HPO annotations are partly curated from the same case reports, so overlap with the knowledge tools is reduced, not removed.
- **Chimeras are constructed.** Real patients can have two conditions; single-disease answers on chimeras are scored as wrong.
- **Live literature search changes over time.** Each run records its date; `--literature none` is the reproducible core.
- **Verbalized confidence** is weakly calibrated in general. It is reported, not over-interpreted.

## Authors

Co-authored by Sanika Tungare.

## Data, licenses and related work

Code is MIT-licensed. Data is downloaded at runtime and not redistributed:
- [Human Phenotype Ontology](https://github.com/obophenotype/human-phenotype-ontology): follow the HPO license and citation requirements.
- [phenopacket-store](https://github.com/monarch-initiative/phenopacket-store): see its license.
- PubMed via NCBI E-utilities and BioLit MCP, subject to NCBI usage policies.

Builds on: DeepRare (Zhao et al., *Nature* 2026), HPOQuest, AbstentionBench (Kirichenko et al., 2025), LLMLagBench, Phenomizer-style phenotype similarity, and Anthropic's *Language Models (Mostly) Know What They Know* (Kadavath et al., 2022). This project does not claim to be the first to study any of these individually. Its contribution is the controlled combination, measured on one model.
