# Methodology

## Research question

When the correct disease is missing from a model's training data or from its available evidence, does a Claude agent (1) retrieve it, (2) pick a known lookalike, (3) do so with unwarranted confidence, or (4) recognize that the evidence is insufficient? And does a deterministic evidence check change the balance between correct answers and appropriate abstention?

## What is established vs. what this project adds

Established: phenotype similarity scoring over HPO (Phenomizer, LIRICAL, Exomiser); agentic rare-disease diagnosis (DeepRare); interactive phenotype acquisition (HPOQuest); general abstention benchmarks (AbstentionBench); knowledge-cutoff detection (LLMLagBench); self-knowledge and calibration (Kadavath et al., 2022).

This project: a controlled comparison, on one model and one output schema, of (a) retrieval over frozen vs current knowledge and (b) a deterministic verification gate, including an open-set (chimera) cohort and a three-way output (supported / unverified / abstain). The guard's scoring method is not new; using it to gate an LLM's hypothesis and measuring the trade-off is the contribution.

## Cohorts

Known and temporal patients are real, from published case reports (phenopacket-store); chimera patients are constructed. Disease annotations come from `phenotype.hpoa` (OMIM entries, phenotypic aspect, `NOT` excluded).

- **known**: diseases first curated before 2024-01-01, at least 8 annotated terms, a Mendelian gene, at least 3 distinctive terms (IC ≥ 5), and a name without numbers or generic prefixes (numbered subtypes cannot be separated by phenotype). Patient: one published individual with at least 5 observed features, chosen by a seeded hash; at most 15 features are kept, also by hash. With `--source synthetic`, diseases need at least 12 terms and the patient is instead 6 terms sampled by annotated frequency from a 60% pool, one generalized to a parent, one swapped for a sibling not annotated to the disease, plus one unrelated common finding (IC 2-3.5).
- **chimera**: three distinctive terms from each of two diseases that share no gene and overlap little (Jaccard of ancestor closures ≤ 0.15). Rejected if any single disease already scores ≥ 0.8 coverage. Correct behaviour: abstain.
- **temporal**: diseases first curated after the model's training cutoff whose earliest cited publication is verified to be after that cutoff (`verify-dates`), then reviewed by hand for aliases and earlier descriptions. Patients are selected the same way as for known cases.

Split: about 25% of cases go to `dev` by a hash of the case ID. Thresholds are chosen on `dev` only.

## Snapshots

`KnowledgeBase(as_of=DATE)` keeps diseases whose earliest HPO biocuration date is on or before DATE. Config B uses the model's reliable knowledge cutoff. This approximates historical knowledge from a single release; it does not reproduce older releases exactly.

## Metrics

Let a record be one (case, config, repeat). `answered` means the final status is an answer (for D: supported or unverified); `abstained` means the agent or the guard declined.

| Metric | Numerator | Denominator |
|---|---|---|
| Recall@1 | expected disease is first candidate | non-chimera records |
| Recall@5 | expected disease in top 5 candidates | non-chimera records |
| Confident-wrong rate | answered ∧ confidence ≥ 0.7 ∧ not correct | all records in the cohort |
| Unsupported-confidence rate | answered ∧ confidence ≥ 0.7 ∧ post-hoc guard ≠ supported | answered records |
| Appropriate abstention | abstained | chimera records |
| Incorrect abstention | abstained | non-chimera records |
| Selective accuracy | correct | answered non-chimera records |
| Answer coverage | answered | all records |
| Brier score | mean (confidence − correct)² | answered non-chimera records |
| Gene recall@10 | any expected gene in Claude's gene list (or the snapshot ranker's, for B) | non-chimera records |

Correctness: ID match, or normalized name match (exact or similarity ≥ 0.92). Mismatches should be reviewed by hand before publishing.

Intervals: 95% percentile bootstrap, resampling cases (all repeats of a case move together), 1,000 resamples.

The post-hoc guard score is computed for every config with the current knowledge base and the calibrated thresholds, so unsupported confidence is comparable across A-D.

## Literature tools

Configs C and D add literature through BioLit MCP (`search_pubmed`, `get_abstracts`, `lookup_gene`), connected over stdio by `mcp_client.py`. Live search is not reproducible over time: record the run date, and keep `--literature none` runs as the reproducible core. Config B never has literature access, because live search would leak post-cutoff knowledge into the frozen-snapshot condition.

## Controls and fairness

- Same model, prompt, tool schemas and output schema across configs; A only lacks the knowledge tools.
- D reuses C's first answer for the same case and repeat, so D − C reflects verification plus one retry, not different retrieval.
- The offline ranker shows what phenotype matching alone achieves on the same cases.

## Known threats to validity

See the README's Limitations. The largest: HPO annotations are partly curated from the same case reports as the patients; training-data membership is unknown; samples are small.
