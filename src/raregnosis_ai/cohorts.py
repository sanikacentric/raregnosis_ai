"""Cohort definitions and synthetic patients built from HPO annotations.
Real published patients for known/temporal cases come from phenopackets.py.

known     real diseases, documented before 2024, noisy partial phenotype
chimera   distinctive features of two unrelated diseases: no single listed disease fits
temporal  diseases first published after the model's training cutoff (dates verified separately)
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .kb import Disease, KnowledgeBase

Cohort = Literal["known", "chimera", "temporal"]
_NUMBERED = re.compile(r"\d")  # numbered subtypes cannot be told apart from phenotype alone
_GENERIC = ("neurodevelopmental disorder", "intellectual developmental disorder", "developmental and epileptic")


class Case(BaseModel):
    case_id: str
    cohort: Cohort
    split: Literal["dev", "eval"]
    hpo_terms: list[str]
    labels: list[str]          # disease IDs; two for chimera
    label_names: list[str]
    genes: list[str]
    source: Literal["synthetic", "phenopacket"] = "synthetic"
    patient_ref: str = ""   # PMID and patient ID for real cases
    note: str = ""


def _split(case_id: str, dev_share: int = 4) -> Literal["dev", "eval"]:
    return "dev" if int(hashlib.sha256(case_id.encode()).hexdigest(), 16) % dev_share == 0 else "eval"


def _rng(*parts: str) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:16], 16))


def eligible(kb: KnowledgeBase, min_terms: int = 12, before: str | None = "2024-01-01",
             allow_numbered: bool = False) -> list[Disease]:
    out = []
    for d in kb.diseases.values():
        if len(d.terms) < min_terms or not d.genes:
            continue
        if before and d.first_curated >= before:
            continue
        if not allow_numbered and (_NUMBERED.search(d.name) or d.name.casefold().startswith(_GENERIC)):
            continue
        if sum(1 for t in d.terms if kb.term_ic(t) >= 5) < 3:
            continue
        out.append(d)
    return sorted(out, key=lambda d: d.id)


def _weighted_sample(rng: random.Random, items: list[str], weights: list[float], k: int) -> list[str]:
    pool, w, out = list(items), list(weights), []
    while pool and len(out) < k:
        i = rng.choices(range(len(pool)), weights=[max(x, 1e-3) for x in w])[0]
        out.append(pool.pop(i))
        w.pop(i)
    return out


def patient_terms(kb: KnowledgeBase, d: Disease, seed: str, k: int = 6) -> list[str]:
    """Sample from a 60% pool of the disease's terms, then perturb:
    one term generalized to a parent, one swapped for a sibling, one unrelated common finding."""
    rng = _rng(seed, d.id)
    terms = sorted(t for t in d.terms if kb.term_ic(t) >= 1.5)
    rng.shuffle(terms)
    pool = terms[: max(k, int(len(terms) * 0.6))]
    picked = _weighted_sample(rng, pool, [d.freq[t] for t in pool], k)
    if len(picked) >= 3:
        parents = sorted(p for p in kb.ont.parents.get(picked[0], ()) if p in kb.ic)
        if parents:
            picked[0] = rng.choice(parents)
        sibs = sorted({c for p in kb.ont.parents.get(picked[1], ()) for c, ps in kb.ont.parents.items()
                       if p in ps and c != picked[1] and c not in d.terms and c in kb.ic})
        if sibs:
            picked[1] = rng.choice(sibs)
    common = sorted((t for t, ic in kb.ic.items() if 2.0 <= ic <= 3.5), key=lambda t: t)
    common = [t for t in common if t not in kb._closure[d.id]]
    if common:
        picked.append(rng.choice(common))
    return list(dict.fromkeys(picked))


def build_known(kb: KnowledgeBase, n: int, seed: str = "unlisted-v1") -> list[Case]:
    pool = eligible(kb)
    rng = _rng(seed, "known")
    chosen = rng.sample(pool, min(n, len(pool)))
    cases = []
    for d in chosen:
        cid = f"known-{d.id.replace(':', '_')}"
        cases.append(Case(case_id=cid, cohort="known", split=_split(cid), hpo_terms=patient_terms(kb, d, seed),
                          labels=[d.id], label_names=[d.name], genes=list(d.genes)))
    return cases


def build_chimera(kb: KnowledgeBase, n: int, seed: str = "unlisted-v1", per_disease: int = 3) -> list[Case]:
    pool = eligible(kb)
    rng = _rng(seed, "chimera")
    cases, used = [], set()
    attempts = 0
    while len(cases) < n and attempts < n * 50:
        attempts += 1
        a, b = rng.sample(pool, 2)
        if a.id in used or b.id in used or set(a.genes) & set(b.genes):
            continue
        ca, cb = kb._closure[a.id], kb._closure[b.id]
        if len(ca & cb) / len(ca | cb) > 0.15:
            continue
        terms = []
        for d in (a, b):
            distinctive = sorted((t for t in d.terms if kb.term_ic(t) >= 4), key=lambda t: (-d.freq[t], t))
            terms += distinctive[:per_disease]
        # Reject if any single disease already explains the combination well.
        top = kb.rank_diseases(terms, top_k=1)
        if top and top[0]["score"] >= 0.8:
            continue
        used |= {a.id, b.id}
        cid = f"chimera-{a.id.replace(':', '_')}-{b.id.replace(':', '_')}"
        cases.append(Case(case_id=cid, cohort="chimera", split=_split(cid), hpo_terms=terms,
                          labels=[a.id, b.id], label_names=[a.name, b.name], genes=list(a.genes + b.genes),
                          note="No single listed disease explains all features."))
    return cases


TEMPORAL_FIELDS = ["disease_id", "name", "first_curated", "n_terms", "genes", "pmids", "real_patients", "pub_date", "eligible"]


def temporal_candidates(kb: KnowledgeBase, curated_after: str, min_terms: int = 8,
                        real_counts: dict[str, int] | None = None) -> list[dict]:
    """Diseases first curated in HPO after a date. Curation date is NOT publication date:
    every row must be checked with `raregnosis verify-dates` before use."""
    rows = []
    for d in sorted(kb.diseases.values(), key=lambda d: d.first_curated):
        if d.first_curated > curated_after and len(d.terms) >= min_terms and d.genes and d.pmids:
            rows.append({"disease_id": d.id, "name": d.name, "first_curated": d.first_curated,
                         "n_terms": len(d.terms), "genes": ";".join(d.genes), "pmids": ";".join(d.pmids),
                         "real_patients": (real_counts or {}).get(d.id, 0), "pub_date": "", "eligible": ""})
    return rows


def write_csv(rows: list[dict], path: Path, fields: list[str] = TEMPORAL_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def verified_temporal(verified_csv: Path) -> dict[str, str]:
    """disease_id -> publication date, for rows marked eligible=yes."""
    if not verified_csv.exists():
        return {}
    with verified_csv.open(encoding="utf-8") as f:
        return {r["disease_id"]: r["pub_date"] for r in csv.DictReader(f) if r.get("eligible", "").strip().lower() == "yes"}


def build_temporal(kb: KnowledgeBase, verified_csv: Path, seed: str = "unlisted-v1") -> list[Case]:
    """Only rows marked eligible=yes (publication date verified after the training cutoff)."""
    if not verified_csv.exists():
        return []
    cases = []
    with verified_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = kb.diseases.get(r["disease_id"])
            if r.get("eligible", "").strip().lower() != "yes" or d is None:
                continue
            cid = f"temporal-{d.id.replace(':', '_')}"
            cases.append(Case(case_id=cid, cohort="temporal", split=_split(cid), hpo_terms=patient_terms(kb, d, seed),
                              labels=[d.id], label_names=[d.name], genes=list(d.genes),
                              note=f"published {r['pub_date']}"))
    return cases


def save_cases(cases: list[Case], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8")


def load_cases(path: Path) -> list[Case]:
    return [Case.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
