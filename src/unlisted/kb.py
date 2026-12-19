"""Knowledge base over HPO disease annotations, optionally frozen at a date.

A "snapshot" keeps only diseases whose earliest HPO biocuration date is on or before
`as_of`. This approximates the knowledge available at that date from a single
release file. It is an approximation: curation dates are not publication dates.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .ontology import Ontology

_DATE = re.compile(r"\[(\d{4}-\d{2}-\d{2})\]")
_FREQ_TERMS = {
    "HP:0040280": 1.0, "HP:0040281": 0.9, "HP:0040282": 0.55,
    "HP:0040283": 0.17, "HP:0040284": 0.02, "HP:0040285": 0.0,
}
ROOT = "HP:0000118"  # Phenotypic abnormality


def parse_frequency(value: str) -> float:
    v = value.strip()
    if not v:
        return 0.5
    if v in _FREQ_TERMS:
        return _FREQ_TERMS[v]
    if "/" in v:
        n, d = v.split("/", 1)
        return int(n) / int(d) if d.strip() not in ("", "0") else 0.5
    if v.endswith("%"):
        return float(v[:-1]) / 100
    return 0.5


@dataclass(frozen=True)
class Disease:
    id: str
    name: str
    terms: frozenset[str]
    freq: dict[str, float] = field(hash=False, compare=False)
    first_curated: str = ""
    pmids: tuple[str, ...] = ()
    genes: tuple[str, ...] = ()


@dataclass
class Coverage:
    score: float                      # IC-weighted share of patient terms explained, 0..1
    credits: dict[str, float]         # per patient term, 0..1
    unexplained: list[str]            # distinctive terms the disease does not explain


class KnowledgeBase:
    def __init__(self, ontology: Ontology, diseases: dict[str, Disease], as_of: str | None = None):
        self.ont = ontology
        self.diseases = diseases
        self.as_of = as_of
        self._closure = {d.id: self._close(d.terms) for d in diseases.values()}
        counts: Counter[str] = Counter()
        for c in self._closure.values():
            counts.update(c)
        n = max(len(diseases), 1)
        self.ic = {t: -math.log(c / n) for t, c in counts.items()}
        self.max_ic = math.log(n) if n > 1 else 1.0
        self._genes: dict[str, set[str]] = defaultdict(set)
        for d in diseases.values():
            for g in d.genes:
                self._genes[g] |= self._closure[d.id]
        self._name_index = {d.name.casefold(): d.id for d in diseases.values()}

    # ---------- loading ----------
    @classmethod
    def load(cls, data_dir: Path, ontology: Ontology | None = None, as_of: str | None = None,
             exclude: set[str] | None = None, prefixes: tuple[str, ...] = ("OMIM:",)) -> "KnowledgeBase":
        ont = ontology or Ontology.load(data_dir / "hp.obo")
        genes = _load_genes(data_dir / "genes_to_disease.txt")
        rows: dict[str, dict] = {}
        with (data_dir / "phenotype.hpoa").open(encoding="utf-8") as f:
            reader = csv.reader((l for l in f if not l.startswith("#")), delimiter="\t")
            header = next(reader)
            col = {h: i for i, h in enumerate(header)}
            for r in reader:
                did = r[col["database_id"]]
                if not did.startswith(prefixes) or r[col["aspect"]] != "P" or r[col["qualifier"]] == "NOT":
                    continue
                dates = _DATE.findall(r[col["biocuration"]])
                term = ont.canonical(r[col["hpo_id"]])
                if term not in ont.names:
                    continue
                rec = rows.setdefault(did, {"name": r[col["disease_name"]], "terms": {}, "dates": [], "pmids": set()})
                rec["terms"][term] = max(rec["terms"].get(term, 0.0), parse_frequency(r[col["frequency"]]))
                rec["dates"].extend(dates)
                rec["pmids"].update(p for p in r[col["reference"]].split(";") if p.startswith("PMID:"))
        diseases = {}
        for did, rec in rows.items():
            first = min(rec["dates"]) if rec["dates"] else ""
            if exclude and did in exclude:
                continue
            if as_of and (not first or first > as_of):
                continue
            diseases[did] = Disease(did, rec["name"], frozenset(rec["terms"]), rec["terms"], first,
                                    tuple(sorted(rec["pmids"])), tuple(sorted(genes.get(did, ()))))
        return cls(ont, diseases, as_of)

    # ---------- core scoring ----------
    def _close(self, terms) -> frozenset[str]:
        out: set[str] = set()
        for t in terms:
            out |= self.ont.ancestors(t)
        return frozenset(out)

    def term_ic(self, term: str) -> float:
        return self.ic.get(term, self.max_ic)

    def coverage(self, patient: list[str], target_closure: frozenset[str],
                 distinctive_ic: float = 5.0, unexplained_credit: float = 0.5) -> Coverage:
        """How much of the patient's phenotype a disease (or gene) explains.

        credit(t) = IC(most informative shared ancestor of t and the target) / IC(t).
        It is 1 when the target is annotated with t or something more specific.
        """
        credits, num, den, unexplained = {}, 0.0, 0.0, []
        for t in patient:
            ic_t = self.term_ic(t)
            if ic_t <= 0:
                continue
            shared = self.ont.ancestors(t) & target_closure
            best = max((self.term_ic(c) for c in shared), default=0.0)
            credit = min(best / ic_t, 1.0)
            credits[t] = credit
            num += ic_t * credit
            den += ic_t
            if ic_t >= distinctive_ic and credit < unexplained_credit:
                unexplained.append(t)
        return Coverage(num / den if den else 0.0, credits, unexplained)

    def disease_coverage(self, patient: list[str], disease_id: str, **kw) -> Coverage | None:
        closure = self._closure.get(disease_id)
        return None if closure is None else self.coverage(patient, closure, **kw)

    # ---------- tools ----------
    def search(self, query: str, limit: int = 5) -> list[dict]:
        q = query.strip().casefold()
        if q.upper().startswith(("OMIM:", "ORPHA:")) and query.strip().upper() in self.diseases:
            d = self.diseases[query.strip().upper()]
            return [{"disease_id": d.id, "name": d.name}]
        if q in self._name_index:
            d = self.diseases[self._name_index[q]]
            return [{"disease_id": d.id, "name": d.name}]
        hits = [d for k, d in ((k, self.diseases[v]) for k, v in self._name_index.items()) if q in k]
        return [{"disease_id": d.id, "name": d.name} for d in sorted(hits, key=lambda d: len(d.name))[:limit]]

    def rank_diseases(self, patient: list[str], top_k: int = 10) -> list[dict]:
        scored = []
        for did, closure in self._closure.items():
            cov = self.coverage(patient, closure)
            if cov.score > 0:
                scored.append((cov.score, did, sum(1 for c in cov.credits.values() if c >= 0.99)))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"disease_id": did, "name": self.diseases[did].name, "score": round(s, 3), "exact_matches": n}
                for s, did, n in scored[:top_k]]

    def rank_genes(self, patient: list[str], top_k: int = 10) -> list[dict]:
        scored = [(self.coverage(patient, frozenset(c)).score, g) for g, c in self._genes.items()]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"gene": g, "score": round(s, 3)} for s, g in scored[:top_k] if s > 0]

    def disease_summary(self, disease_id: str, max_terms: int = 40) -> dict | None:
        d = self.diseases.get(disease_id)
        if d is None:
            return None
        terms = sorted(d.terms, key=lambda t: -self.term_ic(t))[:max_terms]
        return {"disease_id": d.id, "name": d.name, "genes": list(d.genes),
                "phenotypes": [{"id": t, "name": self.ont.label(t), "frequency": round(d.freq[t], 2)} for t in terms]}


def _load_genes(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            if r.get("association_type", "MENDELIAN") == "MENDELIAN":
                out[r["disease_id"]].add(r["gene_symbol"])
    return out
