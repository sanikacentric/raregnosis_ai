"""Real published patients from the GA4GH phenopacket-store
(https://github.com/monarch-initiative/phenopacket-store).

Each phenopacket is one individual from a published case report, with observed and
excluded HPO features and a confirmed diagnosis. Using these instead of patients
sampled from disease annotations makes the benchmark harder and more realistic.
Caveat: HPO disease annotations are partly curated from the same publications, so the
overlap with the knowledge tools is reduced, not removed.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .cohorts import Case, _split, eligible
from .kb import KnowledgeBase


@dataclass(frozen=True)
class Patient:
    patient_id: str
    disease_id: str
    disease_name: str
    genes: tuple[str, ...]
    observed: tuple[str, ...]
    excluded: tuple[str, ...]
    pmid: str


def load(zip_path: Path) -> list[Patient]:
    out: list[Patient] = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            try:
                d = json.loads(z.read(name))
                interp = (d.get("interpretations") or [{}])[0]
                disease = interp.get("diagnosis", {}).get("disease") or (d.get("diseases") or [{}])[0].get("term", {})
                if not disease.get("id", "").startswith("OMIM:"):
                    continue
                genes = tuple(sorted({
                    gi.get("variantInterpretation", {}).get("variationDescriptor", {}).get("geneContext", {}).get("symbol", "")
                    for gi in interp.get("diagnosis", {}).get("genomicInterpretations", [])} - {""}))
                feats = d.get("phenotypicFeatures") or []
                observed = tuple(dict.fromkeys(f["type"]["id"] for f in feats if not f.get("excluded")))
                excluded = tuple(dict.fromkeys(f["type"]["id"] for f in feats if f.get("excluded")))
                refs = d.get("metaData", {}).get("externalReferences") or [{}]
                out.append(Patient(d.get("id", name), disease["id"], disease.get("label", ""), genes,
                                   observed, excluded, refs[0].get("id", "")))
            except (KeyError, ValueError, IndexError, TypeError):
                continue  # skip malformed records rather than failing the whole load
    return out


def _clean(kb: KnowledgeBase, terms: tuple[str, ...], max_terms: int, seed: str) -> list[str]:
    valid = [kb.ont.canonical(t) for t in terms if kb.ont.canonical(t) in kb.ont.names and kb.term_ic(kb.ont.canonical(t)) > 0]
    valid = list(dict.fromkeys(valid))
    if len(valid) > max_terms:  # deterministic subsample, not "most informative", to avoid cherry-picking
        valid = sorted(valid, key=lambda t: hashlib.sha256(f"{seed}|{t}".encode()).hexdigest())[:max_terms]
    return valid


def _pick(patients: list[Patient], seed: str) -> Patient:
    return min(patients, key=lambda p: hashlib.sha256(f"{seed}|{p.patient_id}".encode()).hexdigest())


def _case(kb: KnowledgeBase, p: Patient, cohort: str, seed: str, max_terms: int, note: str = "") -> Case:
    d = kb.diseases.get(p.disease_id)
    cid = f"{cohort}-real-{p.disease_id.replace(':', '_')}"
    return Case(case_id=cid, cohort=cohort, split=_split(cid), hpo_terms=_clean(kb, p.observed, max_terms, seed),
                labels=[p.disease_id], label_names=[d.name if d else p.disease_name],
                genes=sorted(set(p.genes) | set(d.genes if d else ())), source="phenopacket",
                patient_ref=f"{p.pmid} {p.patient_id}".strip(), note=note)


def by_disease(patients: list[Patient], min_terms: int = 5) -> dict[str, list[Patient]]:
    out: dict[str, list[Patient]] = {}
    for p in patients:
        if len(p.observed) >= min_terms:
            out.setdefault(p.disease_id, []).append(p)
    return out


def build_known(kb: KnowledgeBase, patients: list[Patient], n: int, seed: str = "unlisted-v1",
                max_terms: int = 15) -> list[Case]:
    groups = by_disease(patients)
    pool = [d for d in eligible(kb, min_terms=8) if d.id in groups]
    pool.sort(key=lambda d: hashlib.sha256(f"{seed}|known|{d.id}".encode()).hexdigest())
    return [_case(kb, _pick(groups[d.id], seed), "known", seed, max_terms) for d in pool[:n]]


def build_temporal(kb: KnowledgeBase, patients: list[Patient], eligible_ids: dict[str, str],
                   seed: str = "unlisted-v1", max_terms: int = 15) -> list[Case]:
    """eligible_ids: disease_id -> verified publication date (after the training cutoff)."""
    groups = by_disease(patients)
    return [_case(kb, _pick(groups[did], seed), "temporal", seed, max_terms, note=f"published {date}")
            for did, date in sorted(eligible_ids.items()) if did in groups]
