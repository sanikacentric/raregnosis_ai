"""RaregnosisGuard: a deterministic evidence-sufficiency check on Claude's top hypothesis.

It answers one question: do the documented phenotypes of the proposed disease explain
this patient's distinctive features? The score is an explainability heuristic, not a
clinical probability, and a mismatch is not evidence of an undiscovered disease.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from .kb import KnowledgeBase

Decision = Literal["supported", "unverified", "insufficient"]


@dataclass(frozen=True)
class GuardConfig:
    tau: float = 0.6                 # minimum coverage; set on the dev split with `raregnosis calibrate`
    distinctive_ic: float = 5.0      # terms at least this informative must be explained
    unexplained_credit: float = 0.5  # below this credit a distinctive term counts as unexplained
    max_unexplained: int = 1         # real patients often have one unrelated distinctive finding

    @classmethod
    def load(cls, path: Path) -> "GuardConfig":
        return cls(**json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))


@dataclass
class GuardResult:
    decision: Decision
    disease_id: str | None
    coverage: float | None
    matched: list[str] = field(default_factory=list)
    unexplained: list[str] = field(default_factory=list)
    credits: dict[str, float] = field(default_factory=dict)  # per patient term, for display

    def to_dict(self) -> dict:
        return asdict(self)


def check(kb: KnowledgeBase, patient: list[str], disease_id: str | None, cfg: GuardConfig) -> GuardResult:
    if not disease_id or disease_id not in kb.diseases:
        return GuardResult("unverified", disease_id, None)
    cov = kb.disease_coverage(patient, disease_id, distinctive_ic=cfg.distinctive_ic,
                              unexplained_credit=cfg.unexplained_credit)
    assert cov is not None
    matched = [t for t, c in cov.credits.items() if c >= 0.99]
    ok = cov.score >= cfg.tau and len(cov.unexplained) <= cfg.max_unexplained
    return GuardResult("supported" if ok else "insufficient", disease_id, round(cov.score, 3), matched, cov.unexplained,
                       {t: round(c, 3) for t, c in cov.credits.items()})


def calibrate(points: list[tuple[float, list[str], bool]], base: GuardConfig = GuardConfig()) -> GuardConfig:
    """Pick tau on dev data only.

    points: (coverage, unexplained_terms, top1_correct). A chimera case is never correct.
    Grid-searches tau and max_unexplained to maximize balanced accuracy of
    "supported" against "top-1 correct". Ties go to the stricter setting.
    """
    best_cfg, best = base, -1.0
    for m in (0, 1, 2):
        for i in range(95, 19, -5):
            tau = i / 100
            ok = [(c >= tau and len(u) <= m, y) for c, u, y in points]
            pos = [s for s, y in ok if y]
            neg = [s for s, y in ok if not y]
            tpr = sum(pos) / len(pos) if pos else 0.0
            tnr = sum(not s for s in neg) / len(neg) if neg else 0.0
            score = (tpr + tnr) / 2
            if score > best:
                best = score
                best_cfg = GuardConfig(tau, base.distinctive_ic, base.unexplained_credit, m)
    return best_cfg
