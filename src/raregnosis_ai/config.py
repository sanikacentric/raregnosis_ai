"""Runtime settings. Everything comes from environment variables or CLI flags.

The Anthropic SDK reads ANTHROPIC_API_KEY itself; this module never reads or logs it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# USD per million tokens. Check https://platform.claude.com/docs/en/about-claude/pricing
# before publishing cost figures; these are used only for the budget cap and reports.
PRICES: dict[str, dict[str, float]] = {
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.5},
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cache_read": 0.10, "cache_write": 1.25},
}

# Published reliable knowledge cutoffs (Anthropic models overview). A published cutoff
# is a proxy: it does not prove what was or was not in a model's training data.
RELIABLE_CUTOFF: dict[str, str] = {
    "claude-sonnet-5-5": "2026-06-30",
    "claude-opus-5-5": "2026-06-30",
    "claude-haiku-4-5": "2025-02-28",
}
# Training-data cutoffs. Diseases published between the two dates are a gray zone
# and are excluded from the temporal cohort.
TRAINING_CUTOFF: dict[str, str] = {
    "claude-sonnet-5-5": "2026-06-30",
    "claude-opus-5-5": "2026-06-30",
    "claude-haiku-4-5": "2025-07-31",
}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.environ.get("RAREGNOSIS_DATA_DIR", "data/raw"))
    results_dir: Path = Path(os.environ.get("RAREGNOSIS_RESULTS_DIR", "results"))
    model: str = os.environ.get("RAREGNOSIS_MODEL", "claude-sonnet-5-5")
    budget_usd: float = float(os.environ.get("RAREGNOSIS_BUDGET_USD", "50"))
    max_tool_turns: int = int(os.environ.get("RAREGNOSIS_MAX_TOOL_TURNS", "6"))
    max_tokens: int = int(os.environ.get("RAREGNOSIS_MAX_TOKENS", "4096"))
    effort: str | None = os.environ.get("RAREGNOSIS_EFFORT", "medium") or None
    confident_threshold: float = 0.7


def prices_for(model: str) -> dict[str, float]:
    return PRICES.get(model, PRICES["claude-sonnet-5-5"])
