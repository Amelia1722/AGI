"""Phase M3: Autonomous Growth AI Partner v1 (`m3_partner/`).

Cleanroom pure-stdlib package (zero imports from rsi/, core/, envs/, audit/, app/, pickle)
implementing SPEC_NEURO_RSI.md §0.5 & §6.2 under GEMINI.md Rule 6:
1. Preference & Aesthetic Ledger (`preference_ledger.py`):
   Sequentially SHA-256 hash-chained commit-reveal prospective preference prediction with
   strictly proper scoring (Log-Loss & Brier Skill Score), ECE calibration, non-stationary
   regime-shift detection, and hard ban on post-hoc / agreement-based promotion.
2. Hard/Soft Dual-Layer Falsification Router (`falsification_router.py`) + Generic AST Repair (`ast_repair.py`):
   Exact deterministic refutation (isolated AST/execution testing) + counterexample-guided
   AST repair for verifiable domains; natural-language `premise_text` parsing & symmetric
   anti-sycophancy / anti-contrarianism scoring for open/design domains.
3. Idle Autonomous Exploration Loop (`idle_explorer.py`), Integrated Partner Core (`partner_core.py`),
   and Resident CLI (`cli.py`).
"""
from __future__ import annotations

__all__ = [
    "ast_repair",
    "preference_ledger",
    "falsification_router",
    "idle_explorer",
    "partner_core",
    "benchmark_tasks30",
]
