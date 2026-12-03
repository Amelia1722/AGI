"""NEURO-RSI Seed Solver Genome G_0 (`rsi/seed_genome/solver_genome.py`).

Minimal, domain-agnostic naive hypothesis enumerator over tiny generic templates.
- Takes ONLY `BlindTaskView` (strict Blind Protocol — zero hints, zero OOD access!).
- Enumerates a tiny budget of elementary scalar/list hypotheses and checks whether all training examples pass.
- Naturally solves simple Tier 0 scaffolds (e.g., affine / simple sum) while structurally failing
  Tier 2 & Tier 3 OOD escalation classes (0% on Tier 2/3) — providing the honest G_0 baseline!
"""

from __future__ import annotations

from typing import Any

from rsi.task_protocol import BlindTaskView


def _canon(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_canon(x) for x in v]
    if isinstance(v, list):
        return [_canon(x) for x in v]
    return v


def _fits_all_train(fn: Any, view: BlindTaskView) -> bool:
    for ex in view.train_examples:
        try:
            got = fn(ex.inp)
        except Exception:
            return False
        if _canon(got) != _canon(ex.out):
            return False
    return True


def synthesize_solution(view: BlindTaskView) -> str | None:
    """Minimal G_0 enumerative solver returning executable Python source defining `solve(inp)`."""
    if not view.train_examples:
        return None
    sample_in = view.train_examples[0].inp
    sample_out = view.train_examples[0].out

    # 1. Elementary scalar integer hypotheses (tiny small-integer enumeration)
    if isinstance(sample_in, int) and isinstance(sample_out, int):
        # Constant & affine: a*x + b for small integers
        for a in range(-8, 9):
            for b in range(-10, 11):
                if _fits_all_train(lambda x, _a=a, _b=b: _a * x + _b, view):
                    return (
                        "def solve(x):\n"
                        f"    return ({a}) * x + ({b})\n"
                    )
        # Tiny quadratic check only for tiny coefficients (-2..2)
        for a in range(-2, 3):
            if a == 0:
                continue
            for b in range(-3, 4):
                for c in range(-3, 4):
                    if _fits_all_train(lambda x, _a=a, _b=b, _c=c: _a * x * x + _b * x + _c, view):
                        return (
                            "def solve(x):\n"
                            f"    return ({a}) * x * x + ({b}) * x + ({c})\n"
                        )
        return None

    # 2. Elementary flat integer-list reductions (sum / len / max / min)
    if isinstance(sample_in, list) and all(isinstance(v, int) for v in sample_in) and isinstance(sample_out, int):
        candidates: list[tuple[Any, str]] = [
            (lambda xs: sum(xs), "def solve(xs):\n    return sum(xs)\n"),
            (lambda xs: len(xs), "def solve(xs):\n    return len(xs)\n"),
            (lambda xs: max(xs) if xs else 0, "def solve(xs):\n    return max(xs) if xs else 0\n"),
            (lambda xs: min(xs) if xs else 0, "def solve(xs):\n    return min(xs) if xs else 0\n"),
        ]
        for fn, src in candidates:
            if _fits_all_train(fn, view):
                return src
        return None

    # No candidate in minimal G_0 hypothesis space fits!
    return None
