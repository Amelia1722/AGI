"""NEURO-RSI Seed Concept Library G_0 (`rsi/seed_genome/concept_lib.py`).

Minimal domain-agnostic language primitives ONLY.
Strictly contains NO task-specific formulas, NO finite-field solvers, NO matrix exponentiation,
NO tropical semiring, NO DFA learners, and NO pre-engineered operator banks.
Phase R1 evolution will invent reusable MDL-compressed abstractions here.
"""

from typing import Any, Callable


def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


def mul(a: int, b: int) -> int:
    return a * b


def safe_mod(a: int, b: int) -> int:
    return 0 if b == 0 else a % b


def fold_left(fn: Callable[[Any, Any], Any], seq: list[Any], init: Any) -> Any:
    acc = init
    for item in seq:
        acc = fn(acc, item)
    return acc


def map_seq(fn: Callable[[Any], Any], seq: list[Any]) -> list[Any]:
    return [fn(x) for x in seq]


def zip_seq(a: list[Any], b: list[Any]) -> list[tuple[Any, Any]]:
    return list(zip(a, b))


def seq_sum(seq: list[int]) -> int:
    return fold_left(add, seq, 0)
