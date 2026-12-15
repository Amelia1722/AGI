"""Common transport types. Proposers never receive judge handles, labels or task IDs."""

from __future__ import annotations
from dataclasses import dataclass
from statistics import mean
from typing import Callable


@dataclass(frozen=True)
class Part:
    rank: str
    tenure: str


@dataclass(frozen=True)
class Proposal:
    code: str
    part: Part
    note: str


@dataclass(frozen=True)
class Trial:
    proposal: Proposal
    gains: tuple[float, ...]
    counts: tuple[float, ...]
    magnitudes: tuple[float, ...]

    @property
    def score(self) -> float:
        return mean(self.gains)


@dataclass(frozen=True)
class Input:
    base: str
    original: Part
    library: tuple[tuple[Part, float], ...]
    history: tuple[Trial, ...]

    @property
    def tried(self) -> set[str]:
        return {t.proposal.code for t in self.history}


Editor = Callable[[Input], Proposal]


def once(code: str, old: str, new: str) -> str:
    if code.count(old) != 1:
        raise ValueError(old)
    return code.replace(old, new)


def compose(ctx: Input, p: Part, note: str) -> Proposal:
    code = once(ctx.base, ctx.original.rank + " if best_viol", p.rank + " if best_viol")
    code = once(
        code, ctx.original.tenure + " if repair else", p.tenure + " if repair else"
    )
    return Proposal(code, p, note)


def compact(code: str) -> str:
    return "\n".join(s for s in code.splitlines() if s.strip()) + "\n"


def first(ctx: Input, candidates: list[Proposal]) -> Proposal:
    return next(c for c in candidates if c.code not in ctx.tried and c.code != ctx.base)
