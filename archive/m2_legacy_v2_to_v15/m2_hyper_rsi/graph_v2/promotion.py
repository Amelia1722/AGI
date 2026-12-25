"""Post-hoc Train diagnostic. Reject apparent feedback without a measurable additional gain."""

from __future__ import annotations
from pathlib import Path
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from functools import lru_cache
from random import Random
from typing import TypedDict
from itertools import combinations
from arena import Arena, load, save, digest
from experiment import source_bank, compare
from policy import Bank, Policy, Node, child, choose, compile_dag, synthesize


@dataclass(frozen=True)
class Impact:
    gain: tuple[float, ...]
    masked_delta: tuple[float, ...]
    changed: tuple[int, ...]

    @property
    def supported(self) -> bool:
        return (
            sum(self.changed) > 0
            and sum(self.masked_delta) - max(self.masked_delta) > 1e-6
            and sum(self.gain) > 0
        )


def impact(p: Policy, bank: Bank) -> Impact:
    gain: list[float] = []
    effects: list[float] = []
    changed: list[int] = []
    for t, row in enumerate(bank):
        support = bank[:t] + bank[t + 1 :]
        gain.append(0.0)
        effects.append(0.0)
        changed.append(0)
        for root in (len(row) - 1, 0, len(row) // 2):
            start = ((root, row[root]),)
            first = choose(p, support, start).chosen
            active = choose(p, support, start + ((first, row[first]),)).chosen
            hidden = choose(p, support, start + ((first, row[root]),)).chosen
            prefix = max(row[root], row[first])
            gain[-1] += max(prefix, row[active]) - row[root]
            effects[-1] += max(prefix, row[active]) - max(prefix, row[hidden])
            changed[-1] += int(active != hidden)
    return Impact(tuple(gain), tuple(effects), tuple(changed))


class Bound(TypedDict):
    root: int
    pair: list[int]
    fixed_gain: float
    oracle_gain: float
    headroom: float


def opportunity(bank: Bank) -> list[Bound]:
    """In-sample diagnostic only. The best fixed pair is chosen with hindsight."""
    diagnostics: list[Bound] = []
    for root in (len(bank[0]) - 1, 0, len(bank[0]) // 2):
        best, i, j = max(
            (sum(max(r[root], r[a], r[b]) - r[root] for r in bank), a, b)
            for a, b in combinations(range(len(bank[0])), 2)
            if root not in (a, b)
        )
        upper = sum(max(r) - r[root] for r in bank)
        diagnostics.append(
            dict(
                root=root,
                pair=[i, j],
                fixed_gain=best,
                oracle_gain=upper,
                headroom=upper - best,
            )
        )
    return diagnostics


def diagnose(bank: Bank, out: Path) -> Policy | None:
    incumbent, _ = synthesize(bank)
    rng = Random(331)

    @lru_cache(maxsize=None)
    def effect(p: Policy) -> Impact:
        return impact(p, bank)

    def rank(p: Policy) -> tuple[bool, float, float, int]:
        e = effect(p)
        return e.supported, sum(e.gain), sum(e.masked_delta), -len(compile_dag(p.vote))

    parents = [Policy(Node("gain"), "mean"), incumbent]
    pool = dict.fromkeys(parents)
    generations = []
    for g in range(6):
        for _ in range(64):
            c = child(rng.choice(parents), rng.choice(parents), rng)
            try:
                compile_dag(c.vote)
            except ValueError:
                continue
            pool[c] = None
        order = sorted(pool, key=rank, reverse=True)
        parents = order[:6] + rng.sample(order[6:], min(4, len(order) - 6))
        generations.append(
            dict(
                index=g,
                unique=len(order),
                qualified=sum(effect(p).supported for p in order),
                best=repr(parents[0]),
                impact=asdict(effect(parents[0])),
            )
        )
    winner = parents[0] if effect(parents[0]).supported else None
    headroom = opportunity(bank)
    if all(case["headroom"] <= 1e-6 for case in headroom):
        winner = None
    result = dict(
        opportunity=headroom,
        scope="admission to Train diagnostic only",
        original=asdict(effect(incumbent)),
        positive_any=sum(sum(effect(p).masked_delta) > 1e-6 for p in pool),
        responsive=sum(sum(effect(p).changed) > 0 for p in pool),
        history=generations,
        proposal=asdict(winner) if winner else None,
    )
    path = out / "feedback_gate.json"
    save(path, result)
    print(
        result["original"],
        result["positive_any"],
        result["responsive"],
        generations[-1],
        flush=True,
    )
    return winner


def main() -> None:
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--root", type=Path, default=Path("D:/AI/AGI"))
    args = cli.parse_args()
    out: Path = args.out
    lock = load(out / "lock.json")
    if lock["source_hash"] != digest((out / "m2_source.json").read_bytes()):
        raise ValueError("source changed")
    bank = source_bank(Arena(args.root, "source"), out)
    p = diagnose(bank, out)
    if p is not None:
        sub = out / "feedback_candidate"
        sub.mkdir(exist_ok=False)
        compare(Arena(args.root, "azr"), bank, p, sub, range(4))
        compare(Arena(args.root, "symbolic"), bank, p, sub, range(4, 8))


if __name__ == "__main__":
    main()
