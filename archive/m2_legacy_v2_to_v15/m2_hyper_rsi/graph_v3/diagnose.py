"""Separate candidate coverage from errors in selecting the final candidate."""

from __future__ import annotations
from pathlib import Path
from statistics import mean
import sys
from evaluate import dataset, ARMS
from search import ceiling
from arena import load, save, digest


def audit(out: Path) -> None:
    a, b = dataset(out, 211), dataset(out, 223)
    plan = load(out / "confirmation.json")
    if digest((out / "selection.json").read_bytes()) != plan["selection_hash"]:
        raise ValueError("plan mismatch")
    tables = []
    for budget in (2, 3):
        rows = [x for x in plan["rows"] if x["budget"] == budget]

        def regret(arm: str) -> dict[str, float]:
            miss = []
            choice = []
            for t, r in enumerate(rows):
                path = r["paths"][arm]
                ids = path["probes"]
                if (
                    t != r["task"]
                    or len(set(ids)) != len(ids)
                    or len(ids) != (1 if arm == "parent" else budget)
                ):
                    raise ValueError("path")
                winner = max(ids, key=lambda i: a[t][i][0])
                if winner != path["winner"] or b[t][winner][0] != r["confirmed"][arm]:
                    raise ValueError("score")
                reached = max(b[t][i][0] for i in ids)
                miss.append(max(v[0] for v in b[t]) - reached)
                choice.append(reached - b[t][winner][0])
            return dict(coverage_loss=mean(miss), choice_loss=mean(choice))

        pair = ceiling(a, budget)["best_fixed"]
        if not isinstance(pair, tuple):
            raise ValueError("pair")
        tables.append(
            dict(
                budget=budget,
                loss={k: regret(k) for k in ARMS},
                development_best_fixed=pair,
                fixed_gap_on_223=sum(
                    max(v[0] for v in row) - max(row[i][0] for i in pair) for row in b
                )
                / len(b),
                changed_sets=sum(
                    set(r["paths"]["learned"]["probes"])
                    != set(r["paths"]["masked"]["probes"])
                    for r in rows
                ),
            )
        )
    save(
        out / "diagnostic.json",
        dict(
            scope="Post hoc only. Coverage and final choice losses are relative to hindsight seed 223 scores.",
            tables=tables,
        ),
    )
    print(tables)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
