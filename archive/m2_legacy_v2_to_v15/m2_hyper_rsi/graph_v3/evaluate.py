"""Run fit before confirm. Only confirm opens the independent-seed table."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any
import sys

sys.path.insert(0, "D:/AI/AGI/m2_hyper_rsi/graph_v2")
from arena import load, save, digest
from search import Rule, Table, ceiling, execute, synthesize, validate, space

FIELDS = ("score", "acc", "overconf", "ece", "brier")
ARMS = ("parent", "fixed", "nearest", "learned", "masked", "score_only")


def dataset(p: Path, seed: int) -> Table:
    rows = load(p / f"symbolic_{seed}.json")
    lookup = {(r["task"], r["idx"]): r for r in rows}
    if len(lookup) != 56 or len(rows) != 56 or any(r["seed"] != seed for r in rows):
        raise ValueError("incomplete grid")
    b = tuple(
        tuple(tuple(float(lookup[t, i][f]) for f in FIELDS) for i in range(7))
        for t in range(8)
    )
    validate(b)
    return b


def fit(p: Path) -> None:
    train = dataset(p, 211)
    table: dict[str, Table] = {"seed211": train}
    rows = load(p / "bank.json")
    table["previous"] = tuple(
        tuple((float(r["score"]),) for r in rows if r["task"] == t) for t in range(8)
    )
    table["causal"] = tuple(
        tuple((float(c["scores"][t]),) for c in load(p / "causal.json"))
        for t in range(8)
    )
    bounds = {name: [ceiling(b, k) for k in (2, 3)] for name, b in table.items()}
    results: list[dict[str, Any]] = []
    for budget in (2, 3):
        for start in range(0, 8, 2):
            support = train[:start] + train[start + 2 :]
            rule, quality = synthesize(support, budget)
            for t in (start, start + 1):
                paths: dict[str, Any] = {"parent": dict(probes=[6], winner=6)}
                for arm, policy in [
                    ("fixed", None),
                    ("nearest", Rule((0,), 1, "improvement")),
                    ("learned", rule),
                    ("masked", rule),
                    ("score_only", Rule((0,), rule.neighbors, rule.utility)),
                ]:
                    paths[arm] = asdict(
                        execute(
                            support,
                            train[t].__getitem__,
                            budget,
                            policy,
                            arm == "masked",
                        )
                    )
                results.append(
                    dict(
                        task=t,
                        budget=budget,
                        fit_ids=[j for j in range(8) if j // 2 != t // 2],
                        rule=asdict(rule),
                        inner_quality=quality,
                        paths=paths,
                    )
                )
    lock = p / "selection.json"
    if lock.exists():
        raise FileExistsError(lock)
    save(
        lock,
        dict(
            rows=results,
            bounds=bounds,
            fields=FIELDS,
            program_count=len(space(len(FIELDS))),
            source=digest((p / "symbolic_211.json").read_bytes()),
            engine=digest(Path(__file__).with_name("search.py").read_bytes()),
        ),
    )
    print("Frozen", digest(lock.read_bytes()), bounds["seed211"])


def confirm(p: Path) -> None:
    plan = load(p / "selection.json")
    if plan["source"] != digest((p / "symbolic_211.json").read_bytes()) or plan[
        "engine"
    ] != digest(Path(__file__).with_name("search.py").read_bytes()):
        raise ValueError("lock")
    test = dataset(p, 223)
    rows = plan["rows"]
    for r in rows:
        if r["task"] in r["fit_ids"] or (r["task"] ^ 1) in r["fit_ids"]:
            raise ValueError("split")
        r["confirmed"] = {
            arm: test[r["task"]][d["winner"]][0] for arm, d in r["paths"].items()
        }
    reports = []
    for budget in (2, 3):
        cases = [r for r in rows if r["budget"] == budget]
        means = {k: mean(c["confirmed"][k] for c in cases) for k in ARMS}
        delta = {
            k: [round(c["confirmed"]["learned"] - c["confirmed"][k], 6) for c in cases]
            for k in ARMS
        }
        stable = {k: (sum(v) - max(v)) / 7 for k, v in delta.items()}
        wins = {k: sum(x > 0 for x in v) for k, v in delta.items()}
        changes = sum(
            c["paths"]["learned"]["probes"] != c["paths"]["masked"]["probes"]
            for c in cases
        )
        picks = sum(
            c["paths"]["learned"]["winner"] != c["paths"]["masked"]["winner"]
            for c in cases
        )
        floor = min(stable[k] for k in ("fixed", "nearest", "masked"))
        reports.append(
            dict(
                budget=budget,
                means=means,
                delta=delta,
                wins=wins,
                changed_probes=changes,
                changed_winners=picks,
                without_best=stable,
                diagnostic_only_positive=changes > 0 and floor > 0,
                confirmation_ceiling=ceiling(test, budget),
            )
        )
        print(budget, means, changes, picks, stable)
    save(
        p / "confirmation.json",
        dict(
            reports=reports,
            rows=rows,
            selection_hash=digest((p / "selection.json").read_bytes()),
            formal_pass=False,
            scope="Train only. Symbolic candidate library previously developed using these tasks. Matched cached execution, separate selection and confirmation seeds. Fixed synthesis engine.",
        ),
    )


if __name__ == "__main__":
    {"fit": fit, "confirm": confirm}[sys.argv[1]](Path(sys.argv[2]))
