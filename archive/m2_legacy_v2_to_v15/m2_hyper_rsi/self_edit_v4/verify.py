from __future__ import annotations
import math
import sys
import itertools
from pathlib import Path
from typing import Any
from statistics import mean
from bridge import Train, load, save, sha
from vm import Program, validate


def compare(x: list[float], y: list[float]) -> dict[str, Any]:
    diff = [a - b for a, b in zip(x, y, strict=True)]
    target = abs(sum(diff))
    exceed = sum(
        abs(sum(v * s for v, s in zip(diff, sign))) >= target - 1e-10
        for sign in itertools.product((-1, 1), repeat=len(diff))
    )
    return dict(
        delta=mean(diff),
        wins=sum(v > 0 for v in diff),
        ties=diff.count(0.0),
        paired_sign_flip_p=exceed / (2 ** len(diff)),
        paired_differences=diff,
    )


def table(values: list[list[float]]) -> dict[str, Any]:
    return dict(
        mean=list(map(mean, values)),
        against_fixed=compare(values[2], values[1]),
        against_random=compare(values[2], values[0]),
    )


def scalar(code: Program, v: list[float]) -> float:
    validate(code)
    for op, a, b in code:
        x, y = v[a], v[b]
        val = (
            x + y,
            x - y,
            x * y,
            min(x, y),
            max(x, y),
            x / (1 + abs(y)),
            0.5 * (x + y),
            abs(x - y),
        )[op]
        v.append(max(-6.0, min(6.0, val)))
    return v[-1]


def verify_scores(d: str, out: Path) -> float:
    t = Train(d)
    rows = load(out / (d + ".json"))
    folds = load(out / ("frozen.json" if d == "sym" else "transfer.json"))[
        "source" if d == "sym" else "transfer"
    ]["folds"]
    errors = []
    for f in folds:
        for item in f["stats"].values():
            code = item["example"]
            for i, row in enumerate(rows):
                if d == "sym":
                    pred = [
                        [
                            p
                            * math.exp(
                                scalar(
                                    code,
                                    [
                                        p,
                                        max(y),
                                        min(y),
                                        p - max(y),
                                        p * p,
                                        1 - p,
                                        0.0,
                                        1.0,
                                    ],
                                )
                            )
                            for p in y
                        ]
                        for y in row["pred"]
                    ]
                else:
                    pred = [
                        [
                            m,
                            s
                            * math.exp(
                                scalar(
                                    code, [m, s, abs(m), m * s, s * s, 1 - s, 0.0, 1.0]
                                )
                            ),
                        ]
                        for m, s in row["pred"]
                    ]
                score = t.judge(t.worlds[i], pred)["score"]
                errors.append(abs(score - item["example_scores"][i]))
    if max(errors) > 0.002:
        raise ValueError(max(errors))
    return float(max(errors))


def summarize(out: Path) -> None:
    src = load(out / "lineages.json")
    target = load(out / "cohort_transfer.json")
    desc = load(out / "descendants.json")
    if (
        target["sha"] != sha((out / "lineages.json").read_bytes())
        or desc["lineages"] != target["sha"]
    ):
        raise ValueError("lineage mismatch")
    for f, h in src["hashes"].items():
        if (
            sha(
                Path(__file__)
                .with_name("cohort.py" if f == "cohort" else f)
                .read_bytes()
            )
            != h
        ):
            raise ValueError(f)
    result: dict[str, Any] = dict(
        arms=src["arms"],
        formal_pass=False,
        external_api_calls=0,
        scope="Exploratory Train only. 12 independent search seeds conditional on same 8 worlds. 2 x 4 splits, 64 starts. Sign flips are paired seed-level diagnostics only. Child comparison post hoc. No model training. No sealed results.",
    )
    for name, a in [("source", src["source"]), ("target", target["result"])]:
        result[name] = {
            k: table(
                [
                    [mean(f[k][i][b] for f in a["folds"]) for i in range(12)]
                    for b in range(3)
                ]
            )
            for k in ["auc", "final", "blind", "changed", "regression"]
        }
    result["descendants"] = {
        k: table(
            [
                [
                    mean(mean(r[k][b]) for r in desc["records"] if r["idx"] == i)
                    for i in range(12)
                ]
                for b in range(3)
            ]
        )
        for k in ["child_auc", "child_final", "worst"]
    }
    result["descendants"]["parent_auc"] = mean(r["parent_auc"] for r in desc["records"])
    changes = 0
    for row in src["rows"]:
        prev = row["programs"][0]
        for epoch in row["trace"]:
            if epoch["writers"][1] != prev or epoch["writers"][0] != row["programs"][0]:
                raise ValueError("writer mismatch")
            current = epoch["selected"][1]
            count = sum(a != b for a, b in zip(prev, current))
            if count > 1:
                raise ValueError("edit width")
            changes += count
            prev = current
    result["accepted_self_edits"] = changes
    live = load(out / "live.json")
    if len(live) != 32:
        raise ValueError("live missing")
    result["live"] = {
        k: [r["score"] for r in sorted(live, key=lambda x: x["idx"]) if r["arm"] == k]
        for k in ["parent", "random_editor", "fixed_outer", "self_outer"]
    }
    result["live_means"] = {k: mean(v) for k, v in result["live"].items()}
    result["max_error"] = {d: verify_scores(d, out) for d in ("sym", "causal")}
    save(out / "summary.json", result)
    for n, k in [("source", "auc"), ("target", "auc"), ("descendants", "child_auc")]:
        x = result[n][k]
        print(
            n,
            x["mean"],
            [
                (x[m]["wins"], x[m]["paired_sign_flip_p"])
                for m in ("against_fixed", "against_random")
            ],
        )
    print(changes, result["live_means"], result["max_error"])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
