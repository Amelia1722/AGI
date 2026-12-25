from __future__ import annotations
import math
from typing import Any
import numpy as np
from collect import OUT, IDS, generate, run, check, HERE
from induce import validate
from runner import load, sha, freeze

Row = dict[str, Any]
ARMS = list(IDS)[1:]
FIT = [732413, 732437, 732449, 732461]
TEST = [732503, 732509, 732521, 732533, 732541, 732553]


def features(e: Row) -> list[float]:
    v = validate(e)
    return [
        math.log1p(v.violations),
        math.log1p(v.violation_mag),
        math.asinh(v.cost),
        v.score,
    ]


def grid(
    stage: str, seeds: list[int], codes: dict[str, str]
) -> dict[tuple[int, int, str], Row]:
    from arena import digest

    rows = load(OUT / (stage + ".json"))
    g = {(r["seed"], r["task"], r["arm"]): r for r in rows}
    check(len(g) == len(rows) == len(seeds) * 4 * len(codes), "coverage")
    for s in seeds:
        for t in range(4):
            for a, c in codes.items():
                r = g[s, t, a]
                check(r["hash"] == digest(c.encode()) and r["rep"] == 0, "code")
                validate(r["evidence"])
    return {k: r["evidence"] for k, r in g.items()}


def fit(g: dict[tuple[int, int, str], Row], omit: int = -1) -> Row:
    keys = [(s, t) for s in FIT for t in range(4) if t != omit]
    x = np.asarray([features(g[s, t, "first"]) for s, t in keys])
    y = np.asarray(
        [
            [max(0.0, g[s, t, a]["score"] - g[s, t, "first"]["score"]) for a in ARMS]
            for s, t in keys
        ]
    )
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(min=1e-6)
    z = (x - mu) / sd
    weights = np.linalg.solve(
        z.T @ z + 4 * np.eye(z.shape[1]), z.T @ (y - y.mean(axis=0))
    )
    return dict(
        mu=mu.tolist(),
        sd=sd.tolist(),
        weights=weights.tolist(),
        bias=y.mean(axis=0).tolist(),
        fixed=ARMS[int(np.argmax(y.mean(axis=0)))],
    )


def choose(model: Row, e: Row, mask: int = -1) -> str:
    z = (np.array(features(e)) - model["mu"]) / model["sd"]
    if mask >= 0:
        z[mask] = 0
    return ARMS[int(np.argmax(z @ model["weights"] + model["bias"]))]


def plan() -> tuple[dict[str, str], dict[str, str]]:
    a, b = generate(False), generate(True)
    freeze(
        OUT,
        "protocol",
        dict(
            fit=FIT,
            test=TEST,
            arms=IDS,
            training=a,
            transfer=b,
            locked={k: sha(HERE / k) for k in ["collect.py", "learn.py"]},
            rule="Fixed first plus one follow-up per task. Keep higher score. Ridge lambda 4 predicts positive marginal gains from first only. Transfer mean > all of archive, best fixed from fit, uniform expectation by 1. Each task >= -1 relative to each control, feasible count no lower, beat each in >=5/6 seed averages. Train only. No tuning.",
        ),
    )
    return a, b


def main() -> None:
    a, b = plan()
    run("fit", FIT, a)
    g = grid("fit", FIT, a)
    model = fit(g)
    freeze(OUT, "model", dict(fit=sha(OUT / "fit.json"), model=model))
    first = {"first": b["first"]}
    run("anchor", TEST, first)
    q = grid("anchor", TEST, first)
    picks = [
        dict(seed=s, task=t, arm=choose(model, q[s, t, "first"]))
        for s in TEST
        for t in range(4)
    ]
    freeze(
        OUT,
        "picks",
        dict(
            model=sha(OUT / "model.json"), anchor=sha(OUT / "anchor.json"), picks=picks
        ),
    )
    run("follow", TEST, {n: b[n] for n in ARMS})
    grid("follow", TEST, {n: b[n] for n in ARMS})


if __name__ == "__main__":
    main()
