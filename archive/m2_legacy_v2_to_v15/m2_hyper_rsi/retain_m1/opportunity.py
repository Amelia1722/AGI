from __future__ import annotations
from study import (
    load,
    save,
    ROOT,
    TEST,
    Control,
    run,
    Row,
    ProcessPoolExecutor,
    ACTIONS,
)
from statistics import mean
import math


def probe(arg: tuple[int, int, int]) -> str:
    s, i, j = arg
    name = f"opportunity_{s}_{i}_{j}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return name
    real = load(f"eval_{s}_{i}_full")
    seq = [r["a"] for r in real["log"]]
    rows = [
        run(i, Control(s, "fork", 64 * (j + 1), [], a, True, seq[:j]), 30.0)
        for a in ACTIONS
    ]
    assert len({tuple(x["sig"] for x in r["log"]) for r in rows}) == 1
    state = real["log"][j]
    for r in rows:
        assert r["log"][-1]["point"] == state["point"]
    g = [r["log"][-1]["gain"] for r in rows]
    assert g[seq[j]] == state["gain"]
    scores: list[float] = [r["v"]["score"] for r in rows]
    top = state["allowed"][:2]
    w = [0.1 + math.exp(3 * v) for v in state["values"]]

    def expectation(ids: list[int]) -> float:
        return sum(w[a] * scores[a] for a in ids) / sum(w[a] for a in ids)

    save(
        name,
        dict(
            rows=rows,
            scores=scores,
            choice=seq[j],
            positive=max(g) > 0,
            hit=g[seq[j]] > 0,
            cut_has=max(g[a] for a in top) > 0,
            distinct=len(set(scores)) > 1,
            best=max(scores),
            actual=scores[seq[j]],
            expected=expectation(list(ACTIONS)),
            cut=expectation(top),
            uniform=mean(scores),
        ),
    )
    return name


if __name__ == "__main__":
    args = [(s, i, j) for s in TEST[:3] for j in (0, 4) for i in (2, 3, 0, 1)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in pool.map(probe, args):
            print(name, flush=True)

