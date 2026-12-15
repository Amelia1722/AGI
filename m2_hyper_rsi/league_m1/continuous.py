from __future__ import annotations
from bench import (
    Row,
    save,
    load,
    key,
    files,
    ROOT,
    features,
    strip_for_solver,
    verify_and_score,
    ProcessPoolExecutor,
    op,
    parent,
    variant,
    run,
    make,
)
from methods import plan, obs, EDITS
from typing import Callable
import random, time, sys

P = ["parent", "relax", "swarm"]
B = 1.5
STAGES = {
    "first": (210000, 32),
    "update": (211000, 32),
    "select": (212000, 32),
    "fresh": (213000, 80),
}


def seq(stage: str) -> list[int]:
    s, n = STAGES[stage]
    return list(range(s, s + n))


def task(i: int) -> Row:
    import fixtures as f

    j = (i // 4) % 3
    alt = (i // 4) % 2
    if i % 4 == 0:
        return f._gen_hard_f1_qubo("anon", i, 270 + alt * 60 + j * 10, 14 + j * 4)
    if i % 4 == 1:
        return f._gen_hard_f2_coloring(
            "anon", i, 140 + 20 * alt, 10 + alt, [0.31, 0.34, 0.37][j]
        )
    if i % 4 == 2:
        return f._gen_hard_f3_qmkp(
            "anon", i, 240 + 50 * alt, 15 + alt * 3, [0.25, 0.33, 0.42][j]
        )
    return f._gen_hard_f4_alldiff_quad(
        "anon", i, 12 + 3 * alt, 9 + alt, 10 + alt, [0.10, 0.13, 0.16][j]
    )


def uninterrupted(
    q: Row, i: int, m: str, selector: Callable[[list[float]], str] | None = None
) -> Row:
    p = strip_for_solver(q)
    seed = i + 999
    t = time.perf_counter()
    if selector is not None:
        m = selector(features(p))
    assert m in P
    before = None
    end = t + B * 0.86
    if m == "parent":
        x = parent.solve(
            p, B if selector is None else (end - time.perf_counter()) / 0.86, seed
        )
    else:
        before = op.start(p, seed, t + 0.1935, m == "swarm")
        x = variant.solve(
            p, max(0.06, (end - time.perf_counter()) / 0.86), seed, before, False
        )
    elapsed = time.perf_counter() - t
    v = verify_and_score(q, x)
    assert v["valid_format"] and elapsed < B + 2
    return dict(x=x, v=v, elapsed=elapsed, recipe=m, before=before)


def old_live(q: Row, i: int, k: str) -> Row:
    model = load("policies")["model"]
    z = features(strip_for_solver(q))
    t = time.perf_counter()
    base = run(q, i, "base")
    a, _ = plan(model, k, z, obs(base))
    first = run(q, i, EDITS[a])
    aa, b = plan(model, k, z, obs(base), obs(first))
    assert a == aa and a != b
    last = run(q, i, EDITS[b])
    return dict(
        actions=[EDITS[a], EDITS[b]],
        parts=[base, first, last],
        v=max([base, first, last], key=obs)["v"],
        elapsed=time.perf_counter() - t,
    )


def batch(i: int) -> int:
    name = f"continuous_{i}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return i
    q = task(i)
    order = P[:]
    live = i in seq("fresh")
    if live:
        order += ["repeat", "winner"]
    if i in seq("fresh")[:32]:
        order += ["gaussian", "flat"]
    random.Random(i + 954).shuffle(order)
    results: Row = {}
    for m in order:
        if m in ("gaussian", "flat"):
            results[m] = old_live(q, i, m)
        elif m == "winner":
            from select2 import pick

            frozen = load("survivor")
            results[m] = uninterrupted(
                q, i, "", lambda z: pick(frozen["model"], frozen["winner"], z)
            )
        else:
            results[m] = uninterrupted(q, i, "parent" if m == "repeat" else m)
    save(
        name,
        dict(i=i, q=key(q), z=features(strip_for_solver(q)), arms=results, order=order),
    )
    return i


if __name__ == "__main__":
    assert set(P[1:]) <= set(load("confirm")["leaders"]["parts"])
    save(
        "continuous_plan",
        files(
            [
                "continuous.py",
                "phase2.json",
                "operators.py",
                "variant.py",
                "bench.py",
                "methods.py",
            ]
        ),
    )
    for stage in sys.argv[1:]:
        if stage == "fresh":
            load("survivor")
        with ProcessPoolExecutor(max_workers=6) as pool:
            for j, i in enumerate(pool.map(batch, seq(stage))):
                if j % 8 == 7:
                    print(stage, j + 1, flush=True)
