from __future__ import annotations
import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import time, json, hashlib, random, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from typing import Any
import fixtures as f
from r3d_arena import verify_and_score, strip_for_solver
import operators as op
import parent, variant

Row = dict[str, Any]
ROOT = Path("results")
B = 0.50
EDITS = [
    "restart",
    "relax",
    "swarm",
    "block",
    "memory",
    "relax_block",
    "swarm_block",
    "relax_memory",
    "swarm_memory",
]
ALL = ["base", "extra", "long", *EDITS]
SETS = {
    "train": (201000, 12),
    "screen": (202000, 12),
    "confirm": (203000, 20),
    "deploy": (204000, 8),
}


def key(x: object) -> str:
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def files(names: list[str]) -> Row:
    return {k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in names}


def save(n: str, x: Any) -> None:
    path = ROOT / (n + ".json")
    raw = json.dumps(dict(data=x, sha=key(x)), allow_nan=False).encode()
    if path.exists():
        assert key(load(n)) == key(x), n
        return
    path.with_suffix(".tmp").write_bytes(raw)
    path.with_suffix(".tmp").replace(path)


def load(n: str) -> Any:
    r = json.loads((ROOT / (n + ".json")).read_bytes())
    assert key(r["data"]) == r["sha"]
    return r["data"]


def ids(stage: str) -> list[int]:
    s, n = SETS[stage]
    return list(range(s, s + 4 * n))


def make(i: int) -> Row:
    j = (i // 4) % 3
    alt = i >= 203000
    if i % 4 == 0:
        return f._gen_hard_f1_qubo(
            "anon", i, (320 if alt else 260) + 10 * j, 13 + 4 * j
        )
    if i % 4 == 1:
        return f._gen_hard_f2_coloring(
            "anon", i, 160 if alt else 140, 11 if alt else 10, [0.31, 0.34, 0.37][j]
        )
    if i % 4 == 2:
        return f._gen_hard_f3_qmkp(
            "anon", i, 290 if alt else 230, 18 if alt else 14, [0.24, 0.33, 0.42][j]
        )
    return f._gen_hard_f4_alldiff_quad(
        "anon",
        i,
        15 if alt else 12,
        10 if alt else 9,
        11 if alt else 10,
        [0.10, 0.13, 0.16][j],
    )


def features(p: Row) -> list[float]:
    n = p["n_vars"]
    q = p["quad_obj"]
    return [
        n / 300.0,
        sum(p["domains"]) / n / 10.0,
        len(q) / n / 10.0,
        sum(x[2] for x in q) / len(q),
        len(p["neq_edges"]) / n / n * 5,
        len(p["linear_le_constraints"]) / 20.0,
        len(p["alldiff_groups"]) / 20.0,
        sum(abs(x[3]) for x in q) / len(q) / 10.0,
    ]


def run(q: Row, i: int, m: str) -> Row:
    p = strip_for_solver(q)
    seed = i + 999 + {"restart": 500000, "extra": 700000}.get(m, 0)
    t = time.perf_counter()
    b = B * (3 if m == "long" else 1)
    stats: Row = {}
    if m in ("base", "restart", "extra", "long"):
        x = parent.solve(p, b, seed)
    else:
        start = None
        end = t + b * 0.86
        if "swarm" in m or "relax" in m:
            start = op.start(p, seed, end - b * 0.86 * 0.55, "swarm" in m)
            stats["start"] = start
        core_end = end - (0.085 if "block" in m else 0.0)
        x = variant.solve(
            p,
            max(0.06, (core_end - time.perf_counter()) / 0.86),
            seed,
            start,
            "memory" in m,
        )
        if "block" in m:
            stats["before"] = x.copy()
            x = op.exchange(p, x, end, seed)
    elapsed = time.perf_counter() - t
    v = verify_and_score(q, x)
    assert v["valid_format"] and math.isfinite(v["score"]) and elapsed < b + 2
    for a in stats.values():
        assert verify_and_score(q, a)["valid_format"]
    return dict(x=x, v=v, elapsed=elapsed, stats=stats, seed=seed, budget=b)


def batch(i: int) -> int:
    name = f"trial_{i}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return i
    q = make(i)
    order = ALL.copy()
    random.Random(i + 773).shuffle(order)
    outcomes = {m: run(q, i, m) for m in order}
    save(
        name,
        dict(
            i=i, q=key(q), z=features(strip_for_solver(q)), order=order, arms=outcomes
        ),
    )
    return i


def matrix(stage: str) -> None:
    ROOT.mkdir(exist_ok=True)
    save(
        "design",
        dict(
            plan=json.loads(Path("plan.json").read_bytes()),
            src=files(
                [
                    "operators.py",
                    "variant.py",
                    "parent.py",
                    "fixtures.py",
                    "r3d_arena.py",
                    "bench.py",
                    "plan.json",
                ]
            ),
            sets=SETS,
            actions=ALL,
            budget=B,
        ),
    )
    with ProcessPoolExecutor(max_workers=6) as pool:
        for j, i in enumerate(pool.map(batch, ids(stage))):
            if j % 8 == 7:
                print(stage, j + 1, i, flush=True)


if __name__ == "__main__":
    import sys

    for stage in sys.argv[1:]:
        matrix(stage)
