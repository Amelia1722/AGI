"""Train-screened M1 candidate. Input is an R3-D strip_for_solver dictionary."""

from __future__ import annotations
import json, hashlib, time, os
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
import parent, operators, variant
import numpy as np

Row = dict[str, Any]


def read_weights() -> Row:
    root = Path(__file__).resolve().parent
    w = json.loads((root / "results/routing_weights.json").read_bytes())
    data = w["data"]
    if (
        hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        != w["sha"]
    ):
        raise ValueError("weights hash")
    for file, h in data["sources"].items():
        if (
            file not in {"operators.py", "parent.py", "variant.py"}
            or hashlib.sha256((root / file).read_bytes()).hexdigest() != h
        ):
            raise ValueError("solver hash")
    return dict(data["model"])


MODEL = read_weights()


def choose(p: Row) -> str:
    n = p["n_vars"]
    q = p["quad_obj"]
    if not n or not q or len(set(p["domains"])) != 1:
        return "parent"
    if max(p["domains"]) == 2:
        if (
            p["neq_edges"]
            or p["alldiff_groups"]
            or any(c["rhs"] <= 0 for c in p["linear_le_constraints"])
        ):
            return "parent"
    elif p["linear_le_constraints"] or any(t[2] != 1 for t in q):
        return "parent"
    z = np.array(
        [
            n / 300.0,
            sum(p["domains"]) / n / 10.0,
            len(q) / n / 10.0,
            sum(x[2] for x in q) / len(q),
            len(p["neq_edges"]) / n / n * 5,
            len(p["linear_le_constraints"]) / 20.0,
            len(p["alldiff_groups"]) / 20.0,
            sum(abs(x[3]) for x in q) / len(q) / 10.0,
        ]
    )
    dist = np.mean(((np.asarray(MODEL["z"]) - z) / MODEL["sd"]) ** 2, axis=1)
    w = np.exp(-2 * (dist - dist.min()))
    w /= w.sum()
    return ("parent", "relax", "swarm")[int(np.argmax(w @ np.asarray(MODEL["g"])))]


def solve(problem: Row, time_budget_sec: float = 1.5, seed: int = 0) -> list[int]:
    start = time.perf_counter()
    if time_budget_sec != 1.5:
        return list(parent.solve(problem, time_budget_sec, seed))
    deadline = start + 0.86 * time_budget_sec
    action = choose(problem)
    if action == "parent":
        return list(
            parent.solve(problem, (deadline - time.perf_counter()) / 0.86, seed)
        )
    init = operators.start(problem, seed, start + 0.1935, action == "swarm")
    return list(
        variant.solve(
            problem,
            max(0.06, (deadline - time.perf_counter()) / 0.86),
            seed,
            init,
            False,
        )
    )


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            solve(
                json.loads(Path(sys.argv[1]).read_bytes()),
                1.5,
                int(sys.argv[2]) if len(sys.argv) > 2 else 0,
            )
        )
    )
