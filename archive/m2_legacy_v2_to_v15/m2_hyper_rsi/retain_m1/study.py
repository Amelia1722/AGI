from __future__ import annotations
from pathlib import Path
from typing import Any
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from itertools import count
from types import SimpleNamespace
from unittest.mock import patch
import json, random, hashlib
from runner import tasks, run, strip_for_solver, instrumented
from policy import Control, Row, digest, ACTIONS
import parent

ROOT = Path("results")
MODES = ["base", "uniform", "cut", "online", "learn", "full"]
TRAIN = [41, 43, 47]
TEST = [401, 409, 419, 421, 431, 433]


def save(name: str, obj: Any) -> None:
    p = ROOT / (name + ".json")
    with p.open("x", encoding="utf-8") as f:
        json.dump(dict(payload=obj, sha=digest(obj)), f, allow_nan=False)


def load(name: str) -> Any:
    r = json.loads((ROOT / (name + ".json")).read_bytes())
    assert digest(r["payload"]) == r["sha"]
    return r["payload"]


def neutral(i: int) -> Row:
    x = strip_for_solver(tasks[i])

    def clock() -> Any:
        return SimpleNamespace(perf_counter=count().__next__)

    with patch.object(parent, "time", clock()):
        a = parent.solve(x, 300.0, 17)
    u = Control(17, "base", 0, [])
    with patch.object(instrumented, "time", clock()):
        b = instrumented.solve(x, 300.0, 17, u)
    assert a == b
    return dict(i=i, assignment=digest(a), steps=u.count)


def branch(info: tuple[int, int, int]) -> Row:
    i, s, j = info
    rows = [
        run(i, Control(s, "fork", 64 * (j + 1), [], a, True, [0] * j)) for a in ACTIONS
    ]
    assert len({tuple(p["sig"] for p in r["log"]) for r in rows}) == 1
    starts = [r["log"][-1] for r in rows]
    g = [p["gain"] for p in starts]
    scale = max(g) - min(g)
    adv = [(x - mean(g)) / (scale + 0.001) for x in g]
    return dict(i=i, s=s, j=j, z=starts[0]["z"], adv=adv, g=g, rows=rows)


def evaluate(pair: tuple[int, int]) -> str:
    i, s = pair
    data = load("model")
    arms = MODES[:]
    random.Random(100 * i + s).shuffle(arms)
    for m in arms:
        name = f"eval_{s}_{i}_{m}"
        if (ROOT / (name + ".json")).exists():
            load(name)
            continue
        r = run(i, Control(s, m, 1024, data), 30.0)
        save(name, r)
    return str(pair)


def sources() -> dict[str, str]:
    return {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (
            "runner.py",
            "policy.py",
            "study.py",
            "parent.py",
            "instrumented.py",
            "train4_hard.json",
            "r3d_arena.py",
            "build.py",
        )
    }


def main() -> None:
    ROOT.mkdir(exist_ok=True)
    if not (ROOT / "plan.json").exists():
        save(
            "plan",
            dict(
                train=TRAIN,
                test=TEST,
                modes=MODES,
                sources=sources(),
                steps=1024,
                window=64,
                gate="full vs each rival: mean >1, at least 5/6 wins, worst task mean >= -1, feasible count maintained",
                screen_only=True,
            ),
        )
    assert sources() == load("plan")["sources"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        if not (ROOT / "neutral.json").exists():
            checks = list(pool.map(neutral, range(4)))
            print(checks, flush=True)
            save("neutral", checks)
        data = []
        args = [(i, s, j) for s in TRAIN for j in (0, 4, 10) for i in (2, 3, 0, 1)]
        missing = [a for a in args if not (ROOT / ("fork_%s_%s_%s.json" % a)).exists()]
        for arg, r in zip(missing, pool.map(branch, missing), strict=True):
            save("fork_%s_%s_%s" % arg, r)
            print(arg, flush=True)
        for a in args:
            r = load("fork_%s_%s_%s" % a)
            data.append(dict(z=r["z"], adv=r["adv"]))
        if not (ROOT / "model.json").exists():
            save("model", data)
        assert data == load("model")
        for name in pool.map(evaluate, [(i, s) for s in TEST for i in (2, 3, 0, 1)]):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
