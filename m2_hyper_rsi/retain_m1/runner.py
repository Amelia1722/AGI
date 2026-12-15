from __future__ import annotations
import json, time
from pathlib import Path
from policy import Control, End, Row, digest
from r3d_arena import strip_for_solver, verify_and_score
import instrumented

tasks = json.loads(Path("train4_hard.json").read_bytes())["instances"]


def run(i: int, u: Control, seconds: float = 12.0) -> Row:
    t = time.perf_counter()
    try:
        x = instrumented.solve(strip_for_solver(tasks[i]), seconds, u.seed, u)
        if u.limit:
            raise RuntimeError("timeout")
    except End as stop:
        x = stop.x
    dt = time.perf_counter() - t
    v = verify_and_score(tasks[i], x)
    assert v["valid_format"]
    return dict(
        x=x, v=v, t=dt, steps=u.count, log=u.log, task=i, seed=u.seed, mode=u.mode
    )


if __name__ == "__main__":
    for i in range(4):
        r = run(i, Control(17, "base", 1024, [], capture=True))
        print(i, r["v"], r["t"])
