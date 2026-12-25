from __future__ import annotations
from study import (
    TEST,
    ROOT,
    load,
    save,
    run,
    Control,
    parent,
    tasks,
    strip_for_solver,
    ProcessPoolExecutor,
)
from r3d_arena import verify_and_score
import random, time


def wall(arg: tuple[int, int]) -> int:
    s, i = arg
    modes = ["original", "uniform", "full", "base"]
    random.Random(31 * s + i).shuffle(modes)
    data = load("model")
    for m in modes:
        name = f"wall_{s}_{i}_{m}"
        if (ROOT / (name + ".json")).exists():
            load(name)
            continue
        if m == "original":
            start = time.perf_counter()
            x = parent.solve(strip_for_solver(tasks[i]), 2.0, s)
            dt = time.perf_counter() - start
            save(
                name,
                dict(
                    x=x, v=verify_and_score(tasks[i], x), t=dt, mode=m, seed=s, task=i
                ),
            )
        else:
            save(name, run(i, Control(s, m, 0, data), 2.0))
    return i


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(wall, [(s, i) for s in TEST[-3:] for i in range(4)])))
