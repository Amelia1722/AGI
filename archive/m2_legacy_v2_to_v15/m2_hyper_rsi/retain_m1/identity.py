from __future__ import annotations
from typing import Any
import sys
from types import SimpleNamespace
from unittest.mock import patch
from study import (
    parent,
    instrumented,
    strip_for_solver,
    Control,
    tasks,
    digest,
    save,
    ROOT,
    load,
    Row,
)


class Clock:
    def __init__(self) -> None:
        self.t = 0

    def tick(self) -> float:
        if sys._getframe(1).f_code.co_name == "run_tabu":
            self.t += 1
        return float(self.t)


def test_hook(i: int) -> Row:
    p = strip_for_solver(tasks[i])
    u = Control(79, "base", 0, [])
    with patch.object(parent, "time", SimpleNamespace(perf_counter=Clock().tick)):
        x = parent.solve(p, 18.0, 79)
    with patch.object(instrumented, "time", SimpleNamespace(perf_counter=Clock().tick)):
        y = instrumented.solve(p, 18.0, 79, u)
    assert x == y and u.count > 0
    return dict(i=i, steps=u.count, hash=digest(x))


if __name__ == "__main__":
    result = [test_hook(i) for i in range(4)]
    print(result)
    save("active_check", result)
