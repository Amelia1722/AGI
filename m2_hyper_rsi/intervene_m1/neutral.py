from study import *
import sys
from types import SimpleNamespace
from unittest.mock import patch


class Clock:
    def __init__(self) -> None:
        self.t = 0

    def tick(self) -> int:
        if sys._getframe(1).f_code.co_name == "run_tabu":
            self.t += 1
        return self.t


def neutral() -> None:
    for i in [0, 1, 2, 3, 100901]:
        p = strip_for_solver(task(i))
        u = Log(force(0), False)
        with patch.object(parent, "time", SimpleNamespace(perf_counter=Clock().tick)):
            x = parent.solve(p, 42.0, 4)
        with patch.object(engine, "time", SimpleNamespace(perf_counter=Clock().tick)):
            y = engine.solve(p, 42.0, 4, u)
        assert x == y and u.moves > 0
        print(i, u.moves, u.opportunities)


if __name__ == "__main__":
    neutral()
