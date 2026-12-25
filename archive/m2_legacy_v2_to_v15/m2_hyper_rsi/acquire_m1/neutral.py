from study import *
import sys
from unittest.mock import patch
from types import SimpleNamespace


class Clock:
    def __init__(self) -> None:
        self.t = 0

    def tick(self) -> int:
        if sys._getframe(1).f_code.co_name == "run_tabu":
            self.t += 1
        return self.t


def check() -> None:
    for s in [0, 1, 2, 3, 91555]:
        p = strip_for_solver(task(s))
        tr = Trace([])
        with patch.object(parent, "time", SimpleNamespace(perf_counter=Clock().tick)):
            x = parent.solve(p, 18.0, 53)
        with patch.object(engine, "time", SimpleNamespace(perf_counter=Clock().tick)):
            y = engine.solve(p, 18.0, 53, tr)
        print(s, tr.moves, x == y, flush=True)
        assert x == y and tr.moves > 0


if __name__ == "__main__":
    check()
