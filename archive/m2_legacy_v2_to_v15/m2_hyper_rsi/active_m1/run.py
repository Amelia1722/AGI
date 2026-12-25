from __future__ import annotations
from pathlib import Path
from typing import Callable, Any
from concurrent.futures import ProcessPoolExecutor
import time, json, hashlib
from study import (
    Log,
    Row,
    Stop,
    CAP,
    BUDGET,
    ROOT,
    load,
    save,
    digest,
    verify_and_score,
    strip_for_solver,
    engine,
    parent,
    _gen_hard_f2_coloring,
)

PLAN = json.loads(Path("theory.json").read_bytes())
TRAIN, SAME, SHIFT = [
    list(range(PLAN[k][0], PLAN[k][1] + 1)) for k in ("train", "same", "shift")
]
PathLog = list[list[float]]
Start = Callable[[list[float]], tuple[int, int]]
Finish = Callable[[int, PathLog, PathLog], int]


def task(i: int) -> Row:
    if i < 4:
        return dict(json.loads(Path("train4_hard.json").read_bytes())["instances"][i])
    n, k = (160, 11) if i in SHIFT else (140, 10)
    return _gen_hard_f2_coloring("anonymous", i, n, k, [0.31, 0.34, 0.37][i % 3])


class Probe(Log):
    def __init__(
        self, start: Start, finish: Finish, fixed: bool, observe: bool
    ) -> None:
        super().__init__(lambda _: 0, fixed)
        self.start_rule = start
        self.finish_rule = finish
        self.h = self.side = 0
        self.path: PathLog = []
        self.left: PathLog = []
        self.collecting = False
        self.observe = observe
        self.committed = -1
        self.done = False

    def choose(self, z: list[float], state: tuple[Any, ...]) -> None:
        super().choose(z, state)
        h, a = self.start_rule(z)
        if self.fixed and self.moves + 2 * h > CAP:
            h = 0
        self.h = h
        self.action = 0 if h else a
        self.collecting = bool(h or self.observe)
        if not h:
            self.committed = a

    def release(self) -> bool:
        yes = self.action == 1 and not self.releases
        self.releases += int(yes)
        return yes

    def note(
        self, best: float, v: float, stall: int, conf: list[int], idx: int
    ) -> None:
        self.path.append([best, v, stall, sum(c > 0 for c in conf), idx])
        if not self.h and len(self.path) == 128:
            self.collecting = False

    def switch(self) -> None:
        self.left = self.path
        self.path = []
        self.side = 1

    def select(self) -> int:
        self.committed = self.finish_rule(self.h, self.left, self.path)
        self.done = True
        self.action = self.committed
        return self.committed

    def best(self, x: list[int], v: float) -> None:
        if v <= 1e-9 and not self.first:
            self.collecting = False
            if self.h and not self.done:
                self.committed = self.side
        super().best(x, v)


def solve(
    q: Row,
    i: int,
    start: Start,
    finish: Finish,
    fixed: bool = True,
    observe: bool = False,
    original: bool = False,
) -> Row:
    p = strip_for_solver(q)
    u = Probe(start, finish, fixed, observe)
    t = time.perf_counter()
    try:
        x = (
            parent.solve(p, BUDGET, i + 299)
            if original
            else engine.solve(p, 20.0 if fixed else BUDGET, i + 299, u)
        )
        assert not fixed
    except Stop as stop:
        x = stop.x
    dt = time.perf_counter() - t
    v = verify_and_score(q, x)
    assert v["valid_format"] and dt < (21 if fixed else BUDGET + 2)
    if not original:
        assert bool(u.first) == v["feasible"]
    if fixed:
        assert u.moves <= CAP and (u.first or u.moves == CAP)
    return dict(
        x=x,
        first=u.first,
        v=v,
        seconds=dt,
        when=u.when,
        moves=u.moves,
        z=u.features,
        sig=u.sig,
        branch=u.branch,
        h=u.h,
        a=u.committed,
        side=u.side,
        done=u.done,
        path=u.path,
        left=u.left,
        releases=u.releases,
    )


def constant(h: int, a: int) -> Start:
    return lambda z: (h, a)


def force(a: int) -> Finish:
    return lambda h, l, r: a


def pair(i: int) -> int:
    name = f"pair_{i}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return i
    q = task(i)
    l, r = [solve(q, i, constant(0, a), force(a), observe=True) for a in range(2)]
    for k in ("z", "sig", "branch"):
        assert l[k] == r[k]
    if not l["sig"]:
        assert r["x"] == l["x"]
    save(name, dict(i=i, q=digest(q), l=l, r=r))
    return i


def source() -> Row:
    return {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in [
            "study.py",
            "run.py",
            "template.py",
            "build.py",
            "engine.py",
            "fixture.py",
            "parent.py",
            "r3d_arena.py",
            "theory.json",
        ]
    }


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    save("design", dict(plan=PLAN, src=source()))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate(pool.map(pair, TRAIN + SAME + SHIFT)):
            if j % 40 == 39:
                print(j + 1, flush=True)
