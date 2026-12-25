from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from concurrent.futures import ProcessPoolExecutor
import time, random, hashlib, json
import engine, parent
from fixture import _gen_hard_f2_coloring
from r3d_arena import strip_for_solver, verify_and_score

Row = dict[str, Any]
Decision = Callable[[list[float]], int]
ROOT = Path("results")
TRAIN = list(range(101001, 101121))
TEST = list(range(102001, 102049))
SHIFT = list(range(103001, 103049))
CAP = 2048
BUDGET = 0.76


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save(name: str, obj: Any) -> None:
    p = ROOT / (name + ".json")
    b = json.dumps(dict(data=obj, sha=digest(obj)), allow_nan=False).encode()
    if p.exists():
        assert p.read_bytes() == b
    else:
        p.with_suffix(".tmp").write_bytes(b)
        p.with_suffix(".tmp").replace(p)


def load(name: str) -> Any:
    r = json.loads((ROOT / (name + ".json")).read_bytes())
    assert digest(r["data"]) == r["sha"]
    return r["data"]


def task(s: int) -> Row:
    if s < 4:
        return dict(json.loads(Path("train4_hard.json").read_bytes())["instances"][s])
    n, k = (160, 11) if s in SHIFT else (140, 10)
    return _gen_hard_f2_coloring("anonymous", s, n, k, [0.31, 0.34, 0.37][s % 3])


class Stop(Exception):
    def __init__(self, x: list[int]) -> None:
        self.x = x.copy()


@dataclass
class Log:
    decide: Decision
    fixed: bool
    moves: int = 0
    action: int | None = None
    releases: int = 0
    opportunities: int = 0
    features: list[float] = field(default_factory=list)
    sig: str = ""
    first: list[int] = field(default_factory=list)
    when: int = -1
    branch: int = -1

    def start(self, x: list[int], v: float) -> None:
        self.best(x, v)

    def best(self, x: list[int], v: float) -> None:
        if v <= 1e-9 and not self.first:
            self.first = x.copy()
            self.when = self.moves
            if self.fixed:
                raise Stop(x)

    def choose(self, z: list[float], state: tuple[Any, ...]) -> None:
        self.sig = hashlib.sha256(repr(state).encode()).hexdigest()
        self.features = z
        self.branch = self.moves
        self.action = self.decide(z)
        assert self.action in (0, 1, 2)

    def release(self) -> bool:
        self.opportunities += 1
        yes = self.action == 2 or (self.action == 1 and self.opportunities == 1)
        self.releases += int(yes)
        return yes

    def limit(self, x: list[int]) -> None:
        if self.fixed and self.moves >= CAP:
            raise Stop(x)


def solve(
    q: Row, s: int, decide: Decision, fixed: bool = True, original: bool = False
) -> Row:
    p = strip_for_solver(q)
    log = Log(decide, fixed)
    t = time.perf_counter()
    try:
        x = (
            parent.solve(p, BUDGET, s)
            if original
            else engine.solve(p, 20.0 if fixed else BUDGET, s, log)
        )
        assert not fixed, "timeout"
    except Stop as end:
        x = end.x
    elapsed = time.perf_counter() - t
    assert elapsed < (21.0 if fixed else BUDGET + 2)
    v = verify_and_score(q, x)
    assert v["valid_format"]
    if not original:
        assert bool(log.first) == v["feasible"]
    if log.first:
        first = verify_and_score(q, log.first)
        assert first["feasible"] and first["cost"] >= v["cost"] - 1e-5
    return dict(
        v=v,
        x=x,
        first=log.first,
        when=log.when,
        moves=log.moves,
        wall=elapsed,
        a=log.action,
        z=log.features,
        sig=log.sig,
        branch=log.branch,
        releases=log.releases,
        opportunities=log.opportunities,
    )


def force(a: int) -> Decision:
    return lambda _: a


def fork(s: int) -> int:
    name = f"fork_{s}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return s
    q = task(s)
    order = [0, 1, 2]
    random.Random(7 * s).shuffle(order)
    rs = {str(a): solve(q, s + 299, force(a)) for a in order}
    assert len({digest([r["sig"], r["branch"], r["z"]]) for r in rs.values()}) == 1
    if not rs["0"]["sig"]:
        assert len({digest(r["x"]) for r in rs.values()}) == 1
    save(name, dict(q=digest(q), rs=rs))
    return s


def main() -> None:
    ROOT.mkdir(exist_ok=True)
    save(
        "plan",
        dict(
            train=TRAIN,
            test=TEST,
            shift=SHIFT,
            cap=CAP,
            budget=BUDGET,
            arms=["keep", "once", "repeat"],
            sources={
                p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                for p in [
                    "engine.py",
                    "parent.py",
                    "study.py",
                    "fixture.py",
                    "r3d_arena.py",
                    "prepare.py",
                ]
            },
        ),
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, s in enumerate(pool.map(fork, TRAIN + TEST + SHIFT)):
            if i % 20 == 19:
                print(i + 1, s, flush=True)


if __name__ == "__main__":
    main()
