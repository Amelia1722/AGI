from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import random, json, time, hashlib
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from fixture import _gen_hard_f2_coloring
from r3d_arena import strip_for_solver, verify_and_score
import parent, engine

Row = dict[str, Any]
ROOT = Path("results")
TRAIN = list(range(91001, 91013))
CHECK = list(range(92001, 92013))
TEST = list(range(93001, 93025))
SHIFT = list(range(94001, 94013))
ATOMS = ["brief", "long", "release", "scatter", "restart", "revert", "refresh"]
BUDGET = 0.76


def key(x: object) -> str:
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save(name: str, x: Any) -> None:
    with (ROOT / (name + ".json")).open("x", encoding="utf-8") as f:
        json.dump(dict(data=x, sha=key(x)), f, allow_nan=False)


def load(name: str) -> Any:
    r = json.loads((ROOT / (name + ".json")).read_bytes())
    assert key(r["data"]) == r["sha"]
    return r["data"]


def task(s: int) -> Row:
    if s < 4:
        return dict(json.loads(Path("train4_hard.json").read_bytes())["instances"][s])
    shift = s in SHIFT
    n, k = (160, 11) if shift else (140, 10)
    return _gen_hard_f2_coloring("anonymous", s, n, k, [0.31, 0.34, 0.37][s % 3])


@dataclass
class Trace:
    program: list[str]
    moves: int = 0
    events: list[tuple[int, int, str, float]] = field(default_factory=list)
    first: list[int] = field(default_factory=list)
    stamp: float = 0.0
    index: int = 0

    def record(self, x: list[int], t: float) -> None:
        if not self.first:
            self.first = x.copy()
            self.stamp = t
            self.index = self.moves


def run(q: Row, s: int, program: list[str], budget: float) -> Row:
    p = strip_for_solver(q)
    tr = Trace(program)
    t = time.perf_counter()
    if program == ["original"]:
        x = parent.solve(p, budget, s)
    else:
        x = engine.solve(p, budget, s, tr)
    dt = time.perf_counter() - t
    v = verify_and_score(q, x)
    first = verify_and_score(q, tr.first) if tr.first else None
    assert v["valid_format"] and dt < budget + 2
    if program != ["original"]:
        assert bool(first) == v["feasible"]
    if first:
        assert first["feasible"] and v["cost"] <= first["cost"] + 1e-5
    return dict(
        program=program,
        seed=s,
        first=first,
        initial=tr.first,
        hit=tr.stamp - t if first else None,
        index=tr.index,
        events=tr.events,
        steps=tr.moves,
        wall=dt,
        v=v,
        x=x,
    )


def batch(args: tuple[str, int, dict[str, list[str]]]) -> str:
    stage, s, arms = args
    name = f"{stage}_{s}"
    q = task(s)
    if (ROOT / (name + ".json")).exists():
        r = load(name)
        assert r["digest"] == key(q) and r["arms"] == arms
        return name
    order = list(arms)
    random.Random(s * 31).shuffle(order)
    data = {m: run(q, s + 733, arms[m], BUDGET) for m in order}
    save(name, dict(data=data, digest=key(q), arms=arms, order=order))
    return name


def group(
    stage: str, seeds: list[int], arms: dict[str, list[str]]
) -> dict[str, list[Row]]:
    with ProcessPoolExecutor(max_workers=4) as pool:
        names = list(pool.map(batch, [(stage, s, arms) for s in seeds]))
    return {m: [load(n)["data"][m] for n in names] for m in arms}


def credit(rs: list[Row]) -> tuple[int, float, float]:
    return (
        sum(r["v"]["feasible"] for r in rs),
        -float(mean(r["hit"] if r["first"] else BUDGET for r in rs)),
        float(mean(r["v"]["score"] for r in rs)),
    )


def select(data: dict[str, list[Row]]) -> tuple[str, str]:
    return max(data, key=lambda m: credit(data[m])), max(
        data, key=lambda m: mean(r["v"]["score"] for r in data[m])
    )


def show(stage: str, d: dict[str, list[Row]]) -> None:
    print(
        stage,
        [(m, tuple(round(x, 3) for x in credit(v))) for m, v in d.items()],
        flush=True,
    )


def main() -> None:
    ROOT.mkdir(exist_ok=True)
    manifest = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            [
                "engine.py",
                "parent.py",
                "r3d_arena.py",
                "fixture.py",
                "study.py",
                "train4_hard.json",
            ],
        )
    }
    if not (ROOT / "plan.json").exists():
        save(
            "plan",
            dict(
                manifest=manifest,
                train=TRAIN,
                check=CHECK,
                test=TEST,
                shift=SHIFT,
                budget=BUDGET,
                gate="g2 higher feasibility and mean score vs original, neutral, score and g1 on test and shift, no retained feasibility loss; no promotion on ties",
                atoms=ATOMS,
            ),
        )
    assert manifest == load("plan")["manifest"]
    one = {"base": [], **{m: [m] for m in ATOMS}}
    dev = group("train", TRAIN, one)
    show("train", dev)
    a, b = select(dev)
    root = one[a]
    two = {"base": [], "g1": root, "score1": one[b]}
    for m in ATOMS:
        if m not in root and not {"brief", "long"} <= set(root + [m]):
            two["add_" + m] = root + [m]
    test = group("check", CHECK, two)
    show("check", test)
    c, d = select(test)
    arms = dict(original=["original"], base=[], g1=root, g2=two[c], score=two[d])
    if not (ROOT / "inherit.json").exists():
        save("inherit", dict(arms=arms, chosen=[a, b, c, d]))
    assert load("inherit")["arms"] == arms
    print(arms, flush=True)
    for stage, seeds in [("test", TEST), ("shift", SHIFT), ("retain", list(range(4)))]:
        show(stage, group(stage, seeds, arms))


if __name__ == "__main__":
    main()
