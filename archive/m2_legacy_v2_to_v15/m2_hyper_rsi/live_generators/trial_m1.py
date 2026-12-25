"""Live Train-only edits of the M1 repair path. No model or network calls."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import sys
import time
import ast
import random
from statistics import mean

ROOT = Path("D:/AI/AGI")
sys.path.insert(0, str(ROOT / "m2_hyper_rsi/graph_v2"))
from arena import Arena, load, save, digest  # noqa: E402

ARMS = ("neighborhood", "expression", "flat", "feedback")
FIT = (1319, 1327)
TEST = (1423, 1427, 1429)
Row = dict[str, Any]


@dataclass(frozen=True)
class Edit:
    sample: int = 0
    tenure: int = 0
    weight: int = 0


def render(base: str, g: Edit) -> str:
    if g == Edit():
        return base
    if (
        g.sample not in (0, 1, 3, 6, 12)
        or g.tenure not in (0, 1, 2, 3)
        or g.weight not in (0, 1, 2, 3)
    ):
        raise ValueError("grammar")
    code = "\n".join(line for line in base.splitlines() if line.strip()) + "\n"
    if g.sample:
        old = "                scan = rng.sample(ci, 150) if len(ci) > 150 else ci"
        insert = (
            f"""                bad = [c for c,(rhs,_) in enumerate(le_meta) if le_lhs[c] > rhs]
                if bad:
                    focus = {{i for c in rng.sample(bad,min(len(bad),{g.sample})) for i,_ in le_terms[c] if domains[i]>1}}
                    scan = sorted(focus) if focus and rng.random()<0.9 else ci
                else:
    """
            + old
        )
        if code.count(old) != 1:
            raise ValueError("site")
        code = code.replace(old, insert)
    if g.tenure:
        old = "max(3, int(0.6 * min(cur_viol, 50))) + rng.randint(1, 9)"
        expr = (
            "",
            "rng.randint(1, 4)",
            "1 + rng.randrange(1 + int(min(cur_viol, 12)))",
            "max(2, int(len(scan)**0.5)) + rng.randint(0, 3)",
        )[g.tenure]
        if code.count(old) != 1:
            raise ValueError("tenure")
        code = code.replace(old, expr)
    if g.weight:
        old = "(dw[v], dv[v]) if best_viol > 0.0"
        expr = (
            "",
            "dv[v], dw[v]",
            "dw[v]+rng.random()*0.75, dv[v]",
            "dw[v]+dv[v]/(1+stag), dc[v]",
        )[g.weight]
        if code.count(old) != 1:
            raise ValueError("rank")
        code = code.replace(old, "(" + expr + ") if best_viol > 0.0")
    ast.parse(code)
    if len(code.splitlines()) > 550:
        raise ValueError("length")
    return code


def next_edit(arm: str, h: list[tuple[Edit, float]]) -> Edit:
    k = len(h)
    if arm == "neighborhood":
        return Edit((1, 3, 6, 12)[k])
    if arm == "expression":
        return (Edit(0, 1), Edit(0, 2, 1), Edit(0, 3, 2), Edit(0, 1, 3))[k]
    if arm not in ("flat", "feedback"):
        raise ValueError("arm")
    fixed = (Edit(1), Edit(0, 1), Edit(3, 2, 1), Edit(6, 3, 2))
    if arm == "flat" or k < 2:
        return fixed[k]
    # Retain the component of the current best, synthesize missing components.
    parent = max(h, key=lambda x: x[1])[0]
    return Edit(
        parent.sample or (3 if k == 2 else 6),
        parent.tenure or (2 if k == 2 else 3),
        k - 1,
    )


def evaluate(a: Arena, code: str, t: int, seed: int, sec: float) -> Row:
    from r3e_evolve_retry1 import _eval_r3e_instance

    start = time.monotonic()
    r = _eval_r3e_instance(
        code, a.tasks[t], time_budget_sec=sec, seed=seed, hard_timeout_sec=sec + 4.5
    )
    if not r["ok"]:
        raise RuntimeError(str(r)[:600])
    j = r["judge"]
    return dict(
        task=t,
        seed=seed,
        budget=sec,
        code=digest(code.encode()),
        score=j["score"],
        violations=j["violations"],
        feasible=j["feasible"],
        cost=j["cost"],
        wall_ms=r["wall_ms"],
        elapsed=time.monotonic() - start,
    )


def freeze(out: Path, name: str, data: Row) -> None:
    p = out / (name + ".json")
    if p.exists():
        import json

        if load(p) != json.loads(json.dumps(data)):
            raise ValueError("frozen " + name)
    else:
        save(p, data)


def main(out: Path, stage: str) -> None:
    a = Arena(ROOT, "azr")
    base = a.pool[-1]
    start = time.monotonic()
    plan = dict(
        engine=digest(Path(__file__).read_bytes()),
        parent=digest(base.encode()),
        arms=ARMS,
        fit=FIT,
        test=TEST,
        selection="four proposals per arm on AZR Train 2,3; paired average vs parent, same two seeds 1.5s. Keep best positive else parent. Separate arm runs. No promotion.",
        confirmation="5s all 4 tasks x 3 seeds, shared identical code. Require positive mean gain on BOTH hard tasks, no mean loss >1 on other tasks. No significance claim. Rollback parent.",
        limits="550 lines, no model, no prompts, no external calls",
    )
    freeze(out, "plan", plan)
    path = out / (stage + ".json")
    rows: list[Row] = load(path) if path.exists() else []

    def call(arm: str, step: int, g: Edit, t: int, s: int, budget: float) -> float:
        code = render(base, g)
        key = digest(code.encode())
        for r in rows:
            if (arm, step, t, s) == (r["arm"], r["step"], r["task"], r["seed"]):
                if r["code"] != key or r["budget"] != budget:
                    raise ValueError("mismatch")
                return float(r["score"])
        row = evaluate(a, code, t, s, budget)
        rows.append(dict(arm=arm, step=step, edit=asdict(g), **row))
        save(path, rows)
        return float(row["score"])

    if stage == "fit":
        history: dict[str, list[tuple[Edit, float]]] = {k: [] for k in ARMS}
        parent = {
            (t, s): call("parent", -1, Edit(), t, s, 1.5) for t in (2, 3) for s in FIT
        }
        for k in range(4):
            order = list(ARMS)
            random.Random(100 + k).shuffle(order)
            for arm in order:
                g = next_edit(arm, history[arm])
                gain = mean(
                    call(arm, k, g, t, s, 1.5) - v for (t, s), v in parent.items()
                )
                history[arm].append((g, gain))
                print(
                    k,
                    arm,
                    g,
                    round(gain, 3),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        winners = {
            arm: max([(Edit(), 0.0), *h], key=lambda z: z[1])[0]
            for arm, h in history.items()
        }
        freeze(
            out,
            "lock",
            dict(
                plan=digest((out / "plan.json").read_bytes()),
                fit=digest(path.read_bytes()),
                winners={k: asdict(v) for k, v in winners.items()},
                trace={k: [(asdict(g), v) for g, v in h] for k, h in history.items()},
            ),
        )
    elif stage == "confirm":
        lock = load(out / "lock.json")
        if lock["plan"] != digest((out / "plan.json").read_bytes()) or lock[
            "fit"
        ] != digest((out / "fit.json").read_bytes()):
            raise ValueError("lock")
        codes = list(
            dict.fromkeys([Edit(), *[Edit(**d) for d in lock["winners"].values()]])
        )
        print("seconds estimate", len(codes) * 60, flush=True)
        for s in TEST:
            for t in (2, 3, 0, 1):
                pairs = list(enumerate(codes))
                random.Random(t + s).shuffle(pairs)
                for i, g in pairs:
                    call("confirm", i, g, t, s, 5.0)
                print(t, s, len(rows), round(time.monotonic() - start, 1), flush=True)
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
