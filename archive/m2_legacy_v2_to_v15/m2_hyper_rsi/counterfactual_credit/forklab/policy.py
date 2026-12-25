from __future__ import annotations
import numpy as np
from dataset import FIT, CHECK, OFFSETS
from forks import HERE, OUT, MODE, Row, check, split, collect
from runner import sha
from source import base, SOURCE
from rules import compact
from interface import once
from arena import load
from trial_m1 import freeze


def features(v: list[int]) -> list[float]:
    cur, best, stag, step, used, total, _ = v[1:8]
    return [
        cur / (cur + 100000),
        (cur - best) / (cur + 10000),
        stag / (stag + 16),
        (step - 1) / (step + 31),
        used / (step + 1),
        (total - 1000000000) / (cur + 10000 + abs(total - 1000000000)),
    ]


def gains(v: list[int], h: int) -> list[float]:
    check(h in (8, 32), "horizon")
    return [
        (v[2] - v[8 + 4 * a + (1 if h == 8 else 3)]) / (10000 + v[2]) for a in range(4)
    ]


def usable(rows: list[Row]) -> list[list[int]]:
    return [r["counts"] for r in rows if len(r["counts"]) == 24 and r["counts"][1] > 0]


def train(rows: list[Row], h: int) -> Row:
    vals = usable(rows)
    x = np.array([features(v) for v in vals])
    y = np.array([gains(v, h) for v in vals])
    scale = x.std(axis=0).clip(min=0.001)
    z = (x - x.mean(axis=0)) / scale
    w = (
        np.linalg.solve(z.T @ z + 8 * np.eye(6), z.T @ (y - y.mean(axis=0)))
        / scale[:, None]
    )
    return dict(
        weights=w.T.tolist(),
        bias=(y.mean(0) - x.mean(0) @ w).tolist(),
        avg=y.mean(0).tolist(),
        fixed=int(y.mean(0).argmax()),
        n=len(vals),
    )


def predict(model: Row, v: list[int]) -> list[float]:
    f = features(v)
    return [
        b + sum(x * y for x, y in zip(f, w, strict=True))
        for b, w in zip(model["bias"], model["weights"], strict=True)
    ]


def render(model: Row, variant: str) -> str:
    c = split(base("training"))
    c = once(
        c,
        "    def run_tabu(",
        f"""    weights, bias = {model["weights"]}, {model["bias"]}
    residual = [0.0]*4
    def run_tabu(""",
    )
    c = once(
        c,
        "        credit, uses =",
        "        action, expected, start_best = 0, 0., 0.\n        credit, uses =",
    )
    selection = {
        "cycle": "((step-1)//32)%4",
        "fixed": str(model["fixed"]),
        "online": "max(range(4),key=lambda a: scores[a]+residual[a])",
        "static": "max(range(4),key=lambda a: scores[a])",
    }[variant]
    c = once(
        c,
        MODE,
        f"""            mode = duration = 0
            if repair:
                if (step-1)%32 == 0:
                    if step > 1:
                        error = (start_best-traj_key[0])/(1+start_best)-expected
                        residual[action] = 0.75*residual[action] + 0.25*min(0.1,max(-0.1,error))
                    v, b, total = round(cur_viol*10000), round(traj_key[0]*10000), round(sum(credit)*10000)
                    f = [v/(v+100000), (v-b)/(v+10000), stag/(stag+16), (step-1)/(step+31), uses[1]/(step+1), total/(v+10000+abs(total))]
                    scores = [bias[a]+sum(x*y for x,y in zip(f,weights[a])) for a in range(4)]
                    action = {selection}
                    expected, start_best = scores[action], traj_key[0]
                if (step-1)%32 < 8: mode, duration = action//2, action%2""",
    )
    return compact(c)


def panel(m8: Row, m32: Row) -> dict[str, str]:
    return dict(
        f3=base("training"),
        restart=load(SOURCE)["training"]["first"],
        cycle=render(m32, "cycle"),
        fixed=render(m32, "fixed"),
        short=render(m8, "static"),
        static=render(m32, "static"),
        online=render(m32, "online"),
    )


def freeze_model() -> None:
    rows = load(OUT / "fit.json")
    check(len(rows) == len(FIT) * len(OFFSETS) * 4, "fit length")
    a, b = train(rows, 8), train(rows, 32)
    print(a["n"], a["avg"], b["avg"], flush=True)
    freeze(
        OUT,
        "learner",
        dict(
            short=a,
            long=b,
            fit=sha(OUT / "fit.json"),
            files={k: sha(HERE / k) for k in ["policy.py", "live.py"]},
        ),
    )
    freeze(OUT, "solvers", panel(a, b))


if __name__ == "__main__":
    freeze_model()
    collect("training", CHECK, OFFSETS, "validation")
