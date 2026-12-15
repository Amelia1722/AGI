"""Meta-learn the local credit recurrence from matched solver returns."""

from __future__ import annotations
from statistics import mean
from math import sqrt
from experiment import run, check
from source import HERE, OUT, Row, base
from rules import build, Rule

from trial_m1 import freeze
from interface import once
from runner import sha

Vector = tuple[float, ...]
INIT = (1.0, 0.0, 0.0, 0.0)
DIRECTIONS = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
DEV = [[885101, 885113], [885121, 885137]]
EVAL = [885203, 885209, 885223, 885239, 885251, 885263]


def recurrent(
    parent: str, w: Vector, disabled: bool = False, trace: bool = False
) -> str:
    c = build(parent, Rule(True, True), disabled, trace)
    inputs = [
        "(start_v-cur_viol)/(1+start_v)",
        "(start_best-traj_key[0])/(1+start_best)",
        "(start_v-cur_viol)/(1+start_v)*min(1.,stag/16)",
        "prev[0]/prev[1]",
    ]
    expr = " + ".join(f"({v})*({x})" for v, x in zip(w, inputs, strict=True))
    return once(c, "gain = " + inputs[0], "gain = " + expr)


def candidates(w: Vector) -> dict[str, str]:
    return {
        f"{i}{label}": recurrent(
            "transfer", tuple(x + sign * 0.25 * y for x, y in zip(w, d, strict=True))
        )
        for i, d in enumerate(DIRECTIONS)
        for label, sign in [("p", 1), ("m", -1)]
    }


def update(w: Vector, rows: list[Row]) -> tuple[Vector, Vector]:
    def avg(label: str) -> float:
        return mean(float(r["evidence"]["score"]) for r in rows if r["arm"] == label)

    deltas = tuple(avg(f"{i}p") - avg(f"{i}m") for i in range(4))
    grad = [
        sum(y * d[j] for y, d in zip(deltas, DIRECTIONS, strict=True)) / 2
        for j in range(4)
    ]
    norm = max(1e-9, sqrt(sum(x * x for x in grad)))
    return tuple(
        round(x + 0.35 * g / norm, 8) for x, g in zip(w, grad, strict=True)
    ), deltas


def final(w: Vector) -> dict[str, str]:
    return dict(
        f3=base("training"),
        initial=recurrent("training", INIT),
        learned=recurrent("training", w),
        disabled=recurrent("training", w, True),
    )


def main() -> None:
    freeze(
        OUT,
        "meta_plan",
        dict(
            dev=DEV,
            test=EVAL,
            initial=INIT,
            directions=DIRECTIONS,
            locked={
                n: sha(HERE / n)
                for n in ("experiment.py", "source.py", "rules.py", "meta.py")
            },
            rule="Two normalized finite difference steps 0.35 with radius coefficient 0.25. Paired 2 seeds per step. Last iterate only. Independent Train diagnostic with same threshold as online plan vs initial recurrence, disabled and F3, no replacement of prior verdict.",
        ),
    )
    w: Vector = INIT
    for i, seeds in enumerate(DEV):
        stage = "es" + str(i)
        r = run(stage, seeds, candidates(w))
        w, d = update(w, r)
        check(w != INIT, "no change")
        freeze(
            OUT,
            stage + "_state",
            dict(weights=w, deltas=d, hash=sha(OUT / (stage + ".json"))),
        )
        print(w, d, flush=True)
    run("meta_test", EVAL, final(w))


if __name__ == "__main__":
    main()
