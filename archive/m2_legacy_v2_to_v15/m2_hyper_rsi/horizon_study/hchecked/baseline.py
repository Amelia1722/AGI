from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forklab"))
from policy import (
    features as features,
    predict as predict,
    gains as gains,
    train as train,
)
from forks import check as check
from runner import sha
from arena import load
from trial_m1 import freeze

OUT = HERE.parent / "hdata"
OLD = HERE.parent / "forkdata"
REP = [971003, 971009, 971021, 971033, 971043, 971059, 971069, 971081]
DEV = [972007, 972013, 972031, 972043, 972059, 972067]
TRANSFER = [973001, 973013, 973027, 973037, 973051, 973067]


def replicate() -> dict[str, str]:
    old = load(OLD / "solvers.json")
    return {k: old[k] for k in ["short", "fixed", "cycle", "f3", "restart"]}


if __name__ == "__main__":
    from timed import run

    freeze(
        OUT,
        "registration",
        dict(
            rep=REP,
            dev=DEV,
            transfer=TRANSFER,
            source=sha(OLD / "solvers.json"),
            locked={k: sha(HERE / k) for k in ["baseline.py", "timed.py"]},
            rule="Frozen short vs fixed, cycle, f3 and G0 restart (seed+10000) on original parent. Require mean margin > 1, every task >= -1, feasible count no lower, >=6/8 paired seed wins against each. New models exploratory separate seeds, no change to this verdict. No sealed data.",
        ),
    )
    run("rep", REP, replicate())
