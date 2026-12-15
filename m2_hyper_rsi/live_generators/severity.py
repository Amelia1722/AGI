from pathlib import Path
import sys
from statistics import mean
import math
from trial_m1 import ROOT, Edit
from arena import load, save, digest


def severity(score: float, count: int) -> float:
    if not -100.0 < score < 0.0 or count <= 0:
        raise ValueError("infeasible only")
    return -math.log1p(score / 100.0) / 0.06 - count


def run(out: Path) -> None:
    lock = load(out / "lock.json")
    rows = load(out / "confirm.json")
    cases = []
    for arm in ("parent", "expression", "flat"):
        g = Edit() if arm == "parent" else Edit(**lock["winners"][arm])
        for t in (2, 3):
            r = sorted(
                [v for v in rows if v["task"] == t and Edit(**v["edit"]) == g],
                key=lambda x: x["seed"],
            )
            if len(r) != 3:
                raise ValueError("incomplete")
            counts = [v["violations"] for v in r]
            mags = [severity(v["score"], v["violations"]) for v in r]
            print(arm, t, round(mean(counts), 3), round(mean(mags), 3))
            cases.append(
                dict(
                    arm=arm,
                    task=t,
                    counts=counts,
                    estimated_magnitude=mags,
                    mean_count=mean(counts),
                    mean_magnitude=mean(mags),
                )
            )
    save(
        out / "severity.json",
        dict(
            cases=cases,
            judge=digest((ROOT / "r3d_minimal/r3d_arena.py").read_bytes()),
            scope="Derived by inverting the rounded score on infeasible outputs only. These are estimates, not direct judge logs.",
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
