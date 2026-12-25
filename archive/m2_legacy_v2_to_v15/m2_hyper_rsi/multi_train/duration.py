"""Post hoc budget sensitivity. Single-function contrast, no policy selection."""

from pathlib import Path
import sys
import time
from collect_m1 import ROOT
from arena import Arena, load, save, digest


def run(out: Path) -> None:
    a = Arena(ROOT, "azr")
    from r3e_evolve_retry1 import _eval_r3e_instance

    pos = load(out / "design.json")["keys"].index("run_tabu")
    pair = [15, 15 ^ (1 << pos)]
    jobs = [
        (t, s, i)
        for t in (2, 3)
        for s in (1013, 1031)
        for i in (pair if (t + s // 10) % 2 else pair[::-1])
    ]
    save(
        out / "duration_plan.json",
        dict(jobs=jobs, seconds=2.0, purpose="diagnostic only, no selection"),
    )
    rows = []
    start = time.monotonic()
    for t, s, i in jobs:
        r = _eval_r3e_instance(
            a.pool[i], a.tasks[t], time_budget_sec=2.0, seed=s, hard_timeout_sec=6.5
        )
        if not r["ok"]:
            raise RuntimeError(str(r)[:500])
        rows.append(
            dict(
                task=t,
                idx=i,
                seed=s,
                score=r["judge"]["score"],
                violations=r["judge"]["violations"],
                wall_ms=r["wall_ms"],
                code_hash=digest(a.pool[i].encode()),
            )
        )
        save(out / "duration.json", rows)
        print(
            t, s, i, rows[-1]["score"], round(time.monotonic() - start, 1), flush=True
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
