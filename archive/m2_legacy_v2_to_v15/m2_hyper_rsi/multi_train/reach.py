"""Separate diagnostic clones only. Entry sentinels do not contribute to scores."""

from pathlib import Path
import sys
from collect_m1 import ROOT
from arena import Arena, load, save, digest


def main(out: Path) -> None:
    arena = Arena(ROOT, "azr")
    from r3e_evolve_retry1 import _eval_r3e_instance

    rows = []
    for key in load(out / "design.json")["keys"]:
        lines = arena.pool[-1].splitlines(True)
        line = next(
            i for i, s in enumerate(lines, 1) if s.startswith("    def " + key + "(")
        )
        tag = "entered_" + key
        lines.insert(line, f'        raise ValueError("{tag}")\n')
        code = "".join(lines)
        for i, task in enumerate(arena.tasks):
            r = _eval_r3e_instance(
                code, task, time_budget_sec=0.65, seed=1031, hard_timeout_sec=5.15
            )
            error = str(r.get("error_detail", ""))
            if not r["ok"] and tag not in error:
                raise RuntimeError(str(r)[:300])
            rows.append(
                dict(
                    task=i,
                    key=key,
                    entered=not r["ok"],
                    line=line + 1,
                    error=error,
                    hash=digest(code.encode()),
                    wall_ms=r["wall_ms"],
                )
            )
        print(key, [r["entered"] for r in rows[-4:]], flush=True)
    save(out / "reach.json", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
