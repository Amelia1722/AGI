"""Fresh paired, isolated executions of the first trajectory, no per-world cherry picking."""

from __future__ import annotations
from pathlib import Path
import sys
from bridge import load, save, Train
from score import compile_solver


def main(out: Path) -> None:
    folds = load(out / "transfer.json")["transfer"]["folds"]
    t = Train("causal")
    rows = []
    for fold in folds:
        indices = range(4) if fold["reverse"] else range(4, 8)
        for i in indices:
            for name in ["parent", "random_editor", "fixed_outer", "self_outer"]:
                code = (
                    t.code
                    if name == "parent"
                    else compile_solver(t, fold["stats"][name]["example"])
                )
                row = t.call(i, 719, code)
                rows.append(dict(arm=name, **row))
                save(out / "live.json", rows)
            print(i, [r["score"] for r in rows[-4:]], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
