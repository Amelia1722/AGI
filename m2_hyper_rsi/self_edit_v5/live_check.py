"""Check the first paired lineage and first host with new live seed; do not select by metric."""

from __future__ import annotations
from pathlib import Path
import sys
from trial import ARMS
from bridge import load, save, Train, sha
from score import compile_solver


def live(out: Path) -> None:
    data = load(out / "transfer.json")
    if data["lock"] != sha((out / "lock.json").read_bytes()):
        raise ValueError("lock")
    t = Train("causal")
    path = out / "live.json"
    rows = load(path) if path.exists() else []
    cache = {(r["idx"], r["code"]): r for r in rows}
    results = []
    for f in data["rows"][0]["folds"]:
        ids = range(4) if f["reverse"] else range(4, 8)
        for idx in ids:
            for name, program in zip(
                ["random", *ARMS, "unchanged_host", "parent"],
                [*f["example"], None],
                strict=True,
            ):
                code = compile_solver(t, program) if program is not None else t.code
                key = idx, sha(code.encode())
                if key not in cache:
                    cache[key] = t.call(idx, 919, code)
                    rows.append(cache[key])
                    save(path, rows)
                if cache[key]["seed"] != 919:
                    raise ValueError("seed")
                results.append(
                    dict(idx=idx, arm=name, code=key[1], score=cache[key]["score"])
                )
            print(idx, len(rows), flush=True)
    save(out / "live_scores.json", results)


if __name__ == "__main__":
    live(Path(sys.argv[1]))
