from __future__ import annotations
from study import TEST, SHIFT, load, Row, BUDGET, key
import json, sys
from pathlib import Path


def compare(stage: str, seeds: list[int]) -> Row:
    rows = [load(f"{stage}_{s}")["data"] for s in seeds]

    def count(frac: float) -> int:
        return sum(
            any(
                r[m]["first"] and r[m]["hit"] <= BUDGET * 0.86 * share
                for m, share in (("base", frac), ("g2", 1 - frac))
            )
            for r in rows
        )

    return dict(
        observed_union=sum(bool(r["base"]["first"] or r["g2"]["first"]) for r in rows),
        prefix_estimates={str(f): count(f) for f in [0.0, 0.25, 0.5, 0.75, 1.0]},
        losses=[
            dict(
                id=s,
                violations=r["g2"]["v"]["violations"],
                events=len(r["g2"]["events"]),
                parent_sec=r["base"]["hit"],
            )
            for s, r in zip(seeds, rows, strict=True)
            if r["base"]["first"] and not r["g2"]["first"]
        ],
    )


if __name__ == "__main__":
    data = dict(test=compare("test", TEST), shift=compare("shift", SHIFT))
    print(data)
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf-8") as fp:
            json.dump(dict(data=data, sha=key(data)), fp, indent=2)
