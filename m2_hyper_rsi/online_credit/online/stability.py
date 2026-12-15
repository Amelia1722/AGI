"""Check sensitivity of an update direction to the paired seed."""

from __future__ import annotations
from statistics import mean
from math import sqrt
from meta import DEV
from source import OUT, Row
from arena import load


def sensitivity(i: int) -> Row:
    rows = load(OUT / f"es{i}.json")

    def score(seed: int, arm: str) -> float:
        return mean(
            float(r["evidence"]["score"])
            for r in rows
            if r["arm"] == arm and r["seed"] == seed
        )

    a, b = [[score(s, f"{j}p") - score(s, f"{j}m") for j in range(4)] for s in DEV[i]]
    norm = sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return dict(
        seed_deltas=[a, b],
        same_sign=sum(x * y > 0 for x, y in zip(a, b, strict=True)),
        cosine=sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else None,
    )


if __name__ == "__main__":
    for i in range(2):
        if (OUT / f"es{i}_state.json").exists():
            print(i, sensitivity(i))
