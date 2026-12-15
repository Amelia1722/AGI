from __future__ import annotations
from source import OUT
from arena import load


def inspect(stage: str, winner: str, control: str) -> None:
    grid = {
        (r["task"], r["pair"], r["arm"]): r["evidence"]
        for r in load(OUT / (stage + ".json"))
    }
    src = load(OUT / (stage + "_code.json"))[winner]
    for t in range(4):
        candidates = [
            (grid[t, s, winner]["score"] - e["score"], s, e, grid[t, s, winner])
            for (i, s, k), e in grid.items()
            if t == i and k == control
        ]
        delta, s, old, new = min(candidates)
        print(
            t,
            s,
            round(delta, 3),
            old["score"],
            new["score"],
            old["violations"],
            new["violations"],
        )
    for i, line in enumerate(src.splitlines(), 1):
        if any(
            w in line
            for w in [
                "gain = (",
                "prior[0]",
                "group = int",
                "mode = max",
                "width, disabled",
                "prev[0] +=",
                "tabu[bi][ov]",
            ]
        ):
            print(i, line.strip()[:250])


if __name__ == "__main__":
    inspect("test", "child", "f3")
    if (OUT / "meta_test.json").exists():
        inspect("meta_test", "learned", "initial")
