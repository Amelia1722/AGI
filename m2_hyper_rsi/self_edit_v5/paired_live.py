from pathlib import Path
import sys
from trial import ARMS
from bounded import bounded_code
from bridge import load, save, Train, sha


def constant(positive: bool) -> list[list[int]]:
    return [[1, 0, 0]] * 4 + [[1, 7, 6] if positive else [1, 6, 7]]


def run(out: Path) -> None:
    data = load(out / "bounded.json")
    if data["lock"] != sha((out / "lock.json").read_bytes()):
        raise ValueError("lock")
    t = Train("causal")
    path = out / "paired_live.json"
    rows = load(path) if path.exists() else load(out / "live.json")
    cache = {(r["idx"], r["code"]): r for r in rows}
    results = []
    for f in data["rows"][0]["folds"]:
        ids = range(4) if f["reverse"] else range(4, 8)
        for idx in ids:
            for name, program in zip(
                ["random", *ARMS, "unchanged_host", "plus", "minus", "parent"],
                [*f["example"], constant(True), constant(False), None],
                strict=True,
            ):
                code = bounded_code(t, program) if program is not None else t.code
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
    save(out / "bounded_scores.json", results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
