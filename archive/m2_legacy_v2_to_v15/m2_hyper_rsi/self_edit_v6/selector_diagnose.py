"""Post-hoc first divergence analysis, no new proposals or selection."""
from pathlib import Path
from statistics import mean
from typing import Any

from selector_cpu import ARMS, EPS, H, L, OUT, P, load, require, save, sha


def differences(f: dict[str, Any]) -> list[dict[str, Any]]:
    a, b = ARMS.index("self"), ARMS.index("mean")
    records = []
    for i in range(L):
        for j in range(P):
            def delta(k: int) -> float:
                return f["curve"][k][a][i][j] - f["curve"][k][b][i][j]

            category, first = "same", 0
            for t in range(H):
                states, signals, accepted = f["states"][t], f["signals"][t], f["accepted"][t]
                require(states[a][i][j] == states[b][i][j] and delta(t) == 0, "Prior state")
                require(signals[a][i][j] == signals[b][i][j], "Different paired draws")
                changed = [states[r][i][j] != f["states"][t+1][r][i][j] for r in (a, b)]
                require(changed == [accepted[r][i][j] for r in (a, b)], "Trace")
                if changed[0] != changed[1]:
                    category = "self_only" if changed[0] else "mean_only"
                    first = t + 1
                    break
                require(f["states"][t+1][a][i][j] == f["states"][t+1][b][i][j], "State drift")
            require(first != 0 or delta(H) == 0, "Output drift")
            records.append(dict(fold=f["seed"], lineage=i, start=j, category=category, first=first,
                                immediate=delta(first), terminal=delta(H)))
    return records


def run() -> None:
    path = OUT / "results.json"
    digest = sha(path.read_bytes())
    require(digest == "b3ea7eeb1176fda6f1915ee2573e86b558ee9c8a78b47f14275a87b1c05d7b35", "Source")
    report = load(path)
    lock = OUT / "selectors.json"
    require(sha(lock.read_bytes()) == report["selectors"], "Selectors")
    trace = load(lock)["trace"]
    changed = [sum(x != y for x, y in zip(t["parent"][0], t["updated"][0], strict=True)) for t in trace]
    flips = sum((score > EPS) != (mean(gain) > EPS) for t in trace
                for score, gain in zip(t["decision"][0], t["gain"][0], strict=True))
    rows = [r for f in report["folds"] for r in differences(f)]
    summary = {}
    for category in ("self_only", "mean_only", "same", "all"):
        part = [r for r in rows if category in ("all", r["category"])]
        summary[category] = dict(n=len(part), **{
            key: mean(r[key] for r in part) if part else None for key in ("immediate", "terminal")})
    dest = OUT / "diagnostic.json"
    require(not dest.exists(), "Existing diagnostic")
    save(dest, dict(source=digest, code=sha(Path(__file__).read_bytes()),
                    changed=changed, flips=flips, summary=summary, rows=rows))
    print(changed, flips, summary)


if __name__ == "__main__":
    run()
