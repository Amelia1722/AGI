from __future__ import annotations
import hashlib, random
from pathlib import Path
from statistics import mean
import numpy as np
from run import (
    TRAIN,
    SAME,
    SHIFT,
    ROOT,
    Row,
    PathLog,
    CAP,
    load,
    save,
    source,
    task,
    solve,
    constant,
    force,
    ProcessPoolExecutor,
)

HS = (32, 128)


def summary(path: PathLog) -> list[float]:
    b, v, s, c, idx = zip(*path, strict=True)
    return [
        b[-1],
        mean(b),
        v[-1],
        mean(v),
        max(v),
        mean(v[len(v) // 2 :]) - mean(v[: len(v) // 2]),
        s[-1],
        mean(c),
        len(set(idx)) / len(path),
        sum(a != t for a, t in zip(b, b[1:])),
    ]


def differences(l: PathLog, r: PathLog) -> list[float]:
    return [b - a for a, b in zip(summary(l), summary(r), strict=True)]


def fit(xs: list[list[float]], ys: list[int]) -> Row:
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-6)
    z = np.clip((x - mu) / sd, -3.0, 3.0)
    coef = np.linalg.solve(
        z.T @ z + len(z) * 0.5 * np.eye(z.shape[1]), z.T @ (y - y.mean())
    )
    return dict(
        mean=mu.tolist(),
        sd=sd.tolist(),
        base=float(y.mean()),
        beta=coef.tolist(),
        n=len(ys),
    )


def value(m: Row, z: list[float]) -> float:
    return float(
        m["base"] + np.clip((np.array(z) - m["mean"]) / m["sd"], -3.0, 3.0) @ m["beta"]
    )


def reached(r: Row, h: int = 0) -> int:
    return int(0 <= r["when"] <= CAP - h)


def direct(r: Row, h: int) -> bool:
    return bool(h and 0 <= r["when"] <= r["branch"] + h)


def admissible(p: Row, h: int) -> bool:
    return bool(p["l"]["sig"] and p["l"]["branch"] + 2 * h <= CAP)


def train(rows: list[Row]) -> Row:
    m: Row = {}
    m["passive"] = fit(
        [p["l"]["z"] for p in rows], [reached(p["r"]) - reached(p["l"]) for p in rows]
    )
    for h in HS:
        eligible = [
            p
            for p in rows
            if admissible(p, h) and all(not direct(p[k], h) for k in ("l", "r"))
        ]
        assert all(len(p[k]["path"]) >= h for p in eligible for k in ("l", "r"))
        m[str(h)] = fit(
            [differences(p["l"]["path"][:h], p["r"]["path"][:h]) for p in eligible],
            [reached(p["r"], h) - reached(p["l"], h) for p in eligible],
        )
    return m


def horizon(m: Row, z: list[float]) -> int:
    return max((0, *HS), key=lambda h: value(m["gate"][str(h)], z) if h else 0.0)


def decide(m: Row, h: int, l: PathLog, r: PathLog) -> int:
    return int(value(m[str(h)], differences(l, r)) > 0)


def trace(p: Row, m: Row, h: int, blind: bool = False) -> Row:
    l, r = p["l"], p["r"]
    if not admissible(p, h):
        h = 0
    if not l["sig"]:
        return dict(a=-1, h=0, ok=reached(l), early=False)
    a = int(value(m["passive"], l["z"]) > 0)
    if h:
        if direct(l, h) or direct(r, h):
            return dict(a=int(not direct(l, h)), h=h, ok=1, early=True)
        if not blind:
            a = decide(m, h, l["path"][:h], r["path"][:h])
    return dict(a=a, h=h, ok=reached((l, r)[a], h), early=False)


def learn() -> Row:
    data = [load(f"pair_{i}") for i in TRAIN]
    rows = [p for p in data if p["l"]["sig"]]
    out = train(rows)
    xs: list[list[float]] = []
    ys: dict[int, list[int]] = {h: [] for h in HS}
    for fold in range(5):
        model = train([p for p in rows if p["i"] % 5 != fold])
        for p in rows:
            if p["i"] % 5 == fold:
                xs.append(p["l"]["z"])
                for h in HS:
                    ys[h].append(trace(p, model, h)["ok"] - trace(p, model, 0)["ok"])
    out["gate"] = {str(h): fit(xs, ys[h]) for h in HS}
    out["oof"] = {str(h): [ys[h].count(j) for j in (-1, 0, 1)] for h in HS}
    return out


def wall(i: int) -> int:
    name = f"wall_{i}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return i
    m = load("model")
    modes = ["original", "once", "passive", "active"]
    random.Random(i * 31).shuffle(modes)
    rows: Row = {}
    for mode in modes:

        def start(z: list[float]) -> tuple[int, int]:
            if mode in ("original", "once"):
                return 0, int(mode == "once")
            return (
                horizon(m, z) if mode == "active" else 0,
                int(value(m["passive"], z) > 0),
            )

        rows[mode] = solve(
            task(i),
            i,
            start,
            lambda h, l, r: decide(m, h, l, r),
            False,
            False,
            mode == "original",
        )
    save(name, rows)
    return i


def freeze() -> None:
    assert load("design")["src"] == source()
    m = learn()
    save("model", m)
    save(
        "fit",
        dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), ids=TRAIN),
    )
    print("OOF", m["oof"], flush=True)


if __name__ == "__main__":
    freeze()
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(wall, SAME[:16] + SHIFT[:16] + list(range(4)))))
