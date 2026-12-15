from __future__ import annotations
from bench import Row, EDITS, ids, load, save, files, key
import numpy as np
from numpy.typing import NDArray
from typing import Any
import itertools, random, math

A = NDArray[Any]
K = len(EDITS)
PAIR = list(itertools.combinations(range(K), 2))
METHODS = ["flat", "transfer", "gaussian", "voi", "tree", "evolve"]


def obs(r: Row) -> float:
    return float(r["v"]["score"])


def features(z: list[float], y: float) -> list[float]:
    return [*z, float(y >= 0), y / 100]


def best(w: A, y: A, ban: int = -1) -> int:
    s = w @ y
    if ban >= 0:
        s[ban] = -np.inf
    return int(s.argmax())


def fixed(w: A, y: A) -> tuple[int, int]:
    return max(PAIR, key=lambda t: float(w @ np.maximum(y[:, t[0]], y[:, t[1]])))


def context(x: A, z: A) -> A:
    d = ((x - z) ** 2).sum(1)
    w = np.exp(-3 * (d - d.min()))
    return np.asarray(w / w.sum())


def bellman(w: A, y: A, d: A) -> tuple[int, float, int, int, int]:
    # First measurement selects a useful continuation by partitioning the empirical posterior.
    record = -math.inf
    plan = (0, 0.0, 1, 1, 1)
    for a in range(K):
        r = np.maximum(y, y[:, a, None])
        blind = best(w, r, a)
        for t in (-4.0, 0.0, 1.0, 3.0):
            lo = w * (d[:, a] <= t)
            hi = w - lo
            b = best(lo, r, a) if lo.sum() > 0.08 else blind
            c = best(hi, r, a) if hi.sum() > 0.08 else blind
            score = float(lo @ r[:, b] + hi @ r[:, c])
            if score > record:
                record = score
                plan = (a, t, b, c, blind)
    return plan


def induce(x: A, y: A, d: A, depth: int = 2) -> Row:
    def leaf(ix: A) -> tuple[float, Row]:
        w = np.zeros(len(x))
        w[ix] = 1 / len(ix)
        a, t, b, c, blind = bellman(w, y, d)
        reward = np.maximum(y[ix, a], np.where(d[ix, a] <= t, y[ix, b], y[ix, c]))
        return float(reward.sum()), dict(plan=[a, t, b, c, blind], count=len(ix))

    def grow(ix: A, level: int) -> Row:
        score, node = leaf(ix)
        if not level:
            return node
        split = None
        for j in range(x.shape[1]):
            v = x[ix, j]
            for t in np.unique(np.quantile(v, [0.25, 0.5, 0.75])):
                left = ix[v <= t]
                right = ix[v > t]
                if min(len(left), len(right)) < 6:
                    continue
                r = leaf(left)[0] + leaf(right)[0] - 0.2 * len(ix)
                if r > score:
                    score = r
                    split = (j, float(t), left, right)
        if split is None:
            return node
        j, cut, l, ridx = split
        return dict(
            feature=j, cut=cut, left=grow(l, level - 1), right=grow(ridx, level - 1)
        )

    return grow(np.arange(len(x)), depth)


def enact(g: list[int], z: list[float], delta: float | None) -> tuple[int, int]:
    j, t, a0, a1, th, b, c = g
    a = a0 if z[j] <= t / 10 else a1
    nxt = b if delta is None or delta <= th else c
    return a, (nxt + int(nxt >= a)) % K


def evolve(x: A, y: A, d: A) -> Row:
    rng = random.Random(717)
    domains = [
        list(range(x.shape[1])),
        list(range(-7, 17)),
        list(range(K)),
        list(range(K)),
        [-5, -2, 0, 1, 3, 6],
        list(range(K - 1)),
        list(range(K - 1)),
    ]
    archive: dict[tuple[int, int, int], tuple[float, list[int]]] = {}
    log = []
    for gen in range(10):
        parents = list(archive.values())
        for _ in range(72):
            if parents:
                u, v = rng.choices(parents, k=2)
                g = [rng.choice(pair) for pair in zip(u[1], v[1], strict=True)]
                j = rng.randrange(len(g))
                g[j] = rng.choice(domains[j])
            else:
                g = [rng.choice(ds) for ds in domains]
            a = np.where(x[:, g[0]] <= g[1] / 10, g[2], g[3])
            idx = np.arange(len(x))
            change = d[idx, a] > g[4]
            b = np.where(change, g[6], g[5])
            b = b + (b >= a)
            gain = np.maximum(y[idx, a], y[idx, b])
            score = float(gain.mean())
            niche = (
                int(np.bincount(a).argmax()),
                int(change.mean() * 4),
                int(len(set(a))),
            )
            if niche not in archive or archive[niche][0] < score:
                archive[niche] = (score, g)
        champion = max(archive.values())
        log.append(
            dict(
                generation=gen,
                mean=champion[0],
                program=champion[1],
                niches=len(archive),
            )
        )
    return dict(history=log, champion=log[-1]["program"])


def fit() -> Row:
    train = [load(f"trial_{i}") for i in ids("train")]
    base = np.array([obs(r["arms"]["base"]) for r in train])
    x = np.array([features(r["z"], float(b)) for r, b in zip(train, base, strict=True)])
    d = np.array([[obs(r["arms"][m]) for m in EDITS] for r in train]) - base[:, None]
    y = np.maximum(d, 0.0)
    return dict(
        x=x.tolist(),
        d=d.tolist(),
        flat=list(fixed(np.ones(len(x)), y)),
        tree=induce(x, y, d),
        evolve=evolve(x, y, d),
    )


def plan(
    model: Row, kind: str, z: list[float], base: float, observed: float | None = None
) -> tuple[int, int]:
    vec = features(z, base)
    x = np.asarray(model["x"])
    d = np.asarray(model["d"])
    y = np.maximum(d, 0.0)
    w = context(x, np.array(vec))
    delta = None if observed is None else observed - base
    if kind == "flat":
        return int(model["flat"][0]), int(model["flat"][1])
    if kind == "transfer":
        a = best(w, y)
        wt = w if delta is None else w / (1 + ((d[:, a] - delta) / 4.0) ** 2)
        return a, best(wt, y, a)
    if kind == "gaussian":
        mu = w @ d
        cov = (d - mu).T @ (w[:, None] * (d - mu)) + np.eye(K)

        def acquisition(m: A, s: A, inc: float, ban: int = -1) -> int:
            sd = np.sqrt(np.maximum(0.001, np.diag(s)))
            q = (m - inc) / sd
            gain = (m - inc) * np.array(
                [0.5 * (1 + math.erf(float(t) / math.sqrt(2))) for t in q]
            ) + sd * np.exp(-q * q / 2) / math.sqrt(2 * math.pi)
            if ban >= 0:
                gain[ban] = -np.inf
            return int(np.argmax(gain))

        a = acquisition(mu, cov, 0.0)
        if delta is None:
            return a, acquisition(mu, cov, 0.0, a)
        v = cov[:, a] / cov[a, a]
        return a, acquisition(
            mu + v * (delta - mu[a]), cov - np.outer(v, cov[a]), max(delta, 0.0), a
        )
    if kind == "evolve":
        return enact(model["evolve"]["champion"], vec, delta)
    if kind == "tree":
        node = model["tree"]
        while "feature" in node:
            node = (
                node["left"] if vec[node["feature"]] <= node["cut"] else node["right"]
            )
        a, t, b, c, blind = node["plan"]
    elif kind == "voi":
        a, t, b, c, blind = bellman(w, y, d)
    else:
        raise ValueError(kind)
    return int(a), int(blind if delta is None else b if delta <= t else c)


if __name__ == "__main__":
    model = fit()
    save("policies", dict(src=files(["methods.py"]), model=model))
    print(
        model["flat"],
        model["tree"],
        model["evolve"]["history"][0],
        model["evolve"]["history"][-1],
    )

