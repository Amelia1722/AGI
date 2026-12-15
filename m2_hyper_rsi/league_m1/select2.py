from __future__ import annotations
from continuous import seq, Row, files, key, P, save, load
from methods import obs
from judge import lower
import numpy as np
from typing import Any
import random

RULES = ["local", "ridge", "robust", "genetic", "global", "relax", "swarm"]


def branch(t: Any, z: list[float]) -> int:
    while isinstance(t, list):
        t = t[2] if z[t[0]] <= t[1] else t[3]
    return int(t)


def evolution(z: list[list[float]], reward: list[list[float]], seed_tree: Any) -> Row:
    rng = random.Random(6701)

    def splice(t: Any, d: int) -> Any:
        if d < 3 and isinstance(t, list) and rng.random() < 0.62:
            i = rng.choice([2, 3])
            node = t[:]
            node[i] = splice(t[i], d + 1)
            return node
        if d >= 3 or rng.random() < 0.34:
            return rng.randrange(3)
        j = rng.randrange(len(z[0]))
        cut = rng.choice(z)[j]
        return [j, cut, rng.randrange(3), rng.randrange(3)]

    def fitness(t: Any) -> float:
        return sum(y[branch(t, x)] for x, y in zip(z, reward, strict=True)) / len(
            z
        ) - 0.0005 * len(str(t))

    pool: list[Any] = [0, 1, 2, seed_tree]
    log = []
    for _ in range(14):
        children = [splice(rng.choice(pool), 0) for _ in range(96)]
        unique = {str(t): t for t in pool + children}
        best = sorted(unique.values(), key=fitness, reverse=True)
        seen = set()
        pool = []
        for t in best:
            effect = tuple(branch(t, x) for x in z)
            if effect not in seen:
                seen.add(effect)
                pool.append(t)
            if len(pool) == 16:
                break
        log.append(dict(tree=pool[0], utility=fitness(pool[0]), diversity=len(pool)))
    return dict(tree=pool[0], history=log)


def fit2(ids: list[int], seed_tree: Any = 0) -> Row:
    rs = [load(f"continuous_{i}") for i in ids]
    z = [r["z"] for r in rs]
    x = np.asarray(z)
    y = np.array([[obs(r["arms"][p]) for p in P] for r in rs])
    g = y - y[:, 0, None]
    sd = np.maximum(0.05, x.std(0))
    v = (x - x.mean(0)) / sd
    coef = np.linalg.solve(
        v.T @ v + len(x) * 0.25 * np.eye(x.shape[1]), v.T @ (g - g.mean(0))
    )
    return dict(
        ids=ids,
        z=z,
        g=g.tolist(),
        sd=sd.tolist(),
        mu=x.mean(0).tolist(),
        coef=coef.tolist(),
        global_id=int(np.argmax(g.mean(0))),
        gene=evolution(z, g.tolist(), seed_tree),
    )


def pick(model: Row, rule: str, z: list[float]) -> str:
    if rule in P:
        return rule
    if rule == "global":
        return P[model["global_id"]]
    if rule == "genetic":
        return P[branch(model["gene"]["tree"], z)]
    x = np.array(z)
    g = np.array(model["g"])
    if rule == "ridge":
        r = g.mean(0) + (x - model["mu"]) / model["sd"] @ np.array(model["coef"])
    else:
        d = np.mean(((np.array(model["z"]) - x) / model["sd"]) ** 2, axis=1)
        w = np.exp(-2 * (d - d.min()))
        w /= w.sum()
        if rule == "local":
            r = w @ g
        elif rule == "robust":
            r = w @ (np.maximum(-12.0, np.minimum(12.0, g)) - 0.5 * np.maximum(0.0, -g))
        else:
            raise ValueError(rule)
    return P[int(np.argmax(r))]


def stats(rows: list[Row], recipe: list[str], target: list[str]) -> Row:
    a = [r["arms"][p]["v"] for r, p in zip(rows, recipe, strict=True)]
    b = [r["arms"][p]["v"] for r, p in zip(rows, target, strict=True)]
    x = np.array([v["score"] for v in a])
    y = np.array([v["score"] for v in b])
    d = x - y
    ok = sum(v["feasible"] for v in a)
    worst = float(d.reshape(-1, 4).mean(0).min())
    return dict(
        avg=float(x.mean()),
        delta=float(d.mean()),
        ok=ok,
        won=int((d > 0).sum()),
        lost=int((d < 0).sum()),
        family=x.reshape(-1, 4).mean(0).tolist(),
        worst=worst,
        lower=lower(d),
        eligible=bool(
            ok >= sum(v["feasible"] for v in b) and d.mean() > 0 and worst >= -2
        ),
        choices=recipe,
    )


def evaluate(model: Row, stage: str) -> Row:
    rows = [load(f"continuous_{i}") for i in seq(stage)]
    return {
        k: stats(rows, [pick(model, k, r["z"]) for r in rows], ["parent"] * len(rows))
        for k in ["parent", *RULES]
    }


def freeze() -> Row:
    g1 = fit2(seq("first"))
    g2 = fit2(seq("first") + seq("update"), g1["gene"]["tree"])
    screen = evaluate(g2, "select")
    viable = [k for k in RULES if screen[k]["eligible"]]
    winner = max(viable, key=lambda k: screen[k]["avg"]) if viable else "parent"
    for k, r in screen.items():
        print(
            k,
            round(r["avg"], 3),
            r["ok"],
            round(r["delta"], 3),
            round(r["worst"], 3),
            r["eligible"],
        )
    print("winner", winner, "global", P[g2["global_id"]], "gene", g2["gene"]["tree"])
    return dict(
        winner=winner,
        screen=screen,
        model=g2,
        initial=g1,
        viable=viable,
        src=files(["select2.py", "continuous.py", "judge.py"]),
    )


if __name__ == "__main__":
    save("survivor", freeze())
