from __future__ import annotations
from study import (
    Row,
    ROOT,
    load,
    save,
    TRAIN,
    TEST,
    SHIFT,
    task,
    solve,
    force,
    digest,
    ProcessPoolExecutor,
)
import hashlib, random
from pathlib import Path
import numpy as np


def fit(shuffle: bool = False) -> Row:
    data = [load(f"fork_{s}")["rs"] for s in TRAIN]
    data = [r for r in data if r["0"]["sig"]]
    x = np.array([r["0"]["z"] for r in data])
    labels = [
        [int(r[str(a)]["v"]["feasible"]) - int(r["0"]["v"]["feasible"]) for a in (1, 2)]
        for r in data
    ]
    if shuffle:
        random.Random(2000).shuffle(labels)
    y = np.array(labels, dtype=float)
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-6)
    z = np.clip((x - mu) / sd, -3.0, 3.0)
    center = y.mean(axis=0)
    coeff = np.linalg.solve(
        z.T @ z + len(z) * 0.5 * np.eye(z.shape[1]), z.T @ (y - center)
    )
    return dict(
        mu=mu.tolist(),
        sd=sd.tolist(),
        center=center.tolist(),
        coeff=coeff.tolist(),
        x=z.tolist(),
        y=y.tolist(),
    )


def predict(features: list[float], model: Row, method: str) -> list[float]:
    z = np.clip((np.array(features) - model["mu"]) / model["sd"], -3.0, 3.0)
    prior = np.asarray(model["center"])
    linear = prior + z @ np.asarray(model["coeff"])
    d = np.mean((np.asarray(model["x"]) - z) ** 2, axis=1)
    w = np.exp(-d * 2.0)
    local = (w @ np.asarray(model["y"]) + prior * 3.0) / (w.sum() + 3.0)
    values = {"linear": linear, "local": local, "mix": (linear + local) / 2}[method]
    return [0.0, float(values[0]), float(values[1])]


def choose(features: list[float], model: Row, method: str = "mix") -> int:
    return int(np.argmax(predict(features, model, method)))


def prospective(s: int) -> int:
    name = f"wall_{s}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return s
    model = load("model")["real"]
    q = task(s)
    modes = ["original", "keep", "repeat", "mix"]
    random.Random(217 * s).shuffle(modes)
    rs: Row = {}
    for m in modes:
        decision = force(2 if m == "repeat" else 0)
        if m == "mix":
            decision = lambda z: choose(z, model)
        rs[m] = solve(q, s + 299, decision, False, m == "original")
    save(name, dict(q=digest(q), rs=rs))
    return s


def main() -> None:
    plan: Row = dict(
        primary="mix",
        endpoint="feasible at 2048 moves",
        model="half ridge half kernel, signed paired outcomes, choose argmax including zero, ties keep",
        wall=TEST[:24] + SHIFT[:24],
        gate="more successes than all three fixed rules in both fixed groups; more than original and keep in each timed group; no regression on retained four; no ties",
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    save("registration", plan)
    save("model", dict(real=fit(), shuffled=fit(True)))
    print("frozen", digest(load("model")), flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, s in enumerate(pool.map(prospective, plan["wall"] + list(range(4)))):
            if i % 8 == 7:
                print("timed", i + 1, flush=True)


if __name__ == "__main__":
    main()

