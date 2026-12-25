from __future__ import annotations
from bench import Row, EDITS, ids, load, save, files
from methods import METHODS, plan, obs, PAIR
from typing import Any
import numpy as np
from statistics import mean


def pick(arms: Row, actions: list[str]) -> list[float]:
    best = max((arms[m]["v"] for m in actions), key=lambda v: v["score"])
    return [best["score"], float(best["feasible"])]


def compare(rows: list[Row], model: Row) -> Row:
    data: dict[str, list[list[float]]] = {}
    choices: Row = {}

    def put(k: str, v: list[float]) -> None:
        data.setdefault(k, []).append(v)

    for row in rows:
        a = row["arms"]
        put("base", pick(a, ["base"]))
        put("long", pick(a, ["long"]))
        put("restarts", pick(a, ["base", "restart", "extra"]))
        put("oracle", pick(a, ["base", *EDITS]))
        put(
            "random",
            np.mean(
                [pick(a, ["base", EDITS[j], EDITS[k]]) for j, k in PAIR], axis=0
            ).tolist(),
        )
        for m in EDITS:
            put(m, pick(a, ["base", m]))
        for kind in METHODS:
            args = (model, kind, row["z"], obs(a["base"]))
            i, j = plan(*args)
            p, q = plan(*args, obs(a[EDITS[i]]))
            assert p == i and i != j and p != q
            put(kind, pick(a, ["base", EDITS[i], EDITS[q]]))
            put(kind + "_blind", pick(a, ["base", EDITS[i], EDITS[j]]))
            choices.setdefault(kind, []).append([i, q, j])
    return dict(data=data, choices=choices)


def lower(x: np.ndarray[Any, Any]) -> float:
    rng = np.random.default_rng(9081)
    scores = x.reshape(-1, 4).T
    r = rng.integers(scores.shape[1], size=(4, 5000, scores.shape[1]))
    return float(
        np.quantile(scores[np.arange(4)[:, None, None], r].mean(axis=(0, 2)), 0.025)
    )


def metrics(raw: Row) -> Row:
    data = {m: np.asarray(v) for m, v in raw["data"].items()}
    out: Row = {}
    for m, d in data.items():
        a = d[:, 0]
        base = "restart" if m in EDITS else "restarts"
        target = data[base][:, 0]
        delta = a - target
        r: Row = dict(
            avg=float(a.mean()),
            ok=float(d[:, 1].sum()),
            family=a.reshape(-1, 4).mean(0).tolist(),
            delta=float(delta.mean()),
            worst=float(delta.reshape(-1, 4).mean(0).min()),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            lower=lower(delta),
        )
        r["part"] = bool(r["delta"] > 0 and r["ok"] >= data[base][:, 1].sum())
        if m in METHODS:
            r["changed"] = sum(j != k for _, j, k in raw["choices"][m])
            for ref, label in [("flat", "fixed"), (m + "_blind", "feedback")]:
                z = a - data[ref][:, 0]
                r[label] = float(z.mean())
                r[label + "_lower"] = lower(z)
            r["screen"] = bool(
                r["part"]
                and r["worst"] >= -2
                and a.mean() > data["random"][:, 0].mean()
            )
            r["adaptive"] = bool(r["screen"] and r["fixed"] > 0 and r["feedback"] > 0)
        out[m] = r
    return out


def evaluate(stage: str) -> Row:
    model = load("policies")["model"]
    raw = compare([load(f"trial_{i}") for i in ids(stage)], model)
    out = metrics(raw)
    for m in ["base", "long", "restarts", "random", "oracle", *METHODS, *EDITS]:
        r = out[m]
        print(
            stage,
            m,
            round(r["avg"], 3),
            round(r["ok"], 1),
            round(r["delta"], 3),
            round(r["lower"], 3),
            round(r["worst"], 2),
            round(r.get("feedback", 0), 3),
            r.get("screen", r["part"]),
            r.get("adaptive", ""),
            flush=True,
        )
    return dict(metrics=out, **raw)


def leaders(out: Row) -> Row:
    ranked = sorted(METHODS, key=lambda k: -out[k]["avg"])
    return dict(
        portfolio=[k for k in ranked if out[k]["screen"]],
        adaptive=[k for k in ranked if out[k]["adaptive"]],
        parts=[k for k in EDITS if out[k]["part"]],
        first=ranked[0],
    )


def decide(w: Row, conf: Row) -> Row:
    parts = [k for k in w["parts"] if conf[k]["part"]]
    sold = [
        k
        for k in w["portfolio"]
        if conf[k]["screen"]
        and conf[k]["lower"] > 0
        and conf[k]["avg"] > conf["long"]["avg"]
    ]
    learned = [
        k
        for k in w["adaptive"]
        if k in sold
        and conf[k]["adaptive"]
        and min(conf[k]["feedback_lower"], conf[k]["fixed_lower"]) > 0
    ]
    return dict(
        parts=parts,
        portfolio=sold,
        adaptive=learned,
        primary=w["portfolio"][:1],
        adaptive_primary=w["adaptive"][:1],
    )


if __name__ == "__main__":
    import sys

    save("judge", files(["judge.py", "methods.py"]))
    for stage in sys.argv[1:]:
        if stage == "confirm":
            w = load("screen")["leaders"]
        obj = evaluate(stage)
        verdict = (
            leaders(obj["metrics"]) if stage == "screen" else decide(w, obj["metrics"])
        )
        print(verdict)
        save(stage, dict(leaders=verdict, **obj))
