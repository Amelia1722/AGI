from __future__ import annotations
from pathlib import Path
from statistics import mean
import sys
from typing import Any
import torch
from trial import ARMS, SEEDS, EPOCHS, locked
from pilot import DEV
from bridge import load, save, sha
from verify import compare
from vm import validate
from bounded import Bounded
from paired_live import constant

Names = ("random", *ARMS, "unchanged_host")
Row = dict[str, Any]


def summarize(rows: list[Row]) -> Row:
    if [r["index"] for r in rows] != list(range(SEEDS)):
        raise ValueError("lineages")
    stats: Row = {}
    auc: list[list[float]] = []
    for i, name in enumerate(Names):
        vals = {
            k: [mean(float(f[k][i]) for f in r["folds"]) for r in rows]
            for k in ("auc", "final", "regression", "worst")
        }
        auc.append(vals["auc"])
        arm: Row = {k: mean(v) for k, v in vals.items()}
        for start, label in [(0, "cold"), (16, "warm")]:
            arm[label] = mean(
                float(v)
                for r in rows
                for f in r["folds"]
                for v in f["host_auc"][i][start : start + 16]
            )
        arm["worlds"] = [
            mean(float(r["folds"][int(j < 4)]["per_world"][i][j % 4]) for r in rows)
            for j in range(8)
        ]
        if i < 5:
            arm["direct"] = mean(
                float(f["direct"][i]) for r in rows for f in r["folds"]
            )
        stats[name] = arm
    contrasts = {Names[i]: compare(auc[4], auc[i]) for i in (0, 1, 2, 3, 5)}
    interaction = compare(
        [x - y for x, y in zip(auc[4], auc[3])], [x - y for x, y in zip(auc[2], auc[1])]
    )
    passed = all(
        contrasts[n]["delta"] > 0
        and contrasts[n]["paired_sign_flip_p"] < 0.01
        and stats["self_child"]["regression"] <= stats[n]["regression"]
        for n in ("random", "fixed_child", "self_direct")
    )
    return dict(
        arms=stats,
        self_child_vs=contrasts,
        interaction=interaction,
        criterion=passed,
        peak_mib=max(r["gpu"]["peak_allocated_mib"] for r in rows),
    )


def audit(rows: list[Row]) -> list[int]:
    counts = [0] * 4
    for r in rows:
        base = r["programs"][0]
        state = [base] * 4
        if len(r["trace"]) != EPOCHS:
            raise ValueError("epochs")
        for h in r["trace"]:
            if h["parents"] != state or h["writers"] != [
                base,
                state[1],
                base,
                state[3],
            ]:
                raise ValueError("writer")
            for i, g in enumerate(h["new"]):
                validate(g)
                pick = h["selected"][i]
                if pick != h["fitness"][i].index(max(h["fitness"][i])) or sum(
                    a != b for a, b in zip(state[i], g, strict=True)
                ) != int(pick != 0):
                    raise ValueError("selection")
                counts[i] += int(pick != 0)
            state = h["new"]
        if state != r["programs"][1:]:
            raise ValueError("chain")
    return counts


def live(rows: list[Row]) -> Row:
    scores = {(r["arm"], r["idx"]): r["score"] for r in rows}
    result: Row = {}
    for n in sorted({r["arm"] for r in rows}):
        delta = [scores[n, i] - scores["parent", i] for i in range(8)]
        result[n] = dict(mean_delta=mean(delta), worst=min(delta), delta=delta)
    return result


def run(out: Path) -> None:
    fit = load(out / "lock.json")
    target = load(out / "transfer.json")
    bound = load(out / "bounded.json")
    if fit["hashes"] != locked() or not target["lock"] == bound["lock"] == sha(
        (out / "lock.json").read_bytes()
    ):
        raise ValueError("lock")
    if load(out / "plan.json")["source"] != sha((out / "sym.json").read_bytes()):
        raise ValueError("source")
    j = Bounded(out, "causal", DEV)
    constants = (
        j.score(torch.tensor([constant(True), constant(False)], device=DEV))
        - j.reference
    ).tolist()
    a = summarize(target["rows"])
    b = summarize(bound["rows"])
    changes = audit(fit["rows"])
    result = dict(
        source_reused=summarize(fit["source"]),
        primary=a,
        exploratory=b,
        constant_plus_minus=constants,
        changes=dict(zip(ARMS, changes)),
        live=live(load(out / "live_scores.json")),
        bounded_live=live(load(out / "bounded_scores.json")),
        unique_live=len(load(out / "paired_live.json")),
        formal_promotion=False,
        scope="M1 calibration only. Train8, paired search seeds, not independent domains. Live first lineage first host first start.",
        lock=target["lock"],
    )
    save(out / "summary.json", result)
    for s in (a, b):
        print(
            s["criterion"],
            [
                (k, round(v["delta"], 4), v["wins"], v["paired_sign_flip_p"])
                for k, v in s["self_child_vs"].items()
            ],
            s["interaction"]["paired_sign_flip_p"],
        )
    print(changes, list(map(mean, constants)))
    for k in ("live", "bounded_live"):
        print({n: round(x["mean_delta"], 4) for n, x in result[k].items()})


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]))
