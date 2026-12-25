from __future__ import annotations
import time
import random
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from source import HERE, OUT, SOURCE, base, Row
from runner import sha
from arena import load, digest, Arena
from interface import once
from probe import batch, persist, ROOT
from trial_m1 import freeze
from experiment_train import gpu
from induce import validate
from rules import build, ROOTS, Rule

FIT = [873721, 873727, 873739, 873743]
TEST = [873811, 873821, 873839, 873853, 873871, 873877]


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def run(stage: str, seeds: list[int], codes: dict[str, str]) -> list[Row]:
    Arena(ROOT, "azr")
    from r3e_evolve_retry1 import audit_genome_ast

    for n, c in codes.items():
        check(audit_genome_ast(c, max_lines=550)[0], n)
    check(len(set(codes.values())) == len(codes), "duplicate")
    freeze(OUT, stage + "_code", codes)
    path = OUT / (stage + ".json")
    rows: list[Row] = load(path) if path.exists() else []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s in seeds:
            order = list(codes)
            random.Random(s).shuffle(order)
            for arm in order:
                actual = s + 10000 if arm == "restart" else s
                c = codes[arm]
                done = [r for r in rows if r["arm"] == arm and r["pair"] == s]
                if not done:
                    mb = gpu()
                    check(mb <= 9216, "gpu")
                    done = [
                        dict(pair=s, arm=arm, gpu=mb, **r) for r in batch(ex, actual, c)
                    ]
                    rows.extend(done)
                    persist(path, rows)
                check([r["task"] for r in done] == list(range(4)), "coverage")
                for r in done:
                    check(
                        r["hash"] == digest(c.encode()) and r["seed"] == actual,
                        "identity",
                    )
                    validate(r["evidence"])
                print(
                    stage,
                    s,
                    arm,
                    round(mean(r["evidence"]["score"] for r in done), 3),
                    len(rows),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    return rows


def rank(rows: list[Row], rules: dict[str, Rule]) -> list[str]:
    return sorted(
        rules,
        key=lambda n: -mean(r["evidence"]["score"] for r in rows if r["arm"] == n),
    )


def offspring(rows: list[Row]) -> dict[str, Rule]:
    leader = ROOTS[rank(rows, ROOTS)[0]]
    # Crossover of independent state and temporal branches. Change the leader's reward horizon.
    return {"cross": Rule(True, True), "peak": replace(leader, width=16, peak=True)}


def original() -> dict[str, str]:
    return dict(
        f3=base("transfer"), **{k: build("transfer", r) for k, r in ROOTS.items()}
    )


def panel(best: Rule, parent: Rule) -> dict[str, str]:
    c = base("training")
    no = once(c, "credit[j]/uses[j]+", "0.0+")
    return dict(
        f3=c,
        off=no,
        restart=load(SOURCE)["training"]["first"],
        fixed=build("training", parent),
        child=build("training", best),
        ablate=build("training", best, True),
    )


def main() -> None:
    freeze(
        OUT,
        "plan",
        dict(
            source=sha(SOURCE),
            locked={
                n: sha(HERE / n) for n in ("source.py", "rules.py", "experiment.py")
            },
            fit=FIT,
            test=TEST,
            roots={n: asdict(r) for n, r in ROOTS.items()},
            rule="AZR Train only. 5s 9.5s timeout. Train on step2, replay on original parent. Highest mean child vs highest mean root, unchanged F3, its zero-credit control, own credit ablation, G0 first with another seed. Require direct paired mean > 1, worst task >= -1, >=5/6 seed wins and no feasibility loss vs EACH. No promotion beyond screen.",
        ),
    )
    r = run("roots", FIT, original())
    children = offspring(r)
    k = rank(r, ROOTS)[0]
    freeze(
        OUT,
        "birth",
        dict(
            parent=k,
            roots=sha(OUT / "roots.json"),
            children={n: asdict(v) for n, v in children.items()},
        ),
    )
    cr = run("children", FIT, {n: build("transfer", v) for n, v in children.items()})
    w = rank(cr, children)[0]
    freeze(OUT, "pick", dict(parent=k, winner=w, children=sha(OUT / "children.json")))
    run("test", TEST, panel(children[w], ROOTS[k]))


if __name__ == "__main__":
    main()
