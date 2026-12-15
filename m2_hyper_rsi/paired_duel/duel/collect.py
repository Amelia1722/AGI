from __future__ import annotations
import sys
import importlib
import random
import time
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forge"))
from runner import data, load, gpu, digest
from interface import Trial, Part, Proposal, Editor
from probe import batch, persist, instrument, LIMIT
from induce import validate

Row = dict[str, Any]
OLD = HERE.parent / "forgedata"
OUT = HERE.parent / "dueldata"
IDS = dict(
    first=("g0", 1),
    archive=("g0", 2),
    f1=("f1", 2),
    f2=("f2", 4),
    f3=("f3", 4),
    h2=("h2", 4),
    h3=("h3", 4),
)


def check(v: bool, reason: str) -> None:
    if not v:
        raise ValueError(reason)


def generate(alt: bool) -> dict[str, str]:
    ctx = data(OLD, alt)
    result = {}
    for arm, (name, idx) in IDS.items():
        hist = []
        traj = load(OLD / ("train_" + name) / "trajectory.json")
        for row in traj[: idx - 1]:
            r = row["proposal"]
            p = r["proposal"]
            hist.append(
                Trial(
                    Proposal(p["code"], Part(**p["part"]), p["note"]),
                    tuple(r["gains"]),
                    tuple(r["counts"]),
                    tuple(r["magnitudes"]),
                )
            )
        edit: Editor = importlib.import_module(name).propose
        # Replay the recipe, rebuilding prior code identities on the new parent.
        built: list[Trial] = []
        for t in hist:
            q = edit(replace(ctx, history=tuple(built)))
            check(q.part == t.proposal.part, "part")
            built.append(replace(t, proposal=q))
        result[arm] = edit(replace(ctx, history=tuple(built))).code
        if not alt:
            check(
                result[arm] == traj[idx - 1]["proposal"]["proposal"]["code"], "source"
            )
    check(len(set(result.values())) == len(result), "collision")
    from arena import Arena

    Arena(Path("D:/AI/AGI"), "azr")
    from r3e_evolve_retry1 import audit_genome_ast

    for arm, code in result.items():
        check(audit_genome_ast(code, max_lines=550)[0], arm)
    return result


def run(stage: str, seeds: list[int], codes: dict[str, str], repeat: int = 1) -> None:
    path = OUT / (stage + ".json")
    rows: list[Row] = load(path) if path.exists() else []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for seed in seeds:
            for rep in range(repeat):
                names = list(codes)
                random.Random(seed + rep).shuffle(names)
                for arm in names:
                    code = codes[arm]
                    key = digest(code.encode())
                    cached = [
                        r
                        for r in rows
                        if (r["seed"], r["hash"], r["rep"]) == (seed, key, rep)
                    ]
                    if cached:
                        check([r["task"] for r in cached] == list(range(4)), "cache")
                        continue
                    mb = gpu()
                    check(mb <= 9216, "gpu")
                    results = batch(ex, seed, code)
                    for r in results:
                        check(r["hash"] == key, "key")
                        validate(r["evidence"])
                    rows.extend(dict(arm=arm, rep=rep, gpu=mb, **r) for r in results)
                    persist(path, rows)
                    print(
                        stage,
                        seed,
                        rep,
                        arm,
                        len(rows),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )


if __name__ == "__main__":
    a, b = generate(False), generate(True)
    print(
        [(k, len(v.splitlines()), len(b[k].splitlines())) for k, v in a.items()],
        flush=True,
    )
    run("smoke", [732401], dict(wall=a["first"], work=instrument(a["first"], LIMIT)), 3)
