from __future__ import annotations
import random
import time
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from dataset import TEST
from forks import OUT, Row, HERE, check
from runner import sha
from arena import load, digest, Arena
from probe import ROOT, batch, persist
from experiment_train import gpu
from induce import validate
from trial_m1 import freeze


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


if __name__ == "__main__":
    for k, h in load(OUT / "learner.json")["files"].items():
        check(sha(HERE / k) == h, "lock")
    run("test", TEST, load(OUT / "solvers.json"))
