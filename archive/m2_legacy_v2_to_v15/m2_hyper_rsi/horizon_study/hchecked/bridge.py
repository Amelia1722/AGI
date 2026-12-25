from __future__ import annotations
import sys
import ast
import random
import time
import math
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from baseline import OUT, HERE, DEV, TRANSFER, check
from hmodel import learn, panel
from runner import sha
from arena import load, digest, Arena
from probe import ROOT, batch, persist
from experiment_train import gpu
from induce import validate
from trial_m1 import freeze
from forks import Row

PACK = HERE.parent / "refpack/m2_v2_hyper_rsi"
sys.path.insert(0, str(PACK))
from contracts import ImmutableEnvAPI, FeedbackPacket, DisclosureRecord


class Host:
    def __init__(
        self, stage: str, codes: dict[str, str], ex: ProcessPoolExecutor
    ) -> None:
        self.stage = stage
        self.codes = codes
        self.ex = ex
        self.path = OUT / (stage + ".json")
        self.rows: list[Row] = load(self.path) if self.path.exists() else []

    def evaluate(self, candidate_id: str) -> FeedbackPacket:
        name, num = candidate_id.split("/")
        seed = int(num)
        src = self.codes[name]
        got = [r for r in self.rows if r["arm"] == name and r["pair"] == seed]
        if not got:
            mb = gpu()
            check(mb <= 9216, "gpu")
            got = [
                dict(pair=seed, arm=name, gpu=mb, **r)
                for r in batch(self.ex, seed, src)
            ]
            self.rows.extend(got)
            persist(self.path, self.rows)
        return packet(candidate_id, got, src)


def packet(cid: str, got: list[Row], src: str) -> FeedbackPacket:
    check([r["task"] for r in got] == list(range(4)), "grid")
    check(
        all(
            r["hash"] == digest(src.encode())
            and r["seed"] == r["pair"]
            and cid == r["arm"] + "/" + str(r["seed"])
            for r in got
        ),
        "identity",
    )
    evidence = [validate(r["evidence"]) for r in got]
    scores = {str(i): v.score for i, v in enumerate(evidence)}
    check(all(math.isfinite(v) for v in scores.values()), "score")
    return FeedbackPacket(
        cid,
        mean(scores.values()),
        scores,
        None,
        None,
        max(r["wall_ms"] for r in got),
        sum(isinstance(n, ast.stmt) for n in ast.walk(ast.parse(src))),
        DisclosureRecord(
            4, 4, False, 0, 0, 0.0, ("calibration_loss", "overconf_rate", "seed_spread")
        ),
        dict(feasible=sum(v.feasible for v in evidence), hash=got[0]["hash"]),
    )


def run(stage: str, seeds: list[int], codes: dict[str, str]) -> None:
    Arena(ROOT, "azr")
    from r3e_evolve_retry1 import audit_genome_ast

    for n, c in codes.items():
        check(audit_genome_ast(c, max_lines=550)[0], n)
    check(len(set(codes.values())) == len(codes), "duplicate")
    freeze(OUT, stage + "_code", codes)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as ex:
        host = Host(stage, codes, ex)
        env = ImmutableEnvAPI(host, len(seeds) * len(codes), max_wall_sec=600.0)
        for s in seeds:
            order = list(codes)
            random.Random(s).shuffle(order)
            for name in order:
                p = env.evaluate(name + "/" + str(s))
                env.log_archive(asdict(p))
                persist(OUT / (stage + "_ledger.json"), env.ledger_records())
                print(
                    stage,
                    s,
                    name,
                    round(p.score_mean, 3),
                    env.budget_used,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        check(
            env.budget_remaining == 0 and len(host.rows) == 4 * env.budget_used,
            "budget",
        )


def main() -> None:
    gate = learn()
    freeze(OUT, "gate", gate)
    freeze(
        OUT,
        "extension",
        dict(
            locked={
                k: sha(HERE / k) for k in ["baseline.py", "hmodel.py", "bridge.py"]
            },
            contract=sha(PACK / "contracts.py"),
            gate=sha(OUT / "gate.json"),
            rule="Adaptive vs each arm on both parents: mean >1, each task >=-1, 5/6 seed wins and no feasibility loss. No selection after first parent. Step1 uses identical frozen parameter values and decision code. Train only.",
        ),
    )
    for stage, seeds, t in [("dev", DEV, False), ("transfer", TRANSFER, True)]:
        run(stage, seeds, panel(gate, t))


if __name__ == "__main__":
    main()
