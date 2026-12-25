from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Any
import graph
import hyper_engine_e0 as e0
import hyper_engine_uniform as uniform
from contracts import ImmutableEnvAPI, audit_hyper_engine_code
from study_io import HERE, OUT, Row, require, make, save, load, sha
from adapter_m3_mock import M3MockAdapter

DEV = (101, 103, 107)
TEST = (211, 223, 227)
ARMS = ("e0", "legacy", "uniform", "open", "g1", "live", "frozen", "wrong", "short")
OPS = graph.OPS


def train(seed: int) -> Row:
    a = make("I", seed)
    env = ImmutableEnvAPI(a, 23, 60)
    init = [env.evaluate(i) for i in env.get_initial_pool()]
    p, q = sorted(init, key=lambda x: x.score_mean, reverse=True)[:2]
    rows: Row = {}

    def expand(parent: Any, step: int) -> Row:
        children: Row = {}
        for op in OPS:
            label = min(parent.score_per_task, key=parent.score_per_task.get)
            ids = [parent.candidate_id] + (
                [q.candidate_id] if op == "crossover" else []
            )
            cid = env.apply_operator(
                ids, op, dict(seed=seed + step, step=step, weakest_task_id=label)
            )
            children[op] = env.evaluate(cid)
        return children

    first = expand(p, 0)
    rows["start"] = {k: v.score_mean - p.score_mean for k, v in first.items()}
    for op, c in first.items():
        rows[op] = {k: v.score_mean - c.score_mean for k, v in expand(c, 1).items()}
    require(not any(x.disclosure.crash_count for x in env.eval_history), "train crash")
    return dict(
        rows=rows, packets=list(map(asdict, env.eval_history)), genomes=a._genomes
    )


def learn(data: list[Row], future: bool) -> graph.Plan:
    plan: graph.Plan = {}
    for state in ("start", *OPS):

        def utility(op: str) -> float:
            return sum(
                r["rows"][state][op]
                + (
                    0.5 * max(0.0, max(r["rows"][op].values()))
                    if future and state == "start"
                    else 0.0
                )
                for r in data
            )

        plan[state] = sorted(OPS, key=utility, reverse=True)[: (2 if future else 3)]
    return plan


def trial(d: str, seed: int, arm: str, plan: graph.Plan) -> Row:
    t = time.perf_counter()
    a = make(d, seed)
    a.legacy = arm == "legacy"
    env = ImmutableEnvAPI(a, 24, 60)
    if arm in ("legacy", "uniform", "e0"):
        out = (e0 if arm == "e0" else uniform).run_engine(env, 24, seed)
        audit = None
    else:
        out = graph.search(env, 24, seed, plan, arm)
        audit = audit_hyper_engine_code(
            (HERE / "graph.py").read_text(encoding="utf-8-sig"),
            require_structural_evolution=True,
            graph_trace=out.graph_trace,
        )
    h = env.eval_history
    best = max(h, key=lambda p: p.score_mean)
    bid = out.best_candidate_id
    require(
        env.budget_used == 24
        and best.score_mean == next(p.score_mean for p in h if p.candidate_id == bid),
        "budget or best",
    )
    require(
        not any(
            p.disclosure.crash_count
            or p.disclosure.timeout_count
            or p.disclosure.truncated
            for p in h
        ),
        "crash " + str((d, seed, arm)),
    )
    check = env.verify_formal(bid)
    require(check["checked"] == (d == "E"), "proof")
    elapsed = time.perf_counter() - t
    print(d, seed, arm, best.score_mean, round(elapsed, 1), flush=True)
    return dict(
        d=d,
        seed=seed,
        arm=arm,
        best=best.score_mean,
        output=asdict(out),
        seconds=elapsed,
        audit=audit,
        check=check,
        solutions=a._assignments[bid],
        ledger=env.ledger_records(),
        packets=list(map(asdict, h)),
        genomes=a._genomes,
    )


def batch(pair: tuple[str, int]) -> None:
    d, seed = pair
    plans = load("design")["plans"]
    for arm in ARMS:
        name = f"{d}_{seed}_{arm}"
        if (OUT / (name + ".json")).exists():
            load(name)
            continue
        save(name, trial(d, seed, arm, plans[0 if arm == "g1" else 1]))


def main() -> None:
    src = {
        p.name: sha(p)
        for p in HERE.glob("*.py")
        if p.name not in ("audit_study.py", "test_feedback.py")
    }
    if not (OUT / "design.json").exists():
        data = [train(s) for s in DEV]
        plans = [learn(data, b) for b in (False, True)]
        mock = ImmutableEnvAPI(M3MockAdapter(8, 101), 24, 60)
        proof = graph.search(mock, 24, 101, plans[1])
        save(
            "design",
            dict(
                src=src,
                data=data,
                plans=plans,
                dev=DEV,
                test=TEST,
                arms=ARMS,
                mock=asdict(proof),
            ),
        )
    require(load("design")["src"] == src, "source drift")
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(batch, [(d, s) for d in ("I", "E") for s in TEST]))


if __name__ == "__main__":
    main()
