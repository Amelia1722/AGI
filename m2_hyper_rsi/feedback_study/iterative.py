from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "m2_v2_hyper_rsi"))
import time
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from typing import Any
from study_io import OUT, Row, make, sha, load, save, require
from contracts import ImmutableEnvAPI
from experiment import trial
import graph

SEEDS = (307, 311, 313)
ARMS = ("live", "edit1", "edit2", "open", "uniform", "e0")


class Shadow(ImmutableEnvAPI):
    def __init__(self, seed: int) -> None:
        self.source = make("I", seed)
        self.samples: list[Row] = []
        super().__init__(self.source, 24, 60)

    def apply_operator(self, parent_ids: list[str], op_kind: str, params: Row) -> str:
        prev = self.samples[-1]["op"] if self.samples else "start"
        parent = parent_ids[0]
        label = params["weakest_task_id"]
        donor = max(
            (p for p in self.eval_history if p.candidate_id != parent),
            key=lambda p: p.score_per_task[label],
        )
        scores: Row = {}
        for op in graph.OPS:
            if op == op_kind:
                continue
            a = deepcopy(self.source)
            ids = [parent, donor.candidate_id] if op == "crossover" else [parent]
            child = a.apply_operator(ids, op, dict(params))
            pkt = a.evaluate(child)
            pkt.validate()
            require(not pkt.disclosure.crash_count, "shadow crash")
            scores[op] = pkt.score_mean
        self.samples.append(
            dict(
                prev=prev,
                op=op_kind,
                parent=parent,
                label=label,
                scores=scores,
                params=params,
            )
        )
        return super().apply_operator(parent_ids, op_kind, params)


def generation(plan: graph.Plan, seeds: tuple[int, ...]) -> Row:
    data: list[Row] = []
    for seed in seeds:
        env = Shadow(seed)
        graph.search(env, 24, seed, plan)
        require(len(env.samples) == 21, "history")
        for sample, p in zip(env.samples, env.eval_history[3:], strict=True):
            require(not p.disclosure.crash_count, "actual crash")
            sample["scores"][sample["op"]] = p.score_mean
            sample["seed"] = seed
            sample["baseline"] = next(
                q.score_mean
                for q in env.eval_history
                if q.candidate_id == sample["parent"]
            )
            data.append(sample)
    new = deepcopy(plan)
    for state in plan:
        group = [r for r in data if r["prev"] == state]
        if group:

            def utility(op: str) -> float:
                return float(
                    mean(max(0.0, r["scores"][op] - r["baseline"]) for r in group)
                )

            new[state] = sorted(
                dict.fromkeys([*plan[state], *graph.OPS]), key=utility, reverse=True
            )[:2]
    return dict(old=plan, new=new, data=data)


def test(pair: tuple[str, int]) -> None:
    d, seed = pair
    plans = load("edits")["plans"]
    for arm in ARMS:
        name = f"next_{d}_{seed}_{arm}"
        if (OUT / (name + ".json")).exists():
            load(name)
            continue
        save(name, trial(d, seed, arm, plans.get(arm, plans["live"])))


def main() -> None:
    start = time.perf_counter()
    if not (OUT / "edits.json").exists():
        base = load("design")["plans"][1]
        first = generation(base, (131, 137, 139))
        second = generation(first["new"], (149, 151, 157))
        plans = dict(live=base, edit1=first["new"], edit2=second["new"])
        print(plans, flush=True)
        save(
            "edits",
            dict(
                plans=plans,
                rounds=[first, second],
                src=sha(Path(__file__)),
                arms=ARMS,
                seeds=SEEDS,
                seconds=time.perf_counter() - start,
            ),
        )
    require(load("edits")["src"] == sha(Path(__file__)), "source drift")
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(test, [(d, s) for d in ("I", "E") for s in SEEDS]))


if __name__ == "__main__":
    main()
