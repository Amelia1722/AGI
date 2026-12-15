from __future__ import annotations
import math
import random
from typing import Any
from contracts import FeedbackPacket, EngineOutput

OPS = ("mutate", "simplify", "crossover", "counterexample_patch")
Plan = dict[str, list[str]]
PLAN: Plan = {}


def run_engine(env_api: Any, budget: int, seed: int) -> EngineOutput:
    return search(env_api, budget, seed, PLAN)


def search(
    env_api: Any, budget: int, seed: int, plan: Plan, mode: str = "live"
) -> EngineOutput:
    rng = random.Random(seed)
    archive: list[FeedbackPacket] = [
        env_api.evaluate(i) for i in env_api.get_initial_pool()
    ]
    counts = dict.fromkeys(OPS, 0)
    value = dict.fromkeys(OPS, 0.0)
    branches = set()
    prev = "start"
    last = ""
    step = 0
    while env_api.budget_remaining:
        parent = max(archive, key=lambda p: p.score_mean)
        if parent.score_per_task:
            gap = {
                k: max(p.score_per_task[k] for p in archive) - v
                for k, v in parent.score_per_task.items()
            }
        else:
            raise ValueError("missing tasks")
        if max(gap.values()) > 0:
            label = max(gap, key=lambda k: gap[k])
            branches.add("regret")
        else:
            label = min(gap, key=lambda k: parent.score_per_task[k])
            branches.add("weak")
        if mode == "wrong":
            label = max(gap, key=lambda k: parent.score_per_task[k])
        donor = max(
            (p for p in archive if p != parent), key=lambda p: p.score_per_task[label]
        )
        pool = plan.get(prev, list(OPS))
        if mode == "open":
            pool = list(OPS)
        if mode == "frozen":
            op = pool[0]
        else:
            op = max(
                pool,
                key=lambda o: (
                    value[o] / (1 + counts[o])
                    + math.sqrt(math.log(step + 2) / (1 + counts[o]))
                ),
            )
        branches.add("pair" if op == "crossover" else "single")
        parents = [parent.candidate_id]
        if op == "crossover":
            parents.append(donor.candidate_id)
        cid = env_api.apply_operator(
            parents,
            op,
            dict(seed=rng.randrange(10**9), step=step, weakest_task_id=label),
        )
        child = env_api.evaluate(cid)
        archive.append(child)
        gain = child.score_mean - parent.score_mean
        local = child.score_per_task[label] - parent.score_per_task[label]
        reward = math.tanh(gain) + 0.25 * math.tanh(local)
        counts[op] += 1
        value[op] += reward
        if last and parent.candidate_id == last and mode != "short":
            value[prev] += 0.5 * reward
        env_api.log_archive(
            dict(
                step=step,
                op=op,
                prev=prev,
                parents=parents,
                child=cid,
                label=label,
                gain=gain,
                local=local,
                reward=reward,
                value=value,
                pool=pool,
            )
        )
        prev = op
        last = cid
        step += 1
    best = max(archive, key=lambda p: p.score_mean).candidate_id
    return EngineOutput(
        best,
        {best: 1.0},
        tuple(p.candidate_id for p in archive),
        dict(
            ops_used=[o for o in counts if counts[o]],
            op_counts=counts,
            dynamic_branches_fired=sorted(branches),
            qd_niches_active=False,
        ),
    )
