"""Descriptive, paired Train checks. Never opens a holdout or calls a model."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    8: ("m2_v8_evolve", "fce13ea34180d8f9c2abf03b8fb268c69b10a483d45bc878267ca44c10739485"),
    13: ("m2_v13_pure", "8f190c88e79489a2e89df82a981a0715fd553546fbfd91e61e3017bbcf01f501"),
}


@dataclass(frozen=True)
class Outcome:
    task: str
    solved: bool
    cost: tuple[int, ...]
    tag: str


def normalize(arm: dict[str, Any], version: int) -> list[Outcome]:
    if version == 8:
        caps = (arm["budget_evals_per_task"],)
        totals = (arm["total_evals"],)
        expected = (64, (240,))
        solved = arm["exact_solved_count"]
    elif version == 13:
        caps = (arm["budget_llm_per_task"], arm["budget_eval_per_task"])
        totals = (arm["total_llm_calls"], arm["total_sandbox_evals"])
        expected = (24, (8, 24))
        solved = arm["n_solved"]
        if arm["total_state_errors"] or arm["budget_violations"] or arm["wiring_warnings"]:
            raise ValueError("Invalid Train evidence")
    else:
        raise ValueError("Unsupported version")
    rows: list[Outcome] = []
    for r in arm["per_task"]:
        value = r["eval_exact_solve"]
        if version == 8:
            if type(value) not in (float, int) or value not in (0, 100):
                raise ValueError("Expected 0/100")
            cost = (r["evals_used"],)
            tag = ""
        else:
            if type(value) is not bool:
                raise ValueError("Expected boolean")
            cost = (r["llm_calls_used"], r["sandbox_evals_used"])
            if cost[1] != r["eval_public_used"] + r["sandbox_run_used"]:
                raise ValueError("Primitive evaluation counts disagree")
            tag = r["trace_summary"]["strategy_tag"]
        if any(type(x) is not int or not 0 <= x <= cap for x, cap in zip(cost, caps, strict=True)):
            raise ValueError("Primitive budget violation")
        rows.append(Outcome(r["task_id"], bool(value), cost, tag))
    if (len(rows), caps) != expected or arm["total_rpc_errors"] or len({r.task for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicated sample")
    if tuple(map(sum, zip(*(r.cost for r in rows)))) != totals or sum(r.solved for r in rows) != solved:
        raise ValueError("Inconsistent totals")
    return rows


def diagnose(version: int) -> dict[str, object]:
    folder, digest = SOURCES[version]
    raw = (ROOT / "sandbox_outputs" / folder / f"evolver_v{version}_ckpt.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Train checkpoint changed")
    state = json.loads(raw)
    old = normalize(state["m0_fair_metrics" if version == 8 else "m0_metrics"], version)
    new = normalize(state["best_metrics"], version)
    pairs = list(zip(old, new, strict=True))
    if any(a.task != b.task for a, b in pairs):
        raise ValueError("Different task streams")
    wins = [b for a, b in pairs if b.solved and not a.solved]
    losses = [b for a, b in pairs if a.solved and not b.solved]
    kept = [(a, b) for a, b in pairs if a.solved and b.solved]
    return {
        "train_version": version, "sha256": digest,
        "promotions": [h["step"] for h in state["history"] if h["promoted"]],
        "initial_and_final_solved": [sum(x.solved for x in arm) for arm in (old, new)],
        "gained": len(wins), "lost": len(losses), "retained": len(kept),
        "units": ["eval"] if version == 8 else ["llm", "eval"],
        "total_cost": [list(map(sum, zip(*(x.cost for x in arm)))) for arm in (old, new)],
        "retained_cost_delta": [sum(b.cost[i] - a.cost[i] for a, b in kept) for i in range(len(old[0].cost))],
        "tags": dict(Counter(x.tag for x in new if x.tag)),
        "gain_tags": dict(Counter(x.tag for x in wins if x.tag)),
        "loss_tags": dict(Counter(x.tag for x in losses if x.tag)),
        "convergence": None, "zero_regression_rate": None,
    }


if __name__ == "__main__":
    print(json.dumps([diagnose(8), diagnose(13)], indent=2))
