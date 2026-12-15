from __future__ import annotations
from typing import Any
from fractions import Fraction
from copy import deepcopy
import hashlib
import json
from contracts import ContractViolationError

Row = dict[str, Any]


def key(data: object) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def witness(raw: Row, x: list[int]) -> Row:
    if len(x) != raw["n_vars"] or any(
        type(v) is not int or not 0 <= v < d
        for v, d in zip(x, raw["domains"], strict=True)
    ):
        raise ContractViolationError("bad assignment")
    lin = sum(
        sum(Fraction(str(c)) * x[i] for i, c in rule["terms"])
        > Fraction(str(rule["rhs"])) + Fraction(1, 10**9)
        for rule in raw["linear_le_constraints"]
    )
    eq = sum(x[i] == x[j] for i, j in raw["neq_edges"])
    dup = sum(
        len(group) - len({x[i] for i in group}) for group in raw["alldiff_groups"]
    )
    return dict(
        assignment=key(x), linear=lin, collisions=eq + dup, feasible=lin + eq + dup == 0
    )


def repair(kind: str, genome: Row, e: Row) -> Row:
    # Severity drives continuous changes even when multiple cases need the same operator.
    g = deepcopy(genome)
    if kind == "hard":
        violation = e["violations"] + e["magnitude"]
        gap = violation / (1 + violation)
        g["tabu_tenure_scale"] = round(0.25 + 0.85 * gap, 6)
        g["penalty_weight"] = round(20 + 160 * gap, 6)
        if violation:
            g["moves"] = list(dict.fromkeys(["repair_violation", *g["moves"]]))[:5]
            g["init_mode"] = "feasible_first"
            g["eval_steps"] = int(360 + 400 * gap)
        else:
            g["moves"] = list(dict.fromkeys(["guided_descent", *g["moves"]]))[:5]
            g["polish_sweeps"] = min(3, g["polish_sweeps"] + 1)
            g["ruin_frac"] = round(0.015 + 0.08 / (1 + abs(e["score"]) / 50), 6)
    else:
        ce = e["ce"]
        over = e["overconfidence"]
        risk = ce / (1.0 + ce)
        g["prob_floor"] = round(0.02 + 0.14 * over + 0.05 * risk, 6)
        g["laplace_alpha"] = round(0.2 + 1.2 * risk, 6)
        g["integration"] = "bma"
        g["explore_policy"] = "recent_reprobe" if over > 0 else "uncovered_first"
        addition = "recency_window" if over > 0 else "junta2"
        g["model_families"] = list(dict.fromkeys([*g["model_families"], addition]))
    return g


def target(
    cases: dict[str, dict[str, Row]], parent: str, params: Row
) -> tuple[str, Row]:
    label = params.get("weakest_task_id")
    if not isinstance(label, str) or label not in cases.get(parent, {}):
        raise ContractViolationError("counterexample must be measured on this parent")
    return label, deepcopy(cases[parent][label])
