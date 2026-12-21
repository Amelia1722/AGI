from __future__ import annotations

from math import isfinite
from statistics import fmean, stdev
from typing import Any

from .ir_spec import Fault
from .meta_policy import AST, DAG, ENUM, RANDOM, SA

ORDER = (DAG, AST, ENUM)
ERRORS = (
    "ISOLATION_VIOLATION",
    "PREREQ_MISSING_OR_HASH_MISMATCH",
    "PREREQ_GATE_FAILED",
    "ENV_NON_FINITE",
    "INVALID_SCALE_DENOMINATOR",
    "GENERATOR_INVALID_CANDIDATE",
    "PARITY_BROKEN",
    "BASELINE_INELIGIBLE",
    "WEAK_BASELINE_SCORE",
    "NO_SURVIVING_SYNTHESIS_ARM",
    "CAUSAL_AUDIT_ERROR",
)
VALIDITIES = (
    "INVALID_ISOLATION",
    "INVALID_PREREQ",
    "INVALID_PREREQ",
    "INVALID_ENV_OR_SCALE",
    "INVALID_ENV_OR_SCALE",
    "INVALID_PARITY_OR_GENERATOR",
    "INVALID_PARITY_OR_GENERATOR",
    "INVALID_WEAK_BASELINE",
    "INVALID_WEAK_BASELINE",
    "VALID",
    "VALID",
)


def initial() -> dict[str, Any]:
    return dict(
        primary_error="NONE",
        comparison_validity="NOT_RUN",
        selection_result="NOT_RUN",
        closed_loop_status="NOT_RUN",
        state_contribution_status="NOT_RUN",
        winner=None,
    )


def fail(report: dict[str, Any], code: str) -> None:
    prev = report["primary_error"]
    if prev != "NONE" and ERRORS.index(prev) <= ERRORS.index(code):
        return
    report.update(
        primary_error=code, comparison_validity=VALIDITIES[ERRORS.index(code)]
    )
    if code == "NO_SURVIVING_SYNTHESIS_ARM":
        report["selection_result"] = code
    if (
        report["selection_result"] == "WINNER_SELECTED"
        and report["closed_loop_status"] == "NOT_RUN"
    ):
        report.update(
            closed_loop_status="INVALID_EXECUTION",
            state_contribution_status="INVALID_EXECUTION",
        )


def scale(r: float, base: float, ref: float) -> float:
    if not isfinite(ref - base) or ref <= base:
        raise Fault("INVALID_SCALE_DENOMINATOR")
    if not isfinite(r):
        raise Fault("ENV_NON_FINITE")
    return 100.0 * (r - base) / (ref - base)


def baseline(rows: list[list[float]]) -> float:
    if any(len(v) != 16 for v in rows):
        raise Fault("PARITY_BROKEN")
    means = list(map(fmean, rows))
    if not all(map(isfinite, means)):
        raise Fault("ENV_NON_FINITE")
    return max(means)


def aggregate(
    scores: dict[str, list[float]], ops: int, size: float, eligible: bool
) -> dict[str, Any]:
    if len(scores) != 2 or any(
        len(v) != 3 or not all(map(isfinite, v)) for v in scores.values()
    ):
        raise Fault("PARITY_BROKEN")
    q = {e: fmean(v) for e, v in scores.items()}
    sd = {e: stdev(v) for e, v in scores.items()}
    return dict(
        Q_e=q,
        sigma_e=sd,
        Q_mean=fmean(q.values()),
        mean_sd=fmean(sd.values()),
        worst=min(q.values()),
        total_ir_ops=ops,
        N_uniq=size,
        eligible=eligible,
    )


def check_controls(eligible: dict[str, bool]) -> None:
    if not all(eligible.get(a) is True for a in (RANDOM, SA)):
        raise Fault("BASELINE_INELIGIBLE")


def select(stats: dict[str, Any]) -> str:
    check_controls({a: v["eligible"] for a, v in stats.items()})
    strong, random = stats[SA], stats[RANDOM]
    if strong["worst"] <= 0 or strong["Q_mean"] < random["Q_mean"] + 3:
        raise Fault("WEAK_BASELINE_SCORE")
    pool = [
        a
        for a in ORDER
        if stats[a]["eligible"]
        and stats[a]["worst"] > 0
        and stats[a]["Q_mean"] >= random["Q_mean"] + 5
        and stats[a]["Q_mean"] >= strong["Q_mean"] - 1
    ]
    if not pool:
        raise Fault("NO_SURVIVING_SYNTHESIS_ARM")
    peak = max(stats[a]["Q_mean"] for a in pool)

    def key(a: str) -> tuple[float, ...]:
        t = stats[a]
        return t["mean_sd"], -t["worst"], t["total_ir_ops"], t["N_uniq"], ORDER.index(a)

    return min((a for a in pool if peak - stats[a]["Q_mean"] <= 1.0), key=key)


MODES = (
    "CTRL_FIXED_OPEN_LOOP",
    "CTRL_RANDOM_ACT",
    "ABL_OBS_ZERO_ALL",
    "ABL_OBS_ZERO_POST0",
    "ABL_OBS_SHUFFLE_POST0",
    "ABL_STATE_FREEZE",
)


def causal_status(
    rows: dict[str, dict[str, tuple[float, float | None]]],
    stateful_envs: tuple[str, ...] | None = None,
) -> tuple[str, str]:
    required = set(rows if stateful_envs is None else stateful_envs)
    if len(rows) != 2 or not required or not required <= rows.keys():
        raise Fault("CAUSAL_AUDIT_ERROR")
    verified = state = True
    for env, data in rows.items():
        for i, k in enumerate(MODES):
            if k not in data:
                raise Fault("CAUSAL_AUDIT_ERROR")
            r, a = data[k]
            if not isfinite(r) or (i >= 2 and a is None) or (a is not None and not isfinite(a)):
                raise Fault("CAUSAL_AUDIT_ERROR")
            if i == 5:
                if env in required:
                    state &= r > 0 and a is not None and a > 0
            else:
                verified &= r > 0 and (i < 3 or (a is not None and a > 0))
    return (
        "VERIFIED" if verified else "UNVERIFIED",
        "OBSERVED" if state else "UNOBSERVED",
    )
