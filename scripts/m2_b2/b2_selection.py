from __future__ import annotations

from math import isfinite, sqrt
from statistics import fmean, stdev
from typing import Any

from scripts.m2_core.ir_spec import Fault
from scripts.m2_core.meta_policy import RANDOM, SA
from scripts.m2_core.selection import MODES

type Data = dict[str, Any]
STATIC = "BASE_STATIC_PORTFOLIO"
ABL = "ABL_RANDOM_MACRO"
EVO = "ARM_MACRO_EVO"
CONTROLS = (RANDOM, SA, STATIC, ABL)
ARMS = (*CONTROLS, EVO)
MARGINS = dict(zip(CONTROLS, (5., 3., 3., 2.), strict=True))
SEARCH_LEN = 10
ERROR_VALIDITY = {
    "ISOLATION_VIOLATION": "INVALID_ISOLATION",
    "PREREQ_MISSING_OR_HASH_MISMATCH": "INVALID_PREREQ",
    "PREREQ_GATE_FAILED": "INVALID_PREREQ",
    "ENV_NON_FINITE": "INVALID_ENV_OR_SCALE",
    "INVALID_SCALE_DENOMINATOR": "INVALID_ENV_OR_SCALE",
    "GENERATOR_INVALID_CANDIDATE": "INVALID_PARITY_OR_GENERATOR",
    "PARITY_BROKEN": "INVALID_PARITY_OR_GENERATOR",
    "RUNTIME_INTERNAL_ERROR": "INVALID_RUNTIME_ERROR",
    "BASELINE_INELIGIBLE": "INVALID_CONTROL_BASELINE",
    "WEAK_BASELINE_SCORE": "INVALID_WEAK_BASELINE",
    "SYNTHESIS_ARM_INELIGIBLE": "INVALID_SYNTHESIS_WIRING",
    "NO_SURVIVING_SYNTHESIS_ARM": "VALID",
    "CAUSAL_AUDIT_ERROR": "VALID",
    "NONE": "NOT_RUN",
}
ERROR_PRIORITY = {code: i for i, code in enumerate(ERROR_VALIDITY, 1)}
B2_ERRORS = tuple(code for code in ERROR_VALIDITY if code != "NONE")
SYM, OSC = "SymbolicNguyen", "OscillatorDamping"
ENVS = (SYM, OSC)
OVERALL = ("B2_INVALID", "B2_VALID_NEGATIVE", "B2_PASS", "B2_WINNER_CAUSAL_UNVERIFIED")


def unset(status: str) -> Data:
    return dict(obs_dependence_status_by_env=dict.fromkeys(ENVS, status),
                closed_loop_status=status, state_contribution_status=status)


def initial() -> Data:
    return dict(primary_error="NONE", exception=None, comparison_validity=ERROR_VALIDITY["NONE"],
                selection_result="NOT_RUN", winner=None, **unset("NOT_RUN"))


def fail(report: Data, code: str) -> None:
    if ERROR_PRIORITY[report["primary_error"]] <= ERROR_PRIORITY[code]:
        return
    report.update(primary_error=code, comparison_validity=ERROR_VALIDITY[code])
    if code == "CAUSAL_AUDIT_ERROR":
        report.update(unset("INVALID_EXECUTION"))
        return
    status = "INVALID_EXECUTION" if code == "RUNTIME_INTERNAL_ERROR" else "NOT_RUN"
    report.update(winner=None, selection_result=code if code == "NO_SURVIVING_SYNTHESIS_ARM"
                  else "INVALID_COMPARISON", **unset(status))


def overall(r: Data) -> str:
    if r["comparison_validity"] != "VALID" or r["primary_error"] == "CAUSAL_AUDIT_ERROR":
        return OVERALL[0]
    if r["selection_result"] == "NO_SURVIVING_SYNTHESIS_ARM":
        return OVERALL[1]
    if (r["selection_result"] != "WINNER_SELECTED" or r["winner"] != EVO
            or r["primary_error"] != "NONE"):
        return OVERALL[0]
    statuses = [r["obs_dependence_status_by_env"][e] for e in ENVS] + [r["closed_loop_status"]]
    state = r["state_contribution_status"]
    if any(s not in ("VERIFIED", "UNVERIFIED") for s in statuses) or state not in ("OBSERVED","UNOBSERVED"):
        return OVERALL[0]
    return OVERALL[2] if all(s == "VERIFIED" for s in statuses) and state == "OBSERVED" else OVERALL[3]


def summarize(scores: dict[str, list[float]], eligible: bool) -> Data:
    if set(scores) != set(ENVS) or any(len(v) != SEARCH_LEN for v in scores.values()):
        raise Fault("PARITY_BROKEN")
    if not all(isfinite(x) for row in scores.values() for x in row):
        raise Fault("ENV_NON_FINITE")
    means = {e: fmean(row) for e, row in scores.items()}
    return dict(scores=scores, Q_e=means, worst=min(means.values()), Q_mean=fmean(means.values()),
                mean_sd=fmean(map(stdev, scores.values())), eligible=eligible)


def paired(stats: Data) -> Data:
    result: Data = {}
    for arm in CONTROLS:
        ds = [fmean(stats[EVO]["scores"][e][i]-stats[arm]["scores"][e][i] for e in ENVS)
              for i in range(SEARCH_LEN)]
        delta, se = fmean(ds), stdev(ds)/sqrt(SEARCH_LEN)
        result[arm] = dict(deltas=ds, delta_Q=delta, se=se, t_stat=delta/se if se else None,
                           wins=sum(x > 0 for x in ds), losses=sum(x < 0 for x in ds))
    return result


def select(stats: Data) -> str:
    if any(stats[a]["eligible"] is not True for a in CONTROLS):
        raise Fault("BASELINE_INELIGIBLE")
    if stats[SA]["worst"] <= 0 or stats[SA]["Q_mean"] < stats[RANDOM]["Q_mean"] + 3:
        raise Fault("WEAK_BASELINE_SCORE")
    x = stats[EVO]
    if x["eligible"] is not True:
        raise Fault("SYNTHESIS_ARM_INELIGIBLE")
    if x["worst"] <= 0 or any(x["Q_mean"] < stats[a]["Q_mean"] + m for a, m in MARGINS.items()):
        raise Fault("NO_SURVIVING_SYNTHESIS_ARM")
    return EVO


def causal(means: Data) -> Data:
    obs: dict[str, str] = {}
    state = False
    for e in ENVS:
        ok = True
        for i, mode in enumerate(MODES):
            r, a = means.get(e, {}).get(mode, (None, None))
            if r is None or not isfinite(r) or (i >= 2 and a is None) or (a is not None and not isfinite(a)):
                raise Fault("CAUSAL_AUDIT_ERROR")
            passed = r > 0 and (i < 2 or a > 0)
            if i < 5:
                ok &= passed
            elif e == OSC:
                state = passed
        obs[e] = "VERIFIED" if ok else "UNVERIFIED"
    return dict(obs_dependence_status_by_env=obs, closed_loop_status=obs[OSC],
                state_contribution_status="OBSERVED" if state else "UNOBSERVED")
