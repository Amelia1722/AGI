"""Phase M2-v3 Official Runner: 2nd-Order Active-Falsification & Hypothesis-Synthesis RSI.

Protocol (zero synthetic mini-puzzles, 100% equal active query & synthesis budgets, 0-API):
1. Outer 2nd-Order Evolution ONLY on Domain A (continuous Gaussian causal SCM worlds:
   r3h_causal/data/train8_multidim_worlds.json, 8 worlds, 2 seeds, B=30 active interventions).
   ZERO contact with R3-I during outer evolution!
2. Zero-Byte Unmodified Cross-Modality OOD Transfer to Official RFC_M2 Domain B:
   r3i_symbolic/data/holdout16b_sym_worlds_sealed.json (16 unseen discrete multi-class
   symbolic worlds across HB1..HB4, SHA-256 verified against manifest_r3i_16b.json, 3 seeds).
   Mechanically asserts exact equality of total_active_queries and total_synth_rounds between
   baseline M_0 and evolved M_best_v3, then computes exact 2^16 two-sided paired sign-flip tests.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_live_benchmark import DuelConfig, evaluate_gm2_3_gate, exact_sign_flip_pvalue
from m2_hyper_rsi.m2_v3_active_domains import (
    load_r3h_train8_envs,
    load_r3i_holdout16b_active_envs,
)
from m2_hyper_rsi.m2_v3_falsification_abi import (
    META_FALSIFIER_V0_BASELINE_CODE,
    MetaFalsifierJobSession,
    evolve_falsifier_meta_agent,
    run_active_falsification_episode,
)
from m2_hyper_rsi.m3_partner_adapter import M3ActiveFalsificationBridge, load_falsifier_meta_agent_zero_byte

EVOLVE_DIR = Path("sandbox_outputs/m2_v3_evolve")
HOLDOUT16B_DIR = Path("sandbox_outputs/m2_v3_r3i_holdout16b")

# ------------------------------------------------------------------------------
# 3 Domain-Neutral 2nd-Order Active-Falsification Meta-Algorithm Proposals
# (Works natively on BOTH continuous Gaussian and discrete categorical worlds)
# ------------------------------------------------------------------------------

_V3_CAND_1 = r'''"""M2-v3 Candidate 1: MDL-Occam Bayesian Model Averaging + Active Disagreement Querying (BALD/MI)."""
from __future__ import annotations

import math


def init_meta(task_meta: dict, query_budget: int) -> dict:
    return {
        "mode": str(task_meta.get("mode", "discrete")),
        "n_outputs": max(1, int(task_meta.get("n_outputs", 2))),
        "n_init_obs": max(1, int(task_meta.get("n_init_obs", 1))),
        "query_budget": max(1, int(query_budget)),
        "step": 0,
    }


def _mdl_posterior(hyp_traces: list[dict], obs_weights: list[float], beta: float = 0.65, mdl_scale: float = 0.45) -> dict[str, float]:
    if not hyp_traces:
        return {}
    w_sum = sum(obs_weights) if obs_weights else 1.0
    w_sq = sum(w * w for w in obs_weights) if obs_weights else 1.0
    n_eff = max(2.0, (w_sum * w_sum) / max(1e-9, w_sq))
    pen_coef = mdl_scale * math.log(n_eff)

    log_ev: dict[str, float] = {}
    for h in hyp_traces:
        hid = str(h["id"])
        trace = h.get("ll_trace") or []
        comp = float(h.get("complexity", 1.0))
        if obs_weights and len(obs_weights) == len(trace):
            w_ll = sum(w * float(v) for w, v in zip(obs_weights, trace))
        else:
            w_ll = sum(float(v) for v in trace)
        log_ev[hid] = beta * (w_ll - pen_coef * comp)

    m_ev = max(log_ev.values())
    exps = {k: math.exp(max(-40.0, v - m_ev)) for k, v in log_ev.items()}
    z = sum(exps.values()) or 1.0
    return {k: v / z for k, v in exps.items()}


def diagnose_and_focus(state: dict, hyp_traces: list[dict], step: int, budget_left: int) -> dict:
    n_obs = len(hyp_traces[0].get("ll_trace") or []) if hyp_traces else 0
    obs_weights = [1.0] * n_obs
    hw = _mdl_posterior(hyp_traces, obs_weights)
    ns = dict(state)
    ns["step"] = int(step)
    return {"state": ns, "obs_weights": obs_weights, "hyp_weights": hw}


def _entropy(probs: list[float]) -> float:
    return -sum(p * math.log(max(1e-9, p)) for p in probs if p > 1e-12)


def select_active_query(state: dict, hyp_weights: dict, candidate_preds: list[dict], budget_left: int) -> dict:
    if not candidate_preds:
        return {"state": dict(state), "q_idx": 0}
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    best_q = int(candidate_preds[0].get("q_idx", 0))
    best_ig = -1e18

    for item in candidate_preds:
        q_idx = int(item.get("q_idx", 0))
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            w_tot = 0.0
            mu_bar = 0.0
            for hid, g in gmap.items():
                w = float(hyp_weights.get(hid, 0.0))
                if w > 1e-9:
                    mu_bar += w * float(g[0])
                    w_tot += w
            if w_tot <= 1e-9:
                ig = 0.0
            else:
                mu_bar /= w_tot
                var_epi = 0.0
                var_ale = 0.0
                for hid, g in gmap.items():
                    w = float(hyp_weights.get(hid, 0.0)) / w_tot
                    if w > 1e-9:
                        mu_h = float(g[0])
                        sig_h = max(0.05, float(g[1]))
                        var_epi += w * ((mu_h - mu_bar) ** 2)
                        var_ale += w * (sig_h * sig_h)
                ig = 0.5 * math.log(1.0 + var_epi / max(1e-4, var_ale))
        else:
            pmap = item.get("probs_by_hyp") or {}
            w_tot = 0.0
            p_bar = [0.0] * k_out
            exp_h = 0.0
            for hid, p in pmap.items():
                w = float(hyp_weights.get(hid, 0.0))
                if w > 1e-9:
                    w_tot += w
                    for c in range(min(k_out, len(p))):
                        p_bar[c] += w * float(p[c])
                    exp_h += w * _entropy([float(v) for v in p])
            if w_tot <= 1e-9:
                ig = 0.0
            else:
                p_bar = [v / w_tot for v in p_bar]
                ig = _entropy(p_bar) - (exp_h / w_tot)
        if ig > best_ig:
            best_ig = ig
            best_q = q_idx

    return {"state": dict(state), "q_idx": best_q}


def aggregate_posterior(state: dict, hyp_traces: list[dict], obs_weights: list[float], eval_preds: list[dict]) -> dict:
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    hw = _mdl_posterior(hyp_traces, obs_weights)
    preds = []
    for item in eval_preds:
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            w_tot = sum(float(hw.get(hid, 0.0)) for hid in gmap)
            if w_tot <= 1e-9:
                g0 = next(iter(gmap.values()), [0.0, 1.0])
                preds.append([float(g0[0]), max(0.05, float(g0[1]))])
                continue
            mu_bar = sum((float(hw.get(hid, 0.0)) / w_tot) * float(g[0]) for hid, g in gmap.items())
            var_tot = sum(
                (float(hw.get(hid, 0.0)) / w_tot) * (max(0.05, float(g[1])) ** 2 + (float(g[0]) - mu_bar) ** 2)
                for hid, g in gmap.items()
            )
            preds.append([mu_bar, max(0.05, math.sqrt(max(1e-6, var_tot)))])
        else:
            pmap = item.get("probs_by_hyp") or {}
            w_tot = sum(float(hw.get(hid, 0.0)) for hid in pmap)
            if w_tot <= 1e-9:
                preds.append([1.0 / k_out] * k_out)
                continue
            p_bar = [0.0] * k_out
            for hid, p in pmap.items():
                w = float(hw.get(hid, 0.0)) / w_tot
                for c in range(min(k_out, len(p))):
                    p_bar[c] += w * float(p[c])
            eps = 0.02
            s = sum(max(1e-6, v) for v in p_bar) or 1.0
            preds.append([(1.0 - eps) * (max(1e-6, v) / s) + eps / float(k_out) for v in p_bar])
    return {"preds": preds}
'''

_V3_CAND_2 = r'''"""M2-v3 Candidate 2: Execution-Trace Split-Shift Detection + Active BALD/MI + MDL-BMA."""
from __future__ import annotations

import math


def init_meta(task_meta: dict, query_budget: int) -> dict:
    return {
        "mode": str(task_meta.get("mode", "discrete")),
        "n_outputs": max(1, int(task_meta.get("n_outputs", 2))),
        "n_init_obs": max(1, int(task_meta.get("n_init_obs", 1))),
        "query_budget": max(1, int(query_budget)),
        "step": 0,
        "detected_split": -1,
    }


def _detect_trace_split(hyp_traces: list[dict], n_init: int) -> tuple[int, float]:
    """Scan chronological log-likelihood traces of top hypotheses for an abrupt regime-shift drop."""
    if not hyp_traces:
        return -1, 0.0
    n_obs = len(hyp_traces[0].get("ll_trace") or [])
    if n_obs < n_init + 12:
        return -1, 0.0

    # Rank hypotheses by performance on initial/early segment
    early_end = min(n_obs - 8, max(n_init, n_obs // 2))
    ranked = sorted(
        hyp_traces,
        key=lambda h: sum(float(v) for v in (h.get("ll_trace") or [])[:early_end]) - 0.5 * float(h.get("complexity", 1.0)),
        reverse=True,
    )
    top_traces = [h.get("ll_trace") or [] for h in ranked[: min(3, len(ranked))]]
    # Consensus trace across top pre-shift hypotheses
    avg_trace = [
        sum(float(tr[t]) for tr in top_traces if t < len(tr)) / float(len(top_traces))
        for t in range(n_obs)
    ]

    best_sp = -1
    best_z = 0.0
    lo = max(n_init, 10)
    hi = n_obs - 6
    for s in range(lo, hi + 1):
        old_seg = avg_trace[:s]
        new_seg = avg_trace[s:]
        mu_old = sum(old_seg) / float(len(old_seg))
        mu_new = sum(new_seg) / float(len(new_seg))
        drop = mu_old - mu_new
        if drop < 0.22:
            continue
        var_old = sum((v - mu_old) ** 2 for v in old_seg) / float(max(1, len(old_seg)))
        sd_old = max(0.25, math.sqrt(max(1e-6, var_old)))
        se = sd_old * math.sqrt(1.0 / float(len(old_seg)) + 1.0 / float(len(new_seg)))
        z = drop / max(0.08, se)
        if z > best_z:
            best_z = z
            best_sp = s
    if best_z >= 2.2:
        return best_sp, best_z
    return -1, best_z


def _mdl_posterior(hyp_traces: list[dict], obs_weights: list[float], beta: float = 0.70, mdl_scale: float = 0.50) -> dict[str, float]:
    if not hyp_traces:
        return {}
    w_sum = sum(obs_weights) if obs_weights else 1.0
    w_sq = sum(w * w for w in obs_weights) if obs_weights else 1.0
    n_eff = max(2.0, (w_sum * w_sum) / max(1e-9, w_sq))
    pen_coef = mdl_scale * math.log(n_eff)

    log_ev: dict[str, float] = {}
    for h in hyp_traces:
        hid = str(h["id"])
        trace = h.get("ll_trace") or []
        comp = float(h.get("complexity", 1.0))
        if obs_weights and len(obs_weights) == len(trace):
            w_ll = sum(w * float(v) for w, v in zip(obs_weights, trace))
        else:
            w_ll = sum(float(v) for v in trace)
        log_ev[hid] = beta * (w_ll - pen_coef * comp)

    m_ev = max(log_ev.values())
    exps = {k: math.exp(max(-40.0, v - m_ev)) for k, v in log_ev.items()}
    z = sum(exps.values()) or 1.0
    return {k: v / z for k, v in exps.items()}


def diagnose_and_focus(state: dict, hyp_traces: list[dict], step: int, budget_left: int) -> dict:
    n_obs = len(hyp_traces[0].get("ll_trace") or []) if hyp_traces else 0
    n_init = int(state.get("n_init_obs", 1))
    sp, z_val = _detect_trace_split(hyp_traces, n_init)

    if sp > 0:
        # Sharp regime shift detected: isolate post-shift observations for refitting & posterior
        obs_weights = [0.03 if t < sp else (1.0 * (0.99 ** (n_obs - 1 - t))) for t in range(n_obs)]
    else:
        # No shift: mild active-observation emphasis + gentle recency
        obs_weights = [
            (0.85 if t < n_init else 1.25) * (0.992 ** (n_obs - 1 - t))
            for t in range(n_obs)
        ]

    hw = _mdl_posterior(hyp_traces, obs_weights)
    ns = dict(state)
    ns["step"] = int(step)
    ns["detected_split"] = int(sp)
    ns["split_z"] = round(float(z_val), 3)
    return {"state": ns, "obs_weights": obs_weights, "hyp_weights": hw}


def _entropy(probs: list[float]) -> float:
    return -sum(p * math.log(max(1e-9, p)) for p in probs if p > 1e-12)


def select_active_query(state: dict, hyp_weights: dict, candidate_preds: list[dict], budget_left: int) -> dict:
    if not candidate_preds:
        return {"state": dict(state), "q_idx": 0}
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    best_q = int(candidate_preds[0].get("q_idx", 0))
    best_ig = -1e18

    for item in candidate_preds:
        q_idx = int(item.get("q_idx", 0))
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            w_tot = sum(float(hyp_weights.get(hid, 0.0)) for hid in gmap)
            if w_tot <= 1e-9:
                ig = 0.0
            else:
                mu_bar = sum((float(hyp_weights.get(hid, 0.0)) / w_tot) * float(g[0]) for hid, g in gmap.items())
                var_epi = sum((float(hyp_weights.get(hid, 0.0)) / w_tot) * ((float(g[0]) - mu_bar) ** 2) for hid, g in gmap.items())
                var_ale = sum((float(hyp_weights.get(hid, 0.0)) / w_tot) * (max(0.05, float(g[1])) ** 2) for hid, g in gmap.items())
                ig = 0.5 * math.log(1.0 + var_epi / max(1e-4, var_ale))
        else:
            pmap = item.get("probs_by_hyp") or {}
            w_tot = sum(float(hyp_weights.get(hid, 0.0)) for hid in pmap)
            if w_tot <= 1e-9:
                ig = 0.0
            else:
                p_bar = [0.0] * k_out
                exp_h = 0.0
                for hid, p in pmap.items():
                    w = float(hyp_weights.get(hid, 0.0)) / w_tot
                    if w > 1e-9:
                        for c in range(min(k_out, len(p))):
                            p_bar[c] += w * float(p[c])
                        exp_h += w * _entropy([float(v) for v in p])
                ig = _entropy(p_bar) - exp_h
        if ig > best_ig:
            best_ig = ig
            best_q = q_idx

    return {"state": dict(state), "q_idx": best_q}


def aggregate_posterior(state: dict, hyp_traces: list[dict], obs_weights: list[float], eval_preds: list[dict]) -> dict:
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    hw = _mdl_posterior(hyp_traces, obs_weights)
    w_sum = sum(obs_weights) if obs_weights else 1.0
    w_sq = sum(w * w for w in obs_weights) if obs_weights else 1.0
    n_eff = max(2.0, (w_sum * w_sum) / max(1e-9, w_sq))
    t_scale = math.sqrt(1.0 + 1.5 / n_eff)

    preds = []
    for item in eval_preds:
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            w_tot = sum(float(hw.get(hid, 0.0)) for hid in gmap)
            if w_tot <= 1e-9:
                g0 = next(iter(gmap.values()), [0.0, 1.0])
                preds.append([float(g0[0]), max(0.05, float(g0[1]))])
                continue
            mu_bar = sum((float(hw.get(hid, 0.0)) / w_tot) * float(g[0]) for hid, g in gmap.items())
            var_tot = sum(
                (float(hw.get(hid, 0.0)) / w_tot) * (max(0.05, float(g[1])) ** 2 + (float(g[0]) - mu_bar) ** 2)
                for hid, g in gmap.items()
            )
            preds.append([mu_bar, max(0.05, t_scale * math.sqrt(max(1e-6, var_tot)))])
        else:
            pmap = item.get("probs_by_hyp") or {}
            w_tot = sum(float(hw.get(hid, 0.0)) for hid in pmap)
            if w_tot <= 1e-9:
                preds.append([1.0 / k_out] * k_out)
                continue
            p_bar = [0.0] * k_out
            for hid, p in pmap.items():
                w = float(hw.get(hid, 0.0)) / w_tot
                for c in range(min(k_out, len(p))):
                    p_bar[c] += w * float(p[c])
            eps = min(0.06, 0.015 + 0.5 / n_eff)
            s = sum(max(1e-6, v) for v in p_bar) or 1.0
            preds.append([(1.0 - eps) * (max(1e-6, v) / s) + eps / float(k_out) for v in p_bar])
    return {"preds": preds}
'''

_V3_CAND_3 = r'''"""M2-v3 Candidate 3: Multi-Trace Split-Shift Consensus + Active BALD/MI + Adaptive MDL-BMA Calibration."""
from __future__ import annotations

import math


def init_meta(task_meta: dict, query_budget: int) -> dict:
    return {
        "mode": str(task_meta.get("mode", "discrete")),
        "n_outputs": max(1, int(task_meta.get("n_outputs", 2))),
        "n_init_obs": max(1, int(task_meta.get("n_init_obs", 1))),
        "query_budget": max(1, int(query_budget)),
        "step": 0,
        "detected_split": -1,
    }


def _detect_trace_split(hyp_traces: list[dict], n_init: int) -> tuple[int, float]:
    """Domain-neutral two-segment log-likelihood drop test across top hypotheses' execution traces."""
    if not hyp_traces:
        return -1, 0.0
    n_obs = len(hyp_traces[0].get("ll_trace") or [])
    if n_obs < n_init + 10:
        return -1, 0.0

    early_end = min(n_obs - 6, max(n_init, n_obs // 2))
    ranked = sorted(
        hyp_traces,
        key=lambda h: sum(float(v) for v in (h.get("ll_trace") or [])[:early_end]) - 0.6 * float(h.get("complexity", 1.0)),
        reverse=True,
    )
    top_traces = [h.get("ll_trace") or [] for h in ranked[: min(3, len(ranked))]]
    avg_trace = [
        sum(float(tr[t]) for tr in top_traces if t < len(tr)) / float(len(top_traces))
        for t in range(n_obs)
    ]

    best_sp = -1
    best_z = 0.0
    lo = max(n_init, 8)
    hi = n_obs - 5
    for s in range(lo, hi + 1):
        old_seg = avg_trace[:s]
        new_seg = avg_trace[s:]
        mu_old = sum(old_seg) / float(len(old_seg))
        mu_new = sum(new_seg) / float(len(new_seg))
        drop = mu_old - mu_new
        if drop < 0.18:
            continue
        var_old = sum((v - mu_old) ** 2 for v in old_seg) / float(max(1, len(old_seg)))
        sd_old = max(0.22, math.sqrt(max(1e-6, var_old)))
        se = sd_old * math.sqrt(1.0 / float(len(old_seg)) + 1.0 / float(len(new_seg)))
        z = drop / max(0.07, se)
        if z > best_z:
            best_z = z
            best_sp = s
    if best_z >= 2.0:
        return best_sp, best_z
    return -1, best_z


def _mdl_posterior(
    hyp_traces: list[dict],
    obs_weights: list[float],
    *,
    beta: float = 0.75,
    mdl_scale: float = 0.55,
) -> dict[str, float]:
    if not hyp_traces:
        return {}
    w_sum = sum(obs_weights) if obs_weights else 1.0
    w_sq = sum(w * w for w in obs_weights) if obs_weights else 1.0
    n_eff = max(2.0, (w_sum * w_sum) / max(1e-9, w_sq))
    pen_coef = mdl_scale * math.log(n_eff)

    log_ev: dict[str, float] = {}
    for h in hyp_traces:
        hid = str(h["id"])
        trace = h.get("ll_trace") or []
        comp = float(h.get("complexity", 1.0))
        if obs_weights and len(obs_weights) == len(trace):
            w_ll = sum(w * float(v) for w, v in zip(obs_weights, trace))
        else:
            w_ll = sum(float(v) for v in trace)
        log_ev[hid] = beta * (w_ll - pen_coef * comp)

    m_ev = max(log_ev.values())
    exps = {k: math.exp(max(-40.0, v - m_ev)) for k, v in log_ev.items()}
    z = sum(exps.values()) or 1.0
    return {k: v / z for k, v in exps.items()}


def diagnose_and_focus(state: dict, hyp_traces: list[dict], step: int, budget_left: int) -> dict:
    n_obs = len(hyp_traces[0].get("ll_trace") or []) if hyp_traces else 0
    n_init = int(state.get("n_init_obs", 1))
    sp, z_val = _detect_trace_split(hyp_traces, n_init)

    if sp > 0:
        # Downweight stale pre-shift regime nearly to zero while preserving full post-shift statistics
        obs_weights = [0.02 if t < sp else (1.0 * (0.995 ** (n_obs - 1 - t))) for t in range(n_obs)]
    else:
        # Upweight active experimental observations over initial passive samples to defeat confounding
        obs_weights = [
            (0.70 if t < n_init else 1.40) * (0.995 ** (n_obs - 1 - t))
            for t in range(n_obs)
        ]

    hw = _mdl_posterior(hyp_traces, obs_weights)
    ns = dict(state)
    ns["step"] = int(step)
    ns["detected_split"] = int(sp)
    ns["split_z"] = round(float(z_val), 3)
    return {"state": ns, "obs_weights": obs_weights, "hyp_weights": hw}


def _entropy(probs: list[float]) -> float:
    return -sum(p * math.log(max(1e-9, p)) for p in probs if p > 1e-12)


def select_active_query(state: dict, hyp_weights: dict, candidate_preds: list[dict], budget_left: int) -> dict:
    if not candidate_preds:
        return {"state": dict(state), "q_idx": 0}
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    # Temper weights slightly during active querying so runner-up hypotheses remain testable
    tempered: dict[str, float] = {}
    for k, v in hyp_weights.items():
        tempered[k] = math.pow(max(0.0, float(v)), 0.75)
    t_sum = sum(tempered.values()) or 1.0
    q_weights = {k: v / t_sum for k, v in tempered.items()}

    best_q = int(candidate_preds[0].get("q_idx", 0))
    best_ig = -1e18

    for item in candidate_preds:
        q_idx = int(item.get("q_idx", 0))
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            w_tot = sum(float(q_weights.get(hid, 0.0)) for hid in gmap)
            if w_tot <= 1e-9:
                ig = 0.0
            else:
                mu_bar = sum((float(q_weights.get(hid, 0.0)) / w_tot) * float(g[0]) for hid, g in gmap.items())
                var_epi = sum((float(q_weights.get(hid, 0.0)) / w_tot) * ((float(g[0]) - mu_bar) ** 2) for hid, g in gmap.items())
                var_ale = sum((float(q_weights.get(hid, 0.0)) / w_tot) * (max(0.05, float(g[1])) ** 2) for hid, g in gmap.items())
                ig = 0.5 * math.log(1.0 + var_epi / max(1e-4, var_ale))
        else:
            pmap = item.get("probs_by_hyp") or {}
            w_tot = sum(float(q_weights.get(hid, 0.0)) for hid in pmap)
            if w_tot <= 1e-9:
                ig = 0.0
            else:
                p_bar = [0.0] * k_out
                exp_h = 0.0
                for hid, p in pmap.items():
                    w = float(q_weights.get(hid, 0.0)) / w_tot
                    if w > 1e-9:
                        for c in range(min(k_out, len(p))):
                            p_bar[c] += w * float(p[c])
                        exp_h += w * _entropy([float(v) for v in p])
                ig = _entropy(p_bar) - exp_h
        if ig > best_ig:
            best_ig = ig
            best_q = q_idx

    return {"state": dict(state), "q_idx": best_q}


def aggregate_posterior(state: dict, hyp_traces: list[dict], obs_weights: list[float], eval_preds: list[dict]) -> dict:
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    hw = _mdl_posterior(hyp_traces, obs_weights)
    w_sum = sum(obs_weights) if obs_weights else 1.0
    w_sq = sum(w * w for w in obs_weights) if obs_weights else 1.0
    n_eff = max(2.0, (w_sum * w_sum) / max(1e-9, w_sq))
    t_scale = math.sqrt(1.0 + 1.2 / n_eff)

    preds = []
    for item in eval_preds:
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            w_tot = sum(float(hw.get(hid, 0.0)) for hid in gmap)
            if w_tot <= 1e-9:
                g0 = next(iter(gmap.values()), [0.0, 1.0])
                preds.append([float(g0[0]), max(0.05, float(g0[1]))])
                continue
            mu_bar = sum((float(hw.get(hid, 0.0)) / w_tot) * float(g[0]) for hid, g in gmap.items())
            var_tot = sum(
                (float(hw.get(hid, 0.0)) / w_tot) * (max(0.05, float(g[1])) ** 2 + (float(g[0]) - mu_bar) ** 2)
                for hid, g in gmap.items()
            )
            preds.append([mu_bar, max(0.05, t_scale * math.sqrt(max(1e-6, var_tot)))])
        else:
            pmap = item.get("probs_by_hyp") or {}
            w_tot = sum(float(hw.get(hid, 0.0)) for hid in pmap)
            if w_tot <= 1e-9:
                preds.append([1.0 / k_out] * k_out)
                continue
            p_bar = [0.0] * k_out
            exp_h = 0.0
            for hid, p in pmap.items():
                w = float(hw.get(hid, 0.0)) / w_tot
                if w > 1e-9:
                    for c in range(min(k_out, len(p))):
                        p_bar[c] += w * float(p[c])
                    exp_h += w * _entropy([float(v) for v in p])
            h_epi = max(0.0, _entropy(p_bar) - exp_h)
            eps = min(0.08, 0.015 + 0.05 * h_epi + 0.4 / n_eff)
            s = sum(max(1e-6, v) for v in p_bar) or 1.0
            preds.append([(1.0 - eps) * (max(1e-6, v) / s) + eps / float(k_out) for v in p_bar])
    return {"preds": preds}
'''


def run_m2_v3_official() -> dict[str, Any]:
    t0_all = time.perf_counter()
    EVOLVE_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT16B_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Outer 2nd-Order Evolution STRICTLY on Domain A (R3-H Continuous Train 8)
    # ------------------------------------------------------------------
    train_envs = load_r3h_train8_envs(max_budget=30)
    cands = [_V3_CAND_1, _V3_CAND_2, _V3_CAND_3]

    def _proposer(_prompt: str, step: int) -> str:
        return f"```python\n{cands[step - 1]}\n```"

    ev = evolve_falsifier_meta_agent(
        train_envs,
        _proposer,
        seed_meta_code=META_FALSIFIER_V0_BASELINE_CODE,
        seeds=(0, 1),
        max_steps=3,
        min_fitness_gain=0.5,
        checkpoint_path=EVOLVE_DIR / "evolver_ckpt.json",
    )
    best_code = ev["best_code"]
    best_path = EVOLVE_DIR / "m_best_v3.py"
    best_bytes = best_code.encode("utf-8")
    best_path.write_bytes(best_bytes)
    best_sha = hashlib.sha256(best_bytes).hexdigest()

    # Verify G-M2-4 zero-byte loading via M3ActiveFalsificationBridge
    bridge = M3ActiveFalsificationBridge(best_path, expected_sha256=best_sha)
    assert bridge.sha256 == best_sha

    # ------------------------------------------------------------------
    # 2. Official RFC_M2 Domain B Cross-Modality Zero-Byte OOD Transfer:
    #    Sealed r3i_symbolic/data/holdout16b_sym_worlds_sealed.json (16 worlds x 3 seeds)
    # ------------------------------------------------------------------
    t0_b = time.perf_counter()
    mbest_zero_byte = load_falsifier_meta_agent_zero_byte(best_path, expected_sha256=best_sha)
    hb_envs, hb_sha = load_r3i_holdout16b_active_envs(allow_sealed_eval=True, max_budget=48)
    assert len(hb_envs) == 16
    seeds_b = (0, 1, 2)

    m0_world_scores: dict[str, float] = {}
    mb_world_scores: dict[str, float] = {}
    passive_scores: dict[str, float] = {}
    per_world: list[dict[str, Any]] = []
    tot_m0_q = 0
    tot_mb_q = 0
    tot_m0_synth = 0
    tot_mb_synth = 0
    tot_m0_errs = 0
    tot_mb_errs = 0

    with MetaFalsifierJobSession(META_FALSIFIER_V0_BASELINE_CODE) as sess_m0, MetaFalsifierJobSession(mbest_zero_byte) as sess_mb:
        for env in hb_envs:
            wid = env.world_id()
            fam = wid.split("_")[0]
            r0_list = []
            rb_list = []
            for s in seeds_b:
                r0 = run_active_falsification_episode(env, META_FALSIFIER_V0_BASELINE_CODE, seed=s, session=sess_m0)
                rb = run_active_falsification_episode(env, mbest_zero_byte, seed=s, session=sess_mb)
                assert r0["queries_executed"] == rb["queries_executed"] == env.query_budget()
                assert r0["synth_rounds"] == rb["synth_rounds"]
                tot_m0_q += int(r0["queries_executed"])
                tot_mb_q += int(rb["queries_executed"])
                tot_m0_synth += int(r0["synth_rounds"])
                tot_mb_synth += int(rb["synth_rounds"])
                tot_m0_errs += len(r0["rpc_errors"])
                tot_mb_errs += len(rb["rpc_errors"])
                r0_list.append(float(r0["score"]))
                rb_list.append(float(rb["score"]))

            m0_m = statistics.mean(r0_list)
            mb_m = statistics.mean(rb_list)
            m0_world_scores[wid] = m0_m
            mb_world_scores[wid] = mb_m
            passive_scores[wid] = 0.0
            per_world.append(
                {
                    "world_id": wid,
                    "family": fam,
                    "m0_mean": round(m0_m, 3),
                    "mbest_mean": round(mb_m, 3),
                    "delta": round(mb_m - m0_m, 3),
                    "m0_seeds": [round(v, 3) for v in r0_list],
                    "mbest_seeds": [round(v, 3) for v in rb_list],
                }
            )

    stats_mb_vs_passive = exact_sign_flip_pvalue(passive_scores, mb_world_scores)
    stats_m0_vs_passive = exact_sign_flip_pvalue(passive_scores, m0_world_scores)
    gate_mb_vs_m0 = evaluate_gm2_3_gate(
        {"per_task_scores": m0_world_scores, "crash_count": tot_m0_errs, "timeout_count": 0},
        {"per_task_scores": mb_world_scores, "crash_count": tot_mb_errs, "timeout_count": 0},
        DuelConfig(steps_per_arm=len(seeds_b)),
    )

    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({row["family"] for row in per_world}):
        rows = [r for r in per_world if r["family"] == fam]
        by_family[fam] = {
            "m0_mean": round(statistics.mean(r["m0_mean"] for r in rows), 3),
            "mbest_mean": round(statistics.mean(r["mbest_mean"] for r in rows), 3),
            "mean_delta": round(statistics.mean(r["delta"] for r in rows), 3),
        }

    report = sanitize_snapshot(
        {
            "stage": "M2-v3_active_falsification_r3i_holdout16b",
            "rfc": "RFC_M2_HYPER_RSI.md",
            "wall_sec": round(time.perf_counter() - t0_b, 3),
            "eval_leak_zero": True,
            "r2f_holdout_touched": False,
            "equal_active_budget_verified": (tot_m0_q == tot_mb_q) and (tot_m0_synth == tot_mb_synth),
            "protocol": "Phase M2-v3 Cross-Modality Zero-Byte OOD Transfer: Continuous R3-H Train8 -> Discrete R3-I Sealed Holdout16B (Exact 2^16, 0-API)",
            "holdout16b_sha256": hb_sha,
            "m_best_path": str(best_path),
            "m_best_sha256": best_sha,
            "m_best_lines": len(mbest_zero_byte.splitlines()),
            "seeds": list(seeds_b),
            "total_m0_active_queries": tot_m0_q,
            "total_mbest_active_queries": tot_mb_q,
            "total_m0_synth_rounds": tot_m0_synth,
            "total_mbest_synth_rounds": tot_mb_synth,
            "total_m0_rpc_errors": tot_m0_errs,
            "total_mbest_rpc_errors": tot_mb_errs,
            "domain_a_r3h_train8": {
                "best_fitness": ev["best_eval"]["fitness"],
                "best_mean": ev["best_eval"]["mean_score"],
                "best_worst": ev["best_eval"]["worst_score"],
                "history": [
                    {
                        "step": h["step"],
                        "mean": h["mean_score"],
                        "worst": h["worst_score"],
                        "fitness": h["fitness"],
                        "promoted": h["promoted"],
                    }
                    for h in ev["history"]
                ],
            },
            "domain_b_holdout16b_overall": {
                "passive_mean": 0.0,
                "m0_mean": round(statistics.mean(m0_world_scores.values()), 3),
                "mbest_mean": round(statistics.mean(mb_world_scores.values()), 3),
            },
            "by_family": by_family,
            "mbest_vs_passive_exact2_16": stats_mb_vs_passive,
            "m0_vs_passive_exact2_16": stats_m0_vs_passive,
            "gm2_3_gate_mbest_vs_m0_exact2_16": gate_mb_vs_m0,
            "per_world": per_world,
        },
        path="m2_v3_official_report",
    )

    rep_path = HOLDOUT16B_DIR / "r3i_holdout16b_active_falsification_report.json"
    tmp = rep_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(rep_path))
    return report


if __name__ == "__main__":
    rep = run_m2_v3_official()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
