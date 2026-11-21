"""NEURO-AIF Step 5A — Compound AND/OR Causal Induction & Adaptive Sparse Factor Graph Inference (`core/compound_causal_graph.py`).

Implements:
1. `CausalRuleNode`: Sparse causal factor node (`'single'`, `'and'`, `'or'`) with
   bounded `max_degree <= 2` and direct export to `neuro_aif_general_planner.OperatorSchema`.
2. `CompoundCausalInducer`: Synergy / Conditional-MI rule inducer that checks single-factor
   mutual information first and introduces 2-variable conjunctive (`AND`) / disjunctive (`OR`)
   factor nodes strictly when interaction Synergy exceeds threshold.
3. `FactorNode`, `InferenceResult`, `build_synthetic_cyclic_factor_graph`, and
   `AdaptiveFactorGraphInference`:
   - Active subgraph `N_sub <= 30` (`exact_node_limit=30`): exact Sum-Product Variable
     Elimination (min-degree order, `MAE == 0.0`).
   - Large cyclic graphs `N_sub > 30`: log-domain Damped SVMP / Loopy BP (`O(E)` per
     iteration, damping=0.5, bounded error `MAE < 0.10`).
4. Fair black-box comparison agents (`SinglePreconditionBaselineAgent` vs
   `CompoundCausalEFEAgent`) sharing identical operator discovery, `--shuffle-actions`
   invariance, `FactorBelief` outputs, and bit-exact `freeze_learning=True` snapshots.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from neuro_aif_general_planner import FactorBelief, OperatorSchema


# --------------------------------------------------------------------------- #
# 1. Causal Rule Representation & Synergy/MI Inducer
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CausalRuleNode:
    """Sparse induced causal factor node (`'single'`, `'and'`, or `'or'`)."""

    rule_type: str  # "single" | "and" | "or"
    var_indices: tuple[int, ...]
    target_values: tuple[int, ...]
    synergy: float = 0.0
    mutual_info: float = 0.0
    accuracy: float = 0.0
    succ_count: int = 0
    fail_count: int = 0

    def evaluate(self, z_vec: np.ndarray) -> bool:
        if self.rule_type == "single":
            return int(z_vec[self.var_indices[0]]) == int(self.target_values[0])
        if self.rule_type == "and":
            return all(int(z_vec[v]) == int(tv) for v, tv in zip(self.var_indices, self.target_values))
        if self.rule_type == "or":
            return any(int(z_vec[v]) == int(tv) for v, tv in zip(self.var_indices, self.target_values))
        return False

    def evaluate_batch(self, z_mat: np.ndarray) -> np.ndarray:
        if self.rule_type == "single":
            return (z_mat[:, self.var_indices[0]] == int(self.target_values[0])).astype(np.int32)
        if self.rule_type == "and":
            mask = np.ones(z_mat.shape[0], dtype=bool)
            for v, tv in zip(self.var_indices, self.target_values):
                mask &= z_mat[:, v] == int(tv)
            return mask.astype(np.int32)
        if self.rule_type == "or":
            mask = np.zeros(z_mat.shape[0], dtype=bool)
            for v, tv in zip(self.var_indices, self.target_values):
                mask |= z_mat[:, v] == int(tv)
            return mask.astype(np.int32)
        return np.zeros(z_mat.shape[0], dtype=np.int32)

    def to_operator_schema(self, action_id: int = 0) -> OperatorSchema:
        preconds: dict[int, set[int]] = {
            int(v): {int(tv)} for v, tv in zip(self.var_indices, self.target_values)
        }
        rel_conds: list[tuple[int, int, str]] = []
        if len(self.var_indices) == 2:
            rel_conds.append((int(self.var_indices[0]), int(self.var_indices[1]), self.rule_type))
        total = self.succ_count + self.fail_count
        p = self.succ_count / float(max(1, total))
        se = math.sqrt(max(0.0, p * (1.0 - p)) / float(max(1, total)))
        lcb = max(0.0, p - 1.96 * se)
        return OperatorSchema(
            action_id=int(action_id),
            preconditions=preconds,
            relational_conds=rel_conds,
            effects={-1: 1},
            succ_count=int(self.succ_count),
            fail_count=int(self.fail_count),
            delta_p_lcb=float(lcb),
            consolidated_sws=bool(self.accuracy >= 0.90),
        )


def _entropy_binary(y: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    p1 = float(np.mean(y > 0))
    p0 = 1.0 - p1
    h = 0.0
    if p0 > 1e-12:
        h -= p0 * math.log(p0)
    if p1 > 1e-12:
        h -= p1 * math.log(p1)
    return h


def _mutual_info_1d(x: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    xi = (x > 0).astype(np.int32)
    yi = (y > 0).astype(np.int32)
    counts = np.bincount(xi * 2 + yi, minlength=4).astype(np.float64) / float(n)
    px = np.array([counts[0] + counts[1], counts[2] + counts[3]])
    py = np.array([counts[0] + counts[2], counts[1] + counts[3]])
    mi = 0.0
    for xv in (0, 1):
        for yv in (0, 1):
            pxy = counts[xv * 2 + yv]
            if pxy > 1e-12 and px[xv] > 1e-12 and py[yv] > 1e-12:
                mi += pxy * math.log(pxy / (px[xv] * py[yv]))
    return max(0.0, float(mi))


def _mutual_info_2d(x1: np.ndarray, x2: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    a = (x1 > 0).astype(np.int32)
    b = (x2 > 0).astype(np.int32)
    yi = (y > 0).astype(np.int32)
    joint = np.bincount((a * 2 + b) * 2 + yi, minlength=8).astype(np.float64) / float(n)
    px = np.array([joint[2 * k] + joint[2 * k + 1] for k in range(4)])
    py = np.array([joint[0::2].sum(), joint[1::2].sum()])
    mi = 0.0
    for k in range(4):
        for yv in (0, 1):
            pxy = joint[2 * k + yv]
            if pxy > 1e-12 and px[k] > 1e-12 and py[yv] > 1e-12:
                mi += pxy * math.log(pxy / (px[k] * py[yv]))
    return max(0.0, float(mi))


def _balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    pos_mask = y > 0
    neg_mask = ~pos_mask
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        return float(np.mean(pred == y))
    tpr = float(np.mean(pred[pos_mask] > 0))
    tnr = float(np.mean(pred[neg_mask] == 0))
    return 0.5 * (tpr + tnr)


class CompoundCausalInducer:
    """Synergy & Conditional-MI sparse compound causal rule inducer (`max_degree <= 2`)."""

    def __init__(
        self,
        max_degree: int = 2,
        synergy_threshold: float = 0.04,
        single_explain_threshold: float = 0.96,
    ) -> None:
        self.max_degree = max(1, min(int(max_degree), 2))
        self.synergy_threshold = float(synergy_threshold)
        self.single_explain_threshold = float(single_explain_threshold)

    def _best_single_rule(
        self, z: np.ndarray, y: np.ndarray, allowed_vars: Sequence[int] | None = None
    ) -> tuple[CausalRuleNode, np.ndarray]:
        n_vars = z.shape[1]
        var_list = list(range(n_vars)) if allowed_vars is None else list(allowed_vars)
        mi_1d = np.array([_mutual_info_1d(z[:, i], y) for i in range(n_vars)], dtype=np.float64)

        best_node: CausalRuleNode | None = None
        best_score = (-1.0, -1.0, -1.0)
        for i in var_list:
            for tv in (1, 0):
                pred = (z[:, i] == tv).astype(np.int32)
                acc = float(np.mean(pred == y))
                bacc = _balanced_accuracy(pred, y)
                # Prefer rules that actually predict positive outcomes cleanly
                pos_mask = pred > 0
                succ = int(np.sum(y[pos_mask] > 0)) if np.any(pos_mask) else 0
                fail = int(np.sum(y[pos_mask] == 0)) if np.any(pos_mask) else 0
                score = (round(bacc, 6), round(acc, 6), float(mi_1d[i]))
                if score > best_score:
                    best_score = score
                    best_node = CausalRuleNode(
                        rule_type="single",
                        var_indices=(int(i),),
                        target_values=(int(tv),),
                        synergy=0.0,
                        mutual_info=float(mi_1d[i]),
                        accuracy=float(acc),
                        succ_count=succ,
                        fail_count=fail,
                    )
        assert best_node is not None
        return best_node, mi_1d

    def _best_pair_rule(
        self,
        z: np.ndarray,
        y: np.ndarray,
        mi_1d: np.ndarray,
        allowed_vars: Sequence[int] | None = None,
        allowed_ops: tuple[str, ...] = ("and", "or"),
    ) -> tuple[CausalRuleNode | None, float]:
        n_vars = z.shape[1]
        var_list = list(range(n_vars)) if allowed_vars is None else list(allowed_vars)
        best_node: CausalRuleNode | None = None
        best_score = (-1.0, -1.0, -1.0)
        max_synergy = 0.0

        for idx_a in range(len(var_list)):
            i = var_list[idx_a]
            for idx_b in range(idx_a + 1, len(var_list)):
                j = var_list[idx_b]
                mi_ij = _mutual_info_2d(z[:, i], z[:, j], y)
                syn = mi_ij - max(float(mi_1d[i]), float(mi_1d[j]))
                if syn > max_synergy:
                    max_synergy = syn
                if syn < self.synergy_threshold and mi_ij < 0.05:
                    continue
                for op in allowed_ops:
                    for vi in (1, 0):
                        for vj in (1, 0):
                            if op == "and":
                                pred = ((z[:, i] == vi) & (z[:, j] == vj)).astype(np.int32)
                            else:
                                pred = ((z[:, i] == vi) | (z[:, j] == vj)).astype(np.int32)
                            acc = float(np.mean(pred == y))
                            bacc = _balanced_accuracy(pred, y)
                            pos_mask = pred > 0
                            succ = int(np.sum(y[pos_mask] > 0)) if np.any(pos_mask) else 0
                            fail = int(np.sum(y[pos_mask] == 0)) if np.any(pos_mask) else 0
                            score = (round(bacc, 6), round(acc, 6), round(syn, 6), float(mi_ij))
                            if score > best_score:
                                best_score = score
                                best_node = CausalRuleNode(
                                    rule_type=op,
                                    var_indices=(int(i), int(j)),
                                    target_values=(int(vi), int(vj)),
                                    synergy=float(syn),
                                    mutual_info=float(mi_ij),
                                    accuracy=float(acc),
                                    succ_count=succ,
                                    fail_count=fail,
                                )
        return best_node, max_synergy

    def induce_rules(
        self,
        features: np.ndarray,
        outcomes: np.ndarray,
        action_id: int = 0,
    ) -> list[CausalRuleNode]:
        """Induce sparse causal rules (`single` first; `and`/`or` strictly when Synergy demands)."""
        _ = action_id
        z = (np.asarray(features) > 0).astype(np.int32)
        y = (np.asarray(outcomes).reshape(-1) > 0).astype(np.int32)
        if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] == 0:
            return []

        best_single, mi_1d = self._best_single_rule(z, y)
        if self.max_degree == 1:
            return [best_single]

        single_bacc = _balanced_accuracy(best_single.evaluate_batch(z), y)
        best_pair, max_synergy = self._best_pair_rule(z, y, mi_1d)

        # If a single factor explains the outcome cleanly with negligible synergy, emit ONLY single
        if (
            best_single.accuracy >= self.single_explain_threshold
            and single_bacc >= self.single_explain_threshold
            and max_synergy < self.synergy_threshold
        ):
            return [best_single]

        # Check mixed AND-OR decomposition: necessary single variable k* AND 2-var OR over remaining vars
        best_combo: list[CausalRuleNode] | None = None
        best_combo_bacc = -1.0
        best_combo_acc = -1.0
        n_vars = z.shape[1]
        if n_vars >= 3 and int(np.sum(y > 0)) >= 2:
            for k in range(n_vars):
                for vk in (1, 0):
                    cond_mask = z[:, k] == vk
                    neg_mask = ~cond_mask
                    if int(np.sum(cond_mask)) < 4 or int(np.sum(neg_mask)) < 2:
                        continue
                    # Necessary condition: outcome must rarely/never occur when Z_k != vk
                    if float(np.mean(y[neg_mask])) > 0.05:
                        continue
                    z_sub = z[cond_mask]
                    y_sub = y[cond_mask]
                    if int(np.sum(y_sub > 0)) == 0 or int(np.sum(y_sub == 0)) == 0:
                        continue
                    rem_vars = [v for v in range(n_vars) if v != k]
                    mi_sub = np.array([_mutual_info_1d(z_sub[:, i], y_sub) for i in range(n_vars)], dtype=np.float64)
                    sub_pair, _ = self._best_pair_rule(z_sub, y_sub, mi_sub, allowed_vars=rem_vars, allowed_ops=("or",))
                    if sub_pair is None or sub_pair.synergy < self.synergy_threshold * 0.5:
                        continue
                    comb_pred = (cond_mask & (sub_pair.evaluate_batch(z) > 0)).astype(np.int32)
                    c_acc = float(np.mean(comb_pred == y))
                    c_bacc = _balanced_accuracy(comb_pred, y)
                    if (c_bacc, c_acc) > (best_combo_bacc, best_combo_acc):
                        best_combo_bacc = c_bacc
                        best_combo_acc = c_acc
                        s_node = CausalRuleNode(
                            rule_type="single",
                            var_indices=(int(k),),
                            target_values=(int(vk),),
                            synergy=0.0,
                            mutual_info=float(mi_1d[k]),
                            accuracy=float(np.mean((z[:, k] == vk) == y)),
                            succ_count=int(np.sum(y[cond_mask] > 0)),
                            fail_count=int(np.sum(y[cond_mask] == 0)),
                        )
                        best_combo = [s_node, sub_pair]

        pair_bacc = _balanced_accuracy(best_pair.evaluate_batch(z), y) if best_pair is not None else -1.0
        pair_acc = best_pair.accuracy if best_pair is not None else -1.0

        # Prefer mixed AND-OR combo only when it strictly improves over any single 2-var rule
        if best_combo is not None and (best_combo_bacc > pair_bacc + 0.02 or best_combo_acc > pair_acc + 0.02):
            return best_combo

        if best_pair is not None and (
            pair_bacc > single_bacc + 0.02
            or (best_pair.synergy >= self.synergy_threshold and best_pair.accuracy >= best_single.accuracy)
        ):
            return [best_pair]

        return [best_single]

    def induce(self, features: np.ndarray, outcomes: np.ndarray, action_id: int = 0) -> list[CausalRuleNode]:
        return self.induce_rules(features, outcomes, action_id=action_id)

    def export_operator_schemas(
        self, rules: Sequence[CausalRuleNode], action_id: int = 0
    ) -> list[OperatorSchema]:
        return [r.to_operator_schema(action_id=action_id) for r in rules]


# --------------------------------------------------------------------------- #
# 2. Sparse Factor Graph & Adaptive Dispatcher (Exact VE vs Damped SVMP)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FactorNode:
    """Factor potential over discrete variables `var_indices`."""

    var_indices: tuple[int, ...]
    potential: np.ndarray  # shape = tuple(var_dims[v] for v in var_indices), non-negative float64
    name: str = ""


@dataclass(frozen=True)
class InferenceResult:
    """Output of `AdaptiveFactorGraphInference.infer`."""

    marginals: np.ndarray  # float64[n_vars, 2] (or max_dim)
    backend_used: str  # "exact" | "damped_svmp"
    elapsed_ms: float
    converged: bool
    iterations: int


def _logsumexp(arr: np.ndarray, axis: int | tuple[int, ...] | None = None) -> np.ndarray | float:
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    if axis is None:
        return float(res.reshape(()))
    return np.squeeze(res, axis=axis)


def _apply_evidence(
    factors: Sequence[FactorNode],
    var_dims: dict[int, int],
    evidence: dict[int, int] | None,
) -> list[FactorNode]:
    out = list(factors)
    if evidence:
        for v, val in evidence.items():
            d = int(var_dims[int(v)])
            pot = np.full((d,), 1e-9, dtype=np.float64)
            pot[int(val)] = 1.0
            out.append(FactorNode(var_indices=(int(v),), potential=pot, name=f"ev_{v}"))
    return out


def _ve_query_single_var(
    query_var: int,
    n_vars: int,
    factors: Sequence[FactorNode],
    var_dims: dict[int, int],
) -> np.ndarray:
    """Exact min-degree Variable Elimination Sum-Product for one query variable."""
    # Represent active factors as (list_of_vars, log_potential_array)
    active: list[tuple[list[int], np.ndarray]] = []
    for f in factors:
        pot = np.asarray(f.potential, dtype=np.float64)
        active.append((list(f.var_indices), np.log(np.maximum(pot, 1e-30))))

    remaining = [v for v in range(n_vars) if v != query_var]
    while remaining:
        # Min-degree heuristic: choose variable with smallest induced clique size
        best_v = remaining[0]
        best_deg = 10**9
        for v in remaining:
            nbrs: set[int] = set()
            for scope, _ in active:
                if v in scope:
                    nbrs.update(scope)
            deg = len(nbrs) - 1 if v in nbrs else 0
            if deg < best_deg:
                best_deg = deg
                best_v = v
                if deg <= 1:
                    break
        remaining.remove(best_v)

        involved = [entry for entry in active if best_v in entry[0]]
        if not involved:
            continue
        active = [entry for entry in active if best_v not in entry[0]]

        # Combine involved factors in log space
        union_vars: list[int] = []
        for scope, _ in involved:
            for u in scope:
                if u not in union_vars:
                    union_vars.append(u)
        pos_map = {u: idx for idx, u in enumerate(union_vars)}
        shape = tuple(var_dims[u] for u in union_vars)
        combined = np.zeros(shape, dtype=np.float64)
        for scope, lp in involved:
            # Reshape / transpose lp into union_vars order
            # Handle duplicate vars in scope cleanly if ever present
            axes = [pos_map[u] for u in scope]
            order = np.argsort(axes)
            lp_t = np.transpose(lp, axes=order)
            expand_shape = [1] * len(union_vars)
            for u, sz in zip([scope[idx] for idx in order], lp_t.shape):
                expand_shape[pos_map[u]] = sz
            combined = combined + lp_t.reshape(expand_shape)

        elim_axis = pos_map[best_v]
        reduced = _logsumexp(combined, axis=elim_axis)
        new_scope = [u for u in union_vars if u != best_v]
        if new_scope:
            reduced = np.asarray(reduced, dtype=np.float64)
            reduced = reduced - float(np.max(reduced))
            active.append((new_scope, reduced))

    # Multiply remaining factors over query_var
    q_dim = int(var_dims[query_var])
    log_marg = np.zeros((q_dim,), dtype=np.float64)
    for scope, lp in active:
        if query_var in scope:
            log_marg = log_marg + lp.reshape(q_dim)
    log_marg = log_marg - float(_logsumexp(log_marg, axis=0))
    probs = np.exp(log_marg)
    probs = probs / np.maximum(np.sum(probs), 1e-12)
    return probs


def _run_damped_svmp(
    n_vars: int,
    factors: Sequence[FactorNode],
    var_dims: dict[int, int],
    *,
    damping: float = 0.5,
    max_iters: int = 100,
    tol: float = 1e-6,
) -> tuple[np.ndarray, bool, int]:
    """O(E) per-iteration log-domain Damped SVMP / Loopy Belief Propagation."""
    n_factors = len(factors)
    log_pots = [np.log(np.maximum(np.asarray(f.potential, dtype=np.float64), 1e-30)) for f in factors]
    scopes = [tuple(int(v) for v in f.var_indices) for f in factors]

    # Build variable -> list of (factor_idx, local_pos)
    var_adj: list[list[tuple[int, int]]] = [[] for _ in range(n_vars)]
    for fi, scope in enumerate(scopes):
        for loc, v in enumerate(scope):
            var_adj[v].append((fi, loc))

    # Messages indexed by [fi][loc]
    msg_f2v: list[list[np.ndarray]] = [
        [np.zeros(var_dims[v], dtype=np.float64) for v in scope] for scope in scopes
    ]
    msg_v2f: list[list[np.ndarray]] = [
        [np.zeros(var_dims[v], dtype=np.float64) for v in scope] for scope in scopes
    ]

    max_dim = max(var_dims.values())
    prev_margs = np.full((n_vars, max_dim), 1.0 / max_dim, dtype=np.float64)
    converged = False
    iters_done = 0

    for it in range(1, int(max_iters) + 1):
        iters_done = it
        # 1. Variable-to-factor messages: O(E)
        var_beliefs = np.zeros((n_vars, max_dim), dtype=np.float64)
        for v in range(n_vars):
            d = var_dims[v]
            total = np.zeros(d, dtype=np.float64)
            for fi, loc in var_adj[v]:
                total += msg_f2v[fi][loc]
            log_z = float(_logsumexp(total, axis=0))
            var_beliefs[v, :d] = np.exp(total - log_z)
            for fi, loc in var_adj[v]:
                out = total - msg_f2v[fi][loc]
                out -= float(_logsumexp(out, axis=0))
                msg_v2f[fi][loc] = out

        # 2. Factor-to-variable messages with probability-domain damping: O(E)
        for fi, scope in enumerate(scopes):
            k = len(scope)
            if k == 1:
                new_m = log_pots[fi] - float(_logsumexp(log_pots[fi], axis=0))
                msg_f2v[fi][0] = new_m
                continue
            joint = log_pots[fi].copy()
            for loc in range(k):
                sh = [1] * k
                sh[loc] = var_dims[scope[loc]]
                joint += msg_v2f[fi][loc].reshape(sh)
            for loc in range(k):
                sh = [1] * k
                sh[loc] = var_dims[scope[loc]]
                excl = joint - msg_v2f[fi][loc].reshape(sh)
                axes = tuple(ax for ax in range(k) if ax != loc)
                new_log = np.asarray(_logsumexp(excl, axis=axes), dtype=np.float64)
                new_log -= float(_logsumexp(new_log, axis=0))
                old_p = np.exp(msg_f2v[fi][loc])
                new_p = np.exp(new_log)
                blended = damping * old_p + (1.0 - damping) * new_p
                blended = np.maximum(blended, 1e-30)
                blended /= np.sum(blended)
                msg_f2v[fi][loc] = np.log(blended)

        # Compute updated marginals and check convergence
        cur_margs = np.zeros((n_vars, max_dim), dtype=np.float64)
        for v in range(n_vars):
            d = var_dims[v]
            total = np.zeros(d, dtype=np.float64)
            for fi, loc in var_adj[v]:
                total += msg_f2v[fi][loc]
            total -= float(_logsumexp(total, axis=0))
            p = np.exp(total)
            p /= np.maximum(np.sum(p), 1e-12)
            cur_margs[v, :d] = p

        diff = float(np.max(np.abs(cur_margs - prev_margs)))
        prev_margs = cur_margs
        if diff < tol:
            converged = True
            break

    return prev_margs, converged, iters_done


class AdaptiveFactorGraphInference:
    """Adaptive-dispatch sparse factor graph inference (`N_sub <= 30 -> exact`, `N_sub > 30 -> damped_svmp`)."""

    def __init__(
        self,
        exact_node_limit: int = 30,
        damping: float = 0.5,
        max_iters: int = 100,
        tol: float = 1e-6,
    ) -> None:
        self.exact_node_limit = int(exact_node_limit)
        self.damping = float(damping)
        self.max_iters = int(max_iters)
        self.tol = float(tol)

    def infer(
        self,
        n_vars: int,
        factors: Sequence[FactorNode],
        var_dims: dict[int, int] | None = None,
        mode: str = "adaptive",
        evidence: dict[int, int] | None = None,
    ) -> InferenceResult:
        n_v = int(n_vars)
        dims = {i: 2 for i in range(n_v)} if var_dims is None else {int(k): int(v) for k, v in var_dims.items()}
        eff_factors = _apply_evidence(factors, dims, evidence)

        req_mode = str(mode).lower()
        if req_mode == "adaptive":
            backend = "exact" if n_v <= self.exact_node_limit else "damped_svmp"
        elif req_mode == "exact":
            backend = "exact"
        elif req_mode in ("svmp", "damped_svmp"):
            backend = "damped_svmp"
        else:
            raise ValueError(f"Unknown inference mode: {mode!r}")

        t0 = time.perf_counter()
        if backend == "exact":
            max_dim = max(dims.values())
            margs = np.zeros((n_v, max_dim), dtype=np.float64)
            for v in range(n_v):
                p = _ve_query_single_var(v, n_v, eff_factors, dims)
                margs[v, : len(p)] = p
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InferenceResult(
                marginals=margs,
                backend_used="exact",
                elapsed_ms=float(elapsed_ms),
                converged=True,
                iterations=1,
            )

        margs, converged, iters = _run_damped_svmp(
            n_v,
            eff_factors,
            dims,
            damping=self.damping,
            max_iters=self.max_iters,
            tol=self.tol,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceResult(
            marginals=margs,
            backend_used="damped_svmp",
            elapsed_ms=float(elapsed_ms),
            converged=bool(converged),
            iterations=int(iters),
        )


def _exact_ladder_reference(n_nodes: int, factors: Sequence[FactorNode]) -> np.ndarray:
    """O(N) exact forward-backward transfer-matrix reference on a 2-row cyclic ladder (treewidth <= 3)."""
    # Group variables into pairs (rungs) r = 0..R-1 where rung r has vars (2r, 2r+1) (last rung may have 1 var)
    n_rungs = (n_nodes + 1) // 2
    rung_vars = [[2 * r] + ([2 * r + 1] if 2 * r + 1 < n_nodes else []) for r in range(n_rungs)]
    rung_states = [1 << len(rv) for rv in rung_vars]

    # Assign each factor to either a single rung r (unary/vertical) or adjacent rung pair (r, r+1)
    unary_rung = [np.zeros(rung_states[r], dtype=np.float64) for r in range(n_rungs)]
    pair_rung = [
        np.zeros((rung_states[r], rung_states[r + 1]), dtype=np.float64) for r in range(n_rungs - 1)
    ]

    for f in factors:
        rungs_hit = sorted({v // 2 for v in f.var_indices})
        lp = np.log(np.maximum(np.asarray(f.potential, dtype=np.float64), 1e-30))
        if len(rungs_hit) == 1:
            r = rungs_hit[0]
            rv = rung_vars[r]
            for st in range(rung_states[r]):
                bits = {rv[b]: (st >> b) & 1 for b in range(len(rv))}
                idx = tuple(bits[v] for v in f.var_indices)
                unary_rung[r][st] += lp[idx]
        elif len(rungs_hit) == 2 and rungs_hit[1] == rungs_hit[0] + 1:
            r = rungs_hit[0]
            rv0, rv1 = rung_vars[r], rung_vars[r + 1]
            for s0 in range(rung_states[r]):
                b0 = {rv0[b]: (s0 >> b) & 1 for b in range(len(rv0))}
                for s1 in range(rung_states[r + 1]):
                    b1 = {rv1[b]: (s1 >> b) & 1 for b in range(len(rv1))}
                    bits = {**b0, **b1}
                    idx = tuple(bits[v] for v in f.var_indices)
                    pair_rung[r][s0, s1] += lp[idx]
        else:
            raise ValueError(f"Factor {f.var_indices} spans non-adjacent rungs {rungs_hit}")

    # Forward pass
    alpha = [np.zeros(rung_states[r], dtype=np.float64) for r in range(n_rungs)]
    alpha[0] = unary_rung[0].copy()
    alpha[0] -= float(_logsumexp(alpha[0], axis=0))
    for r in range(n_rungs - 1):
        mat = alpha[r][:, None] + pair_rung[r] + unary_rung[r + 1][None, :]
        nxt = np.asarray(_logsumexp(mat, axis=0), dtype=np.float64)
        nxt -= float(_logsumexp(nxt, axis=0))
        alpha[r + 1] = nxt

    # Backward pass
    beta = [np.zeros(rung_states[r], dtype=np.float64) for r in range(n_rungs)]
    for r in range(n_rungs - 2, -1, -1):
        mat = pair_rung[r] + (unary_rung[r + 1] + beta[r + 1])[None, :]
        prv = np.asarray(_logsumexp(mat, axis=1), dtype=np.float64)
        prv -= float(_logsumexp(prv, axis=0))
        beta[r] = prv

    margs = np.zeros((n_nodes, 2), dtype=np.float64)
    for r in range(n_rungs):
        log_joint = alpha[r] + beta[r]
        log_joint -= float(_logsumexp(log_joint, axis=0))
        probs = np.exp(log_joint)
        probs /= np.sum(probs)
        rv = rung_vars[r]
        for b, v in enumerate(rv):
            p1 = sum(probs[st] for st in range(rung_states[r]) if (st >> b) & 1)
            margs[v, 0] = 1.0 - p1
            margs[v, 1] = p1
    return margs


def build_synthetic_cyclic_factor_graph(
    n_nodes: int,
    seed: int = 0,
    coupling: float = 0.45,
) -> tuple[list[FactorNode], dict[int, int], np.ndarray]:
    """Build a bounded-treewidth (tw <= 3) cyclic sparse factor graph with pairwise & soft AND/OR loops.

    Returns `(factors, var_dims, exact_ref_marginals)` where `exact_ref_marginals` is
    computed via O(N) exact rung transfer-matrix Sum-Product for unbiased SVMP MAE auditing.
    """
    n_v = int(n_nodes)
    rng = np.random.default_rng(int(seed) * 1009 + n_v)
    var_dims = {i: 2 for i in range(n_v)}
    factors: list[FactorNode] = []

    # 1. Unary priors on all nodes
    for i in range(n_v):
        bias = float(rng.uniform(-0.7, 0.7))
        pot = np.array([math.exp(-0.5 * bias), math.exp(0.5 * bias)], dtype=np.float64)
        factors.append(FactorNode(var_indices=(i,), potential=pot, name=f"u_{i}"))

    # 2. Cyclic 2-row ladder: vertical rungs (2r, 2r+1) + horizontal rails (2r, 2r+2) & (2r+1, 2r+3) -> 4-cycles!
    n_rungs = (n_v + 1) // 2
    for r in range(n_rungs):
        u = 2 * r
        v = 2 * r + 1
        if v < n_v:
            c = float(rng.uniform(0.5, 1.0)) * float(coupling)
            pot = np.array([[math.exp(c), math.exp(-c)], [math.exp(-c), math.exp(c)]], dtype=np.float64)
            factors.append(FactorNode(var_indices=(u, v), potential=pot, name=f"rung_{r}"))

        if r + 1 < n_rungs:
            for offset in (0, 1):
                a = 2 * r + offset
                b = 2 * (r + 1) + offset
                if a < n_v and b < n_v:
                    c = float(rng.uniform(0.5, 1.0)) * float(coupling) * (1.0 if (r + offset) % 2 == 0 else -1.0)
                    pot = np.array([[math.exp(c), math.exp(-c)], [math.exp(-c), math.exp(c)]], dtype=np.float64)
                    factors.append(FactorNode(var_indices=(a, b), potential=pot, name=f"rail_{r}_{offset}"))

            # Soft 3-variable AND/OR causal factor inside each cyclic ladder cell (2r, 2r+1, 2r+2)
            a, b, t = 2 * r, 2 * r + 1, 2 * (r + 1)
            if b < n_v and t < n_v:
                strength = 0.65 * float(coupling)
                pot3 = np.ones((2, 2, 2), dtype=np.float64)
                is_and = (r % 2 == 0)
                for va in (0, 1):
                    for vb in (0, 1):
                        truth = (va & vb) if is_and else (va | vb)
                        for vt in (0, 1):
                            pot3[va, vb, vt] = math.exp(strength if vt == truth else -strength)
                factors.append(
                    FactorNode(
                        var_indices=(a, b, t),
                        potential=pot3,
                        name=f"{'and' if is_and else 'or'}_{r}",
                    )
                )

    ref_marginals = _exact_ladder_reference(n_v, factors)
    return factors, var_dims, ref_marginals


# --------------------------------------------------------------------------- #
# 3. Fair Black-Box Agents (SinglePreconditionBaseline vs CompoundCausalEFE)
# --------------------------------------------------------------------------- #


class _BaseStep5AAgent:
    """Shared black-box action-operator discovery, EFE navigation, and freeze-safe state."""

    def __init__(
        self,
        n_actions: int = 6,
        *,
        max_degree: int = 2,
        seed: int = 0,
        obs_shape: tuple[int, ...] | None = None,
        obs_dim: int | None = None,
        n_objects: int | None = None,
    ) -> None:
        _ = obs_shape, obs_dim, n_objects
        self.n_actions = int(n_actions)
        self.max_degree = int(max_degree)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed * 97 + 13)

        self.inducer = CompoundCausalInducer(max_degree=self.max_degree)
        self.inference = AdaptiveFactorGraphInference(exact_node_limit=30)

        # Long-term learned state (strictly frozen when freeze_learning=True)
        self._action_trials: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self._next_act: int | None = None
        self._prev_act: int | None = None
        self._toggle_act: int | None = None
        self._pickup_act: int | None = None
        self._drop_act: int | None = None
        self._activate_act: int | None = None
        self._causal_X: list[list[int]] = []
        self._causal_y: list[int] = []
        self._induced_rules: list[CausalRuleNode] = []
        self._operator_schemas: list[OperatorSchema] = []
        self._train_episodes_seen: int = 0

        # Episodic state (reset every episode; never in long-term snapshot)
        self._ep_frozen: bool = False
        self._ep_step: int = 0
        self._ep_seen_cats: set[int] = set()
        self._ep_full_scan_done: bool = False
        self._ep_visited_cursors: set[int] = set()
        self._ep_start_cursor: int | None = None
        self._ep_prev_cursor: int | None = None
        self._ep_tried_goal_after_scan: bool = False
        self._ep_target_z: dict[int, int] = {}
        self._ep_plan_phase: str = "set"  # "set" | "activate"
        self._ep_last_obs: np.ndarray = np.zeros(16, dtype=np.float32)
        self._ep_working_mem: list[int] = []

    @staticmethod
    def _extract_z(obs: np.ndarray) -> np.ndarray:
        return (obs[0:7] > 0.5).astype(np.int32)

    @staticmethod
    def _extract_cur_cat(obs: np.ndarray) -> int:
        if float(obs[7]) > 0.5:
            return -1
        sl = obs[8:14]
        if float(np.max(sl)) < 0.5:
            return -1
        return int(np.argmax(sl))

    def _update_episodic_sight(self, obs: np.ndarray) -> None:
        cur_cat = self._extract_cur_cat(obs)
        if cur_cat >= 0:
            self._ep_seen_cats.add(cur_cat)
        c_bucket = int(round(float(obs[15]) * 10000.0))
        if self._ep_start_cursor is None:
            self._ep_start_cursor = c_bucket
        elif (
            self._ep_prev_cursor is not None
            and c_bucket != self._ep_prev_cursor
            and c_bucket == self._ep_start_cursor
            and len(self._ep_visited_cursors) >= 2
        ):
            # Completed a full ring traversal back to the episode starting cursor (works for any n_objects)
            self._ep_full_scan_done = True
        self._ep_visited_cursors.add(c_bucket)
        self._ep_prev_cursor = c_bucket

    def _infer_target_z_from_rules(self, obs: np.ndarray) -> dict[int, int]:
        """Compute target controllable factor assignment via AdaptiveFactorGraphInference."""
        if not self._induced_rules:
            return {}

        if self.max_degree == 1:
            # Single-precondition baseline: only enforces its single induced factor
            r = self._induced_rules[0]
            return {int(r.var_indices[0]): int(r.target_values[0])}

        # Compound causal agent: build sparse factor graph over Z_0..Z_6 + Goal(7) and infer P(Z_i=1 | Goal=1)
        z_now = self._extract_z(obs)
        n_vars = 8  # 0..5 categories, 6 hand_full, 7 goal
        factors: list[FactorNode] = []

        # Mild prior favoring current state (minimum intervention cost)
        for v in range(7):
            p_keep = 0.54 if int(z_now[v]) == 1 else 0.46
            factors.append(FactorNode(var_indices=(v,), potential=np.array([1.0 - p_keep, p_keep]), name=f"stay_{v}"))

        # Add soft logical factor nodes for every induced rule
        for idx, r in enumerate(self._induced_rules):
            if r.rule_type == "single":
                v0, tv0 = int(r.var_indices[0]), int(r.target_values[0])
                pot = np.full((2, 2), 0.02, dtype=np.float64)
                pot[tv0, 1] = 0.98
                pot[1 - tv0, 0] = 0.98
                factors.append(FactorNode(var_indices=(v0, 7), potential=pot, name=f"r_single_{idx}"))
            elif r.rule_type == "and":
                v0, v1 = int(r.var_indices[0]), int(r.var_indices[1])
                tv0, tv1 = int(r.target_values[0]), int(r.target_values[1])
                pot = np.full((2, 2, 2), 0.02, dtype=np.float64)
                for a in (0, 1):
                    for b in (0, 1):
                        sat = int(a == tv0 and b == tv1)
                        pot[a, b, sat] = 0.98
                factors.append(FactorNode(var_indices=(v0, v1, 7), potential=pot, name=f"r_and_{idx}"))
            elif r.rule_type == "or":
                v0, v1 = int(r.var_indices[0]), int(r.var_indices[1])
                tv0, tv1 = int(r.target_values[0]), int(r.target_values[1])
                pot = np.full((2, 2, 2), 0.02, dtype=np.float64)
                for a in (0, 1):
                    for b in (0, 1):
                        sat = int(a == tv0 or b == tv1)
                        pot[a, b, sat] = 0.98
                factors.append(FactorNode(var_indices=(v0, v1, 7), potential=pot, name=f"r_or_{idx}"))

        # Condition on Goal = 1 plus any already-satisfied OR branches or absent categories
        evidence: dict[int, int] = {7: 1}
        for r in self._induced_rules:
            if r.rule_type == "or":
                v0, v1 = int(r.var_indices[0]), int(r.var_indices[1])
                tv0, tv1 = int(r.target_values[0]), int(r.target_values[1])
                if int(z_now[v0]) == tv0:
                    evidence[v0] = tv0
                elif int(z_now[v1]) == tv1:
                    evidence[v1] = tv1
                elif self._ep_full_scan_done:
                    if v0 < 6 and v0 not in self._ep_seen_cats:
                        evidence[v0] = 0
                    if v1 < 6 and v1 not in self._ep_seen_cats:
                        evidence[v1] = 0

        res = self.inference.infer(n_vars=n_vars, factors=factors, mode="adaptive", evidence=evidence)
        targets: dict[int, int] = {}
        involved_vars = {int(v) for r in self._induced_rules for v in r.var_indices}
        for v in sorted(involved_vars):
            p1 = float(res.marginals[v, 1])
            if p1 > 0.55:
                targets[v] = 1
            elif p1 < 0.45:
                targets[v] = 0
        # For OR rules before either branch is satisfied, mark both branches as desirable targets
        for r in self._induced_rules:
            if r.rule_type == "or":
                v0, v1 = int(r.var_indices[0]), int(r.var_indices[1])
                tv0, tv1 = int(r.target_values[0]), int(r.target_values[1])
                if int(z_now[v0]) != tv0 and int(z_now[v1]) != tv1:
                    if not (self._ep_full_scan_done and v0 < 6 and v0 not in self._ep_seen_cats):
                        targets[v0] = tv0
                    if not (self._ep_full_scan_done and v1 < 6 and v1 not in self._ep_seen_cats):
                        targets[v1] = tv1
        return targets

    def _rules_currently_satisfied(self, obs: np.ndarray) -> bool:
        if not self._induced_rules:
            return False
        z_now = self._extract_z(obs)
        return all(r.evaluate(z_now) for r in self._induced_rules)

    def _choose_training_intervention(self, obs: np.ndarray) -> dict[int, int]:
        """Pick an informative black-box intervention subset over controllable factors Z_0..Z_6."""
        # If we already have a well-supported rule, exploit 35% of the time and probe 65% of the time
        if self._induced_rules and len(self._causal_y) >= 12 and int(np.sum(self._causal_y)) >= 3:
            if float(self.rng.random()) < 0.45:
                return self._infer_target_z_from_rules(obs)

        # Systematic epistemic exploration: sample 1 or 2 categories to turn ON, plus random hand_full in {0, 1}
        k_on = int(self.rng.choice([1, 2, 2, 3]))
        chosen_cats = [int(c) for c in self.rng.choice(6, size=k_on, replace=False)]
        targets: dict[int, int] = {c: 1 for c in chosen_cats}
        targets[6] = int(self.rng.integers(0, 2))
        return targets

    def _deduce_missing_activate_action(self) -> int | None:
        if self._activate_act is not None:
            return self._activate_act
        known = {a for a in (self._next_act, self._prev_act, self._toggle_act, self._pickup_act, self._drop_act) if a is not None}
        remaining = [a for a in range(self.n_actions) if a not in known]
        if len(remaining) == 1:
            return remaining[0]
        return None

    def reset_episode(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        _ = info
        self._ep_frozen = bool(freeze_learning)
        self._ep_step = 0
        self._ep_seen_cats = set()
        self._ep_full_scan_done = False
        self._ep_visited_cursors = set()
        self._ep_start_cursor = None
        self._ep_prev_cursor = None
        self._ep_tried_goal_after_scan = False
        self._ep_working_mem = []
        self._ep_last_obs = np.asarray(obs, dtype=np.float32).copy()
        self._update_episodic_sight(self._ep_last_obs)
        if self._ep_frozen:
            self._ep_target_z = self._infer_target_z_from_rules(self._ep_last_obs)
        else:
            self._ep_target_z = self._choose_training_intervention(self._ep_last_obs)
        self._ep_plan_phase = "set"

    def select_action(
        self,
        obs: np.ndarray,
        eval_mode: bool = False,
        freeze_learning: bool = False,
    ) -> int:
        obs_arr = np.asarray(obs, dtype=np.float32)
        self._ep_last_obs = obs_arr.copy()
        self._update_episodic_sight(obs_arr)
        is_eval = bool(eval_mode or freeze_learning or self._ep_frozen)

        # Phase 1: Pure black-box operator discovery during training until core actions are known
        if not is_eval:
            for a in range(self.n_actions):
                if int(self._action_trials[a]) == 0:
                    return a
            # If pickup/drop/toggle not yet all discovered, briefly probe unknown actions at suitable states
            known = {a for a in (self._next_act, self._prev_act, self._toggle_act, self._pickup_act, self._drop_act, self._activate_act) if a is not None}
            unknown = [a for a in range(self.n_actions) if a not in known]
            if unknown and self._ep_step < 14:
                if float(obs_arr[7]) > 0.5 and self._next_act is not None:
                    # Step off goal station if toggle/pickup still unknown
                    if self._toggle_act is None or self._pickup_act is None:
                        return self._next_act
                return int(unknown[self._ep_step % len(unknown)])

        move_a = self._next_act if self._next_act is not None else (self._prev_act if self._prev_act is not None else 0)
        act_goal = self._deduce_missing_activate_action()
        if act_goal is None:
            act_goal = int(self.rng.integers(0, self.n_actions))

        z_now = self._extract_z(obs_arr)
        cur_cat = self._extract_cur_cat(obs_arr)
        at_goal = float(obs_arr[7]) > 0.5

        if is_eval:
            targets = self._infer_target_z_from_rules(obs_arr)
            # Check hand_full target (Z_6) first — drop or pickup anywhere!
            if 6 in targets and int(z_now[6]) != int(targets[6]):
                if int(targets[6]) == 0 and self._drop_act is not None:
                    return self._drop_act
                if int(targets[6]) == 1 and not at_goal and self._pickup_act is not None:
                    return self._pickup_act

            # If induced rule is already satisfied, go straight to goal terminal and activate!
            if self._rules_currently_satisfied(obs_arr):
                if at_goal:
                    return act_goal
                return move_a

            # Otherwise toggle any current station whose category needs to match target
            if cur_cat >= 0 and cur_cat in targets and int(z_now[cur_cat]) != int(targets[cur_cat]):
                if self._toggle_act is not None:
                    return self._toggle_act

            # If we finished a full ring scan and couldn't satisfy rule (e.g. single_precond missing OR branch),
            # try activating at goal once (avoid infinite silent spinning at the goal station)
            if self._ep_full_scan_done and at_goal and not self._ep_tried_goal_after_scan:
                self._ep_tried_goal_after_scan = True
                return act_goal
            return move_a

        # Training mode: execute current epistemic intervention targets, then test ACTIVATE at goal
        targets = self._ep_target_z
        if 6 in targets and int(z_now[6]) != int(targets[6]):
            if int(targets[6]) == 0 and self._drop_act is not None:
                return self._drop_act
            if int(targets[6]) == 1 and not at_goal and self._pickup_act is not None:
                return self._pickup_act

        # Check whether any desired category in targets (that we haven't ruled out) is at current station
        if cur_cat >= 0 and cur_cat in targets and int(z_now[cur_cat]) != int(targets[cur_cat]):
            if self._toggle_act is not None:
                return self._toggle_act

        # Check if all reachable targets are set or we have completed a pass around the ring -> test goal!
        needed_cats = [c for c, v in targets.items() if c < 6 and int(z_now[c]) != int(v)]
        ready_to_test = (len(needed_cats) == 0) or (self._ep_step % 9 >= 7)
        if ready_to_test and at_goal:
            return act_goal
        return move_a

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        step_info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        _ = step_info
        obs_arr = np.asarray(obs, dtype=np.float32)
        nobs_arr = np.asarray(next_obs, dtype=np.float32)
        act = int(action)
        self._ep_step += 1
        self._ep_last_obs = nobs_arr.copy()
        self._update_episodic_sight(nobs_arr)

        if float(reward) > 0.0:
            self._ep_working_mem.append(1)

        is_frozen = bool(freeze_learning) or self._ep_frozen
        if is_frozen:
            return

        # Long-term operator induction (strictly skipped when freeze_learning=True)
        self._action_trials[act] += 1
        d_cur = float(nobs_arr[15] - obs_arr[15])
        if abs(d_cur) > 1e-4:
            # Wrap-around normalized ring delta in (0, 1)
            fwd_delta = d_cur % 1.0
            if fwd_delta < 0.5:
                self._next_act = act
            else:
                self._prev_act = act
        elif float(obs_arr[7]) < 0.5 and abs(float(nobs_arr[14] - obs_arr[14])) > 0.5:
            self._toggle_act = act
        elif float(obs_arr[6]) < 0.5 and float(nobs_arr[6]) > 0.5:
            self._pickup_act = act
        elif float(obs_arr[6]) > 0.5 and float(nobs_arr[6]) < 0.5:
            self._drop_act = act
        elif float(obs_arr[7]) > 0.5 and (
            float(reward) > 0.0 or act == self._deduce_missing_activate_action()
        ):
            self._activate_act = act

        # Log causal activation trials at goal terminal
        if float(obs_arr[7]) > 0.5 and self._activate_act is not None and act == self._activate_act:
            z_before = self._extract_z(obs_arr)
            succ = 1 if float(reward) > 0.0 else 0
            self._causal_X.append([int(v) for v in z_before])
            self._causal_y.append(int(succ))
            if not succ:
                # Immediately try a fresh intervention subset in the same episode
                self._ep_target_z = self._choose_training_intervention(nobs_arr)

            if len(self._causal_y) >= 6 and int(np.sum(self._causal_y)) >= 1:
                x_mat = np.asarray(self._causal_X, dtype=np.int32)
                y_vec = np.asarray(self._causal_y, dtype=np.int32)
                self._induced_rules = self.inducer.induce_rules(x_mat, y_vec, action_id=self._activate_act)
                self._operator_schemas = self.inducer.export_operator_schemas(
                    self._induced_rules, action_id=self._activate_act
                )

        if done:
            self._train_episodes_seen += 1

    def get_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        s = self._ep_last_obs if obs is None else np.asarray(obs, dtype=np.float32)
        z = self._extract_z(s)
        cur_cat = self._extract_cur_cat(s)
        factors = np.concatenate([z, np.array([cur_cat, int(s[7] > 0.5)], dtype=np.int32)], axis=0)
        conf = np.ones(factors.shape[0], dtype=np.float32)
        return FactorBelief(
            discrete_factors=factors,
            factor_conf=conf,
            working_mem=tuple(self._ep_working_mem[-8:]),
        )

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        """Bit-exact immutable snapshot of all long-term learned state."""
        return {
            "action_trials": self._action_trials.copy(),
            "next_act": self._next_act,
            "prev_act": self._prev_act,
            "toggle_act": self._toggle_act,
            "pickup_act": self._pickup_act,
            "drop_act": self._drop_act,
            "activate_act": self._activate_act,
            "causal_X": tuple(tuple(row) for row in self._causal_X),
            "causal_y": tuple(self._causal_y),
            "induced_rules": copy.deepcopy(self._induced_rules),
            "operator_schemas": copy.deepcopy(self._operator_schemas),
            "train_episodes_seen": int(self._train_episodes_seen),
        }


class SinglePreconditionBaselineAgent(_BaseStep5AAgent):
    """Fair Baseline: Identical black-box agent restricted strictly to `max_degree = 1` single preconditions."""

    def __init__(self, n_actions: int = 6, seed: int = 0, **kwargs: Any) -> None:
        kwargs.pop("max_degree", None)
        super().__init__(n_actions=n_actions, max_degree=1, seed=seed, **kwargs)


class CompoundCausalEFEAgent(_BaseStep5AAgent):
    """Step 5A Agent: Synergy-driven AND/OR Causal Induction + Adaptive Sparse Factor Graph Inference."""

    def __init__(self, n_actions: int = 6, seed: int = 0, **kwargs: Any) -> None:
        kwargs.pop("max_degree", None)
        super().__init__(n_actions=n_actions, max_degree=2, seed=seed, **kwargs)
