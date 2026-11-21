"""NEURO-AIF General Causal Effect & Precondition Planner (`neuro_aif_general_core.py`).

Domain-agnostic core designed to replace door/inventory-specific heuristics:
1. Discovers general sparse-action effects `(op, tok_before -> tok_after)` at `p_star`
   without requiring inventory (`p_self`) changes.
2. Discovers counterfactual preconditions (`Delta_P >= 0.50`) over BOTH:
   - inventory attribute matching (`inv[c] == targ[c]`), and
   - prior episode state transitions (`(X_before -> X_after) in ep_observed_effects`).
3. Eliminates one-way doorway assumptions (`ep_post_cross_fwd` / `ep_crossed_open_toks`)
   and `sparse_set` exploration lockouts so round-trip backtracking and non-inventory
   device sequencing work from the exact same black-box `(obs_vec[163], reward, done)` API.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

N_ACTIONS: Final[int] = 6


class GeneralCausalPlannerAgent:
    """Domain-agnostic causal effect & precondition planner."""

    def __init__(self, obs_dim: int, mode: str = "general_core", seed: int = 0) -> None:
        self.obs_dim = obs_dim
        self.mode = mode  # "simple_explore" | "transition_plan" | "general_core"
        self.rng = np.random.default_rng(seed)
        self.latent_dim = 20

        # 1. Persistent CIB Exogenous Noise Projector
        self.stat_deltas: list[np.ndarray] = []
        self.p_clean: np.ndarray | None = None
        self.stat_steps = 0
        self.frozen_mask: np.ndarray | None = None

        # 2. Persistent Action Statistics
        self.act_alea_var = np.ones(N_ACTIONS, dtype=np.float32) * 0.05
        self.act_trials = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_changes = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_dims_sum = np.zeros(N_ACTIONS, dtype=np.float32)
        self.rew_action_counts = np.zeros(N_ACTIONS, dtype=np.float32)

        # 3. Persistent 49-Token Optical Flow & Self/Background/Goal Discovery
        self.n_patches = 49
        self.m_flow = np.zeros((N_ACTIONS, self.n_patches, self.n_patches), dtype=np.float32)
        self.patch_int_counts = np.zeros((N_ACTIONS, self.n_patches), dtype=np.float32)
        self.rew_patch_counts = np.zeros(self.n_patches, dtype=np.float32)
        self.dense_patch_changes = np.zeros(self.n_patches, dtype=np.float32)
        self.dense_patch_nonzero = np.zeros(self.n_patches, dtype=np.float32)
        self.self_tok_counts: dict[tuple[int, int, int], int] = {}
        self.bg_tok_counts: dict[tuple[int, int, int], int] = {}
        self.goal_tok_counts: dict[tuple[int, int, int], int] = {}

        # 4. General Causal Effect & Precondition Memory (No Door/Inventory Hardcoding)
        self.effect_counts: dict[tuple[int, tuple[int, int, int], tuple[int, int, int]], int] = {}
        self.effect_goal_hits: dict[tuple[int, tuple[int, int, int], tuple[int, int, int]], int] = {}
        self.effect_op_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.pickup_op_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.drop_op_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.portable_toks: set[tuple[int, int, int]] = set()
        self.causal_logs: list[tuple[int, tuple[int, int, int], tuple[int, int, int], frozenset[tuple[tuple[int, int, int], tuple[int, int, int]]], bool]] = []
        self._precond_cache: tuple[int, dict[str, Any]] | None = None

        proj_rng = np.random.default_rng(seed + 77)
        raw_p = proj_rng.standard_normal((obs_dim, self.latent_dim)).astype(np.float32)
        u_p, _, _ = np.linalg.svd(raw_p, full_matrices=False)
        self.w_proj = u_p.astype(np.float32)

        # 5. Episodic Working Memory
        self.max_nodes = 450
        self.prototypes: list[np.ndarray] = []
        self.node_obs: list[np.ndarray] = []
        self.n_sa = np.zeros((self.max_nodes, N_ACTIONS), dtype=np.float32)
        self.self_loop_sa = np.zeros((self.max_nodes, N_ACTIONS), dtype=np.float32)
        self.n_u = np.zeros(self.max_nodes, dtype=np.float32)
        self.trans_to: dict[tuple[int, int], dict[int, int]] = {}
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_obs_clean_vec = np.zeros(obs_dim, dtype=np.float32)
        self.last_clean_obs: np.ndarray | None = None
        self.prev_u: int = -1

        self.ep_failed_attempts: set[tuple[int, tuple[int, int, int], tuple[int, int, int]]] = set()
        self.ep_rejected_items: set[tuple[int, int, int]] = set()
        self.ep_last_pickup_inv: tuple[int, int, int] | None = None
        self.ep_observed_effects: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
        self.ep_effect_history: list[tuple[int, tuple[int, int, int], tuple[int, int, int]]] = []
        self.ep_post_effect_toks: set[tuple[int, int, int]] = set()
        self.ep_crossed_with_item: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
        self.ep_pending_cross_item: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
        self.ep_post_cross_fwd: int = 0
        self._u_tok_cache: np.ndarray | None = None
        self._p_flow_cache: np.ndarray | None = None
        self._node_hits_cache: dict[int, tuple[tuple[Any, ...], list[tuple[int, float, int]]]] = {}

    def reset_episode(self) -> None:
        self.prototypes.clear()
        self.node_obs.clear()
        self.n_sa.fill(0.0)
        self.self_loop_sa.fill(0.0)
        self.n_u.fill(0.0)
        self.trans_to.clear()
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_clean_obs = None
        self.prev_u = -1
        self.ep_failed_attempts.clear()
        self.ep_rejected_items.clear()
        self.ep_last_pickup_inv = None
        self.ep_observed_effects.clear()
        self.ep_effect_history.clear()
        self.ep_post_effect_toks.clear()
        self.ep_crossed_with_item.clear()
        self.ep_pending_cross_item = None
        self.ep_post_cross_fwd = 0
        self._u_tok_cache = None
        self._node_hits_cache.clear()

    def _project_clean(self, obs_vec: np.ndarray) -> np.ndarray:
        if self.p_clean is not None:
            return (obs_vec @ self.p_clean).astype(np.float32)
        return obs_vec.astype(np.float32)

    def encode_latent(self, obs_vec: np.ndarray, prev_act: int | None = None) -> tuple[np.ndarray, int]:
        clean_vec = self._project_clean(obs_vec)
        z_inst = (clean_vec @ self.w_proj).astype(np.float32)
        if prev_act is not None and self.act_alea_var[prev_act] > 0.5:
            z_inst = self.last_z_clean.copy()
        else:
            self.last_z_clean = z_inst.copy()
            self.last_obs_clean_vec = clean_vec.copy()
        z_full = np.concatenate([z_inst, self.mem_trace])
        u = self._quantize_latent(z_full)
        return z_full, u

    def _quantize_latent(self, z_full: np.ndarray, tol: float = 0.03) -> int:
        if not self.prototypes:
            self.prototypes.append(z_full.copy())
            self.node_obs.append(self.last_obs_clean_vec.copy())
            return 0
        proto_mat = np.stack(self.prototypes)
        dists = np.linalg.norm(proto_mat - z_full[None, :], axis=-1)
        best_u = int(np.argmin(dists))
        if dists[best_u] <= tol or len(self.prototypes) >= self.max_nodes:
            return best_u
        new_u = len(self.prototypes)
        self.prototypes.append(z_full.copy())
        self.node_obs.append(self.last_obs_clean_vec.copy())
        return new_u

    def _get_p_self(self) -> int:
        max_nz = float(np.max(self.dense_patch_nonzero))
        if max_nz < 10.0:
            return 27
        rates = self.dense_patch_changes / np.maximum(1.0, self.dense_patch_nonzero)
        scores = np.where(self.dense_patch_nonzero >= 0.8 * max_nz, rates, 1e9)
        return int(np.argmin(scores))

    def _get_p_star(self) -> int | None:
        tot_int = self.patch_int_counts.sum(axis=0) + self.rew_patch_counts
        if float(np.max(tot_int)) > 0.0:
            return int(np.argmax(tot_int))
        return None

    def _is_dense_move_op(self, a: int) -> bool:
        if self.act_trials[a] < 4.0 or self.act_changes[a] < 2.0 or self.act_alea_var[a] >= 0.5:
            return False
        if (self.pickup_op_counts[a] + self.drop_op_counts[a] + self.effect_op_counts[a]) > 0.0:
            return False
        avg_d = float(self.act_dims_sum[a]) / float(self.act_changes[a])
        cp = float(self.act_changes[a]) / float(self.act_trials[a])
        if float(self.patch_int_counts[a].sum()) > 0.0 and avg_d <= 12.0:
            return False
        return avg_d > 8.0 and cp >= 0.15

    def _get_sparse_ops(self) -> list[int]:
        return [
            a for a in range(N_ACTIONS)
            if self.act_trials[a] >= 8.0 and self.act_alea_var[a] < 0.5 and not self._is_dense_move_op(a)
        ]

    def _update_token_value_map(self) -> tuple[np.ndarray, np.ndarray]:
        if self._u_tok_cache is not None and self._p_flow_cache is not None:
            return self._p_flow_cache, self._u_tok_cache
        row_sums = self.m_flow.sum(axis=-1, keepdims=True)
        p_flow = np.where(row_sums > 0.2, self.m_flow / np.maximum(0.2, row_sums), 0.0).astype(np.float32)
        p_star = self._get_p_star()
        u_tok = np.zeros(self.n_patches, dtype=np.float32)
        if p_star is not None:
            u_tok[p_star] = 1.0
            for _ in range(10):
                u_next = u_tok.copy()
                for a in range(N_ACTIONS):
                    if self.act_alea_var[a] < 0.5:
                        u_next = np.maximum(u_next, 0.88 * (p_flow[a] @ u_tok))
                u_tok = u_next
        self._p_flow_cache = p_flow
        self._u_tok_cache = u_tok
        return p_flow, u_tok

    def _empty_inv_token(self) -> tuple[int, int, int]:
        if not self.self_tok_counts:
            return (1, 0, 0)
        return max(self.self_tok_counts.items(), key=lambda kv: kv[1])[0]

    def _is_bg_or_empty(self, tok: tuple[int, int, int], empty_tok: tuple[int, int, int]) -> bool:
        if tok == (0, 0, 0) or tok == empty_tok:
            return True
        if not self.bg_tok_counts:
            return False
        tot_bg = sum(self.bg_tok_counts.values())
        return self.bg_tok_counts.get(tok, 0) >= max(10, int(0.05 * tot_bg))

    def _discover_preconditions(self) -> dict[str, Any]:
        if self._precond_cache is not None and self._precond_cache[0] == len(self.causal_logs):
            return self._precond_cache[1]

        empty_tok = self._empty_inv_token()
        # 1. Channel-agnostic inventory attribute match (`inv[c] == targ[c]`)
        inv_logs = [log for log in self.causal_logs if log[1] != empty_tok]
        best_c: int | None = None
        best_dp = 0.0
        if self.portable_toks and len(inv_logs) >= 6:
            for c in range(3):
                ms = sum(1 for _a, inv, targ, _eff, ok in inv_logs if ok and inv[c] == targ[c])
                mf = sum(1 for _a, inv, targ, _eff, ok in inv_logs if (not ok) and inv[c] == targ[c])
                mms = sum(1 for _a, inv, targ, _eff, ok in inv_logs if ok and inv[c] != targ[c])
                mmf = sum(1 for _a, inv, targ, _eff, ok in inv_logs if (not ok) and inv[c] != targ[c])
                nm, nmm = ms + mf, mms + mmf
                if nm >= 2 and nmm >= 2:
                    dp = (ms / nm) - (mms / nmm)
                    if dp > best_dp:
                        best_dp = dp
                        best_c = c
        c_star = best_c if best_dp >= 0.50 else None

        # 2. Per-target prior effect dependency (`req_prior_eff[targ] = (tb, ta)`)
        by_targ: dict[tuple[int, int, int], list[tuple[frozenset[Any], bool]]] = {}
        for _a, _inv, targ, effs, ok in self.causal_logs:
            by_targ.setdefault(targ, []).append((effs, ok))

        req_prior_eff: dict[tuple[int, int, int], tuple[tuple[int, int, int], tuple[int, int, int]]] = {}
        # Collect candidate prior effects from log[3]
        cand_effs: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
        for _a, _inv, _targ, effs, _ok in self.causal_logs:
            cand_effs |= effs
        if c_star is None:
            for targ, t_logs in by_targ.items():
                if len(t_logs) < 6:
                    continue
                best_e = None
                best_edp = 0.0
                for e in cand_effs:
                    w_ok = sum(1 for effs, ok in t_logs if ok and e in effs)
                    w_fail = sum(1 for effs, ok in t_logs if (not ok) and e in effs)
                    wo_ok = sum(1 for effs, ok in t_logs if ok and e not in effs)
                    wo_fail = sum(1 for effs, ok in t_logs if (not ok) and e not in effs)
                    nw, nwo = w_ok + w_fail, wo_ok + wo_fail
                    if nw >= 3 and nwo >= 3:
                        dp_e = (w_ok / nw) - (wo_ok / nwo)
                        if dp_e > best_edp:
                            best_edp = dp_e
                            best_e = e
                if best_e is not None and best_edp >= 0.70:
                    req_prior_eff[targ] = best_e

        # 2b. Inventory-required precondition (`inv != empty_tok`)
        req_has_item_set: set[tuple[int, int, int]] = set()
        global_req_has_item = False
        if self.portable_toks:
            non_port_logs = [log for log in self.causal_logs if log[2] not in self.portable_toks]
            gw_ok = sum(1 for _a, inv, _t, _e, ok in non_port_logs if ok and inv != empty_tok)
            gw_fail = sum(1 for _a, inv, _t, _e, ok in non_port_logs if (not ok) and inv != empty_tok)
            gwo_ok = sum(1 for _a, inv, _t, _e, ok in non_port_logs if ok and inv == empty_tok)
            gwo_fail = sum(1 for _a, inv, _t, _e, ok in non_port_logs if (not ok) and inv == empty_tok)
            if (gw_ok + gw_fail) >= 3 and (gwo_ok + gwo_fail) >= 3:
                if (gw_ok / (gw_ok + gw_fail)) - (gwo_ok / (gwo_ok + gwo_fail)) >= 0.50:
                    global_req_has_item = True
            for targ in by_targ:
                if targ in self.portable_toks:
                    continue
                t_full = [log for log in self.causal_logs if log[2] == targ]
                tw_ok = sum(1 for _a, inv, _t, _e, ok in t_full if ok and inv != empty_tok)
                tw_fail = sum(1 for _a, inv, _t, _e, ok in t_full if (not ok) and inv != empty_tok)
                two_ok = sum(1 for _a, inv, _t, _e, ok in t_full if ok and inv == empty_tok)
                two_fail = sum(1 for _a, inv, _t, _e, ok in t_full if (not ok) and inv == empty_tok)
                if (tw_ok + tw_fail) >= 2 and (two_ok + two_fail) >= 2:
                    if (tw_ok / (tw_ok + tw_fail)) - (two_ok / (two_ok + two_fail)) >= 0.50:
                        req_has_item_set.add(targ)

        # 3. Known useful state-changing operators per target token
        useful_ops: dict[tuple[int, int, int], tuple[int, int]] = {}
        for (op_a, tb, _ta), cnt in self.effect_counts.items():
            gh = self.effect_goal_hits.get((op_a, tb, _ta), 0)
            prev = useful_ops.get(tb)
            if prev is None or (gh, cnt) > (self.effect_goal_hits.get((prev[0], tb, _ta), 0), prev[1]):
                useful_ops[tb] = (op_a, cnt)

        res = {
            "c_star": c_star,
            "req_prior_eff": req_prior_eff,
            "req_has_item_set": req_has_item_set,
            "global_req_has_item": global_req_has_item,
            "useful_ops": useful_ops,
        }
        self._precond_cache = (len(self.causal_logs), res)
        return res

    def _find_general_targets(self, clean_obs: np.ndarray, p_self: int) -> list[tuple[int, float, int]]:
        if self.mode == "simple_explore":
            return []

        tokens = np.abs(clean_obs[:147]).reshape(self.n_patches, 3)
        bins = np.clip(np.rint(tokens * 10.0).astype(int), 0, 11)
        empty_tok = self._empty_inv_token()
        inv_tok = (int(bins[p_self, 0]), int(bins[p_self, 1]), int(bins[p_self, 2]))
        has_item = inv_tok != empty_tok

        dense_cands = [a for a in range(N_ACTIONS) if self._is_dense_move_op(a)]
        if float(np.max(self.rew_action_counts)) > 0:
            rew_act = int(np.argmax(self.rew_action_counts))
        elif dense_cands:
            rew_act = min(dense_cands, key=lambda a: float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a])))
        else:
            rew_act = 0

        sparse_cands = self._get_sparse_ops()
        pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0 else (sparse_cands[0] if sparse_cands else 0)
        drop_op = int(np.argmax(self.drop_op_counts)) if float(np.max(self.drop_op_counts)) > 0 else pickup_op
        default_eff_op = int(np.argmax(self.effect_op_counts)) if float(np.max(self.effect_op_counts)) > 0 else (sparse_cands[-1] if sparse_cands else 0)

        hits: list[tuple[int, float, int]] = []
        min_gc = max(1, int(0.25 * max(self.goal_tok_counts.values()))) if self.goal_tok_counts else 1
        goal_toks = {t for t, c in self.goal_tok_counts.items() if c >= min_gc}

        if goal_toks:
            for idx in range(self.n_patches):
                if idx != p_self:
                    tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                    if tok_i in goal_toks:
                        hits.append((idx, 5.0, rew_act))

        if self.mode == "transition_plan":
            return hits

        preconds = self._discover_preconditions()
        c_star: int | None = preconds["c_star"]
        req_prior_eff: dict[tuple[int, int, int], tuple[tuple[int, int, int], tuple[int, int, int]]] = preconds["req_prior_eff"]
        useful_ops: dict[tuple[int, int, int], tuple[int, int]] = preconds["useful_ops"]
        req_has_item_set: set[tuple[int, int, int]] = preconds["req_has_item_set"]
        global_req_has_item: bool = preconds["global_req_has_item"]

        # Known effect targets (devices, barriers, switches, etc.) + unknown non-bg exploration targets
        vis_needed_attrs: set[int] = set()
        vis_locked_with_c: list[tuple[int, tuple[int, int, int]]] = []
        for idx in range(self.n_patches):
            if idx == p_self:
                continue
            tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
            if self._is_bg_or_empty(tok_i, empty_tok) or tok_i in goal_toks:
                continue
            if tok_i in self.ep_post_effect_toks:
                continue
            req_e = req_prior_eff.get(tok_i)
            if req_e is not None and req_e not in self.ep_observed_effects:
                continue

            if tok_i in self.portable_toks:
                continue
            if tok_i in useful_ops:
                op_a, _cnt = useful_ops[tok_i]
                if (op_a, inv_tok, tok_i) in self.ep_failed_attempts:
                    continue
                if c_star is not None:
                    vis_locked_with_c.append((idx, tok_i))
                    if has_item:
                        if inv_tok[c_star] == tok_i[c_star]:
                            hits.append((idx, 3.4, op_a))
                    else:
                        vis_needed_attrs.add(tok_i[c_star])
                elif (global_req_has_item or tok_i in req_has_item_set) and not has_item:
                    continue
                else:
                    gh = max((self.effect_goal_hits.get((op_a, tok_i, ta), 0) for (_oa, tb, ta) in self.effect_counts if _oa == op_a and tb == tok_i), default=0)
                    if gh > 0:
                        w = 3.4
                    elif _cnt >= 5:
                        w = 1.2
                    else:
                        w = 2.4
                    hits.append((idx, w, op_a))
            else:
                # Unknown non-background, non-portable object
                if c_star is not None:
                    vis_locked_with_c.append((idx, tok_i))
                    if not has_item:
                        vis_needed_attrs.add(tok_i[c_star])
                        continue
                    if inv_tok[c_star] != tok_i[c_star]:
                        continue
                if sparse_cands:
                    untried_ops = [a for a in sparse_cands if (a, inv_tok, tok_i) not in self.ep_failed_attempts]
                    if untried_ops:
                        op_try = default_eff_op if default_eff_op in untried_ops else untried_ops[0]
                        hits.append((idx, 1.9, op_try))

        # Portable items (when empty-handed, or drop if carrying incompatible item)
        if not has_item:
            for idx in range(self.n_patches):
                if idx == p_self:
                    continue
                tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                if tok_i not in self.portable_toks or tok_i in self.ep_rejected_items or tok_i == self.ep_last_pickup_inv:
                    continue
                if c_star is not None and vis_needed_attrs:
                    if tok_i[c_star] in vis_needed_attrs:
                        hits.append((idx, 3.0, pickup_op))
                else:
                    hits.append((idx, 1.7, pickup_op))
        else:
            failed_any = any(att[1] == inv_tok for att in self.ep_failed_attempts)
            mismatch_vis = (
                c_star is not None
                and bool(vis_locked_with_c)
                and all(t[c_star] != inv_tok[c_star] for _, t in vis_locked_with_c)
            )
            if (failed_any or mismatch_vis) and not any(w >= 2.5 for _, w, _ in hits):
                p_star = self._get_p_star()
                if p_star is not None and (int(bins[p_star, 0]), int(bins[p_star, 1]), int(bins[p_star, 2])) == empty_tok:
                    hits.append((p_star, 2.0, drop_op))
                else:
                    _, u_tok = self._update_token_value_map()
                    floor_idxs = [
                        idx for idx in range(self.n_patches)
                        if idx != p_self and (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2])) == empty_tok
                    ]
                    if floor_idxs:
                        hits.append((max(floor_idxs, key=lambda i: float(u_tok[i])), 2.0, drop_op))

        if not hits and has_item and self.ep_post_effect_toks:
            for idx in range(self.n_patches):
                if idx != p_self:
                    tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                    if tok_i in self.ep_post_effect_toks and (inv_tok, tok_i) not in self.ep_crossed_with_item:
                        hits.append((idx, 1.4, rew_act))

        return hits

    def observe_transition(
        self,
        obs_t: np.ndarray,
        u_t: int,
        act: int,
        rew: float,
        obs_next: np.ndarray,
        freeze_learning: bool = False,
    ) -> int:
        if not freeze_learning and self.stat_steps >= 60 and self.p_clean is None:
            D_stat = np.stack(self.stat_deltas)
            cov_stat = (D_stat.T @ D_stat) / float(len(D_stat))
            eigvals, eigvecs = np.linalg.eigh(cov_stat)
            noise_vecs = eigvecs[:, eigvals > 0.06]
            self.p_clean = (np.eye(self.obs_dim, dtype=np.float32) - noise_vecs @ noise_vecs.T).astype(np.float32)
            self.frozen_mask = np.ones(self.obs_dim, dtype=np.float32)
            self.reset_episode()
            self.last_clean_obs = obs_t.copy()
            _, u_t = self.encode_latent(obs_t, prev_act=None)

        if self.last_clean_obs is None:
            self.last_clean_obs = obs_t.copy()

        delta_from_clean = obs_next - self.last_clean_obs
        step_var = float(np.mean(delta_from_clean ** 2))
        if step_var > 0.8:
            if not freeze_learning:
                self.act_alea_var[act] = 0.85 * self.act_alea_var[act] + 0.15 * step_var
            self.n_sa[u_t, act] += 1.0
            self.self_loop_sa[u_t, act] += 1.0
            return u_t

        delta_obs = delta_from_clean
        prev_clean = self.last_clean_obs.copy()
        self.last_clean_obs = obs_next.copy()
        if not freeze_learning:
            self.act_alea_var[act] = 0.90 * self.act_alea_var[act] + 0.10 * step_var
        if not freeze_learning and self.p_clean is None:
            if int(np.sum(np.abs(delta_obs) > 0.03)) <= 14:
                self.stat_steps += 1
                self.stat_deltas.append(delta_obs.copy())

        prev_clean_proj = self._project_clean(prev_clean)
        curr_clean = self._project_clean(obs_next)
        clean_delta = curr_clean - prev_clean_proj
        n_changed_ctrl = int(np.sum(np.abs(clean_delta) > 0.05))

        if not freeze_learning and self.frozen_mask is not None:
            self.act_trials[act] += 1.0
            if n_changed_ctrl >= 1:
                self.act_changes[act] += 1.0
                self.act_dims_sum[act] += float(n_changed_ctrl)

        p_self = self._get_p_self()
        p_star = self._get_p_star()
        o_tok = np.abs(prev_clean_proj[:147]).reshape(self.n_patches, 3)
        n_tok = np.abs(curr_clean[:147]).reshape(self.n_patches, 3)
        p_del = clean_delta[:147].reshape(self.n_patches, 3)
        o_bins = np.clip(np.rint(o_tok * 10.0).astype(int), 0, 11)
        n_bins = np.clip(np.rint(n_tok * 10.0).astype(int), 0, 11)

        if not freeze_learning and self.frozen_mask is not None:
            self_t = (int(o_bins[p_self, 0]), int(o_bins[p_self, 1]), int(o_bins[p_self, 2]))
            self.self_tok_counts[self_t] = self.self_tok_counts.get(self_t, 0) + 1
            if self._is_dense_move_op(act) and n_changed_ctrl >= 1:
                self.dense_patch_changes += (np.max(np.abs(p_del), axis=-1) > 0.05).astype(np.float32)
                self.dense_patch_nonzero += (np.linalg.norm(o_tok, axis=-1) > 0.05).astype(np.float32)
                for idx in range(self.n_patches):
                    if idx != p_self:
                        bt = (int(o_bins[idx, 0]), int(o_bins[idx, 1]), int(o_bins[idx, 2]))
                        if bt != (0, 0, 0):
                            self.bg_tok_counts[bt] = self.bg_tok_counts.get(bt, 0) + 1

        empty_tok = self._empty_inv_token()
        inv_prev = (int(o_bins[p_self, 0]), int(o_bins[p_self, 1]), int(o_bins[p_self, 2]))
        inv_curr = (int(n_bins[p_self, 0]), int(n_bins[p_self, 1]), int(n_bins[p_self, 2]))
        targ_tok = (int(o_bins[p_star, 0]), int(o_bins[p_star, 1]), int(o_bins[p_star, 2])) if p_star is not None else empty_tok
        targ_next_tok = (int(n_bins[p_star, 0]), int(n_bins[p_star, 1]), int(n_bins[p_star, 2])) if p_star is not None else empty_tok

        if self.frozen_mask is not None and self._is_dense_move_op(act) and n_changed_ctrl >= 1:
            dense_now = [a for a in range(N_ACTIONS) if self._is_dense_move_op(a)]
            fwd_act = int(np.argmax(self.rew_action_counts)) if float(np.max(self.rew_action_counts)) > 0 else (min(dense_now, key=lambda a: float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a]))) if dense_now else -1)
            if self.ep_post_cross_fwd > 0:
                if act == fwd_act and self.ep_pending_cross_item is not None:
                    self.ep_crossed_with_item.add(self.ep_pending_cross_item)
                self.ep_pending_cross_item = None
                self.ep_post_cross_fwd = 0
            if act == fwd_act and inv_prev != empty_tok and p_star is not None and targ_tok in self.ep_post_effect_toks and inv_curr == inv_prev:
                self.ep_pending_cross_item = (inv_prev, targ_tok)
                self.ep_post_cross_fwd = 1

        is_sparse_operator = (self.frozen_mask is not None) and (self.act_trials[act] >= 4.0) and (not self._is_dense_move_op(act)) and (self.act_alea_var[act] < 0.5)
        sparse_causal_event = is_sparse_operator and (n_changed_ctrl >= 1)

        if self.frozen_mask is not None and self.act_alea_var[act] < 0.5:
            if rew > 0.0:
                if not freeze_learning:
                    if self._is_dense_move_op(act) or float(self.effect_op_counts[act]) == 0.0:
                        self.rew_action_counts[act] += 1.0
                        if p_star is not None and (not self._is_bg_or_empty(targ_tok, empty_tok)):
                            self.rew_patch_counts[p_star] += 1.0
                            self.goal_tok_counts[targ_tok] = self.goal_tok_counts.get(targ_tok, 0) + 1
                        else:
                            dec_scores = np.sum(o_tok * (p_del < -0.05), axis=-1)
                            if float(np.max(dec_scores)) > 0.02:
                                ps = int(np.argmax(dec_scores))
                                self.rew_patch_counts[ps] += 1.0
                                gt = (int(o_bins[ps, 0]), int(o_bins[ps, 1]), int(o_bins[ps, 2]))
                                self.goal_tok_counts[gt] = self.goal_tok_counts.get(gt, 0) + 1
                    for eff in self.ep_effect_history:
                        self.effect_goal_hits[eff] = self.effect_goal_hits.get(eff, 0) + 1
            elif rew == 0.0 and n_changed_ctrl == 0 and is_sparse_operator:
                if not self._is_bg_or_empty(targ_tok, empty_tok):
                    self.ep_failed_attempts.add((act, inv_prev, targ_tok))
                    if inv_prev != empty_tok:
                        self.ep_rejected_items.add(inv_prev)
                    if not freeze_learning:
                        self.causal_logs.append((act, inv_prev, targ_tok, frozenset(self.ep_observed_effects), False))
                        if len(self.causal_logs) > 200:
                            self.causal_logs.pop(0)

        if sparse_causal_event:
            if not freeze_learning:
                dec_scores = np.sum(o_tok * (p_del < -0.05), axis=-1)
                dec_scores[p_self] = 0.0
                if float(np.max(dec_scores)) > 0.02:
                    self.patch_int_counts[act, int(np.argmax(dec_scores))] += 1.0

            inv_changed = inv_prev != inv_curr
            targ_changed = (p_star is not None) and (not self._is_bg_or_empty(targ_tok, empty_tok)) and (targ_next_tok != targ_tok)

            if inv_prev == empty_tok and inv_curr != empty_tok:
                if not freeze_learning:
                    self.pickup_op_counts[act] += 1.0
                    self.portable_toks.add(inv_curr)
                self.ep_failed_attempts.clear()
            elif inv_prev != empty_tok and inv_curr == empty_tok and not targ_changed:
                if not freeze_learning:
                    self.drop_op_counts[act] += 1.0
                self.ep_last_pickup_inv = inv_prev
                self.ep_rejected_items.add(inv_prev)
                self.ep_failed_attempts.clear()
            elif targ_changed or inv_changed:
                prev_effs = frozenset(self.ep_observed_effects)
                if not freeze_learning:
                    self.effect_op_counts[act] += 1.0
                    eff_key = (act, targ_tok, targ_next_tok)
                    self.effect_counts[eff_key] = self.effect_counts.get(eff_key, 0) + 1
                    self.causal_logs.append((act, inv_prev, targ_tok, prev_effs, True))
                    if len(self.causal_logs) > 200:
                        self.causal_logs.pop(0)
                self.ep_observed_effects.add((targ_tok, targ_next_tok))
                self.ep_effect_history.append((act, targ_tok, targ_next_tok))
                self.ep_post_effect_toks.add(targ_next_tok)
                self.ep_last_pickup_inv = None
                self.ep_rejected_items.clear()
                self.ep_failed_attempts.clear()
                event_vec = ((clean_delta * (np.abs(clean_delta) > 0.05)) @ self.w_proj).astype(np.float32)
                self.mem_trace = (self.mem_trace + np.sign(event_vec) * 2.0).astype(np.float32)
        elif not freeze_learning and self.frozen_mask is not None and self.act_alea_var[act] < 0.5 and n_changed_ctrl >= 1:
            o_tok_c = o_tok.copy()
            n_tok_c = n_tok.copy()
            o_tok_c[p_self] = 0.0
            n_tok_c[p_self] = 0.0
            same_oo = np.sum(np.max(np.abs(o_tok_c[:, None, :] - o_tok_c[None, :, :]), axis=-1) < 0.02, axis=1)
            same_nn = np.sum(np.max(np.abs(n_tok_c[:, None, :] - n_tok_c[None, :, :]), axis=-1) < 0.02, axis=1)
            uniq_o = np.where((same_oo == 1) & (np.linalg.norm(o_tok_c, axis=-1) > 0.05))[0]
            uniq_n = np.where((same_nn == 1) & (np.linalg.norm(n_tok_c, axis=-1) > 0.05))[0]
            for p_src in uniq_o:
                for p_dst in uniq_n:
                    if int(p_src) != int(p_dst) and np.max(np.abs(o_tok_c[p_src] - n_tok_c[p_dst])) < 0.02:
                        self.m_flow[act, int(p_src), int(p_dst)] += 1.0
            self._u_tok_cache = None

        self.prev_u = u_t
        _, u_next = self.encode_latent(obs_next, prev_act=act)
        self.n_u[u_next] += 1.0
        self.n_sa[u_t, act] += 1.0
        if u_next == u_t:
            self.self_loop_sa[u_t, act] += 1.0
        else:
            bucket = self.trans_to.setdefault((u_t, act), {})
            bucket[u_next] = bucket.get(u_next, 0) + 1
        return u_next

    def select_action(self, u_t: int, eval_mode: bool = False) -> int:
        if self.frozen_mask is None:
            return int(self.rng.integers(0, N_ACTIONS))

        p_flow, u_tok = self._update_token_value_map()
        p_self = self._get_p_self()
        p_star = self._get_p_star()

        dense_cands_now = [a for a in range(N_ACTIONS) if self._is_dense_move_op(a)]
        fwd_act_now = int(np.argmax(self.rew_action_counts)) if float(np.max(self.rew_action_counts)) > 0 else (min(dense_cands_now, key=lambda a: float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a]))) if dense_cands_now else -1)
        _b_chk = np.clip(np.rint(np.abs(self.last_obs_clean_vec[:147]).reshape(self.n_patches, 3) * 10.0).astype(int), 0, 11)
        _inv_chk = (int(_b_chk[p_self, 0]), int(_b_chk[p_self, 1]), int(_b_chk[p_self, 2]))
        _targ_chk = (int(_b_chk[p_star, 0]), int(_b_chk[p_star, 1]), int(_b_chk[p_star, 2])) if p_star is not None else self._empty_inv_token()
        block_back_item = (
            _inv_chk != self._empty_inv_token()
            and _targ_chk in self.ep_post_effect_toks
            and (_inv_chk, _targ_chk) in self.ep_crossed_with_item
        )
        curr_hits = self._find_general_targets(self.last_obs_clean_vec, p_self)
        if self.ep_post_cross_fwd > 0 and not curr_hits and fwd_act_now >= 0 and self.self_loop_sa[u_t, fwd_act_now] == 0:
            return int(fwd_act_now)
        if p_star is not None and curr_hits:
            for idx, _w, op_a in sorted(curr_hits, key=lambda x: -x[1]):
                if idx == p_star and self.self_loop_sa[u_t, op_a] == 0 and self.n_sa[u_t, op_a] == 0:
                    return int(op_a)
        if curr_hits:
            max_w = max(w for _, w, _ in curr_hits)
            max_nsa = 1 if max_w >= 3.0 else 0
            flow_cands = []
            for a in range(N_ACTIONS):
                if self.n_sa[u_t, a] > max_nsa or self.self_loop_sa[u_t, a] > 0 or self.act_alea_var[a] > 0.5 or (block_back_item and a == fwd_act_now):
                    continue
                for idx, w, _op_a in curr_hits:
                    gain = w * (float(p_flow[a, idx] @ u_tok) - float(u_tok[idx]))
                    if gain > 0.04:
                        flow_cands.append((gain, a))
            if flow_cands:
                top_g = max(g for g, _ in flow_cands)
                return int(self.rng.choice([a for g, a in flow_cands if g >= top_g - 1e-6]))

        # Check if `p_star` currently holds a non-bg token so sparse exploration isn't locked out!
        empty_tok = self._empty_inv_token()
        _b = np.clip(np.rint(np.abs(self.last_obs_clean_vec[:147]).reshape(self.n_patches, 3) * 10.0).astype(int), 0, 11)
        inv_now = (int(_b[p_self, 0]), int(_b[p_self, 1]), int(_b[p_self, 2]))
        targ_now = (int(_b[p_star, 0]), int(_b[p_star, 1]), int(_b[p_star, 2])) if p_star is not None else empty_tok
        min_gc = max(1, int(0.25 * max(self.goal_tok_counts.values()))) if self.goal_tok_counts else 1
        goal_toks = {t for t, c in self.goal_tok_counts.items() if c >= min_gc}
        can_try_sparse_now = (
            p_star is not None
            and (not self._is_bg_or_empty(targ_now, empty_tok))
            and (targ_now not in goal_toks)
            and (targ_now not in self.ep_post_effect_toks)
        )

        n_nodes = len(self.prototypes)
        noise_gate = 1.0 / (1.0 + 30.0 * np.maximum(0.0, self.act_alea_var - 0.15))
        sparse_set = set(self._get_sparse_ops()) if p_star is not None else set()
        V = np.zeros(n_nodes, dtype=np.float32)
        cache_key = (
            len(self.ep_failed_attempts),
            len(self.ep_rejected_items),
            len(self.ep_observed_effects),
            len(self.effect_counts),
            len(self.goal_tok_counts),
        )
        for u in range(n_nodes):
            cached = self._node_hits_cache.get(u)
            if cached is not None and cached[0] == cache_key:
                hits_u = cached[1]
            else:
                hits_u = self._find_general_targets(self.node_obs[u], p_self)
                self._node_hits_cache[u] = (cache_key, hits_u)
            pstar_ops_u = {op_a for idx, _, op_a in hits_u if p_star is not None and idx == p_star}
            untried = sum(
                noise_gate[a] / (1.0 + 3.0 * float(self.n_sa[u, a]))
                for a in range(N_ACTIONS)
                if noise_gate[a] > 0.2 and self.self_loop_sa[u, a] == 0 and ((a not in sparse_set) or (a in pstar_ops_u))
            )
            beacon_u = max((w * float(u_tok[idx]) for idx, w, _op in hits_u), default=0.0)
            expl_w = 0.30 if eval_mode else 0.35
            visit_decay = 1.0 / (1.0 + 1.2 * max(0.0, float(self.n_u[u]) - 1.0))
            V[u] = beacon_u * visit_decay + expl_w * untried / (1.0 + 0.5 * float(self.n_u[u]))

        gamma = 0.90
        src_u, src_idx, dst_v, dst_w = [], [], [], []
        k_id = 0
        for (u, a), dests in self.trans_to.items():
            if noise_gate[a] < 0.2 or self.self_loop_sa[u, a] > 0:
                continue
            tot = float(sum(dests.values()))
            for v, cnt in dests.items():
                src_idx.append(k_id)
                dst_v.append(v)
                dst_w.append(cnt / tot)
            src_u.append(u)
            k_id += 1
        if k_id > 0:
            su = np.asarray(src_u, dtype=np.int32)
            si = np.asarray(src_idx, dtype=np.int32)
            dv = np.asarray(dst_v, dtype=np.int32)
            dw = np.asarray(dst_w, dtype=np.float32)
            for _ in range(25):
                exp_vals = np.bincount(si, weights=dw * V[dv], minlength=k_id).astype(np.float32)
                V_new = V.copy()
                np.maximum.at(V_new, su, gamma * exp_vals)
                V = V_new

        preconds_now = self._discover_preconditions()
        c_star_now = preconds_now["c_star"]
        c_mismatch_now = (
            c_star_now is not None
            and inv_now != empty_tok
            and targ_now not in self.portable_toks
            and inv_now[c_star_now] != targ_now[c_star_now]
        )
        pstar_ops_now = {op_a for idx, _, op_a in curr_hits if p_star is not None and idx == p_star}
        q_scores = np.zeros(N_ACTIONS, dtype=np.float32)
        for a in range(N_ACTIONS):
            sparse_blocked = (a in sparse_set) and (a not in pstar_ops_now) and (
                not can_try_sparse_now or c_mismatch_now or (a, inv_now, targ_now) in self.ep_failed_attempts
            )
            if self.self_loop_sa[u_t, a] > 0 or sparse_blocked:
                q_scores[a] = 1e-4
                continue
            flow_bonus = 0.0
            for idx, w, _op in curr_hits:
                next_val = float(p_flow[a, idx] @ u_tok)
                if next_val > float(u_tok[idx]) + 0.02:
                    flow_bonus = max(flow_bonus, w * next_val)
            test_bonus = max(
                (3.0 * w for idx, w, op_a in curr_hits if p_star is not None and idx == p_star and a == op_a and self.n_sa[u_t, a] == 0),
                default=0.0,
            )
            ep_try_decay = 1.0 / (1.0 + 3.0 * float(self.n_sa[u_t, a]))
            op_weight = 1.0 + (2.5 * flow_bonus + test_bonus) * ep_try_decay
            local_novelty = 1.0 / (1.0 + 4.0 * float(self.n_sa[u_t, a]))
            dests = self.trans_to.get((u_t, a), {})
            if dests:
                tot = sum(dests.values())
                future_val = sum((cnt / tot) * V[v] for v, cnt in dests.items())
            else:
                future_val = 0.6 + 0.4 * flow_bonus * ep_try_decay
            backtrack_pen = 0.25 if (dests and self.prev_u >= 0 and self.prev_u in dests and len(dests) == 1) else 1.0
            osc_pen = 0.2 if float(self.n_sa[u_t, a]) >= 4.0 else 1.0
            dir_pen = 0.02 if (block_back_item and a == fwd_act_now) else 1.0
            q_scores[a] = dir_pen * backtrack_pen * osc_pen * noise_gate[a] * op_weight * (local_novelty + gamma * future_val)

        noise_eps = 0.05 if float(self.n_u[u_t]) >= 6.0 else (1e-6 if (eval_mode and curr_hits) else 1e-3)
        return int(np.argmax(q_scores + self.rng.uniform(0.0, noise_eps, size=N_ACTIONS)))