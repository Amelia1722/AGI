"""NEURO-AIF Step 2b — Hierarchical Bottleneck & Frontier Subgoal Planner (`core/hierarchical_planner.py`).

Extends Step 1 `GeneralFactorCausalPlanner` for long-horizon 8-action environments
(`MiniGrid-MultiRoom-N6-v0`, `MiniGrid-ObstructedMaze-1Dlhb-v0`) while preserving
100% No-Cheat domain agnosticism and full action/patch/channel permutation invariance:
1. **Occlusion-Safe Visible-Only Interaction & Sparsity Detection**:
   - Tracks `vis_patch_int_counts`, `vis_act_dims_sum`, and `vis_act_changes`
     strictly over patches visible BEFORE the action (`norm(o_tok) > 0.08`),
     preventing behind-door occlusion uncovering from corrupting `p_star` or
     misclassifying `toggle` under `--shuffle-actions`.
2. **True Translational `fwd_act` & 2-Step Bottleneck Macro-Option**:
   - Separates translational `fwd_act` (minimum mean visible change among dense
     operators) from `rew_action_counts` (which may be `pickup` in `1Dlhb-v0`).
   - Counts bottleneck crossing ONLY on `fwd_act` transitions (never turns) and
     completes the 2-step enter->exit doorway macro-option cleanly before marking
     `ep_crossed_landmarks` per graph node `u` (zero duplicate-color collision).
3. **Non-Exclusive Portable & Transformable Objects + Non-Pickup-Pose Drop Clearance**:
   - Allows non-pickup sparse exploration on `portable_tids` (`Box -> Key`) even
     when empty-handed; avoids re-dropping an obstructing item at its pickup pose
     `ep_last_pickup_u`; excludes reverse (`open -> closed`) transitions from
     `class_effect_sigs`.
4. **Dynamic Variable-Length Graph Capacity & Structured `GoalSpec` Injection**:
   - Dynamically grows episodic graph arrays (`n_sa`, `self_loop_sa`, `n_u`) with
     no fixed 450-node ceiling, and supports external `GoalSpec` switching without
     retraining.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

from neuro_aif_general_planner import (
    FactorBelief,
    GeneralFactorCausalPlanner,
    GoalSpec,
    _id_to_tok,
)


class HierarchicalCausalPlanner(GeneralFactorCausalPlanner):
    """Two-level Hierarchical Bottleneck/Frontier Planner with Flat ablation switch."""

    def __init__(
        self,
        obs_dim: int,
        mode: str = "general_planner",
        sleep_condition: str = "mtca_sws_rem",
        continual_cap: int = 250,
        seed: int = 0,
        n_actions: int = 8,
        n_patches: int = 49,
        n_channels: int = 3,
        use_hierarchy: bool = True,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            mode=mode,
            sleep_condition=sleep_condition,
            continual_cap=continual_cap,
            seed=seed,
            n_actions=n_actions,
            n_patches=n_patches,
            n_channels=n_channels,
        )
        self.use_hierarchy = use_hierarchy
        # Long-term occlusion-safe interaction & sparsity statistics
        self.vis_patch_int_counts = np.zeros((self.n_actions, self.n_patches), dtype=np.float32)
        self.vis_act_dims_sum = np.zeros(self.n_actions, dtype=np.float32)
        self.vis_act_changes = np.zeros(self.n_actions, dtype=np.float32)
        self.class_effect_sigs: dict[tuple[int, tuple[int, int]], dict[int, int]] = {}
        self.transformable_tids: set[int] = set()
        self.external_goal_spec: GoalSpec | None = None

        # Episodic node-level macro-graph state (cleared on reset_episode)
        self.ep_epoch: int = 0
        self.ep_node_epoch: dict[int, int] = {}
        self.ep_landmarks: list[int] = []
        self.ep_crossed_landmarks: set[int] = set()
        self.ep_landmark_post_tid: dict[int, int] = {}
        self.ep_pending_landmark: int | None = None
        self.ep_pending_landmark_steps: int = 0
        self.ep_last_pickup_u: int | None = None
        self.ep_clearance_tid: int | None = None
        self.ep_stashed_tid: int | None = None

    def reset_episode(self) -> None:
        super().reset_episode()
        self.ep_epoch = 0
        self.ep_node_epoch.clear()
        self.ep_landmarks.clear()
        self.ep_crossed_landmarks.clear()
        self.ep_landmark_post_tid.clear()
        self.ep_pending_landmark = None
        self.ep_pending_landmark_steps = 0
        self.ep_last_pickup_u = None
        self.ep_clearance_tid = None
        self.ep_stashed_tid = None

    def start_new_task_phase(self) -> None:
        super().start_new_task_phase()
        self.class_effect_sigs.clear()
        self.transformable_tids.clear()

    def set_external_goal_spec(self, goal_spec: GoalSpec | None) -> None:
        """Bind or clear an external structured GoalSpec (supports zero-shot instruction reversal)."""
        self.external_goal_spec = goal_spec

    def _active_goal_tids(self) -> set[int]:
        if self.external_goal_spec is not None and self.external_goal_spec.target_factors:
            return {tid for tid, cnt in self.external_goal_spec.target_factors.items() if cnt >= 1}
        return super()._active_goal_tids()

    def _ensure_node_capacity(self, needed_idx: int) -> None:
        """Dynamically grow episodic graph arrays so long-horizon episodes never hit a fixed 450 cap."""
        if needed_idx < self.max_nodes:
            return
        new_cap = max(self.max_nodes * 2, needed_idx + 64)
        pad = new_cap - self.max_nodes
        self.n_sa = np.vstack([self.n_sa, np.zeros((pad, self.n_actions), dtype=np.float32)])
        self.self_loop_sa = np.vstack([self.self_loop_sa, np.zeros((pad, self.n_actions), dtype=np.float32)])
        self.n_u = np.concatenate([self.n_u, np.zeros(pad, dtype=np.float32)])
        self.max_nodes = new_cap

    def _quantize_latent(self, z_full: np.ndarray, belief: FactorBelief, tol: float = 0.03) -> int:
        if not self.use_hierarchy:
            return super()._quantize_latent(z_full, belief, tol=tol)
        if not self.prototypes:
            self._ensure_node_capacity(0)
            self.prototypes.append(z_full.copy())
            self.node_beliefs.append(belief)
            return 0
        proto_mat = np.stack(self.prototypes)
        dists = np.linalg.norm(proto_mat - z_full[None, :], axis=-1)
        best_u = int(np.argmin(dists))
        if dists[best_u] <= tol:
            return best_u
        new_u = len(self.prototypes)
        self._ensure_node_capacity(new_u)
        self.prototypes.append(z_full.copy())
        self.node_beliefs.append(belief)
        return new_u

    def _get_p_star(self) -> int | None:
        if self.use_hierarchy:
            tot_vis = self.vis_patch_int_counts.sum(axis=0) + self.rew_patch_counts
            if float(np.max(tot_vis)) > 0.0:
                return int(np.argmax(tot_vis))
        return super()._get_p_star()

    def _is_dense_move_op(self, a: int) -> bool:
        if not self.use_hierarchy:
            return super()._is_dense_move_op(a)
        if self.act_trials[a] < 4.0 or self.act_changes[a] < 1.0 or self.act_alea_var[a] >= 0.5:
            return False
        if (self.pickup_op_counts[a] + self.drop_op_counts[a] + self.effect_op_counts[a]) > 0.0:
            return False
        if self.vis_act_changes[a] >= 1.0:
            avg_vis = float(self.vis_act_dims_sum[a]) / float(self.vis_act_changes[a])
            cp = float(self.act_changes[a]) / float(self.act_trials[a])
            if avg_vis <= 4.5 and float(self.vis_patch_int_counts[a].sum()) > 0.0:
                return False
            return avg_vis > 7.5 and cp >= 0.15
        return super()._is_dense_move_op(a)

    def _get_fwd_act(self) -> int | None:
        """Return pure translational dense move operator (strictly separated from sparse pickup rewards)."""
        dense_cands = [a for a in range(self.n_actions) if self._is_dense_move_op(a)]
        if not dense_cands:
            return None
        return min(
            dense_cands,
            key=lambda a: (
                float(self.vis_act_dims_sum[a]) / max(1.0, float(self.vis_act_changes[a]))
                if self.vis_act_changes[a] >= 1.0
                else float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a]))
            ),
        )

    def _update_class_effect_sigs(self) -> None:
        """Induce channel-permutation-invariant 2-channel effect signatures, excluding reverse (open->closed) flips."""
        empty_tid = self._empty_inv_tid()
        goal_tids = self._active_goal_tids()
        # Identify forward-dominant transitions (exclude reverse open->closed transitions)
        post_counts: dict[int, int] = {}
        pre_counts: dict[int, int] = {}
        for (op_a, tb, ta), sc in self.schemas.items():
            if tb != ta and self.effect_op_counts[op_a] > self.pickup_op_counts[op_a]:
                pre_counts[tb] = pre_counts.get(tb, 0) + sc.succ_count
                post_counts[ta] = post_counts.get(ta, 0) + sc.succ_count

        grouped: dict[tuple[int, tuple[int, int], int], set[int]] = {}
        self.transformable_tids.clear()
        for (op_a, tb, ta), sc in self.schemas.items():
            if tb == ta or tb in goal_tids or self._is_bg_or_empty(tb, empty_tid):
                continue
            if self.effect_op_counts[op_a] <= self.pickup_op_counts[op_a]:
                continue
            rev = self.schemas.get((op_a, ta, tb))
            if rev is not None and rev.succ_count >= sc.succ_count:
                continue
            if post_counts.get(tb, 0) > pre_counts.get(tb, 0):
                continue
            self.transformable_tids.add(tb)
            tk = _id_to_tok(tb)
            for var_c in range(self.n_channels):
                sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
                if len(sig) == 2:
                    grouped.setdefault((var_c, (sig[0], sig[1]), op_a), set()).add(tb)

        self.class_effect_sigs.clear()
        for (var_c, sig, op_a), tids in grouped.items():
            if len(tids) >= 2:
                self.class_effect_sigs.setdefault((var_c, sig), {})[op_a] = len(tids)

    def _match_class_effect_op(self, tid: int) -> int | None:
        if not self.class_effect_sigs:
            return None
        tk = _id_to_tok(tid)
        best_op: int | None = None
        best_cnt = 0
        for var_c in range(self.n_channels):
            sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
            if len(sig) != 2:
                continue
            ops = self.class_effect_sigs.get((var_c, (sig[0], sig[1])))
            if ops:
                for op_a, cnt in ops.items():
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_op = op_a
        return best_op

    def _select_drop_op(self, belief: FactorBelief, inv_tid: int, empty_tid: int) -> int | None:
        if float(np.max(self.drop_op_counts)) > 0.0:
            return int(np.argmax(self.drop_op_counts))
        sparse_cands = self._get_sparse_ops()
        pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0.0 else -1
        effect_op = int(np.argmax(self.effect_op_counts)) if float(np.max(self.effect_op_counts)) > 0.0 else -1
        ordered = (
            [a for a in sparse_cands if a != pickup_op and a != effect_op]
            + [a for a in sparse_cands if a == pickup_op]
            + [a for a in sparse_cands if a == effect_op]
        )
        for a in ordered:
            if self.ep_failed_local.get((empty_tid, inv_tid, belief.working_mem, a), 0) < 1:
                return int(a)
        return ordered[0] if ordered else None

    def _induce_preconditions_and_plan(self) -> dict[str, Any]:
        """Exclude zero-precondition targets (channel-permutation-invariant) from relational `c_star` induction."""
        base = super()._induce_preconditions_and_plan()
        if not self.use_hierarchy:
            return base
        empty_tid = self._empty_inv_tid()
        zero_pre_tids = {
            log[2] for log in self.interventional_logs
            if log[4] and log[1] == empty_tid and self.effect_op_counts[log[0]] > self.pickup_op_counts[log[0]]
        }
        if not zero_pre_tids:
            return base
        zero_sig_counts: dict[tuple[int, tuple[int, int]], set[int]] = {}
        for zt in zero_pre_tids:
            tk = _id_to_tok(zt)
            for var_c in range(self.n_channels):
                sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
                if len(sig) == 2:
                    zero_sig_counts.setdefault((var_c, (sig[0], sig[1])), set()).add(zt)
        zero_class_sigs = {k for k, v in zero_sig_counts.items() if len(v) >= 2}

        def _is_zero_pre_class(tid: int) -> bool:
            if tid in zero_pre_tids:
                return True
            if not zero_class_sigs:
                return False
            tk = _id_to_tok(tid)
            for var_c in range(self.n_channels):
                sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
                if len(sig) == 2 and (var_c, (sig[0], sig[1])) in zero_class_sigs:
                    return True
            return False

        inv_logs = [
            log for log in self.interventional_logs
            if log[1] != empty_tid
            and log[2] not in self.portable_tids
            and not _is_zero_pre_class(log[2])
            and self.effect_op_counts[log[0]] > self.pickup_op_counts[log[0]]
        ]
        best_c: int | None = None
        best_c_lcb = 0.0
        if self.portable_tids and len(inv_logs) >= 4:
            for c in range(self.n_channels):
                ms = sum(1 for _a, s_tid, t_tid, _wm, ok in inv_logs if ok and _id_to_tok(s_tid)[c] == _id_to_tok(t_tid)[c])
                mf = sum(1 for _a, s_tid, t_tid, _wm, ok in inv_logs if (not ok) and _id_to_tok(s_tid)[c] == _id_to_tok(t_tid)[c])
                mms = sum(1 for _a, s_tid, t_tid, _wm, ok in inv_logs if ok and _id_to_tok(s_tid)[c] != _id_to_tok(t_tid)[c])
                mmf = sum(1 for _a, s_tid, t_tid, _wm, ok in inv_logs if (not ok) and _id_to_tok(s_tid)[c] != _id_to_tok(t_tid)[c])
                nm, nmm = ms + mf, mms + mmf
                if nm >= 1 and nmm >= 1:
                    p1, p0 = ms / nm, mms / nmm
                    se = math.sqrt((p1 * (1.0 - p1) / nm) + (p0 * (1.0 - p0) / nmm) + 1e-6)
                    lcb = (p1 - p0) - 1.645 * se
                    if lcb > best_c_lcb:
                        best_c_lcb = lcb
                        best_c = c
        c_star = best_c if best_c_lcb >= 0.45 else None
        out = dict(base)
        out["c_star"] = c_star
        out["best_c_lcb"] = best_c_lcb
        return out

    def _efe_patch_targets(
        self,
        belief: FactorBelief,
        p_self: int | None,
        curr_u: int | None = None,
    ) -> list[tuple[int, float, int]]:
        hits = super()._efe_patch_targets(belief, p_self)
        if not self.use_hierarchy or self.mode == "simple_explore" or p_self is None:
            return hits

        empty_tid = self._empty_inv_tid()
        inv_tid = int(belief.discrete_factors[p_self])
        has_item = inv_tid != empty_tid
        goal_tids = self._active_goal_tids()
        sparse_cands = self._get_sparse_ops()
        pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0.0 else (sparse_cands[0] if sparse_cands else -1)
        effect_op = int(np.argmax(self.effect_op_counts)) if float(np.max(self.effect_op_counts)) > 0.0 else -1

        # If an external GoalSpec is active and reward action is pickup-like or dense, ensure direct goal targeting
        if self.external_goal_spec is not None and goal_tids:
            fwd_act = self._get_fwd_act()
            goal_op = int(np.argmax(self.rew_action_counts)) if float(np.max(self.rew_action_counts)) > 0 else (fwd_act if fwd_act is not None else 0)
            hits = [h for h in hits if int(belief.discrete_factors[h[0]]) in goal_tids]
            for idx in range(self.n_patches):
                if idx != p_self and int(belief.discrete_factors[idx]) in goal_tids:
                    hits.append((idx, self.external_goal_spec.precision, goal_op))
            if hits:
                return hits

        existing_idxs = {idx for idx, _, _ in hits}

        # 1. Attribute-invariant effect targets + unshadowed non-pickup sparse exploration on portable objects (Box -> Key!)
        pre = self._induce_preconditions_and_plan()
        c_star = pre["c_star"]
        for idx in range(self.n_patches):
            if idx == p_self:
                continue
            tid = int(belief.discrete_factors[idx])
            if (
                self._is_bg_or_empty(tid, empty_tid)
                or tid in goal_tids
                or tid in self.ep_post_effect_tids
                or tid in self.ep_trap_tids
            ):
                continue
            op_cls = self._match_class_effect_op(tid)
            if op_cls is None and tid in self.transformable_tids and effect_op >= 0:
                op_cls = effect_op
            if op_cls is not None:
                if self.ep_failed_local.get((tid, inv_tid, belief.working_mem, op_cls), 0) < 1:
                    if not (c_star is not None and has_item and _id_to_tok(inv_tid)[c_star] != _id_to_tok(tid)[c_star]):
                        hits.append((idx, self.goal_spec.precision * 0.76, op_cls))
                        existing_idxs.add(idx)
                        continue
            # Unshadowed epistemic exploration of non-pickup sparse ops on portable objects (even when empty-handed!)
            if tid in self.portable_tids:
                alt_sparse = [
                    a for a in sparse_cands
                    if a != pickup_op
                    and self.ep_failed_local.get((tid, inv_tid, belief.working_mem, a), 0) < 1
                    and self.intervention_counts.get((tid, belief.working_mem, a), 0) < 2
                ]
                if alt_sparse:
                    op_try = effect_op if effect_op in alt_sparse else alt_sparse[0]
                    hits.append((idx, self.goal_spec.precision * 0.64, op_try))
                    existing_idxs.add(idx)

        # 2. Domain-agnostic Blocked-Target Obstruction Clearance & Stashed-Item Recovery
        p_star_now = self._get_p_star()
        targ_front = int(belief.discrete_factors[p_star_now]) if p_star_now is not None else empty_tid
        has_high_distant_target = any(
            idx != p_star_now and v >= self.goal_spec.precision * 0.65
            for idx, v, _ in hits
        )
        front_is_obstruction = (
            p_star_now is not None
            and targ_front in self.portable_tids
            and targ_front not in goal_tids
            and targ_front not in self.transformable_tids
            and targ_front != self.ep_stashed_tid
            and has_high_distant_target
        )

        # Case A: Empty-handed and facing an obstructing portable object in front of a high-value target -> pick it up!
        if (not has_item) and front_is_obstruction and pickup_op >= 0:
            hits.append((p_star_now, self.goal_spec.precision * 0.84, pickup_op))
            existing_idxs.add(p_star_now)
        # Re-collect temporarily stashed needed item once hands are free and not blocked
        elif (not has_item) and self.ep_stashed_tid is not None and pickup_op >= 0:
            for idx in range(self.n_patches):
                if idx != p_self and int(belief.discrete_factors[idx]) == self.ep_stashed_tid:
                    hits.append((idx, self.goal_spec.precision * 0.78, pickup_op))
                    existing_idxs.add(idx)

        # Case B: Carrying an obstruction OR carrying a needed item while blocked by a portable obstacle -> drop away from pickup pose
        if has_item:
            failed_any = any(k[1] == inv_tid for k in self.ep_failed_local)
            other_port_vis = (inv_tid not in self.ep_post_effect_tids) and any(
                idx != p_self
                and int(belief.discrete_factors[idx]) in self.ep_post_effect_tids
                and int(belief.discrete_factors[idx]) != inv_tid
                and int(belief.discrete_factors[idx]) not in self.ep_rejected_items
                for idx in range(self.n_patches)
            )
            carrying_clearance = (self.ep_clearance_tid is not None and inv_tid == self.ep_clearance_tid)
            carrying_obstruction = carrying_clearance or front_is_obstruction or (
                (not any(v >= self.goal_spec.precision * 0.65 for _, v, _ in hits))
                and (inv_tid not in self.ep_post_effect_tids)
                and (failed_any or other_port_vis or (float(np.max(self.drop_op_counts)) == 0.0))
            )
            if carrying_obstruction:
                drop_a = self._select_drop_op(belief, inv_tid, empty_tid)
                if drop_a is not None:
                    at_pickup_pose = (curr_u is not None) and (self.ep_last_pickup_u is not None) and (curr_u == self.ep_last_pickup_u)
                    drop_v = self.goal_spec.precision * (0.82 if (carrying_clearance or front_is_obstruction) else 0.50)
                    if (not at_pickup_pose) and (not front_is_obstruction) and p_star_now is not None and int(belief.discrete_factors[p_star_now]) == empty_tid:
                        hits.append((p_star_now, drop_v, drop_a))
                    else:
                        _, u_tok = self._update_token_value_map()
                        floor_idxs = [
                            i for i in range(self.n_patches)
                            if i != p_self and i != p_star_now and int(belief.discrete_factors[i]) == empty_tid
                        ]
                        if floor_idxs:
                            best_f = max(floor_idxs, key=lambda i: float(u_tok[i]))
                            hits.append((best_f, drop_v, drop_a))

        # 3. Post-effect sites: pickup revealed object OR cross active uncrossed landmark using pure `fwd_act`
        if self.ep_post_effect_tids:
            fwd_act = self._get_fwd_act()
            uncrossed_lm_tids = {
                self.ep_landmark_post_tid[lm]
                for lm in self.ep_landmarks
                if lm not in self.ep_crossed_landmarks and lm in self.ep_landmark_post_tid
            }
            for idx in range(self.n_patches):
                if idx == p_self or idx in existing_idxs:
                    continue
                tid = int(belief.discrete_factors[idx])
                if tid not in self.ep_post_effect_tids:
                    continue
                if (not has_item) and (float(np.max(self.pickup_op_counts)) > 0.0) and (tid not in self.ep_rejected_items) and (tid != self.ep_last_pickup_tid) and pickup_op >= 0:
                    if tid in self.portable_tids or self.ep_failed_local.get((tid, empty_tid, belief.working_mem, pickup_op), 0) < 1:
                        hits.append((idx, self.goal_spec.precision * 0.66, pickup_op))
                        existing_idxs.add(idx)
                        continue
                if fwd_act is not None and not any(v >= self.goal_spec.precision * 0.60 for _, v, _ in hits) and tid in uncrossed_lm_tids:
                    hits.append((idx, self.goal_spec.precision * 0.58, fwd_act))
                    existing_idxs.add(idx)

        return hits

    def observe_transition(
        self,
        obs_t: np.ndarray,
        u_t: int,
        act: int,
        rew: float,
        obs_next: np.ndarray,
        freeze_learning: bool = False,
        done: bool = False,
    ) -> int:
        prev_eff_len = len(self.ep_effect_history)
        prev_schema_len = len(self.schemas)
        prev_clean_ref = self.last_clean_obs.copy() if self.last_clean_obs is not None else obs_t.copy()
        p_self_pre = self._get_p_self()
        empty_tid_pre = self._empty_inv_tid()
        inv_before = (
            int(self.extract_belief(self._project_clean(prev_clean_ref)).discrete_factors[p_self_pre])
            if p_self_pre is not None
            else empty_tid_pre
        )

        u_next = super().observe_transition(
            obs_t, u_t, act, rew, obs_next, freeze_learning=freeze_learning, done=done
        )

        # Record pickup pose so obstructing items are not immediately re-dropped in the exact same spot
        p_self_now = self._get_p_self()
        if p_self_now is not None:
            inv_after = int(self.extract_belief(self.last_obs_clean_vec).discrete_factors[p_self_now])
            if inv_before == empty_tid_pre and inv_after != empty_tid_pre:
                self.ep_last_pickup_u = u_t
                if inv_after == self.ep_stashed_tid:
                    self.ep_stashed_tid = None
                elif inv_after not in self.ep_post_effect_tids and self.ep_stashed_tid is not None:
                    self.ep_clearance_tid = inv_after
            elif inv_before != empty_tid_pre and inv_after == empty_tid_pre:
                if inv_before in self.ep_post_effect_tids and self.ep_stashed_tid is None:
                    self.ep_stashed_tid = inv_before
                if inv_before == self.ep_clearance_tid:
                    self.ep_clearance_tid = None
                self.ep_last_pickup_u = None

        if not freeze_learning and self.portable_tids:
            empty_tid = self._empty_inv_tid()
            self.portable_tids.discard(0)
            self.portable_tids.discard(empty_tid)

        # Update occlusion-safe visible-only interaction & sparsity statistics
        if not freeze_learning and self.frozen_mask is not None and self.act_alea_var[act] < 0.5:
            prev_proj = self._project_clean(prev_clean_ref)
            curr_proj = self._project_clean(obs_next)
            cdel = curr_proj - prev_proj
            o_tok = np.abs(prev_proj[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
            p_del = cdel[:self.flat_patch_dim].reshape(self.n_patches, self.n_channels)
            vis_before = np.linalg.norm(o_tok, axis=-1) > 0.08
            changed_vis = vis_before & (np.max(np.abs(p_del), axis=-1) > 0.08)
            n_vis_ch_dims = int(np.sum((np.abs(p_del) > 0.08) & vis_before[:, None]))
            if n_vis_ch_dims >= 1:
                self.vis_act_changes[act] += 1.0
                self.vis_act_dims_sum[act] += float(n_vis_ch_dims)
            if 1 <= int(np.sum(changed_vis)) <= 2:
                cand_idxs = [int(i) for i in np.where(changed_vis)[0] if i != p_self_now]
                if len(cand_idxs) == 1:
                    self.vis_patch_int_counts[act, cand_idxs[0]] += 1.0

        # Node-level landmark crossing: count ONLY translational `fwd_act` steps (never turns!)
        if self.use_hierarchy:
            self.ep_active_bottleneck = None
            fwd_act = self._get_fwd_act()
            if self.ep_pending_landmark is not None and fwd_act is not None and act == fwd_act and u_next != u_t:
                self.ep_pending_landmark_steps += 1
                if self.ep_pending_landmark_steps >= 2:
                    self.ep_crossed_landmarks.add(self.ep_pending_landmark)
                    self.ep_pending_landmark = None
                    self.ep_pending_landmark_steps = 0

        if u_next not in self.ep_node_epoch:
            self.ep_node_epoch[u_next] = self.ep_epoch

        if len(self.ep_effect_history) > prev_eff_len:
            self.ep_epoch += 1
            self.ep_node_epoch[u_next] = self.ep_epoch
            if u_next not in self.ep_landmarks:
                self.ep_landmarks.append(u_next)
            _, _, post_tid = self.ep_effect_history[-1]
            self.ep_landmark_post_tid[u_next] = post_tid
            self.ep_pending_landmark = u_next
            self.ep_pending_landmark_steps = 0

        if not freeze_learning and len(self.schemas) != prev_schema_len:
            self._update_class_effect_sigs()

        return u_next

    def _bfs_option_first_action(
        self,
        u_start: int,
        target_scores: dict[int, float],
        noise_gate: np.ndarray,
    ) -> tuple[int | None, float]:
        if not target_scores:
            return None, 0.0
        visited: set[int] = {u_start}
        q: deque[tuple[int, int, int]] = deque()
        for a in range(self.n_actions):
            if noise_gate[a] < 0.2 or self.self_loop_sa[u_start, a] > 0:
                continue
            dests = self.trans_to.get((u_start, a))
            if not dests:
                continue
            best_v = max(dests, key=lambda v: dests[v])
            if best_v not in visited:
                visited.add(best_v)
                q.append((best_v, a, 1))

        best_act: int | None = None
        best_val = 0.0
        while q:
            u, first_a, dist = q.popleft()
            if u in target_scores:
                val = target_scores[u] / (1.0 + 0.06 * float(dist))
                if val > best_val:
                    best_val = val
                    best_act = first_a
            for a in range(self.n_actions):
                if noise_gate[a] < 0.2 or self.self_loop_sa[u, a] > 0:
                    continue
                dests = self.trans_to.get((u, a))
                if not dests:
                    continue
                for v in dests:
                    if v not in visited:
                        visited.add(v)
                        q.append((v, first_a, dist + 1))
        return best_act, best_val

    def select_action(self, u_t: int, eval_mode: bool = False) -> int:
        if not self.use_hierarchy or self.frozen_mask is None:
            return super().select_action(u_t, eval_mode=eval_mode)

        p_self = self._get_p_self()
        p_star = self._get_p_star()
        if p_self is None or p_star is None:
            return super().select_action(u_t, eval_mode=eval_mode)

        curr_belief = self.extract_belief(self.last_obs_clean_vec)
        # Complete 2-step enter->exit bottleneck macro-option (step 0: enter doorway, step 1: exit into next room)
        fwd_act = self._get_fwd_act()
        if (
            self.ep_pending_landmark is not None
            and fwd_act is not None
            and self.self_loop_sa[u_t, fwd_act] == 0
            and (
                self.ep_pending_landmark_steps == 1
                or (
                    self.ep_pending_landmark_steps == 0
                    and u_t == self.ep_pending_landmark
                    and int(curr_belief.discrete_factors[p_star]) not in self.portable_tids
                )
            )
        ):
            return int(fwd_act)
        curr_hits = self._efe_patch_targets(curr_belief, p_self, curr_u=u_t)
        if curr_hits:
            return super().select_action(u_t, eval_mode=eval_mode)

        noise_gate = 1.0 / (1.0 + 30.0 * np.maximum(0.0, self.act_alea_var - 0.15))
        sparse_set = set(self._get_sparse_ops())
        empty_tid = self._empty_inv_tid()
        targ_now = int(curr_belief.discrete_factors[p_star])
        can_try_local_sparse = (
            not self._is_bg_or_empty(targ_now, empty_tid)
            and targ_now not in self._active_goal_tids()
            and targ_now not in self.ep_post_effect_tids
        )
        for a in range(self.n_actions):
            if noise_gate[a] > 0.2 and self.n_sa[u_t, a] == 0 and self.self_loop_sa[u_t, a] == 0:
                if (a not in sparse_set) or can_try_local_sparse:
                    return super().select_action(u_t, eval_mode=eval_mode)

        _, u_tok = self._update_token_value_map()
        n_nodes = len(self.prototypes)
        subgoal_scores: dict[int, float] = {}
        for u in range(n_nodes):
            if u == u_t:
                continue
            hits_u = self._efe_patch_targets(self.node_beliefs[u], p_self, curr_u=u)
            prag_u = max((efe_v * float(u_tok[idx]) for idx, efe_v, _op in hits_u), default=0.0)
            pstar_ops_u = {op_a for idx, _, op_a in hits_u if idx == p_star}

            untried_u = sum(
                1.0
                for a in range(self.n_actions)
                if noise_gate[a] > 0.2
                and self.self_loop_sa[u, a] == 0
                and self.n_sa[u, a] == 0
                and ((a not in sparse_set) or (a in pstar_ops_u))
            )

            node_ep = self.ep_node_epoch.get(u, 0)
            epoch_mult = 1.0 + 0.8 * (1.0 if node_ep >= self.ep_epoch else 0.0)

            bneck_v = 2.5 if (u in self.ep_landmark_post_tid and u not in self.ep_crossed_landmarks) else 0.0
            visit_decay = 1.0 / (1.0 + 0.6 * max(0.0, float(self.n_u[u]) - 1.0))
            score_u = (prag_u * visit_decay + bneck_v + 0.9 * untried_u) * epoch_mult
            if score_u > 0.30:
                subgoal_scores[u] = score_u

        opt_act, opt_val = self._bfs_option_first_action(u_t, subgoal_scores, noise_gate)
        if opt_act is not None and opt_val > 0.15:
            return int(opt_act)

        return super().select_action(u_t, eval_mode=eval_mode)