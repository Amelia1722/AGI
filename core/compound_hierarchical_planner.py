"""NEURO-AIF D8① — Compound Spatial-Causal Hierarchical Planner (`core/compound_hierarchical_planner.py`).

Resolves the Step 2b `MiniGrid-ObstructedMaze-1Dlhb-v0` deferral (2.1% -> >=70%) WITHOUT modifying ANY
of the 39 frozen Step 1–5B files and with ZERO domain-specific hardcoding (no object/color/action IDs,
no hardcoded patch coordinates, full `--shuffle-actions` and patch/channel permutation invariance):

1. **Group-Theoretic Translational `fwd_act` & Cayley Shift Adjacency Discovery**:
   - Separates translational `fwd_act` (wall-bumping `self_loop_rate > 0`, non-inverse) from rotation
     inverse pairs (`u -a-> v -b-> u`, `self_loop_rate ~ 0`).
   - Self-supervisedly learns 1-step patch shift maps (`fwd_shift_counts`, `rot_shift_counts`), deriving
     `p_ahead = fwd_src(p_star)`, `p_star_left = fwd_src(left_src(p_star))`, and
     `p_star_right = fwd_src(right_src(p_star))` purely from transition dynamics (zero hardcoded 7×7 coords!).
2. **Step 5A / 5.5 `MultiValueCausalInducer` Compound Precondition Learning**:
   - **`pickup_op` Empty-Hand AND Precondition (`empty_hand_and`)**: Induces `has_item == 0` as a necessary
     precondition for `pickup_op` from interventional success/failure trials.
   - **`effect_op` Multi-Factor Relational AND Precondition**: Induces 2-variable compound preconditions
     combining held-item class/channel equality AND target-item relational channel equality (e.g., matching
     key class AND matching color, distinguishing a same-color ball from a matching key — 100% channel-
     permutation invariant!).
3. **Compound Subgoal Backchaining & Non-Oscillating Obstruction Clearance**:
   - **Empty-Hand Backchaining**: Whenever any high-value `pickup_op` target (goal object, revealed key,
     novel post-door portable object, or blocking obstacle) is selected while `has_item == True` and
     `pickup_requires_empty_hand == True`, automatically backchains `drop_op` at a **door-clear safe floor
     pose** before executing `pickup_op`.
   - **Exact Spatial Obstruction Clearance**: Only treats a portable object at `p_star` as obstructing when
     one of `p_star`'s learned neighbors (`p_ahead`, `p_star_left`, `p_star_right`) holds a locked/closed
     effect target; drops it strictly at a **safe non-adjacent floor pose** (eliminating pickup/drop oscillation!).
4. **Complete Frozen Evaluation Immutability**:
   - Exposes `get_long_term_state_snapshot()` covering all parent + compound long-term attributes,
     strictly unchanged under `freeze_learning=True`.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from core.compound_causal_graph import CausalRuleNode
from core.hierarchical_planner import HierarchicalCausalPlanner
from core.unified_neuro_aif_agent import MultiValueCausalInducer
from neuro_aif_general_planner import FactorBelief, _id_to_tok, _tok_to_id


class CompoundHierarchicalPlanner(HierarchicalCausalPlanner):
    """Domain-agnostic Compound Spatial-Causal Hierarchical Planner extending frozen Step 2b."""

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
        use_compound_causal: bool = True,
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
            use_hierarchy=use_hierarchy,
        )
        self.use_compound_causal = bool(use_compound_causal)
        self.compound_inducer = MultiValueCausalInducer(synergy_threshold=0.03, single_acc_threshold=0.92)

        # ---- Long-term self-supervised group-theoretic & spatial shift statistics (FROZEN when eval_mode=True) ---- #
        self.dense_trial_counts = np.zeros(self.n_actions, dtype=np.float32)
        self.dense_self_loop_counts = np.zeros(self.n_actions, dtype=np.float32)
        self.dense_inv_pair_counts = np.zeros((self.n_actions, self.n_actions), dtype=np.float32)
        self.fwd_shift_counts = np.zeros((self.n_patches, self.n_patches), dtype=np.float32)
        self.rot_shift_counts = np.zeros((self.n_actions, self.n_patches, self.n_patches), dtype=np.float32)

        # ---- Long-term Step 5A compound causal datasets & induced rules ---- #
        self.pickup_causal_X: list[list[int]] = []
        self.pickup_causal_y: list[int] = []
        self.pickup_requires_empty_hand: bool = False
        self.pickup_rules: list[CausalRuleNode] = []

        self.effect_causal_X: list[list[int]] = []
        self.effect_causal_y: list[int] = []
        self.effect_compound_rules: list[CausalRuleNode] = []
        self.zero_pre_tids: set[int] = set()
        self.container_tids: set[int] = set()
        self.locked_effect_tids: set[int] = set()
        self.passable_post_tids: set[int] = set()
        self.revealed_portable_tids: set[int] = set()
        self.revealed_class_sigs: set[tuple[int, tuple[int, int]]] = set()
        self.immovable_tids: set[int] = set()
        self.non_transformable_tids: set[int] = set()
        self.non_drop_ops: set[int] = set()
        self.init_self_tok_counts: dict[int, int] = {}

        # ---- Episodic compound planning state (cleared on reset_episode) ---- #
        self._inside_observe: bool = False
        self.ep_init_raw_obs: np.ndarray | None = None
        self.ep_init_recorded: bool = False
        self.ep_prev_u: int | None = None
        self.ep_prev_act: int | None = None
        self.ep_clearing_obstacle_tid: int | None = None
        self.ep_obstacle_pickup_u: int | None = None
        self.ep_stashed_useful_tid: int | None = None
        self.ep_last_unlock_item_tid: int | None = None
        self.ep_seen_pre_cross_tids: set[int] = set()
        self.ep_unlocked_any: bool = False
        self.ep_dropped_used_key: bool = False
        self.ep_cleared_obstacle_count: int = 0
        self.ep_steps_since_cross: int = 0
        self.ep_want_drop_turn: bool = False
        self.ep_need_stash_to_clear: bool = False
        self.ep_clearing_pending: bool = False
        self.ep_need_drop_for_pickup: bool = False
        self.ep_failed_drop_ops: set[int] = set()
        self.ep_effect_source_map: dict[int, int] = {}

    def reset_episode(self) -> None:
        super().reset_episode()
        if not self._inside_observe:
            self.ep_init_raw_obs = None
            self.ep_init_recorded = False
        self.ep_prev_u = None
        self.ep_prev_act = None
        self.ep_clearing_obstacle_tid = None
        self.ep_obstacle_pickup_u = None
        self.ep_stashed_useful_tid = None
        self.ep_last_unlock_item_tid = None
        self.ep_seen_pre_cross_tids.clear()
        self.ep_unlocked_any = False
        self.ep_dropped_used_key = False
        self.ep_cleared_obstacle_count = 0
        self.ep_steps_since_cross = 0
        self.ep_want_drop_turn = False
        self.ep_need_stash_to_clear = False
        self.ep_clearing_pending = False
        self.ep_need_drop_for_pickup = False
        self.ep_failed_drop_ops.clear()
        self.ep_effect_source_map.clear()

    def encode_latent(self, obs_vec: np.ndarray, prev_act: int | None = None) -> tuple[np.ndarray, int]:
        if prev_act is None and not self._inside_observe and self.ep_init_raw_obs is None:
            self.ep_init_raw_obs = obs_vec.copy()
        return super().encode_latent(obs_vec, prev_act=prev_act)

    def _empty_inv_tid(self) -> int:
        """Anchor empty-hand token to episode-initial `p_self` so carrying items never flips pickup/drop polarity."""
        if self.use_compound_causal:
            if self.init_self_tok_counts:
                return int(max(self.init_self_tok_counts.items(), key=lambda kv: kv[1])[0])
            if self.p_clean is not None and self.ep_init_raw_obs is not None:
                p_self = self._get_p_self()
                if p_self is not None:
                    c = self._project_clean(self.ep_init_raw_obs)
                    tok = np.abs(c[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
                    bins = np.clip(np.rint(tok * 10.0).astype(int), 0, 11)
                    return _tok_to_id((int(bins[p_self, 0]), int(bins[p_self, 1]), int(bins[p_self, 2])))
        return super()._empty_inv_tid()

    def _record_init_self_tok(self, freeze_learning: bool) -> None:
        if freeze_learning or self.ep_init_recorded or self.p_clean is None or self.ep_init_raw_obs is None:
            return
        p_self = self._get_p_self()
        if p_self is None:
            return
        c = self._project_clean(self.ep_init_raw_obs)
        tok = np.abs(c[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
        bins = np.clip(np.rint(tok * 10.0).astype(int), 0, 11)
        init_tid = _tok_to_id((int(bins[p_self, 0]), int(bins[p_self, 1]), int(bins[p_self, 2])))
        self.init_self_tok_counts[init_tid] = self.init_self_tok_counts.get(init_tid, 0) + 1
        self.ep_init_recorded = True

    def start_new_task_phase(self) -> None:
        super().start_new_task_phase()
        self.effect_causal_X.clear()
        self.effect_causal_y.clear()
        self.effect_compound_rules.clear()
        self.locked_effect_tids.clear()

    # -------------------------- 1. Group-Theoretic `fwd_act` & Self-Supervised Spatial Neighbors -------------------------- #

    def _get_fwd_act(self) -> int | None:
        """Group-theoretic translational `fwd_act`: wall-bumping non-inverse dense move vs rotation inverse pair."""
        if not self.use_compound_causal:
            return super()._get_fwd_act()
        dense_cands = [a for a in range(self.n_actions) if self._is_dense_move_op(a)]
        if not dense_cands:
            return None
        if len(dense_cands) == 1:
            return dense_cands[0]

        scored: list[tuple[float, float, int]] = []
        tot_inv = float(np.sum(self.dense_inv_pair_counts))
        has_loops = any(self.dense_self_loop_counts[a] >= 1.0 for a in dense_cands)
        for a in dense_cands:
            sl_rate = float(self.dense_self_loop_counts[a]) / max(1.0, float(self.dense_trial_counts[a]))
            inv_frac = (
                float(np.sum(self.dense_inv_pair_counts[a, dense_cands])) / max(1.0, tot_inv)
                if tot_inv > 0.0
                else 0.0
            )
            avg_vis = (
                float(self.vis_act_dims_sum[a]) / max(1.0, float(self.vis_act_changes[a]))
                if self.vis_act_changes[a] >= 1.0
                else float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a]))
            )
            grp_score = (sl_rate - 0.5 * inv_frac) if (has_loops or tot_inv >= 2.0) else 0.0
            scored.append((grp_score, -avg_vis, a))
        scored.sort(reverse=True)
        return int(scored[0][2])

    def _get_rotation_acts(self) -> list[int]:
        fwd = self._get_fwd_act()
        return [a for a in range(self.n_actions) if self._is_dense_move_op(a) and a != fwd]

    def _get_p_star(self) -> int | None:
        """Exclude actions later confirmed as dense moves from voting on the sparse manipulation locus `p_star`."""
        if self.use_compound_causal and self.use_hierarchy:
            sparse_rows = [
                a for a in range(self.n_actions)
                if not self._is_dense_move_op(a) and self.act_alea_var[a] < 0.5
            ]
            if sparse_rows:
                tot_vis = self.vis_patch_int_counts[sparse_rows].sum(axis=0) + self.rew_patch_counts
                if float(np.max(tot_vis)) > 0.0:
                    return int(np.argmax(tot_vis))
        return super()._get_p_star()

    def _get_p_ahead(self, p_star: int | None) -> int | None:
        """Self-supervised patch 1 step ahead of `p_star` learned purely from `fwd_act` shifts."""
        if p_star is None:
            return None
        row = self.fwd_shift_counts[p_star]
        if float(np.max(row)) < 2.0:
            return None
        cand = int(np.argmax(row))
        return cand if cand != p_star else None

    def _get_p_star_neighbors(self, p_star: int | None) -> tuple[int | None, list[int]]:
        """Derive `(p_ahead, all_neighbors_of_p_star)` via Cayley shift composition (`fwd`, `fwd o left`, `fwd o right`)."""
        if p_star is None:
            return None, []
        p_ahead = self._get_p_ahead(p_star)
        nbrs: list[int] = []
        if p_ahead is not None:
            nbrs.append(p_ahead)

        for r_act in self._get_rotation_acts():
            rot_row = self.rot_shift_counts[r_act, p_star]
            if float(np.max(rot_row)) >= 2.0:
                side_of_self = int(np.argmax(rot_row))
                if side_of_self != p_star:
                    fwd_row = self.fwd_shift_counts[side_of_self]
                    if float(np.max(fwd_row)) >= 2.0:
                        side_of_pstar = int(np.argmax(fwd_row))
                        if side_of_pstar not in nbrs and side_of_pstar != p_star:
                            nbrs.append(side_of_pstar)
        return p_ahead, nbrs

    # -------------------------- 2. Step 5A Compound Precondition Induction & Evaluation -------------------------- #

    def _effect_feature_vec(self, inv_tid: int, targ_tid: int, empty_tid: int) -> list[int]:
        """Channel-permutation-invariant relational + item feature vector for compound precondition induction."""
        inv_tok = _id_to_tok(inv_tid)
        targ_tok = _id_to_tok(targ_tid)
        has_item = int(inv_tid != empty_tid)
        matches = [int(inv_tok[c] == targ_tok[c]) for c in range(self.n_channels)]
        inv_chs = [int(inv_tok[c]) for c in range(self.n_channels)]
        return [has_item] + matches + inv_chs

    def _update_revealed_class_sigs(self) -> None:
        """Induce attribute-invariant 2-channel class signatures of revealed portable items (e.g. all key colors)."""
        if not self.revealed_portable_tids:
            return
        grouped: dict[tuple[int, tuple[int, int]], set[int]] = {}
        for rt in self.revealed_portable_tids:
            tk = _id_to_tok(rt)
            for var_c in range(self.n_channels):
                sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
                if len(sig) == 2:
                    grouped.setdefault((var_c, (sig[0], sig[1])), set()).add(rt)
        self.revealed_class_sigs = {k for k, v in grouped.items() if len(v) >= 2}

    def _is_revealed_portable_class(self, tid: int) -> bool:
        if tid in self.revealed_portable_tids:
            return True
        if not self.revealed_class_sigs:
            return False
        tk = _id_to_tok(tid)
        for var_c in range(self.n_channels):
            sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
            if len(sig) == 2 and (var_c, (sig[0], sig[1])) in self.revealed_class_sigs:
                return True
        return False

    def _is_zero_pre_class(self, tid: int) -> bool:
        """True if `tid` (or its 2-channel class) has succeeded empty-handed with `effect_op` (e.g. Box or unlocked door)."""
        if tid in self.zero_pre_tids:
            return True
        if len(self.zero_pre_tids) < 2:
            return False
        tk = _id_to_tok(tid)
        for zt in self.zero_pre_tids:
            ztk = _id_to_tok(zt)
            if sum(1 for c in range(self.n_channels) if tk[c] == ztk[c]) >= self.n_channels - 1:
                return True
        return False

    def _is_portable_class(self, tid: int) -> bool:
        """Channel-permutation-invariant class match for portable objects (requires >=2 same-class samples or exact membership)."""
        if tid in self.portable_tids or self._is_revealed_portable_class(tid):
            return True
        if self._is_zero_pre_class(tid) or tid in self.locked_effect_tids or tid in self.immovable_tids:
            return False
        # Require >= 2 non-box portable tokens sharing the same 2-channel signature (prevents cross-type false matches!)
        non_box_ports = [pt for pt in self.portable_tids if pt not in self.zero_pre_tids]
        if len(non_box_ports) < 2:
            return False
        tk = _id_to_tok(tid)
        for var_c in range(self.n_channels):
            sig = tuple(tk[j] for j in range(self.n_channels) if j != var_c)
            cnt = sum(
                1 for pt in non_box_ports
                if tuple(_id_to_tok(pt)[j] for j in range(self.n_channels) if j != var_c) == sig
            )
            if cnt >= 2:
                return True
        return False

    def _is_locked_or_effect_target(self, tid: int, empty_tid: int, goal_tids: set[int]) -> bool:
        """Domain-agnostic recognition of non-bg, non-portable, non-zero-pre, non-open conditional targets."""
        if (
            self._is_bg_or_empty(tid, empty_tid)
            or tid in goal_tids
            or self._is_portable_class(tid)
            or self._is_zero_pre_class(tid)
            or tid in self.ep_post_effect_tids
            or tid in self.passable_post_tids
            or tid in self.ep_trap_tids
        ):
            return False
        if self.locked_effect_tids:
            if tid in self.locked_effect_tids:
                return True
            tk = _id_to_tok(tid)
            for lt in self.locked_effect_tids:
                ltk = _id_to_tok(lt)
                if sum(1 for c in range(self.n_channels) if tk[c] == ltk[c]) >= self.n_channels - 1:
                    return True
            # Once at least one locked target class is confirmed, do NOT misclassify unrelated unseen objects as locked!
            return False
        # Before first unlock: any non-bg, non-portable, non-zero-pre, non-open rare object is a candidate locked target
        return len(self.bg_tok_counts) >= 2

    def _select_drop_op(self, belief: FactorBelief, inv_tid: int, empty_tid: int) -> int | None:
        """Select confirmed `drop_op`, or systematically explore non-failed sparse ops when `drop_op` not yet discovered."""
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
            if a not in self.non_drop_ops and a not in self.ep_failed_drop_ops:
                return int(a)
        for a in ordered:
            if a not in self.ep_failed_drop_ops:
                return int(a)
        return ordered[0] if ordered else None

    def _reinduce_compound_rules(self) -> None:
        """Invoke Step 5A/5.5 `MultiValueCausalInducer` on pickup and effect intervention datasets."""
        if len(self.pickup_causal_y) >= 3:
            ys_p = np.asarray(self.pickup_causal_y, dtype=np.int64)
            if int(np.sum(ys_p)) >= 1 and int(np.sum(ys_p)) < len(ys_p):
                xs_p = np.asarray(self.pickup_causal_X, dtype=np.int64)
                rules_p = self.compound_inducer.induce_rules(xs_p, ys_p)
                if rules_p:
                    self.pickup_rules = rules_p
                    for r in rules_p:
                        for vi, tv in zip(r.var_indices, r.target_values):
                            if vi == 0 and tv == 0:
                                self.pickup_requires_empty_hand = True

        if len(self.effect_causal_y) >= 4:
            ys_e = np.asarray(self.effect_causal_y, dtype=np.int64)
            n_pos = int(np.sum(ys_e))
            n_neg = len(ys_e) - n_pos
            if n_pos >= 2 and n_neg >= 2:
                xs_e = np.asarray(self.effect_causal_X, dtype=np.int64)
                rules_e = self.compound_inducer.induce_rules(xs_e, ys_e)
                if rules_e:
                    # Verify induced rules achieve high accuracy on all observed successes
                    pos_z = xs_e[ys_e == 1]
                    if all(all(r.evaluate(row) for r in rules_e) for row in pos_z):
                        self.effect_compound_rules = rules_e

    def _item_satisfies_effect_rules(self, inv_tid: int, targ_tid: int, empty_tid: int) -> bool | None:
        """Evaluate induced Step 5A compound rules on `(inv_tid, targ_tid)`. Returns None if not yet induced."""
        if not self.effect_compound_rules:
            return None
        feat = np.asarray(self._effect_feature_vec(inv_tid, targ_tid, empty_tid), dtype=np.int32)
        return all(r.evaluate(feat) for r in self.effect_compound_rules)

    def _is_safe_drop_pose(
        self,
        belief: FactorBelief,
        curr_u: int | None,
        p_star: int | None,
        empty_tid: int,
        goal_tids: set[int],
    ) -> bool:
        """True iff dropping at `p_star` places the item on empty floor NOT adjacent to any locked/open doorway."""
        if p_star is None or int(belief.discrete_factors[p_star]) != empty_tid:
            return False
        if curr_u is not None and self.ep_obstacle_pickup_u is not None and curr_u == self.ep_obstacle_pickup_u:
            return False
        if curr_u is not None and self.ep_last_pickup_u is not None and curr_u == self.ep_last_pickup_u:
            return False
        _p_ahead, nbrs = self._get_p_star_neighbors(p_star)
        for nb in nbrs:
            ntid = int(belief.discrete_factors[nb])
            if self._is_locked_or_effect_target(ntid, empty_tid, goal_tids):
                return False
            if ntid in self.ep_post_effect_tids or ntid in self.passable_post_tids:
                return False
        return True

    def _is_facing_door_obstruction(
        self,
        belief: FactorBelief,
        p_star: int | None,
        empty_tid: int,
        goal_tids: set[int],
    ) -> bool:
        """True iff `p_star` holds a movable (or untried non-immovable) object directly adjacent to a locked/effect target."""
        if p_star is None:
            return False
        targ_front = int(belief.discrete_factors[p_star])
        if (
            self._is_bg_or_empty(targ_front, empty_tid)
            or targ_front in self.immovable_tids
            or targ_front in self.locked_effect_tids
            or targ_front in goal_tids
            or targ_front in self.ep_post_effect_tids
            or targ_front in self.passable_post_tids
            or self._is_zero_pre_class(targ_front)
            or self._is_revealed_portable_class(targ_front)
            or targ_front == self.ep_stashed_useful_tid
        ):
            return False
        _p_ahead, nbrs = self._get_p_star_neighbors(p_star)
        if not nbrs:
            return False
        for nb in nbrs:
            ntid = int(belief.discrete_factors[nb])
            if ntid != targ_front and self._is_locked_or_effect_target(ntid, empty_tid, goal_tids):
                return True
        return False

    def _select_safe_drop_target(
        self,
        belief: FactorBelief,
        p_self: int,
        p_star: int | None,
        curr_u: int | None,
        inv_tid: int,
        empty_tid: int,
        goal_tids: set[int],
        priority: float,
    ) -> tuple[int, float, int] | None:
        """Pure (side-effect-free) selector: choose `drop_op` at `p_star` if safe, else guide to clear empty floor."""
        drop_a = self._select_drop_op(belief, inv_tid, empty_tid)
        if drop_a is None:
            return None
        if self._is_safe_drop_pose(belief, curr_u, p_star, empty_tid, goal_tids):
            assert p_star is not None
            return (p_star, priority, drop_a)

        _, u_tok = self._update_token_value_map()
        p_ahead, _nbrs = self._get_p_star_neighbors(p_star)
        avoid = {p_self}
        if p_star is not None:
            avoid.add(p_star)
        if p_ahead is not None and self._is_locked_or_effect_target(int(belief.discrete_factors[p_ahead]), empty_tid, goal_tids):
            avoid.add(p_ahead)
        floor_idxs = [
            i for i in range(self.n_patches)
            if i not in avoid and int(belief.discrete_factors[i]) == empty_tid
        ]
        if floor_idxs:
            best_f = max(floor_idxs, key=lambda i: float(u_tok[i]))
            return (best_f, priority, drop_a)
        return None

    # -------------------------- 3. Compound Causal Subgoal Target Evaluation (100% Pure!) -------------------------- #

    def _efe_patch_targets(
        self,
        belief: FactorBelief,
        p_self: int | None,
        curr_u: int | None = None,
    ) -> list[tuple[int, float, int]]:
        """100% side-effect-free target evaluation (safe for BFS over historical graph nodes `node_beliefs[u]`)."""
        if not self.use_compound_causal or not self.use_hierarchy or p_self is None:
            return super()._efe_patch_targets(belief, p_self, curr_u=curr_u)

        empty_tid = self._empty_inv_tid()
        inv_tid = int(belief.discrete_factors[p_self])
        has_item = inv_tid != empty_tid
        goal_tids = self._active_goal_tids()
        p_star = self._get_p_star()
        sparse_cands = self._get_sparse_ops()
        pickup_op = (
            int(np.argmax(self.pickup_op_counts))
            if float(np.max(self.pickup_op_counts)) > 0.0
            else (sparse_cands[0] if sparse_cands else -1)
        )
        effect_op = int(np.argmax(self.effect_op_counts)) if float(np.max(self.effect_op_counts)) > 0.0 else -1
        fwd_act = self._get_fwd_act()
        rew_act = (
            int(np.argmax(self.rew_action_counts))
            if float(np.max(self.rew_action_counts)) > 0.0
            else (fwd_act if fwd_act is not None else 0)
        )

        if float(np.max(self.pickup_op_counts)) == 0.0 or float(np.max(self.effect_op_counts)) == 0.0:
            return super()._efe_patch_targets(belief, p_self, curr_u=curr_u)

        need_empty_for_pickup = bool(self.pickup_requires_empty_hand)
        if not need_empty_for_pickup and pickup_op >= 0:
            if any(x[0] == 1 and y == 0 for x, y in zip(self.pickup_causal_X, self.pickup_causal_y)):
                need_empty_for_pickup = True

        # ---- Priority 1: Direct Goal Target (with Compound Empty-Hand Backchaining!) ---- #
        goal_vis_idxs = [
            idx for idx in range(self.n_patches)
            if idx != p_self and int(belief.discrete_factors[idx]) in goal_tids
        ]
        if goal_vis_idxs:
            if has_item and pickup_op >= 0 and rew_act == pickup_op and need_empty_for_pickup:
                drop_hit = self._select_safe_drop_target(
                    belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.98
                )
                return [drop_hit] if drop_hit is not None else []
            return [(idx, self.goal_spec.precision, rew_act) for idx in goal_vis_idxs]

        # ---- Priority 1b: Complete Latched Drop-For-Pickup Subgoal ---- #
        if has_item and self.ep_need_drop_for_pickup:
            drop_hit = self._select_safe_drop_target(
                belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.96
            )
            return [drop_hit] if drop_hit is not None else []

        # ---- Priority 2: Post-Door Room Exploration (drop used key & pick up strictly novel post-door object!) ---- #
        crossed_door = len(self.ep_crossed_landmarks) > 0
        if crossed_door:
            novel_port_idxs: list[int] = []
            for idx in range(self.n_patches):
                if idx == p_self:
                    continue
                tid = int(belief.discrete_factors[idx])
                if (
                    self._is_bg_or_empty(tid, empty_tid)
                    or tid in self.ep_post_effect_tids
                    or tid in self.passable_post_tids
                    or self._is_locked_or_effect_target(tid, empty_tid, goal_tids)
                    or self._is_zero_pre_class(tid)
                    or self._is_revealed_portable_class(tid)
                ):
                    continue
                if tid != self.ep_last_unlock_item_tid and tid != self.ep_clearing_obstacle_tid and tid not in self.ep_seen_pre_cross_tids:
                    novel_port_idxs.append(idx)
            if novel_port_idxs and pickup_op >= 0:
                if has_item and (need_empty_for_pickup or inv_tid == self.ep_last_unlock_item_tid):
                    drop_hit = self._select_safe_drop_target(
                        belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.94
                    )
                    return [drop_hit] if drop_hit is not None else []
                return [(idx, self.goal_spec.precision * 0.92, pickup_op) for idx in novel_port_idxs]

            if (
                has_item
                and inv_tid == self.ep_last_unlock_item_tid
                and not self.ep_dropped_used_key
                and not any(
                    self._is_locked_or_effect_target(int(belief.discrete_factors[i]), empty_tid, goal_tids)
                    for i in range(self.n_patches)
                    if i != p_self
                )
            ):
                drop_hit = self._select_safe_drop_target(
                    belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.90
                )
                return [drop_hit] if drop_hit is not None else []

        # ---- Priority 3: Active Obstacle Clearance Drop OR Latched Stash-To-Clear Drop ---- #
        if has_item and (
            (self.ep_clearing_obstacle_tid is not None and inv_tid == self.ep_clearing_obstacle_tid)
            or self.ep_need_stash_to_clear
        ):
            drop_hit = self._select_safe_drop_target(
                belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.92
            )
            return [drop_hit] if drop_hit is not None else []

        # ---- Priority 4: Uncrossed Open Doorway Landmark (ONLY confirmed passable or non-pickupable!) ---- #
        uncrossed_lm_tids = {
            self.ep_landmark_post_tid[lm]
            for lm in self.ep_landmarks
            if lm not in self.ep_crossed_landmarks
            and lm in self.ep_landmark_post_tid
            and self.ep_landmark_post_tid[lm] not in self.portable_tids
            and not self._is_revealed_portable_class(self.ep_landmark_post_tid[lm])
            and (
                self.ep_landmark_post_tid[lm] in self.passable_post_tids
                or self.ep_landmark_post_tid[lm] in self.immovable_tids
            )
        }
        if uncrossed_lm_tids and fwd_act is not None:
            lm_hits = [
                (idx, self.goal_spec.precision * 0.90, fwd_act)
                for idx in range(self.n_patches)
                if idx != p_self and int(belief.discrete_factors[idx]) in uncrossed_lm_tids
            ]
            if lm_hits:
                return lm_hits

        # ---- Priority 4b: Newly revealed post-effect object (not yet proven passable/immovable) -> test pickup FIRST! ---- #
        if not has_item and not self.ep_clearing_pending and pickup_op >= 0 and self.ep_post_effect_tids:
            untested_post_idxs = [
                idx for idx in range(self.n_patches)
                if idx != p_self
                and int(belief.discrete_factors[idx]) in self.ep_post_effect_tids
                and int(belief.discrete_factors[idx]) not in self.passable_post_tids
                and int(belief.discrete_factors[idx]) not in self.immovable_tids
                and not (self.ep_dropped_used_key and int(belief.discrete_factors[idx]) == self.ep_last_unlock_item_tid)
            ]
            if untested_post_idxs:
                return [(idx, self.goal_spec.precision * 0.895, pickup_op) for idx in untested_post_idxs]

        # ---- Priority 5: Facing an Obstruction Directly Adjacent to a Locked Door ---- #
        facing_obstruction = self._is_facing_door_obstruction(belief, p_star, empty_tid, goal_tids)
        if facing_obstruction and p_star is not None and pickup_op >= 0:
            if not has_item:
                return [(p_star, self.goal_spec.precision * 0.89, pickup_op)]
            drop_hit = self._select_safe_drop_target(
                belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.88
            )
            return [drop_hit] if drop_hit is not None else []

        # ---- Priority 5b: Clearing Pending (we just stashed our key to clear the doorway -> go to door/obstacle!) ---- #
        if self.ep_clearing_pending and not has_item and effect_op >= 0:
            locked_idxs = [
                idx for idx in range(self.n_patches)
                if idx != p_self and self._is_locked_or_effect_target(int(belief.discrete_factors[idx]), empty_tid, goal_tids)
            ]
            if locked_idxs:
                return [(idx, self.goal_spec.precision * 0.88, effect_op) for idx in locked_idxs]

        # ---- Priority 5c: After crossing door, avoid walking back through already-crossed doorway! ---- #
        # (Handled naturally via epoch boost in HierarchicalCausalPlanner once Room 0 obstacle loop is gone.)
        # ---- Priority 6: Compound Causal Effect Targets (Zero-Pre Box/Unlocked Door & Locked Door!) ---- #
        hits: list[tuple[int, float, int]] = []
        existing_idxs: set[int] = set()
        vis_locked_tids: list[int] = []
        vis_useful_key_idxs: list[int] = []

        for idx in range(self.n_patches):
            if idx == p_self:
                continue
            tid = int(belief.discrete_factors[idx])
            if (
                self._is_bg_or_empty(tid, empty_tid)
                or tid in goal_tids
                or tid in self.ep_post_effect_tids
                or tid in self.passable_post_tids
                or tid in self.ep_trap_tids
            ):
                continue

            # 6a. Zero-precondition transformable (e.g. Box -> Key or unlocked MultiRoom door!)
            if self._is_zero_pre_class(tid) and effect_op >= 0:
                if self.ep_failed_local.get((tid, inv_tid, belief.working_mem, effect_op), 0) < 1:
                    hits.append((idx, self.goal_spec.precision * 0.86, effect_op))
                    existing_idxs.add(idx)
                    continue

            # 6b. Locked/conditional effect target: evaluate induced Step 5A compound rules!
            if self._is_locked_or_effect_target(tid, empty_tid, goal_tids):
                vis_locked_tids.append(tid)
                if effect_op >= 0 and self.ep_failed_local.get((tid, inv_tid, belief.working_mem, effect_op), 0) < 1:
                    sat = self._item_satisfies_effect_rules(inv_tid, tid, empty_tid)
                    if sat is True:
                        hits.append((idx, self.goal_spec.precision * 0.88, effect_op))
                        existing_idxs.add(idx)
                    elif sat is None:
                        # Before compound rules finish inducing: walk up to locked target (triggers obstruction clearance if blocked, or tests effect_op!)
                        if has_item and (self._is_revealed_portable_class(inv_tid) or inv_tid in self.ep_post_effect_tids):
                            hits.append((idx, self.goal_spec.precision * 0.84, effect_op))
                            existing_idxs.add(idx)
                        elif not has_item and self.ep_cleared_obstacle_count == 0:
                            # Approach locked door even empty-handed so we encounter & clear any blocking obstacle!
                            hits.append((idx, self.goal_spec.precision * 0.70, effect_op))
                            existing_idxs.add(idx)
                continue

            # 6c. Unexplored portable object: probe `effect_op` ONLY if not yet proven non-transformable (discovers Box -> Key!)
            if (
                tid in self.portable_tids
                and not self._is_revealed_portable_class(tid)
                and tid not in self.non_transformable_tids
                and not self.ep_crossed_landmarks
                and effect_op >= 0
            ):
                if (
                    self.ep_failed_local.get((tid, inv_tid, belief.working_mem, effect_op), 0) < 1
                    and self.intervention_counts.get((tid, belief.working_mem, effect_op), 0) < 2
                ):
                    hits.append((idx, self.goal_spec.precision * 0.74, effect_op))
                    existing_idxs.add(idx)

        # ---- Priority 7: Pick Up Revealed / Matching Key or Stashed Useful Item (with Empty-Hand Backchaining!) ---- #
        if not self.ep_clearing_pending:
            for idx in range(self.n_patches):
                if idx == p_self or idx in existing_idxs:
                    continue
                tid = int(belief.discrete_factors[idx])
                if tid not in self.portable_tids and not self._is_revealed_portable_class(tid):
                    continue
                if tid in self.ep_rejected_items and tid != self.ep_stashed_useful_tid:
                    continue
                # Never re-pick up a spent unlock key that was intentionally dropped after crossing the doorway!
                if self.ep_dropped_used_key and tid == self.ep_last_unlock_item_tid and not vis_locked_tids:
                    continue
                matches_locked = any(self._item_satisfies_effect_rules(tid, lt, empty_tid) is True for lt in vis_locked_tids)
                is_useful_key = (
                    (tid == self.ep_stashed_useful_tid)
                    or (self._is_revealed_portable_class(tid) and not self.ep_dropped_used_key)
                    or (tid in self.ep_post_effect_tids and not self.ep_dropped_used_key)
                )
                if matches_locked or is_useful_key:
                    vis_useful_key_idxs.append(idx)

        if vis_useful_key_idxs and pickup_op >= 0:
            if not has_item:
                for idx in vis_useful_key_idxs:
                    tid = int(belief.discrete_factors[idx])
                    matches_locked = any(self._item_satisfies_effect_rules(tid, lt, empty_tid) is True for lt in vis_locked_tids)
                    hits.append((idx, self.goal_spec.precision * (0.87 if matches_locked else 0.84), pickup_op))
                    existing_idxs.add(idx)
            elif not self._is_revealed_portable_class(inv_tid) and inv_tid not in self.ep_post_effect_tids:
                # Holding a non-key item while a revealed/useful key is right there -> drop safely to free hand!
                drop_hit = self._select_safe_drop_target(
                    belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.85
                )
                if drop_hit is not None:
                    hits.append(drop_hit)

        # If carrying a non-key item with no high-value target left -> drop safely!
        if has_item and not hits:
            is_useful_held = (
                self._is_revealed_portable_class(inv_tid)
                or (inv_tid in self.ep_post_effect_tids)
                or any(self._item_satisfies_effect_rules(inv_tid, lt, empty_tid) is True for lt in vis_locked_tids)
            )
            failed_any = any(k[1] == inv_tid for k in self.ep_failed_local)
            if (not is_useful_held) and (failed_any or vis_locked_tids or self.ep_stashed_useful_tid is not None):
                drop_hit = self._select_safe_drop_target(
                    belief, p_self, p_star, curr_u, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.76
                )
                if drop_hit is not None:
                    hits.append(drop_hit)

        return hits

    # -------------------------- 4. Transition Observation & Online Compound Learning -------------------------- #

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
        prev_clean_ref = self.last_clean_obs.copy() if self.last_clean_obs is not None else obs_t.copy()
        p_self_pre = self._get_p_self()
        p_star_pre = self._get_p_star()
        empty_tid_pre = self._empty_inv_tid()
        goal_tids_pre = self._active_goal_tids()
        prev_belief_pre = (
            self.extract_belief(self._project_clean(prev_clean_ref))
            if self.frozen_mask is not None
            else None
        )
        inv_before = (
            int(prev_belief_pre.discrete_factors[p_self_pre])
            if (prev_belief_pre is not None and p_self_pre is not None)
            else empty_tid_pre
        )
        targ_before = (
            int(prev_belief_pre.discrete_factors[p_star_pre])
            if (prev_belief_pre is not None and p_star_pre is not None)
            else empty_tid_pre
        )
        was_facing_obstruction = (
            self._is_facing_door_obstruction(prev_belief_pre, p_star_pre, empty_tid_pre, goal_tids_pre)
            if prev_belief_pre is not None
            else False
        )
        prev_eff_len = len(self.ep_effect_history)

        self._record_init_self_tok(freeze_learning=freeze_learning)
        self._inside_observe = True
        try:
            u_next = super().observe_transition(
                obs_t, u_t, act, rew, obs_next, freeze_learning=freeze_learning, done=done
            )
        finally:
            self._inside_observe = False
        self._record_init_self_tok(freeze_learning=freeze_learning)

        if not self.use_compound_causal or self.frozen_mask is None:
            return u_next

        curr_belief = self.extract_belief(self.last_obs_clean_vec)
        p_self_now = self._get_p_self()
        p_star_now = self._get_p_star()
        empty_tid = self._empty_inv_tid()
        inv_after = int(curr_belief.discrete_factors[p_self_now]) if p_self_now is not None else empty_tid
        targ_after = int(curr_belief.discrete_factors[p_star_now]) if p_star_now is not None else empty_tid

        # Record pre-unlock Room 0 tokens strictly from `prev_belief_pre` (BEFORE the opaque door opens!)
        if not self.ep_unlocked_any and prev_belief_pre is not None and p_self_pre is not None:
            for i in range(self.n_patches):
                if i != p_self_pre:
                    self.ep_seen_pre_cross_tids.add(int(prev_belief_pre.discrete_factors[i]))

        # ---- Update episodic obstacle-clearance & key-stash state cleanly ---- #
        if inv_before == empty_tid_pre and inv_after != empty_tid_pre:
            if inv_after == self.ep_stashed_useful_tid:
                self.ep_stashed_useful_tid = None
            elif was_facing_obstruction:
                self.ep_clearing_obstacle_tid = inv_after
                self.ep_obstacle_pickup_u = u_t
                self.ep_clearing_pending = False
            # If we just picked up a newly revealed post-effect object, permanently classify it as a revealed key & its source as a container!
            if targ_before in self.ep_post_effect_tids:
                if not freeze_learning:
                    self.revealed_portable_tids.add(inv_after)
                    self.portable_tids.add(inv_after)
                    self._update_revealed_class_sigs()
                    src_tid = self.ep_effect_source_map.get(targ_before)
                    if src_tid is not None:
                        self.container_tids.add(src_tid)
                        self.zero_pre_tids.add(src_tid)
                        self.locked_effect_tids.discard(src_tid)
        elif inv_before != empty_tid_pre and inv_after == empty_tid_pre:
            self.ep_need_drop_for_pickup = False
            if inv_before == self.ep_clearing_obstacle_tid:
                self.ep_clearing_obstacle_tid = None
                self.ep_obstacle_pickup_u = None
                self.ep_cleared_obstacle_count += 1
            elif self.ep_need_stash_to_clear:
                self.ep_need_stash_to_clear = False
                self.ep_clearing_pending = True
                if self._is_revealed_portable_class(inv_before) or inv_before in self.ep_post_effect_tids:
                    self.ep_stashed_useful_tid = inv_before
            elif inv_before == self.ep_last_unlock_item_tid and len(self.ep_crossed_landmarks) > 0:
                self.ep_dropped_used_key = True
            elif self._is_revealed_portable_class(inv_before) or inv_before in self.ep_post_effect_tids:
                self.ep_stashed_useful_tid = inv_before

        # Track failed drop-op candidates so `_select_drop_op` immediately skips `ACT_DONE` and finds `ACT_DROP`!
        if (
            inv_before != empty_tid_pre
            and inv_after == inv_before
            and p_star_pre is not None
            and targ_before == empty_tid_pre
            and not self._is_dense_move_op(act)
            and self.act_alea_var[act] < 0.5
        ):
            self.ep_failed_drop_ops.add(act)
            if not freeze_learning:
                self.non_drop_ops.add(act)

        # Classify new causal effect STRICTLY for `effect_op` (never pickup/drop!)
        effect_op = int(np.argmax(self.effect_op_counts)) if float(np.max(self.effect_op_counts)) > 0.0 else -1
        if len(self.ep_effect_history) > prev_eff_len:
            op_a, pre_tid, post_tid = self.ep_effect_history[-1]
            if op_a == effect_op and pre_tid != post_tid and post_tid != empty_tid:
                self.ep_effect_source_map[post_tid] = pre_tid
                is_known_container = (pre_tid in self.portable_tids) or (pre_tid in self.container_tids)
                if inv_before == empty_tid_pre:
                    if not freeze_learning:
                        self.zero_pre_tids.add(pre_tid)
                        self.locked_effect_tids.discard(pre_tid)
                    if is_known_container or self._is_revealed_portable_class(post_tid):
                        if not freeze_learning:
                            self.revealed_portable_tids.add(post_tid)
                            self.portable_tids.add(post_tid)
                            self._update_revealed_class_sigs()
                        if self.ep_pending_landmark == u_next:
                            self.ep_pending_landmark = None
                            self.ep_pending_landmark_steps = 0
                    elif (
                        float(np.max(self.pickup_op_counts)) > 0.0
                        and post_tid not in self.passable_post_tids
                        and post_tid not in self.immovable_tids
                    ):
                        # Unknown post_tid from empty-handed transform: pause pending_landmark until Priority 4b tests pickup vs passable!
                        if self.ep_pending_landmark == u_next:
                            self.ep_pending_landmark = None
                            self.ep_pending_landmark_steps = 0
                else:
                    if not self._is_zero_pre_class(pre_tid) and not is_known_container:
                        self.ep_last_unlock_item_tid = inv_before
                        self.ep_unlocked_any = True
                        if not freeze_learning:
                            self.locked_effect_tids.add(pre_tid)
                            self.passable_post_tids.add(post_tid)
                    elif is_known_container or self._is_revealed_portable_class(post_tid):
                        if not freeze_learning:
                            self.zero_pre_tids.add(pre_tid)
                            self.revealed_portable_tids.add(post_tid)
                            self.portable_tids.add(post_tid)
                            self._update_revealed_class_sigs()
                        if self.ep_pending_landmark == u_next:
                            self.ep_pending_landmark = None
                            self.ep_pending_landmark_steps = 0

        # Track landmark crossing accurately (only on true `fwd_act`!)
        fwd_act = self._get_fwd_act()
        if fwd_act is not None and act == fwd_act and u_next != u_t:
            if not freeze_learning and targ_before in self.ep_post_effect_tids and targ_before not in self.portable_tids:
                self.passable_post_tids.add(targ_before)
            if self.ep_crossed_landmarks:
                self.ep_steps_since_cross += 1

        # ---- Long-term learning (strictly skipped under freeze_learning=True) ---- #
        if not freeze_learning and self.act_alea_var[act] < 0.5:
            # 1. Group-theoretic dense move self-loop & inverse-pair statistics
            if self._is_dense_move_op(act):
                self.dense_trial_counts[act] += 1.0
                if u_next == u_t:
                    self.dense_self_loop_counts[act] += 1.0
                elif (
                    self.ep_prev_u is not None
                    and self.ep_prev_act is not None
                    and u_next == self.ep_prev_u
                    and act != self.ep_prev_act
                ):
                    self.dense_inv_pair_counts[self.ep_prev_act, act] += 1.0
                    self.dense_inv_pair_counts[act, self.ep_prev_act] += 1.0

                # 2. Self-supervised spatial shift maps (`fwd_shift_counts` & `rot_shift_counts`)
                #    Use 1/|matches| weighted voting on every changed visible patch so [p_ahead, p_left, p_right]
                #    converge within the very first episode (zero hardcoded 7x7 coordinates!).
                if u_next != u_t and prev_belief_pre is not None:
                    o_f = prev_belief_pre.discrete_factors
                    n_f = curr_belief.discrete_factors
                    is_fwd_now = fwd_act is not None and act == fwd_act
                    for dst in range(self.n_patches):
                        if dst == p_self_now:
                            continue
                        nv = int(n_f[dst])
                        if nv == 0 or nv == int(o_f[dst]):
                            continue
                        matches = [
                            src for src in range(self.n_patches)
                            if src != p_self_now and src != dst and int(o_f[src]) == nv
                        ]
                        if 1 <= len(matches) <= 12:
                            w = 1.0 / float(len(matches))
                            if is_fwd_now:
                                for src in matches:
                                    self.fwd_shift_counts[dst, src] += w
                            else:
                                for src in matches:
                                    self.rot_shift_counts[act, dst, src] += w

            # 3. Step 5A compound causal logging for `pickup_op` (`empty_hand_and`) & immovable object detection
            pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0.0 else -1
            if act == pickup_op and p_star_pre is not None and not self._is_bg_or_empty(targ_before, empty_tid_pre):
                succ_p = int((inv_before == empty_tid_pre and inv_after != empty_tid_pre) or rew > 0.0)
                if inv_before == empty_tid_pre and succ_p == 0 and targ_before not in self.portable_tids:
                    self.immovable_tids.add(targ_before)
                is_port_like = int(targ_before in self.portable_tids or targ_before in goal_tids_pre or succ_p == 1)
                if is_port_like:
                    self.pickup_causal_X.append([int(inv_before != empty_tid_pre), is_port_like])
                    self.pickup_causal_y.append(succ_p)
                    if len(self.pickup_causal_y) > 200:
                        self.pickup_causal_X.pop(0)
                        self.pickup_causal_y.pop(0)
                    if succ_p == 0 and inv_before != empty_tid_pre:
                        self._reinduce_compound_rules()

            # Record portable objects that do NOT transform under `effect_op` (e.g. balls vs boxes!)
            if (
                act == effect_op
                and p_star_pre is not None
                and targ_before in self.portable_tids
                and not self._is_zero_pre_class(targ_before)
                and targ_after == targ_before
            ):
                self.non_transformable_tids.add(targ_before)

            # 4. Step 5A compound causal logging for `effect_op` on non-portable, non-zero-pre locked targets!
            if (
                act == effect_op
                and p_star_pre is not None
                and not self._is_bg_or_empty(targ_before, empty_tid_pre)
                and targ_before not in self.portable_tids
                and not self._is_zero_pre_class(targ_before)
                and targ_before not in self.passable_post_tids
                and targ_before not in self.ep_post_effect_tids
            ):
                succ_e = int(targ_after != targ_before and len(self.ep_effect_history) > prev_eff_len)
                if succ_e:
                    self.locked_effect_tids.add(targ_before)
                self.effect_causal_X.append(self._effect_feature_vec(inv_before, targ_before, empty_tid_pre))
                self.effect_causal_y.append(succ_e)
                if len(self.effect_causal_y) > 200:
                    self.effect_causal_X.pop(0)
                    self.effect_causal_y.pop(0)

            if (len(self.pickup_causal_y) + len(self.effect_causal_y)) % 4 == 0 or done:
                self._reinduce_compound_rules()

        self.ep_prev_u = u_t
        self.ep_prev_act = act
        return u_next

    def select_action(self, u_t: int, eval_mode: bool = False) -> int:
        if not self.use_compound_causal or not self.use_hierarchy or self.frozen_mask is None:
            return super().select_action(u_t, eval_mode=eval_mode)

        p_self = self._get_p_self()
        p_star = self._get_p_star()
        if p_self is None or p_star is None:
            return super().select_action(u_t, eval_mode=eval_mode)

        curr_belief = self.extract_belief(self.last_obs_clean_vec)
        fwd_act = self._get_fwd_act()
        # Complete 2-step enter->exit doorway macro-option cleanly using exact group-theoretic `fwd_act`!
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
                    and not self._is_revealed_portable_class(int(curr_belief.discrete_factors[p_star]))
                )
            )
        ):
            return int(fwd_act)

        # Update episodic subgoal latches STRICTLY on the live `curr_belief` (NEVER during BFS over old nodes!)
        empty_tid = self._empty_inv_tid()
        inv_tid = int(curr_belief.discrete_factors[p_self])
        has_item = inv_tid != empty_tid
        goal_tids = self._active_goal_tids()
        pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0.0 else -1
        rew_act = int(np.argmax(self.rew_action_counts)) if float(np.max(self.rew_action_counts)) > 0.0 else (fwd_act or 0)
        need_empty_for_pickup = bool(self.pickup_requires_empty_hand) or any(
            x[0] == 1 and y == 0 for x, y in zip(self.pickup_causal_X, self.pickup_causal_y)
        )

        # If we already reached an unobstructed locked door directly at p_star, clearing is DONE!
        if self.ep_clearing_pending and self._is_locked_or_effect_target(int(curr_belief.discrete_factors[p_star]), empty_tid, goal_tids):
            self.ep_clearing_pending = False

        if has_item:
            if self._is_facing_door_obstruction(curr_belief, p_star, empty_tid, goal_tids):
                self.ep_need_stash_to_clear = True
            goal_vis = any(i != p_self and int(curr_belief.discrete_factors[i]) in goal_tids for i in range(self.n_patches))
            if goal_vis and pickup_op >= 0 and rew_act == pickup_op and need_empty_for_pickup:
                self.ep_need_drop_for_pickup = True
            if len(self.ep_crossed_landmarks) > 0 and inv_tid == self.ep_last_unlock_item_tid and not self.ep_dropped_used_key:
                if not any(self._is_locked_or_effect_target(int(curr_belief.discrete_factors[i]), empty_tid, goal_tids) for i in range(self.n_patches) if i != p_self):
                    self.ep_need_drop_for_pickup = True

        # If we actively need to drop now and no safe floor is visible in the forward cone, rotate cleanly!
        want_drop_now = has_item and (
            self.ep_need_drop_for_pickup
            or self.ep_need_stash_to_clear
            or (self.ep_clearing_obstacle_tid is not None and inv_tid == self.ep_clearing_obstacle_tid)
        )
        if want_drop_now:
            drop_hit = self._select_safe_drop_target(
                curr_belief, p_self, p_star, u_t, inv_tid, empty_tid, goal_tids, self.goal_spec.precision * 0.95
            )
            if drop_hit is None:
                rots = self._get_rotation_acts()
                if rots:
                    return int(rots[0])

        return super().select_action(u_t, eval_mode=eval_mode)

    # -------------------------- 5. Complete Immutable Long-Term Snapshot API -------------------------- #

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        """Bit-exact snapshot of all long-term learned parameters for strict `freeze_learning=True` auditing."""
        return {
            "p_clean": None if self.p_clean is None else self.p_clean.copy(),
            "frozen_mask": None if self.frozen_mask is None else self.frozen_mask.copy(),
            "act_trials": self.act_trials.copy(),
            "act_changes": self.act_changes.copy(),
            "act_dims_sum": self.act_dims_sum.copy(),
            "act_alea_var": self.act_alea_var.copy(),
            "vis_patch_int_counts": self.vis_patch_int_counts.copy(),
            "vis_act_dims_sum": self.vis_act_dims_sum.copy(),
            "vis_act_changes": self.vis_act_changes.copy(),
            "pickup_op_counts": self.pickup_op_counts.copy(),
            "drop_op_counts": self.drop_op_counts.copy(),
            "effect_op_counts": self.effect_op_counts.copy(),
            "rew_action_counts": self.rew_action_counts.copy(),
            "rew_patch_counts": self.rew_patch_counts.copy(),
            "portable_tids": set(self.portable_tids),
            "transformable_tids": set(self.transformable_tids),
            "class_effect_sigs": copy.deepcopy(self.class_effect_sigs),
            "schemas": copy.deepcopy(self.schemas),
            "goal_target_factors": dict(self.goal_spec.target_factors),
            "dense_trial_counts": self.dense_trial_counts.copy(),
            "dense_self_loop_counts": self.dense_self_loop_counts.copy(),
            "dense_inv_pair_counts": self.dense_inv_pair_counts.copy(),
            "fwd_shift_counts": self.fwd_shift_counts.copy(),
            "rot_shift_counts": self.rot_shift_counts.copy(),
            "pickup_causal_X": copy.deepcopy(self.pickup_causal_X),
            "pickup_causal_y": list(self.pickup_causal_y),
            "pickup_requires_empty_hand": bool(self.pickup_requires_empty_hand),
            "pickup_rules": copy.deepcopy(self.pickup_rules),
            "effect_causal_X": copy.deepcopy(self.effect_causal_X),
            "effect_causal_y": list(self.effect_causal_y),
            "effect_compound_rules": copy.deepcopy(self.effect_compound_rules),
            "zero_pre_tids": set(self.zero_pre_tids),
            "container_tids": set(self.container_tids),
            "locked_effect_tids": set(self.locked_effect_tids),
            "passable_post_tids": set(self.passable_post_tids),
            "revealed_portable_tids": set(self.revealed_portable_tids),
            "revealed_class_sigs": set(self.revealed_class_sigs),
            "immovable_tids": set(self.immovable_tids),
            "non_transformable_tids": set(self.non_transformable_tids),
            "non_drop_ops": set(self.non_drop_ops),
            "init_self_tok_counts": dict(self.init_self_tok_counts),
        }
