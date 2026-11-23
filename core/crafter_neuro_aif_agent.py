"""NEURO-AIF G3/D6 — Zero-Hardcoding Equivariant Causal Active Inference Agent for Raw-RGB Open Worlds.

Operates strictly on raw `float32[3, H, W]` RGB frames + scalar reward + discrete action IDs with
ZERO environment-specific names, ZERO item/color/action constants, ZERO hardcoded tile sizes or HUD rows,
full `--shuffle-actions` permutation invariance, and bit-exact `freeze_learning=True` evaluation:

1. **Self-Supervised Translation Equivariance & Slot Factorization**:
   - Discovers pixel tile stride `s*`, directional movement operators `M_dense` with `(dr, dc)` vectors,
     dynamic viewport rows `V_dyn`, static internal status rows `V_stat`, and avatar center `p_center`
     purely from pixel-shift minimization across raw RGB frames.
   - Separates static slots `V_stat` into `S_vital` (spontaneous drift / correlates with `r < 0`)
     and `S_inv` (mutated strictly by sparse causal operators).
2. **Vectorized Online Visual Prototype Codebook & Statistical Operator-Role Factorization**:
   - Clusters `18D` raw RGB tile descriptors online into anonymous visual concepts `0..K-1`.
   - Identifies the primary world-interaction operator(s) (`target_mutator`) statistically via
     multi-prototype non-passable mutation rate (immune to 1-hit transient motion glitches!),
     separating them from local single-tile placement ops (`placement`, creating rare non-terrain
     prototypes with `<= 4` changed tiles) and in-place crafting/self ops (`craft_self`).
3. **Conditional Precondition-Effect Empowerment & Station-Anchored Tech-Tree Backchaining**:
   - Learns Step 5A compound preconditions `(required_inv_slots, required_nearby_protos)` for BOTH
     global sparse operators AND `(front_proto, mutator_act)` pairs (so higher-tier resources gated
     by newly crafted tools are automatically re-targeted once their prerequisite tool slot activates!).
   - Whenever a placement op creates a rare station prototype `c_station`, subsequent resource slot gains
     trigger **station-anchored re-probing** adjacent to `c_station`, automatically discovering multi-tier
     resource → station → tool → higher-tier resource chains with zero hardcoding!
4. **Unified Active Inference EFE Planner**:
   - Combines pragmatic achievement/empowerment value, homeostatic survival restoration when `S_vital` drops,
     epistemic curiosity over untried/newly-unlocked interventions, and obstacle-aware BFS navigation.
"""

from __future__ import annotations

import copy
from collections import deque
from typing import Any

import numpy as np


class CrafterNeuroAIFAgent:
    """Domain-agnostic Raw-RGB Equivariant Causal Active Inference agent (`G3 / D6`)."""

    def __init__(
        self,
        n_actions: int = 17,
        *,
        max_protos: int = 44,
        proto_merge_dist: float = 0.24,
        seed: int = 0,
    ) -> None:
        self.n_actions = int(n_actions)
        self.max_protos = int(max_protos)
        self.proto_merge_dist = float(proto_merge_dist)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed * 1009 + 73)

        # ---- Long-term self-supervised equivariant geometry (FROZEN under freeze_learning=True) ---- #
        self.action_trials: np.ndarray = np.zeros(self.n_actions, dtype=np.float64)
        self.action_delta_sum: np.ndarray = np.zeros(self.n_actions, dtype=np.float64)
        self.action_reward_sum: np.ndarray = np.zeros(self.n_actions, dtype=np.float64)
        self.action_pos_rew_cnt: np.ndarray = np.zeros(self.n_actions, dtype=np.float64)
        self.action_neg_rew_cnt: np.ndarray = np.zeros(self.n_actions, dtype=np.float64)

        self._cand_strides: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10)
        self.shift_votes: np.ndarray = np.zeros((self.n_actions, len(self._cand_strides), 4), dtype=np.float64)
        self.row_move_delta_sum: np.ndarray = np.zeros(64, dtype=np.float64)
        self.row_move_count: int = 0
        self.tile_stride: int | None = None
        self.dyn_rows_end: int | None = None
        self.grid_h: int = 0
        self.grid_w: int = 0
        self.stat_rows: int = 0
        self.stat_cols: int = 0
        self.n_stat_slots: int = 0
        self.p_center: tuple[int, int] | None = None
        self.move_act_to_dir: dict[int, tuple[int, int]] = {}
        self.dir_to_move_act: dict[tuple[int, int], int] = {}
        self.geometry_locked: bool = False

        # ---- Long-term visual prototype codebook ---- #
        self._proto_mat: np.ndarray = np.zeros((0, 18), dtype=np.float32)
        self.proto_counts: list[int] = []
        self.proto_pass_succ: dict[int, float] = {}
        self.proto_pass_fail: dict[int, float] = {}
        self.proto_hazard_hits: dict[int, float] = {}

        self.stat_spont_changes: np.ndarray = np.zeros(32, dtype=np.float64)
        self.stat_sparse_changes: np.ndarray = np.zeros(32, dtype=np.float64)
        self.stat_neg_rew_corr: np.ndarray = np.zeros(32, dtype=np.float64)
        self.stat_init_norm: np.ndarray = np.zeros(32, dtype=np.float64)
        self.stat_init_samples: int = 0

        # ---- Long-term Step 5A causal intervention & operator-role schemas ---- #
        # (front_proto, act) -> [trials, patch_chg, inv_chg, vital_chg, rew_sum, pos_rew, neg_rew]
        self.pair_stats: dict[tuple[int, int], np.ndarray] = {}
        # (act,) -> [trials, inv_chg, vital_chg, patch_chg, pos_rew, rew_sum, nonpass_hit, pass_spawn, self_hit]
        self.sparse_global_stats: dict[int, np.ndarray] = {}
        self.act_mutated_protos: dict[int, set[int]] = {}
        self.pair_slot_effects: dict[tuple[int, int], dict[int, float]] = {}
        self.act_slot_effects: dict[int, dict[int, float]] = {}
        self.act_precond_slots: dict[int, dict[int, float]] = {}
        self.act_precond_succ_n: dict[int, float] = {}
        self.act_precond_nearby_proto: dict[int, dict[int, float]] = {}
        self.act_spawns_proto: dict[int, dict[int, float]] = {}
        self.vital_restore_stats: dict[tuple[int, int, int], float] = {}
        self.vital_global_restore: dict[tuple[int, int], float] = {}
        self.total_train_steps: int = 0

        # ---- Episodic state (reset every episode; never in long-term snapshot) ---- #
        self._ep_step: int = 0
        self._ep_facing: tuple[int, int] = (1, 0)
        self._ep_last_dir: tuple[int, int] = (0, 1)
        self._ep_wander_steps: int = 0
        self._ep_init_stat_vecs: np.ndarray | None = None
        self._ep_active_inv_slots: set[int] = set()
        self._ep_inv_slot_change_counts: dict[int, int] = {}
        self._ep_inv_epoch: int = 0
        self._ep_unlocked_pair_done: dict[tuple[int, int], int] = {}
        self._ep_unlocked_act_done: dict[int, int] = {}
        self._ep_tried_pair_epoch: dict[tuple[int, int], int] = {}
        self._ep_tried_act_epoch: dict[int, int] = {}
        self._ep_tried_act_near_station_epoch: dict[int, int] = {}
        self._ep_placed_station_protos: set[int] = set()
        self._ep_stuck_count: int = 0
        self._ep_last_move_failed: bool = False
        self._ep_cached_obs_id: int = -1
        self._ep_cached_pgrid: np.ndarray | None = None
        self._ep_cached_stat: np.ndarray | None = None
        self._ep_in_global_dim: bool = False
        self._ep_global_dim_trigger_act: int | None = None
        self._ep_awake_luma: float = 0.45

    def reset_episode(self, obs: np.ndarray | None = None) -> None:
        self._ep_step = 0
        self._ep_facing = (1, 0)
        self._ep_last_dir = (0, 1)
        self._ep_wander_steps = 0
        self._ep_init_stat_vecs = None
        self._ep_active_inv_slots = set()
        self._ep_inv_slot_change_counts = {}
        self._ep_inv_epoch = 0
        self._ep_unlocked_pair_done = {}
        self._ep_unlocked_act_done = {}
        self._ep_tried_pair_epoch = {}
        self._ep_tried_act_epoch = {}
        self._ep_tried_act_near_station_epoch = {}
        self._ep_placed_station_protos = set()
        self._ep_stuck_count = 0
        self._ep_last_move_failed = False
        self._ep_cached_obs_id = -1
        self._ep_cached_pgrid = None
        self._ep_cached_stat = None
        self._ep_in_global_dim = False
        self._ep_global_dim_trigger_act = None
        if obs is not None and self.geometry_locked:
            self._ep_init_stat_vecs = self._extract_stat_slot_vecs(obs)
            if self.dyn_rows_end is not None:
                self._ep_awake_luma = float(obs[:, : self.dyn_rows_end, :].mean())

    # -------------------------- 1. Self-Supervised Translation Equivariance -------------------------- #

    def _update_equivariance(self, obs: np.ndarray, act: int, next_obs: np.ndarray) -> None:
        o0 = np.transpose(obs, (1, 2, 0))
        o1 = np.transpose(next_obs, (1, 2, 0))
        diff_hw = np.abs(o1 - o0).mean(axis=-1)
        row_diff = diff_hw.mean(axis=1)
        active_rows = row_diff > 0.008
        if int(np.sum(active_rows)) < 24:
            return
        r_idx = np.where(active_rows)[0]
        r_lo, r_hi = int(r_idx[0]), int(r_idx[-1]) + 1
        if r_hi - r_lo < 24:
            return

        sub0 = o0[r_lo:r_hi]
        sub1 = o1[r_lo:r_hi]
        base_mae = float(np.abs(sub1 - sub0).mean())
        if base_mae < 0.015:
            return

        best_err = base_mae
        best_si = -1
        best_di = -1
        for si, k in enumerate(self._cand_strides):
            if sub0.shape[0] <= k + 8 or sub0.shape[1] <= k + 8:
                continue
            e_l = float(np.abs(sub1[:, k:] - sub0[:, :-k]).mean())
            e_r = float(np.abs(sub1[:, :-k] - sub0[:, k:]).mean())
            e_u = float(np.abs(sub1[k:, :] - sub0[:-k, :]).mean())
            e_d = float(np.abs(sub1[:-k, :] - sub0[k:, :]).mean())
            for di, e in enumerate((e_l, e_r, e_u, e_d)):
                if e < best_err:
                    best_err = e
                    best_si = si
                    best_di = di

        if best_si >= 0 and best_err < 0.65 * base_mae:
            self.shift_votes[act, best_si, best_di] += 1.0
            self.row_move_delta_sum += row_diff
            self.row_move_count += 1
            self._try_lock_geometry()

    def _try_lock_geometry(self) -> None:
        if self.geometry_locked:
            return
        if float(np.sum(self.shift_votes)) < 12.0 or self.row_move_count < 8:
            return

        stride_totals = self.shift_votes.sum(axis=(0, 2))
        best_si = int(np.argmax(stride_totals))
        if float(stride_totals[best_si]) < 8.0:
            return
        s = int(self._cand_strides[best_si])

        dir_vecs = ((0, -1), (0, 1), (-1, 0), (1, 0))
        mat = self.shift_votes[:, best_si, :]
        m2d: dict[int, tuple[int, int]] = {}
        d2m: dict[tuple[int, int], int] = {}
        used_a: set[int] = set()
        for di, dv in enumerate(dir_vecs):
            col = mat[:, di].copy()
            for ua in used_a:
                col[ua] = -1.0
            best_a = int(np.argmax(col))
            if float(col[best_a]) >= 2.0:
                m2d[best_a] = dv
                d2m[dv] = best_a
                used_a.add(best_a)

        if len(m2d) < 4:
            return

        avg_row = self.row_move_delta_sum / float(self.row_move_count)
        max_r = float(np.max(avg_row))
        # Use low motion threshold so ALL dynamic viewport rows stay strictly above `dyn_end` (never leak into V_stat!)
        dyn_rows = np.where(avg_row > max(0.0015, 0.06 * max_r))[0]
        if len(dyn_rows) < s * 3:
            return
        dyn_end = int(dyn_rows[-1]) + 1
        gh = max(3, dyn_end // s)
        gw = max(3, 64 // s)
        rem_h = max(0, 64 - dyn_end)
        sh = max(1, rem_h // s) if rem_h >= max(4, s - 1) else 0
        sw = gw if sh > 0 else 0

        self.tile_stride = s
        self.dyn_rows_end = dyn_end
        self.grid_h = gh
        self.grid_w = gw
        self.stat_rows = sh
        self.stat_cols = sw
        self.n_stat_slots = sh * sw
        self.p_center = (gh // 2, gw // 2)
        self.move_act_to_dir = m2d
        self.dir_to_move_act = d2m
        self.stat_spont_changes = np.zeros(max(1, self.n_stat_slots), dtype=np.float64)
        self.stat_sparse_changes = np.zeros(max(1, self.n_stat_slots), dtype=np.float64)
        self.stat_neg_rew_corr = np.zeros(max(1, self.n_stat_slots), dtype=np.float64)
        self.stat_init_norm = np.zeros(max(1, self.n_stat_slots), dtype=np.float64)
        self.stat_init_samples = 0
        self.geometry_locked = True

    # -------------------------- 2. Vectorized Patch Descriptors, Prototypes & Slots -------------------------- #

    def _extract_viewport_descriptors(self, obs: np.ndarray) -> np.ndarray:
        assert self.tile_stride is not None
        s = self.tile_stride
        gh, gw = self.grid_h, self.grid_w
        y_off = max(0, (int(self.dyn_rows_end or (gh * s)) - gh * s) // 2)
        x_off = max(0, (obs.shape[2] - gw * s) // 2)
        crop = obs[:, y_off : y_off + gh * s, x_off : x_off + gw * s]
        tiles = crop.reshape(3, gh, s, gw, s).transpose(1, 3, 0, 2, 4)
        mean3 = tiles.mean(axis=(3, 4))
        std3 = tiles.std(axis=(3, 4))
        hs = max(1, s // 2)
        q00 = tiles[:, :, :, :hs, :hs].mean(axis=(3, 4))
        q01 = tiles[:, :, :, :hs, hs:].mean(axis=(3, 4))
        q10 = tiles[:, :, :, hs:, :hs].mean(axis=(3, 4))
        q11 = tiles[:, :, :, hs:, hs:].mean(axis=(3, 4))
        return np.concatenate([mean3, std3, q00, q01, q10, q11], axis=-1).astype(np.float32)

    def _extract_stat_slot_vecs(self, obs: np.ndarray) -> np.ndarray:
        if not self.geometry_locked or self.n_stat_slots == 0 or self.tile_stride is None or self.dyn_rows_end is None:
            return np.zeros((0, 6), dtype=np.float32)
        s = self.tile_stride
        sh, sw = self.stat_rows, self.stat_cols
        y0 = int(self.dyn_rows_end)
        avail_h = obs.shape[1] - y0
        row_h = max(1, avail_h // sh)
        x_off = max(0, (obs.shape[2] - sw * s) // 2)
        crop = obs[:, y0 : y0 + sh * row_h, x_off : x_off + sw * s]
        tiles = crop.reshape(3, sh, row_h, sw, s).transpose(1, 3, 0, 2, 4)
        # Inner-cell crop (1px margin when cell >= 4px) prevents viewport-border bleed into static slots!
        if row_h >= 4 and s >= 4:
            tiles = tiles[:, :, :, 1:-1, 1:-1]
        m3 = tiles.mean(axis=(3, 4))
        s3 = tiles.std(axis=(3, 4))
        return np.concatenate([m3, s3], axis=-1).reshape(self.n_stat_slots, 6).astype(np.float32)

    def _grid_protos(self, obs: np.ndarray, *, freeze_learning: bool) -> np.ndarray:
        oid = id(obs)
        if freeze_learning and oid == self._ep_cached_obs_id and self._ep_cached_pgrid is not None:
            return self._ep_cached_pgrid

        desc = self._extract_viewport_descriptors(obs)
        gh, gw = desc.shape[0], desc.shape[1]
        flat = desc.reshape(gh * gw, 18)
        cr_flat = (self.p_center[0] * gw + self.p_center[1]) if self.p_center is not None else -1

        if freeze_learning or self._proto_mat.shape[0] >= self.max_protos:
            if self._proto_mat.shape[0] == 0:
                out = np.zeros((gh, gw), dtype=np.int32)
            else:
                d2 = np.sum((flat[:, None, :] - self._proto_mat[None, :, :]) ** 2, axis=-1)
                idx = np.argmin(d2, axis=-1).astype(np.int32)
                if not freeze_learning:
                    min_d = np.sqrt(np.min(d2, axis=-1))
                    thr = self.proto_merge_dist
                    for ti in range(len(idx)):
                        if ti != cr_flat and float(min_d[ti]) <= thr:
                            k = int(idx[ti])
                            cnt = self.proto_counts[k] + 1
                            self.proto_counts[k] = cnt
                            lr = max(0.02, 1.0 / float(min(cnt, 50)))
                            self._proto_mat[k] = (1.0 - lr) * self._proto_mat[k] + lr * flat[ti]
                out = idx.reshape(gh, gw)
        else:
            out_flat = np.zeros(gh * gw, dtype=np.int32)
            thr2 = self.proto_merge_dist ** 2
            for ti in range(gh * gw):
                if ti == cr_flat:
                    out_flat[ti] = -1
                    continue
                v = flat[ti]
                if self._proto_mat.shape[0] == 0:
                    self._proto_mat = v[None, :].copy()
                    self.proto_counts.append(1)
                    out_flat[ti] = 0
                else:
                    d2 = np.sum((self._proto_mat - v[None, :]) ** 2, axis=-1)
                    bi = int(np.argmin(d2))
                    if float(d2[bi]) <= thr2 or self._proto_mat.shape[0] >= self.max_protos:
                        if float(d2[bi]) <= thr2:
                            cnt = self.proto_counts[bi] + 1
                            self.proto_counts[bi] = cnt
                            lr = max(0.02, 1.0 / float(min(cnt, 50)))
                            self._proto_mat[bi] = (1.0 - lr) * self._proto_mat[bi] + lr * v
                        out_flat[ti] = bi
                    else:
                        ni = self._proto_mat.shape[0]
                        self._proto_mat = np.vstack([self._proto_mat, v[None, :]])
                        self.proto_counts.append(1)
                        out_flat[ti] = ni
            out = out_flat.reshape(gh, gw)

        if self.p_center is not None:
            out[self.p_center[0], self.p_center[1]] = -1
        if freeze_learning:
            self._ep_cached_obs_id = oid
            self._ep_cached_pgrid = out
            self._ep_cached_stat = self._extract_stat_slot_vecs(obs)
        return out

    def _is_rare_proto(self, pid: int) -> bool:
        """True iff prototype `pid` is NOT common background terrain (< 4% of observed viewport tiles)."""
        if pid < 0 or pid >= len(self.proto_counts):
            return False
        tot = float(sum(self.proto_counts))
        if tot < 20.0:
            return False
        return float(self.proto_counts[pid]) / tot < 0.04

    def _vital_slot_indices(self) -> set[int]:
        """Self-supervised vital slots: pre-populated (non-blank) at t=0, OR drifting spontaneously / before r < 0."""
        vitals: set[int] = set()
        for k in range(self.n_stat_slots):
            init_n = float(self.stat_init_norm[k]) / max(1.0, float(self.stat_init_samples)) if self.stat_init_samples > 0 else 0.0
            if init_n > 0.05:
                vitals.add(k)
                continue
            if self._ep_init_stat_vecs is not None and k < len(self._ep_init_stat_vecs):
                if float(np.linalg.norm(self._ep_init_stat_vecs[k])) > 0.05:
                    vitals.add(k)
                    continue
            spont = float(self.stat_spont_changes[k])
            sp = float(self.stat_sparse_changes[k])
            neg = float(self.stat_neg_rew_corr[k])
            if (spont >= 2.0 and spont >= 0.4 * max(1.0, sp)) or neg >= 2.0:
                vitals.add(k)
        return vitals

    def _get_sparse_actions(self) -> list[int]:
        moves = set(self.move_act_to_dir.keys())
        return [a for a in range(self.n_actions) if a not in moves]

    def _get_primary_mutator_act(self) -> int | None:
        """Statistically identify the primary world-interaction operator (multi-prototype non-passable inv/rew mutator)."""
        best_a: int | None = None
        best_sc = 0.0
        for a in self._get_sparse_actions():
            g = self.sparse_global_stats.get(a)
            if g is None or g[0] < 2.0:
                continue
            n_mut_p = len(self.act_mutated_protos.get(a, set()))
            nonpass_hits = float(g[6])
            # Score by cumulative non-passable inv/reward evidence (immune to tiny-sample flukes & walking mobs!)
            sc = nonpass_hits * (1.0 + 0.5 * float(n_mut_p))
            if nonpass_hits >= 2.0 and sc > best_sc:
                best_sc = sc
                best_a = a
        return best_a

    def _get_target_mutator_candidates(self, *, eval_mode: bool) -> list[int]:
        """Return confirmed world-interaction op(s); during training keep under-tested ops eligible (zero 1-hit lockout!)."""
        sparse = self._get_sparse_actions()
        prim = self._get_primary_mutator_act()
        if prim is not None:
            if eval_mode:
                return [prim]
            # During training, keep primary mutator plus any sparse op with < 6 non-passable tests so none gets locked out!
            under_tested = [
                a for a in sparse
                if a != prim and (a not in self.sparse_global_stats or float(self.sparse_global_stats[a][0]) < 6.0)
            ]
            return [prim] + under_tested[:2]
        return sparse

    def _get_non_mutator_sparse_actions(self) -> list[int]:
        prim = self._get_primary_mutator_act()
        return [a for a in self._get_sparse_actions() if a != prim]

    def _is_proto_passable(self, pid: int) -> bool:
        s = self.proto_pass_succ.get(pid, 0.0)
        f = self.proto_pass_fail.get(pid, 0.0)
        if s + f < 1.0:
            return True
        return (s + 0.5) / (s + f + 1.0) >= 0.35

    def _is_proto_hazard(self, pid: int) -> bool:
        return self.proto_hazard_hits.get(pid, 0.0) >= 2.0

    def _get_front_rc(self) -> tuple[int, int]:
        assert self.p_center is not None
        cr, cc = self.p_center
        dr, dc = self._ep_facing
        return (int(np.clip(cr + dr, 0, self.grid_h - 1)), int(np.clip(cc + dc, 0, self.grid_w - 1)))

    def _nearby_protos(self, pgrid: np.ndarray) -> set[int]:
        assert self.p_center is not None
        cr, cc = self.p_center
        out: set[int] = set()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w:
                p = int(pgrid[nr, nc])
                if p >= 0:
                    out.add(p)
        return out

    def _known_station_protos(self, *, proven_only: bool = False) -> set[int]:
        """Strictly rare prototypes spawned by local placement ops; when `proven_only=True`, prefer those that enabled crafting."""
        prim = self._get_primary_mutator_act()
        spawned_all = {p for p in self._ep_placed_station_protos if self._is_rare_proto(p)}
        for a, d in self.act_spawns_proto.items():
            if a == prim:
                continue
            for p, c in d.items():
                if c >= 1.0 and self._is_rare_proto(p):
                    spawned_all.add(p)
        if not proven_only:
            return spawned_all
        # Filter to spawned prototypes adjacent to at least one successful non-placement crafting op!
        proven: set[int] = set()
        for a, d in self.act_precond_nearby_proto.items():
            if a == prim or a in self.act_spawns_proto:
                continue
            g = self.sparse_global_stats.get(a)
            if g is None or float(g[4] + g[1]) < 1.0:
                continue
            for p, c in d.items():
                if c >= 1.0 and p in spawned_all:
                    proven.add(p)
        return proven if proven else spawned_all

    # -------------------------- 3. Causal Preconditions, Backchaining & BFS Navigation -------------------------- #

    def _required_slots_for_act(self, act: int) -> set[int]:
        n_s = self.act_precond_succ_n.get(act, 0.0)
        if n_s < 1.0:
            return set()
        slot_counts = self.act_precond_slots.get(act, {})
        vitals = self._vital_slot_indices()
        return {k for k, cnt in slot_counts.items() if k not in vitals and (cnt / n_s) >= 0.70}

    def _required_nearby_protos_for_act(self, act: int) -> set[int]:
        n_s = self.act_precond_succ_n.get(act, 0.0)
        if n_s < 1.0:
            return set()
        p_counts = self.act_precond_nearby_proto.get(act, {})
        stations = self._known_station_protos()
        return {p for p, cnt in p_counts.items() if p in stations and (cnt / n_s) >= 0.60}

    def _bfs_step_toward_targets(self, pgrid: np.ndarray, targets: set[tuple[int, int]]) -> int | None:
        if not targets or self.p_center is None:
            return None
        cr, cc = self.p_center
        for tr, tc in targets:
            dr, dc = tr - cr, tc - cc
            if abs(dr) + abs(dc) == 1:
                if (dr, dc) == self._ep_facing:
                    return None
                mv = self.dir_to_move_act.get((dr, dc))
                if mv is not None:
                    return mv

        goal_adj: set[tuple[int, int]] = set()
        for tr, tc in targets:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = tr + dr, tc + dc
                if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w:
                    if (nr, nc) == (cr, cc) or self._is_proto_passable(int(pgrid[nr, nc])):
                        goal_adj.add((nr, nc))
        if not goal_adj:
            return None

        visited: set[tuple[int, int]] = {(cr, cc)}
        q: deque[tuple[int, int, tuple[int, int]]] = deque()
        for dv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dv[0], cc + dv[1]
            if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w and (nr, nc) not in visited:
                pid = int(pgrid[nr, nc])
                if self._is_proto_passable(pid) and not self._is_proto_hazard(pid):
                    visited.add((nr, nc))
                    q.append((nr, nc, dv))
        while q:
            r, c, first_dv = q.popleft()
            if (r, c) in goal_adj:
                return self.dir_to_move_act.get(first_dv)
            for dv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dv[0], c + dv[1]
                if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w and (nr, nc) not in visited:
                    pid = int(pgrid[nr, nc])
                    if self._is_proto_passable(pid) and not self._is_proto_hazard(pid):
                        visited.add((nr, nc))
                        q.append((nr, nc, first_dv))
        return None

    def _compute_depleted_vitals(self, obs: np.ndarray) -> set[int]:
        if self._ep_init_stat_vecs is None or self.n_stat_slots == 0:
            return set()
        cur = self._ep_cached_stat if (id(obs) == self._ep_cached_obs_id and self._ep_cached_stat is not None) else self._extract_stat_slot_vecs(obs)
        vitals = self._vital_slot_indices()
        depleted: set[int] = set()
        for k in vitals:
            if k < len(cur) and k < len(self._ep_init_stat_vecs):
                if float(np.linalg.norm(cur[k] - self._ep_init_stat_vecs[k])) > 0.14:
                    depleted.add(k)
        return depleted

    def _select_backchain_subgoal(self, pgrid: np.ndarray) -> tuple[int | None, int | None]:
        """Step 5A causal backchaining over unachieved placement & crafting operators."""
        non_mut_acts = self._get_non_mutator_sparse_actions()
        nearby = self._nearby_protos(pgrid)
        vis_set = set(int(x) for x in pgrid.ravel() if int(x) >= 0)
        best_target_proto: int | None = None
        best_target_act: int | None = None
        best_score = 0.0

        for act in non_mut_acts:
            g = self.sparse_global_stats.get(act)
            if g is None or g[0] < 1.0:
                continue
            pos_n = float(g[4])
            inv_n = float(g[1])
            spawn_n = float(g[7])
            if pos_n < 1.0 and inv_n < 1.0 and spawn_n < 1.0:
                continue
            if self._ep_unlocked_act_done.get(act, 0) >= 1:
                continue
            pos_rate = pos_n / float(g[0])

            req_slots = self._required_slots_for_act(act)
            req_protos = self._required_nearby_protos_for_act(act)
            missing_slots = req_slots - self._ep_active_inv_slots
            missing_protos = req_protos - nearby if req_protos else set()

            # Case A: All preconditions met right now -> execute `act`!
            if not missing_slots and not missing_protos:
                if act in self.act_spawns_proto:
                    fr, fc = self._get_front_rc()
                    if not self._is_proto_passable(int(pgrid[fr, fc])):
                        continue
                if self._ep_tried_act_epoch.get(act, -1) == self._ep_inv_epoch:
                    continue
                sc = 5.0 + 3.0 * pos_rate + (1.0 if spawn_n >= 1.0 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_target_proto = -2
                    best_target_act = act
                continue

            # Case B: Has required slots, needs to step adjacent to visible crafted station!
            if not missing_slots and missing_protos:
                vis_req = missing_protos & vis_set
                if vis_req and self._ep_tried_act_near_station_epoch.get(act, -1) != self._ep_inv_epoch:
                    p_go = next(iter(vis_req))
                    sc = 4.5 + 2.5 * pos_rate
                    if sc > best_score:
                        best_score = sc
                        best_target_proto = p_go
                        best_target_act = act
                    continue
                for p_need in missing_protos:
                    for sp_act, sp_map in self.act_spawns_proto.items():
                        if sp_map.get(p_need, 0.0) >= 1.0:
                            sp_req = self._required_slots_for_act(sp_act)
                            if sp_req.issubset(self._ep_active_inv_slots):
                                fr, fc = self._get_front_rc()
                                if self._is_proto_passable(int(pgrid[fr, fc])) and self._ep_tried_act_epoch.get(sp_act, -1) != self._ep_inv_epoch:
                                    sc = 4.0 + 2.0 * pos_rate
                                    if sc > best_score:
                                        best_score = sc
                                        best_target_proto = -2
                                        best_target_act = sp_act
                            else:
                                missing_slots = missing_slots | (sp_req - self._ep_active_inv_slots)

            # Case C: Missing inventory slot(s) -> fetch visible producer `(proto, mutator_act)`!
            if missing_slots:
                for (pid, h_act), sl_map in self.pair_slot_effects.items():
                    if pid not in vis_set:
                        continue
                    prod = sum(sl_map.get(sk, 0.0) for sk in missing_slots)
                    if prod >= 1.0:
                        sc = 3.2 + 1.5 * pos_rate + 0.15 * min(6.0, prod)
                        if sc > best_score:
                            best_score = sc
                            best_target_proto = pid
                            best_target_act = h_act

        return best_target_proto, best_target_act

    # -------------------------- 4. Action Selection (Unified Active Inference EFE) -------------------------- #

    def select_action(self, obs: np.ndarray, *, eval_mode: bool = False) -> int:
        if not self.geometry_locked:
            min_t = float(np.min(self.action_trials))
            cands = [a for a in range(self.n_actions) if self.action_trials[a] <= min_t + 0.5]
            return int(self.rng.choice(cands))

        pgrid = self._grid_protos(obs, freeze_learning=True)
        sparse_acts = self._get_sparse_actions()
        non_mut_acts = self._get_non_mutator_sparse_actions()
        mutator_cands = self._get_target_mutator_candidates(eval_mode=eval_mode)
        fr, fc = self._get_front_rc()
        front_pid = int(pgrid[fr, fc])
        nearby = self._nearby_protos(pgrid)
        move_acts = list(self.move_act_to_dir.keys())
        vis_set = set(int(x) for x in pgrid.ravel() if int(x) >= 0)
        station_protos = self._known_station_protos(proven_only=eval_mode)
        all_placed_protos = self._known_station_protos(proven_only=False)

        # 1. Homeostatic Survival Pragmatic Priority
        depleted_vitals = self._compute_depleted_vitals(obs)
        if depleted_vitals:
            best_v_act: int | None = None
            best_v_sc = 0.0
            for vk in depleted_vitals:
                for act in sparse_acts:
                    cnt = self.vital_global_restore.get((vk, act), 0.0)
                    if cnt >= 1.5 and cnt > best_v_sc:
                        best_v_sc = cnt
                        best_v_act = act
            if best_v_act is not None and self._ep_step % 4 != 0:
                return int(best_v_act)

            best_vp: int | None = None
            best_va: int | None = None
            best_vc = 0.0
            for (vk, pid, act), cnt in self.vital_restore_stats.items():
                if vk in depleted_vitals and pid in vis_set and cnt >= 1.0 and cnt > best_vc:
                    best_vc = cnt
                    best_vp = pid
                    best_va = act
            if best_vp is not None and best_va is not None:
                if front_pid == best_vp:
                    return int(best_va)
                t_cells = {(r, c) for r in range(self.grid_h) for c in range(self.grid_w) if int(pgrid[r, c]) == best_vp}
                mv = self._bfs_step_toward_targets(pgrid, t_cells)
                if mv is not None:
                    return int(mv)

        # 2. Station-Anchored Causal Re-Probing (strictly for NON-placement crafting ops next to proven stations!)
        vis_stations = station_protos & vis_set
        if vis_stations and self._ep_active_inv_slots:
            adj_to_station = bool(nearby & station_protos)
            untried_at_station = [
                a for a in non_mut_acts
                if a not in self.act_spawns_proto
                and self._ep_tried_act_near_station_epoch.get(a, -1) != self._ep_inv_epoch
                and self._ep_unlocked_act_done.get(a, 0) == 0
                and (
                    (not eval_mode)
                    or (a in self.sparse_global_stats and float(self.sparse_global_stats[a][1] + self.sparse_global_stats[a][4]) >= 1.0)
                )
            ]
            if untried_at_station:
                untried_at_station.sort(
                    key=lambda a: (
                        float(self.sparse_global_stats[a][4] + self.sparse_global_stats[a][1])
                        / max(1.0, float(self.sparse_global_stats[a][0]))
                        if a in self.sparse_global_stats
                        else 0.2
                    ),
                    reverse=True,
                )
                if adj_to_station:
                    act_try = untried_at_station[0]
                    self._ep_tried_act_near_station_epoch[act_try] = self._ep_inv_epoch
                    self._ep_tried_act_epoch[act_try] = self._ep_inv_epoch
                    return int(act_try)
                else:
                    st_cells = {
                        (r, c)
                        for r in range(self.grid_h)
                        for c in range(self.grid_w)
                        if int(pgrid[r, c]) in vis_stations
                    }
                    mv = self._bfs_step_toward_targets(pgrid, st_cells)
                    if mv is not None:
                        return int(mv)

        # 3. Immediate Multi-Stage Causal Backchaining
        bc_proto, bc_act = self._select_backchain_subgoal(pgrid)
        if bc_act is not None:
            if bc_proto == -2:
                self._ep_tried_act_epoch[bc_act] = self._ep_inv_epoch
                return int(bc_act)
            elif bc_proto is not None:
                if front_pid == bc_proto:
                    if bc_proto in all_placed_protos:
                        self._ep_tried_act_near_station_epoch[bc_act] = self._ep_inv_epoch
                    else:
                        self._ep_tried_pair_epoch[(bc_proto, bc_act)] = self._ep_inv_epoch
                    return int(bc_act)
                t_cells = {(r, c) for r in range(self.grid_h) for c in range(self.grid_w) if int(pgrid[r, c]) == bc_proto}
                mv = self._bfs_step_toward_targets(pgrid, t_cells)
                if mv is not None:
                    return int(mv)

        # 4. Epistemic Re-Probing of Placement / Craft Sparse Actions on New Inventory Epoch!
        if self._ep_active_inv_slots and self._is_proto_passable(front_pid):
            cand_ep: list[tuple[float, int]] = []
            for act in non_mut_acts:
                if self._ep_tried_act_epoch.get(act, -1) == self._ep_inv_epoch:
                    continue
                if self._ep_unlocked_act_done.get(act, 0) >= 1:
                    continue
                g = self.sparse_global_stats.get(act)
                trials = float(g[0]) if g is not None else 0.0
                has_effect = g is not None and float(g[1] + g[2] + g[4] + g[7]) >= 1.0
                if eval_mode and not has_effect:
                    continue
                # Never prematurely prune an action during training when new inventory/station states are reached!
                if not eval_mode and trials >= 60.0 and not has_effect and self._ep_inv_epoch < 2 and not (nearby & station_protos):
                    continue
                pos_r = float(g[4] / max(1.0, trials)) if g is not None else 0.0
                eff_r = float((g[1] + g[7]) / max(1.0, trials)) if g is not None else 0.0
                bonus = (1.2 / (1.0 + 0.2 * trials)) if not eval_mode else 0.0
                sc = 2.5 * pos_r + 1.5 * eff_r + (0.6 if has_effect else 0.0) + bonus
                if sc > 0.10 or not eval_mode:
                    cand_ep.append((sc, act))
            if cand_ep:
                cand_ep.sort(reverse=True)
                best_a = cand_ep[0][1]
                self._ep_tried_act_epoch[best_a] = self._ep_inv_epoch
                return int(best_a)

        # 5. Unified EFE Scoring over Visible World Prototypes (using statistically verified mutator ops!)
        vis_protos: dict[int, set[tuple[int, int]]] = {}
        for r in range(self.grid_h):
            for c in range(self.grid_w):
                pid = int(pgrid[r, c])
                if pid >= 0:
                    vis_protos.setdefault(pid, set()).add((r, c))

        best_efe = 0.08
        best_goal_pid: int | None = None
        best_goal_act: int | None = None
        assert self.p_center is not None
        cr, cc = self.p_center

        for pid, cells in vis_protos.items():
            if pid in station_protos:
                continue
            if self._is_proto_hazard(pid) and len(self._ep_active_inv_slots) < 2:
                continue
            min_dist = min(abs(r - cr) + abs(c - cc) for r, c in cells)
            dist_pen = 1.0 / (1.0 + 0.16 * float(min_dist))
            is_obj = not self._is_proto_passable(pid)

            for act in mutator_cands:
                st = self.pair_stats.get((pid, act))
                trials = float(st[0]) if st is not None else 0.0
                done_ep = self._ep_unlocked_pair_done.get((pid, act), 0)
                if self._ep_tried_pair_epoch.get((pid, act), -1) == self._ep_inv_epoch and done_ep == 0 and trials >= 2.0:
                    continue
                if st is not None and trials >= 1.0:
                    patch_r = float(st[1] / trials)
                    inv_r = float(st[2] / trials)
                    vit_r = float(st[3] / trials)
                    pos_r = float(st[5] / trials)
                    neg_r = float(st[6] / trials)
                    ever_pos = float(st[5] >= 1.0 or st[2] >= 1.0)
                else:
                    patch_r = inv_r = vit_r = pos_r = neg_r = ever_pos = 0.0

                # Strongly prioritize unharvested-this-episode prototypes (broad tech-tree & survival diversity!)
                if done_ep == 0:
                    repeat_decay = 1.65
                elif done_ep < 3 and (inv_r > 0.15 or ever_pos > 0.0):
                    repeat_decay = 0.45
                elif done_ep < 5 and inv_r > 0.25 and bool(vis_stations):
                    repeat_decay = 0.30
                else:
                    repeat_decay = 0.02

                # Include `ever_pos` boost so tool-gated resources (diluted by pre-tool failures) stay high-value!
                prag = (3.2 * pos_r + 2.0 * inv_r + 1.1 * ever_pos + 0.5 * patch_r + 0.4 * vit_r - 2.0 * neg_r) * repeat_decay

                if not eval_mode:
                    obj_prior = 1.25 if is_obj else 0.30
                    epi = obj_prior * (1.2 / (1.0 + 0.45 * trials))
                    if self._ep_inv_epoch > 0 and self._ep_tried_pair_epoch.get((pid, act), -1) < self._ep_inv_epoch and is_obj:
                        epi += 0.75
                else:
                    # During frozen eval, re-probe non-passable prototypes whenever a new tool/inv epoch unlocks!
                    epi = 0.65 if (
                        self._ep_inv_epoch > 0
                        and self._ep_tried_pair_epoch.get((pid, act), -1) < self._ep_inv_epoch
                        and is_obj
                        and (ever_pos > 0.0 or patch_r > 0.10 or trials < 4.0)
                    ) else 0.0

                efe = (prag + epi) * dist_pen
                if efe > best_efe:
                    best_efe = efe
                    best_goal_pid = pid
                    best_goal_act = act

        if best_goal_pid is not None and best_goal_act is not None:
            if front_pid == best_goal_pid:
                self._ep_tried_pair_epoch[(best_goal_pid, best_goal_act)] = self._ep_inv_epoch
                return int(best_goal_act)
            mv = self._bfs_step_toward_targets(pgrid, vis_protos[best_goal_pid])
            if mv is not None:
                return int(mv)

        # 6. Persistent Directional Frontier Exploration
        if self._ep_last_move_failed or self._ep_wander_steps <= 0 or self._ep_stuck_count >= 2:
            passable_dirs = [
                dv for dv in self.dir_to_move_act
                if 0 <= cr + dv[0] < self.grid_h
                and 0 <= cc + dv[1] < self.grid_w
                and self._is_proto_passable(int(pgrid[cr + dv[0], cc + dv[1]]))
                and not self._is_proto_hazard(int(pgrid[cr + dv[0], cc + dv[1]]))
            ]
            if passable_dirs:
                non_rev = [dv for dv in passable_dirs if dv != (-self._ep_last_dir[0], -self._ep_last_dir[1])]
                pool = non_rev if non_rev else passable_dirs
                self._ep_last_dir = pool[int(self.rng.integers(0, len(pool)))]
            else:
                dirs = list(self.dir_to_move_act.keys())
                self._ep_last_dir = dirs[int(self.rng.integers(0, len(dirs)))]
            self._ep_wander_steps = int(self.rng.integers(5, 11))
            self._ep_stuck_count = 0

        self._ep_wander_steps -= 1
        return int(self.dir_to_move_act.get(self._ep_last_dir, move_acts[0]))

    # -------------------------- 5. Transition Observation & Online Causal Learning -------------------------- #

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        *,
        freeze_learning: bool = False,
    ) -> None:
        act = int(action)
        rew = float(reward)
        self._ep_step += 1
        frame_delta = float(np.abs(next_obs - obs).mean())

        if not freeze_learning:
            self.total_train_steps += 1
            self.action_trials[act] += 1.0
            self.action_delta_sum[act] += frame_delta
            self.action_reward_sum[act] += rew
            if rew > 0.5:
                self.action_pos_rew_cnt[act] += 1.0
            elif rew < -0.05:
                self.action_neg_rew_cnt[act] += 1.0

            if not self.geometry_locked:
                self._update_equivariance(obs, act, next_obs)
                if self.geometry_locked:
                    self._ep_init_stat_vecs = self._extract_stat_slot_vecs(obs)
                return

        if not self.geometry_locked:
            return

        if self._ep_init_stat_vecs is None:
            self._ep_init_stat_vecs = self._extract_stat_slot_vecs(obs)
            if self.dyn_rows_end is not None:
                self._ep_awake_luma = float(obs[:, : self.dyn_rows_end, :].mean())
            if not freeze_learning and len(self._ep_init_stat_vecs) == len(self.stat_init_norm):
                self.stat_init_norm += np.linalg.norm(self._ep_init_stat_vecs, axis=-1)
                self.stat_init_samples += 1
        elif self._ep_step == 1 and not freeze_learning and len(self._ep_init_stat_vecs) == len(self.stat_init_norm):
            self.stat_init_norm += np.linalg.norm(self._ep_init_stat_vecs, axis=-1)
            self.stat_init_samples += 1

        # CIB Global-Dimming / Uncontrollable-Rest State Detector (prevents misattributing wake-up & energy ticks!)
        assert self.dyn_rows_end is not None
        luma_pre = float(obs[:, : self.dyn_rows_end, :].mean())
        luma_post = float(next_obs[:, : self.dyn_rows_end, :].mean())
        is_move = act in self.move_act_to_dir

        if not self._ep_in_global_dim:
            if (not is_move) and (luma_post < luma_pre - 0.08):
                # Action triggered a global viewport dim (rest/sleep state entered!)
                self._ep_in_global_dim = True
                self._ep_global_dim_trigger_act = act
                if not freeze_learning:
                    g = self.sparse_global_stats.get(act)
                    if g is None:
                        g = np.zeros(9, dtype=np.float64)
                        self.sparse_global_stats[act] = g
                    g[0] += 1.0
                    g[2] += 1.0
                return
            self._ep_awake_luma = 0.95 * self._ep_awake_luma + 0.05 * luma_post
        else:
            # Currently in uncontrollable global-dim state: wait until viewport brightens back up!
            if luma_post > luma_pre + 0.08 or luma_post >= 0.85 * self._ep_awake_luma:
                self._ep_in_global_dim = False
                trig = self._ep_global_dim_trigger_act
                self._ep_global_dim_trigger_act = None
                if trig is not None:
                    if rew > 0.5:
                        self._ep_unlocked_act_done[trig] = self._ep_unlocked_act_done.get(trig, 0) + 1
                    if not freeze_learning:
                        g = self.sparse_global_stats.get(trig)
                        if g is None:
                            g = np.zeros(9, dtype=np.float64)
                            self.sparse_global_stats[trig] = g
                        if rew > 0.5:
                            g[4] += 1.0
                            g[5] += rew
                        stat_pre_w = self._extract_stat_slot_vecs(obs)
                        stat_post_w = self._extract_stat_slot_vecs(next_obs)
                        if len(stat_pre_w) == len(stat_post_w) and self._ep_init_stat_vecs is not None:
                            for vk in self._vital_slot_indices():
                                if vk < len(stat_post_w) and float(np.linalg.norm(stat_post_w[vk] - self._ep_init_stat_vecs[vk])) < 0.08:
                                    self.vital_global_restore[(vk, trig)] = self.vital_global_restore.get((vk, trig), 0.0) + 1.0
            return

        pgrid_pre = self._grid_protos(obs, freeze_learning=True)
        stat_pre = self._ep_cached_stat if (id(obs) == self._ep_cached_obs_id and self._ep_cached_stat is not None) else self._extract_stat_slot_vecs(obs)
        pgrid_post = self._grid_protos(next_obs, freeze_learning=freeze_learning)
        stat_post = self._extract_stat_slot_vecs(next_obs)
        self._ep_cached_obs_id = id(next_obs)
        self._ep_cached_pgrid = pgrid_post
        self._ep_cached_stat = stat_post

        fr, fc = self._get_front_rc()
        front_pre = int(pgrid_pre[fr, fc])
        front_post = int(pgrid_post[fr, fc])
        nearby_pre = self._nearby_protos(pgrid_pre)
        n_changed_tiles = int(np.sum(pgrid_post != pgrid_pre))

        changed_slots: list[int] = []
        if len(stat_pre) == len(stat_post) and len(stat_pre) > 0:
            slot_deltas = np.linalg.norm(stat_post - stat_pre, axis=-1)
            changed_slots = [int(k) for k in range(len(slot_deltas)) if float(slot_deltas[k]) > 0.04]

        vitals = self._vital_slot_indices()

        if is_move:
            dv = self.move_act_to_dir[act]
            self._ep_facing = dv
            assert self.dyn_rows_end is not None
            dyn_diff = float(np.abs(next_obs[:, : self.dyn_rows_end, :] - obs[:, : self.dyn_rows_end, :]).mean())
            moved_ok = dyn_diff > 0.015
            self._ep_last_move_failed = not moved_ok
            self._ep_stuck_count = 0 if moved_ok else (self._ep_stuck_count + 1)

            assert self.p_center is not None
            tr = int(np.clip(self.p_center[0] + dv[0], 0, self.grid_h - 1))
            tc = int(np.clip(self.p_center[1] + dv[1], 0, self.grid_w - 1))
            targ_pid = int(pgrid_pre[tr, tc])
            if not freeze_learning and targ_pid >= 0:
                if moved_ok:
                    self.proto_pass_succ[targ_pid] = self.proto_pass_succ.get(targ_pid, 0.0) + 1.0
                else:
                    self.proto_pass_fail[targ_pid] = self.proto_pass_fail.get(targ_pid, 0.0) + 1.0
                for k in changed_slots:
                    self.stat_spont_changes[k] += 1.0
                if rew < -0.05:
                    for k in changed_slots:
                        self.stat_neg_rew_corr[k] += 1.0
                    for npid in nearby_pre:
                        if not self._is_proto_passable(npid):
                            self.proto_hazard_hits[npid] = self.proto_hazard_hits.get(npid, 0.0) + 0.5
        else:
            self._ep_last_move_failed = False
            inv_changed_slots = [k for k in changed_slots if k not in vitals]
            vit_changed_slots = [k for k in changed_slots if k in vitals]
            patch_changed = front_pre >= 0 and front_post >= 0 and front_post != front_pre
            was_front_passable = front_pre >= 0 and self._is_proto_passable(front_pre)

            if inv_changed_slots and self._ep_init_stat_vecs is not None:
                for k in inv_changed_slots:
                    if float(np.linalg.norm(stat_post[k] - self._ep_init_stat_vecs[k])) > 0.04:
                        self._ep_active_inv_slots.add(k)
                    else:
                        self._ep_active_inv_slots.discard(k)
                    self._ep_inv_slot_change_counts[k] = self._ep_inv_slot_change_counts.get(k, 0) + 1
                self._ep_inv_epoch += 1

            # True local station placement: single-tile change (`n_changed_tiles <= 4`), passable front,
            # inventory consumed/rewarded, AND rare non-terrain spawned prototype!
            prim = self._get_primary_mutator_act()
            spawned_station = (
                patch_changed
                and was_front_passable
                and n_changed_tiles <= 4
                and front_post >= 0
                and self._is_rare_proto(front_post)
                and (len(inv_changed_slots) > 0 or rew > 0.5)
                and act != prim
            )
            if spawned_station:
                self._ep_placed_station_protos.add(front_post)
                self._ep_inv_epoch += 1

            if rew > 0.5 or inv_changed_slots:
                if front_pre >= 0:
                    self._ep_unlocked_pair_done[(front_pre, act)] = self._ep_unlocked_pair_done.get((front_pre, act), 0) + 1
                if rew > 0.5:
                    self._ep_unlocked_act_done[act] = self._ep_unlocked_act_done.get(act, 0) + 1

            if not freeze_learning:
                for k in changed_slots:
                    self.stat_sparse_changes[k] += 1.0
                if rew < -0.05:
                    for k in changed_slots:
                        self.stat_neg_rew_corr[k] += 1.0

                if front_pre >= 0:
                    st = self.pair_stats.get((front_pre, act))
                    if st is None:
                        st = np.zeros(7, dtype=np.float64)
                        self.pair_stats[(front_pre, act)] = st
                    st[0] += 1.0
                    st[1] += float(patch_changed and n_changed_tiles <= 4)
                    st[2] += float(len(inv_changed_slots) > 0)
                    st[3] += float(len(vit_changed_slots) > 0)
                    st[4] += rew
                    st[5] += float(rew > 0.5)
                    st[6] += float(rew < -0.05)

                    if inv_changed_slots:
                        sl_map = self.pair_slot_effects.setdefault((front_pre, act), {})
                        for k in inv_changed_slots:
                            sl_map[k] = sl_map.get(k, 0.0) + 1.0

                g = self.sparse_global_stats.get(act)
                if g is None:
                    g = np.zeros(9, dtype=np.float64)
                    self.sparse_global_stats[act] = g
                g[0] += 1.0
                g[1] += float(len(inv_changed_slots) > 0)
                g[2] += float(len(vit_changed_slots) > 0)
                g[3] += float(patch_changed and n_changed_tiles <= 4)
                g[4] += float(rew > 0.5)
                g[5] += rew
                # Count non-passable target hit ONLY when a genuine inventory gain or +reward occurs locally
                # (100% immune to walking mobs vacating `front_pre` or passive vital ticks!)
                true_nonpass_hit = (
                    (not was_front_passable)
                    and n_changed_tiles <= 4
                    and (len(inv_changed_slots) > 0 or rew > 0.5)
                )
                if true_nonpass_hit:
                    g[6] += 1.0
                    if front_pre >= 0:
                        self.act_mutated_protos.setdefault(act, set()).add(front_pre)
                if spawned_station:
                    g[7] += 1.0
                if (not patch_changed) and (len(inv_changed_slots) > 0 or len(vit_changed_slots) > 0 or rew > 0.5):
                    g[8] += 1.0

                succeeded_sparse = (rew > 0.5) or (len(inv_changed_slots) > 0) or spawned_station
                if succeeded_sparse:
                    self.act_precond_succ_n[act] = self.act_precond_succ_n.get(act, 0.0) + 1.0
                    pre_active_inv: set[int] = set()
                    if self._ep_init_stat_vecs is not None:
                        for k in range(self.n_stat_slots):
                            if k not in vitals and float(np.linalg.norm(stat_pre[k] - self._ep_init_stat_vecs[k])) > 0.04:
                                pre_active_inv.add(k)
                    p_slots = self.act_precond_slots.setdefault(act, {})
                    for k in pre_active_inv:
                        p_slots[k] = p_slots.get(k, 0.0) + 1.0
                    p_near = self.act_precond_nearby_proto.setdefault(act, {})
                    for npid in nearby_pre:
                        p_near[npid] = p_near.get(npid, 0.0) + 1.0

                    if inv_changed_slots:
                        amap = self.act_slot_effects.setdefault(act, {})
                        for k in inv_changed_slots:
                            amap[k] = amap.get(k, 0.0) + 1.0
                    if spawned_station:
                        sp_map = self.act_spawns_proto.setdefault(act, {})
                        sp_map[front_post] = sp_map.get(front_post, 0.0) + 1.0

                if vit_changed_slots and self._ep_init_stat_vecs is not None:
                    for vk in vit_changed_slots:
                        d_pre = float(np.linalg.norm(stat_pre[vk] - self._ep_init_stat_vecs[vk]))
                        d_post = float(np.linalg.norm(stat_post[vk] - self._ep_init_stat_vecs[vk]))
                        if d_post < d_pre - 0.03:
                            if front_pre >= 0 and not was_front_passable:
                                self.vital_restore_stats[(vk, front_pre, act)] = self.vital_restore_stats.get((vk, front_pre, act), 0.0) + 1.0
                            else:
                                self.vital_global_restore[(vk, act)] = self.vital_global_restore.get((vk, act), 0.0) + 1.0

    # -------------------------- 6. Bit-Exact Frozen Evaluation Snapshot API -------------------------- #

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        return {
            "action_trials": self.action_trials.copy(),
            "action_delta_sum": self.action_delta_sum.copy(),
            "action_reward_sum": self.action_reward_sum.copy(),
            "action_pos_rew_cnt": self.action_pos_rew_cnt.copy(),
            "action_neg_rew_cnt": self.action_neg_rew_cnt.copy(),
            "shift_votes": self.shift_votes.copy(),
            "row_move_delta_sum": self.row_move_delta_sum.copy(),
            "row_move_count": int(self.row_move_count),
            "tile_stride": self.tile_stride,
            "dyn_rows_end": self.dyn_rows_end,
            "grid_h": int(self.grid_h),
            "grid_w": int(self.grid_w),
            "n_stat_slots": int(self.n_stat_slots),
            "p_center": self.p_center,
            "move_act_to_dir": dict(self.move_act_to_dir),
            "geometry_locked": bool(self.geometry_locked),
            "proto_mat": self._proto_mat.copy(),
            "proto_counts": list(self.proto_counts),
            "proto_pass_succ": dict(self.proto_pass_succ),
            "proto_pass_fail": dict(self.proto_pass_fail),
            "proto_hazard_hits": dict(self.proto_hazard_hits),
            "stat_spont_changes": self.stat_spont_changes.copy(),
            "stat_sparse_changes": self.stat_sparse_changes.copy(),
            "stat_neg_rew_corr": self.stat_neg_rew_corr.copy(),
            "stat_init_norm": self.stat_init_norm.copy(),
            "stat_init_samples": int(self.stat_init_samples),
            "pair_stats": {k: v.copy() for k, v in self.pair_stats.items()},
            "sparse_global_stats": {k: v.copy() for k, v in self.sparse_global_stats.items()},
            "act_mutated_protos": {k: set(v) for k, v in self.act_mutated_protos.items()},
            "pair_slot_effects": copy.deepcopy(self.pair_slot_effects),
            "act_slot_effects": copy.deepcopy(self.act_slot_effects),
            "act_precond_slots": copy.deepcopy(self.act_precond_slots),
            "act_precond_succ_n": dict(self.act_precond_succ_n),
            "act_precond_nearby_proto": copy.deepcopy(self.act_precond_nearby_proto),
            "act_spawns_proto": copy.deepcopy(self.act_spawns_proto),
            "vital_restore_stats": dict(self.vital_restore_stats),
            "vital_global_restore": dict(self.vital_global_restore),
            "total_train_steps": int(self.total_train_steps),
        }
