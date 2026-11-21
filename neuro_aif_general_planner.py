"""NEURO-AIF Step 1b — Unified Factorized Causal Planner (`neuro_aif_general_planner.py`).

Implements the unified data contracts and single Expected Free Energy (EFE)
architecture defined in `MASTER_TECHNICAL_BLUEPRINT.md`:
- `FactorBelief`: K discrete spatial/object factors + `working_mem` (<= 8 latched
  rare state-change event IDs for non-Markovian partial observability).
- `OperatorSchema`: Action preconditions (working_mem state, self/item state,
  and relational `eq_ch{c}` with `LCB_95(Delta_P) >= 0.35`) + effects.
- `GoalSpec`: Target factor specification learned from reward or external input.
- `BlackBoxEnvProtocol`: Strict black-box environment protocol.
- Single EFE objective: `Pragmatic Value (Goal / chained OperatorSchema) +
  Epistemic Value (untested (token, working_mem, action) information gain +
  spatial transition novelty) - Termination Risk` (zero door/3-op hardcoding).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import numpy as np

N_ACTIONS: Final[int] = 6


# --------------------------------------------------------------------------- #
# Unified Data Contracts (MASTER_TECHNICAL_BLUEPRINT.md Section 2.1)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FactorBelief:
    """Unified state representation passed from perception to causal/planning layers."""

    discrete_factors: np.ndarray  # int32[K]
    factor_conf: np.ndarray  # float32[K]
    working_mem: tuple[int, ...]  # <= 8 latched rare event IDs
    continuous_xi: np.ndarray | None = None


@dataclass
class OperatorSchema:
    """Domain-agnostic operator schema induced from interventional experience."""

    action_id: int
    preconditions: dict[int, set[int]]  # {-1: required working_mem event IDs, >=0: factor constraints}
    relational_conds: list[tuple[int, int, str]]  # [(f_i, f_j, "eq_ch0"|"eq_ch1"|"eq_ch2")]
    effects: dict[int, int]  # {factor_idx_or_-1: after_val}
    succ_count: int = 0
    fail_count: int = 0
    delta_p_lcb: float = 0.0
    consolidated_sws: bool = False


@dataclass(frozen=True)
class GoalSpec:
    """Target specification learned from reward or supplied by instruction."""

    target_factors: dict[int, int]  # {token_id: count_or_priority}
    avoid_factors: dict[int, int] = field(default_factory=dict)
    precision: float = 5.0


class BlackBoxEnvProtocol(Protocol):
    """Strict black-box environment contract."""

    obs_shape: tuple[int, ...]
    n_actions: int

    def reset(self, seed: int, goal_instruction: str | None = None) -> tuple[np.ndarray, dict[str, Any]]: ...
    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]: ...
    def get_layout_fingerprint_for_audit(self) -> tuple[Any, ...]: ...


# --------------------------------------------------------------------------- #
# Token / Event Vocabulary Helpers
# --------------------------------------------------------------------------- #


def _tok_to_id(tok: tuple[int, int, int]) -> int:
    return (tok[0] * 144) + (tok[1] * 12) + tok[2]


def _id_to_tok(tid: int) -> tuple[int, int, int]:
    c0 = tid // 144
    rem = tid % 144
    return (c0, rem // 12, rem % 12)


# --------------------------------------------------------------------------- #
# Step 1b General Factorized Causal Planner
# --------------------------------------------------------------------------- #


class GeneralFactorCausalPlanner:
    """Single-EFE factorized causal planner with relational & state preconditions."""

    def __init__(self, obs_dim: int, mode: str = "general_planner", sleep_condition: str = "mtca_sws_rem", continual_cap: int = 250, seed: int = 0, n_actions: int = 6, n_patches: int = 49, n_channels: int = 3) -> None:
        self.obs_dim = obs_dim
        self.mode = "general_planner" if mode == "general_core" else mode
        self.sleep_condition = sleep_condition  # "plastic" | "sws_only" | "mtca_sws_rem"
        self.continual_cap = continual_cap
        self.n_actions = n_actions
        self.n_patches = n_patches
        self.n_channels = n_channels
        self.flat_patch_dim = n_patches * n_channels
        self.rng = np.random.default_rng(seed)
        self.latent_dim = 20

        # 1. Self-Supervised CIB Exogenous Noise Projector
        self.stat_deltas: list[np.ndarray] = []
        self.p_clean: np.ndarray | None = None
        self.stat_steps = 0
        self.frozen_mask: np.ndarray | None = None

        # 2. Action Statistics & Aleatoric Noisy-TV Gate
        self.act_alea_var = np.ones(self.n_actions, dtype=np.float32) * 0.05
        self.act_trials = np.zeros(self.n_actions, dtype=np.float32)
        self.act_changes = np.zeros(self.n_actions, dtype=np.float32)
        self.act_dims_sum = np.zeros(self.n_actions, dtype=np.float32)
        self.rew_action_counts = np.zeros(self.n_actions, dtype=np.float32)

        # 3. 49-Patch Optical Flow & Background/Self/Goal Discovery
        self.m_flow = np.zeros((self.n_actions, self.n_patches, self.n_patches), dtype=np.float32)
        self.patch_int_counts = np.zeros((self.n_actions, self.n_patches), dtype=np.float32)
        self.rew_patch_counts = np.zeros(self.n_patches, dtype=np.float32)
        self.dense_patch_changes = np.zeros(self.n_patches, dtype=np.float32)
        self.dense_patch_nonzero = np.zeros(self.n_patches, dtype=np.float32)
        self.sparse_patch_changes = np.zeros(self.n_patches, dtype=np.float32)
        self.self_tok_counts: dict[int, int] = {}
        self.bg_tok_counts: dict[int, int] = {}
        self.goal_spec = GoalSpec(target_factors={})

        # 4. OperatorSchema Bank & Interventional Causal Logs
        self.schemas: dict[tuple[int, int, int], OperatorSchema] = {}
        self.effect_op_counts = np.zeros(self.n_actions, dtype=np.float32)
        self.pickup_op_counts = np.zeros(self.n_actions, dtype=np.float32)
        self.drop_op_counts = np.zeros(self.n_actions, dtype=np.float32)
        self.portable_tids: set[int] = set()
        # (action_id, self_tid, targ_tid, wm_frozenset, ok)
        self.interventional_logs: list[tuple[int, int, int, frozenset[int], bool]] = []
        self._log_seq: int = 0
        self.learned_c_star: int | None = None
        self.intervention_counts: dict[tuple[int, tuple[int, ...], int], int] = {}
        self.schema_goal_credits: dict[tuple[int, int, int], int] = {}
        self._precond_cache: tuple[int, dict[str, Any]] | None = None

        # 4b. MTCA SWS/REM Consolidated Long-Term Schema Memory
        self.sws_consolidated_rules: list[dict[str, Any]] = []
        self.rem_chained_next_sigs: set[tuple[int, ...]] = set()
        self.rem_chained_open_tids: set[int] = set()
        self.rem_chain_len: int = 0
        self.rem_plan_stages: list[int] = []
        self.ep_satisfied_schema_idxs: set[int] = set()

        proj_rng = np.random.default_rng(seed + 77)
        raw_p = proj_rng.standard_normal((obs_dim, self.latent_dim)).astype(np.float32)
        u_p, _, _ = np.linalg.svd(raw_p, full_matrices=False)
        self.w_proj = u_p.astype(np.float32)

        # 5. Episodic Working Memory & Spatial Transition Graph
        self.max_nodes = 450
        self.prototypes: list[np.ndarray] = []
        self.node_beliefs: list[FactorBelief] = []
        self.n_sa = np.zeros((self.max_nodes, self.n_actions), dtype=np.float32)
        self.self_loop_sa = np.zeros((self.max_nodes, self.n_actions), dtype=np.float32)
        self.n_u = np.zeros(self.max_nodes, dtype=np.float32)
        self.trans_to: dict[tuple[int, int], dict[int, int]] = {}
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_obs_clean_vec = np.zeros(obs_dim, dtype=np.float32)
        self.last_clean_obs: np.ndarray | None = None
        self.prev_u: int = -1

        self.max_wm_slots = 8
        self.ep_working_mem: list[int] = []
        self.ep_post_effect_tids: set[int] = set()
        self.ep_effect_history: list[tuple[int, int, int]] = []
        self.ep_failed_local: dict[tuple[int, int, tuple[int, ...], int], int] = {}
        self.ep_rejected_items: set[int] = set()
        self.ep_last_pickup_tid: int | None = None
        self.ep_crossed_open_states: set[tuple[int, int]] = set()
        self.ep_crossed_rem_bridges: set[int] = set()
        self.ep_active_bottleneck: tuple[int, int] | None = None
        self.trap_risk_counts: dict[int, tuple[int, int]] = {}
        self.ep_trap_tids: set[int] = set()
        self._u_tok_cache: np.ndarray | None = None
        self._p_flow_cache: np.ndarray | None = None
        self._node_efe_cache: dict[int, tuple[tuple[Any, ...], float, set[int]]] = {}

    def reset_episode(self) -> None:
        self.prototypes.clear()
        self.node_beliefs.clear()
        self.n_sa.fill(0.0)
        self.self_loop_sa.fill(0.0)
        self.n_u.fill(0.0)
        self.trans_to.clear()
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_clean_obs = None
        self.prev_u = -1
        self.ep_working_mem.clear()
        self.ep_post_effect_tids.clear()
        self.ep_effect_history.clear()
        self.ep_failed_local.clear()
        self.ep_rejected_items.clear()
        self.ep_last_pickup_tid = None
        self.ep_crossed_open_states.clear()
        self.ep_crossed_rem_bridges.clear()
        self.ep_active_bottleneck = None
        self.ep_trap_tids.clear()
        self.ep_satisfied_schema_idxs.clear()
        self._u_tok_cache = None
        self._node_efe_cache.clear()


    def sleep_consolidate(self) -> None:
        """NREM-SWS schema consolidation + REM offline causal chaining."""
        if self.sleep_condition == "plastic":
            return

        pre = self._induce_preconditions_and_plan()
        c_star = pre["c_star"]
        if c_star is not None:
            empty_tid = self._empty_inv_tid()
            goal_tids = self._active_goal_tids()
            cand_schemas = [
                ((op_a, tb, ta), sc)
                for (op_a, tb, ta), sc in self.schemas.items()
                if tb != ta and tb not in self.portable_tids and tb not in goal_tids and not self._is_bg_or_empty(tb, empty_tid)
            ]
            strong_schemas = [item for item in cand_schemas if item[1].succ_count >= 2]
            use_schemas = strong_schemas if strong_schemas else cand_schemas
            open_tids = {ta for (_op, _tb, ta), _sc in use_schemas}
            op_votes: dict[int, int] = {}
            for (op_a, tb, ta), sc in use_schemas:
                if tb not in open_tids:
                    op_votes[op_a] = op_votes.get(op_a, 0) + max(1, sc.succ_count)
            best_op = max(op_votes, key=lambda k: op_votes[k]) if op_votes else None
            locked_sigs = set()
            for (op_a, tb, ta), sc in use_schemas:
                if tb not in open_tids and (best_op is None or op_a == best_op):
                    t_b = _id_to_tok(tb)
                    locked_sigs.add(tuple(t_b[j] for j in range(3) if j != c_star))
                    sc.consolidated_sws = True
            succ_port_sigs = {
                tuple(_id_to_tok(s_tid)[j] for j in range(3) if j != c_star)
                for _a, s_tid, _t_tid, _wm, ok in self.interventional_logs
                if ok and s_tid != empty_tid
            }
            port_sigs = {
                tuple(_id_to_tok(pt)[j] for j in range(3) if j != c_star)
                for pt in self.portable_tids
            } - locked_sigs
            if locked_sigs:
                merged = False
                for r in self.sws_consolidated_rules:
                    if r["c_star"] == c_star and (r["locked_sigs"] & locked_sigs):
                        r["locked_sigs"] |= locked_sigs
                        r["open_tids"] |= open_tids
                        r["port_sigs"] |= port_sigs
                        r["succ_port_sigs"] |= succ_port_sigs
                        merged = True
                        break
                if not merged:
                    self.sws_consolidated_rules.append({
                        "c_star": c_star,
                        "op_a": best_op,
                        "locked_sigs": locked_sigs,
                        "open_tids": open_tids,
                        "port_sigs": port_sigs,
                        "succ_port_sigs": succ_port_sigs,
                    })

        if self.sleep_condition == "mtca_sws_rem" and len(self.sws_consolidated_rules) >= 2:
            self.rem_chained_open_tids.clear()
            self.rem_chained_next_sigs.clear()
            self.rem_plan_stages = list(range(len(self.sws_consolidated_rules)))
            for i, sc_i in enumerate(self.sws_consolidated_rules):
                self.rem_chained_open_tids |= sc_i["open_tids"]
                if i > 0:
                    self.rem_chained_next_sigs |= sc_i.get("succ_port_sigs", sc_i["port_sigs"]) | sc_i["locked_sigs"]
            self.rem_chain_len = len(self.sws_consolidated_rules)

    def start_new_task_phase(self) -> None:
        """Erase raw active task logs & working buffers before next task."""
        self.interventional_logs.clear()
        self.schemas.clear()
        self.portable_tids.clear()
        self._precond_cache = None
        self.learned_c_star = None
        self.intervention_counts.clear()
        self.schema_goal_credits.clear()

    @staticmethod
    def _event_id(before_tid: int, after_tid: int) -> int:
        return before_tid * 2048 + after_tid

    def _project_clean(self, obs_vec: np.ndarray) -> np.ndarray:
        if self.p_clean is not None:
            return (obs_vec @ self.p_clean).astype(np.float32)
        return obs_vec.astype(np.float32)

    def extract_belief(self, clean_vec: np.ndarray) -> FactorBelief:
        tokens = np.abs(clean_vec[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
        bins = np.clip(np.rint(tokens * 10.0).astype(int), 0, 11)
        factors = np.array([_tok_to_id((int(bins[i, 0]), int(bins[i, 1]), int(bins[i, 2]))) for i in range(self.n_patches)], dtype=np.int32)
        conf = (factors != 0).astype(np.float32)
        return FactorBelief(
            discrete_factors=factors,
            factor_conf=conf,
            working_mem=tuple(sorted(self.ep_working_mem)),
        )

    def encode_latent(self, obs_vec: np.ndarray, prev_act: int | None = None) -> tuple[np.ndarray, int]:
        clean_vec = self._project_clean(obs_vec)
        z_inst = (clean_vec @ self.w_proj).astype(np.float32)
        if prev_act is not None and self.act_alea_var[prev_act] > 0.5:
            z_inst = self.last_z_clean.copy()
        else:
            self.last_z_clean = z_inst.copy()
            self.last_obs_clean_vec = clean_vec.copy()
        z_full = np.concatenate([z_inst, self.mem_trace])
        belief = self.extract_belief(self.last_obs_clean_vec)
        u = self._quantize_latent(z_full, belief)
        return z_full, u

    def _quantize_latent(self, z_full: np.ndarray, belief: FactorBelief, tol: float = 0.03) -> int:
        if not self.prototypes:
            self.prototypes.append(z_full.copy())
            self.node_beliefs.append(belief)
            return 0
        proto_mat = np.stack(self.prototypes)
        dists = np.linalg.norm(proto_mat - z_full[None, :], axis=-1)
        best_u = int(np.argmin(dists))
        if dists[best_u] <= tol or len(self.prototypes) >= self.max_nodes:
            return best_u
        new_u = len(self.prototypes)
        self.prototypes.append(z_full.copy())
        self.node_beliefs.append(belief)
        return new_u

    def _get_p_self(self) -> int | None:
        max_nz = float(np.max(self.dense_patch_nonzero))
        if max_nz < 10.0:
            return None
        rates = self.dense_patch_changes / np.maximum(1.0, self.dense_patch_nonzero)
        sp_bonus = 0.05 * np.minimum(1.0, self.sparse_patch_changes / 2.0)
        scores = np.where(self.dense_patch_nonzero >= 0.95 * max_nz, rates - sp_bonus, 1e9)
        if float(np.min(scores)) >= 1e8:
            scores = np.where(self.dense_patch_nonzero >= 0.8 * max_nz, rates - sp_bonus, 1e9)
        return int(np.argmin(scores))

    def _get_p_star(self) -> int | None:
        tot_int = self.patch_int_counts.sum(axis=0) + self.rew_patch_counts
        if float(np.max(tot_int)) > 0.0:
            return int(np.argmax(tot_int))
        return None

    def _is_dense_move_op(self, a: int) -> bool:
        if self.act_trials[a] < 4.0 or self.act_changes[a] < 1.0 or self.act_alea_var[a] >= 0.5:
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
            a for a in range(self.n_actions)
            if self.act_trials[a] >= 8.0 and self.act_alea_var[a] < 0.5 and not self._is_dense_move_op(a)
        ]

    def _empty_inv_tid(self) -> int:
        if not self.self_tok_counts:
            return _tok_to_id((1, 0, 0))
        return max(self.self_tok_counts.items(), key=lambda kv: kv[1])[0]

    def _is_bg_or_empty(self, tid: int, empty_tid: int) -> bool:
        if tid == 0 or tid == empty_tid:
            return True
        if not self.bg_tok_counts:
            return False
        tot_bg = sum(self.bg_tok_counts.values())
        return self.bg_tok_counts.get(tid, 0) >= max(10, int(0.05 * tot_bg))

    def _active_goal_tids(self) -> set[int]:
        if not self.goal_spec.target_factors:
            return set()
        min_gc = max(1, int(0.25 * max(self.goal_spec.target_factors.values())))
        return {t for t, c in self.goal_spec.target_factors.items() if c >= min_gc}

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
                for a in range(self.n_actions):
                    if self.act_alea_var[a] < 0.5:
                        u_next = np.maximum(u_next, 0.88 * (p_flow[a] @ u_tok))
                u_tok = u_next
        self._p_flow_cache = p_flow
        self._u_tok_cache = u_tok
        return p_flow, u_tok

    def _induce_preconditions_and_plan(self) -> dict[str, Any]:
        """Induce relational (`eq_ch{c}`), self-state (`req_has_item`), and `working_mem` preconditions via LCB_95."""
        cache_tag = (self._log_seq, len(self.schemas), len(self.portable_tids))
        if self._precond_cache is not None and self._precond_cache[0] == cache_tag:
            return self._precond_cache[1]

        empty_tid = self._empty_inv_tid()

        # 1. Relational precondition (`self_tok[c] == targ_tok[c]`) via LCB_95(Delta_P) >= 0.35
        inv_logs = [log for log in self.interventional_logs if log[1] != empty_tid and log[2] not in self.portable_tids and self.effect_op_counts[log[0]] > self.pickup_op_counts[log[0]]]
        best_c: int | None = None
        best_c_lcb = 0.0
        if self.portable_tids and len(inv_logs) >= 6:
            for c in range(3):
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
        if best_c_lcb >= 0.45 and best_c is not None:
            c_star = best_c
        elif self.learned_c_star is not None and len(inv_logs) >= 4:
            c_l = self.learned_c_star
            ms_l = sum(1 for _a, s_tid, t_tid, _wm, ok in inv_logs if ok and _id_to_tok(s_tid)[c_l] == _id_to_tok(t_tid)[c_l])
            mf_l = sum(1 for _a, s_tid, t_tid, _wm, ok in inv_logs if (not ok) and _id_to_tok(s_tid)[c_l] == _id_to_tok(t_tid)[c_l])
            c_star = c_l if (ms_l + mf_l >= 3 and ms_l / max(1, ms_l + mf_l) >= 0.8) else None
        else:
            c_star = None

        # 2. Working-memory event preconditions (only when relational c_star is None)
        by_targ: dict[int, list[tuple[frozenset[int], bool]]] = {}
        cand_events: set[int] = set()
        for _a, _s_tid, targ_tid, wm_set, ok in self.interventional_logs:
            by_targ.setdefault(targ_tid, []).append((wm_set, ok))
            cand_events |= wm_set

        req_event_for_targ: dict[int, int] = {}
        if c_star is None:
            for targ_tid, logs in by_targ.items():
                if len(logs) < 5:
                    continue
                best_ev: int | None = None
                best_lcb = 0.0
                for ev in cand_events:
                    w_ok = sum(1 for wm, ok in logs if ok and ev in wm)
                    w_fail = sum(1 for wm, ok in logs if (not ok) and ev in wm)
                    wo_ok = sum(1 for wm, ok in logs if ok and ev not in wm)
                    wo_fail = sum(1 for wm, ok in logs if (not ok) and ev not in wm)
                    nw, nwo = w_ok + w_fail, wo_ok + wo_fail
                    if nw >= 2 and nwo >= 2:
                        p1, p0 = w_ok / nw, wo_ok / nwo
                        se = math.sqrt((p1 * (1.0 - p1) / nw) + (p0 * (1.0 - p0) / nwo) + 1e-6)
                        lcb = (p1 - p0) - 1.645 * se
                        if lcb > best_lcb:
                            best_lcb = lcb
                            best_ev = ev
                if best_ev is not None and best_lcb >= 0.35:
                    req_event_for_targ[targ_tid] = best_ev

        # 3. Self-state non-empty precondition (`inv != empty_tid`)
        req_has_item_set: set[int] = set()
        global_req_has_item = False
        if self.portable_tids:
            non_port_logs = [log for log in self.interventional_logs if log[2] not in self.portable_tids and self.effect_op_counts[log[0]] > self.pickup_op_counts[log[0]]]
            gw_ok = sum(1 for _a, s, _t, _w, ok in non_port_logs if ok and s != empty_tid)
            gw_fail = sum(1 for _a, s, _t, _w, ok in non_port_logs if (not ok) and s != empty_tid)
            gwo_ok = sum(1 for _a, s, _t, _w, ok in non_port_logs if ok and s == empty_tid)
            gwo_fail = sum(1 for _a, s, _t, _w, ok in non_port_logs if (not ok) and s == empty_tid)
            if (gw_ok + gw_fail) >= 3 and (gwo_ok + gwo_fail) >= 3:
                p1, p0 = gw_ok / (gw_ok + gw_fail), gwo_ok / (gwo_ok + gwo_fail)
                se = math.sqrt((p1 * (1.0 - p1) / (gw_ok + gw_fail)) + (p0 * (1.0 - p0) / (gwo_ok + gwo_fail)) + 1e-6)
                if (p1 - p0) - 1.645 * se >= 0.35:
                    global_req_has_item = True
            for targ in by_targ:
                if targ in self.portable_tids:
                    continue
                t_full = [log for log in self.interventional_logs if log[2] == targ]
                tw_ok = sum(1 for _a, s, _t, _w, ok in t_full if ok and s != empty_tid)
                tw_fail = sum(1 for _a, s, _t, _w, ok in t_full if (not ok) and s != empty_tid)
                two_ok = sum(1 for _a, s, _t, _w, ok in t_full if ok and s == empty_tid)
                two_fail = sum(1 for _a, s, _t, _w, ok in t_full if (not ok) and s == empty_tid)
                if (tw_ok + tw_fail) >= 2 and (two_ok + two_fail) >= 2:
                    p1, p0 = tw_ok / (tw_ok + tw_fail), two_ok / (two_ok + two_fail)
                    se = math.sqrt((p1 * (1.0 - p1) / (tw_ok + tw_fail)) + (p0 * (1.0 - p0) / (two_ok + two_fail)) + 1e-6)
                    if (p1 - p0) - 1.645 * se >= 0.35:
                        req_has_item_set.add(targ)

        # 4. Update OperatorSchema preconditions & compute Pragmatic values
        plan_map: dict[int, tuple[int, float, int | None]] = {}
        for (op_a, before_tid, after_tid), sc in self.schemas.items():
            req_ev = req_event_for_targ.get(before_tid)
            gh = self.schema_goal_credits.get((op_a, before_tid, after_tid), 0)
            if gh > 0:
                prag = self.goal_spec.precision * 0.85
            elif sc.succ_count >= 5:
                prag = 0.8
            else:
                prag = self.goal_spec.precision * 0.55
            prev = plan_map.get(before_tid)
            if prev is None or prag > prev[1]:
                plan_map[before_tid] = (op_a, prag, req_ev)

        res = {
            "c_star": c_star,
            "best_c_lcb": best_c_lcb,
            "req_event_for_targ": req_event_for_targ,
            "plan_map": plan_map,
            "req_has_item_set": req_has_item_set,
            "global_req_has_item": global_req_has_item,
        }
        self._precond_cache = (cache_tag, res)
        return res

    def _efe_patch_targets(self, belief: FactorBelief, p_self: int | None) -> list[tuple[int, float, int]]:
        """Compute per-patch (Pragmatic + Epistemic) EFE value and associated action."""
        if self.mode == "simple_explore" or p_self is None:
            return []

        empty_tid = self._empty_inv_tid()
        inv_tid = int(belief.discrete_factors[p_self])
        has_item = inv_tid != empty_tid
        goal_tids = self._active_goal_tids()

        dense_cands = [a for a in range(self.n_actions) if self._is_dense_move_op(a)]
        if float(np.max(self.rew_action_counts)) > 0:
            rew_act = int(np.argmax(self.rew_action_counts))
        elif dense_cands:
            rew_act = min(dense_cands, key=lambda a: float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a])))
        else:
            rew_act = 0

        hits: list[tuple[int, float, int]] = []
        # 1. Direct Pragmatic Goal Targets
        for idx in range(self.n_patches):
            if idx == p_self:
                continue
            tid = int(belief.discrete_factors[idx])
            if tid in goal_tids:
                hits.append((idx, self.goal_spec.precision, rew_act))

        if self.mode == "transition_plan":
            return hits

        # 2. Causal Operator Targets (Pragmatic + Epistemic - Risk)
        preconds = self._induce_preconditions_and_plan()
        c_star: int | None = preconds["c_star"]
        plan_map: dict[int, tuple[int, float, int | None]] = preconds["plan_map"]
        req_has_item_set: set[int] = preconds["req_has_item_set"]
        global_req_has_item: bool = preconds["global_req_has_item"]

        wm_set = set(belief.working_mem)
        sparse_cands = self._get_sparse_ops()
        pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0 else (sparse_cands[0] if sparse_cands else 0)
        drop_op = int(np.argmax(self.drop_op_counts)) if float(np.max(self.drop_op_counts)) > 0 else pickup_op
        default_eff_op = int(np.argmax(self.effect_op_counts)) if float(np.max(self.effect_op_counts)) > 0 else (sparse_cands[-1] if sparse_cands else 0)

        vis_needed_attrs: set[int] = set()
        vis_rel_targets: list[tuple[int, int]] = []
        inv_tok = _id_to_tok(inv_tid)

        def _sws_match(t_id: int) -> tuple[int, int | None] | None:
            t_k = _id_to_tok(t_id)
            for sc in self.sws_consolidated_rules:
                c_sc = sc["c_star"]
                if tuple(t_k[j] for j in range(3) if j != c_sc) in sc["locked_sigs"]:
                    return int(c_sc), sc.get("op_a")
            return None

        def _sws_match_c(t_id: int) -> int | None:
            m = _sws_match(t_id)
            return m[0] if m is not None else None

        def _is_sws_open(t_id: int) -> bool:
            return any(t_id in sc["open_tids"] for sc in self.sws_consolidated_rules)

        def _is_sws_portable(t_id: int) -> bool:
            if t_id in self.portable_tids:
                return True
            t_k = _id_to_tok(t_id)
            return any(tuple(t_k[j] for j in range(3) if j != sc["c_star"]) in sc["port_sigs"] for sc in self.sws_consolidated_rules)

        for idx in range(self.n_patches):
            if idx == p_self:
                continue
            tid = int(belief.discrete_factors[idx])
            if tid in self.ep_trap_tids:
                continue
            tr_c = self.trap_risk_counts.get(tid)
            if tr_c is not None and tr_c[0] >= 2 and (tr_c[0] / max(1, tr_c[1])) >= 0.50:
                continue
            if self._is_bg_or_empty(tid, empty_tid) or tid in goal_tids or tid in self.ep_post_effect_tids or _is_sws_open(tid):
                continue
            sws_m = _sws_match(tid)
            if sws_m is None and _is_sws_portable(tid):
                continue
            if sws_m is not None:
                sws_c, sws_op = sws_m
                vis_rel_targets.append((idx, tid))
                if has_item:
                    if inv_tok[sws_c] == _id_to_tok(tid)[sws_c]:
                        hits.append((idx, max(self.goal_spec.precision * 0.85, 3.4), sws_op if sws_op is not None else default_eff_op))
                else:
                    vis_needed_attrs.add(_id_to_tok(tid)[sws_c])
                continue

            if tid in plan_map:
                op_a, prag_v, req_ev = plan_map[tid]
                if req_ev is not None and req_ev not in wm_set:
                    continue
                if self.ep_failed_local.get((tid, inv_tid, belief.working_mem, op_a), 0) >= 1:
                    continue
                if c_star is not None:
                    vis_rel_targets.append((idx, tid))
                    if has_item:
                        if inv_tok[c_star] == _id_to_tok(tid)[c_star]:
                            hits.append((idx, max(prag_v, 3.4), op_a))
                    else:
                        vis_needed_attrs.add(_id_to_tok(tid)[c_star])
                elif (global_req_has_item or tid in req_has_item_set) and not has_item:
                    continue
                else:
                    n_int = self.intervention_counts.get((tid, belief.working_mem, op_a), 0)
                    epistemic_v = 1.0 / math.sqrt(1.0 + float(n_int))
                    hits.append((idx, prag_v + 0.5 * epistemic_v, op_a))
            else:
                if c_star is not None:
                    vis_rel_targets.append((idx, tid))
                    if not has_item:
                        vis_needed_attrs.add(_id_to_tok(tid)[c_star])
                        continue
                    if inv_tok[c_star] != _id_to_tok(tid)[c_star]:
                        continue
                elif (global_req_has_item or tid in req_has_item_set) and not has_item:
                    continue
                if sparse_cands:
                    untried = [a for a in sparse_cands if self.ep_failed_local.get((tid, inv_tid, belief.working_mem, a), 0) < 1]
                    if untried:
                        op_try = default_eff_op if default_eff_op in untried else untried[0]
                        n_int = self.intervention_counts.get((tid, belief.working_mem, op_try), 0)
                        epistemic_v = 2.0 / math.sqrt(1.0 + float(n_int))
                        hits.append((idx, epistemic_v, op_try))

        # 3. Portable Factor Subgoals (Backward-Chained REM Stage Pruning when active)
        active_rem_stage: int | None = None
        if self.rem_plan_stages:
            unsat_stages = [i for i in self.rem_plan_stages if i not in self.ep_satisfied_schema_idxs]
            if unsat_stages:
                vis_unsat = []
                for _, v_tid in vis_rel_targets:
                    v_tok = _id_to_tok(v_tid)
                    for i in unsat_stages:
                        sc_i = self.sws_consolidated_rules[i]
                        if tuple(v_tok[j] for j in range(3) if j != sc_i["c_star"]) in sc_i["locked_sigs"]:
                            vis_unsat.append(i)
                active_rem_stage = vis_unsat[0] if vis_unsat else unsat_stages[0]
        all_sws_done = bool(self.rem_plan_stages) and (active_rem_stage is None)

        if not has_item and not all_sws_done:
            check_cs = ({c_star} if c_star is not None else set()) | {sc["c_star"] for sc in self.sws_consolidated_rules}
            for idx in range(self.n_patches):
                if idx == p_self:
                    continue
                tid = int(belief.discrete_factors[idx])
                if not _is_sws_portable(tid):
                    continue
                t_k = _id_to_tok(tid)
                matches_vis_needed = bool(vis_needed_attrs) and any(t_k[c_chk] in vis_needed_attrs for c_chk in check_cs)
                if (tid in self.ep_rejected_items or tid == self.ep_last_pickup_tid) and not matches_vis_needed:
                    continue
                if self.rem_plan_stages and active_rem_stage is not None:
                    sc_act = self.sws_consolidated_rules[active_rem_stage]
                    sig_act = tuple(t_k[j] for j in range(3) if j != sc_act["c_star"])
                    valid_sigs = sc_act.get("succ_port_sigs") or sc_act["port_sigs"]
                    if sig_act not in valid_sigs:
                        continue
                    v_sub = self.goal_spec.precision * (0.68 if matches_vis_needed else 0.52)
                    hits.append((idx, v_sub, pickup_op))
                elif (c_star is not None or self.sws_consolidated_rules) and vis_needed_attrs:
                    if matches_vis_needed:
                        hits.append((idx, self.goal_spec.precision * 0.60, pickup_op))
                else:
                    hits.append((idx, self.goal_spec.precision * 0.36, pickup_op))
        elif has_item:
            failed_any = any(k[1] == inv_tid for k in self.ep_failed_local)
            mismatch_vis = bool(vis_rel_targets) and all(
                (_id_to_tok(t)[c_chk] != inv_tok[c_chk])
                for _, t in vis_rel_targets
                for c_chk in ([c_star] if c_star is not None else ([_sws_match_c(t)] if _sws_match_c(t) is not None else []))
            )
            if (failed_any or mismatch_vis) and not any(v >= 1.5 for _, v, _ in hits):
                p_star = self._get_p_star()
                if p_star is not None and int(belief.discrete_factors[p_star]) == empty_tid:
                    hits.append((p_star, self.goal_spec.precision * 0.40, drop_op))
                else:
                    _, u_tok = self._update_token_value_map()
                    floor_idxs = [i for i in range(self.n_patches) if i != p_self and int(belief.discrete_factors[i]) == empty_tid]
                    if floor_idxs:
                        hits.append((max(floor_idxs, key=lambda i: float(u_tok[i])), self.goal_spec.precision * 0.40, drop_op))

        # 4. REM Offline Backward-Chained Bridge (satisfied stage post -> next stage / goal)
        if self.rem_plan_stages and self.ep_post_effect_tids and not any(v >= self.goal_spec.precision * 0.75 for _, v, _ in hits):
            for idx in range(self.n_patches):
                if idx != p_self:
                    tid = int(belief.discrete_factors[idx])
                    if tid in self.rem_chained_open_tids and tid in self.ep_post_effect_tids and tid not in self.ep_crossed_rem_bridges:
                        hits.append((idx, self.goal_spec.precision * 0.72, rew_act))
        elif not hits and has_item and self.ep_post_effect_tids:
            for idx in range(self.n_patches):
                if idx != p_self:
                    tid = int(belief.discrete_factors[idx])
                    if tid in self.ep_post_effect_tids and (inv_tid, tid) not in self.ep_crossed_open_states:
                        hits.append((idx, self.goal_spec.precision * 0.30, rew_act))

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

        o_tok_pre = np.abs(prev_clean_proj[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
        vis_prev_mask = np.repeat((np.linalg.norm(o_tok_pre, axis=-1) > 0.05), self.n_channels)
        n_vis_changed = int(np.sum((np.abs(clean_delta[:self.flat_patch_dim]) > 0.05) & vis_prev_mask))
        if not freeze_learning and self.frozen_mask is not None:
            self.act_trials[act] += 1.0
            if n_changed_ctrl >= 1:
                self.act_changes[act] += 1.0
                self.act_dims_sum[act] += float(n_vis_changed if n_vis_changed <= 4 else n_changed_ctrl)

        p_self = self._get_p_self()
        p_star = self._get_p_star()
        o_tok = np.abs(prev_clean_proj[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
        n_tok = np.abs(curr_clean[:self.flat_patch_dim]).reshape(self.n_patches, self.n_channels)
        p_del = clean_delta[:self.flat_patch_dim].reshape(self.n_patches, self.n_channels)
        o_bins = np.clip(np.rint(o_tok * 10.0).astype(int), 0, 11)
        n_bins = np.clip(np.rint(n_tok * 10.0).astype(int), 0, 11)

        if not freeze_learning and self.frozen_mask is not None:
            if p_self is not None:
                self_tid = _tok_to_id((int(o_bins[p_self, 0]), int(o_bins[p_self, 1]), int(o_bins[p_self, 2])))
                self.self_tok_counts[self_tid] = self.self_tok_counts.get(self_tid, 0) + 1
            if self._is_dense_move_op(act) and n_changed_ctrl >= 1:
                self.dense_patch_changes += (np.max(np.abs(p_del), axis=-1) > 0.05).astype(np.float32)
                self.dense_patch_nonzero += (np.linalg.norm(o_tok, axis=-1) > 0.05).astype(np.float32)
                for idx in range(self.n_patches):
                    if idx != p_self:
                        bt = _tok_to_id((int(o_bins[idx, 0]), int(o_bins[idx, 1]), int(o_bins[idx, 2])))
                        if bt != 0:
                            self.bg_tok_counts[bt] = self.bg_tok_counts.get(bt, 0) + 1

        empty_tid = self._empty_inv_tid()
        inv_prev = _tok_to_id((int(o_bins[p_self, 0]), int(o_bins[p_self, 1]), int(o_bins[p_self, 2]))) if p_self is not None else empty_tid
        inv_curr = _tok_to_id((int(n_bins[p_self, 0]), int(n_bins[p_self, 1]), int(n_bins[p_self, 2]))) if p_self is not None else empty_tid
        targ_tid = _tok_to_id((int(o_bins[p_star, 0]), int(o_bins[p_star, 1]), int(o_bins[p_star, 2]))) if p_star is not None else empty_tid
        targ_next_tid = _tok_to_id((int(n_bins[p_star, 0]), int(n_bins[p_star, 1]), int(n_bins[p_star, 2]))) if p_star is not None else empty_tid

        if self.frozen_mask is not None and self._is_dense_move_op(act) and n_changed_ctrl >= 1:
            if self.ep_active_bottleneck is not None:
                b_act, b_tid = self.ep_active_bottleneck
                if act == b_act:
                    self.ep_crossed_open_states.add((inv_prev, b_tid))
                    self.ep_crossed_rem_bridges.add(b_tid)
                self.ep_active_bottleneck = None
            elif p_star is not None and targ_tid in self.ep_post_effect_tids and (inv_prev, targ_tid) not in self.ep_crossed_open_states:
                self.ep_active_bottleneck = (act, targ_tid)
        if done and rew <= 0.0 and p_star is not None and not self._is_bg_or_empty(targ_tid, empty_tid):
            self.ep_trap_tids.add(targ_tid)
            if not freeze_learning:
                f_cnt, t_cnt = self.trap_risk_counts.get(targ_tid, (0, 0))
                self.trap_risk_counts[targ_tid] = (f_cnt + 1, t_cnt + 1)
        elif not freeze_learning and p_star is not None and targ_tid in self.trap_risk_counts:
            f_cnt, t_cnt = self.trap_risk_counts[targ_tid]
            self.trap_risk_counts[targ_tid] = (f_cnt, t_cnt + 1)

        is_sparse_operator = (self.frozen_mask is not None) and (self.act_trials[act] >= 4.0) and (not self._is_dense_move_op(act)) and (self.act_alea_var[act] < 0.5)
        sparse_causal_event = is_sparse_operator and (n_changed_ctrl >= 1)
        wm_snap = tuple(sorted(self.ep_working_mem))

        if self.frozen_mask is not None and self.act_alea_var[act] < 0.5:
            if rew > 0.0:
                if not freeze_learning:
                    if self._is_dense_move_op(act) or float(self.effect_op_counts[act]) == 0.0:
                        self.rew_action_counts[act] += 1.0
                        if p_star is not None and not self._is_bg_or_empty(targ_tid, empty_tid):
                            self.rew_patch_counts[p_star] += 1.0
                            self.goal_spec.target_factors[targ_tid] = self.goal_spec.target_factors.get(targ_tid, 0) + 1
                    for eff in self.ep_effect_history:
                        self.schema_goal_credits[eff] = self.schema_goal_credits.get(eff, 0) + 1
            elif rew == 0.0 and n_changed_ctrl == 0 and is_sparse_operator:
                if p_self is not None and p_star is not None and not self._is_bg_or_empty(targ_tid, empty_tid):
                    k_loc = (targ_tid, inv_prev, wm_snap, act)
                    self.ep_failed_local[k_loc] = self.ep_failed_local.get(k_loc, 0) + 1
                    if inv_prev != empty_tid and self.effect_op_counts[act] > 0:
                        self.ep_rejected_items.add(inv_prev)
                    if not freeze_learning:
                        self.intervention_counts[(targ_tid, wm_snap, act)] = self.intervention_counts.get((targ_tid, wm_snap, act), 0) + 1
                        self.interventional_logs.append((act, inv_prev, targ_tid, frozenset(wm_snap), False))
                        self._log_seq += 1
                        if len(self.interventional_logs) > self.continual_cap:
                            self.interventional_logs.pop(0)

        if sparse_causal_event:
            if not freeze_learning:
                self.sparse_patch_changes += (np.max(np.abs(p_del), axis=-1) > 0.05).astype(np.float32)
                dec_scores = np.sum(o_tok * (p_del < -0.05), axis=-1)
                if p_self is not None:
                    dec_scores[p_self] = 0.0
                if float(np.max(dec_scores)) > 0.02:
                    self.patch_int_counts[act, int(np.argmax(dec_scores))] += 1.0

            inv_changed = (p_self is not None) and (inv_prev != inv_curr)
            targ_changed = (p_star is not None) and (not self._is_bg_or_empty(targ_tid, empty_tid)) and (targ_next_tid != targ_tid)

            if p_self is None:
                pass
            elif inv_prev == empty_tid and inv_curr != empty_tid:
                if not freeze_learning:
                    self.pickup_op_counts[act] += 1.0
                    self.portable_tids.add(inv_curr)
                self.ep_failed_local.clear()
            elif inv_prev != empty_tid and inv_curr == empty_tid and ((not targ_changed) or (targ_next_tid == inv_prev)):
                if not freeze_learning:
                    self.drop_op_counts[act] += 1.0
                self.ep_last_pickup_tid = inv_prev
                if any(k[1] == inv_prev for k in self.ep_failed_local):
                    self.ep_rejected_items.add(inv_prev)
                self.ep_failed_local.clear()
            elif targ_changed or inv_changed:
                ev_id = self._event_id(targ_tid, targ_next_tid)
                if not freeze_learning:
                    if targ_changed:
                        self.effect_op_counts[act] += 1.0
                    s_key = (act, targ_tid, targ_next_tid)
                    sc = self.schemas.get(s_key)
                    if sc is None:
                        sc = OperatorSchema(
                            action_id=act,
                            preconditions={},
                            relational_conds=[],
                            effects={-1: ev_id, int(p_star) if p_star is not None else -1: targ_next_tid},
                        )
                        self.schemas[s_key] = sc
                    sc.succ_count += 1
                    self.intervention_counts[(targ_tid, wm_snap, act)] = self.intervention_counts.get((targ_tid, wm_snap, act), 0) + 1
                    self.interventional_logs.append((act, inv_prev, targ_tid, frozenset(wm_snap), True))
                    self._log_seq += 1
                    if len(self.interventional_logs) > self.continual_cap:
                        self.interventional_logs.pop(0)

                if ev_id not in self.ep_working_mem:
                    self.ep_working_mem.append(ev_id)
                    if len(self.ep_working_mem) > self.max_wm_slots:
                        self.ep_working_mem.pop(0)
                if targ_changed:
                    self.ep_post_effect_tids.add(targ_next_tid)
                    t_b = _id_to_tok(targ_tid)
                    for sc_idx, sc in enumerate(self.sws_consolidated_rules):
                        c_sc = sc["c_star"]
                        sig_sc = tuple(t_b[j] for j in range(3) if j != c_sc)
                        if sig_sc in sc["locked_sigs"]:
                            self.ep_satisfied_schema_idxs.add(sc_idx)
                self.ep_effect_history.append((act, targ_tid, targ_next_tid))
                self.ep_last_pickup_tid = None
                self.ep_rejected_items.clear()
                self.ep_failed_local.clear()
                event_vec = ((clean_delta * (np.abs(clean_delta) > 0.05)) @ self.w_proj).astype(np.float32)
                self.mem_trace = (self.mem_trace + np.sign(event_vec) * 2.0).astype(np.float32)
        elif not freeze_learning and self.frozen_mask is not None and self.act_alea_var[act] < 0.5 and n_changed_ctrl >= 1:
            o_tok_c = o_tok.copy()
            n_tok_c = n_tok.copy()
            if p_self is not None:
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
        if not freeze_learning and self.frozen_mask is not None and self.interventional_logs:
            pre_upd = self._induce_preconditions_and_plan()
            if pre_upd["c_star"] is not None:
                self.learned_c_star = pre_upd["c_star"]
                if p_star is not None and p_self is not None:
                    for (_op_a, _tb, _ta), sc in self.schemas.items():
                        sc.relational_conds = [(p_self, p_star, f"eq_ch{pre_upd['c_star']}")]
                        sc.delta_p_lcb = pre_upd["best_c_lcb"]
            for (_op_a, tb, _ta), sc in self.schemas.items():
                req_ev = pre_upd["req_event_for_targ"].get(tb)
                if req_ev is not None:
                    sc.preconditions[-1] = {req_ev}
        return u_next

    def select_action(self, u_t: int, eval_mode: bool = False) -> int:
        if self.frozen_mask is None:
            return int(self.rng.integers(0, self.n_actions))

        p_flow, u_tok = self._update_token_value_map()
        p_self = self._get_p_self()
        p_star = self._get_p_star()
        curr_belief = self.extract_belief(self.last_obs_clean_vec)
        empty_tid = self._empty_inv_tid()
        inv_now = int(curr_belief.discrete_factors[p_self]) if p_self is not None else empty_tid
        targ_now = int(curr_belief.discrete_factors[p_star]) if p_star is not None else empty_tid

        curr_hits = self._efe_patch_targets(curr_belief, p_self)

        if p_star is not None and curr_hits:
            for idx, _efe_v, op_a in sorted(curr_hits, key=lambda x: -x[1]):
                if idx == p_star and self.self_loop_sa[u_t, op_a] == 0 and self.n_sa[u_t, op_a] == 0:
                    return int(op_a)

        if curr_hits:
            max_v = max(v for _, v, _ in curr_hits)
            max_nsa = 1 if max_v >= 1.5 else 0
            flow_cands = []
            for a in range(self.n_actions):
                if self.n_sa[u_t, a] > max_nsa or self.self_loop_sa[u_t, a] > 0 or self.act_alea_var[a] > 0.5:
                    continue
                for idx, efe_v, _op_a in curr_hits:
                    gain = efe_v * (float(p_flow[a, idx] @ u_tok) - float(u_tok[idx]))
                    if gain > 0.04:
                        flow_cands.append((gain, a))
            if flow_cands:
                top_g = max(g for g, _ in flow_cands)
                return int(self.rng.choice([a for g, a in flow_cands if g >= top_g - 1e-6]))

        goal_tids = self._active_goal_tids()
        preconds_now = self._induce_preconditions_and_plan()
        c_star_now: int | None = preconds_now["c_star"]
        sws_targ_c = None
        if self.sws_consolidated_rules and p_star is not None:
            t_k_now = _id_to_tok(targ_now)
            for sc in self.sws_consolidated_rules:
                c_sc = sc["c_star"]
                if tuple(t_k_now[j] for j in range(3) if j != c_sc) in sc["locked_sigs"]:
                    sws_targ_c = int(c_sc)
                    break
        c_chk_now = c_star_now if c_star_now is not None else sws_targ_c
        c_mismatch_now = (
            c_chk_now is not None
            and inv_now != empty_tid
            and targ_now not in self.portable_tids
            and _id_to_tok(inv_now)[c_chk_now] != _id_to_tok(targ_now)[c_chk_now]
        )
        sws_open_now = any(targ_now in sc["open_tids"] for sc in self.sws_consolidated_rules)
        sws_port_now = (targ_now in self.portable_tids) or any(
            tuple(_id_to_tok(targ_now)[j] for j in range(3) if j != sc["c_star"]) in sc["port_sigs"]
            for sc in self.sws_consolidated_rules
        )
        can_explore_sparse = (
            p_star is not None
            and not self._is_bg_or_empty(targ_now, empty_tid)
            and targ_now not in goal_tids
            and targ_now not in self.ep_post_effect_tids
            and not sws_open_now
            and not (inv_now != empty_tid and sws_port_now)
            and targ_now not in self.ep_rejected_items
            and targ_now != self.ep_last_pickup_tid
            and not (sws_targ_c is not None and inv_now == empty_tid)
            and not c_mismatch_now
        )

        n_nodes = len(self.prototypes)
        noise_gate = 1.0 / (1.0 + 30.0 * np.maximum(0.0, self.act_alea_var - 0.15))
        sparse_set = set(self._get_sparse_ops()) if p_star is not None else set()
        V = np.zeros(n_nodes, dtype=np.float32)
        cache_key = (
            len(self.ep_working_mem),
            len(self.ep_failed_local),
            len(self.ep_rejected_items),
            len(self.ep_crossed_open_states),
            len(self.ep_crossed_rem_bridges),
            len(self.ep_trap_tids),
            len(self.ep_satisfied_schema_idxs),
            len(self.ep_post_effect_tids),
            len(self.sws_consolidated_rules),
            len(self.schemas),
            len(self.goal_spec.target_factors),
        )
        for u in range(n_nodes):
            cached = self._node_efe_cache.get(u)
            if cached is not None and cached[0] == cache_key:
                prag_u, pstar_ops_u = cached[1], cached[2]
            else:
                hits_u = self._efe_patch_targets(self.node_beliefs[u], p_self)
                prag_u = max((efe_v * float(u_tok[idx]) for idx, efe_v, _op in hits_u), default=0.0)
                pstar_ops_u = {op_a for idx, _, op_a in hits_u if p_star is not None and idx == p_star}
                self._node_efe_cache[u] = (cache_key, prag_u, pstar_ops_u)

            epistemic_u = sum(
                noise_gate[a] / (1.0 + 3.0 * float(self.n_sa[u, a]))
                for a in range(self.n_actions)
                if noise_gate[a] > 0.2 and self.self_loop_sa[u, a] == 0 and ((a not in sparse_set) or (a in pstar_ops_u))
            )
            visit_decay = 1.0 / (1.0 + 1.2 * max(0.0, float(self.n_u[u]) - 1.0))
            V[u] = prag_u * visit_decay + (0.30 if eval_mode else 0.35) * epistemic_u / (1.0 + 0.5 * float(self.n_u[u]))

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

        pstar_ops_now = {op_a for idx, _, op_a in curr_hits if p_star is not None and idx == p_star}
        q_scores = np.zeros(self.n_actions, dtype=np.float32)
        for a in range(self.n_actions):
            sparse_blocked = (a in sparse_set) and (a not in pstar_ops_now) and (
                not can_explore_sparse or self.ep_failed_local.get((targ_now, inv_now, curr_belief.working_mem, a), 0) >= 1
            )
            if self.self_loop_sa[u_t, a] > 0 or sparse_blocked:
                q_scores[a] = 1e-4
                continue
            flow_prag = 0.0
            for idx, efe_v, _op in curr_hits:
                next_val = float(p_flow[a, idx] @ u_tok)
                if next_val > float(u_tok[idx]) + 0.02:
                    flow_prag = max(flow_prag, efe_v * next_val)
            test_prag = max(
                (3.0 * efe_v for idx, efe_v, op_a in curr_hits if p_star is not None and idx == p_star and a == op_a and self.n_sa[u_t, a] == 0),
                default=0.0,
            )
            ep_try_decay = 1.0 / (1.0 + 3.0 * float(self.n_sa[u_t, a]))
            op_weight = 1.0 + (2.5 * flow_prag + test_prag) * ep_try_decay
            local_epistemic = 1.0 / (1.0 + 4.0 * float(self.n_sa[u_t, a]))
            dests = self.trans_to.get((u_t, a), {})
            if dests:
                tot = sum(dests.values())
                future_val = sum((cnt / tot) * V[v] for v, cnt in dests.items())
            else:
                future_val = 0.6 + 0.4 * flow_prag * ep_try_decay
            backtrack_pen = 0.25 if (dests and self.prev_u >= 0 and self.prev_u in dests and len(dests) == 1) else 1.0
            osc_pen = 0.2 if float(self.n_sa[u_t, a]) >= 4.0 else 1.0
            bneck_boost = 3.5 if (self.ep_active_bottleneck is not None and a == self.ep_active_bottleneck[0]) else 1.0
            q_scores[a] = bneck_boost * backtrack_pen * osc_pen * noise_gate[a] * op_weight * (local_epistemic + gamma * future_val)

        noise_eps = 0.05 if float(self.n_u[u_t]) >= 6.0 else (1e-6 if (eval_mode and curr_hits) else 1e-3)
        return int(np.argmax(q_scores + self.rng.uniform(0.0, noise_eps, size=self.n_actions)))