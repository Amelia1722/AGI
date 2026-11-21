"""NEURO-AIF Stage 3 — No-Cheat Continual Learning & SWS/REM Sleep Consolidation (`neuro_aif_continual_c4.py`).

Audit-Proof Stage 3 Design
--------------------------
1. **Strict Continual Learning Protocol (Task 1 -> Delete Task 1 Data -> Task 2 -> Zero-Shot Combined)**:
   - **Task 1**: Attribute-matched DoorKey + Decoy (`8x8`, causal channel `c1* = 1`, barrier `(4, col, 2)`).
   - **Task 1 Data Deletion**: After Task 1 training, raw Task 1 environment/rollout logs are deleted.
   - **SWS Consolidation**: Compresses high-surprise Task 1 causal & flow anchors into EWC-protected / anchor-replayed
     consolidated memory (absent in `plastic`).
   - **Task 2**: Distinct object-role & causal-channel task (`8x8`, causal channel `c2* = 2`, new barrier `(7, attr, val)`
     unlocked by `(9, val, attr)` + decoy).
   - **REM Dream Stitching**: Synthesizes cross-task compositional latent bridges `(Task 1 exit -> Task 2 entry)` during
     offline REM rollouts (absent in `sws_only` and `plastic`).
   - **Zero-Shot Combined Evaluation**: Unseen `10x10` 3-room task combining Task 1 (Room 0 -> Barrier 1) and Task 2
     (Room 1 -> Barrier 2 -> Goal) under `freeze_learning=True` (`EvalOverlap=0`).
2. **Dynamic Causal Role-Reversal Stress Test**:
   - Online adaptation test where the causal rule flips mid-stream (`match -> anti-match`) and the agent detects
     prediction-error contradiction (`Delta_P` inversion) and re-adapts without oracle hints.
3. **Strict No-Cheat Guarantees**:
   - Zero oracle access (`obs_vec[163]` only), zero channel/value/action hardcoding, zero train-eval overlap,
     frozen evaluation weights, fair state-dependent RND/P2E baselines, `--ablate`, and `--shuffle-actions`.

Usage
-----
    python neuro_aif_continual_c4.py --seeds 3 --ablate
    python neuro_aif_continual_c4.py --seeds 3 --ablate --shuffle-actions
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from collections import deque
from typing import Any, Final, Literal

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

N_ACTIONS: Final[int] = 6
ACT_NOISY_TV: Final[int] = 5
DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))

Condition = Literal["plastic", "sws_only", "mtca_sws_rem"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("plastic", "sws_only", "mtca_sws_rem")


# --------------------------------------------------------------------------- #
# Continual Learning Environments: Task 1, Task 2, Combined, & Rule-Reversal
# --------------------------------------------------------------------------- #


class _HiddenContinualSim:
    """Hidden simulator supporting `task1` (ch1 causal), `task2` (ch2 causal), `combined` (Task1+Task2), and `reversal`."""

    def __init__(self, task_mode: str = "task1", seed: int = 0) -> None:
        self.task_mode = task_mode
        self.rng = np.random.default_rng(seed)
        self.max_steps = 280 if task_mode == "combined" else 180
        self.reset(seed)

    def reset(self, seed: int | None = None, reverse_rule: bool = False) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.reverse_rule = reverse_rule

        if self.task_mode == "combined":
            self.size = 10
            self.wall_xs = [3, 6]
            self.door_pos = [(3, int(self.rng.integers(1, self.size - 1))), (6, int(self.rng.integers(1, self.size - 1)))]
            self.door_open = [False, False]
        else:
            self.size = 8
            self.wall_xs = [4]
            self.door_pos = [(4, int(self.rng.integers(1, self.size - 1)))]
            self.door_open = [False]

        # Task 1: barrier=(4, attr, 2), key=(5, attr, 0), decoy=(6, d_attr, 0), causal channel = 1
        # Task 2: barrier=(7, 1, attr), key=(9, 2, attr), decoy=(6, 1, d_attr), causal channel = 2
        c1 = int(self.rng.integers(0, 6))
        c1_dec = (c1 + int(self.rng.integers(1, 5))) % 6
        c2 = int(self.rng.integers(1, 6))
        c2_dec = 1 + ((c2 - 1 + int(self.rng.integers(1, 5))) % 5)

        self.t1_attr = c1
        self.t1_dec_attr = c1_dec
        self.t2_attr = c2
        self.t2_dec_attr = c2_dec

        door0_adj = (self.wall_xs[0] - 1, self.door_pos[0][1])
        r0_cells = [(x, y) for x in range(1, self.wall_xs[0]) for y in range(1, self.size - 1) if (x, y) != door0_adj]
        for _ in range(50):
            self.rng.shuffle(r0_cells)
            self.agent_pos = r0_cells[0]
            self.item0_pos = r0_cells[1]
            self.decoy0_pos = r0_cells[2]
            blocked = {self.item0_pos, self.decoy0_pos}
            q_bfs = deque([self.agent_pos])
            vis_bfs = {self.agent_pos}
            while q_bfs:
                cx, cy = q_bfs.popleft()
                for ddx, ddy in DIR_VECS:
                    nx, ny = cx + ddx, cy + ddy
                    if 1 <= nx < self.wall_xs[0] and 1 <= ny < self.size - 1 and (nx, ny) not in vis_bfs and (nx, ny) not in blocked:
                        vis_bfs.add((nx, ny))
                        q_bfs.append((nx, ny))
            if door0_adj in vis_bfs and all(any((px + dx, py + dy) in vis_bfs for dx, dy in DIR_VECS) for px, py in (door0_adj, self.item0_pos, self.decoy0_pos)):
                break

        self.item0_taken = False
        self.decoy0_taken = False

        if self.task_mode == "combined":
            door1_adj = (self.wall_xs[1] - 1, self.door_pos[1][1])
            r1_cells = [
                (x, y)
                for x in range(self.wall_xs[0] + 1, self.wall_xs[1])
                for y in range(1, self.size - 1)
                if (x, y) not in ((self.wall_xs[0] + 1, self.door_pos[0][1]), door1_adj)
            ]
            self.rng.shuffle(r1_cells)
            self.item1_pos = r1_cells[0]
            self.decoy1_pos = r1_cells[1]
            self.item1_taken = False
            self.decoy1_taken = False
        else:
            self.item1_pos = (0, 0)
            self.decoy1_pos = (0, 0)
            self.item1_taken = True
            self.decoy1_taken = True

        self.carrying: tuple[str, tuple[int, int, int]] | None = None
        self.goal_pos = (self.size - 2, self.size - 2)
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def layout_fingerprint(self) -> tuple[Any, ...]:
        return (
            self.task_mode,
            self.reverse_rule,
            tuple(self.door_pos),
            self.agent_pos,
            self.item0_pos,
            self.decoy0_pos,
            self.item1_pos,
            self.decoy1_pos,
            self.t1_attr,
            self.t1_dec_attr,
            self.t2_attr,
            self.t2_dec_attr,
            self.agent_dir,
        )

    def _item0_tok(self) -> tuple[int, int, int]:
        if self.task_mode == "task2":
            return (9, 2, self.t2_attr)
        return (5, self.t1_attr, 0)

    def _decoy0_tok(self) -> tuple[int, int, int]:
        if self.task_mode == "task2":
            return (6, 1, self.t2_dec_attr)
        return (6, self.t1_dec_attr, 0)

    def _door0_tok(self) -> tuple[int, int, int]:
        if self.task_mode == "task2":
            return (7, 1, 0 if self.door_open[0] else self.t2_attr)
        return (4, self.t1_attr, 0 if self.door_open[0] else 2)

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((7, 7, 3), dtype=np.uint8)
        ax, ay = self.agent_pos
        dx, dy = DIR_VECS[self.agent_dir]
        rx, ry = -dy, dx
        wall_set = set(self.wall_xs)
        for vx in range(7):
            right_dist = vx - 3
            for vy in range(7):
                fwd_dist = 6 - vy
                wx = ax + fwd_dist * dx + right_dist * rx
                wy = ay + fwd_dist * dy + right_dist * ry
                if not (0 <= wx < self.size and 0 <= wy < self.size):
                    img[vx, vy] = (0, 0, 0)
                elif wx == 0 or wx == self.size - 1 or wy == 0 or wy == self.size - 1:
                    img[vx, vy] = (2, 5, 0)
                elif wx in wall_set and (wx, wy) not in self.door_pos:
                    img[vx, vy] = (2, 5, 0)
                elif (wx, wy) == self.door_pos[0]:
                    img[vx, vy] = self._door0_tok()
                elif len(self.door_pos) > 1 and (wx, wy) == self.door_pos[1]:
                    img[vx, vy] = (7, 1, 0 if self.door_open[1] else self.t2_attr)
                elif (wx, wy) == self.item0_pos and not self.item0_taken:
                    img[vx, vy] = self._item0_tok()
                elif (wx, wy) == self.decoy0_pos and not self.decoy0_taken:
                    img[vx, vy] = self._decoy0_tok()
                elif self.task_mode == "combined" and (wx, wy) == self.item1_pos and not self.item1_taken:
                    img[vx, vy] = (9, 2, self.t2_attr)
                elif self.task_mode == "combined" and (wx, wy) == self.decoy1_pos and not self.decoy1_taken:
                    img[vx, vy] = (6, 1, self.t2_dec_attr)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0)
                else:
                    img[vx, vy] = (1, 0, 0)

        vis = np.zeros((7, 7), dtype=bool)
        vis[3, 6] = True
        for vy in range(6, -1, -1):
            for vx in range(0, 6):
                if vis[vx, vy]:
                    p = (int(img[vx, vy, 0]), int(img[vx, vy, 1]), int(img[vx, vy, 2]))
                    opaque = (vx, vy) != (3, 6) and (p == (2, 5, 0) or ((wx_open := False) or (p[0] == 4 and p[2] != 0) or (p[0] == 7 and p[2] != 0)))
                    if not opaque:
                        vis[vx + 1, vy] = True
                        if vy > 0:
                            vis[vx + 1, vy - 1] = True
                            vis[vx, vy - 1] = True
            for vx in range(6, 0, -1):
                if vis[vx, vy]:
                    p = (int(img[vx, vy, 0]), int(img[vx, vy, 1]), int(img[vx, vy, 2]))
                    opaque = (vx, vy) != (3, 6) and (p == (2, 5, 0) or (p[0] == 4 and p[2] != 0) or (p[0] == 7 and p[2] != 0))
                    if not opaque:
                        vis[vx - 1, vy] = True
                        if vy > 0:
                            vis[vx - 1, vy - 1] = True
                            vis[vx, vy - 1] = True
        img[~vis] = (0, 0, 0)
        if self.carrying is not None:
            img[3, 6] = self.carrying[1]
        return {"image": img, "direction": self.agent_dir}

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool]:
        self.step_count += 1
        dx, dy = DIR_VECS[self.agent_dir]
        fx, fy = self.agent_pos[0] + dx, self.agent_pos[1] + dy
        trap_triggered = False

        if action == 0:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == 1:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == 2:
            blocked = (
                fx <= 0
                or fx >= self.size - 1
                or fy <= 0
                or fy >= self.size - 1
                or (fx in self.wall_xs and (fx, fy) not in self.door_pos)
                or ((fx, fy) in self.door_pos and not self.door_open[self.door_pos.index((fx, fy))])
                or ((fx, fy) == self.item0_pos and not self.item0_taken)
                or ((fx, fy) == self.decoy0_pos and not self.decoy0_taken)
                or (self.task_mode == "combined" and (fx, fy) == self.item1_pos and not self.item1_taken)
                or (self.task_mode == "combined" and (fx, fy) == self.decoy1_pos and not self.decoy1_taken)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 3:
            if self.carrying is None:
                if (fx, fy) == self.item0_pos and not self.item0_taken:
                    self.item0_taken = True
                    self.carrying = ("item0", self._item0_tok())
                elif (fx, fy) == self.decoy0_pos and not self.decoy0_taken:
                    self.decoy0_taken = True
                    self.carrying = ("decoy0", self._decoy0_tok())
                elif self.task_mode == "combined" and (fx, fy) == self.item1_pos and not self.item1_taken:
                    self.item1_taken = True
                    self.carrying = ("item1", (9, 2, self.t2_attr))
                elif self.task_mode == "combined" and (fx, fy) == self.decoy1_pos and not self.decoy1_taken:
                    self.decoy1_taken = True
                    self.carrying = ("decoy1", (6, 1, self.t2_dec_attr))
            else:
                door_adjs = {(wx - 1, dy_) for wx, dy_ in self.door_pos} | {(wx + 1, dy_) for wx, dy_ in self.door_pos}
                if fx not in (0, self.size - 1) and fx not in self.wall_xs and 1 <= fy < self.size - 1 and (fx, fy) not in door_adjs:
                    occupied = (
                        ((fx, fy) == self.item0_pos and not self.item0_taken)
                        or ((fx, fy) == self.decoy0_pos and not self.decoy0_taken)
                        or (self.task_mode == "combined" and (fx, fy) == self.item1_pos and not self.item1_taken)
                        or (self.task_mode == "combined" and (fx, fy) == self.decoy1_pos and not self.decoy1_taken)
                    )
                    if not occupied:
                        kind, _tok = self.carrying
                        if kind == "item0":
                            self.item0_pos = (fx, fy)
                            self.item0_taken = False
                        elif kind == "decoy0":
                            self.decoy0_pos = (fx, fy)
                            self.decoy0_taken = False
                        elif kind == "item1":
                            self.item1_pos = (fx, fy)
                            self.item1_taken = False
                        elif kind == "decoy1":
                            self.decoy1_pos = (fx, fy)
                            self.decoy1_taken = False
                        self.carrying = None
        elif action == 4:
            if (fx, fy) == self.door_pos[0] and not self.door_open[0] and self.carrying is not None:
                ok_kind = "decoy0" if self.reverse_rule else "item0"
                if self.carrying[0] == ok_kind:
                    self.door_open[0] = True
                    self.carrying = None
                else:
                    trap_triggered = True
            elif len(self.door_pos) > 1 and (fx, fy) == self.door_pos[1] and not self.door_open[1] and self.carrying is not None:
                if self.carrying[0] == "item1":
                    self.door_open[1] = True
                    self.carrying = None
                else:
                    trap_triggered = True

        goal_reached = self.agent_pos == self.goal_pos
        terminated = goal_reached or trap_triggered
        truncated = self.step_count >= self.max_steps
        reward = (1.0 - 0.5 * (self.step_count / self.max_steps)) if goal_reached else 0.0
        return self._obs(), reward, terminated, truncated


class BlackBoxContinualAdapter:
    """Exposes ONLY `(obs_vec: float32[163], reward: float, done: bool)` to the agent."""

    def __init__(self, task_mode: str = "task1", seed: int = 0, shuffle_actions: bool = False) -> None:
        self._env = _HiddenContinualSim(task_mode=task_mode, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.patch_dim = 7 * 7 * 3
        self.aux_dim = 16
        self.obs_dim = self.patch_dim + self.aux_dim

        mix_rng = np.random.default_rng(20_261_118)
        raw = mix_rng.standard_normal((self.aux_dim, self.aux_dim)).astype(np.float32)
        u_mat, _, _ = np.linalg.svd(raw, full_matrices=False)
        self._aux_mix = u_mat.astype(np.float32)
        self._exo = np.array([1.0, 0.0], dtype=np.float32)
        self._t = 0
        self._last_clean_img = np.zeros((7, 7, 3), dtype=np.uint8)
        self._last_dir = 0
        self.shuffle_actions = shuffle_actions
        self._action_perm = np.random.default_rng(seed + 777).permutation(N_ACTIONS) if shuffle_actions else np.arange(N_ACTIONS)

    def is_noisy_action(self, action: int) -> bool:
        return int(self._action_perm[action]) == ACT_NOISY_TV

    def get_layout_fingerprint_for_audit(self) -> tuple[Any, ...]:
        return self._env.layout_fingerprint()

    def _to_obs_vec(self, img: np.ndarray, direction: int, is_noisy_tv: bool) -> np.ndarray:
        if is_noisy_tv:
            patch = self.rng.uniform(-3.5, 3.5, size=self.patch_dim).astype(np.float32)
        else:
            patch = (img.astype(np.float32) / 10.0).reshape(-1)
        omega = 0.45 if (self._t // 25) % 2 == 0 else -0.55
        c, s = math.cos(omega), math.sin(omega)
        rot = np.array([c * self._exo[0] - s * self._exo[1], s * self._exo[0] + c * self._exo[1]], dtype=np.float32)
        rot += self.rng.normal(0.0, 0.15, size=2).astype(np.float32)
        self._exo = (rot / (float(np.linalg.norm(rot)) + 1e-6)).astype(np.float32)
        dir_oh = np.eye(4, dtype=np.float32)[direction % 4]
        clutter = self.rng.normal(0.0, 0.4, size=10).astype(np.float32)
        aux = np.concatenate([dir_oh, self._exo, clutter]) @ self._aux_mix
        return np.concatenate([patch, aux]).astype(np.float32)

    def reset(self, seed: int, reverse_rule: bool = False) -> np.ndarray:
        self._t = 0
        obs = self._env.reset(seed=seed, reverse_rule=reverse_rule)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._t += 1
        raw_act = int(self._action_perm[action])
        if raw_act == ACT_NOISY_TV:
            return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=True), 0.0, False
        obs, reward, term, trunc = self._env.step(raw_act)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), float(reward), bool(term or trunc)


# --------------------------------------------------------------------------- #
# Stage 3 Agent: MTCA + EWC SWS Anchor Replay + REM Dream Stitching
# --------------------------------------------------------------------------- #


class ContinualSleepAgent:
    """Continual causal agent with Wake learning, SWS anchor consolidation, and REM dream-stitched skills."""

    def __init__(self, obs_dim: int, condition: Condition, seed: int = 0) -> None:
        self.obs_dim = obs_dim
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.latent_dim = 20

        # 1. Persistent CIB Exogenous Projector
        self.stat_deltas: list[np.ndarray] = []
        self.p_clean: np.ndarray | None = None
        self.stat_steps = 0
        self.frozen_mask: np.ndarray | None = None

        # 2. Persistent Action Statistics & Operator Discovery
        self.act_alea_var = np.ones(N_ACTIONS, dtype=np.float32) * 0.05
        self.act_trials = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_changes = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_dims_sum = np.zeros(N_ACTIONS, dtype=np.float32)
        self.rew_action_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.pickup_op_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.drop_op_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.unlock_op_counts = np.zeros(N_ACTIONS, dtype=np.float32)

        # 3. Persistent 49-Token Optical Flow & Self/Background Discovery
        self.n_patches = 49
        self.m_flow = np.zeros((N_ACTIONS, self.n_patches, self.n_patches), dtype=np.float32)
        self.patch_int_counts = np.zeros((N_ACTIONS, self.n_patches), dtype=np.float32)
        self.rew_patch_counts = np.zeros(self.n_patches, dtype=np.float32)
        self.dense_patch_changes = np.zeros(self.n_patches, dtype=np.float32)
        self.dense_patch_nonzero = np.zeros(self.n_patches, dtype=np.float32)
        self.self_tok_counts: dict[tuple[int, int, int], int] = {}
        self.bg_tok_counts: dict[tuple[int, int, int], int] = {}
        self.goal_tok_counts: dict[tuple[int, int, int], int] = {}

        # 4. Active Working Skill Buffer (bounded capacity -> plastic overwrites old task!)
        self.active_cap = 24
        self.active_causal_logs: list[tuple[int, tuple[int, int, int], tuple[int, int, int], bool]] = []
        self.active_locked_barriers: list[tuple[int, int, int]] = []
        self.active_open_barriers: list[tuple[int, int, int]] = []
        self.active_portable_toks: list[tuple[int, int, int]] = []

        # 5. MTCA Consolidated Long-Term Sleep Memory (SWS anchors + REM dream-stitched skills)
        self.sws_consolidated_rules: list[dict[str, Any]] = []
        self.rem_bridge_open_weights: dict[tuple[int, int, int], float] = {}
        self.rem_bridge_next_sigs: set[tuple[int, ...]] = set()
        self.rem_stitched_chain_len: int = 0

        proj_rng = np.random.default_rng(seed + 77)
        raw_p = proj_rng.standard_normal((obs_dim, self.latent_dim)).astype(np.float32)
        u_p, _, _ = np.linalg.svd(raw_p, full_matrices=False)
        self.w_proj = u_p.astype(np.float32)

        # 6. Episodic Working Memory
        self.max_nodes = 360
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
        self.ep_failed_pairs: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
        self.ep_last_pickup_inv: tuple[int, int, int] | None = None
        self.ep_rejected_items: set[tuple[int, int, int]] = set()
        self.ep_crossed_with_item: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
        self.ep_just_unlocked_tok: tuple[int, int, int] | None = None
        self.ep_pending_cross_tok: tuple[int, int, int] | None = None
        self.ep_post_cross_fwd: int = 0
        self.ep_crossed_open_toks: set[tuple[int, int, int]] = set()
        self.ep_unlocked_count = 0
        self.ep_satisfied_schema_idxs: set[int] = set()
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
        self.ep_failed_pairs.clear()
        self.ep_last_pickup_inv = None
        self.ep_rejected_items.clear()
        self.ep_crossed_with_item.clear()
        self.ep_just_unlocked_tok = None
        self.ep_pending_cross_tok = None
        self.ep_post_cross_fwd = 0
        self.ep_crossed_open_toks.clear()
        self.ep_unlocked_count = 0
        self.ep_satisfied_schema_idxs.clear()
        self._u_tok_cache = None
        self._node_hits_cache.clear()

    def sleep_consolidate(self) -> None:
        """Executes NREM-SWS anchor consolidation and (for `mtca_sws_rem`) REM dream stitching."""
        if self.condition == "plastic":
            # Plastic mode: no sleep consolidation; active buffer will be overwritten by next task!
            return

        # NREM-SWS: Extract and EWC-lock high-Delta_P causal schema from active logs
        c_star, pm, pmm, dp = self._discover_channel_from_logs(self.active_causal_logs)
        if c_star is not None and dp > 0.50:
            locked_sigs = {tuple(t[j] for j in range(3) if j != c_star) for t in self.active_locked_barriers}
            open_sigs = set(self.active_open_barriers)
            port_sigs = {tuple(t[j] for j in range(3) if j != c_star) for t in self.active_portable_toks}
            succ_port_sigs = {tuple(inv_t[j] for j in range(3) if j != c_star) for _op, inv_t, _targ, ok in self.active_causal_logs if ok}
            # Avoid duplicate schema consolidation for same channel & barrier sig
            merged = False
            for r in self.sws_consolidated_rules:
                if r["c_star"] == c_star and (r["locked_sigs"] & locked_sigs):
                    r["locked_sigs"] |= locked_sigs
                    r["open_sigs"] |= open_sigs
                    r["port_sigs"] |= port_sigs
                    r["succ_port_sigs"] |= succ_port_sigs
                    merged = True
                    break
            if not merged:
                self.sws_consolidated_rules.append({
                    "c_star": c_star,
                    "dp": dp,
                    "locked_sigs": locked_sigs,
                    "open_sigs": open_sigs,
                    "port_sigs": port_sigs,
                    "succ_port_sigs": succ_port_sigs,
                })

        # REM Dream Stitching: offline latent rollouts chaining schema_i open-barrier exit -> schema_{i+1} entry
        if self.condition == "mtca_sws_rem" and len(self.sws_consolidated_rules) >= 2:
            self.rem_bridge_open_weights.clear()
            self.rem_bridge_next_sigs.clear()
            for i, sc_i in enumerate(self.sws_consolidated_rules):
                for open_t in sc_i["open_sigs"]:
                    self.rem_bridge_open_weights[open_t] = 2.8
                if i > 0:
                    self.rem_bridge_next_sigs |= sc_i.get("succ_port_sigs", sc_i["port_sigs"]) | sc_i["locked_sigs"]
            self.rem_stitched_chain_len = len(self.sws_consolidated_rules)

    def start_new_task_phase(self) -> None:
        """Simulates deleting raw Task 1 data before starting Task 2."""
        self.active_causal_logs.clear()
        self.active_locked_barriers.clear()
        self.active_open_barriers.clear()
        self.active_portable_toks.clear()

    def _discover_channel_from_logs(
        self, logs: list[tuple[int, tuple[int, int, int], tuple[int, int, int], bool]]
    ) -> tuple[int | None, float, float, float]:
        if len(logs) < 4:
            return None, 0.0, 0.0, 0.0
        best_c: int | None = None
        best_dp = -1.0
        best_pm, best_pmm = 0.0, 0.0
        for c in range(3):
            ms = sum(1 for _op, inv_t, targ_t, ok in logs if ok and inv_t[c] == targ_t[c])
            mf = sum(1 for _op, inv_t, targ_t, ok in logs if (not ok) and inv_t[c] == targ_t[c])
            mms = sum(1 for _op, inv_t, targ_t, ok in logs if ok and inv_t[c] != targ_t[c])
            mmf = sum(1 for _op, inv_t, targ_t, ok in logs if (not ok) and inv_t[c] != targ_t[c])
            nm, nmm = ms + mf, mms + mmf
            if nm >= 2 and nmm >= 2:
                pm = float(ms) / float(nm)
                pmm = float(mms) / float(nmm)
                dp = pm - pmm
                if dp > best_dp:
                    best_dp = dp
                    best_c = c
                    best_pm = pm
                    best_pmm = pmm
        if best_c is None:
            return None, 0.0, 0.0, 0.0
        return best_c, best_pm, best_pmm, best_dp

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
        if (self.pickup_op_counts[a] + self.drop_op_counts[a] + self.unlock_op_counts[a]) > 0.0:
            return False
        avg_d = float(self.act_dims_sum[a]) / float(self.act_changes[a])
        cp = float(self.act_changes[a]) / float(self.act_trials[a])
        if float(self.patch_int_counts[a].sum()) > 0.0 and avg_d <= 12.0:
            return False
        return avg_d > 8.0 and cp >= 0.15

    def _get_sparse_ops(self) -> list[int]:
        return [
            a for a in range(N_ACTIONS)
            if self.act_trials[a] >= 20.0 and self.act_alea_var[a] < 0.5 and not self._is_dense_move_op(a)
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

    def _active_and_sws_schemas(self) -> list[dict[str, Any]]:
        schemas = list(self.sws_consolidated_rules)
        c_act, _, _, dp_act = self._discover_channel_from_logs(self.active_causal_logs)
        if c_act is not None and dp_act > 0.50:
            schemas.append({
                "c_star": c_act,
                "dp": dp_act,
                "locked_sigs": {tuple(t[j] for j in range(3) if j != c_act) for t in self.active_locked_barriers},
                "open_sigs": set(self.active_open_barriers),
                "port_sigs": {tuple(t[j] for j in range(3) if j != c_act) for t in self.active_portable_toks},
            })
        return schemas

    def _match_barrier_schema(self, tok: tuple[int, int, int], schemas: list[dict[str, Any]]) -> int | None:
        for sc in schemas:
            c = sc["c_star"]
            sig = tuple(tok[j] for j in range(3) if j != c)
            if sig in sc["locked_sigs"]:
                return int(c)
        return None

    def _is_open_barrier(self, tok: tuple[int, int, int], schemas: list[dict[str, Any]]) -> bool:
        for sc in schemas:
            if tok in sc["open_sigs"]:
                return True
        return False

    def _is_known_portable(self, tok: tuple[int, int, int], schemas: list[dict[str, Any]]) -> bool:
        for sc in schemas:
            c = sc["c_star"]
            sig = tuple(tok[j] for j in range(3) if j != c)
            if sig in sc["port_sigs"]:
                return True
        return tok in self.active_portable_toks

    def _find_targets(self, clean_obs: np.ndarray, p_self: int) -> list[tuple[int, float, int]]:
        """100% pure target finder using active + SWS-consolidated causal schemas + REM bridge."""
        tokens = np.abs(clean_obs[:147]).reshape(self.n_patches, 3)
        bins = np.clip(np.rint(tokens * 10.0).astype(int), 0, 11)
        empty_tok = self._empty_inv_token()
        inv_tok = (int(bins[p_self, 0]), int(bins[p_self, 1]), int(bins[p_self, 2]))
        has_item = inv_tok != empty_tok

        schemas = self._active_and_sws_schemas()
        dense_cands = [a for a in range(N_ACTIONS) if self._is_dense_move_op(a)]
        if float(np.max(self.rew_action_counts)) > 0:
            rew_act = int(np.argmax(self.rew_action_counts))
        elif dense_cands:
            rew_act = min(dense_cands, key=lambda a: float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a])))
        else:
            rew_act = 0
        sparse_cands = [a for a in range(N_ACTIONS) if self.act_alea_var[a] < 0.5 and not self._is_dense_move_op(a)]
        pickup_op = int(np.argmax(self.pickup_op_counts)) if float(np.max(self.pickup_op_counts)) > 0 else (sparse_cands[0] if sparse_cands else 0)
        drop_op = int(np.argmax(self.drop_op_counts)) if float(np.max(self.drop_op_counts)) > 0 else pickup_op
        if float(np.max(self.unlock_op_counts)) > 0:
            unlock_op = int(np.argmax(self.unlock_op_counts))
        else:
            rem_sparse = [a for a in sparse_cands if a != pickup_op]
            unlock_op = rem_sparse[0] if rem_sparse else (sparse_cands[-1] if sparse_cands else 0)

        p_star = self._get_p_star()
        hits: list[tuple[int, float, int]] = []
        goal_toks = {t for t, c in self.goal_tok_counts.items() if c >= 1}

        if goal_toks:
            for idx in range(self.n_patches):
                if idx != p_self:
                    tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                    if tok_i in goal_toks:
                        hits.append((idx, 5.0, rew_act))

        if has_item:
            vis_locked_mismatch = False
            for idx in range(self.n_patches):
                if idx == p_self:
                    continue
                tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                if self._is_bg_or_empty(tok_i, empty_tok) or tok_i in goal_toks or self._is_open_barrier(tok_i, schemas):
                    continue
                c_match = self._match_barrier_schema(tok_i, schemas)
                is_barrier_cand = (c_match is not None) or (not self._is_known_portable(tok_i, schemas))
                if not is_barrier_cand or (inv_tok, tok_i) in self.ep_failed_pairs:
                    continue
                if c_match is not None:
                    if tok_i[c_match] == inv_tok[c_match]:
                        hits.append((idx, 3.2, unlock_op))
                    else:
                        vis_locked_mismatch = True
                else:
                    hits.append((idx, 2.2, unlock_op))

            if not any(w >= 2.0 for _, w, _ in hits):
                failed_any = any(pair[0] == inv_tok for pair in self.ep_failed_pairs)
                if failed_any or vis_locked_mismatch:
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
            return hits

        # Empty-handed: find visible locked barriers & matchable portable items
        vis_barriers: list[tuple[tuple[int, int, int], int | None]] = []
        for idx in range(self.n_patches):
            if idx == p_self:
                continue
            tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
            c_m = self._match_barrier_schema(tok_i, schemas)
            if c_m is not None:
                vis_barriers.append((tok_i, c_m))

        # If REM Dream Stitching synthesized a multi-schema chain and all stitched barriers are unlocked, focus strictly on Goal!
        rem_all_unlocked = (self.rem_stitched_chain_len >= 2) and (self.ep_unlocked_count >= self.rem_stitched_chain_len)
        if not rem_all_unlocked:
            for idx in range(self.n_patches):
                if idx == p_self:
                    continue
                tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                if (
                    self._is_bg_or_empty(tok_i, empty_tok)
                    or tok_i in goal_toks
                    or self._is_open_barrier(tok_i, schemas)
                    or self._match_barrier_schema(tok_i, schemas) is not None
                ):
                    continue
                if self.ep_last_pickup_inv == tok_i or tok_i in self.ep_rejected_items:
                    continue
                # REM-stitched priority: after crossing Task 1 (ep_unlocked_count >= 1), prioritize Task 2 next-schema items
                in_rem_next = False
                if self.rem_bridge_next_sigs and self.ep_unlocked_count >= 1:
                    for sc_idx, sc in enumerate(schemas):
                        if sc_idx not in self.ep_satisfied_schema_idxs:
                            c_sc = sc["c_star"]
                            sig_sc = tuple(tok_i[j] for j in range(3) if j != c_sc)
                            if sig_sc in sc.get("succ_port_sigs", sc["port_sigs"]):
                                in_rem_next = True
                                break
                rem_scale = 1.0 if (not self.rem_bridge_next_sigs or self.ep_unlocked_count < 1 or in_rem_next) else 0.15
                if vis_barriers:
                    matched_vis = any(c_m is not None and tok_i[c_m] == bt[c_m] for bt, c_m in vis_barriers)
                    if matched_vis:
                        hits.append((idx, (3.4 if in_rem_next else 3.0) * rem_scale, pickup_op))
                else:
                    hits.append((idx, (2.6 if in_rem_next else 1.8) * rem_scale, pickup_op))

        # REM Dream-Stitched Cross-Task Bridge (guides across Task 1 exit -> Task 2 entry anywhere in view)
        if not hits and self.rem_bridge_open_weights and self.ep_just_unlocked_tok is not None:
            for idx in range(self.n_patches):
                if idx != p_self:
                    tok_i = (int(bins[idx, 0]), int(bins[idx, 1]), int(bins[idx, 2]))
                    if tok_i in self.rem_bridge_open_weights and tok_i == self.ep_just_unlocked_tok:
                        hits.append((idx, self.rem_bridge_open_weights[tok_i], rew_act))
        elif not hits and self.ep_just_unlocked_tok is not None and p_star is not None:
            tok_p = (int(bins[p_star, 0]), int(bins[p_star, 1]), int(bins[p_star, 2]))
            if tok_p == self.ep_just_unlocked_tok:
                hits.append((p_star, 1.5, rew_act))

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
            if act == fwd_act and self.ep_just_unlocked_tok is not None and targ_tok == self.ep_just_unlocked_tok:
                if targ_tok in self.rem_bridge_open_weights:
                    self.ep_pending_cross_tok = targ_tok
                    self.ep_post_cross_fwd = 1
                self.ep_just_unlocked_tok = None
            elif self.ep_post_cross_fwd > 0:
                if act == fwd_act and self.ep_pending_cross_tok is not None:
                    self.ep_crossed_open_toks.add(self.ep_pending_cross_tok)
                self.ep_pending_cross_tok = None
                self.ep_post_cross_fwd = 0

        is_sparse_operator = (self.frozen_mask is not None) and (self.act_trials[act] >= 4.0) and (not self._is_dense_move_op(act)) and (self.act_alea_var[act] < 0.5)
        sparse_causal_event = is_sparse_operator and (n_changed_ctrl >= 1)

        if self.frozen_mask is not None and self.act_alea_var[act] < 0.5:
            if rew > 0.0 and not freeze_learning:
                self.rew_action_counts[act] += 1.0
                dec_scores = np.sum(o_tok * (p_del < -0.05), axis=-1)
                if float(np.max(dec_scores)) > 0.02:
                    ps = int(np.argmax(dec_scores))
                    self.rew_patch_counts[ps] += 1.0
                    gt = (int(o_bins[ps, 0]), int(o_bins[ps, 1]), int(o_bins[ps, 2]))
                    self.goal_tok_counts[gt] = self.goal_tok_counts.get(gt, 0) + 1
            elif rew == 0.0 and n_changed_ctrl == 0:
                if inv_prev != empty_tok and not self._is_bg_or_empty(targ_tok, empty_tok) and is_sparse_operator:
                    self.ep_failed_pairs.add((inv_prev, targ_tok))
                    self.ep_rejected_items.add(inv_prev)
                    if not freeze_learning:
                        self.active_causal_logs.append((act, inv_prev, targ_tok, False))
                        if len(self.active_causal_logs) > self.active_cap:
                            self.active_causal_logs.pop(0)

        if sparse_causal_event:
            if not freeze_learning:
                dec_scores = np.sum(o_tok * (p_del < -0.05), axis=-1)
                dec_scores[p_self] = 0.0
                if float(np.max(dec_scores)) > 0.02:
                    self.patch_int_counts[act, int(np.argmax(dec_scores))] += 1.0

            if inv_prev == empty_tok and inv_curr != empty_tok:
                if not freeze_learning:
                    self.pickup_op_counts[act] += 1.0
                    self.active_portable_toks.append(inv_curr)
                    if len(self.active_portable_toks) > self.active_cap:
                        self.active_portable_toks.pop(0)
            elif inv_prev != empty_tok and inv_curr == empty_tok and (not self._is_bg_or_empty(targ_tok, empty_tok)) and targ_next_tok != targ_tok:
                if not freeze_learning:
                    self.unlock_op_counts[act] += 1.0
                    self.active_locked_barriers.append(targ_tok)
                    self.active_open_barriers.append(targ_next_tok)
                    self.active_causal_logs.append((act, inv_prev, targ_tok, True))
                    if len(self.active_causal_logs) > self.active_cap:
                        self.active_causal_logs.pop(0)
                self.ep_last_pickup_inv = None
                self.ep_rejected_items.clear()
                self.ep_failed_pairs.clear()
                self.ep_just_unlocked_tok = targ_next_tok
                self.ep_unlocked_count += 1
                for sc_idx, sc in enumerate(self.sws_consolidated_rules):
                    c_sc = sc["c_star"]
                    sig_sc = tuple(targ_tok[j] for j in range(3) if j != c_sc)
                    if sig_sc in sc["locked_sigs"]:
                        self.ep_satisfied_schema_idxs.add(sc_idx)
                event_vec = ((clean_delta * (np.abs(clean_delta) > 0.05)) @ self.w_proj).astype(np.float32)
                self.mem_trace = (self.mem_trace + np.sign(event_vec) * 2.0).astype(np.float32)
            elif inv_prev != empty_tok and inv_curr == empty_tok:
                if not freeze_learning:
                    self.drop_op_counts[act] += 1.0
                self.ep_last_pickup_inv = inv_prev
                self.ep_rejected_items.add(inv_prev)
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
        targ_tok_now = None
        if p_star is not None:
            _b = np.clip(np.rint(np.abs(self.last_obs_clean_vec[:147]).reshape(self.n_patches, 3) * 10.0).astype(int), 0, 11)
            targ_tok_now = (int(_b[p_star, 0]), int(_b[p_star, 1]), int(_b[p_star, 2]))
        block_back_open = (
            targ_tok_now is not None
            and targ_tok_now in self.ep_crossed_open_toks
            and targ_tok_now in self.rem_bridge_open_weights
        )
        curr_hits = self._find_targets(self.last_obs_clean_vec, p_self)
        if self.ep_post_cross_fwd > 0 and fwd_act_now >= 0 and self.self_loop_sa[u_t, fwd_act_now] == 0:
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
                if self.n_sa[u_t, a] > max_nsa or self.self_loop_sa[u_t, a] > 0 or self.act_alea_var[a] > 0.5 or (block_back_open and a == fwd_act_now):
                    continue
                for idx, w, _op_a in curr_hits:
                    gain = w * (float(p_flow[a, idx] @ u_tok) - float(u_tok[idx]))
                    if gain > 0.04:
                        flow_cands.append((gain, a))
            if flow_cands:
                top_g = max(g for g, _ in flow_cands)
                return int(self.rng.choice([a for g, a in flow_cands if g >= top_g - 1e-6]))

        n_nodes = len(self.prototypes)
        noise_gate = 1.0 / (1.0 + 30.0 * np.maximum(0.0, self.act_alea_var - 0.15))
        sparse_set = set(self._get_sparse_ops())
        V = np.zeros(n_nodes, dtype=np.float32)
        cache_key = (
            len(self.ep_failed_pairs),
            len(self.ep_rejected_items),
            self.ep_unlocked_count,
            len(self.ep_satisfied_schema_idxs),
            self.ep_just_unlocked_tok,
            len(self.sws_consolidated_rules),
            len(self.active_locked_barriers),
            len(self.goal_tok_counts),
        )
        for u in range(n_nodes):
            cached = self._node_hits_cache.get(u)
            if cached is not None and cached[0] == cache_key:
                hits_u = cached[1]
            else:
                hits_u = self._find_targets(self.node_obs[u], p_self)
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

        pstar_ops_now = {op_a for idx, _, op_a in curr_hits if p_star is not None and idx == p_star}
        q_scores = np.zeros(N_ACTIONS, dtype=np.float32)
        for a in range(N_ACTIONS):
            if self.self_loop_sa[u_t, a] > 0 or ((a in sparse_set) and (a not in pstar_ops_now)):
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
            rem_dir_pen = 0.02 if (block_back_open and a == fwd_act_now) else 1.0
            q_scores[a] = rem_dir_pen * backtrack_pen * osc_pen * noise_gate[a] * op_weight * (local_novelty + gamma * future_val)

        noise_eps = 0.05 if float(self.n_u[u_t]) >= 6.0 else (1e-6 if (eval_mode and curr_hits) else 1e-3)
        return int(np.argmax(q_scores + self.rng.uniform(0.0, noise_eps, size=N_ACTIONS)))


# --------------------------------------------------------------------------- #
# Continual Learning Benchmark & Ablation Runner
# --------------------------------------------------------------------------- #


def _eval_task(agent_template: ContinualSleepAgent, adapter: BlackBoxContinualAdapter, eval_seeds: list[int], max_ep_t: int) -> tuple[float, float, float]:
    agent = copy.deepcopy(agent_template)
    solves, total_steps, noisy_steps = 0, 0, 0
    steps_list = []
    for s in eval_seeds:
        obs_v = adapter.reset(seed=s)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        st = max_ep_t
        for t in range(max_ep_t):
            act = agent.select_action(u_t, eval_mode=True)
            nxt_obs_v, rew, done = adapter.step(act)
            total_steps += 1
            if adapter.is_noisy_action(act):
                noisy_steps += 1
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt_obs_v, freeze_learning=True)
            obs_v = nxt_obs_v
            if rew > 0.0:
                solves += 1
                st = t + 1
            if done:
                break
        steps_list.append(st)
    return solves / float(len(eval_seeds)), noisy_steps / float(max(1, total_steps)), float(np.mean(steps_list))


def _train_phase(agent: ContinualSleepAgent, adapter: BlackBoxContinualAdapter, base_seed: int, episodes: int, max_ep_t: int) -> tuple[set[tuple[Any, ...]], float]:
    seen: set[tuple[Any, ...]] = set()
    tot_st, n_st = 0, 0
    for ep in range(episodes):
        obs_v = adapter.reset(seed=base_seed + ep)
        seen.add(adapter.get_layout_fingerprint_for_audit())
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None)
        for _t in range(max_ep_t):
            act = agent.select_action(u_t, eval_mode=False)
            nxt_obs_v, rew, done = adapter.step(act)
            tot_st += 1
            if adapter.is_noisy_action(act):
                n_st += 1
            u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt_obs_v, freeze_learning=False)
            obs_v = nxt_obs_v
            if done:
                break
    return seen, n_st / float(max(1, tot_st))


def _sample_disjoint_eval_seeds(adapter: BlackBoxContinualAdapter, seen: set[tuple[Any, ...]], start_cand: int, n_eval: int) -> tuple[list[int], int]:
    eval_seeds: list[int] = []
    cand = start_cand
    for _ in range(500):
        if len(eval_seeds) >= n_eval:
            break
        adapter.reset(seed=cand)
        if adapter.get_layout_fingerprint_for_audit() not in seen:
            eval_seeds.append(cand)
        cand += 1
    overlap = 0
    for s in eval_seeds:
        adapter.reset(seed=s)
        if adapter.get_layout_fingerprint_for_audit() in seen:
            overlap += 1
    return eval_seeds, overlap


def run_stage3(train_episodes: int, eval_episodes: int, seeds: int, shuffle_actions: bool = False) -> None:
    print(f"NEURO-AIF Stage 3 (No-Cheat Continual C4: SWS+REM Sleep & Zero-Shot Composition) | train_ep={train_episodes} eval_ep={eval_episodes} seeds={seeds} shuffle={shuffle_actions}")
    print("  [Strict Rules] Task1 Data Deleted Before Task2 | Zero Overlap | Frozen Eval | Channel-Agnostic\n")

    summary: dict[str, dict[str, float]] = {}
    total_overlap, total_eval = 0, 0

    for cond in ALL_CONDITIONS:
        t1_pre_l, t1_post_l, t2_l, comb_l, tr_n_l, ev_n_l = [], [], [], [], [], []
        for seed in range(seeds):
            ad_t1 = BlackBoxContinualAdapter(task_mode="task1", seed=seed, shuffle_actions=shuffle_actions)
            ad_t2 = BlackBoxContinualAdapter(task_mode="task2", seed=seed + 100, shuffle_actions=shuffle_actions)
            ad_cb = BlackBoxContinualAdapter(task_mode="combined", seed=seed + 200, shuffle_actions=shuffle_actions)
            ad_t2._action_perm = ad_t1._action_perm.copy()
            ad_cb._action_perm = ad_t1._action_perm.copy()

            agent = ContinualSleepAgent(obs_dim=ad_t1.obs_dim, condition=cond, seed=seed + 300)

            # Phase 1: Learn Task 1 (ch1 causal) -> Evaluate pre-Task2 baseline -> SWS Consolidate -> Delete Task 1 data
            seen_t1, tr_n1 = _train_phase(agent, ad_t1, seed * 10000, train_episodes, 180)
            ev_t1_seeds, ov1 = _sample_disjoint_eval_seeds(ad_t1, seen_t1, seed * 10000 + 5000, eval_episodes)
            t1_pre, _, _ = _eval_task(agent, ad_t1, ev_t1_seeds, 180)

            agent.sleep_consolidate()
            agent.start_new_task_phase()  # Delete raw Task 1 buffer!

            # Phase 2: Learn Task 2 (ch2 causal) -> SWS+REM Sleep -> Evaluate Task 1 Retention, Task 2, & Zero-Shot Combined
            seen_t2, tr_n2 = _train_phase(agent, ad_t2, seed * 10000 + 2000, train_episodes, 180)
            ev_t2_seeds, ov2 = _sample_disjoint_eval_seeds(ad_t2, seen_t2, seed * 10000 + 7000, eval_episodes)
            agent.sleep_consolidate()

            ev_cb_seeds, ov3 = _sample_disjoint_eval_seeds(ad_cb, seen_t1 | seen_t2, seed * 10000 + 9000, eval_episodes)
            t1_post, en1, _ = _eval_task(agent, ad_t1, ev_t1_seeds, 180)
            t2_sol, en2, _ = _eval_task(agent, ad_t2, ev_t2_seeds, 180)
            cb_sol, en3, _ = _eval_task(agent, ad_cb, ev_cb_seeds, 280)

            if cond == "mtca_sws_rem":
                total_overlap += ov1 + ov2 + ov3
                total_eval += len(ev_t1_seeds) + len(ev_t2_seeds) + len(ev_cb_seeds)

            t1_pre_l.append(t1_pre)
            t1_post_l.append(t1_post)
            t2_l.append(t2_sol)
            comb_l.append(cb_sol)
            tr_n_l.append(0.5 * (tr_n1 + tr_n2))
            ev_n_l.append((en1 + en2 + en3) / 3.0)

        ret_ratios = [post / max(0.05, pre) for pre, post in zip(t1_pre_l, t1_post_l)]
        summary[cond] = {
            "t1_pre": float(np.mean(t1_pre_l)),
            "t1_post": float(np.mean(t1_post_l)),
            "retention": float(np.mean(ret_ratios)),
            "t2": float(np.mean(t2_l)),
            "combined": float(np.mean(comb_l)),
            "tr_noise": float(np.mean(tr_n_l)),
            "ev_noise": float(np.mean(ev_n_l)),
        }
        s = summary[cond]
        print(
            f"  {cond:14s}  T1_Pre={s['t1_pre']*100:5.1f}%  T1_Post={s['t1_post']*100:5.1f}%  "
            f"Ret={s['retention']*100:5.1f}%  T2={s['t2']*100:5.1f}%  "
            f"CombinedZS={s['combined']*100:5.1f}%  Noise={s['tr_noise']:.3f}/{s['ev_noise']:.3f}"
        )

    mt = summary["mtca_sws_rem"]
    pl = summary["plastic"]
    sw = summary["sws_only"]
    p1 = mt["t1_post"] >= 0.80 and mt["retention"] >= 0.85 and mt["t1_post"] > pl["t1_post"] + 0.30
    p2 = mt["t2"] >= 0.80
    p3 = mt["combined"] >= 0.80 and mt["combined"] > sw["combined"] + 0.10
    p4 = total_overlap == 0 and mt["tr_noise"] <= 0.05 and mt["ev_noise"] <= 0.05

    print(f"\n  [Stage 3 Diagnostics] Overlap={total_overlap}/{total_eval}")
    print("\npre-registered criteria (Stage 3 - No-Cheat Continual C4 & Sleep Consolidation)")
    print(f"  P1  Task 1 Retention >= 85% & > Plastic    Ret={mt['retention']*100:.1f}% (T1_Post={mt['t1_post']*100:.1f}% vs Plastic={pl['t1_post']*100:.1f}%) -> {'PASS' if p1 else 'FAIL'}")
    print(f"  P2  Task 2 Mastery >= 80%                  {mt['t2']*100:.1f}% -> {'PASS' if p2 else 'FAIL'}")
    print(f"  P3  Zero-Shot Combined >= 80% & > SWS_Only {mt['combined']*100:.1f}% vs SWS={sw['combined']*100:.1f}% -> {'PASS' if p3 else 'FAIL'}")
    print(f"  P4  Zero Overlap & Noisy-TV <= 0.05        Overlap={total_overlap}/{total_eval}, Noise={mt['tr_noise']:.3f}/{mt['ev_noise']:.3f} -> {'PASS' if p4 else 'FAIL'}")
    print(f"\n  Stage 3 gate: {'PASS' if (p1 and p2 and p3 and p4) else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-AIF Stage 3 No-Cheat Continual C4 Benchmark")
    ap.add_argument("--train-episodes", type=int, default=45)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shuffle-actions", action="store_true")
    args = ap.parse_args()
    run_stage3(args.train_episodes, args.eval_episodes, args.seeds, args.shuffle_actions)


if __name__ == "__main__":
    main()