"""NEURO-AIF No-Cheat Pure Latent World Model (`neuro_aif_pure_latent.py`).

Strictly Enforces the 3 No-Cheat Principles
-------------------------------------------
1. **Zero Oracle Access (`BlackBoxEnvAdapter`)**:
   - The agent NEVER accesses `env.unwrapped.agent_pos`, `agent_dir`, `carrying_key`,
     `door_open`, ground-truth object IDs, or human-defined `stage` integers.
   - The adapter exposes ONLY `(obs_vec: float32[163], reward: float, done: bool)`
     where `obs_vec` is the raw flattened `7x7x3` visual patch (`147D`) concatenated
     with `16D` orthogonally mixed heading, exogenous rotating distractors & noise,
     plus `ACT_NOISY_TV` static.
2. **Zero Spatial 2D BFS or Hardcoded Passability Rules**:
   - No spatial `(x, y)` coordinates, no `_is_passable()`, no tile class labels.
   - Instead, builds a **Topological Latent Graph + Learned Inverse/Forward Dynamics**
     purely in the self-supervised CIB latent space `z_t = f(o_t)`:
     * Clusters recurring controllable latent vectors `z_t` into abstract latent nodes `u`
       via online Euclidean vector quantization (VQ).
     * Learns an abstract transition tensor `T[u, a -> u']`, action-effect reliability,
       and factored local affordances `aff_pos / aff_neg / rew_pos / rew_neg`.
     * Plans multi-step trajectories over the abstract latent transition graph `T[u, a -> u']`
       via **Latent Value Iteration** toward untried high-affordance frontiers.
3. **Zero Curriculum Injection**:
   - No `MiniGrid-Empty` injection or supervised tile labels.

Usage (RTX 3080 / Colab)
------------------------
    python neuro_aif_pure_latent.py --env MiniGrid-DoorKey-5x5-v0 --train-episodes 60 --eval-episodes 16 --seeds 3
    python neuro_aif_pure_latent.py --env MiniGrid-DoorKey-6x6-v0 --train-episodes 60 --eval-episodes 16 --seeds 3
"""

from __future__ import annotations

import argparse
import math
from typing import Any, Final, Literal

import numpy as np

try:
    import gymnasium as gym
    import minigrid  # noqa: F401

    HAS_MINIGRID = True
except ImportError:
    HAS_MINIGRID = False

N_ACTIONS: Final[int] = 6
ACT_NOISY_TV: Final[int] = 5
DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))

Condition = Literal["random", "rnd_raw", "p2e_ungated", "neuro_aif_pure"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("random", "rnd_raw", "p2e_ungated", "neuro_aif_pure")


# --------------------------------------------------------------------------- #
# Internal Simulator (Hidden inside BlackBoxEnvAdapter when minigrid absent)
# --------------------------------------------------------------------------- #


class _HiddenDoorKeySim:
    """Internal simulator; its state attributes are NEVER exposed to the agent."""

    def __init__(self, size: int = 5, seed: int = 0) -> None:
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.max_steps = 80 if size <= 5 else 130
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.wall_col = int(self.rng.integers(2, self.size - 2)) if self.size > 5 else 2
        self.door_pos = (self.wall_col, int(self.rng.integers(1, self.size - 1)))
        self.door_open = False
        self.door_locked = True
        self.carrying_key = False
        self.agent_pos = (int(self.rng.integers(1, self.wall_col)), int(self.rng.integers(1, self.size - 1)))
        while True:
            kx = int(self.rng.integers(1, self.wall_col))
            ky = int(self.rng.integers(1, self.size - 1))
            if (kx, ky) != self.agent_pos:
                self.key_pos = (kx, ky)
                break
        self.goal_pos = (self.size - 2, self.size - 2)
        self.key_color = int(self.rng.integers(0, 6))
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((7, 7, 3), dtype=np.uint8)
        ax, ay = self.agent_pos
        dx, dy = DIR_VECS[self.agent_dir]
        rx, ry = -dy, dx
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
                elif wx == self.wall_col and (wx, wy) != self.door_pos:
                    img[vx, vy] = (2, 5, 0)
                elif (wx, wy) == self.door_pos:
                    door_state = 0 if self.door_open else (2 if self.door_locked else 1)
                    img[vx, vy] = (4, getattr(self, "key_color", 4), door_state)
                elif (wx, wy) == self.key_pos and not self.carrying_key:
                    img[vx, vy] = (5, getattr(self, "key_color", 4), 0)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0)
                else:
                    img[vx, vy] = (1, 0, 0)
        # Exact MiniGrid `process_vis` occlusion algorithm + open door cell under agent
        if self.agent_pos == self.door_pos and self.door_open and not self.carrying_key:
            img[3, 6] = (4, getattr(self, "key_color", 4), 0)
        vis = np.zeros((7, 7), dtype=bool)
        vis[3, 6] = True
        for vy in range(6, -1, -1):
            for vx in range(0, 6):
                if vis[vx, vy]:
                    opaque = (vx, vy) != (3, 6) and (img[vx, vy, 0] == 2 or (img[vx, vy, 0] == 4 and img[vx, vy, 2] != 0))
                    if not opaque:
                        vis[vx + 1, vy] = True
                        if vy > 0:
                            vis[vx + 1, vy - 1] = True
                            vis[vx, vy - 1] = True
            for vx in range(6, 0, -1):
                if vis[vx, vy]:
                    opaque = (vx, vy) != (3, 6) and (img[vx, vy, 0] == 2 or (img[vx, vy, 0] == 4 and img[vx, vy, 2] != 0))
                    if not opaque:
                        vis[vx - 1, vy] = True
                        if vy > 0:
                            vis[vx - 1, vy - 1] = True
                            vis[vx, vy - 1] = True
        img[~vis] = (0, 0, 0)
        if self.carrying_key:
            img[3, 6] = (5, getattr(self, "key_color", 4), 0)
        return {"image": img, "direction": self.agent_dir}

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool]:
        self.step_count += 1
        dx, dy = DIR_VECS[self.agent_dir]
        fx, fy = self.agent_pos[0] + dx, self.agent_pos[1] + dy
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
                or (fx == self.wall_col and (fx, fy) != self.door_pos)
                or ((fx, fy) == self.door_pos and not self.door_open)
                or ((fx, fy) == self.key_pos and not self.carrying_key)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 3 and (fx, fy) == self.key_pos and not self.carrying_key:
            self.carrying_key = True
        elif action == 4 and (fx, fy) == self.door_pos:
            if self.door_open:
                self.door_open = False
            elif (not self.door_locked) or self.carrying_key:
                self.door_open = True
                self.door_locked = False
        terminated = self.agent_pos == self.goal_pos
        truncated = self.step_count >= self.max_steps
        reward = (1.0 - 0.5 * (self.step_count / self.max_steps)) if terminated else 0.0
        return self._obs(), reward, terminated, truncated


# --------------------------------------------------------------------------- #
# Strict Black-Box Environment Adapter (Zero Internal State Leakage)
# --------------------------------------------------------------------------- #


class BlackBoxEnvAdapter:
    """Exposes ONLY `(obs_vec: float32[163], reward: float, done: bool)`."""

    def __init__(self, env_id: str, seed: int = 0) -> None:
        self.env_id = env_id
        self.rng = np.random.default_rng(seed)
        self.using_real_gym = HAS_MINIGRID
        if HAS_MINIGRID:
            self._env = gym.make(env_id)
        else:
            size = 5 if "5x5" in env_id else (6 if "6x6" in env_id else 8)
            self._env = _HiddenDoorKeySim(size=size, seed=seed)

        self.patch_dim = 7 * 7 * 3  # 147D
        self.aux_dim = 16
        self.obs_dim = self.patch_dim + self.aux_dim  # 163D

        mix_rng = np.random.default_rng(20_261_115)
        raw = mix_rng.standard_normal((self.aux_dim, self.aux_dim)).astype(np.float32)
        u_mat, _, _ = np.linalg.svd(raw, full_matrices=False)
        self._aux_mix = u_mat.astype(np.float32)
        self._exo = np.array([1.0, 0.0], dtype=np.float32)
        self._t = 0
        self._last_clean_img = np.zeros((7, 7, 3), dtype=np.uint8)
        self._last_dir = 0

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

    def reset(self, seed: int) -> np.ndarray:
        self._t = 0
        if self.using_real_gym:
            obs, _ = self._env.reset(seed=seed)
        else:
            obs = self._env.reset(seed=seed)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._t += 1
        if action == ACT_NOISY_TV:
            return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=True), 0.0, False

        if self.using_real_gym:
            mg_act = 5 if action == 4 else action
            obs, reward, term, trunc, _ = self._env.step(mg_act)
        else:
            obs, reward, term, trunc = self._env.step(action)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), float(reward), bool(term or trunc)


# --------------------------------------------------------------------------- #
# Pure Latent World Model + Self-Supervised CIB + Topological Latent Planner
# --------------------------------------------------------------------------- #


class PureLatentNeuroAIFAgent:
    """Zero-cheat agent with Persistent Factored Affordance + Episodic Topological Working Memory."""

    def __init__(self, obs_dim: int, condition: Condition, seed: int = 0) -> None:
        self.obs_dim = obs_dim
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.latent_dim = 20

        # 1. Persistent Self-Supervised CIB Exogenous Projector (learned across episodes)
        self.stat_deltas: list[np.ndarray] = []
        self.p_clean: np.ndarray | None = None
        self.stat_steps = 0
        self.total_steps = 0
        self.frozen_mask: np.ndarray | None = None

        # 2. Persistent Action Statistics & Local Factored Affordance Predictor (learned across episodes)
        self.act_alea_var = np.ones(N_ACTIONS, dtype=np.float32) * 0.05
        self.act_trials = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_changes = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_dims_sum = np.zeros(N_ACTIONS, dtype=np.float32)
        # Factored Local Affordance: predicts from current controllable features `|o_t @ P_clean|`
        # whether action `a` will trigger a sparse causal transition (`aff_pos`) or reward (`rew_pos`) vs fail (`aff_neg`)
        self.aff_pos = np.zeros((N_ACTIONS, obs_dim), dtype=np.float32)
        self.aff_neg = np.ones((N_ACTIONS, obs_dim), dtype=np.float32) * 0.5
        self.rew_pos = np.zeros((N_ACTIONS, obs_dim), dtype=np.float32)
        self.rew_neg = np.ones((N_ACTIONS, obs_dim), dtype=np.float32) * 0.5

        proj_rng = np.random.default_rng(seed + 77)
        raw_p = proj_rng.standard_normal((obs_dim, self.latent_dim)).astype(np.float32)
        u_p, _, _ = np.linalg.svd(raw_p, full_matrices=False)
        self.w_proj = u_p.astype(np.float32)

        # 3. Episodic Topological Working Memory (cleared every episode so unseen layouts never alias!)
        self.max_nodes = 128
        self.prototypes: list[np.ndarray] = []
        self.node_obs: list[np.ndarray] = []
        self.n_sa = np.zeros((self.max_nodes, N_ACTIONS), dtype=np.float32)
        self.self_loop_sa = np.zeros((self.max_nodes, N_ACTIONS), dtype=np.float32)
        self.n_u = np.zeros(self.max_nodes, dtype=np.float32)
        self.trans_to: dict[tuple[int, int], dict[int, int]] = {}
        self.node_aff_val = np.zeros(self.max_nodes, dtype=np.float32)
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_obs_clean_vec = np.zeros(obs_dim, dtype=np.float32)
        self.last_clean_obs: np.ndarray | None = None
        self.ep_causal_obs: list[np.ndarray] = []

    def reset_episode(self) -> None:
        """Reset episodic working memory graph while preserving learned CIB projector & factored affordances."""
        self.prototypes.clear()
        self.node_obs.clear()
        self.n_sa.fill(0.0)
        self.self_loop_sa.fill(0.0)
        self.n_u.fill(0.0)
        self.trans_to.clear()
        self.node_aff_val.fill(0.0)
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_clean_obs = None
        self.ep_causal_obs.clear()

    def _project_clean(self, obs_vec: np.ndarray) -> np.ndarray:
        """Project observation onto the orthogonal complement of the stationary noise subspace."""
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

    def observe_transition(
        self,
        obs_t: np.ndarray,
        u_t: int,
        act: int,
        rew: float,
        obs_next: np.ndarray,
    ) -> int:
        self.total_steps += 1
        if self.stat_steps >= 28 and self.p_clean is None:
            D_stat = np.stack(self.stat_deltas)
            cov_stat = (D_stat.T @ D_stat) / float(len(D_stat))
            eigvals, eigvecs = np.linalg.eigh(cov_stat)
            noise_vecs = eigvecs[:, eigvals > 0.015]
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
            self.act_alea_var[act] = 0.85 * self.act_alea_var[act] + 0.15 * step_var
            self.n_sa[u_t, act] += 1.0
            self.self_loop_sa[u_t, act] += 1.0
            return u_t

        delta_obs = delta_from_clean
        prev_clean = self.last_clean_obs.copy()
        self.last_clean_obs = obs_next.copy()
        self.act_alea_var[act] = 0.90 * self.act_alea_var[act] + 0.10 * step_var

        if self.p_clean is None:
            n_moving = int(np.sum(np.abs(delta_obs) > 0.03))
            if n_moving <= 14:
                self.stat_steps += 1
                self.stat_deltas.append(delta_obs.copy())

        clean_delta = self._project_clean(delta_obs)
        changed_dims = np.abs(clean_delta) > 0.05
        n_changed_ctrl = int(np.sum(changed_dims))

        curr_clean = self._project_clean(obs_next)
        is_undo_pre = (n_changed_ctrl >= 1) and any(
            float(np.linalg.norm(curr_clean - old_o)) < 0.15 for old_o in self.ep_causal_obs
        )
        if self.frozen_mask is not None:
            self.act_trials[act] += 1.0
            if n_changed_ctrl >= 1 and not is_undo_pre:
                self.act_changes[act] += 1.0
                self.act_dims_sum[act] += float(n_changed_ctrl)

        unchanged_ratio = 1.0 - (n_changed_ctrl / float(self.obs_dim))
        change_prob = self.act_changes[act] / max(1.0, float(self.act_trials[act]))
        is_sparse_operator = (
            (self.frozen_mask is not None)
            and (self.act_trials[act] >= 4.0)
            and (change_prob < 0.35 if self.act_trials[act] >= 25.0 else (change_prob < 0.50 and n_changed_ctrl <= 6))
            and (self.act_alea_var[act] < 0.5)
        )
        sparse_causal_event = (
            is_sparse_operator
            and (n_changed_ctrl >= 1)
            and (unchanged_ratio >= 0.40)
        )

        if self.frozen_mask is not None and self.act_alea_var[act] < 0.5:
            pre_feat = np.abs(self._project_clean(prev_clean))
            if rew > 0.0:
                self.rew_pos[act] += 3.0 * pre_feat * changed_dims.astype(np.float32)
            else:
                self.rew_neg[act] += 0.25 * pre_feat
                if n_changed_ctrl == 0:
                    self.aff_neg[act] += 0.25 * pre_feat

        if sparse_causal_event:
            # Check if this sparse transition reverted the scene or contracted sensory visibility (2-cycle undo!)
            prev_clean_proj = self._project_clean(prev_clean)
            curr_clean = self._project_clean(obs_next)
            n_act_prev = int(np.sum(np.abs(prev_clean_proj) > 0.02))
            n_act_curr = int(np.sum(np.abs(curr_clean) > 0.02))
            is_undo = (n_act_curr < n_act_prev - 2) or any(
                float(np.linalg.norm(curr_clean - old_o)) < 0.15 for old_o in self.ep_causal_obs
            )
            if is_undo:
                # Reverted to an already-visited causal state: mark as unproductive self-loop in current episode!
                self.n_sa[u_t, act] += 1.0
                self.self_loop_sa[u_t, act] += 1.0
                return u_t
            # Genuine forward causal state: update positive affordance weights ONLY on non-undo transitions
            self.aff_pos[act] += np.abs(prev_clean_proj) * changed_dims.astype(np.float32)
            self.ep_causal_obs.append(prev_clean_proj.copy())
            event_vec = ((clean_delta * changed_dims) @ self.w_proj).astype(np.float32)
            self.mem_trace = (self.mem_trace + np.sign(event_vec) * 2.0).astype(np.float32)

        _, u_next = self.encode_latent(obs_next, prev_act=act)
        self.n_u[u_next] += 1.0
        self.n_sa[u_t, act] += 1.0
        if u_next == u_t:
            self.self_loop_sa[u_t, act] += 1.0
        else:
            bucket = self.trans_to.setdefault((u_t, act), {})
            bucket[u_next] = bucket.get(u_next, 0) + 1

        return u_next

    def select_action(self, u_t: int) -> int:
        if self.condition == "random":
            return int(self.rng.integers(0, N_ACTIONS))

        if self.condition == "rnd_raw":
            if self.rng.random() < 0.12:
                return int(self.rng.integers(0, N_ACTIONS))
            return int(np.argmax(self.act_alea_var))

        if self.condition == "p2e_ungated":
            nov = 1.0 / np.sqrt(1.0 + self.n_sa[u_t]) + 0.5 * self.act_alea_var
            if self.rng.random() < 0.12:
                return int(self.rng.integers(0, N_ACTIONS))
            return int(np.argmax(nov))

        if self.frozen_mask is None:
            return int(self.rng.integers(0, N_ACTIONS))
        n_nodes = len(self.prototypes)
        noise_gate = 1.0 / (1.0 + 30.0 * np.maximum(0.0, self.act_alea_var - 0.15))
        change_probs = (self.act_changes + 1.0) / (self.act_trials + 2.0)

        # Within-Episode Frontier Value Iteration:
        # Every node `u` in the current episode has frontier value proportional to how many
        # untried non-noisy actions (`n_sa[u, a] == 0`) remain at `u`!
        aff_w_all = self.aff_pos / (self.aff_pos + self.aff_neg + 1.0)
        rew_w_all = self.rew_pos / (self.rew_pos + self.rew_neg + 1.0)
        V = np.zeros(n_nodes, dtype=np.float32)
        for u in range(n_nodes):
            obs_u = np.abs(self.node_obs[u])
            untried = 0.0
            aff_u = 0.0
            for a in range(N_ACTIONS):
                if noise_gate[a] > 0.2 and self.self_loop_sa[u, a] == 0:
                    has_aff = float(np.max(self.aff_pos[a])) > 0.15
                    sig_a = float(np.max(aff_w_all[a] * obs_u)) + 2.0 * float(np.max(rew_w_all[a] * obs_u))
                    if self.n_sa[u, a] == 0 and sig_a > 0.15:
                        aff_u = max(aff_u, 3.0 * sig_a)
                    if not (has_aff and change_probs[a] < 0.35 and sig_a < 0.10):
                        untried += noise_gate[a] / (1.0 + 3.0 * float(self.n_sa[u, a]))
            V[u] = aff_u + untried / (1.0 + 0.4 * float(self.n_u[u]))

        gamma = 0.90
        for _ in range(15):
            V_new = V.copy()
            for (u, a), dests in self.trans_to.items():
                if noise_gate[a] < 0.2 or self.self_loop_sa[u, a] > 0:
                    continue
                tot = sum(dests.values())
                exp_v = sum((cnt / tot) * V[v] for v, cnt in dests.items())
                if gamma * exp_v > V_new[u]:
                    V_new[u] = gamma * exp_v
            V = V_new

        q_scores = np.zeros(N_ACTIONS, dtype=np.float32)
        curr_feat = np.abs(self.last_obs_clean_vec)
        for a in range(N_ACTIONS):
            if self.self_loop_sa[u_t, a] > 0:
                q_scores[a] = 1e-4
                continue

            aff_w = self.aff_pos[a] / (self.aff_pos[a] + self.aff_neg[a] + 1.0)
            rew_w = self.rew_pos[a] / (self.rew_pos[a] + self.rew_neg[a] + 1.0)
            aff_signal = float(np.max(aff_w * curr_feat))
            rew_signal = float(np.max(rew_w * curr_feat))

            ep_try_decay = 1.0 / (1.0 + 3.0 * float(self.n_sa[u_t, a]))
            has_learned_aff = float(np.max(self.aff_pos[a])) > 0.15
            if has_learned_aff and change_probs[a] < 0.35 and aff_signal < 0.08:
                op_weight = 0.25 * ep_try_decay
            else:
                op_weight = 1.0 + (4.0 * aff_signal + 10.0 * rew_signal) * ep_try_decay
            w_ua = noise_gate[a] * op_weight
            local_novelty = 1.0 / (1.0 + 4.0 * float(self.n_sa[u_t, a]))
            dests = self.trans_to.get((u_t, a), {})
            if dests:
                tot = sum(dests.values())
                future_val = sum((cnt / tot) * V[v] for v, cnt in dests.items())
            else:
                future_val = 0.6

            q_scores[a] = w_ua * (local_novelty + gamma * future_val)

        return int(np.argmax(q_scores + self.rng.uniform(0.0, 1e-3, size=N_ACTIONS)))


# --------------------------------------------------------------------------- #
# Honest Evaluation Runner
# --------------------------------------------------------------------------- #


def run_no_cheat_benchmark(env_id: str, train_episodes: int, eval_episodes: int, seeds: int) -> None:
    print(
        f"NEURO-AIF No-Cheat Pure Latent Benchmark | env={env_id} | "
        f"backend={'real_minigrid' if HAS_MINIGRID else 'hidden_sim'} | "
        f"train_ep={train_episodes} eval_ep={eval_episodes} seeds={seeds}"
    )
    print("  [Strict Rules] Zero agent_pos access | Zero 2D BFS | Zero supervised tile labels | Zero Empty injection\n")

    summary: dict[str, dict[str, float]] = {}
    for cond in ALL_CONDITIONS:
        train_solves, eval_solves, occ_noises, eval_steps = [], [], [], []
        for seed in range(seeds):
            adapter = BlackBoxEnvAdapter(env_id=env_id, seed=seed)
            agent = PureLatentNeuroAIFAgent(obs_dim=adapter.obs_dim, condition=cond, seed=seed + 100)

            t_solves, total_steps, noisy_steps = 0, 0, 0
            for ep in range(train_episodes):
                ep_seed = seed * 10000 + ep
                obs_v = adapter.reset(seed=ep_seed)
                agent.reset_episode()
                _, u_t = agent.encode_latent(obs_v, prev_act=None)

                max_ep_t = 80 if "5x5" in env_id else 130
                for t in range(max_ep_t):
                    act = agent.select_action(u_t)
                    nxt_obs_v, rew, done = adapter.step(act)
                    total_steps += 1
                    if act == ACT_NOISY_TV:
                        noisy_steps += 1

                    u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt_obs_v)
                    obs_v = nxt_obs_v
                    if rew > 0.0:
                        t_solves += 1
                    if done:
                        break

            e_solves = 0
            e_steps_list = []
            for ep in range(eval_episodes):
                ep_seed = seed * 10000 + 5000 + ep
                obs_v = adapter.reset(seed=ep_seed)
                agent.reset_episode()
                _, u_t = agent.encode_latent(obs_v, prev_act=None)

                max_ep_t = 80 if "5x5" in env_id else 130
                steps_used = max_ep_t
                for t in range(max_ep_t):
                    act = agent.select_action(u_t)
                    nxt_obs_v, rew, done = adapter.step(act)
                    total_steps += 1
                    if act == ACT_NOISY_TV:
                        noisy_steps += 1

                    u_t = agent.observe_transition(obs_v, u_t, act, rew, nxt_obs_v)
                    obs_v = nxt_obs_v
                    if rew > 0.0:
                        e_solves += 1
                        steps_used = t + 1
                    if done:
                        break
                e_steps_list.append(steps_used)

            train_solves.append(t_solves / float(train_episodes))
            eval_solves.append(e_solves / float(eval_episodes))
            occ_noises.append(noisy_steps / float(max(1, total_steps)))
            eval_steps.append(float(np.mean(e_steps_list)))

        summary[cond] = {
            "train_solve": float(np.mean(train_solves)),
            "eval_solve": float(np.mean(eval_solves)),
            "occ_noise": float(np.mean(occ_noises)),
            "mean_steps": float(np.mean(eval_steps)),
        }
        s = summary[cond]
        print(
            f"  {cond:14s}  TrainSolve={s['train_solve']*100:5.1f}%  "
            f"EvalSolve={s['eval_solve']*100:5.1f}%  "
            f"occ_noise={s['occ_noise']:.3f}  MeanSteps={s['mean_steps']:5.1f}"
        )

    pure = summary["neuro_aif_pure"]
    rnd = summary["rnd_raw"]
    p2e = summary["p2e_ungated"]

    p1 = pure["eval_solve"] >= 0.70 and pure["eval_solve"] >= 3.0 * max(0.05, rnd["eval_solve"])
    p2 = pure["occ_noise"] <= 0.05
    p3 = pure["eval_solve"] >= 2.0 * max(0.05, p2e["eval_solve"])
    all_pass = p1 and p2 and p3

    print("\npre-registered criteria (No-Cheat Pure Latent World Model)")
    print(f"  P1  EvalSolve >= 70% & >= 3x RND    {pure['eval_solve']*100:.1f}% vs {max(5.0, rnd['eval_solve']*300):.1f}% -> {'PASS' if p1 else 'FAIL'}")
    print(f"  P2  Noisy-TV occ_noise <= 0.05      {pure['occ_noise']:.3f} vs 0.050 -> {'PASS' if p2 else 'FAIL'}")
    print(f"  P3  Gated vs Ungated P2E (>= 2x)    {pure['eval_solve']*100:.1f}% vs {p2e['eval_solve']*100:.1f}% -> {'PASS' if p3 else 'FAIL'}")
    print(f"\n  No-Cheat Pure Latent gate: {'PASS' if all_pass else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NEURO-AIF No-Cheat Pure Latent Benchmark")
    parser.add_argument("--env", type=str, default="MiniGrid-DoorKey-5x5-v0")
    parser.add_argument("--train-episodes", type=int, default=60)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    run_no_cheat_benchmark(args.env, args.train_episodes, args.eval_episodes, args.seeds)


if __name__ == "__main__":
    main()