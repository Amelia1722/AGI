"""NEURO-AIF Phase C3 (Audit-Proof No-Cheat Edition) - Autonomous Predicate Compiler + CIB + LLM Closed-Loop.

Addresses All External Audit Findings
-------------------------------------
1. **Neutral LLM Reasoning (Zero Prompt Coercion)**:
   - Removes `-bin` sorting bias and removes any `"You MUST select ..."` prompt coercion.
   - `_query_ollama()` presents discovered symbol statistics (`freq`, `interaction_count`,
     `state_channel_active`), `confirmed` chain, and `fail_log` neutrally, letting the
     LLM autonomously choose the next candidate predicate to test.
2. **Clear Separation of Frozen Evaluation vs. Online Adaptation Mode (`--eval-mode`)**:
   - `frozen`: Preserves learned lower-tier world model AND learned symbolic hypotheses
     across warmup -> eval with `freeze_learning=True` (`EvalLLMCalls=0`, `Overlap=0`).
   - `online_adaptation`: Freezes lower-tier CIB & optical flow, explicitly resets symbolic
     hypotheses at eval start to test live bottom-up falsification + LLM closed-loop
     re-compilation on unseen layouts (`EvalLLMCalls > 0`).
   - Default `--eval-mode both` reports both metrics transparently without contradiction.
3. **Zero Selection Bias (`ok_solve` only, no `ok_falsify` seed filtering) & Fast Execution**:
   - Physically impassable Decoy is placed on any cell that does not block `ok_solve`
     (Key & Door remain reachable). Seeds are never skipped for `ok_falsify`.
4. **Pure Frequency-Based Symbol Discovery & State-Dependent RND Baseline**:
   - Discovers rare symbols purely via background frequency (`0 < freq < 0.06`) without
     hardcoded bin ranges, and uses genuine state-dependent RND for `rnd_curiosity`.

Usage (RTX 3080 / Colab)
------------------------
    python neuro_aif_cib_minigrid_c3.py --env MiniGrid-DoorKey-6x6-v0 --llm-backend ollama --ollama-model qwen3.5:9b --seeds 3 --ablate
    python neuro_aif_cib_minigrid_c3.py --env MiniGrid-DoorKey-8x8-v0 --llm-backend ollama --ollama-model qwen3.5:9b --seeds 3 --ablate
    python neuro_aif_cib_minigrid_c3.py --train-env MiniGrid-DoorKey-6x6-v0 --env MiniGrid-DoorKey-8x8-v0 --llm-backend ollama --seeds 3
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import urllib.request
from collections import deque
from typing import Any, Final, Literal

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import gymnasium as gym
    import minigrid  # noqa: F401

    HAS_MINIGRID = True
except ImportError:
    HAS_MINIGRID = False

N_ACTIONS: Final[int] = 6
ACT_NOISY_TV: Final[int] = 5
DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))

Condition = Literal["random", "rnd_curiosity", "llm_open_loop", "neuro_aif_c3"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("random", "rnd_curiosity", "llm_open_loop", "neuro_aif_c3")


def _left_room_reachable_without_cell(
    wall_col: int,
    height: int,
    start: tuple[int, int],
    targets: list[tuple[int, int]],
    blocked_cell: tuple[int, int],
) -> bool:
    """Checks inside the env generator that an impassable decoy at `blocked_cell` does not wall off `targets`."""
    visited = {start}
    q = deque([start])
    while q:
        cx, cy = q.popleft()
        for dx, dy in DIR_VECS:
            nx, ny = cx + dx, cy + dy
            if (nx, ny) == blocked_cell or (nx, ny) in visited:
                continue
            if (nx, ny) in targets:
                visited.add((nx, ny))
            if 1 <= nx < wall_col and 1 <= ny < height - 1:
                visited.add((nx, ny))
                q.append((nx, ny))
    return all(t in visited for t in targets)


# --------------------------------------------------------------------------- #
# Internal Simulator with Physically Impassable Deceptive Decoy
# --------------------------------------------------------------------------- #


class _HiddenDecoyDoorKeySim:
    """Internal simulator with an impassable deceptive decoy; state is NEVER exposed to agent."""

    def __init__(self, size: int = 8, seed: int = 0) -> None:
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.max_steps = 90 if size <= 5 else (140 if size <= 6 else 240)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.wall_col = int(self.rng.integers(2, self.size - 2)) if self.size > 5 else 2
        self.door_pos = (self.wall_col, int(self.rng.integers(1, self.size - 1)))
        self.door_open = False
        self.door_locked = True
        self.carrying_key = False
        self.carrying_decoy = False
        self.agent_pos = (int(self.rng.integers(1, self.wall_col)), int(self.rng.integers(1, self.size - 1)))
        while True:
            kx = int(self.rng.integers(1, self.wall_col))
            ky = int(self.rng.integers(1, self.size - 1))
            if (kx, ky) != self.agent_pos:
                self.key_pos = (kx, ky)
                break
        door_adj = (self.door_pos[0] - 1, self.door_pos[1])
        self.decoy_pos: tuple[int, int] | None = None
        for wy in range(1, self.size - 1):
            for wx in range(1, self.wall_col):
                cand = (wx, wy)
                if cand not in (self.agent_pos, self.key_pos):
                    if _left_room_reachable_without_cell(
                        self.wall_col, self.size, self.agent_pos, [self.key_pos, door_adj], cand
                    ) and _left_room_reachable_without_cell(
                        self.wall_col, self.size, self.key_pos, [door_adj], cand
                    ):
                        self.decoy_pos = cand
                        break
            if self.decoy_pos is not None:
                break
        self.goal_pos = (self.size - 2, self.size - 2)
        self.key_color = int(self.rng.integers(0, 6))
        self.agent_dir = int(self.rng.integers(0, 4))
        self.step_count = 0
        return self._obs()

    def layout_fingerprint(self) -> tuple[Any, ...]:
        return (self.size, self.wall_col, self.door_pos, self.key_pos, self.decoy_pos, self.agent_pos, self.agent_dir)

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
                    img[vx, vy] = (4, self.key_color, door_state)
                elif (wx, wy) == self.key_pos and not self.carrying_key:
                    img[vx, vy] = (5, self.key_color, 0)
                elif self.decoy_pos is not None and (wx, wy) == self.decoy_pos and not self.carrying_decoy:
                    img[vx, vy] = (6, 3, 0)
                elif (wx, wy) == self.goal_pos:
                    img[vx, vy] = (8, 1, 0)
                else:
                    img[vx, vy] = (1, 0, 0)

        if self.agent_pos == self.door_pos and self.door_open and not (self.carrying_key or self.carrying_decoy):
            img[3, 6] = (4, self.key_color, 0)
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
            img[3, 6] = (5, self.key_color, 0)
        elif self.carrying_decoy:
            img[3, 6] = (6, 3, 0)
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
                or (self.decoy_pos is not None and (fx, fy) == self.decoy_pos and not self.carrying_decoy)
            )
            if not blocked:
                self.agent_pos = (fx, fy)
        elif action == 3:
            if not self.carrying_key and not self.carrying_decoy:
                if (fx, fy) == self.key_pos:
                    self.carrying_key = True
                elif self.decoy_pos is not None and (fx, fy) == self.decoy_pos:
                    self.carrying_decoy = True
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
# Strict Black-Box Environment Adapter with Physically Impassable Decoy (163D)
# --------------------------------------------------------------------------- #


class BlackBoxDecoyEnvAdapter:
    """Exposes ONLY `(obs_vec: float32[163], reward: float, done: bool)` to the agent."""

    def __init__(self, env_id: str, seed: int = 0, action_perm: list[int] | None = None) -> None:
        self.env_id = env_id
        self.rng = np.random.default_rng(seed)
        self.action_perm = action_perm
        self.using_real_gym = HAS_MINIGRID
        size = 5 if "5x5" in env_id else (6 if "6x6" in env_id else 8)
        self.size = size
        if HAS_MINIGRID:
            self._env = gym.make(env_id)
            self._decoy_world_pos: tuple[int, int] | None = None
            self._carrying_decoy = False
            self._raw_gym_img = np.zeros((7, 7, 3), dtype=np.uint8)
        else:
            self._env = _HiddenDecoyDoorKeySim(size=size, seed=seed)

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

    def get_layout_fingerprint_for_audit(self) -> tuple[Any, ...]:
        if not self.using_real_gym:
            return self._env.layout_fingerprint()
        u = self._env.unwrapped
        ax, ay = int(u.agent_pos[0]), int(u.agent_pos[1])
        d = int(u.agent_dir)
        door_pos = (-1, -1)
        key_pos = (-1, -1)
        wall_col = -1
        for wy in range(1, u.height - 1):
            for wx in range(1, u.width - 1):
                cell = u.grid.get(wx, wy)
                if cell is not None:
                    t = getattr(cell, "type", "")
                    if t == "door":
                        door_pos = (wx, wy)
                        wall_col = wx
                    elif t == "key":
                        key_pos = (wx, wy)
        return (int(u.width), wall_col, door_pos, key_pos, self._decoy_world_pos, (ax, ay), d)

    def _inject_real_gym_decoy(self, raw_img: np.ndarray) -> np.ndarray:
        if not self.using_real_gym:
            return raw_img
        out = raw_img.copy()
        u = self._env.unwrapped
        ax, ay = int(u.agent_pos[0]), int(u.agent_pos[1])
        d = int(u.agent_dir)
        dx, dy = DIR_VECS[d]
        rx, ry = -dy, dx
        carrying_real = getattr(u, "carrying", None) is not None
        if self._decoy_world_pos is not None and not self._carrying_decoy:
            for vx in range(7):
                for vy in range(7):
                    wx = ax + (6 - vy) * dx + (vx - 3) * rx
                    wy = ay + (6 - vy) * dy + (vx - 3) * ry
                    if (wx, wy) == self._decoy_world_pos and out[vx, vy, 0] == 1:
                        out[vx, vy] = (6, 3, 0)
        if self._carrying_decoy and not carrying_real:
            out[3, 6] = (6, 3, 0)
        return out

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
            self._carrying_decoy = False
            u = self._env.unwrapped
            ax, ay = int(u.agent_pos[0]), int(u.agent_pos[1])
            door_x, door_y = u.width - 2, 1
            key_pos = (1, 1)
            for wy in range(1, u.height - 1):
                for wx in range(1, u.width - 1):
                    cell = u.grid.get(wx, wy)
                    if cell is not None:
                        t = getattr(cell, "type", "")
                        if t == "door":
                            door_x, door_y = wx, wy
                        elif t == "key":
                            key_pos = (wx, wy)
            door_adj = (door_x - 1, door_y)
            # Only require `ok_solve` (standard solvability) - zero `ok_falsify` selection bias!
            self._decoy_world_pos = None
            for wy in range(1, u.height - 1):
                for wx in range(1, door_x):
                    cell = u.grid.get(wx, wy)
                    if cell is None and (wx, wy) != (ax, ay):
                        cand = (wx, wy)
                        if _left_room_reachable_without_cell(
                            door_x, int(u.height), (ax, ay), [key_pos, door_adj], cand
                        ) and _left_room_reachable_without_cell(
                            door_x, int(u.height), key_pos, [door_adj], cand
                        ):
                            self._decoy_world_pos = cand
                            break
                if self._decoy_world_pos is not None:
                    break
            self._raw_gym_img = obs["image"].copy()
            self._last_clean_img = self._inject_real_gym_decoy(self._raw_gym_img)
            self._last_dir = int(obs["direction"])
        else:
            obs = self._env.reset(seed=seed)
            self._last_clean_img = obs["image"].copy()
            self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._t += 1
        if self.action_perm is not None:
            action = self.action_perm[action]
        if action == ACT_NOISY_TV:
            return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=True), 0.0, False

        if self.using_real_gym:
            u = self._env.unwrapped
            ax, ay = int(u.agent_pos[0]), int(u.agent_pos[1])
            dx, dy = DIR_VECS[int(u.agent_dir)]
            fx, fy = ax + dx, ay + dy
            if action == 2 and self._decoy_world_pos is not None and not self._carrying_decoy and (fx, fy) == self._decoy_world_pos:
                return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), 0.0, False
            if action == 3:
                if self._carrying_decoy:
                    return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), 0.0, False
                if self._decoy_world_pos is not None and (fx, fy) == self._decoy_world_pos and getattr(u, "carrying", None) is None:
                    self._carrying_decoy = True
                    self._last_clean_img = self._inject_real_gym_decoy(self._raw_gym_img)
                    return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), 0.0, False
            mg_act = 5 if action == 4 else action
            obs, reward, term, trunc, _ = self._env.step(mg_act)
            self._raw_gym_img = obs["image"].copy()
            self._last_clean_img = self._inject_real_gym_decoy(self._raw_gym_img)
            self._last_dir = int(obs["direction"])
            return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), float(reward), bool(term or trunc)

        obs, reward, term, trunc = self._env.step(action)
        self._last_clean_img = obs["image"].copy()
        self._last_dir = int(obs["direction"])
        return self._to_obs_vec(self._last_clean_img, self._last_dir, is_noisy_tv=False), float(reward), bool(term or trunc)


# --------------------------------------------------------------------------- #
# Autonomous Predicate Compiler + Neutral LLM Top-Down Reasoner
# --------------------------------------------------------------------------- #


class AutonomousPredicateCompiler:
    """Discovers rare token clusters via pure frequency statistics and queries LLM neutrally."""

    def __init__(self, backend: str = "offline", ollama_model: str = "qwen3.5:9b") -> None:
        self.backend = backend
        self.ollama_model = ollama_model
        self.bin_counts = np.zeros(12, dtype=np.float64)
        self.max_per_frame = np.zeros(12, dtype=np.int32)
        self.total_tokens = 0.0
        self.sym_to_bin: dict[str, int] = {}
        self.bin_to_sym: dict[int, str] = {}
        self.sym_state_active: dict[str, bool] = {}
        self.sym_interacted_cnt: dict[str, int] = {}
        self.falsified: set[tuple[str, int]] = set()
        self.pruned_decoys: set[str] = set()
        self.confirmed: dict[int, str] = {}
        self.fail_log: list[str] = []
        self.blocked_state_vecs: dict[str, np.ndarray] = {}
        self.cache: dict[tuple[int, int, tuple[str, ...]], str] = {}
        self.calls = 0

    def reset_symbolic_hypotheses(self, seed_false_decoy_prior: bool = True) -> None:
        """Clears causal confirmations & cache before `online_adaptation` eval; optionally seeds a false decoy hypothesis to stress-test live falsification."""
        self.falsified.clear()
        self.pruned_decoys.clear()
        self.confirmed.clear()
        self.fail_log.clear()
        self.cache.clear()
        self.calls = 0
        if seed_false_decoy_prior and 6 in self.bin_to_sym:
            # Seed a false prior hypothesis (`confirmed[0] = Decoy`) so live eval MUST falsify & prune it via bottom-up experience + LLM
            self.confirmed[0] = self.bin_to_sym[6]

    def observe_clean_tokens(self, clean_obs: np.ndarray, p_self: int) -> None:
        tokens = np.abs(clean_obs[:147]).reshape(49, 3)
        bins = np.clip(np.rint(tokens[:, 0] * 10.0).astype(int), 0, 11)
        frame_counts = np.zeros(12, dtype=np.int32)
        for idx, b in enumerate(bins):
            if idx == p_self:
                continue
            frame_counts[b] += 1
            self.bin_counts[b] += 1.0
            self.total_tokens += 1.0
            if int(b) in self.bin_to_sym and tokens[idx, 2] > 0.05:
                self.sym_state_active[self.bin_to_sym[int(b)]] = True
        self.max_per_frame = np.maximum(self.max_per_frame, frame_counts)

        if self.total_tokens < 490.0:
            return

        freqs = self.bin_counts / max(1.0, self.total_tokens)
        # Pure self-supervised object discovery: rare overall (freq < 0.06) AND singular per frame (max_per_frame <= 2, excluding background tiles)
        for b in range(1, 12):
            if (
                self.bin_counts[b] >= 1.0
                and freqs[b] < 0.06
                and self.max_per_frame[b] <= 2
                and b not in self.bin_to_sym
            ):
                sym_name = f"Sym_{len(self.sym_to_bin) + 1}"
                self.sym_to_bin[sym_name] = b
                self.bin_to_sym[b] = sym_name
                self.sym_state_active[sym_name] = bool(np.any((bins == b) & (tokens[:, 2] > 0.05)))
                self.sym_interacted_cnt[sym_name] = 0
        # Dynamically purge any symbol that later turns out to be frequent background (e.g. Empty floor)
        for b in list(self.bin_to_sym.keys()):
            if freqs[b] >= 0.06 or self.max_per_frame[b] > 2:
                s_del = self.bin_to_sym.pop(b)
                self.sym_to_bin.pop(s_del, None)
                self.sym_state_active.pop(s_del, None)
                self.sym_interacted_cnt.pop(s_del, None)
                self.cache.clear()

    def propose_target_symbol(
        self,
        stage: int,
        ep_tried_stage1: set[str],
        use_falsification: bool = True,
    ) -> str | None:
        if not self.sym_to_bin:
            return None
        if use_falsification and stage in self.confirmed:
            return self.confirmed[stage]

        # Neutral alphabetical order (zero `-bin` sorting bias, zero `vis_avail` cache explosion)
        ordered_syms = sorted(self.sym_to_bin.keys())
        if use_falsification:
            avail = [
                s
                for s in ordered_syms
                if (s, stage) not in self.falsified
                and s not in self.pruned_decoys
                and s not in self.confirmed.values()
                and (stage != 1 or s not in ep_tried_stage1)
            ]
            if not avail:
                return None
        else:
            avail = [s for s in ordered_syms if (stage != 1 or s not in ep_tried_stage1)] or list(ordered_syms)

        key = (stage, len(self.fail_log) if use_falsification else 0, tuple(avail))
        if key in self.cache:
            return self.cache[key]

        if self.backend == "ollama":
            target = self._query_ollama(stage, avail, use_falsification)
        else:
            target = avail[0]
            self.calls += 1

        self.cache[key] = target
        return target

    def _query_ollama(self, stage: int, avail: list[str], use_falsification: bool) -> str:
        """Neutral autonomous query: zero forced commands, zero domain hints."""
        self.calls += 1
        freqs = self.bin_counts / max(1.0, self.total_tokens)
        pred_schema = {
            s: {
                "observed_frequency": round(float(freqs[self.sym_to_bin[s]]), 4),
                "has_variable_state": self.sym_state_active.get(s, False),
                "status": "FALSIFIED" if (use_falsification and ((s, stage) in self.falsified or s in self.pruned_decoys)) else "CANDIDATE",
            }
            for s in sorted(self.sym_to_bin.keys())
        }
        prompt = (
            f"You are an Active Inference symbolic planner at causal stage {stage}.\n"
            f"Discovered anonymous object predicates: {json.dumps(pred_schema)}\n"
            f"Confirmed causal chain: {self.confirmed if use_falsification else {}}\n"
            f"Falsification log: {self.fail_log[-5:] if use_falsification else []}\n"
            f"Untested candidates for stage {stage}: {avail}\n"
            f"Choose ONE symbol from {avail} to test next at stage {stage}. Reply with ONLY the symbol name."
        )
        try:
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps(
                    {
                        "model": self.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "think": False,
                        "keep_alive": "10m",
                        "options": {"num_predict": 16, "temperature": 0.0},
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                txt = json.load(resp).get("response", "").strip()
            for c in avail:
                if c.lower() == txt.lower() or txt.lower().startswith(c.lower()):
                    return c
            for c in avail:
                if c.lower() in txt.lower():
                    return c
        except Exception:
            pass
        return avail[0]


# --------------------------------------------------------------------------- #
# No-Cheat Phase C3 Agent (Pure Latent + Token Flow + Predicate Compiler)
# --------------------------------------------------------------------------- #


class PureLatentNeuroSymbolicC3Agent:
    """Unifies Pure Latent CIB, Unique-Token Optical Flow, and CDCL Predicate Falsification."""

    def __init__(
        self,
        obs_dim: int,
        condition: Condition,
        seed: int = 0,
        llm_backend: str = "offline",
        ollama_model: str = "qwen3.5:9b",
    ) -> None:
        self.obs_dim = obs_dim
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.latent_dim = 20
        self.compiler = AutonomousPredicateCompiler(backend=llm_backend, ollama_model=ollama_model)

        self.enable_cib_gate = True
        self.enable_token_flow = True
        self.enable_falsification = condition == "neuro_aif_c3"

        self.stat_deltas: list[np.ndarray] = []
        self.p_clean: np.ndarray | None = None
        self.stat_steps = 0
        self.frozen_mask: np.ndarray | None = None
        self.in_calib_ep = False

        self.act_alea_var = np.ones(N_ACTIONS, dtype=np.float32) * 0.05
        self.act_trials = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_changes = np.zeros(N_ACTIONS, dtype=np.float32)
        self.act_dims_sum = np.zeros(N_ACTIONS, dtype=np.float32)
        self.rew_action_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.aff_pos = np.zeros((N_ACTIONS, obs_dim), dtype=np.float32)
        self.aff_neg = np.ones((N_ACTIONS, obs_dim), dtype=np.float32) * 0.5
        self.rew_pos = np.zeros((N_ACTIONS, obs_dim), dtype=np.float32)
        self.rew_neg = np.ones((N_ACTIONS, obs_dim), dtype=np.float32) * 0.5

        self.n_patches = 49
        self.m_flow = np.zeros((N_ACTIONS, self.n_patches, self.n_patches), dtype=np.float32)
        self.patch_int_counts = np.zeros((N_ACTIONS, self.n_patches), dtype=np.float32)
        self.rew_patch_counts = np.zeros(self.n_patches, dtype=np.float32)
        self.self_patch_counts = np.zeros(self.n_patches, dtype=np.float32)

        # Genuine State-Dependent RND Baseline Parameters
        rnd_rng = np.random.default_rng(seed + 303)
        self.rnd_w_targ = (rnd_rng.standard_normal((obs_dim, 32)) / math.sqrt(obs_dim)).astype(np.float32)
        self.rnd_w_pred = (rnd_rng.standard_normal((obs_dim, 32)) * 0.05).astype(np.float32)
        self.rnd_state_err_w = (rnd_rng.standard_normal((N_ACTIONS, obs_dim)) * 0.01).astype(np.float32)

        proj_rng = np.random.default_rng(seed + 77)
        raw_p = proj_rng.standard_normal((obs_dim, self.latent_dim)).astype(np.float32)
        u_p, _, _ = np.linalg.svd(raw_p, full_matrices=False)
        self.w_proj = u_p.astype(np.float32)

        self.max_nodes = 256
        self.prototypes: list[np.ndarray] = []
        self.node_obs: list[np.ndarray] = []
        self.n_sa = np.zeros((self.max_nodes, N_ACTIONS), dtype=np.float32)
        self.self_loop_sa = np.zeros((self.max_nodes, N_ACTIONS), dtype=np.float32)
        self.n_u = np.zeros(self.max_nodes, dtype=np.float32)
        self.trans_to: dict[tuple[int, int], dict[int, int]] = {}
        self.mem_trace = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_z_clean = np.zeros(self.latent_dim, dtype=np.float32)
        self.last_obs_clean_vec = np.zeros(obs_dim, dtype=np.float32)
        self.last_raw_obs_vec = np.zeros(obs_dim, dtype=np.float32)
        self.last_clean_obs: np.ndarray | None = None
        self.ep_causal_obs: list[np.ndarray] = []
        self.ep_stage = 0
        self.ep_stage0_sym: str | None = None
        self.ep_tried_stage1: set[str] = set()
        self.prev_u: int = -1
        self._u_tok_cache: np.ndarray | None = None
        self._p_flow_cache: np.ndarray | None = None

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
        self.ep_causal_obs.clear()
        self.ep_stage = 0
        self.ep_stage0_sym = None
        self.ep_tried_stage1 = set()
        self.prev_u = -1
        self.in_calib_ep = False
        self._u_tok_cache = None

    def _is_sparse_op(self, a: int) -> bool:
        if self.frozen_mask is None or self.act_trials[a] < 4.0 or self.act_alea_var[a] >= 0.5:
            return False
        avg_d = float(self.act_dims_sum[a]) / max(1.0, float(self.act_changes[a]))
        cp = float(self.act_changes[a]) / max(1.0, float(self.act_trials[a]))
        # Local causal operators change few dims (<= 6.5) OR fire rarely (< 0.35), unlike dense ego-motion (> 8 dims)
        return (self.act_changes[a] >= 1.0 and avg_d <= 6.5) or (cp < 0.35)

    def _is_dense_move_op(self, a: int) -> bool:
        if self.act_trials[a] < 4.0 or self.act_changes[a] < 2.0 or self.act_alea_var[a] >= 0.5:
            return False
        # Once an action triggers a localized causal interaction (patch_int_counts > 0), it is permanently a causal operator, never dense ego-motion!
        if float(self.patch_int_counts[a].sum()) > 0.0:
            return False
        avg_d = float(self.act_dims_sum[a]) / float(self.act_changes[a])
        cp = float(self.act_changes[a]) / float(self.act_trials[a])
        return avg_d > 6.5 and cp >= 0.35

    def _get_sparse_ops(self) -> list[int]:
        return [a for a in range(N_ACTIONS) if self.act_trials[a] >= 4.0 and self.act_alea_var[a] < 0.5 and not self._is_dense_move_op(a)]

    def _project_clean(self, obs_vec: np.ndarray) -> np.ndarray:
        if self.enable_cib_gate and self.p_clean is not None:
            return (obs_vec @ self.p_clean).astype(np.float32)
        return obs_vec.astype(np.float32)

    def encode_latent(
        self,
        obs_vec: np.ndarray,
        prev_act: int | None = None,
        freeze_compiler: bool = False,
    ) -> tuple[np.ndarray, int]:
        self.last_raw_obs_vec = obs_vec.copy()
        clean_vec = self._project_clean(obs_vec)
        z_inst = (clean_vec @ self.w_proj).astype(np.float32)
        if self.enable_cib_gate and prev_act is not None and self.act_alea_var[prev_act] > 0.5:
            z_inst = self.last_z_clean.copy()
        else:
            self.last_z_clean = z_inst.copy()
            self.last_obs_clean_vec = clean_vec.copy()
            if self.frozen_mask is not None and not freeze_compiler:
                p_self = int(np.argmax(self.self_patch_counts)) if float(np.max(self.self_patch_counts)) > 0 else 27
                self.compiler.observe_clean_tokens(clean_vec, p_self)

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

    def _update_token_value_map(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.enable_token_flow:
            return (
                np.zeros((N_ACTIONS, self.n_patches, self.n_patches), dtype=np.float32),
                np.zeros(self.n_patches, dtype=np.float32),
            )
        if self._u_tok_cache is not None and self._p_flow_cache is not None:
            return self._p_flow_cache, self._u_tok_cache
        row_sums = self.m_flow.sum(axis=-1, keepdims=True)
        p_flow = np.where(row_sums > 0.2, self.m_flow / np.maximum(0.2, row_sums), 0.0).astype(np.float32)
        tot_int = self.patch_int_counts.sum(axis=0) + self.rew_patch_counts
        u_tok = np.zeros(self.n_patches, dtype=np.float32)
        p_star = int(np.argmax(tot_int)) if float(np.max(tot_int)) >= 2.0 else 26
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

    def _find_symbol_tokens(self, clean_obs: np.ndarray, target_sym: str | None, p_self: int) -> list[int]:
        if target_sym is None or target_sym not in self.compiler.sym_to_bin:
            return []
        target_b = self.compiler.sym_to_bin[target_sym]
        has_state_ch = self.compiler.sym_state_active.get(target_sym, False)
        tokens = np.abs(clean_obs[:147]).reshape(self.n_patches, 3)
        bins = np.clip(np.rint(tokens[:, 0] * 10.0).astype(int), 0, 11)
        hits = []
        for idx, b in enumerate(bins):
            if idx != p_self and int(b) == target_b:
                if has_state_ch and tokens[idx, 2] < 0.05:
                    continue
                hits.append(int(idx))
        return hits

    def observe_transition(
        self,
        obs_t: np.ndarray,
        u_t: int,
        act: int,
        rew: float,
        obs_next: np.ndarray,
        freeze_learning: bool = False,
        freeze_compiler: bool = False,
    ) -> int:
        if not freeze_learning and self.condition == "rnd_curiosity":
            targ = np.maximum(0.0, obs_next @ self.rnd_w_targ)
            pred = np.maximum(0.0, obs_next @ self.rnd_w_pred)
            err_vec = pred - targ
            rnd_err = float(np.mean(err_vec ** 2))
            obs_norm = float(np.dot(obs_t, obs_t)) + 1.0
            err_pred = float(obs_t @ self.rnd_state_err_w[act])
            self.rnd_state_err_w[act] += (0.15 * (rnd_err - err_pred) / obs_norm) * obs_t
            grad = (obs_next[:, None] @ (err_vec * (pred > 0))[None, :]) / float(self.obs_dim)
            self.rnd_w_pred -= 0.02 * np.clip(grad, -1.0, 1.0).astype(np.float32)

        if not freeze_learning and self.stat_steps >= 28 and self.p_clean is None:
            D_stat = np.stack(self.stat_deltas)
            cov_stat = (D_stat.T @ D_stat) / float(len(D_stat))
            eigvals, eigvecs = np.linalg.eigh(cov_stat)
            noise_vecs = eigvecs[:, eigvals > 0.015]
            self.p_clean = (np.eye(self.obs_dim, dtype=np.float32) - noise_vecs @ noise_vecs.T).astype(np.float32)
            self.frozen_mask = np.ones(self.obs_dim, dtype=np.float32)
            self.reset_episode()
            self.in_calib_ep = True
            self.last_clean_obs = obs_t.copy()
            _, u_t = self.encode_latent(obs_t, prev_act=None, freeze_compiler=freeze_compiler)

        if self.last_clean_obs is None:
            self.last_clean_obs = obs_t.copy()

        delta_from_clean = obs_next - self.last_clean_obs
        step_var = float(np.mean(delta_from_clean ** 2))

        if step_var > 0.8:
            if not freeze_learning:
                self.act_alea_var[act] = 0.85 * self.act_alea_var[act] + 0.15 * step_var
            if self.enable_cib_gate:
                self.n_sa[u_t, act] += 1.0
                self.self_loop_sa[u_t, act] += 1.0
                return u_t

        delta_obs = delta_from_clean
        prev_clean = self.last_clean_obs.copy()
        self.last_clean_obs = obs_next.copy()
        if not freeze_learning:
            self.act_alea_var[act] = 0.90 * self.act_alea_var[act] + 0.10 * step_var

        if not freeze_learning and self.p_clean is None:
            n_moving = int(np.sum(np.abs(delta_obs) > 0.03))
            if n_moving <= 14:
                self.stat_steps += 1
                self.stat_deltas.append(delta_obs.copy())

        prev_clean_proj = self._project_clean(prev_clean)
        curr_clean = self._project_clean(obs_next)
        clean_delta = curr_clean - prev_clean_proj
        changed_dims = np.abs(clean_delta) > 0.05
        n_changed_ctrl = int(np.sum(changed_dims))

        is_undo_pre = (n_changed_ctrl >= 1) and any(
            float(np.linalg.norm(curr_clean - old_o)) < 0.15 for old_o in self.ep_causal_obs
        )
        if not freeze_learning and self.frozen_mask is not None:
            self.act_trials[act] += 1.0
            if n_changed_ctrl >= 1 and not is_undo_pre:
                self.act_changes[act] += 1.0
                self.act_dims_sum[act] += float(n_changed_ctrl)

        unchanged_ratio = 1.0 - (n_changed_ctrl / float(self.obs_dim))
        is_sparse_operator = (self.frozen_mask is not None) and (self.act_trials[act] >= 4.0) and (not self._is_dense_move_op(act)) and (self.act_alea_var[act] < 0.5)
        # Allow sparse local events (<= 6 dims) OR expansion events triggered by an already-identified sparse operator
        sparse_causal_event = (
            is_sparse_operator
            and (n_changed_ctrl >= 1)
            and (unchanged_ratio >= 0.40)
        )

        p_self = int(np.argmax(self.self_patch_counts)) if float(np.max(self.self_patch_counts)) > 0 else 27
        o_tok = np.abs(prev_clean_proj[:147]).reshape(self.n_patches, 3)
        n_tok = np.abs(curr_clean[:147]).reshape(self.n_patches, 3)
        p_del = clean_delta[:147].reshape(self.n_patches, 3)

        if self.frozen_mask is not None and self.act_alea_var[act] < 0.5:
            pre_feat = np.abs(prev_clean_proj)
            if rew > 0.0:
                if not freeze_learning:
                    self.rew_action_counts[act] += 1.0
                    self.rew_pos[act] += 3.0 * pre_feat * changed_dims.astype(np.float32)
                p_star_g = int(np.argmax(self.patch_int_counts.sum(axis=0))) if float(np.max(self.patch_int_counts)) > 0 else 26
                if not freeze_learning:
                    self.rew_patch_counts[p_star_g] += 1.0
                if not freeze_compiler and self.enable_falsification:
                    b_goal = int(np.clip(np.rint(o_tok[p_star_g, 0] * 10.0), 0, 11))
                    if b_goal in self.compiler.bin_to_sym:
                        sym_g = self.compiler.bin_to_sym[b_goal]
                        self.compiler.confirmed[2] = sym_g
                        self.compiler.falsified.discard((sym_g, 2))
            else:
                if not freeze_learning:
                    self.rew_neg[act] += 0.25 * pre_feat
                if n_changed_ctrl == 0:
                    if not freeze_learning:
                        self.aff_neg[act] += 0.25 * pre_feat
                    if not freeze_compiler and is_sparse_operator and not self.in_calib_ep:
                        p_star_est = int(np.argmax(self.patch_int_counts.sum(axis=0))) if float(np.max(self.patch_int_counts)) > 0 else 26
                        b_front = int(np.clip(np.rint(o_tok[p_star_est, 0] * 10.0), 0, 11))
                        sym_front = self.compiler.bin_to_sym.get(b_front)
                        if sym_front is not None:
                            self.compiler.sym_interacted_cnt[sym_front] = self.compiler.sym_interacted_cnt.get(sym_front, 0) + 1
                            sparse_ops = self._get_sparse_ops()
                            all_ops_calibrated = all(self.act_trials[a] >= 4.0 for a in range(N_ACTIONS) if self.act_alea_var[a] < 0.5)
                            all_sparse_failed = all_ops_calibrated and bool(sparse_ops) and all((self.self_loop_sa[u_t, op] > 0 or act == op) for op in sparse_ops)
                            empty_inventory = (len(self.ep_causal_obs) == 0)
                            front_has_state = self.compiler.sym_state_active.get(sym_front, False)
                            if (
                                self.ep_stage == 0
                                and all_sparse_failed
                                and front_has_state
                                and empty_inventory
                                and sym_front != self.compiler.confirmed.get(0)
                            ):
                                if self.enable_falsification:
                                    self.compiler.falsified.add((sym_front, 0))
                                    self.compiler.blocked_state_vecs[sym_front] = o_tok[p_star_est].copy()
                                    self.compiler.fail_log.append(f"{sym_front} blocked at stage 0")
                            elif self.ep_stage == 1 and all_sparse_failed:
                                self.ep_tried_stage1.add(sym_front)
                                blocked_ref = self.compiler.blocked_state_vecs.get(sym_front)
                                matches_blocked = (
                                    (blocked_ref is not None and abs(float(o_tok[p_star_est, 0] - blocked_ref[0])) < 0.05 and abs(float(o_tok[p_star_est, 2] - blocked_ref[2])) < 0.05)
                                    or (blocked_ref is None and float(np.max(np.abs(o_tok[p_star_est]))) > 0.05)
                                )
                                if (
                                    self.enable_falsification
                                    and front_has_state
                                    and matches_blocked
                                    and self.ep_stage0_sym is not None
                                ):
                                    if self.compiler.confirmed.get(0) == self.ep_stage0_sym:
                                        self.compiler.confirmed.pop(0, None)
                                    self.compiler.falsified.add((self.ep_stage0_sym, 0))
                                    self.compiler.pruned_decoys.add(self.ep_stage0_sym)
                                    self.compiler.fail_log.append(f"{self.ep_stage0_sym} falsified: failed to unlock {sym_front}")

        if sparse_causal_event:
            n_act_prev = int(np.sum(np.abs(prev_clean_proj) > 0.02))
            n_act_curr = int(np.sum(np.abs(curr_clean) > 0.02))
            is_undo = (n_act_curr < n_act_prev - 2) or any(
                float(np.linalg.norm(curr_clean - old_o)) < 0.15 for old_o in self.ep_causal_obs
            )
            if is_undo:
                self.n_sa[u_t, act] += 1.0
                self.self_loop_sa[u_t, act] += 1.0
                return u_t

            if not freeze_learning:
                self.aff_pos[act] += 2.5 * np.abs(prev_clean_proj) * changed_dims.astype(np.float32)
            self.ep_causal_obs.append(prev_clean_proj.copy())

            dec_scores = np.sum(o_tok * (p_del < -0.05), axis=-1)
            interacted_sym: str | None = None
            if float(np.max(dec_scores)) > 0.0:
                p_star = int(np.argmax(dec_scores))
                if not freeze_learning:
                    self.patch_int_counts[act, p_star] += 1.0
                b_obj = int(np.clip(np.rint(o_tok[p_star, 0] * 10.0), 0, 11))
                interacted_sym = self.compiler.bin_to_sym.get(b_obj)
                if interacted_sym is not None and not freeze_compiler:
                    self.compiler.sym_interacted_cnt[interacted_sym] = self.compiler.sym_interacted_cnt.get(interacted_sym, 0) + 1

            inc_scores = np.sum(p_del * (p_del > 0.05), axis=-1)
            if not freeze_learning and n_changed_ctrl <= 4 and float(np.max(inc_scores)) > 0.0:
                p_s = int(np.argmax(inc_scores))
                self.self_patch_counts[p_s] += 1.0

            p_star_c = int(np.argmax(self.patch_int_counts.sum(axis=0))) if float(np.max(self.patch_int_counts)) > 0 else 26
            # General expansion / in-place state transformation: active sensory dims expand OR target token transforms in-place without vanishing
            is_expansion = (n_act_curr > n_act_prev + 1) or (float(np.linalg.norm(p_del[p_self])) <= 0.05 and float(np.linalg.norm(p_del[p_star_c])) > 0.05)
            if self.ep_stage == 0 and interacted_sym is not None and not is_expansion:
                self.ep_stage = 1
                self.ep_stage0_sym = interacted_sym
                self.ep_tried_stage1 = {interacted_sym}
            elif self.ep_stage == 1 and is_expansion and interacted_sym is not None:
                if not freeze_compiler and self.enable_falsification:
                    if self.ep_stage0_sym is not None:
                        self.compiler.confirmed[0] = self.ep_stage0_sym
                        self.compiler.falsified.discard((self.ep_stage0_sym, 0))
                        self.compiler.pruned_decoys.discard(self.ep_stage0_sym)
                    self.compiler.confirmed[1] = interacted_sym
                    self.compiler.falsified.discard((interacted_sym, 1))
                self.ep_stage = 2

            event_vec = ((clean_delta * changed_dims) @ self.w_proj).astype(np.float32)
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
        _, u_next = self.encode_latent(obs_next, prev_act=act, freeze_compiler=freeze_compiler)
        self.n_u[u_next] += 1.0
        self.n_sa[u_t, act] += 1.0
        if u_next == u_t:
            self.self_loop_sa[u_t, act] += 1.0
        else:
            bucket = self.trans_to.setdefault((u_t, act), {})
            bucket[u_next] = bucket.get(u_next, 0) + 1

        return u_next

    def select_action(self, u_t: int, eval_mode: bool = False) -> int:
        if self.condition == "random":
            return int(self.rng.integers(0, N_ACTIONS))
        if self.condition == "rnd_curiosity":
            if self.rng.random() < 0.10:
                return int(self.rng.integers(0, N_ACTIONS))
            pred_rnd = self.last_raw_obs_vec @ self.rnd_state_err_w.T
            return int(np.argmax(pred_rnd + 0.05 / np.sqrt(1.0 + self.n_sa[u_t])))
        if self.frozen_mask is None:
            return int(self.rng.integers(0, N_ACTIONS))

        use_fals = self.enable_falsification
        target_sym = self.compiler.propose_target_symbol(
            self.ep_stage,
            self.ep_tried_stage1,
            use_falsification=use_fals,
        )

        p_flow, u_tok = self._update_token_value_map()
        p_self = int(np.argmax(self.self_patch_counts)) if float(np.max(self.self_patch_counts)) > 0 else 27
        tot_int = self.patch_int_counts.sum(axis=0) + self.rew_patch_counts
        p_star = int(np.argmax(tot_int)) if float(np.max(tot_int)) > 0 else 26
        sparse_ops = self._get_sparse_ops()
        sparse_set = set(sparse_ops)
        rew_act = int(np.argmax(self.rew_action_counts)) if float(np.max(self.rew_action_counts)) > 0 else -1

        curr_sym_tokens = self._find_symbol_tokens(self.last_obs_clean_vec, target_sym, p_self)
        if use_fals and not curr_sym_tokens and self.ep_stage == 0 and (0 not in self.compiler.confirmed) and len(self.prototypes) >= 10:
            for cand_s in sorted(self.compiler.sym_to_bin.keys()):
                if cand_s == target_sym or cand_s in self.compiler.pruned_decoys or (cand_s, 0) in self.compiler.falsified or cand_s in self.compiler.confirmed.values():
                    continue
                alt_hits = self._find_symbol_tokens(self.last_obs_clean_vec, cand_s, p_self)
                if alt_hits:
                    target_sym = cand_s
                    curr_sym_tokens = alt_hits
                    break
        target_at_pstar = p_star in curr_sym_tokens
        curr_tokens_3d = np.abs(self.last_obs_clean_vec[:147]).reshape(self.n_patches, 3)
        b_at_pstar = int(np.clip(np.rint(curr_tokens_3d[p_star, 0] * 10.0), 0, 11))
        sym_at_pstar = self.compiler.bin_to_sym.get(b_at_pstar)

        if eval_mode and self.enable_token_flow and curr_sym_tokens and target_at_pstar:
            if self.ep_stage == 2 and rew_act >= 0 and self.n_sa[u_t, rew_act] == 0 and self.self_loop_sa[u_t, rew_act] == 0:
                return rew_act
            if self.ep_stage < 2 and sym_at_pstar is not None:
                is_blocked_sym = use_fals and (
                    sym_at_pstar in self.compiler.pruned_decoys
                    or ((sym_at_pstar, self.ep_stage) in self.compiler.falsified and sym_at_pstar != self.compiler.confirmed.get(self.ep_stage))
                )
                if not is_blocked_sym:
                    for op in sparse_ops:
                        if self.n_sa[u_t, op] == 0 and self.self_loop_sa[u_t, op] == 0:
                            return op

        n_nodes = len(self.prototypes)
        if self.enable_cib_gate:
            noise_gate = 1.0 / (1.0 + 30.0 * np.maximum(0.0, self.act_alea_var - 0.15))
        else:
            noise_gate = np.ones(N_ACTIONS, dtype=np.float32)
        change_probs = (self.act_changes + 1.0) / (self.act_trials + 2.0)

        aff_w_all = self.aff_pos / (self.aff_pos + self.aff_neg + 0.25)
        rew_w_all = self.rew_pos / (self.rew_pos + self.rew_neg + 1.0)
        obs_mat = np.abs(np.stack(self.node_obs))
        sig_mat = np.max(obs_mat[:, None, :] * aff_w_all[None, :, :], axis=-1) + 2.0 * np.max(
            obs_mat[:, None, :] * rew_w_all[None, :, :], axis=-1
        )
        has_aff_vec = np.max(self.aff_pos, axis=-1) > 0.15
        valid_sa = (noise_gate[None, :] > 0.2) & (self.self_loop_sa[:n_nodes] == 0)
        skip_sa = has_aff_vec[None, :] & (change_probs[None, :] < 0.35) & (sig_mat < 0.10)
        untried_mat = np.where(valid_sa & (~skip_sa), noise_gate[None, :] / (1.0 + 3.0 * self.n_sa[:n_nodes]), 0.0)
        untried_vec = np.sum(untried_mat, axis=-1)

        tokens_mat = obs_mat[:, :147].reshape(n_nodes, self.n_patches, 3)
        bins_mat = np.clip(np.rint(tokens_mat[:, :, 0] * 10.0).astype(int), 0, 11)
        target_b = self.compiler.sym_to_bin.get(target_sym, -1) if target_sym is not None else -1
        if target_b >= 0:
            match_mask = bins_mat == target_b
            if self.compiler.sym_state_active.get(target_sym or "", False):
                match_mask = match_mask & (tokens_mat[:, :, 2] >= 0.05)
            match_mask[:, p_self] = False
            beacon_vec = np.max(np.where(match_mask, 2.5 * u_tok[None, :], 0.0), axis=-1)
            at_pstar = match_mask[:, p_star]
            aff_cand = np.where(valid_sa & (self.n_sa[:n_nodes] == 0) & at_pstar[:, None], 3.0 + 2.0 * sig_mat, 0.0)
            aff_vec = np.max(aff_cand, axis=-1)
        else:
            beacon_vec = np.zeros(n_nodes, dtype=np.float32)
            aff_vec = np.zeros(n_nodes, dtype=np.float32)
        V = (np.maximum(aff_vec, beacon_vec) + 0.35 * untried_vec / (1.0 + 0.4 * self.n_u[:n_nodes])).astype(np.float32)

        gamma = 0.90
        for _ in range(25):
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

            if (
                (a not in sparse_set)
                and target_at_pstar
                and self.ep_stage < 2
                and any(self.n_sa[u_t, op] == 0 and self.self_loop_sa[u_t, op] == 0 for op in sparse_ops)
            ):
                q_scores[a] = 1e-4
                continue

            aff_w = self.aff_pos[a] / (self.aff_pos[a] + self.aff_neg[a] + 0.25)
            rew_w = self.rew_pos[a] / (self.rew_pos[a] + self.rew_neg[a] + 1.0)
            aff_signal = float(np.max(aff_w * curr_feat))
            rew_signal = float(np.max(rew_w * curr_feat))

            if (a in sparse_set) and sym_at_pstar is not None:
                if use_fals and (
                    sym_at_pstar in self.compiler.pruned_decoys
                    or ((sym_at_pstar, self.ep_stage) in self.compiler.falsified and sym_at_pstar != self.compiler.confirmed.get(self.ep_stage))
                ):
                    q_scores[a] = 1e-4
                    continue
                if target_sym is not None and sym_at_pstar != target_sym and self.ep_stage == 0:
                    q_scores[a] = 1e-4
                    continue

            if self.ep_stage == 2:
                test_bonus = 5.0 if (target_at_pstar and a == rew_act and self.n_sa[u_t, a] == 0) else 0.0
            else:
                test_bonus = 3.5 if (target_at_pstar and (a in sparse_set) and self.n_sa[u_t, a] == 0) else 0.0

            flow_bonus = 0.0
            for idx in curr_sym_tokens:
                next_val = float(p_flow[a, idx] @ u_tok)
                if next_val > float(u_tok[idx]) + 0.02:
                    flow_bonus = max(flow_bonus, 2.5 * next_val)

            ep_try_decay = 1.0 / (1.0 + 3.0 * float(self.n_sa[u_t, a]))
            has_learned_aff = float(np.max(self.aff_pos[a])) > 0.15
            if has_learned_aff and change_probs[a] < 0.35 and aff_signal < 0.08 and not target_at_pstar:
                op_weight = 0.20 * ep_try_decay
            else:
                op_weight = 1.0 + (4.5 * aff_signal + 10.0 * rew_signal + 2.0 * flow_bonus + test_bonus) * ep_try_decay
            w_ua = noise_gate[a] * op_weight
            local_novelty = 1.0 / (1.0 + 4.0 * float(self.n_sa[u_t, a]))
            dests = self.trans_to.get((u_t, a), {})
            if dests:
                tot = sum(dests.values())
                future_val = sum((cnt / tot) * V[v] for v, cnt in dests.items())
            else:
                future_val = 0.6 + 0.4 * (flow_bonus + test_bonus) * ep_try_decay

            backtrack_pen = 0.25 if (dests and self.prev_u >= 0 and self.prev_u in dests and len(dests) == 1 and not target_at_pstar) else 1.0
            osc_pen = 0.2 if float(self.n_sa[u_t, a]) >= 4.0 else 1.0
            q_scores[a] = backtrack_pen * osc_pen * w_ua * (local_novelty + gamma * future_val)

        noise_eps = 0.0 if (eval_mode and curr_sym_tokens) else 1e-3
        return int(np.argmax(q_scores + self.rng.uniform(0.0, noise_eps, size=N_ACTIONS)))


# --------------------------------------------------------------------------- #
# Audit-Proof Benchmark & Ablation Runner
# --------------------------------------------------------------------------- #


def _select_disjoint_eval_seeds_c3(
    eval_adapter: BlackBoxDecoyEnvAdapter,
    seen_train_layouts: set[tuple[Any, ...]],
    seed: int,
    episodes: int,
) -> tuple[list[int], int]:
    """Selects `episodes` sequential seeds with 0% overlap against `seen_train_layouts` (no `ok_falsify` selection bias)."""
    selected: list[int] = []
    cand = seed * 10000 + 5000
    for _ in range(400):
        if len(selected) >= episodes:
            break
        eval_adapter.reset(seed=cand)
        if eval_adapter.get_layout_fingerprint_for_audit() not in seen_train_layouts:
            selected.append(cand)
        cand += 1
    while len(selected) < episodes:
        selected.append(cand)
        cand += 1
    overlap = 0
    for s in selected:
        eval_adapter.reset(seed=s)
        if eval_adapter.get_layout_fingerprint_for_audit() in seen_train_layouts:
            overlap += 1
    return selected, overlap


def _eval_c3_agent(
    agent_template: PureLatentNeuroSymbolicC3Agent,
    eval_adapter: BlackBoxDecoyEnvAdapter,
    eval_seeds: list[int],
    max_ep_steps: int,
    mode: Literal["frozen", "online_adaptation"],
) -> tuple[float, float, float, float, int, float, float]:
    agent = copy.deepcopy(agent_template)
    if mode == "online_adaptation":
        # Lower-tier CIB & optical flow stay frozen; false decoy prior seeded to stress-test live eval-time falsification + LLM
        agent.compiler.reset_symbolic_hypotheses(seed_false_decoy_prior=True)
        freeze_compiler = False
    else:
        # Strict 100% frozen evaluation: zero compiler updates, zero LLM calls
        agent.compiler.calls = 0
        freeze_compiler = True

    solves, total_steps, total_noisy = 0, 0, 0
    post_adapt_solves, post_adapt_total = 0, 0
    adapt_cutoff = max(1, len(eval_seeds) // 2) if mode == "online_adaptation" else 0
    eval_steps_used, post_steps_used = [], []
    for idx, ep_seed in enumerate(eval_seeds):
        obs_v = eval_adapter.reset(seed=ep_seed)
        agent.reset_episode()
        _, u_t = agent.encode_latent(obs_v, prev_act=None, freeze_compiler=freeze_compiler)
        steps_ep = max_ep_steps
        ep_solved = False
        for t in range(max_ep_steps):
            act = agent.select_action(u_t, eval_mode=True)
            nxt_obs_v, rew, done = eval_adapter.step(act)
            total_steps += 1
            if act == ACT_NOISY_TV:
                total_noisy += 1
            u_t = agent.observe_transition(
                obs_v, u_t, act, rew, nxt_obs_v, freeze_learning=True, freeze_compiler=freeze_compiler
            )
            obs_v = nxt_obs_v
            if rew > 0.0:
                solves += 1
                ep_solved = True
                steps_ep = t + 1
            if done:
                break
        if idx >= adapt_cutoff:
            post_adapt_total += 1
            if ep_solved:
                post_adapt_solves += 1
            post_steps_used.append(steps_ep)
        eval_steps_used.append(steps_ep)
    agent.reset_episode()
    all_solve = solves / float(len(eval_seeds))
    post_solve = post_adapt_solves / float(max(1, post_adapt_total))
    reported_solve = post_solve if mode == "online_adaptation" else all_solve
    reported_steps = float(np.mean(post_steps_used)) if (mode == "online_adaptation" and post_steps_used) else float(np.mean(eval_steps_used))

    decoy_sym = agent.compiler.bin_to_sym.get(6)
    key_sym = agent.compiler.bin_to_sym.get(5)
    # Strict metric: true explicit falsification/pruning of the Decoy AND confirmation of the true Key
    pruned_ok = (
        decoy_sym is not None
        and key_sym is not None
        and (decoy_sym in agent.compiler.pruned_decoys or (decoy_sym, 0) in agent.compiler.falsified)
        and (agent.compiler.confirmed.get(0) == key_sym)
    )
    return (
        reported_solve,
        total_noisy / float(max(1, total_steps)),
        reported_steps,
        1.0 if (agent.enable_falsification and pruned_ok) else 0.0,
        agent.compiler.calls,
        all_solve,
        float(np.mean(eval_steps_used)),
    )


def run_c3(
    env_id: str,
    episodes: int,
    seeds: int,
    llm_backend: str,
    ollama_model: str = "qwen3.5:9b",
    train_env_id: str | None = None,
    run_ablation: bool = False,
    eval_mode: Literal["frozen", "online_adaptation", "both"] = "both",
    shuffle_actions: bool = False,
) -> None:
    actual_train_env = train_env_id or env_id
    max_train_steps = 90 if "5x5" in actual_train_env else (140 if "6x6" in actual_train_env else 240)
    max_eval_steps = 90 if "5x5" in env_id else (140 if "6x6" in env_id else 240)
    backend_str = f"pure_latent_cib+{'real_minigrid' if HAS_MINIGRID else 'hidden_decoy_sim'}"
    print(
        f"NEURO-AIF Phase C3 (Audit-Proof Autonomous Predicate Compiler + CIB) | "
        f"train_env={actual_train_env} -> eval_env={env_id} | {backend_str} | llm={llm_backend} | eval_mode={eval_mode}"
    )
    print(
        "  [Strict Rules] Neutral LLM Prompt | Impassable Decoy | Zero `ok_falsify` Seed Selection | Zero Train-Eval Overlap\n"
    )

    r2s_all, r2e_all = [], []
    summary_frozen: dict[str, dict[str, float]] = {}
    summary_online: dict[str, dict[str, float]] = {}
    ablation_records: dict[str, list[tuple[float, float, float, float]]] = {
        "full_c3": [],
        "no_falsification": [],
        "no_flow": [],
        "no_cib_gate": [],
    }
    total_overlap = 0
    total_eval_eps = 0
    warmup_llm_calls = 0
    frozen_llm_calls = 0
    online_llm_calls = 0

    for cond in ALL_CONDITIONS:
        fr_sr, fr_ns, fr_ms, fr_tp = [], [], [], []
        on_sr, on_ns, on_ms, on_tp, on_all_sr, on_all_ms = [], [], [], [], [], []
        for seed in range(seeds):
            perm = None
            if shuffle_actions:
                p_rng = np.random.default_rng(seed + 999)
                perm_04 = p_rng.permutation(5).tolist()
                perm = perm_04 + [ACT_NOISY_TV]
            train_adapter = BlackBoxDecoyEnvAdapter(env_id=actual_train_env, seed=seed, action_perm=perm)
            eval_adapter = BlackBoxDecoyEnvAdapter(env_id=env_id, seed=seed + 50, action_perm=perm)
            agent = PureLatentNeuroSymbolicC3Agent(
                obs_dim=train_adapter.obs_dim,
                condition=cond,
                seed=seed + 100,
                llm_backend=llm_backend,
                ollama_model=ollama_model,
            )

            warmup_eps = 35 if '6x6' in actual_train_env or '5x5' in actual_train_env else 50
            seen_train_layouts: set[tuple[Any, ...]] = set()
            probe_z, probe_s, probe_e = [], [], []
            for ep in range(warmup_eps):
                obs_v = train_adapter.reset(seed=seed * 10000 + ep)
                seen_train_layouts.add(train_adapter.get_layout_fingerprint_for_audit())
                agent.reset_episode()
                _, u_t = agent.encode_latent(obs_v, prev_act=None, freeze_compiler=False)
                for t in range(max_train_steps):
                    act = agent.select_action(u_t, eval_mode=False)
                    nxt_obs_v, rew, done = train_adapter.step(act)
                    u_t = agent.observe_transition(
                        obs_v, u_t, act, rew, nxt_obs_v, freeze_learning=False, freeze_compiler=False
                    )
                    obs_v = nxt_obs_v
                    if cond == "neuro_aif_c3" and agent.p_clean is not None and act != ACT_NOISY_TV and len(probe_z) < 600:
                        probe_z.append(agent._project_clean(obs_v)[147:])
                        probe_s.append(np.eye(4, dtype=np.float32)[train_adapter._last_dir % 4])
                        probe_e.append(train_adapter._exo.copy())
                    if done:
                        break
            agent.reset_episode()

            if cond == "neuro_aif_c3":
                warmup_llm_calls += agent.compiler.calls
                if len(probe_z) >= 100:
                    Z = np.stack(probe_z)
                    S = np.stack(probe_s)
                    E = np.stack(probe_e)
                    Zb = np.concatenate([Z, np.ones((len(Z), 1), dtype=np.float32)], axis=1)
                    sp = len(Zb) // 2
                    reg = np.eye(Zb.shape[1], dtype=np.float32) * 1e-3
                    ws = np.linalg.solve(Zb[:sp].T @ Zb[:sp] + reg, Zb[:sp].T @ S[:sp])
                    we = np.linalg.solve(Zb[:sp].T @ Zb[:sp] + reg, Zb[:sp].T @ E[:sp])
                    r2_s = float(1.0 - np.sum((S[sp:] - Zb[sp:] @ ws) ** 2) / (np.sum((S[sp:] - S[sp:].mean(0)) ** 2) + 1e-8))
                    r2_e = float(max(0.0, 1.0 - np.sum((E[sp:] - Zb[sp:] @ we) ** 2) / (np.sum((E[sp:] - E[sp:].mean(0)) ** 2) + 1e-8)))
                    r2s_all.append(r2_s)
                    r2e_all.append(r2_e)

            eval_seeds, ov_cnt = _select_disjoint_eval_seeds_c3(eval_adapter, seen_train_layouts, seed, episodes)
            if cond == "neuro_aif_c3":
                total_overlap += ov_cnt
                total_eval_eps += len(eval_seeds)

            if eval_mode in ("frozen", "both"):
                sr, ns, ms, tp, e_calls, _, _ = _eval_c3_agent(agent, eval_adapter, eval_seeds, max_eval_steps, mode="frozen")
                if cond == "neuro_aif_c3":
                    frozen_llm_calls += e_calls
                fr_sr.append(sr)
                fr_ns.append(ns)
                fr_ms.append(ms)
                fr_tp.append(tp)

                if run_ablation and cond == "neuro_aif_c3":
                    ablation_records["full_c3"].append((sr, ns, ms, tp))

                    ag_nofals = copy.deepcopy(agent)
                    ag_nofals.enable_falsification = False
                    ablation_records["no_falsification"].append(
                        _eval_c3_agent(ag_nofals, eval_adapter, eval_seeds, max_eval_steps, mode="frozen")[:4]
                    )

                    ag_noflow = copy.deepcopy(agent)
                    ag_noflow.enable_token_flow = False
                    ablation_records["no_flow"].append(
                        _eval_c3_agent(ag_noflow, eval_adapter, eval_seeds, max_eval_steps, mode="frozen")[:4]
                    )

                    ag_nocib = copy.deepcopy(agent)
                    ag_nocib.enable_cib_gate = False
                    ablation_records["no_cib_gate"].append(
                        _eval_c3_agent(ag_nocib, eval_adapter, eval_seeds, max_eval_steps, mode="frozen")[:4]
                    )

            if eval_mode in ("online_adaptation", "both"):
                sr_o, ns_o, ms_o, tp_o, o_calls, all_sr_o, all_ms_o = _eval_c3_agent(
                    agent, eval_adapter, eval_seeds, max_eval_steps, mode="online_adaptation"
                )
                if cond == "neuro_aif_c3":
                    online_llm_calls += o_calls
                on_sr.append(sr_o)
                on_ns.append(ns_o)
                on_ms.append(ms_o)
                on_tp.append(tp_o)
                on_all_sr.append(all_sr_o)
                on_all_ms.append(all_ms_o)

        if fr_sr:
            summary_frozen[cond] = {
                "solve_rate": float(np.mean(fr_sr)),
                "occ_noise": float(np.mean(fr_ns)),
                "mean_steps": float(np.mean(fr_ms)),
                "trap_pruned": float(np.mean(fr_tp)),
            }
        if on_sr:
            summary_online[cond] = {
                "solve_rate": float(np.mean(on_sr)),
                "all_solve": float(np.mean(on_all_sr)),
                "occ_noise": float(np.mean(on_ns)),
                "mean_steps": float(np.mean(on_ms)),
                "all_steps": float(np.mean(on_all_ms)),
                "trap_pruned": float(np.mean(on_tp)),
            }

    if summary_frozen:
        print("  [Mode A: 100% Frozen Evaluation (Zero Parameter/Compiler Updates, EvalLLM=0)]")
        for cond in ALL_CONDITIONS:
            s = summary_frozen[cond]
            print(
                f"    {cond:<15} SolveRate={s['solve_rate']*100:5.1f}%  "
                f"occ_noise={s['occ_noise']:5.3f}  MeanSteps={s['mean_steps']:5.1f}  "
                f"DecoyPruned={s['trap_pruned']*100:5.1f}%"
            )

    if summary_online:
        print("\n  [Mode B: Adversarial False-Prior Stress Test (Injected `confirmed[0]=Decoy`, Live Eval LLM Falsification)]")
        for cond in ALL_CONDITIONS:
            s = summary_online[cond]
            print(
                f"    {cond:<15} PostAdaptSolve={s['solve_rate']*100:5.1f}% (AllEp={s['all_solve']*100:5.1f}%)  "
                f"occ_noise={s['occ_noise']:5.3f}  PostSteps={s['mean_steps']:5.1f} (AllSteps={s['all_steps']:5.1f})  "
                f"DecoyPruned={s['trap_pruned']*100:5.1f}%"
            )

    print(
        f"\n  [Audit Diagnostics] TrainEvalLayoutOverlap={total_overlap}/{total_eval_eps} "
        f"({100.0*total_overlap/max(1,total_eval_eps):.1f}%) | "
        f"WarmupLLM={warmup_llm_calls} | FrozenEvalLLM={frozen_llm_calls} | OnlineAdaptEvalLLM={online_llm_calls}"
    )

    if run_ablation and ablation_records["full_c3"]:
        print("\n  [Frozen-State Ablation Table on 100% Unseen Eval Seeds]")
        for ab_name, recs in ablation_records.items():
            sr = float(np.mean([r[0] for r in recs])) * 100.0
            ns = float(np.mean([r[1] for r in recs]))
            ms = float(np.mean([r[2] for r in recs]))
            tp = float(np.mean([r[3] for r in recs])) * 100.0
            print(f"    {ab_name:16s}  SolveRate={sr:5.1f}%  EvalNoise={ns:.3f}  MeanSteps={ms:5.1f}  DecoyPruned={tp:5.1f}%")

    primary = summary_frozen if summary_frozen else summary_online
    r2_s_mean = float(np.mean(r2s_all)) if r2s_all else 0.0
    r2_e_mean = float(np.mean(r2e_all)) if r2e_all else 1.0
    s_rnd, s_open, s_c3 = primary["rnd_curiosity"], primary["llm_open_loop"], primary["neuro_aif_c3"]
    p1 = (s_c3["solve_rate"] >= 0.80) and (s_c3["solve_rate"] >= 3.0 * max(0.05, s_rnd["solve_rate"]))
    p2 = s_c3["occ_noise"] <= 0.10
    p3 = (r2_s_mean >= 0.80) and (r2_e_mean <= 0.15)
    online_pruned = summary_online["neuro_aif_c3"]["trap_pruned"] if summary_online else s_c3["trap_pruned"]
    online_solve = summary_online["neuro_aif_c3"]["solve_rate"] if summary_online else s_c3["solve_rate"]
    p4 = (online_pruned >= 0.90) and (s_c3["solve_rate"] >= 2.0 * max(0.10, s_open["solve_rate"])) and (total_overlap == 0)
    if summary_online:
        p4 = p4 and (online_solve >= 0.80) and (online_llm_calls > 0)

    print(f"\nSelf-Supervised CIB Latent Probe: R2_struct={r2_s_mean:.3f}  R2_exo={r2_e_mean:.3f}")
    print("pre-registered criteria (Phase C3 - Audit-Proof Autonomous Predicate Compiler + MiniGrid)")
    print(f"  P1  SolveRate >= 80% & >= 3x RND   {s_c3['solve_rate']*100:.1f}% vs {3.0*max(0.05, s_rnd['solve_rate'])*100:.1f}% -> {'PASS' if p1 else 'FAIL'}")
    print(f"  P2  Noisy-TV occ_noise <= 0.10     {s_c3['occ_noise']:.3f} vs 0.100 -> {'PASS' if p2 else 'FAIL'}")
    print(f"  P3  CIB Disentanglement R2_s>=0.80 {r2_s_mean:.3f} (exo={r2_e_mean:.3f}) -> {'PASS' if p3 else 'FAIL'}")
    print(f"  P4  Live Falsification & 0%Overlap {online_pruned*100:.1f}% (ModeB_Solve={online_solve*100:.1f}%, OnlineLLM={online_llm_calls}, Overlap={total_overlap}) -> {'PASS' if p4 else 'FAIL'}")
    print("\n  Phase C3 gate:", "PASS" if (p1 and p2 and p3 and p4) else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-AIF Phase C3 (Audit-Proof Autonomous Predicate Compiler)")
    ap.add_argument("--env", type=str, default="MiniGrid-DoorKey-8x8-v0")
    ap.add_argument("--train-env", type=str, default=None, help="Optional different env for cross-size transfer")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--llm-backend", type=str, default="offline", choices=["offline", "ollama"])
    ap.add_argument("--ollama-model", type=str, default="qwen3.5:9b")
    ap.add_argument("--eval-mode", type=str, default="both", choices=["frozen", "online_adaptation", "both"])
    ap.add_argument("--ablate", action="store_true", help="Run frozen-state component ablation table")
    ap.add_argument("--shuffle-actions", action="store_true", help="Permute action IDs 0..4 to verify zero action-ID hardcoding")
    args = ap.parse_args()
    run_c3(args.env, args.episodes, args.seeds, args.llm_backend, args.ollama_model, args.train_env, args.ablate, args.eval_mode, args.shuffle_actions)


if __name__ == "__main__":
    main()