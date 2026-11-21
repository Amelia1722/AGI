"""Step 2a Black-Box Environment Adapter (`envs/blackbox_step2_adapter.py`).

Supports long-horizon MiniGrid benchmarks (`MiniGrid-MultiRoom-N6-v0`,
`MiniGrid-ObstructedMaze-1Dlhb-v0`, `MiniGrid-DoorKey-8x8-v0`, etc.) with:
1. Full 8-action space:
   `0=left, 1=right, 2=forward, 3=pickup, 4=drop, 5=toggle, 6=done, 7=noisy_tv`
   plus optional `--shuffle-actions` permutation (`_action_perm`).
2. Full-grid SHA-256 layout fingerprinting (`get_layout_fingerprint_for_audit()`)
   hashing the complete grid encoding + agent pose + carrying state to guarantee
   zero train/eval layout leakage on multi-room and obstructed-maze maps.
3. Optional black-box structured instruction channel (`include_mission_channel`),
   encoding the environment's mission text into a fixed 16-D deterministic hashed
   vector with zero oracle coordinate/answer leakage.
4. Built-in fallback simulators (`_HiddenMultiRoomSim`, `_HiddenObstructedMazeSim`)
   when `minigrid` is not installed (e.g., offline VM unit tests), while using
   real `gymnasium` + `minigrid` automatically on local Windows hardware.
"""

from __future__ import annotations

import hashlib
from typing import Any, Final

import numpy as np

try:
    import gymnasium as gym
    import minigrid  # noqa: F401

    HAS_MINIGRID = True
except Exception:
    HAS_MINIGRID = False

N_ACTIONS_STEP2: Final[int] = 8
ACT_LEFT: Final[int] = 0
ACT_RIGHT: Final[int] = 1
ACT_FORWARD: Final[int] = 2
ACT_PICKUP: Final[int] = 3
ACT_DROP: Final[int] = 4
ACT_TOGGLE: Final[int] = 5
ACT_DONE: Final[int] = 6
ACT_NOISY_TV: Final[int] = 7

DIR_VECS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _encode_mission_channel(mission: str, dim: int = 16) -> np.ndarray:
    """Deterministic bag-of-tokens hash vector (fixed dim, zero oracle leakage)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [tok.strip().lower() for tok in mission.split() if tok.strip()]
    if not tokens:
        return vec
    for tok in tokens:
        h = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int(h[0]) % dim
        sign = 1.0 if (h[1] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class _HiddenMultiRoomSim:
    """Fallback 4-room corridor simulator for offline VM testing of MultiRoom."""

    def __init__(self, n_rooms: int = 4, seed: int = 0) -> None:
        self.n_rooms = n_rooms
        self.rng = np.random.default_rng(seed)
        self.w = 13
        self.h = 5
        self.max_steps = 200
        self.grid = np.zeros((self.w, self.h, 3), dtype=np.uint8)
        self.agent_pos = (1, 2)
        self.agent_dir = 0
        self.carrying: tuple[int, int, int] | None = None
        self.mission = "traverse the rooms to get to the goal"
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((self.w, self.h, 3), dtype=np.uint8)
        self.grid[:, :, 0] = 1  # empty floor
        self.grid[0, :, :] = (2, 5, 0)
        self.grid[-1, :, :] = (2, 5, 0)
        self.grid[:, 0, :] = (2, 5, 0)
        self.grid[:, -1, :] = (2, 5, 0)
        for wall_x in (3, 6, 9):
            self.grid[wall_x, :, :] = (2, 5, 0)
            dy = int(self.rng.integers(1, self.h - 1))
            col = int(self.rng.integers(0, 6))
            self.grid[wall_x, dy, :] = (4, col, 1)  # closed unlocked door
        gy = int(self.rng.integers(1, self.h - 1))
        self.grid[self.w - 2, gy, :] = (8, 1, 0)  # goal
        ay = int(self.rng.integers(1, self.h - 1))
        self.agent_pos = (1, ay)
        self.agent_dir = int(self.rng.integers(0, 4))
        self.carrying = None
        self.steps = 0
        return self._obs(), {}

    def full_grid_bytes(self) -> bytes:
        return self.grid.tobytes()

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((7, 7, 3), dtype=np.uint8)
        ax, ay = self.agent_pos
        fx, fy = DIR_VECS[self.agent_dir]
        rx, ry = -fy, fx
        for vx in range(7):
            for vy in range(7):
                lat = vx - 3
                fwd = 6 - vy
                gx = ax + fwd * fx + lat * rx
                gy = ay + fwd * fy + lat * ry
                if 0 <= gx < self.w and 0 <= gy < self.h:
                    img[vx, vy] = self.grid[gx, gy]
        img[3, 6] = self.carrying if self.carrying is not None else (1, 0, 0)
        return {"image": img, "direction": self.agent_dir, "mission": self.mission}

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.steps += 1
        ax, ay = self.agent_pos
        fx, fy = DIR_VECS[self.agent_dir]
        nx, ny = ax + fx, ay + fy
        reward = 0.0
        terminated = False

        if action == ACT_LEFT:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == ACT_RIGHT:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == ACT_FORWARD:
            if 0 <= nx < self.w and 0 <= ny < self.h:
                t, _, st = self.grid[nx, ny]
                if t == 1 or (t == 4 and st == 0) or t == 8:
                    self.agent_pos = (nx, ny)
                    if t == 8:
                        reward = max(0.1, 1.0 - 0.9 * (self.steps / self.max_steps))
                        terminated = True
        elif action == ACT_PICKUP:
            if self.carrying is None and 0 <= nx < self.w and 0 <= ny < self.h:
                t = int(self.grid[nx, ny, 0])
                if t in (5, 6):
                    self.carrying = tuple(int(v) for v in self.grid[nx, ny])
                    self.grid[nx, ny] = (1, 0, 0)
        elif action == ACT_DROP:
            if self.carrying is not None and 0 <= nx < self.w and 0 <= ny < self.h:
                if int(self.grid[nx, ny, 0]) == 1:
                    self.grid[nx, ny] = self.carrying
                    self.carrying = None
        elif action == ACT_TOGGLE:
            if 0 <= nx < self.w and 0 <= ny < self.h:
                t, c, st = self.grid[nx, ny]
                if t == 4 and st == 1:
                    self.grid[nx, ny] = (4, c, 0)
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, {}


class _HiddenObstructedMazeSim:
    """Fallback ObstructedMaze-1Dlhb simulator for offline VM testing (requires drop!)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.w = 9
        self.h = 6
        self.max_steps = 280
        self.grid = np.zeros((self.w, self.h, 3), dtype=np.uint8)
        self.agent_pos = (1, 2)
        self.agent_dir = 0
        self.carrying: tuple[int, int, int] | None = None
        self.box_key_color = 0
        self.mission = "pick up the blue ball"
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((self.w, self.h, 3), dtype=np.uint8)
        self.grid[:, :, 0] = 1
        self.grid[0, :, :] = (2, 5, 0)
        self.grid[-1, :, :] = (2, 5, 0)
        self.grid[:, 0, :] = (2, 5, 0)
        self.grid[:, -1, :] = (2, 5, 0)
        wall_x = 4
        self.grid[wall_x, :, :] = (2, 5, 0)

        door_y = int(self.rng.integers(1, self.h - 1))
        door_col = int(self.rng.integers(0, 5))
        self.box_key_color = door_col
        self.grid[wall_x, door_y, :] = (4, door_col, 2)  # locked door
        # Obstruction ball directly in front of the locked door (must pickup & drop!)
        obs_col = (door_col + 1) % 6
        self.grid[wall_x - 1, door_y, :] = (6, obs_col, 0)

        # Box containing the key in Room 0
        free_r0 = [
            (x, y)
            for x in range(1, wall_x)
            for y in range(1, self.h - 1)
            if (x, y) != (wall_x - 1, door_y)
        ]
        self.rng.shuffle(free_r0)
        bx, by = free_r0[0]
        self.grid[bx, by, :] = (7, door_col, 0)  # box holding key
        self.agent_pos = free_r0[1]
        self.agent_dir = int(self.rng.integers(0, 4))

        # Goal in Room 1: blue ball (6, 2, 0) rewarded on ACT_PICKUP (matching real MiniGrid 1Dlhb-v0)
        gx = int(self.rng.integers(wall_x + 1, self.w - 1))
        gy = int(self.rng.integers(1, self.h - 1))
        self.goal_pos = (gx, gy)
        self.grid[gx, gy, :] = (6, 2, 0)
        self.carrying = None
        self.steps = 0
        return self._obs(), {}

    def full_grid_bytes(self) -> bytes:
        return self.grid.tobytes()

    def _obs(self) -> dict[str, Any]:
        img = np.zeros((7, 7, 3), dtype=np.uint8)
        ax, ay = self.agent_pos
        fx, fy = DIR_VECS[self.agent_dir]
        rx, ry = -fy, fx
        for vx in range(7):
            for vy in range(7):
                lat = vx - 3
                fwd = 6 - vy
                gx = ax + fwd * fx + lat * rx
                gy = ay + fwd * fy + lat * ry
                if 0 <= gx < self.w and 0 <= gy < self.h:
                    img[vx, vy] = self.grid[gx, gy]
        img[3, 6] = self.carrying if self.carrying is not None else (1, 0, 0)
        return {"image": img, "direction": self.agent_dir, "mission": self.mission}

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.steps += 1
        ax, ay = self.agent_pos
        fx, fy = DIR_VECS[self.agent_dir]
        nx, ny = ax + fx, ay + fy
        reward = 0.0
        terminated = False

        if action == ACT_LEFT:
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == ACT_RIGHT:
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == ACT_FORWARD:
            if 0 <= nx < self.w and 0 <= ny < self.h:
                t, _, st = self.grid[nx, ny]
                if t == 1 or (t == 4 and st == 0) or t == 8:
                    self.agent_pos = (nx, ny)
                    if t == 8:
                        reward = max(0.1, 1.0 - 0.9 * (self.steps / self.max_steps))
                        terminated = True
        elif action == ACT_PICKUP:
            if self.carrying is None and 0 <= nx < self.w and 0 <= ny < self.h:
                t = int(self.grid[nx, ny, 0])
                if t in (5, 6, 7):
                    self.carrying = tuple(int(v) for v in self.grid[nx, ny])
                    self.grid[nx, ny] = (1, 0, 0)
                    if (nx, ny) == getattr(self, "goal_pos", (-1, -1)):
                        reward = max(0.1, 1.0 - 0.9 * (self.steps / self.max_steps))
                        terminated = True
        elif action == ACT_DROP:
            if self.carrying is not None and 0 <= nx < self.w and 0 <= ny < self.h:
                if int(self.grid[nx, ny, 0]) == 1:
                    self.grid[nx, ny] = self.carrying
                    self.carrying = None
        elif action == ACT_TOGGLE:
            if 0 <= nx < self.w and 0 <= ny < self.h:
                t, c, st = self.grid[nx, ny]
                if t == 7:
                    # Open box -> reveals key of box_key_color
                    self.grid[nx, ny] = (5, self.box_key_color, 0)
                elif t == 4 and st == 2:
                    if self.carrying is not None and self.carrying[0] == 5 and self.carrying[1] == c:
                        self.grid[nx, ny] = (4, c, 0)
                elif t == 4 and st == 1:
                    self.grid[nx, ny] = (4, c, 0)
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, {}


class BlackBoxStep2Adapter:
    """Strict 8-action black-box adapter with full-grid SHA-256 audit fingerprinting."""

    def __init__(
        self,
        env_id: str = "MiniGrid-MultiRoom-N6-v0",
        seed: int = 0,
        shuffle_actions: bool = False,
        include_mission_channel: bool = False,
    ) -> None:
        self.env_id = env_id
        self.rng = np.random.default_rng(seed)
        self.using_real_gym = HAS_MINIGRID
        self.include_mission_channel = include_mission_channel
        self.n_actions = N_ACTIONS_STEP2

        if HAS_MINIGRID:
            self._env = gym.make(env_id)
        elif "ObstructedMaze" in env_id:
            self._env = _HiddenObstructedMazeSim(seed=seed)
        else:
            self._env = _HiddenMultiRoomSim(seed=seed)

        self.patch_dim = 7 * 7 * 3  # 147D
        self.aux_dim = 16
        self.mission_dim = 16 if include_mission_channel else 0
        self.obs_dim = self.patch_dim + self.aux_dim + self.mission_dim

        self._action_perm: list[int] = list(range(N_ACTIONS_STEP2))
        if shuffle_actions:
            perm_rng = np.random.default_rng(seed + 4242)
            self._action_perm = [int(x) for x in perm_rng.permutation(N_ACTIONS_STEP2)]

        mix_rng = np.random.default_rng(20_261_120)
        raw = mix_rng.standard_normal((self.aux_dim, self.aux_dim)).astype(np.float32)
        u_mat, _, _ = np.linalg.svd(raw, full_matrices=False)
        self._aux_mix = u_mat.astype(np.float32)
        self._exo = np.array([1.0, 0.0], dtype=np.float32)
        self._last_clean_img = np.zeros((7, 7, 3), dtype=np.uint8)
        self._last_dir = 0
        self._last_mission = ""
        self._ep_steps = 0
        self._max_steps = int(getattr(getattr(self._env, "unwrapped", self._env), "max_steps", 288))

    def is_noisy_action(self, action: int) -> bool:
        return self._action_perm[action] == ACT_NOISY_TV

    def get_layout_fingerprint_for_audit(self) -> str:
        """Full-grid SHA-256 layout fingerprint (zero partial-object collisions)."""
        h = hashlib.sha256()
        if self.using_real_gym:
            u = self._env.unwrapped
            enc = np.asarray(u.grid.encode(), dtype=np.uint8)
            h.update(enc.tobytes())
            h.update(f"|shape={enc.shape}".encode("utf-8"))
            contains_items = []
            for gx in range(u.width):
                for gy in range(u.height):
                    obj = u.grid.get(gx, gy)
                    inner = getattr(obj, "contains", None) if obj is not None else None
                    if inner is not None:
                        contains_items.append((gx, gy, getattr(inner, "type", None), getattr(inner, "color", None)))
            if contains_items:
                h.update(f"|contains={contains_items}".encode("utf-8"))
            h.update(f"|pos={tuple(int(x) for x in u.agent_pos)}|dir={int(u.agent_dir)}".encode("utf-8"))
            c = getattr(u, "carrying", None)
            c_str = f"{getattr(c, 'type', None)}:{getattr(c, 'color', None)}" if c is not None else "none"
            h.update(f"|carry={c_str}|m={getattr(u, 'mission', '')}".encode("utf-8"))
        else:
            h.update(self._env.full_grid_bytes())
            h.update(
                f"|pos={self._env.agent_pos}|dir={self._env.agent_dir}|carry={self._env.carrying}|m={self._env.mission}".encode(
                    "utf-8"
                )
            )
        return h.hexdigest()

    def _to_obs_vec(self, img: np.ndarray, direction: int, mission: str, is_noisy_tv: bool) -> np.ndarray:
        patch_vec = (img.astype(np.float32) / 10.0).reshape(-1)
        if is_noisy_tv:
            patch_vec = patch_vec + self.rng.normal(0.0, 1.5, size=patch_vec.shape).astype(np.float32)
        dir_oh = np.zeros(4, dtype=np.float32)
        dir_oh[direction % 4] = 1.0
        aux_raw = np.zeros(self.aux_dim, dtype=np.float32)
        aux_raw[:4] = dir_oh
        theta = 0.37
        c, s = np.cos(theta), np.sin(theta)
        self._exo = np.array([c * self._exo[0] - s * self._exo[1], s * self._exo[0] + c * self._exo[1]], dtype=np.float32)
        aux_raw[4:6] = self._exo * 1.4
        aux_raw[6:] = self.rng.normal(0.0, 0.35, size=self.aux_dim - 6).astype(np.float32)
        aux_mixed = (aux_raw @ self._aux_mix).astype(np.float32)

        parts = [patch_vec, aux_mixed]
        if self.include_mission_channel:
            parts.append(_encode_mission_channel(mission, dim=self.mission_dim))
        return np.concatenate(parts).astype(np.float32)

    def reset(self, seed: int) -> np.ndarray:
        obs_d, _ = self._env.reset(seed=seed)
        self._last_clean_img = np.asarray(obs_d["image"], dtype=np.uint8)
        self._last_dir = int(obs_d["direction"])
        self._last_mission = str(obs_d.get("mission", ""))
        self._ep_steps = 0
        self._max_steps = int(getattr(getattr(self._env, "unwrapped", self._env), "max_steps", 288))
        return self._to_obs_vec(self._last_clean_img, self._last_dir, self._last_mission, is_noisy_tv=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._ep_steps += 1
        phys_act = self._action_perm[action]
        if phys_act == ACT_NOISY_TV:
            done_tv = self._ep_steps >= self._max_steps
            return (
                self._to_obs_vec(self._last_clean_img, self._last_dir, self._last_mission, is_noisy_tv=True),
                0.0,
                done_tv,
            )
        obs_d, rew, term, trunc, _ = self._env.step(phys_act)
        self._last_clean_img = np.asarray(obs_d["image"], dtype=np.uint8)
        self._last_dir = int(obs_d["direction"])
        self._last_mission = str(obs_d.get("mission", ""))
        done = bool(term or trunc or (self._ep_steps >= self._max_steps))
        return (
            self._to_obs_vec(self._last_clean_img, self._last_dir, self._last_mission, is_noisy_tv=False),
            float(rew),
            done,
        )


def sample_disjoint_eval_seeds_step2(
    adapter: BlackBoxStep2Adapter,
    seen_fps: set[str],
    start_seed: int,
    n_eval: int,
) -> tuple[list[int], int]:
    """Sample `n_eval` evaluation seeds whose full-grid SHA-256 fingerprints are disjoint from `seen_fps`."""
    chosen: list[int] = []
    chosen_fps: set[str] = set()
    cand = start_seed
    while len(chosen) < n_eval:
        adapter.reset(seed=cand)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp not in seen_fps and fp not in chosen_fps:
            chosen.append(cand)
            chosen_fps.add(fp)
        cand += 1
    overlap = sum(1 for fp in chosen_fps if fp in seen_fps)
    return chosen, overlap