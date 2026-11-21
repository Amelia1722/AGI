"""Step 3a Raw RGB 64x64 Black-Box Environment Adapter (`envs/rgb_minigrid_adapter.py`).

Exposes ONLY raw RGB pixels `float32[3, 64, 64]` in `[0, 1]` (zero symbolic grid
tokens) with an overlaid pixel-space exogenous distractor (uncontrollable animated
RGB patch in the top-left 16x16 corner + full-frame RGB snow on `ACT_NOISY_TV`),
full-grid SHA-256 layout fingerprinting (`enc.shape` + `box.contains`), and
`--shuffle-actions` permutation support.
"""

from __future__ import annotations

import hashlib
from typing import Any, Final

import numpy as np

from envs.blackbox_step2_adapter import (
    ACT_NOISY_TV,
    N_ACTIONS_STEP2,
    _HiddenMultiRoomSim,
    _HiddenObstructedMazeSim,
)

try:
    import gymnasium as gym
    import minigrid  # noqa: F401

    HAS_MINIGRID = True
except Exception:
    HAS_MINIGRID = False

RGB_SIZE: Final[int] = 64

# Deterministic color palette for offline VM fallback RGB rendering (never exposed to agent as IDs)
_PALETTE_RGB: Final[np.ndarray] = np.array(
    [
        [220, 50, 50],    # 0: red
        [50, 200, 70],    # 1: green
        [60, 110, 230],   # 2: blue
        [170, 70, 210],   # 3: purple
        [235, 210, 50],   # 4: yellow
        [135, 135, 145],  # 5: grey
    ],
    dtype=np.uint8,
)


def _resize_nearest_rgb(img_hwc: np.ndarray, size: int = RGB_SIZE) -> np.ndarray:
    """Pure-NumPy nearest-neighbor resize `(H, W, 3) -> (size, size, 3)`."""
    h, w, _ = img_hwc.shape
    if h == size and w == size:
        return img_hwc
    ys = np.clip((np.arange(size) * h) // size, 0, h - 1)
    xs = np.clip((np.arange(size) * w) // size, 0, w - 1)
    return img_hwc[ys][:, xs]


def _render_sim_partial_rgb(img_7x7x3: np.ndarray, size: int = RGB_SIZE) -> np.ndarray:
    """Render 7x7x3 symbolic partial view into a 64x64x3 RGB frame for offline VM fallback."""
    tile = 9  # 7 * 9 = 63, then resize to 64
    canvas = np.zeros((7 * tile, 7 * tile, 3), dtype=np.uint8)
    for vx in range(7):
        for vy in range(7):
            obj_t, col_i, st = int(img_7x7x3[vx, vy, 0]), int(img_7x7x3[vx, vy, 1]), int(img_7x7x3[vx, vy, 2])
            y0, y1 = vy * tile, (vy + 1) * tile
            x0, x1 = vx * tile, (vx + 1) * tile
            if obj_t == 0:
                canvas[y0:y1, x0:x1] = (15, 15, 20)  # unseen
            elif obj_t == 1:
                canvas[y0:y1, x0:x1] = (40, 42, 48)  # floor
            elif obj_t == 2:
                canvas[y0:y1, x0:x1] = (105, 108, 115)  # wall
            else:
                rgb = _PALETTE_RGB[col_i % len(_PALETTE_RGB)]
                canvas[y0:y1, x0:x1] = (40, 42, 48)
                if obj_t == 4:  # door
                    if st == 0:
                        canvas[y0:y1, x0:x0 + 2] = rgb
                    else:
                        canvas[y0 + 1:y1 - 1, x0 + 1:x1 - 1] = rgb
                        if st == 2:
                            canvas[y0 + 3:y1 - 3, x0 + 3:x1 - 3] = (20, 20, 20)
                elif obj_t == 8:  # goal
                    canvas[y0 + 1:y1 - 1, x0 + 1:x1 - 1] = (40, 230, 80)
                else:  # key / ball / box
                    canvas[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = rgb
    return _resize_nearest_rgb(canvas, size=size)


class BlackBoxRGBAdapter:
    """Raw RGB 64x64 black-box adapter with pixel-space exogenous distractor."""

    def __init__(
        self,
        env_id: str = "MiniGrid-DoorKey-6x6-v0",
        seed: int = 0,
        shuffle_actions: bool = False,
        exo_distractor: bool = True,
        rgb_size: int = RGB_SIZE,
    ) -> None:
        self.env_id = env_id
        self.rng = np.random.default_rng(seed)
        self.using_real_gym = HAS_MINIGRID
        self.exo_distractor = exo_distractor
        self.rgb_size = rgb_size
        self.n_actions = N_ACTIONS_STEP2
        self.obs_shape = (3, rgb_size, rgb_size)

        if HAS_MINIGRID:
            from minigrid.wrappers import RGBImgPartialObsWrapper

            base_env = gym.make(env_id)
            self._env = RGBImgPartialObsWrapper(base_env, tile_size=8)
        elif "ObstructedMaze" in env_id:
            self._env = _HiddenObstructedMazeSim(seed=seed)
        else:
            self._env = _HiddenMultiRoomSim(seed=seed)

        self._action_perm: list[int] = list(range(N_ACTIONS_STEP2))
        if shuffle_actions:
            perm_rng = np.random.default_rng(seed + 4242)
            self._action_perm = [int(x) for x in perm_rng.permutation(N_ACTIONS_STEP2)]

        self._exo_phase: float = 0.0
        self._last_clean_rgb = np.zeros((rgb_size, rgb_size, 3), dtype=np.uint8)
        self._ep_steps: int = 0
        self._max_steps: int = int(getattr(getattr(self._env, "unwrapped", self._env), "max_steps", 288))

    def is_noisy_action(self, action: int) -> bool:
        return self._action_perm[action] == ACT_NOISY_TV

    def get_audit_info(self) -> dict[str, Any]:
        """Audit-only ground truth (NEVER passed to agent)."""
        info: dict[str, Any] = {
            "exo_sin": float(np.sin(self._exo_phase)),
            "exo_cos": float(np.cos(self._exo_phase)),
            "ep_steps": self._ep_steps,
        }
        if self.using_real_gym:
            u = self._env.unwrapped
            info["agent_pos"] = (int(u.agent_pos[0]), int(u.agent_pos[1]))
            info["agent_dir"] = int(u.agent_dir)
        else:
            info["agent_pos"] = tuple(int(v) for v in self._env.agent_pos)
            info["agent_dir"] = int(self._env.agent_dir)
        return info

    def get_layout_fingerprint_for_audit(self) -> str:
        """Full-grid SHA-256 layout fingerprint (including `enc.shape` & `box.contains`)."""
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

    def _obs_dict_to_rgb(self, obs_d: dict[str, Any]) -> np.ndarray:
        img = np.asarray(obs_d["image"], dtype=np.uint8)
        if self.using_real_gym:
            return _resize_nearest_rgb(img, size=self.rgb_size)
        return _render_sim_partial_rgb(img, size=self.rgb_size)

    def _apply_pixel_exo_and_format(self, rgb_hwc: np.ndarray, is_noisy_tv: bool) -> np.ndarray:
        frame = rgb_hwc.astype(np.float32) / 255.0
        self._exo_phase += 0.43
        if self.exo_distractor:
            # Uncontrollable 16x16 animated RGB distractor patch in top-left corner (6.25% of 64x64 frame)
            r_v = 0.5 + 0.5 * np.sin(self._exo_phase)
            g_v = 0.5 + 0.5 * np.cos(self._exo_phase)
            b_v = 0.5 + 0.5 * np.sin(self._exo_phase * 0.5 + 1.0)
            patch_noise = self.rng.uniform(-0.08, 0.08, size=(16, 16, 3)).astype(np.float32)
            frame[:16, :16, 0] = np.clip(r_v + patch_noise[:, :, 0], 0.0, 1.0)
            frame[:16, :16, 1] = np.clip(g_v + patch_noise[:, :, 1], 0.0, 1.0)
            frame[:16, :16, 2] = np.clip(b_v + patch_noise[:, :, 2], 0.0, 1.0)
        if is_noisy_tv:
            frame = self.rng.uniform(0.0, 1.0, size=frame.shape).astype(np.float32)
        return np.transpose(frame, (2, 0, 1)).astype(np.float32)  # CHW [3, 64, 64]

    def reset(self, seed: int) -> np.ndarray:
        obs_d, _ = self._env.reset(seed=seed)
        self._last_clean_rgb = self._obs_dict_to_rgb(obs_d)
        self._ep_steps = 0
        self._max_steps = int(getattr(getattr(self._env, "unwrapped", self._env), "max_steps", 288))
        self._exo_phase = float(self.rng.uniform(0.0, 2.0 * np.pi))
        return self._apply_pixel_exo_and_format(self._last_clean_rgb, is_noisy_tv=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self._ep_steps += 1
        phys_act = self._action_perm[action]
        if phys_act == ACT_NOISY_TV:
            done_tv = self._ep_steps >= self._max_steps
            return self._apply_pixel_exo_and_format(self._last_clean_rgb, is_noisy_tv=True), 0.0, done_tv
        obs_d, rew, term, trunc, _ = self._env.step(phys_act)
        self._last_clean_rgb = self._obs_dict_to_rgb(obs_d)
        done = bool(term or trunc or (self._ep_steps >= self._max_steps))
        return self._apply_pixel_exo_and_format(self._last_clean_rgb, is_noisy_tv=False), float(rew), done


def sample_disjoint_eval_seeds_rgb(
    adapter: BlackBoxRGBAdapter,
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