"""NEURO-AIF G3/D6 — Strict Black-Box Adapter for Official Third-Party Crafter (Hafner, ICLR 2022).

Wraps official `crafter.Env` (`crafter >= 1.8.3`) with strict Audit-Proof guarantees:
- Agent receives ONLY raw `float32[3, 64, 64]` RGB observations in `[0, 1]`, scalar `reward`, `done`,
  and stripped public `info = {"step": int}` (ZERO `achievements`, ZERO `inventory`, ZERO `semantic`,
  ZERO `player_pos`, ZERO action names).
- Supports transparent action-space permutation (`shuffle_actions=True`) over all 17 discrete actions.
- Eval-first disjoint world sampling via raw-seed-free SHA-256 fingerprint of the initial `64×64`
  semantic terrain map + initial player position (`Overlap == 0`).
- Official Crafter Geometric Score: `exp(mean(log(1 + pct_i))) - 1` across all 22 standard achievements.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import crafter
import numpy as np

CRAFTER_N_ACTIONS = 17


def _build_action_perm(n_actions: int, shuffle_actions: bool, seed: int) -> list[int]:
    if not shuffle_actions:
        return list(range(n_actions))
    rng = np.random.default_rng(int(seed) * 7919 + 4219)
    perm = [int(x) for x in rng.permutation(n_actions)]
    if perm == list(range(n_actions)):
        perm = perm[1:] + perm[:1]
    return perm


def compute_crafter_score(per_episode_achievements: list[dict[str, int]]) -> tuple[float, dict[str, float]]:
    """Compute official Hafner (ICLR 2022) Crafter Geometric Score (%) and per-achievement unlock rates (%)."""
    if not per_episode_achievements:
        return 0.0, {}
    keys = sorted(per_episode_achievements[0].keys())
    n_eps = float(len(per_episode_achievements))
    rates: dict[str, float] = {}
    for k in keys:
        unlocked = sum(1 for ep_ach in per_episode_achievements if int(ep_ach.get(k, 0)) > 0)
        rates[k] = 100.0 * float(unlocked) / n_eps
    score = float(math.exp(np.mean([math.log(1.0 + rates[k]) for k in keys])) - 1.0)
    return score, rates


class CrafterBlackBoxAdapter:
    """Audit-Proof raw-RGB black-box wrapper around official `crafter.Env`."""

    def __init__(
        self,
        *,
        seed: int = 0,
        shuffle_actions: bool = False,
        max_steps: int = 400,
    ) -> None:
        self.using_real_crafter: bool = True
        self.seed = int(seed)
        self.shuffle_actions = bool(shuffle_actions)
        self.max_steps = int(max_steps)
        self.n_actions: int = CRAFTER_N_ACTIONS
        self.obs_shape: tuple[int, int, int] = (3, 64, 64)
        self._action_perm: list[int] = _build_action_perm(self.n_actions, self.shuffle_actions, self.seed)

        self._env: crafter.Env | None = None
        self._steps: int = 0
        self._done: bool = False
        self._ep_return: float = 0.0
        self._last_raw_info: dict[str, Any] = {}
        self._layout_fp: str = ""

    @staticmethod
    def _to_chw_float(obs_hwc: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs_hwc, dtype=np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1)).copy()

    def _compute_world_fingerprint(self, env: crafter.Env) -> str:
        """Raw-seed-free SHA-256 of the initial 64×64 semantic world map and starting player position."""
        h = hashlib.sha256()
        h.update(np.asarray(env._sem_view(), dtype=np.uint8).tobytes())
        h.update(np.asarray(env._player.pos, dtype=np.int32).tobytes())
        return h.hexdigest()

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        ep_seed = self.seed if seed is None else int(seed)
        if self._env is None:
            self._env = crafter.Env(area=(64, 64), view=(9, 9), size=(64, 64), reward=True, length=self.max_steps, seed=ep_seed)
        else:
            # Reuse loaded PNG textures & renderer while cleanly seeding deterministic OpenSimplex worldgen
            self._env._seed = ep_seed
            self._env._episode = 0
            self._env._length = self.max_steps
        obs_hwc = self._env.reset()
        self._steps = 0
        self._done = False
        self._ep_return = 0.0
        self._layout_fp = self._compute_world_fingerprint(self._env)
        self._last_raw_info = {
            "achievements": dict(self._env._player.achievements),
            "inventory": dict(self._env._player.inventory),
            "player_pos": tuple(int(x) for x in self._env._player.pos),
        }
        return self._to_chw_float(obs_hwc), {"step": 0}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        assert self._env is not None, "Call reset() before step()"
        act_idx = int(action)
        if act_idx < 0 or act_idx >= self.n_actions:
            raise ValueError(f"Action {act_idx} out of range [0, {self.n_actions})")
        raw_act = int(self._action_perm[act_idx])
        obs_hwc, rew, done, raw_info = self._env.step(raw_act)
        self._steps += 1
        self._done = bool(done or self._steps >= self.max_steps)
        self._ep_return += float(rew)
        self._last_raw_info = {
            "achievements": dict(raw_info.get("achievements", {})),
            "inventory": dict(raw_info.get("inventory", {})),
            "player_pos": tuple(int(x) for x in raw_info.get("player_pos", (0, 0))),
        }
        # STRICT BLACK-BOX: public info exposes ONLY step count!
        return self._to_chw_float(obs_hwc), float(rew), self._done, {"step": int(self._steps)}

    def get_layout_fingerprint_for_audit(self) -> str:
        return str(self._layout_fp)

    def get_audit_info(self) -> dict[str, Any]:
        ach = dict(self._last_raw_info.get("achievements", {}))
        unlocked_n = sum(1 for v in ach.values() if int(v) > 0)
        return {
            "achievements": ach,
            "unlocked_count": int(unlocked_n),
            "episode_return": float(self._ep_return),
            "steps": int(self._steps),
            "action_perm": list(self._action_perm),
            "layout_fingerprint": str(self._layout_fp),
        }


def sample_disjoint_crafter_seeds(
    train_adapter: CrafterBlackBoxAdapter,
    eval_adapter: CrafterBlackBoxAdapter,
    *,
    n_train: int,
    n_eval: int,
    eval_start_seed: int = 50000,
    train_start_seed: int = 1000,
    max_attempts: int = 5000,
) -> tuple[list[int], list[int], int]:
    """Eval-first raw-seed-free SHA-256 disjoint world sampling guaranteeing `Overlap == 0`."""
    eval_seeds: list[int] = []
    eval_fps: set[str] = set()
    cand = int(eval_start_seed)
    attempts = 0
    while len(eval_seeds) < int(n_eval) and attempts < int(max_attempts):
        eval_adapter.reset(seed=cand)
        fp = eval_adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            eval_fps.add(fp)
            eval_seeds.append(cand)
        cand += 1
        attempts += 1

    train_seeds: list[int] = []
    train_fps: set[str] = set()
    cand = int(train_start_seed)
    attempts = 0
    while len(train_seeds) < int(n_train) and attempts < int(max_attempts):
        train_adapter.reset(seed=cand)
        fp = train_adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            train_fps.add(fp)
            train_seeds.append(cand)
        cand += 1
        attempts += 1

    if len(eval_seeds) < int(n_eval) or len(train_seeds) < int(n_train):
        raise RuntimeError("Could not sample enough disjoint Crafter worlds")
    return train_seeds, eval_seeds, int(len(train_fps & eval_fps))
