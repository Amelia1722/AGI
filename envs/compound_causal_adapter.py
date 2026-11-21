"""NEURO-AIF Step 5A — Pure-NumPy Black-Box Multi-Object Compound Causal Adapter (`envs/compound_causal_adapter.py`).

Implements a variable-object-count (`n_objects >= 4`) black-box interactive chamber
supporting four compound causal rule regimes:
- `RULE_MODES = ('and', 'or', 'and_or_mix', 'empty_hand_and')`
  - `'and'`: conjunctive 2-variable reversible-switch precondition (`cat_1 == 1 AND cat_3 == 1`).
  - `'or'`: disjunctive 2-variable availability-gated precondition (`cat_0 == 1 OR cat_2 == 1`),
    where one branch is randomly absent per episode so single-precondition learners fail ~50%.
  - `'and_or_mix'`: mixed conjunctive + disjunctive precondition (`cat_1 == 1 AND (cat_0 == 1 OR cat_2 == 1)`).
  - `'empty_hand_and'`: Step 2b `ObstructedMaze-1Dlhb`-style empty-hand compound precondition
    (`cat_1 == 1 AND hand_full == 0`, starting with `hand_full == 1`).

Strict Audit-Proof Guarantees:
- Fixed `n_actions = 6` and fixed `obs_shape = (16,)` across variable `n_objects`
  (zero-shot generalization from `n_objects=5` to unseen `n_objects=8`).
- Full action-permutation invariance (`shuffle_actions=True` via `_action_perm`).
- Zero oracle / rule / seed / fingerprint leakage in `reset()` / `step()` public outputs.
- Raw-seed-free SHA-256 layout fingerprint (`get_layout_fingerprint_for_audit()`) and
  Eval-first zero-overlap seed partitioning (`sample_disjoint_eval_seeds_step5a`, `Overlap == 0`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

RULE_MODES: Final[tuple[str, str, str, str]] = (
    "and",
    "or",
    "and_or_mix",
    "empty_hand_and",
)

N_CATEGORIES: Final[int] = 6
N_ACTIONS_STEP5A: Final[int] = 6

RAW_ACT_NEXT: Final[int] = 0
RAW_ACT_PREV: Final[int] = 1
RAW_ACT_TOGGLE: Final[int] = 2
RAW_ACT_PICKUP: Final[int] = 3
RAW_ACT_DROP: Final[int] = 4
RAW_ACT_ACTIVATE: Final[int] = 5


@dataclass
class CompoundCausalConfig:
    """Configuration for the Step 5A black-box multi-object compound causal environment."""

    rule_mode: str = "and"
    n_objects: int = 5
    shuffle_actions: bool = False
    seed: int = 0
    max_steps: int = 60

    def __post_init__(self) -> None:
        if self.rule_mode not in RULE_MODES:
            raise ValueError(f"Unknown rule_mode {self.rule_mode!r}; expected one of {RULE_MODES}")
        if int(self.n_objects) < 4:
            raise ValueError(f"n_objects must be >= 4, got {self.n_objects}")
        if int(self.max_steps) < 5:
            raise ValueError(f"max_steps must be >= 5, got {self.max_steps}")
        self.n_objects = int(self.n_objects)
        self.max_steps = int(self.max_steps)
        self.seed = int(self.seed)
        self.shuffle_actions = bool(self.shuffle_actions)


def _build_action_perm(n_actions: int, shuffle_actions: bool, seed: int) -> list[int]:
    if not shuffle_actions:
        return list(range(n_actions))
    rng = np.random.default_rng(int(seed) * 7919 + 4219)
    perm = [int(x) for x in rng.permutation(n_actions)]
    if perm == list(range(n_actions)):
        perm = perm[1:] + perm[:1]
    return perm


class CompoundCausalAdapter:
    """Black-box multi-object AND/OR causal environment with strict No-Cheat isolation.

    Observation vector `obs: float32[16]` (identical shape across all `n_objects >= 4`):
      - `obs[0..5]`  : binary active-state summary for observable object categories `0..5`
      - `obs[6]`     : binary `hand_full` indicator (`1.0` holding token, `0.0` empty hand)
      - `obs[7]`     : binary `at_goal_terminal` indicator (`1.0` when cursor is at goal station)
      - `obs[8..13]` : one-hot category `0..5` of the object at the current cursor (zeros at goal)
      - `obs[14]`    : binary state (`0.0`/`1.0`) of the object at the current cursor (0.0 at goal)
      - `obs[15]`    : normalized cursor position `cursor / n_objects` in `[0.0, 1.0]`
    """

    def __init__(self, cfg: CompoundCausalConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else CompoundCausalConfig()
        self.n_objects: int = int(self.cfg.n_objects)
        self.n_actions: int = N_ACTIONS_STEP5A
        self.n_categories: int = N_CATEGORIES
        self.obs_shape: tuple[int, ...] = (16,)

        self._action_perm: list[int] = _build_action_perm(
            self.n_actions,
            bool(self.cfg.shuffle_actions),
            int(self.cfg.seed),
        )

        self._ep_seed: int = int(self.cfg.seed)
        self._n_stations: int = self.n_objects + 1  # stations 0..n_objects-1 are objects; n_objects is goal
        self._station_cats: list[int] = []
        self._obj_states: np.ndarray = np.zeros(self.n_objects, dtype=np.int32)
        self._init_states: list[int] = []
        self._init_hand: int = 0
        self._init_cursor: int = 0
        self._hand_full: int = 0
        self._cursor: int = 0
        self._steps: int = 0
        self._done: bool = False
        self._solved: bool = False
        self._active_or_branch: int | None = None
        self._layout_fp: str = ""

        self.reset(seed=int(self.cfg.seed))

    def _category_active_flags(self) -> np.ndarray:
        flags = np.zeros(N_CATEGORIES, dtype=np.int32)
        for idx, cat in enumerate(self._station_cats):
            if int(self._obj_states[idx]) > 0:
                flags[cat] = 1
        return flags

    def _check_rule_satisfied(self) -> bool:
        flags = self._category_active_flags()
        mode = self.cfg.rule_mode
        if mode == "and":
            return bool(flags[1] == 1 and flags[3] == 1)
        if mode == "or":
            return bool(flags[0] == 1 or flags[2] == 1)
        if mode == "and_or_mix":
            return bool(flags[1] == 1 and (flags[0] == 1 or flags[2] == 1))
        if mode == "empty_hand_and":
            return bool(flags[1] == 1 and self._hand_full == 0)
        return False

    def _rule_audit_spec(self) -> dict[str, Any]:
        mode = self.cfg.rule_mode
        if mode == "and":
            return {"kind": "and", "vars": [1, 3], "vals": [1, 1]}
        if mode == "or":
            return {"kind": "or", "vars": [0, 2], "vals": [1, 1], "available_branch": self._active_or_branch}
        if mode == "and_or_mix":
            return {
                "kind": "and_or_mix",
                "conj_var": 1,
                "disj_vars": [0, 2],
                "available_branch": self._active_or_branch,
            }
        return {"kind": "empty_hand_and", "vars": [1, 6], "vals": [1, 0]}

    def _build_obs(self) -> np.ndarray:
        obs = np.zeros(self.obs_shape, dtype=np.float32)
        flags = self._category_active_flags()
        obs[0:6] = flags.astype(np.float32)
        obs[6] = float(self._hand_full)
        if self._cursor == self.n_objects:
            obs[7] = 1.0
        else:
            cat = self._station_cats[self._cursor]
            obs[8 + cat] = 1.0
            obs[14] = float(self._obj_states[self._cursor])
        obs[15] = float(self._cursor) / float(max(1, self.n_objects))
        return obs

    def _public_info(self) -> dict[str, Any]:
        return {
            "step": int(self._steps),
            "n_objects": int(self.n_objects),
            "solved": bool(self._solved),
        }

    def _compute_layout_fingerprint(self) -> str:
        """Compute raw-seed-free SHA-256 hex digest of physical/object/rule layout."""
        payload = {
            "n_objects": int(self.n_objects),
            "station_cats": [int(c) for c in self._station_cats],
            "init_states": [int(v) for v in self._init_states],
            "init_hand": int(self._init_hand),
            "init_cursor": int(self._init_cursor),
            "rule_spec": self._rule_audit_spec(),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def reset(
        self,
        seed: int | None = None,
        goal_instruction: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode strictly from `(seed, rule_mode, n_objects)` (independent of `_action_perm`)."""
        _ = goal_instruction
        ep_seed = self._ep_seed if seed is None else int(seed)
        self._ep_seed = ep_seed

        mode_idx = RULE_MODES.index(self.cfg.rule_mode)
        rng = np.random.default_rng(
            np.random.SeedSequence([ep_seed & 0xFFFFFFFF, mode_idx + 31, self.n_objects + 7])
        )

        mode = self.cfg.rule_mode
        cats: list[int] = []
        self._active_or_branch = None

        if mode == "and":
            required = [1, 3]
            distractor_pool = [0, 2, 4, 5]
            cats.extend(required)
        elif mode == "or":
            branch = 0 if int(rng.integers(0, 2)) == 0 else 2
            self._active_or_branch = branch
            distractor_pool = [1, 3, 4, 5]
            cats.append(branch)
        elif mode == "and_or_mix":
            branch = 0 if int(rng.integers(0, 2)) == 0 else 2
            self._active_or_branch = branch
            distractor_pool = [3, 4, 5]
            cats.extend([1, branch])
        else:  # empty_hand_and
            required = [1]
            distractor_pool = [0, 2, 3, 4, 5]
            cats.extend(required)

        while len(cats) < self.n_objects:
            cats.append(int(distractor_pool[int(rng.integers(0, len(distractor_pool)))]))

        perm_idx = rng.permutation(self.n_objects)
        self._station_cats = [cats[int(i)] for i in perm_idx]

        # Initialize object states (avoid starting already solved; allow noisy distractor initial states)
        init_states = np.zeros(self.n_objects, dtype=np.int32)
        for idx, cat in enumerate(self._station_cats):
            if cat in (4, 5) and float(rng.random()) < 0.35:
                init_states[idx] = 1
        # In AND / AND_OR_MIX, occasionally initialize one distractor or non-sufficient switch ON
        if mode == "and" and float(rng.random()) < 0.30:
            # Turn on only one of {1, 3} so episode still requires compound satisfaction
            pre_cat = 1 if int(rng.integers(0, 2)) == 0 else 3
            for idx, cat in enumerate(self._station_cats):
                if cat == pre_cat:
                    init_states[idx] = 1
                    break

        self._obj_states = init_states.copy()
        self._init_states = [int(x) for x in init_states]
        self._hand_full = 1 if mode == "empty_hand_and" else int(rng.integers(0, 2))
        self._init_hand = int(self._hand_full)
        self._cursor = int(rng.integers(0, self._n_stations))
        self._init_cursor = int(self._cursor)
        self._steps = 0
        self._done = False
        self._solved = False
        self._layout_fp = self._compute_layout_fingerprint()

        return self._build_obs(), self._public_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Execute one black-box action through `_action_perm`."""
        act_idx = int(action)
        if not (0 <= act_idx < self.n_actions):
            raise ValueError(f"Action {act_idx} out of range [0, {self.n_actions})")
        if self._done:
            return self._build_obs(), 0.0, True, self._public_info()

        raw_act = self._action_perm[act_idx]
        self._steps += 1
        reward = 0.0
        terminated = False

        if raw_act == RAW_ACT_NEXT:
            self._cursor = (self._cursor + 1) % self._n_stations
        elif raw_act == RAW_ACT_PREV:
            self._cursor = (self._cursor - 1) % self._n_stations
        elif raw_act == RAW_ACT_TOGGLE:
            if self._cursor < self.n_objects:
                # Reversible toggle (0 <-> 1)
                self._obj_states[self._cursor] = 1 - int(self._obj_states[self._cursor])
        elif raw_act == RAW_ACT_PICKUP:
            if self._cursor < self.n_objects and self._hand_full == 0:
                self._hand_full = 1
        elif raw_act == RAW_ACT_DROP:
            if self._hand_full == 1:
                self._hand_full = 0
        elif raw_act == RAW_ACT_ACTIVATE:
            if self._cursor == self.n_objects and self._check_rule_satisfied():
                reward = 1.0
                self._solved = True
                terminated = True

        truncated = self._steps >= self.cfg.max_steps
        self._done = bool(terminated or truncated)
        return self._build_obs(), float(reward), bool(self._done), self._public_info()

    def get_layout_fingerprint_for_audit(self) -> str:
        """Return raw-seed-free 64-char SHA-256 hex layout fingerprint (audit-only)."""
        return str(self._layout_fp)

    def get_audit_info(self) -> dict[str, Any]:
        """Return audit-only ground truth metadata (NEVER exposed to agents)."""
        return {
            "rule_mode": str(self.cfg.rule_mode),
            "rule_spec": self._rule_audit_spec(),
            "n_objects": int(self.n_objects),
            "station_cats": [int(c) for c in self._station_cats],
            "obj_states": [int(x) for x in self._obj_states],
            "hand_full": int(self._hand_full),
            "cursor": int(self._cursor),
            "steps": int(self._steps),
            "solved": bool(self._solved),
            "action_perm": list(self._action_perm),
            "layout_fingerprint": str(self._layout_fp),
            "fp_payload": {
                "n_objects": int(self.n_objects),
                "station_cats": [int(c) for c in self._station_cats],
                "init_states": [int(v) for v in self._init_states],
                "init_hand": int(self._init_hand),
                "init_cursor": int(self._init_cursor),
                "rule_spec": self._rule_audit_spec(),
            },
        }


def sample_disjoint_eval_seeds_step5a(
    train_adapter: CompoundCausalAdapter,
    eval_adapter: CompoundCausalAdapter | None = None,
    *,
    n_train: int = 24,
    n_eval: int = 12,
    eval_start_seed: int = 60000,
    train_start_seed: int = 1000,
) -> tuple[list[int], list[int], set[str], int]:
    """Eval-first SHA-256 disjoint seed partitioning guaranteeing `Overlap == 0`."""
    ev_ad = train_adapter if eval_adapter is None else eval_adapter
    eval_seeds: list[int] = []
    eval_fps: set[str] = set()
    cand = int(eval_start_seed)
    while len(eval_seeds) < int(n_eval):
        ev_ad.reset(seed=cand)
        fp = ev_ad.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            eval_fps.add(fp)
            eval_seeds.append(cand)
        cand += 1

    train_seeds: list[int] = []
    train_fps: set[str] = set()
    cand = int(train_start_seed)
    while len(train_seeds) < int(n_train):
        train_adapter.reset(seed=cand)
        fp = train_adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps and fp not in train_fps:
            train_fps.add(fp)
            train_seeds.append(cand)
        cand += 1

    overlap = len(train_fps & eval_fps)
    assert overlap == 0, f"Disjoint train/eval layout invariant violated: overlap={overlap}"
    return train_seeds, eval_seeds, eval_fps, int(overlap)
