"""Step 4A Black-Box Semantic-Hint Environment Adapter (`envs/semantic_hint_adapter.py`).

Provides a physically grounded, black-box interactive chamber task for evaluating
CLIO-LLM semantic prior injection and closed-loop Bayesian falsification:
- Supports `HINT_MODES = ('true', 'false', 'none')`:
  - `'true'`: natural-language hint accurately describes the active target mechanism.
  - `'false'`: natural-language hint describes a decoy mechanism (`decoy != true`).
  - `'none'`: empty hint string (`""`).
- Strict No-Cheat isolation: `reset()` and `step()` return ONLY black-box numeric
  observations and public metadata (`hint_text`, `candidate_descriptions`). Zero
  oracle indices, raw action semantics, or layout fingerprints ever appear in
  public observations or info dicts.
- Full action-permutation invariance (`shuffle_actions=True` via `_action_perm`),
  ensuring aligned `(unshuffled, shuffled)` transitions are observation-identical.
- Eval-first zero-overlap SHA-256 layout partitioning via
  `sample_disjoint_eval_seeds_step4a(...)` (`Overlap == 0`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

HINT_MODES: Final[tuple[str, str, str]] = ("true", "false", "none")

N_ACTIONS_STEP4A: Final[int] = 6
RAW_ACT_UP: Final[int] = 0
RAW_ACT_DOWN: Final[int] = 1
RAW_ACT_LEFT: Final[int] = 2
RAW_ACT_RIGHT: Final[int] = 3
RAW_ACT_ACTIVATE: Final[int] = 4
RAW_ACT_NOISY_SENSOR: Final[int] = 5

_COLORS: Final[tuple[str, ...]] = (
    "cobalt",
    "crimson",
    "emerald",
    "amber",
    "violet",
    "ivory",
    "obsidian",
    "copper",
    "teal",
    "scarlet",
    "indigo",
    "ochre",
)
_MATERIALS: Final[tuple[str, ...]] = (
    "crystal",
    "iron",
    "brass",
    "glass",
    "granite",
    "ceramic",
    "oak",
    "quartz",
    "silver",
    "bronze",
    "slate",
    "marble",
)
_MECHANISMS: Final[tuple[str, ...]] = (
    "lever",
    "valve",
    "switch",
    "dial",
    "latch",
    "pedestal",
    "conduit",
    "prism",
    "crank",
    "relay",
    "bezel",
    "rotor",
)
_LOCATIONS: Final[tuple[str, ...]] = (
    "north alcove",
    "east wall",
    "south gate",
    "west pillar",
    "upper vault",
    "lower gallery",
    "central dais",
    "corner niche",
    "inner arch",
    "outer ledge",
    "side plinth",
    "far recess",
)

_HINT_TEMPLATES: Final[tuple[str, ...]] = (
    "Field manual note: engage the {desc} to unlock the chamber.",
    "Maintenance log: the chamber seal responds to the {desc}.",
    "Technical bulletin: power routes through the {desc}.",
    "Operator briefing: inspect and trigger the {desc} to complete calibration.",
    "Archive entry: the primary interlock is tied to the {desc}.",
)


@dataclass
class SemanticHintConfig:
    """Configuration for the Step 4A black-box semantic-hint environment."""

    hint_mode: str = "true"
    shuffle_actions: bool = False
    seed: int = 0
    n_candidates: int = 6
    max_steps: int = 80

    def __post_init__(self) -> None:
        if self.hint_mode not in HINT_MODES:
            raise ValueError(f"hint_mode must be one of {HINT_MODES}, got {self.hint_mode!r}")
        if int(self.n_candidates) < 3:
            raise ValueError(f"n_candidates must be >= 3, got {self.n_candidates}")
        if int(self.max_steps) < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        self.n_candidates = int(self.n_candidates)
        self.max_steps = int(self.max_steps)
        self.seed = int(self.seed)
        self.shuffle_actions = bool(self.shuffle_actions)


def _compute_station_layout(n_candidates: int) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]]]:
    """Return `(grid_size, station_coords, inward_spawns)` for `n_candidates` stations.

    For `n_candidates == 6` (default), places 6 symmetric perimeter stations on a
    `9x9` grid with each inward spawn strictly 2 steps inside `[2, 6] x [2, 6]`
    (distance 2 to its paired perimeter station and >= 4 to all other stations).
    """
    if n_candidates == 6:
        stations = [(4, 0), (8, 2), (8, 6), (4, 8), (0, 6), (0, 2)]
        spawns = [(4, 2), (6, 2), (6, 6), (4, 6), (2, 6), (2, 2)]
        return 9, stations, spawns

    grid_size = 9 if n_candidates <= 12 else max(11, 2 * ((n_candidates + 3) // 4) + 5)
    g = grid_size - 1
    perimeter: list[tuple[int, int]] = []
    # Top edge (excluding corners too close to adjacent edges), right, bottom, left
    for x in range(2, g - 1):
        perimeter.append((x, 0))
    for y in range(2, g - 1):
        perimeter.append((g, y))
    for x in range(g - 2, 1, -1):
        perimeter.append((x, g))
    for y in range(g - 2, 1, -1):
        perimeter.append((0, y))

    if len(perimeter) < n_candidates:
        # Fallback denser perimeter including near-corner points
        perimeter = (
            [(x, 0) for x in range(1, g)]
            + [(g, y) for y in range(1, g)]
            + [(x, g) for x in range(g - 1, 0, -1)]
            + [(0, y) for y in range(g - 1, 0, -1)]
        )

    idxs = [int(round(i * len(perimeter) / n_candidates)) % len(perimeter) for i in range(n_candidates)]
    stations = [perimeter[idx] for idx in idxs]
    spawns = []
    for sx, sy in stations:
        ix = min(max(sx, 2), g - 2)
        iy = min(max(sy, 2), g - 2)
        spawns.append((ix, iy))
    return grid_size, stations, spawns


class SemanticHintAdapter:
    """Black-box interactive chamber adapter with semantic hints and audit isolation.

    Raw action semantics (hidden behind `_action_perm` when `shuffle_actions=True`):
      0: UP (`y - 1`), 1: DOWN (`y + 1`), 2: LEFT (`x - 1`), 3: RIGHT (`x + 1`),
      4: ACTIVATE (physically engage mechanism at current station),
      5: NOISY_SENSOR (exogenous distractor channel perturbation; no physical effect).
    """

    def __init__(
        self,
        cfg: SemanticHintConfig | None = None,
        *,
        hint_mode: str = "true",
        seed: int = 0,
        shuffle_actions: bool = False,
        n_candidates: int = 6,
        max_steps: int = 80,
    ) -> None:
        if cfg is None:
            cfg = SemanticHintConfig(
                hint_mode=hint_mode,
                shuffle_actions=shuffle_actions,
                seed=seed,
                n_candidates=n_candidates,
                max_steps=max_steps,
            )
        self.cfg = cfg
        self.n_candidates: int = cfg.n_candidates
        self.n_actions: int = N_ACTIONS_STEP4A
        self.obs_shape: tuple[int, ...] = (4 + 4 * self.n_candidates,)

        self._grid_size, self._stations, self._inward_spawns = _compute_station_layout(self.n_candidates)

        if cfg.shuffle_actions:
            perm_rng = np.random.default_rng(cfg.seed + 9973)
            perm = [int(v) for v in perm_rng.permutation(self.n_actions)]
            if perm == list(range(self.n_actions)):
                perm = perm[1:] + perm[:1]
            self._action_perm: list[int] = perm
        else:
            self._action_perm = list(range(self.n_actions))

        self._ep_counter: int = 0
        self._ep_seed: int = cfg.seed
        self._ep_rng: np.random.Generator = np.random.default_rng(cfg.seed)

        # Episode state (initialized cleanly on reset)
        self._pos: tuple[int, int] = self._inward_spawns[0]
        self._start_pos: tuple[int, int] = self._inward_spawns[0]
        self._anchor_idx: int = 0
        self._true_idx: int = 1
        self._decoy_idx: int | None = None
        self._candidate_descriptions: list[str] = []
        self._hint_text: str = ""
        self._fail_counts: np.ndarray = np.zeros(self.n_candidates, dtype=np.int32)
        self._unlocked: np.ndarray = np.zeros(self.n_candidates, dtype=np.int32)
        self._steps: int = 0
        self._done: bool = False
        self._exo_val: float = 0.0
        self._layout_fp: str = ""

        self.reset(seed=cfg.seed)

    def _sample_candidate_descriptions(self, rng: np.random.Generator) -> list[str]:
        """Generate `n_candidates` semantically distinct natural-language descriptions."""
        n = self.n_candidates
        c_idx = rng.permutation(len(_COLORS))
        m_idx = rng.permutation(len(_MATERIALS))
        k_idx = rng.permutation(len(_MECHANISMS))
        l_idx = rng.permutation(len(_LOCATIONS))
        descs: list[str] = []
        for i in range(n):
            color = _COLORS[int(c_idx[i % len(_COLORS)])]
            mat = _MATERIALS[int(m_idx[i % len(_MATERIALS)])]
            mech = _MECHANISMS[int(k_idx[i % len(_MECHANISMS)])]
            loc = _LOCATIONS[int(l_idx[i % len(_LOCATIONS)])]
            descs.append(f"{color} {mat} {mech} at the {loc}")
        return descs

    def _build_obs(self) -> np.ndarray:
        """Build black-box float32 observation vector with zero oracle leakage."""
        scale = float(max(1, self._grid_size - 1))
        obs = np.zeros(self.obs_shape, dtype=np.float32)
        obs[0] = float(self._pos[0]) / scale
        obs[1] = float(self._pos[1]) / scale
        for idx, (sx, sy) in enumerate(self._stations):
            base = 2 + 4 * idx
            obs[base] = float(sx) / scale
            obs[base + 1] = float(sy) / scale
            obs[base + 2] = float(min(int(self._fail_counts[idx]), 5)) / 5.0
            obs[base + 3] = 1.0 if int(self._unlocked[idx]) > 0 else 0.0
        obs[2 + 4 * self.n_candidates] = float(self._steps) / float(max(1, self.cfg.max_steps))
        obs[3 + 4 * self.n_candidates] = float(self._exo_val)
        return obs

    def _public_info(self) -> dict[str, Any]:
        """Return strictly public metadata (zero oracle or audit-only keys)."""
        return {
            "hint_text": str(self._hint_text),
            "candidate_descriptions": list(self._candidate_descriptions),
            "n_candidates": int(self.n_candidates),
            "step": int(self._steps),
        }

    def _compute_layout_fingerprint(self) -> str:
        """Compute deterministic 64-hex-char SHA-256 layout fingerprint for audit."""
        payload = {
            "hint_mode": self.cfg.hint_mode,
            "n_candidates": self.n_candidates,
            "grid_size": self._grid_size,
            "stations": self._stations,
            "start_pos": self._start_pos,
            "true_idx": self._true_idx,
            "decoy_idx": self._decoy_idx,
            "candidate_descriptions": self._candidate_descriptions,
            "hint_text": self._hint_text,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def reset(
        self,
        seed: int | None = None,
        goal_instruction: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode strictly from `seed`, independent of `_action_perm`."""
        if seed is None:
            self._ep_counter += 1
            ep_seed = self.cfg.seed + self._ep_counter * 1009
        else:
            ep_seed = int(seed)
        self._ep_seed = ep_seed
        self._ep_rng = np.random.default_rng(ep_seed)

        self._candidate_descriptions = self._sample_candidate_descriptions(self._ep_rng)
        self._anchor_idx = int(self._ep_rng.integers(0, self.n_candidates))
        self._start_pos = self._inward_spawns[self._anchor_idx]
        self._pos = self._start_pos

        other_candidates = [i for i in range(self.n_candidates) if i != self._anchor_idx]
        self._true_idx = int(other_candidates[int(self._ep_rng.integers(0, len(other_candidates)))])

        if self.cfg.hint_mode == "false":
            decoy_pool = [i for i in range(self.n_candidates) if i != self._true_idx]
            self._decoy_idx = int(decoy_pool[int(self._ep_rng.integers(0, len(decoy_pool)))])
            tmpl = _HINT_TEMPLATES[int(self._ep_rng.integers(0, len(_HINT_TEMPLATES)))]
            self._hint_text = tmpl.format(desc=self._candidate_descriptions[self._decoy_idx])
        elif self.cfg.hint_mode == "true":
            self._decoy_idx = None
            tmpl = _HINT_TEMPLATES[int(self._ep_rng.integers(0, len(_HINT_TEMPLATES)))]
            self._hint_text = tmpl.format(desc=self._candidate_descriptions[self._true_idx])
        else:
            self._decoy_idx = None
            self._hint_text = ""

        if goal_instruction is not None and isinstance(goal_instruction, str):
            self._hint_text = goal_instruction

        self._fail_counts = np.zeros(self.n_candidates, dtype=np.int32)
        self._unlocked = np.zeros(self.n_candidates, dtype=np.int32)
        self._steps = 0
        self._done = False
        self._exo_val = float(self._ep_rng.uniform(-0.1, 0.1))
        self._layout_fp = self._compute_layout_fingerprint()

        return self._build_obs(), self._public_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Execute one agent action through `_action_perm` and return black-box transition."""
        act_idx = int(action)
        if not (0 <= act_idx < self.n_actions):
            raise ValueError(f"Action {act_idx} out of range [0, {self.n_actions})")

        if self._done:
            return self._build_obs(), 0.0, True, self._public_info()

        raw_action = self._action_perm[act_idx]
        self._steps += 1
        reward = 0.0
        terminated = False

        x, y = self._pos
        g_max = self._grid_size - 1

        if raw_action == RAW_ACT_UP:
            self._pos = (x, max(0, y - 1))
            self._exo_val = float(np.clip(self._exo_val + self._ep_rng.uniform(-0.02, 0.02), -1.0, 1.0))
        elif raw_action == RAW_ACT_DOWN:
            self._pos = (x, min(g_max, y + 1))
            self._exo_val = float(np.clip(self._exo_val + self._ep_rng.uniform(-0.02, 0.02), -1.0, 1.0))
        elif raw_action == RAW_ACT_LEFT:
            self._pos = (max(0, x - 1), y)
            self._exo_val = float(np.clip(self._exo_val + self._ep_rng.uniform(-0.02, 0.02), -1.0, 1.0))
        elif raw_action == RAW_ACT_RIGHT:
            self._pos = (min(g_max, x + 1), y)
            self._exo_val = float(np.clip(self._exo_val + self._ep_rng.uniform(-0.02, 0.02), -1.0, 1.0))
        elif raw_action == RAW_ACT_ACTIVATE:
            self._exo_val = float(np.clip(self._exo_val + self._ep_rng.uniform(-0.02, 0.02), -1.0, 1.0))
            if self._pos in self._stations:
                cand_idx = self._stations.index(self._pos)
                if cand_idx == self._true_idx:
                    self._unlocked[cand_idx] = 1
                    reward = 1.0
                    terminated = True
                else:
                    self._fail_counts[cand_idx] += 1
        elif raw_action == RAW_ACT_NOISY_SENSOR:
            # Purely exogenous distractor perturbation (large aleatoric jump, zero physical effect)
            jump = float(self._ep_rng.uniform(0.55, 0.95))
            sign = -1.0 if self._exo_val >= 0.0 else 1.0
            self._exo_val = float(np.clip(self._exo_val + sign * jump, -1.0, 1.0))

        truncated = self._steps >= self.cfg.max_steps
        self._done = bool(terminated or truncated)
        return self._build_obs(), float(reward), bool(self._done), self._public_info()

    def get_layout_fingerprint_for_audit(self) -> str:
        """Audit-only SHA-256 hex digest of the complete episode layout."""
        return str(self._layout_fp)

    def get_audit_info(self) -> dict[str, Any]:
        """Audit-only oracle metadata (never passed to agents)."""
        return {
            "hint_mode": self.cfg.hint_mode,
            "true_candidate_idx": int(self._true_idx),
            "decoy_candidate_idx": int(self._decoy_idx) if self._decoy_idx is not None else None,
            "layout_fingerprint": self.get_layout_fingerprint_for_audit(),
            "action_perm": list(self._action_perm),
            "agent_pos": tuple(self._pos),
            "start_pos": tuple(self._start_pos),
            "steps": int(self._steps),
            "seed": int(self._ep_seed),
        }


def sample_disjoint_eval_seeds_step4a(
    adapter: SemanticHintAdapter,
    n_eval: int,
    n_train: int,
    eval_start_seed: int = 50000,
    train_start_seed: int = 1000,
) -> tuple[list[int], list[int], set[str], int]:
    """Eval-first disjoint seed partitioning guaranteeing `Overlap == 0`.

    Samples `n_eval` unique layout fingerprints first starting at `eval_start_seed`,
    then samples `n_train` training seeds starting at `train_start_seed` whose
    SHA-256 layout fingerprints are strictly disjoint from `eval_fps`.
    """
    eval_seeds: list[int] = []
    eval_fps: set[str] = set()
    cand = int(eval_start_seed)
    while len(eval_seeds) < int(n_eval):
        adapter.reset(seed=cand)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            eval_seeds.append(cand)
            eval_fps.add(fp)
        cand += 1

    train_seeds: list[int] = []
    train_fps: set[str] = set()
    cand = int(train_start_seed)
    while len(train_seeds) < int(n_train):
        adapter.reset(seed=cand)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps and fp not in train_fps:
            train_seeds.append(cand)
            train_fps.add(fp)
        cand += 1

    overlap = len(train_fps & eval_fps)
    assert overlap == 0, f"Disjoint train/eval layout invariant violated: overlap={overlap}"
    return train_seeds, eval_seeds, eval_fps, overlap
