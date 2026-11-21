"""NEURO-AIF Step 4B — Pure-NumPy Black-Box Continuous Physics Adapter (`envs/continuous_physics_adapter.py`).

Implements a 2D continuous planar payload trajectory-tracking environment with
>= 4 unknown physical parameters (`friction`, `mass`, `actuator_gain`,
`control_delay`), mid-episode and unseen out-of-distribution physics shifts,
optional hidden action axis/sign permutation (`permute_actions=True`), strict
No-Cheat public output isolation, audit-only metadata (`get_audit_info()`,
`get_layout_fingerprint_for_audit()`), and Eval-first SHA-256 disjoint seed
partitioning (`Overlap == 0`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

REGIMES: Final[tuple[str, str, str]] = (
    "nominal",
    "mid_episode_shift",
    "unseen_eval_shift",
)


@dataclass
class ContinuousPhysicsConfig:
    """Configuration for the Step 4B black-box continuous physics simulator."""

    regime: str = "mid_episode_shift"
    max_steps: int = 120
    dt: float = 0.05
    action_dim: int = 2
    permute_actions: bool = False
    seed: int = 0
    target_tol: float = 0.15
    shift_step_range: tuple[int, int] = (35, 55)

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"Unknown regime {self.regime!r}; expected one of {REGIMES}")
        if self.max_steps < 5:
            raise ValueError(f"max_steps must be >= 5, got {self.max_steps}")
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")


def _build_action_permutation(action_dim: int, permute_actions: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic hidden signed permutation for `--permute-actions`."""
    ident_perm = np.arange(action_dim, dtype=np.int64)
    ident_sign = np.ones(action_dim, dtype=np.float64)
    if not permute_actions:
        return ident_perm, ident_sign

    rng = np.random.default_rng(int(seed) * 1009 + 1337)
    perm = rng.permutation(action_dim).astype(np.int64)
    sign = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=action_dim)

    # Guarantee strictly non-identity mapping whenever permute_actions=True
    if np.array_equal(perm, ident_perm) and np.all(sign > 0.0):
        if action_dim >= 2:
            perm = perm.copy()
            perm[0], perm[1] = perm[1], perm[0]
        sign = sign.copy()
        sign[0] = -1.0
    return perm, sign


def _sample_nominal_physics(rng: np.random.Generator, action_dim: int) -> dict[str, Any]:
    """Sample near-nominal physical parameters with mild episode variation."""
    friction = float(rng.uniform(0.55, 0.65))
    mass = float(rng.uniform(0.95, 1.05))
    actuator_gain = rng.uniform(4.8, 5.2, size=(action_dim,)).astype(np.float64)
    control_delay = 0.0
    return {
        "friction": friction,
        "mass": mass,
        "actuator_gain": actuator_gain,
        "control_delay": control_delay,
    }


def _sample_mid_episode_shift_physics(rng: np.random.Generator, action_dim: int) -> dict[str, Any]:
    """Sample in-distribution shifted physics across 4 diverse perturbation modes."""
    mode = int(rng.integers(0, 4))
    control_delay = float(rng.uniform(0.25, 0.65))

    if mode == 0:
        # Heavy payload + high viscous drag + altered positive gain + delay
        mass = float(rng.uniform(1.60, 2.05))
        friction = float(rng.uniform(1.60, 2.45))
        actuator_gain = rng.uniform(6.4, 8.0, size=(action_dim,)).astype(np.float64)
    elif mode == 1:
        # Axis-0 polarity inversion + heavy payload + drag + delay
        mass = float(rng.uniform(1.40, 1.95))
        friction = float(rng.uniform(1.45, 2.35))
        actuator_gain = rng.uniform(6.2, 8.0, size=(action_dim,)).astype(np.float64)
        actuator_gain[0] = -abs(actuator_gain[0])
    elif mode == 2:
        # Axis-1 (or last axis) polarity inversion + heavy payload + drag + delay
        mass = float(rng.uniform(1.40, 1.95))
        friction = float(rng.uniform(1.45, 2.35))
        actuator_gain = rng.uniform(6.2, 8.0, size=(action_dim,)).astype(np.float64)
        actuator_gain[-1] = -abs(actuator_gain[-1])
    else:
        # Icy low-friction + light payload + full polarity inversion + delay
        mass = float(rng.uniform(0.55, 0.78))
        friction = float(rng.uniform(0.06, 0.22))
        actuator_gain = -rng.uniform(4.6, 6.2, size=(action_dim,)).astype(np.float64)

    return {
        "friction": friction,
        "mass": mass,
        "actuator_gain": actuator_gain,
        "control_delay": control_delay,
    }


def _sample_unseen_eval_shift_physics(rng: np.random.Generator, action_dim: int) -> dict[str, Any]:
    """Sample held-out OOD physics parameters strictly disjoint from `mid_episode_shift`."""
    # Strictly heavier mass, higher friction, higher delay, and unseen gain magnitudes/signs
    mass = float(rng.uniform(2.15, 2.75))
    friction = float(rng.uniform(2.60, 3.50))
    control_delay = float(rng.uniform(0.70, 1.00))

    pattern = int(rng.integers(0, 3))
    mags = rng.uniform(8.8, 11.4, size=(action_dim,)).astype(np.float64)
    if pattern == 0:
        # Full polarity inversion with high-magnitude gain
        actuator_gain = -mags
    elif pattern == 1:
        # Opposite-sign asymmetric axes
        actuator_gain = mags.copy()
        actuator_gain[0] = -mags[0]
    else:
        actuator_gain = mags.copy()
        actuator_gain[-1] = -mags[-1]

    return {
        "friction": friction,
        "mass": mass,
        "actuator_gain": actuator_gain,
        "control_delay": control_delay,
    }


def _serialize_physics(params: dict[str, Any]) -> dict[str, Any]:
    """Convert physics dict to JSON-serializable plain Python types."""
    gain_arr = np.asarray(params["actuator_gain"], dtype=np.float64).reshape(-1)
    return {
        "friction": round(float(params["friction"]), 6),
        "mass": round(float(params["mass"]), 6),
        "actuator_gain": [round(float(x), 6) for x in gain_arr],
        "control_delay": round(float(params["control_delay"]), 6),
    }


class ContinuousPhysicsAdapter:
    """Black-box 2D continuous planar transport simulator with strict No-Cheat isolation."""

    def __init__(self, cfg: ContinuousPhysicsConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else ContinuousPhysicsConfig()
        self.action_dim: int = int(self.cfg.action_dim)
        self.n_actions: int = int(self.cfg.action_dim)
        self.obs_shape: tuple[int, ...] = (3 * self.action_dim,)
        self.action_low: np.ndarray = -np.ones(self.action_dim, dtype=np.float32)
        self.action_high: np.ndarray = np.ones(self.action_dim, dtype=np.float32)

        self._action_perm, self._action_sign = _build_action_permutation(
            self.action_dim,
            bool(self.cfg.permute_actions),
            int(self.cfg.seed),
        )

        # Episode state (initialized in reset)
        self._ep_seed: int = int(self.cfg.seed)
        self._active_regime: str = self.cfg.regime
        self._step: int = 0
        self._pos: np.ndarray = np.zeros(self.action_dim, dtype=np.float64)
        self._vel: np.ndarray = np.zeros(self.action_dim, dtype=np.float64)
        self._target: np.ndarray = np.zeros(self.action_dim, dtype=np.float64)
        self._orbit_radius: float = 0.9
        self._orbit_omega: float = 0.85
        self._u_hist: list[np.ndarray] = [
            np.zeros(self.action_dim, dtype=np.float64) for _ in range(3)
        ]

        # Hidden oracle physics state (audit-only; NEVER exposed in reset()/step() public info)
        self._pre_params: dict[str, Any] = _sample_nominal_physics(
            np.random.default_rng(0), self.action_dim
        )
        self._post_params: dict[str, Any] = dict(self._pre_params)
        self._cur_params: dict[str, Any] = dict(self._pre_params)
        self._shift_step: int | None = None
        self._shifted: bool = False
        self._layout_fp: str = ""

        self.reset(seed=int(self.cfg.seed))

    def _compute_shift_step(self, rng: np.random.Generator, active_regime: str) -> int | None:
        if active_regime == "nominal":
            return None
        lo_cfg, hi_cfg = int(self.cfg.shift_step_range[0]), int(self.cfg.shift_step_range[1])
        lo = min(lo_cfg, max(8, self.cfg.max_steps // 3))
        hi = min(hi_cfg, max(lo + 1, (2 * self.cfg.max_steps) // 3))
        if hi <= lo:
            return int(lo)
        return int(rng.integers(lo, hi + 1))

    def _get_obs(self) -> np.ndarray:
        return np.concatenate([self._pos, self._vel, self._target], axis=0).astype(np.float32)

    def _rotate_target(self, target: np.ndarray) -> np.ndarray:
        """Advance smooth deterministic Markovian reference orbit."""
        dt_w = self._orbit_omega * float(self.cfg.dt)
        c = math.cos(dt_w)
        s = math.sin(dt_w)
        out = target.copy()
        for i in range(0, self.action_dim - 1, 2):
            gx, gy = out[i], out[i + 1]
            out[i] = c * gx - s * gy
            out[i + 1] = s * gx + c * gy
        if self.action_dim % 2 == 1:
            out[-1] = math.cos(dt_w * (self._step + 1)) * self._orbit_radius
        return out

    def reset(
        self,
        seed: int | None = None,
        goal_instruction: str | None = None,
        regime: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode deterministically from `seed` (independent of `permute_actions`)."""
        _ = goal_instruction  # Accepted for BlackBoxEnvProtocol compatibility
        active_regime = self.cfg.regime if regime is None else str(regime)
        if active_regime not in REGIMES:
            raise ValueError(f"Unknown regime {active_regime!r}; expected one of {REGIMES}")

        ep_seed = self._ep_seed if seed is None else int(seed)
        self._ep_seed = ep_seed
        self._active_regime = active_regime
        self._step = 0
        self._shifted = False

        # Episode RNG depends strictly on (ep_seed, active_regime), never on permute_actions
        regime_idx = REGIMES.index(active_regime)
        rng = np.random.default_rng(np.random.SeedSequence([ep_seed & 0xFFFFFFFF, regime_idx + 17]))

        # Reference circular orbit and initial payload state
        self._orbit_radius = float(rng.uniform(0.80, 1.05))
        self._orbit_omega = 0.85
        init_angle = float(rng.uniform(0.0, 2.0 * math.pi))
        target_0 = np.zeros(self.action_dim, dtype=np.float64)
        for i in range(0, self.action_dim - 1, 2):
            ang = init_angle + 0.5 * i
            target_0[i] = self._orbit_radius * math.cos(ang)
            target_0[i + 1] = self._orbit_radius * math.sin(ang)
        if self.action_dim % 2 == 1:
            target_0[-1] = self._orbit_radius * math.cos(init_angle)

        self._target = target_0
        self._pos = np.clip(target_0 + rng.uniform(-0.35, 0.35, size=(self.action_dim,)), -3.5, 3.5)
        self._vel = rng.uniform(-0.20, 0.20, size=(self.action_dim,))
        self._u_hist = [np.zeros(self.action_dim, dtype=np.float64) for _ in range(3)]

        # Sample pre-shift and post-shift physics parameters
        self._pre_params = _sample_nominal_physics(rng, self.action_dim)
        self._shift_step = self._compute_shift_step(rng, active_regime)
        if active_regime == "nominal":
            self._post_params = {
                "friction": float(self._pre_params["friction"]),
                "mass": float(self._pre_params["mass"]),
                "actuator_gain": np.asarray(self._pre_params["actuator_gain"], dtype=np.float64).copy(),
                "control_delay": float(self._pre_params["control_delay"]),
            }
        elif active_regime == "mid_episode_shift":
            self._post_params = _sample_mid_episode_shift_physics(rng, self.action_dim)
        else:
            self._post_params = _sample_unseen_eval_shift_physics(rng, self.action_dim)

        self._cur_params = self._pre_params

        # Deterministic SHA-256 layout/episode fingerprint (physical & initial-state layout only; no seed)
        fp_payload = {
            "regime": active_regime,
            "pos0": [round(float(x), 6) for x in self._pos],
            "vel0": [round(float(x), 6) for x in self._vel],
            "target0": [round(float(x), 6) for x in self._target],
            "orbit_radius": round(float(self._orbit_radius), 6),
            "shift_step": None if self._shift_step is None else int(self._shift_step),
            "pre": _serialize_physics(self._pre_params),
            "post": _serialize_physics(self._post_params),
        }
        fp_bytes = json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._layout_fp = hashlib.sha256(fp_bytes).hexdigest()

        public_info: dict[str, Any] = {
            "step": 0,
            "target_tol": float(self.cfg.target_tol),
            "max_steps": int(self.cfg.max_steps),
        }
        return self._get_obs(), public_info

    def step(self, action: np.ndarray | list[float]) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Advance continuous physics by one step; returns strictly black-box public outputs."""
        a_raw = np.asarray(action, dtype=np.float64).reshape(self.action_dim)
        if not np.all(np.isfinite(a_raw)):
            a_raw = np.nan_to_num(a_raw, nan=0.0, posinf=1.0, neginf=-1.0)
        a_clipped = np.clip(a_raw, -1.0, 1.0)

        # Apply mid-episode parameter shift if reached
        if self._shift_step is not None and self._step >= self._shift_step:
            self._cur_params = self._post_params
            self._shifted = True
        else:
            self._cur_params = self._pre_params

        # Hidden signed action permutation
        u_now = self._action_sign * a_clipped[self._action_perm]
        self._u_hist = [u_now, self._u_hist[0], self._u_hist[1]]

        # Continuous control delay interpolation over FIFO buffer
        delay = float(np.clip(self._cur_params["control_delay"], 0.0, 2.0))
        if delay <= 1.0:
            u_eff = (1.0 - delay) * self._u_hist[0] + delay * self._u_hist[1]
        else:
            frac = delay - 1.0
            u_eff = (1.0 - frac) * self._u_hist[1] + frac * self._u_hist[2]

        # Semi-implicit Euler payload kinematics with nonlinear drag & soft actuator saturation
        friction = float(self._cur_params["friction"])
        mass = float(self._cur_params["mass"])
        gain = np.asarray(self._cur_params["actuator_gain"], dtype=np.float64)
        dt = float(self.cfg.dt)

        speed = float(np.linalg.norm(self._vel))
        drag_force = friction * (self._vel + 0.20 * speed * self._vel)
        thrust_force = gain * np.tanh(1.15 * u_eff)
        accel = (thrust_force - drag_force) / max(mass, 1e-3)

        self._vel = np.clip(self._vel + dt * accel, -6.0, 6.0)
        self._pos = np.clip(self._pos + dt * self._vel, -4.0, 4.0)
        self._target = self._rotate_target(self._target)
        self._step += 1

        # Physics-invariant tracking + control effort cost
        err = self._pos - self._target
        dist = float(math.sqrt(float(np.dot(err, err)) + 1e-4))
        cost = float(dist + 0.5 * dist * dist + 0.05 * float(np.dot(a_clipped, a_clipped)))
        reward = -cost
        done = bool(self._step >= self.cfg.max_steps)

        public_info: dict[str, Any] = {
            "step": int(self._step),
            "cost": float(cost),
            "dist": float(dist),
            "in_target": bool(dist <= self.cfg.target_tol),
        }
        return self._get_obs(), float(reward), done, public_info

    def get_layout_fingerprint_for_audit(self) -> str:
        """Audit-only deterministic 64-char SHA-256 hex digest of episode configuration."""
        return str(self._layout_fp)

    def get_audit_info(self) -> dict[str, Any]:
        """Audit-only hidden physics metadata (NEVER exposed to agents)."""
        cur_ser = _serialize_physics(self._cur_params)
        gain_vec = np.asarray(self._cur_params["actuator_gain"], dtype=np.float64).reshape(-1)
        xi_gt = [
            float(self._cur_params["friction"]),
            float(self._cur_params["mass"]),
            float(np.mean(gain_vec)),
            float(self._cur_params["control_delay"]),
        ]
        return {
            "regime": str(self._active_regime),
            "seed": int(self._ep_seed),
            "step": int(self._step),
            "shift_step": None if self._shift_step is None else int(self._shift_step),
            "shifted": bool(self._shifted),
            "friction": float(self._cur_params["friction"]),
            "mass": float(self._cur_params["mass"]),
            "actuator_gain": [float(x) for x in gain_vec],
            "control_delay": float(self._cur_params["control_delay"]),
            "xi_gt": xi_gt,
            "current_physics": cur_ser,
            "pre_shift_physics": _serialize_physics(self._pre_params),
            "post_shift_physics": _serialize_physics(self._post_params),
            "layout_fingerprint": str(self._layout_fp),
            "permute_actions": bool(self.cfg.permute_actions),
            "action_perm": [int(x) for x in self._action_perm],
            "action_sign": [float(x) for x in self._action_sign],
        }


def sample_disjoint_eval_seeds_step4b(
    adapter: ContinuousPhysicsAdapter,
    n_eval: int,
    n_train: int,
    eval_start_seed: int = 60000,
    train_start_seed: int = 1000,
    eval_regime: str | None = None,
    train_regime: str | None = None,
) -> tuple[list[int], list[int], set[str], int]:
    """Eval-first SHA-256 disjoint seed sampling guaranteeing `Overlap == 0`."""
    if n_eval < 1 or n_train < 1:
        raise ValueError(f"n_eval and n_train must be >= 1, got ({n_eval}, {n_train})")

    default_regime = adapter.cfg.regime
    e_reg = default_regime if eval_regime is None else str(eval_regime)
    t_reg = default_regime if train_regime is None else str(train_regime)

    eval_seeds: list[int] = []
    eval_fps: set[str] = set()
    eval_default_fps: set[str] = set()

    cur_seed = int(eval_start_seed)
    max_attempts = max((n_eval + n_train) * 20, 1000)
    attempts = 0
    while len(eval_seeds) < n_eval:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Failed to collect unique eval seeds within attempt budget")
        adapter.reset(seed=cur_seed, regime=e_reg)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            eval_fps.add(fp)
            if e_reg != default_regime:
                adapter.reset(seed=cur_seed, regime=default_regime)
                eval_default_fps.add(adapter.get_layout_fingerprint_for_audit())
            else:
                eval_default_fps.add(fp)
            eval_seeds.append(cur_seed)
        cur_seed += 1

    eval_seed_set = set(eval_seeds)
    train_seeds: list[int] = []
    train_fps: set[str] = set()
    train_default_fps: set[str] = set()

    cur_seed = int(train_start_seed)
    attempts = 0
    while len(train_seeds) < n_train:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Failed to collect disjoint train seeds within attempt budget")
        if cur_seed in eval_seed_set:
            cur_seed += 1
            continue
        adapter.reset(seed=cur_seed, regime=t_reg)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp in eval_fps or fp in train_fps:
            cur_seed += 1
            continue
        if t_reg != default_regime:
            adapter.reset(seed=cur_seed, regime=default_regime)
            fp_def = adapter.get_layout_fingerprint_for_audit()
        else:
            fp_def = fp
        if fp_def in eval_default_fps or fp_def in train_default_fps:
            cur_seed += 1
            continue
        train_fps.add(fp)
        train_default_fps.add(fp_def)
        train_seeds.append(cur_seed)
        cur_seed += 1

    overlap = len(eval_fps & train_fps) + len(eval_default_fps & train_default_fps)
    return train_seeds, eval_seeds, eval_fps, int(overlap)
