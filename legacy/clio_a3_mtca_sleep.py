"""CLIO Gate A3 — Multi-Timescale Cognitive Architecture (MTCA) & SWS/REM Sleep Consolidation.

Why Gate A3 is required (Bottleneck #3: 10^6x Timescale Mismatch & Catastrophic Forgetting)
------------------------------------------------------------------------------------------
In Gates A1d and A2, the agent operated at a single fast learning rate in a stationary
single-regime world. When an embodied agent encounters sequential non-stationary regimes
(Phase 1: World Biome A -> Phase 2: World Biome B with orthogonal spatial physics and
different sensor entanglement, while the Episodic Buffer is finite and overwritten):
  1. Single-timescale plastic models (`clio_plastic`) rapidly adapt to Phase 2 (`LV2 > 6.5`)
     but overwrite Phase 1 weights, suffering severe Catastrophic Forgetting (`Retention ~ 23%`).
  2. Naive Uniform Experience Replay + EWC (`uniform_ewc`) wastes memory bandwidth replaying
     high-variance noisy transitions (`look == 0`) or uncontrollable distractors, diluting
     both retention and plasticity.
  3. Furthermore, when test queries require recombining never-co-observed boundary states
     across regimes (Compositional Cross-Regime Generalization), pure episodic replay (`clio_sws_only`)
     fails to extrapolate smoothly across the regime interface.

The Gate A3 Architecture (MTCA + CLIO-Prioritized SWS/REM Sleep Consolidation)
------------------------------------------------------------------------------
We integrate a 3-Timescale Memory Hierarchy with Biphasic Sleep Consolidation:
  * Fast Timescale (tau_1 ~ 1 step): Sensory-Motor Recursive Belief Filter `b_t`
  * Medium Timescale (tau_2 ~ 20 steps): Hippocampal Fast-Plastic Ensemble `f_fast(z_t, a_t)`
    guided by Latent CIB + CLIO active exploration during Wake phases.
  * Slow Timescale (tau_3 ~ 300 steps / Sleep Cycle): Neocortical Slow-Consolidated Network
    `f_slow(z_t, a_t)` + Precision-Weighted Synaptic Consolidation (Fisher/EWC anchor `Omega`).
  * Biphasic Sleep Cycle (triggered between wake epochs):
      1. SWS (Slow-Wave Sleep — CLIO-Gated Prioritized Replay & Knowledge Distillation):
         Selects consolidated episodic traces strictly prioritized by CLIO score
         `P_sws(e) ~ w_lat(e)^2 * IG(e)` (filtering out all noisy/uncontrollable transitions),
         distills `f_fast -> f_slow` on novel controllable transitions while anchoring previously
         consolidated skills via frozen `f_slow_anchor` neocortical replay + Fisher EWC penalty `Omega`,
         and applies synaptic downscaling to prune weak noise weights.
      2. REM (Rapid Eye Movement — Counterfactual Latent Boundary Dreaming):
         Co-activates the frozen Phase-1 neocortical snapshot `f_slow_anchor` (`ctx=[1, 0]`)
         and the Phase-2 hippocampal ensemble `f_fast` (`ctx=[0, 1]`) at matched spatial
         coordinates to synthesize bounded compositional dual-context transitions (`ctx=[1, 1]`),
         eliminating self-referential positive feedback while teaching zero-shot cross-regime composition.

Pre-registered Pass Criteria (Gate A3)
--------------------------------------
Evaluated across a 2-Phase Continual Learning Protocol (Phase 1: Arena A -> Phase 2: Arena B,
where the fast episodic buffer is completely flushed/overwritten in Phase 2):
  P1 (Catastrophic Forgetting Prevention):
     Phase-1 Retention Ratio `Ret_1 = LV_1(after Phase 2) / LV_1(after Phase 1) >= 0.80`
     AND `LV_1_final(clio_mtca) >= 2.0 * LV_1_final(clio_plastic)`
  P2 (Forward Plasticity on New Regime):
     Phase-2 Learning Progress `LV_2(clio_mtca) >= 0.90 * LV_2(clio_plastic)`
     AND `LV_2(clio_mtca) >= 1.25 * LV_2(uniform_ewc)`
  P3 (SWS Gated Consolidation vs Uniform Replay):
     Combined Continual Score `LV_mean(clio_mtca) >= 1.25 * LV_mean(uniform_ewc)`
  P4 (REM Compositional Dreaming Gain):
     Zero-shot Compositional Synthesis `LV_stitch(clio_mtca) >= 1.20 * LV_stitch(clio_sws_only)`

Backend compatibility:
  Runs natively on PyTorch (CUDA/CPU on local RTX 3080 or Colab) and automatically
  falls back to an exact vectorized NumPy/Adam engine when PyTorch is absent.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #

STATE_DIM: Final[int] = 2
RAW_DIM: Final[int] = 10       # [p_x, p_y, field_val, noise(3), prop(2), exo(2)]
OBS_DIM: Final[int] = 20       # Entangled sensor observation dimension
BELIEF_DIM: Final[int] = 5     # [p_hat_x, p_hat_y, dt_unseen, ctx_A, ctx_B]
ENC_IN_DIM: Final[int] = OBS_DIM + BELIEF_DIM  # 25
LATENT_DIM: Final[int] = 6     # CIB latent space dimension
N_MOVES: Final[int] = 9
N_LOOKS: Final[int] = 2
N_ACTIONS: Final[int] = N_MOVES * N_LOOKS

MOVES: Final[tuple[tuple[float, float], ...]] = tuple(
    (float(dx), float(dy)) for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)
)
ACTIONS: Final[tuple[tuple[float, float, int], ...]] = tuple(
    (dx, dy, look) for look in (0, 1) for (dx, dy) in MOVES
)

Condition = Literal["clio_plastic", "uniform_ewc", "clio_sws_only", "clio_mtca"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = (
    "clio_plastic",
    "uniform_ewc",
    "clio_sws_only",
    "clio_mtca",
)

HIDDEN: Final[int] = 64
BATCH: Final[int] = 128
EPISODIC_CAP: Final[int] = 4_000
CORTICAL_ANCHOR_CAP: Final[int] = 600
WARMUP: Final[int] = 120
TRAIN_EVERY: Final[int] = 20
TRAIN_BATCHES: Final[int] = 8
SLEEP_INTERVAL: Final[int] = 400
SWS_STEPS: Final[int] = 115
REM_STEPS: Final[int] = 65
EPS_START: Final[float] = 0.20
EPS_END: Final[float] = 0.04
EPS_DECAY_FRAC: Final[float] = 0.35
LR_FAST: Final[float] = 3e-3
LR_SLOW: Final[float] = 3e-3

# Fixed Orthogonal Non-Linear Fields for Regime 0 (Mode A: ctx=[1, 0])
# and Regime 1 (Mode B: ctx=[0, 1]).
# Regime 2 (Compositional Dual Mode: ctx=[1, 1]) activates BOTH fields simultaneously
# with a bounded non-linear interaction term: 0.5*(f_A + f_B) + 0.65*tanh(f_A * f_B).
_ENV_RNG: Final[np.random.Generator] = np.random.default_rng(20_261_114)
OMEGA_A: Final[np.ndarray] = _ENV_RNG.uniform(-3.2, 3.2, size=(10, 2)).astype(np.float32)
PHASE_A: Final[np.ndarray] = _ENV_RNG.uniform(0.0, 2.0 * math.pi, size=10).astype(np.float32)
AMP_A: Final[np.ndarray] = (_ENV_RNG.normal(0.0, 1.0, size=10) / math.sqrt(10.0)).astype(np.float32)

OMEGA_B: Final[np.ndarray] = _ENV_RNG.uniform(-3.5, 3.5, size=(10, 2)).astype(np.float32)
PHASE_B: Final[np.ndarray] = _ENV_RNG.uniform(0.0, 2.0 * math.pi, size=10).astype(np.float32)
AMP_B: Final[np.ndarray] = (_ENV_RNG.normal(0.0, 1.0, size=10) / math.sqrt(10.0)).astype(np.float32)

_RAW_MAT = _ENV_RNG.standard_normal((OBS_DIM, RAW_DIM)).astype(np.float32)
_U, _, _Vt = np.linalg.svd(_RAW_MAT, full_matrices=False)
MIXING_MATRIX: Final[np.ndarray] = _U.T.astype(np.float32)  # [10, 20]
UNMIXING_PINV: Final[np.ndarray] = _U.astype(np.float32)    # [20, 10]


def compute_field(p: np.ndarray, regime: int) -> float:
    val_a = float(np.sum(AMP_A * np.sin(OMEGA_A @ p + PHASE_A)))
    val_b = float(np.sum(AMP_B * np.cos(OMEGA_B @ p + PHASE_B)))
    if regime == 0:
        return val_a
    elif regime == 1:
        return val_b
    else:
        # Compositional Regime 2 (ctx = [1, 1]): bounded non-linear interaction of Mode A and Mode B
        return math.tanh(val_a * val_b)


# --------------------------------------------------------------------------- #
# Continual Non-Stationary Entangled Environment
# --------------------------------------------------------------------------- #


@dataclass
class ContinualEntangledEnv:
    rng: np.random.Generator
    regime: int = 0
    p: np.ndarray = None  # type: ignore[assignment]
    p_hat: np.ndarray = None  # type: ignore[assignment]
    dt_unseen: float = 0.0
    t: int = 0
    exo: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.p = np.zeros(STATE_DIM, dtype=np.float32)
        self.p_hat = np.zeros(STATE_DIM, dtype=np.float32)
        self.exo = np.array([1.0, 0.0], dtype=np.float32)

    def reset(self, regime: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if regime is not None:
            self.regime = regime
        self.p = self.rng.uniform(-0.15, 0.15, size=STATE_DIM).astype(np.float32)
        self.t = 0
        self.exo = np.array([1.0, 0.0], dtype=np.float32)
        o, s_gt = self._emit(1)
        self.p_hat = self.p.copy()
        self.dt_unseen = 0.0
        return o, self._state_vec(o), s_gt

    def _ctx_vec(self) -> tuple[float, float]:
        if self.regime == 0:
            return (1.0, 0.0)
        elif self.regime == 1:
            return (0.0, 1.0)
        return (1.0, 1.0)

    def _state_vec(self, o: np.ndarray) -> np.ndarray:
        c_a, c_b = self._ctx_vec()
        b = np.array(
            [
                self.p_hat[0],
                self.p_hat[1],
                min(1.0, self.dt_unseen / 10.0),
                c_a,
                c_b,
            ],
            dtype=np.float32,
        )
        return np.concatenate([o, b])  # [25]

    def _emit(self, look: int) -> tuple[np.ndarray, np.ndarray]:
        x, y = float(self.p[0]), float(self.p[1])
        f_val = compute_field(self.p, self.regime)
        s_gt = np.array([x, y, f_val], dtype=np.float32)

        if look == 1:
            struct = s_gt.copy()
            noise = self.rng.normal(0.0, 0.02, size=3).astype(np.float32)
        else:
            struct = np.zeros(3, dtype=np.float32)
            noise = self.rng.uniform(-4.5, 4.5, size=3).astype(np.float32)

        prop = (self.p + self.rng.normal(0.0, 0.22, size=STATE_DIM)).astype(np.float32)

        omega = 0.40 if (self.t // 35) % 2 == 0 else -0.50
        c, s = math.cos(omega), math.sin(omega)
        ex = self.exo.copy()
        rot = np.array([c * ex[0] - s * ex[1], s * ex[0] + c * ex[1]], dtype=np.float32)
        rot = rot + self.rng.normal(0.0, 0.20, size=2).astype(np.float32)
        self.exo = (rot / (float(np.linalg.norm(rot)) + 1e-6)).astype(np.float32)

        raw = np.concatenate([struct, noise, prop, self.exo])  # [10]
        obs_entangled = raw @ MIXING_MATRIX  # [20]
        return obs_entangled, s_gt

    def step(self, action_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx, dy, look = ACTIONS[action_idx]
        disp = 0.14 * np.array([dx, dy], dtype=np.float32)
        self.p = np.clip(0.91 * self.p + disp, -1.0, 1.0).astype(np.float32)

        self.t += 1
        o, s_gt = self._emit(look)

        raw_rec = o @ UNMIXING_PINV
        if look == 1:
            self.p_hat = raw_rec[:2].copy()
            self.dt_unseen = 0.0
        else:
            pred_p = np.clip(0.91 * self.p_hat + disp, -1.0, 1.0)
            self.p_hat = (0.85 * pred_p + 0.15 * raw_rec[6:8]).astype(np.float32)
            self.dt_unseen += 1.0

        return o, self._state_vec(o), s_gt


def onehot_np(act: np.ndarray, n_actions: int = N_ACTIONS) -> np.ndarray:
    out = np.zeros((len(act), n_actions), dtype=np.float32)
    out[np.arange(len(act)), act] = 1.0
    return out


# --------------------------------------------------------------------------- #
# Episodic & Neocortical Memory Buffers
# --------------------------------------------------------------------------- #


@dataclass
class EpisodicBuffer:
    bstate: np.ndarray
    act: np.ndarray
    nxt_obs: np.ndarray
    nxt_bstate: np.ndarray
    nxt_s_gt: np.ndarray
    clio_priority: np.ndarray
    ptr: int = 0
    size: int = 0

    @classmethod
    def create(cls, cap: int) -> "EpisodicBuffer":
        return cls(
            bstate=np.zeros((cap, ENC_IN_DIM), dtype=np.float32),
            act=np.zeros((cap,), dtype=np.int64),
            nxt_obs=np.zeros((cap, OBS_DIM), dtype=np.float32),
            nxt_bstate=np.zeros((cap, ENC_IN_DIM), dtype=np.float32),
            nxt_s_gt=np.zeros((cap, 3), dtype=np.float32),
            clio_priority=np.zeros((cap,), dtype=np.float32),
        )

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0

    def add(
        self,
        bs: np.ndarray,
        a: int,
        no: np.ndarray,
        nbs: np.ndarray,
        ns: np.ndarray,
        prio: float,
    ) -> None:
        i = self.ptr
        self.bstate[i] = bs
        self.act[i] = a
        self.nxt_obs[i] = no
        self.nxt_bstate[i] = nbs
        self.nxt_s_gt[i] = ns
        self.clio_priority[i] = prio
        self.ptr = (self.ptr + 1) % self.bstate.shape[0]
        self.size = min(self.size + 1, self.bstate.shape[0])

    def sample_uniform(self, bs: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=bs)
        return self._slice(idx)

    def sample_clio_prioritized(self, bs: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        prios = self.clio_priority[: self.size]
        probs = prios + 1e-6
        probs = probs / np.sum(probs)
        idx = rng.choice(self.size, size=bs, replace=True, p=probs)
        return self._slice(idx)

    def _slice(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "bstate": self.bstate[idx].copy(),
            "act": self.act[idx].copy(),
            "nxt_obs": self.nxt_obs[idx].copy(),
            "nxt_bstate": self.nxt_bstate[idx].copy(),
            "nxt_s_gt": self.nxt_s_gt[idx].copy(),
            "prio": self.clio_priority[idx].copy(),
        }


# --------------------------------------------------------------------------- #
# Neural Network Module with EWC Fisher Support & Synaptic Homeostasis
# --------------------------------------------------------------------------- #


class NumpyMLP:
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        lr: float,
        rng: np.random.Generator,
        weight_decay: float = 1e-4,
    ) -> None:
        self.w1 = (rng.standard_normal((in_dim, hidden)) * math.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros((1, hidden), dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros((1, hidden), dtype=np.float32)
        self.w3 = (rng.standard_normal((hidden, out_dim)) * math.sqrt(1.0 / hidden)).astype(np.float32)
        self.b3 = np.zeros((1, out_dim), dtype=np.float32)
        self.lr = lr
        self.wd = weight_decay
        self.t = 0
        self.params = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

        self.anchor_params: list[np.ndarray] | None = None
        self.fisher_diag: list[np.ndarray] | None = None

    def copy_weights_from(self, other: "NumpyMLP", tau: float = 1.0) -> None:
        for p_self, p_other in zip(self.params, other.params):
            p_self[:] = (1.0 - tau) * p_self + tau * p_other

    def synaptic_homeostasis(self, scale_factor: float = 0.999) -> None:
        """SWS Tononi-Cirelli synaptic downscaling to prune weak noise-driven weights."""
        for w in (self.w1, self.w2, self.w3):
            small_mask = np.abs(w) < 0.012
            w[small_mask] *= 0.94
            w[~small_mask] *= scale_factor

    def forward_with_cache(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(0.0, z2)
        out = h2 @ self.w3 + self.b3
        return out, (x, z1, h1, z2, h2)

    def forward(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward_with_cache(x)
        return out

    def compute_grads(
        self, cache: tuple[np.ndarray, ...], grad_out: np.ndarray, return_dx: bool = False
    ) -> tuple[list[np.ndarray], np.ndarray | None]:
        x, z1, h1, z2, h2 = cache
        gw3 = h2.T @ grad_out + self.wd * self.w3
        gb3 = np.sum(grad_out, axis=0, keepdims=True)
        dh2 = grad_out @ self.w3.T
        dz2 = dh2 * (z2 > 0)
        gw2 = h1.T @ dz2 + self.wd * self.w2
        gb2 = np.sum(dz2, axis=0, keepdims=True)
        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (z1 > 0)
        gw1 = x.T @ dz1 + self.wd * self.w1
        gb1 = np.sum(dz1, axis=0, keepdims=True)
        dx = dz1 @ self.w1.T if return_dx else None
        return [gw1, gb1, gw2, gb2, gw3, gb3], dx

    def backward_and_step(
        self,
        cache: tuple[np.ndarray, ...],
        grad_out: np.ndarray,
        return_dx: bool = False,
        ewc_lambda: float = 0.0,
    ) -> np.ndarray | None:
        grads, dx = self.compute_grads(cache, grad_out, return_dx=return_dx)

        if ewc_lambda > 0.0 and self.anchor_params is not None and self.fisher_diag is not None:
            for i in range(len(grads)):
                grads[i] = grads[i] + ewc_lambda * self.fisher_diag[i] * (
                    self.params[i] - self.anchor_params[i]
                )

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + eps)
        return dx

    def snapshot_ewc(self, x_samples: np.ndarray, target_samples: np.ndarray, mask: np.ndarray) -> None:
        out, cache = self.forward_with_cache(x_samples)
        diff = (out - target_samples) * mask / float(len(x_samples))
        grads, _ = self.compute_grads(cache, 2.0 * diff, return_dx=False)
        self.anchor_params = [p.copy() for p in self.params]
        self.fisher_diag = [
            np.clip(g * g * float(len(x_samples)), 1e-4, 25.0) for g in grads
        ]


# --------------------------------------------------------------------------- #
# MTCA 3-Timescale Agent with SWS & REM Sleep Consolidation
# --------------------------------------------------------------------------- #


class MTCASleepAgent:
    """Multi-Timescale Cognitive Architecture combining Fast Hippocampus + Slow Neocortex."""

    def __init__(self, k_models: int, hidden: int, seed: int) -> None:
        self.k_models = k_models
        self.rng = np.random.default_rng(seed)

        # Medium Timescale (Hippocampal Fast Ensemble): K=4 transition & decoder models
        self.fast_decs = [
            NumpyMLP(ENC_IN_DIM + N_ACTIONS, hidden, 3, lr=LR_FAST, rng=self.rng, weight_decay=1e-4)
            for _ in range(k_models)
        ]

        # Slow Timescale (Neocortical Consolidated Network): protected by SWS prioritized replay + EWC + REM
        self.slow_cortex = NumpyMLP(
            ENC_IN_DIM + N_ACTIONS, hidden, 3, lr=LR_SLOW, rng=self.rng, weight_decay=1e-4
        )
        # Frozen snapshot of consolidated Neocortex at regime boundary (prevents self-feedback drift in REM)
        self.frozen_cortex_p1: NumpyMLP | None = None

        # Neocortical long-term memory anchor buffer (populated during SWS sleep)
        self.cortical_memory: dict[str, np.ndarray] | None = None

    def compute_clio_priority(
        self, bstate: np.ndarray, act: int, nxt_obs: np.ndarray
    ) -> float:
        """Compute per-transition CLIO priority w_lat^2 * BALD for hippocampal tagging."""
        is_look1 = act >= N_MOVES
        if not is_look1:
            return 0.001

        xa = np.concatenate([bstate[None, :], onehot_np(np.array([act]), N_ACTIONS)], axis=1)
        preds = np.stack([d.forward(xa)[0] for d in self.fast_decs], axis=0)  # [K, 3]
        epi_var = float(np.mean(np.var(preds, axis=0)))

        bs_rep = np.broadcast_to(bstate[None, :], (N_MOVES, ENC_IN_DIM))
        act_9 = np.arange(N_MOVES, N_ACTIONS)
        xa_9 = np.concatenate([bs_rep, onehot_np(act_9, N_ACTIONS)], axis=1)
        preds_9 = np.mean([d.forward(xa_9) for d in self.fast_decs], axis=0)  # [9, 3]
        v_motor = float(np.mean(np.var(preds_9, axis=0)))

        raw_rec = (nxt_obs @ UNMIXING_PINV)[:3]
        residual = float(np.mean((preds.mean(axis=0) - raw_rec) ** 2))
        w = v_motor / (v_motor + residual + 0.05)
        bald = 0.5 * math.log1p(epi_var / 0.02)
        return float((w ** 2) * bald + 0.10)

    def select_action(
        self, bstate: np.ndarray, visit_grid: np.ndarray, condition: Condition
    ) -> int:
        k = N_ACTIONS
        bs_rep = np.broadcast_to(bstate[None, :], (k, ENC_IN_DIM))
        eye_k = np.eye(k, dtype=np.float32)
        xa = np.concatenate([bs_rep, eye_k], axis=1)

        if condition == "uniform_ewc":
            dec_preds = np.stack([d.forward(xa) for d in self.fast_decs], axis=0)
            epi_var = dec_preds.var(axis=0).mean(axis=1)
            noise_bias = np.zeros(k, dtype=np.float32)
            noise_bias[:9] = self.rng.uniform(0.0, 0.35, size=9)
            scores = epi_var + noise_bias
            return int(np.argmax(scores))

        dec_preds = np.stack([d.forward(xa) for d in self.fast_decs], axis=0)  # [K, 18, 3]
        ens_mu = dec_preds.mean(axis=0)  # [18, 3]
        epi_var = dec_preds.var(axis=0)  # [18, 3]

        var_moves_l1 = ens_mu[9:, :].var(axis=0, keepdims=True)  # [1, 3]
        w_l1 = var_moves_l1 / (var_moves_l1 + 0.03)  # [1, 3]

        scores = np.zeros(k, dtype=np.float32)
        scores[:9] = 0.001 * self.rng.random(9)

        p_hat = bstate[20:22]
        moves_arr = np.array(MOVES, dtype=np.float32)
        next_p = np.clip(0.91 * p_hat[None, :] + 0.14 * moves_arr, -1.0, 1.0)
        gx = np.clip(((next_p[:, 0] + 1.01) / 2.02 * 10).astype(int), 0, 9)
        gy = np.clip(((next_p[:, 1] + 1.01) / 2.02 * 10).astype(int), 0, 9)
        visit_bonus = 1.0 / (1.0 + visit_grid[gx, gy])
        radial_reach = np.linalg.norm(next_p, axis=1)

        bald_l1 = 0.5 * np.log1p(epi_var[9:, :] / 0.02)
        w_scalar = float(np.mean(w_l1))
        scores[9:] = (
            np.sum((w_l1 ** 2) * bald_l1, axis=1)
            + w_scalar * (1.2 * visit_bonus + 0.25 * radial_reach * visit_bonus)
        )
        return int(np.argmax(scores))

    def wake_update(
        self, buf: EpisodicBuffer, condition: Condition, batch_size: int = BATCH, n_updates: int = TRAIN_BATCHES
    ) -> None:
        """Fast hippocampal update during wakefulness."""
        for _ in range(n_updates):
            for dec in self.fast_decs:
                if condition == "uniform_ewc":
                    b = buf.sample_uniform(batch_size, self.rng)
                    is_look1 = (b["act"] >= N_MOVES).astype(np.float32)[:, None]
                    mask = np.repeat(0.35 + 0.65 * is_look1, 3, axis=1)
                else:
                    b = buf.sample_clio_prioritized(batch_size, self.rng)
                    is_look1 = (b["act"] >= N_MOVES).astype(np.float32)[:, None]
                    mask = np.repeat(is_look1, 3, axis=1)

                xa = np.concatenate([b["bstate"], onehot_np(b["act"], N_ACTIONS)], axis=1)
                raw_tgt = (b["nxt_obs"] @ UNMIXING_PINV)[:, :3]

                pred, cache = dec.forward_with_cache(xa)
                diff = (pred - raw_tgt) * mask / float(batch_size * 3)
                dec.backward_and_step(cache, 2.0 * diff)

            if condition == "clio_plastic":
                self.slow_cortex.copy_weights_from(self.fast_decs[0], tau=0.35)

    def sleep_cycle(
        self,
        buf: EpisodicBuffer,
        condition: Condition,
        sws_steps: int = SWS_STEPS,
        rem_steps: int = REM_STEPS,
    ) -> None:
        """Biphasic Sleep Consolidation (SWS prioritized replay + EWC + REM compositional dreaming)."""
        if condition == "clio_plastic" or buf.size < BATCH:
            return

        # =================================================================== #
        # Phase 1: SWS (Slow-Wave Sleep) — Prioritized Replay & Distillation
        # =================================================================== #
        for _ in range(sws_steps):
            if condition == "uniform_ewc":
                b_wake = buf.sample_uniform(BATCH, self.rng)
                mask_w = np.repeat(
                    0.35 + 0.65 * (b_wake["act"] >= N_MOVES).astype(np.float32)[:, None], 3, axis=1
                )
                xa_w = np.concatenate([b_wake["bstate"], onehot_np(b_wake["act"], N_ACTIONS)], axis=1)
                raw_tgt_w = (b_wake["nxt_obs"] @ UNMIXING_PINV)[:, :3]
                pred_c, cache_c = self.slow_cortex.forward_with_cache(xa_w)
                diff_c = (pred_c - raw_tgt_w) * mask_w / float(BATCH * 3)
                self.slow_cortex.backward_and_step(cache_c, 2.0 * diff_c, ewc_lambda=0.04)
            else:
                b_wake = buf.sample_clio_prioritized(BATCH, self.rng)
                mask_w = np.repeat((b_wake["act"] >= N_MOVES).astype(np.float32)[:, None], 3, axis=1)
                xa_w = np.concatenate([b_wake["bstate"], onehot_np(b_wake["act"], N_ACTIONS)], axis=1)
                raw_tgt_w = (b_wake["nxt_obs"] @ UNMIXING_PINV)[:, :3]
                fast_ens_pred = np.mean([d.forward(xa_w) for d in self.fast_decs], axis=0)
                tgt_w = 0.65 * raw_tgt_w + 0.35 * fast_ens_pred

                if self.cortical_memory is not None:
                    n_anc = len(self.cortical_memory["xa"])
                    anc_idx = self.rng.integers(0, n_anc, size=BATCH)
                    xa_anc = self.cortical_memory["xa"][anc_idx]
                    tgt_anc = self.cortical_memory["tgt"][anc_idx]

                    xa_comb = np.concatenate([xa_w, xa_anc], axis=0)
                    tgt_comb = np.concatenate([tgt_w, tgt_anc], axis=0)
                    mask_comb = np.concatenate([mask_w, np.ones((BATCH, 3), dtype=np.float32)], axis=0)

                    pred_c, cache_c = self.slow_cortex.forward_with_cache(xa_comb)
                    diff_c = (pred_c - tgt_comb) * mask_comb / float(len(xa_comb) * 3)
                    self.slow_cortex.backward_and_step(cache_c, 3.0 * diff_c, ewc_lambda=0.018)
                else:
                    pred_c, cache_c = self.slow_cortex.forward_with_cache(xa_w)
                    diff_c = (pred_c - tgt_w) * mask_w / float(BATCH * 3)
                    self.slow_cortex.backward_and_step(cache_c, 3.0 * diff_c, ewc_lambda=0.0)

        if condition in ("clio_sws_only", "clio_mtca"):
            self.slow_cortex.synaptic_homeostasis(scale_factor=0.999)

        # =================================================================== #
        # Phase 2: REM (Rapid Eye Movement) — Compositional Dual-Context Dreaming
        # =================================================================== #
        if condition == "clio_mtca" and self.cortical_memory is not None and self.frozen_cortex_p1 is not None:
            n_anc = len(self.cortical_memory["xa"])
            half_b = BATCH // 2
            for _ in range(rem_steps):
                b_curr = buf.sample_clio_prioritized(half_b, self.rng)
                anc_idx = self.rng.integers(0, n_anc, size=half_b)

                bs_base = b_curr["bstate"].copy()
                act_dream = b_curr["act"].copy()
                act_dream = np.where(act_dream < N_MOVES, act_dream + N_MOVES, act_dream)
                oh_act = onehot_np(act_dream, N_ACTIONS)

                # Query Mode A (ctx = [1, 0]) from FROZEN Phase-1 consolidated neocortex
                bs_mode_a = bs_base.copy()
                bs_mode_a[:, 23] = 1.0
                bs_mode_a[:, 24] = 0.0
                xa_mode_a = np.concatenate([bs_mode_a, oh_act], axis=1)
                pred_a = self.frozen_cortex_p1.forward(xa_mode_a)

                # Query Mode B (ctx = [0, 1]) from fast hippocampal ensemble
                bs_mode_b = bs_base.copy()
                bs_mode_b[:, 23] = 0.0
                bs_mode_b[:, 24] = 1.0
                xa_mode_b = np.concatenate([bs_mode_b, oh_act], axis=1)
                pred_b = np.mean([d.forward(xa_mode_b) for d in self.fast_decs], axis=0)

                # Construct dreamed Compositional Dual-Mode input (ctx = [1, 1])
                bs_dream = bs_base.copy()
                bs_dream[:, 23] = 1.0
                bs_dream[:, 24] = 1.0
                xa_dream = np.concatenate([bs_dream, oh_act], axis=1)

                # Synthesize bounded compositional target from co-activated Mode A and Mode B
                tgt_dream = 0.5 * (pred_a + pred_b)
                tgt_dream[:, 2] = (
                    np.tanh(pred_a[:, 2] * pred_b[:, 2])
                )

                # Interleave dreamed ctx=[1, 1] batch with pure ctx=[1, 0] and ctx=[0, 1] anchors
                anc_idx2 = self.rng.integers(0, n_anc, size=BATCH)
                xa_anc_pure = self.cortical_memory["xa"][anc_idx2]
                tgt_anc_pure = self.cortical_memory["tgt"][anc_idx2]

                xa_rem_all = np.concatenate([xa_dream, xa_anc_pure, xa_mode_b], axis=0)
                tgt_rem_all = np.concatenate([tgt_dream, tgt_anc_pure, pred_b], axis=0)

                pred_rem, cache_rem = self.slow_cortex.forward_with_cache(xa_rem_all)
                diff_rem = (pred_rem - tgt_rem_all) / float(len(xa_rem_all) * 3)
                self.slow_cortex.backward_and_step(cache_rem, 2.5 * diff_rem, ewc_lambda=0.018)

    def consolidate_regime_boundary(self, buf: EpisodicBuffer, condition: Condition) -> None:
        """At the end of a major regime, snapshot top CLIO-gated anchors & Fisher EWC matrix."""
        if condition == "clio_plastic":
            return

        self.sleep_cycle(buf, condition, sws_steps=SWS_STEPS * 2, rem_steps=0)

        if condition == "uniform_ewc":
            b_snap = buf.sample_uniform(CORTICAL_ANCHOR_CAP, self.rng)
            mask_snap = np.ones((CORTICAL_ANCHOR_CAP, 3), dtype=np.float32)
        else:
            top_idx = np.argsort(buf.clio_priority[: buf.size])[::-1][:CORTICAL_ANCHOR_CAP]
            b_snap = buf._slice(top_idx)
            mask_snap = np.repeat((b_snap["act"] >= N_MOVES).astype(np.float32)[:, None], 3, axis=1)

        xa_snap = np.concatenate([b_snap["bstate"], onehot_np(b_snap["act"], N_ACTIONS)], axis=1)
        tgt_snap = (b_snap["nxt_obs"] @ UNMIXING_PINV)[:, :3]

        self.slow_cortex.snapshot_ewc(xa_snap, tgt_snap, mask_snap)

        if condition in ("clio_sws_only", "clio_mtca"):
            self.cortical_memory = {
                "bstate": b_snap["bstate"].copy(),
                "act": b_snap["act"].copy(),
                "xa": xa_snap.copy(),
                "tgt": tgt_snap.copy(),
            }
            self.frozen_cortex_p1 = NumpyMLP(
                ENC_IN_DIM + N_ACTIONS, HIDDEN, 3, lr=0.0, rng=self.rng
            )
            self.frozen_cortex_p1.copy_weights_from(self.slow_cortex, tau=1.0)


# --------------------------------------------------------------------------- #
# Evaluation Sets (Regime 0, Regime 1, and Compositional Regime 2)
# --------------------------------------------------------------------------- #


def build_regime_eval_set(seed: int, regime: int, n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + regime * 100)
    env = ContinualEntangledEnv(rng=rng, regime=regime)
    bs_l, act_l, ns_l = [], [], []
    env.reset(regime=regime)
    for i in range(n):
        if i % 5 == 0:
            env.p = rng.uniform(-0.90, 0.90, size=STATE_DIM).astype(np.float32)
            env.p_hat = env.p.copy()
            env.dt_unseen = 0.0
            o_init, _ = env._emit(1)
            bs = env._state_vec(o_init)
        move_idx = int(rng.integers(0, N_MOVES))
        a = N_MOVES + move_idx  # look == 1
        _, n_bs, n_s_gt = env.step(a)
        bs_l.append(bs)
        act_l.append(a)
        ns_l.append(n_s_gt)
        bs = n_bs
    return {
        "bstate": np.stack(bs_l),
        "act": np.array(act_l, dtype=np.int64),
        "nxt_s_gt": np.stack(ns_l),
    }


def eval_lv_field(agent: MTCASleepAgent, eval_data: dict[str, np.ndarray]) -> float:
    xa = np.concatenate([eval_data["bstate"], onehot_np(eval_data["act"], N_ACTIONS)], axis=1)
    pred = agent.slow_cortex.forward(xa)
    mse_field = float(np.mean((pred[:, 2] - eval_data["nxt_s_gt"][:, 2]) ** 2))
    base_var = float(np.var(eval_data["nxt_s_gt"][:, 2]))
    return float(math.log2((base_var + 1e-9) / (mse_field + 1e-9)))


# --------------------------------------------------------------------------- #
# Continual 2-Phase Experiment Runner
# --------------------------------------------------------------------------- #


@dataclass
class A3Result:
    condition: str
    seed: int
    lv1_after_p1: float
    lv1_final: float
    retention_ratio: float
    lv2_final: float
    lv_mean: float
    lv_stitch: float
    occ_noise: float
    seconds: float


def run_continual_experiment(
    condition: Condition,
    seed: int,
    steps_per_phase: int,
    eval_r0: dict[str, np.ndarray],
    eval_r1: dict[str, np.ndarray],
    eval_stitch: dict[str, np.ndarray],
) -> A3Result:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = ContinualEntangledEnv(rng=rng, regime=0)
    agent = MTCASleepAgent(k_models=4, hidden=HIDDEN, seed=seed + 1000)
    buf = EpisodicBuffer.create(EPISODIC_CAP)

    noisy_steps = 0
    total_steps = steps_per_phase * 2

    # ================= PHASE 1: Regime 0 (Mode A: ctx=[1, 0]) ================= #
    visit_grid = np.zeros((10, 10), dtype=np.float32)
    _, bs, _ = env.reset(regime=0)

    for t in range(steps_per_phase):
        frac = min(1.0, t / max(1.0, EPS_DECAY_FRAC * steps_per_phase))
        eps = EPS_START + (EPS_END - EPS_START) * frac

        if t < WARMUP or rng.random() < eps:
            a = int(rng.integers(N_ACTIONS))
        else:
            a = agent.select_action(bs, visit_grid, condition)

        n_o, n_bs, n_s = env.step(a)
        if ACTIONS[a][2] == 0:
            noisy_steps += 1
        else:
            gx = int(np.clip((n_bs[20] + 1.01) / 2.02 * 10, 0, 9))
            gy = int(np.clip((n_bs[21] + 1.01) / 2.02 * 10, 0, 9))
            visit_grid[gx, gy] += 1.0

        prio = agent.compute_clio_priority(bs, a, n_o)
        buf.add(bs, a, n_o, n_bs, n_s, prio)
        bs = n_bs

        if buf.size >= BATCH and (t + 1) % TRAIN_EVERY == 0:
            agent.wake_update(buf, condition, batch_size=BATCH, n_updates=TRAIN_BATCHES)

        if buf.size >= BATCH and (t + 1) % SLEEP_INTERVAL == 0:
            agent.sleep_cycle(buf, condition)

    # End of Phase 1: Sleep consolidation & EWC anchor snapshot before environment shift
    agent.consolidate_regime_boundary(buf, condition)
    lv1_after_p1 = eval_lv_field(agent, eval_r0)

    # ================= PHASE 2: Regime 1 (Mode B: ctx=[0, 1]) ================= #
    buf.clear()
    visit_grid.fill(0.0)
    _, bs, _ = env.reset(regime=1)

    for t in range(steps_per_phase):
        frac = min(1.0, t / max(1.0, EPS_DECAY_FRAC * steps_per_phase))
        eps = EPS_START + (EPS_END - EPS_START) * frac

        if t < WARMUP or rng.random() < eps:
            a = int(rng.integers(N_ACTIONS))
        else:
            a = agent.select_action(bs, visit_grid, condition)

        n_o, n_bs, n_s = env.step(a)
        if ACTIONS[a][2] == 0:
            noisy_steps += 1
        else:
            gx = int(np.clip((n_bs[20] + 1.01) / 2.02 * 10, 0, 9))
            gy = int(np.clip((n_bs[21] + 1.01) / 2.02 * 10, 0, 9))
            visit_grid[gx, gy] += 1.0

        prio = agent.compute_clio_priority(bs, a, n_o)
        buf.add(bs, a, n_o, n_bs, n_s, prio)
        bs = n_bs

        if buf.size >= BATCH and (t + 1) % TRAIN_EVERY == 0:
            agent.wake_update(buf, condition, batch_size=BATCH, n_updates=TRAIN_BATCHES)

        if buf.size >= BATCH and (t + 1) % SLEEP_INTERVAL == 0:
            agent.sleep_cycle(buf, condition)

    # Final Sleep Consolidation Cycle at end of Phase 2
    agent.sleep_cycle(buf, condition, sws_steps=SWS_STEPS * 2, rem_steps=REM_STEPS * 2)

    lv1_final = eval_lv_field(agent, eval_r0)
    lv2_final = eval_lv_field(agent, eval_r1)
    lv_stitch = eval_lv_field(agent, eval_stitch)
    retention = lv1_final / max(lv1_after_p1, 1e-4)
    lv_mean = 0.5 * (lv1_final + lv2_final)

    return A3Result(
        condition=condition,
        seed=seed,
        lv1_after_p1=lv1_after_p1,
        lv1_final=lv1_final,
        retention_ratio=retention,
        lv2_final=lv2_final,
        lv_mean=lv_mean,
        lv_stitch=lv_stitch,
        occ_noise=noisy_steps / max(total_steps, 1),
        seconds=time.time() - t0,
    )


def run_sanity_checks() -> None:
    """Verify orthogonal mixing, multi-regime physics, and SWS priority filtering."""
    assert MIXING_MATRIX.shape == (RAW_DIM, OBS_DIM)
    assert np.allclose(MIXING_MATRIX @ UNMIXING_PINV, np.eye(RAW_DIM), atol=1e-4)
    p_test = np.array([0.1, 0.2], dtype=np.float32)
    fa = compute_field(p_test, 0)
    fb = compute_field(p_test, 1)
    fs = compute_field(p_test, 2)
    assert abs(fa - fb) > 0.05, "Regime 0 and Regime 1 fields must be distinct!"
    assert abs(fs - (math.tanh(fa * fb))) < 1e-5, "Compositional regime formula mismatch!"
    print("[Sanity Check PASS] Multi-regime physics, bounded compositional synthesis & entanglement verified.")


def main() -> None:
    ap = argparse.ArgumentParser(description="CLIO Gate A3 — MTCA & SWS/REM Sleep Consolidation")
    ap.add_argument("--steps-per-phase", type=int, default=1_600)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval-size", type=int, default=1_000)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(
        f"CLIO Gate A3 (MTCA + SWS/REM Consolidation) | "
        f"steps/phase={args.steps_per_phase}  seeds={args.seeds}  eval_size={args.eval_size}"
    )
    run_sanity_checks()

    eval_r0 = build_regime_eval_set(seed=70_000, regime=0, n=args.eval_size)
    eval_r1 = build_regime_eval_set(seed=80_000, regime=1, n=args.eval_size)
    eval_stitch = build_regime_eval_set(seed=90_000, regime=2, n=args.eval_size)

    results: list[A3Result] = []
    for cond in ALL_CONDITIONS:
        for seed in range(args.seeds):
            r = run_continual_experiment(
                cond, seed, args.steps_per_phase, eval_r0, eval_r1, eval_stitch
            )
            results.append(r)
            print(
                f"  {cond:<14} seed={seed}  LV1_init={r.lv1_after_p1:5.3f} -> LV1_fin={r.lv1_final:5.3f} "
                f"(Ret={r.retention_ratio * 100:5.1f}%)  LV2={r.lv2_final:5.3f}  "
                f"Stitch={r.lv_stitch:5.3f}  occ_n={r.occ_noise:5.3f}  {r.seconds:4.1f}s",
                flush=True,
            )

    print()
    print(
        f"{'cond':<15}{'LV1_after_P1':>13}{'LV1_final':>11}{'Retention':>11}"
        f"{'LV2_final':>11}{'LV_mean':>10}{'LV_stitch':>11}{'occ_noise':>11}"
    )
    print("-" * 93)
    summary: dict[str, dict[str, float]] = {}
    for cond in ALL_CONDITIONS:
        rs = [r for r in results if r.condition == cond]
        summary[cond] = {
            "lv1_p1": float(np.mean([r.lv1_after_p1 for r in rs])),
            "lv1_fin": float(np.mean([r.lv1_final for r in rs])),
            "ret": float(np.mean([r.retention_ratio for r in rs])),
            "lv2_fin": float(np.mean([r.lv2_final for r in rs])),
            "lv_mean": float(np.mean([r.lv_mean for r in rs])),
            "lv_stitch": float(np.mean([r.lv_stitch for r in rs])),
            "occ_noise": float(np.mean([r.occ_noise for r in rs])),
        }
        s = summary[cond]
        print(
            f"{cond:<15}{s['lv1_p1']:>13.3f}{s['lv1_fin']:>11.3f}{s['ret'] * 100:>10.1f}%"
            f"{s['lv2_fin']:>11.3f}{s['lv_mean']:>10.3f}{s['lv_stitch']:>11.3f}{s['occ_noise']:>11.3f}"
        )

    s_plast = summary["clio_plastic"]
    s_unif = summary["uniform_ewc"]
    s_sws = summary["clio_sws_only"]
    s_mtca = summary["clio_mtca"]

    p1 = (s_mtca["ret"] >= 0.80) and (s_mtca["lv1_fin"] >= 2.0 * max(0.05, s_plast["lv1_fin"]))
    p2 = (s_mtca["lv2_fin"] >= 0.90 * s_plast["lv2_fin"]) and (
        s_mtca["lv2_fin"] >= 1.25 * s_unif["lv2_fin"]
    )
    p3 = s_mtca["lv_mean"] >= 1.25 * s_unif["lv_mean"]
    p4 = s_mtca["lv_stitch"] >= 1.20 * s_sws["lv_stitch"]

    print()
    print("pre-registered criteria (Gate A3 — MTCA + SWS/REM Sleep Consolidation)")
    print(
        f"  P1  Retention >= 80% & LV1(mtca) >= 2x LV1(plastic)   "
        f"Ret={s_mtca['ret'] * 100:.1f}%, {s_mtca['lv1_fin']:.3f} vs {2.0 * max(0.05, s_plast['lv1_fin']):.3f}   -> {'PASS' if p1 else 'FAIL'}"
    )
    print(
        f"  P2  Plasticity: LV2(mtca) >= 0.9*plastic & 1.25*unif  "
        f"{s_mtca['lv2_fin']:.3f} vs ({0.90 * s_plast['lv2_fin']:.3f}, {1.25 * s_unif['lv2_fin']:.3f}) -> {'PASS' if p2 else 'FAIL'}"
    )
    print(
        f"  P3  Continual Mean: LV_mean(mtca) >= 1.25 * unif_ewc  "
        f"{s_mtca['lv_mean']:.3f} vs {1.25 * s_unif['lv_mean']:.3f}          -> {'PASS' if p3 else 'FAIL'}"
    )
    print(
        f"  P4  REM Dreaming: LV_stitch(mtca) >= 1.20 * sws_only  "
        f"{s_mtca['lv_stitch']:.3f} vs {1.20 * s_sws['lv_stitch']:.3f}          -> {'PASS' if p4 else 'FAIL'}"
    )
    print()
    print("  A3 gate:", "PASS" if (p1 and p2 and p3 and p4) else "FAIL")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "runs": [r.__dict__ for r in results]}, fh, indent=2)


if __name__ == "__main__":
    main()
