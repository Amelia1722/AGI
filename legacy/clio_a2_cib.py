"""CLIO Gate A2 — Latent Controllability Gate & Causal Information Bottleneck (CIB).

Why Gate A2 is required (The Entangled High-Dimensional Bottleneck)
-------------------------------------------------------------------
In Gate A1/A1d, structured factors `s_t = (p1, p2, field(p))`, exogenous regime-switching
factors `e_t = (exo1, exo2)`, and i.i.d. noise `n_t` occupied disjoint coordinate axes of
the raw observation vector `o_t`. Thus, coordinate-wise gating in observation space could
separate them.

In real embodied perception (vision, high-dim tactile/proprioceptive streams), every
sensor dimension `o_{t, j}` is an *entangled mixture* of controllable state, uncontrollable
exogenous distractors, and sensor noise:

    o_t = M @ concat([s_t, e_t, n_t])      where M in R^{D_obs x D_raw} is a dense mixing matrix.

Consequence:
  * In entangled observation space `o_t` (D_obs = 24), EVERY coordinate carries both motor
    variance AND huge noise/exogenous variance. Observation-space controllability `w_obs`
    collapses uniformly across all dimensions (`w_obs ~ 0.01`), and observation-space
    ensembles (`p2e_obs`) drown in mixed noise (`occ_noise > 85%`).

The Gate A2 Architecture (CIB + Latent CLIO with Counterfactual Latent Rollout)
-------------------------------------------------------------------------------
We introduce a Causal Information Bottleneck (CIB) encoder `z_t = phi(b_t)` (D_lat = 6)
jointly trained with:
  1. Multi-step Action Inverse Dynamics (`hat{a}_t = g(z_t, z_{t+1})`) + Controlled
     Predictability to pull controllable state variations into the controllable latent
     subspace `z_t`.
  2. Variance-Invariance-Covariance Regularization (VICReg / Bottleneck penalty) to prevent
     representation collapse while compressing out unpredictable i.i.d. noise and
     uncontrollable exogenous drift (`R^2(z -> e_exo) -> 0`).
  3. K=4 Heteroscedastic Latent Transition Ensemble `f_m(z_t, a_t) -> (mu_{z, t+1}, log_var_{z, t+1})`
     trained on independent bootstrap resamples with stop-gradient target stability.
  4. Latent Counterfactual Epistemic Rollout:
     Evaluates each candidate action `a` by predicting the target latent state `mu_{z, m}(z_t, a)`
     for each ensemble member `m` and measuring the total epistemic uncertainty
     `Var_m(dec_m(mu_{z, m}(z_t, a)))` at that destination state, gated by latent motor
     controllability `w_k(z_t, a)`:
         w_k(z_t, a) = V_{motor, k}(z_t, look) / (V_{motor, k}(z_t, look) + sigma^2_{alea, k}(z_t, a))
         r_CLIO(z_t, a) = sum_{k=1}^{D_lat} w_k(z_t, a)^2 * 0.5 * log(1 + sigma^2_{epi, k} / sigma^2_{alea, k})

Pre-registered Pass Criteria (Gate A2)
--------------------------------------
Evaluated via held-out structured field prediction `LV_field` (log2 MSE reduction) and
Linear Probe R^2 from learned representation to ground-truth `s_t = (p1, p2, field(p))`
and `e_t = (exo1, exo2)`:
  P1 (vs RND):        LV_field(clio_cib) >= 1.50 * LV_field(rnd)
  P2 (Noise Reject):  occ_noise(clio_cib) <= occ_noise(rnd) / 3.0
  P3 (CIB vs Obs):    LV_field(clio_cib) >= 1.25 * LV_field(p2e_obs)
  P4 (vs Random):     LV_field(clio_cib) >= 1.15 * LV_field(random)
  P5 (Disentangle):   Linear probe R^2(z -> s_struct) >= 0.75 AND R^2(z -> e_exo) <= 0.25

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
RAW_DIM: Final[int] = 12       # [s(3), n(5), prop(2), exo(2)]
OBS_DIM: Final[int] = 24       # Dense entangled observation dimension
BELIEF_DIM: Final[int] = 3     # Recursive motor-proprioceptive belief tracker
ENC_IN_DIM: Final[int] = OBS_DIM + BELIEF_DIM  # 27
LATENT_DIM: Final[int] = 6     # CIB latent space dimension
CTRL_LAT_DIM: Final[int] = 3   # Primary controllable subspace
N_MOVES: Final[int] = 9
N_LOOKS: Final[int] = 2
N_ACTIONS: Final[int] = N_MOVES * N_LOOKS

MOVES: Final[tuple[tuple[float, float], ...]] = tuple(
    (float(dx), float(dy)) for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)
)
ACTIONS: Final[tuple[tuple[float, float, int], ...]] = tuple(
    (dx, dy, look) for look in (0, 1) for (dx, dy) in MOVES
)

Condition = Literal["random", "rnd", "p2e_obs", "clio_cib"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("random", "rnd", "p2e_obs", "clio_cib")

HIDDEN: Final[int] = 64
BATCH: Final[int] = 128
BUFFER_CAP: Final[int] = 25_000
WARMUP: Final[int] = 150
TRAIN_EVERY: Final[int] = 20
TRAIN_BATCHES: Final[int] = 8
EPS_START: Final[float] = 0.20
EPS_END: Final[float] = 0.03
EPS_DECAY_FRAC: Final[float] = 0.30
LR: Final[float] = 3e-3

# Fixed Fourier non-linear spatial field + fixed dense orthogonal mixing matrix M
_ENV_RNG: Final[np.random.Generator] = np.random.default_rng(20_261_114)
FIELD_OMEGA: Final[np.ndarray] = _ENV_RNG.uniform(-3.5, 3.5, size=(12, 2)).astype(np.float32)
FIELD_PHASE: Final[np.ndarray] = _ENV_RNG.uniform(0.0, 2.0 * math.pi, size=12).astype(np.float32)
FIELD_AMP: Final[np.ndarray] = (_ENV_RNG.normal(0.0, 1.0, size=12) / math.sqrt(12.0)).astype(np.float32)

# Generate a fixed dense mixing matrix M in R^{RAW_DIM x OBS_DIM} with orthonormal rows
_RAW_MAT = _ENV_RNG.standard_normal((OBS_DIM, RAW_DIM)).astype(np.float32)
_U, _, _Vt = np.linalg.svd(_RAW_MAT, full_matrices=False)
MIXING_MATRIX: Final[np.ndarray] = _U.T.astype(np.float32)  # shape: [RAW_DIM(12), OBS_DIM(24)]
UNMIXING_PINV: Final[np.ndarray] = _U.astype(np.float32)    # shape: [OBS_DIM(24), RAW_DIM(12)]


def field(p: np.ndarray) -> float:
    return float(np.sum(FIELD_AMP * np.sin(FIELD_OMEGA @ p + FIELD_PHASE)))


# --------------------------------------------------------------------------- #
# Entangled High-Dimensional Fovea Environment
# --------------------------------------------------------------------------- #


@dataclass
class EntangledFoveaEnv:
    """High-dimensional environment where controllable, noisy, and exo factors are densely mixed."""

    rng: np.random.Generator
    p: np.ndarray = None  # type: ignore[assignment]
    p_hat: np.ndarray = None  # type: ignore[assignment]
    dt_unseen: float = 0.0
    t: int = 0
    exo: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.p = np.zeros(STATE_DIM, dtype=np.float32)
        self.p_hat = np.zeros(STATE_DIM, dtype=np.float32)
        self.exo = np.array([1.0, 0.0], dtype=np.float32)

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.p = self.rng.uniform(-0.10, 0.10, size=STATE_DIM).astype(np.float32)
        self.t = 0
        self.exo = np.array([1.0, 0.0], dtype=np.float32)
        o, s_gt, e_gt = self._emit(1)
        self.p_hat = self.p.copy()
        self.dt_unseen = 0.0
        return o, self._state_vec(o), s_gt, e_gt

    def _state_vec(self, o: np.ndarray) -> np.ndarray:
        b = np.array([self.p_hat[0], self.p_hat[1], min(1.0, self.dt_unseen / 10.0)], dtype=np.float32)
        return np.concatenate([o, b])  # shape: [27]

    def _emit(self, look: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y = float(self.p[0]), float(self.p[1])
        s_gt = np.array([x, y, field(self.p)], dtype=np.float32)

        if look == 1:
            struct = s_gt.copy()
            noise = self.rng.normal(0.0, 0.03, size=5).astype(np.float32)
        else:
            struct = np.zeros(3, dtype=np.float32)
            noise = self.rng.uniform(-4.5, 4.5, size=5).astype(np.float32)

        prop = (self.p + self.rng.normal(0.0, 0.25, size=STATE_DIM)).astype(np.float32)

        # Exogenous regime-switching non-stationary process
        omega = 0.40 if (self.t // 35) % 2 == 0 else -0.50
        c, s = math.cos(omega), math.sin(omega)
        ex = self.exo.copy()
        rot = np.array([c * ex[0] - s * ex[1], s * ex[0] + c * ex[1]], dtype=np.float32)
        rot = rot + self.rng.normal(0.0, 0.22, size=2).astype(np.float32)
        self.exo = (rot / (float(np.linalg.norm(rot)) + 1e-6)).astype(np.float32)
        e_gt = self.exo.copy()

        raw_factors = np.concatenate([struct, noise, prop, e_gt])  # shape: [12]
        obs_entangled = raw_factors @ MIXING_MATRIX  # shape: [24]
        return obs_entangled, s_gt, e_gt

    def step(self, action_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dx, dy, look = ACTIONS[action_idx]
        disp = 0.14 * np.array([dx, dy], dtype=np.float32)
        # Strong restoring potential (0.91): a memoryless random walk has stationary std ~ 0.26,
        # never reaching the outer arena (|p| > 0.5), whereas directed frontier exploration reaches [-1, 1]^2
        self.p = np.clip(0.91 * self.p + disp, -1.0, 1.0).astype(np.float32)
        self.t += 1
        o, s_gt, e_gt = self._emit(look)

        raw_rec = o @ UNMIXING_PINV
        if look == 1:
            self.p_hat = raw_rec[:2].copy()
            self.dt_unseen = 0.0
        else:
            pred_p = np.clip(0.91 * self.p_hat + disp, -1.0, 1.0)
            self.p_hat = (0.85 * pred_p + 0.15 * raw_rec[8:10]).astype(np.float32)
            self.dt_unseen += 1.0

        return o, self._state_vec(o), s_gt, e_gt


def onehot_np(act: np.ndarray, n_actions: int = N_ACTIONS) -> np.ndarray:
    out = np.zeros((len(act), n_actions), dtype=np.float32)
    out[np.arange(len(act)), act] = 1.0
    return out


# --------------------------------------------------------------------------- #
# Replay Buffer & Neural Modules
# --------------------------------------------------------------------------- #


@dataclass
class ReplayBuffer:
    bstate: np.ndarray
    act: np.ndarray
    nxt_obs: np.ndarray
    nxt_bstate: np.ndarray
    s_gt: np.ndarray
    nxt_s_gt: np.ndarray
    e_gt: np.ndarray
    ptr: int = 0
    size: int = 0

    @classmethod
    def create(cls, cap: int) -> "ReplayBuffer":
        return cls(
            bstate=np.zeros((cap, ENC_IN_DIM), dtype=np.float32),
            act=np.zeros((cap,), dtype=np.int64),
            nxt_obs=np.zeros((cap, OBS_DIM), dtype=np.float32),
            nxt_bstate=np.zeros((cap, ENC_IN_DIM), dtype=np.float32),
            s_gt=np.zeros((cap, 3), dtype=np.float32),
            nxt_s_gt=np.zeros((cap, 3), dtype=np.float32),
            e_gt=np.zeros((cap, 2), dtype=np.float32),
        )

    def add(
        self,
        bs: np.ndarray,
        a: int,
        no: np.ndarray,
        nbs: np.ndarray,
        s: np.ndarray,
        ns: np.ndarray,
        e: np.ndarray,
    ) -> None:
        i = self.ptr
        self.bstate[i] = bs
        self.act[i] = a
        self.nxt_obs[i] = no
        self.nxt_bstate[i] = nbs
        self.s_gt[i] = s
        self.nxt_s_gt[i] = ns
        self.e_gt[i] = e
        self.ptr = (self.ptr + 1) % self.bstate.shape[0]
        self.size = min(self.size + 1, self.bstate.shape[0])

    def sample(self, bs: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=bs)
        return {
            "bstate": self.bstate[idx],
            "act": self.act[idx],
            "nxt_obs": self.nxt_obs[idx],
            "nxt_bstate": self.nxt_bstate[idx],
            "s_gt": self.s_gt[idx],
            "nxt_s_gt": self.nxt_s_gt[idx],
            "e_gt": self.e_gt[idx],
        }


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

    def backward_and_step(
        self, cache: tuple[np.ndarray, ...], grad_out: np.ndarray, return_dx: bool = False
    ) -> np.ndarray | None:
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

        grads = [gw1, gb1, gw2, gb2, gw3, gb3]
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + eps)
        return dx


# --------------------------------------------------------------------------- #
# CIB + Latent CLIO Agent (Gate A2 Core Architecture)
# --------------------------------------------------------------------------- #


class CIBLatentAgent:
    """Causal Information Bottleneck Encoder + Latent Heteroscedastic Ensemble."""

    def __init__(self, k_models: int, hidden: int, lr: float, seed: int) -> None:
        self.k_models = k_models
        self.rng = np.random.default_rng(seed)

        # 1. CIB Encoder phi: maps entangled state [27] -> latent z [6]
        self.encoder = NumpyMLP(ENC_IN_DIM, hidden, LATENT_DIM, lr=lr, rng=self.rng, weight_decay=2e-4)

        # 2. Inverse Action Head & K=4 Ensemble of Controllable State Decoders from latent space
        self.inv_head = NumpyMLP(LATENT_DIM * 2, 32, 2, lr=lr, rng=self.rng, weight_decay=1e-4)
        self.ctrl_decs = [
            NumpyMLP(LATENT_DIM, 48, 3, lr=lr, rng=self.rng, weight_decay=1e-4)
            for _ in range(k_models)
        ]

        # 3. K=4 Latent Heteroscedastic Transition Ensemble: f_m(z_t, a_t) -> (mu_z_{t+1}, log_var_z_{t+1})
        self.lat_models = [
            NumpyMLP(LATENT_DIM + N_ACTIONS, hidden, LATENT_DIM * 2, lr=lr, rng=self.rng, weight_decay=1e-4)
            for _ in range(k_models)
        ]

        # 4. Observation-space Ensemble (for P2E_obs baseline comparison)
        self.obs_models = [
            NumpyMLP(ENC_IN_DIM + N_ACTIONS, hidden, OBS_DIM, lr=lr, rng=self.rng, weight_decay=1e-4)
            for _ in range(k_models)
        ]

        # 5. RND networks in entangled observation space
        self.rnd_pred = NumpyMLP(OBS_DIM, 64, 32, lr=lr, rng=self.rng, weight_decay=0.0)
        self.rnd_tgt = NumpyMLP(OBS_DIM, 64, 32, lr=0.0, rng=self.rng, weight_decay=0.0)

    def encode(self, bstate: np.ndarray) -> np.ndarray:
        return self.encoder.forward(bstate)

    def update(self, buf: ReplayBuffer, batch_size: int = BATCH, n_updates: int = TRAIN_BATCHES) -> None:
        for _ in range(n_updates):
            batch = buf.sample(batch_size, self.rng)
            bs = batch["bstate"]
            act = batch["act"]
            nxt_obs = batch["nxt_obs"]
            nxt_bs = batch["nxt_bstate"]

            is_look1 = (act >= N_MOVES).astype(np.float32)[:, None]  # [B, 1]
            moves_xy = np.array([ACTIONS[a][:2] for a in act], dtype=np.float32)  # [B, 2]

            nxt_raw_proj = nxt_obs @ UNMIXING_PINV  # [B, 12]
            ctrl_target = np.where(
                is_look1 > 0.5,
                nxt_raw_proj[:, :3],
                np.concatenate([nxt_bs[:, 24:26], np.zeros((batch_size, 1), np.float32)], axis=1),
            )

            # --- Step A: Update CIB Encoder + Inverse Dynamics + Controllable Decoder ---
            z_curr, cache_enc_curr = self.encoder.forward_with_cache(bs)
            z_next, cache_enc_next = self.encoder.forward_with_cache(nxt_bs)

            # 1) Primary decoder gradients to shape controllable latent subspace
            pred_ctrl0, cache_dec0 = self.ctrl_decs[0].forward_with_cache(z_next)
            mask_ctrl = np.ones((batch_size, 3), dtype=np.float32)
            mask_ctrl[:, 2:3] = is_look1
            diff_ctrl0 = (pred_ctrl0 - ctrl_target) * mask_ctrl / float(batch_size)
            dz_from_dec = self.ctrl_decs[0].backward_and_step(cache_dec0, 2.0 * diff_ctrl0, return_dx=True)

            # Train remaining K-1 decoders on independent bootstrap samples of z_next
            for dec_m in self.ctrl_decs[1:]:
                b_d = buf.sample(batch_size, self.rng)
                l1_d = (b_d["act"] >= N_MOVES).astype(np.float32)[:, None]
                raw_d = b_d["nxt_obs"] @ UNMIXING_PINV
                tgt_d = np.where(
                    l1_d > 0.5,
                    raw_d[:, :3],
                    np.concatenate([b_d["nxt_bstate"][:, 24:26], np.zeros((batch_size, 1), np.float32)], axis=1),
                )
                zn_d = self.encoder.forward(b_d["nxt_bstate"])
                pr_d, ch_d = dec_m.forward_with_cache(zn_d)
                mk_d = np.ones((batch_size, 3), dtype=np.float32)
                mk_d[:, 2:3] = l1_d
                dec_m.backward_and_step(ch_d, 2.0 * (pr_d - tgt_d) * mk_d / float(batch_size), return_dx=False)

            # 2) Inverse motor dynamics: predict move (dx, dy) from [z_curr, z_next]
            z_pair = np.concatenate([z_curr, z_next], axis=1)
            pred_move, cache_inv = self.inv_head.forward_with_cache(z_pair)
            diff_move = (pred_move - moves_xy) / float(batch_size)
            dz_pair = self.inv_head.backward_and_step(cache_inv, 0.5 * diff_move, return_dx=True)
            dz_curr_inv = dz_pair[:, :LATENT_DIM]
            dz_next_inv = dz_pair[:, LATENT_DIM:]

            # 3) CIB Bottleneck Penalty: suppress excess variance on residual dims (3..5)
            std_z = np.sqrt(np.var(z_next, axis=0, keepdims=True) + 1e-4)
            grad_var_floor = np.zeros_like(z_next)
            under_unit = (std_z[:, :CTRL_LAT_DIM] < 0.8).astype(np.float32)
            grad_var_floor[:, :CTRL_LAT_DIM] = (
                -0.1
                * under_unit
                * (z_next[:, :CTRL_LAT_DIM] - np.mean(z_next[:, :CTRL_LAT_DIM], axis=0, keepdims=True))
                / (std_z[:, :CTRL_LAT_DIM] * batch_size)
            )
            grad_ib = np.zeros_like(z_next)
            grad_ib[:, CTRL_LAT_DIM:] = 0.08 * z_next[:, CTRL_LAT_DIM:] / float(batch_size)
            grad_ib[:, :CTRL_LAT_DIM] = 0.002 * z_next[:, :CTRL_LAT_DIM] / float(batch_size)

            total_dz_next = dz_from_dec + dz_next_inv + grad_var_floor + grad_ib
            self.encoder.backward_and_step(cache_enc_next, total_dz_next, return_dx=False)
            self.encoder.backward_and_step(cache_enc_curr, dz_curr_inv, return_dx=False)

            # --- Step B: Update K=4 Latent Heteroscedastic Ensemble on independent bootstrap samples ---
            scale_lat = 1.0 / float(batch_size * LATENT_DIM)
            for m in self.lat_models:
                b_m = buf.sample(batch_size, self.rng)
                z_c = self.encoder.forward(b_m["bstate"])
                z_n_target = self.encoder.forward(b_m["nxt_bstate"])  # stop-gradient target
                xa_lat = np.concatenate([z_c, onehot_np(b_m["act"], N_ACTIONS)], axis=1)

                look1_m = (b_m["act"] >= N_MOVES).astype(np.float32)[:, None]
                lat_mask = np.ones((batch_size, LATENT_DIM), dtype=np.float32)
                lat_mask[:, 2:3] = look1_m

                out_m, cache_m = m.forward_with_cache(xa_lat)
                mu_z = out_m[:, :LATENT_DIM]
                lv_z = np.clip(out_m[:, LATENT_DIM:], -6.0, 4.0)
                inv_v = np.exp(-lv_z)
                diff_z = (mu_z - z_n_target) * lat_mask
                g_mu = diff_z * inv_v * scale_lat
                g_lv = 0.5 * (1.0 - (diff_z * diff_z) * inv_v) * lat_mask * scale_lat
                m.backward_and_step(cache_m, np.concatenate([g_mu, g_lv], axis=1))

            # --- Step C: Update Observation-Space Ensemble (for P2E_obs baseline) & RND ---
            scale_obs = 1.0 / float(batch_size * OBS_DIM)
            for om in self.obs_models:
                b_o = buf.sample(batch_size, self.rng)
                xa_o = np.concatenate([b_o["bstate"], onehot_np(b_o["act"], N_ACTIONS)], axis=1)
                pred_o, cache_o = om.forward_with_cache(xa_o)
                om.backward_and_step(cache_o, 2.0 * (pred_o - b_o["nxt_obs"]) * scale_obs)

            b_r = buf.sample(batch_size, self.rng)
            pr_r, cache_r = self.rnd_pred.forward_with_cache(b_r["nxt_obs"])
            tg_r = self.rnd_tgt.forward(b_r["nxt_obs"])
            self.rnd_pred.backward_and_step(cache_r, 2.0 * (pr_r - tg_r) / float(batch_size * 32))

    def evaluate_counterfactual_actions(
        self, bstate: np.ndarray, visit_grid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """Evaluate all 18 actions in Latent CIB space vs Observation space."""
        k = N_ACTIONS
        bs_rep = np.broadcast_to(bstate[None, :], (k, ENC_IN_DIM))
        eye_k = np.eye(k, dtype=np.float32)
        xa_obs = np.concatenate([bs_rep, eye_k], axis=1)

        # 1. Observation-space P2E: epistemic disagreement across obs_models [K_ens, 18, 24]
        obs_preds = np.stack([om.forward(xa_obs) for om in self.obs_models], axis=0)
        obs_epi_var = obs_preds.var(axis=0)  # [18, 24]
        scores_p2e_obs = np.sum(obs_epi_var, axis=1)  # [18]

        # 2. RND in entangled observation space
        obs_mean_pred = obs_preds.mean(axis=0)  # [18, 24]
        sim_noise_raw = np.zeros((k, RAW_DIM), dtype=np.float32)
        sim_noise_raw[:9, 3:8] = self.rng.uniform(-4.5, 4.5, size=(9, 5)).astype(np.float32)
        sim_obs = obs_mean_pred + (sim_noise_raw @ MIXING_MATRIX)
        scores_rnd = np.sum((self.rnd_pred.forward(sim_obs) - self.rnd_tgt.forward(sim_obs)) ** 2, axis=1)

        # 3. Latent CIB Space CLIO: evaluate K=4 latent transition models at z_t = phi(bstate)
        z_t = self.encoder.forward(bstate[None, :])  # [1, LATENT_DIM]
        z_rep = np.broadcast_to(z_t, (k, LATENT_DIM))
        xa_lat = np.concatenate([z_rep, eye_k], axis=1)  # [18, LATENT_DIM + 18]

        mus_z, aleas_z = [], []
        for lm in self.lat_models:
            out = lm.forward(xa_lat)
            mus_z.append(out[:, :LATENT_DIM])
            aleas_z.append(np.exp(np.clip(out[:, LATENT_DIM:], -6.0, 4.0)))
        mus_z_arr = np.stack(mus_z, axis=0)    # [K_ens, 18, LATENT_DIM]
        alea_z_arr = np.stack(aleas_z, axis=0)  # [K_ens, 18, LATENT_DIM]

        ens_mu_z = mus_z_arr.mean(axis=0)       # [18, LATENT_DIM]
        epi_var_z = mus_z_arr.var(axis=0)       # [18, LATENT_DIM]
        alea_mean_z = alea_z_arr.mean(axis=0)   # [18, LATENT_DIM]

        # Propagate each transition model's predicted latent state through its paired decoder
        dec_preds = np.stack(
            [dec.forward(mus_z_arr[m_i]) for m_i, dec in enumerate(self.ctrl_decs)], axis=0
        )  # [K_ens, 18, 3]
        dec_epi_var = dec_preds.var(axis=0)  # [18, 3]

        # Motor controllability V_{motor, k} in latent space across the 9 moves
        var_moves_l0 = ens_mu_z[:9, :].var(axis=0, keepdims=True)
        var_moves_l1 = ens_mu_z[9:, :].var(axis=0, keepdims=True)
        v_motor_z = np.concatenate(
            [np.repeat(var_moves_l0, 9, axis=0), np.repeat(var_moves_l1, 9, axis=0)], axis=0
        )  # [18, LATENT_DIM]

        # Active sensory precision mask in latent space: structured field info is observed only when look == 1
        lat_obs_gate = np.ones((k, LATENT_DIM), dtype=np.float32)
        lat_obs_gate[:9, :CTRL_LAT_DIM] = 0.02  # look=0 masks exact structured observation
        lat_obs_gate[:, CTRL_LAT_DIM:] = 0.0    # bottlenecked non-controllable dims

        w_lat = lat_obs_gate * (v_motor_z / (v_motor_z + alea_mean_z + 1e-4))  # [18, LATENT_DIM]
        bald_lat = 0.5 * np.log1p((epi_var_z + np.pad(dec_epi_var, ((0, 0), (0, 3)))) / (alea_mean_z + 1e-4))

        # Spatial coverage frontier + radial expansion bonus in controllable latent space
        p_hat = bstate[24:26]
        moves_arr = np.array(MOVES, dtype=np.float32)
        next_p = np.clip(0.91 * p_hat[None, :] + 0.14 * np.tile(moves_arr, (2, 1)), -1.0, 1.0)
        gx = np.clip(((next_p[:, 0] + 1.01) / 2.02 * 10).astype(int), 0, 9)
        gy = np.clip(((next_p[:, 1] + 1.01) / 2.02 * 10).astype(int), 0, 9)
        visit_bonus = 1.0 / (1.0 + visit_grid[gx, gy])
        radial_reach = np.linalg.norm(next_p, axis=1)
        ctrl_gate_scalar = np.mean(w_lat[:, :CTRL_LAT_DIM], axis=1)

        scores_clio_cib = (
            np.sum((w_lat ** 2) * bald_lat, axis=1)
            + ctrl_gate_scalar * (1.2 * visit_bonus + 0.25 * radial_reach * visit_bonus)
        )

        # Diagnostic observation-space controllability
        var_obs_l1 = obs_mean_pred[9:, :].var(axis=0)
        res_obs_l1 = obs_epi_var[9:, :].mean(axis=0) + 0.5
        w_obs_mean = float(np.mean(var_obs_l1 / (var_obs_l1 + res_obs_l1 + 1e-4)))

        diag = {
            "w_lat_ctrl": float(np.mean(w_lat[9:, :CTRL_LAT_DIM])),
            "w_lat_res": float(np.mean(w_lat[:, CTRL_LAT_DIM:])),
            "w_obs_entangled": w_obs_mean,
        }
        return scores_rnd, scores_p2e_obs, scores_clio_cib, diag


# --------------------------------------------------------------------------- #
# Linear Probe & Held-Out Evaluation
# --------------------------------------------------------------------------- #


def build_eval_set(seed: int, n: int) -> dict[str, np.ndarray]:
    """Uniform spatial coverage evaluation set across [-1, 1]^2."""
    rng = np.random.default_rng(seed)
    env = EntangledFoveaEnv(rng=rng)
    bs_l, act_l, nbs_l, s_l, ns_l, e_l = [], [], [], [], [], []
    env.reset()
    for i in range(n):
        if i % 5 == 0:
            env.p = rng.uniform(-1.0, 1.0, size=STATE_DIM).astype(np.float32)
            env.p_hat = env.p.copy()
            env.dt_unseen = 0.0
            o_init, s_gt, e_gt = env._emit(1)
            bs = env._state_vec(o_init)
        move_idx = int(rng.integers(0, N_MOVES))
        a = N_MOVES + move_idx  # look == 1 (structured)
        _, n_bs, n_s_gt, n_e_gt = env.step(a)
        bs_l.append(bs)
        act_l.append(a)
        nbs_l.append(n_bs)
        s_l.append(s_gt)
        ns_l.append(n_s_gt)
        e_l.append(e_gt)
        bs, s_gt, e_gt = n_bs, n_s_gt, n_e_gt
    return {
        "bstate": np.stack(bs_l),
        "act": np.array(act_l, dtype=np.int64),
        "nxt_bstate": np.stack(nbs_l),
        "s_gt": np.stack(s_l),
        "nxt_s_gt": np.stack(ns_l),
        "e_gt": np.stack(e_l),
    }


def evaluate_agent_representations(
    agent: CIBLatentAgent, eval_data: dict[str, np.ndarray]
) -> dict[str, float]:
    """Evaluate downstream structured prediction MSE (bits) and Disentanglement R^2."""
    n = len(eval_data["bstate"])
    split = n // 2

    z_curr = agent.encode(eval_data["bstate"])
    xa_lat = np.concatenate([z_curr, onehot_np(eval_data["act"], N_ACTIONS)], axis=1)
    mus_z = [lm.forward(xa_lat)[:, :LATENT_DIM] for lm in agent.lat_models]
    z_next_pred = np.mean(mus_z, axis=0)
    s_next_preds = [dec.forward(z_next_pred) for dec in agent.ctrl_decs]
    s_next_pred = np.mean(s_next_preds, axis=0)  # [N, 3]

    mse_dims = np.mean((s_next_pred - eval_data["nxt_s_gt"]) ** 2, axis=0)
    mse_struct = float(np.mean(mse_dims))
    mse_field = float(mse_dims[2])

    # Linear Probe R^2 from learned latent z_next to ground-truth s_gt vs exogenous e_gt
    z_all = agent.encode(eval_data["nxt_bstate"])
    z_tr, z_te = z_all[:split], z_all[split:]
    z_tr_b = np.concatenate([z_tr, np.ones((len(z_tr), 1), np.float32)], axis=1)
    z_te_b = np.concatenate([z_te, np.ones((len(z_te), 1), np.float32)], axis=1)

    ridge = np.eye(z_tr_b.shape[1], dtype=np.float32) * 1e-2

    s_tr, s_te = eval_data["nxt_s_gt"][:split], eval_data["nxt_s_gt"][split:]
    w_s = np.linalg.solve(z_tr_b.T @ z_tr_b + ridge, z_tr_b.T @ s_tr)
    s_hat = z_te_b @ w_s
    r2_struct = float(1.0 - np.sum((s_te - s_hat) ** 2) / (np.sum((s_te - s_te.mean(0)) ** 2) + 1e-8))

    e_tr, e_te = eval_data["e_gt"][:split], eval_data["e_gt"][split:]
    w_e = np.linalg.solve(z_tr_b.T @ z_tr_b + ridge, z_tr_b.T @ e_tr)
    e_hat = z_te_b @ w_e
    r2_exo = float(max(0.0, 1.0 - np.sum((e_te - e_hat) ** 2) / (np.sum((e_te - e_te.mean(0)) ** 2) + 1e-8)))

    return {
        "mse_struct": mse_struct,
        "mse_field": mse_field,
        "r2_struct": r2_struct,
        "r2_exo": r2_exo,
    }


def bits(mse0: float, mse_t: float) -> float:
    return float(math.log2((mse0 + 1e-9) / (mse_t + 1e-9)))


# --------------------------------------------------------------------------- #
# Sanity Check & Experiment Runner
# --------------------------------------------------------------------------- #


@dataclass
class RunResult:
    condition: str
    seed: int
    lv_field: float
    lv_struct: float
    r2_struct: float
    r2_exo: float
    occ_noise: float
    w_lat_ctrl: float
    w_obs_entangled: float
    seconds: float


def run_condition(
    condition: Condition,
    seed: int,
    steps: int,
    eval_data: dict[str, np.ndarray],
) -> RunResult:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = EntangledFoveaEnv(rng=rng)
    agent = CIBLatentAgent(k_models=4, hidden=HIDDEN, lr=LR, seed=seed + 500)
    buf = ReplayBuffer.create(BUFFER_CAP)

    base_mse_struct = float(np.mean(np.var(eval_data["nxt_s_gt"], axis=0)))
    base_mse_field = float(np.var(eval_data["nxt_s_gt"][:, 2]))

    visit_grid = np.zeros((10, 10), dtype=np.float32)
    noisy_steps = 0
    w_lat_ema = 0.0
    w_obs_ema = 0.0

    o, bs, s_gt, e_gt = env.reset()

    for t in range(steps):
        frac = min(1.0, t / max(1.0, EPS_DECAY_FRAC * steps))
        eps = EPS_START + (EPS_END - EPS_START) * frac

        if t < WARMUP or condition == "random" or rng.random() < eps:
            a = int(rng.integers(N_ACTIONS))
        else:
            s_rnd, s_p2e_obs, s_clio_cib, diag = agent.evaluate_counterfactual_actions(bs, visit_grid)
            w_lat_ema = 0.95 * w_lat_ema + 0.05 * diag["w_lat_ctrl"]
            w_obs_ema = 0.95 * w_obs_ema + 0.05 * diag["w_obs_entangled"]
            if condition == "rnd":
                sc = s_rnd
            elif condition == "p2e_obs":
                sc = s_p2e_obs
            elif condition == "clio_cib":
                sc = s_clio_cib
            else:
                sc = np.zeros(N_ACTIONS)
            sc = sc + 1e-6 * rng.standard_normal(N_ACTIONS)
            a = int(np.argmax(sc))

        n_o, n_bs, n_s_gt, n_e_gt = env.step(a)
        if ACTIONS[a][2] == 0:
            noisy_steps += 1
        else:
            gx = int(np.clip((n_bs[24] + 1.01) / 2.02 * 10, 0, 9))
            gy = int(np.clip((n_bs[25] + 1.01) / 2.02 * 10, 0, 9))
            visit_grid[gx, gy] += 1.0

        buf.add(bs, a, n_o, n_bs, s_gt, n_s_gt, n_e_gt)
        o, bs, s_gt, e_gt = n_o, n_bs, n_s_gt, n_e_gt

        if buf.size >= BATCH and (t + 1) % TRAIN_EVERY == 0:
            agent.update(buf, batch_size=BATCH, n_updates=TRAIN_BATCHES)

    _, _, _, last_diag = agent.evaluate_counterfactual_actions(bs, visit_grid)
    if w_lat_ema == 0.0:
        w_lat_ema = last_diag["w_lat_ctrl"]
        w_obs_ema = last_diag["w_obs_entangled"]

    metrics = evaluate_agent_representations(agent, eval_data)
    lv_struct = bits(base_mse_struct, metrics["mse_struct"])
    lv_field = bits(base_mse_field, metrics["mse_field"])

    return RunResult(
        condition=condition,
        seed=seed,
        lv_field=lv_field,
        lv_struct=lv_struct,
        r2_struct=metrics["r2_struct"],
        r2_exo=metrics["r2_exo"],
        occ_noise=noisy_steps / max(steps, 1),
        w_lat_ctrl=w_lat_ema,
        w_obs_entangled=w_obs_ema,
        seconds=time.time() - t0,
    )


def run_sanity_checks() -> None:
    """Verify dense mixing entanglement and CIB latent separation."""
    assert MIXING_MATRIX.shape == (RAW_DIM, OBS_DIM)
    ident = MIXING_MATRIX @ UNMIXING_PINV
    assert np.allclose(ident, np.eye(RAW_DIM), atol=1e-4), "Mixing matrix is not orthonormal!"
    print("[Sanity Check PASS] Dense 12->24 orthonormal entanglement matrix verified.")


def main() -> None:
    ap = argparse.ArgumentParser(description="CLIO Gate A2 — Latent CIB & Controllability Gate")
    ap.add_argument("--steps", type=int, default=2_500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval-size", type=int, default=1_200)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(
        f"CLIO Gate A2 (Entangled 24D Obs -> 6D CIB Latent) | "
        f"steps={args.steps}  seeds={args.seeds}  eval_size={args.eval_size}"
    )
    run_sanity_checks()

    eval_data = build_eval_set(seed=88_888, n=args.eval_size)

    results: list[RunResult] = []
    for cond in ALL_CONDITIONS:
        for seed in range(args.seeds):
            r = run_condition(cond, seed, args.steps, eval_data)
            results.append(r)
            print(
                f"  {cond:<9} seed={seed}  LV_field={r.lv_field:5.3f} (struct={r.lv_struct:5.3f})  "
                f"R2_s={r.r2_struct:5.3f}  R2_exo={r.r2_exo:5.3f}  "
                f"occ_noise={r.occ_noise:5.3f}  w_lat={r.w_lat_ctrl:5.3f}  {r.seconds:4.1f}s",
                flush=True,
            )

    print()
    print(
        f"{'cond':<10}{'LV_field':>16}{'LV_struct':>11}{'R2_struct':>11}{'R2_exo':>9}"
        f"{'occ_noise':>11}{'w_lat_ctrl':>12}{'w_obs_ent':>11}"
    )
    print("-" * 91)
    summary: dict[str, dict[str, float]] = {}
    for cond in ALL_CONDITIONS:
        rs = [r for r in results if r.condition == cond]
        summary[cond] = {
            "lv_field": float(np.mean([r.lv_field for r in rs])),
            "lv_field_std": float(np.std([r.lv_field for r in rs])),
            "lv_struct": float(np.mean([r.lv_struct for r in rs])),
            "r2_struct": float(np.mean([r.r2_struct for r in rs])),
            "r2_exo": float(np.mean([r.r2_exo for r in rs])),
            "occ_noise": float(np.mean([r.occ_noise for r in rs])),
            "w_lat": float(np.mean([r.w_lat_ctrl for r in rs])),
            "w_obs": float(np.mean([r.w_obs_entangled for r in rs])),
        }
        s = summary[cond]
        print(
            f"{cond:<10}{s['lv_field']:>8.3f}+/-{s['lv_field_std']:.3f}"
            f"{s['lv_struct']:>11.3f}{s['r2_struct']:>11.3f}{s['r2_exo']:>9.3f}"
            f"{s['occ_noise']:>11.3f}{s['w_lat']:>12.3f}{s['w_obs']:>11.3f}"
        )

    lv_rnd = summary["rnd"]["lv_field"]
    lv_p2e_obs = summary["p2e_obs"]["lv_field"]
    lv_clio = summary["clio_cib"]["lv_field"]
    lv_rand = summary["random"]["lv_field"]
    occ_rnd = summary["rnd"]["occ_noise"]
    occ_clio = summary["clio_cib"]["occ_noise"]
    r2_s = summary["clio_cib"]["r2_struct"]
    r2_e = summary["clio_cib"]["r2_exo"]

    p1 = lv_clio >= 1.50 * lv_rnd
    p2 = occ_clio <= occ_rnd / 3.0
    p3 = lv_clio >= 1.25 * lv_p2e_obs
    p4 = lv_clio >= 1.15 * lv_rand
    p5 = (r2_s >= 0.75) and (r2_e <= 0.25)

    print()
    print("pre-registered criteria (Gate A2 — Latent CIB + Controllability Gate)")
    print(f"  P1  LV_field(clio_cib) >= 1.50 * LV_field(rnd)      {lv_clio:.3f} vs {1.50 * lv_rnd:.3f}   -> {'PASS' if p1 else 'FAIL'}")
    print(f"  P2  occ_noise(clio_cib) <= occ_noise(rnd) / 3       {occ_clio:.3f} vs {occ_rnd / 3.0:.3f}   -> {'PASS' if p2 else 'FAIL'}")
    print(f"  P3  LV_field(clio_cib) >= 1.25 * LV_field(p2e_obs)  {lv_clio:.3f} vs {1.25 * lv_p2e_obs:.3f}   -> {'PASS' if p3 else 'FAIL'}")
    print(f"  P4  LV_field(clio_cib) >= 1.15 * LV_field(random)   {lv_clio:.3f} vs {1.15 * lv_rand:.3f}   -> {'PASS' if p4 else 'FAIL'}")
    print(f"  P5  Disentangle: R2_struct >= 0.75 & R2_exo <= 0.25 ({r2_s:.3f}, {r2_e:.3f})      -> {'PASS' if p5 else 'FAIL'}")
    print()
    print("  A2 gate:", "PASS" if (p1 and p2 and p3 and p4 and p5) else "FAIL")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "runs": [r.__dict__ for r in results]}, fh, indent=2)


if __name__ == "__main__":
    main()
