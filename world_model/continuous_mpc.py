"""NEURO-AIF Step 4B — Ensemble Dynamics, Online q(xi_t) Identification & Adaptive MPPI (`world_model/continuous_mpc.py`).

Implements:
- `ContinuousMPCConfig`: Unified hyperparameters for Step 4B world model, online
  physical latent inference, and GPU-parallel MPPI continuous EFE control.
- `EnsembleDynamicsModel`: PyTorch CUDA/CPU vectorized E >= 4 MLP ensemble
  predicting base dynamics, bounded xi-conditioned nonlinear residuals, and
  physics-invariant step costs learned purely from black-box scalar rewards.
- `OnlineXiEstimator`: Black-box episodic Bayesian posterior estimator
  q(xi_t) = N(mu_xi, Sigma_xi) via innovation-adaptive Joseph-form EW-RLS /
  Kalman filtering over recent H transitions (zero xi_gt supervision), bridged
  directly to `neuro_aif_general_planner.FactorBelief(..., continuous_xi=mu_xi)`.
- `AdaptiveMPPIAgent`: Full E >= 4 ensemble + closed-loop online q(xi_t)
  inference + GPU-parallel MPPI continuous EFE control.
- `FixedMPCAgent`: Fair baseline with identical E >= 4 ensemble & MPPI planner
  but fixed nominal xi = 0 (no online adaptation).
- `ModelFreeSACAgent`: Fair continuous Soft Actor-Critic baseline trained under
  the identical transition budget.

All three agents enforce bit-exact `get_long_term_state_snapshot()` invariance
under `freeze_learning=True`, while `AdaptiveMPPIAgent` continues updating its
episodic q(xi_t) posterior in closed loop.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_aif_general_planner import FactorBelief


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass
class ContinuousMPCConfig:
    """Configuration for Step 4B Ensemble Dynamics, Online Xi Inference, and MPPI."""

    obs_dim: int = 6
    action_dim: int = 2
    xi_dim: int = 4
    ensemble_size: int = 4
    hidden_dim: int = 128
    history_len: int = 16
    horizon: int = 15
    num_samples: int = 512
    mppi_lambda: float = 0.5
    mppi_noise_std: float = 0.35
    epistemic_weight: float = 0.15
    device: str = "cuda"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.obs_dim < 1:
            raise ValueError(f"obs_dim must be >= 1, got {self.obs_dim}")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")
        if self.xi_dim < 3:
            raise ValueError(f"xi_dim must be >= 3, got {self.xi_dim}")
        if self.ensemble_size < 4:
            raise ValueError(f"ensemble_size must be >= 4, got {self.ensemble_size}")
        if self.hidden_dim < 16:
            raise ValueError(f"hidden_dim must be >= 16, got {self.hidden_dim}")


def _resolve_device(device_str: str) -> torch.device:
    if str(device_str).startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    return torch.device("cpu")


def _build_cfg(
    cfg: ContinuousMPCConfig | None,
    *,
    obs_dim: int | None = None,
    action_dim: int | None = None,
    xi_dim: int | None = None,
    ensemble_size: int | None = None,
    hidden_dim: int | None = None,
    history_len: int | None = None,
    horizon: int | None = None,
    num_samples: int | None = None,
    mppi_lambda: float | None = None,
    mppi_noise_std: float | None = None,
    epistemic_weight: float | None = None,
    device: str | None = None,
    seed: int | None = None,
) -> ContinuousMPCConfig:
    base = copy.deepcopy(cfg) if cfg is not None else ContinuousMPCConfig()
    overrides = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "xi_dim": xi_dim,
        "ensemble_size": ensemble_size,
        "hidden_dim": hidden_dim,
        "history_len": history_len,
        "horizon": horizon,
        "num_samples": num_samples,
        "mppi_lambda": mppi_lambda,
        "mppi_noise_std": mppi_noise_std,
        "epistemic_weight": epistemic_weight,
        "device": device,
        "seed": seed,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(base, k, v)
    base.__post_init__()
    return base


def _clone_state_obj(obj: Any) -> Any:
    """Recursively detach/copy nested tensors, numpy arrays, and containers to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, dict):
        return {k: _clone_state_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_obj(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_obj(x) for x in obj)
    return copy.deepcopy(obj)


# --------------------------------------------------------------------------- #
# Batched E >= 4 MLP Ensemble Dynamics & Cost Model
# --------------------------------------------------------------------------- #


class _BatchedEnsembleMLP(nn.Module):
    """Vectorized E-member 3-layer MLP using batched tensor weights `[E, in, out]`."""

    def __init__(
        self,
        ensemble_size: int,
        in_dim: int,
        h1: int,
        h2: int,
        out_dim: int,
        *,
        out_scale: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        def _init_layer(d_in: int, d_out: int, scale: float) -> tuple[nn.Parameter, nn.Parameter]:
            bound = scale * math.sqrt(2.0 / max(d_in, 1))
            w = torch.empty((ensemble_size, d_in, d_out), dtype=torch.float32).normal_(
                mean=0.0, std=bound, generator=gen
            )
            b = torch.zeros((ensemble_size, 1, d_out), dtype=torch.float32)
            return nn.Parameter(w), nn.Parameter(b)

        self.w1, self.b1 = _init_layer(in_dim, h1, 1.0)
        self.w2, self.b2 = _init_layer(h1, h2, 1.0)
        self.w3, self.b3 = _init_layer(h2, out_dim, out_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: accepts `[B, in_dim]` or `[E, B, in_dim]`, returns `[E, B, out_dim]`."""
        if x.ndim == 2:
            h = F.silu(torch.matmul(x.unsqueeze(0), self.w1) + self.b1)
        else:
            h = F.silu(torch.bmm(x, self.w1) + self.b1)
        h = F.silu(torch.bmm(h, self.w2) + self.b2)
        return torch.bmm(h, self.w3) + self.b3


class EnsembleDynamicsModel(nn.Module):
    """PyTorch CUDA/CPU E >= 4 MLP ensemble for dynamics + physics-invariant cost."""

    def __init__(
        self,
        obs_dim: int = 6,
        action_dim: int = 2,
        xi_dim: int = 4,
        ensemble_size: int = 4,
        hidden_dim: int = 128,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if ensemble_size < 4:
            raise ValueError(f"ensemble_size must be >= 4, got {ensemble_size}")

        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.xi_dim = int(xi_dim)
        self.ensemble_size = int(ensemble_size)
        self.hidden_dim = int(hidden_dim)

        h1 = int(hidden_dim)
        h2 = max(32, int(hidden_dim) // 2)

        # Base dynamics: (s_t, a_t, a_{t-1}) -> delta_s
        self.base_net = _BatchedEnsembleMLP(
            ensemble_size=ensemble_size,
            in_dim=obs_dim + 2 * action_dim,
            h1=h1,
            h2=h2,
            out_dim=obs_dim,
            out_scale=0.3,
            seed=seed * 31 + 11,
        )
        # Bounded xi-conditioned nonlinear residual: (s_t, a_t, a_{t-1}, xi_t) -> delta_xi
        self.xi_net = _BatchedEnsembleMLP(
            ensemble_size=ensemble_size,
            in_dim=obs_dim + 2 * action_dim + xi_dim,
            h1=h2,
            h2=h2,
            out_dim=obs_dim,
            out_scale=0.05,
            seed=seed * 31 + 29,
        )
        # Physics-invariant cost head: (s_{t+1}, a_t) -> cost >= 0
        self.cost_net = _BatchedEnsembleMLP(
            ensemble_size=ensemble_size,
            in_dim=obs_dim + action_dim,
            h1=h1,
            h2=h2,
            out_dim=1,
            out_scale=0.3,
            seed=seed * 31 + 47,
        )

        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))

    def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / torch.clamp(self.obs_std, min=0.1)

    def predict_base(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        """Predict base state transition delta `[E, B, obs_dim]`."""
        x = torch.cat([self._norm_obs(obs), action, prev_action], dim=-1)
        return self.base_net(x)

    def predict_xi_residual(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        xi: torch.Tensor,
    ) -> torch.Tensor:
        """Predict bounded nonlinear xi-conditioned residual `[E, B, obs_dim]`."""
        xi_bounded = torch.tanh(xi / 3.0)
        x = torch.cat([self._norm_obs(obs), action, prev_action, xi_bounded], dim=-1)
        return 0.15 * torch.tanh(self.xi_net(x))

    def predict_cost(self, next_obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict physics-invariant step cost `[E, B]` from `(s_{t+1}, a_t)`."""
        x = torch.cat([self._norm_obs(next_obs), action], dim=-1)
        return F.softplus(self.cost_net(x).squeeze(-1))

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        xi: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convenience forward returning `(delta_mean, delta_std, cost_mean)`."""
        if prev_action is None:
            prev_action = torch.zeros_like(action)
        delta_ens = self.predict_base(obs, action, prev_action)
        if xi is not None:
            delta_ens = delta_ens + self.predict_xi_residual(obs, action, prev_action, xi)
        delta_mean = delta_ens.mean(dim=0)
        delta_std = delta_ens.std(dim=0)
        next_obs = obs + delta_mean
        cost_mean = self.predict_cost(next_obs, action).mean(dim=0)
        return delta_mean, delta_std, cost_mean

    @torch.no_grad()
    def compute_nominal_action_jacobian(self) -> np.ndarray:
        """Estimate frozen nominal action Jacobian `d(Delta s) / d(a)` of shape `[action_dim, obs_dim]`."""
        dev = self.obs_mean.device
        s0 = self.obs_mean.unsqueeze(0).expand(self.action_dim, -1)
        a_prev = torch.zeros((self.action_dim, self.action_dim), dtype=torch.float32, device=dev)
        eye = torch.eye(self.action_dim, dtype=torch.float32, device=dev) * 0.5
        d_pos = self.predict_base(s0, eye, a_prev).mean(dim=0)
        d_neg = self.predict_base(s0, -eye, a_prev).mean(dim=0)
        jac = (d_pos - d_neg).detach().cpu().numpy().astype(np.float64)
        return jac


# --------------------------------------------------------------------------- #
# Online Bayesian Physical Parameter Estimator q(xi_t) = N(mu_xi, Sigma_xi)
# --------------------------------------------------------------------------- #


class OnlineXiEstimator:
    """Black-box online Bayesian posterior q(xi_t) = N(mu_xi, Sigma_xi) via adaptive EW-RLS.

    Operates strictly on recent black-box transitions `(s_t, a_t, s_{t+1})` with
    zero access to ground-truth physical parameters `xi_gt`. Maintains an episodic
    Gaussian posterior over residual local dynamics parameters `W_t` and projects
    its physical-response blocks into permutation-invariant latent coordinates
    `(mu_xi, cov_xi)` connected to `FactorBelief.continuous_xi`.
    """

    def __init__(
        self,
        obs_dim: int = 6,
        action_dim: int = 2,
        xi_dim: int = 4,
        history_len: int = 16,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.xi_dim = int(xi_dim)
        self.history_len = int(history_len)
        self.feat_dim = 2 * self.action_dim + self.obs_dim + 1

        # Block-structured prior variance over [a_t, a_{t-1}, s_t, 1]
        prior_diag = np.concatenate(
            [
                np.full(self.action_dim, 1.50, dtype=np.float64),
                np.full(self.action_dim, 1.00, dtype=np.float64),
                np.full(self.obs_dim, 0.20, dtype=np.float64),
                np.array([0.02], dtype=np.float64),
            ],
            axis=0,
        )
        self._prior_diag: np.ndarray = prior_diag
        self._prior_P: np.ndarray = np.diag(prior_diag)

        # Long-term reference action Jacobian (updated ONLY when freeze_learning=False)
        init_jac = np.zeros((self.action_dim, self.obs_dim), dtype=np.float64)
        for j in range(self.action_dim):
            init_jac[j, min(j, self.obs_dim - 1)] = 0.25
        self._nominal_action_jac: np.ndarray = init_jac

        # Episodic state
        self._history: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=self.history_len
        )
        self._prev_action: np.ndarray = np.zeros(self.action_dim, dtype=np.float64)
        self._W: np.ndarray = np.zeros((self.feat_dim, self.obs_dim), dtype=np.float64)
        self._P: np.ndarray = self._prior_P.copy()
        self._noise_var: float = 1e-3
        self._step_count: int = 0
        self._shift_cooldown: int = 0
        self._high_innov_streak: int = 0
        self._just_shifted: bool = False
        self._shift_events: int = 0
        self._mu_xi: np.ndarray = np.zeros(self.xi_dim, dtype=np.float32)
        self._cov_xi: np.ndarray = np.eye(self.xi_dim, dtype=np.float32) * 0.5
        self._last_obs: np.ndarray = np.zeros(self.obs_dim, dtype=np.float32)
        self.last_belief: FactorBelief = self.to_factor_belief(self._last_obs)

    def reset(self) -> None:
        """Reset purely episodic posterior & sliding history (leaves long-term Jacobian intact)."""
        self._history.clear()
        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._W = np.zeros((self.feat_dim, self.obs_dim), dtype=np.float64)
        self._P = self._prior_P.copy()
        self._noise_var = 1e-3
        self._step_count = 0
        self._shift_cooldown = 0
        self._high_innov_streak = 0
        self._just_shifted = False
        self._shift_events = 0
        self._mu_xi = np.zeros(self.xi_dim, dtype=np.float32)
        self._cov_xi = np.eye(self.xi_dim, dtype=np.float32) * 0.5
        self._last_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self.last_belief = self.to_factor_belief(self._last_obs)

    def set_nominal_action_jacobian(self, jac: np.ndarray) -> None:
        """Update long-term nominal action Jacobian (called only during freeze_learning=False)."""
        arr = np.asarray(jac, dtype=np.float64).reshape(self.action_dim, self.obs_dim)
        if np.all(np.isfinite(arr)) and float(np.linalg.norm(arr)) > 1e-5:
            self._nominal_action_jac = arr.copy()

    def get_long_term_state(self) -> dict[str, Any]:
        """Return deep copy of long-term state for freeze_learning snapshot checks."""
        return {"nominal_action_jac": self._nominal_action_jac.copy()}

    def _build_psi(self, obs: np.ndarray, action: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(action, dtype=np.float64).reshape(self.action_dim),
                np.asarray(prev_action, dtype=np.float64).reshape(self.action_dim),
                np.asarray(obs, dtype=np.float64).reshape(self.obs_dim),
                np.array([1.0], dtype=np.float64),
            ],
            axis=0,
        )

    def _update_xi_summary(self) -> None:
        d_a = self.action_dim
        d_s = self.obs_dim
        w_act = self._W[0:d_a, :]
        w_delay = self._W[d_a : 2 * d_a, :]
        w_state = self._W[2 * d_a : 2 * d_a + d_s, :]
        w_bias = self._W[2 * d_a + d_s :, :]

        jac = self._nominal_action_jac
        jac_norm_sq = float(np.sum(jac * jac)) + 1e-4
        jac_norm = math.sqrt(jac_norm_sq)

        # Permutation-invariant physical summary coordinates
        xi_0 = float(np.sum(w_act * jac) / jac_norm_sq)
        xi_1 = float(np.sum(w_delay * jac) / jac_norm_sq + 0.25 * np.linalg.norm(w_delay) / (jac_norm + 1e-4))
        xi_2 = float(np.trace(w_state))
        xi_3 = float(np.linalg.norm(w_act) + np.linalg.norm(w_state) + np.linalg.norm(w_bias))

        base_vec = [xi_0, xi_1, xi_2, xi_3]
        if self.xi_dim > 4:
            extra = [float(np.linalg.norm(w_act)), float(np.linalg.norm(w_delay)), float(np.linalg.norm(w_state))]
            while len(base_vec) < self.xi_dim:
                base_vec.append(extra[(len(base_vec) - 4) % len(extra)])
        mu = np.asarray(base_vec[: self.xi_dim], dtype=np.float64)
        mu = np.clip(np.nan_to_num(mu, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        self._mu_xi = mu.astype(np.float32)

        # Positive-definite diagonal posterior covariance from Kalman P_t block traces
        p_diag = np.diag(self._P)
        scale = max(self._noise_var, 1e-4)
        c0 = float(np.mean(p_diag[0:d_a])) * scale
        c1 = float(np.mean(p_diag[d_a : 2 * d_a])) * scale
        c2 = float(np.mean(p_diag[2 * d_a : 2 * d_a + d_s])) * scale
        c3 = float(np.mean(p_diag[2 * d_a + d_s :])) * scale
        c_list = [c0, c1, c2, c3]
        while len(c_list) < self.xi_dim:
            c_list.append(c3)
        c_arr = np.clip(np.asarray(c_list[: self.xi_dim], dtype=np.float64), 1e-5, 2.0)
        self._cov_xi = np.diag(c_arr).astype(np.float32)

    def predict_residual(self, obs: np.ndarray, action: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        """Predict online linear residual correction `W_t^T psi` of shape `[obs_dim]`."""
        psi = self._build_psi(obs, action, prev_action)
        return np.clip(psi @ self._W, -1.5, 1.5).astype(np.float32)

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        nominal_delta: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update episodic posterior q(xi_t) from one black-box transition `(s_t, a_t, s_{t+1})`."""
        s = np.asarray(obs, dtype=np.float64).reshape(self.obs_dim)
        a = np.asarray(action, dtype=np.float64).reshape(self.action_dim)
        ns = np.asarray(next_obs, dtype=np.float64).reshape(self.obs_dim)
        nom = (
            np.zeros(self.obs_dim, dtype=np.float64)
            if nominal_delta is None
            else np.asarray(nominal_delta, dtype=np.float64).reshape(self.obs_dim)
        )

        y = (ns - s) - nom
        psi = self._build_psi(s, a, self._prev_action)
        pred = psi @ self._W
        innov = y - pred
        innov_sq = float(np.mean(innov * innov))

        # Sustained innovation-adaptive shock / mid-episode shift detector (prevents false-positive thrashing)
        pred_quad = float(psi @ self._P @ psi)
        s_pred = max(self._noise_var, 1e-5) * (1.0 + max(pred_quad, 0.0))
        nis = innov_sq / max(s_pred, 1e-6)

        if self._shift_cooldown == 0 and nis > 6.0 and innov_sq > 6e-4:
            self._high_innov_streak += 1
        else:
            self._high_innov_streak = 0

        self._just_shifted = False
        shock_triggered = (
            self._step_count >= 5
            and self._shift_cooldown == 0
            and (self._high_innov_streak >= 2 or (nis > 14.0 and innov_sq > 2.5e-3))
        )

        if shock_triggered:
            # Mid-episode regime shift detected: inflate covariance & noise floor with mild damping (no 80% wipe)
            self._P = 0.25 * self._P + 0.90 * self._prior_P
            self._W = 0.50 * self._W
            self._noise_var = float(np.clip(max(self._noise_var, 0.50 * innov_sq, 2e-3), 1e-5, 0.5))
            innov = y - (psi @ self._W)
            self._shift_cooldown = 16
            self._high_innov_streak = 0
            self._just_shifted = True
            self._shift_events += 1
        else:
            if self._shift_cooldown > 0:
                self._shift_cooldown -= 1
                if self._shift_cooldown >= 10:
                    lam = 0.75
                    q_scale = 0.012
                else:
                    lam = 0.85
                    q_scale = 0.006
            else:
                lam = 0.85 if nis > 3.0 else 0.92
                q_scale = 0.004
            self._P = (self._P / lam) + q_scale * self._prior_P

        # Bound covariance diagonals symmetrically to prevent drift during low excitation
        diag_ratio = np.diag(self._P) / np.maximum(self._prior_diag * 2.5, 1e-6)
        if np.any(diag_ratio > 1.0):
            inv_s = 1.0 / np.sqrt(np.maximum(diag_ratio, 1.0))
            self._P = (inv_s[:, None] * self._P) * inv_s[None, :]

        # Joseph-form Kalman / EW-RLS update
        r_obs = 4e-4
        p_psi = self._P @ psi
        denom = r_obs + float(psi @ p_psi)
        k_gain = p_psi / max(denom, 1e-8)

        self._W = np.clip(self._W + np.outer(k_gain, innov), -5.0, 5.0)
        eye_p = np.eye(self.feat_dim, dtype=np.float64)
        i_kp = eye_p - np.outer(k_gain, psi)
        self._P = i_kp @ self._P @ i_kp.T + r_obs * np.outer(k_gain, k_gain)
        self._P = 0.5 * (self._P + self._P.T)

        post_err = float(np.mean((y - (psi @ self._W)) ** 2))
        self._noise_var = float(np.clip(0.85 * self._noise_var + 0.15 * post_err, 1e-5, 0.5))

        self._history.append((s.astype(np.float32), a.astype(np.float32), ns.astype(np.float32), y.astype(np.float32)))
        self._prev_action = a.copy()
        self._step_count += 1
        self._last_obs = ns.astype(np.float32)
        self._update_xi_summary()
        self.last_belief = self.to_factor_belief(self._last_obs)
        return self._mu_xi.copy(), self._cov_xi.copy()

    def get_posterior(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mu_xi: float32[xi_dim], cov_xi: float32[xi_dim, xi_dim])`."""
        return self._mu_xi.copy(), self._cov_xi.copy()

    def get_rls_state(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return `(W: float32[p, obs_dim], P: float32[p, p], noise_var: float)` for MPPI."""
        return (
            self._W.astype(np.float32).copy(),
            self._P.astype(np.float32).copy(),
            float(self._noise_var),
        )

    @property
    def recently_shifted(self) -> bool:
        """True on the single step immediately following a detected innovation shock."""
        return bool(self._just_shifted)

    def to_factor_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        """Build unified `neuro_aif_general_planner.FactorBelief` with `continuous_xi`."""
        s = self._last_obs if obs is None else np.asarray(obs, dtype=np.float32).reshape(-1)
        discrete_factors = np.clip(np.round((s + 4.0) * 4.0), 0.0, 32.0).astype(np.int32)
        mean_std = float(math.sqrt(max(float(np.mean(np.diag(self._cov_xi))), 1e-8)))
        conf_val = float(np.clip(1.0 / (1.0 + mean_std), 0.05, 1.0))
        factor_conf = np.full(discrete_factors.shape, conf_val, dtype=np.float32)
        working_mem = (int(self._shift_events),)
        return FactorBelief(
            discrete_factors=discrete_factors,
            factor_conf=factor_conf,
            working_mem=working_mem,
            continuous_xi=self._mu_xi.astype(np.float32).copy(),
        )

    def get_factor_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        """Alias for `to_factor_belief(obs)`."""
        return self.to_factor_belief(obs)


# --------------------------------------------------------------------------- #
# Transition Replay Buffer (Model-Based Agents)
# --------------------------------------------------------------------------- #


class _DynamicsReplayBuffer:
    """Fixed-capacity NumPy ring buffer for dynamics & cost training."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, xi_dim: int) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.xi_dim = int(xi_dim)

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.prev_action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.cost = np.zeros((capacity,), dtype=np.float32)
        self.mu_xi = np.zeros((capacity, xi_dim), dtype=np.float32)
        self.rls_delta = np.zeros((capacity, obs_dim), dtype=np.float32)

        self.size: int = 0
        self.ptr: int = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        prev_action: np.ndarray,
        next_obs: np.ndarray,
        cost: float,
        mu_xi: np.ndarray,
        rls_delta: np.ndarray,
    ) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.action[i] = action
        self.prev_action[i] = prev_action
        self.next_obs[i] = next_obs
        self.cost[i] = float(cost)
        self.mu_xi[i] = mu_xi
        self.rls_delta[i] = rls_delta
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=min(batch_size, self.size))
        return {
            "obs": self.obs[idx],
            "action": self.action[idx],
            "prev_action": self.prev_action[idx],
            "next_obs": self.next_obs[idx],
            "cost": self.cost[idx],
            "mu_xi": self.mu_xi[idx],
            "rls_delta": self.rls_delta[idx],
        }

    def snapshot(self) -> dict[str, Any]:
        n = self.size
        return {
            "size": int(n),
            "ptr": int(self.ptr),
            "obs": self.obs[:n].copy(),
            "action": self.action[:n].copy(),
            "prev_action": self.prev_action[:n].copy(),
            "next_obs": self.next_obs[:n].copy(),
            "cost": self.cost[:n].copy(),
            "mu_xi": self.mu_xi[:n].copy(),
            "rls_delta": self.rls_delta[:n].copy(),
        }


# --------------------------------------------------------------------------- #
# Shared GPU-Parallel MPPI Base Agent (AdaptiveMPPIAgent & FixedMPCAgent)
# --------------------------------------------------------------------------- #


class _BaseMPPIAgent:
    """Shared E >= 4 Ensemble + GPU-Parallel MPPI Continuous EFE Planner."""

    def __init__(
        self,
        cfg: ContinuousMPCConfig | None = None,
        *,
        adaptive: bool = True,
        obs_dim: int | None = None,
        action_dim: int | None = None,
        xi_dim: int | None = None,
        ensemble_size: int | None = None,
        hidden_dim: int | None = None,
        history_len: int | None = None,
        horizon: int | None = None,
        num_samples: int | None = None,
        mppi_lambda: float | None = None,
        mppi_noise_std: float | None = None,
        epistemic_weight: float | None = None,
        device: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.cfg = _build_cfg(
            cfg,
            obs_dim=obs_dim,
            action_dim=action_dim,
            xi_dim=xi_dim,
            ensemble_size=ensemble_size,
            hidden_dim=hidden_dim,
            history_len=history_len,
            horizon=horizon,
            num_samples=num_samples,
            mppi_lambda=mppi_lambda,
            mppi_noise_std=mppi_noise_std,
            epistemic_weight=epistemic_weight,
            device=device,
            seed=seed,
        )
        self.adaptive = bool(adaptive)
        self.device = _resolve_device(self.cfg.device)

        self._train_rng = np.random.default_rng(int(self.cfg.seed) * 101 + 17)
        self._plan_rng = np.random.default_rng(int(self.cfg.seed) * 101 + 53)
        self._torch_plan_gen = torch.Generator(device=self.device)
        self._torch_plan_gen.manual_seed(int(self.cfg.seed) * 101 + 89)

        self.model = EnsembleDynamicsModel(
            obs_dim=self.cfg.obs_dim,
            action_dim=self.cfg.action_dim,
            xi_dim=self.cfg.xi_dim,
            ensemble_size=self.cfg.ensemble_size,
            hidden_dim=self.cfg.hidden_dim,
            seed=int(self.cfg.seed),
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=2.5e-3, weight_decay=1e-5)
        self.buffer = _DynamicsReplayBuffer(
            capacity=25000,
            obs_dim=self.cfg.obs_dim,
            action_dim=self.cfg.action_dim,
            xi_dim=self.cfg.xi_dim,
        )
        self.xi_estimator = OnlineXiEstimator(
            obs_dim=self.cfg.obs_dim,
            action_dim=self.cfg.action_dim,
            xi_dim=self.cfg.xi_dim,
            history_len=self.cfg.history_len,
        )

        # Long-term training counters (frozen when freeze_learning=True)
        self._train_updates: int = 0
        self._total_train_steps: int = 0

        # Episodic state (reset every episode; never in long-term snapshot)
        self._episode_frozen: bool = False
        self._trained_this_ep: bool = False
        self._ep_step: int = 0
        self._prev_action = np.zeros(self.cfg.action_dim, dtype=np.float32)
        self._plan = torch.zeros(
            (self.cfg.horizon, self.cfg.action_dim), dtype=torch.float32, device=self.device
        )
        self._last_obs = np.zeros(self.cfg.obs_dim, dtype=np.float32)
        self.last_belief: FactorBelief = self.xi_estimator.to_factor_belief(self._last_obs)

    def reset_episode(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        """Reset episodic belief, action history, and MPPI warm-start plan."""
        _ = info
        self._episode_frozen = bool(freeze_learning)
        self._trained_this_ep = False
        self._ep_step = 0
        self._prev_action = np.zeros(self.cfg.action_dim, dtype=np.float32)
        self._plan.zero_()
        self._last_obs = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim).copy()
        self.xi_estimator.reset()
        self.last_belief = self.xi_estimator.to_factor_belief(self._last_obs)

    def _update_normalizer(self) -> None:
        if self.buffer.size < 16:
            return
        n = self.buffer.size
        obs_slice = self.buffer.obs[:n]
        mean = np.mean(obs_slice, axis=0).astype(np.float32)
        std = np.std(obs_slice, axis=0).astype(np.float32)
        std = np.maximum(std, 0.25)
        self.model.obs_mean.copy_(torch.from_numpy(mean).to(self.device))
        self.model.obs_std.copy_(torch.from_numpy(std).to(self.device))

    def _train_model(self, n_steps: int, batch_size: int = 128) -> None:
        if self.buffer.size < 32 or n_steps <= 0:
            return
        self._update_normalizer()
        self.model.train()
        e_size = self.cfg.ensemble_size

        for _ in range(n_steps):
            batch = self.buffer.sample(batch_size, self._train_rng)
            obs_t = torch.from_numpy(batch["obs"]).to(self.device)
            act_t = torch.from_numpy(batch["action"]).to(self.device)
            pact_t = torch.from_numpy(batch["prev_action"]).to(self.device)
            nobs_t = torch.from_numpy(batch["next_obs"]).to(self.device)
            cost_t = torch.from_numpy(batch["cost"]).to(self.device)
            xi_t = torch.from_numpy(batch["mu_xi"]).to(self.device)
            rls_t = torch.from_numpy(batch["rls_delta"]).to(self.device)

            target_delta = nobs_t - obs_t  # [B, obs_dim]
            bsz = obs_t.shape[0]

            # Bootstrap weights per ensemble member for genuine epistemic disagreement
            boot_np = self._train_rng.exponential(scale=1.0, size=(e_size, bsz)).astype(np.float32)
            boot_np = boot_np / np.maximum(boot_np.mean(axis=1, keepdims=True), 1e-6)
            boot_w = torch.from_numpy(boot_np).to(self.device)  # [E, B]

            delta_base = self.model.predict_base(obs_t, act_t, pact_t)  # [E, B, obs_dim]
            base_err = F.smooth_l1_loss(
                delta_base,
                target_delta.unsqueeze(0).expand(e_size, -1, -1),
                beta=0.1,
                reduction="none",
            ).mean(dim=-1)
            loss_base = (base_err * boot_w).mean()

            cost_pred = self.model.predict_cost(nobs_t, act_t)  # [E, B]
            cost_err = F.smooth_l1_loss(
                cost_pred,
                cost_t.unsqueeze(0).expand(e_size, -1),
                beta=0.2,
                reduction="none",
            )
            loss_cost = (cost_err * boot_w).mean()

            loss = loss_base + 0.75 * loss_cost

            if self.adaptive:
                # Train bounded xi_net only on remaining nonlinear residual (zero double-counting)
                with torch.no_grad():
                    base_mean = delta_base.mean(dim=0)
                    nl_target = target_delta - base_mean - rls_t
                delta_xi = self.model.predict_xi_residual(obs_t, act_t, pact_t, xi_t)
                xi_err = F.smooth_l1_loss(
                    delta_xi,
                    nl_target.unsqueeze(0).expand(e_size, -1, -1),
                    beta=0.05,
                    reduction="none",
                ).mean(dim=-1)
                loss = loss + 0.50 * (xi_err * boot_w).mean()

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            self._train_updates += 1

        self.model.eval()
        if self.adaptive:
            self.xi_estimator.set_nominal_action_jacobian(self.model.compute_nominal_action_jacobian())

    @torch.inference_mode()
    def select_action(self, obs: np.ndarray, eval_mode: bool = False) -> np.ndarray:
        """Compute continuous action via GPU-parallel MPPI minimizing continuous EFE."""
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim)
        self._last_obs = obs_arr.copy()

        # Rich smooth excitation during initial model warm-up (training only)
        if not eval_mode and self._train_updates == 0:
            rand_act = self._plan_rng.uniform(-1.0, 1.0, size=(self.cfg.action_dim,)).astype(np.float32)
            act = np.clip(0.55 * self._prev_action + 0.75 * rand_act, -1.0, 1.0).astype(np.float32)
            return act

        k_samples = int(self.cfg.num_samples)
        horizon = int(self.cfg.horizon)
        d_a = self.cfg.action_dim
        d_s = self.cfg.obs_dim

        # Construct diverse candidate trajectories:
        # 70% around warm-start, 15% around negated warm-start (instant polarity-flip recovery),
        # 15% fresh wide zero-centered exploration.
        n_warm = max(2, int(0.70 * k_samples))
        n_flip = max(1, int(0.15 * k_samples))
        n_fresh = max(1, k_samples - n_warm - n_flip)
        if n_warm + n_flip + n_fresh != k_samples:
            n_warm = k_samples - n_flip - n_fresh

        raw_z = torch.randn(
            (k_samples, horizon, d_a),
            dtype=torch.float32,
            device=self.device,
            generator=self._torch_plan_gen,
        )
        # Mild temporal correlation for smooth continuous trajectories
        noise = torch.empty_like(raw_z)
        noise[:, 0, :] = raw_z[:, 0, :]
        for tau in range(1, horizon):
            noise[:, tau, :] = 0.35 * noise[:, tau - 1, :] + 0.9367 * raw_z[:, tau, :]

        std = float(self.cfg.mppi_noise_std)
        if self.adaptive and self.xi_estimator.recently_shifted:
            # Release obsolete pre-shift warm-start so all 4 action quadrants are explored immediately
            self._plan.mul_(0.25)
            std = max(std, 0.60)
        plan_warm = self._plan.unsqueeze(0)  # [1, H, d_a]

        cand_warm = plan_warm + std * noise[:n_warm]
        cand_warm[0] = self._plan  # Keep exact warm-start elite
        cand_flip = (-plan_warm) + (1.15 * std) * noise[n_warm : n_warm + n_flip]
        cand_fresh = 0.75 * noise[n_warm + n_flip :]

        a_cand = torch.clamp(torch.cat([cand_warm, cand_flip, cand_fresh], dim=0), -1.0, 1.0)

        s_curr = torch.from_numpy(obs_arr).to(self.device).unsqueeze(0).expand(k_samples, -1).clone()
        a_prev = torch.from_numpy(self._prev_action).to(self.device).unsqueeze(0).expand(k_samples, -1).clone()
        ones_col = torch.ones((k_samples, 1), dtype=torch.float32, device=self.device)

        if self.adaptive:
            mu_xi_np, _ = self.xi_estimator.get_posterior()
            w_np, p_np, noise_var = self.xi_estimator.get_rls_state()
            mu_xi_t = torch.from_numpy(mu_xi_np).to(self.device).unsqueeze(0).expand(k_samples, -1)
            w_t = torch.from_numpy(w_np).to(self.device)  # [p, d_s]
            p_t = torch.from_numpy(p_np).to(self.device)  # [p, p]
        else:
            mu_xi_t = None
            w_t = None
            p_t = None
            noise_var = 0.0

        total_efe = torch.zeros((k_samples,), dtype=torch.float32, device=self.device)
        gamma = 0.96
        discount = 1.0
        w_epi = float(self.cfg.epistemic_weight)

        self.model.eval()
        for tau in range(horizon):
            a_curr = a_cand[:, tau, :]
            delta_base = self.model.predict_base(s_curr, a_curr, a_prev)  # [E, K, d_s]

            if self.adaptive and w_t is not None and p_t is not None and mu_xi_t is not None:
                psi = torch.cat([a_curr, a_prev, s_curr, ones_col], dim=-1)  # [K, p]
                delta_rls = torch.clamp(psi @ w_t, -1.5, 1.5)  # [K, d_s]
                delta_xi = self.model.predict_xi_residual(s_curr, a_curr, a_prev, mu_xi_t)
                delta_ens = delta_base + delta_xi + delta_rls.unsqueeze(0)
                rls_var = torch.clamp(((psi @ p_t) * psi).sum(dim=-1) * noise_var, min=0.0, max=4.0)
                xi_std = torch.sqrt(rls_var)
            else:
                delta_ens = delta_base
                xi_std = 0.0

            delta_mean = delta_ens.mean(dim=0)
            s_next = torch.clamp(s_curr + delta_mean, -6.0, 6.0)

            # Physics-invariant learned pragmatic cost evaluated at predicted s_{t+1}
            cost_ens = self.model.predict_cost(s_next, a_curr)  # [E, K]
            pragmatic = cost_ens.mean(dim=0)

            # Epistemic ensemble disagreement + latent posterior uncertainty
            ens_std = delta_ens.std(dim=0).mean(dim=-1)
            epi = ens_std + (0.25 * xi_std if self.adaptive else 0.0)

            if eval_mode:
                step_efe = pragmatic + w_epi * epi
            else:
                step_efe = pragmatic - 0.35 * w_epi * torch.clamp(epi, max=1.0)

            step_weight = 1.5 if tau == horizon - 1 else 1.0
            total_efe = total_efe + (discount * step_weight) * step_efe
            discount *= gamma

            a_prev = a_curr
            s_curr = s_next

        # Path-integral softmax weighting
        lam = max(float(self.cfg.mppi_lambda), 1e-3)
        min_efe = torch.min(total_efe)
        weights = torch.softmax(-(total_efe - min_efe) / lam, dim=0)  # [K]
        a_opt = torch.sum(weights[:, None, None] * a_cand, dim=0)  # [H, d_a]
        a_opt = torch.clamp(a_opt, -1.0, 1.0)

        # Shift warm-start plan
        self._plan[:-1].copy_(a_opt[1:])
        self._plan[-1].copy_(a_opt[-1])

        act_out = a_opt[0].detach().cpu().numpy().astype(np.float32)
        if not eval_mode:
            # Mild decaying exploration noise during training
            exp_std = 0.12 if self._total_train_steps < 300 else 0.05
            act_out = np.clip(
                act_out + self._plan_rng.normal(0.0, exp_std, size=(d_a,)).astype(np.float32),
                -1.0,
                1.0,
            ).astype(np.float32)
        return act_out

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        step_info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        """Update episodic online q(xi_t) posterior and (if unfrozen) train ensemble dynamics."""
        s = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim)
        a = np.asarray(action, dtype=np.float32).reshape(self.cfg.action_dim)
        ns = np.asarray(next_obs, dtype=np.float32).reshape(self.cfg.obs_dim)
        prev_a = self._prev_action.copy()

        if isinstance(step_info, dict) and isinstance(step_info.get("cost"), (int, float)):
            cost = float(step_info["cost"])
        else:
            cost = float(-reward)

        with torch.inference_mode():
            s_t = torch.from_numpy(s).to(self.device).unsqueeze(0)
            a_t = torch.from_numpy(a).to(self.device).unsqueeze(0)
            pa_t = torch.from_numpy(prev_a).to(self.device).unsqueeze(0)
            nom_delta = self.model.predict_base(s_t, a_t, pa_t).mean(dim=0).squeeze(0).cpu().numpy()

        if self.adaptive:
            # Closed-loop episodic q(xi_t) update runs even when freeze_learning=True
            mu_xi, _ = self.xi_estimator.update(s, a, ns, nominal_delta=nom_delta)
            rls_delta = self.xi_estimator.predict_residual(s, a, prev_a)
            self.last_belief = self.xi_estimator.last_belief
        else:
            mu_xi = np.zeros(self.cfg.xi_dim, dtype=np.float32)
            rls_delta = np.zeros(self.cfg.obs_dim, dtype=np.float32)
            self._last_obs = ns.copy()
            self.last_belief = self.xi_estimator.to_factor_belief(ns)

        self._prev_action = a.copy()
        self._ep_step += 1

        # Strictly guard all long-term learning behind freeze_learning=False
        is_frozen = bool(freeze_learning) or self._episode_frozen
        if not is_frozen:
            self.buffer.add(s, a, prev_a, ns, cost, mu_xi, rls_delta)
            self._total_train_steps += 1
            if self.buffer.size >= 48 and self._train_updates == 0:
                self._train_model(n_steps=28, batch_size=128)
            elif self.buffer.size >= 48 and (self._ep_step % 16 == 0):
                self._train_model(n_steps=4, batch_size=128)
            if done:
                self._train_model(n_steps=24, batch_size=128)
                self._trained_this_ep = True

    def end_episode(self, freeze_learning: bool = False) -> None:
        """Optional end-of-episode dynamics consolidation (strictly no-op if frozen)."""
        is_frozen = bool(freeze_learning) or self._episode_frozen
        if not is_frozen and not self._trained_this_ep and self.buffer.size >= 32:
            self._train_model(n_steps=20, batch_size=128)
            self._trained_this_ep = True

    def get_belief(self) -> FactorBelief:
        """Return current `FactorBelief` populated with `continuous_xi`."""
        return self.last_belief

    def get_factor_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        """Return `FactorBelief` for `obs` (or latest observed state)."""
        if obs is None:
            return self.last_belief
        return self.xi_estimator.to_factor_belief(obs)

    def to_factor_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        """Alias for `get_factor_belief(obs)`."""
        return self.get_factor_belief(obs)

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        """Return bit-exact CPU snapshot of all long-term learned weights & memory."""
        snap: dict[str, Any] = {
            "model": _clone_state_obj(self.model.state_dict()),
            "optimizer": _clone_state_obj(self.optimizer.state_dict()),
            "buffer": self.buffer.snapshot(),
            "train_updates": int(self._train_updates),
            "total_train_steps": int(self._total_train_steps),
        }
        if self.adaptive:
            snap["xi_long_term"] = self.xi_estimator.get_long_term_state()
        return snap


class AdaptiveMPPIAgent(_BaseMPPIAgent):
    """NEURO-AIF Step 4B Agent: E >= 4 Ensemble Dynamics + Online q(xi_t) + Adaptive MPPI."""

    def __init__(self, cfg: ContinuousMPCConfig | None = None, **kwargs: Any) -> None:
        kwargs.pop("adaptive", None)
        super().__init__(cfg=cfg, adaptive=True, **kwargs)


class FixedMPCAgent(_BaseMPPIAgent):
    """Fair Baseline 1: Identical E >= 4 Ensemble + MPPI with fixed nominal xi = 0."""

    def __init__(self, cfg: ContinuousMPCConfig | None = None, **kwargs: Any) -> None:
        kwargs.pop("adaptive", None)
        super().__init__(cfg=cfg, adaptive=False, **kwargs)


# --------------------------------------------------------------------------- #
# Fair Baseline 2: Continuous Model-Free Soft Actor-Critic (ModelFreeSACAgent)
# --------------------------------------------------------------------------- #


class _SACActor(nn.Module):
    """Squashed Gaussian continuous policy network."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc1(obs))
        h = F.relu(self.fc2(h))
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), min=-5.0, max=2.0)
        return mean, log_std

    def sample(
        self, obs: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        pre_tanh = mean + std * eps
        action = torch.tanh(pre_tanh)
        log_prob = -0.5 * (((pre_tanh - mean) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob = log_prob - torch.log(torch.clamp(1.0 - action * action, min=1e-6))
        return action, log_prob.sum(dim=-1, keepdim=True)


class _SACTwinCritic(nn.Module):
    """Twin Q-networks for clipped double-Q SAC."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)


class ModelFreeSACAgent:
    """Fair Baseline 2: Continuous Soft Actor-Critic trained under identical transition budget."""

    def __init__(
        self,
        cfg: ContinuousMPCConfig | None = None,
        *,
        obs_dim: int | None = None,
        action_dim: int | None = None,
        xi_dim: int | None = None,
        hidden_dim: int | None = None,
        device: str | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        self.cfg = _build_cfg(
            cfg,
            obs_dim=obs_dim,
            action_dim=action_dim,
            xi_dim=xi_dim,
            hidden_dim=hidden_dim,
            device=device,
            seed=seed,
        )
        self.device = _resolve_device(self.cfg.device)
        self._train_rng = np.random.default_rng(int(self.cfg.seed) * 131 + 7)
        self._act_gen = torch.Generator(device=self.device)
        self._act_gen.manual_seed(int(self.cfg.seed) * 131 + 23)

        # Deterministic weight init seeded locally
        cpu_state = torch.random.get_rng_state()
        torch.manual_seed(int(self.cfg.seed) * 131 + 3)
        self.actor = _SACActor(self.cfg.obs_dim, self.cfg.action_dim, self.cfg.hidden_dim).to(self.device)
        self.critic = _SACTwinCritic(self.cfg.obs_dim, self.cfg.action_dim, self.cfg.hidden_dim).to(self.device)
        self.critic_target = _SACTwinCritic(self.cfg.obs_dim, self.cfg.action_dim, self.cfg.hidden_dim).to(
            self.device
        )
        self.critic_target.load_state_dict(self.critic.state_dict())
        torch.random.set_rng_state(cpu_state)

        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.2), dtype=torch.float32, device=self.device))
        self.target_entropy = -float(self.cfg.action_dim)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)

        self.gamma = 0.98
        self.tau = 0.005
        self.capacity = 30000
        self.buf_obs = np.zeros((self.capacity, self.cfg.obs_dim), dtype=np.float32)
        self.buf_act = np.zeros((self.capacity, self.cfg.action_dim), dtype=np.float32)
        self.buf_rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.buf_nobs = np.zeros((self.capacity, self.cfg.obs_dim), dtype=np.float32)
        self.buf_done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.buf_size: int = 0
        self.buf_ptr: int = 0

        self._train_updates: int = 0
        self._total_train_steps: int = 0
        self._episode_frozen: bool = False
        self._trained_this_ep: bool = False
        self._ep_step: int = 0
        self._last_obs = np.zeros(self.cfg.obs_dim, dtype=np.float32)
        self.last_belief: FactorBelief = self._build_belief(self._last_obs)

    def _build_belief(self, obs: np.ndarray) -> FactorBelief:
        s = np.asarray(obs, dtype=np.float32).reshape(-1)
        discrete_factors = np.clip(np.round((s + 4.0) * 4.0), 0.0, 32.0).astype(np.int32)
        factor_conf = np.ones(discrete_factors.shape, dtype=np.float32) * 0.5
        return FactorBelief(
            discrete_factors=discrete_factors,
            factor_conf=factor_conf,
            working_mem=(),
            continuous_xi=np.zeros(self.cfg.xi_dim, dtype=np.float32),
        )

    def reset_episode(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        _ = info
        self._episode_frozen = bool(freeze_learning)
        self._trained_this_ep = False
        self._ep_step = 0
        self._last_obs = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim).copy()
        self.last_belief = self._build_belief(self._last_obs)

    @torch.inference_mode()
    def select_action(self, obs: np.ndarray, eval_mode: bool = False) -> np.ndarray:
        s = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim)
        self._last_obs = s.copy()
        s_t = torch.from_numpy(s).to(self.device).unsqueeze(0)
        if eval_mode:
            mean, _ = self.actor(s_t)
            act = torch.tanh(mean).squeeze(0).cpu().numpy().astype(np.float32)
        else:
            act_t, _ = self.actor.sample(s_t, generator=self._act_gen)
            act = act_t.squeeze(0).cpu().numpy().astype(np.float32)
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def _sac_update(self, n_steps: int, batch_size: int = 64) -> None:
        if self.buf_size < batch_size or n_steps <= 0:
            return
        for _ in range(n_steps):
            idx = self._train_rng.integers(0, self.buf_size, size=batch_size)
            obs_t = torch.from_numpy(self.buf_obs[idx]).to(self.device)
            act_t = torch.from_numpy(self.buf_act[idx]).to(self.device)
            rew_t = torch.from_numpy(self.buf_rew[idx]).to(self.device)
            nobs_t = torch.from_numpy(self.buf_nobs[idx]).to(self.device)
            done_t = torch.from_numpy(self.buf_done[idx]).to(self.device)

            alpha = self.log_alpha.exp().detach()

            with torch.no_grad():
                n_act, n_logp = self.actor.sample(nobs_t, generator=self._act_gen)
                tq1, tq2 = self.critic_target(nobs_t, n_act)
                target_q = rew_t + self.gamma * (1.0 - done_t) * (torch.minimum(tq1, tq2) - alpha * n_logp)

            q1, q2 = self.critic(obs_t, act_t)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=5.0)
            self.critic_opt.step()

            pi_act, pi_logp = self.actor.sample(obs_t, generator=self._act_gen)
            q1_pi, q2_pi = self.critic(obs_t, pi_act)
            actor_loss = (alpha * pi_logp - torch.minimum(q1_pi, q2_pi)).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=5.0)
            self.actor_opt.step()

            alpha_loss = -(self.log_alpha * (pi_logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

            self._train_updates += 1

    def observe_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        step_info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        _ = step_info
        s = np.asarray(obs, dtype=np.float32).reshape(self.cfg.obs_dim)
        a = np.asarray(action, dtype=np.float32).reshape(self.cfg.action_dim)
        ns = np.asarray(next_obs, dtype=np.float32).reshape(self.cfg.obs_dim)
        self._last_obs = ns.copy()
        self.last_belief = self._build_belief(ns)
        self._ep_step += 1

        is_frozen = bool(freeze_learning) or self._episode_frozen
        if not is_frozen:
            i = self.buf_ptr
            self.buf_obs[i] = s
            self.buf_act[i] = a
            self.buf_rew[i, 0] = float(reward)
            self.buf_nobs[i] = ns
            self.buf_done[i, 0] = 1.0 if done else 0.0
            self.buf_ptr = (self.buf_ptr + 1) % self.capacity
            self.buf_size = min(self.buf_size + 1, self.capacity)
            self._total_train_steps += 1

            if self.buf_size >= 64 and (self._ep_step % 2 == 0):
                self._sac_update(n_steps=1, batch_size=64)
            if done and self.buf_size >= 64:
                self._sac_update(n_steps=16, batch_size=64)
                self._trained_this_ep = True

    def end_episode(self, freeze_learning: bool = False) -> None:
        is_frozen = bool(freeze_learning) or self._episode_frozen
        if not is_frozen and not self._trained_this_ep and self.buf_size >= 64:
            self._sac_update(n_steps=12, batch_size=64)
            self._trained_this_ep = True

    def get_belief(self) -> FactorBelief:
        return self.last_belief

    def get_factor_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        return self.last_belief if obs is None else self._build_belief(obs)

    def to_factor_belief(self, obs: np.ndarray | None = None) -> FactorBelief:
        return self.get_factor_belief(obs)

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        n = self.buf_size
        return {
            "actor": _clone_state_obj(self.actor.state_dict()),
            "critic": _clone_state_obj(self.critic.state_dict()),
            "critic_target": _clone_state_obj(self.critic_target.state_dict()),
            "log_alpha": self.log_alpha.detach().cpu().clone(),
            "actor_opt": _clone_state_obj(self.actor_opt.state_dict()),
            "critic_opt": _clone_state_obj(self.critic_opt.state_dict()),
            "alpha_opt": _clone_state_obj(self.alpha_opt.state_dict()),
            "buf_size": int(n),
            "buf_ptr": int(self.buf_ptr),
            "buf_obs": self.buf_obs[:n].copy(),
            "buf_act": self.buf_act[:n].copy(),
            "buf_rew": self.buf_rew[:n].copy(),
            "buf_nobs": self.buf_nobs[:n].copy(),
            "buf_done": self.buf_done[:n].copy(),
            "train_updates": int(self._train_updates),
            "total_train_steps": int(self._total_train_steps),
        }
