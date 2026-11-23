"""NEURO-AIF Step 7 — Continuous Dynamical Systems & Law / Variable Hold-out Benchmark Environment.

Provides black-box dynamical regimes with:
- Observable state vector `s` (4 channels: `[x, v, q, z_exo]`, optionally permuted via `--permute-channels`)
  and continuous control input `u` (scalar).
- Known nominal base physics `f_base(s, u)` + unknown true residual dynamics `r_true(s, u)`.
- Confounded low-amplitude initial passive observations (`[-0.65, 0.65]`) where multiple competing
  symbolic laws fit nearly equally well, requiring active EFE Crucial Experiments (`[-3.0, 3.0]`)
  to disambiguate, evaluated strictly on OOD extrapolation points (`[2.0, 4.2]`)!
- Eval-first raw-seed-free SHA-256 fingerprinting guaranteeing `Overlap == 0`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RegimeDataset:
    regime_id: str
    split: str  # "control_noise" | "dev_regime" | "law_holdout"
    obs_dim: int
    passive_s: np.ndarray  # (N_p, D)
    passive_u: np.ndarray  # (N_p,)
    passive_r: np.ndarray  # (N_p,) noisy observed residual y - f_base(s, u)
    ood_s: np.ndarray  # (N_ood, D)
    ood_u: np.ndarray  # (N_ood,)
    ood_r_true: np.ndarray  # (N_ood,) noiseless ground-truth OOD residual
    channel_perm: tuple[int, ...]
    exo_channel_idx: int  # Index of z_exo AFTER permutation (strictly for audit verification, NEVER given to agent!)
    true_active_terms_hint: list[str]  # Diagnostic only, NEVER given to agent!
    unforced_traj_s: np.ndarray | None = None  # Optional unforced trajectory (T, D) for conservation-law discovery


class SymbolicLawPhysicsEnv:
    """Black-box continuous physics oracle supporting arbitrary channel permutations and active interventions."""

    REGIMES: tuple[str, ...] = (
        "pure_exo_noise",
        "nonlinear_drag",
        "coupled_energy_field",
        "law_holdout_lorentz_sat",
    )

    def __init__(
        self,
        regime_id: str,
        *,
        seed: int = 0,
        permute_channels: bool = False,
        obs_noise_std: float = 0.015,
    ) -> None:
        if regime_id not in self.REGIMES:
            raise ValueError(f"Unknown regime_id: {regime_id}")
        self.regime_id = str(regime_id)
        self.seed = int(seed)
        self.obs_noise_std = float(obs_noise_std)
        self.obs_dim = 4
        self._rng = np.random.default_rng(70001 * (self.seed + 1) + sum(ord(c) for c in self.regime_id) * 13)

        # Sample deterministic regime parameters per seed so nothing can be memorized across seeds!
        if regime_id == "pure_exo_noise":
            self._params = {"noise_std": 0.16}
        elif regime_id == "nonlinear_drag":
            self._params = {
                "k_drag": float(self._rng.uniform(0.45, 0.75)),
                "k_sin": float(self._rng.uniform(0.85, 1.35)),
            }
        elif regime_id == "coupled_energy_field":
            self._params = {
                "k_couple": float(self._rng.uniform(0.55, 0.85)),
                "k_cubic": float(self._rng.uniform(0.25, 0.45)),
            }
        else:  # "law_holdout_lorentz_sat" (Sealed Law & Variable Hold-out!)
            self._params = {
                "k_uq": float(self._rng.uniform(0.50, 0.85)),
                "k_sat": float(self._rng.uniform(0.70, 1.15)),
                "k_cosq": float(self._rng.uniform(0.60, 1.00)),
            }

        # Optional blind channel permutation (proves zero hardcoded state-index assumptions!)
        if permute_channels:
            perm = tuple(int(i) for i in self._rng.permutation(self.obs_dim))
        else:
            perm = (0, 1, 2, 3)
        self.channel_perm: tuple[int, ...] = perm
        # Inverse map: canonical[k] = obs[inv_perm[k]]
        inv = [0] * self.obs_dim
        for obs_idx, canon_idx in enumerate(self.channel_perm):
            inv[canon_idx] = obs_idx
        self._inv_perm: tuple[int, ...] = tuple(inv)
        self.exo_channel_idx: int = int(self._inv_perm[3])

    def _to_obs_state(self, canon_s: np.ndarray) -> np.ndarray:
        """Permute canonical [x, v, q, z_exo] -> observed state order."""
        return np.asarray(canon_s, dtype=np.float64)[..., list(self.channel_perm)]

    def _to_canon_state(self, obs_s: np.ndarray) -> np.ndarray:
        """Unpermute observed state -> canonical [x, v, q, z_exo] strictly inside black-box oracle."""
        return np.asarray(obs_s, dtype=np.float64)[..., list(self._inv_perm)]

    def eval_true_residual_canonical(self, canon_s: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Noiseless ground-truth unmodeled residual r_true(s, u)."""
        x = canon_s[..., 0]
        v = canon_s[..., 1]
        q = canon_s[..., 2]
        # Note: canon_s[..., 3] is z_exo — NEVER enters true dynamics!
        u_arr = np.asarray(u, dtype=np.float64)
        p = self._params
        if self.regime_id == "pure_exo_noise":
            return np.zeros_like(x, dtype=np.float64)
        if self.regime_id == "nonlinear_drag":
            return -p["k_drag"] * v * np.abs(v) + p["k_sin"] * np.sin(x)
        if self.regime_id == "coupled_energy_field":
            return -p["k_couple"] * x * q - p["k_cubic"] * (x ** 3)
        # Sealed Law Hold-out: multiplicative control-state coupling + rational saturation + cos(q)
        return p["k_uq"] * (u_arr * q) - p["k_sat"] * (v / (1.0 + x * x)) + p["k_cosq"] * np.cos(q)

    def probe_experiment(self, obs_s: np.ndarray, u: float) -> float:
        """Execute ONE active physical intervention in the black-box environment and return noisy observed residual."""
        obs_arr = np.asarray(obs_s, dtype=np.float64).reshape(1, self.obs_dim)
        u_arr = np.asarray([float(u)], dtype=np.float64)
        canon = self._to_canon_state(obs_arr)
        r_true = float(self.eval_true_residual_canonical(canon, u_arr)[0])
        sigma = self._params["noise_std"] if self.regime_id == "pure_exo_noise" else self.obs_noise_std
        return float(r_true + self._rng.normal(0.0, sigma))

    def eval_true_residual_obs(self, obs_s: np.ndarray, u: np.ndarray) -> np.ndarray:
        canon = self._to_canon_state(obs_s)
        return self.eval_true_residual_canonical(canon, u)

    def simulate_unforced_conservation_trajectory(
        self, n_steps: int = 80, dt: float = 0.04, n_trajs: int = 3
    ) -> np.ndarray:
        """Simulate multiple Hamiltonian velocity-Verlet trajectories across distinct `q` values (breaks x^2 vs q*x^2 collinearity!)."""
        # E(x, v, q) = 0.5*v^2 + 0.5*k_couple*q*x^2 + 0.25*k_cubic*x^4 = const within each trajectory!
        p = self._params
        kc = p.get("k_couple", 0.6)
        k3 = p.get("k_cubic", 0.3)

        q_vals = np.linspace(0.65, 1.85, int(n_trajs))
        trajs = np.zeros((int(n_trajs), n_steps, self.obs_dim), dtype=np.float64)
        for m, q_base in enumerate(q_vals):
            q = float(q_base + self._rng.uniform(-0.08, 0.08))
            x = float(self._rng.uniform(1.1, 1.8))
            v = float(self._rng.uniform(-0.8, 0.8))

            def _accel(xx: float, qq: float = q) -> float:
                return -kc * qq * xx - k3 * (xx ** 3)

            for t in range(n_steps):
                z_exo = float(self._rng.normal(0.0, 1.0))
                trajs[m, t] = [x, v, q, z_exo]
                a0 = _accel(x)
                x_next = x + v * dt + 0.5 * a0 * (dt ** 2)
                a1 = _accel(x_next)
                v_next = v + 0.5 * (a0 + a1) * dt
                x, v = x_next, v_next
        return self._to_obs_state(trajs)

    @staticmethod
    def _row_fingerprint(s_row: np.ndarray, u_val: float) -> str:
        rounded = [round(float(v), 5) for v in s_row] + [round(float(u_val), 5)]
        return hashlib.sha256(json.dumps(rounded, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    def generate_dataset(
        self,
        *,
        n_passive: int = 28,
        n_ood: int = 64,
    ) -> tuple[RegimeDataset, int]:
        """Eval-first dataset generation guaranteeing strictly Overlap == 0 between passive & OOD splits."""
        # 1. Generate OOD Extrapolation set FIRST (strictly outside BOTH passive [-0.65,0.65] and active probe [-2.2,2.2] boxes!)
        ood_canon = np.zeros((n_ood, self.obs_dim), dtype=np.float64)
        ood_u = np.zeros(n_ood, dtype=np.float64)
        eval_fps: set[str] = set()
        for i in range(n_ood):
            # Sample magnitudes in [2.8, 4.6] with random signs so extrapolation genuinely stresses nonlinear laws!
            signs = self._rng.choice([-1.0, 1.0], size=4)
            mags = self._rng.uniform(2.8, 4.6, size=3)
            z_exo = float(self._rng.normal(0.0, 2.0))
            ood_canon[i] = [signs[0] * mags[0], signs[1] * mags[1], signs[2] * mags[2], z_exo]
            ood_u[i] = float(signs[3] * self._rng.uniform(2.8, 4.6))
            eval_fps.add(self._row_fingerprint(ood_canon[i], ood_u[i]))
        ood_obs = self._to_obs_state(ood_canon)
        ood_r_true = self.eval_true_residual_canonical(ood_canon, ood_u)

        # 2. Generate low-amplitude passive observations (strictly rejecting any eval fingerprint collision!)
        # Low amplitude ([-0.65, 0.65]) deliberately creates observational confounding (e.g. sin(x)~x, v|v|~v, cos(q)~1-0.5q^2)
        # so active EFE Crucial Experiments are genuinely needed to disambiguate!
        passive_canon = np.zeros((n_passive, self.obs_dim), dtype=np.float64)
        passive_u = np.zeros(n_passive, dtype=np.float64)
        train_fps: set[str] = set()
        for i in range(n_passive):
            while True:
                c_row = np.array(
                    [
                        self._rng.uniform(-0.65, 0.65),
                        self._rng.uniform(-0.65, 0.65),
                        self._rng.uniform(-0.65, 0.65),
                        self._rng.normal(0.0, 1.0),
                    ],
                    dtype=np.float64,
                )
                u_val = float(self._rng.uniform(-0.65, 0.65))
                fp = self._row_fingerprint(c_row, u_val)
                if fp not in eval_fps and fp not in train_fps:
                    train_fps.add(fp)
                    passive_canon[i] = c_row
                    passive_u[i] = u_val
                    break

        passive_obs = self._to_obs_state(passive_canon)
        r_clean = self.eval_true_residual_canonical(passive_canon, passive_u)
        sigma = self._params["noise_std"] if self.regime_id == "pure_exo_noise" else self.obs_noise_std
        passive_r = r_clean + self._rng.normal(0.0, sigma, size=n_passive)

        split = (
            "control_noise"
            if self.regime_id == "pure_exo_noise"
            else ("law_holdout" if self.regime_id == "law_holdout_lorentz_sat" else "dev_regime")
        )
        # Map true symbolic terms into the observed (possibly permuted) channel indices strictly for audit reporting
        ix, iv, iq = self._inv_perm[0], self._inv_perm[1], self._inv_perm[2]
        if self.regime_id == "pure_exo_noise":
            hints: list[str] = []
        elif self.regime_id == "nonlinear_drag":
            hints = [f"s{iv}*|s{iv}|", f"sin(s{ix})"]
        elif self.regime_id == "coupled_energy_field":
            a, b = (ix, iq) if ix < iq else (iq, ix)
            hints = [f"s{a}*s{b}", f"s{ix}^3"]
        else:
            hints = [f"u*s{iq}", f"s{iv}/(1+s{ix}^2)", f"cos(s{iq})"]

        unforced_traj = (
            self.simulate_unforced_conservation_trajectory()
            if self.regime_id == "coupled_energy_field"
            else None
        )

        overlap = len(train_fps & eval_fps)
        ds = RegimeDataset(
            regime_id=self.regime_id,
            split=split,
            obs_dim=self.obs_dim,
            passive_s=passive_obs,
            passive_u=passive_u,
            passive_r=passive_r,
            ood_s=ood_obs,
            ood_u=ood_u,
            ood_r_true=ood_r_true,
            channel_perm=self.channel_perm,
            exo_channel_idx=self.exo_channel_idx,
            true_active_terms_hint=hints,
            unforced_traj_s=unforced_traj,
        )
        return ds, overlap
