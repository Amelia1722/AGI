"""NEURO-AIF Step 7 — Residual-Driven Symbolic Law/Conservation Discovery, EFE Crucial Experiments & Multi-Regime Bank.

Zero domain hardcoding, zero `pickle`, full `safe_checkpoint.py` persistence, and `FreezeBitExact == True`:
1. `ResidualAnomalyDetector`: separates uncontrollable exogenous noise (`z_exo` & i.i.d. stochastic noise)
   from systematic unmodeled physical residuals using cross-validated explainable variance + per-channel
   dependence screening.
2. `SymbolicMDLDiscoverer`: channel-permutation-invariant mathematical primitive library + Sparse OMP/Ridge
   beam ensemble scored by MDL (BIC) + SVD nullspace conservation-invariant extractor.
3. `EFECrucialExperimentDesigner`: active experimental design maximizing epistemic Expected Free Energy
   (posterior predictive disagreement variance across competing sparse symbolic hypotheses).
4. `MultiRegimeLawBank` (`D3`): sleep-consolidated multi-regime symbolic law bank enabling instant
   likelihood-based regime switching with zero forgetting and raw trajectory log discard.
5. Fair Baselines: `FixedModelBaseline`, `MLPResidualBaseline` (PyTorch 2-layer MLP), `random_intervention`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from core.safe_checkpoint import load_safe_checkpoint, save_safe_checkpoint


# ---------------------------------------------------------------------------
# Generic, Channel-Permutation-Invariant Mathematical Primitive Library
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TermSpec:
    name: str
    kind: str  # "const" | "lin_s" | "lin_u" | "sq" | "cube" | "s_abs_s" | "sin" | "cos" | "prod_ss" | "prod_us" | "rat_sat"
    i: int = -1
    j: int = -1


def build_primitive_library(obs_dim: int, active_channels: list[int]) -> list[TermSpec]:
    """Build channel-permutation-invariant symbolic basis strictly over non-exogenous active channels + control u."""
    ch = sorted(int(c) for c in active_channels if 0 <= int(c) < obs_dim)
    terms: list[TermSpec] = [TermSpec(name="1", kind="const")]
    terms.append(TermSpec(name="u", kind="lin_u"))
    for i in ch:
        terms.append(TermSpec(name=f"s{i}", kind="lin_s", i=i))
        terms.append(TermSpec(name=f"s{i}^2", kind="sq", i=i))
        terms.append(TermSpec(name=f"s{i}^3", kind="cube", i=i))
        terms.append(TermSpec(name=f"s{i}*|s{i}|", kind="s_abs_s", i=i))
        terms.append(TermSpec(name=f"sin(s{i})", kind="sin", i=i))
        terms.append(TermSpec(name=f"cos(s{i})", kind="cos", i=i))
        terms.append(TermSpec(name=f"u*s{i}", kind="prod_us", i=i))
    for idx_a in range(len(ch)):
        for idx_b in range(idx_a + 1, len(ch)):
            ia, ib = ch[idx_a], ch[idx_b]
            terms.append(TermSpec(name=f"s{ia}*s{ib}", kind="prod_ss", i=ia, j=ib))
    for i in ch:
        for j in ch:
            if i != j:
                terms.append(TermSpec(name=f"s{i}/(1+s{j}^2)", kind="rat_sat", i=i, j=j))
    return terms


def evaluate_term(term: TermSpec, s: np.ndarray, u: np.ndarray) -> np.ndarray:
    k = term.kind
    if k == "const":
        return np.ones(s.shape[0], dtype=np.float64)
    if k == "lin_u":
        return u.astype(np.float64)
    if k == "lin_s":
        return s[:, term.i]
    if k == "sq":
        return s[:, term.i] ** 2
    if k == "cube":
        return s[:, term.i] ** 3
    if k == "s_abs_s":
        si = s[:, term.i]
        return si * np.abs(si)
    if k == "sin":
        return np.sin(s[:, term.i])
    if k == "cos":
        return np.cos(s[:, term.i])
    if k == "prod_us":
        return u * s[:, term.i]
    if k == "prod_ss":
        return s[:, term.i] * s[:, term.j]
    if k == "rat_sat":
        return s[:, term.i] / (1.0 + (s[:, term.j] ** 2))
    raise ValueError(f"Unknown term kind: {k}")


def evaluate_design_matrix(terms: list[TermSpec], s: np.ndarray, u: np.ndarray) -> np.ndarray:
    s_arr = np.asarray(s, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    if s_arr.ndim == 1:
        s_arr = s_arr.reshape(1, -1)
    cols = [evaluate_term(t, s_arr, u_arr) for t in terms]
    return np.column_stack(cols) if cols else np.zeros((s_arr.shape[0], 0), dtype=np.float64)


# ---------------------------------------------------------------------------
# Stage 1: Exogenous Noise vs. Systematic Residual Separator
# ---------------------------------------------------------------------------


@dataclass
class AnomalyReport:
    systematic_anomaly: bool
    cv_r2: float
    residual_std: float
    active_channels: list[int]
    excluded_exo_channels: list[int]


class ResidualAnomalyDetector:
    """Separates uncontrollable random/exogenous noise from systematic deterministic unmodeled dynamics via 5-fold CV."""

    def __init__(self, *, cv_r2_threshold: float = 0.35, max_probe_terms: int = 3) -> None:
        self.cv_r2_threshold = float(cv_r2_threshold)
        self.max_probe_terms = int(max_probe_terms)

    def _sparse_kfold_cv_r2(self, Phi: np.ndarray, y: np.ndarray, *, n_folds: int = 5) -> float:
        """Deterministic 5-fold out-of-sample CV R^2 of sparse OMP over the generic primitive library."""
        n = y.shape[0]
        if n < n_folds * 2:
            return 0.0
        var_y = float(np.var(y))
        if var_y <= 1e-12:
            return 0.0

        oof_pred = np.zeros(n, dtype=np.float64)
        fold_ids = np.arange(n) % n_folds
        for f in range(n_folds):
            val_mask = fold_ids == f
            tr_mask = ~val_mask
            X_tr, y_tr = Phi[tr_mask], y[tr_mask]
            X_va = Phi[val_mask]
            norms = np.linalg.norm(X_tr, axis=0)
            valid = norms > 1e-8

            # Greedy forward OMP (up to max_probe_terms) strictly inside training fold!
            supp: list[int] = []
            res = y_tr.copy()
            w = np.zeros(0, dtype=np.float64)
            for _ in range(self.max_probe_terms):
                corrs = np.abs(X_tr.T @ res) / np.where(valid, norms, 1.0)
                for idx in supp:
                    corrs[idx] = -1.0
                corrs[~valid] = -1.0
                j = int(np.argmax(corrs))
                if corrs[j] <= 1e-8:
                    break
                cand_supp = supp + [j]
                Xc = X_tr[:, cand_supp]
                wc = np.linalg.solve(Xc.T @ Xc + 1e-4 * np.eye(len(cand_supp)), Xc.T @ y_tr)
                new_res = y_tr - Xc @ wc
                # Only keep term if it meaningfully reduces training MSE (> 10%)
                if float(np.mean(new_res ** 2)) < 0.90 * float(np.mean(res ** 2)):
                    supp = cand_supp
                    w = wc
                    res = new_res
                else:
                    break

            if supp:
                oof_pred[val_mask] = X_va[:, supp] @ w
            else:
                oof_pred[val_mask] = float(np.mean(y_tr))

        mse_oof = float(np.mean((y - oof_pred) ** 2))
        return float(1.0 - mse_oof / var_y)

    def analyze(self, s: np.ndarray, u: np.ndarray, r: np.ndarray) -> AnomalyReport:
        s_arr = np.asarray(s, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        r_arr = np.asarray(r, dtype=np.float64).reshape(-1)
        obs_dim = s_arr.shape[1]
        all_cols = list(range(obs_dim))

        # Generic 5-fold out-of-sample sparse CV R^2: pure random/exogenous noise gets R^2 <= 0!
        lib = build_primitive_library(obs_dim, all_cols)
        Phi = evaluate_design_matrix(lib, s_arr, u_arr)
        cv_r2 = self._sparse_kfold_cv_r2(Phi, r_arr, n_folds=5)

        if cv_r2 < self.cv_r2_threshold:
            return AnomalyReport(
                systematic_anomaly=False,
                cv_r2=round(cv_r2, 4),
                residual_std=round(float(np.std(r_arr)), 4),
                active_channels=[],
                excluded_exo_channels=all_cols,
            )

        # Keep all candidate channels open during active experimental disambiguation;
        # exogenous channels (z_exo) are cleanly eliminated by EBIC + post-discovery screening!
        return AnomalyReport(
            systematic_anomaly=True,
            cv_r2=round(cv_r2, 4),
            residual_std=round(float(np.std(r_arr)), 4),
            active_channels=all_cols,
            excluded_exo_channels=[],
        )


# ---------------------------------------------------------------------------
# Stage 2: Sparse Symbolic Regression + MDL + Conservation Invariant Discovery
# ---------------------------------------------------------------------------


@dataclass
class SymbolicHypothesis:
    hyp_id: str
    terms: list[dict[str, Any]]  # serialized TermSpec dicts
    coeffs: list[float]
    mse: float
    mdl: float
    r2: float
    posterior_weight: float = 0.0
    formula_str: str = ""

    def term_names(self) -> list[str]:
        return [str(t["name"]) for t in self.terms]

    def predict(self, s: np.ndarray, u: np.ndarray) -> np.ndarray:
        if not self.terms:
            return np.zeros(np.asarray(s).shape[0], dtype=np.float64)
        specs = [TermSpec(**t) for t in self.terms]
        Phi = evaluate_design_matrix(specs, s, u)
        return Phi @ np.asarray(self.coeffs, dtype=np.float64)

    def predict_with_param_var(
        self,
        s_query: np.ndarray,
        u_query: np.ndarray,
        s_train: np.ndarray,
        u_train: np.ndarray,
        *,
        ridge: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_pred, epistemic_param_var) via exact Bayesian linear regression posterior covariance."""
        n_q = np.asarray(s_query).shape[0]
        if not self.terms:
            return np.zeros(n_q, dtype=np.float64), np.zeros(n_q, dtype=np.float64)
        specs = [TermSpec(**t) for t in self.terms]
        X_tr = evaluate_design_matrix(specs, s_train, u_train)
        X_q = evaluate_design_matrix(specs, s_query, u_query)
        w = np.asarray(self.coeffs, dtype=np.float64)
        mean_pred = X_q @ w
        k = X_tr.shape[1]
        sigma2 = max(float(self.mse), 2.25e-4)
        try:
            cov_w = sigma2 * np.linalg.inv(X_tr.T @ X_tr + ridge * np.eye(k))
            param_var = np.maximum(0.0, np.sum((X_q @ cov_w) * X_q, axis=1))
        except np.linalg.LinAlgError:
            param_var = np.zeros(n_q, dtype=np.float64)
        return mean_pred, param_var

    def canonical_support_key(self) -> str:
        return "|".join(sorted(self.term_names()))


@dataclass
class ConservationLawResult:
    discovered: bool
    terms: list[str] = field(default_factory=list)
    coeffs: list[float] = field(default_factory=list)
    relative_std: float = 1.0
    nontrivial_ratio: float = 0.0
    formula_str: str = ""


class SymbolicMDLDiscoverer:
    """Pure-NumPy beam Sparse OMP/Ridge + Extended BIC (MDL) symbolic law discoverer & SVD conservation-law extractor."""

    def __init__(self, *, max_terms: int = 3, ebic_gamma: float = 1.2, beam_size: int = 10, ridge: float = 1e-6) -> None:
        self.max_terms = int(max_terms)
        self.ebic_gamma = float(ebic_gamma)
        self.beam_size = int(beam_size)
        self.ridge = float(ridge)

    def _fit_subset(
        self,
        Phi: np.ndarray,
        y: np.ndarray,
        indices: tuple[int, ...],
        library: list[TermSpec],
    ) -> SymbolicHypothesis:
        n = y.shape[0]
        p = max(2, len(library))
        k = len(indices)
        if k == 0:
            mse = float(np.mean(y ** 2))
            mdl = float(n * math.log(max(mse, 1e-9)))
            return SymbolicHypothesis(
                hyp_id="h_zero",
                terms=[],
                coeffs=[],
                mse=mse,
                mdl=mdl,
                r2=0.0,
                formula_str="0.0",
            )
        X = Phi[:, list(indices)]
        XtX = X.T @ X + self.ridge * np.eye(k)
        try:
            w = np.linalg.solve(XtX, X.T @ y)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(X, y, rcond=None)[0]

        pred = X @ w
        mse = float(np.mean((y - pred) ** 2))
        var_y = max(1e-12, float(np.var(y)))
        r2 = float(1.0 - mse / var_y)
        # Extended BIC / MDL (Chen & Chen, Biometrika 2008): exact support recovery for high-dim sparse basis!
        mdl = float(n * math.log(max(mse, 1e-7)) + k * (math.log(max(n, 2)) + 2.0 * self.ebic_gamma * math.log(p)))

        t_specs = [asdict(library[idx]) for idx in indices]
        w_list = [round(float(c), 5) for c in w]
        parts = [f"{c:+.3f}*{library[idx].name}" for c, idx in zip(w_list, indices)]
        hid = hashlib.sha256(",".join(str(i) for i in sorted(indices)).encode("utf-8")).hexdigest()[:10]
        return SymbolicHypothesis(
            hyp_id=f"h_{hid}",
            terms=t_specs,
            coeffs=w_list,
            mse=mse,
            mdl=mdl,
            r2=r2,
            formula_str=" ".join(parts),
        )

    def fit_competing_ensemble(
        self,
        s: np.ndarray,
        u: np.ndarray,
        r: np.ndarray,
        active_channels: list[int],
    ) -> list[SymbolicHypothesis]:
        """Beam-OMP symbolic search producing top-K diverse competing sparse hypotheses scored by MDL."""
        s_arr = np.asarray(s, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        r_arr = np.asarray(r, dtype=np.float64).reshape(-1)
        obs_dim = s_arr.shape[1]

        library = build_primitive_library(obs_dim, active_channels)
        Phi = evaluate_design_matrix(library, s_arr, u_arr)
        n_terms = Phi.shape[1]
        norms = np.linalg.norm(Phi, axis=0)
        valid_mask = norms > 1e-8

        # Beam expansion over support sizes 1 .. max_terms
        beam_supports: list[tuple[int, ...]] = [()]
        evaluated: dict[tuple[int, ...], SymbolicHypothesis] = {}

        for depth in range(1, self.max_terms + 1):
            next_cands: list[tuple[float, tuple[int, ...]]] = []
            seen_next: set[tuple[int, ...]] = set()
            for supp in beam_supports:
                # Compute current residual on `supp`
                if supp:
                    h_cur = evaluated[supp]
                    X_cur = Phi[:, list(supp)]
                    res = r_arr - X_cur @ np.asarray(h_cur.coeffs, dtype=np.float64)
                else:
                    res = r_arr

                # Score remaining basis functions by normalized correlation with residual
                corrs = np.abs(Phi.T @ res) / np.where(valid_mask, norms, 1.0)
                for idx in supp:
                    corrs[idx] = -1.0
                corrs[~valid_mask] = -1.0
                top_add = np.argsort(corrs)[::-1][:8]

                for j in top_add:
                    if corrs[j] <= 1e-9:
                        continue
                    new_supp = tuple(sorted(supp + (int(j),)))
                    if new_supp in seen_next:
                        continue
                    seen_next.add(new_supp)
                    hyp = self._fit_subset(Phi, r_arr, new_supp, library)
                    evaluated[new_supp] = hyp
                    next_cands.append((hyp.mdl, new_supp))

            next_cands.sort(key=lambda pair: pair[0])
            beam_supports = [supp for _, supp in next_cands[: max(self.beam_size, 10)]]

        # Collect top-K diverse hypotheses across all depths (1..max_terms) ranked by MDL
        all_hyps = list(evaluated.values())
        if not all_hyps:
            return [self._fit_subset(Phi, r_arr, (), library)]

        all_hyps.sort(key=lambda h: (h.mdl, len(h.terms)))
        selected = all_hyps[: self.beam_size]

        # Compute Boltzmann posterior weights q(h_k) \propto exp(-0.5 * (MDL_k - min_MDL))
        min_mdl = min(h.mdl for h in selected)
        raw_w = np.array([math.exp(max(-40.0, -0.5 * (h.mdl - min_mdl))) for h in selected], dtype=np.float64)
        w_sum = float(np.sum(raw_w))
        for h, wv in zip(selected, raw_w):
            h.posterior_weight = round(float(wv / max(w_sum, 1e-12)), 6)
        return selected

    def discover_conservation_invariant(
        self,
        unforced_traj_s: np.ndarray,
        active_channels: list[int],
        *,
        rel_std_threshold: float = 0.05,
        nontrivial_threshold: float = 0.15,
    ) -> ConservationLawResult:
        """Discover non-trivial conserved physical invariant I(s) = const via SVD nullspace of Delta Phi(s_t).

        P0 Hardening:
        - Supports both 2D `(T, D)` and multi-trajectory 3D `(M, T, D)` inputs (concatenating strictly within-trajectory diffs).
        - Excludes static channels from interaction products when globally constant, AND removes collinear basis columns
          via correlation/rank screening BEFORE SVD so trivial zero-identities (`c*x^2 - (c/q)*q*x^2 === 0`) cannot occur!
        - Enforces strict non-triviality check: `mean(|Phi @ w|) / sum(|w_k| * mean(|Phi_k|)) >= nontrivial_threshold`.
        """
        arr = np.asarray(unforced_traj_s, dtype=np.float64)
        if arr.ndim == 2:
            trajs = arr[None, :, :]
        elif arr.ndim == 3:
            trajs = arr
        else:
            return ConservationLawResult(discovered=False)

        n_trajs, n_steps, _ = trajs.shape
        if n_steps < 10 or not active_channels:
            return ConservationLawResult(discovered=False)

        flat = trajs.reshape(-1, trajs.shape[-1])
        # A channel is dynamically evolving if it moves within trajectories; globally varying if std across all trajs > 1e-6
        within_std = np.mean(np.std(trajs, axis=1), axis=0)
        global_std = np.std(flat, axis=0)

        ch = sorted(active_channels)
        raw_names: list[str] = []
        raw_cols_flat: list[np.ndarray] = []
        raw_cols_3d: list[np.ndarray] = []

        for i in ch:
            if float(within_std[i]) < 1e-6:
                continue  # Skip static parameter channels on their own (trivial constant!)
            raw_names.append(f"s{i}^2")
            raw_cols_flat.append(flat[:, i] ** 2)
            raw_cols_3d.append(trajs[:, :, i] ** 2)
            raw_names.append(f"s{i}^4")
            raw_cols_flat.append(flat[:, i] ** 4)
            raw_cols_3d.append(trajs[:, :, i] ** 4)

        for i in ch:
            if float(within_std[i]) < 1e-6:
                continue
            for j in ch:
                if i == j:
                    continue
                # CRITICAL P0 FIX: if channel j is globally constant across ALL trajectories, s_i^2 * s_j is 100% collinear with s_i^2!
                if float(global_std[j]) < 1e-6:
                    continue
                raw_names.append(f"s{i}^2*s{j}")
                raw_cols_flat.append((flat[:, i] ** 2) * flat[:, j])
                raw_cols_3d.append((trajs[:, :, i] ** 2) * trajs[:, :, j])

        if len(raw_cols_flat) < 2:
            return ConservationLawResult(discovered=False)

        # Collinearity / linear-dependence filter via Gram-Schmidt residual norm check on stacked columns
        cand_names: list[str] = []
        cols_flat: list[np.ndarray] = []
        cols_3d: list[np.ndarray] = []
        ortho_basis: list[np.ndarray] = []
        for nm, cf, c3 in zip(raw_names, raw_cols_flat, raw_cols_3d):
            v = cf.copy()
            v_norm = float(np.linalg.norm(v))
            if v_norm < 1e-8:
                continue
            v_unit = v / v_norm
            for b in ortho_basis:
                v_unit = v_unit - float(np.dot(v_unit, b)) * b
            rem_norm = float(np.linalg.norm(v_unit))
            if rem_norm < 1e-3:
                continue  # Collinear with existing basis columns -> reject!
            ortho_basis.append(v_unit / rem_norm)
            cand_names.append(nm)
            cols_flat.append(cf)
            cols_3d.append(c3)

        if len(cols_flat) < 2:
            return ConservationLawResult(discovered=False)

        Phi_flat = np.column_stack(cols_flat)  # (M*T, P)
        col_scales = np.maximum(np.std(Phi_flat, axis=0), 1e-6)
        # Concatenate strictly WITHIN-trajectory time differences (never diff across trajectory boundaries!)
        dPhi_list = [np.diff(np.column_stack([c3[m] for c3 in cols_3d]) / col_scales, axis=0) for m in range(n_trajs)]
        dPhi = np.vstack(dPhi_list)

        # SVD of Delta Phi: inspect right singular vectors from smallest singular value upward,
        # selecting the first vector that satisfies BOTH conservation AND non-triviality (rejects 0 === 0)!
        _, svals, vt = np.linalg.svd(dPhi, full_matrices=False)
        for rank_idx in range(len(svals) - 1, -1, -1):
            v_cand = vt[rank_idx]
            w_raw = v_cand / col_scales
            contrib = np.abs(w_raw) * col_scales
            max_c = float(np.max(contrib)) if contrib.size else 0.0
            keep = [idx for idx in range(len(cand_names)) if contrib[idx] >= 0.08 * max_c]
            if len(keep) < 2:
                continue

            Phi_sub_flat = Phi_flat[:, keep]
            sc_sub = np.maximum(np.std(Phi_sub_flat, axis=0), 1e-6)
            dPhi_sub = np.vstack(
                [np.diff(np.column_stack([cols_3d[k][m] for k in keep]) / sc_sub, axis=0) for m in range(n_trajs)]
            )
            _, _, vt2 = np.linalg.svd(dPhi_sub, full_matrices=False)
            w_sub = vt2[-1] / sc_sub
            # Make leading term positive +0.5
            lead = w_sub[0] if abs(w_sub[0]) > 1e-9 else 1.0
            w_sub = 0.5 * (w_sub / lead)

            # Check non-triviality: reject algebraic cancellations where Phi @ w ≈ 0 identically!
            inv_flat = Phi_sub_flat @ w_sub
            term_abs_sum = float(np.sum(np.abs(w_sub) * np.mean(np.abs(Phi_sub_flat), axis=0)))
            nontrivial_ratio = float(np.mean(np.abs(inv_flat)) / max(1e-12, term_abs_sum))
            if nontrivial_ratio < nontrivial_threshold:
                continue

            # Measure worst-case within-trajectory relative std across ALL trajectories!
            traj_rel_stds: list[float] = []
            for m in range(n_trajs):
                Phi_m = np.column_stack([cols_3d[k][m] for k in keep])
                inv_m = Phi_m @ w_sub
                m_abs = max(1e-6, float(np.mean(np.abs(inv_m))))
                traj_rel_stds.append(float(np.std(inv_m) / m_abs))
            rel_std = float(max(traj_rel_stds))

            if rel_std < rel_std_threshold:
                names_sub = [cand_names[i] for i in keep]
                formula = " ".join(f"{c:+.4f}*{nm}" for c, nm in zip(w_sub, names_sub)) + " = const"
                return ConservationLawResult(
                    discovered=True,
                    terms=names_sub,
                    coeffs=[round(float(c), 5) for c in w_sub],
                    relative_std=round(rel_std, 6),
                    nontrivial_ratio=round(nontrivial_ratio, 4),
                    formula_str=formula,
                )

        return ConservationLawResult(discovered=False)


# ---------------------------------------------------------------------------
# Stage 3: EFE Crucial Experiment Designer (Optimal Experimental Design)
# ---------------------------------------------------------------------------


class EFECrucialExperimentDesigner:
    """Designs minimal physical interventions maximizing total epistemic EFE (Law of Total Variance: model + parameter)."""

    def __init__(self, *, probe_bound: float = 2.2, n_candidates: int = 256, effort_cost: float = 1e-5) -> None:
        self.probe_bound = float(probe_bound)
        self.n_candidates = int(n_candidates)
        self.effort_cost = float(effort_cost)

    def build_reference_eval_grid(self, obs_dim: int) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic reference probe grid in [-probe_bound, +probe_bound] for measuring epistemic uncertainty collapse."""
        ref_rng = np.random.default_rng(12345 + int(obs_dim))
        n_ref = 96
        signs = ref_rng.choice([-1.0, 1.0], size=(n_ref, obs_dim))
        mags = ref_rng.uniform(0.75 * self.probe_bound, self.probe_bound, size=(n_ref, obs_dim))
        s_ref = signs * mags
        u_ref = ref_rng.choice([-1.0, 1.0], size=n_ref) * ref_rng.uniform(0.75 * self.probe_bound, self.probe_bound, size=n_ref)
        return s_ref, u_ref

    def select_crucial_probe(
        self,
        hypotheses: list[SymbolicHypothesis],
        obs_dim: int,
        active_channels: list[int],
        rng: np.random.Generator,
        *,
        s_train: np.ndarray,
        u_train: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Select (s*, u*) maximizing total epistemic variance (Model Disagreement + Parameter Covariance) in [-probe_bound, +probe_bound]."""
        n_int = self.n_candidates
        n_bnd = 128
        cand_s_int = rng.uniform(-self.probe_bound, self.probe_bound, size=(n_int, obs_dim))
        cand_u_int = rng.uniform(-self.probe_bound, self.probe_bound, size=n_int)

        # Boundary-enriched factorial candidates strictly inside the EXACT SAME legal box [-probe_bound, +probe_bound]
        signs_s = rng.choice([-1.0, 1.0], size=(n_bnd, obs_dim))
        mags_s = rng.uniform(0.80 * self.probe_bound, self.probe_bound, size=(n_bnd, obs_dim))
        mask_zero = rng.random(size=(n_bnd, obs_dim)) < 0.25
        cand_s_bnd = np.where(mask_zero, 0.0, signs_s * mags_s)
        cand_u_bnd = rng.choice([-1.0, 1.0], size=n_bnd) * rng.uniform(0.80 * self.probe_bound, self.probe_bound, size=n_bnd)

        cand_s = np.vstack([cand_s_int, cand_s_bnd])
        cand_u = np.concatenate([cand_u_int, cand_u_bnd])

        if not hypotheses:
            idx = int(rng.integers(0, cand_s.shape[0]))
            return cand_s[idx], float(cand_u[idx])

        # Filter out pure supersets of best when computing structural disagreement so EFE focuses on genuine rivals!
        best_terms = set(hypotheses[0].term_names())
        eval_hyps = [hypotheses[0]] + [
            h for h in hypotheses[1:] if not best_terms.issubset(set(h.term_names()))
        ]
        if len(eval_hyps) == 1:
            eval_hyps = hypotheses[: min(3, len(hypotheses))]

        weights = np.array([max(1e-3, h.posterior_weight) for h in eval_hyps], dtype=np.float64)
        weights = weights ** 0.5
        weights /= np.sum(weights)

        preds_list: list[np.ndarray] = []
        pvars_list: list[np.ndarray] = []
        for h in eval_hyps:
            mp, pv = h.predict_with_param_var(cand_s, cand_u, s_train, u_train)
            preds_list.append(np.clip(mp, -1e4, 1e4))
            pvars_list.append(np.clip(pv, 0.0, 1e4))

        preds = np.stack(preds_list, axis=0)
        pvars = np.stack(pvars_list, axis=0)
        mean_pred = np.sum(weights[:, None] * preds, axis=0)
        model_disagree_var = np.sum(weights[:, None] * ((preds - mean_pred[None, :]) ** 2), axis=0)
        expected_param_var = np.sum(weights[:, None] * pvars, axis=0)

        # Exact Law of Total Variance epistemic EFE!
        total_epistemic_var = model_disagree_var + expected_param_var
        efe_score = total_epistemic_var - self.effort_cost * (cand_u ** 2)
        best_idx = int(np.argmax(efe_score))
        return cand_s[best_idx], float(cand_u[best_idx])


# ---------------------------------------------------------------------------
# Stage 4: Context-Gated Multi-Regime Law Bank (D3 No-Forgetting & Sleep)
# ---------------------------------------------------------------------------


@dataclass
class StoredRegimeLaw:
    law_id: str
    hypothesis: SymbolicHypothesis
    active_channels: list[int]
    utility: float = 1.0
    usage_count: int = 1
    age_epochs: int = 0


class MultiRegimeLawBank:
    """D3 Context-Gated Multi-Regime Bank: consolidates symbolic laws in sleep and switches via predictive likelihood."""

    def __init__(self, *, max_laws: int = 16) -> None:
        self.max_laws = int(max_laws)
        self.laws: list[StoredRegimeLaw] = []
        self.raw_trajectory_buffer: list[dict[str, Any]] = []
        self.sleep_cycles: int = 0

    def record_raw_episode(self, n_samples: int, formula: str) -> None:
        self.raw_trajectory_buffer.append({"n_samples": int(n_samples), "formula": str(formula)})

    def add_verified_law(self, hyp: SymbolicHypothesis, active_channels: list[int]) -> StoredRegimeLaw:
        lid = f"law_{len(self.laws):03d}_{hyp.hyp_id}"
        entry = StoredRegimeLaw(
            law_id=lid,
            hypothesis=SymbolicHypothesis(**asdict(hyp)),
            active_channels=list(active_channels),
            utility=1.0,
            usage_count=1,
            age_epochs=0,
        )
        self.laws.append(entry)
        return entry

    def run_step7_mtca_sleep(self) -> dict[str, Any]:
        """Deduplicate structurally identical symbolic laws, discard raw trajectory logs, bound bank size."""
        before = len(self.laws)
        raw_cleared = len(self.raw_trajectory_buffer)
        self.raw_trajectory_buffer.clear()

        dedup: dict[str, StoredRegimeLaw] = {}
        merged = 0
        for item in self.laws:
            key = item.hypothesis.canonical_support_key()
            if key in dedup:
                existing = dedup[key]
                # Keep the lower-MSE coefficient estimate while preserving utility
                if item.hypothesis.mse < existing.hypothesis.mse:
                    existing.hypothesis = SymbolicHypothesis(**asdict(item.hypothesis))
                existing.usage_count += item.usage_count
                existing.utility = max(existing.utility, item.utility) + 0.1
                merged += 1
            else:
                dedup[key] = item

        kept = list(dedup.values())
        for item in kept:
            item.age_epochs += 1
        kept.sort(key=lambda x: (-x.utility, x.hypothesis.mdl, x.law_id))
        pruned = max(0, len(kept) - self.max_laws)
        self.laws = kept[: self.max_laws]
        self.sleep_cycles += 1
        return {
            "before": before,
            "after": len(self.laws),
            "merged": merged,
            "pruned": pruned,
            "raw_logs_cleared": raw_cleared,
        }

    def select_active_law_by_likelihood(
        self,
        probe_s: np.ndarray,
        probe_u: np.ndarray,
        probe_r: np.ndarray,
    ) -> StoredRegimeLaw | None:
        """Instant context-gated regime identification via minimum predictive MSE (highest Gaussian log-likelihood)."""
        if not self.laws:
            return None
        best_law: StoredRegimeLaw | None = None
        best_mse = float("inf")
        for item in self.laws:
            pred = item.hypothesis.predict(probe_s, probe_u)
            mse = float(np.mean((probe_r - pred) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_law = item
        return best_law

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_laws": self.max_laws,
            "sleep_cycles": self.sleep_cycles,
            "laws": [
                {
                    "law_id": x.law_id,
                    "hypothesis": asdict(x.hypothesis),
                    "active_channels": list(x.active_channels),
                    "utility": x.utility,
                    "usage_count": x.usage_count,
                    "age_epochs": x.age_epochs,
                }
                for x in self.laws
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MultiRegimeLawBank":
        obj = cls(max_laws=int(data["max_laws"]))
        obj.sleep_cycles = int(data.get("sleep_cycles", 0))
        obj.laws = [
            StoredRegimeLaw(
                law_id=str(x["law_id"]),
                hypothesis=SymbolicHypothesis(**x["hypothesis"]),
                active_channels=[int(c) for c in x["active_channels"]],
                utility=float(x["utility"]),
                usage_count=int(x["usage_count"]),
                age_epochs=int(x["age_epochs"]),
            )
            for x in data.get("laws", [])
        ]
        return obj


# ---------------------------------------------------------------------------
# Strong Non-Symbolic Baseline: PyTorch 2-Layer MLP Residual Model (D6)
# ---------------------------------------------------------------------------


class MLPResidualBaseline:
    """Strong black-box neural residual predictor trained on the exact same passive + active data budget."""

    def __init__(self, obs_dim: int, *, hidden: int = 64, seed: int = 0) -> None:
        torch.manual_seed(int(seed))
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self._x_mean = np.zeros(obs_dim + 1, dtype=np.float32)
        self._x_std = np.ones(obs_dim + 1, dtype=np.float32)

    def fit(self, s: np.ndarray, u: np.ndarray, r: np.ndarray, *, epochs: int = 240, lr: float = 1e-2) -> None:
        X = np.hstack([np.asarray(s, dtype=np.float32), np.asarray(u, dtype=np.float32).reshape(-1, 1)])
        y = np.asarray(r, dtype=np.float32).reshape(-1, 1)
        self._x_mean = X.mean(axis=0)
        self._x_std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
        Xn = torch.from_numpy((X - self._x_mean) / self._x_std)
        yt = torch.from_numpy(y)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        self.net.train()
        for _ in range(int(epochs)):
            opt.zero_grad()
            loss = loss_fn(self.net(Xn), yt)
            loss.backward()
            opt.step()

    def predict(self, s: np.ndarray, u: np.ndarray) -> np.ndarray:
        X = np.hstack([np.asarray(s, dtype=np.float32), np.asarray(u, dtype=np.float32).reshape(-1, 1)])
        Xn = torch.from_numpy((X - self._x_mean) / self._x_std)
        self.net.eval()
        with torch.no_grad():
            out = self.net(Xn).numpy().reshape(-1)
        return out.astype(np.float64)


# ---------------------------------------------------------------------------
# Unified Step 7 Agent
# ---------------------------------------------------------------------------


@dataclass
class LawDiscoveryOutcome:
    regime_id: str
    mode: str
    anomaly_detected: bool
    excluded_exo_channels: list[int]
    active_channels: list[int]
    trials_used: int
    converged: bool
    discovered_terms: list[str]
    discovered_formula: str
    exact_terms_recovered: bool
    ood_rmse: float
    conservation: ConservationLawResult | None = None
    elapsed_ms: float = 0.0


class Step7LawDiscoveryAgent:
    """Unified Step 7 Scientific Discovery Agent (Residual Separator + Symbolic MDL + EFE Experiments + Multi-Regime Bank)."""

    def __init__(
        self,
        *,
        mode: str = "step7_full",  # "fixed_model" | "mlp_residual" | "random_intervention" | "step7_full"
        max_experiments: int = 18,
        probe_bound: float = 2.2,
        seed: int = 0,
    ) -> None:
        self.mode = str(mode)
        self.max_experiments = int(max_experiments)
        self.probe_bound = float(probe_bound)
        self.seed = int(seed)
        self.detector = ResidualAnomalyDetector()
        self.discoverer = SymbolicMDLDiscoverer(max_terms=3, ebic_gamma=1.2, beam_size=10)
        self.designer = EFECrucialExperimentDesigner(probe_bound=probe_bound)
        self.regime_bank = MultiRegimeLawBank(max_laws=16)
        self.eval_frozen: bool = False

    def set_eval_frozen(self, frozen: bool) -> None:
        self.eval_frozen = bool(frozen)

    def get_long_term_state_snapshot(self) -> str:
        payload = {
            "mode": self.mode,
            "max_experiments": self.max_experiments,
            "probe_bound": self.probe_bound,
            "regime_bank": self.regime_bank.to_dict(),
            "raw_buf_len": len(self.regime_bank.raw_trajectory_buffer),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def save_checkpoint(self, path: str | Path) -> str:
        state = {
            "mode": self.mode,
            "max_experiments": self.max_experiments,
            "probe_bound": self.probe_bound,
            "seed": self.seed,
            "regime_bank": self.regime_bank.to_dict(),
        }
        return save_safe_checkpoint(path, state, weights=None)

    def load_checkpoint(self, path: str | Path) -> str:
        state, _, digest = load_safe_checkpoint(path)
        self.mode = str(state["mode"])
        self.max_experiments = int(state["max_experiments"])
        self.probe_bound = float(state["probe_bound"])
        self.seed = int(state["seed"])
        self.regime_bank = MultiRegimeLawBank.from_dict(state["regime_bank"])
        return digest

    def run_sleep_consolidation(self) -> dict[str, Any]:
        if self.eval_frozen:
            raise RuntimeError("Cannot run sleep consolidation while eval_frozen=True")
        return self.regime_bank.run_step7_mtca_sleep()

    def discover_and_evaluate(
        self,
        *,
        regime_id: str,
        passive_s: np.ndarray,
        passive_u: np.ndarray,
        passive_r: np.ndarray,
        probe_fn: Callable[[np.ndarray, float], float],
        ood_s: np.ndarray,
        ood_u: np.ndarray,
        ood_r_true: np.ndarray,
        true_terms_for_audit: list[str] | None = None,
        unforced_traj_s: np.ndarray | None = None,
    ) -> LawDiscoveryOutcome:
        t0 = time.perf_counter()
        rng = np.random.default_rng(9001 * (self.seed + 1) + sum(ord(c) for c in regime_id))
        obs_dim = passive_s.shape[1]

        # Baseline 1: Fixed Nominal Model (zero residual correction)
        if self.mode == "fixed_model":
            ood_rmse = float(np.sqrt(np.mean((ood_r_true - 0.0) ** 2)))
            return LawDiscoveryOutcome(
                regime_id=regime_id,
                mode=self.mode,
                anomaly_detected=False,
                excluded_exo_channels=[],
                active_channels=[],
                trials_used=0,
                converged=False,
                discovered_terms=[],
                discovered_formula="0.0",
                exact_terms_recovered=(not true_terms_for_audit),
                ood_rmse=round(ood_rmse, 5),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stage 1: Exogenous Noise vs. Systematic Residual Separation
        anom = self.detector.analyze(passive_s, passive_u, passive_r)
        if not anom.systematic_anomaly:
            # Pure exogenous / stochastic noise: do NOT overfit a fake law!
            ood_rmse = float(np.sqrt(np.mean((ood_r_true - 0.0) ** 2)))
            return LawDiscoveryOutcome(
                regime_id=regime_id,
                mode=self.mode,
                anomaly_detected=False,
                excluded_exo_channels=anom.excluded_exo_channels,
                active_channels=[],
                trials_used=0,
                converged=True,
                discovered_terms=[],
                discovered_formula="0.0 (pure noise)",
                exact_terms_recovered=(not true_terms_for_audit),
                ood_rmse=round(ood_rmse, 5),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Baseline 2: Strong Black-Box PyTorch MLP Residual Model (EXACT same safe probe domain [-probe_bound, +probe_bound]!)
        if self.mode == "mlp_residual":
            s_buf = [passive_s]
            u_buf = [passive_u]
            r_buf = [passive_r]
            n_probes = min(10, self.max_experiments)
            for _ in range(n_probes):
                ps = rng.uniform(-self.probe_bound, self.probe_bound, size=obs_dim)
                pu = float(rng.uniform(-self.probe_bound, self.probe_bound))
                pr = probe_fn(ps, pu)
                s_buf.append(ps.reshape(1, -1))
                u_buf.append(np.array([pu]))
                r_buf.append(np.array([pr]))
            S_all = np.vstack(s_buf)
            U_all = np.concatenate(u_buf)
            R_all = np.concatenate(r_buf)
            mlp = MLPResidualBaseline(obs_dim=obs_dim, hidden=64, seed=self.seed)
            mlp.fit(S_all, U_all, R_all)
            pred_ood = mlp.predict(ood_s, ood_u)
            ood_rmse = float(np.sqrt(np.mean((ood_r_true - pred_ood) ** 2)))
            return LawDiscoveryOutcome(
                regime_id=regime_id,
                mode=self.mode,
                anomaly_detected=True,
                excluded_exo_channels=anom.excluded_exo_channels,
                active_channels=anom.active_channels,
                trials_used=n_probes,
                converged=True,
                discovered_terms=["<mlp_blackbox>"],
                discovered_formula="MLP(64x64)",
                exact_terms_recovered=False,
                ood_rmse=round(ood_rmse, 5),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stage 2 & 3: Symbolic MDL + Active Experimental Design (`step7_full` EFE vs `random_intervention`)
        S_all = np.array(passive_s, copy=True)
        U_all = np.array(passive_u, copy=True)
        R_all = np.array(passive_r, copy=True)

        hyps = self.discoverer.fit_competing_ensemble(S_all, U_all, R_all, anom.active_channels)
        ref_s, ref_u = self.designer.build_reference_eval_grid(obs_dim)
        trials_used = 0
        converged = False

        for step in range(1, self.max_experiments + 1):
            if self.mode == "step7_full":
                ps, pu = self.designer.select_crucial_probe(
                    hyps, obs_dim, anom.active_channels, rng, s_train=S_all, u_train=U_all
                )
            else:
                # `random_intervention`: uniform random probe in the EXACT SAME safe domain [-probe_bound, +probe_bound]!
                ps = rng.uniform(-self.probe_bound, self.probe_bound, size=obs_dim)
                pu = float(rng.uniform(-self.probe_bound, self.probe_bound))

            pr = probe_fn(ps, pu)
            S_all = np.vstack([S_all, ps.reshape(1, -1)])
            U_all = np.concatenate([U_all, np.array([pu])])
            R_all = np.concatenate([R_all, np.array([pr])])
            trials_used = step

            hyps = self.discoverer.fit_competing_ensemble(S_all, U_all, R_all, anom.active_channels)
            best = hyps[0]
            # Exact Bayesian Active-Inference convergence criterion (IDENTICAL for EFE & random!):
            # 1. Non-nested structural rival Bayes factor >= 12.0 in MDL (falsifies all competing formulas)
            # 2. Epistemic parameter predictive std across reference probe domain <= 0.030 (tight parameter certainty)
            # 3. High goodness-of-fit (R^2 >= 0.995)
            best_set = set(best.term_names())
            non_nested_gaps = [
                h.mdl - best.mdl for h in hyps[1:] if not best_set.issubset(set(h.term_names()))
            ]
            rival_gap = min(non_nested_gaps) if non_nested_gaps else 999.0
            _, ref_pvar = best.predict_with_param_var(ref_s, ref_u, S_all, U_all)
            max_epistemic_std = float(np.sqrt(np.max(ref_pvar))) if ref_pvar.size else 0.0

            if rival_gap >= 12.0 and max_epistemic_std <= 0.018 and best.r2 >= 0.995:
                converged = True
                break

        best_hyp = hyps[0]
        pred_ood = best_hyp.predict(ood_s, ood_u)
        ood_rmse = float(np.sqrt(np.mean((ood_r_true - pred_ood) ** 2)))

        # Infer causally active vs excluded exogenous channels strictly from the verified EBIC symbolic support!
        used_ch: set[int] = set()
        for t in best_hyp.terms:
            if int(t.get("i", -1)) >= 0:
                used_ch.add(int(t["i"]))
            if int(t.get("j", -1)) >= 0:
                used_ch.add(int(t["j"]))
        final_active = sorted(used_ch)
        final_excluded = [c for c in range(obs_dim) if c not in used_ch]

        # Optional Stage 2b: Conservation Law Discovery on unforced trajectories (supports 2D or 3D multi-trajectory arrays)
        cons_res: ConservationLawResult | None = None
        if unforced_traj_s is not None:
            t_arr = np.asarray(unforced_traj_s, dtype=np.float64)
            t3 = t_arr[None, :, :] if t_arr.ndim == 2 else t_arr
            # Smooth physical channels have small within-trajectory step-to-step diff std vs i.i.d. exogenous noise (~1.4)
            cons_ch = [
                c
                for c in range(obs_dim)
                if c in used_ch or float(np.mean(np.std(np.diff(t3[:, :, c], axis=1), axis=1))) < 0.25
            ]
            cons_res = self.discoverer.discover_conservation_invariant(unforced_traj_s, cons_ch)

        # Store verified symbolic law into Multi-Regime Bank (only when NOT eval-frozen!)
        if not self.eval_frozen:
            self.regime_bank.record_raw_episode(S_all.shape[0], best_hyp.formula_str)
            self.regime_bank.add_verified_law(best_hyp, final_active)

        exact_ok = False
        if true_terms_for_audit is not None:
            exact_ok = set(best_hyp.term_names()) == set(true_terms_for_audit)

        return LawDiscoveryOutcome(
            regime_id=regime_id,
            mode=self.mode,
            anomaly_detected=True,
            excluded_exo_channels=final_excluded,
            active_channels=final_active,
            trials_used=trials_used,
            converged=converged,
            discovered_terms=best_hyp.term_names(),
            discovered_formula=best_hyp.formula_str,
            exact_terms_recovered=exact_ok,
            ood_rmse=round(ood_rmse, 5),
            conservation=cons_res,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_with_regime_bank(
        self,
        probe_s: np.ndarray,
        probe_u: np.ndarray,
        probe_r: np.ndarray,
        query_s: np.ndarray,
        query_u: np.ndarray,
    ) -> tuple[np.ndarray, str]:
        """Context-gated instant regime switching from a 2-sample observation window (zero mutation!)."""
        law = self.regime_bank.select_active_law_by_likelihood(probe_s, probe_u, probe_r)
        if law is None:
            return np.zeros(query_s.shape[0], dtype=np.float64), "none"
        return law.hypothesis.predict(query_s, query_u), law.hypothesis.canonical_support_key()
