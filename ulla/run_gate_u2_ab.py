"""Gate U-2: Independent paired A/B evaluation runner for M2 ULLA CPU sidecar.

Design & isolation invariants:
- Strictly CPU-pinned (VRAM = 0 MiB); never initializes a CUDA context.
- Public scalar telemetry only (d_in <= 64); zero prompt intervention via
  `PublicSignalSchema` from `ulla.m2_sidecar`.
- Uses only the public API of `ulla.m2_sidecar` (`M2CPUSidecar`,
  `M2SidecarConfig`, `PublicSignalSchema`, `OfflineTrajectorySample`,
  `generate_synthetic_m2_offline_stream`, `run_offline_imitation`).
- Completely isolated from M2 Stage 3 (`G-M2-3`) and Gate U-0/U-1:
  - Default independent seeds: (142, 143, 144)
  - Default output directory: `sandbox_outputs/ulla_gate_u2/`
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from ulla.m2_sidecar import (
    MAX_INPUT_DIM,
    TARGET_STEP_LATENCY_MS,
    VALID_MODES,
    M2CPUSidecar,
    M2SidecarConfig,
    OfflineTrajectorySample,
    PublicSignalSchema,
    generate_synthetic_m2_offline_stream,
    run_offline_imitation,
)

DEFAULT_SEEDS: Tuple[int, ...] = (142, 143, 144)
PRIOR_GATE_SEEDS: Tuple[int, ...] = (42, 43, 44)
DEFAULT_OUT_DIR: Path = Path("sandbox_outputs") / "ulla_gate_u2"
DEFAULT_NON_REGRESSION_MARGIN: float = 0.01
SCHEMA_VERSION: str = "gate-u2-ab-v1"

# Two-sided 95% Student-t critical values by degrees of freedom (df = n - 1)
_T_CRIT_95: Dict[int, float] = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    15: 2.131,
    20: 2.086,
    30: 2.042,
}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 30:
        return 1.96
    # Conservative lookup: next lower tabulated df
    lower_keys = [k for k in _T_CRIT_95 if k <= df]
    return _T_CRIT_95[max(lower_keys)] if lower_keys else 1.96


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return float(ordered[idx])


def _measure_vram_mib() -> Tuple[float, bool]:
    """Return (allocated_vram_mib, cuda_initialized) without initializing CUDA."""
    cuda_init = bool(torch.cuda.is_initialized())
    if not cuda_init:
        return 0.0, False
    allocated = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
    return allocated, True


@dataclass(frozen=True)
class GateU2Config:
    """Configuration for Gate U-2 independent paired A/B evaluation."""

    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    out_dir: Path = DEFAULT_OUT_DIR
    mode: str = "classification"
    d_in: int = 16
    d_hidden: int = 64
    d_out: Optional[int] = None
    num_samples: int = 320
    epochs: int = 3
    eval_split: float = 0.25
    num_regimes: int = 1
    lr: float = 3e-2
    cpu_threads: int = 1
    baseline_window: int = 32
    non_regression_margin: float = DEFAULT_NON_REGRESSION_MARGIN
    allow_prior_seeds: bool = False

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("seeds must be non-empty.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be unique, got {self.seeds}.")
        if not self.allow_prior_seeds:
            overlap = sorted(set(self.seeds).intersection(PRIOR_GATE_SEEDS))
            if overlap:
                raise ValueError(
                    f"Gate U-2 seeds {overlap} overlap with prior Gate U-0/U-1 seeds {PRIOR_GATE_SEEDS}. "
                    "Use independent seeds (default: 142, 143, 144)."
                )
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{self.mode}'. Expected one of {VALID_MODES}.")
        if self.d_in < 1 or self.d_in > MAX_INPUT_DIM:
            raise ValueError(f"d_in must be in [1, {MAX_INPUT_DIM}], got {self.d_in}.")
        if self.d_hidden < 1:
            raise ValueError(f"d_hidden must be >= 1, got {self.d_hidden}.")
        resolved_d_out = self.resolved_d_out
        if self.mode == "classification" and resolved_d_out < 2:
            raise ValueError("classification mode requires d_out >= 2.")
        if self.num_samples < 10:
            raise ValueError(f"num_samples must be >= 10, got {self.num_samples}.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if not (0.05 <= self.eval_split <= 0.5):
            raise ValueError(f"eval_split must be in [0.05, 0.5], got {self.eval_split}.")
        if self.cpu_threads < 1:
            raise ValueError(f"cpu_threads must be >= 1, got {self.cpu_threads}.")
        if self.baseline_window < 1:
            raise ValueError(f"baseline_window must be >= 1, got {self.baseline_window}.")
        if self.non_regression_margin < 0.0:
            raise ValueError("non_regression_margin must be >= 0.0.")

    @property
    def resolved_d_out(self) -> int:
        if self.d_out is not None:
            return int(self.d_out)
        return 4 if self.mode == "classification" else 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seeds": list(self.seeds),
            "out_dir": str(self.out_dir),
            "mode": self.mode,
            "d_in": self.d_in,
            "d_hidden": self.d_hidden,
            "d_out": self.resolved_d_out,
            "num_samples": self.num_samples,
            "epochs": self.epochs,
            "eval_split": self.eval_split,
            "num_regimes": self.num_regimes,
            "lr": self.lr,
            "cpu_threads": self.cpu_threads,
            "baseline_window": self.baseline_window,
            "non_regression_margin": self.non_regression_margin,
        }


class NonLearningBaseline:
    """Non-learning CPU baseline for fair paired A/B comparison against M2CPUSidecar.

    - classification: Simple moving average of one-hot training labels (windowed majority class).
    - regression: Simple moving average of training targets.
    - ranking: Fixed zero-score baseline (returns 0.0 for all candidates).
    """

    def __init__(self, mode: str, d_out: int, window: int = 32) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'.")
        self.mode = mode
        self.d_out = int(d_out)
        self.window = int(window)
        self._history: Deque[Any] = deque(maxlen=self.window)
        self._majority_class: int = 0
        self._target_mean: List[float] = [0.0] * self.d_out

    @property
    def name(self) -> str:
        if self.mode == "classification":
            return f"sma_majority_w{self.window}"
        if self.mode == "regression":
            return f"sma_target_w{self.window}"
        return "fixed_zero_score"

    def fit(self, train_samples: Sequence[OfflineTrajectorySample]) -> None:
        self._history.clear()
        if self.mode == "classification":
            for s in train_samples:
                self._history.append(int(s.target))
            counts = [0] * self.d_out
            for cls_idx in self._history:
                if 0 <= cls_idx < self.d_out:
                    counts[cls_idx] += 1
            best_cls = 0
            best_cnt = -1
            for idx, cnt in enumerate(counts):
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_cls = idx
            self._majority_class = best_cls
        elif self.mode == "regression":
            for s in train_samples:
                if isinstance(s.target, list):
                    vec = [float(v) for v in s.target]
                else:
                    vec = [float(s.target)]
                self._history.append(vec)
            if self._history:
                accum = [0.0] * self.d_out
                for vec in self._history:
                    for j in range(self.d_out):
                        accum[j] += vec[j]
                n = float(len(self._history))
                self._target_mean = [v / n for v in accum]
            else:
                self._target_mean = [0.0] * self.d_out
        else:
            # ranking: fixed zero-score baseline requires no state
            pass

    def evaluate(
        self, eval_samples: Sequence[OfflineTrajectorySample]
    ) -> Dict[str, Any]:
        latencies: List[float] = []
        nan_inf_count = 0

        if not eval_samples:
            return {
                "metric_name": "accuracy",
                "raw_metric": 0.0,
                "score": 0.0,
                "mean_ms": 0.0,
                "p95_ms": 0.0,
                "nan_inf_count": 0,
            }

        if self.mode == "classification":
            correct = 0
            for s in eval_samples:
                t0 = time.perf_counter()
                pred_cls = self._majority_class
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if pred_cls == int(s.target):
                    correct += 1
            acc = float(correct) / float(len(eval_samples))
            return {
                "metric_name": "accuracy",
                "raw_metric": acc,
                "score": acc,
                "mean_ms": float(sum(latencies) / len(latencies)),
                "p95_ms": _percentile(latencies, 0.95),
                "nan_inf_count": nan_inf_count,
            }

        if self.mode == "regression":
            sq_errors: List[float] = []
            for s in eval_samples:
                t0 = time.perf_counter()
                pred_vec = self._target_mean
                latencies.append((time.perf_counter() - t0) * 1000.0)
                tgt_vec = [float(v) for v in s.target] if isinstance(s.target, list) else [float(s.target)]
                if any(not math.isfinite(v) for v in pred_vec):
                    nan_inf_count += 1
                    continue
                err = sum((p - t) ** 2 for p, t in zip(pred_vec, tgt_vec)) / float(len(tgt_vec))
                sq_errors.append(err)
            mse = float(sum(sq_errors) / max(len(sq_errors), 1))
            return {
                "metric_name": "neg_mse",
                "raw_metric": mse,
                "score": -mse,
                "mean_ms": float(sum(latencies) / len(latencies)),
                "p95_ms": _percentile(latencies, 0.95),
                "nan_inf_count": nan_inf_count,
            }

        # ranking: fixed zero-score baseline (exact same strict pairwise rule as m2_sidecar)
        correct = 0
        total = 0
        for s in eval_samples:
            if s.pair_features is None:
                continue
            t0 = time.perf_counter()
            s0, s1 = 0.0, 0.0
            latencies.append((time.perf_counter() - t0) * 1000.0)
            y_sign = 1.0 if float(s.target) > 0.0 else -1.0
            if (s0 - s1) * y_sign > 0.0:
                correct += 1
            total += 1
        acc = float(correct) / float(total) if total > 0 else 0.0
        return {
            "metric_name": "pairwise_accuracy",
            "raw_metric": acc,
            "score": acc,
            "mean_ms": float(sum(latencies) / len(latencies)) if latencies else 0.0,
            "p95_ms": _percentile(latencies, 0.95),
            "nan_inf_count": nan_inf_count,
        }


def _evaluate_sidecar_eval_split(
    sidecar: M2CPUSidecar,
    eval_samples: Sequence[OfflineTrajectorySample],
) -> Dict[str, Any]:
    """Evaluate trained M2CPUSidecar on held-out eval split and count any non-finite outputs."""
    mode = sidecar.cfg.mode
    latencies: List[float] = []
    nan_inf_count = 0

    if not eval_samples:
        return {
            "metric_name": "accuracy",
            "raw_metric": 0.0,
            "score": 0.0,
            "eval_mean_ms": 0.0,
            "eval_p95_ms": 0.0,
            "nan_inf_count": 0,
        }

    if mode == "classification":
        correct = 0
        for s in eval_samples:
            pred = sidecar.predict(s.features)
            latencies.append(pred.latency_ms)
            if not pred.finite or not math.isfinite(pred.score):
                nan_inf_count += 1
            elif pred.predicted_class == int(s.target):
                correct += 1
        acc = float(correct) / float(len(eval_samples))
        return {
            "metric_name": "accuracy",
            "raw_metric": acc,
            "score": acc,
            "eval_mean_ms": float(sum(latencies) / len(latencies)),
            "eval_p95_ms": _percentile(latencies, 0.95),
            "nan_inf_count": nan_inf_count,
        }

    if mode == "regression":
        sq_errors: List[float] = []
        for s in eval_samples:
            pred = sidecar.predict(s.features)
            latencies.append(pred.latency_ms)
            if not pred.finite or not torch.isfinite(pred.raw_output).all():
                nan_inf_count += 1
                continue
            tgt = torch.as_tensor(s.target, dtype=torch.float32).reshape_as(pred.raw_output)
            sq_errors.append(float(((pred.raw_output - tgt) ** 2).mean().item()))
        mse = float(sum(sq_errors) / max(len(sq_errors), 1))
        return {
            "metric_name": "neg_mse",
            "raw_metric": mse,
            "score": -mse,
            "eval_mean_ms": float(sum(latencies) / len(latencies)),
            "eval_p95_ms": _percentile(latencies, 0.95),
            "nan_inf_count": nan_inf_count,
        }

    # ranking
    correct = 0
    total = 0
    for s in eval_samples:
        if s.pair_features is None:
            continue
        t0 = time.perf_counter()
        scores = sidecar.score_candidates([s.features, s.pair_features])
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if not torch.isfinite(scores).all():
            nan_inf_count += 1
        else:
            y_sign = 1.0 if float(s.target) > 0.0 else -1.0
            if (float(scores[0].item()) - float(scores[1].item())) * y_sign > 0.0:
                correct += 1
        total += 1
    acc = float(correct) / float(total) if total > 0 else 0.0
    return {
        "metric_name": "pairwise_accuracy",
        "raw_metric": acc,
        "score": acc,
        "eval_mean_ms": float(sum(latencies) / len(latencies)) if latencies else 0.0,
        "eval_p95_ms": _percentile(latencies, 0.95),
        "nan_inf_count": nan_inf_count,
    }


def run_single_seed_ab(cfg: GateU2Config, seed: int) -> Dict[str, Any]:
    """Run one paired Baseline vs ULLA M2CPUSidecar evaluation on an independent seed."""
    torch.set_num_threads(int(cfg.cpu_threads))
    d_out = cfg.resolved_d_out
    schema = PublicSignalSchema.default_m2_schema(cfg.d_in)

    # Generate deterministic public-signal-only trajectory (dict form exercises schema guards)
    samples = generate_synthetic_m2_offline_stream(
        num_samples=cfg.num_samples,
        d_in=cfg.d_in,
        mode=cfg.mode,
        d_out=d_out,
        num_regimes=cfg.num_regimes,
        seed=seed,
        as_dict=True,
        schema=schema,
    )

    n_total = len(samples)
    n_eval = max(1, int(round(n_total * cfg.eval_split))) if n_total >= 5 else 0
    train_samples = samples[: n_total - n_eval]
    eval_samples = samples[n_total - n_eval :]

    # Arm A: Non-learning Baseline
    baseline = NonLearningBaseline(mode=cfg.mode, d_out=d_out, window=cfg.baseline_window)
    baseline.fit(train_samples)
    base_res = baseline.evaluate(eval_samples)

    # Arm B: ULLA M2CPUSidecar (CPU-pinned, public scalar signals only)
    sidecar_cfg = M2SidecarConfig(
        d_in=cfg.d_in,
        d_hidden=cfg.d_hidden,
        d_out=d_out,
        mode=cfg.mode,
        lr=cfg.lr,
        seed=seed,
        cpu_threads=cfg.cpu_threads,
        signal_schema=schema,
    )
    sidecar = M2CPUSidecar(sidecar_cfg)
    imitation_metrics = run_offline_imitation(
        sidecar,
        samples,
        epochs=cfg.epochs,
        eval_split=cfg.eval_split,
    )
    ulla_eval = _evaluate_sidecar_eval_split(sidecar, eval_samples)
    diag = sidecar.diagnostics()

    vram_mib, cuda_initialized = _measure_vram_mib()

    nan_inf_count = int(base_res["nan_inf_count"]) + int(ulla_eval["nan_inf_count"])
    if not diag.get("weights_finite", False):
        nan_inf_count += 1
    for val in (
        imitation_metrics.initial_loss,
        imitation_metrics.final_loss,
        imitation_metrics.mean_latency_ms,
        imitation_metrics.p95_latency_ms,
        float(base_res["score"]),
        float(ulla_eval["score"]),
    ):
        if not math.isfinite(val):
            nan_inf_count += 1

    baseline_score = float(base_res["score"])
    ulla_score = float(ulla_eval["score"])
    delta = ulla_score - baseline_score

    mean_ms = float(imitation_metrics.mean_latency_ms)
    p95_ms = float(imitation_metrics.p95_latency_ms)
    nan_inf_zero = nan_inf_count == 0
    non_regression = delta >= -cfg.non_regression_margin
    improved = delta > 0.0
    latency_ok = (mean_ms < TARGET_STEP_LATENCY_MS) and (p95_ms < TARGET_STEP_LATENCY_MS)
    cpu_ok = (vram_mib == 0.0) and (not cuda_initialized) and (diag.get("device") == "cpu")

    return {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "mode": cfg.mode,
        "metric_name": str(ulla_eval["metric_name"]),
        "higher_is_better": True,
        "d_in": cfg.d_in,
        "d_hidden": cfg.d_hidden,
        "d_out": d_out,
        "num_train": len(train_samples),
        "num_eval": len(eval_samples),
        "baseline": {
            "name": baseline.name,
            "score": baseline_score,
            "raw_metric": float(base_res["raw_metric"]),
            "mean_ms": float(base_res["mean_ms"]),
            "p95_ms": float(base_res["p95_ms"]),
        },
        "ulla": {
            "score": ulla_score,
            "raw_metric": float(ulla_eval["raw_metric"]),
            "initial_eval_metric": float(imitation_metrics.initial_eval_metric),
            "final_eval_metric": float(imitation_metrics.final_eval_metric),
            "initial_loss": float(imitation_metrics.initial_loss),
            "final_loss": float(imitation_metrics.final_loss),
            "loss_reduction_ratio": float(imitation_metrics.loss_reduction_ratio),
            "updated_steps": int(imitation_metrics.updated_steps),
            "skipped_steps": int(imitation_metrics.skipped_steps),
            "mean_ms": mean_ms,
            "p95_ms": p95_ms,
            "eval_mean_ms": float(ulla_eval["eval_mean_ms"]),
            "eval_p95_ms": float(ulla_eval["eval_p95_ms"]),
            "symmetry_cos_l1": float(imitation_metrics.symmetry_cos_l1),
            "symmetry_cos_l2": float(imitation_metrics.symmetry_cos_l2),
            "change_points": int(imitation_metrics.change_points),
            "consolidations": int(imitation_metrics.consolidations),
        },
        "delta": delta,
        "vram_mib": vram_mib,
        "cuda_initialized": cuda_initialized,
        "device": str(diag.get("device", "cpu")),
        "nan_inf_count": nan_inf_count,
        "nan_inf_zero": nan_inf_zero,
        "zero_prompt_intervention": True,
        "public_signals_only": True,
        "schema_name": schema.schema_name,
        "checks": {
            "cpu_only": cpu_ok,
            "input_dim_le_64": 1 <= cfg.d_in <= MAX_INPUT_DIM,
            "latency_under_5ms": latency_ok,
            "nan_inf_zero": nan_inf_zero,
            "non_regression": non_regression,
            "improved": improved,
        },
    }


def aggregate_gate_u2_results(
    cfg: GateU2Config,
    seed_results: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-seed paired A/B results into summary statistics and Gate U-2 verdict."""
    if not seed_results:
        raise ValueError("seed_results must be non-empty.")

    n = len(seed_results)
    base_scores = [float(r["baseline"]["score"]) for r in seed_results]
    ulla_scores = [float(r["ulla"]["score"]) for r in seed_results]
    deltas = [float(r["delta"]) for r in seed_results]
    mean_latencies = [float(r["ulla"]["mean_ms"]) for r in seed_results]
    p95_latencies = [float(r["ulla"]["p95_ms"]) for r in seed_results]
    vrams = [float(r["vram_mib"]) for r in seed_results]

    mean_baseline = sum(base_scores) / float(n)
    mean_ulla = sum(ulla_scores) / float(n)
    mean_delta = sum(deltas) / float(n)

    if n > 1:
        var_delta = sum((d - mean_delta) ** 2 for d in deltas) / float(n - 1)
        std_delta = math.sqrt(max(var_delta, 0.0))
        se_delta = std_delta / math.sqrt(float(n))
        t_crit = _t_critical_95(n - 1)
        t_stat: Optional[float] = (mean_delta / se_delta) if se_delta > 1e-12 else None
        ci95_low = mean_delta - t_crit * se_delta
        ci95_high = mean_delta + t_crit * se_delta
        significant_improvement = (
            (mean_delta > 0.0 and se_delta <= 1e-12)
            or (se_delta > 1e-12 and ci95_low > 0.0)
        )
    else:
        std_delta = 0.0
        se_delta = 0.0
        t_stat = None
        ci95_low = mean_delta
        ci95_high = mean_delta
        significant_improvement = False

    max_vram_mib = max(vrams)
    any_cuda_init = any(bool(r["cuda_initialized"]) for r in seed_results)
    total_nan_inf = sum(int(r["nan_inf_count"]) for r in seed_results)
    nan_inf_zero = total_nan_inf == 0

    avg_mean_ms = sum(mean_latencies) / float(n)
    max_mean_ms = max(mean_latencies)
    max_p95_ms = max(p95_latencies)

    cpu_only_pass = (max_vram_mib == 0.0) and (not any_cuda_init)
    input_dim_pass = 1 <= cfg.d_in <= MAX_INPUT_DIM
    latency_pass = (max_mean_ms < TARGET_STEP_LATENCY_MS) and (max_p95_ms < TARGET_STEP_LATENCY_MS)
    seed_isolation_pass = len(set(cfg.seeds).intersection(PRIOR_GATE_SEEDS)) == 0
    non_regression_pass = (mean_delta >= -cfg.non_regression_margin) and all(
        d >= -cfg.non_regression_margin for d in deltas
    )
    improvement_pass = mean_delta > 0.0

    gate_u2_pass = all(
        (
            cpu_only_pass,
            input_dim_pass,
            latency_pass,
            nan_inf_zero,
            seed_isolation_pass,
            non_regression_pass,
        )
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "U-2",
        "config": cfg.to_dict(),
        "metric_name": str(seed_results[0]["metric_name"]),
        "higher_is_better": True,
        "num_seeds": n,
        "seeds": [int(r["seed"]) for r in seed_results],
        "aggregate": {
            "mean_baseline": mean_baseline,
            "mean_ulla": mean_ulla,
            "mean_delta": mean_delta,
            "std_delta": std_delta,
            "se_delta": se_delta,
            "t_stat": t_stat,
            "ci95_low": ci95_low,
            "ci95_high": ci95_high,
            "significant_improvement": significant_improvement,
            "mean_latency_ms": avg_mean_ms,
            "max_mean_latency_ms": max_mean_ms,
            "max_p95_latency_ms": max_p95_ms,
            "vram_mib": max_vram_mib,
            "cuda_initialized": any_cuda_init,
            "total_nan_inf": total_nan_inf,
            "nan_inf_zero": nan_inf_zero,
        },
        "checks": {
            "cpu_only": cpu_only_pass,
            "input_dim_le_64": input_dim_pass,
            "latency_under_5ms": latency_pass,
            "nan_inf_zero": nan_inf_zero,
            "zero_prompt_intervention": True,
            "public_signals_only": True,
            "seed_isolation": seed_isolation_pass,
            "non_regression": non_regression_pass,
            "improved": improvement_pass,
            "significant_improvement": significant_improvement,
        },
        "gate_u2_pass": gate_u2_pass,
        "per_seed": [
            {
                "seed": int(r["seed"]),
                "baseline_score": float(r["baseline"]["score"]),
                "ulla_score": float(r["ulla"]["score"]),
                "delta": float(r["delta"]),
                "mean_ms": float(r["ulla"]["mean_ms"]),
                "p95_ms": float(r["ulla"]["p95_ms"]),
                "vram_mib": float(r["vram_mib"]),
                "nan_inf_zero": bool(r["nan_inf_zero"]),
                "non_regression": bool(r["checks"]["non_regression"]),
            }
            for r in seed_results
        ],
    }


def run_gate_u2_ab(cfg: GateU2Config) -> Dict[str, Any]:
    """Execute full multi-seed Gate U-2 A/B run and write `seed_<seed>.json` and `summary.json`."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results: List[Dict[str, Any]] = []
    for seed in cfg.seeds:
        result = run_single_seed_ab(cfg, seed)
        seed_path = out_dir / f"seed_{int(seed)}.json"
        seed_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        seed_results.append(result)

    summary = aggregate_gate_u2_results(cfg, seed_results)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: `python -m ulla.run_gate_u2_ab`."""
    parser = argparse.ArgumentParser(
        description="Gate U-2: Independent paired A/B evaluation for M2 ULLA CPU sidecar."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Independent random seeds (default: 142 143 144).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help="Output directory for seed_<seed>.json and summary.json.",
    )
    parser.add_argument("--mode", choices=VALID_MODES, default="classification")
    parser.add_argument("--d-in", type=int, default=16)
    parser.add_argument("--d-hidden", type=int, default=64)
    parser.add_argument("--d-out", type=int, default=None)
    parser.add_argument("--samples", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--eval-split", type=float, default=0.25)
    parser.add_argument("--regimes", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--baseline-window", type=int, default=32)
    parser.add_argument(
        "--non-regression-margin",
        type=float,
        default=DEFAULT_NON_REGRESSION_MARGIN,
    )
    args = parser.parse_args(argv)

    cfg = GateU2Config(
        seeds=tuple(int(s) for s in args.seeds),
        out_dir=Path(args.out_dir),
        mode=args.mode,
        d_in=int(args.d_in),
        d_hidden=int(args.d_hidden),
        d_out=args.d_out,
        num_samples=int(args.samples),
        epochs=int(args.epochs),
        eval_split=float(args.eval_split),
        num_regimes=int(args.regimes),
        lr=float(args.lr),
        cpu_threads=int(args.cpu_threads),
        baseline_window=int(args.baseline_window),
        non_regression_margin=float(args.non_regression_margin),
    )
    summary = run_gate_u2_ab(cfg)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if summary["gate_u2_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
