"""ULLA surprise change-point gate based on EMA mean/variance and CUSUM drift detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict


@dataclass
class GateConfig:
    """Configuration for the surprise change-point gate."""

    ema_decay: float = 0.95
    warmup_steps: int = 10
    z_threshold: float = 2.5
    cusum_drift: float = 0.5
    cusum_threshold: float = 4.0
    spike_suppress_z: float = 8.0
    sustained_spike_steps: int = 2
    cooldown_steps: int = 15
    min_std: float = 1e-3
    min_plasticity: float = 0.1
    boost_plasticity: float = 1.5


@dataclass
class GateOutput:
    """Result returned by a single gate observation."""

    z_score: float
    change_point: bool
    consolidate_memory: bool
    plasticity_scale: float
    ema_mean: float
    ema_std: float
    cusum: float


class SurpriseChangePointGate:
    """EMA/variance-based surprise change-point detector and plasticity modulator.

    Monitors a scalar surprise stream (e.g., batch cross-entropy loss or prediction
    error). Emits:
      - `change_point`: True when a sustained distribution shift or strong surprise
        jump is detected after warmup.
      - `consolidate_memory`: True on confirmed change points to trigger memory
        curvature consolidation before adapting to the new regime.
      - `plasticity_scale`: Modulates local learning step size (suppresses extreme
        single-step outlier spikes while allowing elevated plasticity on regime shifts).
    """

    def __init__(self, config: GateConfig | None = None) -> None:
        self.cfg = config or GateConfig()
        self.steps: int = 0
        self.ema_mean: float = 0.0
        self.ema_var: float = 1.0
        self.cusum: float = 0.0
        self.cooldown_remaining: int = 0
        self.change_points_detected: int = 0
        self.consecutive_pos_spikes: int = 0

    def reset(self) -> None:
        self.steps = 0
        self.ema_mean = 0.0
        self.ema_var = 1.0
        self.cusum = 0.0
        self.cooldown_remaining = 0
        self.change_points_detected = 0
        self.consecutive_pos_spikes = 0

    def observe(self, surprise: float) -> GateOutput:
        """Observe one scalar surprise value and return gate signals."""
        val = float(surprise)
        if not math.isfinite(val):
            return GateOutput(
                z_score=0.0,
                change_point=False,
                consolidate_memory=False,
                plasticity_scale=0.0,
                ema_mean=self.ema_mean,
                ema_std=math.sqrt(max(self.ema_var, self.cfg.min_std ** 2)),
                cusum=self.cusum,
            )

        self.steps += 1
        if self.steps == 1:
            self.ema_mean = val
            self.ema_var = self.cfg.min_std ** 2
            return GateOutput(
                z_score=0.0,
                change_point=False,
                consolidate_memory=False,
                plasticity_scale=1.0,
                ema_mean=self.ema_mean,
                ema_std=self.cfg.min_std,
                cusum=0.0,
            )

        std = max(math.sqrt(max(self.ema_var, 0.0)), self.cfg.min_std)
        z_score = (val - self.ema_mean) / std

        change_point = False
        consolidate = False
        plasticity = 1.0
        spike_suppressed = False

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        if self.steps > self.cfg.warmup_steps:
            if abs(z_score) >= self.cfg.spike_suppress_z:
                # Prioritize extreme outlier spike suppression:
                # single-step spikes (positive or negative) are suppressed and guarded
                # from polluting CUSUM/EMA; only sustained positive shifts confirm a regime change.
                if z_score > 0.0:
                    self.consecutive_pos_spikes += 1
                else:
                    self.consecutive_pos_spikes = 0

                if (
                    z_score > 0.0
                    and self.consecutive_pos_spikes >= max(2, self.cfg.sustained_spike_steps)
                    and self.cooldown_remaining == 0
                ):
                    change_point = True
                    consolidate = True
                    self.change_points_detected += 1
                    self.cusum = 0.0
                    self.consecutive_pos_spikes = 0
                    self.cooldown_remaining = self.cfg.cooldown_steps
                    plasticity = self.cfg.boost_plasticity
                else:
                    spike_suppressed = True
                    plasticity = self.cfg.min_plasticity
            else:
                self.consecutive_pos_spikes = 0
                # Update positive one-sided CUSUM for upward surprise shift
                self.cusum = max(0.0, self.cusum + z_score - self.cfg.cusum_drift)

                if self.cooldown_remaining == 0 and (
                    self.cusum >= self.cfg.cusum_threshold or z_score >= self.cfg.z_threshold * 1.5
                ):
                    change_point = True
                    consolidate = True
                    self.change_points_detected += 1
                    self.cusum = 0.0
                    self.cooldown_remaining = self.cfg.cooldown_steps
                    plasticity = self.cfg.boost_plasticity
                elif z_score > self.cfg.z_threshold:
                    # Moderate surprise: gentle plasticity modulation
                    plasticity = min(self.cfg.boost_plasticity, 1.0 + 0.1 * (z_score - self.cfg.z_threshold))

        # Update mean/variance: exact running average during warmup; skip on suppressed spikes
        if self.steps <= self.cfg.warmup_steps:
            alpha = 1.0 / float(self.steps)
            diff = val - self.ema_mean
            self.ema_mean = self.ema_mean + alpha * diff
            diff2 = val - self.ema_mean
            self.ema_var = ((self.steps - 1) * self.ema_var + diff * diff2) / float(self.steps)
        elif not spike_suppressed:
            decay = 0.5 if change_point else self.cfg.ema_decay
            diff = val - self.ema_mean
            self.ema_mean = decay * self.ema_mean + (1.0 - decay) * val
            self.ema_var = decay * self.ema_var + (1.0 - decay) * (diff * diff)

        return GateOutput(
            z_score=float(z_score),
            change_point=change_point,
            consolidate_memory=consolidate,
            plasticity_scale=float(plasticity),
            ema_mean=float(self.ema_mean),
            ema_std=float(max(math.sqrt(max(self.ema_var, 0.0)), self.cfg.min_std)),
            cusum=float(self.cusum),
        )

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "steps": self.steps,
            "ema_mean": self.ema_mean,
            "ema_var": self.ema_var,
            "cusum": self.cusum,
            "cooldown_remaining": self.cooldown_remaining,
            "change_points_detected": self.change_points_detected,
            "consecutive_pos_spikes": self.consecutive_pos_spikes,
        }

    def load_dict(self, state: Dict[str, float | int]) -> None:
        self.steps = int(state.get("steps", 0))
        self.ema_mean = float(state.get("ema_mean", 0.0))
        self.ema_var = float(state.get("ema_var", 1.0))
        self.cusum = float(state.get("cusum", 0.0))
        self.cooldown_remaining = int(state.get("cooldown_remaining", 0))
        self.change_points_detected = int(state.get("change_points_detected", 0))
        self.consecutive_pos_spikes = int(state.get("consecutive_pos_spikes", 0))
