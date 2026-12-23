"""Gate U-1: CPU-pinned ULLA local-learning sidecar for M2 telemetry imitation.

Design invariants:
- Strictly CPU-pinned (VRAM 0 MiB); rejects non-CPU devices and tensors.
- Public scalar signals only (d_in <= 64); zero prompt intervention.
- 2-layer Kolen-Pollack MLP (d_in -> d_hidden -> d_out) with block K-FAC +
  consolidated memory curvature and surprise change-point gating.
- Safe serialization exclusively via `ulla.serialization` (safetensors + JSON + SHA-256).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ulla.core import KolenPollackLinear, VariationalMDLRegularizer, is_finite_tensor
from ulla.curvature import BlockKFACMemoryCurvature, CurvatureConfig
from ulla.gate import GateConfig, GateOutput, SurpriseChangePointGate
from ulla.serialization import load_ulla_checkpoint, save_ulla_checkpoint

MAX_INPUT_DIM: int = 64
MAX_OUTPUT_DIM: int = 16
TARGET_STEP_LATENCY_MS: float = 5.0

FORBIDDEN_SIGNAL_TOKENS: Tuple[str, ...] = (
    "prompt",
    "system_prompt",
    "user_prompt",
    "instruction",
    "message",
    "chat_history",
    "conversation",
    "completion",
    "raw_text",
    "transcript",
    "token_id",
    "input_id",
    "attention_mask",
    "kv_cache",
    "hidden_state",
    "vocab_logit",
    "secret",
    "api_key",
    "password",
    "credential",
)

VALID_MODES: Tuple[str, ...] = ("regression", "classification", "ranking")
VALID_ACTIVATIONS: Tuple[str, ...] = ("tanh", "relu", "gelu", "silu")

_CPU_DEVICE = torch.device("cpu")


def _check_signal_name_allowed(name: str) -> None:
    """Reject empty names or names containing forbidden prompt/private tokens."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Signal name must be a non-empty string.")
    lowered = name.strip().lower()
    for token in FORBIDDEN_SIGNAL_TOKENS:
        if token in lowered:
            raise ValueError(
                f"Forbidden signal token '{token}' detected in signal key '{name}'. "
                "M2CPUSidecar accepts public scalar telemetry only (zero prompt intervention)."
            )


def _assert_cpu_device(device: Union[str, torch.device, int]) -> None:
    """Raise RuntimeError if device is not CPU."""
    if isinstance(device, int):
        raise RuntimeError(
            f"M2CPUSidecar is strictly CPU-pinned (VRAM 0 MiB); numeric GPU device {device} rejected."
        )
    dev = torch.device(device)
    if dev.type != "cpu":
        raise RuntimeError(
            f"M2CPUSidecar is strictly CPU-pinned (VRAM 0 MiB); non-CPU device '{dev}' rejected."
        )


def _assert_cpu_tensor(tensor: torch.Tensor, name: str = "tensor") -> None:
    """Raise RuntimeError if tensor is not on CPU."""
    if tensor.device.type != "cpu":
        raise RuntimeError(
            f"M2CPUSidecar is strictly CPU-pinned (VRAM 0 MiB); "
            f"{name} on device '{tensor.device}' rejected."
        )


@dataclass(frozen=True)
class PublicSignalSchema:
    """Validated schema of public scalar telemetry features (d_in <= 64)."""

    feature_names: Tuple[str, ...]
    schema_name: str = "m2_public_signals_v1"
    version: str = "1.0"

    def __post_init__(self) -> None:
        names = tuple(str(n).strip() for n in self.feature_names)
        object.__setattr__(self, "feature_names", names)
        if not names:
            raise ValueError("PublicSignalSchema requires at least 1 feature.")
        if len(names) > MAX_INPUT_DIM:
            raise ValueError(
                f"PublicSignalSchema input_dim={len(names)} exceeds MAX_INPUT_DIM={MAX_INPUT_DIM}."
            )
        seen = set()
        for name in names:
            _check_signal_name_allowed(name)
            if name in seen:
                raise ValueError(f"Duplicate feature name in PublicSignalSchema: '{name}'.")
            seen.add(name)

    @property
    def input_dim(self) -> int:
        return len(self.feature_names)

    def extract(
        self,
        signals: Mapping[str, Any],
        default: float = 0.0,
        strict: bool = False,
    ) -> torch.Tensor:
        """Extract an ordered CPU float32 feature vector from a public signal mapping."""
        if not isinstance(signals, Mapping):
            raise TypeError(f"Expected Mapping for public signals, got {type(signals).__name__}.")
        for key in signals.keys():
            _check_signal_name_allowed(str(key))
        if strict:
            expected = set(self.feature_names)
            provided = set(signals.keys())
            missing = expected - provided
            extra = provided - expected
            if missing:
                raise KeyError(f"Missing required public signals: {sorted(missing)}")
            if extra:
                raise KeyError(f"Unexpected signal keys in strict mode: {sorted(extra)}")

        values: List[float] = []
        for name in self.feature_names:
            raw = signals.get(name, default)
            if isinstance(raw, bool):
                values.append(1.0 if raw else 0.0)
            elif isinstance(raw, (int, float)):
                values.append(float(raw))
            elif isinstance(raw, torch.Tensor) and raw.numel() == 1:
                _assert_cpu_tensor(raw, name=f"signal[{name}]")
                values.append(float(raw.item()))
            else:
                raise TypeError(
                    f"Public signal '{name}' must be a numeric scalar, got {type(raw).__name__}."
                )
        return torch.tensor(values, dtype=torch.float32, device=_CPU_DEVICE)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "schema_name": self.schema_name,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PublicSignalSchema:
        return cls(
            feature_names=tuple(data["feature_names"]),
            schema_name=str(data.get("schema_name", "m2_public_signals_v1")),
            version=str(data.get("version", "1.0")),
        )

    @classmethod
    def default_m2_schema(cls, dim: int = 16) -> PublicSignalSchema:
        """Create a default public telemetry schema of size `dim <= 64`."""
        if dim < 1 or dim > MAX_INPUT_DIM:
            raise ValueError(f"dim must be in [1, {MAX_INPUT_DIM}], got {dim}.")
        base_names = (
            "pass_rate",
            "score_delta",
            "eval_loss",
            "latency_ms",
            "vram_ratio",
            "mdl_bits",
            "surprise_z",
            "candidate_rank",
            "candidate_margin",
            "step_progress",
            "retry_ratio",
            "timeout_ratio",
            "syntax_ok_rate",
            "test_coverage",
            "memory_pressure",
            "stability_index",
        )
        names: List[str] = []
        for idx in range(dim):
            if idx < len(base_names):
                names.append(base_names[idx])
            else:
                names.append(f"telemetry_scalar_{idx:02d}")
        return cls(feature_names=tuple(names))


def _default_gate_config() -> GateConfig:
    return GateConfig(z_threshold=3.0, cusum_threshold=6.0, cooldown_steps=25)


@dataclass
class M2SidecarConfig:
    """Configuration for M2CPUSidecar."""

    d_in: int = 16
    d_hidden: int = 64
    d_out: int = 1
    mode: str = "regression"
    activation: str = "tanh"
    lr: float = 2e-2
    weight_decay: float = 0.06
    mdl_beta: float = 1e-4
    mdl_prior_std: float = 0.5
    trace_decay_fast: float = 0.4
    trace_decay_slow: float = 0.8
    trace_mix: float = 0.25
    grad_clip_norm: float = 5.0
    block_size: int = 16
    inv_period: int = 10
    curv_update_period: int = 5
    damping: float = 0.35
    mem_strength: float = 0.05
    curvature_ema_decay: float = 0.95
    memory_decay: float = 0.9
    max_precond_scale: float = 3.0
    use_curvature: bool = True
    use_residual_skip: bool = True
    skip_lr_scale: float = 2.0
    skip_weight_decay: float = 0.12
    transition_lr_boost: float = 1.8
    transition_boost_steps: int = 12
    lr_decay_tau: float = 60.0
    use_normalizer: bool = True
    normalizer_clip: float = 10.0
    gate_config: GateConfig = field(default_factory=_default_gate_config)
    seed: int = 42
    cpu_threads: Optional[int] = None
    signal_schema: Optional[PublicSignalSchema] = None

    def __post_init__(self) -> None:
        self.d_in = int(self.d_in)
        self.d_hidden = int(self.d_hidden)
        self.d_out = int(self.d_out)
        self.curv_update_period = int(self.curv_update_period)
        self.use_residual_skip = bool(self.use_residual_skip)
        self.skip_lr_scale = float(self.skip_lr_scale)
        self.skip_weight_decay = float(self.skip_weight_decay)
        self.transition_lr_boost = float(self.transition_lr_boost)
        self.transition_boost_steps = int(self.transition_boost_steps)
        self.lr_decay_tau = float(self.lr_decay_tau)
        if self.signal_schema is not None:
            if not isinstance(self.signal_schema, PublicSignalSchema):
                raise TypeError("signal_schema must be a PublicSignalSchema instance.")
            if self.d_in != self.signal_schema.input_dim:
                raise ValueError(
                    f"d_in={self.d_in} does not match signal_schema.input_dim={self.signal_schema.input_dim}."
                )
        if self.d_in < 1 or self.d_in > MAX_INPUT_DIM:
            raise ValueError(f"d_in must be in [1, {MAX_INPUT_DIM}], got {self.d_in}.")
        if self.d_hidden < 1:
            raise ValueError(f"d_hidden must be >= 1, got {self.d_hidden}.")
        if self.d_out < 1 or self.d_out > MAX_OUTPUT_DIM:
            raise ValueError(f"d_out must be in [1, {MAX_OUTPUT_DIM}], got {self.d_out}.")
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{self.mode}'. Expected one of {VALID_MODES}.")
        if self.mode == "classification" and self.d_out < 2:
            raise ValueError("classification mode requires d_out >= 2.")
        if self.activation not in VALID_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{self.activation}'. Expected one of {VALID_ACTIVATIONS}."
            )
        if self.lr <= 0.0:
            raise ValueError(f"lr must be positive, got {self.lr}.")
        if self.block_size < 1 or self.inv_period < 1 or self.curv_update_period < 1:
            raise ValueError("block_size, inv_period, and curv_update_period must be >= 1.")
        if self.damping <= 0.0 or self.mem_strength < 0.0:
            raise ValueError("damping must be > 0 and mem_strength must be >= 0.")
        if self.skip_lr_scale < 0.0 or self.skip_weight_decay < 0.0:
            raise ValueError("skip_lr_scale and skip_weight_decay must be >= 0.")
        if self.transition_lr_boost <= 0.0 or self.transition_boost_steps < 0 or self.lr_decay_tau < 0.0:
            raise ValueError("Invalid transition boost or lr_decay_tau parameter.")
        if self.cpu_threads is not None and int(self.cpu_threads) < 1:
            raise ValueError("cpu_threads must be >= 1 when specified.")

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "d_in": self.d_in,
            "d_hidden": self.d_hidden,
            "d_out": self.d_out,
            "mode": self.mode,
            "activation": self.activation,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "mdl_beta": self.mdl_beta,
            "mdl_prior_std": self.mdl_prior_std,
            "trace_decay_fast": self.trace_decay_fast,
            "trace_decay_slow": self.trace_decay_slow,
            "trace_mix": self.trace_mix,
            "grad_clip_norm": self.grad_clip_norm,
            "block_size": self.block_size,
            "inv_period": self.inv_period,
            "curv_update_period": self.curv_update_period,
            "damping": self.damping,
            "mem_strength": self.mem_strength,
            "curvature_ema_decay": self.curvature_ema_decay,
            "memory_decay": self.memory_decay,
            "max_precond_scale": self.max_precond_scale,
            "use_curvature": self.use_curvature,
            "use_residual_skip": self.use_residual_skip,
            "skip_lr_scale": self.skip_lr_scale,
            "skip_weight_decay": self.skip_weight_decay,
            "transition_lr_boost": self.transition_lr_boost,
            "transition_boost_steps": self.transition_boost_steps,
            "lr_decay_tau": self.lr_decay_tau,
            "use_normalizer": self.use_normalizer,
            "normalizer_clip": self.normalizer_clip,
            "gate_config": asdict(self.gate_config),
            "seed": self.seed,
            "cpu_threads": self.cpu_threads,
            "signal_schema": self.signal_schema.to_dict() if self.signal_schema is not None else None,
        }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> M2SidecarConfig:
        raw = dict(data)
        gate_raw = raw.pop("gate_config", None)
        schema_raw = raw.pop("signal_schema", None)
        gate_cfg = GateConfig(**gate_raw) if isinstance(gate_raw, Mapping) else _default_gate_config()
        schema = PublicSignalSchema.from_dict(schema_raw) if isinstance(schema_raw, Mapping) else None
        defaults: Dict[str, Any] = {
            "curv_update_period": 5,
            "use_residual_skip": True,
            "skip_lr_scale": 2.0,
            "skip_weight_decay": 0.12,
            "transition_lr_boost": 1.8,
            "transition_boost_steps": 12,
            "lr_decay_tau": 60.0,
        }
        for key, val in defaults.items():
            raw.setdefault(key, val)
        return cls(gate_config=gate_cfg, signal_schema=schema, **raw)


@dataclass
class SidecarPrediction:
    """Prediction output returned by `M2CPUSidecar.predict`."""

    raw_output: torch.Tensor
    score: float
    probabilities: Optional[torch.Tensor] = None
    predicted_class: Optional[int] = None
    latency_ms: float = 0.0
    finite: bool = True


@dataclass
class SidecarStepResult:
    """Step diagnostics returned by `M2CPUSidecar.local_step`."""

    step: int
    loss: float
    updated: bool
    skipped_reason: Optional[str]
    latency_ms: float
    gate_output: Optional[GateOutput]
    change_point: bool
    consolidated: bool
    plasticity_scale: float
    symmetry_cos_l1: float
    symmetry_cos_l2: float
    update_norm_l1: float
    update_norm_l2: float


class RunningFeatureNormalizer:
    """Online Welford running mean/variance feature normalizer (CPU float32)."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        clip_value: float = 10.0,
    ) -> None:
        if dim < 1 or dim > MAX_INPUT_DIM:
            raise ValueError(f"Normalizer dim must be in [1, {MAX_INPUT_DIM}], got {dim}.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip_value = float(clip_value)
        self.count: int = 0
        self.mean = torch.zeros(self.dim, dtype=torch.float32, device=_CPU_DEVICE)
        self.m2 = torch.zeros(self.dim, dtype=torch.float32, device=_CPU_DEVICE)

    @torch.no_grad()
    def reset(self) -> None:
        self.count = 0
        self.mean.zero_()
        self.m2.zero_()

    @torch.no_grad()
    def _update_checked(self, x_2d: torch.Tensor) -> None:
        """Update running statistics assuming finite CPU float32 2D tensor `(B, dim)`."""
        batch_n = int(x_2d.shape[0])
        if batch_n == 0:
            return
        if batch_n == 1:
            row = x_2d[0]
            if self.count == 0:
                self.mean.copy_(row)
                self.m2.zero_()
                self.count = 1
            else:
                new_count = self.count + 1
                delta = row - self.mean
                self.mean.add_(delta, alpha=1.0 / float(new_count))
                self.m2.addcmul_(delta, row - self.mean)
                self.count = new_count
            return

        batch_mean = x_2d.mean(dim=0)
        batch_m2 = ((x_2d - batch_mean) ** 2).sum(dim=0)

        if self.count == 0:
            self.mean.copy_(batch_mean)
            self.m2.copy_(batch_m2)
            self.count = batch_n
        else:
            new_count = self.count + batch_n
            delta = batch_mean - self.mean
            self.mean.add_(delta, alpha=float(batch_n) / float(new_count))
            self.m2.add_(batch_m2).addcmul_(
                delta, delta, value=float(self.count * batch_n) / float(new_count)
            )
            self.count = new_count

    @torch.no_grad()
    def _normalize_checked(self, x_2d: torch.Tensor, update_stats: bool = False) -> torch.Tensor:
        """Fast-path normalize assuming finite CPU float32 2D tensor `(B, dim)`."""
        if update_stats:
            self._update_checked(x_2d)
        if self.count >= 2:
            inv_std = torch.rsqrt((self.m2 / float(self.count - 1)).clamp_min_(0.0).add_(self.eps))
            out = (x_2d - self.mean).mul_(inv_std)
            if self.clip_value > 0.0:
                out.clamp_(-self.clip_value, self.clip_value)
            return out
        if self.count == 1:
            out = x_2d - self.mean
            if self.clip_value > 0.0:
                out.clamp_(-self.clip_value, self.clip_value)
            return out
        if self.clip_value > 0.0:
            return x_2d.clamp(-self.clip_value, self.clip_value)
        return x_2d

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> bool:
        """Update running statistics with a batch `(B, dim)` or vector `(dim,)`."""
        _assert_cpu_tensor(x, name="normalizer_input")
        x_f = x.detach()
        if x_f.dtype != torch.float32:
            x_f = x_f.to(dtype=torch.float32)
        x_2d = x_f.reshape(-1, self.dim)
        if x_2d.shape[0] == 0 or not is_finite_tensor(x_2d):
            return False
        self._update_checked(x_2d)
        return True

    @torch.no_grad()
    def normalize(self, x: torch.Tensor, update_stats: bool = False) -> torch.Tensor:
        """Normalize input tensor on CPU with outlier clipping."""
        _assert_cpu_tensor(x, name="normalizer_input")
        x_f = x.detach()
        if x_f.dtype != torch.float32:
            x_f = x_f.to(dtype=torch.float32)
        orig_shape = x_f.shape
        x_2d = x_f.reshape(-1, self.dim)
        if update_stats and x_2d.shape[0] > 0 and is_finite_tensor(x_2d):
            self._update_checked(x_2d)
        out = self._normalize_checked(x_2d, update_stats=False)
        return out.reshape(orig_shape)

    def export_tensors(self, prefix: str = "normalizer") -> Dict[str, torch.Tensor]:
        return {
            f"{prefix}.mean": self.mean.detach().cpu().clone(),
            f"{prefix}.m2": self.m2.detach().cpu().clone(),
        }

    def load_tensors(self, tensors: Mapping[str, torch.Tensor], prefix: str = "normalizer") -> None:
        mk = f"{prefix}.mean"
        vk = f"{prefix}.m2"
        if mk in tensors:
            self.mean = tensors[mk].detach().to(device=_CPU_DEVICE, dtype=torch.float32).clone()
        if vk in tensors:
            self.m2 = tensors[vk].detach().to(device=_CPU_DEVICE, dtype=torch.float32).clone()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "eps": self.eps,
            "clip_value": self.clip_value,
            "count": self.count,
        }

    def load_dict(self, state: Mapping[str, Any]) -> None:
        self.count = int(state.get("count", 0))
        self.eps = float(state.get("eps", self.eps))
        self.clip_value = float(state.get("clip_value", self.clip_value))


class M2CPUSidecar(nn.Module):
    """CPU-pinned 2-layer KP-MLP sidecar with block K-FAC memory curvature and surprise gating."""

    def __init__(self, config: Optional[M2SidecarConfig] = None) -> None:
        super().__init__()
        self.cfg = config or M2SidecarConfig()
        if self.cfg.cpu_threads is not None:
            torch.set_num_threads(int(self.cfg.cpu_threads))

        self._init_seed(self.cfg.seed)

        self.layer1 = KolenPollackLinear(
            self.cfg.d_in,
            self.cfg.d_hidden,
            bias=True,
            device=_CPU_DEVICE,
            dtype=torch.float32,
            trace_decay_fast=self.cfg.trace_decay_fast,
            trace_decay_slow=self.cfg.trace_decay_slow,
            trace_mix=self.cfg.trace_mix,
        )
        self.layer2 = KolenPollackLinear(
            self.cfg.d_hidden,
            self.cfg.d_out,
            bias=True,
            device=_CPU_DEVICE,
            dtype=torch.float32,
            trace_decay_fast=self.cfg.trace_decay_fast,
            trace_decay_slow=self.cfg.trace_decay_slow,
            trace_mix=self.cfg.trace_mix,
        )
        if self.cfg.use_residual_skip:
            self.skip_weight: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((self.cfg.d_out, self.cfg.d_in), dtype=torch.float32, device=_CPU_DEVICE),
                requires_grad=False,
            )
        else:
            self.register_parameter("skip_weight", None)

        curv_cfg = CurvatureConfig(
            block_size=self.cfg.block_size,
            ema_decay=self.cfg.curvature_ema_decay,
            damping=self.cfg.damping,
            mem_strength=self.cfg.mem_strength,
            memory_decay=self.cfg.memory_decay,
            max_precond_scale=self.cfg.max_precond_scale,
            inv_period=self.cfg.inv_period,
        )
        self.curv1 = BlockKFACMemoryCurvature(curv_cfg)
        self.curv2 = BlockKFACMemoryCurvature(
            CurvatureConfig(
                block_size=self.cfg.block_size,
                ema_decay=self.cfg.curvature_ema_decay,
                damping=self.cfg.damping,
                mem_strength=self.cfg.mem_strength,
                memory_decay=self.cfg.memory_decay,
                max_precond_scale=self.cfg.max_precond_scale,
                inv_period=self.cfg.inv_period,
            )
        )
        self.mdl = VariationalMDLRegularizer(
            beta=self.cfg.mdl_beta,
            prior_std=self.cfg.mdl_prior_std,
        )
        self.gate = SurpriseChangePointGate(self.cfg.gate_config)
        self.normalizer = RunningFeatureNormalizer(
            dim=self.cfg.d_in,
            clip_value=self.cfg.normalizer_clip,
        )

        self.step_count: int = 0
        self.skipped_steps: int = 0
        self.consolidations: int = 0
        self.last_loss: float = 0.0
        self._latency_ema_ms: float = 0.0
        self._last_latency_ms: float = 0.0
        self._regime_step: int = 0
        self._boost_steps_remaining: int = 0

    @staticmethod
    def _init_seed(seed: int) -> None:
        torch.manual_seed(int(seed))

    # --- Strict CPU pinning overrides ---

    def to(self, *args: Any, **kwargs: Any) -> M2CPUSidecar:
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            _assert_cpu_device(device)
        return super().to(device=_CPU_DEVICE, dtype=dtype, non_blocking=non_blocking)

    def cuda(self, device: Optional[Union[int, torch.device]] = None) -> M2CPUSidecar:
        raise RuntimeError("M2CPUSidecar is strictly CPU-pinned (VRAM 0 MiB); .cuda() is forbidden.")

    def xpu(self, device: Optional[Union[int, torch.device]] = None) -> M2CPUSidecar:
        raise RuntimeError("M2CPUSidecar is strictly CPU-pinned (VRAM 0 MiB); .xpu() is forbidden.")

    def mps(self) -> M2CPUSidecar:
        raise RuntimeError("M2CPUSidecar is strictly CPU-pinned (VRAM 0 MiB); .mps() is forbidden.")

    # --- Activation helpers ---

    def _activate(self, z: torch.Tensor) -> torch.Tensor:
        act = self.cfg.activation
        if act == "tanh":
            return torch.tanh(z)
        if act == "relu":
            return F.relu(z)
        if act == "silu":
            return F.silu(z)
        if act == "gelu":
            return F.gelu(z)
        raise ValueError(f"Unsupported activation: {act}")

    def _activate_deriv(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        act = self.cfg.activation
        if act == "tanh":
            return 1.0 - h * h
        if act == "relu":
            return (z > 0.0).to(z.dtype)
        if act == "silu":
            sig = torch.sigmoid(z)
            return sig * (1.0 + z * (1.0 - sig))
        if act == "gelu":
            inv_sqrt2 = 0.7071067811865475
            inv_sqrt2pi = 0.3989422804014327
            cdf = 0.5 * (1.0 + torch.erf(z * inv_sqrt2))
            pdf = inv_sqrt2pi * torch.exp(-0.5 * z * z)
            return cdf + z * pdf
        raise ValueError(f"Unsupported activation: {act}")

    # --- Input / target marshalling ---

    def _prepare_features(
        self,
        features: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]], Mapping[str, Any]],
    ) -> torch.Tensor:
        if isinstance(features, Mapping):
            if self.cfg.signal_schema is None:
                raise ValueError(
                    "Mapping input requires `M2SidecarConfig.signal_schema` to be configured."
                )
            vec = self.cfg.signal_schema.extract(features)
            return vec.unsqueeze(0)
        if isinstance(features, torch.Tensor):
            _assert_cpu_tensor(features, name="features")
            t = features.detach()
            if t.dtype != torch.float32:
                t = t.to(dtype=torch.float32)
        else:
            t = torch.as_tensor(features, dtype=torch.float32, device=_CPU_DEVICE)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        elif t.ndim != 2:
            raise ValueError(f"Expected 1D or 2D features tensor, got shape {tuple(t.shape)}.")
        if t.shape[-1] != self.cfg.d_in:
            raise ValueError(
                f"Expected feature dim {self.cfg.d_in}, got {t.shape[-1]}."
            )
        return t

    def _forward_raw(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z1 = self.layer1(x)
        h1 = self._activate(z1)
        out = self.layer2(h1)
        if self.skip_weight is not None:
            out = out + F.linear(x, self.skip_weight)
        return z1, h1, out

    @torch.inference_mode()
    def predict(
        self,
        features: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]], Mapping[str, Any]],
    ) -> SidecarPrediction:
        """Run CPU-only forward prediction without modifying runtime state."""
        t0 = time.perf_counter()
        x_raw = self._prepare_features(features)
        if not is_finite_tensor(x_raw):
            latency_ms = (time.perf_counter() - t0) * 1000.0
            zeros = torch.zeros((x_raw.shape[0], self.cfg.d_out), dtype=torch.float32, device=_CPU_DEVICE)
            return SidecarPrediction(
                raw_output=zeros,
                score=0.0,
                probabilities=None,
                predicted_class=None,
                latency_ms=latency_ms,
                finite=False,
            )

        x = self.normalizer._normalize_checked(x_raw, update_stats=False) if self.cfg.use_normalizer else x_raw
        _, _, out = self._forward_raw(x)
        finite = is_finite_tensor(out)

        probs: Optional[torch.Tensor] = None
        pred_cls: Optional[int] = None
        if self.cfg.mode == "classification":
            probs = torch.softmax(out, dim=-1)
            pred_cls = int(torch.argmax(probs[0], dim=-1).item())
            score = float(probs[0, pred_cls].item())
        else:
            score = float(out[0, 0].item()) if finite else 0.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SidecarPrediction(
            raw_output=out.clone(),
            score=score,
            probabilities=probs,
            predicted_class=pred_cls,
            latency_ms=latency_ms,
            finite=finite,
        )

    @torch.inference_mode()
    def score_candidates(
        self,
        candidates: Union[
            torch.Tensor,
            Sequence[Sequence[float]],
            Sequence[Mapping[str, Any]],
        ],
        class_index: Optional[int] = None,
    ) -> torch.Tensor:
        """Score a batch of M2 candidates on CPU and return a 1D float32 score tensor."""
        if isinstance(candidates, torch.Tensor):
            x_raw = self._prepare_features(candidates)
        elif isinstance(candidates, Sequence) and len(candidates) > 0 and isinstance(candidates[0], Mapping):
            if self.cfg.signal_schema is None:
                raise ValueError(
                    "Mapping candidates require `M2SidecarConfig.signal_schema` to be configured."
                )
            rows = [self.cfg.signal_schema.extract(item) for item in candidates]
            x_raw = torch.stack(rows, dim=0)
        else:
            x_raw = self._prepare_features(candidates)

        finite_rows = torch.isfinite(x_raw).all(dim=-1)
        safe_x = torch.where(torch.isfinite(x_raw), x_raw, torch.zeros_like(x_raw))
        x = self.normalizer.normalize(safe_x, update_stats=False) if self.cfg.use_normalizer else safe_x
        _, _, out = self._forward_raw(x)

        if self.cfg.mode == "classification":
            probs = torch.softmax(out, dim=-1)
            if class_index is not None:
                scores = probs[:, int(class_index)]
            elif self.cfg.d_out == 2:
                scores = probs[:, 1]
            else:
                scores = probs.max(dim=-1).values
        else:
            scores = out[:, 0] if self.cfg.d_out == 1 else out.mean(dim=-1)

        scores = torch.where(finite_rows & torch.isfinite(scores), scores, torch.zeros_like(scores))
        return scores.clone()

    def _compute_loss_and_output_error(
        self,
        x: torch.Tensor,
        target: Any,
        pair_x: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], float]:
        """Forward pass and exact local output error without autograd."""
        mode = self.cfg.mode

        if mode == "regression":
            t = (
                target.detach().to(dtype=torch.float32)
                if isinstance(target, torch.Tensor)
                else torch.as_tensor(target, dtype=torch.float32, device=_CPU_DEVICE)
            )
            _assert_cpu_tensor(t, name="target")
            t = t.reshape(x.shape[0], self.cfg.d_out)
            if not is_finite_tensor(t):
                return None, None, None, None, float("nan")
            z1, h1, out = self._forward_raw(x)
            err2 = out - t
            loss = float(0.5 * (err2 * err2).mean().item())
            return x, z1, h1, err2, loss

        if mode == "classification":
            # Fast single-pass path for batch=1 with Python int class label
            if x.shape[0] == 1 and isinstance(target, int) and not isinstance(target, bool):
                if target < 0 or target >= self.cfg.d_out:
                    return None, None, None, None, float("nan")
                z1, h1, logits = self._forward_raw(x)
                log_probs = F.log_softmax(logits, dim=-1)
                loss = float(-log_probs[0, target].item())
                err2 = torch.exp(log_probs)
                err2[0, target] -= 1.0
                return x, z1, h1, err2, loss

            if isinstance(target, torch.Tensor):
                _assert_cpu_tensor(target, name="target")
                t_raw = target.detach()
            else:
                t_raw = torch.as_tensor(target, device=_CPU_DEVICE)

            z1, h1, logits = self._forward_raw(x)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)

            if t_raw.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                idx = t_raw.to(dtype=torch.long).reshape(-1)
                if idx.shape[0] != x.shape[0]:
                    raise ValueError(f"Expected {x.shape[0]} class targets, got {idx.shape[0]}.")
                if bool(((idx < 0) | (idx >= self.cfg.d_out)).any().item()):
                    return None, None, None, None, float("nan")
                loss = float(-log_probs[torch.arange(idx.shape[0]), idx].mean().item())
                err2 = probs
                err2[torch.arange(idx.shape[0]), idx] -= 1.0
            else:
                t_float = t_raw.to(dtype=torch.float32).reshape(x.shape[0], self.cfg.d_out)
                if not is_finite_tensor(t_float):
                    return None, None, None, None, float("nan")
                loss = float(-(t_float * log_probs).sum(dim=-1).mean().item())
                err2 = probs - t_float
            return x, z1, h1, err2, loss

        # mode == "ranking"
        t = (
            target.detach().to(dtype=torch.float32)
            if isinstance(target, torch.Tensor)
            else torch.as_tensor(target, dtype=torch.float32, device=_CPU_DEVICE)
        )
        _assert_cpu_tensor(t, name="target")
        if not is_finite_tensor(t):
            return None, None, None, None, float("nan")

        if pair_x is not None:
            if pair_x.shape != x.shape:
                raise ValueError(f"pair_features shape {tuple(pair_x.shape)} != features shape {tuple(x.shape)}.")
            x_cat = torch.cat([x, pair_x], dim=0)
            z1, h1, out_cat = self._forward_raw(x_cat)
            bsz = x.shape[0]
            s_pos = out_cat[:bsz, 0]
            s_neg = out_cat[bsz:, 0]
            y_raw = t.reshape(bsz)
            # Map {0, 1} or {-1, +1} to sign in {-1, +1}
            y_sign = torch.where(y_raw > 0.0, torch.ones_like(y_raw), -torch.ones_like(y_raw))
            margin = s_pos - s_neg
            loss = float(F.softplus(-y_sign * margin).mean().item())
            d_pos = -y_sign * torch.sigmoid(-y_sign * margin)
            err2 = torch.zeros_like(out_cat)
            err2[:bsz, 0] = d_pos
            err2[bsz:, 0] = -d_pos
            return x_cat, z1, h1, err2, loss

        # Pointwise/batch ranking fallback when pair_features is omitted
        z1, h1, out = self._forward_raw(x)
        y_vec = t.reshape(x.shape[0], -1)
        if x.shape[0] >= 2 and y_vec.shape[1] == 1:
            scores = out[:, 0]
            rel = y_vec[:, 0]
            diff_y = rel.unsqueeze(1) - rel.unsqueeze(0)
            mask = diff_y > 0.0
            if bool(mask.any().item()):
                diff_s = scores.unsqueeze(1) - scores.unsqueeze(0)
                pair_losses = F.softplus(-diff_s[mask])
                loss = float(pair_losses.mean().item())
                sig = torch.sigmoid(-diff_s) * mask.to(dtype=torch.float32)
                n_pairs = float(mask.sum().item())
                grad_s = (-sig.sum(dim=1) + sig.sum(dim=0)) / max(n_pairs, 1.0)
                err2 = torch.zeros_like(out)
                err2[:, 0] = grad_s
                return x, z1, h1, err2, loss

        y_fit = y_vec.expand(x.shape[0], self.cfg.d_out)
        err2 = out - y_fit
        loss = float(0.5 * (err2 * err2).mean().item())
        return x, z1, h1, err2, loss

    @staticmethod
    @torch.no_grad()
    def _apply_cached_precond(
        curv: BlockKFACMemoryCurvature,
        grad_w: torch.Tensor,
        allow_recompute: bool,
    ) -> torch.Tensor:
        """Apply K-FAC preconditioning without redundant inverse recomputations on skipped steps."""
        if allow_recompute or curv.g_inv is None or curv.a_inv is None or curv._inv_dirty:
            return curv.precondition_grad(grad_w)

        g_inv = curv.g_inv
        a_inv = curv.a_inv
        b = curv.cfg.block_size
        gw = grad_w if grad_w.dtype == torch.float32 else grad_w.float()
        out_dim, in_dim = gw.shape

        n_out_blk = g_inv.shape[0]
        padded_out = n_out_blk * b
        if padded_out == out_dim:
            m_l = gw
        else:
            m_l = torch.zeros((padded_out, in_dim), device=gw.device, dtype=gw.dtype)
            m_l[:out_dim] = gw
        y = torch.bmm(g_inv, m_l.reshape(n_out_blk, b, in_dim)).reshape(padded_out, in_dim)[:out_dim]

        n_in_blk = a_inv.shape[0]
        padded_in = n_in_blk * b
        if padded_in == in_dim:
            m_r = y
        else:
            m_r = torch.zeros((out_dim, padded_in), device=gw.device, dtype=gw.dtype)
            m_r[:, :in_dim] = y
        m_r_blk = m_r.reshape(out_dim, n_in_blk, b).permute(1, 0, 2)
        pre = torch.bmm(m_r_blk, a_inv).permute(1, 0, 2).reshape(out_dim, padded_in)[:, :in_dim]

        if not torch.isfinite(pre).all():
            return grad_w

        raw_norm = torch.linalg.vector_norm(gw)
        pre_norm = torch.linalg.vector_norm(pre)
        max_norm = raw_norm * curv.cfg.max_precond_scale + 1e-8
        scale = torch.clamp(max_norm / pre_norm.clamp_min(1e-12), max=1.0)
        pre.mul_(scale)
        return pre if grad_w.dtype == torch.float32 else pre.to(grad_w.dtype)

    @torch.no_grad()
    def _fast_kp_step(
        self,
        layer: KolenPollackLinear,
        post_error: torch.Tensor,
        pre_act: torch.Tensor,
        eff_lr: float,
        weight_decay: float,
        preconditioned_grad_w: Optional[torch.Tensor] = None,
        memory_penalty_grad_w: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float]:
        """In-place Kolen-Pollack update mathematically equivalent to `KolenPollackLinear.kp_step`."""
        single_row = post_error.shape[0] == 1 and pre_act.shape[0] == 1
        if preconditioned_grad_w is None:
            if single_row:
                eff_grad_w = torch.outer(post_error[0], pre_act[0])
                grad_b = post_error[0] if layer.bias is not None else None
            else:
                eff_grad_w, grad_b = layer.compute_local_grad(post_error, pre_act=pre_act)
        else:
            eff_grad_w = preconditioned_grad_w
            if layer.bias is not None:
                grad_b = (
                    post_error[0]
                    if single_row
                    else post_error.reshape(-1, layer.out_features).mean(dim=0)
                )
            else:
                grad_b = None

        wt = layer.weight_trace
        wt._ensure_buffers(eff_grad_w)
        assert wt.fast_trace is not None and wt.slow_trace is not None
        wt.fast_trace.mul_(wt.decay_fast).add_(eff_grad_w, alpha=1.0 - wt.decay_fast)
        wt.slow_trace.mul_(wt.decay_slow).add_(eff_grad_w, alpha=1.0 - wt.decay_slow)
        eff_grad_w = torch.lerp(wt.fast_trace, wt.slow_trace, wt.slow_mix)

        if grad_b is not None:
            bt = layer.bias_trace
            bt._ensure_buffers(grad_b)
            assert bt.fast_trace is not None and bt.slow_trace is not None
            bt.fast_trace.mul_(bt.decay_fast).add_(grad_b, alpha=1.0 - bt.decay_fast)
            bt.slow_trace.mul_(bt.decay_slow).add_(grad_b, alpha=1.0 - bt.decay_slow)
            grad_b = torch.lerp(bt.fast_trace, bt.slow_trace, bt.slow_mix)

        mdl_coeff = self.mdl.beta / self.mdl._prior_var
        if mdl_coeff != 0.0:
            eff_grad_w.add_(layer.weight.data, alpha=mdl_coeff)

        if memory_penalty_grad_w is not None:
            eff_grad_w.add_(memory_penalty_grad_w)

        grad_clip = self.cfg.grad_clip_norm
        w_norm = float(torch.linalg.vector_norm(eff_grad_w).item())
        if not math.isfinite(w_norm):
            eff_grad_w.zero_()
            w_norm = 0.0
        elif grad_clip > 0.0 and w_norm > grad_clip:
            scale = grad_clip / (w_norm + 1e-8)
            eff_grad_w.mul_(scale)
            w_norm *= scale

        decay_factor = max(0.0, 1.0 - eff_lr * weight_decay)
        layer.weight.data.mul_(decay_factor).add_(eff_grad_w, alpha=-eff_lr)
        layer.feedback_weight.data.mul_(decay_factor).add_(eff_grad_w, alpha=-eff_lr)

        if layer.bias is not None and grad_b is not None:
            b_norm = float(torch.linalg.vector_norm(grad_b).item())
            if not math.isfinite(b_norm):
                grad_b.zero_()
            elif grad_clip > 0.0 and b_norm > grad_clip:
                grad_b.mul_(grad_clip / (b_norm + 1e-8))
            layer.bias.data.add_(grad_b, alpha=-eff_lr)

        return w_norm, layer.symmetry_cosine()

    @torch.no_grad()
    def local_step(
        self,
        features: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]], Mapping[str, Any]],
        target: Any,
        pair_features: Optional[
            Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]], Mapping[str, Any]]
        ] = None,
    ) -> SidecarStepResult:
        """Execute one local KP + block K-FAC + surprise-gate update step on CPU."""
        t0 = time.perf_counter()
        x_raw = self._prepare_features(features)
        pair_raw = self._prepare_features(pair_features) if pair_features is not None else None

        if not is_finite_tensor(x_raw) or (pair_raw is not None and not is_finite_tensor(pair_raw)):
            return self._skip_result(t0, "non_finite_features")

        if isinstance(target, torch.Tensor):
            _assert_cpu_tensor(target, name="target")
            if target.is_floating_point() and not is_finite_tensor(target):
                return self._skip_result(t0, "non_finite_target")
        elif isinstance(target, float) and not math.isfinite(target):
            return self._skip_result(t0, "non_finite_target")

        if self.cfg.use_normalizer:
            if pair_raw is not None:
                cat_raw = torch.cat([x_raw, pair_raw], dim=0)
                cat_norm = self.normalizer._normalize_checked(cat_raw, update_stats=True)
                x = cat_norm[: x_raw.shape[0]]
                pair_x: Optional[torch.Tensor] = cat_norm[x_raw.shape[0] :]
            else:
                x = self.normalizer._normalize_checked(x_raw, update_stats=True)
                pair_x = None
        else:
            x = x_raw
            pair_x = pair_raw

        x_eff, z1, h1, err2, loss = self._compute_loss_and_output_error(x, target, pair_x=pair_x)
        if x_eff is None or z1 is None or h1 is None or err2 is None or not math.isfinite(loss):
            return self._skip_result(t0, "non_finite_target_or_loss")
        if not is_finite_tensor(err2):
            return self._skip_result(t0, "non_finite_error")

        gate_out = self.gate.observe(loss)
        consolidated = False
        if gate_out.consolidate_memory:
            self.consolidate_memory()
            consolidated = True

        if gate_out.change_point:
            self.layer1.weight_trace.reset()
            self.layer1.bias_trace.reset()
            self.layer2.weight_trace.reset()
            self.layer2.bias_trace.reset()
            self._boost_steps_remaining = self.cfg.transition_boost_steps
            self._regime_step = 0

        plasticity_scale = float(gate_out.plasticity_scale)
        if plasticity_scale <= 0.0:
            return self._skip_result(t0, "zero_plasticity", loss=loss, gate_out=gate_out)

        # Effective learning rate with intra-regime decay and transition boost
        lr_scale = plasticity_scale
        if self.cfg.lr_decay_tau > 0.0:
            lr_scale /= math.sqrt(1.0 + float(self._regime_step) / self.cfg.lr_decay_tau)
        if self._boost_steps_remaining > 0:
            lr_scale *= self.cfg.transition_lr_boost
            self._boost_steps_remaining -= 1
        eff_lr = self.cfg.lr * lr_scale

        # Local feedback error propagation via Kolen-Pollack matrix B (no autograd)
        err1 = self.layer2.propagate_error(err2) * self._activate_deriv(z1, h1)
        if not is_finite_tensor(err1):
            return self._skip_result(t0, "non_finite_hidden_error", loss=loss, gate_out=gate_out)

        pre_w1: Optional[torch.Tensor] = None
        mem_w1: Optional[torch.Tensor] = None
        pre_w2: Optional[torch.Tensor] = None
        mem_w2: Optional[torch.Tensor] = None

        single_row = x_eff.shape[0] == 1
        if self.cfg.use_curvature:
            period = self.cfg.curv_update_period
            update_c1 = (self.step_count == 0) or (self.step_count % period == 0)
            update_c2 = (self.step_count == 0) or (self.step_count % period == (period // 2))
            if update_c2:
                self.curv2.update(h1, err2)
            if update_c1:
                self.curv1.update(x_eff, err1)

            if single_row:
                grad_w2 = torch.outer(err2[0], h1[0])
                grad_w1 = torch.outer(err1[0], x_eff[0])
            else:
                grad_w2, _ = self.layer2.compute_local_grad(err2, pre_act=h1)
                grad_w1, _ = self.layer1.compute_local_grad(err1, pre_act=x_eff)

            pre_w2 = self._apply_cached_precond(self.curv2, grad_w2, allow_recompute=update_c2)
            pre_w1 = self._apply_cached_precond(self.curv1, grad_w1, allow_recompute=update_c1)
            if self.curv2.anchor_weight is not None:
                mem_w2 = self.curv2.memory_penalty_grad(self.layer2.weight.data)
            if self.curv1.anchor_weight is not None:
                mem_w1 = self.curv1.memory_penalty_grad(self.layer1.weight.data)

        norm2, cos2 = self._fast_kp_step(
            layer=self.layer2,
            post_error=err2,
            pre_act=h1,
            eff_lr=eff_lr,
            weight_decay=self.cfg.weight_decay,
            preconditioned_grad_w=pre_w2,
            memory_penalty_grad_w=mem_w2,
        )
        norm1, cos1 = self._fast_kp_step(
            layer=self.layer1,
            post_error=err1,
            pre_act=x_eff,
            eff_lr=eff_lr,
            weight_decay=self.cfg.weight_decay,
            preconditioned_grad_w=pre_w1,
            memory_penalty_grad_w=mem_w1,
        )

        # Direct linear residual update via local normalized delta rule
        if self.skip_weight is not None and self.cfg.skip_lr_scale > 0.0:
            if single_row:
                grad_skip = torch.outer(err2[0], x_eff[0])
                x_energy = float(torch.dot(x_eff[0], x_eff[0]).item())
            else:
                grad_skip = (err2.T @ x_eff) / float(x_eff.shape[0])
                x_energy = float((x_eff * x_eff).sum(dim=-1).mean().item())
            norm_denom = 1.0 + 0.5 * math.sqrt(max(x_energy, 0.0))
            grad_skip.div_(norm_denom)
            if self.cfg.grad_clip_norm > 0.0:
                s_norm = float(torch.linalg.vector_norm(grad_skip).item())
                if not math.isfinite(s_norm):
                    grad_skip.zero_()
                elif s_norm > self.cfg.grad_clip_norm:
                    grad_skip.mul_(self.cfg.grad_clip_norm / (s_norm + 1e-8))
            skip_lr = eff_lr * self.cfg.skip_lr_scale
            skip_decay = max(0.0, 1.0 - skip_lr * self.cfg.skip_weight_decay)
            self.skip_weight.data.mul_(skip_decay).add_(grad_skip, alpha=-skip_lr)

        self.step_count += 1
        self._regime_step += 1
        self.last_loss = loss
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._record_latency(latency_ms)

        return SidecarStepResult(
            step=self.step_count,
            loss=loss,
            updated=True,
            skipped_reason=None,
            latency_ms=latency_ms,
            gate_output=gate_out,
            change_point=gate_out.change_point,
            consolidated=consolidated,
            plasticity_scale=plasticity_scale,
            symmetry_cos_l1=cos1,
            symmetry_cos_l2=cos2,
            update_norm_l1=norm1,
            update_norm_l2=norm2,
        )

    def _skip_result(
        self,
        t0: float,
        reason: str,
        loss: float = float("nan"),
        gate_out: Optional[GateOutput] = None,
    ) -> SidecarStepResult:
        self.skipped_steps += 1
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._record_latency(latency_ms)
        return SidecarStepResult(
            step=self.step_count,
            loss=loss,
            updated=False,
            skipped_reason=reason,
            latency_ms=latency_ms,
            gate_output=gate_out,
            change_point=False,
            consolidated=False,
            plasticity_scale=0.0,
            symmetry_cos_l1=self.layer1.symmetry_cosine(),
            symmetry_cos_l2=self.layer2.symmetry_cosine(),
            update_norm_l1=0.0,
            update_norm_l2=0.0,
        )

    def _record_latency(self, latency_ms: float) -> None:
        self._last_latency_ms = latency_ms
        if self._latency_ema_ms == 0.0:
            self._latency_ema_ms = latency_ms
        else:
            self._latency_ema_ms = 0.9 * self._latency_ema_ms + 0.1 * latency_ms

    @torch.no_grad()
    def consolidate_memory(self) -> int:
        """Consolidate current block K-FAC curvature into persistent memory curvature."""
        self.curv1.consolidate_memory(self.layer1.weight.data)
        self.curv2.consolidate_memory(self.layer2.weight.data)
        self.consolidations += 1
        return self.consolidations

    @torch.no_grad()
    def reset_runtime_state(self) -> None:
        """Reset transient runtime state (traces, gate, curvature, normalizer, counters)."""
        self.layer1.weight_trace.reset()
        self.layer1.bias_trace.reset()
        self.layer2.weight_trace.reset()
        self.layer2.bias_trace.reset()
        self.curv1.reset()
        self.curv2.reset()
        self.gate.reset()
        self.normalizer.reset()
        self.step_count = 0
        self.skipped_steps = 0
        self.consolidations = 0
        self.last_loss = 0.0
        self._latency_ema_ms = 0.0
        self._last_latency_ms = 0.0
        self._regime_step = 0
        self._boost_steps_remaining = 0

    # --- Safe serialization via ulla.serialization only ---

    @staticmethod
    def _export_curvature_tensors(
        curv: BlockKFACMemoryCurvature, prefix: str
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for attr in ("a_curr", "g_curr", "a_mem", "g_mem", "anchor_weight"):
            val = getattr(curv, attr)
            if isinstance(val, torch.Tensor):
                out[f"{prefix}.{attr}"] = val.detach().cpu().clone()
        return out

    @staticmethod
    def _load_curvature_tensors(
        curv: BlockKFACMemoryCurvature,
        tensors: Mapping[str, torch.Tensor],
        prefix: str,
        state: Mapping[str, Any],
    ) -> None:
        curv.reset()
        for attr in ("a_curr", "g_curr", "a_mem", "g_mem", "anchor_weight"):
            key = f"{prefix}.{attr}"
            if key in tensors:
                setattr(curv, attr, tensors[key].detach().to(device=_CPU_DEVICE, dtype=torch.float32).clone())
        curv.steps = int(state.get("steps", 0))
        curv.consolidations = int(state.get("consolidations", 0))
        curv.inv_recomputations = int(state.get("inv_recomputations", 0))
        curv.invalidate_inv_cache()

    def save_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save sidecar weights and runtime state using safetensors + JSON + SHA-256."""
        tensors: Dict[str, torch.Tensor] = {}
        for key, val in self.state_dict().items():
            if isinstance(val, torch.Tensor):
                tensors[f"model.{key}"] = val.detach().cpu().clone()
        tensors.update(self.layer1.weight_trace.export_tensors("trace.layer1.weight"))
        tensors.update(self.layer1.bias_trace.export_tensors("trace.layer1.bias"))
        tensors.update(self.layer2.weight_trace.export_tensors("trace.layer2.weight"))
        tensors.update(self.layer2.bias_trace.export_tensors("trace.layer2.bias"))
        tensors.update(self._export_curvature_tensors(self.curv1, "curv1"))
        tensors.update(self._export_curvature_tensors(self.curv2, "curv2"))
        tensors.update(self.normalizer.export_tensors("normalizer"))

        metadata: Dict[str, Any] = {
            "sidecar_format": "m2-cpu-sidecar-v1",
            "config": self.cfg.to_dict(),
            "gate_state": self.gate.to_dict(),
            "normalizer_state": self.normalizer.to_dict(),
            "curv1_state": {
                "steps": self.curv1.steps,
                "consolidations": self.curv1.consolidations,
                "inv_recomputations": self.curv1.inv_recomputations,
            },
            "curv2_state": {
                "steps": self.curv2.steps,
                "consolidations": self.curv2.consolidations,
                "inv_recomputations": self.curv2.inv_recomputations,
            },
            "runtime": {
                "step_count": self.step_count,
                "skipped_steps": self.skipped_steps,
                "consolidations": self.consolidations,
                "last_loss": self.last_loss,
                "latency_ema_ms": self._latency_ema_ms,
                "last_latency_ms": self._last_latency_ms,
                "regime_step": self._regime_step,
                "boost_steps_remaining": self._boost_steps_remaining,
            },
            "extra": extra_metadata or {},
        }
        return save_ulla_checkpoint(checkpoint_dir, tensors, metadata=metadata)

    def load_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        verify_hash: bool = True,
    ) -> Dict[str, Any]:
        """Load sidecar weights and runtime state on CPU with SHA-256 verification."""
        tensors, metadata = load_ulla_checkpoint(
            checkpoint_dir, device="cpu", verify_hash=verify_hash
        )
        model_tensors = {
            k[len("model.") :]: v
            for k, v in tensors.items()
            if k.startswith("model.")
        }
        if self.skip_weight is not None and "skip_weight" not in model_tensors:
            model_tensors["skip_weight"] = torch.zeros_like(self.skip_weight.data)
        self.load_state_dict(model_tensors, strict=True)

        self.layer1.weight_trace.load_tensors(tensors, "trace.layer1.weight")
        self.layer1.bias_trace.load_tensors(tensors, "trace.layer1.bias")
        self.layer2.weight_trace.load_tensors(tensors, "trace.layer2.weight")
        self.layer2.bias_trace.load_tensors(tensors, "trace.layer2.bias")

        self._load_curvature_tensors(
            self.curv1, tensors, "curv1", metadata.get("curv1_state", {})
        )
        self._load_curvature_tensors(
            self.curv2, tensors, "curv2", metadata.get("curv2_state", {})
        )
        self.normalizer.load_tensors(tensors, "normalizer")
        self.normalizer.load_dict(metadata.get("normalizer_state", {}))
        self.gate.load_dict(metadata.get("gate_state", {}))

        runtime = metadata.get("runtime", {})
        self.step_count = int(runtime.get("step_count", 0))
        self.skipped_steps = int(runtime.get("skipped_steps", 0))
        self.consolidations = int(runtime.get("consolidations", 0))
        self.last_loss = float(runtime.get("last_loss", 0.0))
        self._latency_ema_ms = float(runtime.get("latency_ema_ms", 0.0))
        self._last_latency_ms = float(runtime.get("last_latency_ms", 0.0))
        self._regime_step = int(runtime.get("regime_step", 0))
        self._boost_steps_remaining = int(runtime.get("boost_steps_remaining", 0))
        return metadata

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        verify_hash: bool = True,
    ) -> M2CPUSidecar:
        """Instantiate an M2CPUSidecar directly from a verified safetensors checkpoint."""
        _, metadata = load_ulla_checkpoint(checkpoint_dir, device="cpu", verify_hash=verify_hash)
        cfg = M2SidecarConfig.from_dict(metadata["config"])
        sidecar = cls(cfg)
        sidecar.load_checkpoint(checkpoint_dir, verify_hash=verify_hash)
        return sidecar

    def diagnostics(self) -> Dict[str, Any]:
        """Return compact sidecar health, symmetry, gate, and latency diagnostics."""
        weights_finite = (
            is_finite_tensor(self.layer1.weight.data)
            and is_finite_tensor(self.layer1.feedback_weight.data)
            and is_finite_tensor(self.layer2.weight.data)
            and is_finite_tensor(self.layer2.feedback_weight.data)
            and (self.skip_weight is None or is_finite_tensor(self.skip_weight.data))
        )
        return {
            "device": "cpu",
            "d_in": self.cfg.d_in,
            "d_hidden": self.cfg.d_hidden,
            "d_out": self.cfg.d_out,
            "mode": self.cfg.mode,
            "activation": self.cfg.activation,
            "step_count": self.step_count,
            "skipped_steps": self.skipped_steps,
            "consolidations": self.consolidations,
            "last_loss": self.last_loss,
            "latency_ema_ms": self._latency_ema_ms,
            "last_latency_ms": self._last_latency_ms,
            "target_latency_ms": TARGET_STEP_LATENCY_MS,
            "symmetry_cos_l1": self.layer1.symmetry_cosine(),
            "symmetry_cos_l2": self.layer2.symmetry_cosine(),
            "symmetry_l2_diff_l1": self.layer1.symmetry_l2_diff(),
            "symmetry_l2_diff_l2": self.layer2.symmetry_l2_diff(),
            "curv1_inv_recomputations": self.curv1.inv_recomputations,
            "curv2_inv_recomputations": self.curv2.inv_recomputations,
            "normalizer_count": self.normalizer.count,
            "weights_finite": weights_finite,
            "gate": self.gate.to_dict(),
        }


# --- Offline imitation data & runner ---


@dataclass
class OfflineTrajectorySample:
    """Single offline M2 telemetry sample for imitation learning."""

    features: Union[List[float], Dict[str, float]]
    target: Union[float, int, List[float]]
    pair_features: Optional[Union[List[float], Dict[str, float]]] = None
    regime: int = 0
    step_id: int = 0


@dataclass
class OfflineImitationMetrics:
    """Summary metrics produced by `run_offline_imitation`."""

    mode: str
    num_samples: int
    updated_steps: int
    skipped_steps: int
    initial_loss: float
    final_loss: float
    loss_reduction_ratio: float
    eval_metric_name: str
    initial_eval_metric: float
    final_eval_metric: float
    mean_latency_ms: float
    p95_latency_ms: float
    change_points: int
    consolidations: int
    symmetry_cos_l1: float
    symmetry_cos_l2: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_offline_jsonl(
    path: Union[str, Path],
    schema: Optional[PublicSignalSchema] = None,
) -> List[OfflineTrajectorySample]:
    """Load offline M2 telemetry samples from a JSONL file with public-signal guards."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Offline JSONL file not found: {file_path}")

    samples: List[OfflineTrajectorySample] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_no}: expected JSON object.")
            for key in record.keys():
                _check_signal_name_allowed(str(key))

            feat_raw = record.get("features", record.get("signals"))
            if feat_raw is None:
                raise ValueError(f"Line {line_no}: missing 'features' or 'signals' field.")
            if isinstance(feat_raw, Mapping):
                for key in feat_raw.keys():
                    _check_signal_name_allowed(str(key))
                features: Union[List[float], Dict[str, float]] = (
                    schema.extract(feat_raw).tolist()
                    if schema is not None
                    else {str(k): float(v) for k, v in feat_raw.items()}
                )
            elif isinstance(feat_raw, list):
                if len(feat_raw) > MAX_INPUT_DIM:
                    raise ValueError(
                        f"Line {line_no}: feature length {len(feat_raw)} exceeds MAX_INPUT_DIM={MAX_INPUT_DIM}."
                    )
                features = [float(v) for v in feat_raw]
            else:
                raise TypeError(f"Line {line_no}: unsupported features type {type(feat_raw).__name__}.")

            pair_raw = record.get("pair_features", record.get("pair_signals"))
            pair_features: Optional[Union[List[float], Dict[str, float]]] = None
            if pair_raw is not None:
                if isinstance(pair_raw, Mapping):
                    for key in pair_raw.keys():
                        _check_signal_name_allowed(str(key))
                    pair_features = (
                        schema.extract(pair_raw).tolist()
                        if schema is not None
                        else {str(k): float(v) for k, v in pair_raw.items()}
                    )
                elif isinstance(pair_raw, list):
                    if len(pair_raw) > MAX_INPUT_DIM:
                        raise ValueError(
                            f"Line {line_no}: pair_features length {len(pair_raw)} exceeds MAX_INPUT_DIM={MAX_INPUT_DIM}."
                        )
                    pair_features = [float(v) for v in pair_raw]
                else:
                    raise TypeError(
                        f"Line {line_no}: unsupported pair_features type {type(pair_raw).__name__}."
                    )

            if "target" not in record:
                raise ValueError(f"Line {line_no}: missing 'target' field.")
            target_raw = record["target"]
            if isinstance(target_raw, list):
                target: Union[float, int, List[float]] = [float(v) for v in target_raw]
            elif isinstance(target_raw, int) and not isinstance(target_raw, bool):
                target = int(target_raw)
            else:
                target = float(target_raw)

            samples.append(
                OfflineTrajectorySample(
                    features=features,
                    target=target,
                    pair_features=pair_features,
                    regime=int(record.get("regime", 0)),
                    step_id=int(record.get("step_id", len(samples))),
                )
            )
    return samples


def generate_synthetic_m2_offline_stream(
    num_samples: int = 240,
    d_in: int = 16,
    mode: str = "regression",
    d_out: int = 1,
    num_regimes: int = 1,
    seed: int = 42,
    as_dict: bool = False,
    schema: Optional[PublicSignalSchema] = None,
) -> List[OfflineTrajectorySample]:
    """Generate a deterministic synthetic M2 public-telemetry stream for offline imitation."""
    if d_in < 1 or d_in > MAX_INPUT_DIM:
        raise ValueError(f"d_in must be in [1, {MAX_INPUT_DIM}], got {d_in}.")
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}.")
    if mode == "classification" and d_out < 2:
        raise ValueError("classification mode requires d_out >= 2.")
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1.")
    if num_regimes < 1:
        raise ValueError("num_regimes must be >= 1.")

    if as_dict and schema is None:
        schema = PublicSignalSchema.default_m2_schema(d_in)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    regime_weights: List[torch.Tensor] = []
    regime_bias: List[torch.Tensor] = []
    for r in range(num_regimes):
        w = torch.randn((d_in, d_out), generator=gen, dtype=torch.float32) / math.sqrt(float(d_in))
        if r % 2 == 1:
            w = -w * 1.5
        b = torch.randn((d_out,), generator=gen, dtype=torch.float32) * 0.2
        regime_weights.append(w)
        regime_bias.append(b)

    def _fmt_vec(v: torch.Tensor) -> Union[List[float], Dict[str, float]]:
        vals = [float(x) for x in v.tolist()]
        if as_dict and schema is not None:
            return dict(zip(schema.feature_names, vals))
        return vals

    samples: List[OfflineTrajectorySample] = []
    for i in range(num_samples):
        regime = min(num_regimes - 1, (i * num_regimes) // num_samples)
        w = regime_weights[regime]
        b = regime_bias[regime]

        if mode == "regression":
            x = torch.randn((d_in,), generator=gen, dtype=torch.float32)
            y_t = torch.tanh(x @ w + b)
            target_val: Union[float, int, List[float]] = (
                float(y_t[0].item()) if d_out == 1 else [float(v) for v in y_t.tolist()]
            )
            samples.append(
                OfflineTrajectorySample(
                    features=_fmt_vec(x),
                    target=target_val,
                    regime=regime,
                    step_id=i,
                )
            )
        elif mode == "classification":
            x = torch.randn((d_in,), generator=gen, dtype=torch.float32)
            logits = x @ w + b
            cls_idx = int(torch.argmax(logits).item())
            samples.append(
                OfflineTrajectorySample(
                    features=_fmt_vec(x),
                    target=cls_idx,
                    regime=regime,
                    step_id=i,
                )
            )
        else:  # ranking
            x1 = torch.randn((d_in,), generator=gen, dtype=torch.float32)
            x2 = torch.randn((d_in,), generator=gen, dtype=torch.float32)
            u1 = float((x1 @ w[:, 0] + b[0]).item())
            u2 = float((x2 @ w[:, 0] + b[0]).item())
            if u1 >= u2:
                x_pos, x_neg = x1, x2
            else:
                x_pos, x_neg = x2, x1
            samples.append(
                OfflineTrajectorySample(
                    features=_fmt_vec(x_pos),
                    pair_features=_fmt_vec(x_neg),
                    target=1.0,
                    regime=regime,
                    step_id=i,
                )
            )
    return samples


def _evaluate_samples(
    sidecar: M2CPUSidecar,
    samples: Sequence[OfflineTrajectorySample],
) -> Tuple[str, float]:
    """Evaluate sidecar without modifying weights or runtime state."""
    mode = sidecar.cfg.mode
    if not samples:
        return ("mse" if mode == "regression" else "accuracy"), 0.0

    if mode == "regression":
        sq_errors: List[float] = []
        for s in samples:
            pred = sidecar.predict(s.features)
            tgt = torch.as_tensor(s.target, dtype=torch.float32).reshape_as(pred.raw_output)
            sq_errors.append(float(((pred.raw_output - tgt) ** 2).mean().item()))
        return "mse", float(sum(sq_errors) / len(sq_errors))

    if mode == "classification":
        correct = 0
        for s in samples:
            pred = sidecar.predict(s.features)
            if pred.predicted_class == int(s.target):
                correct += 1
        return "accuracy", float(correct) / float(len(samples))

    # ranking
    correct = 0
    total = 0
    for s in samples:
        if s.pair_features is None:
            continue
        scores = sidecar.score_candidates([s.features, s.pair_features])
        y_sign = 1.0 if float(s.target) > 0.0 else -1.0
        if (float(scores[0].item()) - float(scores[1].item())) * y_sign > 0.0:
            correct += 1
        total += 1
    if total == 0:
        return "pairwise_accuracy", 0.0
    return "pairwise_accuracy", float(correct) / float(total)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return float(ordered[idx])


def run_offline_imitation(
    sidecar: M2CPUSidecar,
    samples: Sequence[OfflineTrajectorySample],
    epochs: int = 1,
    eval_split: float = 0.2,
) -> OfflineImitationMetrics:
    """Run offline imitation learning over an M2 trajectory stream and return metrics."""
    if not samples:
        raise ValueError("samples must be non-empty.")
    if epochs < 1:
        raise ValueError("epochs must be >= 1.")

    n_total = len(samples)
    n_eval = max(1, int(round(n_total * eval_split))) if n_total >= 5 and eval_split > 0.0 else 0
    train_samples = samples[: n_total - n_eval] if n_eval > 0 else samples
    eval_samples = samples[n_total - n_eval :] if n_eval > 0 else samples

    metric_name, init_metric = _evaluate_samples(sidecar, eval_samples)

    prepared_train: List[Tuple[Any, Any, Any]] = []
    for s in train_samples:
        feat = (
            torch.tensor(s.features, dtype=torch.float32, device=_CPU_DEVICE).unsqueeze(0)
            if isinstance(s.features, list)
            else s.features
        )
        pair = (
            torch.tensor(s.pair_features, dtype=torch.float32, device=_CPU_DEVICE).unsqueeze(0)
            if isinstance(s.pair_features, list)
            else s.pair_features
        )
        prepared_train.append((feat, s.target, pair))

    losses: List[float] = []
    latencies: List[float] = []
    updated_steps = 0
    skipped_steps = 0
    change_points = 0
    consolidations = 0

    for _ in range(epochs):
        for feat, target, pair in prepared_train:
            res = sidecar.local_step(feat, target, pair_features=pair)
            latencies.append(res.latency_ms)
            if res.updated:
                updated_steps += 1
                if math.isfinite(res.loss):
                    losses.append(res.loss)
            else:
                skipped_steps += 1
            if res.change_point:
                change_points += 1
            if res.consolidated:
                consolidations += 1

    _, final_metric = _evaluate_samples(sidecar, eval_samples)

    window = max(1, min(16, len(losses) // 4)) if losses else 1
    initial_loss = float(sum(losses[:window]) / len(losses[:window])) if losses else 0.0
    final_loss = float(sum(losses[-window:]) / len(losses[-window:])) if losses else 0.0
    reduction = (
        (initial_loss - final_loss) / max(abs(initial_loss), 1e-12)
        if losses
        else 0.0
    )

    return OfflineImitationMetrics(
        mode=sidecar.cfg.mode,
        num_samples=n_total,
        updated_steps=updated_steps,
        skipped_steps=skipped_steps,
        initial_loss=initial_loss,
        final_loss=final_loss,
        loss_reduction_ratio=float(reduction),
        eval_metric_name=metric_name,
        initial_eval_metric=float(init_metric),
        final_eval_metric=float(final_metric),
        mean_latency_ms=float(sum(latencies) / len(latencies)) if latencies else 0.0,
        p95_latency_ms=_percentile(latencies, 0.95),
        change_points=change_points,
        consolidations=consolidations,
        symmetry_cos_l1=sidecar.layer1.symmetry_cosine(),
        symmetry_cos_l2=sidecar.layer2.symmetry_cosine(),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: `python -m ulla.m2_sidecar`."""
    parser = argparse.ArgumentParser(
        description="Gate U-1: CPU-pinned ULLA local-learning sidecar for M2 offline imitation."
    )
    parser.add_argument("--mode", choices=VALID_MODES, default="regression")
    parser.add_argument("--d-in", type=int, default=16)
    parser.add_argument("--d-hidden", type=int, default=64)
    parser.add_argument("--d-out", type=int, default=None)
    parser.add_argument("--activation", choices=VALID_ACTIVATIONS, default="tanh")
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--regimes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--jsonl", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args(argv)

    if args.cpu_threads is not None and args.cpu_threads >= 1:
        torch.set_num_threads(int(args.cpu_threads))

    d_out = args.d_out if args.d_out is not None else (4 if args.mode == "classification" else 1)

    if args.jsonl is not None:
        samples = load_offline_jsonl(args.jsonl)
        if not samples:
            raise ValueError("Loaded JSONL file contains zero samples.")
        first_feat = samples[0].features
        inferred_d_in = len(first_feat)
        schema = (
            PublicSignalSchema(tuple(first_feat.keys()))
            if isinstance(first_feat, Mapping)
            else None
        )
        d_in = inferred_d_in
    else:
        d_in = int(args.d_in)
        schema = PublicSignalSchema.default_m2_schema(d_in)
        samples = generate_synthetic_m2_offline_stream(
            num_samples=int(args.samples),
            d_in=d_in,
            mode=args.mode,
            d_out=d_out,
            num_regimes=int(args.regimes),
            seed=int(args.seed),
            as_dict=False,
            schema=schema,
        )

    cfg = M2SidecarConfig(
        d_in=d_in,
        d_hidden=int(args.d_hidden),
        d_out=int(d_out),
        mode=args.mode,
        activation=args.activation,
        lr=float(args.lr),
        seed=int(args.seed),
        cpu_threads=int(args.cpu_threads),
        signal_schema=schema,
    )
    sidecar = M2CPUSidecar(cfg)
    metrics = run_offline_imitation(sidecar, samples, epochs=int(args.epochs))

    if args.save_checkpoint:
        sidecar.save_checkpoint(args.save_checkpoint, extra_metadata={"metrics": metrics.to_dict()})

    report = {
        "metrics": metrics.to_dict(),
        "diagnostics": sidecar.diagnostics(),
    }
    encoded = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
