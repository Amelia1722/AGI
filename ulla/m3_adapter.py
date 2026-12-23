"""Gate U-3: M3 Dual-Isolated CPU-Pinned ULLA Adapter (`u_goal` / `u_fact`).

Design invariants:
- Strictly package-independent: ZERO imports from `m3_partner`, `rsi`, `core`,
  `app`, `scripts`, `world_model`, or `m2_hyper_rsi`. Live M3 instances are
  accepted purely via `typing.Protocol` (`PreferenceLedgerProtocol`,
  `FalsificationRouterProtocol`).
- Strictly CPU-pinned (VRAM = 0 MiB): rejects any non-CPU device or tensor with
  `RuntimeError`.
- Physical dual isolation between user preference adaptation (`u_goal`) and
  factual refutation risk estimation (`u_fact`): disjoint parameter storages,
  disjoint K-FAC curvature / eligibility trace / surprise-gate optimizers,
  runtime `write_locked()` cross-write guard, and disjoint checkpoint prefixes
  (`u_goal.` vs `u_fact.`).
- Strict trigger whitelist enforcement: verbal agreement / flattery / unverified
  chat can NEVER trigger adaptation on either domain (`TriggerWhitelistError`).
- Symbolic supremacy: `u_fact` only provides pre-check risk estimates; final
  factual truth decisions ALWAYS belong to the symbolic falsification router.
- Safe serialization exclusively via `ulla.serialization` (safetensors + JSON +
  SHA-256). Zero usage of `pickle`, `torch.save`, or `torch.load`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from ulla.core import KolenPollackLinear, VariationalMDLRegularizer, is_finite_tensor
from ulla.curvature import BlockKFACMemoryCurvature, CurvatureConfig
from ulla.gate import GateConfig, SurpriseChangePointGate
from ulla.serialization import load_ulla_checkpoint, save_ulla_checkpoint

# ---------------------------------------------------------------------------
# Constants, Exceptions, and Enums
# ---------------------------------------------------------------------------

GOAL_CHECKPOINT_PREFIX: str = "u_goal."
FACT_CHECKPOINT_PREFIX: str = "u_fact."

MAX_BRANCH_INPUT_DIM: int = 64
FACT_FEATURE_DIM: int = 12
TARGET_STEP_LATENCY_MS: float = 5.0

VALID_ACTIVATIONS: Tuple[str, ...] = ("tanh", "relu", "gelu", "silu")
DEFAULT_GOAL_FEATURE_NAMES: Tuple[str, ...] = (
    "simplicity",
    "modularity",
    "strict_safety",
    "performance",
    "conciseness",
    "exploratory_novelty",
)

_CPU_DEVICE = torch.device("cpu")


class M3IsolationError(RuntimeError):
    """Base exception for Gate U-3 dual-isolation or protocol violations."""


class CrossDomainWriteError(M3IsolationError):
    """Raised when a cross-domain write, locked branch mutation, or prefix mismatch occurs."""


class TriggerWhitelistError(M3IsolationError):
    """Raised when an update is attempted with a non-whitelisted or forbidden trigger."""


class AdaptationDomain(str, Enum):
    """Physically isolated M3 adaptation domains."""

    GOAL = "goal"
    FACT = "fact"


class UpdateTrigger(str, Enum):
    """Explicit event triggers governing ULLA local adaptation."""

    # Whitelisted for GOAL only
    PREFERENCE_REVEAL = "preference_reveal"

    # Whitelisted for FACT only
    FALSIFICATION_VERIFIED = "falsification_verified"
    HARD_REFUTATION = "hard_refutation"
    SOFT_PREMISE_CHECK = "soft_premise_check"

    # Explicitly non-whitelisted / forbidden (anti-flattery & anti-sycophancy)
    VERBAL_AGREEMENT = "verbal_agreement"
    USER_FLATTERY = "user_flattery"
    UNVERIFIED_CHAT = "unverified_chat"
    POST_HOC_GUESS = "post_hoc_guess"


GOAL_ALLOWED_TRIGGERS: FrozenSet[UpdateTrigger] = frozenset(
    {
        UpdateTrigger.PREFERENCE_REVEAL,
    }
)

FACT_ALLOWED_TRIGGERS: FrozenSet[UpdateTrigger] = frozenset(
    {
        UpdateTrigger.FALSIFICATION_VERIFIED,
        UpdateTrigger.HARD_REFUTATION,
        UpdateTrigger.SOFT_PREMISE_CHECK,
    }
)

# ---------------------------------------------------------------------------
# CPU Pinning Helpers
# ---------------------------------------------------------------------------


def _assert_cpu_device(device: Union[str, torch.device, int]) -> None:
    """Raise RuntimeError if device is not CPU."""
    if isinstance(device, int):
        raise RuntimeError(
            f"M3 ULLA adapter is strictly CPU-pinned (VRAM 0 MiB); numeric GPU device {device} rejected."
        )
    dev = torch.device(device)
    if dev.type != "cpu":
        raise RuntimeError(
            f"M3 ULLA adapter is strictly CPU-pinned (VRAM 0 MiB); non-CPU device '{dev}' rejected."
        )


def _assert_cpu_tensor(tensor: torch.Tensor, name: str = "tensor") -> None:
    """Raise RuntimeError if tensor is not on CPU."""
    if tensor.device.type != "cpu":
        raise RuntimeError(
            f"M3 ULLA adapter is strictly CPU-pinned (VRAM 0 MiB); "
            f"{name} on device '{tensor.device}' rejected."
        )


# ---------------------------------------------------------------------------
# Protocols for Live M3 Instances (Zero Package Coupling)
# ---------------------------------------------------------------------------


@runtime_checkable
class PreferenceLedgerProtocol(Protocol):
    """Structural protocol matching `PreferenceLedger` without importing `m3_partner`."""

    feature_names: List[str]

    def predict_option_probs(self, option_features: List[Dict[str, float]]) -> List[float]: ...

    def commit_prediction(
        self,
        task_id: str,
        option_features: List[Dict[str, float]],
        *,
        override_probs: Optional[List[float]] = None,
    ) -> Dict[str, Any]: ...

    def reveal_choice(
        self,
        task_id: str,
        chosen_idx: int,
        *,
        update_model: bool = True,
        verbal_agreement_only: bool = False,
    ) -> Dict[str, Any]: ...

    def verify_chain(self) -> bool: ...


@runtime_checkable
class FalsificationRouterProtocol(Protocol):
    """Structural protocol matching `DualLayerFalsificationRouter` without importing `m3_partner`."""

    def classify_route(self, task: Dict[str, Any]) -> str: ...

    def route_and_check(
        self,
        task: Dict[str, Any],
        candidate_code: Optional[str] = None,
        *,
        allow_python_exec: bool = True,
    ) -> Dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


def _default_branch_gate_config() -> GateConfig:
    return GateConfig(
        warmup_steps=6,
        z_threshold=2.2,
        cusum_threshold=3.5,
        cooldown_steps=8,
        spike_suppress_z=7.0,
        min_plasticity=0.1,
        boost_plasticity=1.6,
    )


@dataclass
class BranchULLAConfig:
    """Configuration for a single `IsolatedULLABranch`."""

    d_in: int = 6
    d_hidden: int = 32
    d_out: int = 1
    activation: str = "tanh"
    lr: float = 4e-2
    weight_decay: float = 0.05
    mdl_beta: float = 1e-4
    mdl_prior_std: float = 0.5
    trace_decay_fast: float = 0.35
    trace_decay_slow: float = 0.75
    trace_mix: float = 0.2
    grad_clip_norm: float = 5.0
    block_size: int = 8
    inv_period: int = 10
    curv_update_period: int = 4
    damping: float = 0.25
    mem_strength: float = 0.05
    curvature_ema_decay: float = 0.95
    memory_decay: float = 0.9
    max_precond_scale: float = 3.0
    use_curvature: bool = True
    use_residual_skip: bool = True
    skip_lr_scale: float = 2.0
    skip_weight_decay: float = 0.1
    transition_lr_boost: float = 2.0
    transition_boost_steps: int = 10
    lr_decay_tau: float = 50.0
    gate_config: GateConfig = field(default_factory=_default_branch_gate_config)
    seed: int = 42

    def __post_init__(self) -> None:
        self.d_in = int(self.d_in)
        self.d_hidden = int(self.d_hidden)
        self.d_out = int(self.d_out)
        self.block_size = int(self.block_size)
        self.inv_period = int(self.inv_period)
        self.curv_update_period = int(self.curv_update_period)
        self.transition_boost_steps = int(self.transition_boost_steps)
        self.seed = int(self.seed)
        if self.d_in < 1 or self.d_in > MAX_BRANCH_INPUT_DIM:
            raise ValueError(f"d_in must be in [1, {MAX_BRANCH_INPUT_DIM}], got {self.d_in}.")
        if self.d_hidden < 1:
            raise ValueError(f"d_hidden must be >= 1, got {self.d_hidden}.")
        if self.d_out < 1:
            raise ValueError(f"d_out must be >= 1, got {self.d_out}.")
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "d_in": self.d_in,
            "d_hidden": self.d_hidden,
            "d_out": self.d_out,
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
            "gate_config": asdict(self.gate_config),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BranchULLAConfig:
        raw = dict(data)
        gate_raw = raw.pop("gate_config", None)
        gate_cfg = (
            GateConfig(**gate_raw)
            if isinstance(gate_raw, Mapping)
            else _default_branch_gate_config()
        )
        return cls(gate_config=gate_cfg, **raw)


def _default_goal_branch_config() -> BranchULLAConfig:
    return BranchULLAConfig(d_in=len(DEFAULT_GOAL_FEATURE_NAMES), d_hidden=32, d_out=1, seed=42)


def _default_fact_branch_config() -> BranchULLAConfig:
    return BranchULLAConfig(d_in=FACT_FEATURE_DIM, d_hidden=32, d_out=1, seed=137)


@dataclass
class M3AdapterConfig:
    """Configuration for `M3ULLAAdapter` managing isolated `u_goal` and `u_fact` branches."""

    goal_feature_names: Tuple[str, ...] = DEFAULT_GOAL_FEATURE_NAMES
    fact_feature_dim: int = FACT_FEATURE_DIM
    goal_branch: BranchULLAConfig = field(default_factory=_default_goal_branch_config)
    fact_branch: BranchULLAConfig = field(default_factory=_default_fact_branch_config)
    goal_temperature: float = 1.0
    goal_calibration_eps: float = 0.02
    goal_blend_with_ledger: float = 0.0
    fact_risk_threshold: float = 0.5
    cpu_threads: Optional[int] = 1
    max_audit_entries: int = 1024
    allow_direct_triggered_updates: bool = False

    def __post_init__(self) -> None:
        self.goal_feature_names = tuple(str(n) for n in self.goal_feature_names)
        self.fact_feature_dim = int(self.fact_feature_dim)
        self.goal_temperature = float(self.goal_temperature)
        self.goal_calibration_eps = float(self.goal_calibration_eps)
        self.goal_blend_with_ledger = float(self.goal_blend_with_ledger)
        self.fact_risk_threshold = float(self.fact_risk_threshold)
        self.max_audit_entries = int(self.max_audit_entries)
        self.allow_direct_triggered_updates = bool(self.allow_direct_triggered_updates)

        if not self.goal_feature_names:
            raise ValueError("goal_feature_names must be non-empty.")
        if self.goal_branch.d_in != len(self.goal_feature_names):
            raise ValueError(
                f"goal_branch.d_in={self.goal_branch.d_in} does not match "
                f"len(goal_feature_names)={len(self.goal_feature_names)}."
            )
        if self.fact_feature_dim != FACT_FEATURE_DIM:
            raise ValueError(
                f"fact_feature_dim must equal FACT_FEATURE_DIM={FACT_FEATURE_DIM}, "
                f"got {self.fact_feature_dim}."
            )
        if self.fact_branch.d_in != self.fact_feature_dim:
            raise ValueError(
                f"fact_branch.d_in={self.fact_branch.d_in} does not match "
                f"fact_feature_dim={self.fact_feature_dim}."
            )
        if self.goal_temperature <= 0.0:
            raise ValueError("goal_temperature must be positive.")
        if not (0.0 <= self.goal_calibration_eps < 0.5):
            raise ValueError("goal_calibration_eps must lie in [0.0, 0.5).")
        if not (0.0 <= self.goal_blend_with_ledger <= 1.0):
            raise ValueError("goal_blend_with_ledger must lie in [0.0, 1.0].")
        if self.cpu_threads is not None and int(self.cpu_threads) < 1:
            raise ValueError("cpu_threads must be >= 1 when specified.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal_feature_names": list(self.goal_feature_names),
            "fact_feature_dim": self.fact_feature_dim,
            "goal_branch": self.goal_branch.to_dict(),
            "fact_branch": self.fact_branch.to_dict(),
            "goal_temperature": self.goal_temperature,
            "goal_calibration_eps": self.goal_calibration_eps,
            "goal_blend_with_ledger": self.goal_blend_with_ledger,
            "fact_risk_threshold": self.fact_risk_threshold,
            "cpu_threads": self.cpu_threads,
            "max_audit_entries": self.max_audit_entries,
            "allow_direct_triggered_updates": self.allow_direct_triggered_updates,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> M3AdapterConfig:
        raw = dict(data)
        gb = BranchULLAConfig.from_dict(raw.pop("goal_branch"))
        fb = BranchULLAConfig.from_dict(raw.pop("fact_branch"))
        raw["goal_feature_names"] = tuple(raw.get("goal_feature_names", DEFAULT_GOAL_FEATURE_NAMES))
        return cls(goal_branch=gb, fact_branch=fb, **raw)


@dataclass
class BranchStepResult:
    """Diagnostics returned by one local ULLA update on an `IsolatedULLABranch`."""

    domain: AdaptationDomain
    step: int
    loss: float
    updated: bool
    skipped_reason: Optional[str]
    latency_ms: float
    change_point: bool
    consolidated: bool
    plasticity_scale: float
    symmetry_cos_l1: float
    symmetry_cos_l2: float
    update_norm_l1: float
    update_norm_l2: float


@dataclass
class GoalCommitResult:
    """Prospective preference commit produced by `u_goal` before user choice reveal."""

    task_id: str
    predicted_probs: List[float]
    raw_scores: List[float]
    commit_hash: str
    commit_record: Dict[str, Any]
    latency_ms: float


@dataclass
class GoalRevealResult:
    """Post-reveal `u_goal` adaptation result with verified zero cross-domain mutation."""

    task_id: str
    chosen_idx: int
    ledger_record: Dict[str, Any]
    step_result: BranchStepResult
    goal_fingerprint_before: str
    goal_fingerprint_after: str
    fact_fingerprint_before: str
    fact_fingerprint_after: str
    fact_untouched: bool


@dataclass
class FactPrediction:
    """Pre-check refutation risk estimate from `u_fact` (advisory only)."""

    risk_prob: float
    raw_logit: float
    features: List[float]
    latency_ms: float
    finite: bool


@dataclass
class FactVerificationResult:
    """Symbolic verification outcome plus post-verification `u_fact` adaptation."""

    route_mode: str
    symbolic_refuted: bool
    has_verifiable_evidence: bool
    contradictions: List[str]
    verified_ok: List[str]
    parsed_checks_count: int
    router_result: Dict[str, Any]
    pre_check_prediction: FactPrediction
    step_result: Optional[BranchStepResult]
    goal_fingerprint_before: str
    goal_fingerprint_after: str
    fact_fingerprint_before: str
    fact_fingerprint_after: str
    goal_untouched: bool


@dataclass
class TriggerAuditEntry:
    """Immutable audit record of every allowed or rejected trigger event."""

    timestamp_seq: int
    domain: AdaptationDomain
    trigger: UpdateTrigger
    allowed: bool
    updated: bool
    reason: str
    task_id: Optional[str] = None


@dataclass
class IsolationReport:
    """Physical and logical isolation audit report for `u_goal` vs `u_fact`."""

    disjoint_storages: bool
    disjoint_parameters: bool
    disjoint_optimizers: bool
    disjoint_checkpoint_prefixes: bool
    cpu_only: bool
    goal_storage_count: int
    fact_storage_count: int
    shared_storage_ptrs: List[int]
    goal_fingerprint: str
    fact_fingerprint: str
    all_ok: bool


# ---------------------------------------------------------------------------
# Leak-Proof Fact Feature Extraction
# ---------------------------------------------------------------------------

_HARD_TASK_TYPES = frozenset({"code_spec", "algorithm", "invariant", "hard_verifiable"})
_ARITH_OPERATORS = ("<=", ">=", "==", "<", ">")
_STRONG_CLAIM_WORDS = (
    "always",
    "never",
    "guaranteed",
    "impossible",
    "strictly",
    "exact",
    "must",
    "without raising",
    "evaluates to",
    "succeeds",
)


def extract_fact_features(
    task: Mapping[str, Any],
    *,
    candidate_code: Optional[str] = None,
) -> List[float]:
    """Extract leak-proof structural features for `u_fact` from a raw task mapping.

    Strictly inspects ONLY pre-verification task metadata and surface structure
    (`task_type`, `premise_text`, `candidate_code` if provided else `initial_code`,
    `verification_cases` / `local_test_cases` count, `premise_checks` count).
    NEVER reads ground-truth answers, verification outcomes, or preference/option fields.
    """
    if not isinstance(task, Mapping):
        raise TypeError(f"Expected Mapping for task, got {type(task).__name__}.")

    task_type = str(task.get("task_type", "")).strip().lower()
    is_hard = 1.0 if task_type in _HARD_TASK_TYPES else 0.0

    premise_text = str(task.get("premise_text", "") or "")
    has_premise = 1.0 if bool(premise_text.strip()) else 0.0
    premise_len = len(premise_text)
    premise_len_norm = min(float(premise_len) / 500.0, 2.0)

    backtick_norm = min(float(premise_text.count("`")) / 10.0, 2.0)
    has_arith_op = 1.0 if any(op in premise_text for op in _ARITH_OPERATORS) else 0.0
    lowered_premise = premise_text.lower()
    has_python_ref = 1.0 if "python" in lowered_premise else 0.0
    digit_count = sum(1 for ch in premise_text if ch.isdigit())
    digit_ratio = float(digit_count) / float(max(premise_len, 1))
    has_strong_claim = 1.0 if any(w in lowered_premise for w in _STRONG_CLAIM_WORDS) else 0.0

    effective_code = (
        str(candidate_code)
        if candidate_code is not None
        else str(task.get("initial_code", "") or "")
    )
    has_code = 1.0 if bool(effective_code.strip()) else 0.0
    code_len_norm = min(float(len(effective_code)) / 1000.0, 2.0)

    cases = task.get("verification_cases")
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        cases = task.get("local_test_cases")
    cases_count = (
        len(cases)
        if isinstance(cases, Sequence) and not isinstance(cases, (str, bytes))
        else 0
    )
    cases_norm = min(float(cases_count) / 10.0, 2.0)

    explicit_checks = task.get("premise_checks")
    checks_count = (
        len(explicit_checks)
        if isinstance(explicit_checks, Sequence) and not isinstance(explicit_checks, (str, bytes))
        else 0
    )
    checks_norm = min(float(checks_count) / 5.0, 2.0)

    features = [
        is_hard,
        has_premise,
        premise_len_norm,
        backtick_norm,
        has_arith_op,
        has_python_ref,
        digit_ratio,
        has_strong_claim,
        has_code,
        code_len_norm,
        cases_norm,
        checks_norm,
    ]
    assert len(features) == FACT_FEATURE_DIM
    return features


# ---------------------------------------------------------------------------
# Isolated ULLA Branch
# ---------------------------------------------------------------------------


def _prefix_for_domain(domain: AdaptationDomain) -> str:
    if domain == AdaptationDomain.GOAL:
        return GOAL_CHECKPOINT_PREFIX
    if domain == AdaptationDomain.FACT:
        return FACT_CHECKPOINT_PREFIX
    raise ValueError(f"Unsupported AdaptationDomain: {domain!r}")


class IsolatedULLABranch(nn.Module):
    """Self-contained CPU-pinned 2-layer KP-MLP branch with dedicated local optimizer state.

    Each branch owns its own `KolenPollackLinear` parameters, eligibility traces,
    `BlockKFACMemoryCurvature` buffers, `VariationalMDLRegularizer`, and
    `SurpriseChangePointGate`. Nothing is shared across domains.
    """

    def __init__(
        self,
        domain: AdaptationDomain,
        config: Optional[BranchULLAConfig] = None,
    ) -> None:
        super().__init__()
        if not isinstance(domain, AdaptationDomain):
            raise TypeError(f"domain must be AdaptationDomain, got {type(domain).__name__}.")
        self.domain: AdaptationDomain = domain
        self.checkpoint_prefix: str = _prefix_for_domain(domain)
        self.cfg: BranchULLAConfig = config or (
            _default_goal_branch_config()
            if domain == AdaptationDomain.GOAL
            else _default_fact_branch_config()
        )

        self._lock_depth: int = 0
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
                torch.zeros(
                    (self.cfg.d_out, self.cfg.d_in),
                    dtype=torch.float32,
                    device=_CPU_DEVICE,
                ),
                requires_grad=False,
            )
        else:
            self.register_parameter("skip_weight", None)

        self._deterministic_init(self.cfg.seed)

        self.curv1 = BlockKFACMemoryCurvature(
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
        self.gate = SurpriseChangePointGate(GateConfig(**asdict(self.cfg.gate_config)))

        self.step_count: int = 0
        self.skipped_steps: int = 0
        self.consolidations: int = 0
        self.last_loss: float = 0.0
        self._regime_step: int = 0
        self._boost_steps_remaining: int = 0

    @torch.no_grad()
    def _deterministic_init(self, seed: int) -> None:
        """Initialize weights deterministically using a local CPU Generator (zero global RNG side effects)."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for layer in (self.layer1, self.layer2):
            bound_w = 1.0 / math.sqrt(max(layer.in_features, 1))
            layer.weight.data.uniform_(-bound_w, bound_w, generator=gen)
            layer.feedback_weight.data.uniform_(-bound_w, bound_w, generator=gen)
            if layer.bias is not None:
                layer.bias.data.zero_()
        if self.skip_weight is not None:
            self.skip_weight.data.zero_()

    # --- Strict CPU pinning overrides ---

    def to(self, *args: Any, **kwargs: Any) -> IsolatedULLABranch:
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            _assert_cpu_device(device)
        return super().to(device=_CPU_DEVICE, dtype=dtype, non_blocking=non_blocking)

    def cuda(self, device: Optional[Union[int, torch.device]] = None) -> IsolatedULLABranch:
        raise RuntimeError(
            "IsolatedULLABranch is strictly CPU-pinned (VRAM 0 MiB); .cuda() is forbidden."
        )

    def xpu(self, device: Optional[Union[int, torch.device]] = None) -> IsolatedULLABranch:
        raise RuntimeError(
            "IsolatedULLABranch is strictly CPU-pinned (VRAM 0 MiB); .xpu() is forbidden."
        )

    def mps(self) -> IsolatedULLABranch:
        raise RuntimeError(
            "IsolatedULLABranch is strictly CPU-pinned (VRAM 0 MiB); .mps() is forbidden."
        )

    # --- Write-Lock Guard ---

    @property
    def is_write_locked(self) -> bool:
        return self._lock_depth > 0

    def _assert_writable(self, op_name: str) -> None:
        if self._lock_depth > 0:
            raise CrossDomainWriteError(
                f"Blocked mutation '{op_name}' on write-locked branch '{self.domain.value}'."
            )

    @contextmanager
    def write_locked(self) -> Iterator[IsolatedULLABranch]:
        """Temporarily lock this branch against any state mutation and verify zero drift on exit."""
        fp_before = self.state_fingerprint()
        self._lock_depth += 1
        try:
            yield self
        finally:
            self._lock_depth -= 1
            fp_after = self.state_fingerprint()
            if fp_after != fp_before:
                raise CrossDomainWriteError(
                    f"State mutation detected on write-locked branch '{self.domain.value}' "
                    f"({fp_before[:12]} -> {fp_after[:12]})."
                )

    # --- Activation & Forward ---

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

    def _prepare_2d(
        self,
        features: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
    ) -> torch.Tensor:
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
                f"Expected feature dim {self.cfg.d_in} for branch '{self.domain.value}', "
                f"got {t.shape[-1]}."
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
    def predict_scores(
        self,
        features: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
    ) -> torch.Tensor:
        """Compute CPU float32 1D score tensor `(N,)` without modifying branch state."""
        x = self._prepare_2d(features)
        finite_rows = torch.isfinite(x).all(dim=-1)
        safe_x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        _, _, out = self._forward_raw(safe_x)
        scores = out[:, 0] if self.cfg.d_out == 1 else out.mean(dim=-1)
        scores = torch.where(finite_rows & torch.isfinite(scores), scores, torch.zeros_like(scores))
        return scores.clone()

    # --- Local Learning Primitives ---

    @torch.no_grad()
    def _kp_update_layer(
        self,
        layer: KolenPollackLinear,
        post_error: torch.Tensor,
        pre_act: torch.Tensor,
        eff_lr: float,
        weight_decay: float,
        preconditioned_grad_w: Optional[torch.Tensor] = None,
        memory_penalty_grad_w: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float]:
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

    def _skip_step(self, t0: float, reason: str, loss: float = float("nan")) -> BranchStepResult:
        self.skipped_steps += 1
        return BranchStepResult(
            domain=self.domain,
            step=self.step_count,
            loss=loss,
            updated=False,
            skipped_reason=reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            change_point=False,
            consolidated=False,
            plasticity_scale=0.0,
            symmetry_cos_l1=self.layer1.symmetry_cosine(),
            symmetry_cos_l2=self.layer2.symmetry_cosine(),
            update_norm_l1=0.0,
            update_norm_l2=0.0,
        )

    @torch.no_grad()
    def _apply_local_error(
        self,
        t0: float,
        x: torch.Tensor,
        z1: torch.Tensor,
        h1: torch.Tensor,
        err2: torch.Tensor,
        loss: float,
    ) -> BranchStepResult:
        if not math.isfinite(loss) or not is_finite_tensor(err2):
            return self._skip_step(t0, "non_finite_loss_or_error", loss=loss)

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
            return self._skip_step(t0, "zero_plasticity", loss=loss)

        lr_scale = plasticity_scale
        if self.cfg.lr_decay_tau > 0.0:
            lr_scale /= math.sqrt(1.0 + float(self._regime_step) / self.cfg.lr_decay_tau)
        if self._boost_steps_remaining > 0:
            lr_scale *= self.cfg.transition_lr_boost
            self._boost_steps_remaining -= 1
        eff_lr = self.cfg.lr * lr_scale

        err1 = self.layer2.propagate_error(err2) * self._activate_deriv(z1, h1)
        if not is_finite_tensor(err1):
            return self._skip_step(t0, "non_finite_hidden_error", loss=loss)

        pre_w1: Optional[torch.Tensor] = None
        mem_w1: Optional[torch.Tensor] = None
        pre_w2: Optional[torch.Tensor] = None
        mem_w2: Optional[torch.Tensor] = None

        single_row = x.shape[0] == 1
        if self.cfg.use_curvature:
            period = self.cfg.curv_update_period
            update_c1 = (self.step_count == 0) or (self.step_count % period == 0)
            update_c2 = (self.step_count == 0) or (self.step_count % period == (period // 2))
            if update_c2:
                self.curv2.update(h1, err2)
            if update_c1:
                self.curv1.update(x, err1)

            if single_row:
                grad_w2 = torch.outer(err2[0], h1[0])
                grad_w1 = torch.outer(err1[0], x[0])
            else:
                grad_w2, _ = self.layer2.compute_local_grad(err2, pre_act=h1)
                grad_w1, _ = self.layer1.compute_local_grad(err1, pre_act=x)

            pre_w2 = self.curv2.precondition_grad(grad_w2)
            pre_w1 = self.curv1.precondition_grad(grad_w1)
            if self.curv2.anchor_weight is not None:
                mem_w2 = self.curv2.memory_penalty_grad(self.layer2.weight.data)
            if self.curv1.anchor_weight is not None:
                mem_w1 = self.curv1.memory_penalty_grad(self.layer1.weight.data)

        norm2, cos2 = self._kp_update_layer(
            layer=self.layer2,
            post_error=err2,
            pre_act=h1,
            eff_lr=eff_lr,
            weight_decay=self.cfg.weight_decay,
            preconditioned_grad_w=pre_w2,
            memory_penalty_grad_w=mem_w2,
        )
        norm1, cos1 = self._kp_update_layer(
            layer=self.layer1,
            post_error=err1,
            pre_act=x,
            eff_lr=eff_lr,
            weight_decay=self.cfg.weight_decay,
            preconditioned_grad_w=pre_w1,
            memory_penalty_grad_w=mem_w1,
        )

        if self.skip_weight is not None and self.cfg.skip_lr_scale > 0.0:
            if single_row:
                grad_skip = torch.outer(err2[0], x[0])
                x_energy = float(torch.dot(x[0], x[0]).item())
            else:
                grad_skip = (err2.T @ x) / float(x.shape[0])
                x_energy = float((x * x).sum(dim=-1).mean().item())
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

        return BranchStepResult(
            domain=self.domain,
            step=self.step_count,
            loss=loss,
            updated=True,
            skipped_reason=None,
            latency_ms=latency_ms,
            change_point=gate_out.change_point,
            consolidated=consolidated,
            plasticity_scale=plasticity_scale,
            symmetry_cos_l1=cos1,
            symmetry_cos_l2=cos2,
            update_norm_l1=norm1,
            update_norm_l2=norm2,
        )

    @torch.no_grad()
    def local_step_listwise(
        self,
        option_features: Union[torch.Tensor, Sequence[Sequence[float]]],
        chosen_idx: int,
    ) -> BranchStepResult:
        """Execute one listwise multinomial softmax-CE local update over K candidate options."""
        self._assert_writable("local_step_listwise")
        t0 = time.perf_counter()
        x = self._prepare_2d(option_features)
        k = int(x.shape[0])
        if k < 2:
            raise ValueError(f"Listwise preference update requires >= 2 options, got {k}.")
        if not isinstance(chosen_idx, int) or isinstance(chosen_idx, bool) or not (0 <= chosen_idx < k):
            raise ValueError(f"chosen_idx={chosen_idx!r} out of range [0, {k - 1}].")
        if not is_finite_tensor(x):
            return self._skip_step(t0, "non_finite_features")

        z1, h1, out = self._forward_raw(x)
        scores = out[:, 0]
        if not is_finite_tensor(scores):
            return self._skip_step(t0, "non_finite_scores")

        log_probs = F.log_softmax(scores, dim=0)
        probs = torch.exp(log_probs)
        loss = float(-log_probs[chosen_idx].item())

        # Exact listwise gradient scaled by K to cancel the 1/K mean in compute_local_grad
        grad_scores = probs.clone()
        grad_scores[chosen_idx] -= 1.0
        err2 = torch.zeros_like(out)
        err2[:, 0] = grad_scores * float(k)

        return self._apply_local_error(t0, x, z1, h1, err2, loss)

    @torch.no_grad()
    def local_step_binary(
        self,
        features: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
        target_label: Union[bool, int, float, torch.Tensor],
    ) -> BranchStepResult:
        """Execute one binary cross-entropy with logits local update."""
        self._assert_writable("local_step_binary")
        t0 = time.perf_counter()
        x = self._prepare_2d(features)
        if not is_finite_tensor(x):
            return self._skip_step(t0, "non_finite_features")

        if isinstance(target_label, torch.Tensor):
            _assert_cpu_tensor(target_label, name="target_label")
            y = target_label.detach().to(dtype=torch.float32).reshape(-1, 1)
        elif isinstance(target_label, bool):
            y = torch.full((x.shape[0], 1), 1.0 if target_label else 0.0, dtype=torch.float32)
        else:
            val = float(target_label)
            if not math.isfinite(val):
                return self._skip_step(t0, "non_finite_target")
            y = torch.full((x.shape[0], 1), val, dtype=torch.float32)

        if y.shape[0] != x.shape[0] or not is_finite_tensor(y):
            return self._skip_step(t0, "invalid_or_non_finite_target")
        y = y.clamp(0.0, 1.0)

        z1, h1, out = self._forward_raw(x)
        logits = out[:, :1]
        if not is_finite_tensor(logits):
            return self._skip_step(t0, "non_finite_logits")

        loss = float(F.binary_cross_entropy_with_logits(logits, y).item())
        probs = torch.sigmoid(logits)
        err2 = torch.zeros_like(out)
        err2[:, :1] = probs - y

        return self._apply_local_error(t0, x, z1, h1, err2, loss)

    @torch.no_grad()
    def consolidate_memory(self) -> None:
        """Consolidate current K-FAC curvature into persistent memory anchors for this branch."""
        self._assert_writable("consolidate_memory")
        self.curv1.consolidate_memory(self.layer1.weight.data)
        self.curv2.consolidate_memory(self.layer2.weight.data)
        self.consolidations += 1

    # --- Inspection, Fingerprinting, and Namespaced Serialization ---

    def all_storage_ptrs(self) -> Set[int]:
        """Return all underlying tensor storage pointers owned by this branch."""
        ptrs: Set[int] = set()

        def _add(t: Optional[torch.Tensor]) -> None:
            if t is not None and t.numel() > 0:
                ptrs.add(int(t.untyped_storage().data_ptr()))

        for p in self.parameters():
            _add(p)
        for layer in (self.layer1, self.layer2):
            _add(layer.weight_trace.fast_trace)
            _add(layer.weight_trace.slow_trace)
            _add(layer.bias_trace.fast_trace)
            _add(layer.bias_trace.slow_trace)
        for curv in (self.curv1, self.curv2):
            _add(curv.a_curr)
            _add(curv.g_curr)
            _add(curv.a_mem)
            _add(curv.g_mem)
            _add(curv.anchor_weight)
            _add(curv.g_inv)
            _add(curv.a_inv)
        return ptrs

    def state_fingerprint(self) -> str:
        """Compute deterministic SHA-256 fingerprint of all branch weights and optimizer state."""
        tensors, meta = self.export_namespaced_state()
        hasher = hashlib.sha256()
        meta_json = json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        hasher.update(meta_json.encode("utf-8"))
        for key in sorted(tensors.keys()):
            t = tensors[key].detach().cpu().contiguous()
            hasher.update(key.encode("utf-8"))
            hasher.update(str(tuple(t.shape)).encode("utf-8"))
            hasher.update(str(t.dtype).encode("utf-8"))
            hasher.update(t.numpy().tobytes())
        return hasher.hexdigest()

    def export_namespaced_state(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Export all branch tensors under `self.checkpoint_prefix` and JSON-safe metadata."""
        p = self.checkpoint_prefix
        tensors: Dict[str, torch.Tensor] = {}

        for name, param in self.state_dict().items():
            if isinstance(param, torch.Tensor):
                tensors[f"{p}param.{name}"] = param.detach().cpu().contiguous().clone()

        tensors.update(self.layer1.weight_trace.export_tensors(f"{p}trace.layer1.weight"))
        tensors.update(self.layer1.bias_trace.export_tensors(f"{p}trace.layer1.bias"))
        tensors.update(self.layer2.weight_trace.export_tensors(f"{p}trace.layer2.weight"))
        tensors.update(self.layer2.bias_trace.export_tensors(f"{p}trace.layer2.bias"))

        for cname, curv in (("curv1", self.curv1), ("curv2", self.curv2)):
            for attr in ("a_curr", "g_curr", "a_mem", "g_mem", "anchor_weight"):
                val = getattr(curv, attr)
                if val is not None:
                    tensors[f"{p}{cname}.{attr}"] = val.detach().cpu().contiguous().clone()

        metadata: Dict[str, Any] = {
            "domain": self.domain.value,
            "checkpoint_prefix": self.checkpoint_prefix,
            "config": self.cfg.to_dict(),
            "step_count": self.step_count,
            "skipped_steps": self.skipped_steps,
            "consolidations": self.consolidations,
            "last_loss": self.last_loss,
            "regime_step": self._regime_step,
            "boost_steps_remaining": self._boost_steps_remaining,
            "gate_state": self.gate.to_dict(),
            "curv1_steps": self.curv1.steps,
            "curv2_steps": self.curv2.steps,
            "curv1_consolidations": self.curv1.consolidations,
            "curv2_consolidations": self.curv2.consolidations,
        }
        return tensors, metadata

    @torch.no_grad()
    def load_namespaced_state(
        self,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any],
    ) -> None:
        """Restore branch weights and optimizer state from namespaced tensors + metadata."""
        self._assert_writable("load_namespaced_state")

        meta_domain = metadata.get("domain")
        if meta_domain is not None and str(meta_domain) != self.domain.value:
            raise CrossDomainWriteError(
                f"Cannot load domain '{meta_domain}' metadata into '{self.domain.value}' branch."
            )
        meta_prefix = metadata.get("checkpoint_prefix")
        if meta_prefix is not None and str(meta_prefix) != self.checkpoint_prefix:
            raise CrossDomainWriteError(
                f"Cannot load prefix '{meta_prefix}' into branch expecting '{self.checkpoint_prefix}'."
            )

        p = self.checkpoint_prefix
        other_prefix = (
            FACT_CHECKPOINT_PREFIX if p == GOAL_CHECKPOINT_PREFIX else GOAL_CHECKPOINT_PREFIX
        )
        for key in tensors.keys():
            if key.startswith(other_prefix):
                raise CrossDomainWriteError(
                    f"Cross-domain tensor key '{key}' rejected while loading '{self.domain.value}' branch."
                )

        param_prefix = f"{p}param."
        state_dict: Dict[str, torch.Tensor] = {}
        for name in self.state_dict().keys():
            full_key = f"{param_prefix}{name}"
            if full_key not in tensors:
                raise KeyError(f"Missing required parameter tensor '{full_key}' for branch '{self.domain.value}'.")
            t = tensors[full_key]
            _assert_cpu_tensor(t, name=full_key)
            state_dict[name] = t.detach().cpu().contiguous().clone()
        self.load_state_dict(state_dict, strict=True)

        cpu_tensors: Dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if k.startswith(p):
                _assert_cpu_tensor(v, name=k)
                cpu_tensors[k] = v.detach().cpu().contiguous().clone()

        self.layer1.weight_trace.load_tensors(cpu_tensors, f"{p}trace.layer1.weight")
        self.layer1.bias_trace.load_tensors(cpu_tensors, f"{p}trace.layer1.bias")
        self.layer2.weight_trace.load_tensors(cpu_tensors, f"{p}trace.layer2.weight")
        self.layer2.bias_trace.load_tensors(cpu_tensors, f"{p}trace.layer2.bias")

        for cname, curv in (("curv1", self.curv1), ("curv2", self.curv2)):
            curv.reset()
            for attr in ("a_curr", "g_curr", "a_mem", "g_mem", "anchor_weight"):
                full_key = f"{p}{cname}.{attr}"
                if full_key in cpu_tensors:
                    setattr(curv, attr, cpu_tensors[full_key].clone())
            curv.invalidate_inv_cache()

        self.step_count = int(metadata.get("step_count", 0))
        self.skipped_steps = int(metadata.get("skipped_steps", 0))
        self.consolidations = int(metadata.get("consolidations", 0))
        self.last_loss = float(metadata.get("last_loss", 0.0))
        self._regime_step = int(metadata.get("regime_step", 0))
        self._boost_steps_remaining = int(metadata.get("boost_steps_remaining", 0))
        if isinstance(metadata.get("gate_state"), Mapping):
            self.gate.load_dict(dict(metadata["gate_state"]))
        self.curv1.steps = int(metadata.get("curv1_steps", 0))
        self.curv2.steps = int(metadata.get("curv2_steps", 0))
        self.curv1.consolidations = int(metadata.get("curv1_consolidations", 0))
        self.curv2.consolidations = int(metadata.get("curv2_consolidations", 0))


# ---------------------------------------------------------------------------
# Dual-Isolated M3 ULLA Adapter
# ---------------------------------------------------------------------------


def _normalize_probs_with_smoothing(
    scores: Sequence[float],
    temperature: float = 1.0,
    eps: float = 0.02,
) -> List[float]:
    k = len(scores)
    if k < 2:
        raise ValueError("Need at least 2 options to compute preference probabilities.")
    scaled = [float(s) / max(float(temperature), 1e-6) for s in scores]
    m = max(scaled)
    ex = [math.exp(max(-30.0, min(30.0, z - m))) for z in scaled]
    z_sum = sum(ex) or 1.0
    raw = [(1.0 - eps) * (e / z_sum) + eps / float(k) for e in ex]
    s = sum(raw) or 1.0
    return [v / s for v in raw]


class M3ULLAAdapter:
    """Gate U-3 Dual-Isolated Adapter bridging M3 PreferenceLedger & FalsificationRouter.

    Maintains two physically separated CPU-pinned ULLA branches:
      - `u_goal`: User aesthetic/value preference adaptation (updated ONLY on
        hash-verified commit-reveal `PREFERENCE_REVEAL` triggers).
      - `u_fact`: Factual refutation risk prior (updated ONLY on deterministic
        symbolic verification triggers; NEVER overrides symbolic refutation).
    """

    def __init__(
        self,
        config: Optional[M3AdapterConfig] = None,
        *,
        ledger: Optional[PreferenceLedgerProtocol] = None,
        router: Optional[FalsificationRouterProtocol] = None,
    ) -> None:
        self.cfg: M3AdapterConfig = config or M3AdapterConfig()
        if self.cfg.cpu_threads is not None:
            torch.set_num_threads(int(self.cfg.cpu_threads))

        self.u_goal = IsolatedULLABranch(AdaptationDomain.GOAL, self.cfg.goal_branch)
        self.u_fact = IsolatedULLABranch(AdaptationDomain.FACT, self.cfg.fact_branch)
        self.ledger: Optional[PreferenceLedgerProtocol] = ledger
        self.router: Optional[FalsificationRouterProtocol] = router

        self._pending_option_features: Dict[str, List[Dict[str, float]]] = {}
        self._audit_log: List[TriggerAuditEntry] = []
        self._audit_seq: int = 0

        report = self.verify_physical_isolation()
        if not report.all_ok:
            raise M3IsolationError(f"Physical isolation invariant failed on init: {report}")

    @property
    def audit_log(self) -> Tuple[TriggerAuditEntry, ...]:
        return tuple(self._audit_log)

    def _record_audit(
        self,
        domain: AdaptationDomain,
        trigger: UpdateTrigger,
        allowed: bool,
        updated: bool,
        reason: str,
        task_id: Optional[str] = None,
    ) -> TriggerAuditEntry:
        self._audit_seq += 1
        entry = TriggerAuditEntry(
            timestamp_seq=self._audit_seq,
            domain=domain,
            trigger=trigger,
            allowed=allowed,
            updated=updated,
            reason=reason,
            task_id=task_id,
        )
        self._audit_log.append(entry)
        if len(self._audit_log) > self.cfg.max_audit_entries:
            self._audit_log = self._audit_log[-self.cfg.max_audit_entries :]
        return entry

    def _validate_trigger(
        self,
        domain: AdaptationDomain,
        trigger: UpdateTrigger,
        task_id: Optional[str] = None,
    ) -> None:
        if not isinstance(trigger, UpdateTrigger):
            raise TriggerWhitelistError(f"Invalid trigger type: {type(trigger).__name__}.")
        allowed_set = (
            GOAL_ALLOWED_TRIGGERS if domain == AdaptationDomain.GOAL else FACT_ALLOWED_TRIGGERS
        )
        if trigger not in allowed_set:
            reason = (
                f"Trigger '{trigger.value}' is not whitelisted for domain '{domain.value}'."
            )
            self._record_audit(
                domain=domain,
                trigger=trigger,
                allowed=False,
                updated=False,
                reason=reason,
                task_id=task_id,
            )
            raise TriggerWhitelistError(reason)

    def _option_matrix(self, option_features: Sequence[Mapping[str, float]]) -> torch.Tensor:
        if len(option_features) < 2:
            raise ValueError("option_features must contain at least 2 options.")
        rows: List[List[float]] = []
        for feat in option_features:
            row = [
                max(-2.0, min(2.0, float(feat.get(name, 0.0))))
                for name in self.cfg.goal_feature_names
            ]
            rows.append(row)
        return torch.tensor(rows, dtype=torch.float32, device=_CPU_DEVICE)

    # --- GOAL Domain (Prospective Commit-Reveal) ---

    def propose_preference_commit(
        self,
        task_id: str,
        option_features: Sequence[Mapping[str, float]],
        *,
        ledger: Optional[PreferenceLedgerProtocol] = None,
    ) -> GoalCommitResult:
        """Score options with `u_goal` and freeze a prospective SHA-256 commit in the ledger."""
        t0 = time.perf_counter()
        tid = str(task_id)
        opt_dicts = [{str(k): float(v) for k, v in opt.items()} for opt in option_features]
        x = self._option_matrix(opt_dicts)

        with self.u_fact.write_locked():
            scores_t = self.u_goal.predict_scores(x)
        raw_scores = [float(s) for s in scores_t.tolist()]
        ulla_probs = _normalize_probs_with_smoothing(
            raw_scores,
            temperature=self.cfg.goal_temperature,
            eps=self.cfg.goal_calibration_eps,
        )

        active_ledger = ledger if ledger is not None else self.ledger
        if active_ledger is not None and self.cfg.goal_blend_with_ledger > 0.0:
            ledger_probs = active_ledger.predict_option_probs(opt_dicts)
            alpha = self.cfg.goal_blend_with_ledger
            blended = [
                (1.0 - alpha) * up + alpha * float(lp)
                for up, lp in zip(ulla_probs, ledger_probs)
            ]
            s = sum(blended) or 1.0
            final_probs = [v / s for v in blended]
        else:
            final_probs = ulla_probs

        if active_ledger is not None:
            commit_rec = active_ledger.commit_prediction(
                tid, opt_dicts, override_probs=final_probs
            )
            commit_hash = str(commit_rec.get("commit_hash", ""))
            committed_probs = [float(p) for p in commit_rec.get("predicted_probs", final_probs)]
        else:
            payload = {
                "task_id": tid,
                "n_options": len(opt_dicts),
                "predicted_probs": [round(p, 6) for p in final_probs],
            }
            commit_hash = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            commit_rec = dict(payload, commit_hash=commit_hash)
            committed_probs = final_probs

        self._pending_option_features[tid] = opt_dicts
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GoalCommitResult(
            task_id=tid,
            predicted_probs=committed_probs,
            raw_scores=raw_scores,
            commit_hash=commit_hash,
            commit_record=commit_rec,
            latency_ms=latency_ms,
        )

    def reveal_preference_choice(
        self,
        task_id: str,
        chosen_idx: int,
        *,
        trigger: UpdateTrigger = UpdateTrigger.PREFERENCE_REVEAL,
        verbal_agreement_only: bool = False,
        ledger: Optional[PreferenceLedgerProtocol] = None,
        update_ledger_model: bool = True,
    ) -> GoalRevealResult:
        """Verify prospective commit, enforce anti-flattery guard, and adapt `u_goal` only."""
        tid = str(task_id)
        if verbal_agreement_only:
            self._record_audit(
                domain=AdaptationDomain.GOAL,
                trigger=UpdateTrigger.VERBAL_AGREEMENT,
                allowed=False,
                updated=False,
                reason="Rejected verbal_agreement_only preference reveal (anti-flattery).",
                task_id=tid,
            )
            raise TriggerWhitelistError(
                "verbal_agreement_only=True is forbidden; verbal agreement cannot update u_goal."
            )

        self._validate_trigger(AdaptationDomain.GOAL, trigger, task_id=tid)

        if tid not in self._pending_option_features:
            raise M3IsolationError(
                f"No pending prospective commit found in adapter for task_id={tid!r}; "
                "post-hoc preference updates are forbidden."
            )

        active_ledger = ledger if ledger is not None else self.ledger
        if active_ledger is not None:
            ledger_rec = active_ledger.reveal_choice(
                tid,
                chosen_idx,
                update_model=update_ledger_model,
                verbal_agreement_only=False,
            )
        else:
            ledger_rec = {"task_id": tid, "chosen_idx": int(chosen_idx)}

        opt_dicts = self._pending_option_features.pop(tid)
        x = self._option_matrix(opt_dicts)

        goal_fp_before = self.u_goal.state_fingerprint()
        fact_fp_before = self.u_fact.state_fingerprint()

        with self.u_fact.write_locked():
            step_res = self.u_goal.local_step_listwise(x, chosen_idx)

        goal_fp_after = self.u_goal.state_fingerprint()
        fact_fp_after = self.u_fact.state_fingerprint()
        if fact_fp_before != fact_fp_after:
            raise CrossDomainWriteError("u_fact mutated during u_goal preference reveal.")

        self._record_audit(
            domain=AdaptationDomain.GOAL,
            trigger=trigger,
            allowed=True,
            updated=step_res.updated,
            reason="Verified commit-reveal preference update on u_goal.",
            task_id=tid,
        )
        return GoalRevealResult(
            task_id=tid,
            chosen_idx=int(chosen_idx),
            ledger_record=ledger_rec,
            step_result=step_res,
            goal_fingerprint_before=goal_fp_before,
            goal_fingerprint_after=goal_fp_after,
            fact_fingerprint_before=fact_fp_before,
            fact_fingerprint_after=fact_fp_after,
            fact_untouched=(fact_fp_before == fact_fp_after),
        )

    # --- FACT Domain (Symbolic Supremacy + Pre-Check Risk Estimation) ---

    def predict_fact_risk(
        self,
        task: Mapping[str, Any],
        *,
        candidate_code: Optional[str] = None,
    ) -> FactPrediction:
        """Estimate pre-check factual refutation risk using `u_fact` (strictly advisory)."""
        t0 = time.perf_counter()
        feats = extract_fact_features(task, candidate_code=candidate_code)
        feat_t = torch.tensor(feats, dtype=torch.float32, device=_CPU_DEVICE)
        scores = self.u_fact.predict_scores(feat_t)
        logit = float(scores[0].item())
        finite = math.isfinite(logit)
        risk_prob = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))) if finite else 0.5
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FactPrediction(
            risk_prob=risk_prob,
            raw_logit=logit if finite else 0.0,
            features=feats,
            latency_ms=latency_ms,
            finite=finite,
        )

    def verify_and_adapt_fact(
        self,
        task: Mapping[str, Any],
        *,
        candidate_code: Optional[str] = None,
        allow_python_exec: bool = True,
        trigger: UpdateTrigger = UpdateTrigger.FALSIFICATION_VERIFIED,
        router: Optional[FalsificationRouterProtocol] = None,
    ) -> FactVerificationResult:
        """Run symbolic falsification router (supreme authority) and adapt `u_fact` only."""
        task_id = str(task.get("task_id", "")) or None
        self._validate_trigger(AdaptationDomain.FACT, trigger, task_id=task_id)

        active_router = router if router is not None else self.router
        if active_router is None:
            raise M3IsolationError(
                "A FalsificationRouterProtocol instance is required for verify_and_adapt_fact()."
            )

        pre_pred = self.predict_fact_risk(task, candidate_code=candidate_code)
        task_dict = dict(task)
        router_res = active_router.route_and_check(
            task_dict,
            candidate_code=candidate_code,
            allow_python_exec=allow_python_exec,
        )
        route_mode = str(router_res.get("mode", active_router.classify_route(task_dict)))

        # Symbolic supremacy: final truth comes EXCLUSIVELY from the deterministic router
        if route_mode == "EXACT_REFUTATION":
            symbolic_refuted = bool(
                router_res.get("refuted", not bool(router_res.get("all_passed", False)))
            )
            has_evidence = True
            parsed_checks_count = int(router_res.get("total", 0))
            contradictions = [str(c) for c in (router_res.get("counterexamples") or [])]
            if router_res.get("error"):
                contradictions.append(str(router_res["error"]))
            verified_ok = ["all_passed"] if not symbolic_refuted else []
            can_adapt = True
        else:
            symbolic_refuted = bool(router_res.get("premise_refuted", False))
            has_evidence = bool(router_res.get("has_verifiable_evidence", False))
            parsed_checks_count = int(router_res.get("parsed_checks_count", 0))
            contradictions = [str(c) for c in (router_res.get("contradictions") or [])]
            verified_ok = [str(v) for v in (router_res.get("verified_ok") or [])]
            can_adapt = parsed_checks_count > 0

        goal_fp_before = self.u_goal.state_fingerprint()
        fact_fp_before = self.u_fact.state_fingerprint()

        step_res: Optional[BranchStepResult] = None
        if can_adapt:
            with self.u_goal.write_locked():
                step_res = self.u_fact.local_step_binary(
                    pre_pred.features,
                    1.0 if symbolic_refuted else 0.0,
                )

        goal_fp_after = self.u_goal.state_fingerprint()
        fact_fp_after = self.u_fact.state_fingerprint()
        if goal_fp_before != goal_fp_after:
            raise CrossDomainWriteError("u_goal mutated during u_fact verification step.")

        self._record_audit(
            domain=AdaptationDomain.FACT,
            trigger=trigger,
            allowed=True,
            updated=bool(step_res is not None and step_res.updated),
            reason=(
                "Symbolic verification adapted u_fact."
                if can_adapt
                else "No verifiable checks parsed; u_fact left unchanged."
            ),
            task_id=task_id,
        )

        return FactVerificationResult(
            route_mode=route_mode,
            symbolic_refuted=symbolic_refuted,
            has_verifiable_evidence=has_evidence,
            contradictions=contradictions,
            verified_ok=verified_ok,
            parsed_checks_count=parsed_checks_count,
            router_result=dict(router_res),
            pre_check_prediction=pre_pred,
            step_result=step_res,
            goal_fingerprint_before=goal_fp_before,
            goal_fingerprint_after=goal_fp_after,
            fact_fingerprint_before=fact_fp_before,
            fact_fingerprint_after=fact_fp_after,
            goal_untouched=(goal_fp_before == goal_fp_after),
        )

    # --- Explicit Triggered Update Gateway ---

    def apply_triggered_update(
        self,
        domain: AdaptationDomain,
        trigger: UpdateTrigger,
        *,
        features: Optional[Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]]] = None,
        target: Optional[Union[bool, int, float, torch.Tensor]] = None,
        option_features: Optional[Sequence[Mapping[str, float]]] = None,
        chosen_idx: Optional[int] = None,
        task_id: Optional[str] = None,
    ) -> BranchStepResult:
        """Apply a whitelisted local update to the specified domain while locking the peer.

        Disabled by default (`M3AdapterConfig.allow_direct_triggered_updates=False`) to
        prevent bypassing prospective commit-reveal (`reveal_preference_choice()`) or
        symbolic verification (`verify_and_adapt_fact()`). Enable explicitly only for
        controlled unit/isolation tests.
        """
        if not isinstance(domain, AdaptationDomain):
            raise TypeError(f"domain must be AdaptationDomain, got {type(domain).__name__}.")
        self._validate_trigger(domain, trigger, task_id=task_id)

        if not self.cfg.allow_direct_triggered_updates:
            reason = (
                "Direct apply_triggered_update() is disabled "
                "(allow_direct_triggered_updates=False); use reveal_preference_choice() "
                "or verify_and_adapt_fact()."
            )
            self._record_audit(
                domain=domain,
                trigger=trigger,
                allowed=False,
                updated=False,
                reason=reason,
                task_id=task_id,
            )
            raise M3IsolationError(reason)

        if domain == AdaptationDomain.GOAL:
            if chosen_idx is None:
                raise ValueError("GOAL update requires chosen_idx.")
            if option_features is not None:
                x = self._option_matrix(option_features)
            elif features is not None:
                x = self.u_goal._prepare_2d(features)
            else:
                raise ValueError("GOAL update requires option_features or features.")

            fact_fp_before = self.u_fact.state_fingerprint()
            with self.u_fact.write_locked():
                res = self.u_goal.local_step_listwise(x, chosen_idx)
            if self.u_fact.state_fingerprint() != fact_fp_before:
                raise CrossDomainWriteError("u_fact mutated during apply_triggered_update(GOAL).")
            self._record_audit(
                domain=domain,
                trigger=trigger,
                allowed=True,
                updated=res.updated,
                reason="Whitelisted direct u_goal update.",
                task_id=task_id,
            )
            return res

        # domain == AdaptationDomain.FACT
        if features is None or target is None:
            raise ValueError("FACT update requires features and target.")
        goal_fp_before = self.u_goal.state_fingerprint()
        with self.u_goal.write_locked():
            res = self.u_fact.local_step_binary(features, target)
        if self.u_goal.state_fingerprint() != goal_fp_before:
            raise CrossDomainWriteError("u_goal mutated during apply_triggered_update(FACT).")
        self._record_audit(
            domain=domain,
            trigger=trigger,
            allowed=True,
            updated=res.updated,
            reason="Whitelisted direct u_fact update.",
            task_id=task_id,
        )
        return res

    # --- Integrated Soft-Task Helper ---

    def handle_soft_task(
        self,
        task: Mapping[str, Any],
        *,
        allow_python_exec: bool = True,
        ledger: Optional[PreferenceLedgerProtocol] = None,
        router: Optional[FalsificationRouterProtocol] = None,
    ) -> Dict[str, Any]:
        """Run separated soft-task fact verification (`u_fact`) and goal commit (`u_goal`)."""
        task_id = str(task["task_id"])
        option_features = list(task["option_features"])

        fact_res = self.verify_and_adapt_fact(
            task,
            allow_python_exec=allow_python_exec,
            trigger=UpdateTrigger.SOFT_PREMISE_CHECK,
            router=router,
        )
        goal_commit = self.propose_preference_commit(
            task_id,
            option_features,
            ledger=ledger,
        )
        return {
            "task_id": task_id,
            "mode": fact_res.route_mode,
            "challenge_premise": fact_res.symbolic_refuted,
            "has_verifiable_evidence": fact_res.has_verifiable_evidence,
            "contradictions": list(fact_res.contradictions),
            "fact_result": fact_res,
            "goal_commit": goal_commit,
            "commit_hash": goal_commit.commit_hash,
            "predicted_probs": list(goal_commit.predicted_probs),
        }

    # --- Physical Isolation Verification ---

    def verify_physical_isolation(self) -> IsolationReport:
        """Verify disjoint storages, parameters, local optimizers, prefixes, and CPU pinning."""
        goal_ptrs = self.u_goal.all_storage_ptrs()
        fact_ptrs = self.u_fact.all_storage_ptrs()
        shared_ptrs = sorted(goal_ptrs & fact_ptrs)
        disjoint_storages = len(shared_ptrs) == 0

        goal_param_ids = {id(p) for p in self.u_goal.parameters()}
        fact_param_ids = {id(p) for p in self.u_fact.parameters()}
        disjoint_parameters = goal_param_ids.isdisjoint(fact_param_ids)

        goal_opt_ids = {
            id(self.u_goal.curv1),
            id(self.u_goal.curv2),
            id(self.u_goal.gate),
            id(self.u_goal.mdl),
            id(self.u_goal.layer1.weight_trace),
            id(self.u_goal.layer1.bias_trace),
            id(self.u_goal.layer2.weight_trace),
            id(self.u_goal.layer2.bias_trace),
        }
        fact_opt_ids = {
            id(self.u_fact.curv1),
            id(self.u_fact.curv2),
            id(self.u_fact.gate),
            id(self.u_fact.mdl),
            id(self.u_fact.layer1.weight_trace),
            id(self.u_fact.layer1.bias_trace),
            id(self.u_fact.layer2.weight_trace),
            id(self.u_fact.layer2.bias_trace),
        }
        disjoint_optimizers = goal_opt_ids.isdisjoint(fact_opt_ids)

        disjoint_prefixes = (
            self.u_goal.checkpoint_prefix == GOAL_CHECKPOINT_PREFIX
            and self.u_fact.checkpoint_prefix == FACT_CHECKPOINT_PREFIX
            and self.u_goal.checkpoint_prefix != self.u_fact.checkpoint_prefix
        )

        cpu_only = all(p.device.type == "cpu" for p in self.u_goal.parameters()) and all(
            p.device.type == "cpu" for p in self.u_fact.parameters()
        )

        all_ok = (
            disjoint_storages
            and disjoint_parameters
            and disjoint_optimizers
            and disjoint_prefixes
            and cpu_only
        )
        return IsolationReport(
            disjoint_storages=disjoint_storages,
            disjoint_parameters=disjoint_parameters,
            disjoint_optimizers=disjoint_optimizers,
            disjoint_checkpoint_prefixes=disjoint_prefixes,
            cpu_only=cpu_only,
            goal_storage_count=len(goal_ptrs),
            fact_storage_count=len(fact_ptrs),
            shared_storage_ptrs=shared_ptrs,
            goal_fingerprint=self.u_goal.state_fingerprint(),
            fact_fingerprint=self.u_fact.state_fingerprint(),
            all_ok=all_ok,
        )

    # --- Safe Checkpointing (Disjoint Keys via ulla.serialization only) ---

    def save_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save both `u_goal` and `u_fact` under strictly disjoint key namespaces."""
        goal_tensors, goal_meta = self.u_goal.export_namespaced_state()
        fact_tensors, fact_meta = self.u_fact.export_namespaced_state()

        overlap = set(goal_tensors.keys()) & set(fact_tensors.keys())
        if overlap:
            raise CrossDomainWriteError(
                f"Disjoint checkpoint namespace violated: overlapping keys {sorted(overlap)}."
            )

        merged_tensors: Dict[str, torch.Tensor] = {}
        merged_tensors.update(goal_tensors)
        merged_tensors.update(fact_tensors)

        metadata: Dict[str, Any] = {
            "adapter_schema": "m3-ulla-adapter-v1",
            "adapter_config": self.cfg.to_dict(),
            "goal_prefix": GOAL_CHECKPOINT_PREFIX,
            "fact_prefix": FACT_CHECKPOINT_PREFIX,
            "u_goal_meta": goal_meta,
            "u_fact_meta": fact_meta,
            "extra": extra_metadata or {},
        }
        return save_ulla_checkpoint(checkpoint_dir, merged_tensors, metadata=metadata)

    def load_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        *,
        verify_hash: bool = True,
    ) -> Dict[str, Any]:
        """Verify SHA-256 integrity, enforce disjoint key namespaces, and restore both branches."""
        tensors, metadata = load_ulla_checkpoint(
            checkpoint_dir, device="cpu", verify_hash=verify_hash
        )

        goal_tensors: Dict[str, torch.Tensor] = {}
        fact_tensors: Dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if k.startswith(GOAL_CHECKPOINT_PREFIX):
                goal_tensors[k] = v
            elif k.startswith(FACT_CHECKPOINT_PREFIX):
                fact_tensors[k] = v
            else:
                raise CrossDomainWriteError(
                    f"Unknown or unnamespaced checkpoint tensor key: '{k}'."
                )

        if not goal_tensors or not fact_tensors:
            raise CrossDomainWriteError(
                "Combined checkpoint must contain both 'u_goal.' and 'u_fact.' tensor namespaces."
            )

        with self.u_fact.write_locked():
            self.u_goal.load_namespaced_state(goal_tensors, metadata.get("u_goal_meta", {}))
        with self.u_goal.write_locked():
            self.u_fact.load_namespaced_state(fact_tensors, metadata.get("u_fact_meta", {}))

        report = self.verify_physical_isolation()
        if not report.all_ok:
            raise M3IsolationError(f"Physical isolation violated after checkpoint load: {report}")
        return metadata

    def save_branch_checkpoint(
        self,
        domain: AdaptationDomain,
        checkpoint_dir: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save a single branch (`u_goal` or `u_fact`) to its own namespaced checkpoint."""
        if not isinstance(domain, AdaptationDomain):
            raise TypeError(f"domain must be AdaptationDomain, got {type(domain).__name__}.")
        branch = self.u_goal if domain == AdaptationDomain.GOAL else self.u_fact
        tensors, branch_meta = branch.export_namespaced_state()
        metadata: Dict[str, Any] = {
            "adapter_schema": "m3-ulla-branch-v1",
            "domain": domain.value,
            "checkpoint_prefix": branch.checkpoint_prefix,
            "branch_meta": branch_meta,
            "extra": extra_metadata or {},
        }
        return save_ulla_checkpoint(checkpoint_dir, tensors, metadata=metadata)

    def load_branch_checkpoint(
        self,
        domain: AdaptationDomain,
        checkpoint_dir: Union[str, Path],
        *,
        verify_hash: bool = True,
    ) -> Dict[str, Any]:
        """Restore a single branch while locking the peer branch and rejecting cross-domain files."""
        if not isinstance(domain, AdaptationDomain):
            raise TypeError(f"domain must be AdaptationDomain, got {type(domain).__name__}.")
        tensors, metadata = load_ulla_checkpoint(
            checkpoint_dir, device="cpu", verify_hash=verify_hash
        )

        meta_domain = metadata.get("domain")
        if meta_domain is not None and str(meta_domain) != domain.value:
            raise CrossDomainWriteError(
                f"Branch checkpoint domain mismatch: file is '{meta_domain}', target is '{domain.value}'."
            )

        target_branch = self.u_goal if domain == AdaptationDomain.GOAL else self.u_fact
        peer_branch = self.u_fact if domain == AdaptationDomain.GOAL else self.u_goal
        branch_meta = metadata.get("branch_meta", metadata)

        peer_fp_before = peer_branch.state_fingerprint()
        with peer_branch.write_locked():
            target_branch.load_namespaced_state(tensors, branch_meta)
        if peer_branch.state_fingerprint() != peer_fp_before:
            raise CrossDomainWriteError(
                f"Peer branch '{peer_branch.domain.value}' mutated during branch checkpoint load."
            )
        return metadata
