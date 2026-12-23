"""ULLA core module: Variational MDL regularization, separated eligibility traces,
and device-agnostic Kolen-Pollack (KP) feedback symmetrization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ULLAConfig:
    """Configuration for ULLA local learning dynamics."""

    lr: float = 1e-3
    weight_decay: float = 1e-2  # Shared KP decay for feedback symmetrization
    mdl_beta: float = 1e-4
    mdl_prior_std: float = 0.5
    trace_decay_fast: float = 0.5
    trace_decay_slow: float = 0.9
    trace_mix: float = 0.3
    grad_clip_norm: float = 5.0
    eps: float = 1e-8
    damping: float = 5e-2
    mem_strength: float = 0.15
    inv_period: int = 10
    transition_lr_boost: float = 1.8
    transition_boost_steps: int = 12


def is_finite_tensor(tensor: torch.Tensor) -> bool:
    """Return True if all elements of tensor are finite."""
    return bool(torch.isfinite(tensor).all().item())


def clip_update_norm(update: torch.Tensor, max_norm: float, eps: float = 1e-8) -> torch.Tensor:
    """Clip Frobenius norm of a local update tensor without modifying NaNs silently."""
    if max_norm <= 0.0:
        return update
    norm = torch.linalg.vector_norm(update)
    if not torch.isfinite(norm):
        return torch.zeros_like(update)
    if norm.item() > max_norm:
        scale = max_norm / (norm + eps)
        return update * scale
    return update


class VariationalMDLRegularizer:
    """Variational Minimum Description Length (MDL) regularizer.

    Computes the KL divergence between a factorized weight posterior q(W)
    with fixed effective posterior scale and an isotropic Gaussian prior
    N(0, prior_std^2), plus its local gradient contribution.
    """

    def __init__(
        self,
        beta: float = 1e-4,
        prior_std: float = 0.5,
        posterior_std: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        if prior_std <= 0.0 or posterior_std <= 0.0:
            raise ValueError("prior_std and posterior_std must be positive.")
        self.beta = float(beta)
        self.prior_std = float(prior_std)
        self.posterior_std = float(posterior_std)
        self.eps = float(eps)
        self._prior_var = self.prior_std * self.prior_std
        self._post_var = self.posterior_std * self.posterior_std
        self._const_term = 0.5 * (
            (self._post_var / self._prior_var)
            - 1.0
            + math.log(self._prior_var / self._post_var)
        )

    def description_length(self, weight: torch.Tensor) -> torch.Tensor:
        """Return variational MDL complexity in nats (KL(q || p))."""
        kl = 0.5 * (weight * weight) / self._prior_var + self._const_term
        return kl.sum()

    def penalty(self, weight: torch.Tensor) -> torch.Tensor:
        """Return beta-weighted MDL penalty."""
        return self.beta * self.description_length(weight)

    def grad(self, weight: torch.Tensor) -> torch.Tensor:
        """Return local gradient d(beta * KL)/dW."""
        return (self.beta / self._prior_var) * weight


class SeparatedEligibilityTrace:
    """Separated fast/slow eligibility traces for local three-factor updates.

    Maintains separate short-horizon (fast) and long-horizon (slow) traces
    for weight and bias updates, adapting automatically to the device/dtype
    of incoming signals.
    """

    def __init__(
        self,
        decay_fast: float = 0.5,
        decay_slow: float = 0.9,
        slow_mix: float = 0.3,
    ) -> None:
        if not (0.0 <= decay_fast < 1.0 and 0.0 <= decay_slow < 1.0):
            raise ValueError("Trace decays must lie in [0, 1).")
        if not (0.0 <= slow_mix <= 1.0):
            raise ValueError("slow_mix must lie in [0, 1].")
        self.decay_fast = float(decay_fast)
        self.decay_slow = float(decay_slow)
        self.slow_mix = float(slow_mix)
        self.fast_trace: Optional[torch.Tensor] = None
        self.slow_trace: Optional[torch.Tensor] = None

    def reset(self) -> None:
        """Clear accumulated traces."""
        self.fast_trace = None
        self.slow_trace = None

    def _ensure_buffers(self, ref: torch.Tensor) -> None:
        if (
            self.fast_trace is None
            or self.fast_trace.shape != ref.shape
            or self.fast_trace.device != ref.device
            or self.fast_trace.dtype != ref.dtype
        ):
            self.fast_trace = torch.zeros_like(ref)
            self.slow_trace = torch.zeros_like(ref)

    @torch.no_grad()
    def update(self, local_grad: torch.Tensor) -> torch.Tensor:
        """Update separated traces with an instantaneous local gradient and return blended trace."""
        self._ensure_buffers(local_grad)
        assert self.fast_trace is not None and self.slow_trace is not None
        if not is_finite_tensor(local_grad):
            return (1.0 - self.slow_mix) * self.fast_trace + self.slow_mix * self.slow_trace
        self.fast_trace.mul_(self.decay_fast).add_(local_grad, alpha=1.0 - self.decay_fast)
        self.slow_trace.mul_(self.decay_slow).add_(local_grad, alpha=1.0 - self.decay_slow)
        return (1.0 - self.slow_mix) * self.fast_trace + self.slow_mix * self.slow_trace

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        """Export trace buffers for safetensors serialization."""
        out: Dict[str, torch.Tensor] = {}
        if self.fast_trace is not None:
            out[f"{prefix}.fast_trace"] = self.fast_trace.detach().clone()
        if self.slow_trace is not None:
            out[f"{prefix}.slow_trace"] = self.slow_trace.detach().clone()
        return out

    def load_tensors(self, tensors: Dict[str, torch.Tensor], prefix: str) -> None:
        """Restore trace buffers from deserialized tensors."""
        fk = f"{prefix}.fast_trace"
        sk = f"{prefix}.slow_trace"
        self.fast_trace = tensors[fk].clone() if fk in tensors else None
        self.slow_trace = tensors[sk].clone() if sk in tensors else None


class KolenPollackLinear(nn.Module):
    """Linear layer with Kolen-Pollack (KP) feedback weight symmetrization.

    Maintains a forward weight matrix W (out_features, in_features) and an
    independent feedback matrix B (out_features, in_features). Both receive
    the same local update and shared weight decay, causing (W - B) -> 0
    exponentially without weight transport or backpropagation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        trace_decay_fast: float = 0.5,
        trace_decay_slow: float = 0.9,
        trace_mix: float = 0.3,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        self.feedback_weight = nn.Parameter(
            torch.empty((out_features, in_features), **factory_kwargs),
            requires_grad=False,
        )
        if bias:
            self.bias: Optional[nn.Parameter] = nn.Parameter(
                torch.empty(out_features, **factory_kwargs)
            )
        else:
            self.register_parameter("bias", None)

        self.weight_trace = SeparatedEligibilityTrace(
            decay_fast=trace_decay_fast,
            decay_slow=trace_decay_slow,
            slow_mix=trace_mix,
        )
        self.bias_trace = SeparatedEligibilityTrace(
            decay_fast=trace_decay_fast,
            decay_slow=trace_decay_slow,
            slow_mix=trace_mix,
        )
        self._last_input: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Initialize feedback weight independently so symmetry must emerge via KP
        nn.init.kaiming_uniform_(self.feedback_weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = max(self.in_features, 1)
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._last_input = x.detach()
        return F.linear(x, self.weight, self.bias)

    @torch.no_grad()
    def propagate_error(self, post_error: torch.Tensor) -> torch.Tensor:
        """Propagate local post-synaptic error backward using feedback_weight B."""
        return post_error @ self.feedback_weight

    @torch.no_grad()
    def compute_local_grad(
        self,
        post_error: torch.Tensor,
        pre_act: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute instantaneous local weight and bias gradients from (pre_act, post_error)."""
        act = self._last_input if pre_act is None else pre_act
        if act is None:
            raise RuntimeError("No cached pre-synaptic activation available for local update.")
        # Flatten leading batch/sequence dimensions if any
        act_2d = act.reshape(-1, self.in_features)
        err_2d = post_error.reshape(-1, self.out_features)
        batch_size = max(act_2d.shape[0], 1)
        grad_w = (err_2d.T @ act_2d) / float(batch_size)
        grad_b = err_2d.mean(dim=0) if self.bias is not None else None
        return grad_w, grad_b

    @torch.no_grad()
    def kp_step(
        self,
        post_error: torch.Tensor,
        lr: float,
        weight_decay: float = 1e-2,
        pre_act: Optional[torch.Tensor] = None,
        mdl_regularizer: Optional[VariationalMDLRegularizer] = None,
        preconditioned_grad_w: Optional[torch.Tensor] = None,
        memory_penalty_grad_w: Optional[torch.Tensor] = None,
        plasticity_scale: float = 1.0,
        grad_clip_norm: float = 5.0,
        use_trace: bool = True,
    ) -> Dict[str, float]:
        """Apply one Kolen-Pollack local update step to both W and B.

        Both W and B receive the exact same effective update and weight decay,
        guaranteeing device-agnostic convergence toward W == B.
        """
        if preconditioned_grad_w is None:
            grad_w, grad_b = self.compute_local_grad(post_error, pre_act=pre_act)
            eff_grad_w = grad_w
        else:
            eff_grad_w = preconditioned_grad_w
            if self.bias is not None:
                err_2d = post_error.reshape(-1, self.out_features)
                grad_b = err_2d.mean(dim=0)
            else:
                grad_b = None

        if use_trace:
            eff_grad_w = self.weight_trace.update(eff_grad_w)
            if grad_b is not None:
                grad_b = self.bias_trace.update(grad_b)

        if mdl_regularizer is not None:
            eff_grad_w = eff_grad_w + mdl_regularizer.grad(self.weight.data)

        if memory_penalty_grad_w is not None:
            eff_grad_w = eff_grad_w + memory_penalty_grad_w

        eff_grad_w = clip_update_norm(eff_grad_w, grad_clip_norm)
        eff_lr = float(lr) * float(plasticity_scale)
        decay_factor = max(0.0, 1.0 - eff_lr * float(weight_decay))

        # Synchronized KP update on both forward W and feedback B
        self.weight.data.mul_(decay_factor).add_(eff_grad_w, alpha=-eff_lr)
        self.feedback_weight.data.mul_(decay_factor).add_(eff_grad_w, alpha=-eff_lr)

        if self.bias is not None and grad_b is not None:
            grad_b = clip_update_norm(grad_b, grad_clip_norm)
            self.bias.data.add_(grad_b, alpha=-eff_lr)

        return {
            "update_norm": float(torch.linalg.vector_norm(eff_grad_w).item()),
            "symmetry_cos": self.symmetry_cosine(),
            "weight_finite": float(is_finite_tensor(self.weight.data)),
            "feedback_finite": float(is_finite_tensor(self.feedback_weight.data)),
        }

    @torch.no_grad()
    def sync_feedback_from_weight(self) -> None:
        """Align feedback_weight B directly with forward weight W (e.g., on BP -> ULLA handoff)."""
        self.feedback_weight.data.copy_(self.weight.data)

    @torch.no_grad()
    def symmetry_cosine(self) -> float:
        """Compute cosine similarity between forward weight W and feedback weight B."""
        w_flat = self.weight.data.reshape(-1)
        b_flat = self.feedback_weight.data.reshape(-1)
        denom = torch.linalg.vector_norm(w_flat) * torch.linalg.vector_norm(b_flat)
        if denom.item() <= 1e-12:
            return 0.0
        return float(torch.dot(w_flat, b_flat).item() / denom.item())

    @torch.no_grad()
    def symmetry_l2_diff(self) -> float:
        """Compute Frobenius norm ||W - B||_F."""
        return float(torch.linalg.vector_norm(self.weight.data - self.feedback_weight.data).item())
