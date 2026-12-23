"""Unified RSB-6 backbone (6-layer Pre-LN Residual Recurrent-MLP) and BP-Frozen-Wrapper.

Supports both standard backpropagation and ULLA local learning (KP symmetrization,
block K-FAC + memory curvature, variational MDL, separated eligibility traces,
True Fisher block MDL pruning, and zero-contribution block growth).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ulla.core import (
    KolenPollackLinear,
    ULLAConfig,
    VariationalMDLRegularizer,
    is_finite_tensor,
)
from ulla.curvature import (
    BlockKFACMemoryCurvature,
    CurvatureConfig,
    block_mdl_prune_indices,
    prune_linear_pair_blocks,
    zero_contribution_grow_pair,
)
from ulla.gate import SurpriseChangePointGate


def _gelu_deriv(x: torch.Tensor) -> torch.Tensor:
    """Fast local derivative approximation for GELU (exact tanh approximation)."""
    # PyTorch GELU exact derivative: Phi(x) + x * phi(x)
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    cdf = 0.5 * (1.0 + torch.erf(x * inv_sqrt2))
    pdf = inv_sqrt2pi * torch.exp(-0.5 * x * x)
    return cdf + x * pdf


class RSBBlock(nn.Module):
    """Single Pre-LN Residual Recurrent-MLP block.

    Architecture:
        u = LayerNorm(x)
        h_mlp = fc2(GELU(fc1(u)))          # fc1: d -> hidden, fc2: hidden -> d
        h_rec = tanh(rec_proj(u + 0.5*s))  # lightweight recurrent state mixing
        y = x + h_mlp + rec_scale * h_rec
    """

    def __init__(
        self,
        d_model: int = 256,
        block_width: int = 256,
        mlp_mult: int = 2,
        block_size: int = 32,
        min_width: int = 64,
        max_width: int = 256,
        rec_scale: float = 0.25,
        curvature_cfg: Optional[CurvatureConfig] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.block_width = int(block_width)
        self.mlp_mult = int(mlp_mult)
        self.block_size = int(block_size)
        self.min_width = int(min_width)
        self.max_width = int(max_width)
        self.rec_scale = float(rec_scale)

        hidden_dim = self.block_width * self.mlp_mult
        self.norm = nn.LayerNorm(self.d_model)
        self.fc1 = KolenPollackLinear(self.d_model, hidden_dim, bias=True)
        self.fc2 = KolenPollackLinear(hidden_dim, self.d_model, bias=True)
        self.rec_proj = KolenPollackLinear(self.d_model, self.d_model, bias=True)

        cfg = curvature_cfg or CurvatureConfig(block_size=self.block_size)
        self.curv_fc1 = BlockKFACMemoryCurvature(cfg)
        self.curv_fc2 = BlockKFACMemoryCurvature(cfg)
        self.curv_rec = BlockKFACMemoryCurvature(cfg)

        # Cached activations for local learning (detached, no autograd graph)
        self._cache_u: Optional[torch.Tensor] = None
        self._cache_pre_act: Optional[torch.Tensor] = None
        self._cache_post_act: Optional[torch.Tensor] = None
        self._cache_rec_in: Optional[torch.Tensor] = None
        self._cache_rec_out: Optional[torch.Tensor] = None

    @property
    def hidden_dim(self) -> int:
        return self.fc1.out_features

    def forward(
        self,
        x: torch.Tensor,
        rec_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.norm(x)
        pre_act = self.fc1(u)
        post_act = F.gelu(pre_act)
        h_mlp = self.fc2(post_act)

        if rec_state is None:
            rec_in = u
        else:
            rec_in = u + 0.5 * rec_state
        h_rec = torch.tanh(self.rec_proj(rec_in))
        y = x + h_mlp + self.rec_scale * h_rec

        self._cache_u = u.detach()
        self._cache_pre_act = pre_act.detach()
        self._cache_post_act = post_act.detach()
        self._cache_rec_in = rec_in.detach()
        self._cache_rec_out = h_rec.detach()
        return y, h_rec

    @torch.no_grad()
    def local_backward_and_update(
        self,
        delta_y: torch.Tensor,
        cfg: ULLAConfig,
        mdl_reg: VariationalMDLRegularizer,
        plasticity_scale: float = 1.0,
        use_curvature: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Propagate local error through the residual block and apply KP + K-FAC updates."""
        assert (
            self._cache_u is not None
            and self._cache_pre_act is not None
            and self._cache_post_act is not None
            and self._cache_rec_in is not None
            and self._cache_rec_out is not None
        )

        # Branch 1: MLP path (fc2 -> GELU -> fc1)
        delta_post = self.fc2.propagate_error(delta_y)
        delta_pre = delta_post * _gelu_deriv(self._cache_pre_act)
        delta_u_mlp = self.fc1.propagate_error(delta_pre)

        # Branch 2: Recurrent path (rec_proj)
        delta_rec_pre = (delta_y * self.rec_scale) * (1.0 - self._cache_rec_out * self._cache_rec_out)
        delta_u_rec = self.rec_proj.propagate_error(delta_rec_pre)

        # Residual pass-through error
        delta_x = delta_y + 0.5 * (delta_u_mlp + delta_u_rec)

        # Update curvature and apply KP local updates
        metrics: Dict[str, float] = {}
        for name, layer, pre_a, post_e, curv in (
            ("fc2", self.fc2, self._cache_post_act, delta_y, self.curv_fc2),
            ("fc1", self.fc1, self._cache_u, delta_pre, self.curv_fc1),
            ("rec", self.rec_proj, self._cache_rec_in, delta_rec_pre, self.curv_rec),
        ):
            precond_g = None
            mem_pen = None
            if use_curvature:
                curv.update(pre_a, post_e)
                raw_gw, _ = layer.compute_local_grad(post_e, pre_act=pre_a)
                precond_g = curv.precondition_grad(
                    raw_gw, damping=cfg.damping, mem_strength=cfg.mem_strength
                )
                mem_pen = curv.memory_penalty_grad(layer.weight.data, strength=cfg.mem_strength)

            step_info = layer.kp_step(
                post_error=post_e,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                pre_act=pre_a,
                mdl_regularizer=mdl_reg,
                preconditioned_grad_w=precond_g,
                memory_penalty_grad_w=mem_pen,
                plasticity_scale=plasticity_scale,
                grad_clip_norm=cfg.grad_clip_norm,
                use_trace=True,
            )
            metrics[f"{name}_sym"] = step_info["symmetry_cos"]
            metrics[f"{name}_finite"] = step_info["weight_finite"]

        return delta_x, metrics

    @torch.no_grad()
    def sync_feedback_weights(self) -> None:
        self.fc1.sync_feedback_from_weight()
        self.fc2.sync_feedback_from_weight()
        self.rec_proj.sync_feedback_from_weight()

    @torch.no_grad()
    def estimate_curvature_only(self, delta_y: torch.Tensor) -> torch.Tensor:
        """Propagate local error and update K-FAC curvature buffers without modifying weights."""
        assert (
            self._cache_u is not None
            and self._cache_pre_act is not None
            and self._cache_post_act is not None
            and self._cache_rec_in is not None
            and self._cache_rec_out is not None
        )
        delta_post = self.fc2.propagate_error(delta_y)
        delta_pre = delta_post * _gelu_deriv(self._cache_pre_act)
        delta_u_mlp = self.fc1.propagate_error(delta_pre)

        delta_rec_pre = (delta_y * self.rec_scale) * (1.0 - self._cache_rec_out * self._cache_rec_out)
        delta_u_rec = self.rec_proj.propagate_error(delta_rec_pre)
        delta_x = delta_y + 0.5 * (delta_u_mlp + delta_u_rec)

        self.curv_fc2.update(self._cache_post_act, delta_y)
        self.curv_fc1.update(self._cache_u, delta_pre)
        self.curv_rec.update(self._cache_rec_in, delta_rec_pre)
        return delta_x

    @torch.no_grad()
    def propagate_mc_fisher_scores(self, delta_y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Propagate Monte-Carlo score vector and return (delta_x, fc1_group_true_fisher_scores)."""
        assert (
            self._cache_u is not None
            and self._cache_pre_act is not None
            and self._cache_rec_out is not None
        )
        delta_post = self.fc2.propagate_error(delta_y)
        delta_pre = delta_post * _gelu_deriv(self._cache_pre_act)
        delta_u_mlp = self.fc1.propagate_error(delta_pre)

        delta_rec_pre = (delta_y * self.rec_scale) * (1.0 - self._cache_rec_out * self._cache_rec_out)
        delta_u_rec = self.rec_proj.propagate_error(delta_rec_pre)
        delta_x = delta_y + 0.5 * (delta_u_mlp + delta_u_rec)

        # True Fisher diagonal for fc1 from MC-sampled score vector delta_pre
        g_sq = (delta_pre.detach().float() ** 2).mean(dim=0)  # (hidden_dim,)
        a_sq = (self._cache_u.detach().float() ** 2).mean(dim=0)  # (d_model,)
        fisher_diag = torch.outer(g_sq, a_sq)
        quad = 0.5 * fisher_diag * (self.fc1.weight.detach().float() ** 2)
        unit = self.block_size * self.mlp_mult
        n_groups = self.block_width // self.block_size
        group_scores = torch.zeros(n_groups, device=self.fc1.weight.device, dtype=torch.float32)
        for k in range(n_groups):
            s = k * unit
            e = min(self.fc1.out_features, (k + 1) * unit)
            group_scores[k] = quad[s:e].sum()
        return delta_x, group_scores

    @torch.no_grad()
    def consolidate_memory(self) -> None:
        self.curv_fc1.consolidate_memory(self.fc1.weight.data)
        self.curv_fc2.consolidate_memory(self.fc2.weight.data)
        self.curv_rec.consolidate_memory(self.rec_proj.weight.data)

    @torch.no_grad()
    def grow_blocks(
        self,
        add_blocks: int = 1,
        init_std: float = 0.02,
        generator: Optional[torch.Generator] = None,
    ) -> bool:
        """Zero-contribution growth of MLP width while preserving existing memory curvature."""
        if self.block_width >= self.max_width or add_blocks <= 0:
            return False
        add_w = min(add_blocks * self.block_size, self.max_width - self.block_width)
        if add_w <= 0:
            return False
        add_hidden = add_w * self.mlp_mult
        max_hidden = self.max_width * self.mlp_mult
        self.fc1, self.fc2 = zero_contribution_grow_pair(
            self.fc1,
            self.fc2,
            add_width=add_hidden,
            max_width=max_hidden,
            init_std=init_std,
            generator=generator,
        )
        self.block_width = self.fc1.out_features // self.mlp_mult
        # Preserve existing block curvature and consolidated memory anchors via padding
        self.curv_fc1.resize_for_growth(
            new_out_dim=self.fc1.out_features,
            new_in_dim=self.fc1.in_features,
            new_weight=self.fc1.weight.data,
        )
        self.curv_fc2.resize_for_growth(
            new_out_dim=self.fc2.out_features,
            new_in_dim=self.fc2.in_features,
            new_weight=self.fc2.weight.data,
        )
        return True

    @torch.no_grad()
    def prune_blocks(
        self,
        mdl_threshold: float = 1e-3,
        max_prune_blocks: int = 1,
        group_scores_override: Optional[torch.Tensor] = None,
    ) -> int:
        """Block MDL pruning of MLP hidden blocks while preserving surviving memory curvature."""
        if self.block_width <= self.min_width:
            return 0
        unit = self.block_size * self.mlp_mult
        n_groups = self.block_width // self.block_size
        if group_scores_override is not None and group_scores_override.numel() == n_groups:
            group_scores = group_scores_override
        else:
            raw_scores = self.curv_fc1.empirical_kfac_block_scores(self.fc1.weight.data)
            if raw_scores.numel() < n_groups * self.mlp_mult:
                return 0
            group_scores = (
                raw_scores[: n_groups * self.mlp_mult].reshape(n_groups, self.mlp_mult).sum(dim=1)
            )
        min_groups = max(1, self.min_width // self.block_size)
        prune_idx = block_mdl_prune_indices(
            group_scores,
            block_size=unit,
            mdl_threshold=mdl_threshold,
            min_blocks=min_groups,
            max_prune_per_step=max_prune_blocks,
        )
        if not prune_idx:
            return 0

        old_hidden = self.fc1.out_features
        n_kfac_blks = old_hidden // self.block_size
        pruned_set = set(prune_idx)
        keep_kfac_blocks = [k for k in range(n_kfac_blks) if (k // self.mlp_mult) not in pruned_set]
        keep_mask = torch.ones(old_hidden, dtype=torch.bool, device=self.fc1.weight.device)
        for blk in prune_idx:
            s = blk * unit
            e = min(old_hidden, (blk + 1) * unit)
            keep_mask[s:e] = False

        self.fc1, self.fc2 = prune_linear_pair_blocks(
            self.fc1,
            self.fc2,
            prune_blocks=prune_idx,
            block_size=unit,
        )
        self.block_width = self.fc1.out_features // self.mlp_mult
        # Preserve surviving block curvature and consolidated memory anchors via slicing
        self.curv_fc1.resize_for_prune(
            keep_out_blocks=keep_kfac_blocks,
            keep_out_mask=keep_mask,
        )
        self.curv_fc2.resize_for_prune(
            keep_in_blocks=keep_kfac_blocks,
            keep_in_mask=keep_mask,
        )
        return len(prune_idx)


class RSB6Model(nn.Module):
    """6-layer Pre-LN Residual Recurrent-MLP (RSB-6) unified benchmark backbone.

    Standard width: d_model=256, block_width=256 (approx 1.99M forward params).
    Dynamic ULLA width: initial block_width=192, dynamic range [64, 256] in steps of 32.
    """

    def __init__(
        self,
        in_dim: int = 64,
        num_classes: int = 16,
        d_model: int = 256,
        block_width: int = 256,
        num_layers: int = 6,
        mlp_mult: int = 2,
        block_size: int = 32,
        min_width: int = 64,
        max_width: int = 256,
        curvature_cfg: Optional[CurvatureConfig] = None,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.block_size = int(block_size)
        self.min_width = int(min_width)
        self.max_width = int(max_width)

        self.input_proj = KolenPollackLinear(self.in_dim, self.d_model, bias=True)
        self.blocks = nn.ModuleList(
            [
                RSBBlock(
                    d_model=self.d_model,
                    block_width=block_width,
                    mlp_mult=mlp_mult,
                    block_size=block_size,
                    min_width=min_width,
                    max_width=max_width,
                    curvature_cfg=curvature_cfg,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.head = KolenPollackLinear(self.d_model, self.num_classes, bias=True)

        cfg = curvature_cfg or CurvatureConfig(block_size=self.block_size)
        self.curv_in = BlockKFACMemoryCurvature(cfg)
        self.curv_head = BlockKFACMemoryCurvature(cfg)

        self._cache_x: Optional[torch.Tensor] = None
        self._cache_feat: Optional[torch.Tensor] = None
        self._transition_boost_remaining: int = 0
        self._transition_boost_total: int = 0
        self._transition_boost_peak: float = 1.0
        self._local_steps: int = 0
        self._structural_score_period: int = 10
        self._last_structural_score_step: int = -1
        self._cached_mc_scores: Optional[List[torch.Tensor]] = None

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        self._cache_x = x.detach()
        h = self.input_proj(x)
        rec_state: Optional[torch.Tensor] = None
        for blk in self.blocks:
            h, rec_state = blk(h, rec_state=rec_state)
        feat = self.final_norm(h)
        self._cache_feat = feat.detach()
        logits = self.head(feat)
        if return_features:
            return logits, feat
        return logits

    def forward_param_count(self) -> int:
        """Count forward-pass parameters (excluding KP feedback_weight buffers)."""
        total = 0
        for name, p in self.named_parameters():
            if "feedback_weight" in name:
                continue
            total += p.numel()
        return int(total)

    def active_block_widths(self) -> List[int]:
        return [int(blk.block_width) for blk in self.blocks]

    def all_parameters_finite(self) -> bool:
        for p in self.parameters():
            if not is_finite_tensor(p.data):
                return False
        return True

    @torch.no_grad()
    def sync_feedback_weights(self) -> None:
        """Align all KP feedback_weight buffers with current forward weights."""
        self.input_proj.sync_feedback_from_weight()
        self.head.sync_feedback_from_weight()
        for blk in self.blocks:
            blk.sync_feedback_weights()

    @torch.no_grad()
    def consolidate_all_memory(self) -> None:
        self.curv_in.consolidate_memory(self.input_proj.weight.data)
        self.curv_head.consolidate_memory(self.head.weight.data)
        for blk in self.blocks:
            blk.consolidate_memory()

    def trigger_transition_boost(self, boost_factor: float, boost_steps: int) -> None:
        """Arm a finite-step gentle LR boost (linearly decaying back to 1.0)."""
        steps = int(boost_steps)
        factor = float(boost_factor)
        if steps > 0 and factor > 1.0:
            self._transition_boost_remaining = steps
            self._transition_boost_total = steps
            self._transition_boost_peak = factor

    def _consume_transition_lr_multiplier(self) -> float:
        """Consume one step of the finite transition LR boost schedule."""
        if self._transition_boost_remaining <= 0 or self._transition_boost_total <= 0:
            return 1.0
        progress = float(self._transition_boost_remaining) / float(self._transition_boost_total)
        mult = 1.0 + (self._transition_boost_peak - 1.0) * progress
        self._transition_boost_remaining -= 1
        return float(mult)

    @torch.no_grad()
    def prepare_ulla_transition(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        cfg: Optional[ULLAConfig] = None,
    ) -> None:
        """Prepare a BP-trained backbone for ULLA online adaptation.

        1. Aligns feedback_weight B <- W across all KP layers so local error
           propagation starts symmetrically aligned.
        2. Estimates block K-FAC curvature on representative batch (x, targets)
           without modifying model weights.
        3. Consolidates estimated curvature and current weights into persistent
           memory anchors (a_mem, g_mem, anchor_weight).
        4. Arms finite-step gentle transition LR boost for post-handoff adaptation.
        """
        self.sync_feedback_weights()
        logits = self.forward(x)
        assert isinstance(logits, torch.Tensor)
        probs = torch.softmax(logits, dim=-1)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).to(probs.dtype)
        delta_out = probs - one_hot

        assert self._cache_feat is not None and self._cache_x is not None
        self.curv_head.update(self._cache_feat, delta_out)
        delta_h = self.head.propagate_error(delta_out)
        for blk in reversed(self.blocks):
            delta_h = blk.estimate_curvature_only(delta_h)
        self.curv_in.update(self._cache_x, delta_h)
        self.consolidate_all_memory()

        eff_cfg = cfg or ULLAConfig()
        self.trigger_transition_boost(
            eff_cfg.transition_lr_boost, eff_cfg.transition_boost_steps
        )

    @torch.no_grad()
    def compute_mc_true_fisher_block_scores(
        self,
        logits: torch.Tensor,
        num_samples: int = 2,
        generator: Optional[torch.Generator] = None,
    ) -> List[torch.Tensor]:
        """Compute Monte-Carlo True Fisher group scores for each RSBBlock via y_hat ~ p_theta(y|x)."""
        probs = torch.softmax(logits.detach().float(), dim=-1)
        n_samples = max(int(num_samples), 1)
        accum: List[Optional[torch.Tensor]] = [None] * len(self.blocks)
        for _ in range(n_samples):
            sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            one_hot = torch.zeros_like(probs)
            one_hot.scatter_(1, sampled.unsqueeze(1), 1.0)
            delta_mc = (probs - one_hot).to(logits.dtype)
            delta_h = self.head.propagate_error(delta_mc)
            for idx in range(len(self.blocks) - 1, -1, -1):
                delta_h, g_scores = self.blocks[idx].propagate_mc_fisher_scores(delta_h)
                if accum[idx] is None:
                    accum[idx] = g_scores
                else:
                    assert accum[idx] is not None
                    accum[idx] = accum[idx] + g_scores
        return [
            (s / float(n_samples)) if s is not None else torch.zeros(1, device=logits.device)
            for s in accum
        ]

    @torch.no_grad()
    def local_step(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        cfg: ULLAConfig,
        mdl_reg: VariationalMDLRegularizer,
        gate: Optional[SurpriseChangePointGate] = None,
        use_curvature: bool = True,
        allow_structural: bool = False,
        mdl_prune_threshold: float = 1e-4,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, float]:
        """Execute one full ULLA local learning step without backpropagation."""
        logits = self.forward(x)
        assert isinstance(logits, torch.Tensor)
        loss = F.cross_entropy(logits, targets)
        loss_val = float(loss.item())

        if not math.isfinite(loss_val):
            return {
                "loss": loss_val,
                "acc": 0.0,
                "change_point": 0.0,
                "plasticity": 0.0,
                "finite": 0.0,
                "mean_sym": 0.0,
            }

        self._local_steps += 1
        plasticity = 1.0
        change_point = False
        if gate is not None:
            g_out = gate.observe(loss_val)
            plasticity = g_out.plasticity_scale
            change_point = g_out.change_point
            if g_out.consolidate_memory and use_curvature:
                self.consolidate_all_memory()
            if change_point and cfg.transition_boost_steps > 0 and cfg.transition_lr_boost > 1.0:
                self.trigger_transition_boost(
                    cfg.transition_lr_boost, cfg.transition_boost_steps
                )

        lr_boost = self._consume_transition_lr_multiplier()
        if plasticity < 1.0:
            # Never override extreme-spike suppression from the gate
            eff_plasticity = plasticity
        elif change_point:
            eff_plasticity = max(plasticity, lr_boost)
        else:
            eff_plasticity = plasticity * lr_boost

        # Output layer local error: d(CE)/d(logits) = softmax(logits) - one_hot(targets)
        probs = torch.softmax(logits, dim=-1)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).to(probs.dtype)
        delta_out = probs - one_hot

        assert self._cache_feat is not None and self._cache_x is not None

        # Propagate error from head to final_norm output
        delta_h = self.head.propagate_error(delta_out)

        # Update output head
        head_precond = None
        head_mem = None
        if use_curvature:
            self.curv_head.update(self._cache_feat, delta_out)
            raw_hw, _ = self.head.compute_local_grad(delta_out, pre_act=self._cache_feat)
            head_precond = self.curv_head.precondition_grad(
                raw_hw, damping=cfg.damping, mem_strength=cfg.mem_strength
            )
            head_mem = self.curv_head.memory_penalty_grad(
                self.head.weight.data, strength=cfg.mem_strength
            )

        head_info = self.head.kp_step(
            post_error=delta_out,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            pre_act=self._cache_feat,
            mdl_regularizer=mdl_reg,
            preconditioned_grad_w=head_precond,
            memory_penalty_grad_w=head_mem,
            plasticity_scale=eff_plasticity,
            grad_clip_norm=cfg.grad_clip_norm,
            use_trace=True,
        )

        sym_vals = [head_info["symmetry_cos"]]
        # Propagate locally through RSB blocks in reverse order
        for blk in reversed(self.blocks):
            delta_h, blk_metrics = blk.local_backward_and_update(
                delta_y=delta_h,
                cfg=cfg,
                mdl_reg=mdl_reg,
                plasticity_scale=eff_plasticity,
                use_curvature=use_curvature,
            )
            sym_vals.append(blk_metrics["fc1_sym"])
            sym_vals.append(blk_metrics["fc2_sym"])

        # Update input projection
        in_precond = None
        in_mem = None
        if use_curvature:
            self.curv_in.update(self._cache_x, delta_h)
            raw_iw, _ = self.input_proj.compute_local_grad(delta_h, pre_act=self._cache_x)
            in_precond = self.curv_in.precondition_grad(
                raw_iw, damping=cfg.damping, mem_strength=cfg.mem_strength
            )
            in_mem = self.curv_in.memory_penalty_grad(
                self.input_proj.weight.data, strength=cfg.mem_strength
            )

        in_info = self.input_proj.kp_step(
            post_error=delta_h,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            pre_act=self._cache_x,
            mdl_regularizer=mdl_reg,
            preconditioned_grad_w=in_precond,
            memory_penalty_grad_w=in_mem,
            plasticity_scale=eff_plasticity,
            grad_clip_norm=cfg.grad_clip_norm,
            use_trace=True,
        )
        sym_vals.append(in_info["symmetry_cos"])

        # Structural plasticity on change-point only (skip score recomputation on normal steps)
        grew = 0
        pruned = 0
        structural_scores_computed = 0
        if allow_structural and change_point:
            for blk in self.blocks:
                if blk.block_width < blk.max_width:
                    if blk.grow_blocks(add_blocks=1, generator=generator):
                        grew += 1
                        self._cached_mc_scores = None
                        break
            if grew == 0:
                needs_score_refresh = (
                    self._cached_mc_scores is None
                    or (self._local_steps - self._last_structural_score_step)
                    >= self._structural_score_period
                )
                if needs_score_refresh:
                    self._cached_mc_scores = self.compute_mc_true_fisher_block_scores(
                        logits, num_samples=2, generator=generator
                    )
                    self._last_structural_score_step = self._local_steps
                    structural_scores_computed = 1
                assert self._cached_mc_scores is not None
                for idx, blk in enumerate(self.blocks):
                    n_p = blk.prune_blocks(
                        mdl_threshold=mdl_prune_threshold,
                        max_prune_blocks=1,
                        group_scores_override=self._cached_mc_scores[idx],
                    )
                    if n_p > 0:
                        pruned += n_p
                        self._cached_mc_scores = None
                        break

        preds = logits.argmax(dim=-1)
        acc = float((preds == targets).float().mean().item())
        return {
            "loss": loss_val,
            "acc": acc,
            "change_point": float(change_point),
            "plasticity": float(eff_plasticity),
            "lr_boost": float(lr_boost),
            "finite": float(self.all_parameters_finite()),
            "mean_sym": float(sum(sym_vals) / max(len(sym_vals), 1)),
            "grew_blocks": float(grew),
            "pruned_blocks": float(pruned),
            "structural_scores_computed": float(structural_scores_computed),
        }

    @staticmethod
    def _linear_kfac_flops(
        in_dim: int,
        out_dim: int,
        batch_size: int,
        block_size: int,
        has_memory: bool = True,
        recompute_inv: bool = True,
    ) -> int:
        """Estimate FLOPs for block K-FAC covariance update, optional inverse recomputation,
        cached block matmul preconditioning, and memory penalty."""
        b = max(int(block_size), 1)
        n_in_blk = (in_dim + b - 1) // b
        n_out_blk = (out_dim + b - 1) // b
        padded_in = n_in_blk * b
        padded_out = n_out_blk * b

        # 1) Block covariance updates: bmm(x_blk^T, x_blk) for A and G
        cov_flops = 2 * batch_size * (padded_in + padded_out) * b
        # 2) Block matrix inversion (LU + inversion) only on inverse-refresh steps
        inv_flops = int(2.0 * (n_out_blk + n_in_blk) * (b ** 3)) if recompute_inv else 0
        # 3) Cached block matmul preconditioning: G_inv @ grad @ A_inv
        precond_flops = 2 * (padded_out * in_dim + out_dim * padded_in) * b
        # 4) Memory penalty G_mem @ (W - W*) @ A_mem
        mem_flops = 2 * (padded_out * in_dim + out_dim * padded_in) * b if has_memory else 0
        return int(cov_flops + inv_flops + precond_flops + mem_flops)

    def estimate_structural_score_flops(
        self,
        batch_size: int,
        num_samples: int = 2,
    ) -> int:
        """Estimate FLOPs for Monte-Carlo True Fisher structural score propagation."""
        n_s = max(int(num_samples), 1)
        # Error propagation through head + all RSB blocks (no weight gradient matmul)
        macs = self.d_model * self.num_classes
        fisher_ops = 0
        for blk in self.blocks:
            h = blk.hidden_dim
            macs += (self.d_model * h) * 2 + (self.d_model * self.d_model)
            fisher_ops += 3 * h * self.d_model
        return int(n_s * (2 * batch_size * macs + fisher_ops))

    def estimate_step_flops(
        self,
        batch_size: int,
        include_update: bool = True,
        include_ulla_curvature: bool = False,
        include_structural_scores: bool = False,
        structural_mc_samples: int = 2,
        cfg: Optional[ULLAConfig] = None,
    ) -> int:
        """Estimate floating-point operations for one forward (+ update + optional K-FAC) step."""
        # 2 * MACs per linear layer
        macs = self.in_dim * self.d_model + self.d_model * self.num_classes
        for blk in self.blocks:
            h = blk.hidden_dim
            macs += (self.d_model * h) * 2 + (self.d_model * self.d_model)
        fwd_flops = 2 * batch_size * macs
        total = fwd_flops * 3 if include_update else fwd_flops

        if include_update and include_ulla_curvature:
            b = self.block_size
            damp = cfg.damping if cfg is not None else None
            mem_s = cfg.mem_strength if cfg is not None else None
            total += self._linear_kfac_flops(
                self.in_dim,
                self.d_model,
                batch_size,
                b,
                has_memory=self.curv_in.a_mem is not None,
                recompute_inv=self.curv_in.will_recompute_inv(
                    next_step=True, damping=damp, mem_strength=mem_s
                ),
            )
            total += self._linear_kfac_flops(
                self.d_model,
                self.num_classes,
                batch_size,
                b,
                has_memory=self.curv_head.a_mem is not None,
                recompute_inv=self.curv_head.will_recompute_inv(
                    next_step=True, damping=damp, mem_strength=mem_s
                ),
            )
            for blk in self.blocks:
                h = blk.hidden_dim
                total += self._linear_kfac_flops(
                    self.d_model,
                    h,
                    batch_size,
                    b,
                    has_memory=blk.curv_fc1.a_mem is not None,
                    recompute_inv=blk.curv_fc1.will_recompute_inv(
                        next_step=True, damping=damp, mem_strength=mem_s
                    ),
                )
                total += self._linear_kfac_flops(
                    h,
                    self.d_model,
                    batch_size,
                    b,
                    has_memory=blk.curv_fc2.a_mem is not None,
                    recompute_inv=blk.curv_fc2.will_recompute_inv(
                        next_step=True, damping=damp, mem_strength=mem_s
                    ),
                )
                total += self._linear_kfac_flops(
                    self.d_model,
                    self.d_model,
                    batch_size,
                    b,
                    has_memory=blk.curv_rec.a_mem is not None,
                    recompute_inv=blk.curv_rec.will_recompute_inv(
                        next_step=True, damping=damp, mem_strength=mem_s
                    ),
                )
        if include_structural_scores:
            total += self.estimate_structural_score_flops(
                batch_size, num_samples=structural_mc_samples
            )
        return int(total)


class BPFrozenWrapper(nn.Module):
    """Frozen RSB-6 backbone + lightweight trainable adapter head for Axis C comparison."""

    def __init__(self, backbone: RSB6Model, adapter_dim: int = 128) -> None:
        super().__init__()
        self.backbone = backbone
        self.adapter_dim = int(adapter_dim)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        d_model = backbone.d_model
        num_classes = backbone.num_classes
        self.adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, self.adapter_dim),
            nn.GELU(),
            nn.Linear(self.adapter_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            base_logits, feat = self.backbone(x, return_features=True)
        logits = base_logits + self.adapter(feat)
        if return_features:
            return logits, feat
        return logits

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.adapter.parameters() if p.requires_grad]

    def forward_param_count(self) -> int:
        adapter_params = sum(p.numel() for p in self.adapter.parameters())
        return self.backbone.forward_param_count() + int(adapter_params)

    def estimate_step_flops(self, batch_size: int, include_update: bool = True) -> int:
        """Frozen backbone executes forward-only; only adapter incurs backward/update FLOPs."""
        backbone_fwd = self.backbone.estimate_step_flops(batch_size, include_update=False)
        adapter_macs = (
            self.backbone.d_model * self.adapter_dim + self.adapter_dim * self.backbone.num_classes
        )
        adapter_fwd = 2 * batch_size * adapter_macs
        adapter_total = adapter_fwd * 3 if include_update else adapter_fwd
        return int(backbone_fwd + adapter_total)
