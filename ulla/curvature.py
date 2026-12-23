"""ULLA curvature & structural plasticity module:
- True Fisher block MDL pruning
- Zero-contribution block growth (initial output error <= 1e-6)
- Block-diagonal K-FAC + consolidated memory curvature synthesis
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ulla.core import KolenPollackLinear


@dataclass
class CurvatureConfig:
    """Configuration for block K-FAC and memory curvature synthesis."""

    block_size: int = 32
    ema_decay: float = 0.95
    damping: float = 5e-2
    memory_weight: float = 0.15
    mem_strength: Optional[float] = None
    memory_decay: float = 0.9
    max_precond_scale: float = 10.0
    inv_period: int = 10

    def __post_init__(self) -> None:
        self.block_size = max(int(self.block_size), 1)
        self.damping = max(float(self.damping), 1e-8)
        if self.mem_strength is not None:
            self.memory_weight = float(self.mem_strength)
        else:
            self.mem_strength = float(self.memory_weight)
        self.inv_period = max(int(self.inv_period), 1)


def _pad_to_block(x: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, int]:
    """Pad last dimension of a 2D tensor to a multiple of block_size."""
    dim = x.shape[-1]
    rem = dim % block_size
    if rem == 0:
        return x, 0
    pad = block_size - rem
    padded = torch.zeros(
        (*x.shape[:-1], dim + pad),
        device=x.device,
        dtype=x.dtype,
    )
    padded[..., :dim] = x
    return padded, pad


def _block_matmul_left(blocks: torch.Tensor, mat: torch.Tensor, block_size: int) -> torch.Tensor:
    """Multiply block-diagonal matrix `blocks` (n_blk, b, b) on the left of `mat` (out, in)."""
    out_dim, in_dim = mat.shape
    n_blk = blocks.shape[0]
    padded_out = n_blk * block_size
    if padded_out == out_dim:
        m = mat
    else:
        m = torch.zeros((padded_out, in_dim), device=mat.device, dtype=mat.dtype)
        m[:out_dim] = mat
    m_blk = m.reshape(n_blk, block_size, in_dim)
    res = torch.bmm(blocks, m_blk).reshape(padded_out, in_dim)
    return res[:out_dim]


def _block_matmul_right(mat: torch.Tensor, blocks: torch.Tensor, block_size: int) -> torch.Tensor:
    """Multiply `mat` (out, in) on the right by block-diagonal matrix `blocks` (n_blk, b, b)."""
    out_dim, in_dim = mat.shape
    n_blk = blocks.shape[0]
    padded_in = n_blk * block_size
    if padded_in == in_dim:
        m = mat
    else:
        m = torch.zeros((out_dim, padded_in), device=mat.device, dtype=mat.dtype)
        m[:, :in_dim] = mat
    # (out, n_blk, b) -> (n_blk, out, b) @ (n_blk, b, b) -> (n_blk, out, b) -> (out, padded_in)
    m_blk = m.reshape(out_dim, n_blk, block_size).permute(1, 0, 2)
    res = torch.bmm(m_blk, blocks).permute(1, 0, 2).reshape(out_dim, padded_in)
    return res[:, :in_dim]


def _block_solve_left(blocks: torch.Tensor, mat: torch.Tensor, block_size: int) -> torch.Tensor:
    """Solve block-diagonal linear system blocks @ X = mat."""
    out_dim, in_dim = mat.shape
    n_blk = blocks.shape[0]
    padded_out = n_blk * block_size
    if padded_out == out_dim:
        m = mat
    else:
        m = torch.zeros((padded_out, in_dim), device=mat.device, dtype=mat.dtype)
        m[:out_dim] = mat
    m_blk = m.reshape(n_blk, block_size, in_dim)
    sol = torch.linalg.solve(blocks, m_blk).reshape(padded_out, in_dim)
    return sol[:out_dim]


def _block_solve_right(mat: torch.Tensor, blocks: torch.Tensor, block_size: int) -> torch.Tensor:
    """Solve X @ blocks = mat for symmetric SPD blocks via blocks @ X^T = mat^T."""
    sol_t = _block_solve_left(blocks, mat.T, block_size)
    return sol_t.T


class BlockKFACMemoryCurvature:
    """Block-diagonal K-FAC curvature estimator with consolidated memory curvature.

    Tracks current input covariance A_curr and output error covariance G_curr
    in block-diagonal form, and synthesizes them with consolidated memory
    curvatures (A_mem, G_mem) for continual learning protection.
    """

    def __init__(self, config: Optional[CurvatureConfig] = None) -> None:
        self.cfg = config or CurvatureConfig()
        self.a_curr: Optional[torch.Tensor] = None
        self.g_curr: Optional[torch.Tensor] = None
        self.a_mem: Optional[torch.Tensor] = None
        self.g_mem: Optional[torch.Tensor] = None
        self.anchor_weight: Optional[torch.Tensor] = None
        self.steps: int = 0
        self.consolidations: int = 0
        self.g_inv: Optional[torch.Tensor] = None
        self.a_inv: Optional[torch.Tensor] = None
        self._inv_dirty: bool = True
        self._cached_damping: Optional[float] = None
        self._cached_mem_strength: Optional[float] = None
        self._eye_cache: Optional[torch.Tensor] = None
        self.inv_recomputations: int = 0
        self._last_step_recomputed_inv: bool = False

    def invalidate_inv_cache(self) -> None:
        """Invalidate cached block-diagonal inverse factors."""
        self.g_inv = None
        self.a_inv = None
        self._inv_dirty = True
        self._cached_damping = None
        self._cached_mem_strength = None

    def reset(self) -> None:
        self.a_curr = None
        self.g_curr = None
        self.a_mem = None
        self.g_mem = None
        self.anchor_weight = None
        self.steps = 0
        self.consolidations = 0
        self.inv_recomputations = 0
        self._last_step_recomputed_inv = False
        self.invalidate_inv_cache()

    def _compute_block_cov(self, x: torch.Tensor) -> torch.Tensor:
        b = self.cfg.block_size
        x_2d = x.reshape(-1, x.shape[-1]).float()
        x_pad, _ = _pad_to_block(x_2d, b)
        n_samples = max(x_pad.shape[0], 1)
        n_blk = x_pad.shape[1] // b
        # (n_blk, N, b)
        x_blk = x_pad.reshape(n_samples, n_blk, b).permute(1, 0, 2)
        cov = torch.bmm(x_blk.transpose(1, 2), x_blk) / float(n_samples)
        return cov

    @torch.no_grad()
    def update(self, pre_act: torch.Tensor, post_err: torch.Tensor) -> None:
        """Update block-diagonal K-FAC statistics from (pre_act, post_err)."""
        if not (torch.isfinite(pre_act).all() and torch.isfinite(post_err).all()):
            return
        a_batch = self._compute_block_cov(pre_act)
        g_batch = self._compute_block_cov(post_err)
        if not (torch.isfinite(a_batch).all() and torch.isfinite(g_batch).all()):
            return
        decay = self.cfg.ema_decay

        if self.a_curr is None or self.a_curr.shape != a_batch.shape or self.a_curr.device != a_batch.device:
            self.a_curr = a_batch
            self._inv_dirty = True
        else:
            self.a_curr.mul_(decay).add_(a_batch, alpha=1.0 - decay)

        if self.g_curr is None or self.g_curr.shape != g_batch.shape or self.g_curr.device != g_batch.device:
            self.g_curr = g_batch
            self._inv_dirty = True
        else:
            self.g_curr.mul_(decay).add_(g_batch, alpha=1.0 - decay)

        self.steps += 1

    @torch.no_grad()
    def resize_for_growth(
        self,
        new_out_dim: int,
        new_in_dim: int,
        new_weight: Optional[torch.Tensor] = None,
    ) -> None:
        """Preserve existing current/memory curvature and anchor weights across block growth."""
        b = self.cfg.block_size
        n_out_blk = (int(new_out_dim) + b - 1) // b
        n_in_blk = (int(new_in_dim) + b - 1) // b

        def _pad_blocks(t: Optional[torch.Tensor], target_blks: int) -> Optional[torch.Tensor]:
            if t is None:
                return None
            old_blks = t.shape[0]
            if target_blks <= old_blks:
                return t[:target_blks].clone()
            out = torch.zeros((target_blks, b, b), device=t.device, dtype=t.dtype)
            out[:old_blks].copy_(t)
            return out

        self.a_curr = _pad_blocks(self.a_curr, n_in_blk)
        self.a_mem = _pad_blocks(self.a_mem, n_in_blk)
        self.g_curr = _pad_blocks(self.g_curr, n_out_blk)
        self.g_mem = _pad_blocks(self.g_mem, n_out_blk)

        if self.anchor_weight is not None:
            old_out, old_in = self.anchor_weight.shape
            if new_weight is not None and new_weight.shape == (new_out_dim, new_in_dim):
                new_anchor = new_weight.detach().to(
                    device=self.anchor_weight.device, dtype=self.anchor_weight.dtype
                ).clone()
            else:
                new_anchor = torch.zeros(
                    (new_out_dim, new_in_dim),
                    device=self.anchor_weight.device,
                    dtype=self.anchor_weight.dtype,
                )
            copy_out = min(old_out, int(new_out_dim))
            copy_in = min(old_in, int(new_in_dim))
            new_anchor[:copy_out, :copy_in].copy_(self.anchor_weight[:copy_out, :copy_in])
            self.anchor_weight = new_anchor
        self.invalidate_inv_cache()

    @torch.no_grad()
    def resize_for_prune(
        self,
        keep_out_blocks: Optional[List[int]] = None,
        keep_in_blocks: Optional[List[int]] = None,
        keep_out_mask: Optional[torch.Tensor] = None,
        keep_in_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Preserve surviving current/memory curvature and anchor weights across block pruning."""
        def _select_blocks(
            t: Optional[torch.Tensor], keep_idx: Optional[List[int]]
        ) -> Optional[torch.Tensor]:
            if t is None or keep_idx is None:
                return t
            valid = [i for i in keep_idx if 0 <= i < t.shape[0]]
            idx_t = torch.tensor(valid, device=t.device, dtype=torch.long)
            return t.index_select(0, idx_t).clone()

        self.g_curr = _select_blocks(self.g_curr, keep_out_blocks)
        self.g_mem = _select_blocks(self.g_mem, keep_out_blocks)
        self.a_curr = _select_blocks(self.a_curr, keep_in_blocks)
        self.a_mem = _select_blocks(self.a_mem, keep_in_blocks)

        if self.anchor_weight is not None:
            anc = self.anchor_weight
            if keep_out_mask is not None and keep_out_mask.shape[0] == anc.shape[0]:
                anc = anc[keep_out_mask.to(anc.device)]
            if keep_in_mask is not None and keep_in_mask.shape[0] == anc.shape[1]:
                anc = anc[:, keep_in_mask.to(anc.device)]
            self.anchor_weight = anc.clone()
        self.invalidate_inv_cache()

    @torch.no_grad()
    def consolidate_memory(self, weight: torch.Tensor) -> None:
        """Merge current curvature into persistent memory curvature and update anchor."""
        if self.a_curr is None or self.g_curr is None:
            return
        m_decay = self.cfg.memory_decay
        if self.a_mem is None or self.a_mem.shape != self.a_curr.shape or self.a_mem.device != self.a_curr.device:
            self.a_mem = self.a_curr.clone()
            self.g_mem = self.g_curr.clone()
        else:
            assert self.g_mem is not None
            self.a_mem.mul_(m_decay).add_(self.a_curr, alpha=1.0 - m_decay)
            self.g_mem.mul_(m_decay).add_(self.g_curr, alpha=1.0 - m_decay)
        self.anchor_weight = weight.detach().clone()
        self.consolidations += 1
        self._inv_dirty = True

    def _get_eye(self, device: torch.device) -> torch.Tensor:
        b = self.cfg.block_size
        if self._eye_cache is None or self._eye_cache.device != device or self._eye_cache.shape[-1] != b:
            self._eye_cache = torch.eye(b, device=device, dtype=torch.float32).unsqueeze(0)
        return self._eye_cache

    def will_recompute_inv(
        self,
        next_step: bool = False,
        damping: Optional[float] = None,
        mem_strength: Optional[float] = None,
    ) -> bool:
        """Return True if inverse factors will be recomputed on the current (or upcoming) step."""
        eff_damp = self.cfg.damping if damping is None else max(float(damping), 1e-8)
        eff_mem = self.cfg.memory_weight if mem_strength is None else float(mem_strength)
        if self.a_curr is None or self.g_curr is None:
            return True
        if self.g_inv is None or self.a_inv is None or self._inv_dirty:
            return True
        if self.g_inv.shape != self.g_curr.shape or self.a_inv.shape != self.a_curr.shape:
            return True
        if self.g_inv.device != self.g_curr.device or self.a_inv.device != self.a_curr.device:
            return True
        if self._cached_damping != eff_damp or self._cached_mem_strength != eff_mem:
            return True
        step_num = self.steps + 1 if next_step else self.steps
        period = max(int(self.cfg.inv_period), 1)
        return (step_num % period) == 0

    @torch.no_grad()
    def synthesize_blocks(
        self,
        damping: Optional[float] = None,
        mem_strength: Optional[float] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return damped synthesized (G_total, A_total) block-diagonal curvature matrices."""
        if self.a_curr is None or self.g_curr is None:
            return None, None
        eff_damp = self.cfg.damping if damping is None else max(float(damping), 1e-8)
        eff_mem = self.cfg.memory_weight if mem_strength is None else float(mem_strength)

        eye_a = self._get_eye(self.a_curr.device)
        eye_g = self._get_eye(self.g_curr.device)

        a_tot = self.a_curr.float() + eff_damp * eye_a
        g_tot = self.g_curr.float() + eff_damp * eye_g

        if eff_mem > 0.0:
            if self.a_mem is not None and self.a_mem.shape == a_tot.shape:
                a_tot = a_tot + eff_mem * self.a_mem.float()
            if self.g_mem is not None and self.g_mem.shape == g_tot.shape:
                g_tot = g_tot + eff_mem * self.g_mem.float()

        return g_tot, a_tot

    @torch.no_grad()
    def _get_or_update_inv_factors(
        self,
        damping: Optional[float] = None,
        mem_strength: Optional[float] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return cached (G_inv, A_inv), recomputing only every `inv_period` steps or when dirty."""
        if self.a_curr is None or self.g_curr is None:
            self._last_step_recomputed_inv = False
            return None, None

        if self.will_recompute_inv(next_step=False, damping=damping, mem_strength=mem_strength):
            g_tot, a_tot = self.synthesize_blocks(damping=damping, mem_strength=mem_strength)
            if g_tot is None or a_tot is None:
                self._last_step_recomputed_inv = False
                return None, None
            try:
                g_inv = torch.linalg.inv(g_tot)
                a_inv = torch.linalg.inv(a_tot)
            except RuntimeError:
                self._last_step_recomputed_inv = False
                return None, None
            if not (torch.isfinite(g_inv).all() and torch.isfinite(a_inv).all()):
                self._last_step_recomputed_inv = False
                return None, None
            self.g_inv = g_inv
            self.a_inv = a_inv
            self._inv_dirty = False
            self._cached_damping = self.cfg.damping if damping is None else max(float(damping), 1e-8)
            self._cached_mem_strength = self.cfg.memory_weight if mem_strength is None else float(mem_strength)
            self.inv_recomputations += 1
            self._last_step_recomputed_inv = True
        else:
            self._last_step_recomputed_inv = False

        return self.g_inv, self.a_inv

    @torch.no_grad()
    def precondition_grad(
        self,
        grad_w: torch.Tensor,
        damping: Optional[float] = None,
        mem_strength: Optional[float] = None,
    ) -> torch.Tensor:
        """Apply cached block K-FAC + memory curvature preconditioning to grad_w."""
        g_inv, a_inv = self._get_or_update_inv_factors(damping=damping, mem_strength=mem_strength)
        if g_inv is None or a_inv is None:
            return grad_w

        orig_dtype = grad_w.dtype
        gw = grad_w.float()
        b = self.cfg.block_size

        y = _block_matmul_left(g_inv, gw, b)
        pre = _block_matmul_right(y, a_inv, b)

        if not torch.isfinite(pre).all():
            return grad_w

        # Scale guard to prevent step amplification under tiny curvature (tensor-only, no host sync)
        raw_norm = torch.linalg.vector_norm(gw)
        pre_norm = torch.linalg.vector_norm(pre)
        max_norm = raw_norm * self.cfg.max_precond_scale + 1e-8
        scale = torch.clamp(max_norm / pre_norm.clamp_min(1e-12), max=1.0)
        pre = pre * scale

        return pre.to(orig_dtype)

    @torch.no_grad()
    def memory_penalty_grad(self, weight: torch.Tensor, strength: Optional[float] = None) -> torch.Tensor:
        """Compute continual learning anchor gradient G_mem @ (W - W*) @ A_mem."""
        if self.a_mem is None or self.g_mem is None or self.anchor_weight is None:
            return torch.zeros_like(weight)
        if self.anchor_weight.shape != weight.shape:
            return torch.zeros_like(weight)
        coeff = self.cfg.memory_weight if strength is None else float(strength)
        if coeff <= 0.0:
            return torch.zeros_like(weight)

        diff = (weight.detach() - self.anchor_weight.to(weight.device, weight.dtype)).float()
        b = self.cfg.block_size
        left = _block_matmul_left(self.g_mem.float(), diff, b)
        pen = _block_matmul_right(left, self.a_mem.float(), b)
        if not torch.isfinite(pen).all():
            return torch.zeros_like(weight)
        return (coeff * pen).to(weight.dtype)

    @torch.no_grad()
    def empirical_kfac_block_scores(self, weight: torch.Tensor) -> torch.Tensor:
        """Estimate block-level empirical K-FAC Fisher importance scores for output blocks.

        Using the Kronecker approximation F ≈ A ⊗ G built from observed label-error
        covariances, the quadratic form w_k^T F_k w_k for output block k equals
        tr(W_k^T G_k W_k A). For true Fisher (model-distribution sampling y ~ p_theta),
        use `compute_true_fisher_output_blocks` or propagate sampled score vectors.
        """
        out_dim, in_dim = weight.shape
        b = self.cfg.block_size
        n_out_blk = (out_dim + b - 1) // b
        w = weight.detach().float()

        if self.a_curr is None or self.g_curr is None:
            # Fallback to L2 energy per output block
            scores = torch.zeros(n_out_blk, device=weight.device, dtype=torch.float32)
            for k in range(n_out_blk):
                s = k * b
                e = min(out_dim, (k + 1) * b)
                scores[k] = 0.5 * (w[s:e] ** 2).sum()
            return scores

        g_tot, a_tot = self.synthesize_blocks()
        assert g_tot is not None and a_tot is not None
        # Compute G_tot @ W @ A_tot, then inner product with W per output block
        gw = _block_matmul_left(g_tot, w, b)
        gwa = _block_matmul_right(gw, a_tot, b)
        elem = 0.5 * (w * gwa)

        scores = torch.zeros(n_out_blk, device=weight.device, dtype=torch.float32)
        for k in range(n_out_blk):
            s = k * b
            e = min(out_dim, (k + 1) * b)
            scores[k] = elem[s:e].sum().clamp_min(0.0)
        return scores

    @torch.no_grad()
    def true_fisher_block_scores(self, weight: torch.Tensor) -> torch.Tensor:
        """Backward-compatible alias for `empirical_kfac_block_scores`."""
        return self.empirical_kfac_block_scores(weight)


@torch.no_grad()
def compute_true_fisher_output_blocks(
    logits: torch.Tensor,
    pre_act: torch.Tensor,
    weight: torch.Tensor,
    block_size: int = 32,
    num_samples: int = 4,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Compute true Fisher block scores by Monte-Carlo sampling y ~ p_theta(y|x).

    For a linear output head logits = pre_act @ W^T + b, the exact score vector
    for sampled label y_hat is (softmax(logits) - one_hot(y_hat)), yielding
    a true Fisher diagonal estimate without relying on ground-truth labels.
    """
    probs = torch.softmax(logits.detach().float(), dim=-1)
    batch_size, num_classes = probs.shape
    a_sq = (pre_act.detach().float() ** 2).mean(dim=0)  # (in_dim,)

    g_sq_accum = torch.zeros(num_classes, device=logits.device, dtype=torch.float32)
    for _ in range(max(num_samples, 1)):
        sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, sampled.unsqueeze(1), 1.0)
        score_out = probs - one_hot  # (N, C)
        g_sq_accum += (score_out ** 2).mean(dim=0)
    g_sq = g_sq_accum / float(max(num_samples, 1))

    # True Fisher diagonal F_{i,j} = E[g_i^2] * E[a_j^2]
    fisher_diag = torch.outer(g_sq, a_sq)
    quad = 0.5 * fisher_diag * (weight.detach().float() ** 2)

    n_blk = (num_classes + block_size - 1) // block_size
    scores = torch.zeros(n_blk, device=logits.device, dtype=torch.float32)
    for k in range(n_blk):
        s = k * block_size
        e = min(num_classes, (k + 1) * block_size)
        scores[k] = quad[s:e].sum()
    return scores


@torch.no_grad()
def block_mdl_prune_indices(
    block_scores: torch.Tensor,
    block_size: int = 32,
    mdl_threshold: float = 1e-3,
    min_blocks: int = 2,
    max_prune_per_step: int = 1,
) -> List[int]:
    """Select block indices to prune based on True Fisher block MDL criterion.

    A block k is eligible for pruning when its Fisher importance score falls
    below `mdl_threshold * block_size`, subject to keeping at least `min_blocks`.
    """
    n_blocks = int(block_scores.numel())
    if n_blocks <= min_blocks:
        return []

    budget = min(max_prune_per_step, n_blocks - min_blocks)
    cost = float(mdl_threshold) * float(block_size)
    # Sort ascending by score (least informative first)
    order = torch.argsort(block_scores, descending=False).tolist()
    to_prune: List[int] = []
    for idx in order:
        if len(to_prune) >= budget:
            break
        if float(block_scores[idx].item()) < cost:
            to_prune.append(int(idx))
    return sorted(to_prune)


@torch.no_grad()
def prune_linear_pair_blocks(
    layer_in: KolenPollackLinear,
    layer_out: KolenPollackLinear,
    prune_blocks: List[int],
    block_size: int = 32,
) -> Tuple[KolenPollackLinear, KolenPollackLinear]:
    """Physically prune specified hidden blocks between `layer_in` and `layer_out`."""
    if not prune_blocks:
        return layer_in, layer_out

    width = layer_in.out_features
    if layer_out.in_features != width:
        raise ValueError("layer_in.out_features must match layer_out.in_features.")

    keep_mask = torch.ones(width, dtype=torch.bool, device=layer_in.weight.device)
    for blk in prune_blocks:
        s = blk * block_size
        e = min(width, (blk + 1) * block_size)
        keep_mask[s:e] = False

    new_width = int(keep_mask.sum().item())
    if new_width <= 0:
        raise ValueError("Cannot prune all hidden units.")

    device = layer_in.weight.device
    dtype = layer_in.weight.dtype

    new_in = KolenPollackLinear(
        layer_in.in_features,
        new_width,
        bias=layer_in.bias is not None,
        device=device,
        dtype=dtype,
        trace_decay_fast=layer_in.weight_trace.decay_fast,
        trace_decay_slow=layer_in.weight_trace.decay_slow,
        trace_mix=layer_in.weight_trace.slow_mix,
    )
    new_in.weight.data.copy_(layer_in.weight.data[keep_mask])
    new_in.feedback_weight.data.copy_(layer_in.feedback_weight.data[keep_mask])
    if layer_in.bias is not None and new_in.bias is not None:
        new_in.bias.data.copy_(layer_in.bias.data[keep_mask])

    new_out = KolenPollackLinear(
        new_width,
        layer_out.out_features,
        bias=layer_out.bias is not None,
        device=device,
        dtype=dtype,
        trace_decay_fast=layer_out.weight_trace.decay_fast,
        trace_decay_slow=layer_out.weight_trace.decay_slow,
        trace_mix=layer_out.weight_trace.slow_mix,
    )
    new_out.weight.data.copy_(layer_out.weight.data[:, keep_mask])
    new_out.feedback_weight.data.copy_(layer_out.feedback_weight.data[:, keep_mask])
    if layer_out.bias is not None and new_out.bias is not None:
        new_out.bias.data.copy_(layer_out.bias.data)

    return new_in, new_out


@torch.no_grad()
def zero_contribution_grow_pair(
    layer_in: KolenPollackLinear,
    layer_out: KolenPollackLinear,
    add_width: int = 32,
    max_width: int = 256,
    init_std: float = 0.02,
    generator: Optional[torch.Generator] = None,
) -> Tuple[KolenPollackLinear, KolenPollackLinear]:
    """Grow hidden width between `layer_in` and `layer_out` with exact zero initial output error.

    New hidden units receive small random incoming weights (and zero bias) in `layer_in`,
    while their outgoing forward weights in `layer_out` are strictly zero-initialized.
    Outgoing feedback weights in `layer_out` receive small random values so local
    error signals can immediately train the newly grown block without perturbing
    the current network output (initial output error == 0 <= 1e-6).
    """
    old_width = layer_in.out_features
    if layer_out.in_features != old_width:
        raise ValueError("layer_in.out_features must match layer_out.in_features.")
    if add_width <= 0 or old_width >= max_width:
        return layer_in, layer_out

    actual_add = min(int(add_width), int(max_width) - old_width)
    new_width = old_width + actual_add
    device = layer_in.weight.device
    dtype = layer_in.weight.dtype

    new_in = KolenPollackLinear(
        layer_in.in_features,
        new_width,
        bias=layer_in.bias is not None,
        device=device,
        dtype=dtype,
        trace_decay_fast=layer_in.weight_trace.decay_fast,
        trace_decay_slow=layer_in.weight_trace.decay_slow,
        trace_mix=layer_in.weight_trace.slow_mix,
    )
    new_in.weight.data[:old_width].copy_(layer_in.weight.data)
    new_in.feedback_weight.data[:old_width].copy_(layer_in.feedback_weight.data)

    # Small random initialization for new incoming rows
    rand_in_w = torch.empty((actual_add, layer_in.in_features), device=device, dtype=dtype)
    rand_in_w.normal_(mean=0.0, std=init_std, generator=generator)
    rand_in_b = torch.empty((actual_add, layer_in.in_features), device=device, dtype=dtype)
    rand_in_b.normal_(mean=0.0, std=init_std, generator=generator)
    new_in.weight.data[old_width:].copy_(rand_in_w)
    new_in.feedback_weight.data[old_width:].copy_(rand_in_b)
    if layer_in.bias is not None and new_in.bias is not None:
        new_in.bias.data[:old_width].copy_(layer_in.bias.data)
        new_in.bias.data[old_width:].zero_()

    new_out = KolenPollackLinear(
        new_width,
        layer_out.out_features,
        bias=layer_out.bias is not None,
        device=device,
        dtype=dtype,
        trace_decay_fast=layer_out.weight_trace.decay_fast,
        trace_decay_slow=layer_out.weight_trace.decay_slow,
        trace_mix=layer_out.weight_trace.slow_mix,
    )
    new_out.weight.data[:, :old_width].copy_(layer_out.weight.data)
    # Strictly zero outgoing forward weights -> exact zero contribution at growth time
    new_out.weight.data[:, old_width:].zero_()

    new_out.feedback_weight.data[:, :old_width].copy_(layer_out.feedback_weight.data)
    rand_out_fb = torch.empty((layer_out.out_features, actual_add), device=device, dtype=dtype)
    rand_out_fb.normal_(mean=0.0, std=init_std, generator=generator)
    new_out.feedback_weight.data[:, old_width:].copy_(rand_out_fb)

    if layer_out.bias is not None and new_out.bias is not None:
        new_out.bias.data.copy_(layer_out.bias.data)

    return new_in, new_out
