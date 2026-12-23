"""3-axis benchmark runner comparing BP-Naive, BP-EWC, ULLA-Only, BP-ULLA-Hybrid,
and BP-Frozen-Wrapper on the unified RSB-6 backbone.

Usage:
    python -m ulla.benchmark.run_3axis --smoke --device cpu
    python -m ulla.benchmark.run_3axis --pilot --seed 42 --output-dir sandbox_outputs/ulla_pilot
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ulla.benchmark.models import BPFrozenWrapper, RSB6Model
from ulla.benchmark.profiler import VRAM_LIMIT_MIB, ComputeProfiler
from ulla.benchmark.tasks import (
    B2NonStationaryStream,
    compute_bwt,
    generate_a1_hierarchical,
    generate_b1_sequential_tasks,
    generate_c1_two_stage,
    harmonic_accuracy,
)
from ulla.core import ULLAConfig, VariationalMDLRegularizer
from ulla.curvature import CurvatureConfig
from ulla.gate import GateConfig, SurpriseChangePointGate

ARMS = (
    "BP-Naive",
    "BP-EWC",
    "ULLA-Only",
    "BP-ULLA-Hybrid",
    "BP-Frozen-Wrapper",
)


@dataclass
class RunScale:
    mode: str
    batch_size: int
    a1_steps: int
    a1_train_n: int
    a1_val_n: int
    b1_num_tasks: int
    b1_steps_per_task: int
    b1_train_n: int
    b1_eval_n: int
    b2_total_steps: int
    c1_stage1_steps: int
    c1_stage2_steps: int
    c1_total_train: int
    c1_eval_n: int
    probe_steps: int


def get_scale(mode: str) -> RunScale:
    if mode == "smoke":
        return RunScale(
            mode="smoke",
            batch_size=32,
            a1_steps=8,
            a1_train_n=256,
            a1_val_n=128,
            b1_num_tasks=2,
            b1_steps_per_task=6,
            b1_train_n=192,
            b1_eval_n=96,
            b2_total_steps=12,
            c1_stage1_steps=6,
            c1_stage2_steps=6,
            c1_total_train=256,
            c1_eval_n=128,
            probe_steps=10,
        )
    # pilot mode
    return RunScale(
        mode="pilot",
        batch_size=64,
        a1_steps=60,
        a1_train_n=1024,
        a1_val_n=256,
        b1_num_tasks=4,
        b1_steps_per_task=30,
        b1_train_n=512,
        b1_eval_n=192,
        b2_total_steps=80,
        c1_stage1_steps=40,
        c1_stage2_steps=40,
        c1_total_train=1024,
        c1_eval_n=256,
        probe_steps=30,
    )


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _iter_minibatches(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    steps: int,
    seed: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=gen)
        batches.append((x[idx], y[idx]))
    return batches


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        logits = model(xb)
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
        total += int(yb.numel())
    return float(correct / max(total, 1))


def evaluate_linear_probe(
    model: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    num_classes: int,
    device: torch.device,
    steps: int = 15,
    seed: int = 42,
) -> float:
    """Train a deterministic linear probe on frozen penultimate features."""
    model.eval()
    with torch.no_grad():
        _, tr_feat = model(train_x.to(device), return_features=True)
        _, te_feat = model(test_x.to(device), return_features=True)
    tr_feat = tr_feat.detach()
    te_feat = te_feat.detach()
    tr_y = train_y.to(device)
    te_y = test_y.to(device)

    set_deterministic_seed(seed + 777)
    probe = nn.Linear(tr_feat.shape[-1], num_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(probe(tr_feat), tr_y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = probe(te_feat).argmax(dim=-1)
        return float((preds == te_y).float().mean().item())


class OnlineEWCState:
    """Lightweight diagonal online EWC state for BP-EWC baseline."""

    def __init__(self, model: nn.Module, ewc_lambda: float = 15.0, decay: float = 0.9) -> None:
        self.ewc_lambda = float(ewc_lambda)
        self.decay = float(decay)
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor: Dict[str, torch.Tensor] = {}
        self._model = model

    def consolidate(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self._model.zero_grad(set_to_none=True)
        logits = self._model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        loss = F.cross_entropy(logits, y)
        loss.backward()
        for name, p in self._model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            f_cur = p.grad.detach().pow(2)
            if name in self.fisher:
                self.fisher[name] = self.decay * self.fisher[name] + (1.0 - self.decay) * f_cur
            else:
                self.fisher[name] = f_cur.clone()
            self.anchor[name] = p.detach().clone()
        self._model.zero_grad(set_to_none=True)

    def penalty(self) -> torch.Tensor:
        if not self.fisher:
            device = next(self._model.parameters()).device
            return torch.tensor(0.0, device=device)
        pen = torch.tensor(0.0, device=next(self._model.parameters()).device)
        for name, p in self._model.named_parameters():
            if name in self.fisher:
                pen = pen + (self.fisher[name] * (p - self.anchor[name]).pow(2)).sum()
        return 0.5 * self.ewc_lambda * pen


def _build_ulla_config(arm: str) -> ULLAConfig:
    """Build ULLAConfig with balanced memory curvature and hybrid transition LR boost."""
    is_hybrid = arm == "BP-ULLA-Hybrid"
    return ULLAConfig(
        lr=5e-3,
        weight_decay=1e-2,
        damping=5e-2,
        mem_strength=0.15,
        inv_period=10,
        transition_lr_boost=1.8 if is_hybrid else 1.0,
        transition_boost_steps=12 if is_hybrid else 0,
    )


def _build_backbone(arm: str, device: torch.device, seed: int) -> RSB6Model:
    set_deterministic_seed(seed)
    # ULLA dynamic structure starts at d0=192 with range [64, 256];
    # BP-Frozen-Wrapper uses d=224 so (backbone + adapter) never exceeds the standard d=256 budget.
    if arm == "ULLA-Only":
        init_width = 192
    elif arm == "BP-Frozen-Wrapper":
        init_width = 224
    else:
        init_width = 256
    ulla_cfg = _build_ulla_config(arm)
    model = RSB6Model(
        in_dim=64,
        num_classes=16,
        d_model=256,
        block_width=init_width,
        num_layers=6,
        mlp_mult=2,
        block_size=32,
        min_width=64,
        max_width=256,
        curvature_cfg=CurvatureConfig(
            block_size=32,
            damping=ulla_cfg.damping,
            mem_strength=ulla_cfg.mem_strength,
            inv_period=ulla_cfg.inv_period,
        ),
    ).to(device)
    return model


def _bp_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    ewc: Optional[OnlineEWCState] = None,
) -> Tuple[float, float, bool]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    loss = F.cross_entropy(logits, y)
    if ewc is not None:
        loss = loss + ewc.penalty()
    loss_val = float(loss.item())
    if not math.isfinite(loss_val):
        return loss_val, 0.0, False
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    preds = logits.detach().argmax(dim=-1)
    acc = float((preds == y).float().mean().item())
    finite = all(bool(torch.isfinite(p.data).all().item()) for p in model.parameters())
    return loss_val, acc, finite


def run_axis_a1(arm: str, scale: RunScale, device: torch.device, seed: int) -> Dict[str, Any]:
    data = generate_a1_hierarchical(
        seed=seed,
        n_train=scale.a1_train_n,
        n_val=scale.a1_val_n,
        n_probe_train=scale.a1_val_n,
        n_probe_test=scale.a1_val_n,
    )
    backbone = _build_backbone(arm, device, seed)
    ulla_cfg = _build_ulla_config(arm)
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    gate = SurpriseChangePointGate(GateConfig(warmup_steps=max(3, scale.a1_steps // 4)))

    model: nn.Module = backbone
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4
    )
    ewc = OnlineEWCState(model) if arm == "BP-EWC" else None
    profiler = ComputeProfiler(device=device, param_count=backbone.forward_param_count())
    freeze_step = max(1, scale.a1_steps // 2)
    is_frozen_wrapper = False

    batches = _iter_minibatches(data.train_x, data.train_y, scale.batch_size, scale.a1_steps, seed + 11)
    nan_steps = 0
    gen = torch.Generator(device=device).manual_seed(seed + 101)

    for step_idx, (xb, yb) in enumerate(batches):
        xb = xb.to(device)
        yb = yb.to(device)

        # BP-Frozen-Wrapper: pretrain backbone for first half, then freeze and train adapter
        if arm == "BP-Frozen-Wrapper" and not is_frozen_wrapper and step_idx >= freeze_step:
            wrapper = BPFrozenWrapper(backbone).to(device)
            model = wrapper
            opt = torch.optim.AdamW(wrapper.trainable_parameters(), lr=3e-3, weight_decay=1e-4)
            profiler.update_param_count(wrapper.forward_param_count())
            is_frozen_wrapper = True

        if arm == "ULLA-Only":
            step_flops = backbone.estimate_step_flops(
                xb.shape[0], include_update=True, include_ulla_curvature=True, cfg=ulla_cfg
            )
        elif isinstance(model, BPFrozenWrapper):
            step_flops = model.estimate_step_flops(xb.shape[0], include_update=True)
        else:
            step_flops = backbone.estimate_step_flops(xb.shape[0], include_update=True)

        with profiler.profile_step(step_flops):
            if arm == "ULLA-Only":
                info = backbone.local_step(
                    xb, yb, cfg=ulla_cfg, mdl_reg=mdl_reg, gate=gate,
                    use_curvature=True, allow_structural=True, generator=gen,
                )
                if info.get("structural_scores_computed", 0.0) > 0.5:
                    profiler.add_flops(
                        backbone.estimate_structural_score_flops(xb.shape[0], num_samples=2)
                    )
                finite = bool(info["finite"] > 0.5) and math.isfinite(info["loss"])
                profiler.update_param_count(backbone.forward_param_count())
            else:
                _, _, finite = _bp_train_step(model, opt, xb, yb, ewc=ewc)
        if not finite:
            nan_steps += 1

    val_acc = evaluate_accuracy(model, data.val_x, data.val_y, device)
    probe_acc = evaluate_linear_probe(
        model,
        data.probe_train_x,
        data.probe_train_y,
        data.probe_test_x,
        data.probe_test_y,
        num_classes=16,
        device=device,
        steps=scale.probe_steps,
        seed=seed,
    )
    # Parent-level probe accuracy for RPR (Representation Preservation / Hierarchy Ratio)
    parent_tr_y = data.parent_map[data.probe_train_y]
    parent_te_y = data.parent_map[data.probe_test_y]
    parent_probe_acc = evaluate_linear_probe(
        model,
        data.probe_train_x,
        parent_tr_y,
        data.probe_test_x,
        parent_te_y,
        num_classes=4,
        device=device,
        steps=scale.probe_steps,
        seed=seed + 1,
    )
    rpr = float(0.5 * (probe_acc + parent_probe_acc))
    prof = profiler.summary()
    return {
        "val_acc": round(val_acc, 4),
        "linear_probe_acc": round(probe_acc, 4),
        "parent_probe_acc": round(parent_probe_acc, 4),
        "rpr": round(rpr, 4),
        "nan_inf_rate": float(nan_steps / max(scale.a1_steps, 1)),
        "active_widths": backbone.active_block_widths(),
        "profiler": prof.to_dict(),
    }


def run_axis_b1(arm: str, scale: RunScale, device: torch.device, seed: int) -> Dict[str, Any]:
    tasks = generate_b1_sequential_tasks(
        seed=seed,
        num_tasks=scale.b1_num_tasks,
        n_train_per_task=scale.b1_train_n,
        n_eval_per_task=scale.b1_eval_n,
    )
    backbone = _build_backbone(arm, device, seed)
    ulla_cfg = _build_ulla_config(arm)
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    gate = SurpriseChangePointGate(GateConfig(warmup_steps=max(3, scale.b1_steps_per_task // 2)))

    model: nn.Module = backbone
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4
    )
    ewc = OnlineEWCState(model) if arm == "BP-EWC" else None
    profiler = ComputeProfiler(device=device, param_count=backbone.forward_param_count())
    gen = torch.Generator(device=device).manual_seed(seed + 202)

    acc_matrix: List[List[float]] = []
    steps_to_80: List[Optional[int]] = []
    total_steps = 0
    nan_steps = 0
    in_ulla_phase = arm == "ULLA-Only"
    is_frozen_wrapper = False
    prev_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    for t_idx in range(tasks.num_tasks):
        tr_x, tr_y = tasks.train_tasks[t_idx]
        batches = _iter_minibatches(
            tr_x, tr_y, scale.batch_size, scale.b1_steps_per_task, seed + 20 + t_idx
        )
        reached_80: Optional[int] = None

        for step_i, (xb, yb) in enumerate(batches):
            total_steps += 1
            xb = xb.to(device)
            yb = yb.to(device)

            if in_ulla_phase:
                step_flops = backbone.estimate_step_flops(
                    xb.shape[0], include_update=True, include_ulla_curvature=True, cfg=ulla_cfg
                )
            elif isinstance(model, BPFrozenWrapper):
                step_flops = model.estimate_step_flops(xb.shape[0], include_update=True)
            else:
                step_flops = backbone.estimate_step_flops(xb.shape[0], include_update=True)

            with profiler.profile_step(step_flops):
                if in_ulla_phase:
                    info = backbone.local_step(
                        xb, yb, cfg=ulla_cfg, mdl_reg=mdl_reg, gate=gate,
                        use_curvature=True, allow_structural=(arm == "ULLA-Only"), generator=gen,
                    )
                    if info.get("structural_scores_computed", 0.0) > 0.5:
                        profiler.add_flops(
                            backbone.estimate_structural_score_flops(xb.shape[0], num_samples=2)
                        )
                    acc = info["acc"]
                    finite = bool(info["finite"] > 0.5) and math.isfinite(info["loss"])
                    profiler.update_param_count(backbone.forward_param_count())
                else:
                    loss_val, acc, finite = _bp_train_step(model, opt, xb, yb, ewc=ewc)
                    if ewc is not None:
                        g_out = gate.observe(loss_val)
                        if g_out.consolidate_memory:
                            ewc.consolidate(xb, yb)
                            profiler.add_flops(
                                backbone.estimate_step_flops(xb.shape[0], include_update=True)
                            )
                    elif arm == "BP-ULLA-Hybrid":
                        # Boundary-free transition: switch BP -> ULLA on gate change-point
                        g_out = gate.observe(loss_val)
                        if g_out.change_point:
                            ref_x, ref_y = prev_batch if prev_batch is not None else (xb, yb)
                            backbone.prepare_ulla_transition(ref_x, ref_y, cfg=ulla_cfg)
                            profiler.add_flops(
                                backbone.estimate_step_flops(
                                    ref_x.shape[0],
                                    include_update=True,
                                    include_ulla_curvature=True,
                                    cfg=ulla_cfg,
                                )
                            )
                            in_ulla_phase = True
                    elif arm == "BP-Frozen-Wrapper" and not is_frozen_wrapper:
                        # Boundary-free freeze on gate change-point only
                        g_out = gate.observe(loss_val)
                        if g_out.change_point:
                            wrapper = BPFrozenWrapper(backbone).to(device)
                            model = wrapper
                            opt = torch.optim.AdamW(
                                wrapper.trainable_parameters(), lr=3e-3, weight_decay=1e-4
                            )
                            profiler.update_param_count(wrapper.forward_param_count())
                            is_frozen_wrapper = True

            prev_batch = (xb, yb)
            if not finite:
                nan_steps += 1
            if reached_80 is None and acc >= 0.80:
                reached_80 = step_i + 1

        steps_to_80.append(reached_80)
        row = [
            evaluate_accuracy(model, tasks.eval_tasks[j][0], tasks.eval_tasks[j][1], device)
            for j in range(tasks.num_tasks)
        ]
        acc_matrix.append(row)

    bwt = compute_bwt(acc_matrix)
    final_avg_acc = float(sum(acc_matrix[-1]) / max(len(acc_matrix[-1]), 1))
    # Eliminate survivorship bias: assign censored cap (b1_steps_per_task) to tasks not reaching 80%
    censored_s80 = [s if s is not None else scale.b1_steps_per_task for s in steps_to_80]
    mean_s80 = float(sum(censored_s80) / max(len(censored_s80), 1))
    reached_rate = float(sum(1 for s in steps_to_80 if s is not None) / max(len(steps_to_80), 1))
    prof = profiler.summary()
    return {
        "final_avg_acc": round(final_avg_acc, 4),
        "bwt": round(bwt, 4),
        "steps_to_80pct": round(mean_s80, 2),
        "tasks_reached_80pct": round(reached_rate, 4),
        "change_points_detected": gate.change_points_detected,
        "nan_inf_rate": float(nan_steps / max(total_steps, 1)),
        "active_widths": backbone.active_block_widths(),
        "profiler": prof.to_dict(),
    }


def run_axis_b2(arm: str, scale: RunScale, device: torch.device, seed: int) -> Dict[str, Any]:
    stream = B2NonStationaryStream(
        seed=seed,
        total_steps=scale.b2_total_steps,
        batch_size=scale.batch_size,
    )
    backbone = _build_backbone(arm, device, seed)
    ulla_cfg = _build_ulla_config(arm)
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    gate = SurpriseChangePointGate(GateConfig(warmup_steps=max(3, scale.b2_total_steps // 6)))

    model: nn.Module = backbone
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4
    )
    ewc = OnlineEWCState(model) if arm == "BP-EWC" else None
    profiler = ComputeProfiler(device=device, param_count=backbone.forward_param_count())
    gen = torch.Generator(device=device).manual_seed(seed + 303)

    accs: List[float] = []
    post_shift_accs: List[float] = []
    abrupt_step = scale.b2_total_steps // 2
    steps_to_80_post: Optional[int] = None
    nan_steps = 0
    in_ulla_phase = arm == "ULLA-Only"
    is_frozen_wrapper = False
    warmup_freeze_step = max(2, scale.b2_total_steps // 4)
    prev_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    for step, xb, yb, _regime in stream:
        xb = xb.to(device)
        yb = yb.to(device)

        if in_ulla_phase:
            step_flops = backbone.estimate_step_flops(
                xb.shape[0], include_update=True, include_ulla_curvature=True, cfg=ulla_cfg
            )
        elif isinstance(model, BPFrozenWrapper):
            step_flops = model.estimate_step_flops(xb.shape[0], include_update=True)
        else:
            step_flops = backbone.estimate_step_flops(xb.shape[0], include_update=True)

        with profiler.profile_step(step_flops):
            if in_ulla_phase:
                info = backbone.local_step(
                    xb, yb, cfg=ulla_cfg, mdl_reg=mdl_reg, gate=gate,
                    use_curvature=True, allow_structural=(arm == "ULLA-Only"), generator=gen,
                )
                if info.get("structural_scores_computed", 0.0) > 0.5:
                    profiler.add_flops(
                        backbone.estimate_structural_score_flops(xb.shape[0], num_samples=2)
                    )
                acc = info["acc"]
                finite = bool(info["finite"] > 0.5) and math.isfinite(info["loss"])
                profiler.update_param_count(backbone.forward_param_count())
            else:
                loss_val, acc, finite = _bp_train_step(model, opt, xb, yb, ewc=ewc)
                if ewc is not None:
                    g_out = gate.observe(loss_val)
                    if g_out.consolidate_memory:
                        ewc.consolidate(xb, yb)
                        profiler.add_flops(
                            backbone.estimate_step_flops(xb.shape[0], include_update=True)
                        )
                elif arm == "BP-ULLA-Hybrid":
                    g_out = gate.observe(loss_val)
                    if g_out.change_point or step + 1 >= warmup_freeze_step:
                        ref_x, ref_y = prev_batch if prev_batch is not None else (xb, yb)
                        backbone.prepare_ulla_transition(ref_x, ref_y, cfg=ulla_cfg)
                        profiler.add_flops(
                            backbone.estimate_step_flops(
                                ref_x.shape[0],
                                include_update=True,
                                include_ulla_curvature=True,
                                cfg=ulla_cfg,
                            )
                        )
                        in_ulla_phase = True
                elif arm == "BP-Frozen-Wrapper" and not is_frozen_wrapper:
                    g_out = gate.observe(loss_val)
                    if g_out.change_point or step + 1 >= warmup_freeze_step:
                        wrapper = BPFrozenWrapper(backbone).to(device)
                        model = wrapper
                        opt = torch.optim.AdamW(
                            wrapper.trainable_parameters(), lr=3e-3, weight_decay=1e-4
                        )
                        profiler.update_param_count(wrapper.forward_param_count())
                        is_frozen_wrapper = True

        prev_batch = (xb, yb)
        if not finite:
            nan_steps += 1
        accs.append(acc)
        if step >= abrupt_step:
            post_shift_accs.append(acc)
            if steps_to_80_post is None and acc >= 0.80:
                steps_to_80_post = (step - abrupt_step) + 1

    prof = profiler.summary()
    return {
        "online_avg_acc": round(float(sum(accs) / max(len(accs), 1)), 4),
        "post_shift_acc": round(float(sum(post_shift_accs) / max(len(post_shift_accs), 1)), 4),
        "steps_to_80pct": float(steps_to_80_post if steps_to_80_post is not None else len(post_shift_accs)),
        "change_points_detected": gate.change_points_detected,
        "nan_inf_rate": float(nan_steps / max(scale.b2_total_steps, 1)),
        "active_widths": backbone.active_block_widths(),
        "profiler": prof.to_dict(),
    }


def run_axis_c1(arm: str, scale: RunScale, device: torch.device, seed: int) -> Dict[str, Any]:
    data = generate_c1_two_stage(
        seed=seed,
        alpha=0.5,
        total_train=scale.c1_total_train,
        n_eval=scale.c1_eval_n,
    )
    backbone = _build_backbone(arm, device, seed)
    ulla_cfg = _build_ulla_config(arm)
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    gate = SurpriseChangePointGate(GateConfig(warmup_steps=max(3, scale.c1_stage1_steps // 2)))

    opt_stage1 = torch.optim.AdamW(
        [p for p in backbone.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4
    )
    ewc = OnlineEWCState(backbone) if arm == "BP-EWC" else None
    profiler = ComputeProfiler(device=device, param_count=backbone.forward_param_count())
    gen = torch.Generator(device=device).manual_seed(seed + 404)

    nan_steps = 0
    total_steps = scale.c1_stage1_steps + scale.c1_stage2_steps

    # Stage 1: Static foundation (alpha)
    stage1_batches = _iter_minibatches(
        data.old_train_x, data.old_train_y, scale.batch_size, scale.c1_stage1_steps, seed + 41
    )
    for xb, yb in stage1_batches:
        xb = xb.to(device)
        yb = yb.to(device)
        step_flops = backbone.estimate_step_flops(
            xb.shape[0],
            include_update=True,
            include_ulla_curvature=(arm == "ULLA-Only"),
            cfg=ulla_cfg if arm == "ULLA-Only" else None,
        )
        with profiler.profile_step(step_flops):
            if arm == "ULLA-Only":
                info = backbone.local_step(
                    xb, yb, cfg=ulla_cfg, mdl_reg=mdl_reg, gate=gate,
                    use_curvature=True, allow_structural=True, generator=gen,
                )
                if info.get("structural_scores_computed", 0.0) > 0.5:
                    profiler.add_flops(
                        backbone.estimate_structural_score_flops(xb.shape[0], num_samples=2)
                    )
                finite = bool(info["finite"] > 0.5) and math.isfinite(info["loss"])
                profiler.update_param_count(backbone.forward_param_count())
            else:
                _, _, finite = _bp_train_step(backbone, opt_stage1, xb, yb, ewc=None)
        if not finite:
            nan_steps += 1

    acc_old_before = evaluate_accuracy(backbone, data.old_eval_x, data.old_eval_y, device)

    # Transition consolidation before Stage 2
    ref_x = data.old_train_x[: scale.batch_size].to(device)
    ref_y = data.old_train_y[: scale.batch_size].to(device)
    if arm == "BP-EWC" and ewc is not None:
        ewc.consolidate(ref_x, ref_y)
        profiler.add_flops(backbone.estimate_step_flops(ref_x.shape[0], include_update=True))
    elif arm == "ULLA-Only":
        backbone.consolidate_all_memory()
    elif arm == "BP-ULLA-Hybrid":
        backbone.prepare_ulla_transition(ref_x, ref_y, cfg=ulla_cfg)
        profiler.add_flops(
            backbone.estimate_step_flops(
                ref_x.shape[0],
                include_update=True,
                include_ulla_curvature=True,
                cfg=ulla_cfg,
            )
        )

    # Stage 2: Non-stationary adaptation (1 - alpha)
    if arm == "BP-Frozen-Wrapper":
        stage2_model: nn.Module = BPFrozenWrapper(backbone).to(device)
        opt_stage2 = torch.optim.AdamW(stage2_model.trainable_parameters(), lr=3e-3, weight_decay=1e-4)
        profiler.update_param_count(stage2_model.forward_param_count())
    else:
        stage2_model = backbone
        opt_stage2 = opt_stage1

    stage2_batches = _iter_minibatches(
        data.new_train_x, data.new_train_y, scale.batch_size, scale.c1_stage2_steps, seed + 42
    )
    for xb, yb in stage2_batches:
        xb = xb.to(device)
        yb = yb.to(device)
        if arm in ("ULLA-Only", "BP-ULLA-Hybrid"):
            step_flops = backbone.estimate_step_flops(
                xb.shape[0], include_update=True, include_ulla_curvature=True, cfg=ulla_cfg
            )
        elif isinstance(stage2_model, BPFrozenWrapper):
            step_flops = stage2_model.estimate_step_flops(xb.shape[0], include_update=True)
        else:
            step_flops = backbone.estimate_step_flops(xb.shape[0], include_update=True)

        with profiler.profile_step(step_flops):
            if arm in ("ULLA-Only", "BP-ULLA-Hybrid"):
                info = backbone.local_step(
                    xb, yb, cfg=ulla_cfg, mdl_reg=mdl_reg, gate=gate,
                    use_curvature=True, allow_structural=(arm == "ULLA-Only"), generator=gen,
                )
                if info.get("structural_scores_computed", 0.0) > 0.5:
                    profiler.add_flops(
                        backbone.estimate_structural_score_flops(xb.shape[0], num_samples=2)
                    )
                finite = bool(info["finite"] > 0.5) and math.isfinite(info["loss"])
                profiler.update_param_count(backbone.forward_param_count())
            else:
                _, _, finite = _bp_train_step(stage2_model, opt_stage2, xb, yb, ewc=ewc)
        if not finite:
            nan_steps += 1

    acc_old_after = evaluate_accuracy(stage2_model, data.old_eval_x, data.old_eval_y, device)
    acc_new_after = evaluate_accuracy(stage2_model, data.new_eval_x, data.new_eval_y, device)
    h_acc = harmonic_accuracy(acc_old_after, acc_new_after)
    bwt = float(acc_old_after - acc_old_before)
    prof = profiler.summary()
    return {
        "acc_old_before": round(acc_old_before, 4),
        "acc_old_after": round(acc_old_after, 4),
        "acc_new_after": round(acc_new_after, 4),
        "h_acc": round(h_acc, 4),
        "bwt": round(bwt, 4),
        "nan_inf_rate": float(nan_steps / max(total_steps, 1)),
        "active_widths": backbone.active_block_widths(),
        "profiler": prof.to_dict(),
    }


def run_benchmark(
    mode: str = "smoke",
    seed: int = 42,
    device_str: str = "auto",
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    scale = get_scale(mode)
    device = resolve_device(device_str)

    results: Dict[str, Any] = {
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "arms": list(ARMS),
        "axes": {"A1": {}, "B1": {}, "B2": {}, "C1": {}},
    }

    any_nan = False
    vram_ok = True
    max_peak_vram = 0.0

    for arm in ARMS:
        a1 = run_axis_a1(arm, scale, device, seed)
        b1 = run_axis_b1(arm, scale, device, seed)
        b2 = run_axis_b2(arm, scale, device, seed)
        c1 = run_axis_c1(arm, scale, device, seed)

        results["axes"]["A1"][arm] = a1
        results["axes"]["B1"][arm] = b1
        results["axes"]["B2"][arm] = b2
        results["axes"]["C1"][arm] = c1

        for axis_res in (a1, b1, b2, c1):
            if axis_res["nan_inf_rate"] > 0.0:
                any_nan = True
            p = axis_res["profiler"]
            if not p["vram_within_limit"]:
                vram_ok = False
            if p["peak_vram_mib"] > max_peak_vram:
                max_peak_vram = float(p["peak_vram_mib"])

    results["sanity_checks"] = {
        "nan_inf_zero": not any_nan,
        "vram_within_limit": vram_ok,
        "max_peak_vram_mib": round(max_peak_vram, 3),
        "vram_limit_mib": VRAM_LIMIT_MIB,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "results_3axis.json").write_text(
            json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )

    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ULLA 3-axis benchmark runner")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true", help="Run lightweight smoke verification")
    group.add_argument("--pilot", action="store_true", help="Run pilot-scale 3-axis comparison")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to write results_3axis.json")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    mode = "pilot" if args.pilot else "smoke"
    results = run_benchmark(
        mode=mode,
        seed=args.seed,
        device_str=args.device,
        output_dir=args.output_dir,
    )
    print(json.dumps(results["sanity_checks"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
