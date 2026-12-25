"""NEURO-RSI / M2 v6 Full & Smoke Zero-Byte Transfer Audit Runner.

Evaluates 3-stage co-evolved 8-head symbolic genomes (GT) against 4 unified live
controls (BP_RMSProp, BP_ULLA_Reset, Human_DualCore, G0) across 4 unseen benchmarks:
  - Bench 1: 12d K>=16 compositional regression + 12 distractors (MSE)
  - Bench 2: Track 4A equivalent non-stationary drift/shift/revisit dynamics (MSE)
  - Bench 3: Track 4B 64d 16-class non-stationary classification (CE; reuses ulla.benchmark.tasks)
  - Bench 4: Phase 5C closed-loop MPPI (tracking error; reuses envs.continuous_physics_adapter)

Statistical verification:
  - Two-sided paired sign-flip permutation test (10,000 permutations, fixed seed)
  - Holm-Bonferroni correction across the 4 controls (p_holm_4ctrl)
  - Automatic Gate Determination (G-M2v6-0 / G-M2v6-1 / G-M2v6-2)
  - SHA-256 signed JSON output under sandbox_outputs/m2_v6/
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ulla.ast_vm import ASTNode, CompiledAST, ComputeAccountant, canonical_json_sha256
from ulla.gate import GateConfig, SurpriseChangePointGate
from ulla.m2_v6_core import (
    BPRMSPropOptimizer,
    BPRMSPropRunner,
    EngineConfig,
    GenomeStateV6,
    M2V6Engine,
    ModuleLibrary,
    ModuleStage,
    RETAIN_TERMINALS,
    make_neutral_g0,
)
from ulla.m2_v6_meta_evolver import (
    MetaEvolverConfig,
    derive_seed,
    run_meta_evolution,
)

# Optional reuse of local unseen benchmark modules (with explicit fallback logging)
try:
    from ulla.benchmark.tasks import B2NonStationaryStream  # type: ignore

    _HAS_ULLA_B2 = True
except Exception as _exc_b2:  # pragma: no cover
    B2NonStationaryStream = None  # type: ignore
    _HAS_ULLA_B2 = False
    _B2_IMPORT_ERR = str(_exc_b2)
else:
    _B2_IMPORT_ERR = ""

try:
    from envs.continuous_physics_adapter import (  # type: ignore
        ContinuousPhysicsAdapter,
        ContinuousPhysicsConfig,
    )

    _HAS_CONT_PHYS = True
except Exception as _exc_cp:  # pragma: no cover
    ContinuousPhysicsAdapter = None  # type: ignore
    ContinuousPhysicsConfig = None  # type: ignore
    _HAS_CONT_PHYS = False
    _CP_IMPORT_ERR = str(_exc_cp)
else:
    _CP_IMPORT_ERR = ""


# ---------------------------------------------------------------------------
# Static AST Audit for Zero-Byte Transfer & Zero Pickle
# ---------------------------------------------------------------------------


def run_static_zero_byte_audit() -> dict[str, Any]:
    """Verify zero benchmark/env/app imports and zero pickle/torch.save in v6 core & evolver."""
    targets = [
        "ulla/ast_vm.py",
        "ulla/m2_v6_core.py",
        "ulla/m2_v6_meta_evolver.py",
    ]
    forbidden_exact = {
        "pickle",
        "cPickle",
        "dill",
        "cloudpickle",
        "shelve",
        "marshal",
        "app",
        "envs",
        "ulla.benchmark",
    }
    violations: list[str] = []

    for rel in targets:
        p = REPO_ROOT / rel
        if not p.exists():
            violations.append(f"Missing target file: {rel}")
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if (
                        name in forbidden_exact
                        or name.startswith("app.")
                        or name.startswith("envs.")
                        or name.startswith("ulla.benchmark")
                    ):
                        violations.append(f"{rel}: forbidden import {name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod in forbidden_exact
                    or mod.startswith("app.")
                    or mod.startswith("envs.")
                    or mod.startswith("ulla.benchmark")
                ):
                    violations.append(f"{rel}: forbidden import-from {mod}")
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    if node.attr in {"save", "load"}:
                        violations.append(f"{rel}: forbidden torch.{node.attr}")

    return {
        "passed": len(violations) == 0,
        "checked_files": targets,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Unified Live Control Runners (Shared ComputeAccountant + Shared bc1/bc2)
# ---------------------------------------------------------------------------


class BPULLAResetRunner:
    """BP_ULLA_Reset: BP_RMSProp + SurpriseChangePointGate momentum reset on change-point."""

    def __init__(
        self,
        model: nn.Module,
        *,
        rate: float = 4.0,
        lr: float = 1e-2,
        grad_clip: float | None = 5.0,
    ) -> None:
        self.model = model
        self.accountant = ComputeAccountant(rate=rate, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0)
        self.gate = SurpriseChangePointGate(GateConfig())
        self.optimizer = BPRMSPropOptimizer(list(model.parameters()), lr=lr, grad_clip=grad_clip)

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[float, bool]:
        self.accountant.begin_step()
        eval_loss = 0.0
        if self.accountant.spend(self.accountant.c_fwd, category="fwd"):
            with torch.no_grad():
                eval_loss = float(loss_fn(self.model(x), y).item())
                if not math.isfinite(eval_loss):
                    eval_loss = 1e6
        gate_out = self.gate.observe(eval_loss)
        if gate_out.change_point:
            self.optimizer.reset_moments(keep_v=False)
        if self.accountant.spend(self.accountant.c_step, category="adapt"):
            self.optimizer.zero_grad()
            loss = loss_fn(self.model(x), y)
            loss.backward()
            self.optimizer.step()
        return eval_loss, False


class HumanDualCoreRunner:
    """Human_DualCore: Hand-engineered surprise-triggered burst + library routing/consolidation."""

    def __init__(
        self,
        model: nn.Module,
        *,
        rate: float = 4.0,
        lr: float = 1e-2,
        grad_clip: float | None = 5.0,
    ) -> None:
        self.model = model
        self.accountant = ComputeAccountant(rate=rate, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0)
        self.gate = SurpriseChangePointGate(GateConfig())
        self.optimizer = BPRMSPropOptimizer(list(model.parameters()), lr=lr, grad_clip=grad_clip)
        self.library = ModuleLibrary(k_max=16)
        self._compiled_retain = CompiledAST(ASTNode.var("mod_win_rate"), RETAIN_TERMINALS)
        self.step_count = 0
        self.steps_since_cp = 0
        self.ema_loss: float | None = None
        self.last_routed: bool = False
        self.last_consolidated: bool = False
        self.last_k_exec: int = 0

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[float, bool]:
        self.step_count += 1
        self.last_routed = False
        self.last_consolidated = False
        self.last_k_exec = 0
        self.accountant.begin_step()
        eval_loss = 0.0
        if self.accountant.spend(self.accountant.c_fwd, category="fwd"):
            with torch.no_grad():
                eval_loss = float(loss_fn(self.model(x), y).item())
                if not math.isfinite(eval_loss):
                    eval_loss = 1e6

        gate_out = self.gate.observe(eval_loss)
        if self.ema_loss is None:
            self.ema_loss = eval_loss
        else:
            self.ema_loss = 0.9 * self.ema_loss + 0.1 * eval_loss

        lib_used = False
        if gate_out.change_point:
            self.steps_since_cp = 0
            self.optimizer.reset_moments(keep_v=False)
            # Route library on change-point (prioritize ACTIVE and higher win_rate)
            if len(self.library) > 0:
                backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                best_loss = eval_loss
                best_mod = None
                candidates = sorted(
                    self.library.modules,
                    key=lambda m: (1 if m.stage == ModuleStage.ACTIVE else 0, m.win_rate, -m.ema_r_loss),
                    reverse=True,
                )[:4]
                evaluated: list[tuple[Any, float]] = []
                for mod in candidates:
                    if not self.accountant.spend(self.accountant.c_fwd, category="library"):
                        break
                    with torch.no_grad():
                        for k, v in self.model.state_dict().items():
                            v.copy_(mod.weights[k])
                        m_loss = float(loss_fn(self.model(x), y).item())
                    evaluated.append((mod, m_loss))
                    if m_loss < best_loss:
                        best_loss = m_loss
                        best_mod = mod
                denom = abs(self.ema_loss) + 1e-6
                for mod, m_loss in evaluated:
                    self.library.record_eval(mod, m_loss / denom, mod is best_mod, self.step_count)
                if best_mod is not None:
                    with torch.no_grad():
                        for k, v in self.model.state_dict().items():
                            v.copy_(best_mod.weights[k])
                    lib_used = True
                    self.last_routed = True
                else:
                    with torch.no_grad():
                        for k, v in self.model.state_dict().items():
                            v.copy_(backup[k])
        else:
            self.steps_since_cp += 1

        # Burst adaptation (k=3) on high surprise; bank tokens (k=0) on calm low-loss steps
        # so burst budget is available when surprise spikes; otherwise 1 step.
        if gate_out.change_point or gate_out.z_score > 1.8:
            k_req = 3
        elif (
            self.steps_since_cp > 3
            and gate_out.z_score < 0.25
            and eval_loss <= self.ema_loss * 1.05
            and self.accountant.b_fill < 0.75
        ):
            k_req = 0
        else:
            k_req = 1
        k_exec = min(k_req, self.accountant.max_affordable_steps())
        executed = 0
        for _ in range(k_exec):
            if not self.accountant.spend(self.accountant.c_step, category="adapt"):
                break
            self.optimizer.zero_grad()
            loss = loss_fn(self.model(x), y)
            loss.backward()
            self.optimizer.step()
            executed += 1
        self.last_k_exec = executed

        # Periodic consolidation after stable plateau (symmetric compute token charge)
        if self.steps_since_cp == 15 and self.accountant.spend(self.accountant.c_fwd, category="consolidate"):
            self.library.add_probationary(
                self.model,
                self.step_count,
                self._compiled_retain,
                z_surp=math.tanh(gate_out.z_score / 3.0),
                b_fill=self.accountant.b_fill,
            )
            lib_used = True
            self.last_consolidated = True

        return eval_loss, lib_used


@dataclass
class EpisodeRunSummary:
    metric: float
    lib_usage: float
    util: float
    nan_inf_count: int
    budget_overshoot: int
    route_adopt_rate: float = 0.0
    consolidate_rate: float = 0.0
    burst_rate: float = 0.0


def _make_arm_runner(
    arm_name: str,
    model: nn.Module,
    *,
    genome_gt: GenomeStateV6,
    genome_g0: GenomeStateV6,
    rate: float,
    lr: float,
) -> Any:
    if arm_name == "BP_RMSProp":
        return BPRMSPropRunner(model, rate=rate, lr=lr, grad_clip=5.0)
    if arm_name == "BP_RMSProp_lr001":
        return BPRMSPropRunner(model, rate=rate, lr=0.01, grad_clip=5.0)
    if arm_name == "BP_RMSProp_lr003":
        return BPRMSPropRunner(model, rate=rate, lr=0.03, grad_clip=5.0)
    if arm_name == "BP_ULLA_Reset":
        return BPULLAResetRunner(model, rate=rate, lr=lr, grad_clip=5.0)
    if arm_name == "Human_DualCore":
        return HumanDualCoreRunner(model, rate=rate, lr=lr, grad_clip=5.0)
    if arm_name == "G0":
        cfg = EngineConfig(
            rate=rate,
            lr=lr,
            grad_clip=5.0,
            max_step_scale=1.0,
            c_consolidate=1.0,
            library_enabled=True,
        )
        return M2V6Engine(model, genome_g0, config=cfg)
    if arm_name == "GT":
        cfg = EngineConfig(
            rate=rate,
            lr=lr,
            grad_clip=5.0,
            max_step_scale=1.0,
            c_consolidate=1.0,
            library_enabled=True,
        )
        return M2V6Engine(model, genome_gt, config=cfg)
    if arm_name == "GT_nolib":
        cfg = EngineConfig(
            rate=rate,
            lr=lr,
            grad_clip=5.0,
            max_step_scale=1.0,
            c_consolidate=1.0,
            library_enabled=False,
        )
        return M2V6Engine(model, genome_gt, config=cfg)
    raise ValueError(f"Unknown arm: {arm_name}")


def _run_supervised_episode(
    arm_name: str,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    base_model: nn.Module,
    loss_fn: nn.Module,
    *,
    genome_gt: GenomeStateV6,
    genome_g0: GenomeStateV6,
    rate: float,
    lr: float,
) -> EpisodeRunSummary:
    model = copy.deepcopy(base_model)
    runner = _make_arm_runner(arm_name, model, genome_gt=genome_gt, genome_g0=genome_g0, rate=rate, lr=lr)

    losses: list[float] = []
    lib_events = 0
    route_events = 0
    consolidate_events = 0
    burst_events = 0
    nan_inf = 0

    for x, y in batches:
        if isinstance(runner, M2V6Engine):
            tel = runner.step(x, y, loss_fn)
            loss_val = tel.eval_loss
            if tel.routed or tel.consolidated:
                lib_events += 1
            if tel.routed:
                route_events += 1
            if tel.consolidated:
                consolidate_events += 1
            if tel.k_exec >= 2:
                burst_events += 1
        elif isinstance(runner, BPRMSPropRunner):
            loss_val = runner.step(x, y, loss_fn)
        else:
            loss_val, lib_u = runner.step(x, y, loss_fn)
            if lib_u:
                lib_events += 1
            if isinstance(runner, HumanDualCoreRunner):
                if runner.last_routed:
                    route_events += 1
                if runner.last_consolidated:
                    consolidate_events += 1
                if runner.last_k_exec >= 2:
                    burst_events += 1

        if not math.isfinite(loss_val) or loss_val >= 1e5:
            nan_inf += 1
            losses.append(1e3)
        else:
            losses.append(loss_val)

    n_steps = float(max(1, len(batches)))
    overshoot = 1 if runner.accountant.total_spent > runner.accountant.budget_ceiling + 1e-9 else 0
    return EpisodeRunSummary(
        metric=sum(losses) / float(max(1, len(losses))),
        lib_usage=lib_events / n_steps,
        util=runner.accountant.utilization,
        nan_inf_count=nan_inf,
        budget_overshoot=overshoot,
        route_adopt_rate=route_events / n_steps,
        consolidate_rate=consolidate_events / n_steps,
        burst_rate=burst_events / n_steps,
    )


# ---------------------------------------------------------------------------
# 4 Unseen Benchmarks
# ---------------------------------------------------------------------------


def _rand_orth(dim: int, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    s = torch.sign(torch.diag(r))
    s[s == 0] = 1.0
    return q * s.unsqueeze(0)


def _make_mlp(in_dim: int, hidden: int, out_dim: int, seed: int) -> nn.Module:
    gen = torch.Generator().manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.2)
    return net


def generate_bench1_12d_comp16_dist12(ep_seed: int, horizon: int = 96, batch_size: int = 8) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], nn.Module]:
    """Bench 1: 12d K=16 compositional nonlinear regression + 12 distractors (24d -> 12d)."""
    gen = torch.Generator().manual_seed(ep_seed)
    rng = random.Random(ep_seed ^ 0xB112)

    # 4 primitive transforms composed pairwise -> 16 distinct compositional regimes (K=16)
    prims = [(_rand_orth(12, gen) * 1.1, _rand_orth(12, gen) * 0.9) for _ in range(4)]
    regimes: list[tuple[int, int]] = [(i, j) for i in range(4) for j in range(4)]
    rng.shuffle(regimes)

    # Build schedule visiting subset + revisits
    schedule: list[int] = []
    seg_len = max(12, horizon // 6)
    order = [0, 5, 10, 0, 15, 5, 3, 12]
    idx = 0
    while len(schedule) < horizon:
        schedule.extend([order[idx % len(order)]] * seg_len)
        idx += 1
    schedule = schedule[:horizon]

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(horizon):
        i, j = regimes[schedule[t]]
        w1a, w1b = prims[i]
        w2a, w2b = prims[j]
        x_sig = torch.randn((batch_size, 12), generator=gen, dtype=torch.float32)
        x_dist = torch.randn((batch_size, 12), generator=gen, dtype=torch.float32)
        h = torch.tanh(x_sig @ w1a) @ w1b
        y = torch.tanh(h @ w2a) @ w2b
        x = torch.cat([x_sig, x_dist], dim=1)
        batches.append((x, y))

    base_model = _make_mlp(24, 24, 12, derive_seed(ep_seed, "b1_model"))
    return batches, base_model


def generate_bench2_track4a_nonstationary(ep_seed: int, horizon: int = 80, batch_size: int = 8) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], nn.Module]:
    """Bench 2: Track 4A equivalent (1-pass gradual drift + abrupt shift + revisit continuous dynamics)."""
    gen = torch.Generator().manual_seed(ep_seed)
    in_dim, out_dim = 10, 6
    w_a = torch.randn((in_dim, out_dim), generator=gen, dtype=torch.float32) * 0.6
    w_b = torch.randn((in_dim, out_dim), generator=gen, dtype=torch.float32) * 0.6
    w_drift = torch.randn((in_dim, out_dim), generator=gen, dtype=torch.float32) * 0.25

    t1 = horizon // 3
    t2 = (2 * horizon) // 3
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(horizon):
        x = torch.randn((batch_size, in_dim), generator=gen, dtype=torch.float32)
        if t < t1:
            prog = float(t) / float(max(1, t1))
            w_eff = w_a + prog * w_drift
            y = torch.sin(x @ w_eff) + 0.2 * (x @ w_eff)
        elif t < t2:
            prog = float(t - t1) / float(max(1, t2 - t1))
            w_eff = w_b - prog * w_drift
            y = torch.tanh(x @ w_eff) * 1.4
        else:
            # Revisit regime A with mild residual drift
            w_eff = w_a + 0.2 * w_drift
            y = torch.sin(x @ w_eff) + 0.2 * (x @ w_eff)
        y = y + torch.randn(y.shape, generator=gen, dtype=y.dtype) * 0.05
        batches.append((x, y))

    base_model = _make_mlp(in_dim, 24, out_dim, derive_seed(ep_seed, "b2_model"))
    return batches, base_model


def generate_bench3_track4b_64d_cls(ep_seed: int, horizon: int = 40, batch_size: int = 16) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], nn.Module, str]:
    """Bench 3: Track 4B 64d 16-class non-stationary classification (reuses ulla.benchmark.tasks)."""
    if _HAS_ULLA_B2 and B2NonStationaryStream is not None:
        stream = B2NonStationaryStream(seed=ep_seed, in_dim=64, total_steps=horizon, batch_size=batch_size)
        batches = [(x, y) for _, x, y, _ in stream]
        source = "ulla.benchmark.tasks.B2NonStationaryStream"
    else:
        gen = torch.Generator().manual_seed(ep_seed)
        protos_a = torch.randn((16, 64), generator=gen) * 1.2
        protos_b = torch.randn((16, 64), generator=gen) * 1.2
        batches = []
        for t in range(horizon):
            p = protos_a if t < horizon // 2 else protos_b
            y = torch.randint(0, 16, (batch_size,), generator=gen, dtype=torch.long)
            x = p[y] + torch.randn((batch_size, 64), generator=gen) * 0.55
            batches.append((x, y))
        source = f"local_fallback_track4b ({_B2_IMPORT_ERR})"

    base_model = _make_mlp(64, 32, 16, derive_seed(ep_seed, "b3_model"))
    return batches, base_model, source


def run_bench4_phase5c_closedloop_mppi(
    arm_name: str,
    ep_seed: int,
    *,
    genome_gt: GenomeStateV6,
    genome_g0: GenomeStateV6,
    rate: float = 4.0,
    lr: float = 1e-2,
    max_steps: int = 60,
) -> tuple[EpisodeRunSummary, str]:
    """Bench 4: Phase 5C closed-loop MPPI with online neural world model adaptation."""
    if _HAS_CONT_PHYS and ContinuousPhysicsAdapter is not None and ContinuousPhysicsConfig is not None:
        env = ContinuousPhysicsAdapter(
            ContinuousPhysicsConfig(
                regime="unseen_eval_shift",
                max_steps=max_steps,
                action_dim=2,
                permute_actions=True,
                seed=ep_seed,
            )
        )
        obs, _ = env.reset(seed=ep_seed)
        source = "envs.continuous_physics_adapter.ContinuousPhysicsAdapter"
    else:
        source = f"local_fallback_phase5c ({_CP_IMPORT_ERR})"
        # Minimal fallback matching ContinuousPhysicsAdapter contract
        rng_fb = np.random.default_rng(ep_seed)
        pos = rng_fb.uniform(-0.5, 0.5, size=(2,))
        vel = np.zeros(2, dtype=np.float64)
        target = np.array([0.9, 0.0], dtype=np.float64)
        obs = np.concatenate([pos, vel, target]).astype(np.float32)
        env = None

    # World model: predicts delta_pos_vel (4d) from [pos(2), vel(2), action(2)] = 6d
    wm = _make_mlp(6, 20, 4, derive_seed(ep_seed, "b4_wm"))
    runner = _make_arm_runner(arm_name, wm, genome_gt=genome_gt, genome_g0=genome_g0, rate=rate, lr=lr)
    loss_fn = nn.MSELoss()

    rng_mppi = np.random.default_rng(derive_seed(ep_seed, "mppi"))
    n_samples = 16
    track_errs: list[float] = []
    lib_events = 0
    route_events = 0
    consolidate_events = 0
    burst_events = 0
    nan_inf = 0

    for t in range(max_steps):
        pos_t = obs[0:2]
        vel_t = obs[2:4]
        tgt_t = obs[4:6]

        # Closed-loop 1-step MPPI action selection using current adapted world model
        cand_actions = rng_mppi.uniform(-1.0, 1.0, size=(n_samples, 2)).astype(np.float32)
        state_rep = np.repeat(np.concatenate([pos_t, vel_t])[None, :], n_samples, axis=0)
        inp = torch.from_numpy(np.concatenate([state_rep, cand_actions], axis=1))
        with torch.no_grad():
            pred_delta = wm(inp).numpy()
        pred_pos = state_rep[:, 0:2] + pred_delta[:, 0:2]
        costs = np.sum((pred_pos - tgt_t[None, :]) ** 2, axis=1)
        if not np.all(np.isfinite(costs)):
            nan_inf += 1
            action = np.zeros(2, dtype=np.float32)
        else:
            min_c = float(np.min(costs))
            weights = np.exp(-4.0 * np.clip(costs - min_c, 0.0, 20.0))
            weights = weights / (np.sum(weights) + 1e-8)
            action = np.clip(np.sum(cand_actions * weights[:, None], axis=0), -1.0, 1.0).astype(np.float32)

        if env is not None:
            next_obs, _, done, _ = env.step(action)
        else:
            gain = -4.5 if t >= max_steps // 2 else 4.5
            vel = np.clip(vel + 0.05 * (gain * action - 0.6 * vel), -6.0, 6.0)
            pos = np.clip(pos + 0.05 * vel, -4.0, 4.0)
            ang = 0.05 * 0.85 * (t + 1)
            target = np.array([0.9 * math.cos(ang), 0.9 * math.sin(ang)], dtype=np.float64)
            next_obs = np.concatenate([pos, vel, target]).astype(np.float32)
            done = t + 1 >= max_steps

        # Online world-model transition update under strict ComputeAccountant
        x_wm = torch.from_numpy(np.concatenate([pos_t, vel_t, action]).astype(np.float32)).unsqueeze(0)
        y_wm = torch.from_numpy((next_obs[0:4] - obs[0:4]).astype(np.float32)).unsqueeze(0)

        if isinstance(runner, M2V6Engine):
            tel = runner.step(x_wm, y_wm, loss_fn, has_plan=True)
            if tel.routed or tel.consolidated:
                lib_events += 1
            if tel.routed:
                route_events += 1
            if tel.consolidated:
                consolidate_events += 1
            if tel.k_exec >= 2:
                burst_events += 1
            if not math.isfinite(tel.eval_loss) or tel.eval_loss >= 1e5:
                nan_inf += 1
        elif isinstance(runner, BPRMSPropRunner):
            lv = runner.step(x_wm, y_wm, loss_fn)
            if not math.isfinite(lv) or lv >= 1e5:
                nan_inf += 1
        else:
            lv, lib_u = runner.step(x_wm, y_wm, loss_fn)
            if lib_u:
                lib_events += 1
            if isinstance(runner, HumanDualCoreRunner):
                if runner.last_routed:
                    route_events += 1
                if runner.last_consolidated:
                    consolidate_events += 1
                if runner.last_k_exec >= 2:
                    burst_events += 1
            if not math.isfinite(lv) or lv >= 1e5:
                nan_inf += 1

        err = float(np.linalg.norm(next_obs[0:2] - next_obs[4:6]))
        if not math.isfinite(err):
            nan_inf += 1
            err = 10.0
        track_errs.append(err)
        obs = next_obs
        if done:
            break

    n_steps = float(max(1, len(track_errs)))
    overshoot = 1 if runner.accountant.total_spent > runner.accountant.budget_ceiling + 1e-9 else 0
    return (
        EpisodeRunSummary(
            metric=sum(track_errs) / float(max(1, len(track_errs))),
            lib_usage=lib_events / n_steps,
            util=runner.accountant.utilization,
            nan_inf_count=nan_inf,
            budget_overshoot=overshoot,
            route_adopt_rate=route_events / n_steps,
            consolidate_rate=consolidate_events / n_steps,
            burst_rate=burst_events / n_steps,
        ),
        source,
    )


# ---------------------------------------------------------------------------
# Statistical Tests: Two-Sided Paired Sign-Flip Permutation + Holm-Bonferroni
# ---------------------------------------------------------------------------


def paired_sign_flip_permutation_test(
    gt_scores: Sequence[float],
    ctrl_scores: Sequence[float],
    *,
    n_perm: int = 10_000,
    seed: int = 20260606,
) -> dict[str, float]:
    """Two-sided paired sign-flip permutation test (lower metric is better)."""
    a = np.asarray(gt_scores, dtype=np.float64)
    b = np.asarray(ctrl_scores, dtype=np.float64)
    diffs = a - b  # negative means GT is better than control
    n = len(diffs)
    obs_mean = float(np.mean(diffs)) if n > 0 else 0.0

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, n))
    perm_means = np.mean(signs * diffs[None, :], axis=1)
    extreme = int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    p_value = float((extreme + 1) / float(n_perm + 1))

    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohens_d = (obs_mean / std_d) if std_d > 1e-12 else 0.0
    ctrl_mean = float(np.mean(b)) if n > 0 else 1.0
    rel_improve_pct = ((ctrl_mean - float(np.mean(a))) / max(abs(ctrl_mean), 1e-8)) * 100.0
    win_rate = float(np.mean(a < b)) if n > 0 else 0.0

    return {
        "gt_mean": float(np.mean(a)) if n > 0 else 0.0,
        "ctrl_mean": ctrl_mean,
        "mean_diff_gt_minus_ctrl": obs_mean,
        "rel_improve_pct": rel_improve_pct,
        "cohens_d_paired": cohens_d,
        "win_rate": win_rate,
        "p_raw": p_value,
        "n_pairs": float(n),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down adjustment to a list of p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# Main Audit Orchestrator
# ---------------------------------------------------------------------------

EVAL_ARMS: tuple[str, ...] = (
    "BP_RMSProp",
    "BP_ULLA_Reset",
    "Human_DualCore",
    "G0",
    "BP_RMSProp_lr001",
    "BP_RMSProp_lr003",
    "GT",
    "GT_nolib",
)
FIXED_LR_SWEEP_ARMS: tuple[str, ...] = ("BP_RMSProp_lr001", "BP_RMSProp", "BP_RMSProp_lr003")
PRIMARY_CONTROL_ARMS: tuple[str, ...] = (
    "BP_RMSProp",
    "BP_ULLA_Reset",
    "Human_DualCore",
    "G0",
    "BP_RMSProp_BestLR",
)


def run_audit(mode: str, workers: int, output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    is_smoke = mode == "smoke"

    evo_seeds = [0] if is_smoke else [0, 1, 2]
    budget_scale = 0.15 if is_smoke else 1.0
    n_eval_episodes = 5 if is_smoke else 16
    rate = 4.0
    lr = 2e-2
    max_step_scale = 1.0
    c_consolidate = 1.0

    output_dir.mkdir(parents=True, exist_ok=True)
    ast_audit = run_static_zero_byte_audit()

    evo_results: list[dict[str, Any]] = []
    # Aggregate paired scores across all evo_seeds x n_eval_episodes per benchmark & arm
    bench_names = (
        "bench1_12d_comp16_dist12",
        "bench2_track4a_nonstationary",
        "bench3_track4b_64d_cls",
        "bench4_phase5c_closedloop_mppi",
    )
    scores: dict[str, dict[str, list[float]]] = {
        b: {arm: [] for arm in EVAL_ARMS} for b in bench_names
    }
    per_seed_scores: dict[str, dict[int, dict[str, list[float]]]] = {
        b: {seed: {arm: [] for arm in EVAL_ARMS} for seed in evo_seeds} for b in bench_names
    }
    gt_lib_usages: list[float] = []
    gt_route_adopt_rates: list[float] = []
    gt_consolidate_rates: list[float] = []
    gt_burst_rates: list[float] = []
    gt_utils: list[float] = []
    adapter_sources: dict[str, str] = {
        "bench1_12d_comp16_dist12": "local_bench1_12d_comp16_dist12",
        "bench2_track4a_nonstationary": "local_track4a_contract_adapter",
    }

    search_rejected_nan_inf = 0
    eval_nan_inf_total = 0
    total_overshoot = 0

    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    for evo_seed in evo_seeds:
        evo_cfg = MetaEvolverConfig(
            evo_seed=evo_seed,
            budget_scale=budget_scale,
            rate=rate,
            lr=lr,
            workers=workers,
        )
        res = run_meta_evolution(evo_cfg)
        search_rejected_nan_inf += res.nan_inf_total
        total_overshoot += res.budget_overshoot_total

        genome_path = output_dir / f"genome_seed{evo_seed}_{mode}.json"
        res.best_genome.save_json(genome_path)
        reloaded = GenomeStateV6.load_json(genome_path)
        sha_ok = reloaded.sha256() == res.best_genome.sha256()

        evo_results.append(
            {
                "evo_seed": evo_seed,
                "elapsed_sec": round(res.elapsed_sec, 3),
                "total_evals": res.total_evals,
                "archive_occupied": res.archive_occupied,
                "archive_coverage": round(res.archive_coverage, 4),
                "archive_lib_active_cells": res.archive_lib_active_cells,
                "best_meta_val_metrics": asdict(res.best_meta_val_metrics),
                "g0_meta_val_metrics": asdict(res.g0_meta_val_metrics),
                "genome_path": str(genome_path),
                "genome_sha256": res.best_genome.sha256(),
                "genome_roundtrip_ok": sha_ok,
                "nan_inf_total": res.nan_inf_total,
                "budget_overshoot_total": res.budget_overshoot_total,
            }
        )

        # Evaluate GT + GT_nolib + controls (incl. LR sweep) on all 4 unseen benchmarks
        for ep_idx in range(n_eval_episodes):
            # Bench 1
            ep_seed_1 = derive_seed(evo_seed, "unseen_bench1", ep_idx)
            b1_batches, b1_model = generate_bench1_12d_comp16_dist12(ep_seed_1, horizon=64 if is_smoke else 96)
            for arm in EVAL_ARMS:
                s = _run_supervised_episode(
                    arm, b1_batches, b1_model, mse, genome_gt=res.best_genome, genome_g0=res.g0_genome, rate=rate, lr=lr
                )
                scores["bench1_12d_comp16_dist12"][arm].append(s.metric)
                per_seed_scores["bench1_12d_comp16_dist12"][evo_seed][arm].append(s.metric)
                eval_nan_inf_total += s.nan_inf_count
                total_overshoot += s.budget_overshoot
                if arm == "GT":
                    gt_lib_usages.append(s.lib_usage)
                    gt_route_adopt_rates.append(s.route_adopt_rate)
                    gt_consolidate_rates.append(s.consolidate_rate)
                    gt_burst_rates.append(s.burst_rate)
                    gt_utils.append(s.util)

            # Bench 2
            ep_seed_2 = derive_seed(evo_seed, "unseen_bench2", ep_idx)
            b2_batches, b2_model = generate_bench2_track4a_nonstationary(ep_seed_2, horizon=60 if is_smoke else 80)
            for arm in EVAL_ARMS:
                s = _run_supervised_episode(
                    arm, b2_batches, b2_model, mse, genome_gt=res.best_genome, genome_g0=res.g0_genome, rate=rate, lr=lr
                )
                scores["bench2_track4a_nonstationary"][arm].append(s.metric)
                per_seed_scores["bench2_track4a_nonstationary"][evo_seed][arm].append(s.metric)
                eval_nan_inf_total += s.nan_inf_count
                total_overshoot += s.budget_overshoot
                if arm == "GT":
                    gt_lib_usages.append(s.lib_usage)
                    gt_route_adopt_rates.append(s.route_adopt_rate)
                    gt_consolidate_rates.append(s.consolidate_rate)
                    gt_burst_rates.append(s.burst_rate)
                    gt_utils.append(s.util)

            # Bench 3
            ep_seed_3 = derive_seed(evo_seed, "unseen_bench3", ep_idx)
            b3_batches, b3_model, b3_src = generate_bench3_track4b_64d_cls(ep_seed_3, horizon=32 if is_smoke else 40)
            adapter_sources["bench3_track4b_64d_cls"] = b3_src
            for arm in EVAL_ARMS:
                s = _run_supervised_episode(
                    arm, b3_batches, b3_model, ce, genome_gt=res.best_genome, genome_g0=res.g0_genome, rate=rate, lr=lr
                )
                scores["bench3_track4b_64d_cls"][arm].append(s.metric)
                per_seed_scores["bench3_track4b_64d_cls"][evo_seed][arm].append(s.metric)
                eval_nan_inf_total += s.nan_inf_count
                total_overshoot += s.budget_overshoot
                if arm == "GT":
                    gt_lib_usages.append(s.lib_usage)
                    gt_route_adopt_rates.append(s.route_adopt_rate)
                    gt_consolidate_rates.append(s.consolidate_rate)
                    gt_burst_rates.append(s.burst_rate)
                    gt_utils.append(s.util)

            # Bench 4
            ep_seed_4 = derive_seed(evo_seed, "unseen_bench4", ep_idx)
            for arm in EVAL_ARMS:
                s, b4_src = run_bench4_phase5c_closedloop_mppi(
                    arm,
                    ep_seed_4,
                    genome_gt=res.best_genome,
                    genome_g0=res.g0_genome,
                    rate=rate,
                    lr=lr,
                    max_steps=45 if is_smoke else 60,
                )
                adapter_sources["bench4_phase5c_closedloop_mppi"] = b4_src
                scores["bench4_phase5c_closedloop_mppi"][arm].append(s.metric)
                per_seed_scores["bench4_phase5c_closedloop_mppi"][evo_seed][arm].append(s.metric)
                eval_nan_inf_total += s.nan_inf_count
                total_overshoot += s.budget_overshoot
                if arm == "GT":
                    gt_lib_usages.append(s.lib_usage)
                    gt_route_adopt_rates.append(s.route_adopt_rate)
                    gt_consolidate_rates.append(s.consolidate_rate)
                    gt_burst_rates.append(s.burst_rate)
                    gt_utils.append(s.util)

    # Statistical comparisons (10,000 paired sign-flip permutations + Holm-Bonferroni over 5 controls, p < 0.01)
    stats_by_bench: dict[str, Any] = {}
    benches_gt_dominates_all5_sig = 0
    benches_gt_beats_all5_mean = 0

    for b_idx, b_name in enumerate(bench_names):
        gt_vals = scores[b_name]["GT"]
        arm_means = {arm: float(np.mean(scores[b_name][arm])) for arm in EVAL_ARMS}
        best_fixed_lr_arm = min(FIXED_LR_SWEEP_ARMS, key=lambda a: arm_means[a])
        best_fixed_lr_scores = scores[b_name][best_fixed_lr_arm]
        arm_means["BP_RMSProp_BestLR"] = arm_means[best_fixed_lr_arm]

        ctrl_score_map: dict[str, list[float]] = {
            "BP_RMSProp": scores[b_name]["BP_RMSProp"],
            "BP_ULLA_Reset": scores[b_name]["BP_ULLA_Reset"],
            "Human_DualCore": scores[b_name]["Human_DualCore"],
            "G0": scores[b_name]["G0"],
            "BP_RMSProp_BestLR": best_fixed_lr_scores,
        }

        raw_tests: list[dict[str, float]] = []
        for c_idx, ctrl in enumerate(PRIMARY_CONTROL_ARMS):
            res_t = paired_sign_flip_permutation_test(
                gt_vals,
                ctrl_score_map[ctrl],
                n_perm=10_000,
                seed=20260606 + b_idx * 100 + c_idx,
            )
            raw_tests.append(res_t)

        p_holm = holm_bonferroni([t["p_raw"] for t in raw_tests])
        ctrl_dict: dict[str, Any] = {}
        all5_better = True
        all5_sig = True
        for ctrl, res_t, ph in zip(PRIMARY_CONTROL_ARMS, raw_tests, p_holm):
            res_t["p_holm_5ctrl"] = ph
            ctrl_dict[ctrl] = res_t
            if res_t["mean_diff_gt_minus_ctrl"] >= 0.0:
                all5_better = False
                all5_sig = False
            elif ph >= 0.01:
                all5_sig = False

        if all5_better:
            benches_gt_beats_all5_mean += 1
        if all5_sig:
            benches_gt_dominates_all5_sig += 1

        gt_vs_nolib = paired_sign_flip_permutation_test(
            gt_vals,
            scores[b_name]["GT_nolib"],
            n_perm=10_000,
            seed=20260606 + b_idx * 100 + 99,
        )
        per_seed_means = {
            str(seed): {arm: float(np.mean(per_seed_scores[b_name][seed][arm])) for arm in EVAL_ARMS}
            for seed in evo_seeds
        }

        stats_by_bench[b_name] = {
            "adapter_source": adapter_sources[b_name],
            "best_fixed_lr_selected": best_fixed_lr_arm,
            "arm_means": arm_means,
            "per_seed_means": per_seed_means,
            "vs_controls": ctrl_dict,
            "gt_vs_gt_nolib": gt_vs_nolib,
            "gt_beats_all5_mean": all5_better,
            "gt_dominates_all5_holm_p001": all5_sig,
        }

    mean_lib_usage = float(np.mean(gt_lib_usages)) if gt_lib_usages else 0.0
    mean_route_adopt_rate = float(np.mean(gt_route_adopt_rates)) if gt_route_adopt_rates else 0.0
    mean_consolidate_rate = float(np.mean(gt_consolidate_rates)) if gt_consolidate_rates else 0.0
    mean_burst_rate = float(np.mean(gt_burst_rates)) if gt_burst_rates else 0.0
    mean_util = float(np.mean(gt_utils)) if gt_utils else 0.0
    mean_meta_val_fit = float(np.mean([e["best_meta_val_metrics"]["fitness"] for e in evo_results]))

    # Automatic Gate Determination: G-M2v6-0 / G-M2v6-1 / G-M2v6-2 (M2 v6.2)
    g0_pass = (
        bool(ast_audit["passed"])
        and eval_nan_inf_total == 0
        and search_rejected_nan_inf == 0
        and total_overshoot == 0
        and all(bool(e["genome_roundtrip_ok"]) for e in evo_results)
        and max_step_scale == 1.0
    )
    g1_pass = (
        g0_pass
        and (mean_meta_val_fit < 1.0)
        and (mean_util > 0.25)
        and (mean_route_adopt_rate > 0.0 or mean_burst_rate > 0.0)
    )
    g2_pass = g1_pass and (benches_gt_dominates_all5_sig >= 3)

    elapsed_total = time.perf_counter() - t_start

    report_body: dict[str, Any] = {
        "schema_version": "m2_v6_2_audit_v1",
        "mode": mode,
        "workers": workers,
        "evo_seeds": evo_seeds,
        "budget_scale": budget_scale,
        "n_eval_episodes_per_seed": n_eval_episodes,
        "elapsed_sec": round(elapsed_total, 3),
        "static_zero_byte_audit": ast_audit,
        "integrity": {
            "base_lr": lr,
            "max_step_scale": max_step_scale,
            "c_consolidate": c_consolidate,
            "eval_nan_inf_total": eval_nan_inf_total,
            "search_rejected_nan_inf": search_rejected_nan_inf,
            "total_budget_overshoot": total_overshoot,
            "gt_mean_lib_usage": round(mean_lib_usage, 6),
            "gt_mean_route_adopt_rate": round(mean_route_adopt_rate, 6),
            "gt_mean_consolidate_rate": round(mean_consolidate_rate, 6),
            "gt_mean_burst_rate": round(mean_burst_rate, 6),
            "gt_mean_util": round(mean_util, 6),
            "mean_meta_val_fitness": round(mean_meta_val_fit, 6),
        },
        "evolution": evo_results,
        "benchmarks": stats_by_bench,
        "gates": {
            "G-M2v6-0": g0_pass,
            "G-M2v6-1": g1_pass,
            "G-M2v6-2": g2_pass,
            "benches_gt_beats_all5_mean": benches_gt_beats_all5_mean,
            "benches_gt_dominates_all5_holm_p001": benches_gt_dominates_all5_sig,
        },
    }

    report_sha256 = canonical_json_sha256(report_body)
    signed_envelope = {
        "report": report_body,
        "sha256": report_sha256,
    }
    report_path = output_dir / f"audit_{mode}_report.json"
    report_path.write_text(json.dumps(signed_envelope, sort_keys=True, indent=2, ensure_ascii=True), encoding="utf-8")

    print(
        json.dumps(
            {
                "mode": mode,
                "elapsed_sec": round(elapsed_total, 2),
                "report_path": str(report_path),
                "report_sha256": report_sha256,
                "eval_nan_inf_total": eval_nan_inf_total,
                "search_rejected_nan_inf": search_rejected_nan_inf,
                "total_budget_overshoot": total_overshoot,
                "gt_mean_lib_usage": round(mean_lib_usage, 4),
                "gt_mean_route_adopt_rate": round(mean_route_adopt_rate, 4),
                "gt_mean_consolidate_rate": round(mean_consolidate_rate, 4),
                "gt_mean_burst_rate": round(mean_burst_rate, 4),
                "gt_mean_util": round(mean_util, 4),
                "mean_meta_val_fitness": round(mean_meta_val_fit, 4),
                "gates": report_body["gates"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return signed_envelope


def main() -> None:
    parser = argparse.ArgumentParser(description="NEURO-RSI / M2 v6.2 Full & Smoke Audit Runner")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke", help="Execution mode")
    parser.add_argument("--workers", type=int, default=1, help="ProcessPoolExecutor workers for meta-evolution")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "sandbox_outputs" / "m2_v6_2"),
        help="Output directory for SHA-256 signed JSON reports and genomes",
    )
    args = parser.parse_args()
    run_audit(mode=args.mode, workers=max(1, int(args.workers)), output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()
