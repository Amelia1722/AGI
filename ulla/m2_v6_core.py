"""NEURO-RSI / M2 v6 8-Head Complete 2nd-Order Execution Engine.

Implements:
  - GenomeStateV6: 8 symbolic AST heads with pure JSON persistence (no pickle / torch.save)
  - Shared bc1/bc2 optimizers: BPRMSPropOptimizer and SymbolicASTOptimizer
  - Dimensionless scale-invariant observation terminals (§1.3)
  - Full-range prog_adapt decoding with ComputeAccountant token bucket (§1.2–§1.3)
  - 3-stage ModuleLibrary lifecycle (PROBATIONARY / ACTIVE / ARCHIVED) governed by
    prog_score and prog_retain (zero hardcoded 0.45 safety valve)
  - Read-only reuse of SurpriseChangePointGate from ulla.gate
  - Zero-byte transfer: no benchmark, environment, or app/ imports.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from ulla.ast_vm import (
    ASTNode,
    CompiledAST,
    ComputeAccountant,
    canonical_json_sha256,
    compute_normalized_grad_moments,
)
from ulla.gate import GateConfig, GateOutput, SurpriseChangePointGate

# ---------------------------------------------------------------------------
# Terminal Schemas (§1.3)
# ---------------------------------------------------------------------------

CONTROL_TERMINALS: tuple[str, ...] = (
    "r_loss",
    "d_loss",
    "z_surp",
    "step_since_cp",
    "b_fill",
    "b_overflow",
    "has_plan",
    "has_lib",
    "lib_fill",
)

SCORE_TERMINALS: tuple[str, ...] = (
    "mod_r_loss",
    "mod_win_rate",
    "mod_age",
    "mod_stage",
    "r_loss",
    "z_surp",
    "b_fill",
    "lib_fill",
)

RETAIN_TERMINALS: tuple[str, ...] = (
    "mod_win_rate",
    "mod_use_rate",
    "mod_age",
    "mod_stage",
    "mod_r_loss",
    "lib_fill",
    "z_surp",
    "b_fill",
)

UPDATE_TERMINALS: tuple[str, ...] = (
    "g_norm",
    "m_norm",
    "align",
    "belief_norm",
    "z_surp",
    "b_fill",
)

HEAD_NAMES: tuple[str, ...] = (
    "prog_adapt",
    "prog_route",
    "prog_consolidate",
    "prog_reset",
    "prog_replay",
    "prog_score",
    "prog_retain",
    "prog_update",
)

HEAD_TERMINALS: dict[str, tuple[str, ...]] = {
    "prog_adapt": CONTROL_TERMINALS,
    "prog_route": CONTROL_TERMINALS,
    "prog_consolidate": CONTROL_TERMINALS,
    "prog_reset": CONTROL_TERMINALS,
    "prog_replay": CONTROL_TERMINALS,
    "prog_score": SCORE_TERMINALS,
    "prog_retain": RETAIN_TERMINALS,
    "prog_update": UPDATE_TERMINALS,
}


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p_clamped = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(p_clamped / (1.0 - p_clamped))


# ---------------------------------------------------------------------------
# GenomeState v6 (8-Head Symbolic Genome + JSON Persistence)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenomeStateV6:
    """Complete 8-head 2nd-order symbolic genome (v6)."""

    prog_adapt: ASTNode
    prog_route: ASTNode
    prog_consolidate: ASTNode
    prog_reset: ASTNode
    prog_replay: ASTNode
    prog_score: ASTNode
    prog_retain: ASTNode
    prog_update: ASTNode
    version: str = "v6"
    metadata: dict[str, Any] = field(default_factory=dict)

    def head_map(self) -> dict[str, ASTNode]:
        return {
            "prog_adapt": self.prog_adapt,
            "prog_route": self.prog_route,
            "prog_consolidate": self.prog_consolidate,
            "prog_reset": self.prog_reset,
            "prog_replay": self.prog_replay,
            "prog_score": self.prog_score,
            "prog_retain": self.prog_retain,
            "prog_update": self.prog_update,
        }

    def total_nodes(self) -> int:
        return sum(ast.node_count() for ast in self.head_map().values())

    def compile_all(self, *, fold_constants: bool = True) -> dict[str, CompiledAST]:
        heads = self.head_map()
        return {
            name: CompiledAST(heads[name], HEAD_TERMINALS[name], fold_constants=fold_constants)
            for name in HEAD_NAMES
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "heads": {name: ast.to_dict() for name, ast in self.head_map().items()},
            "metadata": dict(self.metadata),
        }

    def sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, ensure_ascii=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenomeStateV6:
        version = str(data.get("version", "v6"))
        heads = data["heads"]
        metadata = dict(data.get("metadata", {}))
        return cls(
            prog_adapt=ASTNode.from_dict(heads["prog_adapt"]),
            prog_route=ASTNode.from_dict(heads["prog_route"]),
            prog_consolidate=ASTNode.from_dict(heads["prog_consolidate"]),
            prog_reset=ASTNode.from_dict(heads["prog_reset"]),
            prog_replay=ASTNode.from_dict(heads["prog_replay"]),
            prog_score=ASTNode.from_dict(heads["prog_score"]),
            prog_retain=ASTNode.from_dict(heads["prog_retain"]),
            prog_update=ASTNode.from_dict(heads["prog_update"]),
            version=version,
            metadata=metadata,
        )

    @classmethod
    def from_json(cls, raw: str) -> GenomeStateV6:
        return cls.from_dict(json.loads(raw))

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> GenomeStateV6:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def make_neutral_g0(k_burst: int = 8) -> GenomeStateV6:
    """Construct calibrated neutral initial genome G0 (§1.3).

    - prog_adapt = CONST(0.0) -> centered decode_prog_adapt decodes to exactly 1 adapt step.
    - prog_update = VAR("g_norm") -> bit-exact match with BP_RMSProp.
    - Outer library/reset/replay gates start conservatively off (CONST(-2.0)).
    """
    kb = max(2, int(k_burst))
    return GenomeStateV6(
        prog_adapt=ASTNode.const(0.0),
        prog_route=ASTNode.const(-2.0),
        prog_consolidate=ASTNode.const(-2.0),
        prog_reset=ASTNode.const(-2.0),
        prog_replay=ASTNode.const(-2.0),
        prog_score=ASTNode.unary("NEG", ASTNode.var("mod_r_loss")),
        prog_retain=ASTNode.var("mod_win_rate"),
        prog_update=ASTNode.var("g_norm"),
        version="v6",
        metadata={"tag": "G0_neutral", "calibrated_k_burst": kb},
    )


# ---------------------------------------------------------------------------
# Shared bc1 / bc2 Optimizers (§1.3 Parity Contract)
# ---------------------------------------------------------------------------


@dataclass
class _ParamMomentState:
    m: torch.Tensor
    v: torch.Tensor
    s: torch.Tensor
    t: int = 0


class BPRMSPropOptimizer:
    """Reference BP_RMSProp optimizer backed by shared compute_normalized_grad_moments."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        *,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        grad_clip: float | None = None,
    ) -> None:
        self.params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.grad_clip = grad_clip
        self._state: dict[int, _ParamMomentState] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def reset_moments(self, *, keep_v: bool = False) -> None:
        if not keep_v:
            self._state.clear()
            return
        for st in self._state.values():
            st.m.zero_()
            st.s.zero_()

    @torch.no_grad()
    def step(self) -> None:
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip)
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            st = self._state.get(pid)
            if st is None:
                st = _ParamMomentState(
                    m=torch.zeros_like(p),
                    v=torch.zeros_like(p),
                    s=torch.zeros_like(p),
                    t=0,
                )
                self._state[pid] = st
            st.t += 1
            moments = compute_normalized_grad_moments(
                g=g,
                m=st.m,
                v=st.v,
                s=st.s,
                t=st.t,
                beta1=self.beta1,
                beta2=self.beta2,
                eps=self.eps,
            )
            st.m = moments.m_new
            st.v = moments.v_new
            st.s = moments.s_new
            p.data.add_(moments.g_norm, alpha=-self.lr)


class SymbolicASTOptimizer:
    """2nd-order evolved 1st-order optimizer using CompiledAST prog_update.

    Calls the exact same compute_normalized_grad_moments as BPRMSPropOptimizer.
    When prog_update is VAR("g_norm"), weight updates are bit-exact with BPRMSPropOptimizer.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        compiled_prog_update: CompiledAST,
        *,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        grad_clip: float | None = None,
        max_step_scale: float = 1.0,
        max_elem_step: float = 4.0,
    ) -> None:
        self.params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        self.compiled_prog_update = compiled_prog_update
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.grad_clip = grad_clip
        self.max_step_scale = float(max_step_scale)
        self.max_elem_step = float(max_elem_step)
        self._is_identity_g_norm: bool = (compiled_prog_update.simplified_ast == ASTNode.var("g_norm"))
        self._state: dict[int, _ParamMomentState] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def reset_moments(self, *, keep_v: bool = False) -> None:
        if not keep_v:
            self._state.clear()
            return
        for st in self._state.values():
            st.m.zero_()
            st.s.zero_()

    @torch.no_grad()
    def step(self, *, z_surp: float = 0.0, b_fill: float = 0.0) -> None:
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip)
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            st = self._state.get(pid)
            if st is None:
                st = _ParamMomentState(
                    m=torch.zeros_like(p),
                    v=torch.zeros_like(p),
                    s=torch.zeros_like(p),
                    t=0,
                )
                self._state[pid] = st
            st.t += 1
            moments = compute_normalized_grad_moments(
                g=g,
                m=st.m,
                v=st.v,
                s=st.s,
                t=st.t,
                beta1=self.beta1,
                beta2=self.beta2,
                eps=self.eps,
            )
            st.m = moments.m_new
            st.v = moments.v_new
            st.s = moments.s_new
            if self._is_identity_g_norm:
                step_dir = moments.g_norm
            else:
                env_pos: dict[str, torch.Tensor | float] = {
                    "g_norm": moments.g_norm,
                    "m_norm": moments.m_norm,
                    "align": moments.align,
                    "belief_norm": moments.belief_norm,
                    "z_surp": float(z_surp),
                    "b_fill": float(b_fill),
                }
                env_neg: dict[str, torch.Tensor | float] = {
                    "g_norm": -moments.g_norm,
                    "m_norm": -moments.m_norm,
                    "align": moments.align,
                    "belief_norm": -moments.belief_norm,
                    "z_surp": float(z_surp),
                    "b_fill": float(b_fill),
                }
                u_pos = self.compiled_prog_update.eval_tensor(env_pos, ref_tensor=g)
                u_neg = self.compiled_prog_update.eval_tensor(env_neg, ref_tensor=g)
                step_dir = 0.5 * (u_pos - u_neg)
                step_dir = torch.nan_to_num(step_dir, nan=0.0, posinf=0.0, neginf=0.0)
                g_rms = torch.sqrt(torch.mean(moments.g_norm * moments.g_norm) + 1e-12)
                ref_rms = g_rms
                s_rms = torch.sqrt(torch.mean(step_dir * step_dir) + 1e-12)
                max_rms = self.max_step_scale * ref_rms
                scale = torch.clamp(max_rms / s_rms, max=1.0)
                step_dir = torch.clamp(step_dir * scale, -self.max_elem_step, self.max_elem_step)
            p.data.add_(step_dir, alpha=-self.lr)


# ---------------------------------------------------------------------------
# 3-Stage Slow Module Library Lifecycle (No Hardcoded Safety Valve)
# ---------------------------------------------------------------------------


class ModuleStage(IntEnum):
    PROBATIONARY = 0
    ACTIVE = 1
    ARCHIVED = 2


@dataclass
class LibraryModule:
    module_id: int
    weights: dict[str, torch.Tensor]
    stage: ModuleStage = ModuleStage.PROBATIONARY
    created_step: int = 0
    last_used_step: int = 0
    eval_count: int = 0
    win_count: int = 0
    use_count: int = 0
    ema_r_loss: float = 1.0

    @property
    def win_rate(self) -> float:
        return self.win_count / float(max(1, self.eval_count))

    @property
    def use_rate(self) -> float:
        return self.use_count / float(max(1, self.eval_count))

    @property
    def stage_norm(self) -> float:
        return float(int(self.stage)) / 2.0


def _clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _load_state_dict(model: nn.Module, weights: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in weights:
                v.copy_(weights[k])


class ModuleLibrary:
    """3-stage module library (PROBATIONARY -> ACTIVE -> ARCHIVED) governed by
    evolved prog_score and prog_retain heads.
    """

    def __init__(self, k_max: int = 16, promote_wins: int = 2) -> None:
        self.k_max = max(1, int(k_max))
        self.promote_wins = max(1, int(promote_wins))
        self.modules: list[LibraryModule] = []
        self._next_id: int = 0

    def reset(self) -> None:
        self.modules.clear()
        self._next_id = 0

    def __len__(self) -> int:
        return len(self.modules)

    @property
    def fill_ratio(self) -> float:
        return len(self.modules) / float(self.k_max)

    def add_probationary(
        self,
        model: nn.Module,
        step: int,
        compiled_retain: CompiledAST,
        *,
        z_surp: float,
        b_fill: float,
    ) -> LibraryModule:
        mod = LibraryModule(
            module_id=self._next_id,
            weights=_clone_state_dict(model),
            stage=ModuleStage.PROBATIONARY,
            created_step=step,
            last_used_step=step,
        )
        self._next_id += 1
        self.modules.append(mod)
        self.maintain_lifecycle(step, compiled_retain, z_surp=z_surp, b_fill=b_fill)
        return mod

    def record_eval(self, mod: LibraryModule, mod_r_loss: float, won: bool, step: int) -> None:
        mod.eval_count += 1
        mod.ema_r_loss = 0.8 * mod.ema_r_loss + 0.2 * mod_r_loss
        if won:
            mod.win_count += 1
            mod.use_count += 1
            mod.last_used_step = step
            if mod.stage == ModuleStage.PROBATIONARY and mod.win_count >= self.promote_wins:
                mod.stage = ModuleStage.ACTIVE
            elif mod.stage == ModuleStage.ARCHIVED:
                mod.stage = ModuleStage.ACTIVE

    def maintain_lifecycle(
        self,
        step: int,
        compiled_retain: CompiledAST,
        *,
        z_surp: float,
        b_fill: float,
    ) -> int:
        """Update stages and evict lowest prog_retain module(s) when over k_max."""
        if not self.modules:
            return 0

        lib_fill = self.fill_ratio
        scores: list[tuple[float, int, LibraryModule]] = []
        for idx, mod in enumerate(self.modules):
            age = math.tanh(max(0, step - mod.created_step) / 50.0)
            env = {
                "mod_win_rate": mod.win_rate,
                "mod_use_rate": mod.use_rate,
                "mod_age": age,
                "mod_stage": mod.stage_norm,
                "mod_r_loss": max(0.0, min(5.0, mod.ema_r_loss)),
                "lib_fill": lib_fill,
                "z_surp": z_surp,
                "b_fill": b_fill,
            }
            ret_score = compiled_retain.eval_scalar(env)
            if mod.stage == ModuleStage.ACTIVE and mod.eval_count >= 3 and ret_score < 0.0:
                mod.stage = ModuleStage.ARCHIVED
            scores.append((ret_score, idx, mod))

        evicted = 0
        if len(self.modules) > self.k_max:
            # Sort ascending by retention score; keep highest k_max
            scores.sort(key=lambda item: (item[0], item[1]))
            drop_ids = {item[2].module_id for item in scores[: len(self.modules) - self.k_max]}
            self.modules = [m for m in self.modules if m.module_id not in drop_ids]
            evicted = len(drop_ids)
        return evicted


# ---------------------------------------------------------------------------
# Full-Range prog_adapt Decoding (§1.3)
# ---------------------------------------------------------------------------


def decode_prog_adapt(raw_output: float, accountant: ComputeAccountant) -> tuple[int, int]:
    """Centered full-range decoding of prog_adapt output (M2 v6.2).

    0.0 maps to k_req = 1; negative values bank (k_req = 0); positive values burst (k_req >= 2).
    """
    k_burst = accountant.k_burst
    if k_burst <= 1:
        k_req = 1 if float(raw_output) >= 0.0 else 0
    else:
        base_logit = _logit(1.0 / float(k_burst))
        f_t = _sigmoid(2.0 * float(raw_output) + base_logit)
        k_req = int(round(f_t * float(k_burst)))
        k_req = max(0, min(k_burst, k_req))
    k_exec = min(k_req, accountant.max_affordable_steps())
    return k_req, k_exec


# ---------------------------------------------------------------------------
# 8-Head Complete 2nd-Order Execution Engine
# ---------------------------------------------------------------------------


@dataclass
class EngineConfig:
    rate: float = 4.0
    c_fwd: float = 1.0
    c_bwd: float = 2.0
    c_consolidate: float = 1.0
    b_max_mult: float = 6.0
    lr: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.99
    eps: float = 1e-8
    grad_clip: float | None = None
    max_step_scale: float = 1.0
    max_elem_step: float = 4.0
    ema_loss_decay: float = 0.9
    k_max: int = 16
    max_route_candidates: int = 4
    replay_capacity: int = 32
    library_enabled: bool = True
    gate_config: GateConfig = field(default_factory=GateConfig)

    @property
    def c_step(self) -> float:
        return self.c_fwd + self.c_bwd


@dataclass
class StepTelemetry:
    step: int
    eval_loss: float
    k_req: int
    k_exec: int
    tokens_after: float
    total_spent: float
    b_fill: float
    b_overflow: float
    z_surp: float
    change_point: bool
    routed: bool
    consolidated: bool
    replayed: int
    reset_triggered: bool
    lib_size: int


class M2V6Engine:
    """Complete 8-head 2nd-order execution engine for NEURO-RSI / M2 v6."""

    def __init__(
        self,
        model: nn.Module,
        genome: GenomeStateV6,
        config: EngineConfig | None = None,
    ) -> None:
        self.cfg = config or EngineConfig()
        self.model = model
        self.genome = genome
        self.compiled: dict[str, CompiledAST] = genome.compile_all(fold_constants=True)

        self.accountant = ComputeAccountant(
            rate=self.cfg.rate,
            c_fwd=self.cfg.c_fwd,
            c_bwd=self.cfg.c_bwd,
            b_max_mult=self.cfg.b_max_mult,
        )
        self.gate = SurpriseChangePointGate(self.cfg.gate_config)
        self.optimizer = SymbolicASTOptimizer(
            list(model.parameters()),
            self.compiled["prog_update"],
            lr=self.cfg.lr,
            beta1=self.cfg.beta1,
            beta2=self.cfg.beta2,
            eps=self.cfg.eps,
            grad_clip=self.cfg.grad_clip,
            max_step_scale=self.cfg.max_step_scale,
            max_elem_step=self.cfg.max_elem_step,
        )
        self.library = ModuleLibrary(k_max=self.cfg.k_max)
        self._replay_buf: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=self.cfg.replay_capacity)

        self.step_count: int = 0
        self.ema_loss: float | None = None
        self.prev_loss: float | None = None
        self.steps_since_cp: int = 0
        self.has_plan: float = 0.0

    def reset_episode(self) -> None:
        self.accountant.reset()
        self.gate.reset()
        self.optimizer.reset_moments(keep_v=False)
        self.library.reset()
        self._replay_buf.clear()
        self.step_count = 0
        self.ema_loss = None
        self.prev_loss = None
        self.steps_since_cp = 0
        self.has_plan = 0.0

    def _compute_control_env(self, loss_t: float, gate_out: GateOutput) -> dict[str, float]:
        ema = self.ema_loss if self.ema_loss is not None else loss_t
        prev = self.prev_loss if self.prev_loss is not None else loss_t
        denom = abs(ema) + 1e-6

        r_loss = max(0.0, min(5.0, loss_t / denom))
        d_loss = max(-3.0, min(3.0, (loss_t - prev) / denom))
        z_surp = math.tanh(gate_out.z_score / 3.0)
        step_since_cp = math.tanh(float(self.steps_since_cp) / 20.0)

        return {
            "r_loss": r_loss,
            "d_loss": d_loss,
            "z_surp": z_surp,
            "step_since_cp": step_since_cp,
            "b_fill": self.accountant.b_fill,
            "b_overflow": self.accountant.b_overflow,
            "has_plan": self.has_plan,
            "has_lib": 1.0 if (self.cfg.library_enabled and len(self.library) > 0) else 0.0,
            "lib_fill": self.library.fill_ratio if self.cfg.library_enabled else 0.0,
        }

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        has_plan: bool = False,
    ) -> StepTelemetry:
        """Execute one online step under strict ComputeAccountant token-bucket control."""
        self.step_count += 1
        self.has_plan = 1.0 if has_plan else 0.0
        self.accountant.begin_step()

        # 1. Forward evaluation (c_fwd)
        eval_loss = 0.0
        if self.accountant.spend(self.cfg.c_fwd, category="fwd"):
            with torch.no_grad():
                pred = self.model(x)
                eval_loss = float(loss_fn(pred, y).item())
                if not math.isfinite(eval_loss):
                    eval_loss = 1e6

        gate_out = self.gate.observe(eval_loss)
        if gate_out.change_point:
            self.steps_since_cp = 0
        else:
            self.steps_since_cp += 1

        if self.ema_loss is None:
            self.ema_loss = eval_loss
        else:
            d = self.cfg.ema_loss_decay
            self.ema_loss = d * self.ema_loss + (1.0 - d) * eval_loss

        ctrl_env = self._compute_control_env(eval_loss, gate_out)
        self.prev_loss = eval_loss
        z_surp = ctrl_env["z_surp"]

        # 2. Optional library routing (prog_route + prog_score)
        routed = False
        if self.cfg.library_enabled and len(self.library) > 0:
            route_out = self.compiled["prog_route"].eval_scalar(ctrl_env)
            if _sigmoid(route_out) > 0.5:
                routed = self._route_library(x, y, loss_fn, eval_loss, ctrl_env)

        # 3. Optional optimizer reset (prog_reset)
        reset_triggered = False
        reset_out = self.compiled["prog_reset"].eval_scalar(ctrl_env)
        if _sigmoid(reset_out) > 0.5:
            self.optimizer.reset_moments(keep_v=True)
            reset_triggered = True

        # Refresh budget terminals before prog_adapt
        ctrl_env["b_fill"] = self.accountant.b_fill
        ctrl_env["b_overflow"] = self.accountant.b_overflow

        # 4. Full-range prog_adapt decoding & adaptation updates
        adapt_raw = self.compiled["prog_adapt"].eval_scalar(ctrl_env)
        k_req, k_exec = decode_prog_adapt(adapt_raw, self.accountant)
        for _ in range(k_exec):
            if not self.accountant.spend(self.cfg.c_step, category="adapt"):
                break
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            self.optimizer.step(z_surp=z_surp, b_fill=self.accountant.b_fill)

        # 5. Optional consolidation (prog_consolidate + prog_retain) & replay (prog_replay)
        consolidated = False
        replayed = 0
        if self.cfg.library_enabled:
            ctrl_env["b_fill"] = self.accountant.b_fill
            ctrl_env["b_overflow"] = self.accountant.b_overflow
            ctrl_env["has_lib"] = 1.0 if len(self.library) > 0 else 0.0
            ctrl_env["lib_fill"] = self.library.fill_ratio

            cons_out = self.compiled["prog_consolidate"].eval_scalar(ctrl_env)
            if _sigmoid(cons_out) > 0.5 and self.accountant.spend(self.cfg.c_consolidate, category="consolidate"):
                self.library.add_probationary(
                    self.model,
                    self.step_count,
                    self.compiled["prog_retain"],
                    z_surp=z_surp,
                    b_fill=self.accountant.b_fill,
                )
                consolidated = True

            replay_out = self.compiled["prog_replay"].eval_scalar(ctrl_env)
            if _sigmoid(replay_out) > 0.5 and len(self._replay_buf) > 0:
                if self.accountant.spend(self.cfg.c_step, category="replay"):
                    rx, ry = self._replay_buf[-1]
                    self.optimizer.zero_grad()
                    rpred = self.model(rx)
                    rloss = loss_fn(rpred, ry)
                    rloss.backward()
                    self.optimizer.step(z_surp=z_surp, b_fill=self.accountant.b_fill)
                    replayed = 1

            self._replay_buf.append((x.detach().clone(), y.detach().clone()))

        return StepTelemetry(
            step=self.step_count,
            eval_loss=eval_loss,
            k_req=k_req,
            k_exec=k_exec,
            tokens_after=self.accountant.tokens,
            total_spent=self.accountant.total_spent,
            b_fill=self.accountant.b_fill,
            b_overflow=self.accountant.b_overflow,
            z_surp=z_surp,
            change_point=gate_out.change_point,
            routed=routed,
            consolidated=consolidated,
            replayed=replayed,
            reset_triggered=reset_triggered,
            lib_size=len(self.library),
        )

    def _route_library(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        current_loss: float,
        ctrl_env: Mapping[str, float],
    ) -> bool:
        """Score candidate library modules under strict c_fwd accounting."""
        backup = _clone_state_dict(self.model)
        ema = (self.ema_loss if self.ema_loss is not None else current_loss) + 1e-6

        best_mod: LibraryModule | None = None
        best_score: float = -math.inf
        best_loss: float = current_loss
        evaluated: list[tuple[LibraryModule, float]] = []

        # Prioritize ACTIVE then PROBATIONARY then ARCHIVED, bounded by max_route_candidates
        candidates = sorted(
            self.library.modules,
            key=lambda m: (0 if m.stage == ModuleStage.ACTIVE else (1 if m.stage == ModuleStage.PROBATIONARY else 2), -m.win_rate),
        )[: self.cfg.max_route_candidates]

        for mod in candidates:
            if not self.accountant.spend(self.cfg.c_fwd, category="library"):
                break
            _load_state_dict(self.model, mod.weights)
            with torch.no_grad():
                pred = self.model(x)
                m_loss = float(loss_fn(pred, y).item())
                if not math.isfinite(m_loss):
                    m_loss = 1e6
            mod_r_loss = max(0.0, min(5.0, m_loss / abs(ema)))
            age = math.tanh(max(0, self.step_count - mod.created_step) / 50.0)
            score_env = {
                "mod_r_loss": mod_r_loss,
                "mod_win_rate": mod.win_rate,
                "mod_age": age,
                "mod_stage": mod.stage_norm,
                "r_loss": ctrl_env["r_loss"],
                "z_surp": ctrl_env["z_surp"],
                "b_fill": self.accountant.b_fill,
                "lib_fill": self.library.fill_ratio,
            }
            sc = self.compiled["prog_score"].eval_scalar(score_env)
            evaluated.append((mod, mod_r_loss))
            if sc > best_score:
                best_score = sc
                best_mod = mod
                best_loss = m_loss

        adopted = False
        if best_mod is not None and best_loss < current_loss:
            _load_state_dict(self.model, best_mod.weights)
            self.optimizer.reset_moments(keep_v=True)
            adopted = True
        else:
            _load_state_dict(self.model, backup)

        for mod, mod_r_loss in evaluated:
            self.library.record_eval(
                mod,
                mod_r_loss=mod_r_loss,
                won=(adopted and best_mod is not None and mod.module_id == best_mod.module_id),
                step=self.step_count,
            )
        return adopted


# ---------------------------------------------------------------------------
# Reference BP_RMSProp Online Runner (Shared ComputeAccountant + bc1/bc2)
# ---------------------------------------------------------------------------


class BPRMSPropRunner:
    """Reference BP_RMSProp online loop using identical ComputeAccountant and bc1/bc2."""

    def __init__(
        self,
        model: nn.Module,
        *,
        rate: float = 4.0,
        c_fwd: float = 1.0,
        c_bwd: float = 2.0,
        b_max_mult: float = 6.0,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        grad_clip: float | None = None,
    ) -> None:
        self.model = model
        self.accountant = ComputeAccountant(
            rate=rate,
            c_fwd=c_fwd,
            c_bwd=c_bwd,
            b_max_mult=b_max_mult,
        )
        self.optimizer = BPRMSPropOptimizer(
            list(model.parameters()),
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            grad_clip=grad_clip,
        )

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> float:
        self.accountant.begin_step()
        eval_loss = 0.0
        if self.accountant.spend(self.accountant.c_fwd, category="fwd"):
            with torch.no_grad():
                pred = self.model(x)
                eval_loss = float(loss_fn(pred, y).item())
        if self.accountant.spend(self.accountant.c_step, category="adapt"):
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            self.optimizer.step()
        return eval_loss
