"""Pure symbolic AST grammar, bytecode VM, constant folding, shared bc1/bc2 moments,
and strict token-bucket ComputeAccountant for NEURO-RSI M2 v6.

Zero-byte transfer invariant: no benchmark, environment, or app/ imports.
Serialization invariant: pure JSON-compatible dicts only (no pickle / torch.save).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

# ---------------------------------------------------------------------------
# Pure Mathematical Grammar
# ---------------------------------------------------------------------------

UNARY_OPS: tuple[str, ...] = (
    "NEG",
    "ABS",
    "TANH",
    "SIGMOID",
    "SIGN",
    "SQUARE",
    "RELU",
    "LOG1P_ABS",
)

BINARY_OPS: tuple[str, ...] = (
    "ADD",
    "SUB",
    "MUL",
    "SAFE_DIV",
    "MAX",
    "MIN",
)

ALL_OPS: frozenset[str] = frozenset({"VAR", "CONST", *UNARY_OPS, *BINARY_OPS})

_SAFE_CLIP: float = 1e6
_DIV_EPS: float = 1e-6


def _safe_float(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x > _SAFE_CLIP:
        return _SAFE_CLIP
    if x < -_SAFE_CLIP:
        return -_SAFE_CLIP
    return float(x)


def _scalar_sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _eval_unary_scalar(op: str, a: float) -> float:
    if op == "NEG":
        return _safe_float(-a)
    if op == "ABS":
        return _safe_float(abs(a))
    if op == "TANH":
        return math.tanh(max(-40.0, min(40.0, a)))
    if op == "SIGMOID":
        return _scalar_sigmoid(a)
    if op == "SIGN":
        return 1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0)
    if op == "SQUARE":
        c = max(-1e3, min(1e3, a))
        return _safe_float(c * c)
    if op == "RELU":
        return _safe_float(a if a > 0.0 else 0.0)
    if op == "LOG1P_ABS":
        return math.log1p(min(_SAFE_CLIP, abs(a)))
    raise ValueError(f"Unknown unary op: {op}")


def _eval_binary_scalar(op: str, a: float, b: float) -> float:
    if op == "ADD":
        return _safe_float(a + b)
    if op == "SUB":
        return _safe_float(a - b)
    if op == "MUL":
        return _safe_float(a * b)
    if op == "SAFE_DIV":
        denom = b if abs(b) >= _DIV_EPS else (_DIV_EPS if b >= 0.0 else -_DIV_EPS)
        return _safe_float(a / denom)
    if op == "MAX":
        return _safe_float(a if a >= b else b)
    if op == "MIN":
        return _safe_float(a if a <= b else b)
    raise ValueError(f"Unknown binary op: {op}")


def _safe_tensor(t: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.nan_to_num(t, nan=0.0, posinf=_SAFE_CLIP, neginf=-_SAFE_CLIP), -_SAFE_CLIP, _SAFE_CLIP)


def _eval_unary_tensor(op: str, a: torch.Tensor) -> torch.Tensor:
    if op == "NEG":
        return _safe_tensor(-a)
    if op == "ABS":
        return _safe_tensor(torch.abs(a))
    if op == "TANH":
        return torch.tanh(torch.clamp(a, -40.0, 40.0))
    if op == "SIGMOID":
        return torch.sigmoid(torch.clamp(a, -40.0, 40.0))
    if op == "SIGN":
        return torch.sign(a)
    if op == "SQUARE":
        c = torch.clamp(a, -1e3, 1e3)
        return _safe_tensor(c * c)
    if op == "RELU":
        return _safe_tensor(torch.relu(a))
    if op == "LOG1P_ABS":
        return torch.log1p(torch.clamp(torch.abs(a), max=_SAFE_CLIP))
    raise ValueError(f"Unknown unary op: {op}")


def _eval_binary_tensor(op: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if op == "ADD":
        return _safe_tensor(a + b)
    if op == "SUB":
        return _safe_tensor(a - b)
    if op == "MUL":
        return _safe_tensor(a * b)
    if op == "SAFE_DIV":
        sign_b = torch.where(b >= 0.0, torch.ones_like(b), -torch.ones_like(b))
        denom = torch.where(torch.abs(b) >= _DIV_EPS, b, sign_b * _DIV_EPS)
        return _safe_tensor(a / denom)
    if op == "MAX":
        return _safe_tensor(torch.maximum(a, b))
    if op == "MIN":
        return _safe_tensor(torch.minimum(a, b))
    raise ValueError(f"Unknown binary op: {op}")


# ---------------------------------------------------------------------------
# Immutable AST Node
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ASTNode:
    """Immutable symbolic expression tree node."""

    op: str
    value: str | float | None = None
    children: tuple[ASTNode, ...] = ()

    def __post_init__(self) -> None:
        if self.op not in ALL_OPS:
            raise ValueError(f"Invalid AST op: {self.op!r}")
        if self.op == "VAR":
            if not isinstance(self.value, str) or not self.value or self.children:
                raise ValueError(f"VAR node requires non-empty str value and no children, got {self!r}")
        elif self.op == "CONST":
            if not isinstance(self.value, (int, float)) or isinstance(self.value, bool) or self.children:
                raise ValueError(f"CONST node requires finite numeric value and no children, got {self!r}")
            val = float(self.value)
            if not math.isfinite(val):
                raise ValueError(f"CONST value must be finite, got {self.value!r}")
            object.__setattr__(self, "value", val)
        elif self.op in UNARY_OPS:
            if self.value is not None or len(self.children) != 1:
                raise ValueError(f"Unary op {self.op} requires 1 child and value=None")
        elif self.op in BINARY_OPS:
            if self.value is not None or len(self.children) != 2:
                raise ValueError(f"Binary op {self.op} requires 2 children and value=None")

    @staticmethod
    def var(name: str) -> ASTNode:
        return ASTNode(op="VAR", value=name)

    @staticmethod
    def const(val: float) -> ASTNode:
        return ASTNode(op="CONST", value=float(val))

    @staticmethod
    def unary(op: str, child: ASTNode) -> ASTNode:
        return ASTNode(op=op, children=(child,))

    @staticmethod
    def binary(op: str, left: ASTNode, right: ASTNode) -> ASTNode:
        return ASTNode(op=op, children=(left, right))

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children)

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def used_vars(self) -> frozenset[str]:
        if self.op == "VAR":
            assert isinstance(self.value, str)
            return frozenset({self.value})
        out: set[str] = set()
        for c in self.children:
            out.update(c.used_vars())
        return frozenset(out)

    def to_str(self) -> str:
        if self.op == "VAR":
            return str(self.value)
        if self.op == "CONST":
            assert isinstance(self.value, float)
            return f"{self.value:.6g}"
        args = ", ".join(c.to_str() for c in self.children)
        return f"{self.op}({args})"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": self.op}
        if self.value is not None:
            d["value"] = self.value
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ASTNode:
        op = str(data["op"])
        val = data.get("value", None)
        raw_children = data.get("children", ())
        children = tuple(cls.from_dict(c) for c in raw_children)
        return cls(op=op, value=val, children=children)

    def eval_scalar(self, env: Mapping[str, float]) -> float:
        """Direct recursive scalar evaluation (reference oracle for bytecode VM)."""
        if self.op == "VAR":
            assert isinstance(self.value, str)
            return _safe_float(float(env[self.value]))
        if self.op == "CONST":
            assert isinstance(self.value, float)
            return _safe_float(self.value)
        if self.op in UNARY_OPS:
            return _eval_unary_scalar(self.op, self.children[0].eval_scalar(env))
        return _eval_binary_scalar(
            self.op,
            self.children[0].eval_scalar(env),
            self.children[1].eval_scalar(env),
        )

    def eval_tensor(self, env: Mapping[str, torch.Tensor | float], ref_tensor: torch.Tensor) -> torch.Tensor:
        """Direct recursive tensor evaluation (reference oracle for bytecode VM)."""
        if self.op == "VAR":
            assert isinstance(self.value, str)
            v = env[self.value]
            if isinstance(v, torch.Tensor):
                return v
            return torch.full_like(ref_tensor, float(v))
        if self.op == "CONST":
            assert isinstance(self.value, float)
            return torch.full_like(ref_tensor, self.value)
        if self.op in UNARY_OPS:
            return _eval_unary_tensor(self.op, self.children[0].eval_tensor(env, ref_tensor))
        return _eval_binary_tensor(
            self.op,
            self.children[0].eval_tensor(env, ref_tensor),
            self.children[1].eval_tensor(env, ref_tensor),
        )


# ---------------------------------------------------------------------------
# Constant Folding & Safe Algebraic Simplification
# ---------------------------------------------------------------------------


def simplify_ast(node: ASTNode) -> ASTNode:
    """Fold constant subtrees and apply exact mathematical identities.

    Preserves exact semantics on finite inputs within [-1e6, 1e6].
    """
    if node.op in ("VAR", "CONST"):
        return node

    if node.op in UNARY_OPS:
        c = simplify_ast(node.children[0])
        if c.op == "CONST":
            assert isinstance(c.value, float)
            return ASTNode.const(_eval_unary_scalar(node.op, c.value))
        if node.op == "NEG" and c.op == "NEG":
            return c.children[0]
        if node.op == "ABS" and c.op == "ABS":
            return c
        if node.op == "ABS" and c.op == "NEG":
            return ASTNode.unary("ABS", c.children[0])
        return ASTNode.unary(node.op, c)

    # Binary ops
    left = simplify_ast(node.children[0])
    right = simplify_ast(node.children[1])
    if left.op == "CONST" and right.op == "CONST":
        assert isinstance(left.value, float) and isinstance(right.value, float)
        return ASTNode.const(_eval_binary_scalar(node.op, left.value, right.value))

    if node.op == "ADD":
        if right.op == "CONST" and right.value == 0.0:
            return left
        if left.op == "CONST" and left.value == 0.0:
            return right
    elif node.op == "SUB":
        if right.op == "CONST" and right.value == 0.0:
            return left
        if left == right:
            return ASTNode.const(0.0)
    elif node.op == "MUL":
        if (left.op == "CONST" and left.value == 0.0) or (right.op == "CONST" and right.value == 0.0):
            return ASTNode.const(0.0)
        if right.op == "CONST" and right.value == 1.0:
            return left
        if left.op == "CONST" and left.value == 1.0:
            return right
    elif node.op == "SAFE_DIV":
        if left.op == "CONST" and left.value == 0.0:
            return ASTNode.const(0.0)
        if right.op == "CONST" and right.value == 1.0:
            return left
    elif node.op in ("MAX", "MIN"):
        if left == right:
            return left

    return ASTNode.binary(node.op, left, right)


# ---------------------------------------------------------------------------
# Bytecode Compiler & Stack VM
# ---------------------------------------------------------------------------

_OP_PUSH_VAR = 0
_OP_PUSH_CONST = 1
_OP_UNARY = 2
_OP_BINARY = 3


class CompiledAST:
    """Flat postfix bytecode representation of an ASTNode for fast execution."""

    __slots__ = ("terminals", "_term_index", "source_ast", "simplified_ast", "_code")

    def __init__(
        self,
        ast: ASTNode,
        terminals: Sequence[str],
        *,
        fold_constants: bool = True,
    ) -> None:
        self.terminals: tuple[str, ...] = tuple(terminals)
        self._term_index: dict[str, int] = {name: i for i, name in enumerate(self.terminals)}
        self.source_ast: ASTNode = ast
        self.simplified_ast: ASTNode = simplify_ast(ast) if fold_constants else ast

        unknown = self.simplified_ast.used_vars() - set(self._term_index.keys())
        if unknown:
            raise ValueError(f"AST references unknown terminals {sorted(unknown)}; allowed={self.terminals}")

        code: list[tuple[int, Any]] = []
        self._compile(self.simplified_ast, code)
        self._code: tuple[tuple[int, Any], ...] = tuple(code)

    def _compile(self, node: ASTNode, code: list[tuple[int, Any]]) -> None:
        if node.op == "VAR":
            assert isinstance(node.value, str)
            code.append((_OP_PUSH_VAR, self._term_index[node.value]))
            return
        if node.op == "CONST":
            assert isinstance(node.value, float)
            code.append((_OP_PUSH_CONST, node.value))
            return
        if node.op in UNARY_OPS:
            self._compile(node.children[0], code)
            code.append((_OP_UNARY, node.op))
            return
        self._compile(node.children[0], code)
        self._compile(node.children[1], code)
        code.append((_OP_BINARY, node.op))

    @property
    def bytecode_len(self) -> int:
        return len(self._code)

    def eval_scalar_seq(self, values: Sequence[float]) -> float:
        """Fast scalar evaluation using pre-ordered terminal values."""
        stack: list[float] = []
        for kind, arg in self._code:
            if kind == _OP_PUSH_VAR:
                stack.append(_safe_float(float(values[arg])))
            elif kind == _OP_PUSH_CONST:
                stack.append(_safe_float(arg))
            elif kind == _OP_UNARY:
                stack[-1] = _eval_unary_scalar(arg, stack[-1])
            else:
                b = stack.pop()
                stack[-1] = _eval_binary_scalar(arg, stack[-1], b)
        return stack[0]

    def eval_scalar(self, env: Mapping[str, float]) -> float:
        """Scalar evaluation from a terminal-name mapping."""
        vals = [float(env[name]) for name in self.terminals]
        return self.eval_scalar_seq(vals)

    def eval_tensor(
        self,
        env: Mapping[str, torch.Tensor | float],
        ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Tensor evaluation for 1st-order update rules (prog_update).

        Preserves exact tensor values without altering finite inputs for a direct
        VAR pass-through (guaranteeing bit-exact G0 == BP_RMSProp).
        """
        vals: list[torch.Tensor | float] = [env[name] for name in self.terminals]
        stack: list[torch.Tensor] = []
        for kind, arg in self._code:
            if kind == _OP_PUSH_VAR:
                v = vals[arg]
                if isinstance(v, torch.Tensor):
                    stack.append(v)
                else:
                    stack.append(torch.full_like(ref_tensor, float(v)))
            elif kind == _OP_PUSH_CONST:
                stack.append(torch.full_like(ref_tensor, float(arg)))
            elif kind == _OP_UNARY:
                stack[-1] = _eval_unary_tensor(arg, stack[-1])
            else:
                b = stack.pop()
                stack[-1] = _eval_binary_tensor(arg, stack[-1], b)
        return stack[0]


def random_ast(
    terminals: Sequence[str],
    rng: random.Random,
    *,
    max_depth: int = 3,
    const_prob: float = 0.25,
    const_range: tuple[float, float] = (-2.0, 2.0),
) -> ASTNode:
    """Generate a valid random AST over the given terminal set."""
    if not terminals:
        raise ValueError("terminals must be non-empty")
    if max_depth <= 1 or rng.random() < 0.35:
        if rng.random() < const_prob:
            lo, hi = const_range
            return ASTNode.const(round(rng.uniform(lo, hi), 4))
        return ASTNode.var(rng.choice(terminals))

    if rng.random() < 0.4:
        op = rng.choice(UNARY_OPS)
        child = random_ast(terminals, rng, max_depth=max_depth - 1, const_prob=const_prob, const_range=const_range)
        return ASTNode.unary(op, child)

    op = rng.choice(BINARY_OPS)
    left = random_ast(terminals, rng, max_depth=max_depth - 1, const_prob=const_prob, const_range=const_range)
    right = random_ast(terminals, rng, max_depth=max_depth - 1, const_prob=const_prob, const_range=const_range)
    return ASTNode.binary(op, left, right)


# ---------------------------------------------------------------------------
# Shared bc1 / bc2 Structural Parity Contract (§1.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GradMoments:
    """Output of the single shared bc1/bc2 gradient-moment computation."""

    m_new: torch.Tensor
    v_new: torch.Tensor
    s_new: torch.Tensor
    g_norm: torch.Tensor
    m_norm: torch.Tensor
    align: torch.Tensor
    belief_norm: torch.Tensor
    bc1: float
    bc2: float


def compute_normalized_grad_moments(
    g: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    t: int,
    beta1: float = 0.9,
    beta2: float = 0.99,
    eps: float = 1e-8,
) -> GradMoments:
    """Single shared function computing bc1/bc2 bias-corrected moments for ALL arms.

    Used identically by BP_RMSProp, BP_ULLA_Reset, Human_DualCore, and
    SymbolicASTOptimizer (G0 / GT) to guarantee structural fairness.
    """
    if t < 1:
        raise ValueError(f"Step index t must be >= 1, got {t}")

    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * (g * g)
    diff = g - m_new
    s_new = beta2 * s + (1.0 - beta2) * (diff * diff)

    bc1 = 1.0 - (beta1 ** t)
    bc2 = 1.0 - (beta2 ** t)

    m_hat = m_new / bc1
    v_hat = v_new / bc2
    s_hat = s_new / bc2

    denom_v = torch.sqrt(torch.clamp(v_hat, min=0.0)) + eps
    denom_s = torch.sqrt(torch.clamp(s_hat + 0.1 * v_hat, min=0.0)) + eps

    g_norm = g / denom_v
    m_norm = m_hat / denom_v
    align = g_norm * m_norm
    belief_norm = g / denom_s

    return GradMoments(
        m_new=m_new,
        v_new=v_new,
        s_new=s_new,
        g_norm=g_norm,
        m_norm=m_norm,
        align=align,
        belief_norm=belief_norm,
        bc1=bc1,
        bc2=bc2,
    )


# ---------------------------------------------------------------------------
# Unified Compute Accounting & Token Bucket Invariant (§1.2)
# ---------------------------------------------------------------------------


class ComputeAccountant:
    """Strict token-bucket compute accountant guaranteeing sum(spent_t) <= T * rate.

    Atomic costs (§1.2):
      - c_fwd  = 1.0 (1 base-block forward evaluation)
      - c_bwd  = 2.0 (1 backward pass + optimizer update)
      - c_step = c_fwd + c_bwd = 3.0 (1 full adaptation step)
      - B_max  = 6.0 * rate (default common constant across all domains)
    """

    def __init__(
        self,
        rate: float,
        *,
        c_fwd: float = 1.0,
        c_bwd: float = 2.0,
        b_max_mult: float = 6.0,
    ) -> None:
        if rate <= 0.0 or not math.isfinite(rate):
            raise ValueError(f"rate must be finite and > 0, got {rate}")
        if c_fwd <= 0.0 or c_bwd <= 0.0 or b_max_mult <= 0.0:
            raise ValueError("c_fwd, c_bwd, and b_max_mult must be > 0")

        self.rate: float = float(rate)
        self.c_fwd: float = float(c_fwd)
        self.c_bwd: float = float(c_bwd)
        self.c_step: float = float(c_fwd + c_bwd)
        self.b_max: float = float(b_max_mult * rate)

        self.tokens: float = 0.0
        self.steps: int = 0
        self.total_spent: float = 0.0
        self.total_inflow: float = 0.0
        self.total_clipped: float = 0.0
        self.spent_by_category: dict[str, float] = {}

    def reset(self) -> None:
        self.tokens = 0.0
        self.steps = 0
        self.total_spent = 0.0
        self.total_inflow = 0.0
        self.total_clipped = 0.0
        self.spent_by_category.clear()

    @property
    def k_burst(self) -> int:
        """Maximum burst adaptation steps K_burst = floor(B_max / c_step)."""
        return max(1, int(math.floor(self.b_max / self.c_step)))

    @property
    def b_fill(self) -> float:
        """Current bucket fill ratio clip(tokens / B_max, 0, 1)."""
        return max(0.0, min(1.0, self.tokens / self.b_max))

    @property
    def b_overflow(self) -> float:
        """Next-step overflow fraction clip((tokens + rate - B_max) / rate, 0, 1)."""
        return max(0.0, min(1.0, (self.tokens + self.rate - self.b_max) / self.rate))

    @property
    def budget_ceiling(self) -> float:
        """Strict cumulative compute ceiling T * rate."""
        return self.steps * self.rate

    @property
    def utilization(self) -> float:
        """Fraction of cumulative budget consumed so far."""
        ceil = self.budget_ceiling
        return (self.total_spent / ceil) if ceil > 0.0 else 0.0

    def begin_step(self) -> float:
        """Refill bucket at start of step t: tokens = min(B_max, tokens + rate)."""
        self.steps += 1
        raw = self.tokens + self.rate
        if raw > self.b_max:
            self.total_clipped += raw - self.b_max
            self.tokens = self.b_max
        else:
            self.tokens = raw
        self.total_inflow += self.rate
        return self.tokens

    def can_afford(self, cost: float) -> bool:
        if cost < 0.0 or not math.isfinite(cost):
            return False
        if cost == 0.0:
            return True
        return (self.tokens >= cost) and (self.total_spent + cost <= self.budget_ceiling)

    def spend(self, cost: float, category: str = "other") -> bool:
        """Attempt to spend `cost` tokens. Never allows budget overshoot."""
        if cost < 0.0 or not math.isfinite(cost):
            raise ValueError(f"Invalid cost: {cost}")
        if cost == 0.0:
            return True
        if not self.can_afford(cost):
            return False
        self.tokens -= cost
        self.total_spent += cost
        self.spent_by_category[category] = self.spent_by_category.get(category, 0.0) + cost
        return True

    def max_affordable_steps(self, step_cost: float | None = None) -> int:
        """Return maximum integer adaptation steps affordable right now."""
        sc = self.c_step if step_cost is None else float(step_cost)
        if sc <= 0.0:
            return 0
        k = int(math.floor(self.tokens / sc))
        while k > 0 and (k * sc > self.tokens or self.total_spent + k * sc > self.budget_ceiling):
            k -= 1
        return max(0, k)

    def assert_invariant(self) -> None:
        """Verify mathematical invariant sum(spent_t) <= T * rate."""
        if self.total_spent > self.budget_ceiling:
            raise AssertionError(
                f"ComputeAccountant invariant violated: total_spent={self.total_spent} > "
                f"T*rate={self.budget_ceiling} (steps={self.steps}, rate={self.rate})"
            )
        if self.tokens < -1e-12 or self.tokens > self.b_max + 1e-9:
            raise AssertionError(f"Token bucket out of bounds: tokens={self.tokens}, b_max={self.b_max}")

    def summary(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "rate": self.rate,
            "b_max": self.b_max,
            "k_burst": self.k_burst,
            "tokens": self.tokens,
            "total_spent": self.total_spent,
            "budget_ceiling": self.budget_ceiling,
            "utilization": self.utilization,
            "total_clipped": self.total_clipped,
            "spent_by_category": dict(self.spent_by_category),
        }


def canonical_json_sha256(obj: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable mapping."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
