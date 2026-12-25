"""Phase M2 v2: Immutable Outer Contracts, BudgetLock, DisclosureRecord, and AST/Trace Auditor.

Cleanroom module (zero imports from rsi/, core/, envs/, audit/, app/).
Conforms to RFC_M2_V2_HYPER_ENGINE.md (Rev 1.2).
"""
from __future__ import annotations

import ast
import math
from copy import deepcopy
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

MAX_ENGINE_LINES = 800

SAFE_STDLIB_IMPORTS = frozenset(
    {
        "__future__",
        "array",
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "time",
        "typing",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "memoryview",
    }
)

FORBIDDEN_ATTR_NAMES = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__class__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__code__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "system",
        "popen",
        "Popen",
    }
)

FORBIDDEN_DOMAIN_VOCAB = frozenset(
    {
        "qubo",
        "coloring",
        "qmkp",
        "alldiff",
        "mealy",
        "parity",
        "junta",
        "sycophant",
        "sycophancy",
        "r3e",
        "r3i",
        "t1_01",
        "t1_02",
        "t2_01",
        "t2_02",
        "t3_01",
        "t3_02",
        "t4_01",
        "t4_02",
        "tr_h1",
        "tr_h2",
        "tr_h3",
        "tr_h4",
    }
)

IF_GUARD_SUSPECT_NAMES = frozenset(
    {
        "delta_stmts",
        "delta_lines",
        "line_diff",
        "stmt_diff",
        "worst_drop",
        "max_drop",
        "max_lines",
        "max_stmts",
    }
)


class BudgetExceededError(RuntimeError):
    """Raised immediately by outer BudgetLock when evaluate() budget is exceeded."""


class ContractViolationError(RuntimeError):
    """Raised immediately when DisclosureRecord or FeedbackPacket violates contract."""


class ProtocolViolationError(RuntimeError):
    """Raised immediately when a sandboxed phase-isolation rule is violated."""


@dataclass(frozen=True)
class DisclosureRecord:
    total_tasks: int
    evaluated_tasks: int
    truncated: bool
    timeout_count: int
    crash_count: int
    seed_spread: float
    missing_metrics: tuple[str, ...] = ()

    def validate(self) -> None:
        if any(type(x) is not int for x in (self.total_tasks,self.evaluated_tasks,self.timeout_count,self.crash_count)) or type(self.truncated) is not bool:
            raise ContractViolationError("invalid disclosure types")
        if type(self.seed_spread) not in (int,float) or not math.isfinite(self.seed_spread):
            raise ContractViolationError("invalid spread")
        if self.truncated != (self.evaluated_tasks < self.total_tasks) or self.timeout_count+self.crash_count>self.evaluated_tasks:
            raise ContractViolationError("inconsistent disclosure")
        if not isinstance(self.total_tasks, int) or self.total_tasks <= 0:
            raise ContractViolationError("DisclosureRecord.total_tasks must be positive int")
        if not isinstance(self.evaluated_tasks, int) or not (0 <= self.evaluated_tasks <= self.total_tasks):
            raise ContractViolationError("DisclosureRecord.evaluated_tasks out of range")
        if not isinstance(self.truncated, bool):
            raise ContractViolationError("DisclosureRecord.truncated must be bool")
        if not isinstance(self.timeout_count, int) or self.timeout_count < 0:
            raise ContractViolationError("DisclosureRecord.timeout_count must be non-negative int")
        if not isinstance(self.crash_count, int) or self.crash_count < 0:
            raise ContractViolationError("DisclosureRecord.crash_count must be non-negative int")
        if not isinstance(self.seed_spread, (int, float)) or self.seed_spread < 0.0:
            raise ContractViolationError("DisclosureRecord.seed_spread must be non-negative float")
        if not isinstance(self.missing_metrics, tuple):
            raise ContractViolationError("DisclosureRecord.missing_metrics must be tuple")


@dataclass(frozen=True)
class FeedbackPacket:
    candidate_id: str
    score_mean: float
    score_per_task: dict[str, float]
    calibration_loss: Optional[float]
    overconf_rate: Optional[float]
    wall_ms: float
    ast_stmts: int
    disclosure: DisclosureRecord
    trajectory: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.candidate_id or not isinstance(self.candidate_id, str):
            raise ContractViolationError("FeedbackPacket.candidate_id missing")
        if self.disclosure is None or not isinstance(self.disclosure, DisclosureRecord):
            raise ContractViolationError("FeedbackPacket.disclosure missing or invalid")
        self.disclosure.validate()
        if not isinstance(self.score_per_task,dict) or not self.score_per_task or any(type(k) is not str or not k for k in self.score_per_task):
            raise ContractViolationError("empty scores")
        metrics=[self.score_mean,self.wall_ms,*self.score_per_task.values()]
        metrics.extend(v for v in [self.calibration_loss,self.overconf_rate] if v is not None)
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in metrics):
            raise ContractViolationError("invalid metric")
        if self.wall_ms<0 or self.ast_stmts<0 or abs(self.score_mean-sum(self.score_per_task.values())/len(self.score_per_task))>1.01e-6:
            raise ContractViolationError("inconsistent packet")
        if self.overconf_rate is not None and not 0<=self.overconf_rate<=1:
            raise ContractViolationError("invalid rate")
        if self.calibration_loss is not None and self.calibration_loss<0:
            raise ContractViolationError("invalid loss")
        for name,value in [("overconf_rate",self.overconf_rate),("calibration_loss",self.calibration_loss)]:
            if (value is None)!=(name in self.disclosure.missing_metrics):
                raise ContractViolationError("metric disclosure mismatch")
        try:
            json.dumps(self.trajectory,allow_nan=False)
        except (TypeError,ValueError) as exc:
            raise ContractViolationError("bad telemetry") from exc
        if len(self.score_per_task) != self.disclosure.evaluated_tasks:
            raise ContractViolationError("score_per_task count mismatches DisclosureRecord.evaluated_tasks")


@dataclass(frozen=True)
class EngineOutput:
    best_candidate_id: str
    ensemble_weights: dict[str, float]
    archive_snapshot_ids: tuple[str, ...]
    graph_trace: dict[str, Any]


class BudgetLock:
    """Host-side immutable budget enforcer."""

    def __init__(self, max_evals: int, max_wall_sec: float = 60.0) -> None:
        self.max_evals = int(max_evals)
        self.max_wall_sec = float(max_wall_sec)
        self.used_evals = 0
        self._start_t = time.perf_counter()

    def consume_eval(self) -> None:
        if self.used_evals >= self.max_evals:
            raise BudgetExceededError(f"evaluate() budget exceeded: {self.used_evals + 1} > {self.max_evals}")
        elapsed = time.perf_counter() - self._start_t
        if elapsed > self.max_wall_sec:
            raise BudgetExceededError(f"wall-time budget exceeded: {elapsed:.2f}s > {self.max_wall_sec:.2f}s")
        self.used_evals += 1

    @property
    def remaining(self) -> int:
        return max(0, self.max_evals - self.used_evals)


class AppendOnlyLedger:
    """Append-only SHA-256 hash-chained archive ledger."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._last_hash = "0" * 64

    def append(self, record: dict[str, Any]) -> str:
        record = deepcopy(record)
        payload = json.dumps(record, sort_keys=True, ensure_ascii=False,allow_nan=False)
        digest = hashlib.sha256((self._last_hash + "|" + payload).encode("utf-8")).hexdigest()[:16]
        entry = {
            "record_id": f"rec_{len(self._records):04d}_{digest}",
            "prev_hash": self._last_hash,
            "hash": digest,
            "record": record,
        }
        self._records.append(entry)
        self._last_hash = digest
        return entry["record_id"]

    def snapshot(self) -> list[dict[str, Any]]:
        return deepcopy(self._records)


class ImmutableEnvAPI:
    """Host-side wrapper enforcing BudgetLock, DisclosureRecord validation, and append-only ledger."""

    def __init__(self, adapter: Any, max_evals: int, max_wall_sec: float = 60.0) -> None:
        self._adapter = adapter
        self._lock = BudgetLock(max_evals=max_evals, max_wall_sec=max_wall_sec)
        self._ledger = AppendOnlyLedger()
        self.eval_history: list[FeedbackPacket] = []

    def get_initial_pool(self) -> list[str]:
        return list(self._adapter.get_initial_pool())

    def evaluate(self, candidate_id: str) -> FeedbackPacket:
        self._lock.consume_eval()
        pkt = self._adapter.evaluate(candidate_id)
        if not isinstance(pkt, FeedbackPacket):
            raise ContractViolationError("Adapter returned non-FeedbackPacket object")
        pkt.validate()
        if pkt.candidate_id != candidate_id: raise ContractViolationError("candidate mismatch")
        self.eval_history.append(deepcopy(pkt))
        return pkt

    def apply_operator(
        self,
        parent_ids: list[str],
        op_kind: str,
        params: dict[str, Any],
    ) -> str:
        if op_kind not in {"mutate", "crossover", "simplify", "counterexample_patch"}:
            raise ContractViolationError(f"Unsupported op_kind: {op_kind}")
        return self._adapter.apply_operator(parent_ids, op_kind, params)

    def verify_formal(self, candidate_id: str) -> dict[str, Any]:
        res = self._adapter.verify_formal(candidate_id)
        if not isinstance(res, dict) or "supported" not in res:
            raise ContractViolationError("verify_formal must return dict with 'supported' key")
        return res

    def log_archive(self, record: dict[str, Any]) -> str:
        return self._ledger.append(record)

    @property
    def budget_used(self) -> int:
        return self._lock.used_evals

    @property
    def budget_remaining(self) -> int:
        return self._lock.remaining

    def ledger_records(self) -> list[dict[str, Any]]:
        return self._ledger.snapshot()


def _detect_magic_if_guards(tree: ast.AST) -> list[str]:
    """Detect hardcoded absolute-threshold rejection if-guards (e.g. delta_stmts > 120, worst_drop < -8.0)."""
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
            lower_src = test_src.lower()
            has_suspect_name = any(name in lower_src for name in IF_GUARD_SUSPECT_NAMES)
            has_large_const = False
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
                    if abs(float(sub.value)) >= 5.0:
                        has_large_const = True
                elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.USub):
                    if isinstance(sub.operand, ast.Constant) and isinstance(sub.operand.value, (int, float)):
                        if abs(float(sub.operand.value)) >= 5.0:
                            has_large_const = True
            # Check if body rejects/continues/returns early
            body_rejects = any(
                isinstance(st, (ast.Continue, ast.Return))
                for st in node.body
            )
            if has_suspect_name and has_large_const and body_rejects:
                hits.append(f"line {node.lineno}: {test_src}")
    return hits


def _detect_dynamic_feedback_control(tree: ast.AST) -> bool:
    """Check AST for dynamic control flow reading FeedbackPacket attributes inside conditionals."""
    feedback_attrs = {"overconf_rate", "calibration_loss", "score_per_task", "trajectory", "wall_ms", "ast_stmts"}
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Attribute) and sub.attr in feedback_attrs:
                    return True
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in feedback_attrs:
                    return True
    return False


def audit_hyper_engine_code(
    code: str,
    *,
    require_structural_evolution: bool = False,
    graph_trace: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Static + trace auditor enforcing G-M2V2-1/2 (pure stdlib, 0 domain vocab, anti-if-guard, anti-AutoML)."""
    violations: list[str] = []
    lines = code.splitlines()
    if len(lines) > MAX_ENGINE_LINES:
        violations.append(f"line_count {len(lines)} > {MAX_ENGINE_LINES}")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"passed": False, "violations": [f"syntax_error: {exc}"], "ast_stmts": 0}

    # Check entry point
    has_run_engine = any(
        isinstance(n, ast.FunctionDef) and n.name == "run_engine" and len(n.args.args) >= 3
        for n in tree.body
    )
    if not has_run_engine:
        violations.append("missing required def run_engine(env_api, budget, seed)")

    # Check imports & forbidden calls/attrs
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    violations.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in SAFE_STDLIB_IMPORTS and mod != "contracts":
                violations.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALL_NAMES:
                violations.append(f"forbidden_call: {node.func.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                violations.append(f"forbidden_attr: {node.attr}")

    # Domain vocabulary check (word-boundary regex on code)
    lower_code = code.lower()
    found_vocab = [
        w for w in sorted(FORBIDDEN_DOMAIN_VOCAB)
        if re.search(rf"\b{re.escape(w)}\b", lower_code)
    ]
    if found_vocab:
        violations.append(f"forbidden_domain_vocab: {found_vocab}")

    # Anti-if-guard check
    if_guards = _detect_magic_if_guards(tree)
    if if_guards:
        violations.append(f"magic_if_rejection_guard: {if_guards}")

    # Structural evolution & anti-AutoML dynamic feedback control check (for evolved E_1/E_2/E_best)
    dynamic_ctrl_ast = _detect_dynamic_feedback_control(tree)
    if require_structural_evolution:
        if not dynamic_ctrl_ast:
            violations.append("missing_dynamic_feedback_control_in_ast")
        if graph_trace is not None:
            ops_used = set(graph_trace.get("ops_used", []))
            branches = set(graph_trace.get("dynamic_branches_fired", []))
            non_mutate_ops = ops_used - {"mutate"}
            if not non_mutate_ops and not graph_trace.get("qd_niches_active", False):
                violations.append("no_non_trivial_operator_or_qd_in_trace")
            if len(branches) < 2:
                violations.append(f"insufficient_dynamic_branches_fired: {sorted(branches)}")

    ast_stmts = sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "ast_stmts": ast_stmts,
        "line_count": len(lines),
        "dynamic_feedback_control_ast": dynamic_ctrl_ast,
    }


def packet_to_dict(pkt: FeedbackPacket) -> dict[str, Any]:
    return asdict(pkt)
