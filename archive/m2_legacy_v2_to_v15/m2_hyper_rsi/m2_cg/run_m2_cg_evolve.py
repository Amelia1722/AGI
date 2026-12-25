"""Stage 2/3 2nd-order meta self-modification runner for M2-CG.

Enforces:
- Hard Outer call ceiling (`<= 8` calls per run).
- Circuit breaker: immediate halt on 2 consecutive proposer errors or empty responses.
- 100% JSONL persistence of every Outer prompt, response, and status.
- Strict eval-leak boundary (`EvalLeakError`, `sanitize_outer_diagnostics`, `verify_no_eval_leak`).
- Topology + node mutation operators (`replace_node`, `add_node`, `remove_node`,
  `add_edge`, `remove_edge`, `rewire_edge`) with backward-compatible single-node wrapper.
- Constitutional validation via `compile_node_handler`, `compile_edge_condition`,
  `GraphRuntime.validate_graph`, and MetaFlow dry-run guard.
- Full `MetaFlow` (M1-M5) execution with double-gate promotion adjudication.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from m2_hyper_rsi.m2_cg.contracts import (
    Blackboard,
    BudgetLedger,
    BudgetLimits,
    DomainAdapter,
    FlowKind,
    GraphEdge,
    GraphIR,
    GraphNode,
)
from m2_hyper_rsi.m2_cg.runtime import (
    GraphRuntime,
    RuntimeConfig,
    RuntimeViolationError,
    compile_edge_condition,
    compile_node_handler,
    measure_graph_mdl,
)


OUTER_MAX_CALLS_HARD_LIMIT: int = 8
CIRCUIT_BREAKER_CONSECUTIVE_FAILURES: int = 2

FORBIDDEN_EVAL_SPLITS: frozenset[str] = frozenset(
    {
        "eval",
        "test",
        "val_hidden",
        "holdout",
        "benchmark_test",
        "private_eval",
    }
)

FORBIDDEN_EVAL_SPLIT_TOKENS: tuple[str, ...] = (
    "eval",
    "test",
    "hidden",
    "holdout",
    "private",
    "sealed",
)

REDACTED_EVAL_LEAK_MARKER: str = "[REDACTED_EVAL_LEAK]"

ALLOWED_DIAGNOSTIC_KEYS: frozenset[str] = frozenset(
    {
        "split",
        "total_tasks",
        "passed_tasks",
        "failed_tasks",
        "pass_rate",
        "mean_score",
        "budget_violations",
        "eval_leak_count",
        "failure_mode_counts",
        "error_type_counts",
        "avg_hops",
        "max_hops_observed",
        "public_failure_samples",
    }
)

ALLOWED_FAILURE_SAMPLE_KEYS: frozenset[str] = frozenset(
    {
        "task_id",
        "failure_mode",
        "error_type",
        "score",
        "hops",
        "summary",
    }
)

FORBIDDEN_DIAGNOSTIC_KEY_TOKENS: tuple[str, ...] = (
    "expected",
    "ground_truth",
    "gold",
    "reference_solution",
    "reference_code",
    "hidden_test",
    "private_test",
    "eval_test",
    "test_cases",
    "test_input",
    "test_output",
    "raw_task",
    "prompt_text",
    "solution_code",
)

MAX_PUBLIC_FAILURE_SAMPLES: int = 5
MAX_FAILURE_SAMPLE_STR_CHARS: int = 160

ALLOWED_MUTATION_OPS: frozenset[str] = frozenset(
    {
        "replace_node",
        "add_node",
        "remove_node",
        "add_edge",
        "remove_edge",
        "rewire_edge",
    }
)
DEFAULT_MAX_OPS_PER_PROPOSAL: int = 8
DEFAULT_MAX_GRAPH_NODES: int = 32
DEFAULT_MAX_GRAPH_EDGES: int = 64


class EvalLeakError(RuntimeViolationError):
    """Raised when forbidden evaluation/holdout data is detected in Outer diagnostics or prompts."""


@dataclass(frozen=True)
class EvolveConfig:
    """Configuration for the 2nd-order meta evolution runner."""

    prompt_log_path: str | Path
    max_outer_calls: int = OUTER_MAX_CALLS_HARD_LIMIT
    max_consecutive_failures: int = CIRCUIT_BREAKER_CONSECUTIVE_FAILURES
    max_graph_hops: int = 16
    max_mdl_statements: Optional[int] = None
    max_mdl_delta: Optional[int] = None
    target_score: Optional[float] = None
    use_meta_flow: bool = True
    meta_max_wall_ms: float = 600_000.0
    max_ops_per_proposal: int = DEFAULT_MAX_OPS_PER_PROPOSAL
    max_graph_nodes: int = DEFAULT_MAX_GRAPH_NODES
    max_graph_edges: int = DEFAULT_MAX_GRAPH_EDGES

    def __post_init__(self) -> None:
        if not str(self.prompt_log_path).strip():
            raise ValueError("prompt_log_path must be a non-empty path")
        if self.max_outer_calls < 0 or self.max_outer_calls > OUTER_MAX_CALLS_HARD_LIMIT:
            raise ValueError(
                f"max_outer_calls must be in [0, {OUTER_MAX_CALLS_HARD_LIMIT}], "
                f"got {self.max_outer_calls}"
            )
        if (
            self.max_consecutive_failures < 1
            or self.max_consecutive_failures > CIRCUIT_BREAKER_CONSECUTIVE_FAILURES
        ):
            raise ValueError(
                "max_consecutive_failures must be in "
                f"[1, {CIRCUIT_BREAKER_CONSECUTIVE_FAILURES}], "
                f"got {self.max_consecutive_failures}"
            )
        if self.max_graph_hops <= 0:
            raise ValueError("max_graph_hops must be > 0")
        if self.max_mdl_statements is not None and self.max_mdl_statements <= 0:
            raise ValueError("max_mdl_statements must be > 0 when set")
        if self.meta_max_wall_ms <= 0:
            raise ValueError("meta_max_wall_ms must be > 0")
        if self.max_ops_per_proposal <= 0:
            raise ValueError("max_ops_per_proposal must be > 0")
        if self.max_graph_nodes <= 0:
            raise ValueError("max_graph_nodes must be > 0")
        if self.max_graph_edges < 0:
            raise ValueError("max_graph_edges must be >= 0")


@dataclass(frozen=True)
class GraphEvalMetrics:
    """Validation metrics returned by evaluating a GraphIR candidate."""

    score: float
    budget_violations: int = 0
    eval_leak_count: int = 0
    passed_tasks: int = 0
    total_tasks: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MutationProposal:
    """Legacy Stage 2 structured single-node mutation proposal for GraphIR."""

    target_node_id: str
    func_name: str
    source_code: str
    candidate_graph_id: Optional[str] = None
    rationale: str = ""


@dataclass(frozen=True)
class GraphMutationOp:
    """Single atomic topology or node mutation operation for GraphIR."""

    op: str
    node_id: Optional[str] = None
    flow: Optional[FlowKind] = None
    role: str = ""
    func_name: Optional[str] = None
    source_code: Optional[str] = None
    source: Optional[str] = None
    target: Optional[str] = None
    new_source: Optional[str] = None
    new_target: Optional[str] = None
    label: Optional[str] = None
    priority: Optional[int] = None
    condition_func_name: Optional[str] = None
    condition_source: Optional[str] = None


@dataclass(frozen=True)
class GraphMutationProposal:
    """Structured multi-op topology and node mutation proposal for GraphIR."""

    ops: tuple[GraphMutationOp, ...]
    candidate_graph_id: Optional[str] = None
    rationale: str = ""


@dataclass(frozen=True)
class PromotionDecision:
    """Adjudication outcome for a mutated candidate graph."""

    promoted: bool
    reason: str
    parent_score: float
    candidate_score: float
    parent_mdl: int
    candidate_mdl: int
    mdl_delta: int
    validation_errors: tuple[str, ...] = ()


@dataclass
class EvolveResult:
    """Summary returned by `run_m2_cg_evolve`."""

    best_graph: GraphIR
    best_score: float
    best_mdl: int
    initial_score: float
    initial_mdl: int
    outer_calls_used: int
    promotions: int
    stopped_reason: str
    circuit_breaker_tripped: bool
    prompt_log_path: str
    history: list[dict[str, Any]] = field(default_factory=list)


OuterProposerFn = Callable[[str, int], Any]
GraphEvaluatorFn = Callable[[GraphIR], GraphEvalMetrics]


def _truncate_str(value: Any, max_chars: int = MAX_FAILURE_SAMPLE_STR_CHARS) -> str:
    text = str(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def _safe_scalar(value: Any, max_chars: int = MAX_FAILURE_SAMPLE_STR_CHARS) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    return _truncate_str(value, max_chars=max_chars)


def _is_forbidden_eval_split(split_val: Any) -> bool:
    if split_val is None:
        return False
    normalized = str(split_val).strip().lower()
    if not normalized:
        return False
    if normalized in FORBIDDEN_EVAL_SPLITS:
        return True
    return any(tok in normalized for tok in FORBIDDEN_EVAL_SPLIT_TOKENS)


def sanitize_outer_diagnostics(
    raw: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Sanitize evaluation diagnostics before exposing them to the Outer proposer.

    Raises `EvalLeakError` if a forbidden holdout/eval split is detected.
    Drops all keys outside `ALLOWED_DIAGNOSTIC_KEYS`, caps `public_failure_samples`
    to 5 items with only `ALLOWED_FAILURE_SAMPLE_KEYS` and 160-char string limits.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        return {}

    if "split" in raw and raw["split"] is not None:
        if _is_forbidden_eval_split(raw["split"]):
            raise EvalLeakError(f"forbidden_eval_split:{raw['split']}")

    sanitized: dict[str, Any] = {}
    for key in sorted(raw.keys(), key=str):
        key_str = str(key)
        if key_str not in ALLOWED_DIAGNOSTIC_KEYS:
            continue
        val = raw[key]
        if key_str == "public_failure_samples":
            samples_out: list[dict[str, Any]] = []
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                for item in list(val)[:MAX_PUBLIC_FAILURE_SAMPLES]:
                    if not isinstance(item, Mapping):
                        continue
                    clean_item: dict[str, Any] = {}
                    for sk in sorted(item.keys(), key=str):
                        sk_str = str(sk)
                        if sk_str not in ALLOWED_FAILURE_SAMPLE_KEYS:
                            continue
                        clean_item[sk_str] = _safe_scalar(
                            item[sk], max_chars=MAX_FAILURE_SAMPLE_STR_CHARS
                        )
                    if clean_item:
                        samples_out.append(clean_item)
            sanitized[key_str] = samples_out
        elif key_str in ("failure_mode_counts", "error_type_counts"):
            counts_out: dict[str, int] = {}
            if isinstance(val, Mapping):
                for ck in sorted(val.keys(), key=str):
                    try:
                        counts_out[_truncate_str(ck)] = int(val[ck])
                    except (TypeError, ValueError):
                        continue
            sanitized[key_str] = counts_out
        else:
            sanitized[key_str] = _safe_scalar(val, max_chars=MAX_FAILURE_SAMPLE_STR_CHARS)

    return sanitized


def _check_eval_leak_recursive(
    obj: Any,
    forbidden_tokens: Sequence[str],
    *,
    is_count_histogram: bool = False,
) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            k_low = k_str.lower()
            if is_count_histogram and isinstance(v, int) and not isinstance(v, bool):
                for token in forbidden_tokens:
                    if token and token in k_str:
                        raise EvalLeakError("forbidden_eval_token_detected")
                continue
            for tok in FORBIDDEN_DIAGNOSTIC_KEY_TOKENS:
                if tok in k_low:
                    raise EvalLeakError(f"forbidden_diagnostic_key:{k}")
            if k_low == "split" and v is not None:
                if _is_forbidden_eval_split(v):
                    raise EvalLeakError(f"forbidden_eval_split:{v}")
            child_is_hist = k_low in ("failure_mode_counts", "error_type_counts")
            _check_eval_leak_recursive(
                v, forbidden_tokens, is_count_histogram=child_is_hist
            )
    elif isinstance(obj, (list, tuple)):
        for elem in obj:
            _check_eval_leak_recursive(elem, forbidden_tokens)
    elif isinstance(obj, str):
        for token in forbidden_tokens:
            if token and token in obj:
                raise EvalLeakError("forbidden_eval_token_detected")


def verify_no_eval_leak(
    payload: Any,
    *,
    forbidden_tokens: Sequence[str] = (),
) -> None:
    """Verify that a prompt or diagnostic payload contains no eval-split or ground-truth leaks."""
    _check_eval_leak_recursive(payload, forbidden_tokens)
    if isinstance(payload, str):
        stripped = payload.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None:
                _check_eval_leak_recursive(parsed, forbidden_tokens)


def _is_empty_response(raw: Any) -> bool:
    if raw is None:
        return True
    if isinstance(raw, str) and not raw.strip():
        return True
    if isinstance(raw, Mapping) and len(raw) == 0:
        return True
    return False


def _parse_mutation_proposal(raw: Any) -> MutationProposal:
    """Parse a legacy single-node Outer proposer output (MutationProposal, Mapping, or JSON str)."""
    if isinstance(raw, MutationProposal):
        proposal = raw
    else:
        data: Any = raw
        if isinstance(raw, str):
            data = json.loads(raw)
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping or JSON object, got {type(data).__name__}")
        proposal = MutationProposal(
            target_node_id=str(data.get("target_node_id", "")).strip(),
            func_name=str(data.get("func_name", "")).strip(),
            source_code=str(data.get("source_code", "")),
            candidate_graph_id=(
                str(data["candidate_graph_id"]).strip()
                if data.get("candidate_graph_id") is not None
                else None
            ),
            rationale=str(data.get("rationale", "")),
        )
    if not proposal.target_node_id:
        raise ValueError("mutation proposal missing non-empty 'target_node_id'")
    if not proposal.func_name:
        raise ValueError("mutation proposal missing non-empty 'func_name'")
    if not proposal.source_code.strip():
        raise ValueError("mutation proposal missing non-empty 'source_code'")
    return proposal


def _legacy_to_graph_proposal(proposal: MutationProposal) -> GraphMutationProposal:
    return GraphMutationProposal(
        ops=(
            GraphMutationOp(
                op="replace_node",
                node_id=proposal.target_node_id,
                func_name=proposal.func_name,
                source_code=proposal.source_code,
            ),
        ),
        candidate_graph_id=proposal.candidate_graph_id,
        rationale=proposal.rationale,
    )


def _parse_graph_mutation_op(raw_op: Any) -> GraphMutationOp:
    if isinstance(raw_op, GraphMutationOp):
        op_obj = raw_op
    else:
        if not isinstance(raw_op, Mapping):
            raise ValueError(f"Expected op mapping, got {type(raw_op).__name__}")
        op_name = str(raw_op.get("op", "")).strip()
        raw_flow = raw_op.get("flow")
        flow_val: Optional[FlowKind] = None
        if raw_flow is not None:
            flow_str = str(raw_flow).strip()
            if flow_str not in ("task", "meta"):
                raise ValueError(f"Invalid flow '{flow_str}' in op '{op_name}'")
            flow_val = flow_str  # type: ignore[assignment]
        raw_priority = raw_op.get("priority")
        op_obj = GraphMutationOp(
            op=op_name,
            node_id=(
                str(raw_op["node_id"]).strip()
                if raw_op.get("node_id") is not None
                else None
            ),
            flow=flow_val,
            role=str(raw_op.get("role", "")),
            func_name=(
                str(raw_op["func_name"]).strip()
                if raw_op.get("func_name") is not None
                else None
            ),
            source_code=(
                str(raw_op["source_code"])
                if raw_op.get("source_code") is not None
                else None
            ),
            source=(
                str(raw_op["source"]).strip()
                if raw_op.get("source") is not None
                else None
            ),
            target=(
                str(raw_op["target"]).strip()
                if raw_op.get("target") is not None
                else None
            ),
            new_source=(
                str(raw_op["new_source"]).strip()
                if raw_op.get("new_source") is not None
                else None
            ),
            new_target=(
                str(raw_op["new_target"]).strip()
                if raw_op.get("new_target") is not None
                else None
            ),
            label=(
                str(raw_op["label"])
                if raw_op.get("label") is not None
                else None
            ),
            priority=int(raw_priority) if raw_priority is not None else None,
            condition_func_name=(
                str(raw_op["condition_func_name"]).strip()
                if raw_op.get("condition_func_name") is not None
                else None
            ),
            condition_source=(
                str(raw_op["condition_source"])
                if raw_op.get("condition_source") is not None
                else None
            ),
        )
    if op_obj.op not in ALLOWED_MUTATION_OPS:
        raise ValueError(f"Unsupported mutation op '{op_obj.op}'")
    return op_obj


def _parse_graph_mutation_proposal(raw: Any) -> GraphMutationProposal:
    """Parse either Stage 3 `GraphMutationProposal` (ops list) or legacy Stage 2 single-node format."""
    if isinstance(raw, GraphMutationProposal):
        if not raw.ops:
            raise ValueError("GraphMutationProposal must contain at least one op")
        for op in raw.ops:
            if op.op not in ALLOWED_MUTATION_OPS:
                raise ValueError(f"Unsupported mutation op '{op.op}'")
        return raw
    if isinstance(raw, MutationProposal):
        return _legacy_to_graph_proposal(raw)

    data: Any = raw
    if isinstance(raw, str):
        data = json.loads(raw)
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected mapping or JSON object, got {type(data).__name__}")

    if "ops" in data:
        raw_ops = data.get("ops")
        if not isinstance(raw_ops, Sequence) or isinstance(raw_ops, (str, bytes)):
            raise ValueError("mutation proposal 'ops' must be a non-empty list")
        if len(raw_ops) == 0:
            raise ValueError("mutation proposal 'ops' must be non-empty")
        ops = tuple(_parse_graph_mutation_op(item) for item in raw_ops)
        return GraphMutationProposal(
            ops=ops,
            candidate_graph_id=(
                str(data["candidate_graph_id"]).strip()
                if data.get("candidate_graph_id") is not None
                else None
            ),
            rationale=str(data.get("rationale", "")),
        )

    legacy = _parse_mutation_proposal(data)
    return _legacy_to_graph_proposal(legacy)


def _serialize_nodes_for_prompt(
    graph: GraphIR, max_source_chars: int
) -> list[dict[str, Any]]:
    nodes_out: list[dict[str, Any]] = []
    for node_id in sorted(graph.nodes.keys()):
        node = graph.nodes[node_id]
        src = node.source_code or ""
        nodes_out.append(
            {
                "node_id": node.node_id,
                "flow": node.flow,
                "role": node.role,
                "source_code": src[:max_source_chars] if max_source_chars > 0 else "",
                "source_truncated": len(src) > max_source_chars,
            }
        )
    return nodes_out


def _serialize_edges_for_prompt(
    graph: GraphIR, max_source_chars: int
) -> list[dict[str, Any]]:
    edges_out: list[dict[str, Any]] = []
    for edge in graph.edges:
        csrc = edge.condition_source or ""
        edges_out.append(
            {
                "source": edge.source,
                "target": edge.target,
                "label": edge.label,
                "priority": edge.priority,
                "has_condition": edge.condition is not None or bool(csrc.strip()),
                "condition_source": (
                    csrc[:max_source_chars] if max_source_chars > 0 else ""
                ),
            }
        )
    return edges_out


def build_outer_prompt(
    graph: GraphIR,
    *,
    current_metrics: GraphEvalMetrics,
    current_mdl: int,
    step_index: int,
    history: Sequence[Mapping[str, Any]],
    meta_diagnosis: Optional[Mapping[str, Any]] = None,
    selected_graph: Optional[Mapping[str, Any]] = None,
    max_node_source_chars: int = 4000,
    max_prompt_chars: int = 32000,
    forbidden_eval_tokens: Sequence[str] = (),
) -> str:
    """Build a deterministic, eval-leak-checked JSON prompt for the Outer proposer."""
    public_diagnostics = sanitize_outer_diagnostics(current_metrics.metadata)
    recent_outcomes = [
        {
            "call_index": h.get("call_index"),
            "status": h.get("status"),
            "promoted": h.get("promoted"),
            "reason": _truncate_str(h.get("reason", ""), max_chars=240),
            "ops_summary": list(h.get("ops_summary", [])),
        }
        for h in history[-4:]
    ]

    payload: dict[str, Any] = {
        "step_index": step_index,
        "graph_id": graph.graph_id,
        "version": graph.version,
        "entry_task": graph.entry_task,
        "entry_meta": graph.entry_meta,
        "current_score": (
            current_metrics.score if math.isfinite(current_metrics.score) else 0.0
        ),
        "current_mdl": current_mdl,
        "nodes": _serialize_nodes_for_prompt(graph, max_node_source_chars),
        "edges": _serialize_edges_for_prompt(graph, max_node_source_chars),
        "public_diagnostics": public_diagnostics,
        "recent_outcomes": recent_outcomes,
        "allowed_mutation_ops": sorted(ALLOWED_MUTATION_OPS),
    }
    if meta_diagnosis is not None:
        payload["meta_diagnosis"] = dict(meta_diagnosis)
    if selected_graph is not None:
        payload["selected_graph"] = {
            "graph_id": selected_graph.get("graph_id"),
            "version": selected_graph.get("version"),
            "val_score": selected_graph.get("val_score"),
            "mdl": selected_graph.get("mdl"),
        }

    rendered = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    if len(rendered) > max_prompt_chars:
        payload["prompt_budget_compacted"] = True
        for char_cap in (1000, 256, 64, 0):
            payload["nodes"] = _serialize_nodes_for_prompt(graph, char_cap)
            payload["edges"] = _serialize_edges_for_prompt(graph, char_cap)
            rendered = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            if len(rendered) <= max_prompt_chars:
                break
        if len(rendered) > max_prompt_chars:
            if "public_failure_samples" in payload.get("public_diagnostics", {}):
                payload["public_diagnostics"]["public_failure_samples"] = []
            payload["recent_outcomes"] = payload["recent_outcomes"][-2:]
            rendered = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        if len(rendered) > max_prompt_chars:
            payload["nodes"] = [
                {"node_id": nid, "flow": graph.nodes[nid].flow}
                for nid in sorted(graph.nodes.keys())
            ]
            payload["edges"] = [
                {"source": e.source, "target": e.target, "label": e.label}
                for e in graph.edges
            ]
            rendered = json.dumps(payload, sort_keys=True, ensure_ascii=False)

    verify_no_eval_leak(payload, forbidden_tokens=forbidden_eval_tokens)
    verify_no_eval_leak(rendered, forbidden_tokens=forbidden_eval_tokens)
    return rendered


def _append_prompt_log(log_path: Path, record: Mapping[str, Any]) -> None:
    """Persist one Outer call record as a single JSONL line with immediate flush."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, ensure_ascii=False)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()


def apply_graph_mutation(
    base_graph: GraphIR,
    proposal: GraphMutationProposal | MutationProposal,
    runtime: GraphRuntime,
    *,
    revision_index: int,
    max_ops_per_proposal: int = DEFAULT_MAX_OPS_PER_PROPOSAL,
    max_graph_nodes: int = DEFAULT_MAX_GRAPH_NODES,
    max_graph_edges: int = DEFAULT_MAX_GRAPH_EDGES,
) -> tuple[Optional[GraphIR], bool, list[str], int]:
    """Apply a multi-op topology/node mutation proposal and validate via `GraphRuntime`."""
    base_mdl = measure_graph_mdl(base_graph)
    graph_proposal = (
        _legacy_to_graph_proposal(proposal)
        if isinstance(proposal, MutationProposal)
        else proposal
    )

    if not graph_proposal.ops:
        return None, False, ["empty_ops:proposal contains no operations"], base_mdl
    if len(graph_proposal.ops) > max_ops_per_proposal:
        return (
            None,
            False,
            [
                f"too_many_ops:{len(graph_proposal.ops)}>{max_ops_per_proposal}"
            ],
            base_mdl,
        )

    nodes = dict(base_graph.nodes)
    edges = list(base_graph.edges)
    ops_summary: list[str] = []

    for op_idx, op in enumerate(graph_proposal.ops):
        if op.op not in ALLOWED_MUTATION_OPS:
            return None, False, [f"unsupported_op[{op_idx}]:{op.op}"], base_mdl
        ops_summary.append(op.op)

        if op.op == "replace_node":
            if not op.node_id or op.node_id not in nodes:
                return (
                    None,
                    False,
                    [f"unknown_target_node:{op.node_id}"],
                    base_mdl,
                )
            if not op.func_name or not op.source_code or not op.source_code.strip():
                return (
                    None,
                    False,
                    [f"invalid_replace_node[{op_idx}]:missing func_name or source_code"],
                    base_mdl,
                )
            try:
                compiled_handler = compile_node_handler(op.source_code, op.func_name)
            except Exception as exc:
                return (
                    None,
                    False,
                    [f"compile_failed:{type(exc).__name__}:{exc}"],
                    base_mdl,
                )
            old_node = nodes[op.node_id]
            nodes[op.node_id] = GraphNode(
                node_id=old_node.node_id,
                flow=old_node.flow,
                role=op.role if op.role else old_node.role,
                handler=compiled_handler,
                source_code=op.source_code,
                metadata={
                    **deepcopy(old_node.metadata),
                    "mutated_revision": revision_index,
                    "rationale": graph_proposal.rationale,
                },
            )

        elif op.op == "add_node":
            if not op.node_id or not op.node_id.strip():
                return (
                    None,
                    False,
                    [f"invalid_add_node[{op_idx}]:missing node_id"],
                    base_mdl,
                )
            if op.node_id in nodes:
                return (
                    None,
                    False,
                    [f"duplicate_node:{op.node_id}"],
                    base_mdl,
                )
            if op.flow not in ("task", "meta"):
                return (
                    None,
                    False,
                    [f"invalid_node_flow[{op_idx}]:{op.flow}"],
                    base_mdl,
                )
            if len(nodes) + 1 > max_graph_nodes:
                return (
                    None,
                    False,
                    [f"max_graph_nodes_exceeded:{len(nodes) + 1}>{max_graph_nodes}"],
                    base_mdl,
                )
            if not op.func_name or not op.source_code or not op.source_code.strip():
                return (
                    None,
                    False,
                    [f"invalid_add_node[{op_idx}]:missing func_name or source_code"],
                    base_mdl,
                )
            try:
                compiled_handler = compile_node_handler(op.source_code, op.func_name)
            except Exception as exc:
                return (
                    None,
                    False,
                    [f"compile_failed:{type(exc).__name__}:{exc}"],
                    base_mdl,
                )
            nodes[op.node_id] = GraphNode(
                node_id=op.node_id,
                flow=op.flow,
                role=op.role,
                handler=compiled_handler,
                source_code=op.source_code,
                metadata={
                    "added_revision": revision_index,
                    "rationale": graph_proposal.rationale,
                },
            )

        elif op.op == "remove_node":
            if not op.node_id or op.node_id not in nodes:
                return (
                    None,
                    False,
                    [f"unknown_target_node:{op.node_id}"],
                    base_mdl,
                )
            if op.node_id in (base_graph.entry_task, base_graph.entry_meta):
                return (
                    None,
                    False,
                    [f"cannot_remove_entry_node:{op.node_id}"],
                    base_mdl,
                )
            del nodes[op.node_id]
            edges = [
                e for e in edges if e.source != op.node_id and e.target != op.node_id
            ]

        elif op.op == "add_edge":
            if not op.source or not op.target:
                return (
                    None,
                    False,
                    [f"invalid_add_edge[{op_idx}]:missing source or target"],
                    base_mdl,
                )
            if op.source not in nodes:
                return (
                    None,
                    False,
                    [f"unknown_edge_source:{op.source}"],
                    base_mdl,
                )
            if op.target not in nodes:
                return (
                    None,
                    False,
                    [f"unknown_edge_target:{op.target}"],
                    base_mdl,
                )
            if len(edges) + 1 > max_graph_edges:
                return (
                    None,
                    False,
                    [f"max_graph_edges_exceeded:{len(edges) + 1}>{max_graph_edges}"],
                    base_mdl,
                )
            label = op.label if op.label is not None else ""
            if any(
                e.source == op.source and e.target == op.target and e.label == label
                for e in edges
            ):
                return (
                    None,
                    False,
                    [f"duplicate_edge:{op.source}->{op.target}({label})"],
                    base_mdl,
                )
            compiled_cond = None
            cond_source = op.condition_source or ""
            if cond_source.strip():
                if not op.condition_func_name:
                    return (
                        None,
                        False,
                        [
                            f"invalid_edge_condition[{op_idx}]:"
                            "condition_source requires condition_func_name"
                        ],
                        base_mdl,
                    )
                try:
                    compiled_cond = compile_edge_condition(
                        cond_source, op.condition_func_name
                    )
                except Exception as exc:
                    return (
                        None,
                        False,
                        [f"compile_edge_condition_failed:{type(exc).__name__}:{exc}"],
                        base_mdl,
                    )
            edges.append(
                GraphEdge(
                    source=op.source,
                    target=op.target,
                    condition=compiled_cond,
                    label=label,
                    priority=int(op.priority) if op.priority is not None else 0,
                    condition_source=cond_source,
                )
            )

        elif op.op == "remove_edge":
            if not op.source or not op.target:
                return (
                    None,
                    False,
                    [f"invalid_remove_edge[{op_idx}]:missing source or target"],
                    base_mdl,
                )
            kept: list[GraphEdge] = []
            removed_count = 0
            for e in edges:
                matched = e.source == op.source and e.target == op.target and (
                    op.label is None or e.label == op.label
                )
                if matched:
                    removed_count += 1
                else:
                    kept.append(e)
            if removed_count == 0:
                return (
                    None,
                    False,
                    [f"remove_edge_not_found:{op.source}->{op.target}"],
                    base_mdl,
                )
            edges = kept

        elif op.op == "rewire_edge":
            if not op.source or not op.target:
                return (
                    None,
                    False,
                    [f"invalid_rewire_edge[{op_idx}]:missing source or target"],
                    base_mdl,
                )
            match_idx: Optional[int] = None
            for idx, e in enumerate(edges):
                if e.source == op.source and e.target == op.target and (
                    op.label is None or e.label == op.label
                ):
                    match_idx = idx
                    break
            if match_idx is None:
                return (
                    None,
                    False,
                    [f"rewire_edge_not_found:{op.source}->{op.target}"],
                    base_mdl,
                )
            old_edge = edges[match_idx]
            next_src = op.new_source if op.new_source is not None else old_edge.source
            next_tgt = op.new_target if op.new_target is not None else old_edge.target
            next_label = op.label if op.label is not None else old_edge.label
            next_priority = (
                int(op.priority) if op.priority is not None else old_edge.priority
            )
            if next_src not in nodes:
                return (
                    None,
                    False,
                    [f"unknown_edge_source:{next_src}"],
                    base_mdl,
                )
            if next_tgt not in nodes:
                return (
                    None,
                    False,
                    [f"unknown_edge_target:{next_tgt}"],
                    base_mdl,
                )
            if any(
                idx != match_idx
                and e.source == next_src
                and e.target == next_tgt
                and e.label == next_label
                for idx, e in enumerate(edges)
            ):
                return (
                    None,
                    False,
                    [f"duplicate_edge:{next_src}->{next_tgt}({next_label})"],
                    base_mdl,
                )
            next_cond = old_edge.condition
            next_cond_src = old_edge.condition_source
            if op.condition_source is not None:
                if op.condition_source.strip():
                    if not op.condition_func_name:
                        return (
                            None,
                            False,
                            [
                                f"invalid_edge_condition[{op_idx}]:"
                                "condition_source requires condition_func_name"
                            ],
                            base_mdl,
                        )
                    try:
                        next_cond = compile_edge_condition(
                            op.condition_source, op.condition_func_name
                        )
                    except Exception as exc:
                        return (
                            None,
                            False,
                            [
                                f"compile_edge_condition_failed:{type(exc).__name__}:{exc}"
                            ],
                            base_mdl,
                        )
                    next_cond_src = op.condition_source
                else:
                    next_cond = None
                    next_cond_src = ""
            edges[match_idx] = GraphEdge(
                source=next_src,
                target=next_tgt,
                condition=next_cond,
                label=next_label,
                priority=next_priority,
                condition_source=next_cond_src,
            )

    candidate_id = (
        graph_proposal.candidate_graph_id
        if graph_proposal.candidate_graph_id
        else f"{base_graph.graph_id}_r{revision_index}"
    )
    candidate_graph = GraphIR(
        graph_id=candidate_id,
        version=f"{base_graph.version}.r{revision_index}",
        nodes=nodes,
        edges=edges,
        entry_task=base_graph.entry_task,
        entry_meta=base_graph.entry_meta,
        metadata={
            **deepcopy(base_graph.metadata),
            "parent_graph_id": base_graph.graph_id,
            "ops_summary": ops_summary,
        },
    )

    ok, errors, candidate_mdl = runtime.validate_graph(candidate_graph)
    if not ok:
        return None, False, errors, candidate_mdl
    return candidate_graph, True, [], candidate_mdl


def apply_node_mutation(
    base_graph: GraphIR,
    proposal: MutationProposal,
    runtime: GraphRuntime,
    *,
    revision_index: int,
) -> tuple[Optional[GraphIR], bool, list[str], int]:
    """Backward-compatible Stage 2 single-node mutation wrapper."""
    return apply_graph_mutation(
        base_graph,
        proposal,
        runtime,
        revision_index=revision_index,
    )


def adjudicate_promotion(
    *,
    parent_metrics: GraphEvalMetrics,
    candidate_metrics: GraphEvalMetrics,
    parent_mdl: int,
    candidate_mdl: int,
    max_mdl_statements: Optional[int] = None,
    max_mdl_delta: Optional[int] = None,
) -> PromotionDecision:
    """Adjudicate candidate promotion under non-regression and MDL constraints."""
    mdl_delta = candidate_mdl - parent_mdl

    if not math.isfinite(candidate_metrics.score):
        return PromotionDecision(
            promoted=False,
            reason=f"non_finite_candidate_score:{candidate_metrics.score}",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    if not math.isfinite(parent_metrics.score):
        return PromotionDecision(
            promoted=False,
            reason=f"non_finite_parent_score:{parent_metrics.score}",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    if candidate_metrics.budget_violations != 0:
        return PromotionDecision(
            promoted=False,
            reason=f"budget_violations_nonzero:{candidate_metrics.budget_violations}",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    if candidate_metrics.eval_leak_count != 0:
        return PromotionDecision(
            promoted=False,
            reason=f"eval_leak_nonzero:{candidate_metrics.eval_leak_count}",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    if max_mdl_statements is not None and candidate_mdl > max_mdl_statements:
        return PromotionDecision(
            promoted=False,
            reason=f"mdl_limit_exceeded:{candidate_mdl}>{max_mdl_statements}",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    if max_mdl_delta is not None and mdl_delta > max_mdl_delta:
        return PromotionDecision(
            promoted=False,
            reason=f"mdl_delta_exceeded:{mdl_delta}>{max_mdl_delta}",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    if candidate_metrics.score < parent_metrics.score:
        return PromotionDecision(
            promoted=False,
            reason="score_regression",
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    strictly_better = candidate_metrics.score > parent_metrics.score
    mdl_compressed = candidate_metrics.score == parent_metrics.score and mdl_delta < 0
    if strictly_better or mdl_compressed:
        reason = "promoted_score_improved" if strictly_better else "promoted_mdl_compressed"
        return PromotionDecision(
            promoted=True,
            reason=reason,
            parent_score=parent_metrics.score,
            candidate_score=candidate_metrics.score,
            parent_mdl=parent_mdl,
            candidate_mdl=candidate_mdl,
            mdl_delta=mdl_delta,
        )

    return PromotionDecision(
        promoted=False,
        reason="no_improvement_or_mdl_reduction",
        parent_score=parent_metrics.score,
        candidate_score=candidate_metrics.score,
        parent_mdl=parent_mdl,
        candidate_mdl=candidate_mdl,
        mdl_delta=mdl_delta,
    )


def evaluate_graph_on_tasks(
    graph: GraphIR,
    adapter: DomainAdapter,
    tasks: Sequence[Mapping[str, Any]],
    limits: BudgetLimits,
    *,
    runtime: Optional[GraphRuntime] = None,
    proposer: Optional[Callable[..., Any]] = None,
) -> GraphEvalMetrics:
    """Evaluate a GraphIR across a sequence of tasks under symmetric BudgetLimits.

    Populates `GraphEvalMetrics.metadata` with sanitized aggregate diagnostics only
    (no raw task inputs, expected outputs, or reference solutions).
    """
    rt = runtime if runtime is not None else GraphRuntime(RuntimeConfig(enforce_meta_ast=True))
    if not tasks:
        return GraphEvalMetrics(
            score=0.0,
            total_tasks=0,
            metadata=sanitize_outer_diagnostics(
                {
                    "total_tasks": 0,
                    "passed_tasks": 0,
                    "failed_tasks": 0,
                    "pass_rate": 0.0,
                    "mean_score": 0.0,
                    "budget_violations": 0,
                    "eval_leak_count": 0,
                    "failure_mode_counts": {},
                    "avg_hops": 0.0,
                    "max_hops_observed": 0,
                    "public_failure_samples": [],
                }
            ),
        )

    total_score = 0.0
    passed_tasks = 0
    total_violations = 0
    total_hops = 0
    max_hops_observed = 0
    failure_mode_counts: dict[str, int] = {}
    public_failure_samples: list[dict[str, Any]] = []
    eval_leak_count = int(getattr(adapter, "eval_leak_count", 0))
    observed_split: Optional[str] = None

    for task in tasks:
        if isinstance(task, Mapping) and "split" in task and task["split"] is not None:
            task_split = str(task["split"]).strip()
            if _is_forbidden_eval_split(task_split):
                raise EvalLeakError(f"forbidden_eval_split:{task['split']}")
            if observed_split is None and task_split:
                observed_split = task_split

    for task_idx, task in enumerate(tasks):
        ledger = BudgetLedger(limits)
        bb = adapter.build_initial_blackboard(task)
        ctx: dict[str, Any] = {"adapter": adapter}
        if proposer is not None:
            ctx["proposer"] = proposer
        report = rt.execute(graph, bb, ledger, flow="task", context=ctx)
        total_violations += ledger.budget_violations
        total_hops += report.hops
        if report.hops > max_hops_observed:
            max_hops_observed = report.hops

        task_passed = False
        task_score = 0.0
        failure_mode = "ok"
        summary = "passed"

        if report.halted_cleanly and report.violation is None:
            committed = report.blackboard.get("committed")
            candidate = (
                committed
                if committed is not None
                else report.blackboard.get("candidate")
            )
            if candidate is not None:
                host_ledger = BudgetLedger(
                    BudgetLimits(
                        max_llm_calls=0,
                        max_output_tokens=0,
                        max_sandbox_evals=max(1, limits.max_sandbox_evals),
                        max_wall_ms_per_task=limits.max_wall_ms_per_task,
                    )
                )
                host_eval = adapter.evaluate_candidate(task, candidate, host_ledger)
                task_passed = bool(host_eval.get("passed", False))
                raw_score = float(host_eval.get("score", 1.0 if task_passed else 0.0))
                task_score = raw_score if math.isfinite(raw_score) else 0.0
                if not task_passed:
                    failure_mode = _truncate_str(
                        host_eval.get("failure_mode")
                        or host_eval.get("error")
                        or "wrong_answer"
                    )
                    summary = _truncate_str(
                        host_eval.get("summary") or failure_mode
                    )
            else:
                failure_mode = "missing_candidate"
                summary = "no candidate produced"
        else:
            failure_mode = _truncate_str(
                report.violation or "unclean_halt"
            )
            summary = failure_mode

        if task_passed:
            passed_tasks += 1
        else:
            failure_mode_counts[failure_mode] = (
                failure_mode_counts.get(failure_mode, 0) + 1
            )
            if len(public_failure_samples) < MAX_PUBLIC_FAILURE_SAMPLES:
                public_failure_samples.append(
                    {
                        "task_id": _truncate_str(
                            task.get("task_id", f"task_{task_idx}")
                        ),
                        "failure_mode": failure_mode,
                        "score": task_score,
                        "hops": report.hops,
                        "summary": summary,
                    }
                )

        total_score += task_score

    eval_leak_count = max(eval_leak_count, int(getattr(adapter, "eval_leak_count", 0)))
    n_tasks = len(tasks)
    mean_score = total_score / n_tasks
    raw_metadata: dict[str, Any] = {
        "total_tasks": n_tasks,
        "passed_tasks": passed_tasks,
        "failed_tasks": n_tasks - passed_tasks,
        "pass_rate": passed_tasks / n_tasks,
        "mean_score": mean_score,
        "budget_violations": total_violations,
        "eval_leak_count": eval_leak_count,
        "failure_mode_counts": failure_mode_counts,
        "avg_hops": total_hops / n_tasks,
        "max_hops_observed": max_hops_observed,
        "public_failure_samples": public_failure_samples,
    }
    if observed_split is not None:
        raw_metadata["split"] = observed_split
    safe_metadata = sanitize_outer_diagnostics(raw_metadata)
    return GraphEvalMetrics(
        score=mean_score,
        budget_violations=total_violations,
        eval_leak_count=eval_leak_count,
        passed_tasks=passed_tasks,
        total_tasks=n_tasks,
        metadata=safe_metadata,
    )


def _meta_flow_changed(parent_graph: GraphIR, candidate_graph: GraphIR) -> bool:
    """Return True if any meta-flow node or edge differs between parent and candidate."""
    parent_meta_nodes = {
        nid: (n.source_code, n.role)
        for nid, n in parent_graph.nodes.items()
        if n.flow == "meta"
    }
    cand_meta_nodes = {
        nid: (n.source_code, n.role)
        for nid, n in candidate_graph.nodes.items()
        if n.flow == "meta"
    }
    if parent_meta_nodes != cand_meta_nodes:
        return True

    def _meta_edges(g: GraphIR) -> list[tuple[str, str, str, int, str]]:
        out: list[tuple[str, str, str, int, str]] = []
        for e in g.edges:
            if e.source in g.nodes and g.nodes[e.source].flow == "meta":
                out.append((e.source, e.target, e.label, e.priority, e.condition_source))
        return out

    return _meta_edges(parent_graph) != _meta_edges(candidate_graph)


def _run_meta_flow_dry_run(
    candidate_graph: GraphIR,
    runtime: GraphRuntime,
) -> tuple[bool, str]:
    """Execute a fast no-LLM dry-run on `flow='meta'` to verify MetaFlow health.

    Runs two probes:
    1. Nominal probe: verifies clean halt, zero violations, both `meta_mutator` and
       `shadow_validator` callbacks are actually reached, and a valid `promotion_decision`
       mapping is produced.
    2. Rejection probe (`ast_ok=False`): verifies the gate refuses invalid candidates
       (`promotion_decision.get("promote") is False`).
    """
    cand_mdl = measure_graph_mdl(candidate_graph)

    def _run_probe(probe_name: str, *, ast_ok: bool) -> tuple[bool, str]:
        dry_ledger = BudgetLedger(
            BudgetLimits(
                max_llm_calls=0,
                max_output_tokens=0,
                max_sandbox_evals=1,
                max_wall_ms_per_task=5_000.0,
            )
        )
        dry_bb = Blackboard(
            state={
                "task_history": [
                    {"score": 0.5, "passed": False, "failure_mode": "dry_run_probe"}
                ],
                "graph_lineage": [
                    {
                        "graph_id": candidate_graph.graph_id,
                        "version": candidate_graph.version,
                        "val_score": 0.5,
                        "mdl": cand_mdl,
                    }
                ],
            }
        )
        stub_mutator_called = False
        stub_validator_called = False

        def _stub_mutator(
            state: Mapping[str, Any],
            selected: Mapping[str, Any],
            diagnosis: Mapping[str, Any],
        ) -> dict[str, Any]:
            nonlocal stub_mutator_called
            stub_mutator_called = True
            return {
                "parent_graph_id": selected.get("graph_id", candidate_graph.graph_id),
                "candidate_graph_id": f"{candidate_graph.graph_id}_dry_{probe_name}",
                "ast_valid": ast_ok,
                "mdl_delta": 0,
            }

        def _stub_validator(
            proposal: Mapping[str, Any],
            selected: Mapping[str, Any],
        ) -> dict[str, Any]:
            nonlocal stub_validator_called
            stub_validator_called = True
            parent_val = float(selected.get("val_score", 0.5))
            return {
                "ast_ok": ast_ok,
                "budget_violations": 0,
                "eval_leak_count": 0,
                "shadow_score": parent_val if ast_ok else parent_val + 0.5,
                "parent_score": parent_val,
                "mdl_delta": 0,
            }

        try:
            report = runtime.execute(
                candidate_graph,
                dry_bb,
                dry_ledger,
                flow="meta",
                context={
                    "meta_mutator": _stub_mutator,
                    "shadow_validator": _stub_validator,
                },
            )
        except Exception as exc:
            return False, f"meta_flow_dry_run_failed:{type(exc).__name__}:{exc}"

        if not report.halted_cleanly or report.violation is not None:
            return (
                False,
                f"meta_flow_dry_run_failed:{report.violation or 'unclean_halt'}",
            )
        if dry_ledger.budget_violations > 0:
            return (
                False,
                f"meta_flow_dry_run_failed:budget_violations={dry_ledger.budget_violations}",
            )
        if not stub_mutator_called:
            return False, "meta_flow_dry_run_failed:mutator_not_called"
        if not stub_validator_called:
            return False, "meta_flow_dry_run_failed:validator_not_called"
        decision = report.blackboard.get("promotion_decision")
        if not isinstance(decision, Mapping) or "promote" not in decision:
            return False, "meta_flow_dry_run_failed:missing_promotion_decision"
        if not ast_ok and decision.get("promote") is not False:
            return False, "meta_flow_dry_run_failed:invalid_candidate_not_rejected"
        return True, "ok"

    ok_nom, reason_nom = _run_probe("nominal", ast_ok=True)
    if not ok_nom:
        return False, reason_nom
    ok_rej, reason_rej = _run_probe("reject", ast_ok=False)
    if not ok_rej:
        return False, reason_rej
    return True, "ok"


def _invoke_prompt_builder(
    prompt_builder: Optional[Callable[..., str]],
    graph: GraphIR,
    *,
    current_metrics: GraphEvalMetrics,
    current_mdl: int,
    step_index: int,
    history: Sequence[Mapping[str, Any]],
    meta_diagnosis: Optional[Mapping[str, Any]] = None,
    selected_graph: Optional[Mapping[str, Any]] = None,
) -> str:
    if prompt_builder is None:
        return build_outer_prompt(
            graph,
            current_metrics=current_metrics,
            current_mdl=current_mdl,
            step_index=step_index,
            history=history,
            meta_diagnosis=meta_diagnosis,
            selected_graph=selected_graph,
        )
    sig = inspect.signature(prompt_builder)
    kwargs: dict[str, Any] = {
        "current_metrics": current_metrics,
        "current_mdl": current_mdl,
        "step_index": step_index,
        "history": history,
    }
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if has_var_kw or "meta_diagnosis" in sig.parameters:
        kwargs["meta_diagnosis"] = meta_diagnosis
    if has_var_kw or "selected_graph" in sig.parameters:
        kwargs["selected_graph"] = selected_graph
    rendered = prompt_builder(graph, **kwargs)
    verify_no_eval_leak(rendered)
    return rendered


def _build_task_history_for_meta(
    metrics: GraphEvalMetrics,
) -> list[dict[str, Any]]:
    """Construct safe task-history summaries for M1_MetaDiagnose."""
    meta = sanitize_outer_diagnostics(metrics.metadata)
    samples = meta.get("public_failure_samples", [])
    items: list[dict[str, Any]] = []
    for sample in samples:
        items.append(
            {
                "score": float(sample.get("score", 0.0)),
                "passed": False,
                "failure_mode": str(sample.get("failure_mode", "unknown")),
            }
        )
    if not items:
        passed_flag = (
            metrics.total_tasks > 0 and metrics.passed_tasks >= metrics.total_tasks
        )
        items.append(
            {
                "score": metrics.score if math.isfinite(metrics.score) else 0.0,
                "passed": passed_flag,
                "failure_mode": "none" if passed_flag else "score_gap",
            }
        )
    return items


def run_m2_cg_evolve(
    initial_graph: GraphIR,
    outer_proposer: OuterProposerFn,
    evaluate_graph_fn: GraphEvaluatorFn,
    config: EvolveConfig,
    *,
    prompt_builder: Optional[Callable[..., str]] = None,
) -> EvolveResult:
    """Run bounded 2nd-order meta self-modification with MetaFlow and constitutional guards."""
    runtime = GraphRuntime(
        RuntimeConfig(
            max_graph_hops=config.max_graph_hops,
            enforce_meta_ast=True,
            max_mdl_statements=config.max_mdl_statements,
        )
    )

    ok_init, init_errors, current_mdl = runtime.validate_graph(initial_graph)
    if not ok_init:
        raise RuntimeViolationError(
            f"initial_graph_validation_failed:{'; '.join(init_errors)}"
        )

    current_graph = initial_graph
    current_metrics = evaluate_graph_fn(current_graph)
    initial_score = current_metrics.score
    initial_mdl = current_mdl

    lineage_graphs: dict[str, GraphIR] = {current_graph.graph_id: current_graph}
    lineage_metrics: dict[str, GraphEvalMetrics] = {
        current_graph.graph_id: current_metrics
    }
    lineage_mdls: dict[str, int] = {current_graph.graph_id: current_mdl}
    graph_lineage: list[dict[str, Any]] = [
        {
            "graph_id": current_graph.graph_id,
            "version": current_graph.version,
            "val_score": current_metrics.score,
            "mdl": current_mdl,
        }
    ]

    log_path = Path(config.prompt_log_path)
    hard_cap = min(config.max_outer_calls, OUTER_MAX_CALLS_HARD_LIMIT)
    consecutive_failures = 0
    outer_calls_used = 0
    promotions = 0
    circuit_breaker_tripped = False
    stopped_reason = "max_outer_calls_reached"
    history: list[dict[str, Any]] = []

    for step_idx in range(1, hard_cap + 1):
        if (
            config.target_score is not None
            and current_metrics.score >= config.target_score
        ):
            stopped_reason = "target_score_reached"
            break

        if outer_calls_used >= OUTER_MAX_CALLS_HARD_LIMIT:
            stopped_reason = "hard_outer_call_limit_reached"
            break

        ts_utc = datetime.now(timezone.utc).isoformat()
        prompt = ""
        raw_response: Any = None
        status = "ok"
        error_msg: Optional[str] = None
        parsed_proposal: Optional[GraphMutationProposal] = None
        promoted = False
        reason = ""
        candidate_score: Optional[float] = None
        candidate_mdl: Optional[int] = None
        validation_errors: list[str] = []
        meta_visited_nodes: list[str] = []
        meta_hops: int = 0
        meta_violation: Optional[str] = None
        selected_parent_graph_id: str = current_graph.graph_id
        ops_summary: list[str] = []
        m5_decision: Optional[dict[str, Any]] = None

        try:
            if config.use_meta_flow:
                selected_parent_graph = current_graph
                selected_parent_metrics = current_metrics
                selected_parent_mdl = current_mdl
                cand_graph: Optional[GraphIR] = None
                cand_metrics: Optional[GraphEvalMetrics] = None
                host_decision: Optional[PromotionDecision] = None
                mutator_invoked = False

                meta_ledger = BudgetLedger(
                    BudgetLimits(
                        max_llm_calls=1,
                        max_output_tokens=65536,
                        max_sandbox_evals=32,
                        max_wall_ms_per_task=config.meta_max_wall_ms,
                    )
                )
                meta_bb = Blackboard(
                    state={
                        "task_history": _build_task_history_for_meta(current_metrics),
                        "graph_lineage": deepcopy(graph_lineage),
                    }
                )

                def _meta_mutator(
                    state: Mapping[str, Any],
                    selected: Mapping[str, Any],
                    diagnosis: Mapping[str, Any],
                ) -> dict[str, Any]:
                    nonlocal prompt, raw_response, status, error_msg, parsed_proposal
                    nonlocal consecutive_failures, outer_calls_used, reason
                    nonlocal selected_parent_graph, selected_parent_metrics
                    nonlocal selected_parent_mdl, selected_parent_graph_id
                    nonlocal ops_summary, mutator_invoked

                    mutator_invoked = True
                    sel_id = str(selected.get("graph_id", current_graph.graph_id))
                    selected_parent_graph = lineage_graphs.get(sel_id, current_graph)
                    selected_parent_metrics = lineage_metrics.get(
                        selected_parent_graph.graph_id, current_metrics
                    )
                    selected_parent_mdl = lineage_mdls.get(
                        selected_parent_graph.graph_id, current_mdl
                    )
                    selected_parent_graph_id = selected_parent_graph.graph_id

                    prompt = _invoke_prompt_builder(
                        prompt_builder,
                        selected_parent_graph,
                        current_metrics=selected_parent_metrics,
                        current_mdl=selected_parent_mdl,
                        step_index=step_idx,
                        history=history,
                        meta_diagnosis=diagnosis,
                        selected_graph=selected,
                    )

                    meta_ledger.record_llm_call(output_tokens=0)
                    outer_calls_used += 1

                    try:
                        raw_response = outer_proposer(prompt, step_idx)
                        if _is_empty_response(raw_response):
                            status = "empty_response"
                            error_msg = "outer_proposer returned empty response"
                            consecutive_failures += 1
                        else:
                            parsed_proposal = _parse_graph_mutation_proposal(
                                raw_response
                            )
                            ops_summary = [op.op for op in parsed_proposal.ops]
                            consecutive_failures = 0
                    except EvalLeakError:
                        raise
                    except Exception as exc:
                        status = (
                            "proposer_error" if raw_response is None else "parse_error"
                        )
                        error_msg = f"{type(exc).__name__}:{exc}"
                        consecutive_failures += 1

                    reason = error_msg or ""
                    cand_id = (
                        parsed_proposal.candidate_graph_id
                        if parsed_proposal is not None
                        and parsed_proposal.candidate_graph_id
                        else f"{selected_parent_graph.graph_id}_r{step_idx}"
                    )
                    return {
                        "parent_graph_id": selected_parent_graph.graph_id,
                        "candidate_graph_id": cand_id,
                        "ast_valid": status == "ok" and parsed_proposal is not None,
                        "ops_summary": list(ops_summary),
                        "mdl_delta": 0,
                    }

                def _shadow_validator(
                    proposal_dict: Mapping[str, Any],
                    selected: Mapping[str, Any],
                ) -> dict[str, Any]:
                    nonlocal cand_graph, cand_metrics, host_decision
                    nonlocal candidate_score, candidate_mdl, validation_errors
                    nonlocal status, error_msg, reason

                    if status != "ok" or parsed_proposal is None:
                        return {
                            "ast_ok": False,
                            "budget_violations": 1,
                            "eval_leak_count": 0,
                            "shadow_score": selected_parent_metrics.score,
                            "parent_score": selected_parent_metrics.score,
                            "mdl_delta": 0,
                        }

                    cg, valid, val_errors, cand_mdl = apply_graph_mutation(
                        selected_parent_graph,
                        parsed_proposal,
                        runtime,
                        revision_index=step_idx,
                        max_ops_per_proposal=config.max_ops_per_proposal,
                        max_graph_nodes=config.max_graph_nodes,
                        max_graph_edges=config.max_graph_edges,
                    )
                    candidate_mdl = cand_mdl
                    validation_errors = list(val_errors)
                    if not valid or cg is None:
                        reason = f"validation_failed:{'; '.join(val_errors)}"
                        return {
                            "ast_ok": False,
                            "budget_violations": 0,
                            "eval_leak_count": 0,
                            "shadow_score": selected_parent_metrics.score,
                            "parent_score": selected_parent_metrics.score,
                            "mdl_delta": cand_mdl - selected_parent_mdl,
                        }

                    if _meta_flow_changed(selected_parent_graph, cg):
                        dry_ok, dry_reason = _run_meta_flow_dry_run(cg, runtime)
                        if not dry_ok:
                            validation_errors.append(dry_reason)
                            reason = dry_reason
                            return {
                                "ast_ok": False,
                                "budget_violations": 0,
                                "eval_leak_count": 0,
                                "shadow_score": selected_parent_metrics.score,
                                "parent_score": selected_parent_metrics.score,
                                "mdl_delta": cand_mdl - selected_parent_mdl,
                            }

                    cand_graph = cg
                    try:
                        cm = evaluate_graph_fn(cg)
                    except EvalLeakError:
                        raise
                    except Exception as exc:
                        status = "eval_error"
                        error_msg = f"{type(exc).__name__}:{exc}"
                        reason = f"eval_failed:{type(exc).__name__}:{exc}"
                        return {
                            "ast_ok": False,
                            "budget_violations": 1,
                            "eval_leak_count": 0,
                            "shadow_score": selected_parent_metrics.score,
                            "parent_score": selected_parent_metrics.score,
                            "mdl_delta": cand_mdl - selected_parent_mdl,
                        }

                    cand_metrics = cm
                    candidate_score = cm.score
                    host_decision = adjudicate_promotion(
                        parent_metrics=selected_parent_metrics,
                        candidate_metrics=cm,
                        parent_mdl=selected_parent_mdl,
                        candidate_mdl=cand_mdl,
                        max_mdl_statements=config.max_mdl_statements,
                        max_mdl_delta=config.max_mdl_delta,
                    )
                    return {
                        "ast_ok": True,
                        "budget_violations": cm.budget_violations,
                        "eval_leak_count": cm.eval_leak_count,
                        "shadow_score": cm.score,
                        "parent_score": selected_parent_metrics.score,
                        "mdl_delta": cand_mdl - selected_parent_mdl,
                    }

                meta_exec_exc: Optional[Exception] = None
                meta_report = None
                try:
                    meta_report = runtime.execute(
                        current_graph,
                        meta_bb,
                        meta_ledger,
                        flow="meta",
                        context={
                            "meta_mutator": _meta_mutator,
                            "shadow_validator": _shadow_validator,
                        },
                    )
                except EvalLeakError:
                    raise
                except Exception as exc:
                    meta_exec_exc = exc

                if meta_exec_exc is not None or meta_report is None:
                    status = "meta_flow_error"
                    error_msg = (
                        f"{type(meta_exec_exc).__name__}:{meta_exec_exc}"
                        if meta_exec_exc is not None
                        else "meta_flow_no_report"
                    )
                    meta_violation = error_msg
                    reason = f"meta_flow_error:{error_msg}"
                    consecutive_failures += 1
                else:
                    meta_visited_nodes = list(meta_report.visited_nodes)
                    meta_hops = meta_report.hops
                    meta_violation = meta_report.violation
                    raw_m5 = meta_report.blackboard.get("promotion_decision")
                    if isinstance(raw_m5, Mapping):
                        m5_decision = dict(raw_m5)

                    if not mutator_invoked:
                        status = "meta_flow_error"
                        error_msg = meta_violation or "meta_mutator_not_reached"
                        reason = f"meta_flow_error:{error_msg}"
                        consecutive_failures += 1
                    else:
                        m5_promoted = bool(
                            m5_decision.get("promote", False)
                            if m5_decision is not None
                            else False
                        )
                        host_promoted = bool(
                            host_decision.promoted if host_decision is not None else False
                        )
                        promoted = bool(
                            m5_promoted
                            and host_promoted
                            and meta_report.halted_cleanly
                            and meta_report.violation is None
                            and meta_ledger.budget_violations == 0
                        )

                        if (
                            promoted
                            and cand_metrics is not None
                            and candidate_mdl is not None
                        ):
                            improves_best = (
                                cand_metrics.score > current_metrics.score
                                or (
                                    cand_metrics.score == current_metrics.score
                                    and candidate_mdl < current_mdl
                                )
                            )
                            if not improves_best:
                                promoted = False
                                reason = "best_score_regression"

                        if status != "ok":
                            pass
                        elif reason:
                            pass
                        elif promoted and host_decision is not None:
                            reason = host_decision.reason
                        elif not meta_report.halted_cleanly or meta_report.violation is not None:
                            reason = (
                                f"meta_flow_violation:{meta_report.violation or 'unclean_halt'}"
                            )
                        elif meta_ledger.budget_violations > 0:
                            reason = (
                                f"meta_budget_violation:{meta_ledger.budget_violations}"
                            )
                        elif host_promoted and not m5_promoted:
                            reason = "rejected_by_m5_gate"
                        elif host_decision is not None:
                            reason = host_decision.reason
                        else:
                            reason = "rejected_by_gate"

                        if (
                            promoted
                            and cand_graph is not None
                            and cand_metrics is not None
                            and candidate_mdl is not None
                        ):
                            current_graph = cand_graph
                            current_metrics = cand_metrics
                            current_mdl = candidate_mdl
                            promotions += 1
                            lineage_graphs[current_graph.graph_id] = current_graph
                            lineage_metrics[current_graph.graph_id] = current_metrics
                            lineage_mdls[current_graph.graph_id] = current_mdl
                            graph_lineage.append(
                                {
                                    "graph_id": current_graph.graph_id,
                                    "version": current_graph.version,
                                    "val_score": current_metrics.score,
                                    "mdl": current_mdl,
                                }
                            )
            else:
                prompt = _invoke_prompt_builder(
                    prompt_builder,
                    current_graph,
                    current_metrics=current_metrics,
                    current_mdl=current_mdl,
                    step_index=step_idx,
                    history=history,
                )
                outer_calls_used += 1
                try:
                    raw_response = outer_proposer(prompt, step_idx)
                    if _is_empty_response(raw_response):
                        status = "empty_response"
                        error_msg = "outer_proposer returned empty response"
                        consecutive_failures += 1
                    else:
                        parsed_proposal = _parse_graph_mutation_proposal(raw_response)
                        ops_summary = [op.op for op in parsed_proposal.ops]
                        consecutive_failures = 0
                except EvalLeakError:
                    raise
                except Exception as exc:
                    status = (
                        "proposer_error" if raw_response is None else "parse_error"
                    )
                    error_msg = f"{type(exc).__name__}:{exc}"
                    consecutive_failures += 1

                reason = error_msg or ""

                if status == "ok" and parsed_proposal is not None:
                    cg, valid, val_errors, cand_mdl = apply_graph_mutation(
                        current_graph,
                        parsed_proposal,
                        runtime,
                        revision_index=step_idx,
                        max_ops_per_proposal=config.max_ops_per_proposal,
                        max_graph_nodes=config.max_graph_nodes,
                        max_graph_edges=config.max_graph_edges,
                    )
                    candidate_mdl = cand_mdl
                    validation_errors = list(val_errors)
                    if not valid or cg is None:
                        reason = f"validation_failed:{'; '.join(val_errors)}"
                    else:
                        if _meta_flow_changed(current_graph, cg):
                            dry_ok, dry_reason = _run_meta_flow_dry_run(cg, runtime)
                            if not dry_ok:
                                validation_errors.append(dry_reason)
                                reason = dry_reason
                                cg = None
                        if cg is not None:
                            try:
                                cm = evaluate_graph_fn(cg)
                            except EvalLeakError:
                                raise
                            except Exception as exc:
                                status = "eval_error"
                                error_msg = f"{type(exc).__name__}:{exc}"
                                reason = f"eval_failed:{type(exc).__name__}:{exc}"
                                promoted = False
                            else:
                                candidate_score = cm.score
                                decision = adjudicate_promotion(
                                    parent_metrics=current_metrics,
                                    candidate_metrics=cm,
                                    parent_mdl=current_mdl,
                                    candidate_mdl=cand_mdl,
                                    max_mdl_statements=config.max_mdl_statements,
                                    max_mdl_delta=config.max_mdl_delta,
                                )
                                promoted = decision.promoted
                                reason = decision.reason
                                if decision.promoted:
                                    current_graph = cg
                                    current_metrics = cm
                                    current_mdl = cand_mdl
                                    promotions += 1
        except EvalLeakError as exc:
            status = "eval_leak"
            error_msg = f"{type(exc).__name__}:{exc}"
            reason = error_msg
            prompt = REDACTED_EVAL_LEAK_MARKER
            if raw_response is not None:
                raw_response = REDACTED_EVAL_LEAK_MARKER
            raise
        finally:
            record: dict[str, Any] = {
                "call_index": outer_calls_used,
                "timestamp_utc": ts_utc,
                "graph_id": current_graph.graph_id,
                "version": current_graph.version,
                "prompt": prompt,
                "raw_response": (
                    raw_response
                    if isinstance(
                        raw_response, (str, int, float, bool, list, dict, type(None))
                    )
                    else repr(raw_response)
                ),
                "status": status,
                "error": error_msg,
                "consecutive_failures": consecutive_failures,
                "promoted": promoted,
                "reason": reason,
                "candidate_score": candidate_score,
                "candidate_mdl": candidate_mdl,
                "validation_errors": validation_errors,
                "meta_visited_nodes": meta_visited_nodes,
                "meta_hops": meta_hops,
                "meta_violation": meta_violation,
                "selected_parent_graph_id": selected_parent_graph_id,
                "ops_summary": ops_summary,
                "m5_decision": m5_decision,
            }
            _append_prompt_log(log_path, record)
            history.append(record)

        if consecutive_failures >= config.max_consecutive_failures:
            circuit_breaker_tripped = True
            stopped_reason = "circuit_breaker_tripped"
            break

    return EvolveResult(
        best_graph=current_graph,
        best_score=current_metrics.score,
        best_mdl=current_mdl,
        initial_score=initial_score,
        initial_mdl=initial_mdl,
        outer_calls_used=outer_calls_used,
        promotions=promotions,
        stopped_reason=stopped_reason,
        circuit_breaker_tripped=circuit_breaker_tripped,
        prompt_log_path=str(log_path),
        history=history,
    )
