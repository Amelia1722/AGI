"""Constitutional contracts for M2-CG (Unified 2nd-Order Computation Graph).

Defines the immutable BudgetLedger, GraphIR primitives, and the DomainAdapter
protocol shared by Track A (non-LLM) and Track B (pure-function code synthesis).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Literal, Mapping, Optional, Protocol, Sequence, runtime_checkable


FlowKind = Literal["task", "meta"]


class BudgetExceededError(RuntimeError):
    """Raised when an immutable BudgetLedger limit is exceeded."""

    def __init__(self, dimension: str, current: float, limit: float) -> None:
        self.dimension = dimension
        self.current = current
        self.limit = limit
        super().__init__(
            f"Budget exceeded on '{dimension}': current={current} > limit={limit}"
        )


@dataclass(frozen=True)
class BudgetLimits:
    """Immutable per-task resource limits enforced by BudgetLedger."""

    max_llm_calls: int = 16
    max_output_tokens: int = 8192
    max_sandbox_evals: int = 32
    max_wall_ms_per_task: float = 30000.0

    def __post_init__(self) -> None:
        if self.max_llm_calls < 0:
            raise ValueError("max_llm_calls must be >= 0")
        if self.max_output_tokens < 0:
            raise ValueError("max_output_tokens must be >= 0")
        if self.max_sandbox_evals < 0:
            raise ValueError("max_sandbox_evals must be >= 0")
        if self.max_wall_ms_per_task <= 0:
            raise ValueError("max_wall_ms_per_task must be > 0")


class BudgetLedger:
    """Immutable-limit budget accounting ledger with strict violation tracking."""

    def __init__(self, limits: Optional[BudgetLimits] = None) -> None:
        self._limits = limits if limits is not None else BudgetLimits()
        self._llm_calls: int = 0
        self._output_tokens: int = 0
        self._sandbox_evals: int = 0
        self._wall_ms: float = 0.0
        self._budget_violations: int = 0
        self._violation_reasons: list[str] = []
        self._timer_start_ns: Optional[int] = None

    @property
    def limits(self) -> BudgetLimits:
        return self._limits

    @property
    def llm_calls(self) -> int:
        return self._llm_calls

    @property
    def output_tokens(self) -> int:
        return self._output_tokens

    @property
    def sandbox_evals(self) -> int:
        return self._sandbox_evals

    @property
    def wall_ms(self) -> float:
        if self._timer_start_ns is not None:
            elapsed = (time.perf_counter_ns() - self._timer_start_ns) / 1_000_000.0
            return max(self._wall_ms, elapsed)
        return self._wall_ms

    @property
    def budget_violations(self) -> int:
        return self._budget_violations

    @property
    def violation_reasons(self) -> tuple[str, ...]:
        return tuple(self._violation_reasons)

    @property
    def is_exhausted(self) -> bool:
        return self._budget_violations > 0

    def start_task_timer(self) -> None:
        """Start monotonic wall-clock tracking for the current task."""
        self._timer_start_ns = time.perf_counter_ns()

    def _record_violation(self, dimension: str, current: float, limit: float) -> None:
        self._budget_violations += 1
        reason = f"{dimension}:{current}>{limit}"
        self._violation_reasons.append(reason)
        raise BudgetExceededError(dimension, current, limit)

    def record_llm_call(self, output_tokens: int = 0) -> None:
        """Record one LLM invocation and its generated output tokens."""
        if output_tokens < 0:
            raise ValueError("output_tokens must be >= 0")
        next_calls = self._llm_calls + 1
        next_tokens = self._output_tokens + output_tokens
        if next_calls > self._limits.max_llm_calls:
            self._record_violation("max_llm_calls", next_calls, self._limits.max_llm_calls)
        if next_tokens > self._limits.max_output_tokens:
            self._record_violation(
                "max_output_tokens", next_tokens, self._limits.max_output_tokens
            )
        self._llm_calls = next_calls
        self._output_tokens = next_tokens

    def record_sandbox_eval(self, count: int = 1) -> None:
        """Record sandbox evaluation count."""
        if count < 0:
            raise ValueError("count must be >= 0")
        next_evals = self._sandbox_evals + count
        if next_evals > self._limits.max_sandbox_evals:
            self._record_violation(
                "max_sandbox_evals", next_evals, self._limits.max_sandbox_evals
            )
        self._sandbox_evals = next_evals

    def record_wall_ms(self, elapsed_ms: float) -> None:
        """Record or update elapsed wall-clock milliseconds for the task."""
        if elapsed_ms < 0:
            raise ValueError("elapsed_ms must be >= 0")
        next_wall = self._wall_ms + elapsed_ms
        if next_wall > self._limits.max_wall_ms_per_task:
            self._wall_ms = next_wall
            self._record_violation(
                "max_wall_ms_per_task", next_wall, self._limits.max_wall_ms_per_task
            )
        self._wall_ms = next_wall

    def check_wall_clock(self) -> None:
        """Verify current monotonic wall-clock time against max_wall_ms_per_task."""
        current = self.wall_ms
        if current > self._limits.max_wall_ms_per_task:
            self._wall_ms = current
            self._record_violation(
                "max_wall_ms_per_task", current, self._limits.max_wall_ms_per_task
            )

    def snapshot(self) -> dict[str, Any]:
        """Return a serializable snapshot of current usage and violations."""
        return {
            "llm_calls": self._llm_calls,
            "output_tokens": self._output_tokens,
            "sandbox_evals": self._sandbox_evals,
            "wall_ms": round(self.wall_ms, 3),
            "budget_violations": self._budget_violations,
            "violation_reasons": list(self._violation_reasons),
            "limits": {
                "max_llm_calls": self._limits.max_llm_calls,
                "max_output_tokens": self._limits.max_output_tokens,
                "max_sandbox_evals": self._limits.max_sandbox_evals,
                "max_wall_ms_per_task": self._limits.max_wall_ms_per_task,
            },
        }


@dataclass
class NodeDelta:
    """Structured state update returned by a GraphNode execution."""

    updates: dict[str, Any] = field(default_factory=dict)
    next_node: Optional[str] = None
    halt: bool = False
    metrics: dict[str, float] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: NodeDelta | Mapping[str, Any]) -> NodeDelta:
        """Normalize a NodeDelta or plain dict returned by pure-stdlib node handlers."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected NodeDelta or Mapping, got {type(raw).__name__}")
        return cls(
            updates=dict(raw.get("updates", {})),
            next_node=raw.get("next_node"),
            halt=bool(raw.get("halt", False)),
            metrics={str(k): float(v) for k, v in dict(raw.get("metrics", {})).items()},
            events=[str(e) for e in list(raw.get("events", []))],
        )


@dataclass
class Blackboard:
    """Shared mutable state carrier passed across GraphIR hops."""

    state: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def apply_delta(self, node_id: str, delta: NodeDelta, hop: int) -> None:
        if delta.updates:
            self.state.update(delta.updates)
        if delta.metrics:
            self.metrics.update(delta.metrics)
        self.trace.append(
            {
                "hop": hop,
                "node_id": node_id,
                "updated_keys": sorted(delta.updates.keys()),
                "events": list(delta.events),
                "next_node": delta.next_node,
                "halt": delta.halt,
            }
        )

    def clone(self) -> Blackboard:
        return Blackboard(
            state=deepcopy(self.state),
            trace=deepcopy(self.trace),
            metrics=dict(self.metrics),
        )


NodeHandler = Callable[[Blackboard, Mapping[str, Any]], NodeDelta | Mapping[str, Any]]
EdgeCondition = Callable[[Blackboard], bool]


@dataclass
class GraphNode:
    """A node in the unified 2nd-order computation graph."""

    node_id: str
    flow: FlowKind
    role: str
    handler: NodeHandler
    source_code: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    """Directed transition between two nodes in GraphIR."""

    source: str
    target: str
    condition: Optional[EdgeCondition] = None
    label: str = ""
    priority: int = 0
    condition_source: str = ""


@dataclass
class GraphIR:
    """Unified computation graph intermediate representation (TaskFlow + MetaFlow)."""

    graph_id: str
    version: str
    nodes: dict[str, GraphNode]
    edges: list[GraphEdge]
    entry_task: str
    entry_meta: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        """Validate structural integrity of GraphIR; returns a list of errors."""
        errors: list[str] = []
        if not self.graph_id:
            errors.append("graph_id must be non-empty")
        if self.entry_task not in self.nodes:
            errors.append(f"entry_task '{self.entry_task}' not found in nodes")
        elif self.nodes[self.entry_task].flow != "task":
            errors.append(f"entry_task '{self.entry_task}' must have flow='task'")
        if self.entry_meta not in self.nodes:
            errors.append(f"entry_meta '{self.entry_meta}' not found in nodes")
        elif self.nodes[self.entry_meta].flow != "meta":
            errors.append(f"entry_meta '{self.entry_meta}' must have flow='meta'")
        for key, node in self.nodes.items():
            if key != node.node_id:
                errors.append(f"node key '{key}' does not match node_id '{node.node_id}'")
            if not callable(node.handler):
                errors.append(f"node '{key}' handler is not callable")
        for idx, edge in enumerate(self.edges):
            if edge.source not in self.nodes:
                errors.append(f"edge[{idx}] source '{edge.source}' not found in nodes")
            if edge.target not in self.nodes:
                errors.append(f"edge[{idx}] target '{edge.target}' not found in nodes")
            if edge.condition is not None and not callable(edge.condition):
                errors.append(f"edge[{idx}] condition is not callable")
            if edge.source in self.nodes and edge.target in self.nodes:
                src_flow = self.nodes[edge.source].flow
                dst_flow = self.nodes[edge.target].flow
                if src_flow != dst_flow:
                    errors.append(
                        f"cross_flow_edge[{idx}]:{edge.source}({src_flow})->{edge.target}({dst_flow})"
                    )
        return errors

    def outgoing_edges(self, node_id: str) -> list[GraphEdge]:
        """Return outgoing edges from node_id sorted by descending priority."""
        matching = [edge for edge in self.edges if edge.source == node_id]
        matching.sort(key=lambda e: e.priority, reverse=True)
        return matching


@runtime_checkable
class DomainAdapter(Protocol):
    """Common ABI implemented by Track A (non-LLM) and Track B (code synthesis) adapters."""

    domain_id: str

    def load_tasks(
        self, split: str, limit: Optional[int] = None
    ) -> Sequence[Mapping[str, Any]]:
        """Load evaluation or training tasks for a given split."""
        ...

    def build_initial_blackboard(self, task: Mapping[str, Any]) -> Blackboard:
        """Construct the initial Blackboard for a task instance."""
        ...

    def evaluate_candidate(
        self,
        task: Mapping[str, Any],
        candidate: Any,
        ledger: BudgetLedger,
    ) -> Mapping[str, Any]:
        """Evaluate a candidate solution under the immutable BudgetLedger."""
        ...

    def format_feedback(self, eval_result: Mapping[str, Any]) -> Mapping[str, Any]:
        """Convert raw evaluation results into structured diagnostic feedback."""
        ...
