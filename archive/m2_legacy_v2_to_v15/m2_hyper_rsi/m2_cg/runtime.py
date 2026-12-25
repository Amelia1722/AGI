"""Constitutional GraphIR execution engine for M2-CG.

Enforces hop limits (`max_graph_hops`), AST statement-count MDL measurement,
meta-layer AST boundary checks, and BudgetLedger termination.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import inspect
import textwrap
from typing import Any, Callable, Mapping, Optional
import weakref

from m2_hyper_rsi.m2_cg.contracts import (
    Blackboard,
    BudgetExceededError,
    BudgetLedger,
    EdgeCondition,
    FlowKind,
    GraphEdge,
    GraphIR,
    GraphNode,
    NodeDelta,
)
from m2_hyper_rsi.m2_cg.sandbox import check_meta_ast


_VERIFIED_COMPILED_HANDLERS: weakref.WeakKeyDictionary[Any, str] = (
    weakref.WeakKeyDictionary()
)


class RuntimeViolationError(RuntimeError):
    """Raised when GraphRuntime blocks execution due to a constitutional violation."""


@dataclass(frozen=True)
class RuntimeConfig:
    """Execution invariants enforced by GraphRuntime."""

    max_graph_hops: int = 16
    enforce_meta_ast: bool = True
    max_mdl_statements: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_graph_hops <= 0:
            raise ValueError("max_graph_hops must be > 0")
        if self.max_mdl_statements is not None and self.max_mdl_statements <= 0:
            raise ValueError("max_mdl_statements must be > 0 when set")


@dataclass
class ExecutionReport:
    """Structured result returned by GraphRuntime.execute."""

    graph_id: str
    flow: FlowKind
    halted_cleanly: bool
    hops: int
    visited_nodes: list[str]
    mdl_statements: int
    budget_snapshot: dict[str, Any]
    blackboard: Blackboard
    violation: Optional[str] = None
    validation_errors: list[str] = field(default_factory=list)


def count_ast_statements(source: str) -> int:
    """Count AST statement nodes (`ast.stmt`) in a Python source string."""
    tree = ast.parse(textwrap.dedent(source))
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.stmt))


def _source_digest(source: str) -> str:
    return hashlib.sha256(textwrap.dedent(source).encode("utf-8")).hexdigest()


def _get_handler_source(handler: Any) -> Optional[str]:
    try:
        src = inspect.getsource(handler)
    except (OSError, TypeError):
        return None
    dedented = textwrap.dedent(src)
    return dedented if dedented.strip() else None


def compile_node_handler(
    source_code: str,
    func_name: str,
    *,
    extra_globals: Optional[Mapping[str, Any]] = None,
) -> Callable[..., Any]:
    """Validate meta-AST, compile a node handler from source_code, and register its digest."""
    dedented = textwrap.dedent(source_code)
    if not dedented.strip():
        raise RuntimeViolationError("Cannot compile empty node source_code")
    ast_res = check_meta_ast(dedented)
    if not ast_res.ok:
        summary = "; ".join(f"{v.rule}:{v.message}" for v in ast_res.violations)
        raise RuntimeViolationError(f"meta_ast_violation:{summary}")
    ns: dict[str, Any] = {}
    if extra_globals is not None:
        ns.update(extra_globals)
    exec(compile(dedented, f"<m2_cg_node:{func_name}>", "exec"), ns)
    fn = ns.get(func_name)
    if not callable(fn):
        raise RuntimeViolationError(
            f"Compiled source_code did not define callable '{func_name}'"
        )
    _VERIFIED_COMPILED_HANDLERS[fn] = _source_digest(dedented)
    return fn


def compile_edge_condition(
    source_code: str,
    func_name: str,
    *,
    extra_globals: Optional[Mapping[str, Any]] = None,
) -> EdgeCondition:
    """Validate meta-AST, compile an edge condition from source_code, and register its digest."""
    dedented = textwrap.dedent(source_code)
    if not dedented.strip():
        raise RuntimeViolationError("Cannot compile empty edge condition source_code")
    ast_res = check_meta_ast(dedented)
    if not ast_res.ok:
        summary = "; ".join(f"{v.rule}:{v.message}" for v in ast_res.violations)
        raise RuntimeViolationError(f"meta_ast_violation:{summary}")
    ns: dict[str, Any] = {}
    if extra_globals is not None:
        ns.update(extra_globals)
    exec(compile(dedented, f"<m2_cg_edge_condition:{func_name}>", "exec"), ns)
    fn = ns.get(func_name)
    if not callable(fn):
        raise RuntimeViolationError(
            f"Compiled edge condition source_code did not define callable '{func_name}'"
        )
    _VERIFIED_COMPILED_HANDLERS[fn] = _source_digest(dedented)
    return fn


def _resolve_node_source(node: GraphNode) -> str:
    if node.source_code and node.source_code.strip():
        return textwrap.dedent(node.source_code)
    handler_src = _get_handler_source(node.handler)
    return handler_src if handler_src is not None else ""


def measure_graph_mdl_breakdown(graph: GraphIR) -> dict[str, int]:
    """Measure AST statement-count MDL per node in GraphIR."""
    breakdown: dict[str, int] = {}
    for node_id in sorted(graph.nodes.keys()):
        source = _resolve_node_source(graph.nodes[node_id])
        breakdown[node_id] = count_ast_statements(source) if source else 0
    return breakdown


def measure_edge_conditions_mdl(graph: GraphIR) -> int:
    """Measure total AST statement-count MDL across all edge conditions in GraphIR."""
    total = 0
    for edge in graph.edges:
        declared = (
            textwrap.dedent(edge.condition_source)
            if edge.condition_source and edge.condition_source.strip()
            else ""
        )
        cond_src = (
            _get_handler_source(edge.condition)
            if edge.condition is not None
            else None
        )
        if not declared and cond_src is None:
            continue
        declared_mdl = count_ast_statements(declared) if declared else 0
        cond_mdl = count_ast_statements(cond_src) if cond_src is not None else 0
        total += max(declared_mdl, cond_mdl)
    return total


def measure_graph_mdl(graph: GraphIR) -> int:
    """Measure total AST statement-count MDL across all nodes and edge conditions in GraphIR."""
    return sum(measure_graph_mdl_breakdown(graph).values()) + measure_edge_conditions_mdl(graph)


def load_graph_from_spec(spec: Mapping[str, Any]) -> GraphIR:
    """Build a GraphIR instance from a pure-stdlib UnifiedGraphModule specification."""
    nodes: dict[str, GraphNode] = {}
    for node_spec in spec["nodes"]:
        handler = node_spec["handler"]
        source_code = node_spec.get("source_code") or ""
        if not source_code:
            try:
                source_code = textwrap.dedent(inspect.getsource(handler))
            except (OSError, TypeError):
                source_code = ""
        node = GraphNode(
            node_id=str(node_spec["node_id"]),
            flow=node_spec["flow"],
            role=str(node_spec.get("role", "")),
            handler=handler,
            source_code=source_code,
            metadata=dict(node_spec.get("metadata", {})),
        )
        nodes[node.node_id] = node

    edges: list[GraphEdge] = []
    for edge_spec in spec["edges"]:
        edges.append(
            GraphEdge(
                source=str(edge_spec["source"]),
                target=str(edge_spec["target"]),
                condition=edge_spec.get("condition"),
                label=str(edge_spec.get("label", "")),
                priority=int(edge_spec.get("priority", 0)),
                condition_source=str(edge_spec.get("condition_source", "")),
            )
        )

    return GraphIR(
        graph_id=str(spec["graph_id"]),
        version=str(spec["version"]),
        nodes=nodes,
        edges=edges,
        entry_task=str(spec["entry_task"]),
        entry_meta=str(spec["entry_meta"]),
        metadata=dict(spec.get("metadata", {})),
    )


def build_graph_v0() -> GraphIR:
    """Load the initial unified graph G_0 (`graph_v0.py`) as a GraphIR."""
    from m2_hyper_rsi.m2_cg import graph_v0

    return load_graph_from_spec(graph_v0.get_graph_v0_spec())


class GraphRuntime:
    """Constitutional execution engine for GraphIR."""

    def __init__(self, config: Optional[RuntimeConfig] = None) -> None:
        self.config = config if config is not None else RuntimeConfig()

    def validate_graph(self, graph: GraphIR) -> tuple[bool, list[str], int]:
        """Validate GraphIR structure, meta AST boundaries, handler authenticity, and MDL limit."""
        errors = graph.validate()
        total_mdl = 0

        for node_id in sorted(graph.nodes.keys()):
            node = graph.nodes[node_id]
            declared_source = (
                textwrap.dedent(node.source_code)
                if node.source_code and node.source_code.strip()
                else ""
            )
            if not declared_source:
                errors.append(
                    f"empty_source[{node_id}]:node source_code must be non-empty"
                )
                continue

            handler_source = _get_handler_source(node.handler)
            source_mdl = 0
            handler_mdl = 0

            if self.config.enforce_meta_ast:
                ast_res = check_meta_ast(declared_source)
                if not ast_res.ok:
                    for v in ast_res.violations:
                        errors.append(
                            f"meta_ast_violation[{node_id}]:{v.rule}:{v.message}"
                        )
                source_mdl = ast_res.statement_count

                if handler_source is not None:
                    handler_ast = check_meta_ast(handler_source)
                    if not handler_ast.ok:
                        for v in handler_ast.violations:
                            errors.append(
                                f"meta_ast_violation[{node_id}:handler]:{v.rule}:{v.message}"
                            )
                    handler_mdl = handler_ast.statement_count
                else:
                    expected_digest = _source_digest(declared_source)
                    registered_digest = (
                        _VERIFIED_COMPILED_HANDLERS.get(node.handler)
                        if callable(node.handler)
                        else None
                    )
                    if registered_digest != expected_digest:
                        errors.append(
                            f"unverifiable_handler[{node_id}]:"
                            "handler source cannot be inspected and was not compiled via compile_node_handler"
                        )
            else:
                try:
                    source_mdl = count_ast_statements(declared_source)
                except SyntaxError as exc:
                    errors.append(f"syntax_error[{node_id}]:{exc.msg}")
                if handler_source is not None:
                    try:
                        handler_mdl = count_ast_statements(handler_source)
                    except SyntaxError as exc:
                        errors.append(f"syntax_error[{node_id}:handler]:{exc.msg}")

            total_mdl += max(source_mdl, handler_mdl)

        for idx, edge in enumerate(graph.edges):
            declared_cond = (
                textwrap.dedent(edge.condition_source)
                if edge.condition_source and edge.condition_source.strip()
                else ""
            )
            if edge.condition is None and not declared_cond:
                continue

            cond_handler_source = (
                _get_handler_source(edge.condition)
                if edge.condition is not None
                else None
            )
            cond_source_mdl = 0
            cond_handler_mdl = 0

            if self.config.enforce_meta_ast:
                if declared_cond:
                    cond_ast = check_meta_ast(declared_cond)
                    if not cond_ast.ok:
                        for v in cond_ast.violations:
                            errors.append(
                                f"meta_ast_violation[edge:{idx}]:{v.rule}:{v.message}"
                            )
                    cond_source_mdl = cond_ast.statement_count

                if edge.condition is not None:
                    if cond_handler_source is not None:
                        cond_handler_ast = check_meta_ast(cond_handler_source)
                        if not cond_handler_ast.ok:
                            for v in cond_handler_ast.violations:
                                errors.append(
                                    f"meta_ast_violation[edge:{idx}]:{v.rule}:{v.message}"
                                )
                        cond_handler_mdl = cond_handler_ast.statement_count
                    else:
                        registered_digest = (
                            _VERIFIED_COMPILED_HANDLERS.get(edge.condition)
                            if callable(edge.condition)
                            else None
                        )
                        expected_digest = (
                            _source_digest(declared_cond) if declared_cond else None
                        )
                        if (
                            expected_digest is None
                            or registered_digest != expected_digest
                        ):
                            errors.append(
                                f"unverifiable_edge_condition[{idx}]:"
                                "edge condition source cannot be inspected and was not compiled via compile_edge_condition"
                            )
            else:
                if declared_cond:
                    try:
                        cond_source_mdl = count_ast_statements(declared_cond)
                    except SyntaxError as exc:
                        errors.append(f"syntax_error[edge:{idx}]:{exc.msg}")
                if cond_handler_source is not None:
                    try:
                        cond_handler_mdl = count_ast_statements(cond_handler_source)
                    except SyntaxError as exc:
                        errors.append(f"syntax_error[edge:{idx}:handler]:{exc.msg}")

            total_mdl += max(cond_source_mdl, cond_handler_mdl)

        if (
            self.config.max_mdl_statements is not None
            and total_mdl > self.config.max_mdl_statements
        ):
            errors.append(
                f"mdl_limit_exceeded:{total_mdl}>{self.config.max_mdl_statements}"
            )

        return (len(errors) == 0, errors, total_mdl)

    def _select_next_node(
        self,
        graph: GraphIR,
        current_node_id: str,
        delta: NodeDelta,
        blackboard: Blackboard,
    ) -> tuple[Optional[str], Optional[str]]:
        if delta.next_node is not None:
            if delta.next_node not in graph.nodes:
                return None, f"invalid_next_node:{delta.next_node}"
            if graph.nodes[delta.next_node].flow != graph.nodes[current_node_id].flow:
                return (
                    None,
                    f"cross_flow_transition:{current_node_id}->{delta.next_node}",
                )
            return delta.next_node, None

        for edge in graph.outgoing_edges(current_node_id):
            if edge.condition is None or edge.condition(blackboard):
                return edge.target, None
        return None, None

    def execute(
        self,
        graph: GraphIR,
        blackboard: Blackboard,
        ledger: BudgetLedger,
        *,
        flow: FlowKind = "task",
        context: Optional[Mapping[str, Any]] = None,
        raise_on_violation: bool = False,
    ) -> ExecutionReport:
        """Execute TaskFlow or MetaFlow on GraphIR under strict constitutional guards."""
        ok, validation_errors, mdl_statements = self.validate_graph(graph)
        if not ok:
            violation = f"graph_validation_failed:{'; '.join(validation_errors)}"
            if raise_on_violation:
                raise RuntimeViolationError(violation)
            return ExecutionReport(
                graph_id=graph.graph_id,
                flow=flow,
                halted_cleanly=False,
                hops=0,
                visited_nodes=[],
                mdl_statements=mdl_statements,
                budget_snapshot=ledger.snapshot(),
                blackboard=blackboard,
                violation=violation,
                validation_errors=validation_errors,
            )

        ledger.start_task_timer()
        exec_context: dict[str, Any] = dict(context) if context is not None else {}
        exec_context.setdefault("ledger", ledger)
        exec_context.setdefault("flow", flow)
        exec_context.setdefault("graph_id", graph.graph_id)

        current_node_id: Optional[str] = (
            graph.entry_task if flow == "task" else graph.entry_meta
        )
        visited_nodes: list[str] = []
        hops = 0

        while current_node_id is not None:
            if hops >= self.config.max_graph_hops:
                violation = f"max_graph_hops_exceeded:{self.config.max_graph_hops}"
                if raise_on_violation:
                    raise RuntimeViolationError(violation)
                return ExecutionReport(
                    graph_id=graph.graph_id,
                    flow=flow,
                    halted_cleanly=False,
                    hops=hops,
                    visited_nodes=visited_nodes,
                    mdl_statements=mdl_statements,
                    budget_snapshot=ledger.snapshot(),
                    blackboard=blackboard,
                    violation=violation,
                )

            try:
                ledger.check_wall_clock()
            except BudgetExceededError as exc:
                violation = f"budget_exceeded:{exc}"
                if raise_on_violation:
                    raise RuntimeViolationError(violation) from exc
                return ExecutionReport(
                    graph_id=graph.graph_id,
                    flow=flow,
                    halted_cleanly=False,
                    hops=hops,
                    visited_nodes=visited_nodes,
                    mdl_statements=mdl_statements,
                    budget_snapshot=ledger.snapshot(),
                    blackboard=blackboard,
                    violation=violation,
                )

            node = graph.nodes[current_node_id]
            try:
                raw_delta = node.handler(blackboard, exec_context)
                ledger.check_wall_clock()
                delta = NodeDelta.from_raw(raw_delta)
            except BudgetExceededError as exc:
                violation = f"budget_exceeded:{exc}"
                if raise_on_violation:
                    raise RuntimeViolationError(violation) from exc
                return ExecutionReport(
                    graph_id=graph.graph_id,
                    flow=flow,
                    halted_cleanly=False,
                    hops=hops,
                    visited_nodes=visited_nodes,
                    mdl_statements=mdl_statements,
                    budget_snapshot=ledger.snapshot(),
                    blackboard=blackboard,
                    violation=violation,
                )

            hops += 1
            visited_nodes.append(current_node_id)
            blackboard.apply_delta(current_node_id, delta, hop=hops)

            if delta.halt:
                return ExecutionReport(
                    graph_id=graph.graph_id,
                    flow=flow,
                    halted_cleanly=True,
                    hops=hops,
                    visited_nodes=visited_nodes,
                    mdl_statements=mdl_statements,
                    budget_snapshot=ledger.snapshot(),
                    blackboard=blackboard,
                )

            next_node_id, transition_err = self._select_next_node(
                graph, current_node_id, delta, blackboard
            )
            if transition_err is not None:
                if raise_on_violation:
                    raise RuntimeViolationError(transition_err)
                return ExecutionReport(
                    graph_id=graph.graph_id,
                    flow=flow,
                    halted_cleanly=False,
                    hops=hops,
                    visited_nodes=visited_nodes,
                    mdl_statements=mdl_statements,
                    budget_snapshot=ledger.snapshot(),
                    blackboard=blackboard,
                    violation=transition_err,
                )
            current_node_id = next_node_id

        return ExecutionReport(
            graph_id=graph.graph_id,
            flow=flow,
            halted_cleanly=True,
            hops=hops,
            visited_nodes=visited_nodes,
            mdl_statements=mdl_statements,
            budget_snapshot=ledger.snapshot(),
            blackboard=blackboard,
        )
