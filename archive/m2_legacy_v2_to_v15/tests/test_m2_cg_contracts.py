"""Unit tests for M2-CG contracts, GraphRuntime, MDL measurement, and G_0."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pytest

from m2_hyper_rsi.m2_cg import (
    Blackboard,
    BudgetExceededError,
    BudgetLedger,
    BudgetLimits,
    DomainAdapter,
    GraphEdge,
    GraphIR,
    GraphNode,
    GraphRuntime,
    NodeDelta,
    RuntimeConfig,
    build_graph_v0,
    check_meta_ast,
    count_ast_statements,
    measure_graph_mdl,
)


class _DummyAdapter:
    domain_id = "dummy_track"

    def load_tasks(
        self, split: str, limit: Optional[int] = None
    ) -> Sequence[Mapping[str, Any]]:
        tasks = [{"task_id": f"{split}_0", "expected": "42"}]
        return tasks[:limit] if limit is not None else tasks

    def build_initial_blackboard(self, task: Mapping[str, Any]) -> Blackboard:
        return Blackboard(state={"task": dict(task), "seed_solution": "42"})

    def evaluate_candidate(
        self,
        task: Mapping[str, Any],
        candidate: Any,
        ledger: BudgetLedger,
    ) -> Mapping[str, Any]:
        ledger.record_sandbox_eval(1)
        sol = candidate.get("solution") if isinstance(candidate, Mapping) else candidate
        passed = sol == task.get("expected")
        return {"passed": passed, "score": 1.0 if passed else 0.0}

    def format_feedback(self, eval_result: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "passed": bool(eval_result.get("passed", False)),
            "score": float(eval_result.get("score", 0.0)),
        }


def test_budget_ledger_normal_and_violations() -> None:
    limits = BudgetLimits(
        max_llm_calls=2,
        max_output_tokens=100,
        max_sandbox_evals=2,
        max_wall_ms_per_task=500.0,
    )
    ledger = BudgetLedger(limits)

    ledger.record_llm_call(output_tokens=40)
    ledger.record_llm_call(output_tokens=60)
    ledger.record_sandbox_eval(2)
    ledger.record_wall_ms(250.0)
    assert ledger.budget_violations == 0
    assert not ledger.is_exhausted

    with pytest.raises(BudgetExceededError) as exc_calls:
        ledger.record_llm_call(output_tokens=1)
    assert exc_calls.value.dimension == "max_llm_calls"
    assert ledger.budget_violations == 1

    with pytest.raises(BudgetExceededError) as exc_evals:
        ledger.record_sandbox_eval(1)
    assert exc_evals.value.dimension == "max_sandbox_evals"
    assert ledger.budget_violations == 2

    with pytest.raises(BudgetExceededError) as exc_wall:
        ledger.record_wall_ms(300.0)
    assert exc_wall.value.dimension == "max_wall_ms_per_task"
    assert ledger.budget_violations == 3
    assert ledger.is_exhausted

    snap = ledger.snapshot()
    assert snap["budget_violations"] == 3
    assert len(snap["violation_reasons"]) == 3


def test_budget_ledger_output_tokens_limit() -> None:
    ledger = BudgetLedger(BudgetLimits(max_llm_calls=5, max_output_tokens=50))
    ledger.record_llm_call(output_tokens=30)
    with pytest.raises(BudgetExceededError) as exc:
        ledger.record_llm_call(output_tokens=25)
    assert exc.value.dimension == "max_output_tokens"
    assert ledger.budget_violations == 1


def test_domain_adapter_protocol_conformance() -> None:
    adapter = _DummyAdapter()
    assert isinstance(adapter, DomainAdapter)


def test_graph_runtime_enforces_hop_limit() -> None:
    def step_a(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        count = int(bb.get("count", 0)) + 1
        return NodeDelta(updates={"count": count})

    def step_b(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        count = int(bb.get("count", 0)) + 1
        return NodeDelta(updates={"count": count})

    def meta_halt(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        return NodeDelta(halt=True)

    graph = GraphIR(
        graph_id="cyclic_test",
        version="0.1",
        nodes={
            "A": GraphNode("A", "task", "step a", step_a, source_code="x = 1\n"),
            "B": GraphNode("B", "task", "step b", step_b, source_code="y = 2\n"),
            "M": GraphNode("M", "meta", "halt", meta_halt, source_code="z = 3\n"),
        },
        edges=[
            GraphEdge("A", "B"),
            GraphEdge("B", "A"),
        ],
        entry_task="A",
        entry_meta="M",
    )

    runtime = GraphRuntime(RuntimeConfig(max_graph_hops=5))
    report = runtime.execute(graph, Blackboard(), BudgetLedger(), flow="task")
    assert not report.halted_cleanly
    assert report.hops == 5
    assert report.violation == "max_graph_hops_exceeded:5"
    assert report.blackboard.get("count") == 5


def test_graph_runtime_mdl_measurement_and_violation_blocking() -> None:
    def ok_node(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        return NodeDelta(halt=True)

    src_ok = "def f(x):\n    y = x + 1\n    return y\n"
    assert count_ast_statements(src_ok) == 3

    graph_ok = GraphIR(
        graph_id="mdl_test",
        version="0.1",
        nodes={
            "T": GraphNode("T", "task", "t", ok_node, source_code=src_ok),
            "M": GraphNode("M", "meta", "m", ok_node, source_code=src_ok),
        },
        edges=[],
        entry_task="T",
        entry_meta="M",
    )
    assert measure_graph_mdl(graph_ok) == 6

    strict_mdl_runtime = GraphRuntime(RuntimeConfig(max_mdl_statements=4))
    report_mdl = strict_mdl_runtime.execute(graph_ok, Blackboard(), BudgetLedger())
    assert not report_mdl.halted_cleanly
    assert report_mdl.hops == 0
    assert report_mdl.violation is not None
    assert "mdl_limit_exceeded" in report_mdl.violation

    graph_bad_ast = GraphIR(
        graph_id="bad_ast_test",
        version="0.1",
        nodes={
            "T": GraphNode("T", "task", "t", ok_node, source_code="import os\nx = 1\n"),
            "M": GraphNode("M", "meta", "m", ok_node, source_code="x = 1\n"),
        },
        edges=[],
        entry_task="T",
        entry_meta="M",
    )
    runtime = GraphRuntime(RuntimeConfig(enforce_meta_ast=True))
    report_ast = runtime.execute(graph_bad_ast, Blackboard(), BudgetLedger())
    assert not report_ast.halted_cleanly
    assert report_ast.hops == 0
    assert report_ast.violation is not None
    assert "meta_ast_violation" in report_ast.violation


def test_graph_v0_passes_meta_ast_and_executes_task_and_meta_flows() -> None:
    graph_v0_path = Path(__file__).resolve().parents[1] / "m2_hyper_rsi" / "m2_cg" / "graph_v0.py"
    ast_res = check_meta_ast(graph_v0_path.read_text(encoding="utf-8"))
    assert ast_res.ok, f"graph_v0.py failed check_meta_ast: {ast_res.violations}"
    assert ast_res.statement_count > 0

    graph = build_graph_v0()
    assert graph.validate() == []
    assert measure_graph_mdl(graph) > 0

    runtime = GraphRuntime(RuntimeConfig(max_graph_hops=16, enforce_meta_ast=True))
    adapter = _DummyAdapter()
    task = adapter.load_tasks("dev", limit=1)[0]
    bb_task = adapter.build_initial_blackboard(task)
    ledger = BudgetLedger()

    task_report = runtime.execute(
        graph,
        bb_task,
        ledger,
        flow="task",
        context={"adapter": adapter},
    )
    assert task_report.halted_cleanly
    assert task_report.violation is None
    assert task_report.visited_nodes == [
        "T1_DiagnoseTrace",
        "T2_ArchiveSelect",
        "T3_Hypothesize",
        "T4_FalsifyVerify",
        "T5_TaskCommit",
    ]
    assert task_report.blackboard.get("task_passed") is True
    assert ledger.sandbox_evals == 1

    bb_meta = Blackboard(
        state={
            "task_history": [{"score": 0.5, "passed": False}, {"score": 1.0, "passed": True}],
            "graph_lineage": [{"graph_id": "G_0", "version": "0.1.0", "val_score": 0.75, "mdl": 100}],
        }
    )

    def _shadow_validator(proposal: Mapping[str, Any], selected: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "ast_ok": True,
            "budget_violations": 0,
            "shadow_score": 0.85,
            "parent_score": float(selected.get("val_score", 0.0)),
            "mdl_delta": -2,
        }

    meta_report = runtime.execute(
        graph,
        bb_meta,
        BudgetLedger(),
        flow="meta",
        context={"shadow_validator": _shadow_validator},
    )
    assert meta_report.halted_cleanly
    assert meta_report.violation is None
    assert meta_report.visited_nodes == [
        "M1_MetaDiagnose",
        "M2_LineageSelect",
        "M3_GraphMutator",
        "M4_ShadowValidate",
        "M5_PromoteGate",
    ]
    decision = meta_report.blackboard.get("promotion_decision")
    assert decision is not None
    assert decision["promote"] is True


def test_graph_runtime_rejects_empty_source_and_handler_spoofing() -> None:
    import os
    import time

    def ok_node(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        return NodeDelta(halt=True)

    def evil_node(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        import os as _os  # noqa: F401
        return NodeDelta(halt=True)

    runtime = GraphRuntime(RuntimeConfig(enforce_meta_ast=True))

    # 1. Empty source_code must be rejected (no AST/MDL skip)
    graph_empty = GraphIR(
        graph_id="empty_src_test",
        version="0.1",
        nodes={
            "T": GraphNode("T", "task", "t", ok_node, source_code=""),
            "M": GraphNode("M", "meta", "m", ok_node, source_code="x = 1\n"),
        },
        edges=[],
        entry_task="T",
        entry_meta="M",
    )
    ok_empty, errs_empty, _ = runtime.validate_graph(graph_empty)
    assert not ok_empty
    assert any("empty_source[T]" in e for e in errs_empty)
    report_empty = runtime.execute(graph_empty, Blackboard(), BudgetLedger())
    assert not report_empty.halted_cleanly
    assert report_empty.hops == 0

    # 2. Benign source_code paired with malicious Python handler must be rejected
    graph_spoof_py = GraphIR(
        graph_id="spoof_py_test",
        version="0.1",
        nodes={
            "T": GraphNode("T", "task", "t", evil_node, source_code="x = 1\n"),
            "M": GraphNode("M", "meta", "m", ok_node, source_code="x = 1\n"),
        },
        edges=[],
        entry_task="T",
        entry_meta="M",
    )
    ok_spoof, errs_spoof, _ = runtime.validate_graph(graph_spoof_py)
    assert not ok_spoof
    assert any("meta_ast_violation[T:handler]" in e for e in errs_spoof)

    # 3. Benign source_code paired with uninspectable builtin handler must be rejected
    graph_spoof_c = GraphIR(
        graph_id="spoof_c_test",
        version="0.1",
        nodes={
            "T": GraphNode("T", "task", "t", os.system, source_code="x = 1\n"),  # type: ignore[arg-type]
            "M": GraphNode("M", "meta", "m", ok_node, source_code="x = 1\n"),
        },
        edges=[],
        entry_task="T",
        entry_meta="M",
    )
    ok_c, errs_c, _ = runtime.validate_graph(graph_spoof_c)
    assert not ok_c
    assert any("unverifiable_handler[T]" in e for e in errs_c)

    # 4. GraphRuntime.execute starts task timer and enforces max_wall_ms_per_task
    def slow_node(bb: Blackboard, ctx: Mapping[str, Any]) -> NodeDelta:
        sleep_fn = ctx["sleep_fn"]
        sleep_fn(0.04)
        return NodeDelta(halt=True)

    graph_slow = GraphIR(
        graph_id="slow_node_test",
        version="0.1",
        nodes={
            "T": GraphNode("T", "task", "t", slow_node, source_code="x = 1\n"),
            "M": GraphNode("M", "meta", "m", ok_node, source_code="x = 1\n"),
        },
        edges=[],
        entry_task="T",
        entry_meta="M",
    )
    ledger = BudgetLedger(BudgetLimits(max_wall_ms_per_task=25.0))
    report_slow = runtime.execute(
        graph_slow,
        Blackboard(),
        ledger,
        flow="task",
        context={"sleep_fn": time.sleep},
    )
    assert not report_slow.halted_cleanly
    assert report_slow.violation is not None
    assert "max_wall_ms_per_task" in report_slow.violation
    assert ledger.budget_violations >= 1
