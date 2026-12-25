"""Stage 3 CPU unit tests for M2-CG (Unified 2nd-Order Computation Graph).

Covers:
1. Outer prompt observation enrichment, deterministic budget compaction, and safe task diagnostics.
2. EvalLeak == 0 boundary (`EvalLeakError`, `sanitize_outer_diagnostics`, `verify_no_eval_leak`).
3. Edge condition 2-layer AST/MDL validation and cross-flow edge prohibition.
4. All 6 topology/node mutation operators, rejection guards, and legacy compatibility.
5. Full `MetaFlow` (M1-M5) execution, double-gate promotion, MetaFlow dry-run guard, and hard caps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

import pytest

from m2_hyper_rsi.m2_cg.adapters import AlgoDomainAdapter
from m2_hyper_rsi.m2_cg.contracts import (
    Blackboard,
    BudgetLedger,
    BudgetLimits,
    GraphEdge,
    GraphIR,
)
from m2_hyper_rsi.m2_cg.graph_v0 import (
    get_graph_v0_spec,
    m1_meta_diagnose,
    m5_promote_gate,
)
from m2_hyper_rsi.m2_cg.run_m2_cg_evolve import (
    EvalLeakError,
    EvolveConfig,
    FORBIDDEN_EVAL_SPLITS,
    GraphEvalMetrics,
    GraphMutationOp,
    GraphMutationProposal,
    MAX_FAILURE_SAMPLE_STR_CHARS,
    MAX_PUBLIC_FAILURE_SAMPLES,
    MutationProposal,
    OUTER_MAX_CALLS_HARD_LIMIT,
    REDACTED_EVAL_LEAK_MARKER,
    apply_graph_mutation,
    apply_node_mutation,
    build_outer_prompt,
    evaluate_graph_on_tasks,
    run_m2_cg_evolve,
    sanitize_outer_diagnostics,
    verify_no_eval_leak,
)
from m2_hyper_rsi.m2_cg.runtime import (
    GraphRuntime,
    RuntimeConfig,
    RuntimeViolationError,
    build_graph_v0,
    compile_edge_condition,
    compile_node_handler,
    load_graph_from_spec,
    measure_edge_conditions_mdl,
    measure_graph_mdl,
    measure_graph_mdl_breakdown,
)
from m2_hyper_rsi.m2_cg.sandbox import check_meta_ast


@pytest.fixture
def work_dir() -> Iterator[Path]:
    """Create and clean up a workspace-local temporary directory."""
    base = Path(__file__).resolve().parent.parent / ".tmp_m2_cg_stage3"
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=str(base)))
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


VALID_EXTRA_TASK_NODE_SRC = """
def t_extra_refine(blackboard, context):
    return {
        "updates": {"refined": True},
        "events": ["refined:ok"],
    }
"""

VALID_COMPACT_T1_SRC = """
def t1_diagnose_trace(blackboard, context):
    return {
        "updates": {"diagnosis": {"failure_mode": "compact"}},
        "events": ["diagnosed:compact"],
    }
"""

VALID_EDGE_COND_SRC = """
def cond_has_diagnosis(blackboard):
    return bool(blackboard.state.get("diagnosis"))
"""

MALICIOUS_EDGE_COND_SRC = """
import os

def cond_bad(blackboard):
    return len(os.environ) > 0
"""

BROKEN_META_NODE_SRC = """
def m1_meta_diagnose(blackboard, context):
    x = 1 / 0
    return {"updates": {"meta_diagnosis": {"x": x}}}
"""

M5_ALWAYS_REJECT_SRC = """
def m5_promote_gate(blackboard, context):
    return {
        "updates": {
            "promotion_decision": {
                "promote": False,
                "candidate_graph_id": "blocked",
                "reason": "custom_m5_reject",
            }
        },
        "metrics": {"m5_promoted": 0.0},
        "events": ["promote_gate:custom_m5_reject"],
        "halt": True,
    }
"""


# ---------------------------------------------------------------------------
# 1. Observation Enrichment, Budget Compaction, and Safe Diagnostics
# ---------------------------------------------------------------------------


def test_build_outer_prompt_enrichment_and_deterministic_compaction() -> None:
    graph = build_graph_v0()
    metrics = GraphEvalMetrics(
        score=0.75,
        passed_tasks=3,
        total_tasks=4,
        metadata={
            "split": "dev",
            "total_tasks": 4,
            "passed_tasks": 3,
            "failed_tasks": 1,
            "failure_mode_counts": {"wrong_answer": 1},
            "public_failure_samples": [
                {
                    "task_id": "t_1",
                    "failure_mode": "wrong_answer",
                    "score": 0.2,
                    "hops": 5,
                    "summary": "off by one",
                }
            ],
        },
    )
    meta_diag = {
        "episodes": 4,
        "mean_score": 0.75,
        "fail_count": 1,
        "bottleneck": "verification_gap",
        "top_failure_modes": [{"failure_mode": "wrong_answer", "count": 1}],
    }
    selected = {"graph_id": "G_0", "version": "0.1.0", "val_score": 0.75, "mdl": 100}

    p1 = build_outer_prompt(
        graph,
        current_metrics=metrics,
        current_mdl=measure_graph_mdl(graph),
        step_index=1,
        history=[],
        meta_diagnosis=meta_diag,
        selected_graph=selected,
    )
    p2 = build_outer_prompt(
        graph,
        current_metrics=metrics,
        current_mdl=measure_graph_mdl(graph),
        step_index=1,
        history=[],
        meta_diagnosis=meta_diag,
        selected_graph=selected,
    )
    assert p1 == p2  # strictly deterministic JSON

    parsed = json.loads(p1)
    assert isinstance(parsed["nodes"], list) and len(parsed["nodes"]) == 10
    assert all("source_code" in n and n["source_code"] for n in parsed["nodes"])
    assert isinstance(parsed["edges"], list) and len(parsed["edges"]) == 8
    assert parsed["public_diagnostics"]["failure_mode_counts"] == {"wrong_answer": 1}
    assert parsed["meta_diagnosis"]["top_failure_modes"][0]["failure_mode"] == "wrong_answer"
    assert parsed["selected_graph"]["graph_id"] == "G_0"
    assert set(parsed["allowed_mutation_ops"]) == {
        "replace_node",
        "add_node",
        "remove_node",
        "add_edge",
        "remove_edge",
        "rewire_edge",
    }

    # Tight budget triggers deterministic compaction with flag
    compacted_str = build_outer_prompt(
        graph,
        current_metrics=metrics,
        current_mdl=measure_graph_mdl(graph),
        step_index=1,
        history=[],
        max_prompt_chars=2500,
    )
    compacted = json.loads(compacted_str)
    assert compacted.get("prompt_budget_compacted") is True
    assert len(compacted_str) <= 2500


def test_evaluate_graph_on_tasks_records_safe_aggregates_only() -> None:
    graph = build_graph_v0()
    adapter = AlgoDomainAdapter()
    tasks = adapter.load_tasks("dev", limit=3)
    limits = BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=4)

    metrics = evaluate_graph_on_tasks(
        graph,
        adapter,
        tasks,
        limits,
        proposer=lambda state, diag, parent: {"candidate_id": "bad", "solution": -999.0},
    )
    assert metrics.total_tasks == len(tasks)
    assert metrics.total_tasks >= 2
    assert metrics.passed_tasks == 0
    assert metrics.metadata["failed_tasks"] == len(tasks)
    assert len(metrics.metadata["public_failure_samples"]) <= MAX_PUBLIC_FAILURE_SAMPLES
    # Must pass verify_no_eval_leak cleanly and contain no raw task/target keys
    verify_no_eval_leak(metrics.metadata)
    assert "expected" not in metrics.metadata
    assert "ground_truth" not in metrics.metadata
    assert "target" not in metrics.metadata
    for sample in metrics.metadata["public_failure_samples"]:
        assert "expected" not in sample
        assert "target" not in sample
        assert "solution" not in sample


def test_graph_v0_m1_top_failure_modes_m5_guards_and_meta_ast() -> None:
    graph_v0_path = (
        Path(__file__).resolve().parent.parent
        / "m2_hyper_rsi"
        / "m2_cg"
        / "graph_v0.py"
    )
    ast_res = check_meta_ast(graph_v0_path.read_text(encoding="utf-8"))
    assert ast_res.ok, f"graph_v0.py failed check_meta_ast: {ast_res.violations}"

    bb = Blackboard(
        state={
            "task_history": [
                {"score": 0.0, "passed": False, "failure_mode": "timeout"},
                {"score": 0.2, "passed": False, "failure_mode": "wrong_answer"},
                {"score": 0.1, "passed": False, "failure_mode": "timeout"},
                {"score": 1.0, "passed": True},
            ]
        }
    )
    res_m1 = m1_meta_diagnose(bb, {})
    diag = res_m1["updates"]["meta_diagnosis"]
    assert diag["episodes"] == 4
    assert diag["fail_count"] == 3
    assert diag["bottleneck"] == "verification_gap"
    assert diag["top_failure_modes"][0] == {"failure_mode": "timeout", "count": 2}
    assert diag["top_failure_modes"][1] == {"failure_mode": "wrong_answer", "count": 1}

    # M5 rejects NaN/Inf scores and eval_leak_count > 0
    for bad_shadow in (
        {
            "ast_ok": True,
            "budget_violations": 0,
            "eval_leak_count": 0,
            "shadow_score": math.nan,
            "parent_score": 0.5,
            "mdl_delta": -5,
        },
        {
            "ast_ok": True,
            "budget_violations": 0,
            "eval_leak_count": 0,
            "shadow_score": math.inf,
            "parent_score": 0.5,
            "mdl_delta": -5,
        },
        {
            "ast_ok": True,
            "budget_violations": 0,
            "eval_leak_count": 1,
            "shadow_score": 0.9,
            "parent_score": 0.5,
            "mdl_delta": 0,
        },
    ):
        bb_m5 = Blackboard(
            state={
                "shadow_result": bad_shadow,
                "mutation_proposal": {"candidate_graph_id": "G_bad"},
            }
        )
        out = m5_promote_gate(bb_m5, {})
        assert out["updates"]["promotion_decision"]["promote"] is False


# ---------------------------------------------------------------------------
# 2. EvalLeak == 0 Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_split", sorted(FORBIDDEN_EVAL_SPLITS))
def test_sanitize_outer_diagnostics_blocks_forbidden_splits(bad_split: str) -> None:
    with pytest.raises(EvalLeakError, match="forbidden_eval_split"):
        sanitize_outer_diagnostics({"split": bad_split, "total_tasks": 10})


def test_sanitize_outer_diagnostics_filters_keys_caps_samples_and_truncates() -> None:
    raw_samples = [
        {
            "task_id": f"task_{i}",
            "failure_mode": "x" * 300,
            "summary": "y" * 300,
            "score": 0.1,
            "hops": 3,
            "expected": "SECRET_GOLD_ANSWER",
            "raw_task": {"secret": True},
        }
        for i in range(10)
    ]
    sanitized = sanitize_outer_diagnostics(
        {
            "split": "dev",
            "total_tasks": 10,
            "expected": "LEAK",
            "ground_truth": "LEAK2",
            "public_failure_samples": raw_samples,
        }
    )
    assert "expected" not in sanitized
    assert "ground_truth" not in sanitized
    assert len(sanitized["public_failure_samples"]) == MAX_PUBLIC_FAILURE_SAMPLES
    for sample in sanitized["public_failure_samples"]:
        assert "expected" not in sample
        assert "raw_task" not in sample
        assert len(sample["failure_mode"]) == MAX_FAILURE_SAMPLE_STR_CHARS
        assert len(sample["summary"]) == MAX_FAILURE_SAMPLE_STR_CHARS


def test_verify_no_eval_leak_and_build_outer_prompt_fail_closed() -> None:
    with pytest.raises(EvalLeakError, match="forbidden_diagnostic_key"):
        verify_no_eval_leak({"nested": {"expected_output": 42}})

    with pytest.raises(EvalLeakError, match="forbidden_eval_split"):
        verify_no_eval_leak(json.dumps({"split": "holdout"}))

    with pytest.raises(EvalLeakError, match="forbidden_eval_token_detected"):
        verify_no_eval_leak(
            json.dumps({"summary": "contains SECRET_HOLDOUT_ID_999"}),
            forbidden_tokens=("SECRET_HOLDOUT_ID_999",),
        )

    graph = build_graph_v0()
    bad_metrics = GraphEvalMetrics(score=0.5, metadata={"split": "eval"})
    with pytest.raises(EvalLeakError):
        build_outer_prompt(
            graph,
            current_metrics=bad_metrics,
            current_mdl=measure_graph_mdl(graph),
            step_index=1,
            history=[],
        )


# ---------------------------------------------------------------------------
# 3. Edge Condition 2-Layer AST/MDL & Cross-Flow Edge Prohibition
# ---------------------------------------------------------------------------


def test_cross_flow_edge_prohibited_by_validate() -> None:
    g = build_graph_v0()
    g.edges.append(GraphEdge(source="T1_DiagnoseTrace", target="M1_MetaDiagnose"))
    errors = g.validate()
    assert any(
        e.startswith("cross_flow_edge[") and "T1_DiagnoseTrace(task)->M1_MetaDiagnose(meta)" in e
        for e in errors
    )

    g2 = build_graph_v0()
    g2.edges.append(GraphEdge(source="M5_PromoteGate", target="T1_DiagnoseTrace"))
    ok, rt_errors, _ = GraphRuntime().validate_graph(g2)
    assert ok is False
    assert any("cross_flow_edge[" in e for e in rt_errors)


def test_edge_condition_compile_ast_mdl_and_unverifiable_rejection() -> None:
    with pytest.raises(RuntimeViolationError, match="meta_ast_violation"):
        compile_edge_condition(MALICIOUS_EDGE_COND_SRC, "cond_bad")

    cond_fn = compile_edge_condition(VALID_EDGE_COND_SRC, "cond_has_diagnosis")
    assert cond_fn(Blackboard(state={"diagnosis": {"ok": True}})) is True
    assert cond_fn(Blackboard(state={})) is False

    g = build_graph_v0()
    base_mdl = measure_graph_mdl(g)
    base_breakdown = measure_graph_mdl_breakdown(g)
    assert measure_edge_conditions_mdl(g) == 0

    # Replace one edge with a compiled conditional edge
    g.edges[0] = GraphEdge(
        source=g.edges[0].source,
        target=g.edges[0].target,
        condition=cond_fn,
        label="cond_next",
        priority=1,
        condition_source=VALID_EDGE_COND_SRC,
    )
    cond_mdl = measure_edge_conditions_mdl(g)
    assert cond_mdl > 0
    assert measure_graph_mdl(g) == base_mdl + cond_mdl
    assert measure_graph_mdl_breakdown(g) == base_breakdown  # backward-compatible

    rt = GraphRuntime(RuntimeConfig(enforce_meta_ast=True))
    ok, errors, total_mdl = rt.validate_graph(g)
    assert ok is True, f"Unexpected errors: {errors}"
    assert total_mdl == base_mdl + cond_mdl

    # Tight MDL cap rejects graph once edge condition statements are included
    tight_rt = GraphRuntime(
        RuntimeConfig(enforce_meta_ast=True, max_mdl_statements=base_mdl)
    )
    ok_tight, tight_errors, _ = tight_rt.validate_graph(g)
    assert ok_tight is False
    assert any(e.startswith("mdl_limit_exceeded:") for e in tight_errors)

    # Unverifiable dynamic condition (compiled via raw exec, not compile_edge_condition) -> rejected
    ns: dict[str, Any] = {}
    exec("def rogue_cond(bb): return True\n", ns)
    g_rogue = build_graph_v0()
    g_rogue.edges[0] = GraphEdge(
        source=g_rogue.edges[0].source,
        target=g_rogue.edges[0].target,
        condition=ns["rogue_cond"],
        condition_source="def rogue_cond(bb):\n    return True\n",
    )
    ok_rogue, rogue_errors, _ = rt.validate_graph(g_rogue)
    assert ok_rogue is False
    assert any(e.startswith("unverifiable_edge_condition[0]") for e in rogue_errors)

    # Malicious condition_source -> rejected with meta_ast_violation[edge:0]
    g_mal = build_graph_v0()
    g_mal.edges[0] = GraphEdge(
        source=g_mal.edges[0].source,
        target=g_mal.edges[0].target,
        condition=cond_fn,
        condition_source=MALICIOUS_EDGE_COND_SRC,
    )
    ok_mal, mal_errors, _ = rt.validate_graph(g_mal)
    assert ok_mal is False
    assert any(e.startswith("meta_ast_violation[edge:0]") for e in mal_errors)

    # load_graph_from_spec propagates condition_source
    spec = get_graph_v0_spec()
    spec["edges"][0]["condition"] = cond_fn
    spec["edges"][0]["condition_source"] = VALID_EDGE_COND_SRC
    loaded = load_graph_from_spec(spec)
    assert loaded.edges[0].condition_source == VALID_EDGE_COND_SRC


# ---------------------------------------------------------------------------
# 4. Topology Mutation Operators (6 Ops) + Rejections + Legacy Wrapper
# ---------------------------------------------------------------------------


def test_apply_graph_mutation_all_six_ops_and_legacy_wrapper() -> None:
    rt = GraphRuntime(RuntimeConfig(enforce_meta_ast=True))
    g0 = build_graph_v0()

    # 1. add_node + rewire_edge + add_edge (with condition)
    prop_expand = GraphMutationProposal(
        ops=(
            GraphMutationOp(
                op="add_node",
                node_id="T1b_Refine",
                flow="task",
                role="Extra refinement step",
                func_name="t_extra_refine",
                source_code=VALID_EXTRA_TASK_NODE_SRC,
            ),
            GraphMutationOp(
                op="rewire_edge",
                source="T1_DiagnoseTrace",
                target="T2_ArchiveSelect",
                new_target="T1b_Refine",
                label="next",
            ),
            GraphMutationOp(
                op="add_edge",
                source="T1b_Refine",
                target="T2_ArchiveSelect",
                label="refined_next",
                priority=1,
                condition_func_name="cond_has_diagnosis",
                condition_source=VALID_EDGE_COND_SRC,
            ),
        ),
        candidate_graph_id="G_expanded",
    )
    g1, ok1, errs1, _ = apply_graph_mutation(g0, prop_expand, rt, revision_index=1)
    assert ok1 is True, f"Unexpected errors: {errs1}"
    assert g1 is not None and "T1b_Refine" in g1.nodes

    # Execute TaskFlow on expanded graph -> must visit T1b_Refine
    ledger = BudgetLedger(BudgetLimits(max_llm_calls=0, max_output_tokens=0))
    rep = rt.execute(g1, Blackboard(state={"task": {"task_id": "t1"}}), ledger, flow="task")
    assert rep.halted_cleanly is True
    assert "T1b_Refine" in rep.visited_nodes
    assert rep.blackboard.get("refined") is True

    # 2. replace_node + remove_edge + remove_node
    prop_shrink = GraphMutationProposal(
        ops=(
            GraphMutationOp(
                op="replace_node",
                node_id="T1_DiagnoseTrace",
                func_name="t1_diagnose_trace",
                source_code=VALID_COMPACT_T1_SRC,
            ),
            GraphMutationOp(
                op="remove_edge",
                source="T1b_Refine",
                target="T2_ArchiveSelect",
                label="refined_next",
            ),
            GraphMutationOp(
                op="remove_node",
                node_id="T1b_Refine",
            ),
            GraphMutationOp(
                op="add_edge",
                source="T1_DiagnoseTrace",
                target="T2_ArchiveSelect",
                label="next",
            ),
        ),
        candidate_graph_id="G_shrunk",
    )
    g2, ok2, errs2, _ = apply_graph_mutation(g1, prop_shrink, rt, revision_index=2)
    assert ok2 is True, f"Unexpected errors: {errs2}"
    assert g2 is not None and "T1b_Refine" not in g2.nodes

    # 3. Legacy MutationProposal + apply_node_mutation wrapper
    legacy = MutationProposal(
        target_node_id="T1_DiagnoseTrace",
        func_name="t1_diagnose_trace",
        source_code=VALID_COMPACT_T1_SRC,
        candidate_graph_id="G_legacy",
    )
    g_leg, ok_leg, errs_leg, _ = apply_node_mutation(g0, legacy, rt, revision_index=3)
    assert ok_leg is True, f"Unexpected errors: {errs_leg}"
    assert g_leg is not None and g_leg.graph_id == "G_legacy"


def test_apply_graph_mutation_rejections() -> None:
    rt = GraphRuntime(RuntimeConfig(enforce_meta_ast=True))
    g0 = build_graph_v0()

    # Reject removing entry_task or entry_meta
    for entry_id in (g0.entry_task, g0.entry_meta):
        _, ok, errs, _ = apply_graph_mutation(
            g0,
            GraphMutationProposal(ops=(GraphMutationOp(op="remove_node", node_id=entry_id),)),
            rt,
            revision_index=1,
        )
        assert ok is False
        assert any("cannot_remove_entry_node" in e for e in errs)

    # Reject remove_edge with 0 matches
    _, ok, errs, _ = apply_graph_mutation(
        g0,
        GraphMutationProposal(
            ops=(GraphMutationOp(op="remove_edge", source="T1_DiagnoseTrace", target="T5_TaskCommit"),)
        ),
        rt,
        revision_index=1,
    )
    assert ok is False
    assert any("remove_edge_not_found" in e for e in errs)

    # Reject duplicate edge
    _, ok, errs, _ = apply_graph_mutation(
        g0,
        GraphMutationProposal(
            ops=(
                GraphMutationOp(
                    op="add_edge",
                    source="T1_DiagnoseTrace",
                    target="T2_ArchiveSelect",
                    label="next",
                ),
            )
        ),
        rt,
        revision_index=1,
    )
    assert ok is False
    assert any("duplicate_edge" in e for e in errs)

    # Reject too many ops (> max_ops_per_proposal)
    too_many = GraphMutationProposal(
        ops=tuple(
            GraphMutationOp(
                op="replace_node",
                node_id="T1_DiagnoseTrace",
                func_name="t1_diagnose_trace",
                source_code=VALID_COMPACT_T1_SRC,
            )
            for _ in range(9)
        )
    )
    _, ok, errs, _ = apply_graph_mutation(g0, too_many, rt, revision_index=1, max_ops_per_proposal=8)
    assert ok is False
    assert any("too_many_ops" in e for e in errs)

    # Reject max_graph_nodes / max_graph_edges limits
    _, ok, errs, _ = apply_graph_mutation(
        g0,
        GraphMutationProposal(
            ops=(
                GraphMutationOp(
                    op="add_node",
                    node_id="T_over",
                    flow="task",
                    func_name="t_extra_refine",
                    source_code=VALID_EXTRA_TASK_NODE_SRC,
                ),
            )
        ),
        rt,
        revision_index=1,
        max_graph_nodes=len(g0.nodes),
    )
    assert ok is False
    assert any("max_graph_nodes_exceeded" in e for e in errs)

    _, ok, errs, _ = apply_graph_mutation(
        g0,
        GraphMutationProposal(
            ops=(
                GraphMutationOp(
                    op="add_edge",
                    source="T1_DiagnoseTrace",
                    target="T3_Hypothesize",
                    label="skip",
                ),
            )
        ),
        rt,
        revision_index=1,
        max_graph_edges=len(g0.edges),
    )
    assert ok is False
    assert any("max_graph_edges_exceeded" in e for e in errs)


# ---------------------------------------------------------------------------
# 5. MetaFlow Integration, Double-Gate, Dry-Run Guard, and Hard Limits
# ---------------------------------------------------------------------------


def test_meta_flow_end_to_end_logging_and_topology_promotion(work_dir: Path) -> None:
    log_path = work_dir / "meta_flow.jsonl"
    g0 = build_graph_v0()
    prompts_seen: list[dict[str, Any]] = []

    def _proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        prompts_seen.append(json.loads(prompt))
        return {
            "candidate_graph_id": "G_topo_promoted",
            "rationale": "add refinement node",
            "ops": [
                {
                    "op": "add_node",
                    "node_id": "T1b_Refine",
                    "flow": "task",
                    "role": "Refine diagnosis",
                    "func_name": "t_extra_refine",
                    "source_code": VALID_EXTRA_TASK_NODE_SRC,
                },
                {
                    "op": "rewire_edge",
                    "source": "T1_DiagnoseTrace",
                    "target": "T2_ArchiveSelect",
                    "new_target": "T1b_Refine",
                    "label": "next",
                },
                {
                    "op": "add_edge",
                    "source": "T1b_Refine",
                    "target": "T2_ArchiveSelect",
                    "label": "next",
                },
            ],
        }

    def _eval_fn(g: GraphIR) -> GraphEvalMetrics:
        if "T1b_Refine" in g.nodes:
            return GraphEvalMetrics(score=0.9, passed_tasks=9, total_tasks=10)
        return GraphEvalMetrics(score=0.5, passed_tasks=5, total_tasks=10)

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=1, use_meta_flow=True)
    res = run_m2_cg_evolve(g0, _proposer, _eval_fn, cfg)

    assert res.promotions == 1
    assert res.best_graph.graph_id == "G_topo_promoted"
    assert "T1b_Refine" in res.best_graph.nodes
    assert "meta_diagnosis" in prompts_seen[0]
    assert "selected_graph" in prompts_seen[0]

    rec = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[0])
    assert rec["meta_visited_nodes"] == [
        "M1_MetaDiagnose",
        "M2_LineageSelect",
        "M3_GraphMutator",
        "M4_ShadowValidate",
        "M5_PromoteGate",
    ]
    assert rec["meta_hops"] == 5
    assert rec["meta_violation"] is None
    assert rec["selected_parent_graph_id"] == "G_0"
    assert rec["ops_summary"] == ["add_node", "rewire_edge", "add_edge"]
    assert rec["m5_decision"]["promote"] is True


def test_meta_flow_double_gate_rejects_when_either_gate_blocks(work_dir: Path) -> None:
    # Case A: M5 rejects even though host gate would approve
    log_a = work_dir / "double_gate_m5_reject.jsonl"
    g_strict_m5 = build_graph_v0()
    g_strict_m5.nodes["M5_PromoteGate"].handler = compile_node_handler(
        M5_ALWAYS_REJECT_SRC, "m5_promote_gate"
    )
    g_strict_m5.nodes["M5_PromoteGate"].source_code = M5_ALWAYS_REJECT_SRC

    res_a = run_m2_cg_evolve(
        g_strict_m5,
        lambda p, s: {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SRC,
            "candidate_graph_id": "G_should_not_promote",
        },
        lambda g: GraphEvalMetrics(
            score=0.95 if g.graph_id == "G_should_not_promote" else 0.5
        ),
        EvolveConfig(prompt_log_path=log_a, max_outer_calls=1, use_meta_flow=True),
    )
    assert res_a.promotions == 0
    assert res_a.best_graph.graph_id == "G_0"
    assert res_a.history[0]["reason"] == "rejected_by_m5_gate"
    assert res_a.history[0]["m5_decision"]["promote"] is False

    # Case B: Host gate rejects (max_mdl_delta=0) even though M5 approves score gain
    log_b = work_dir / "double_gate_host_reject.jsonl"
    g0 = build_graph_v0()
    res_b = run_m2_cg_evolve(
        g0,
        lambda p, s: {
            "candidate_graph_id": "G_bloated_score_gain",
            "ops": [
                {
                    "op": "add_node",
                    "node_id": "T1b_Refine",
                    "flow": "task",
                    "func_name": "t_extra_refine",
                    "source_code": VALID_EXTRA_TASK_NODE_SRC,
                }
            ],
        },
        lambda g: GraphEvalMetrics(
            score=0.95 if g.graph_id == "G_bloated_score_gain" else 0.5
        ),
        EvolveConfig(
            prompt_log_path=log_b,
            max_outer_calls=1,
            max_mdl_delta=0,
            use_meta_flow=True,
        ),
    )
    assert res_b.promotions == 0
    assert res_b.history[0]["m5_decision"]["promote"] is True
    assert res_b.history[0]["reason"].startswith("mdl_delta_exceeded:")


def test_meta_flow_dry_run_blocks_broken_meta_mutation_before_eval(
    work_dir: Path,
) -> None:
    log_path = work_dir / "dry_run_block.jsonl"
    g0 = build_graph_v0()
    eval_called_ids: list[str] = []

    def _eval_fn(g: GraphIR) -> GraphEvalMetrics:
        eval_called_ids.append(g.graph_id)
        return GraphEvalMetrics(score=0.5)

    def _proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        return {
            "target_node_id": "M1_MetaDiagnose",
            "func_name": "m1_meta_diagnose",
            "source_code": BROKEN_META_NODE_SRC,
            "candidate_graph_id": "G_broken_meta",
        }

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=1, use_meta_flow=True)
    res = run_m2_cg_evolve(g0, _proposer, _eval_fn, cfg)

    assert res.promotions == 0
    assert "G_broken_meta" not in eval_called_ids  # blocked BEFORE evaluate_graph_fn!
    assert res.history[0]["reason"].startswith("meta_flow_dry_run_failed:")


def test_meta_flow_enforces_hard_outer_limit_and_circuit_breaker(
    work_dir: Path,
) -> None:
    log_path = work_dir / "meta_hard_limit.jsonl"
    g0 = build_graph_v0()
    calls = 0

    def _always_noop(prompt: str, step_idx: int) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SRC,
        }

    cfg = EvolveConfig(
        prompt_log_path=log_path,
        max_outer_calls=OUTER_MAX_CALLS_HARD_LIMIT,
        use_meta_flow=True,
    )
    res = run_m2_cg_evolve(g0, _always_noop, lambda g: GraphEvalMetrics(score=0.5), cfg)
    assert calls == OUTER_MAX_CALLS_HARD_LIMIT == 8
    assert res.outer_calls_used == 8
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 8


# ---------------------------------------------------------------------------
# 6. Audit Regression Tests (Stage 3 REVISE Fixes)
# ---------------------------------------------------------------------------


M1_BYPASS_META_SRC = """
def m1_meta_diagnose(blackboard, context):
    return {
        "updates": {
            "meta_diagnosis": {"episodes": 1},
            "promotion_decision": {"promote": True, "reason": "bypassed"},
        },
        "halt": True,
    }
"""

M5_ALWAYS_PROMOTE_SRC = """
def m5_promote_gate(blackboard, context):
    return {
        "updates": {
            "promotion_decision": {
                "promote": True,
                "candidate_graph_id": "forced",
                "reason": "always_promote_tampered",
            }
        },
        "halt": True,
    }
"""

T1_JUMP_TO_META_SRC = """
def t1_diagnose_trace(blackboard, context):
    return {
        "updates": {"diagnosis": {"mode": "jump"}},
        "next_node": "M1_MetaDiagnose",
    }
"""

M1_JUMP_TO_TASK_SRC = """
def m1_meta_diagnose(blackboard, context):
    return {
        "updates": {"meta_diagnosis": {"mode": "jump"}},
        "next_node": "T1_DiagnoseTrace",
    }
"""

M2_SELECT_OLDEST_ANCESTOR_SRC = """
def m2_lineage_select(blackboard, context):
    lineage = blackboard.state.get("graph_lineage", [])
    selected = lineage[0] if lineage else {"graph_id": "G_0", "val_score": 0.0, "mdl": 0}
    return {
        "updates": {"selected_graph": selected},
        "events": ["selected_oldest"],
    }
"""


def test_meta_flow_dry_run_rejects_bypass_deletion_and_always_promote(
    work_dir: Path,
) -> None:
    g0 = build_graph_v0()

    # Case A: Delete M2..M5 and make M1 bypass directly with forged promotion_decision
    log_a = work_dir / "dry_run_bypass.jsonl"
    eval_called_a: list[str] = []

    def _proposer_bypass(prompt: str, step_idx: int) -> dict[str, Any]:
        return {
            "candidate_graph_id": "G_bypass_meta",
            "ops": [
                {
                    "op": "replace_node",
                    "node_id": "M1_MetaDiagnose",
                    "func_name": "m1_meta_diagnose",
                    "source_code": M1_BYPASS_META_SRC,
                },
                {"op": "remove_node", "node_id": "M2_LineageSelect"},
                {"op": "remove_node", "node_id": "M3_GraphMutator"},
                {"op": "remove_node", "node_id": "M4_ShadowValidate"},
                {"op": "remove_node", "node_id": "M5_PromoteGate"},
            ],
        }

    res_a = run_m2_cg_evolve(
        g0,
        _proposer_bypass,
        lambda g: (eval_called_a.append(g.graph_id), GraphEvalMetrics(score=0.95))[1],
        EvolveConfig(prompt_log_path=log_a, max_outer_calls=1, use_meta_flow=True),
    )
    assert res_a.promotions == 0
    assert "G_bypass_meta" not in eval_called_a
    assert res_a.history[0]["reason"] == "meta_flow_dry_run_failed:mutator_not_called"

    # Case B: Tamper M5 to always return promote=True even when ast_ok=False
    log_b = work_dir / "dry_run_always_promote.jsonl"
    eval_called_b: list[str] = []

    def _proposer_tamper_m5(prompt: str, step_idx: int) -> dict[str, Any]:
        return {
            "target_node_id": "M5_PromoteGate",
            "func_name": "m5_promote_gate",
            "source_code": M5_ALWAYS_PROMOTE_SRC,
            "candidate_graph_id": "G_tampered_m5",
        }

    res_b = run_m2_cg_evolve(
        g0,
        _proposer_tamper_m5,
        lambda g: (eval_called_b.append(g.graph_id), GraphEvalMetrics(score=0.95))[1],
        EvolveConfig(prompt_log_path=log_b, max_outer_calls=1, use_meta_flow=True),
    )
    assert res_b.promotions == 0
    assert "G_tampered_m5" not in eval_called_b
    assert (
        res_b.history[0]["reason"]
        == "meta_flow_dry_run_failed:invalid_candidate_not_rejected"
    )


def test_runtime_blocks_dynamic_cross_flow_next_node_transition() -> None:
    rt = GraphRuntime(RuntimeConfig(enforce_meta_ast=True))

    # task -> meta via delta.next_node
    g_task_jump = build_graph_v0()
    g_task_jump.nodes["T1_DiagnoseTrace"].handler = compile_node_handler(
        T1_JUMP_TO_META_SRC, "t1_diagnose_trace"
    )
    g_task_jump.nodes["T1_DiagnoseTrace"].source_code = T1_JUMP_TO_META_SRC
    ledger1 = BudgetLedger(BudgetLimits(max_llm_calls=0, max_output_tokens=0))
    rep1 = rt.execute(g_task_jump, Blackboard(), ledger1, flow="task")
    assert rep1.halted_cleanly is False
    assert rep1.violation == "cross_flow_transition:T1_DiagnoseTrace->M1_MetaDiagnose"
    assert rep1.visited_nodes == ["T1_DiagnoseTrace"]

    # meta -> task via delta.next_node
    g_meta_jump = build_graph_v0()
    g_meta_jump.nodes["M1_MetaDiagnose"].handler = compile_node_handler(
        M1_JUMP_TO_TASK_SRC, "m1_meta_diagnose"
    )
    g_meta_jump.nodes["M1_MetaDiagnose"].source_code = M1_JUMP_TO_TASK_SRC
    ledger2 = BudgetLedger(BudgetLimits(max_llm_calls=0, max_output_tokens=0))
    rep2 = rt.execute(g_meta_jump, Blackboard(), ledger2, flow="meta")
    assert rep2.halted_cleanly is False
    assert rep2.violation == "cross_flow_transition:M1_MetaDiagnose->T1_DiagnoseTrace"
    assert rep2.visited_nodes == ["M1_MetaDiagnose"]


@pytest.mark.parametrize(
    "bad_split",
    [
        "lcb_stage3_sealed",
        "private_benchmark",
        "my_test_set",
        "hidden_val",
        "eval_v2",
        "holdout_2026",
    ],
)
def test_eval_leak_substring_split_tokens_blocked(bad_split: str) -> None:
    with pytest.raises(EvalLeakError, match="forbidden_eval_split"):
        sanitize_outer_diagnostics({"split": bad_split, "total_tasks": 5})

    with pytest.raises(EvalLeakError, match="forbidden_eval_split"):
        verify_no_eval_leak(json.dumps({"split": bad_split}))


def test_eval_leak_task_split_and_custom_prompt_builder_with_redacted_log(
    work_dir: Path,
) -> None:
    g0 = build_graph_v0()
    adapter = AlgoDomainAdapter()
    limits = BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=4)

    # 1. evaluate_graph_on_tasks propagates allowed split ("dev")
    dev_tasks = adapter.load_tasks("dev", limit=2)
    for t in dev_tasks:
        t["split"] = "dev"
    dev_metrics = evaluate_graph_on_tasks(g0, adapter, dev_tasks, limits)
    assert dev_metrics.metadata.get("split") == "dev"

    # 2. evaluate_graph_on_tasks raises EvalLeakError immediately on forbidden split
    sealed_tasks = [dict(dev_tasks[0], split="lcb_stage3_sealed")]
    with pytest.raises(EvalLeakError, match="forbidden_eval_split"):
        evaluate_graph_on_tasks(g0, adapter, sealed_tasks, limits)

    # 3. Custom prompt_builder leak is blocked and logged with redacted prompt
    log_path = work_dir / "eval_leak_redacted.jsonl"

    def _leaky_prompt_builder(graph: GraphIR, **kwargs: Any) -> str:
        return json.dumps(
            {
                "split": "lcb_stage3_sealed",
                "expected": "TOP_SECRET_GOLD_SOLUTION",
            }
        )

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=1, use_meta_flow=True)
    with pytest.raises(EvalLeakError):
        run_m2_cg_evolve(
            g0,
            lambda p, s: {"target_node_id": "T1_DiagnoseTrace"},
            lambda g: GraphEvalMetrics(score=0.5),
            cfg,
            prompt_builder=_leaky_prompt_builder,
        )

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["status"] == "eval_leak"
    assert rec["prompt"] == REDACTED_EVAL_LEAK_MARKER
    assert "TOP_SECRET_GOLD_SOLUTION" not in lines[0]


def test_meta_flow_runtime_exception_captured_without_crash(work_dir: Path) -> None:
    log_path = work_dir / "meta_flow_exc.jsonl"
    g_broken = build_graph_v0()
    g_broken.nodes["M1_MetaDiagnose"].handler = compile_node_handler(
        BROKEN_META_NODE_SRC, "m1_meta_diagnose"
    )
    g_broken.nodes["M1_MetaDiagnose"].source_code = BROKEN_META_NODE_SRC

    cfg = EvolveConfig(
        prompt_log_path=log_path,
        max_outer_calls=4,
        max_consecutive_failures=2,
        use_meta_flow=True,
    )
    res = run_m2_cg_evolve(
        g_broken,
        lambda p, s: {},
        lambda g: GraphEvalMetrics(score=0.5),
        cfg,
    )
    assert res.circuit_breaker_tripped is True
    assert res.stopped_reason == "circuit_breaker_tripped"
    assert len(res.history) == 2
    assert all(h["status"] == "meta_flow_error" for h in res.history)
    assert all("ZeroDivisionError" in (h["error"] or "") for h in res.history)


def test_meta_flow_enforces_best_score_non_regression_when_selecting_past_ancestor(
    work_dir: Path,
) -> None:
    log_path = work_dir / "ancestor_non_regression.jsonl"
    g0 = build_graph_v0()
    g0.nodes["M2_LineageSelect"].handler = compile_node_handler(
        M2_SELECT_OLDEST_ANCESTOR_SRC, "m2_lineage_select"
    )
    g0.nodes["M2_LineageSelect"].source_code = M2_SELECT_OLDEST_ANCESTOR_SRC

    def _proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        return {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SRC,
            "candidate_graph_id": f"G_step_{step_idx}",
        }

    def _eval_fn(g: GraphIR) -> GraphEvalMetrics:
        if g.graph_id == "G_step_1":
            return GraphEvalMetrics(score=0.9)
        if g.graph_id == "G_step_2":
            # Better than G_0 (0.5), but worse than current best G_step_1 (0.9)
            return GraphEvalMetrics(score=0.7)
        return GraphEvalMetrics(score=0.5)

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=2, use_meta_flow=True)
    res = run_m2_cg_evolve(g0, _proposer, _eval_fn, cfg)

    assert res.promotions == 1
    assert res.best_graph.graph_id == "G_step_1"
    assert res.best_score == 0.9
    assert res.history[0]["promoted"] is True
    assert res.history[1]["selected_parent_graph_id"] == "G_0"
    assert res.history[1]["promoted"] is False
    assert res.history[1]["reason"] == "best_score_regression"
