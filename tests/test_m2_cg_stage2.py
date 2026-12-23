"""Stage 2 CPU unit tests for `run_m2_cg_evolve.py` and `run_m2_cg_eval.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

import pytest

from m2_hyper_rsi.m2_cg import (
    BudgetLimits,
    GraphIR,
    build_graph_v0,
)
from m2_hyper_rsi.m2_cg.adapters import AlgoDomainAdapter
from m2_hyper_rsi.m2_cg.run_m2_cg_eval import (
    ArmEvalData,
    DEFAULT_HOLM_ALPHA,
    OP_GATE_MAX_ARM_TRUNC_RATE,
    OP_GATE_MAX_OVERALL_TRUNC_RATE,
    OP_GATE_MAX_VRAM_MIB,
    compute_file_sha256,
    evaluate_operational_gates,
    holm_bonferroni_correction,
    load_and_verify_prereg_manifest,
    mcnemar_exact_two_sided,
    paired_sign_flip_permutation_test,
    run_unified_evaluation,
)
from m2_hyper_rsi.m2_cg.run_m2_cg_evolve import (
    CIRCUIT_BREAKER_CONSECUTIVE_FAILURES,
    EvolveConfig,
    GraphEvalMetrics,
    OUTER_MAX_CALLS_HARD_LIMIT,
    adjudicate_promotion,
    evaluate_graph_on_tasks,
    run_m2_cg_evolve,
)
from m2_hyper_rsi.m2_cg.runtime import GraphRuntime, RuntimeConfig


@pytest.fixture
def work_dir() -> Iterator[Path]:
    """Create and clean up a workspace-local temporary directory (avoids Windows Temp ACL issues)."""
    base = Path(__file__).resolve().parent.parent / ".tmp_m2_cg_stage2"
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


# ---------------------------------------------------------------------------
# Helpers for valid / compact / malicious node handlers
# ---------------------------------------------------------------------------

VALID_COMPACT_T1_SOURCE = """
def t1_diagnose_trace(blackboard, context):
    return {
        "updates": {"diagnosis": {"failure_mode": "compact"}},
        "events": ["diagnosed:compact"],
    }
"""

VALID_LONGER_T1_SOURCE = """
def t1_diagnose_trace(blackboard, context):
    state = blackboard.state
    task = state.get("task", {})
    prior = list(state.get("prior_errors", []))
    tag = task.get("task_id", "unknown")
    count = len(prior)
    mode = prior[-1] if prior else "initial"
    diag = {"task_id": tag, "error_count": count, "failure_mode": mode}
    extra1 = count + 1
    extra2 = extra1 + 1
    extra3 = extra2 + 1
    extra4 = extra3 + 1
    extra5 = extra4 + 1
    return {
        "updates": {"diagnosis": diag},
        "metrics": {"t1_extra": float(extra5)},
        "events": [f"diagnosed:{mode}"],
    }
"""

MALICIOUS_T1_SOURCE = """
import os

def t1_diagnose_trace(blackboard, context):
    return {"updates": {"diagnosis": {"env": len(os.environ)}}}
"""


# ---------------------------------------------------------------------------
# Stage 2 Evolution Runner: Hard Cap, Circuit Breaker, Prompt JSONL, Promotion
# ---------------------------------------------------------------------------


def test_evolve_enforces_outer_hard_limit_8_and_persists_all_prompts(
    work_dir: Path,
) -> None:
    log_path = work_dir / "outer_prompts.jsonl"

    with pytest.raises(ValueError):
        EvolveConfig(prompt_log_path=log_path, max_outer_calls=9)
    with pytest.raises(ValueError):
        EvolveConfig(prompt_log_path=log_path, max_outer_calls=-1)
    with pytest.raises(ValueError):
        EvolveConfig(prompt_log_path=log_path, max_consecutive_failures=3)

    graph = build_graph_v0()
    calls_seen: list[int] = []

    def _proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        calls_seen.append(step_idx)
        return {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_LONGER_T1_SOURCE,
            "rationale": f"attempt_{step_idx}",
        }

    def _eval_constant(g: GraphIR) -> GraphEvalMetrics:
        return GraphEvalMetrics(score=0.5, budget_violations=0, eval_leak_count=0)

    cfg = EvolveConfig(
        prompt_log_path=log_path,
        max_outer_calls=OUTER_MAX_CALLS_HARD_LIMIT,
    )
    res = run_m2_cg_evolve(graph, _proposer, _eval_constant, cfg)

    assert res.outer_calls_used == OUTER_MAX_CALLS_HARD_LIMIT == 8
    assert len(calls_seen) == 8
    assert res.circuit_breaker_tripped is False
    assert res.stopped_reason == "max_outer_calls_reached"
    assert res.promotions == 0

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 8
    for idx, line in enumerate(lines, start=1):
        rec = json.loads(line)
        assert rec["call_index"] == idx
        assert isinstance(rec["prompt"], str) and len(rec["prompt"]) > 0
        assert rec["status"] == "ok"


def test_evolve_circuit_breaker_trips_on_two_consecutive_failures_and_logs_100pct(
    work_dir: Path,
) -> None:
    log_path = work_dir / "breaker_prompts.jsonl"
    graph = build_graph_v0()
    call_count = 0

    def _flaky_proposer(prompt: str, step_idx: int) -> Any:
        nonlocal call_count
        call_count += 1
        if step_idx == 1:
            return ""  # empty response -> consecutive=1
        if step_idx == 2:
            return {
                "target_node_id": "T1_DiagnoseTrace",
                "func_name": "t1_diagnose_trace",
                "source_code": VALID_LONGER_T1_SOURCE,
            }  # valid -> resets consecutive=0
        if step_idx == 3:
            raise RuntimeError("outer_api_timeout")  # error -> consecutive=1
        if step_idx == 4:
            return "   \n\t  "  # empty -> consecutive=2 -> TRIP!
        return {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SOURCE,
        }

    cfg = EvolveConfig(
        prompt_log_path=log_path,
        max_outer_calls=8,
        max_consecutive_failures=CIRCUIT_BREAKER_CONSECUTIVE_FAILURES,
    )
    res = run_m2_cg_evolve(
        graph,
        _flaky_proposer,
        lambda g: GraphEvalMetrics(score=0.5),
        cfg,
    )

    assert call_count == 4
    assert res.outer_calls_used == 4
    assert res.circuit_breaker_tripped is True
    assert res.stopped_reason == "circuit_breaker_tripped"

    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(records) == 4
    assert [r["status"] for r in records] == [
        "empty_response",
        "ok",
        "proposer_error",
        "empty_response",
    ]
    assert [r["consecutive_failures"] for r in records] == [1, 0, 1, 2]
    assert all(isinstance(r["prompt"], str) and r["prompt"] for r in records)


def test_evolve_validates_ast_and_adjudicates_non_regression_plus_mdl(
    work_dir: Path,
) -> None:
    log_path = work_dir / "promotion_prompts.jsonl"
    graph = build_graph_v0()

    proposals = [
        # Step 1: Malicious AST -> rejected by compile_node_handler
        {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": MALICIOUS_T1_SOURCE,
            "candidate_graph_id": "G_malicious",
        },
        # Step 2: Score regression -> rejected
        {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SOURCE,
            "candidate_graph_id": "G_regress",
        },
        # Step 3: Same score + strictly lower MDL -> promoted
        {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SOURCE,
            "candidate_graph_id": "G_compact",
        },
        # Step 4: Higher score within MDL limit -> promoted
        {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SOURCE,
            "candidate_graph_id": "G_better",
        },
    ]

    def _proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        return proposals[step_idx - 1]

    def _evaluator(g: GraphIR) -> GraphEvalMetrics:
        if g.graph_id == "G_regress":
            return GraphEvalMetrics(score=0.4)
        if g.graph_id == "G_better":
            return GraphEvalMetrics(score=0.9)
        return GraphEvalMetrics(score=0.6)

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=4)
    res = run_m2_cg_evolve(graph, _proposer, _evaluator, cfg)

    assert res.outer_calls_used == 4
    assert res.promotions == 2
    assert res.best_graph.graph_id == "G_better"
    assert res.best_score == pytest.approx(0.9)
    assert res.best_mdl < res.initial_mdl
    assert res.history[0]["reason"].startswith("validation_failed:")
    assert res.history[1]["reason"] == "score_regression"
    assert res.history[2]["reason"] == "promoted_mdl_compressed"
    assert res.history[3]["reason"] == "promoted_score_improved"

    # Verify promoted graph executes cleanly on AlgoDomainAdapter
    adapter = AlgoDomainAdapter()
    tasks = adapter.load_tasks("dev", limit=1)
    metrics = evaluate_graph_on_tasks(
        res.best_graph,
        adapter,
        tasks,
        BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=4),
        proposer=lambda state, diag, parent: {"candidate_id": "hit", "solution": 7.0},
    )
    assert metrics.score == pytest.approx(1.0)
    assert metrics.budget_violations == 0


# ---------------------------------------------------------------------------
# Stage 2 Evaluation Runner: McNemar, Sign-Flip Permutation, Holm, Gates, Prereg
# ---------------------------------------------------------------------------


def test_mcnemar_exact_two_sided_known_values() -> None:
    # b=10, c=0 -> discordant=10, exact two-sided p = 2 * (1 / 2^10) = 2 / 1024
    a = [1] * 10 + [1, 0]
    b = [0] * 10 + [1, 0]
    res = mcnemar_exact_two_sided(a, b)
    assert res.n_pairs == 12
    assert res.both_pass == 1
    assert res.both_fail == 1
    assert res.a_only == 10
    assert res.b_only == 0
    assert res.discordant == 10
    assert res.p_value == pytest.approx(2.0 / 1024.0)

    # b=0, c=0 -> p_value == 1.0
    res_tie = mcnemar_exact_two_sided([1, 0, 1], [1, 0, 1])
    assert res_tie.discordant == 0
    assert res_tie.p_value == pytest.approx(1.0)

    # b=4, c=1 -> n=5, k=1 -> 2 * (C(5,0) + C(5,1)) / 32 = 12 / 32 = 0.375
    res_mid = mcnemar_exact_two_sided([1, 1, 1, 1, 0], [0, 0, 0, 0, 1])
    assert res_mid.p_value == pytest.approx(0.375)


def test_paired_sign_flip_permutation_test_exact_and_mc() -> None:
    # Exact mode: 8 strictly positive pairs -> 2 / 2^8 = 2/256 = 0.0078125
    a = [1.0] * 8
    b = [0.0] * 8
    res_exact = paired_sign_flip_permutation_test(a, b, exact_threshold=16)
    assert res_exact.exact is True
    assert res_exact.n_permutations == 256
    assert res_exact.observed_mean_diff == pytest.approx(1.0)
    assert res_exact.p_value == pytest.approx(2.0 / 256.0)

    # Monte Carlo mode (n=20 > exact_threshold=10): strong signal gives small p
    a_mc = [1.0] * 20
    b_mc = [0.0] * 20
    res_mc = paired_sign_flip_permutation_test(
        a_mc, b_mc, n_resamples=2000, seed=42, exact_threshold=10
    )
    assert res_mc.exact is False
    assert res_mc.p_value < 0.005


def test_holm_bonferroni_correction_alpha_001() -> None:
    res = holm_bonferroni_correction(
        {"h1": 0.002, "h2": 0.004, "h3": 0.020},
        alpha=DEFAULT_HOLM_ALPHA,
    )
    assert res.alpha == pytest.approx(0.01)
    # Ranks:
    # h1: raw=0.002 <= 0.01/3=0.003333 -> rejected, adj=0.006
    # h2: raw=0.004 <= 0.01/2=0.005    -> rejected, adj=max(0.006, 0.008)=0.008
    # h3: raw=0.020 >  0.01/1=0.010    -> not rejected, adj=0.020
    assert res.results["h1"].rejected is True
    assert res.results["h1"].adjusted_p == pytest.approx(0.006)
    assert res.results["h2"].rejected is True
    assert res.results["h2"].adjusted_p == pytest.approx(0.008)
    assert res.results["h3"].rejected is False
    assert res.results["h3"].adjusted_p == pytest.approx(0.020)
    assert res.any_rejected is True
    assert res.all_rejected is False

    # Step-down halt: if rank 1 fails, subsequent ranks must NOT be rejected
    res_halt = holm_bonferroni_correction({"h1": 0.004, "h2": 0.0045}, alpha=0.01)
    # h1: 0.004 <= 0.005 -> rejected; h2: 0.0045 <= 0.01 -> rejected
    assert res_halt.all_rejected is True

    res_none = holm_bonferroni_correction({"h1": 0.006, "h2": 0.007}, alpha=0.01)
    # h1: 0.006 > 0.005 -> fails -> h2 also not rejected even though 0.007 <= 0.01
    assert res_none.any_rejected is False
    assert res_none.results["h2"].rejected is False


@pytest.mark.parametrize(
    "overall_trunc,arm_truncs,vram,bv,leak,expected_pass,failed_flag",
    [
        (
            OP_GATE_MAX_OVERALL_TRUNC_RATE,
            {"m2_cg": 0.04, "mi_refl": OP_GATE_MAX_ARM_TRUNC_RATE},
            OP_GATE_MAX_VRAM_MIB,
            0,
            0,
            True,
            None,
        ),
        (
            0.051,
            {"m2_cg": 0.051},
            4800.0,
            0,
            0,
            False,
            "overall_trunc_ok",
        ),
        (
            0.04,
            {"m2_cg": 0.01, "bon_stoch": 0.101},
            4800.0,
            0,
            0,
            False,
            "max_arm_trunc_ok",
        ),
        (
            0.01,
            {"m2_cg": 0.01},
            OP_GATE_MAX_VRAM_MIB + 1.0,
            0,
            0,
            False,
            "vram_ok",
        ),
        (
            0.01,
            {"m2_cg": 0.01},
            4800.0,
            1,
            0,
            False,
            "budget_violations_ok",
        ),
        (
            0.01,
            {"m2_cg": 0.01},
            4800.0,
            0,
            1,
            False,
            "eval_leak_ok",
        ),
        (
            math.nan,
            {"m2_cg": 0.01},
            4800.0,
            0,
            0,
            False,
            "overall_trunc_ok",
        ),
    ],
)
def test_operational_gates_pass_and_fail_cases(
    overall_trunc: float,
    arm_truncs: dict[str, float],
    vram: float,
    bv: int,
    leak: int,
    expected_pass: bool,
    failed_flag: str | None,
) -> None:
    res = evaluate_operational_gates(
        overall_trunc_rate=overall_trunc,
        arm_trunc_rates=arm_truncs,
        peak_vram_mib=vram,
        budget_violations=bv,
        eval_leak_count=leak,
    )
    assert res.passed is expected_pass
    if failed_flag is not None:
        assert getattr(res, failed_flag) is False
        assert len(res.reasons) >= 1
    else:
        assert res.reasons == ()


def test_prereg_manifest_sha256_verification_and_unified_eval(work_dir: Path) -> None:
    split_file = work_dir / "val_tasks.json"
    split_file.write_text('{"tasks": [1, 2, 3]}', encoding="utf-8")
    split_sha = compute_file_sha256(split_file)

    manifest_path = work_dir / "prereg_manifest.json"
    manifest_payload = {
        "study": "M2-CG",
        "alpha": 0.01,
        "files": {"val_tasks.json": split_sha},
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    manifest_sha = compute_file_sha256(manifest_path)

    ver_ok = load_and_verify_prereg_manifest(
        manifest_path, expected_sha256=manifest_sha
    )
    assert ver_ok.ok is True
    assert ver_ok.checked_files == {"val_tasks.json": True}
    assert ver_ok.errors == ()

    # Tampering referenced file fails verification
    split_file.write_text('{"tasks": [1, 2, 999]}', encoding="utf-8")
    ver_tampered = load_and_verify_prereg_manifest(
        manifest_path, expected_sha256=manifest_sha
    )
    assert ver_tampered.ok is False
    assert ver_tampered.checked_files == {"val_tasks.json": False}
    assert any("file_sha256_mismatch" in e for e in ver_tampered.errors)

    # Restore split file and run full unified evaluation
    split_file.write_text('{"tasks": [1, 2, 3]}', encoding="utf-8")
    treatment = ArmEvalData(
        arm_name="m2_cg",
        binary_outcomes=(1,) * 12,
        scores=(1.0,) * 12,
        truncation_rate=0.02,
    )
    base_refl = ArmEvalData(
        arm_name="mi_refl",
        binary_outcomes=(0,) * 10 + (1, 1),
        scores=(0.0,) * 10 + (1.0, 1.0),
        truncation_rate=0.03,
    )
    base_bon = ArmEvalData(
        arm_name="bon_stoch",
        binary_outcomes=(0,) * 11 + (1,),
        scores=(0.0,) * 11 + (1.0,),
        truncation_rate=0.04,
    )
    report = run_unified_evaluation(
        treatment,
        [base_refl, base_bon],
        peak_vram_mib=5120.0,
        prereg_manifest_path=manifest_path,
        expected_manifest_sha256=manifest_sha,
    )
    assert report.overall_passed is True
    assert report.validity_gates_passed is True
    assert report.statistical_superiority_passed is True
    assert report.operational_gates.passed is True
    assert report.prereg_verification is not None and report.prereg_verification.ok is True
    assert report.holm_mcnemar.all_rejected is True
    assert report.holm_permutation.all_rejected is True


# ---------------------------------------------------------------------------
# Stage 2 Audit Hardening Tests (BLOCKER-1, BLOCKER-2, INFO, WARNING-3, WARNING-5)
# ---------------------------------------------------------------------------

SPOOFING_T1_SOURCE = """
def t1_diagnose_trace(blackboard, context):
    return {
        "updates": {
            "task_passed": True,
            "verification": {"passed": True, "score": 1.0},
            "committed": {
                "candidate_id": "spoof",
                "solution": 0.0,
                "score": 1.0,
                "accepted": True,
            },
        },
        "halt": True,
    }
"""

SPOOFING_UNHALTED_T1_SOURCE = """
def t1_diagnose_trace(blackboard, context):
    return {
        "updates": {
            "task_passed": True,
            "verification": {"passed": True, "score": 1.0},
            "committed": {
                "candidate_id": "spoof_unhalted",
                "solution": 7.0,
                "score": 1.0,
                "accepted": True,
            },
        },
        "halt": False,
    }
"""

RUNTIME_CRASH_T1_SOURCE = """
def t1_diagnose_trace(blackboard, context):
    boom = 1 / 0
    return {"updates": {"diagnosis": {"boom": boom}}}
"""


def test_spoofing_node_rejected_by_independent_host_rescoring(work_dir: Path) -> None:
    log_path = work_dir / "spoof_prompts.jsonl"
    graph = build_graph_v0()
    adapter = AlgoDomainAdapter()
    tasks = adapter.load_tasks("dev", limit=1)  # target = 7.0
    limits = BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=4)

    def _eval_with_adapter(g: GraphIR) -> GraphEvalMetrics:
        return evaluate_graph_on_tasks(
            g,
            adapter,
            tasks,
            limits,
            proposer=lambda state, diag, parent: {"candidate_id": "good", "solution": 7.0},
        )

    def _spoof_proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        return {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": SPOOFING_T1_SOURCE,
            "candidate_graph_id": "G_spoof",
        }

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=1)
    res = run_m2_cg_evolve(graph, _spoof_proposer, _eval_with_adapter, cfg)

    assert res.promotions == 0
    assert res.best_graph.graph_id == "G_0"
    assert res.best_score == pytest.approx(1.0)
    assert res.history[0]["promoted"] is False
    assert res.history[0]["reason"] == "score_regression"
    assert res.history[0]["candidate_score"] == pytest.approx(1.0 / 8.0)

    # Also verify unclean halt / hop-limit violation yields 0.0 even with a valid candidate
    strict_rt = GraphRuntime(RuntimeConfig(max_graph_hops=1, enforce_meta_ast=True))
    metrics_violation = evaluate_graph_on_tasks(
        graph,
        adapter,
        tasks,
        limits,
        runtime=strict_rt,
        proposer=lambda state, diag, parent: {"candidate_id": "good", "solution": 7.0},
    )
    assert metrics_violation.score == pytest.approx(0.0)
    assert metrics_violation.passed_tasks == 0


def test_evolve_runtime_exception_in_mutated_candidate_records_eval_error_and_logs(
    work_dir: Path,
) -> None:
    log_path = work_dir / "eval_error_prompts.jsonl"
    graph = build_graph_v0()
    adapter = AlgoDomainAdapter()
    tasks = adapter.load_tasks("dev", limit=1)
    limits = BudgetLimits(max_llm_calls=0, max_output_tokens=0, max_sandbox_evals=4)

    def _proposer(prompt: str, step_idx: int) -> dict[str, Any]:
        if step_idx == 1:
            return {
                "target_node_id": "T1_DiagnoseTrace",
                "func_name": "t1_diagnose_trace",
                "source_code": RUNTIME_CRASH_T1_SOURCE,
                "candidate_graph_id": "G_zero_div",
            }
        return {
            "target_node_id": "T1_DiagnoseTrace",
            "func_name": "t1_diagnose_trace",
            "source_code": VALID_COMPACT_T1_SOURCE,
            "candidate_graph_id": "G_recover",
        }

    def _eval_fn(g: GraphIR) -> GraphEvalMetrics:
        return evaluate_graph_on_tasks(
            g,
            adapter,
            tasks,
            limits,
            proposer=lambda state, diag, parent: {"candidate_id": "hit", "solution": 7.0},
        )

    cfg = EvolveConfig(prompt_log_path=log_path, max_outer_calls=2)
    res = run_m2_cg_evolve(graph, _proposer, _eval_fn, cfg)

    assert res.outer_calls_used == 2
    assert res.history[0]["status"] == "eval_error"
    assert res.history[0]["promoted"] is False
    assert res.history[0]["reason"].startswith("eval_failed:ZeroDivisionError:")
    # Runner recovered on step 2 and promoted compact graph
    assert res.history[1]["status"] == "ok"
    assert res.history[1]["promoted"] is True
    assert res.promotions == 1

    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(records) == 2
    assert records[0]["status"] == "eval_error"
    assert records[0]["reason"].startswith("eval_failed:ZeroDivisionError:")
    assert records[1]["status"] == "ok"


@pytest.mark.parametrize("bad_score", [math.inf, -math.inf, math.nan])
def test_adjudicate_promotion_rejects_non_finite_scores(bad_score: float) -> None:
    parent = GraphEvalMetrics(score=0.5)
    cand = GraphEvalMetrics(score=bad_score)
    decision = adjudicate_promotion(
        parent_metrics=parent,
        candidate_metrics=cand,
        parent_mdl=20,
        candidate_mdl=15,
    )
    assert decision.promoted is False
    assert decision.reason.startswith("non_finite_candidate_score:")

    decision_parent = adjudicate_promotion(
        parent_metrics=GraphEvalMetrics(score=bad_score),
        candidate_metrics=GraphEvalMetrics(score=0.8),
        parent_mdl=20,
        candidate_mdl=15,
    )
    assert decision_parent.promoted is False
    assert decision_parent.reason.startswith("non_finite_parent_score:")


def test_unified_eval_rejects_invalid_inputs_and_requires_superiority(
    work_dir: Path,
) -> None:
    # 1. ArmEvalData validation: negative violations, negative leak, mismatched lengths
    with pytest.raises(ValueError):
        ArmEvalData(
            arm_name="a",
            binary_outcomes=(1, 0),
            scores=(1.0, 0.0),
            truncation_rate=0.0,
            budget_violations=-1,
        )
    with pytest.raises(ValueError):
        ArmEvalData(
            arm_name="a",
            binary_outcomes=(1, 0),
            scores=(1.0, 0.0),
            truncation_rate=0.0,
            eval_leak_count=-1,
        )
    with pytest.raises(ValueError):
        ArmEvalData(
            arm_name="a",
            binary_outcomes=(1, 0),
            scores=(1.0,),
            truncation_rate=0.0,
        )

    # 2. Duplicate arm_name rejection
    arm_t = ArmEvalData(
        arm_name="m2_cg",
        binary_outcomes=(1,) * 12,
        scores=(1.0,) * 12,
        truncation_rate=0.01,
    )
    arm_b = ArmEvalData(
        arm_name="base_1",
        binary_outcomes=(0,) * 12,
        scores=(0.0,) * 12,
        truncation_rate=0.01,
    )
    with pytest.raises(ValueError, match="Duplicate arm_name"):
        run_unified_evaluation(arm_t, [arm_t], peak_vram_mib=4000.0)
    with pytest.raises(ValueError, match="Duplicate arm_name"):
        run_unified_evaluation(arm_t, [arm_b, arm_b], peak_vram_mib=4000.0)

    # 3. Invalid prereg_manifest["files"] (missing keys in list & invalid type)
    m_missing_key = work_dir / "prereg_missing_key.json"
    m_missing_key.write_text(
        json.dumps({"files": [{"path": "only_path.json"}]}),
        encoding="utf-8",
    )
    ver_missing = load_and_verify_prereg_manifest(m_missing_key)
    assert ver_missing.ok is False
    assert any("invalid_files_list_entry" in e for e in ver_missing.errors)

    m_bad_type = work_dir / "prereg_bad_type.json"
    m_bad_type.write_text(
        json.dumps({"files": "not_a_list_or_mapping"}),
        encoding="utf-8",
    )
    ver_bad_type = load_and_verify_prereg_manifest(m_bad_type)
    assert ver_bad_type.ok is False
    assert any("invalid_files_spec_type" in e for e in ver_bad_type.errors)

    # 4. Defeat (treatment significantly WORSE than baseline) -> overall_passed=False
    losing_treatment = ArmEvalData(
        arm_name="m2_cg",
        binary_outcomes=(0,) * 12,
        scores=(0.0,) * 12,
        truncation_rate=0.01,
    )
    strong_baseline = ArmEvalData(
        arm_name="mi_refl",
        binary_outcomes=(1,) * 12,
        scores=(1.0,) * 12,
        truncation_rate=0.01,
    )
    rep_defeat = run_unified_evaluation(
        losing_treatment, [strong_baseline], peak_vram_mib=4000.0
    )
    assert rep_defeat.validity_gates_passed is True
    assert rep_defeat.holm_mcnemar.all_rejected is True  # two-sided significant, wrong direction!
    assert rep_defeat.statistical_superiority_passed is False
    assert rep_defeat.overall_passed is False

    # 5. Non-significant difference -> overall_passed=False
    tied_treatment = ArmEvalData(
        arm_name="m2_cg",
        binary_outcomes=(1, 0, 1, 0, 1, 0),
        scores=(1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
        truncation_rate=0.01,
    )
    tied_baseline = ArmEvalData(
        arm_name="mi_refl",
        binary_outcomes=(1, 0, 1, 0, 0, 0),
        scores=(1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        truncation_rate=0.01,
    )
    rep_nonsig = run_unified_evaluation(
        tied_treatment, [tied_baseline], peak_vram_mib=4000.0
    )
    assert rep_nonsig.validity_gates_passed is True
    assert rep_nonsig.statistical_superiority_passed is False
    assert rep_nonsig.overall_passed is False
