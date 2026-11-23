"""NEURO-AIF Step 6B Audit Suite (`audit/test_step6b_tool_solver.py`).

Verifies every SPEC_STEP6B gate without modifying any frozen Step 1-5B file:
1. Zero-pickle AST audit & SPEC_STEP6B presence.
2. D5 / G7 OS-Isolated ToolExecutionProtocol security tests:
   - Timeout kill & Windows Job Object assignment
   - Host secret env var isolation (SECRET_API_KEY invisible to child)
   - Outbound network socket block (`PermissionError`)
   - Pre-execution AST shield rejecting dangerous imports/calls/core references
   - Hard Core Immutability Boundary forbidding writes to frozen/core/audit files
   - Dry-Run & Undo reversible file transaction rollback
3. G2 Real Z3 SMT UNSAT Core extraction + Real OR-Tools CP-SAT Silent Wrong Formulation rejection + Lean4 plugin check.
4. Execution-Guided Code Synthesis + D3 Sleep Compression + Safe Checkpoint roundtrip & tamper rejection + FreezeBitExact.
5. Multi-seed end-to-end benchmark gate (`SilentWrong == 0.0%`, `Verified >= 90%`, RAG fewer iters, `Overlap == 0`).
"""

from __future__ import annotations

import ast
import os
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.solver_dual_falsifier import (
    ConstraintSpec,
    ExactSolverOracle,
    Lean4OraclePlugin,
    verify_solution_against_spec,
)
from core.tool_execution_protocol import (
    SOLVER_VENV_PYTHON,
    SandboxPolicy,
    ToolExecutionProtocol,
    audit_untrusted_python_ast,
    is_protected_core_path,
)
from core.tool_synthesis_agent import Step6BToolSynthesisAgent
from envs.step6b_code_opt_benchmark_suite import (
    build_code_synthesis_suite,
    run_d3_aging_stress_suite,
)
from step6b_tool_solver_benchmark import run_benchmark


STEP6B_FILES: tuple[str, ...] = (
    "core/tool_execution_protocol.py",
    "core/solver_dual_falsifier.py",
    "core/tool_synthesis_agent.py",
    "envs/step6b_code_opt_benchmark_suite.py",
    "step6b_tool_solver_benchmark.py",
    "audit/test_step6b_tool_solver.py",
)


def test_step6b_zero_pickle_and_spec_presence() -> None:
    assert (REPO_ROOT / "SPEC_STEP6B.md").is_file()
    for rel in STEP6B_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle", f"Forbidden pickle import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle", f"Forbidden pickle import in {rel}"


def test_d5_g7_sandbox_security_and_isolation() -> None:
    proto = ToolExecutionProtocol()

    # 1. Timeout kill + Win32 OS Job Object isolation
    loop_code = "import json\nwhile True:\n    pass\n"
    res_to = proto.execute_python_json(
        loop_code,
        payload={},
        policy=SandboxPolicy(timeout_sec=0.4, max_memory_mb=256, max_processes=2, max_retries=1),
    )
    assert not res_to.ok
    assert res_to.timed_out is True
    if sys.platform == "win32":
        assert res_to.os_job_isolated is True

    # 2. Host secret env var isolation
    os.environ["STEP6B_TEST_SECRET_API_KEY"] = "TOP_SECRET_CRED_999"
    try:
        env_code = (
            "import json, os\n"
            "print(json.dumps({'leaked': os.environ.get('STEP6B_TEST_SECRET_API_KEY', None)}))\n"
        )
        res_env = proto.execute_python_json(env_code, payload={})
        assert res_env.ok is True
        assert res_env.parsed_json is not None
        assert res_env.parsed_json["leaked"] is None
    finally:
        os.environ.pop("STEP6B_TEST_SECRET_API_KEY", None)

    # 3. Outbound network socket block (even for trusted_solver_worker=True when allow_network=False)
    net_code = (
        "import json, socket\n"
        "blocked = False\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=0.5)\n"
        "except PermissionError:\n"
        "    blocked = True\n"
        "print(json.dumps({'blocked': blocked}))\n"
    )
    res_net = proto.execute_python_json(
        net_code,
        payload={},
        policy=SandboxPolicy(timeout_sec=3.0, allow_network=False, trusted_solver_worker=True),
    )
    assert res_net.ok is True
    assert res_net.parsed_json == {"blocked": True}

    # 4. Pre-execution AST shield rejects dangerous imports, calls, dunder reflection escapes, and core path references
    for bad_code in (
        "import subprocess\nprint(1)",
        "import ctypes\nprint(1)",
        "eval('1+1')",
        "open('x.txt', 'w')",
        "().__class__.__base__.__subclasses__()",
        "getattr((), '__class__')",
        "x = __builtins__",
        "p = 'neuro_aif_general_planner.py'",
        "p = 'audit/run_all_audits.py'",
        "p = 'core/solver_dual_falsifier.py'",
    ):
        ok, reason = audit_untrusted_python_ast(bad_code)
        assert not ok, f"AST shield failed to block: {bad_code}"
        assert reason != "ok"

    # 5. Strict Allowlist Hard Core Immutability Boundary (protects ALL core/, envs/, audit/, and new Step 6B/7 files!)
    for protected in (
        REPO_ROOT / "neuro_aif_general_planner.py",
        REPO_ROOT / "audit" / "run_all_audits.py",
        REPO_ROOT / "core" / "unified_neuro_aif_agent.py",
        REPO_ROOT / "core" / "tool_execution_protocol.py",
        REPO_ROOT / "core" / "solver_dual_falsifier.py",
        REPO_ROOT / "core" / "tool_synthesis_agent.py",
        REPO_ROOT / "core" / "symbolic_law_discovery_agent.py",
        REPO_ROOT / "envs" / "symbolic_law_discovery_env.py",
    ):
        assert is_protected_core_path(protected) is True
        ok_w, reason_w = proto.write_file_safe(protected, "# tamper")
        assert ok_w is False
        assert "hard_core_protection_blocked" in reason_w

    # 6. Dry-Run & Undo reversible transaction log (strictly inside D:\AI\AGI\.sandbox_tmp)
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="undo_") as td:
        target = Path(td) / "candidate.txt"
        ok_dry, msg_dry = proto.write_file_safe(target, "v1", dry_run=True)
        assert ok_dry and msg_dry == "dry_run_ok"
        assert not target.exists()

        ok1, _ = proto.write_file_safe(target, "v1")
        assert ok1 and target.read_text(encoding="utf-8") == "v1"
        ok2, _ = proto.write_file_safe(target, "v2")
        assert ok2 and target.read_text(encoding="utf-8") == "v2"

        assert proto.rollback_last() is True
        assert target.read_text(encoding="utf-8") == "v1"
        assert proto.rollback_last() is True
        assert not target.exists()


def test_g2_real_z3_unsat_core_and_ortools_silent_wrong_rejection() -> None:
    assert SOLVER_VENV_PYTHON.is_file(), "Isolated .venv_solvers Python must exist for G2!"
    oracle = ExactSolverOracle()

    # 1. Real Z3 minimal UNSAT Core extraction
    vars_u = {"a": (0, 10), "b": (0, 10)}
    cons_u = [
        {"id": "c_min_a", "kind": "min_val", "var": "a", "min_val": 5},
        {"id": "c_prec_ab", "kind": "precedence", "before": "a", "after": "b", "gap": 3},
        {"id": "c_bad_dead", "kind": "deadline", "var": "b", "max_val": 2},
        {"id": "c_unrelated", "kind": "deadline", "var": "a", "max_val": 10},
    ]
    z3_res = oracle.solve(vars_u, cons_u, objective=None, backend="z3")
    assert z3_res.status == "UNSAT"
    assert "c_bad_dead" in z3_res.unsat_core
    assert "c_unrelated" not in z3_res.unsat_core

    # 2. Real OR-Tools CP-SAT Silent Wrong Detection & Dual-Falsification Repair
    spec = ConstraintSpec(
        problem_id="unit_ortools_sw",
        problem_type="allocation",
        variables={"x0": (0, 1), "x1": (0, 1), "x2": (0, 1)},
        constraints=[
            {"id": "cap", "kind": "capacity", "group": ["x0", "x1", "x2"], "weights": [4, 4, 4], "max_sum": 8},
            {"id": "m01", "kind": "mutex", "u": "x0", "v": "x1"},
        ],
        objective={"sense": "max", "terms": [["x0", 5], ["x1", 5], ["x2", 5]]},
        solver_backend="ortools",
    )
    # Noisy draft omits mutex m01 AND capacity cap -> OR-Tools happily picks (1,1,1) = Silent Wrong!
    sp_agent = Step6BToolSynthesisAgent(mode="single_pass_no_dual_falsify", use_rag=False, enable_dual_falsification=False)
    sp_out = sp_agent.solve_optimization_task(
        task_id=spec.problem_id,
        regime="ops_alloc",
        spec=spec,
        noisy_draft_constraints=[],
        clause_catalog=list(spec.constraints),
    )
    assert sp_out.silent_wrong is True
    assert sp_out.verified_solved is False

    full_agent = Step6BToolSynthesisAgent(mode="step6b_full", use_rag=True, enable_dual_falsification=True)
    full_out = full_agent.solve_optimization_task(
        task_id=spec.problem_id,
        regime="ops_alloc",
        spec=spec,
        noisy_draft_constraints=[],
        clause_catalog=list(spec.constraints),
    )
    assert full_out.silent_wrong is False
    assert full_out.verified_solved is True
    assert full_out.violation_repairs >= 1
    ok_check, viols = verify_solution_against_spec(full_out.assignment, spec)
    assert ok_check and not viols

    # 3. Lean4 optional plugin non-blocking status
    lean_info = Lean4OraclePlugin().status_report()
    assert lean_info["plugin"] == "lean4"
    assert isinstance(lean_info["available"], bool)


def test_execution_guided_synthesis_d3_sleep_checkpoint_and_freeze() -> None:
    # 1. Execution-guided code synthesis on train + unseen Rule Hold-out (depth 3!)
    code_tr, code_lo, code_rh, ov = build_code_synthesis_suite(seed=0)
    assert ov == 0

    agent = Step6BToolSynthesisAgent(mode="step6b_full", use_rag=True, enable_dual_falsification=True)
    for t in code_tr[:2]:
        out = agent.solve_code_synthesis_task(
            task_id=t.task_id,
            regime=t.regime,
            train_examples=t.train_examples,
            test_examples=t.test_examples,
        )
        assert out.verified_solved is True
        if sys.platform == "win32":
            assert out.os_job_isolated is True

    # Sleep compression & zero-pickle safe_checkpoint roundtrip + tamper rejection
    rep = agent.run_sleep_compression()
    assert rep.raw_logs_cleared >= 2

    snap_before = agent.get_long_term_state_snapshot()
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="ckpt_test_") as td:
        cp = Path(td) / "agent.safe.ckpt"
        agent.save_checkpoint(cp)
        reloaded = Step6BToolSynthesisAgent(mode="step6b_full")
        reloaded.load_checkpoint(cp)
        assert reloaded.get_long_term_state_snapshot() == snap_before

        # Tamper 1 byte -> MUST fail SHA-256 verification before deserialization!
        raw = bytearray(cp.read_bytes())
        raw[-1] ^= 0xFF
        cp.write_bytes(bytes(raw))
        with pytest.raises(ValueError):
            Step6BToolSynthesisAgent().load_checkpoint(cp)

    # Frozen evaluation on unseen depth-3 Rule Hold-out -> FreezeBitExact == True
    reloaded.set_eval_frozen(True)
    snap_eval0 = reloaded.get_long_term_state_snapshot()
    rh_out = reloaded.solve_code_synthesis_task(
        task_id=code_rh[0].task_id,
        regime=code_rh[0].regime,
        train_examples=code_rh[0].train_examples,
        test_examples=code_rh[0].test_examples,
    )
    assert rh_out.verified_solved is True
    assert reloaded.get_long_term_state_snapshot() == snap_eval0

    # 2. D3 Aging & Stale-Skill Pollution Stress Suite
    d3 = run_d3_aging_stress_suite(max_bank_size=18)
    assert d3["post_sleep_skills"] <= 18
    assert d3["dedup_merged"] > 0
    assert d3["pruned_count"] > 0
    assert d3["max_retrieval_ms"] < 5.0
    assert d3["stale_pollution_rate"] == 0.0


def test_step6b_large_scale_300var_and_silent_wrong_objective() -> None:
    """P1 Hardening: Verify 300-variable real OR-Tools CP-SAT stress test + Silent Wrong Objective (min/max flip) detection!"""
    from envs.step6b_code_opt_benchmark_suite import build_large_scale_optimization_stress_task

    task, noisy_obj = build_large_scale_optimization_stress_task(n_vars=300, backend="ortools", seed=0)
    assert len(task.spec.variables) == 300
    assert len(task.spec.constraints) >= 120

    # Single-pass accepts flipped objective & missing constraints -> Silent Wrong!
    sp = Step6BToolSynthesisAgent(mode="single_pass_no_dual_falsify", use_rag=False, enable_dual_falsification=False)
    sp_out = sp.solve_optimization_task(
        task_id=task.task_id,
        regime=task.regime,
        spec=task.spec,
        noisy_draft_constraints=task.noisy_draft_constraints,
        clause_catalog=task.clause_catalog,
        noisy_objective=noisy_obj,
    )
    assert sp_out.silent_wrong is True
    assert sp_out.verified_solved is False

    # Dual-falsification catches BOTH missing capacities AND flipped objective sense, repairing to true OPTIMAL!
    ag = Step6BToolSynthesisAgent(mode="step6b_full", use_rag=True, enable_dual_falsification=True)
    out = ag.solve_optimization_task(
        task_id=task.task_id,
        regime=task.regime,
        spec=task.spec,
        noisy_draft_constraints=task.noisy_draft_constraints,
        clause_catalog=task.clause_catalog,
        noisy_objective=noisy_obj,
    )
    assert out.silent_wrong is False
    assert out.verified_solved is True
    assert out.violation_repairs >= 1
    assert out.objective_value is not None and out.objective_value > 0
    ok_v, viols = verify_solution_against_spec(
        out.assignment, task.spec, candidate_objective=task.spec.objective, check_objective=True
    )
    assert ok_v and not viols


def test_step6b_multi_seed_benchmark_gates() -> None:
    report = run_benchmark(num_seeds=3, verbose=False)
    assert report["overlap"] == 0
    assert report["freeze_bit_exact"] is True
    assert report["ckpt_exact"] is True
    assert report["all_gates_pass"] is True, f"Failed gates: {report['gates']} | summary={report['summary']}"
