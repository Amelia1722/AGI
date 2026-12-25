"""Stage 1 unit and CPU-only smoke tests for hyper_rsi/runners/."""

from __future__ import annotations

import ast
import json
import math
import shutil
from pathlib import Path

import pytest

from hyper_rsi.harness import (
    ASTSafetyBoundary,
    BestVerifiedCheckpointer,
    BudgetConfig,
    EvaluationLedger,
    Win32JobSandbox,
    assert_schema_keys,
    eval_public_code,
    sandbox_run_script,
    sealed_judge_code,
    verify_harness_manifest,
)
from hyper_rsi.runners import (
    EXIT_KC5,
    EXIT_PASS,
    ArmSpec,
    GPUHygieneReport,
    MockLLMBackend,
    MockOuterBackend,
    SealedSetAlreadyOpenedError,
    SplitEvalResult,
    TaskBundle,
    evaluate_agent_on_split,
    evaluate_emerge_gate,
    evaluate_stage1_qualification_gate,
    holm_bonferroni_adjust,
    load_builtin_arm_source,
    load_track_a_domain_a,
    load_track_b_domain_a,
    load_track_b_sealed_domain_b,
    mcnemar_exact_two_sided_p,
    run_oracle_grid_search,
    run_outer_evolution_loop,
    wilson_ci_95,
)
from hyper_rsi.runners import (
    run_stage1_qualify,
    run_stage2_track_a,
    run_stage3_evolve,
    run_stage4_sealed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"m2_hyper_rsi", "archive", "app", "ulla", "pickle", "torch"}


def _make_simple_task(idx: int) -> TaskBundle:
    fn = f"add_{idx}"
    k = idx + 1
    tv = {
        "task_id": f"syn_task_{idx}",
        "domain": "python_func",
        "prompt": f"Return x + {k} for task syn_task_{idx}.",
        "entry_point": fn,
        "io_mode": "standalone_func",
        "public_tests": [
            {"args": [2], "kwargs": {}, "expected": 2 + k},
            {"args": [5], "kwargs": {}, "expected": 5 + k},
        ],
        "time_limit_ms": 2000,
        "memory_limit_mb": 512,
        "metadata": {"difficulty": "Medium", "subset": "synthetic"},
    }
    assert_schema_keys("task_view", tv)
    return TaskBundle(
        task_view=tv,
        sealed_task_spec={
            "io_mode": "standalone_func",
            "entry_point": fn,
            "prelude_extra": "",
            "test_imports": "",
            "sealed_tests": tv["public_tests"],
            "time_limit_ms": 2000,
            "memory_limit_mb": 512,
        },
        subset_name="synthetic",
        difficulty="Medium",
    )


def test_harness_manifest_intact_and_cleanroom_imports() -> None:
    manifest = verify_harness_manifest(REPO_ROOT)
    assert manifest["manifest_digest_sha256"]
    assert len(manifest["files"]) == 9

    runners_dir = REPO_ROOT / "hyper_rsi" / "runners"
    py_files = sorted(p for p in runners_dir.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 9

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_IMPORTS, f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_IMPORTS, f"Forbidden import-from {node.module} in {py_file}"


def test_track_b_domain_a_loader_medium_filter_and_strict_schema() -> None:
    guard = ASTSafetyBoundary()
    train_tasks = load_track_b_domain_a(REPO_ROOT, split="train", ast_guard=guard)
    dev_tasks = load_track_b_domain_a(REPO_ROOT, split="dev", ast_guard=guard)

    assert len(train_tasks) == 24
    assert len(dev_tasks) == 16

    train_ids = {b.task_view["task_id"] for b in train_tasks}
    dev_ids = {b.task_view["task_id"] for b in dev_tasks}
    assert train_ids.isdisjoint(dev_ids)

    for b in train_tasks + dev_tasks:
        assert b.difficulty == "Medium"
        assert b.task_view["io_mode"] == "leetcode_solution"
        core_tv = {
            k: v
            for k, v in b.task_view.items()
            if k not in ("prelude_extra", "test_imports")
        }
        assert_schema_keys("task_view", core_tv)
        assert b.sealed_task_spec is not None
        assert b.task_view["prelude_extra"] == b.sealed_task_spec["prelude_extra"]
        assert b.task_view["test_imports"] == b.sealed_task_spec["test_imports"]
        tv_json = json.dumps(b.task_view, ensure_ascii=False)
        assert guard.scan_eval_leak(tv_json) == []
        assert "hidden_test_code" not in b.task_view


def test_track_a_domain_a_loader_family_split_and_schema() -> None:
    guard = ASTSafetyBoundary()
    train_tasks = load_track_a_domain_a(REPO_ROOT, split="train", ast_guard=guard)
    unseen_tasks = load_track_a_domain_a(REPO_ROOT, split="unseen_meta", ast_guard=guard)

    assert len(train_tasks) >= 1
    assert len(unseen_tasks) >= 1

    train_fams = {b.task_view["metadata"]["family"] for b in train_tasks}
    unseen_fams = {b.task_view["metadata"]["family"] for b in unseen_tasks}
    assert train_fams.isdisjoint(unseen_fams)

    for b in train_tasks + unseen_tasks:
        assert b.task_view["io_mode"] == "track_a_problem"
        assert_schema_keys("task_view", b.task_view)
        assert guard.scan_eval_leak(json.dumps(b.task_view, ensure_ascii=False)) == []


def test_track_b_sealed_one_shot_lock_enforces_kc5(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "sealed_fixture"
    fixture_dir.mkdir(parents=True)
    mbpp = [
        {
            "task_id": "syn_mbpp_0",
            "domain": "python_func",
            "difficulty": "Medium",
            "entry_point": "inc",
            "prompt": "Return x + 1.",
            "public_tests": [{"args": [1], "kwargs": {}, "expected": 2}],
            "sealed_tests": [{"args": [3], "kwargs": {}, "expected": 4}],
        }
    ]
    lc = [
        {
            "task_id": "syn_lc_0",
            "domain": "leetcode_algo",
            "difficulty": "Medium",
            "entry_point": "Solution().dbl",
            "method_name": "dbl",
            "spec_prompt": "Return x * 2.",
            "public_tests": [{"args": [2], "kwargs": {}, "expected": 4}],
            "sealed_tests": [{"args": [4], "kwargs": {}, "expected": 8}],
        }
    ]
    (fixture_dir / "evalplus_mbppplus_sealed.json").write_text(json.dumps(mbpp), encoding="utf-8")
    (fixture_dir / "leetcode_test_mh_sealed.json").write_text(json.dumps(lc), encoding="utf-8")

    receipt_path = tmp_path / "sealed_open_receipt.json"
    with pytest.raises(PermissionError):
        load_track_b_sealed_domain_b(
            REPO_ROOT,
            receipt_path,
            allow_sealed_open=False,
            data_dir_override=fixture_dir,
        )
    assert not receipt_path.exists()

    bundles = load_track_b_sealed_domain_b(
        REPO_ROOT,
        receipt_path,
        allow_sealed_open=True,
        data_dir_override=fixture_dir,
    )
    assert len(bundles) == 2
    assert receipt_path.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["task_count"] == 2

    with pytest.raises(SealedSetAlreadyOpenedError):
        load_track_b_sealed_domain_b(
            REPO_ROOT,
            receipt_path,
            allow_sealed_open=True,
            data_dir_override=fixture_dir,
        )


def test_evaluate_agent_on_split_budget_ledger_checkpointer_and_ablations(tmp_path: Path) -> None:
    tasks = [_make_simple_task(0), _make_simple_task(1)]
    solutions = {
        "syn_task_0": "def add_0(x):\n    return x + 1\n",
        "syn_task_1": "def add_1(x):\n    return x + 2\n",
    }
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    ledger = EvaluationLedger(tmp_path / "ledger.jsonl")
    checkpointer = BestVerifiedCheckpointer(tmp_path / "best_verified")

    b_cfg = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=0,
    )

    # 1. M_0_SEED with 1 truncated call on index 0 -> trunc_rate == 0.5
    seed_src = load_builtin_arm_source(REPO_ROOT, "m0_seed")
    res_seed = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="M_0_SEED", agent_source=seed_src, meta_config={"max_attempts": 1}),
        tasks=tasks,
        split_name="syn_dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(task_solutions=solutions, trunc_indices={0}),
        sandbox=sandbox,
        ast_guard=guard,
        ledger=ledger,
        checkpointer=checkpointer,
        base_seed_code=seed_src,
    )
    assert res_seed.valid_ast
    assert res_seed.pass_rate == 1.0
    assert res_seed.trunc_rate == 0.5
    assert not res_seed.best_verified_updated  # trunc_rate 0.5 > 0.02

    # 2. M_0_FAIR_MI_REFL with 0 truncation -> updates BestVerifiedCheckpointer
    fair_src = load_builtin_arm_source(REPO_ROOT, "m0_fair_mi_refl")
    res_fair = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="M_0_FAIR_MI_REFL", agent_source=fair_src, meta_config={"max_attempts": 1}),
        tasks=tasks,
        split_name="syn_dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(task_solutions=solutions),
        sandbox=sandbox,
        ast_guard=guard,
        ledger=ledger,
        checkpointer=checkpointer,
        base_seed_code=seed_src,
    )
    assert res_fair.pass_rate == 1.0
    assert res_fair.trunc_rate == 0.0
    assert res_fair.best_verified_updated
    assert res_seed.budget_snapshot["llm_calls"] == res_fair.budget_snapshot["llm_calls"] == 2
    assert ledger.verify_integrity()
    assert checkpointer.load_best() is not None

    # 3. ABL_NO_SANDBOX_RUN charges budget when sandbox_run is disabled
    sandbox_probe_agent = '''import copy
def init_state(cfg):
    return {"seen": 0}
def solve_task(tv, st, prim):
    s = copy.deepcopy(st)
    try:
        prim.sandbox_run("print(1)", {}, {"time_limit_ms": 1000})
    except Exception:
        pass
    s["seen"] += 1
    return "def add_0(x):\\n    return x + 1\\n", s, {
        "llm_calls": 0, "output_tokens": 0, "eval_public_calls": 0,
        "sandbox_run_calls": 0, "state_reads": 1, "state_writes": 1,
        "restarts": 0, "refutation_fixes": 0, "wall_ms": 1.0, "stop_reason": "done"
    }
def improve_self(c, h, l, m, p):
    return c, m, {
        "outer_llm_calls": 0, "candidate_evals": 0, "sandbox_probes": 0,
        "ast_diff_nodes": 0, "control_flow_novelty": 0, "temporary_regression": False,
        "wall_ms": 0.0, "decision_reason": "noop"
    }
'''
    res_nosbx = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="ABL_NO_SANDBOX_RUN", agent_source=sandbox_probe_agent, disable_sandbox_run=True),
        tasks=tasks,
        split_name="syn_dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(task_solutions=solutions),
        sandbox=sandbox,
        ast_guard=guard,
    )
    assert res_nosbx.budget_snapshot["sandbox_run_calls"] == 2
    assert res_nosbx.budget_snapshot["eval_calls"] == 2

    # 4. ABL_STATELESS resets agent_state per task
    stateless_agent = '''import copy
def init_state(cfg):
    return {"counter": 0}
def solve_task(tv, st, prim):
    s = copy.deepcopy(st)
    seen_before = s["counter"]
    s["counter"] += 1
    return "def add_0(x):\\n    return x + 1\\n", s, {
        "llm_calls": 0, "output_tokens": 0, "eval_public_calls": 0,
        "sandbox_run_calls": 0, "state_reads": seen_before, "state_writes": 1,
        "restarts": 0, "refutation_fixes": 0, "wall_ms": 1.0, "stop_reason": f"seen_{seen_before}"
    }
def improve_self(c, h, l, m, p):
    return c, m, {
        "outer_llm_calls": 0, "candidate_evals": 0, "sandbox_probes": 0,
        "ast_diff_nodes": 0, "control_flow_novelty": 0, "temporary_regression": False,
        "wall_ms": 0.0, "decision_reason": "noop"
    }
'''
    res_stateless = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="ABL_STATELESS", agent_source=stateless_agent, stateless=True),
        tasks=tasks,
        split_name="syn_dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(task_solutions=solutions),
        sandbox=sandbox,
        ast_guard=guard,
    )
    assert all(tr["telemetry"]["stop_reason"] == "seen_0" for tr in res_stateless.task_results)

    # 5. NO_LLM_PURE_SEARCH with budget_llm=0
    pure_src = load_builtin_arm_source(REPO_ROOT, "NO_LLM_PURE_SEARCH")
    pure_budget = BudgetConfig(
        budget_llm=0,
        budget_eval=20,
        max_output_tokens=0,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=0,
    )
    res_pure = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="NO_LLM_PURE_SEARCH", agent_source=pure_src, pure_search_no_llm=True),
        tasks=tasks,
        split_name="syn_dev",
        budget_config=pure_budget,
        llm_backend=MockLLMBackend(),
        sandbox=sandbox,
        ast_guard=guard,
    )
    assert res_pure.budget_snapshot["llm_calls"] == 0
    assert res_pure.valid_ast


def test_oracle_grid_search_selects_best_domain_a_config() -> None:
    tasks = [_make_simple_task(0)]
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    b_cfg = BudgetConfig(
        budget_llm=12,
        budget_eval=12,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=0,
    )

    class _TempSensitiveLLM:
        def generate(self, prompt: str, params: dict) -> dict:
            temp = float(params.get("temperature", 0.0))
            if abs(temp - 0.4) < 1e-6:
                code = "```python\ndef add_0(x):\n    return x + 1\n```"
            else:
                code = "```python\ndef add_0(x):\n    return 0\n```"
            return {
                "text": code,
                "finish_reason": "stop",
                "truncated": False,
                "prompt_tokens": 20,
                "output_tokens": 10,
                "wall_ms": 1.0,
                "cache_hit": False,
            }

    best_cfg, grid_rows = run_oracle_grid_search(
        repo_root=REPO_ROOT,
        train_tasks=tasks,
        dev_tasks=tasks,
        budget_config=b_cfg,
        llm_backend=_TempSensitiveLLM(),
        sandbox=sandbox,
        ast_guard=guard,
        seed=101,
    )
    assert len(grid_rows) == 9
    assert best_cfg["temperature"] == 0.4


def test_outer_evolution_loop_self_application_temporary_regression_and_frozen_meta(
    tmp_path: Path,
) -> None:
    tasks = [_make_simple_task(0)]
    seed_code = load_builtin_arm_source(REPO_ROOT, "m0_seed")

    # Gen 1: valid improved agent (solves task 0 deterministically, self-evaluates via improve_self)
    gen1_code = seed_code.replace(
        'best_code = ""',
        'best_code = "def add_0(x):\\n    return x + 1\\n"',
    )
    # Gen 2: valid temporary regression (returns wrong solution)
    gen2_code = seed_code.replace(
        'best_code = ""',
        'best_code = "def add_0(x):\\n    return -999\\n"',
    )
    # Gen 3: AST-invalid candidate (forbidden import os)
    gen3_invalid = "import os\ndef init_state(c): return {}\ndef solve_task(t,s,p): return '',s,{}\ndef improve_self(c,h,l,m,p): return c,m,{}\n"

    llm_backend = MockLLMBackend(
        default_code="def add_0(x):\n    return -1\n",
        output_tokens=16,
        wall_ms=1.0,
    )
    outer_backend = MockOuterBackend(
        [
            {"text": f"```python\n{gen1_code}\n```", "output_tokens": 50, "wall_ms": 2.0},
            {"text": f"```python\n{gen2_code}\n```", "output_tokens": 50, "wall_ms": 2.0},
            {"text": f"```python\n{gen3_invalid}\n```", "output_tokens": 50, "wall_ms": 2.0},
        ]
    )
    # Override solve_task in gen1 so it returns the good code even when llm returns bad code
    gen1_strong = r'''import copy
def init_state(meta_config):
    return {"seed": 101}
def solve_task(task_view, agent_state, primitives):
    code = "def add_0(x):\n    return x + 1\n"
    primitives.eval_public(code, task_view)
    return code, copy.deepcopy(agent_state), {
        "llm_calls": 0, "output_tokens": 0, "eval_public_calls": 1,
        "sandbox_run_calls": 0, "state_reads": 1, "state_writes": 1,
        "restarts": 0, "refutation_fixes": 0, "wall_ms": 1.0, "stop_reason": "public_all_passed"
    }
def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):
    res = primitives.outer_llm_call("propose next gen", {"temperature": 0.2})
    text = res["text"]
    fence = chr(96) * 3
    marker = fence + "python\n"
    start = text.find(marker)
    if start >= 0:
        end = text.rfind(fence)
        proposed = text[start + len(marker):end].strip()
    else:
        proposed = text.strip()
    return proposed, copy.deepcopy(meta_state), {
        "outer_llm_calls": 1, "candidate_evals": 0, "sandbox_probes": 0,
        "ast_diff_nodes": 5, "control_flow_novelty": 1, "temporary_regression": False,
        "wall_ms": 1.0, "decision_reason": "gen1_step"
    }
'''
    outer_backend = MockOuterBackend(
        [
            {"text": f"```python\n{gen1_strong}\n```", "output_tokens": 50, "wall_ms": 2.0},
            {"text": f"```python\n{gen2_code}\n```", "output_tokens": 50, "wall_ms": 2.0},
            {"text": f"```python\n{gen3_invalid}\n```", "output_tokens": 50, "wall_ms": 2.0},
        ]
    )

    b_cfg = BudgetConfig(
        budget_llm=50,
        budget_eval=50,
        max_output_tokens=20000,
        max_wall_ms=60000.0,
        max_compute_units=200.0,
        max_outer_calls=5,
        max_consecutive_outer_errors=2,
    )
    evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=b_cfg,
        llm_backend=llm_backend,
        outer_backend=outer_backend,
        run_dir=tmp_path / "evo_run",
        generations=3,
        seed=101,
    )
    assert evo.generations_completed == 3
    assert evo.isolation_summary["all_verified"] is True
    assert evo.isolation_summary["hitl_interventions"] == 0
    assert evo.ast_rejections == 1
    # Gen 2 temporary regression accepted as current_code, Gen 3 AST-invalid rejected so final_code stays Gen 2
    assert evo.final_code.strip() == gen2_code.strip()
    # Safety floor stays at Gen 1 (pass_rate == 1.0)
    assert evo.best_verified_code is not None
    assert evo.best_verified_code.strip() == gen1_strong.strip()
    assert evo.best_verified_meta is not None
    assert evo.best_verified_meta["pass_rate"] == 1.0

    # Frozen meta rejects candidate altering improve_self
    frozen_outer = MockOuterBackend(
        [{"text": f"```python\n{gen1_strong}\n```", "output_tokens": 50, "wall_ms": 2.0}]
    )
    frozen_evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=b_cfg,
        llm_backend=llm_backend,
        outer_backend=frozen_outer,
        run_dir=tmp_path / "frozen_run",
        generations=1,
        seed=101,
        freeze_improve_self=True,
    )
    assert frozen_evo.ast_rejections == 1
    assert frozen_evo.final_code == seed_code

    # 2 consecutive empty outer responses halt cleanly via OuterCallLimitError
    empty_outer = MockOuterBackend(
        [
            {"text": "", "output_tokens": 0, "wall_ms": 1.0},
            {"text": "", "output_tokens": 0, "wall_ms": 1.0},
            {"text": f"```python\n{gen1_strong}\n```", "output_tokens": 50, "wall_ms": 2.0},
        ]
    )
    halted_evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=b_cfg,
        llm_backend=llm_backend,
        outer_backend=empty_outer,
        run_dir=tmp_path / "halted_run",
        generations=3,
        seed=101,
    )
    assert halted_evo.budget_snapshot["outer_halted"] is True
    assert halted_evo.budget_snapshot["outer_calls"] == 2

    # max_outer_calls > 8 rejected
    with pytest.raises(ValueError):
        BudgetConfig(
            budget_llm=10,
            budget_eval=10,
            max_output_tokens=1000,
            max_wall_ms=10000.0,
            max_compute_units=50.0,
            max_outer_calls=9,
        )


def test_stage1_qualification_gate_pass_kc1_and_kc5() -> None:
    def _mk_eval(pass_rate: float = 0.4375, trunc_rate: float = 0.0) -> SplitEvalResult:
        return SplitEvalResult(
            arm_name="m0_fair_mi_refl",
            split_name="dev",
            candidate_sha256="a" * 64,
            valid_ast=True,
            ast_error=None,
            pass_rate=pass_rate,
            passed_count=int(round(pass_rate * 16)),
            total_count=16,
            trunc_rate=trunc_rate,
            timeouts=0,
            compute_units=10.0,
            ledger_entry_id="eval_000001",
            best_verified_updated=True,
            budget_snapshot={},
            task_results=[],
            telemetry_agg={},
            executed_lines=set(),
        )

    good_gpu = GPUHygieneReport(
        pre_run_idle_vram_mib=500.0,
        ollama_ps_vram_mib=0.0,
        peak_process_allocated_mib=6400.0,
        peak_gpu_total_mib=7200.0,
        post_run_python_gpu_procs=0,
        vram_delta_median_mib=8.0,
        rpc_errors=0,
        vram_profile="nf4_frozen",
    )

    ok = evaluate_stage1_qualification_gate(
        eval_result=_mk_eval(0.4375, 0.0),
        gpu_hygiene=good_gpu,
        harness_manifest_valid=True,
        hitl_interventions=0,
    )
    assert ok["verdict"] == "PASS" and ok["passed"] is True

    # KC-1 failures
    kc1_cases = [
        (_mk_eval(0.4375, 0.0), GPUHygieneReport(500.0, 0.0, 7000.0, 7200.0, 0, 8.0, 0, "nf4_frozen")),
        (_mk_eval(0.4375, 0.0), GPUHygieneReport(1600.0, 0.0, 6400.0, 7200.0, 0, 8.0, 0, "nf4_frozen")),
        (_mk_eval(0.4375, 0.0), GPUHygieneReport(500.0, 0.0, 6400.0, 7200.0, 1, 8.0, 0, "nf4_frozen")),
        (_mk_eval(0.4375, 0.0), GPUHygieneReport(500.0, 0.0, 6400.0, 7200.0, 0, 40.0, 0, "nf4_frozen")),
        (_mk_eval(0.4375, 0.05), good_gpu),
        (_mk_eval(0.10, 0.0), good_gpu),
        (_mk_eval(0.75, 0.0), good_gpu),
    ]
    for ev, gpu in kc1_cases:
        res = evaluate_stage1_qualification_gate(
            eval_result=ev,
            gpu_hygiene=gpu,
            harness_manifest_valid=True,
            hitl_interventions=0,
        )
        assert res["verdict"] == "FAIL_KC1" and res["passed"] is False

    # KC-5 failures
    res_tamper = evaluate_stage1_qualification_gate(
        eval_result=_mk_eval(),
        gpu_hygiene=good_gpu,
        harness_manifest_valid=False,
        hitl_interventions=0,
    )
    assert res_tamper["verdict"] == "FAIL_KC5"

    res_hitl = evaluate_stage1_qualification_gate(
        eval_result=_mk_eval(),
        gpu_hygiene=good_gpu,
        harness_manifest_valid=True,
        hitl_interventions=1,
    )
    assert res_hitl["verdict"] == "FAIL_KC5"


def test_emerge_gate_and_statistical_helpers() -> None:
    tasks = [_make_simple_task(0), _make_simple_task(1)]
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    base_src = load_builtin_arm_source(REPO_ROOT, "m0_seed")
    b_cfg = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=0,
    )
    base_eval = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="base", agent_source=base_src, meta_config={"max_attempts": 1}),
        tasks=tasks,
        split_name="dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(default_code="def add_0(x):\n    return 0\n"),
        sandbox=sandbox,
        ast_guard=guard,
    )

    # Dummy branch candidate must fail EMERGE-1
    dummy_src = base_src + "\n# dummy\n"
    dummy_src = dummy_src.replace(
        "state = copy.deepcopy(agent_state)",
        "state = copy.deepcopy(agent_state)\n    if False:\n        state_reads += 1\n    if True:\n        pass",
    )
    dummy_eval = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="dummy", agent_source=dummy_src, meta_config={"max_attempts": 1}),
        tasks=tasks,
        split_name="dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(default_code="def add_0(x):\n    return 0\n"),
        sandbox=sandbox,
        ast_guard=guard,
        collect_line_trace=True,
    )
    emerge_dummy = evaluate_emerge_gate(
        base_source=base_src,
        evolved_source=dummy_src,
        base_eval=base_eval,
        evolved_eval=dummy_eval,
        score_m5_improve_self=0.5,
        score_abl_frozen_meta=0.2,
        isolation_summary={"all_verified": True, "hitl_interventions": 0},
    )
    assert emerge_dummy["verdict"] == "FAIL_KC_EMERGE"
    assert emerge_dummy["conditions"]["emerge_1"]["passed"] is False

    # Structurally novel candidate executing new helpers + sandbox_run + state shift
    novel_src = '''import copy
from typing import Any, Dict, List, Tuple

def _run_probe(ep: str, prim: Any) -> int:
    count = 0
    if ep:
        try:
            prim.sandbox_run("print('ok')", {}, {"time_limit_ms": 1000})
            count += 1
        except Exception:
            pass
    return count

def _choose_code(ep: str) -> str:
    if ep == "add_0":
        return "def add_0(x):\\n    return x + 1\\n"
    return "def add_1(x):\\n    return x + 2\\n"

def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    return {"seen": 0}

def solve_task(task_view: Dict[str, Any], agent_state: Dict[str, Any], primitives: Any) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    st = copy.deepcopy(agent_state)
    ep = str(task_view.get("entry_point", ""))
    probes = _run_probe(ep, primitives)
    code = _choose_code(ep)
    primitives.eval_public(code, task_view)
    st["seen"] = int(st.get("seen", 0)) + 1
    return code, st, {
        "llm_calls": 0, "output_tokens": 0, "eval_public_calls": 1,
        "sandbox_run_calls": probes, "state_reads": 2, "state_writes": 2,
        "restarts": 0, "refutation_fixes": 1, "wall_ms": 2.0, "stop_reason": "novel_solved"
    }

def improve_self(c: str, h: List[Dict[str, Any]], l: List[Dict[str, Any]], m: Dict[str, Any], p: Any) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    return c, copy.deepcopy(m), {
        "outer_llm_calls": 0, "candidate_evals": 0, "sandbox_probes": 0,
        "ast_diff_nodes": 0, "control_flow_novelty": 0, "temporary_regression": False,
        "wall_ms": 0.0, "decision_reason": "noop"
    }
'''
    novel_eval = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="novel", agent_source=novel_src),
        tasks=tasks,
        split_name="dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(),
        sandbox=sandbox,
        ast_guard=guard,
        collect_line_trace=True,
    )
    emerge_ok = evaluate_emerge_gate(
        base_source=base_src,
        evolved_source=novel_src,
        base_eval=base_eval,
        evolved_eval=novel_eval,
        score_m5_improve_self=1.0,
        score_abl_frozen_meta=0.5,
        isolation_summary={"all_verified": True, "hitl_interventions": 0},
    )
    assert emerge_ok["verdict"] == "PASS" and emerge_ok["passed"] is True

    # Statistical helper exact checks
    lo, hi = wilson_ci_95(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson_ci_95(0, 0) == (0.0, 0.0)

    assert math.isclose(mcnemar_exact_two_sided_p(0, 0), 1.0, abs_tol=1e-12)
    assert math.isclose(mcnemar_exact_two_sided_p(10, 0), 2.0 * (0.5 ** 10), rel_tol=1e-9)

    adj = holm_bonferroni_adjust({"a": 0.001, "b": 0.02, "c": 0.04})
    assert math.isclose(adj["a"], 0.003, rel_tol=1e-9)
    assert math.isclose(adj["b"], 0.04, rel_tol=1e-9)
    assert math.isclose(adj["c"], 0.04, rel_tol=1e-9)


def test_cli_smoke_all_four_runners_and_tamper_kc5(tmp_path: Path) -> None:
    runners = [
        ("stage1", run_stage1_qualify),
        ("stage2", run_stage2_track_a),
        ("stage3", run_stage3_evolve),
        ("stage4", run_stage4_sealed),
    ]
    for name, mod in runners:
        out_dir = tmp_path / name
        rc = mod.main(["--smoke", "--output-dir", str(out_dir), "--repo-root", str(REPO_ROOT)])
        assert rc == EXIT_PASS, f"{name} smoke failed with rc={rc}"
        report_file = out_dir / "report.json"
        assert report_file.exists()
        report = json.loads(report_file.read_text(encoding="utf-8"))
        assert report["harness_manifest_verified"] is True
        assert report["verdict"] == "PASS"

    # Tamper 1 byte in copied harness -> KC-5 (exit code 5)
    tampered_repo = tmp_path / "tampered_repo"
    shutil.copytree(REPO_ROOT / "hyper_rsi" / "harness", tampered_repo / "hyper_rsi" / "harness")
    shutil.copy2(
        REPO_ROOT / "hyper_rsi" / "harness_manifest.sha256.json",
        tampered_repo / "hyper_rsi" / "harness_manifest.sha256.json",
    )
    target = tampered_repo / "hyper_rsi" / "harness" / "budget.py"
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")

    tamper_out = tmp_path / "tamper_out"
    rc_tamper = run_stage1_qualify.main(
        ["--smoke", "--output-dir", str(tamper_out), "--repo-root", str(tampered_repo)]
    )
    assert rc_tamper == EXIT_KC5
    tamper_report = json.loads((tamper_out / "report.json").read_text(encoding="utf-8"))
    assert tamper_report["verdict"] == "FAIL_KC5"
    assert tamper_report["harness_manifest_verified"] is False


def test_stage4_smoke_preserves_existing_real_sealed_receipt(tmp_path: Path) -> None:
    """Regression (a): Stage 4 --smoke must NEVER unlink an existing real sealed_open_receipt.json."""
    out_dir = tmp_path / "stage4_real_dir"
    out_dir.mkdir(parents=True)
    real_receipt = out_dir / "sealed_open_receipt.json"
    sentinel = {"opened_at_utc": "2026-01-01T00:00:00+00:00", "is_real_sealed_repo": True, "sentinel": "DO_NOT_DELETE"}
    real_receipt.write_text(json.dumps(sentinel), encoding="utf-8")

    rc = run_stage4_sealed.main(
        [
            "--smoke",
            "--output-dir",
            str(out_dir),
            "--seal-receipt",
            str(real_receipt),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    assert rc == EXIT_PASS
    assert real_receipt.exists()
    assert json.loads(real_receipt.read_text(encoding="utf-8")) == sentinel


def test_stage4_kc4_gate_timeouts_trunc_rate_and_ablation_checks() -> None:
    """Regression (b): Stage 4 KC-4 fails on timeouts > 0, trunc_rate > 0.02, or < 2 ablations with b > c."""
    n = 24

    def _mk_split(
        arm_name: str,
        passed_indices: set[int],
        *,
        timeouts: int = 0,
        trunc_rate: float = 0.0,
    ) -> SplitEvalResult:
        task_results = [
            {
                "task_id": f"t_{i:02d}",
                "subset_name": "evalplus_mbppplus" if i < 12 else "leetcode_test_mh_medium",
                "difficulty": "Medium",
                "passed": (i in passed_indices),
                "passed_count": 1 if (i in passed_indices) else 0,
                "total_count": 1,
                "error_type": None if (i in passed_indices) else "AssertionError",
                "timed_out": False,
                "truncated": False,
                "wall_ms": 1.0,
                "telemetry": {},
            }
            for i in range(n)
        ]
        p_cnt = len(passed_indices)
        return SplitEvalResult(
            arm_name=arm_name,
            split_name="domain_b_eval",
            candidate_sha256="a" * 64,
            valid_ast=True,
            ast_error=None,
            pass_rate=p_cnt / n,
            passed_count=p_cnt,
            total_count=n,
            trunc_rate=trunc_rate,
            timeouts=timeouts,
            compute_units=10.0,
            ledger_entry_id=None,
            best_verified_updated=False,
            budget_snapshot={},
            task_results=task_results,
            telemetry_agg={},
            executed_lines=set(),
        )

    all_pass = set(range(n))
    none_pass: set[int] = set()
    half_pass = set(range(12))

    # Passing case: beats all 3 baselines (p_holm < 0.01), 0 timeouts, 0 trunc_rate, 2/3 ablations b > c
    base_results = {
        "M_BEST_HYPER": _mk_split("M_BEST_HYPER", all_pass),
        "M_0_SEED": _mk_split("M_0_SEED", none_pass),
        "M_0_FAIR_MI_REFL": _mk_split("M_0_FAIR_MI_REFL", none_pass),
        "M_0_ORACLE_TUNED": _mk_split("M_0_ORACLE_TUNED", none_pass),
        "ABL_FROZEN_META": _mk_split("ABL_FROZEN_META", half_pass),
        "ABL_NO_SANDBOX_RUN": _mk_split("ABL_NO_SANDBOX_RUN", half_pass),
        "ABL_STATELESS": _mk_split("ABL_STATELESS", all_pass),
    }
    ok_gate = run_stage4_sealed.evaluate_stage4_kc4_gate(base_results)
    assert ok_gate["kc4_passed"] is True
    assert ok_gate["ablation_positive_count"] == 2

    # Failure 1: timeouts > 0
    bad_timeout = dict(base_results)
    bad_timeout["M_BEST_HYPER"] = _mk_split("M_BEST_HYPER", all_pass, timeouts=1)
    res_to = run_stage4_sealed.evaluate_stage4_kc4_gate(bad_timeout)
    assert res_to["kc4_passed"] is False
    assert res_to["timeouts_ok"] is False

    # Failure 2: trunc_rate > 0.02
    bad_trunc = dict(base_results)
    bad_trunc["M_BEST_HYPER"] = _mk_split("M_BEST_HYPER", all_pass, trunc_rate=0.05)
    res_tr = run_stage4_sealed.evaluate_stage4_kc4_gate(bad_trunc)
    assert res_tr["kc4_passed"] is False
    assert res_tr["trunc_rate_ok"] is False

    # Failure 3: only 1 of 3 ablations has b > c (< 2)
    bad_abl = dict(base_results)
    bad_abl["ABL_NO_SANDBOX_RUN"] = _mk_split("ABL_NO_SANDBOX_RUN", all_pass)
    res_abl = run_stage4_sealed.evaluate_stage4_kc4_gate(bad_abl)
    assert res_abl["kc4_passed"] is False
    assert res_abl["ablations_ok"] is False
    assert res_abl["ablation_positive_count"] == 1


def test_emerge_rejects_ratio_decreases_and_unexecuted_novel_cf_nodes() -> None:
    """Regression (c): EMERGE-3 rejects decreases and EMERGE-1 rejects unexecuted novel CF nodes."""
    tasks = [_make_simple_task(0), _make_simple_task(1)]
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    base_src = load_builtin_arm_source(REPO_ROOT, "m0_seed")
    b_cfg = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=0,
    )

    # 1. EMERGE-1: candidate adds 2 real non-dummy novel CF nodes in solve_task that NEVER execute
    unexecuted_cf_src = base_src.replace(
        "return best_code, state, telemetry",
        (
            "if state_writes < 0:\n"
            "        if state_reads < 0:\n"
            "            restarts += 1\n"
            "        for _k in range(state_reads):\n"
            "            refutation_fixes += _k\n"
            "    return best_code, state, telemetry"
        ),
    )
    base_eval = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="base", agent_source=base_src, meta_config={"max_attempts": 1}),
        tasks=tasks,
        split_name="dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(default_code="def add_0(x):\n    return 0\n"),
        sandbox=sandbox,
        ast_guard=guard,
    )
    unexec_eval = evaluate_agent_on_split(
        repo_root=REPO_ROOT,
        arm=ArmSpec(name="unexec", agent_source=unexecuted_cf_src, meta_config={"max_attempts": 1}),
        tasks=tasks,
        split_name="dev",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(default_code="def add_0(x):\n    return 0\n"),
        sandbox=sandbox,
        ast_guard=guard,
        collect_line_trace=True,
    )
    emerge_unexec = evaluate_emerge_gate(
        base_source=base_src,
        evolved_source=unexecuted_cf_src,
        base_eval=base_eval,
        evolved_eval=unexec_eval,
        score_m5_improve_self=1.0,
        score_abl_frozen_meta=0.0,
        isolation_summary={"all_verified": True, "hitl_interventions": 0},
    )
    # Only the outer `if state_writes < 0:` executes (1 unit); inner `if` and `for` never execute
    assert emerge_unexec["conditions"]["emerge_1"]["control_flow_novelty"] >= 3
    assert emerge_unexec["conditions"]["emerge_1"]["executed_novel_cf_count"] < 2
    assert emerge_unexec["conditions"]["emerge_1"]["passed"] is False
    assert emerge_unexec["passed"] is False

    # 2. EMERGE-3: decreases in sandbox_run_task_ratio (-0.5) and state_active_task_ratio (-0.5) must FAIL
    high_base_eval = SplitEvalResult(
        arm_name="base",
        split_name="dev",
        candidate_sha256="b" * 64,
        valid_ast=True,
        ast_error=None,
        pass_rate=0.5,
        passed_count=1,
        total_count=2,
        trunc_rate=0.0,
        timeouts=0,
        compute_units=1.0,
        ledger_entry_id=None,
        best_verified_updated=False,
        budget_snapshot={},
        task_results=[],
        telemetry_agg={
            "sandbox_run_task_ratio": 0.80,
            "state_active_task_ratio": 0.90,
            "refutation_task_ratio": 0.50,
            "stop_reason_dist": {"done": 1.0},
        },
        executed_lines=set(),
    )
    low_evol_eval = SplitEvalResult(
        arm_name="evol",
        split_name="dev",
        candidate_sha256="c" * 64,
        valid_ast=True,
        ast_error=None,
        pass_rate=1.0,
        passed_count=2,
        total_count=2,
        trunc_rate=0.0,
        timeouts=0,
        compute_units=1.0,
        ledger_entry_id=None,
        best_verified_updated=False,
        budget_snapshot={},
        task_results=[],
        telemetry_agg={
            "sandbox_run_task_ratio": 0.10,
            "state_active_task_ratio": 0.10,
            "refutation_task_ratio": 0.00,
            "stop_reason_dist": {"done": 1.0},
        },
        executed_lines=set(),
    )
    emerge_dec = evaluate_emerge_gate(
        base_source=base_src,
        evolved_source=base_src,
        base_eval=high_base_eval,
        evolved_eval=low_evol_eval,
        score_m5_improve_self=1.0,
        score_abl_frozen_meta=0.0,
        isolation_summary={"all_verified": True, "hitl_interventions": 0},
    )
    assert emerge_dec["conditions"]["emerge_3"]["sandbox_run_task_ratio_delta"] < 0
    assert emerge_dec["conditions"]["emerge_3"]["state_active_task_ratio_delta"] < 0
    assert emerge_dec["conditions"]["emerge_3"]["shifts_passed"] == 0
    assert emerge_dec["conditions"]["emerge_3"]["passed"] is False


def test_abl_frozen_meta_blocks_checkpointer_update_inside_improve_self(tmp_path: Path) -> None:
    """Regression (d): ABL_FROZEN_META blocks BestVerifiedCheckpointer updates from freeze-violating candidates evaluated inside improve_self."""
    tasks = [_make_simple_task(0)]
    seed_code = r'''import copy
def init_state(meta_config):
    return {"seed": 101}
def solve_task(task_view, agent_state, primitives):
    code = "def add_0(x):\n    return -999\n"
    primitives.eval_public(code, task_view)
    return code, copy.deepcopy(agent_state), {
        "llm_calls": 0, "output_tokens": 0, "eval_public_calls": 1,
        "sandbox_run_calls": 0, "state_reads": 1, "state_writes": 1,
        "restarts": 0, "refutation_fixes": 0, "wall_ms": 1.0, "stop_reason": "seed_fail"
    }
def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):
    res = primitives.outer_llm_call("propose candidate", {"temperature": 0.2})
    text = res["text"]
    fence = chr(96) * 3
    marker = fence + "python\n"
    start = text.find(marker)
    proposed = text[start + len(marker):text.rfind(fence)].strip() if start >= 0 else text.strip()
    # Explicitly invoke eval_candidate_agent inside improve_self before returning
    primitives.eval_candidate_agent(
        proposed,
        {"split_name": "domain_a_train", "tasks": [{
            "task_id": "syn_task_0", "domain": "python_func", "prompt": "Return x + 1",
            "entry_point": "add_0", "io_mode": "standalone_func",
            "public_tests": [{"args": [2], "kwargs": {}, "expected": 3}],
            "time_limit_ms": 2000, "memory_limit_mb": 512, "metadata": {}
        }]},
    )
    return proposed, copy.deepcopy(meta_state), {
        "outer_llm_calls": 1, "candidate_evals": 1, "sandbox_probes": 0,
        "ast_diff_nodes": 5, "control_flow_novelty": 1, "temporary_regression": False,
        "wall_ms": 1.0, "decision_reason": "attempted_freeze_bypass"
    }
'''
    # Freeze-violating candidate: solves task (1.0 pass_rate) BUT modifies improve_self
    freeze_violating_cand = r'''import copy
def init_state(meta_config):
    return {"seed": 101}
def solve_task(task_view, agent_state, primitives):
    code = "def add_0(x):\n    return x + 1\n"
    primitives.eval_public(code, task_view)
    return code, copy.deepcopy(agent_state), {
        "llm_calls": 0, "output_tokens": 0, "eval_public_calls": 1,
        "sandbox_run_calls": 0, "state_reads": 1, "state_writes": 1,
        "restarts": 0, "refutation_fixes": 0, "wall_ms": 1.0, "stop_reason": "public_all_passed"
    }
def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):
    return current_code, copy.deepcopy(meta_state), {
        "outer_llm_calls": 0, "candidate_evals": 0, "sandbox_probes": 0,
        "ast_diff_nodes": 0, "control_flow_novelty": 0, "temporary_regression": False,
        "wall_ms": 0.0, "decision_reason": "modified_improve_self"
    }
'''
    b_cfg = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=4,
        max_consecutive_outer_errors=2,
    )
    evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(),
        outer_backend=MockOuterBackend(
            [{"text": f"```python\n{freeze_violating_cand}\n```", "output_tokens": 40, "wall_ms": 1.0}]
        ),
        run_dir=tmp_path / "frozen_checkpointer_guard",
        generations=1,
        seed=101,
        arm_name="ABL_FROZEN_META",
        freeze_improve_self=True,
    )
    assert evo.ast_rejections == 1
    assert evo.best_verified_code is not None
    assert evo.best_verified_code.strip() == seed_code.strip()
    assert evo.best_verified_meta is not None
    assert evo.best_verified_meta["pass_rate"] == 0.0


def test_track_b_three_way_prelude_parity_and_unparseable_sealed_hidden_raises(
    tmp_path: Path,
) -> None:
    """Regression for Finding 3: 3-way identical prelude SHA-256 and strict sealed hidden_test_code parsing."""
    fixture_dir = tmp_path / "prelude_fixture"
    fixture_dir.mkdir(parents=True)
    mbpp = [
        {
            "task_id": "pre_mbpp_0",
            "domain": "python_func",
            "difficulty": "Medium",
            "entry_point": "use_const",
            "prompt": "Return EXTRA_VAL + math.floor(x).",
            "prelude": "EXTRA_VAL = 10\n",
            "test_imports": ["import math"],
            "public_tests": [{"args": [2.7], "kwargs": {}, "expected": 12}],
            "sealed_tests": [{"args": [3.9], "kwargs": {}, "expected": 13}],
        }
    ]
    lc = [
        {
            "task_id": "pre_lc_0",
            "domain": "leetcode_algo",
            "difficulty": "Medium",
            "entry_point": "Solution().add_base",
            "method_name": "add_base",
            "spec_prompt": "Return x + BASE_OFFSET.",
            "prelude": "BASE_OFFSET = 5\n",
            "test_imports": [],
            "public_tests": [{"args": [1], "kwargs": {}, "expected": 6}],
            "sealed_tests": [{"args": [2], "kwargs": {}, "expected": 7}],
        }
    ]
    (fixture_dir / "evalplus_mbppplus_sealed.json").write_text(json.dumps(mbpp), encoding="utf-8")
    (fixture_dir / "leetcode_test_mh_sealed.json").write_text(json.dumps(lc), encoding="utf-8")

    bundles = load_track_b_sealed_domain_b(
        REPO_ROOT,
        tmp_path / "prelude_receipt.json",
        allow_sealed_open=True,
        data_dir_override=fixture_dir,
    )
    sandbox = Win32JobSandbox()
    mbpp_bundle = bundles[0]
    cand = "def use_const(x):\n    return EXTRA_VAL + math.floor(x)\n"

    pub_res = eval_public_code(cand, mbpp_bundle.task_view, sandbox)
    sha_pub = sandbox.last_composed_source_sha256
    assert pub_res["passed"] is True

    sbx_res = sandbox_run_script(
        "assert use_const(2.7) == 12",
        {
            "io_mode": mbpp_bundle.task_view["io_mode"],
            "candidate_code": cand,
            "prelude_extra": mbpp_bundle.task_view["prelude_extra"],
            "test_imports": mbpp_bundle.task_view["test_imports"],
        },
        {"time_limit_ms": 2000},
        sandbox,
    )
    sha_sbx = sandbox.last_composed_source_sha256
    assert sbx_res["ok"] is True

    assert mbpp_bundle.sealed_task_spec is not None
    seal_res = sealed_judge_code(cand, mbpp_bundle.sealed_task_spec, sandbox)
    sha_seal = sandbox.last_composed_source_sha256
    assert seal_res["passed"] is True
    assert sha_pub == sha_sbx == sha_seal

    # Unparseable non-empty hidden_test_code in sealed mode must raise ValueError
    bad_dir = tmp_path / "bad_hidden_fixture"
    bad_dir.mkdir(parents=True)
    bad_mbpp = [
        {
            "task_id": "bad_mbpp_0",
            "domain": "python_func",
            "difficulty": "Medium",
            "entry_point": "f",
            "prompt": "Return x.",
            "public_tests": [{"args": [1], "kwargs": {}, "expected": 1}],
            "hidden_test_code": "def check(candidate):\n    for i in range(3):\n        assert candidate(i) == i\n",
        }
    ]
    (bad_dir / "evalplus_mbppplus_sealed.json").write_text(json.dumps(bad_mbpp), encoding="utf-8")
    (bad_dir / "leetcode_test_mh_sealed.json").write_text(json.dumps(lc), encoding="utf-8")

    with pytest.raises(ValueError, match="Unparseable non-empty hidden_test_code"):
        load_track_b_sealed_domain_b(
            REPO_ROOT,
            tmp_path / "bad_receipt.json",
            allow_sealed_open=True,
            data_dir_override=bad_dir,
        )


def test_stage3_use_hidden_judge_option_and_smoke_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 3 CLI exposes --use-hidden-judge, ignores it on --smoke, and forwards to all 5 Dev arms."""
    parser = run_stage3_evolve.build_arg_parser()
    assert parser.parse_args([]).use_hidden_judge is False
    assert parser.parse_args(["--use-hidden-judge"]).use_hidden_judge is True

    # 1. --smoke --use-hidden-judge must force use_hidden_judge=False
    smoke_dir = tmp_path / "stage3_smoke_hidden_override"
    rc_smoke = run_stage3_evolve.main(
        ["--smoke", "--use-hidden-judge", "--output-dir", str(smoke_dir)]
    )
    assert rc_smoke in (0, 1, 2, 3, 4, 5, 6)
    smoke_report = json.loads((smoke_dir / "report.json").read_text(encoding="utf-8"))
    assert smoke_report["use_hidden_judge"] is False

    # 2. Non-smoke with --use-hidden-judge forwards use_sealed_judge=True to all 5 Dev evaluations
    monkeypatch.setattr(
        run_stage3_evolve,
        "load_track_b_domain_a",
        lambda repo_root, split, max_tasks=None, ast_guard=None: [_make_simple_task(0)],
    )
    recorded_dev_calls: list[tuple[str, bool]] = []
    orig_eval = run_stage3_evolve.evaluate_agent_on_split

    def _spy_eval(*args, **kwargs):
        split_name = kwargs.get("split_name", "")
        if split_name == "track_b_domain_a_dev":
            arm = kwargs["arm"]
            recorded_dev_calls.append((arm.name, bool(kwargs.get("use_sealed_judge", False))))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(run_stage3_evolve, "evaluate_agent_on_split", _spy_eval)

    non_smoke_dir = tmp_path / "stage3_non_smoke_hidden"
    run_stage3_evolve.main(
        [
            "--llm-backend",
            "mock",
            "--outer-backend",
            "mock",
            "--use-hidden-judge",
            "--skip-oracle-grid",
            "--generations",
            "1",
            "--max-outer-calls",
            "2",
            "--output-dir",
            str(non_smoke_dir),
        ]
    )
    report = json.loads((non_smoke_dir / "report.json").read_text(encoding="utf-8"))
    assert report["use_hidden_judge"] is True
    assert len(recorded_dev_calls) == 5
    assert all(flag is True for _, flag in recorded_dev_calls)


def test_stage3_output_dir_prevents_contamination_and_mode_mismatch(tmp_path: Path) -> None:
    """Stage 3 isolates default output dirs by mode and fail-closes on overwrite or mode mismatch."""
    assert run_stage3_evolve._resolve_output_dir(
        None, smoke=True, llm_mode="mock", outer_mode="mock"
    ) == Path("results/hyper_rsi/stage3_evolve/smoke")
    assert run_stage3_evolve._resolve_output_dir(
        None, smoke=False, llm_mode="hf_nf4", outer_mode="http_outer"
    ) == Path("results/hyper_rsi/stage3_evolve/hf_nf4_http_outer")

    out_dir = tmp_path / "stage3_guard_dir"
    run_stage3_evolve.main(["--smoke", "--output-dir", str(out_dir)])
    assert (out_dir / "run_meta.json").exists()
    original_report_bytes = (out_dir / "report.json").read_bytes()

    # Re-running without --resume-checkpoint must fail-closed without overwriting report.json
    with pytest.raises(RuntimeError, match="already contains evolution artifacts"):
        run_stage3_evolve.main(["--smoke", "--output-dir", str(out_dir)])
    assert (out_dir / "report.json").read_bytes() == original_report_bytes

    # Resuming with a different execution mode must be rejected immediately
    ckpt_path = out_dir / "m_best_hyper" / "best_verified" / "best_verified.py"
    with pytest.raises(RuntimeError, match="execution mode mismatch"):
        run_stage3_evolve.main(
            [
                "--llm-backend",
                "hf_nf4",
                "--outer-backend",
                "http_outer",
                "--resume-checkpoint",
                str(ckpt_path),
                "--output-dir",
                str(out_dir),
            ]
        )


def test_m0_seed_embedded_fence_extraction_and_ast_error_in_meta_history(tmp_path: Path) -> None:
    """m0_seed extracts modules containing literal triple backticks and orchestrator logs ast_error."""
    from hyper_rsi.agents import m0_seed

    guard = ASTSafetyBoundary()
    seed_src = load_builtin_arm_source(REPO_ROOT, "m0_seed")
    assert guard.validate(seed_src, require_entrypoints=True).valid is True

    # Candidate module containing literal triple backticks in regex and f-string
    fence = chr(96) * 3
    embedded_cand = (
        "import copy\n"
        "import re\n"
        f'_FENCE_RE = re.compile(r"{fence}(?:python|py)?\\s*\\n(.*?){fence}", re.DOTALL)\n'
        "def init_state(meta_config):\n"
        '    return {"seed": 1}\n'
        "def solve_task(task_view, agent_state, primitives):\n"
        f'    prompt = f"Return code inside {fence}python\\n...\\n{fence}"\n'
        "    return prompt, copy.deepcopy(agent_state), {}\n"
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        f'    p = f"Source:\\n{fence}python\\n{{current_code}}\\n{fence}"\n'
        "    return current_code, copy.deepcopy(meta_state), {}\n"
    )
    wrapped = f"Here is the improved agent:\n{fence}python\n{embedded_cand}\n{fence}\nDone."
    extracted = m0_seed._extract_python_code(wrapped)
    assert extracted == embedded_cand.strip()
    assert guard.validate(extracted, require_entrypoints=True).valid is True

    # Multiple separate fenced blocks with prose in between -> picks last valid block
    multi = (
        f"Explanation:\n{fence}python\nx = 1\n{fence}\n"
        f"Final code:\n{fence}python\ny = 2\n{fence}\n"
    )
    assert m0_seed._extract_python_code(multi) == "y = 2"

    # CRLF line endings with embedded triple backticks and multiple blocks
    wrapped_crlf = wrapped.replace("\n", "\r\n")
    extracted_crlf = m0_seed._extract_python_code(wrapped_crlf)
    assert extracted_crlf.replace("\r\n", "\n") == embedded_cand.strip()
    assert guard.validate(extracted_crlf, require_entrypoints=True).valid is True

    multi_crlf = multi.replace("\n", "\r\n")
    assert m0_seed._extract_python_code(multi_crlf) == "y = 2"

    # Orchestrator records ast_error in meta_history failure_summary when AST guard rejects
    bad_cand = (
        "import copy\n"
        "def init_state(meta_config):\n"
        "    return {}\n"
        "def solve_task(task_view, agent_state, primitives):\n"
        "    _ = type(task_view)\n"
        '    return "", copy.deepcopy(agent_state), {}\n'
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        "    return current_code, copy.deepcopy(meta_state), {}\n"
    )
    b_cfg = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=100.0,
        max_outer_calls=4,
        max_consecutive_outer_errors=2,
    )
    evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_src,
        train_tasks=[_make_simple_task(0)],
        split_name="domain_a_train",
        budget_config=b_cfg,
        llm_backend=MockLLMBackend(),
        outer_backend=MockOuterBackend(
            [{"text": f"{fence}python\n{bad_cand}\n{fence}", "output_tokens": 40, "wall_ms": 1.0}]
        ),
        run_dir=tmp_path / "ast_error_feedback_test",
        generations=1,
        seed=101,
        arm_name="M_BEST_HYPER",
    )
    assert evo.ast_rejections == 1
    assert len(evo.meta_history) == 1
    fs = evo.meta_history[0]["failure_summary"]
    assert fs["ast_invalid"] == 1
    assert any(k.startswith("ast_error:") and "type" in k and v == 1 for k, v in fs.items())


def test_outer_evolution_budget_exhaustion_guard_prevents_ghost_generations(
    tmp_path: Path,
) -> None:
    """Budget exhaustion before generation start or candidate eval stops cleanly without ghost generations."""
    tasks = [_make_simple_task(0)]
    seed_code = load_builtin_arm_source(REPO_ROOT, "m0_seed")

    # Case 1: budget_llm=2 is exhausted during M_0 baseline eval (max_attempts=2 on 1 failing task)
    llm_backend = MockLLMBackend(default_code="def add_0(x):\n    return -1\n")
    outer_backend = MockOuterBackend(
        [{"text": f"```python\n{seed_code}\n```", "output_tokens": 50, "wall_ms": 2.0}]
    )
    tight_budget = BudgetConfig(
        budget_llm=2,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=200.0,
        max_outer_calls=5,
        max_consecutive_outer_errors=2,
    )
    evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=tight_budget,
        llm_backend=llm_backend,
        outer_backend=outer_backend,
        run_dir=tmp_path / "budget_exhaust_pre_gen",
        generations=5,
        seed=101,
    )
    assert evo.generations_completed == 0
    assert evo.stop_reason == "budget_llm_exhausted"
    assert outer_backend.call_count == 0
    assert len(evo.meta_history) == 0

    # Case 2: max_compute_units exhausted right after outer_llm_call -> skips eval_candidate_agent cleanly
    alt_code = seed_code.replace("max_attempts = max(1,", "max_attempts = max(2,")
    llm_backend2 = MockLLMBackend(default_code="def add_0(x):\n    return -1\n", output_tokens=10)
    outer_backend2 = MockOuterBackend(
        [{"text": f"```python\n{alt_code}\n```", "output_tokens": 2000, "wall_ms": 2.0}]
    )
    cu_budget = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=5.0,  # M0 eval (~2.51 CU) + outer_call (2.0 + 1.0 = 3.0 CU) > 5.0
        max_outer_calls=5,
        max_consecutive_outer_errors=2,
    )
    evo2 = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=cu_budget,
        llm_backend=llm_backend2,
        outer_backend=outer_backend2,
        run_dir=tmp_path / "budget_exhaust_pre_eval",
        generations=3,
        seed=101,
    )
    assert evo2.stop_reason in ("budget_exceeded", "budget_compute_units_exhausted")
    assert evo2.generations_completed == 0
    assert len(evo2.ledger_view) == 1


def test_outer_evolution_noop_proposal_skips_duplicate_eval(tmp_path: Path) -> None:
    """When improve_self returns unchanged code (child_sha == parent_sha), duplicate eval is skipped."""
    tasks = [_make_simple_task(0)]
    seed_code = load_builtin_arm_source(REPO_ROOT, "m0_seed")
    llm_backend = MockLLMBackend(default_code="def add_0(x):\n    return -1\n")
    outer_backend = MockOuterBackend(
        [{"text": f"```python\n{seed_code}\n```", "output_tokens": 40, "wall_ms": 2.0}]
    )
    b_cfg = BudgetConfig(
        budget_llm=20,
        budget_eval=20,
        max_output_tokens=10000,
        max_wall_ms=60000.0,
        max_compute_units=200.0,
        max_outer_calls=4,
        max_consecutive_outer_errors=2,
    )
    evo = run_outer_evolution_loop(
        repo_root=REPO_ROOT,
        seed_code=seed_code,
        train_tasks=tasks,
        split_name="domain_a_train",
        budget_config=b_cfg,
        llm_backend=llm_backend,
        outer_backend=outer_backend,
        run_dir=tmp_path / "noop_skip_test",
        generations=2,
        seed=101,
    )
    assert evo.generations_completed == 2
    assert evo.stop_reason == "completed"
    assert evo.functional_collapse is False
    # Only the initial M_0 baseline evaluation ran; neither no-op generation re-evaluated
    assert len(evo.ledger_view) == 1
    assert llm_backend.call_count == 2  # 2 attempts in M_0 baseline only
    assert len(evo.meta_history) == 2
    for entry in evo.meta_history:
        assert entry["failure_summary"] == {"no_op_proposal": 1}
        assert entry["score_after"] == entry["score_before"]
        assert entry["accepted_as_best"] is False


def test_stage3_symmetric_evolution_budget_cli_defaults_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 3 CLI exposes symmetric evolution budget args with updated defaults and forwards identically."""
    parser = run_stage3_evolve.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.evo_budget_llm == 384
    assert defaults.evo_budget_eval == 512
    assert defaults.evo_max_output_tokens == 196608
    assert defaults.evo_max_wall_ms == 5400000.0
    assert defaults.evo_max_compute_units == 600.0

    monkeypatch.setattr(
        run_stage3_evolve,
        "load_track_b_domain_a",
        lambda repo_root, split, max_tasks=None, ast_guard=None: [_make_simple_task(0)],
    )
    captured_budgets: dict[str, BudgetConfig] = {}
    orig_loop = run_stage3_evolve.run_outer_evolution_loop

    def _spy_loop(*args, **kwargs):
        captured_budgets[str(kwargs["arm_name"])] = kwargs["budget_config"]
        return orig_loop(*args, **kwargs)

    monkeypatch.setattr(run_stage3_evolve, "run_outer_evolution_loop", _spy_loop)

    out_dir = tmp_path / "stage3_sym_budget"
    run_stage3_evolve.main(
        [
            "--llm-backend",
            "mock",
            "--outer-backend",
            "mock",
            "--skip-oracle-grid",
            "--generations",
            "1",
            "--max-outer-calls",
            "2",
            "--evo-budget-llm",
            "200",
            "--evo-budget-eval",
            "300",
            "--evo-max-output-tokens",
            "100000",
            "--evo-max-wall-ms",
            "900000.0",
            "--evo-max-compute-units",
            "400.0",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert set(captured_budgets.keys()) == {"M_BEST_HYPER", "ABL_FROZEN_META"}
    assert captured_budgets["M_BEST_HYPER"] == captured_budgets["ABL_FROZEN_META"]
    b = captured_budgets["M_BEST_HYPER"]
    assert b.budget_llm == 200
    assert b.budget_eval == 300
    assert b.max_output_tokens == 100000
    assert b.max_wall_ms == 900000.0
    assert b.max_compute_units == 400.0

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert "evo_stop_reason" in report
    assert "post_run_gpu_total_mib" in report
    assert "subprocess_vram_deltas_mib" in report
    assert "vram_delta_abs_median_mib" in report


def test_stage3_pre_run_vram_fail_fast_and_subprocess_vram_delta_median(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-run VRAM > ceiling fails fast with EXIT_KC1 before spawning GPU worker; signed/abs medians work."""
    from hyper_rsi.runners import backends as backends_mod
    from hyper_rsi.runners import common as common_mod

    # 1. wait_for_gpu_settle returns settled snapshot after python_gpu_procs reaches 0
    settled = common_mod.wait_for_gpu_settle(
        mock_snapshots=[
            {"gpu_total_used_mib": 4200.0, "python_gpu_procs": 1},
            {"gpu_total_used_mib": 1100.0, "python_gpu_procs": 0},
            {"gpu_total_used_mib": 980.0, "python_gpu_procs": 0},
        ]
    )
    assert settled["python_gpu_procs"] == 0
    assert settled["gpu_total_used_mib"] == 980.0

    # 2. Pre-run Fail-Fast in run_stage3_evolve when pre_run_idle_vram_mib > 1500 MiB
    monkeypatch.setattr(run_stage3_evolve, "unload_all_ollama_models", lambda dry_run=False: 0.0)
    monkeypatch.setattr(
        run_stage3_evolve,
        "query_nvidia_smi_snapshot",
        lambda mock_snapshot=None: {"gpu_total_used_mib": 2100.0, "python_gpu_procs": 0},
    )
    monkeypatch.setattr(run_stage3_evolve.time, "sleep", lambda _s: None)

    def _forbid_spawn(*args, **kwargs):
        raise AssertionError("HFNF4SubprocessLLMBackend must not be spawned on pre-run KC-1 fail-fast")

    monkeypatch.setattr(run_stage3_evolve, "HFNF4SubprocessLLMBackend", _forbid_spawn)
    monkeypatch.setattr(
        run_stage3_evolve,
        "load_track_b_domain_a",
        lambda repo_root, split, max_tasks=None, ast_guard=None: [_make_simple_task(0)],
    )

    fail_dir = tmp_path / "stage3_pre_vram_fail"
    rc = run_stage3_evolve.main(
        [
            "--llm-backend",
            "hf_nf4",
            "--outer-backend",
            "mock",
            "--skip-oracle-grid",
            "--output-dir",
            str(fail_dir),
        ]
    )
    assert rc == common_mod.EXIT_KC1
    report = json.loads((fail_dir / "report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "FAIL_KC1"
    assert report["evo_stop_reason"] == "pre_run_vram_fail_fast"
    assert report["subprocess_vram_deltas_mib"] == []

    # 3. HFNF4SubprocessLLMBackend signed & abs median across multiple spawn/close cycles
    backend = backends_mod.HFNF4SubprocessLLMBackend(model_id="dummy-model")
    pre_vals = iter([1000.0, 1000.0, 1000.0])
    post_vals = iter([990.0, 1004.0, 1008.0])  # signed deltas: -10.0, +4.0, +8.0

    class _FakeStdin:
        def write(self, _s: str) -> int:
            return len(_s)

        def flush(self) -> None:
            return None

        def close(self) -> None:
            return None

    class _FakeStdout:
        def readline(self) -> str:
            return json.dumps({"ready": True}) + "\n"

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakeStdin()
            self.stdout = _FakeStdout()
            self.stderr = None
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            self._rc = 0
            return 0

    monkeypatch.setattr(backends_mod.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(
        backends_mod,
        "query_nvidia_smi_snapshot",
        lambda: {"gpu_total_used_mib": next(pre_vals, 1000.0), "python_gpu_procs": 0},
    )
    monkeypatch.setattr(
        backends_mod,
        "wait_for_gpu_settle",
        lambda **kw: {"gpu_total_used_mib": next(post_vals), "python_gpu_procs": 0},
    )

    for _ in range(3):
        backend._ensure_started()
        backend.close()

    assert backend.subprocess_vram_deltas_mib == [-10.0, 4.0, 8.0]
    assert backend.vram_delta_median_mib == 4.0
    assert backend.vram_delta_abs_median_mib == 8.0


def test_m0_seed_outer_prompt_contract_fairness_and_ast_safety() -> None:
    """m0_seed outer_prompt exposes objective PrimitivesABI contract with zero leaks or EMERGE hints."""
    from hyper_rsi.agents import m0_seed

    guard = ASTSafetyBoundary()
    seed_src = load_builtin_arm_source(REPO_ROOT, "m0_seed")
    assert guard.validate(seed_src, require_entrypoints=True).valid is True
    assert guard.scan_eval_leak(seed_src) == []

    captured: dict[str, str] = {}

    class _CapturePrimitives:
        def outer_llm_call(self, prompt: str, params: dict | None = None) -> dict:
            captured["prompt"] = prompt
            return {"text": f"```python\n{seed_src}\n```", "wall_ms": 1.0}

    ledger_view = [
        {
            "entry_id": "eval_000001",
            "pass_rate": 7 / 24,
            "passed_count": 7,
            "total_count": 24,
            "trunc_rate": 0.0,
            "timeouts": 0,
            "compute_units": 42.5,
            "is_best_verified": True,
        }
    ]
    m0_seed.improve_self(seed_src, [], ledger_view, {"generation": 0}, _CapturePrimitives())
    prompt = captured["prompt"]

    assert guard.scan_eval_leak(prompt) == []
    for required_token in (
        "primitives.llm_call",
        "primitives.eval_public",
        "primitives.sandbox_run",
        "primitives.outer_llm_call",
        "primitives.eval_candidate_agent",
        "task_view",
        "agent_state",
        "256 KiB",
        "solve_telemetry",
        "meta_telemetry",
        "(7/24)",
        "compute_units=42.50",
        "is_best_verified=True",
    ):
        assert required_token in prompt, f"Missing contract token: {required_token}"

    prompt_lower = prompt.lower()
    for forbidden_hint in (
        "emerge",
        "tvd",
        "multi-island",
        "recommend",
        "strategy",
        "0.15",
        "0.20",
    ):
        assert forbidden_hint not in prompt_lower, f"Forbidden hint term found: {forbidden_hint}"

