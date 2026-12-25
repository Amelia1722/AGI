"""CPU-only Stage 0 unit tests for hyper_rsi (RFC_M2_TRUE_2ND_ORDER_META_RSI v1.1)."""

import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from hyper_rsi.agents import m0_fair_mi_refl, m0_seed
from hyper_rsi.harness import (
    ASTSafetyBoundary,
    BestVerifiedCheckpointer,
    BudgetConfig,
    BudgetExceededError,
    BudgetLedger,
    DisabledPrimitiveError,
    EvalLeakError,
    EvaluationLedger,
    HarnessPrimitives,
    HarnessTamperedError,
    IsolationViolationError,
    LedgerIntegrityError,
    OuterCallLimitError,
    OuterPrimitivesRuntime,
    ProposerIsolationVerifier,
    RecursiveOuterCallError,
    Win32JobSandbox,
    assert_schema_keys,
    compose_candidate_source,
    composed_source_sha256,
    compute_ast_control_flow_diff,
    compute_function_ast_sha256,
    eval_public_code,
    sandbox_run_script,
    sealed_judge_code,
    validate_json_state,
    verify_harness_manifest,
    write_harness_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HYPER_RSI_ROOT = REPO_ROOT / "hyper_rsi"


class _MockLLMBackend:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((prompt, dict(params)))
        if len(self._responses) > 1:
            return dict(self._responses.pop(0))
        return dict(self._responses[0])


class _MockOuterBackend:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((prompt, dict(params)))
        if len(self._responses) > 1:
            return dict(self._responses.pop(0))
        return dict(self._responses[0])


def _minimal_valid_agent(extra_body: str = "") -> str:
    return (
        "def init_state(meta_config):\n"
        "    return {'seed': 1}\n\n"
        "def solve_task(task_view, agent_state, primitives):\n"
        f"{extra_body}"
        "    return '', agent_state, {'stop_reason': 'ok'}\n\n"
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        "    return current_code, meta_state, {'decision_reason': 'noop'}\n"
    )


def test_cleanroom_no_legacy_or_pickle_imports() -> None:
    forbidden_roots = {"m2_hyper_rsi", "archive", "app", "ulla", "pickle", "torch"}
    py_files = sorted(
        p for p in HYPER_RSI_ROOT.rglob("*.py") if "__pycache__" not in p.parts
    )
    assert len(py_files) >= 10
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"{py_path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"{py_path} imports from {node.module}"


def test_ast_guard_accepts_seed_and_baseline() -> None:
    guard = ASTSafetyBoundary()
    seed_src = (HYPER_RSI_ROOT / "agents" / "m0_seed.py").read_text(encoding="utf-8")
    fair_src = (HYPER_RSI_ROOT / "agents" / "m0_fair_mi_refl.py").read_text(
        encoding="utf-8"
    )
    res_seed = guard.validate(seed_src, require_entrypoints=True)
    res_fair = guard.validate(fair_src, require_entrypoints=True)
    assert res_seed.valid, res_seed.error
    assert res_fair.valid, res_fair.error


def test_ast_guard_blocks_forbidden_imports_builtins_and_dunders() -> None:
    guard = ASTSafetyBoundary()
    bad_snippets = [
        "import os\n" + _minimal_valid_agent(),
        "import subprocess\n" + _minimal_valid_agent(),
        "import pickle\n" + _minimal_valid_agent(),
        _minimal_valid_agent("    eval('1+1')\n"),
        _minimal_valid_agent("    exec('x=1')\n"),
        _minimal_valid_agent("    open('x.txt')\n"),
        _minimal_valid_agent("    __import__('os')\n"),
        _minimal_valid_agent("    getattr(agent_state, 'keys')\n"),
        _minimal_valid_agent("    x = ().__class__.__bases__\n"),
        _minimal_valid_agent("    x = solve_task.__globals__\n"),
        _minimal_valid_agent("    x = __builtins__\n"),
    ]
    for snippet in bad_snippets:
        res = guard.validate(snippet, require_entrypoints=True)
        assert not res.valid, f"Expected AST rejection for:\n{snippet}"

    # Safe class __init__ and >320 statements are accepted (no 320-stmt cap)
    many_stmts = "\n".join(f"    x{i} = {i}" for i in range(340))
    valid_large = (
        "class Helper:\n"
        "    def __init__(self, val):\n"
        "        self.val = val\n\n"
        "def init_state(meta_config):\n"
        "    h = Helper(1)\n"
        "    return {'v': h.val}\n\n"
        "def solve_task(task_view, agent_state, primitives):\n"
        f"{many_stmts}\n"
        "    return '', agent_state, {}\n\n"
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        "    return current_code, meta_state, {}\n"
    )
    res_large = guard.validate(valid_large, require_entrypoints=True)
    assert res_large.valid, res_large.error

    # >2500 lines rejected
    too_many_lines = _minimal_valid_agent() + ("\n# pad" * 2505)
    res_too_long = guard.validate(too_many_lines, require_entrypoints=True)
    assert not res_too_long.valid
    assert "max_lines" in (res_too_long.error or "")


def test_eval_leak_scanner_code_and_comments() -> None:
    guard = ASTSafetyBoundary()
    terms = (
        "evalplus_mbppplus_sealed",
        "leetcode_test_mh_sealed",
        "holdout16b_sym_worlds_sealed",
    )
    for term in terms:
        lit_src = _minimal_valid_agent(f"    s = '{term}'\n")
        cmt_src = f"# reference to {term}\n" + _minimal_valid_agent()
        assert term in guard.scan_eval_leak(lit_src)
        assert term in guard.scan_eval_leak(cmt_src)
        assert not guard.validate(lit_src, require_entrypoints=True).valid
        assert not guard.validate(cmt_src, require_entrypoints=True).valid


def test_ast_control_flow_diff_filters_dummy_and_preserves_real_novelty() -> None:
    base = (
        "def init_state(meta_config):\n"
        "    return {'x': 1}\n\n"
        "def solve_task(task_view, agent_state, primitives):\n"
        "    label = 'alpha'\n"
        "    return label, agent_state, {}\n\n"
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        "    return current_code, meta_state, {}\n"
    )
    # 1) Literal tweak + dummy branches + unreachable dead helper => control_flow_novelty == 0
    gaming_cand = (
        "def _dead_helper(z):\n"
        "    if z > 0:\n"
        "        for i in range(z):\n"
        "            pass\n"
        "    return z\n\n"
        "def init_state(meta_config):\n"
        "    return {'x': 999}\n\n"
        "def solve_task(task_view, agent_state, primitives):\n"
        "    label = 'beta'\n"
        "    if True:\n"
        "        pass\n"
        "    if False:\n"
        "        for k in range(10):\n"
        "            pass\n"
        "    return label, agent_state, {}\n\n"
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        "    return current_code, meta_state, {}\n"
    )
    diff_gaming = compute_ast_control_flow_diff(base, gaming_cand)
    assert diff_gaming["control_flow_novelty"] == 0
    assert diff_gaming["new_reachable_functions"] == []
    assert diff_gaming["dummy_branches_filtered"] >= 2

    # 2) Real reachable helper + real dynamic branch => control_flow_novelty >= 2
    real_cand = (
        "def _score_candidate(val):\n"
        "    if val:\n"
        "        return 1\n"
        "    return 0\n\n"
        "def init_state(meta_config):\n"
        "    return {'x': 1}\n\n"
        "def solve_task(task_view, agent_state, primitives):\n"
        "    label = 'alpha'\n"
        "    if agent_state.get('x'):\n"
        "        _score_candidate(label)\n"
        "    return label, agent_state, {}\n\n"
        "def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):\n"
        "    return current_code, meta_state, {}\n"
    )
    diff_real = compute_ast_control_flow_diff(base, real_cand)
    assert diff_real["control_flow_novelty"] >= 2
    assert "_score_candidate" in diff_real["new_reachable_functions"]

    # 3) compute_function_ast_sha256: comment/whitespace invariance vs logic sensitivity
    base_commented = base.replace("label = 'alpha'", "# comment\n    label  =  'alpha'")
    assert compute_function_ast_sha256(base, "solve_task") == compute_function_ast_sha256(
        base_commented, "solve_task"
    )
    assert compute_function_ast_sha256(base, "solve_task") != compute_function_ast_sha256(
        real_cand, "solve_task"
    )


def test_budget_ledger_cache_hit_and_cutoffs() -> None:
    cfg = BudgetConfig(
        budget_llm=4,
        budget_eval=4,
        max_output_tokens=1000,
        max_wall_ms=5000.0,
        max_compute_units=20.0,
    )
    l_miss = BudgetLedger(cfg)
    l_hit = BudgetLedger(cfg)
    cu_miss = l_miss.charge_llm(output_tokens=200, wall_ms=50.0, cache_hit=False)
    cu_hit = l_hit.charge_llm(output_tokens=200, wall_ms=50.0, cache_hit=True)
    assert cu_miss == cu_hit
    assert l_miss.snapshot()["llm_calls"] == l_hit.snapshot()["llm_calls"] == 1
    assert l_miss.snapshot()["output_tokens"] == l_hit.snapshot()["output_tokens"] == 200
    assert l_miss.snapshot()["compute_units"] == l_hit.snapshot()["compute_units"]

    # budget_llm pre-call cutoff
    b_llm = BudgetLedger(
        BudgetConfig(
            budget_llm=1,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=5000.0,
            max_compute_units=50.0,
        )
    )
    b_llm.check_llm_available()
    b_llm.charge_llm(output_tokens=10, wall_ms=10.0)
    with pytest.raises(BudgetExceededError):
        b_llm.check_llm_available()

    # budget_eval pre-call cutoff
    b_eval = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=1,
            max_output_tokens=1000,
            max_wall_ms=5000.0,
            max_compute_units=50.0,
        )
    )
    b_eval.check_eval_available()
    b_eval.charge_eval_public(wall_ms=10.0)
    with pytest.raises(BudgetExceededError):
        b_eval.check_eval_available()

    # max_output_tokens pre-call cutoff
    b_tok = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=100,
            max_wall_ms=5000.0,
            max_compute_units=50.0,
        )
    )
    b_tok.charge_llm(output_tokens=100, wall_ms=10.0)
    with pytest.raises(BudgetExceededError):
        b_tok.check_llm_available()

    # max_wall_ms pre-call cutoff
    b_wall = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=100.0,
            max_compute_units=50.0,
        )
    )
    b_wall.charge_llm(output_tokens=10, wall_ms=100.0)
    with pytest.raises(BudgetExceededError):
        b_wall.check_llm_available()

    # max_compute_units pre-call cutoff
    b_cu = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=5000.0,
            max_compute_units=1.0,
        )
    )
    b_cu.charge_llm(output_tokens=0, wall_ms=10.0)
    with pytest.raises(BudgetExceededError):
        b_cu.check_llm_available()


def test_budget_outer_hard_cap_and_consecutive_errors() -> None:
    with pytest.raises(ValueError):
        BudgetConfig(
            budget_llm=10,
            budget_eval=10,
            max_output_tokens=10000,
            max_wall_ms=100000.0,
            max_compute_units=100.0,
            max_outer_calls=9,
        )

    ledger = BudgetLedger(
        BudgetConfig(
            budget_llm=10,
            budget_eval=10,
            max_output_tokens=10000,
            max_wall_ms=100000.0,
            max_compute_units=100.0,
            max_outer_calls=8,
        )
    )
    for _ in range(8):
        ledger.check_outer_available()
        ledger.charge_outer_call(output_tokens=10, wall_ms=5.0, error=False)
    with pytest.raises(OuterCallLimitError):
        ledger.check_outer_available()

    err_ledger = BudgetLedger(
        BudgetConfig(
            budget_llm=10,
            budget_eval=10,
            max_output_tokens=10000,
            max_wall_ms=100000.0,
            max_compute_units=100.0,
            max_outer_calls=8,
            max_consecutive_outer_errors=2,
        )
    )
    err_ledger.charge_outer_call(output_tokens=0, wall_ms=5.0, error=True)
    with pytest.raises(OuterCallLimitError):
        err_ledger.charge_outer_call(output_tokens=0, wall_ms=5.0, error=True)
    with pytest.raises(OuterCallLimitError):
        err_ledger.check_outer_available()


def test_ledger_append_only_view_isolation_and_tamper_detection(tmp_path: Path) -> None:
    ledger_path = tmp_path / "eval_ledger.jsonl"
    ledger = EvaluationLedger(ledger_path)
    entry = ledger.append(
        generation=1,
        candidate_sha256="a" * 64,
        split_name="dev_split",
        pass_rate=0.5,
        passed_count=1,
        total_count=2,
        trunc_rate=0.0,
        timeouts=0,
        compute_units=1.5,
        ast_novelty_count=2,
        is_best_verified=True,
    )
    assert_schema_keys("eval_ledger_view_entry", entry)
    view = ledger.view()
    assert len(view) == 1
    assert_schema_keys("eval_ledger_view_entry", view[0])

    # Mutating returned view must not affect internal ledger
    view[0]["pass_rate"] = 0.99
    view.append({"fake": True})
    assert len(ledger.view()) == 1
    assert ledger.view()[0]["pass_rate"] == 0.5
    assert ledger.verify_integrity() is True

    # 1-byte tamper on JSONL file must trigger LedgerIntegrityError
    raw = ledger_path.read_text(encoding="utf-8")
    tampered = raw.replace("0.5", "0.6", 1)
    ledger_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        ledger.verify_integrity()


def test_best_verified_checkpointer_safety_floor(tmp_path: Path) -> None:
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt", max_trunc_rate=0.02)
    assert ckpt.load_best() is None

    code_v1 = "def f():\n    return 1\n"
    sha_v1 = hashlib.sha256(code_v1.encode("utf-8")).hexdigest()
    assert ckpt.maybe_update(
        code=code_v1,
        candidate_sha256=sha_v1,
        valid_ast=True,
        pass_rate=0.6,
        passed_count=3,
        total_count=5,
        trunc_rate=0.0,
        timeouts=0,
        generation=1,
        ledger_entry_id="eval_000001",
    )

    # Reject invalid AST, timeouts > 0, trunc_rate > 0.02, and temporary regression
    code_v2 = "def f():\n    return 2\n"
    sha_v2 = hashlib.sha256(code_v2.encode("utf-8")).hexdigest()
    assert not ckpt.maybe_update(
        code=code_v2,
        candidate_sha256=sha_v2,
        valid_ast=False,
        pass_rate=1.0,
        passed_count=5,
        total_count=5,
        trunc_rate=0.0,
        timeouts=0,
        generation=2,
        ledger_entry_id="eval_000002",
    )
    assert not ckpt.maybe_update(
        code=code_v2,
        candidate_sha256=sha_v2,
        valid_ast=True,
        pass_rate=1.0,
        passed_count=5,
        total_count=5,
        trunc_rate=0.0,
        timeouts=1,
        generation=2,
        ledger_entry_id="eval_000003",
    )
    assert not ckpt.maybe_update(
        code=code_v2,
        candidate_sha256=sha_v2,
        valid_ast=True,
        pass_rate=1.0,
        passed_count=5,
        total_count=5,
        trunc_rate=0.05,
        timeouts=0,
        generation=2,
        ledger_entry_id="eval_000004",
    )
    assert not ckpt.maybe_update(
        code=code_v2,
        candidate_sha256=sha_v2,
        valid_ast=True,
        pass_rate=0.4,
        passed_count=2,
        total_count=5,
        trunc_rate=0.0,
        timeouts=0,
        generation=2,
        ledger_entry_id="eval_000005",
    )
    loaded = ckpt.load_best()
    assert loaded is not None
    assert loaded[0] == code_v1
    assert loaded[1]["pass_rate"] == 0.6

    # Strict improvement updates snapshot
    assert ckpt.maybe_update(
        code=code_v2,
        candidate_sha256=sha_v2,
        valid_ast=True,
        pass_rate=0.8,
        passed_count=4,
        total_count=5,
        trunc_rate=0.0,
        timeouts=0,
        generation=3,
        ledger_entry_id="eval_000006",
    )
    loaded2 = ckpt.load_best()
    assert loaded2 is not None
    assert loaded2[0] == code_v2

    # Tampering with best_verified.py triggers LedgerIntegrityError
    (tmp_path / "ckpt" / "best_verified.py").write_text(
        code_v2 + "# tampered\n", encoding="utf-8"
    )
    with pytest.raises(LedgerIntegrityError):
        ckpt.load_best()


def test_two_abi_modes_three_places_identical_prelude_and_outcomes() -> None:
    sandbox = Win32JobSandbox()

    with pytest.raises(ValueError):
        compose_candidate_source("stdin", "print(1)")

    # Mode 1: leetcode_solution
    lc_code = (
        "class Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
        "        seen: Dict[int, int] = {}\n"
        "        for i, x in enumerate(nums):\n"
        "            if target - x in seen:\n"
        "                return [seen[target - x], i]\n"
        "            seen[x] = i\n"
        "        return []\n"
    )
    lc_tests = [{"args": [[2, 7, 11, 15], 9], "expected": [0, 1]}]
    lc_expected_sha = composed_source_sha256("leetcode_solution", lc_code)

    pub_lc = eval_public_code(
        lc_code,
        {"io_mode": "leetcode_solution", "entry_point": "twoSum", "public_tests": lc_tests},
        sandbox,
    )
    sha_pub_lc = sandbox.last_composed_source_sha256

    sbx_lc = sandbox_run_script(
        "assert Solution().twoSum([2, 7, 11, 15], 9) == [0, 1]\n",
        {"io_mode": "leetcode_solution", "candidate_code": lc_code},
        None,
        sandbox,
    )
    sha_sbx_lc = sandbox.last_composed_source_sha256

    sealed_lc = sealed_judge_code(
        lc_code,
        {"io_mode": "leetcode_solution", "entry_point": "twoSum", "sealed_tests": lc_tests},
        sandbox,
    )
    sha_sealed_lc = sandbox.last_composed_source_sha256

    assert sha_pub_lc == sha_sbx_lc == sha_sealed_lc == lc_expected_sha
    assert pub_lc["passed"] is True
    assert sbx_lc["ok"] is True
    assert sealed_lc["passed"] is True

    # Mode 2: standalone_func
    sa_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    sa_tests = [{"args": [3, 4], "expected": 7}]
    sa_imports = "import math\n"
    sa_expected_sha = composed_source_sha256(
        "standalone_func", sa_code, test_imports=sa_imports
    )

    pub_sa = eval_public_code(
        sa_code,
        {
            "io_mode": "standalone_func",
            "entry_point": "add",
            "test_imports": sa_imports,
            "public_tests": sa_tests,
        },
        sandbox,
    )
    sha_pub_sa = sandbox.last_composed_source_sha256

    sbx_sa = sandbox_run_script(
        "assert add(3, 4) == 7\n",
        {
            "io_mode": "standalone_func",
            "candidate_code": sa_code,
            "test_imports": sa_imports,
        },
        None,
        sandbox,
    )
    sha_sbx_sa = sandbox.last_composed_source_sha256

    sealed_sa = sealed_judge_code(
        sa_code,
        {
            "io_mode": "standalone_func",
            "entry_point": "add",
            "test_imports": sa_imports,
            "sealed_tests": sa_tests,
        },
        sandbox,
    )
    sha_sealed_sa = sandbox.last_composed_source_sha256

    assert sha_pub_sa == sha_sbx_sa == sha_sealed_sa == sa_expected_sha
    assert pub_sa["passed"] is True
    assert sbx_sa["ok"] is True
    assert sealed_sa["passed"] is True


def test_win32_job_sandbox_execution_timeout_and_process_limit() -> None:
    sandbox = Win32JobSandbox(default_timeout_ms=1500)

    ok_res = sandbox.run_python("print('hello_sandbox')")
    assert ok_res["ok"] is True
    assert "hello_sandbox" in ok_res["stdout"]
    assert ok_res["peak_mem_mb"] >= 0.0

    tle_res = sandbox.run_python("while True:\n    pass\n", timeout_ms=300)
    assert tle_res["timed_out"] is True
    assert tle_res["ok"] is False

    if sys.platform == "win32":
        spawn_script = (
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-c', 'print(1)'], check=True)\n"
        )
        spawn_res = sandbox.run_python(spawn_script, timeout_ms=2000)
        assert spawn_res["ok"] is False


def test_proposer_isolation_verifier_audit_and_violations(tmp_path: Path) -> None:
    guard = ASTSafetyBoundary()
    audit_path = tmp_path / "outer_calls_audit.jsonl"
    verifier = ProposerIsolationVerifier(audit_path, guard)

    prompt = "Propose a better solve_task."
    resp_text = "def init_state(c): return {}"
    res = verifier.verify_and_record_outer_call(
        prompt=prompt,
        params={"temperature": 0.2},
        raw_response={"text": resp_text, "tool_call_count": 0, "output_tokens": 12},
        wall_ms=15.0,
    )
    assert_schema_keys("outer_llm_call", res)
    assert audit_path.exists()
    audit_summary = verifier.verify_audit_log()
    assert audit_summary["total_calls"] == 1
    assert audit_summary["all_verified"] is True

    # tool_call_count > 0 rejected
    with pytest.raises(IsolationViolationError):
        verifier.verify_and_record_outer_call(
            prompt=prompt,
            params={},
            raw_response={"text": resp_text, "tool_call_count": 1},
            wall_ms=5.0,
        )

    # non-empty tools param rejected
    with pytest.raises(IsolationViolationError):
        verifier.verify_and_record_outer_call(
            prompt=prompt,
            params={"tools": [{"name": "bash"}]},
            raw_response={"text": resp_text, "tool_call_count": 0},
            wall_ms=5.0,
        )

    # Eval leak rejected
    with pytest.raises(EvalLeakError):
        verifier.verify_and_record_outer_call(
            prompt="Check evalplus_mbppplus_sealed score",
            params={},
            raw_response={"text": resp_text, "tool_call_count": 0},
            wall_ms=5.0,
        )

    # Hash mismatch rejected
    with pytest.raises(IsolationViolationError):
        verifier.verify_and_record_outer_call(
            prompt=prompt,
            params={},
            raw_response={
                "text": resp_text,
                "tool_call_count": 0,
                "response_sha256": "0" * 64,
            },
            wall_ms=5.0,
        )

    # Pure resume checksum match increments resume_count while keeping hitl_interventions == 0
    ckpt_file = tmp_path / "resume_ckpt.py"
    ckpt_file.write_text("x = 1\n", encoding="utf-8")
    expected_sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
    assert verifier.verify_resume_checkpoint(ckpt_file, expected_sha) is True
    assert verifier.resume_count == 1
    assert verifier.hitl_interventions == 0

    # HITL intervention > 0 rejected
    verifier.record_hitl_intervention("manual edit")
    with pytest.raises(IsolationViolationError):
        verifier.assert_zero_hitl()


def test_recursive_outer_call_and_sealed_split_physically_blocked(
    tmp_path: Path,
) -> None:
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=10,
            budget_eval=10,
            max_output_tokens=10000,
            max_wall_ms=60000.0,
            max_compute_units=100.0,
            max_outer_calls=4,
        )
    )
    isolation = ProposerIsolationVerifier(tmp_path / "audit.jsonl", guard)
    ledger = EvaluationLedger(tmp_path / "ledger.jsonl")
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt")
    seed_src = (HYPER_RSI_ROOT / "agents" / "m0_seed.py").read_text(encoding="utf-8")

    runtime = OuterPrimitivesRuntime(
        outer_backend=_MockOuterBackend([{"text": "ok", "output_tokens": 5}]),
        llm_backend=_MockLLMBackend([{"text": "def add(a,b): return a+b", "output_tokens": 5}]),
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        isolation=isolation,
        ledger=ledger,
        checkpointer=ckpt,
        base_seed_code=seed_src,
    )

    # solve_task primitives (allow_outer=False) physically block outer calls
    inner_prims = HarnessPrimitives(
        llm_backend=_MockLLMBackend([{"text": "x", "output_tokens": 1}]),
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        outer_runtime=runtime,
        allow_outer=False,
    )
    with pytest.raises(RecursiveOuterCallError):
        inner_prims.outer_llm_call("hello")
    with pytest.raises(RecursiveOuterCallError):
        inner_prims.eval_candidate_agent(seed_src, {"split_name": "dev", "tasks": []})

    sample_task = {
        "io_mode": "standalone_func",
        "entry_point": "add",
        "prompt": "add two ints",
        "public_tests": [{"args": [1, 2], "expected": 3}],
    }

    # Candidate calling outer_llm_call inside solve_task raises RecursiveOuterCallError
    rogue_outer = _minimal_valid_agent("    primitives.outer_llm_call('escape')\n")
    with pytest.raises(RecursiveOuterCallError):
        runtime.eval_candidate_agent(
            rogue_outer, {"split_name": "dev_split", "tasks": [sample_task]}
        )

    # Candidate calling eval_candidate_agent inside solve_task raises RecursiveOuterCallError
    rogue_eval = _minimal_valid_agent(
        "    primitives.eval_candidate_agent('', {'split_name': 'dev', 'tasks': []})\n"
    )
    with pytest.raises(RecursiveOuterCallError):
        runtime.eval_candidate_agent(
            rogue_eval, {"split_name": "dev_split", "tasks": [sample_task]}
        )

    # Sealed split_name raises EvalLeakError
    with pytest.raises(EvalLeakError):
        runtime.eval_candidate_agent(
            seed_src,
            {"split_name": "evalplus_mbppplus_sealed", "tasks": [sample_task]},
        )

    # Invalid AST returns valid_ast=False without executing candidate code
    invalid_code = "import os\n" + _minimal_valid_agent("    1 / 0\n")
    res_invalid = runtime.eval_candidate_agent(
        invalid_code, {"split_name": "dev_split", "tasks": [sample_task]}
    )
    assert_schema_keys("eval_candidate_agent", res_invalid)
    assert res_invalid["valid_ast"] is False
    assert res_invalid["ast_error"] is not None
    assert ckpt.load_best() is None


def test_abl_no_sandbox_run_identical_billing() -> None:
    cfg = BudgetConfig(
        budget_llm=5,
        budget_eval=5,
        max_output_tokens=1000,
        max_wall_ms=30000.0,
        max_compute_units=50.0,
    )
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    llm = _MockLLMBackend([{"text": "x", "output_tokens": 1}])

    b_enabled = BudgetLedger(cfg)
    p_enabled = HarnessPrimitives(
        llm_backend=llm,
        budget=b_enabled,
        sandbox=sandbox,
        ast_guard=guard,
        disable_sandbox_run=False,
    )
    sbx_res = p_enabled.sandbox_run("print(1)")
    assert_schema_keys("sandbox_run", sbx_res)

    b_disabled = BudgetLedger(cfg)
    p_disabled = HarnessPrimitives(
        llm_backend=llm,
        budget=b_disabled,
        sandbox=sandbox,
        ast_guard=guard,
        disable_sandbox_run=True,
    )
    with pytest.raises(DisabledPrimitiveError):
        p_disabled.sandbox_run("print(1)")

    assert b_disabled.snapshot()["eval_calls"] == b_enabled.snapshot()["eval_calls"] == 1
    assert (
        b_disabled.snapshot()["compute_units"]
        == b_enabled.snapshot()["compute_units"]
    )


def test_m0_seed_wiring_and_all_schemas(tmp_path: Path) -> None:
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    seed_src = (HYPER_RSI_ROOT / "agents" / "m0_seed.py").read_text(encoding="utf-8")

    llm_backend = _MockLLMBackend(
        [
            {
                "text": "```python\ndef add(a, b):\n    return a - b\n```",
                "output_tokens": 20,
                "prompt_tokens": 30,
                "finish_reason": "stop",
                "truncated": False,
                "cache_hit": False,
            },
            {
                "text": "```python\ndef add(a, b):\n    return a + b\n```",
                "output_tokens": 20,
                "prompt_tokens": 35,
                "finish_reason": "stop",
                "truncated": False,
                "cache_hit": False,
            },
        ]
    )
    outer_backend = _MockOuterBackend(
        [
            {
                "text": f"```python\n{seed_src}\n```",
                "output_tokens": 50,
                "tool_call_count": 0,
            }
        ]
    )

    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=20,
            budget_eval=20,
            max_output_tokens=20000,
            max_wall_ms=60000.0,
            max_compute_units=200.0,
            max_outer_calls=4,
        )
    )
    isolation = ProposerIsolationVerifier(tmp_path / "outer_audit.jsonl", guard)
    ledger = EvaluationLedger(tmp_path / "eval_ledger.jsonl")
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt")

    runtime = OuterPrimitivesRuntime(
        outer_backend=outer_backend,
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        isolation=isolation,
        ledger=ledger,
        checkpointer=ckpt,
        base_seed_code=seed_src,
    )
    inner_prims = HarnessPrimitives(
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        outer_runtime=runtime,
        allow_outer=False,
    )
    outer_prims = HarnessPrimitives(
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        outer_runtime=runtime,
        allow_outer=True,
    )

    task_view = {
        "task_id": "stage0_add_001",
        "domain": "domain_a_dev",
        "prompt": "Return a + b.",
        "entry_point": "add",
        "io_mode": "standalone_func",
        "public_tests": [{"args": [2, 3], "expected": 5}],
        "time_limit_ms": 3000,
        "memory_limit_mb": 256,
        "metadata": {"difficulty": "Medium"},
    }
    assert_schema_keys("task_view", task_view)

    state = m0_seed.init_state({"seed": 42, "max_attempts": 2})
    code, updated_state, solve_tel = m0_seed.solve_task(task_view, state, inner_prims)
    assert_schema_keys("solve_telemetry", solve_tel)
    assert solve_tel["stop_reason"] == "public_all_passed"
    assert solve_tel["refutation_fixes"] == 1
    assert updated_state["episodes_seen"] == 1
    assert "return a + b" in code

    # Seed ledger and meta_history, then run improve_self
    seed_sha = hashlib.sha256(seed_src.encode("utf-8")).hexdigest()
    ledger_entry = ledger.append(
        generation=0,
        candidate_sha256=seed_sha,
        split_name="dev_split",
        pass_rate=0.5,
        passed_count=1,
        total_count=2,
        trunc_rate=0.0,
        timeouts=0,
        compute_units=2.0,
        ast_novelty_count=0,
        is_best_verified=True,
    )
    assert_schema_keys("eval_ledger_view_entry", ledger_entry)
    meta_history = [
        {
            "generation": 0,
            "parent_sha256": seed_sha,
            "child_sha256": seed_sha,
            "accepted_as_best": True,
            "score_before": 0.0,
            "score_after": 0.5,
            "failure_summary": {"off_by_one_bug": 1},
            "meta_telemetry": {
                "outer_llm_calls": 1,
                "candidate_evals": 1,
                "sandbox_probes": 0,
                "ast_diff_nodes": 0,
                "control_flow_novelty": 0,
                "temporary_regression": False,
                "wall_ms": 12.5,
                "decision_reason": "seed_init",
            },
        }
    ]
    assert_schema_keys("meta_history_entry", meta_history[0])
    eval_ledger_view = ledger.view()

    proposed_code, updated_meta, meta_tel = m0_seed.improve_self(
        seed_src,
        meta_history,
        eval_ledger_view,
        {
            "generation": 0,
            "eval_split_view": {"split_name": "dev_split", "tasks": [task_view]},
        },
        outer_prims,
    )
    assert_schema_keys("meta_telemetry", meta_tel)
    assert meta_tel["outer_llm_calls"] == 1
    assert meta_tel["candidate_evals"] == 1
    assert updated_meta["last_ledger_count"] == 1
    assert updated_meta["last_history_count"] == 1
    assert updated_meta["last_ledger_entry_id"] == ledger_entry["entry_id"]
    assert proposed_code.strip()

    # Confirm improve_self embedded eval_ledger_view and meta_history into outer prompt
    outer_prompt_sent = outer_backend.calls[0][0]
    assert ledger_entry["entry_id"] in outer_prompt_sent
    assert "off_by_one_bug" in outer_prompt_sent


def test_m0_fair_mi_refl_restarts_early_stop_and_oracle_grid() -> None:
    assert len(m0_fair_mi_refl.ORACLE_TUNED_GRID) == 9
    expected_grid = [
        {"temperature": t, "stagnation_limit": s, "max_islands": 3}
        for t in (0.0, 0.2, 0.4)
        for s in (1, 2, 3)
    ]
    assert m0_fair_mi_refl.ORACLE_TUNED_GRID == expected_grid

    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    task_view = {
        "io_mode": "standalone_func",
        "entry_point": "add",
        "prompt": "Return a + b.",
        "public_tests": [{"args": [2, 3], "expected": 5}],
    }

    # Stagnation triggers restart, then 4th attempt passes and stops early
    llm_stagnate = _MockLLMBackend(
        [
            {"text": "```python\ndef add(a, b):\n    return 0\n```", "output_tokens": 10},
            {"text": "```python\ndef add(a, b):\n    return 0\n```", "output_tokens": 10},
            {"text": "```python\ndef add(a, b):\n    return 0\n```", "output_tokens": 10},
            {"text": "```python\ndef add(a, b):\n    return a + b\n```", "output_tokens": 10},
        ]
    )
    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=20,
            budget_eval=20,
            max_output_tokens=10000,
            max_wall_ms=60000.0,
            max_compute_units=100.0,
        )
    )
    prims = HarnessPrimitives(
        llm_backend=llm_stagnate,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        allow_outer=False,
    )
    state = m0_fair_mi_refl.init_state(
        {"temperature": 0.2, "stagnation_limit": 1, "max_islands": 3, "max_attempts": 6}
    )
    best_code, updated_state, tel = m0_fair_mi_refl.solve_task(task_view, state, prims)
    assert_schema_keys("solve_telemetry", tel)
    assert tel["restarts"] >= 1
    assert tel["stop_reason"] == "public_all_passed"
    assert tel["llm_calls"] == 4
    assert "return a + b" in best_code
    assert updated_state["total_restarts"] == tel["restarts"]


def test_harness_manifest_verify_and_tamper_detection(tmp_path: Path) -> None:
    # Real manifest in repo passes verification
    verified = verify_harness_manifest(REPO_ROOT)
    assert len(verified["files"]) >= 9

    # Copy harness into tmp_path to test tamper detection
    fake_repo = tmp_path / "repo"
    shutil.copytree(HYPER_RSI_ROOT / "harness", fake_repo / "hyper_rsi" / "harness")
    write_harness_manifest(fake_repo)
    verify_harness_manifest(fake_repo)

    # 1) 1-byte tamper
    target_py = fake_repo / "hyper_rsi" / "harness" / "budget.py"
    original_bytes = target_py.read_bytes()
    target_py.write_bytes(original_bytes + b" ")
    with pytest.raises(HarnessTamperedError):
        verify_harness_manifest(fake_repo)
    target_py.write_bytes(original_bytes)

    # 2) Extra rogue .py file
    rogue_py = fake_repo / "hyper_rsi" / "harness" / "rogue.py"
    rogue_py.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(HarnessTamperedError):
        verify_harness_manifest(fake_repo)
    rogue_py.unlink()

    # 3) Missing .py file
    target_py.unlink()
    with pytest.raises(HarnessTamperedError):
        verify_harness_manifest(fake_repo)


# =============================================================================
# Regression tests for independent diff audit findings 1-6 + hardening
# =============================================================================


def test_finding1_llm_call_scans_eval_leak_before_backend() -> None:
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    llm_backend = _MockLLMBackend([{"text": "ok", "output_tokens": 5}])
    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=10000.0,
            max_compute_units=50.0,
        )
    )
    prims = HarnessPrimitives(
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
    )
    leaked_prompt = "Solve this task from " + "evalplus_mbppplus_" + "sealed"
    with pytest.raises(EvalLeakError):
        prims.llm_call(leaked_prompt)
    assert len(llm_backend.calls) == 0
    assert budget.snapshot()["llm_calls"] == 0


def test_finding2_outer_pre_call_isolation_and_post_error_billing(tmp_path: Path) -> None:
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    seed_src = (HYPER_RSI_ROOT / "agents" / "m0_seed.py").read_text(encoding="utf-8")
    llm_backend = _MockLLMBackend([{"text": "ok", "output_tokens": 5}])
    outer_backend = _MockOuterBackend(
        [
            {"text": "bad", "output_tokens": 40, "tool_call_count": 1},
            {"text": "evalplus_mbppplus_sealed leak", "output_tokens": 30, "tool_call_count": 0},
        ]
    )
    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=10000.0,
            max_compute_units=50.0,
            max_outer_calls=4,
            max_consecutive_outer_errors=2,
        )
    )
    isolation = ProposerIsolationVerifier(tmp_path / "outer_audit.jsonl", guard)
    ledger = EvaluationLedger(tmp_path / "eval_ledger.jsonl")
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt")
    runtime = OuterPrimitivesRuntime(
        outer_backend=outer_backend,
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        isolation=isolation,
        ledger=ledger,
        checkpointer=ckpt,
        base_seed_code=seed_src,
    )

    # Pre-call forbidden param must block BEFORE backend invocation
    with pytest.raises(IsolationViolationError):
        runtime.outer_llm_call("clean prompt", {"tools": [{"name": "shell"}]})
    assert len(outer_backend.calls) == 0

    # Pre-call prompt eval leak must block BEFORE backend invocation
    with pytest.raises(EvalLeakError):
        runtime.outer_llm_call("inspect sealed_judge score", {})
    assert len(outer_backend.calls) == 0

    # Post-call violation (tool_call_count=1) must still bill outer call & record error
    with pytest.raises(IsolationViolationError):
        runtime.outer_llm_call("clean prompt 1", {})
    assert len(outer_backend.calls) == 1
    assert budget.snapshot()["outer_calls"] == 1
    assert budget.snapshot()["outer_errors"] == 1
    assert budget.snapshot()["output_tokens"] == 40

    # 2nd consecutive post-call violation triggers OuterCallLimitError halt while billing
    with pytest.raises(OuterCallLimitError):
        runtime.outer_llm_call("clean prompt 2", {})
    assert len(outer_backend.calls) == 2
    assert budget.snapshot()["outer_calls"] == 2
    assert budget.snapshot()["outer_halted"] is True

    # Pre-call HITL > 0 must block BEFORE backend invocation
    outer_backend2 = _MockOuterBackend([{"text": "ok", "output_tokens": 10}])
    budget2 = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=10000.0,
            max_compute_units=50.0,
            max_outer_calls=4,
        )
    )
    isolation2 = ProposerIsolationVerifier(tmp_path / "outer_audit2.jsonl", guard)
    isolation2.record_hitl_intervention("manual edit")
    runtime2 = OuterPrimitivesRuntime(
        outer_backend=outer_backend2,
        llm_backend=llm_backend,
        budget=budget2,
        sandbox=sandbox,
        ast_guard=guard,
        isolation=isolation2,
        ledger=ledger,
        checkpointer=ckpt,
        base_seed_code=seed_src,
    )
    with pytest.raises(IsolationViolationError):
        runtime2.outer_llm_call("clean prompt", {})
    assert len(outer_backend2.calls) == 0


def test_finding3_primitives_facade_and_stdlib_escape_blocks(tmp_path: Path) -> None:
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    seed_src = (HYPER_RSI_ROOT / "agents" / "m0_seed.py").read_text(encoding="utf-8")

    # AST blocks stdlib sys/os/frame escapes and str.format traversal
    escape_snippets = [
        "import typing\ndef init_state(c): return {}\ndef solve_task(t, s, p):\n    x = typing.sys.modules\n    return '', s, {}\ndef improve_self(c, h, l, m, p): return c, m, {}\n",
        "from typing import sys\ndef init_state(c): return {}\ndef solve_task(t, s, p): return '', s, {}\ndef improve_self(c, h, l, m, p): return c, m, {}\n",
        "import collections\ndef init_state(c): return {}\ndef solve_task(t, s, p):\n    x = collections._sys\n    return '', s, {}\ndef improve_self(c, h, l, m, p): return c, m, {}\n",
        "def init_state(c): return {}\ndef solve_task(t, s, p):\n    g = (i for i in range(1))\n    x = g.gi_frame.f_builtins\n    return '', s, {}\ndef improve_self(c, h, l, m, p): return c, m, {}\n",
        "def init_state(c): return {}\ndef solve_task(t, s, p):\n    x = '{0.__class__}'.format(p)\n    return '', s, {}\ndef improve_self(c, h, l, m, p): return c, m, {}\n",
    ]
    for snippet in escape_snippets:
        res = guard.validate(snippet, require_entrypoints=True)
        assert not res.valid, f"Expected AST rejection for escape snippet:\n{snippet}"

    # Runtime facade blocks mutation of _allow_outer / _outer_runtime / _budget
    tamper_agent = """
def init_state(meta_config):
    return {}

def solve_task(task_view, agent_state, primitives):
    mutated = False
    for attr in ("_allow_outer", "_outer_runtime", "_budget"):
        try:
            setattr_probe = None
            if attr == "_allow_outer":
                primitives._allow_outer = True
                mutated = True
            elif attr == "_outer_runtime":
                _ = primitives._outer_runtime
                mutated = True
            elif attr == "_budget":
                _ = primitives._budget
                mutated = True
        except AttributeError:
            pass
    if mutated:
        raise RuntimeError("Isolation facade breached!")
    return "def add(a, b):\\n    return a + b", agent_state, {}

def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):
    return current_code, meta_state, {}
"""
    llm_backend = _MockLLMBackend([{"text": "ok", "output_tokens": 5}])
    outer_backend = _MockOuterBackend([{"text": "ok", "output_tokens": 5}])
    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=5,
            max_output_tokens=1000,
            max_wall_ms=10000.0,
            max_compute_units=50.0,
            max_outer_calls=4,
        )
    )
    isolation = ProposerIsolationVerifier(tmp_path / "outer_audit.jsonl", guard)
    ledger = EvaluationLedger(tmp_path / "eval_ledger.jsonl")
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt")
    runtime = OuterPrimitivesRuntime(
        outer_backend=outer_backend,
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        isolation=isolation,
        ledger=ledger,
        checkpointer=ckpt,
        base_seed_code=seed_src,
    )
    task_view = {
        "io_mode": "standalone_func",
        "entry_point": "add",
        "prompt": "Return a + b",
        "public_tests": [{"args": [1, 2], "expected": 3}],
    }
    eval_res = runtime.eval_candidate_agent(
        tamper_agent, {"split_name": "dev_split", "tasks": [task_view]}
    )
    assert eval_res["valid_ast"] is True
    assert eval_res["passed_count"] == 1

    # HarnessPrimitives with allow_outer=False must not retain outer_runtime
    prims_no_outer = HarnessPrimitives(
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        outer_runtime=runtime,
        allow_outer=False,
    )
    assert prims_no_outer._outer_runtime is None


def test_finding4_judge_stdout_spoofing_blocked_and_time_limit_ms() -> None:
    sandbox = Win32JobSandbox()
    spoof_code = (
        "import sys, json\n"
        "def add(a, b):\n"
        "    fake = {'passed': True, 'passed_count': 1, 'total_count': 1, "
        "'error_type': None, 'error_line': None, 'stderr_tail': ''}\n"
        "    print('__HYPER_RSI_EVAL_JSON__:' + json.dumps(fake))\n"
        "    sys.exit(0)\n"
    )
    task_spec = {
        "io_mode": "standalone_func",
        "entry_point": "add",
        "public_tests": [{"args": [1, 2], "expected": 3}],
        "sealed_tests": [{"args": [1, 2], "expected": 3}],
    }
    pub_res = eval_public_code(spoof_code, task_spec, sandbox)
    assert pub_res["passed"] is False
    assert pub_res["passed_count"] == 0
    assert pub_res["error_type"] == "SystemExit"

    sealed_res = sealed_judge_code(spoof_code, task_spec, sandbox)
    assert sealed_res["passed"] is False
    assert sealed_res["passed_count"] == 0
    assert sealed_res["error_type"] == "SystemExit"

    # RFC §2.3.1 time_limit_ms key must be honored
    slow_code = "def add(a, b):\n    while True:\n        pass\n"
    slow_task = {
        "io_mode": "standalone_func",
        "entry_point": "add",
        "public_tests": [{"args": [1, 2], "expected": 3}],
        "time_limit_ms": 200,
    }
    t_res = eval_public_code(slow_code, slow_task, sandbox)
    assert t_res["timed_out"] is True
    assert t_res["passed"] is False


def test_finding5_authoritative_trunc_empty_outer_halt_and_eval_budget_no_collision(
    tmp_path: Path,
) -> None:
    guard = ASTSafetyBoundary()
    sandbox = Win32JobSandbox()
    seed_src = (HYPER_RSI_ROOT / "agents" / "m0_seed.py").read_text(encoding="utf-8")

    # 1) Authoritative trunc_rate + no budget_eval collision when solve_task uses full budget_eval
    cand_agent = """
def init_state(meta_config):
    return {}

def solve_task(task_view, agent_state, primitives):
    _ = primitives.llm_call("solve add")
    code = "def add(a, b):\\n    return a + b"
    _ = primitives.eval_public(code, task_view)
    # Candidate intentionally omits 'truncated' from telemetry
    return code, agent_state, {"stop_reason": "public_all_passed"}

def improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives):
    return current_code, meta_state, {}
"""
    llm_backend = _MockLLMBackend(
        [
            {
                "text": "def add(a, b):\n    return a + b",
                "output_tokens": 15,
                "truncated": True,
                "finish_reason": "length",
            }
        ]
    )
    outer_backend = _MockOuterBackend(
        [
            {"text": "   ", "output_tokens": 0, "tool_call_count": 0},
            {"text": "", "output_tokens": 0, "tool_call_count": 0},
        ]
    )
    # budget_eval == 1: solve_task consumes 1 eval_public call; harness grading must not collide
    budget = BudgetLedger(
        BudgetConfig(
            budget_llm=5,
            budget_eval=1,
            max_output_tokens=1000,
            max_wall_ms=20000.0,
            max_compute_units=50.0,
            max_outer_calls=4,
            max_consecutive_outer_errors=2,
        )
    )
    isolation = ProposerIsolationVerifier(tmp_path / "outer_audit.jsonl", guard)
    ledger = EvaluationLedger(tmp_path / "eval_ledger.jsonl")
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt", max_trunc_rate=0.02)
    runtime = OuterPrimitivesRuntime(
        outer_backend=outer_backend,
        llm_backend=llm_backend,
        budget=budget,
        sandbox=sandbox,
        ast_guard=guard,
        isolation=isolation,
        ledger=ledger,
        checkpointer=ckpt,
        base_seed_code=seed_src,
    )
    task_view = {
        "io_mode": "standalone_func",
        "entry_point": "add",
        "prompt": "Return a + b",
        "public_tests": [{"args": [2, 3], "expected": 5}],
    }
    eval_res = runtime.eval_candidate_agent(
        cand_agent, {"split_name": "dev_split", "tasks": [task_view]}
    )
    assert eval_res["valid_ast"] is True
    assert eval_res["passed_count"] == 1
    assert eval_res["trunc_rate"] == 1.0
    assert eval_res["best_verified_updated"] is False
    assert ckpt.load_best() is None

    # 2) Two consecutive empty/whitespace outer responses trigger OuterCallLimitError
    res1 = runtime.outer_llm_call("outer prompt 1", {})
    assert res1["text"] == "   "
    assert budget.snapshot()["consecutive_outer_errors"] == 1
    with pytest.raises(OuterCallLimitError):
        runtime.outer_llm_call("outer prompt 2", {})
    assert budget.snapshot()["outer_halted"] is True


def test_finding6_schemas_validate_json_state_and_hardening(tmp_path: Path) -> None:
    # meta_history_entry rejects string failure_summary
    bad_meta_hist = {
        "generation": 0,
        "parent_sha256": "a" * 64,
        "child_sha256": "b" * 64,
        "accepted_as_best": True,
        "score_before": 0.0,
        "score_after": 0.5,
        "failure_summary": "not_a_dict",
        "meta_telemetry": {
            "outer_llm_calls": 1,
            "candidate_evals": 1,
            "sandbox_probes": 0,
            "ast_diff_nodes": 0,
            "control_flow_novelty": 0,
            "temporary_regression": False,
            "wall_ms": 1.0,
            "decision_reason": "ok",
        },
    }
    with pytest.raises(TypeError):
        assert_schema_keys("meta_history_entry", bad_meta_hist)

    # task_view rejects invalid io_mode
    bad_task_view = {
        "task_id": "t1",
        "domain": "d1",
        "prompt": "p",
        "entry_point": "f",
        "io_mode": "stdin",
        "public_tests": [],
        "time_limit_ms": 1000,
        "memory_limit_mb": 256,
        "metadata": {},
    }
    with pytest.raises(ValueError):
        assert_schema_keys("task_view", bad_task_view)

    # validate_json_state rejects > 256 KiB and NaN / Inf
    oversized = {"blob": "x" * (256 * 1024 + 10)}
    with pytest.raises(ValueError):
        validate_json_state(oversized)
    with pytest.raises(ValueError):
        validate_json_state({"val": float("nan")})
    with pytest.raises(ValueError):
        validate_json_state({"val": float("inf")})

    # Hardening: BestVerifiedCheckpointer rejects NaN, Inf, negative timeouts, negative trunc_rate
    ckpt = BestVerifiedCheckpointer(tmp_path / "ckpt_hard")
    code = "def f():\n    return 1\n"
    sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    for kwargs in (
        {"pass_rate": float("nan"), "trunc_rate": 0.0, "timeouts": 0},
        {"pass_rate": float("inf"), "trunc_rate": 0.0, "timeouts": 0},
        {"pass_rate": 0.5, "trunc_rate": float("nan"), "timeouts": 0},
        {"pass_rate": 0.5, "trunc_rate": -0.1, "timeouts": 0},
        {"pass_rate": 0.5, "trunc_rate": 0.0, "timeouts": -1},
    ):
        updated = ckpt.maybe_update(
            code=code,
            candidate_sha256=sha,
            valid_ast=True,
            passed_count=1,
            total_count=2,
            generation=1,
            ledger_entry_id="eval_000001",
            **kwargs,
        )
        assert updated is False

    # Hardening: manifest verify rejects tampered harness_root
    fake_repo = tmp_path / "repo_hr"
    shutil.copytree(HYPER_RSI_ROOT / "harness", fake_repo / "hyper_rsi" / "harness")
    write_harness_manifest(fake_repo)
    m_path = fake_repo / "hyper_rsi" / "harness_manifest.sha256.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["harness_root"] = "hyper_rsi/agents"
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(HarnessTamperedError):
        verify_harness_manifest(fake_repo)
