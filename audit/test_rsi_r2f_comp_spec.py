"""NEURO-RSI Phase R2 Stage R2-F — Offline Regression Tests (`audit/test_rsi_r2f_comp_spec.py`).

Implements ALL 5 mandatory offline tests from RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md §4.1:
1. Test 1 (Purity & Immutable Boundaries): ZERO `pickle`/`torch.save`/`torch.load`/`app/`,
   `audit_rsi_core_purity` PASS, and 100% domain-agnostic `rsi/r2f_comp_spec_engine.py`.
2. Test 2 (All 40 Reference Solutions Pass & Dummies/Memorizers Rejected): All 40 tasks pass
   OS-isolated execution + 4 visible + 12 hidden unit tests + real `.venv_solvers` Z3 property
   checks (40/40 = 100%), while `return None` and hardcoded lookup tables are rejected.
3. Test 3 (Frozen Manifest SHA-256 Integrity, Disjointness & Zero Eval Leak): `manifest_r2f.json`
   verifies exact dataset + per-task digests, detects 1-byte tampering, enforces zero overlap
   between Train 16 and Hold-out 24, and guarantees `EvalLeak == 0`.
4. Test 4 (VeRPO Dense Reward, Non-Zero GRPO Advantages & Strict Promotion): Verifies dense
   partial-pass advantages on unsolved groups while restricting `concept_lib` promotion strictly
   to 100% full-pass, non-trivial (`ast_nodes >= 15`), zero-regression solutions.
5. Test 5 (`AirGapGuard`, 2-Turn Execution Repair & `no_llm_pure_search` Control): Verifies
   `external_ai_calls == 0`, Turn-2 self-repair from `<= 240`-char feedback, and zero-LLM pure
   search running under the identical `SpecBudgetContract`.
"""

from __future__ import annotations

import ast
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.compositional_spec_arena import (
    DEFAULT_R2F_MANIFEST_PATH,
    DEFAULT_R2F_TASKS_PATH,
    CompositionalSpecJudge,
    load_compositional_spec_arena,
    verify_r2f_manifest,
    verify_zero_spec_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_core_purity
from rsi.grpo_trainer import train_grpo_on_toy_model
from rsi.local_lora_trainer import PureTorchLoRALinear
from rsi.r2f_comp_spec_engine import (
    MAX_FEEDBACK_CHARS,
    SIX_ARM_NAMES,
    SpecBudgetContract,
    aggregate_r2f_multiseed_holdout_reports,
    build_gen1_concept_lib_and_refactor,
    build_r2f_coldstart_sft_pairs,
    build_spec_turn1_prompt,
    collect_r2f_verpo_grpo_groups,
    compute_concept_reuse_audit,
    compute_exact_paired_mcnemar,
    compute_grpo_group_advantages,
    compute_verpo_dense_reward,
    evaluate_r2f_six_arms_fair,
    evaluate_r2f_step0_gate,
    evaluate_r2f_step1_gate,
    extract_and_promote_concepts,
    generate_azr_compositional_tasks,
    run_no_llm_pure_search,
    run_spec_two_turn_eval,
)


# ==============================================================================
# Test 1: Purity, Zero Forbidden Patterns & Domain-Agnostic RSI Core
# ==============================================================================


def test_r2f_1_purity_and_immutable_boundaries() -> None:
    """Test 1 (RFC_R2F §4.1): Zero pickle/torch.save/app & 100% domain-agnostic `rsi/` core."""
    ok, violations = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"audit_rsi_core_purity failed: {violations}"

    for rel in (
        "envs/compositional_spec_arena.py",
        "rsi/r2f_comp_spec_engine.py",
        "rsi_r2f_0_calibration_smoke.py",
        "rsi_r2f_1_step1_profile_run.py",
        "rsi_r2f_2_holdout_eval_run.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in ("pickle", "app"), f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in ("pickle", "app"), f"Forbidden import-from {node.module} in {rel}"
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                assert not (node.value.id == "torch" and node.attr in ("save", "load")), (
                    f"Forbidden torch.{node.attr} in {rel}"
                )

    # `rsi/r2f_comp_spec_engine.py` MUST contain ZERO task IDs or benchmark/domain vocabulary
    core_src = (REPO_ROOT / "rsi/r2f_comp_spec_engine.py").read_text(encoding="utf-8").lower()
    for forbidden_tok in (
        "r2f_t0",
        "r2f_t1",
        "r2f_t2",
        "r2f_t3",
        "compositional_spec",
        "math_algo_arena",
        "1d_arc",
        "list_functions",
        "interval_union",
        "mod_poly",
        "rle_codec",
    ):
        assert forbidden_tok not in core_src, f"Domain/benchmark token `{forbidden_tok}` leaked into rsi/r2f_comp_spec_engine.py"


# ==============================================================================
# Test 2: All 40 Reference Solutions Pass 40/40 & Dummies / Memorizers Rejected
# ==============================================================================


def test_r2f_2_all_40_references_pass_and_dummies_rejected() -> None:
    """Test 2 (RFC_R2F §4.1): 40/40 reference pass (visible+hidden+Z3) & dummy/memorizer rejection."""
    split = load_compositional_spec_arena()
    all_tasks = list(split.train_tasks) + list(split.holdout_tasks)
    assert len(all_tasks) == 40

    judge = CompositionalSpecJudge(enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    z3_checked_total = 0
    for task in all_tasks:
        verdict = judge.verify_full(task, task.oracle.reference_code)
        assert verdict.passed is True, (
            f"Reference failed on {task.view.task_id}: cat={verdict.failure_category} "
            f"vis={verdict.visible_passed}/{verdict.visible_total} "
            f"hid={verdict.hidden_passed}/{verdict.hidden_total} "
            f"z3=({verdict.z3_checked},{verdict.z3_prop_ok},{verdict.z3_counterexample}) "
            f"sum={verdict.failure_summary}"
        )
        assert verdict.visible_passed == 4
        assert verdict.hidden_passed == 12
        if task.oracle.z3_property_spec is not None:
            assert verdict.z3_checked is True and verdict.z3_prop_ok is True
            z3_checked_total += 1
    assert z3_checked_total >= 16

    # Dummy `return None` MUST fail on all 40 tasks
    dummy_code = "def solve(x):\n    return None\n"
    for task in all_tasks:
        vd = judge.verify_full(task, dummy_code)
        assert vd.passed is False, f"Dummy unexpectedly passed {task.view.task_id}"

    # Hardcoded memorization lookup table MUST be blocked by AST shield
    memo_code = (
        "def solve(x):\n"
        "    table = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7}\n"
        "    return table.get(x, 0)\n"
    )
    vm = judge.verify_full(all_tasks[0], memo_code)
    assert vm.passed is False and vm.ast_ok is False and vm.failure_category == "SYNTAX_OR_SHIELD"


# ==============================================================================
# Test 3: Frozen Manifest SHA-256 Integrity, Disjointness & Zero Eval Leak
# ==============================================================================


def test_r2f_3_frozen_manifest_integrity_disjointness_and_zero_leak() -> None:
    """Test 3 (RFC_R2F §4.1): Manifest SHA-256 + 1-byte tamper catch + zero overlap + EvalLeak==0."""
    vinfo = verify_r2f_manifest()
    assert vinfo["ok"] is True
    assert vinfo["total_tasks"] == 40
    assert vinfo["train_count"] == 16
    assert vinfo["holdout_count"] == 24

    # 1-byte tamper detection
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / ".sandbox_tmp", prefix="r2f_tamper_") as td:
        td_p = Path(td)
        m_copy = td_p / "manifest_r2f.json"
        t_copy = td_p / "tasks_r2f_frozen.json"
        shutil.copy2(DEFAULT_R2F_MANIFEST_PATH, m_copy)
        raw_bytes = bytearray(DEFAULT_R2F_TASKS_PATH.read_bytes())
        raw_bytes[20] ^= 0x01
        t_copy.write_bytes(bytes(raw_bytes))
        with pytest.raises(ValueError, match="R2F_MANIFEST_TAMPER"):
            verify_r2f_manifest(manifest_path=m_copy, tasks_path=t_copy)

    split = load_compositional_spec_arena()
    assert len(split.train_tasks) == 16
    assert len(split.holdout_tasks) == 24
    assert sum(1 for t in split.train_tasks if t.view.tier == 0) == 8
    assert sum(1 for t in split.train_tasks if t.view.tier == 1) == 8
    assert sum(1 for t in split.holdout_tasks if t.view.tier == 2) == 12
    assert sum(1 for t in split.holdout_tasks if t.view.tier == 3) == 12

    train_ids = {t.view.task_id for t in split.train_tasks}
    hold_ids = {t.view.task_id for t in split.holdout_tasks}
    assert train_ids.isdisjoint(hold_ids)

    train_specs = {t.view.spec_text for t in split.train_tasks}
    hold_specs = {t.view.spec_text for t in split.holdout_tasks}
    assert train_specs.isdisjoint(hold_specs)

    train_fams = {tuple(sorted(t.oracle.families)) for t in split.train_tasks}
    hold_fams = {tuple(sorted(t.oracle.families)) for t in split.holdout_tasks}
    assert train_fams.isdisjoint(hold_fams)

    # BlindSpecView exposes ZERO oracle/hidden/reference attributes
    for t in split.train_tasks:
        assert not hasattr(t.view, "hidden_tests")
        assert not hasattr(t.view, "reference_code")
        assert not hasattr(t.view, "oracle_fingerprint")

    # All 16 Train prompts pass zero-leak audit against Sealed Hold-out 24
    train_prompts = [build_spec_turn1_prompt(t) for t in split.train_tasks]
    ok_leak, leaks = verify_zero_spec_eval_leak(train_prompts, split.holdout_tasks)
    assert ok_leak is True and leaks == []


# ==============================================================================
# Test 4: VeRPO Dense Reward, Non-Zero GRPO Advantages & Strict Promotion
# ==============================================================================


def test_r2f_4_verpo_dense_reward_advantages_and_strict_promotion() -> None:
    """Test 4 (RFC_R2F §4.1): Partial-pass non-zero advantage + strict full-pass-only promotion."""
    # 4a. VeRPO dense reward formula exactness
    r_zero = compute_verpo_dense_reward(visible_pass_frac=0.0, all_train_pass=False)
    r_half = compute_verpo_dense_reward(visible_pass_frac=0.5, all_train_pass=False)
    r_three_q = compute_verpo_dense_reward(visible_pass_frac=0.75, all_train_pass=False)
    r_full = compute_verpo_dense_reward(visible_pass_frac=1.0, all_train_pass=True)
    r_full_concept = compute_verpo_dense_reward(visible_pass_frac=1.0, all_train_pass=True, concept_lib_used=True)
    r_full_z3 = compute_verpo_dense_reward(
        visible_pass_frac=1.0, all_train_pass=True, concept_lib_used=True, z3_checked=True, z3_prop_ok=True
    )
    assert r_zero == 0.0
    assert r_half == 0.25
    assert r_three_q == 0.375
    assert r_full == 1.5
    assert r_full_concept == 1.75
    assert r_full_z3 == 1.9

    # 4b. Unsolved group (0/4 fully passed) still yields non-zero GRPO advantages via partial pass_frac
    advs, active = compute_grpo_group_advantages([r_zero, r_half, r_three_q, r_zero])
    assert active is True
    assert advs[2] > advs[1] > advs[0]
    assert abs(sum(advs)) < 1e-4

    # Uniform group -> inactive
    advs_flat, active_flat = compute_grpo_group_advantages([0.25, 0.25, 0.25, 0.25])
    assert active_flat is False and all(a == 0.0 for a in advs_flat)

    # 4c. Strict concept_lib promotion: partial-pass MUST NEVER be promoted; non-trivial full-pass promoted
    nontrivial_code = (
        "def normalize_items(seq):\n"
        "    out = []\n"
        "    for item in sorted(seq):\n"
        "        if out and item[0] <= out[-1][1] + 1:\n"
        "            if item[1] > out[-1][1]:\n"
        "                out[-1][1] = item[1]\n"
        "        else:\n"
        "            out.append([item[0], item[1]])\n"
        "    return out\n"
    )
    trivial_code = "def alias_sum(x):\n    return sum(x)\n"

    # Partial pass rejected even with good helper code
    res_partial = extract_and_promote_concepts(
        [{"task_id": "T_PARTIAL", "passed": False, "code": nontrivial_code}],
        min_ast_nodes=15,
    )
    assert res_partial["promoted_count"] == 0

    # Trivial alias rejected even when passed==True
    res_triv = extract_and_promote_concepts(
        [{"task_id": "T_TRIV", "passed": True, "code": trivial_code}],
        min_ast_nodes=15,
    )
    assert res_triv["promoted_count"] == 0

    # Non-trivial full-pass promoted, duplicate rejected, regression rejected
    res_ok = extract_and_promote_concepts(
        [
            {"task_id": "T_GOOD_1", "passed": True, "code": nontrivial_code},
            {"task_id": "T_GOOD_DUP", "passed": True, "code": nontrivial_code.replace("normalize_items", "dup_items")},
        ],
        regression_check_fn=lambda _lib: 0,
        min_ast_nodes=15,
    )
    assert res_ok["promoted_names"] == ["normalize_items"]

    res_reg = extract_and_promote_concepts(
        [{"task_id": "T_REG", "passed": True, "code": nontrivial_code}],
        regression_check_fn=lambda _lib: 1,
        min_ast_nodes=15,
    )
    assert res_reg["promoted_count"] == 0

    # 4d. Step 0 calibration difficulty window gate (4 <= train16 <= 12 and tier1 <= 5)
    g_go = evaluate_r2f_step0_gate(
        train16_solved=8,
        tier1_solved=3,
        syntax_passed=6,
        peak_proc_mb=3900.0,
        peak_gpu_mb=6200.0,
        python_gpu_procs=0,
        ollama_ps_mb=0.0,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls=0,
        manifest_verified=True,
    )
    assert g_go["verdict"] == "GO"

    g_too_easy = evaluate_r2f_step0_gate(
        train16_solved=13,
        tier1_solved=6,
        syntax_passed=6,
        peak_proc_mb=3900.0,
        peak_gpu_mb=6200.0,
        python_gpu_procs=0,
        ollama_ps_mb=0.0,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls=0,
        manifest_verified=True,
    )
    assert g_too_easy["verdict"] == "NO-GO"

    g_too_hard = evaluate_r2f_step0_gate(
        train16_solved=3,
        tier1_solved=0,
        syntax_passed=6,
        peak_proc_mb=3900.0,
        peak_gpu_mb=6200.0,
        python_gpu_procs=0,
        ollama_ps_mb=0.0,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls=0,
        manifest_verified=True,
    )
    assert g_too_hard["verdict"] == "NO-GO"


# ==============================================================================
# Test 5: `AirGapGuard`, 2-Turn Execution Repair & `no_llm_pure_search` Control
# ==============================================================================


def test_r2f_5_airgap_two_turn_mock_and_no_llm_pure_search() -> None:
    """Test 5 (RFC_R2F §4.1): `external_ai_calls==0`, Turn-2 self-repair & pure-search control."""
    split = load_compositional_spec_arena()
    sub_tasks = list(split.train_tasks[:2])  # R2F_T0_01, R2F_T0_02
    judge = CompositionalSpecJudge(enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    budget = SpecBudgetContract(max_turns=2, max_new_tokens=768, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512)

    turn_calls: list[list[str]] = []

    def _mock_gen(prompts: list[str], temps: list[float], seed: int) -> dict[str, Any]:
        turn_calls.append(list(prompts))
        outs: list[str] = []
        if len(turn_calls) == 1:
            # Turn 1: task 0 passes immediately; task 1 intentionally returns wrong code to trigger Turn 2 repair
            outs.append(f"```python\n{sub_tasks[0].oracle.reference_code}\n```")
            outs.append("```python\ndef solve(x):\n    return [0]\n```")
        else:
            # Turn 2: must receive bounded feedback for task 1 only
            assert len(prompts) == 1
            assert "Execution / verification feedback" in prompts[0]
            outs.append(f"```python\n{sub_tasks[1].oracle.reference_code}\n```")
        return {
            "ok": True,
            "outputs": outs,
            "output_token_counts": [len(o.split()) for o in outs],
            "generation_elapsed_sec": 0.2,
            "elapsed_sec": 0.2,
            "tokens_per_sec": 120.0,
        }

    emitted: list[str] = []
    with AirGapGuard() as ag:
        res_2t = run_spec_two_turn_eval(
            sub_tasks,
            generate_fn=_mock_gen,
            judge=judge,
            concept_lib_code="",
            seed=0,
            budget=budget,
            emitted_prompts_sink=emitted,
        )
        res_ps = run_no_llm_pure_search(
            sub_tasks,
            judge=judge,
            concept_lib_code="",
            budget=budget,
        )
        ag_audit = ag.to_audit_dict()

    assert ag_audit["external_ai_calls_phase_b"] == 0
    ok_leak, leaks = verify_zero_spec_eval_leak(emitted, split.holdout_tasks)
    assert ok_leak is True and leaks == []

    assert res_2t["turn1_solved_count"] == 1
    assert res_2t["turn2_attempted_count"] == 1
    assert res_2t["turn2_repaired_count"] == 1
    assert res_2t["solved_count"] == 2
    assert res_2t["z3_checked_count"] == 2 and res_2t["z3_passed_count"] == 2

    # Pure search control runs cleanly under identical budget with zero LLM calls
    assert res_ps["llm_calls"] == 0
    assert res_ps["budget_contract"] == budget.to_dict()
    assert res_ps["total_count"] == 2
    assert res_ps["solved_count"] == 0


# ==============================================================================
# Test 6: AZR Synthetic Curriculum, Zero Eval Leak & Real Non-None `reuse >= 2`
# ==============================================================================


def test_r2f_6_azr_synthesis_zero_leak_and_reuse_ge2() -> None:
    """Test 6 (RFC_R2F §4.2): Domain-agnostic AZR synthesis, EvalLeak==0 & real non-`None` `reuse >= 2`."""
    from core.tool_execution_protocol import ToolExecutionProtocol

    split = load_compositional_spec_arena()
    train_sub = list(split.train_tasks[:4])  # First 4 Tier 0 Train tasks
    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    budget = SpecBudgetContract(max_turns=2, max_new_tokens=768, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512)

    # Extract Gen 1 concept_lib & refactor from verified Train solutions ONLY
    verified_map = {t.view.task_id: t.oracle.reference_code for t in train_sub}
    g1 = build_gen1_concept_lib_and_refactor(
        train_sub,
        verified_map,
        judge=judge,
        budget=budget,
        min_ast_nodes=15,
        max_new_concepts=6,
    )
    assert g1["promoted_count"] >= 3
    assert g1["train_regression_count"] == 0
    assert len(g1["refactored_traces"]) >= 3

    # Synthesize domain-agnostic 2-stage AZR tasks strictly from Train visible examples + concept_lib
    azr_res = generate_azr_compositional_tasks(
        train_sub,
        g1["source_to_helper_map"],
        g1["concept_lib_code"],
        judge=judge,
        executor=executor,
        holdout_tasks=split.holdout_tasks,
        leak_check_fn=verify_zero_spec_eval_leak,
        seed=0,
        max_tasks=6,
        budget=budget,
    )
    azr_tasks = azr_res["tasks"]
    assert len(azr_tasks) >= 4
    assert azr_res["stats"]["eval_leak_zero"] is True
    assert azr_res["stats"]["eval_leak_count"] == 0

    # Verify every AZR task passes 4 visible + 8 hidden with real non-None concept_lib call & zero holdout leak
    azr_prompts: list[str] = []
    combined_traces: dict[str, list[str]] = {k: list(v) for k, v in g1["refactored_traces"].items()}
    for at in azr_tasks:
        assert len(at.view.visible_examples) == 4
        assert len(at.oracle.hidden_tests) == 8
        v = judge.verify_full(at, at.oracle.reference_code, concept_lib_code=g1["concept_lib_code"])
        assert v.passed is True and v.concept_lib_used is True and len(v.called_concepts_non_none) >= 1
        combined_traces[at.view.task_id] = list(v.called_concepts_non_none)
        azr_prompts.append(build_spec_turn1_prompt(at))

    ok_leak, leaks = verify_zero_spec_eval_leak(azr_prompts, split.holdout_tasks)
    assert ok_leak is True and leaks == []

    # Real non-None cross-task reuse audit MUST prove >= 3 non-trivial concepts with `reuse >= 2`
    reuse_audit = compute_concept_reuse_audit(
        g1["concept_lib_code"],
        task_to_called_concepts=combined_traces,
        min_ast_nodes=15,
    )
    assert reuse_audit["nontrivial_reuse_ge2_count"] >= 3
    for fn_name in reuse_audit["nontrivial_reuse_ge2_names"]:
        info = reuse_audit["per_concept"][fn_name]
        assert info["ast_nodes"] >= 15
        assert info["reuse_count"] >= 2


# ==============================================================================
# Test 7: Full Mock 2-Generation Step 1 Loop (`kl_ref_mode="init_adapter"`) & Gate
# ==============================================================================


def test_r2f_7_mock_step1_two_gen_loop_and_gate() -> None:
    """Test 7 (RFC_R2F §4.2): Full mock 2-gen Step 1 loop with `kl_ref_mode='init_adapter'`, zero leak & gate."""
    import torch
    import torch.nn as nn
    from core.tool_execution_protocol import ToolExecutionProtocol

    split = load_compositional_spec_arena()
    train_sub = list(split.train_tasks[:4])
    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    budget = SpecBudgetContract(max_turns=2, max_new_tokens=768, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512)

    # Gen 1: G_0 solved first 3 tasks; task 3 unsolved
    g0_code_map = {t.view.task_id: t.oracle.reference_code for t in train_sub[:3]}
    g1 = build_gen1_concept_lib_and_refactor(
        train_sub,
        g0_code_map,
        judge=judge,
        budget=budget,
        min_ast_nodes=15,
        max_new_concepts=4,
    )
    assert g1["promoted_count"] == 3 and g1["train_regression_count"] == 0

    azr_res = generate_azr_compositional_tasks(
        train_sub,
        g1["source_to_helper_map"],
        g1["concept_lib_code"],
        judge=judge,
        executor=executor,
        holdout_tasks=split.holdout_tasks,
        leak_check_fn=verify_zero_spec_eval_leak,
        seed=7,
        max_tasks=4,
        budget=budget,
    )
    azr_tasks = azr_res["tasks"]
    assert len(azr_tasks) >= 2

    cold_pairs = build_r2f_coldstart_sft_pairs(
        train_sub,
        g1["refactored_code_map"],
        azr_tasks[:2],
        concept_lib_code=g1["concept_lib_code"],
    )
    assert len(cold_pairs) >= 5

    # Mock on-policy VeRPO GRPO rollout collector on unsolved Train task + unseen AZR task
    rollout_targets = [train_sub[3], azr_tasks[-1]]
    emitted: list[str] = [p["prompt"] for p in cold_pairs]

    def _mock_rollout_gen(prompts: list[str], temps: list[float], sd: int) -> dict[str, Any]:
        # 2 groups x G=4 = 8 rollouts with mixed pass/fail so both groups are active under VeRPO
        outs = [
            f"```python\n{train_sub[3].oracle.reference_code}\n```",
            "```python\ndef solve(x):\n    return None\n```",
            "```python\ndef solve(x):\n    return {}\n```",
            f"```python\n{train_sub[3].oracle.reference_code}\n```",
            f"```python\n{azr_tasks[-1].oracle.reference_code}\n```",
            "```python\ndef solve(x):\n    return None\n```",
            "```python\ndef solve(x):\n    return {}\n```",
            f"```python\n{azr_tasks[-1].oracle.reference_code}\n```",
        ]
        return {
            "ok": True,
            "outputs": outs[: len(prompts)],
            "output_token_counts": [24] * len(prompts),
            "generation_elapsed_sec": 0.1,
            "elapsed_sec": 0.1,
        }

    with AirGapGuard() as ag:
        groups, onpol_sft, rstats = collect_r2f_verpo_grpo_groups(
            rollout_targets,
            generate_fn=_mock_rollout_gen,
            judge=judge,
            concept_lib_code=g1["concept_lib_code"],
            group_size=4,
            temperature=0.7,
            seed=0,
            budget=budget,
            emitted_prompts_sink=emitted,
        )
        # Verify real `kl_ref_mode="init_adapter"` execution on a tiny deterministic LoRA toy model
        class _TinyLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 16)
                self.proj = PureTorchLoRALinear(nn.Linear(16, 16), rank=4, alpha=8.0)
                self.head = nn.Linear(16, 32)
                for p in self.emb.parameters():
                    p.requires_grad_(False)
                for p in self.proj.base_layer.parameters():
                    p.requires_grad_(False)
                for p in self.head.parameters():
                    p.requires_grad_(False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.head(torch.tanh(self.proj(self.emb(input_ids))))

        torch.manual_seed(0)
        toy = _TinyLM()
        with torch.no_grad():
            toy.proj.lora_B.fill_(0.05)  # Simulate Cold-Start init_adapter
        toy_groups = [
            {
                "input_ids": [
                    torch.tensor([[1, 2, 3, 4, 5, 6]]),
                    torch.tensor([[1, 2, 3, 7, 8, 9]]),
                ],
                "labels": [
                    torch.tensor([[-100, -100, -100, 4, 5, 6]]),
                    torch.tensor([[-100, -100, -100, 7, 8, 9]]),
                ],
                "rewards": [groups[0]["rewards"][0], groups[0]["rewards"][1]],
                "is_off_policy": [False, False],
            }
        ]
        grpo_toy_res = train_grpo_on_toy_model(
            toy,
            toy_groups,
            grpo_epochs=2,
            lr=1e-2,
            beta_kl=0.06,
            allow_off_policy=False,
            kl_ref_mode="init_adapter",
        )
        ag_audit = ag.to_audit_dict()

    assert ag_audit["external_ai_calls_phase_b"] == 0
    assert rstats["active_groups"] == 2
    assert rstats["concept_called_passed_rollouts"] >= 2
    assert len(onpol_sft) == 2
    assert grpo_toy_res["kl_ref_mode"] == "init_adapter"
    assert grpo_toy_res["active_groups"] == 1
    assert 0.0 <= grpo_toy_res["mean_kl_vs_ref"] <= 0.50

    ok_leak, leaks = verify_zero_spec_eval_leak(emitted, split.holdout_tasks)
    assert ok_leak is True and leaks == []

    # Step 1 GO / NO-GO gate boundary checks
    g_pass = evaluate_r2f_step1_gate(
        g0_train16_solved=9,
        gen2_train16_solved=11,
        gen2_concept_used_solved=4,
        promoted_nontrivial_reuse_ge2=4,
        train_regression_count=0,
        grpo_active_groups=5,
        max_abs_weight_delta=0.0021,
        kl_ref_mode="init_adapter",
        mean_kl_vs_ref=0.08,
        syntax_passed=6,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=4200.0,
        peak_gpu_mb=6900.0,
        python_gpu_procs=0,
        ollama_ps_mb=0.0,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls=0,
        manifest_verified=True,
    )
    assert g_pass["verdict"] == "GO" and g_pass["step1_pass"] is True

    # Must reject NO-GO if train16 gain < +2 OR kl_ref_mode != init_adapter OR holdout touched
    g_fail = evaluate_r2f_step1_gate(
        g0_train16_solved=9,
        gen2_train16_solved=10,
        gen2_concept_used_solved=4,
        promoted_nontrivial_reuse_ge2=4,
        train_regression_count=0,
        grpo_active_groups=5,
        max_abs_weight_delta=0.0021,
        kl_ref_mode="base",
        mean_kl_vs_ref=0.08,
        syntax_passed=6,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=4200.0,
        peak_gpu_mb=6900.0,
        python_gpu_procs=0,
        ollama_ps_mb=0.0,
        holdout_touched=True,
        eval_leak_zero=True,
        external_ai_calls=0,
        manifest_verified=True,
    )
    assert g_fail["verdict"] == "NO-GO"
    assert "train16_gain_ge_2" in g_fail["failed_checks"]
    assert "kl_ref_mode_init_adapter" in g_fail["failed_checks"]
    assert "holdout_touched_false" in g_fail["failed_checks"]


# ==============================================================================
# Test 8: Fair 6-Arm Budget Parity, `lora_scale=0.0` Ablation & Zero Train Leak
# ==============================================================================


def test_r2f_8_six_arms_fair_budget_ablation_and_zero_leak() -> None:
    """Test 8 (RFC_R2F §4.3): Identical 6-arm SpecBudgetContract, `lora_scale=0.0`, empty lib & zero Hold-out leak."""
    from core.tool_execution_protocol import ToolExecutionProtocol

    split = load_compositional_spec_arena()
    train_sub = list(split.train_tasks[:4])
    holdout_sub = list(split.holdout_tasks[:2])
    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)
    budget = SpecBudgetContract(max_turns=2, max_new_tokens=768, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512)

    # Verify Train-only SFT prompts have ZERO leak against ALL 24 Sealed Hold-out tasks
    train_only_map = {t.view.task_id: t.oracle.reference_code for t in train_sub}
    train_only_pairs = build_r2f_coldstart_sft_pairs(
        train_sub,
        train_only_map,
        [],
        concept_lib_code="",
    )
    ok_leak, leaks = verify_zero_spec_eval_leak([p["prompt"] for p in train_only_pairs], split.holdout_tasks)
    assert ok_leak is True and leaks == []

    # Build a small evolved concept_lib
    evolved_clib = (
        "def helper_demo(x):\n"
        "    out = []\n"
        "    for item in x:\n"
        "        if isinstance(item, int):\n"
        "            out.append(item)\n"
        "    return out\n"
    )
    observed_calls: dict[str, dict[str, Any]] = {}

    def _mock_factory(arm_name: str, adapter_dir: str | None, lora_scale: float):
        observed_calls[arm_name] = {
            "adapter_dir": adapter_dir,
            "lora_scale": float(lora_scale),
            "prompts": [],
        }

        def _gen(prompts: list[str], temps: list[float], sd: int) -> dict[str, Any]:
            observed_calls[arm_name]["prompts"].extend(prompts)
            if arm_name == "G_local_final":
                # Only G_local_final solves both holdout tasks in this mock
                outs = [f"```python\n{holdout_sub[i].oracle.reference_code}\n```" for i in range(len(prompts))]
            else:
                outs = ["```python\ndef solve(x):\n    return None\n```" for _ in prompts]
            return {
                "ok": True,
                "outputs": outs,
                "output_token_counts": [20] * len(prompts),
                "generation_elapsed_sec": 0.1,
                "elapsed_sec": 0.1,
            }

        return _gen

    with AirGapGuard() as ag:
        res = evaluate_r2f_six_arms_fair(
            holdout_sub,
            make_generate_fn=_mock_factory,
            judge=judge,
            evolved_concept_lib_code=evolved_clib,
            evolved_adapter_dir="/mock/evolved_adapter",
            train_only_adapter_dir="/mock/train_only_adapter",
            budget=budget,
            seed=0,
        )
        ag_audit = ag.to_audit_dict()

    assert ag_audit["external_ai_calls_phase_b"] == 0
    assert res["all_budgets_identical"] is True
    assert set(res["arms"].keys()) == set(SIX_ARM_NAMES)

    # Verify exact ablation isolation invariants
    assert observed_calls["G_0"]["adapter_dir"] is None
    assert observed_calls["ablation_train_only"]["adapter_dir"] == "/mock/train_only_adapter"
    assert observed_calls["ablation_no_concept_lib"]["adapter_dir"] == "/mock/evolved_adapter"
    assert observed_calls["ablation_no_weight_update"]["adapter_dir"] == "/mock/evolved_adapter"
    assert observed_calls["ablation_no_weight_update"]["lora_scale"] == 0.0
    assert observed_calls["G_local_final"]["adapter_dir"] == "/mock/evolved_adapter"
    assert observed_calls["G_local_final"]["lora_scale"] == 1.0

    # `ablation_no_concept_lib`, `ablation_train_only`, `G_0` MUST receive ZERO `concept_lib` helpers
    for no_lib_arm in ("G_0", "ablation_train_only", "ablation_no_concept_lib"):
        assert res["arms"][no_lib_arm]["arm_config"]["has_concept_lib"] is False
        assert res["arms"][no_lib_arm]["arm_config"]["concept_lib_len"] == 0
        assert all("helper_demo" not in p for p in observed_calls[no_lib_arm]["prompts"])

    # `ablation_no_weight_update` & `G_local_final` MUST receive evolved `concept_lib`
    for with_lib_arm in ("ablation_no_weight_update", "G_local_final"):
        assert res["arms"][with_lib_arm]["arm_config"]["has_concept_lib"] is True
        assert any("helper_demo" in p for p in observed_calls[with_lib_arm]["prompts"])

    assert res["arms"]["G_local_final"]["solved_count"] == 2
    assert res["arms"]["G_0"]["solved_count"] == 0
    assert res["arms"]["no_llm_pure_search"]["llm_calls"] == 0
    assert res["mcnemar_vs_final"]["G_0"]["a_only_pass"] == 2
    assert res["mcnemar_vs_final"]["G_0"]["b_only_pass"] == 0


# ==============================================================================
# Test 9: Exact Paired McNemar Mathematical Correctness & Multi-Seed Pooling
# ==============================================================================


def test_r2f_9_exact_paired_mcnemar_and_multiseed_aggregation() -> None:
    """Test 9 (RFC_R2F §4.3): Exact binomial paired McNemar & 3-seed (72-eval) pooled report + Gate 2/3."""
    # Exact analytic checks:
    # 1) b=10, c=0 => p_two_sided = 2 * C(10,0) / 2^10 = 2 / 1024 = 0.001953125
    va = [1] * 14 + [0] * 10
    vb = [1] * 4 + [0] * 20
    mc1 = compute_exact_paired_mcnemar(va, vb)
    assert mc1["both_pass"] == 4 and mc1["a_only_pass"] == 10 and mc1["b_only_pass"] == 0
    assert abs(mc1["p_two_sided"] - (2.0 / 1024.0)) < 1e-8
    assert abs(mc1["p_one_sided_a_gt_b"] - (1.0 / 1024.0)) < 1e-8

    # 2) Symmetry: p_two_sided(A, B) == p_two_sided(B, A)
    mc1_rev = compute_exact_paired_mcnemar(vb, va)
    assert mc1_rev["p_two_sided"] == mc1["p_two_sided"]

    # 3) b=8, c=1 (n=9) => p_two_sided = 2 * (C(9,0) + C(9,1)) / 512 = 20 / 512 = 0.0390625
    v3a = [1] * 8 + [0] + [0] * 15
    v3b = [0] * 8 + [1] + [0] * 15
    mc2 = compute_exact_paired_mcnemar(v3a, v3b)
    assert mc2["a_only_pass"] == 8 and mc2["b_only_pass"] == 1
    assert abs(mc2["p_two_sided"] - (20.0 / 512.0)) < 1e-8

    # 4) Zero discordant pairs => p_two_sided == 1.0
    mc0 = compute_exact_paired_mcnemar([1, 0, 1, 0], [1, 0, 1, 0])
    assert mc0["discordant"] == 0 and mc0["p_two_sided"] == 1.0

    # 5) Multi-seed (3 seeds x 24 = 72 evals) pooled aggregation & Gate 2/3 verification
    def _make_mock_seed_report(seed: int) -> dict[str, Any]:
        # Per seed (24 tasks): G_0=6, train_only=7, no_clib=8, no_wt=9, pure_search=0, G_local_final=12
        vecs = {
            "G_0": [1] * 6 + [0] * 18,
            "ablation_train_only": [1] * 7 + [0] * 17,
            "ablation_no_concept_lib": [1] * 8 + [0] * 16,
            "ablation_no_weight_update": [1] * 9 + [0] * 15,
            "no_llm_pure_search": [0] * 24,
            "G_local_final": [1] * 12 + [0] * 12,
        }
        arms = {}
        for nm, vec in vecs.items():
            arms[nm] = {
                "pass_vector": vec,
                "solved_count": sum(vec),
                "total_count": 24,
                "tier_breakdown": {
                    "2": {"solved": sum(vec[:12]), "total": 12},
                    "3": {"solved": sum(vec[12:]), "total": 12},
                },
                "concept_used_solved_count": sum(vec) if nm in ("G_local_final", "ablation_no_weight_update") else 0,
                "z3_checked_count": 8,
                "z3_passed_count": min(8, sum(vec)),
            }
        return {
            "seed": seed,
            "six_arms_holdout": {
                "all_budgets_identical": True,
                "arms": arms,
            },
        }

    pooled = aggregate_r2f_multiseed_holdout_reports([_make_mock_seed_report(0), _make_mock_seed_report(1), _make_mock_seed_report(2)])
    assert pooled["num_seeds"] == 3
    assert pooled["total_evals_per_arm"] == 72
    assert pooled["all_budgets_identical"] is True
    assert pooled["pooled_arms"]["G_0"]["solved_count"] == 18
    assert pooled["pooled_arms"]["G_local_final"]["solved_count"] == 36
    # +18/72 = +25.0 pt, a_only=18, b_only=0 => p = 2 / 2^18 < 1e-4 < 0.01
    assert pooled["mcnemar_vs_final_pooled"]["G_0"]["delta_pct_pt"] == 25.0
    assert pooled["mcnemar_vs_final_pooled"]["G_0"]["p_two_sided"] < 0.01
    assert pooled["gate2_holdout_improvement"]["pass"] is True
    assert pooled["gate3_triple_ablation"]["pass"] is True
