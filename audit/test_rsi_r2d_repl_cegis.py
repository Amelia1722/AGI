"""NEURO-RSI Phase R2 Stage R2-D — Offline Regression Tests (`audit/test_rsi_r2d_repl_cegis.py`).

Implements ALL 4 mandatory offline tests from RFC_R2D_THINKING_REPL_Z3_CEGIS.md §4.1:
1. Test 1 (Purity & Invariants): ZERO pickle/torch.save/torch.load/app/domain-vocab across R2-D files,
   `audit_rsi_core_purity` PASS.
2. Test 2 (Post-`</think>` Priority Extraction & No Premature Stop): Extracts ONLY code strictly after
   `</think>` when present (ignoring wrong scratchpad ```python blocks inside `<think>...</think>`),
   falls back cleanly when `</think>` is absent, and `_has_closed_code_fence(..., require_after_think=True)`
   never fires before `</think>`.
3. Test 3 (OS-Isolated REPL Probe, `stdout <= 240` Cap & Dangerous Import Rejection): Harmless `EXAMPLES`
   difference probe succeeds, long output is hard-truncated to `<= 240` chars, and dangerous imports are blocked.
4. Test 4 (Mock A/B Harness, `AirGapGuard`, Zero Eval Leak & Step 0 Gate): Runs Arm A and Arm B under
   `AirGapGuard` (`external_ai_calls_phase_b == 0`, `EvalLeak == 0`, `N=4` parity, direct-answer fallback,
   and strict RFC §4.3 Go / No-Go gate evaluation).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from core.tool_execution_protocol import ToolExecutionProtocol
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import ThinkingBudgetLogitsProcessor, _has_closed_code_fence
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import BudgetContract
from rsi.r2d_repl_cegis_engine import (
    MAX_REPL_STDOUT_CHARS,
    evaluate_r2d_step0_gate,
    execute_scientific_repl_probe,
    extract_code_after_think,
    run_arm_a_no_repl,
    run_arm_b_with_repl,
)
from rsi.task_protocol import ExamplePair

REPO_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# Test 1: Gate 0 Purity & Zero Forbidden Patterns
# ==============================================================================


def test_r2d_1_purity_and_zero_forbidden_patterns() -> None:
    """Test 1 (RFC_R2D §4.1): Zero pickle/torch.save/app/domain-vocab & `audit_rsi_core_purity` PASS."""
    ok, violations = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"audit_rsi_core_purity failed: {violations}"

    for rel in (
        "rsi/r2d_repl_cegis_engine.py",
        "rsi/local_lora_trainer.py",
        "rsi_r2d_0_thinking_repl_ab_smoke.py",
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

    # Ensure core engine `rsi/r2d_repl_cegis_engine.py` contains zero hardcoded benchmark task IDs
    core_src = (REPO_ROOT / "rsi/r2d_repl_cegis_engine.py").read_text(encoding="utf-8")
    for tok in ("T0_01", "T0_03", "T1_01", "T3_01", "1d_arc", "list_functions"):
        assert tok not in core_src, f"Hardcoded benchmark token `{tok}` found in rsi/r2d_repl_cegis_engine.py"


# ==============================================================================
# Test 2: Post-`</think>` Priority Extraction & Stopping Criteria Guard
# ==============================================================================


def test_r2d_2_post_think_extraction_and_no_premature_stop() -> None:
    """Test 2 (RFC_R2D §4.1): Ignore `<think>` code fragments; only stop/extract after `</think>`."""
    raw_with_think = (
        "<think>\nLet me test a wrong draft:\n"
        "```python\ndef solve(x):\n    return 0\n```\n"
        "Wait, that is wrong! The true rule is x + 1.\n"
        "</think>\n"
        "Here is the verified solution:\n"
        "```python\ndef solve(x):\n    return x + 1\n```\n"
    )
    extracted = extract_code_after_think(raw_with_think, prefer_solve=True)
    assert "return x + 1" in extracted
    assert "return 0" not in extracted

    # Premature stop check: fence inside `<think>` BEFORE `</think>` must NOT trigger stopping
    incomplete_think = "<think>\nDraft:\n```python\ndef solve(x):\n    return 0\n```\nStill thinking..."
    assert _has_closed_code_fence(incomplete_think, require_solve=True, require_after_think=True) is False
    assert _has_closed_code_fence(raw_with_think, require_solve=True, require_after_think=True) is True

    # Also verify fallback when `</think>` is absent (e.g. non-thinking response)
    no_think_raw = "```python\ndef solve(x):\n    return 2 * x\n```"
    assert "return 2 * x" in extract_code_after_think(no_think_raw, prefer_solve=True)


# ==============================================================================
# Test 3: OS-Isolated REPL Probe, `stdout <= 240` Cap & Dangerous Import Block
# ==============================================================================


def test_r2d_3_repl_probe_isolation_240char_cap_and_ast_block() -> None:
    """Test 3 (RFC_R2D §4.1): Harmless `EXAMPLES` probe passes, long stdout <= 240 chars, dangerous import blocked."""
    executor = ToolExecutionProtocol()
    examples = [
        ExamplePair(0, 5),
        ExamplePair(1, 11),
        ExamplePair(2, 21),
        ExamplePair(3, 35),
    ]

    # 3a. Harmless numerical probe over `EXAMPLES`
    probe_ok = (
        "ys = [y for _, y in EXAMPLES]\n"
        "d1 = [ys[i+1] - ys[i] for i in range(len(ys)-1)]\n"
        "d2 = [d1[i+1] - d1[i] for i in range(len(d1)-1)]\n"
        "print('d1=', d1, 'd2=', d2)\n"
    )
    r_ok = execute_scientific_repl_probe(executor, probe_ok, examples)
    assert r_ok["ok"] is True
    assert r_ok["ast_ok"] is True
    assert r_ok["effective_probe"] is True
    assert "d1= [6, 10, 14]" in r_ok["stdout"]
    assert "d2= [4, 4]" in r_ok["stdout"]
    assert len(r_ok["stdout"]) <= MAX_REPL_STDOUT_CHARS

    # 3b. Verbose stdout must be hard-truncated to `<= 240` chars
    probe_long = "print('A' * 1000)"
    r_long = execute_scientific_repl_probe(executor, probe_long, examples)
    assert r_long["ok"] is True
    assert r_long["stdout_truncated"] is True
    assert len(r_long["stdout"]) <= 240

    # 3c. Dangerous import must be blocked by AST shield before execution
    for bad_probe in ("import os\nprint(os.getcwd())", "import socket\nprint(socket.gethostname())"):
        r_bad = execute_scientific_repl_probe(executor, bad_probe, examples)
        assert r_bad["ok"] is False
        assert r_bad["ast_ok"] is False
        assert r_bad["effective_probe"] is False


# ==============================================================================
# Test 4: Mock A/B Harness, `AirGapGuard`, Zero Eval Leak & Step 0 Gate
# ==============================================================================


def test_r2d_4_mock_ab_harness_airgap_zero_leak_and_step0_gate() -> None:
    """Test 4 (RFC_R2D §4.1): Arm A & Arm B run under AirGapGuard with N=4 parity, EvalLeak==0 & strict gate."""
    executor = ToolExecutionProtocol()
    judge = ConstitutionalJudge(
        executor=executor,
        integrity_guard=ConstitutionalIntegrityGuard(),
        enable_z3=True,
    )
    split = MathAlgoArena().build_split(seed=0)
    tasks_sub = list(split.train_tasks[:4])  # T0_01, T0_02, T0_03, T0_04

    clib = '''
def eval_polynomial(coeffs, x, mod=None):
    """Evaluate polynomial with descending integer coefficients at x."""
    acc = 0
    for c in coeffs:
        acc = acc * x + c
        if mod is not None:
            acc %= mod
    return acc
'''

    def _mock_gen(prompts: list[str], temps: list[float], seed: int, is_probe_turn: bool) -> dict[str, Any]:
        outs: list[str] = []
        toks: list[int] = []
        for idx, p in enumerate(prompts):
            if is_probe_turn:
                # Task 0 (T0_01): direct-answer fallback sketch -> skips Turn 2
                if "f(0) == -5" in p:
                    o = "<think>Linear.\n```python\ndef solve(x): return 999\n```\n</think>\n```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)\n```"
                else:
                    # Emit a harmless diagnostic REPL probe
                    o = "<think>Probe examples.</think>\n```python\nprint('n=', len(EXAMPLES), 'first=', EXAMPLES[0])\n```"
            else:
                if "f(0) == -5" in p:
                    o = "<think>Linear.</think>\n```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)\n```"
                elif "f(0) == 5" in p and "f(1) == 11" in p:
                    o = "<think>Quadratic.</think>\n```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1, HOLE_2), x)\n```"
                elif "list[int] -> int" in p:
                    # Non-poly T0_03 solved only on candidate #2 (verifies Best-of-4 filtering!)
                    if (idx % 4) == 2:
                        o = "<think>Weighted sum.</think>\n```python\ndef solve(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n```"
                    else:
                        o = "<think>Wrong draft.</think>\n```python\ndef solve(x):\n    return sum(x)\n```"
                else:
                    # Non-poly T0_04 piecewise sketch solved by real Z3
                    o = (
                        "<think>Even/odd split.</think>\n```python\nimport concept_lib\n"
                        "def solve(x):\n    coeffs = (HOLE_0, HOLE_1) if x % 2 == 0 else (HOLE_2, HOLE_3)\n"
                        "    return concept_lib.eval_polynomial(coeffs, x)\n```"
                    )
            outs.append(o)
            toks.append(len(o.split()))
        return {"ok": True, "outputs": outs, "output_token_counts": toks, "generation_elapsed_sec": 0.5, "elapsed_sec": 0.5, "tokens_per_sec": 100.0}

    emitted: list[str] = []
    non_poly = ("T0_03", "T0_04")
    with AirGapGuard() as ag:
        arm_a = run_arm_a_no_repl(
            tasks_sub,
            generate_fn=_mock_gen,
            judge=judge,
            executor=executor,
            concept_lib_code=clib,
            num_samples=4,
            temperature=0.6,
            seed=0,
            budget=BudgetContract(max_turns=1, max_new_tokens=2048),
            non_poly_task_ids=non_poly,
            emitted_prompts_sink=emitted,
        )
        arm_b = run_arm_b_with_repl(
            tasks_sub,
            generate_fn=_mock_gen,
            judge=judge,
            executor=executor,
            concept_lib_code=clib,
            num_samples=4,
            temperature=0.6,
            seed=0,
            budget=BudgetContract(max_turns=2, max_new_tokens=2048),
            non_poly_task_ids=non_poly,
            emitted_prompts_sink=emitted,
        )
        ag_audit = ag.to_audit_dict()

    assert ag_audit["external_ai_calls_phase_b"] == 0
    ok_leak, leaks = verify_zero_eval_leak(emitted, list(split.holdout_tasks))
    assert ok_leak and not leaks

    assert arm_a["num_samples"] == 4
    assert arm_b["num_samples"] == 4
    assert arm_a["pass_at_4_count"] == 4
    assert arm_a["pass_at_1_count"] == 3  # T0_03 passed on cand #2, not #0
    assert arm_a["non_poly_solved_count"] == 2
    assert arm_b["pass_at_4_count"] == 4
    assert arm_b["direct_answer_skip_count"] == 1
    assert arm_b["effective_probe_count"] == 3
    assert arm_b["effective_probe_rate"] == 1.0
    assert all(r["stdout_len"] <= 240 for r in arm_b["per_task_repl"])

    gate_go = evaluate_r2d_step0_gate(
        qlora_finite_loss=True,
        qlora_nonzero_grad=True,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=3900.0,
        peak_gpu_mb=5600.0,
        python_gpu_procs=0,
        subproc_delta_median_mb=0.0,
        ollama_ps_mb=0.0,
        syntax_passed=6,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls_phase_b=0,
        arm_a_solved=4,
        arm_a_non_poly=2,
        arm_b_solved=5,
        arm_b_non_poly=3,
    )
    assert gate_go["verdict"] == "GO"
    assert gate_go["winner_arm"] == "Arm_B_With_REPL"

    gate_nogo = evaluate_r2d_step0_gate(
        qlora_finite_loss=True,
        qlora_nonzero_grad=True,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=3900.0,
        peak_gpu_mb=5600.0,
        python_gpu_procs=0,
        subproc_delta_median_mb=0.0,
        ollama_ps_mb=0.0,
        syntax_passed=6,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls_phase_b=0,
        arm_a_solved=3,
        arm_a_non_poly=1,
        arm_b_solved=4,
        arm_b_non_poly=1,  # non_poly < 2 -> MUST be NO-GO
    )
    assert gate_nogo["verdict"] == "NO-GO"


# ==============================================================================
# Test 5: Per-Row Batch `ThinkingBudgetLogitsProcessor` (RFC_R2D v1.1 §2.4 & §4.4)
# ==============================================================================


def test_r2d_5_thinking_budget_logits_processor_batch_isolation() -> None:
    """Test 5 (RFC_R2D v1.1 §4.4): Untouched naturally-closed row + forced 2-step closure + normal sampling restore."""
    import torch

    vocab = 32
    prompt_len = 4
    max_think = 3
    think_close_id = 29
    newline_id = 30

    proc = ThinkingBudgetLogitsProcessor(
        prompt_len=prompt_len,
        max_thinking_tokens=max_think,
        think_close_token_id=think_close_id,
        newline_token_id=newline_id,
    )

    # Batch size = 3:
    # - Row 0 closes naturally at gen_step=1 (emits `think_close_id`)
    # - Row 1 & Row 2 stay unclosed up to `max_think=3`
    torch.manual_seed(0)
    ids = torch.tensor(
        [
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )

    # Step 0 (gen_steps=0 < 3): no row modified
    s0 = torch.randn(3, vocab)
    out0 = proc(ids, s0.clone())
    assert torch.equal(out0, s0)
    # Row 0 emits think_close_id naturally; rows 1 & 2 emit ordinary tokens
    ids = torch.cat([ids, torch.tensor([[think_close_id], [5], [6]])], dim=1)

    # Step 1 (gen_steps=1 < 3): processor observes Row 0 closed; no row modified
    s1 = torch.randn(3, vocab)
    out1 = proc(ids, s1.clone())
    assert torch.equal(out1, s1)
    ids = torch.cat([ids, torch.tensor([[7], [8], [9]])], dim=1)

    # Step 2 (gen_steps=2 < 3): no row modified
    s2 = torch.randn(3, vocab)
    out2 = proc(ids, s2.clone())
    assert torch.equal(out2, s2)
    ids = torch.cat([ids, torch.tensor([[10], [11], [12]])], dim=1)

    # Step 3 (gen_steps=3 == max_think):
    # - Row 0 (naturally closed) MUST be bit-for-bit untouched
    # - Row 1 & Row 2 (unclosed) MUST be forced to `think_close_id`
    s3 = torch.randn(3, vocab)
    out3 = proc(ids, s3.clone())
    assert torch.equal(out3[0], s3[0])
    for r in (1, 2):
        assert int(out3[r].argmax().item()) == think_close_id
        assert float(out3[r, think_close_id].item()) == 0.0
        other_mask = torch.arange(vocab) != think_close_id
        assert torch.isneginf(out3[r, other_mask]).all()
    ids = torch.cat([ids, torch.tensor([[13], [think_close_id], [think_close_id]])], dim=1)

    # Step 4 (gen_steps=4 == max_think + 1):
    # - Row 0 still untouched
    # - Row 1 & Row 2 forced to `newline_id` (2nd step of <=2-step termination sequence)
    s4 = torch.randn(3, vocab)
    out4 = proc(ids, s4.clone())
    assert torch.equal(out4[0], s4[0])
    for r in (1, 2):
        assert int(out4[r].argmax().item()) == newline_id
        assert float(out4[r, newline_id].item()) == 0.0
    ids = torch.cat([ids, torch.tensor([[14], [newline_id], [newline_id]])], dim=1)

    # Step 5 (gen_steps=5 == max_think + 2): ALL rows return to normal sampling (bit-for-bit untouched!)
    s5 = torch.randn(3, vocab)
    out5 = proc(ids, s5.clone())
    assert torch.equal(out5, s5)

    # Verify exact forced count == 2 (Row 1 and Row 2 ONLY; Row 0 NOT counted)
    assert proc.forced_count == 2


# ==============================================================================
# Test 6: 3-Turn Multi-Turn REPL + Error Self-Correction & Zero Eval Leak (RFC v2.0 §4.5)
# ==============================================================================


def test_r2d_6_multiturn_3turn_repl_error_self_correction_and_zero_leak() -> None:
    """Test 6 (RFC_R2D v2.0 §4.5): Turn 1 error <=240 chars -> Turn 2 self-corrected probe -> Turn 3 handoff & EvalLeak==0."""
    executor = ToolExecutionProtocol()
    judge = ConstitutionalJudge(
        executor=executor,
        integrity_guard=ConstitutionalIntegrityGuard(),
        enable_z3=True,
    )
    split = MathAlgoArena().build_split(seed=0)
    tasks_3 = [split.train_tasks[0], split.train_tasks[2], split.train_tasks[3]]  # T0_01, T0_03, T0_04

    clib = '''
def eval_polynomial(coeffs, x, mod=None):
    """Evaluate polynomial with descending integer coefficients at x."""
    acc = 0
    for c in coeffs:
        acc = acc * x + c
        if mod is not None:
            acc %= mod
    return acc
'''

    observed_calls: list[dict[str, Any]] = []

    def _mock_3turn_gen(prompts: list[str], temps: list[float], seed: int, is_probe_turn: bool) -> dict[str, Any]:
        observed_calls.append({"n": len(prompts), "temps": list(temps), "seed": seed, "is_probe": is_probe_turn, "prompts": list(prompts)})
        outs: list[str] = []
        toks: list[int] = []
        for p in prompts:
            if is_probe_turn and "Your Turn 1 script:" not in p:
                # Turn 1 (temp=0.2)
                if "f(0) == -5" in p:
                    # T0_01: direct solve -> skips Turn 2 & Turn 3
                    o = "```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)\n```"
                elif "list[int] -> int" in p:
                    # T0_03: deliberately trigger a runtime ZeroDivisionError in Turn 1 probe
                    o = "```python\nval = 1 // 0\nprint('should_not_reach', val)\n```"
                else:
                    # T0_04: valid Turn 1 parity diagnostic probe
                    o = "```python\neven = [(x, y) for x, y in EXAMPLES if x % 2 == 0]\nodd = [(x, y) for x, y in EXAMPLES if x % 2 != 0]\nprint('even=', even[:2], 'odd=', odd[:2])\n```"
            elif is_probe_turn and "Your Turn 1 script:" in p:
                # Turn 2 (temp=0.3): self-correction / follow-up
                if "list[int] -> int" in p:
                    # Must have received the <=240-char ZeroDivisionError summary from Turn 1
                    assert "ZeroDivisionError" in p
                    o = "```python\nres = [(y, sum((i + 1) * v for i, v in enumerate(x))) for x, y in EXAMPLES]\nprint('weighted_match=', all(a == b for a, b in res), 'pairs=', res[:3])\n```"
                else:
                    # T0_04: direct solve after Turn 1 parity probe -> skips Turn 3
                    assert "even=" in p and "odd=" in p
                    o = (
                        "```python\nimport concept_lib\n"
                        "def solve(x):\n    coeffs = (HOLE_0, HOLE_1) if x % 2 == 0 else (HOLE_2, HOLE_3)\n"
                        "    return concept_lib.eval_polynomial(coeffs, x)\n```"
                    )
            else:
                # Turn 3 (temp=0.6, N=4): only T0_03 should remain; must receive Turn 2 observation
                assert "list[int] -> int" in p
                assert "weighted_match= True" in p
                o = "```python\ndef solve(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n```"
            outs.append(o)
            toks.append(len(o.split()))
        return {
            "ok": True,
            "outputs": outs,
            "output_token_counts": toks,
            "generation_elapsed_sec": 0.4,
            "elapsed_sec": 0.4,
            "tokens_per_sec": 120.0,
        }

    emitted: list[str] = []
    with AirGapGuard() as ag:
        arm_b = run_arm_b_with_repl(
            tasks_3,
            generate_fn=_mock_3turn_gen,
            judge=judge,
            executor=executor,
            concept_lib_code=clib,
            num_samples=4,
            temperature=0.6,
            turn1_temperature=0.2,
            turn2_temperature=0.3,
            max_turns=3,
            seed=0,
            budget=BudgetContract(max_turns=3, max_new_tokens=768),
            non_poly_task_ids=("T0_03", "T0_04"),
            emitted_prompts_sink=emitted,
            use_thinking_format=False,
        )
        ag_audit = ag.to_audit_dict()

    assert ag_audit["external_ai_calls_phase_b"] == 0
    ok_leak, leaks = verify_zero_eval_leak(emitted, list(split.holdout_tasks))
    assert ok_leak and not leaks

    # Verify exact 3-turn call sequence and temperatures (0.2 -> 0.3 -> 0.6)
    assert len(observed_calls) == 3
    assert observed_calls[0]["n"] == 3 and observed_calls[0]["temps"] == [0.2, 0.2, 0.2] and observed_calls[0]["is_probe"] is True
    assert observed_calls[1]["n"] == 2 and observed_calls[1]["temps"] == [0.3, 0.3] and observed_calls[1]["is_probe"] is True
    assert observed_calls[2]["n"] == 4 and observed_calls[2]["temps"] == [0.6, 0.6, 0.6, 0.6] and observed_calls[2]["is_probe"] is False

    # Verify solved counts, skips, self-correction & bounded stdout/error lengths
    assert arm_b["max_turns"] == 3
    assert arm_b["pass_at_4_count"] == 3
    assert arm_b["non_poly_solved_count"] == 2
    assert arm_b["direct_answer_skip_turn1_count"] == 1
    assert arm_b["direct_answer_skip_turn2_count"] == 1
    assert arm_b["direct_answer_skip_count"] == 2
    assert arm_b["turn1_effective_probe_count"] == 1
    assert arm_b["turn1_effective_probe_rate"] == 0.5
    assert arm_b["turn2_effective_probe_count"] == 1
    assert arm_b["turn2_effective_probe_rate"] == 1.0
    assert arm_b["overall_effective_probe_count"] == 2
    assert arm_b["overall_effective_probe_rate"] == 1.0
    assert arm_b["self_correction_success_count"] == 1
    assert arm_b["probe_error_self_correction_count"] == 1
    for rec in arm_b["per_task_repl"]:
        assert rec["stdout_len"] <= MAX_REPL_STDOUT_CHARS
        assert len(rec["turn1"]["error"]) <= MAX_REPL_STDOUT_CHARS
        if "turn2" in rec:
            assert rec["turn2"]["stdout_len"] <= MAX_REPL_STDOUT_CHARS
            assert len(rec["turn2"]["error"]) <= MAX_REPL_STDOUT_CHARS

    # Verify RFC v2.0 §4.5 probe-rate gate enforcement & arm_b_strictly_beats_arm_a
    gate_pass = evaluate_r2d_step0_gate(
        qlora_finite_loss=True,
        qlora_nonzero_grad=True,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=3900.0,
        peak_gpu_mb=6200.0,
        python_gpu_procs=0,
        subproc_delta_median_mb=0.0,
        ollama_ps_mb=0.0,
        syntax_passed=6,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls_phase_b=0,
        arm_a_solved=2,
        arm_a_non_poly=0,
        arm_b_solved=4,
        arm_b_non_poly=2,
        arm_b_overall_effective_probe_rate=0.75,
        require_arm_b_probe_rate_ge_050=True,
    )
    assert gate_pass["verdict"] == "GO"
    assert gate_pass["arm_b_strictly_beats_arm_a"] is True
    assert gate_pass["details"]["arm_b_effective_probe_rate_ge_050"] is True

    gate_low_probe = evaluate_r2d_step0_gate(
        qlora_finite_loss=True,
        qlora_nonzero_grad=True,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=3900.0,
        peak_gpu_mb=6200.0,
        python_gpu_procs=0,
        subproc_delta_median_mb=0.0,
        ollama_ps_mb=0.0,
        syntax_passed=6,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls_phase_b=0,
        arm_a_solved=2,
        arm_a_non_poly=0,
        arm_b_solved=4,
        arm_b_non_poly=2,
        arm_b_overall_effective_probe_rate=0.25,
        require_arm_b_probe_rate_ge_050=True,
    )
    assert gate_low_probe["verdict"] == "NO-GO"
    assert gate_low_probe["details"]["arm_b_effective_probe_rate_ge_050"] is False


