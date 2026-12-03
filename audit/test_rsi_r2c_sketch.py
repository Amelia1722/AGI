"""NEURO-RSI Phase R2 Stage R2-C — Offline Regression Tests (`audit/test_rsi_r2c_sketch.py`).

Implements ALL 5 mandatory offline verification tests from RFC_R2C_SKETCH_Z3_CEGIS.md §4.1:
1. Test 1 (Purity & Hole Cap): ZERO pickle/torch.save/torch.load/app/domain-vocab across new/modified R2-C files,
   `audit_rsi_core_purity` PASS, and `num_holes > min(8, max(1, len(train)-1))` strictly rejected.
2. Test 2 (Real Z3 `.venv_solvers` Hole-Filling & Concrete Pure Python): Solves polynomial & piecewise sketches
   using `.venv_solvers` real Z3, produces pure Python with 0 remaining `HOLE_*` and 0 `z3` imports, and
   passes `ConstitutionalJudge(enable_z3=True)`.
3. Test 3 (Deterministic AST Sketch Abstractor & Exact Restoration): `abstract_program_to_sketch` abstracts
   concrete programs to `HOLE_k` sketches and deterministically restores functionally equivalent programs via Z3.
4. Test 4 (Cold-Start Reference-Policy KL in `grpo_trainer.py`): On a CPU toy model with pre-trained LoRA,
   `kl_ref_mode="init_adapter"` yields `epoch_kls[0] == 0.0` (near-zero initial KL) while maintaining
   `set_lora_scale(model, 0.0)` diff == `0.0` and `safetensors` roundtrip diff == `0.0`.
5. Test 5 (Mock Phase B AirGapGuard & Fair 7-Arm BudgetContract): Verifies `external_ai_calls_phase_b == 0`,
   `EvalLeak == 0`, unified `BudgetContract` across all 7 arms, and strict RFC_R2C §4.2 Step 1 gate.
"""

from __future__ import annotations

import ast
import re
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from core.tool_execution_protocol import ToolExecutionProtocol
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.grpo_trainer import train_grpo_on_toy_model
from rsi.local_lora_trainer import (
    PureTorchLoRALinear,
    inject_lora_adapters,
    load_lora_adapter_safetensors,
    save_lora_adapter_safetensors,
    set_lora_scale,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import BudgetContract
from rsi.r2c_sketch_engine import (
    build_sketch_prompt,
    evaluate_fair_seven_arms_r2c,
    evaluate_r2c_step1_failfast_gate,
)
from rsi.task_protocol import ExamplePair
from rsi.z3_sketch_synthesizer import (
    abstract_program_to_sketch,
    compute_max_holes,
    find_sketch_holes,
    solve_sketch_with_z3,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ==============================================================================
# Test 1: Gate 0 Purity, Zero Domain Vocab & Hard Hole Cap Rejection
# ==============================================================================


def test_r2c_1_purity_zero_domain_vocab_and_hole_cap() -> None:
    """Test 1 (RFC_R2C §4.1): Purity PASS, zero pickle/torch.save/app/domain-vocab, over-parameterized sketch rejected."""
    ok, violations = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"audit_rsi_core_purity failed: {violations}"

    for rel in (
        "rsi/z3_sketch_synthesizer.py",
        "rsi/r2c_sketch_engine.py",
        "rsi/grpo_trainer.py",
        "rsi_r2c_sketch_cegis_run.py",
    ):
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Missing file: {rel}"
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for nd in ast.walk(tree):
            if isinstance(nd, ast.Import):
                for al in nd.names:
                    assert al.name.split(".")[0] not in ("app", "pickle")
            elif isinstance(nd, ast.ImportFrom):
                assert (nd.module or "").split(".")[0] not in ("app", "pickle")
            elif isinstance(nd, ast.Attribute) and isinstance(nd.value, ast.Name):
                if nd.value.id == "torch" and nd.attr in ("save", "load"):
                    raise AssertionError(f"Forbidden torch.{nd.attr} in {rel}")

    for core_rel in ("rsi/z3_sketch_synthesizer.py", "rsi/r2c_sketch_engine.py"):
        low = (REPO_ROOT / core_rel).read_text(encoding="utf-8").lower()
        for pat in (
            r"\blist_functions\b",
            r"\b1d_arc\b",
            r"\bbigbench\b",
            r"\bmath_algo_arena\b",
            r"\bc126\b",
            r"\bc250\b",
            r"\bt[0-3]_0[1-4]\b",
        ):
            assert not re.search(pat, low), f"Domain vocab `{pat}` leaked into {core_rel}"

    # Verify hard hole cap: with 4 examples, max_holes = min(8, max(1, 4-1)) = 3 -> 4 holes MUST be rejected!
    assert compute_max_holes(4) == 3
    assert compute_max_holes(20) == 8
    ex4 = [ExamplePair(i, i * i) for i in range(4)]
    over_sketch = "def solve(x):\n    return HOLE_0 * x**3 + HOLE_1 * x**2 + HOLE_2 * x + HOLE_3\n"
    res = solve_sketch_with_z3(ToolExecutionProtocol(), over_sketch, ex4)
    assert res.ok is False
    assert res.status == "TOO_MANY_HOLES"
    assert res.num_holes == 4
    assert res.max_holes_allowed == 3


# ==============================================================================
# Test 2: Real Z3 (`.venv_solvers`) Hole-Filling & Concrete Pure Python Verification
# ==============================================================================


def test_r2c_2_real_z3_hole_filling_and_constitutional_judge_pass() -> None:
    """Test 2 (RFC_R2C §4.1): Real Z3 fills polynomial & piecewise sketches into 0-HOLE, 0-z3 pure Python."""
    executor = ToolExecutionProtocol()
    judge = ConstitutionalJudge(executor=executor, integrity_guard=ConstitutionalIntegrityGuard(), enable_z3=True)
    split = MathAlgoArena().build_split(seed=0)
    t02 = split.train_tasks[1]  # quadratic polynomial
    t04 = split.train_tasks[3]  # parity piecewise affine

    clib = '''
def eval_polynomial(coeffs, x, mod=None):
    """Evaluate a polynomial with descending numeric coefficients at x."""
    acc = 0
    for c in coeffs:
        acc = acc * x + c
        if mod is not None:
            acc %= mod
    return acc
'''
    # 1. Quadratic polynomial with 3 holes
    sk_quad = "import concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1, HOLE_2), x)\n"
    r_quad = solve_sketch_with_z3(executor, sk_quad, t02.view.train_examples, concept_lib_code=clib)
    assert r_quad.ok and r_quad.status == "SAT", f"Z3 failed quadratic: {r_quad}"
    assert r_quad.z3_used is True
    assert r_quad.hole_values == {"HOLE_0": 2, "HOLE_1": 4, "HOLE_2": 5}
    assert "HOLE_" not in r_quad.concrete_code
    assert "z3" not in r_quad.concrete_code
    v_quad = judge.verify_candidate(t02, r_quad.concrete_code, concept_lib_code=clib)
    assert v_quad.passed is True

    # 2. Piecewise parity affine with 4 holes
    sk_pw = (
        "import concept_lib\n\n"
        "def solve(x):\n"
        "    coeffs = (HOLE_0, HOLE_1) if x % 2 == 0 else (HOLE_2, HOLE_3)\n"
        "    return concept_lib.eval_polynomial(coeffs, x)\n"
    )
    r_pw = solve_sketch_with_z3(executor, sk_pw, t04.view.train_examples, concept_lib_code=clib)
    assert r_pw.ok and r_pw.status == "SAT", f"Z3 failed piecewise: {r_pw}"
    assert r_pw.hole_values == {"HOLE_0": 3, "HOLE_1": 2, "HOLE_2": 2, "HOLE_3": -5}
    assert "HOLE_" not in r_pw.concrete_code
    assert "z3" not in r_pw.concrete_code
    v_pw = judge.verify_candidate(t04, r_pw.concrete_code, concept_lib_code=clib)
    assert v_pw.passed is True

    # 3. Transparent pass-through for 0-hole concrete code
    r_pass = solve_sketch_with_z3(executor, r_quad.concrete_code, t02.view.train_examples, concept_lib_code=clib)
    assert r_pass.ok and r_pass.status == "PASSTHROUGH" and r_pass.z3_used is False


# ==============================================================================
# Test 3: Deterministic AST Sketch Abstractor & Zero-Regression Z3 Restoration
# ==============================================================================


def test_r2c_3_ast_sketch_abstractor_and_deterministic_z3_restoration() -> None:
    """Test 3 (RFC_R2C §4.1): `abstract_program_to_sketch` converts constants to HOLE_k and Z3 restores exact equivalence."""
    executor = ToolExecutionProtocol()
    judge = ConstitutionalJudge(executor=executor, integrity_guard=ConstitutionalIntegrityGuard(), enable_z3=True)
    split = MathAlgoArena().build_split(seed=0)
    t01, t02, t04 = split.train_tasks[0], split.train_tasks[1], split.train_tasks[3]

    clib = '''
def eval_polynomial(coeffs, x, mod=None):
    """Evaluate a polynomial with descending numeric coefficients at x."""
    acc = 0
    for c in coeffs:
        acc = acc * x + c
        if mod is not None:
            acc %= mod
    return acc
'''
    progs = [
        (t01, "import concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((4, -5), x)\n"),
        (t02, "import concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((2, 4, 5), x)\n"),
        (
            t04,
            "import concept_lib\n\ndef solve(x):\n    coeffs = (3, 2) if x % 2 == 0 else (2, -5)\n    return concept_lib.eval_polynomial(coeffs, x)\n",
        ),
    ]
    for task, code in progs:
        res = abstract_program_to_sketch(code, task.view.train_examples, executor=executor, concept_lib_code=clib)
        assert res["abstracted"] is True, f"Abstraction failed for {task.view.task_id}: {res}"
        assert res["num_holes"] >= 2
        assert len(find_sketch_holes(res["sketch_code"])) == res["num_holes"]
        assert "HOLE_" not in res["restored_concrete_code"]
        v = judge.verify_candidate(task, res["restored_concrete_code"], concept_lib_code=clib)
        assert v.passed is True


# ==============================================================================
# Test 4: Cold-Start Reference KL (`kl_ref_mode="init_adapter"`) + scale0==0 + safetensors==0
# ==============================================================================


def test_r2c_4_grpo_init_adapter_reference_kl_and_exact_roundtrip() -> None:
    """Test 4 (RFC_R2C §4.1): Cold-Start `init_adapter` KL starts at 0.0 and preserves scale0==0.0 & safetensors==0.0."""
    torch.manual_seed(0)

    class _ToyLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.q_proj(self.emb(input_ids))) + self.v_proj(self.emb(input_ids))
            return self.head(h)

    model = _ToyLM()
    x_probe = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        base_logits = model(x_probe).clone()

    inject_lora_adapters(model, target_modules=("q_proj", "v_proj"), rank=4, alpha=8.0)

    # Simulate Stage 2A Cold-Start SFT moving LoRA away from frozen theta_0
    opt_cs = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    model.train()
    for _ in range(8):
        opt_cs.zero_grad(set_to_none=True)
        out = model(x_probe)
        loss_cs = nn.functional.cross_entropy(out[:, :-1, :].reshape(-1, 32), x_probe[:, 1:].reshape(-1))
        loss_cs.backward()
        opt_cs.step()

    # Confirm LoRA weights genuinely diverged from frozen base theta_0
    model.eval()
    with torch.no_grad():
        cs_logits = model(x_probe).clone()
    assert float((cs_logits - base_logits).abs().max().item()) > 0.05

    # Run Stage 2B GRPO with `kl_ref_mode="init_adapter"` -> step 1 KL vs Cold-Start ref MUST be 0.0!
    lbl = torch.tensor([[-100, -100, 3, 4, 5, 6]], dtype=torch.long)
    inp_bad = torch.tensor([[1, 2, 7, 8, 9, 10]], dtype=torch.long)
    lbl_bad = torch.tensor([[-100, -100, 7, 8, 9, 10]], dtype=torch.long)
    groups = [
        {
            "input_ids": [x_probe, inp_bad],
            "labels": [lbl, lbl_bad],
            "rewards": [1.0, 0.05],
            "is_off_policy": [False, False],
        }
    ]
    grpo_res = train_grpo_on_toy_model(
        model,
        groups,
        grpo_epochs=3,
        lr=5e-3,
        beta_kl=0.08,
        allow_off_policy=False,
        kl_ref_mode="init_adapter",
    )
    assert grpo_res["kl_ref_mode"] == "init_adapter"
    assert grpo_res["active_groups"] == 1
    assert grpo_res["epoch_kls"][0] == 0.0
    assert grpo_res["mean_kl_vs_ref"] <= 0.50

    # Verify `set_lora_scale(model, 0.0)` exact base restoration == 0.0
    model.eval()
    set_lora_scale(model, 0.0)
    with torch.no_grad():
        s0_logits = model(x_probe).clone()
    set_lora_scale(model, 1.0)
    assert float((s0_logits - base_logits).abs().max().item()) == 0.0

    # Verify `safetensors` roundtrip exact == 0.0
    with torch.no_grad():
        before_save = model(x_probe).clone()
    sb = REPO_ROOT / ".sandbox_tmp"
    sb.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sb, prefix="test_r2c4_st_") as td:
        save_lora_adapter_safetensors(model, td, metadata={"test": "r2c_4"})
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, PureTorchLoRALinear):
                    mod.lora_A.zero_()
                    mod.lora_B.zero_()
        load_lora_adapter_safetensors(model, td)
        with torch.no_grad():
            after_load = model(x_probe).clone()
    assert float((before_save - after_load).abs().max().item()) == 0.0


# ==============================================================================
# Test 5: Mock Phase B AirGapGuard, EvalLeak==0, Fair 7-Arm BudgetContract & Step 1 Gate
# ==============================================================================


def test_r2c_5_mock_phase_b_airgap_seven_arms_and_step1_gate() -> None:
    """Test 5 (RFC_R2C §4.1): Phase B enforces external_ai_calls_phase_b==0, EvalLeak==0, 7-arm BudgetContract parity."""
    executor = ToolExecutionProtocol()
    judge = ConstitutionalJudge(executor=executor, integrity_guard=ConstitutionalIntegrityGuard(), enable_z3=True)
    split = MathAlgoArena().build_split(seed=0)
    t01, t02 = split.train_tasks[0], split.train_tasks[1]

    # Verify zero eval leak on sketch prompts
    sketch_prompts = [build_sketch_prompt(t) for t in split.train_tasks]
    ok_leak, leaks = verify_zero_eval_leak(sketch_prompts, list(split.holdout_tasks))
    assert ok_leak and not leaks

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
    budget = BudgetContract(max_turns=2, max_new_tokens=1024, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512, enable_z3=True)
    sk_lin = "Step 1: linear.\n```python\nimport concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)\n```"
    sk_quad = "Step 1: quadratic.\n```python\nimport concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1, HOLE_2), x)\n```"

    def _mock_local(ad: str | None, prompts: list[str], temps: list[float], sd: int) -> dict[str, object]:
        if ad == "final_ad":
            return {"outputs": [sk_lin, sk_quad][: len(prompts)]}
        return {"outputs": ["```python\ndef solve(x):\n    return 0\n```" for _ in prompts]}

    with AirGapGuard() as ag:
        arms = evaluate_fair_seven_arms_r2c(
            [t01, t02],
            concept_lib_code=clib,
            judge=judge,
            executor=executor,
            local_generate_for_adapter=_mock_local,
            external_1shot_fn=None,
            final_adapter_dir="final_ad",
            distill_adapter_dir="distill_ad",
            budget=budget,
            run_local_arms=True,
            run_external_ref=False,
        )
        assert ag.to_audit_dict()["external_ai_calls_phase_b"] == 0

    ref_arm = evaluate_fair_seven_arms_r2c(
        [t01, t02],
        concept_lib_code="",
        judge=judge,
        executor=executor,
        local_generate_for_adapter=_mock_local,
        external_1shot_fn=lambda p, tag: ("```python\ndef solve(x):\n    return 0\n```", {}),
        final_adapter_dir=None,
        distill_adapter_dir=None,
        budget=budget,
        run_local_arms=False,
        run_external_ref=True,
    )
    arms["agy_1shot_ref"] = ref_arm["agy_1shot_ref"]

    assert arms["G_local_final"]["solved_count"] == 2
    assert arms["G_local_final"]["z3_filled_solved_count"] == 2
    assert arms["G_local_final"]["concept_used_solved_count"] == 2
    for nm in (
        "G_0_local",
        "G_local_final",
        "ablation_sft_distill_only",
        "ablation_no_concept_lib",
        "ablation_no_weight_update",
        "no_llm_pure_search",
    ):
        assert arms[nm]["budget_contract"] == budget.to_dict()
    assert arms["agy_1shot_ref"]["budget_contract"]["max_turns"] == 1

    # Verify strict RFC_R2C §4.2 Step 1 gate
    g_ok = evaluate_r2c_step1_failfast_gate(
        phase_a_solved=8,
        concept_lib_count=3,
        concept_duplicate_count=0,
        concept_train_regression=0,
        z3_sketch_restored_count=5,
        phase_b_train_solved=5,
        phase_b_concept_used_tasks=4,
        grpo_active_groups=4,
        grpo_azr_active_groups=2,
        concept_called_passed_rollouts=5,
        azr_unseen_count=10,
        azr_holdout_overlap=0,
        external_ai_calls_phase_b=0,
        max_abs_weight_delta=0.01,
        mean_kl_vs_ref=0.05,
        peak_proc_mb=3838.0,
        peak_gpu_mb=5500.0,
        syntax_passed=6,
        ckpt_exact=True,
        lora_scale0_diff=0.0,
        eval_leak_zero=True,
    )
    assert g_ok["step1_pass"] is True

    g_bad_kl = evaluate_r2c_step1_failfast_gate(
        phase_a_solved=8,
        concept_lib_count=3,
        concept_duplicate_count=0,
        concept_train_regression=0,
        z3_sketch_restored_count=5,
        phase_b_train_solved=5,
        phase_b_concept_used_tasks=4,
        grpo_active_groups=4,
        grpo_azr_active_groups=2,
        concept_called_passed_rollouts=5,
        azr_unseen_count=10,
        azr_holdout_overlap=0,
        external_ai_calls_phase_b=0,
        max_abs_weight_delta=0.01,
        mean_kl_vs_ref=0.75,
        peak_proc_mb=3838.0,
        peak_gpu_mb=5500.0,
        syntax_passed=6,
        ckpt_exact=True,
        lora_scale0_diff=0.0,
        eval_leak_zero=True,
    )
    assert g_bad_kl["step1_pass"] is False
    assert g_bad_kl["cond3_weight_kl_vram_syntax_ckpt_leak"] is False
