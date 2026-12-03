"""NEURO-RSI Phase R2 Stage R2-E — Offline Regression Tests (`audit/test_rsi_r2e_colab_scale.py`).

Implements ALL 4 mandatory offline tests from RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md §3.1:
1. Test 1 (Purity & Immutable Boundaries): ZERO `pickle`/`torch.save`/`torch.load`/`app/` across
   all R2-E files, `audit_rsi_core_purity` PASS, and valid thin-cell `NEURO_RSI_R2E_A100.ipynb`.
2. Test 2 (Cross-Platform Isolation Contract): Windows path preservation on `win32`, POSIX solver
   Python resolution order (`.venv_solvers/bin/python` -> `NEURO_RSI_SOLVER_PYTHON` -> `sys.executable`),
   deterministic `RLIMIT_AS`/`RLIMIT_CPU` bounds, and secret-stripped POSIX env.
3. Test 3 (Hybrid `enable_thinking` Toggle & Post-`</think>` Extraction): `format_chat_prompt` toggles
   `enable_thinking=False` vs `True` (with graceful fallback), and 3-turn hybrid Arm B uses non-thinking
   prompts on Turn 1–2 and thinking prompts on Turn 3 with strict post-`</think>` extraction.
4. Test 4 (Colab Step 0 Mock Dry-Run, `HF_HUB_OFFLINE`, `AirGapGuard`, Zero Eval Leak & SHA-256 Manifest):
   End-to-end mock run of `colab/r2e_colab_runner.py` verifying Phase A real-Z3 8/8 re-verification,
   single-load hybrid switching, `HF_HUB_OFFLINE=1`, `external_ai_calls_phase_b == 0`,
   `holdout_touched == False`, `EvalLeak == 0`, SHA-256 manifest + Drive mirror, and RFC §3.3 gate.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.r2e_colab_runner import run_r2e_step0
from core.tool_execution_protocol import (
    SandboxPolicy,
    ToolExecutionProtocol,
    compute_posix_rlimits,
    resolve_solver_python,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import format_chat_prompt
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import BudgetContract
from rsi.r2d_repl_cegis_engine import (
    evaluate_r2e_step0_gate,
    extract_code_after_think,
    run_arm_b_with_repl,
)


# ==============================================================================
# Test 1: Purity, Zero Forbidden Patterns & Valid Thin Notebook
# ==============================================================================


def test_r2e_1_purity_and_immutable_boundaries() -> None:
    """Test 1 (RFC_R2E §3.1): Zero pickle/torch.save/app across R2-E files & valid notebook schema."""
    ok, violations = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"audit_rsi_core_purity failed: {violations}"

    for rel in (
        "core/tool_execution_protocol.py",
        "rsi/local_lora_trainer.py",
        "rsi/r2d_repl_cegis_engine.py",
        "colab/r2e_colab_runner.py",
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

    nb_path = REPO_ROOT / "colab" / "NEURO_RSI_R2E_A100.ipynb"
    assert nb_path.is_file(), "colab/NEURO_RSI_R2E_A100.ipynb missing"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4
    joined_src = "\n".join("".join(c.get("source") or []) for c in code_cells)
    for required_tok in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "colab/r2e_colab_runner.py",
        "--step0-only",
        "stage_r2e_0_a100_ab_seed0.json",
        "z3-solver",
    ):
        assert required_tok in joined_src, f"Notebook missing required contract token: {required_tok}"


# ==============================================================================
# Test 2: Cross-Platform Isolation Contract (Windows & POSIX/Colab)
# ==============================================================================


def test_r2e_2_cross_platform_isolation_contract() -> None:
    """Test 2 (RFC_R2E §3.1): Windows untouched + POSIX solver resolution, RLIMIT bounds & sanitized env."""
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / ".sandbox_tmp", prefix="r2e_posix_") as td:
        fake_repo = Path(td)
        fallback_py = fake_repo / "usr_bin_python"
        fallback_py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

        # 2a. Windows platform preserves exact `.venv_solvers/Scripts/python.exe` path
        win_p = resolve_solver_python(repo_root=fake_repo, platform="win32", env={}, fallback_executable=fallback_py)
        assert win_p == fake_repo / ".venv_solvers" / "Scripts" / "python.exe"

        # 2b. POSIX precedence: fallback -> NEURO_RSI_SOLVER_PYTHON -> .venv_solvers/bin/python
        p_fallback = resolve_solver_python(
            repo_root=fake_repo, platform="linux", env={}, fallback_executable=fallback_py
        )
        assert p_fallback == fallback_py

        env_py = fake_repo / "custom_solver_py"
        env_py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        p_env = resolve_solver_python(
            repo_root=fake_repo,
            platform="linux",
            env={"NEURO_RSI_SOLVER_PYTHON": str(env_py)},
            fallback_executable=fallback_py,
        )
        assert p_env == env_py

        venv_py = fake_repo / ".venv_solvers" / "bin" / "python"
        venv_py.parent.mkdir(parents=True, exist_ok=True)
        venv_py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        p_venv = resolve_solver_python(
            repo_root=fake_repo,
            platform="linux",
            env={"NEURO_RSI_SOLVER_PYTHON": str(env_py)},
            fallback_executable=fallback_py,
        )
        assert p_venv == venv_py

    # 2c. Deterministic POSIX RLIMIT helper
    lim_std = compute_posix_rlimits(256, 2.0, use_solver_venv=False)
    lim_z3 = compute_posix_rlimits(512, 3.0, use_solver_venv=True)
    assert lim_std["rlimit_as_bytes"] == 256 * 1024 * 1024
    assert lim_std["rlimit_cpu_sec"] == 3
    assert lim_z3["rlimit_as_bytes"] == 1024 * 1024 * 1024
    assert lim_z3["rlimit_cpu_sec"] == 4

    # 2d. POSIX sanitized env strips host secrets & caps glibc malloc arenas
    os.environ["R2E_SECRET_TOKEN_TEST"] = "SHOULD_NEVER_LEAK"
    try:
        posix_env = ToolExecutionProtocol._sanitized_env(Path("/usr/bin/python3"), platform="linux")
        assert "R2E_SECRET_TOKEN_TEST" not in posix_env
        assert posix_env["MALLOC_ARENA_MAX"] == "2"
        assert posix_env["OMP_NUM_THREADS"] == "1"
        assert "/usr/bin" in posix_env["PATH"]
    finally:
        os.environ.pop("R2E_SECRET_TOKEN_TEST", None)

    # 2e. Live current-OS execution smoke
    proto = ToolExecutionProtocol()
    res = proto.execute_python_json(
        "import json\nprint(json.dumps({'ok': 1 + 2}))\n",
        payload={},
        policy=SandboxPolicy(timeout_sec=3.0, max_memory_mb=256),
    )
    assert res.ok and res.parsed_json == {"ok": 3}
    if sys.platform == "win32":
        assert res.os_job_isolated is True


# ==============================================================================
# Test 3: Hybrid `enable_thinking` Chat Template Toggle & Post-`</think>` Extraction
# ==============================================================================


def test_r2e_3_hybrid_enable_thinking_toggle_and_post_think_extraction() -> None:
    """Test 3 (RFC_R2E §3.1): Toggle `enable_thinking=False/True` cleanly & extract strictly post-`</think>`."""

    class _HybridMockTokenizer:
        chat_template = "qwen3_hybrid"

        def __init__(self) -> None:
            self.calls: list[bool | None] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            self.calls.append(enable_thinking)
            suffix = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            return f"<sys>{messages[0]['content']}</sys><usr>{messages[1]['content']}</usr><asst>{suffix}"

    class _LegacyMockTokenizer:
        chat_template = "legacy"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            return f"<legacy>{messages[1]['content']}</legacy>"

    tok = _HybridMockTokenizer()
    p_no_think, used_nt = format_chat_prompt(tok, "hello", system_prompt="sys", enable_thinking=False)
    p_think, used_th = format_chat_prompt(tok, "hello", system_prompt="sys", enable_thinking=True)
    assert used_nt is True and used_th is True
    assert tok.calls == [False, True]
    assert p_no_think.endswith("<think>\n\n</think>\n\n")
    assert p_think.endswith("<think>\n")

    legacy_tok = _LegacyMockTokenizer()
    p_leg, used_leg = format_chat_prompt(legacy_tok, "hello", system_prompt="sys", enable_thinking=False)
    assert used_leg is True and p_leg == "<legacy>hello</legacy>"

    # Verify hybrid 3-turn Arm B emits non-thinking prompts on Turn 1-2 & thinking prompts on Turn 3
    executor = ToolExecutionProtocol()
    judge = ConstitutionalJudge(
        executor=executor,
        integrity_guard=ConstitutionalIntegrityGuard(),
        enable_z3=True,
    )
    split = MathAlgoArena().build_split(seed=0)
    t03 = [t for t in split.train_tasks if t.view.task_id == "T0_03"][0]
    turn_log: list[tuple[bool, bool]] = []

    def _mock_hybrid_gen(prompts: list[str], temps: list[float], seed: int, is_probe_turn: bool) -> dict[str, Any]:
        for p in prompts:
            turn_log.append((bool(is_probe_turn), "After `</think>`" in p))
        outs: list[str] = []
        for p in prompts:
            if is_probe_turn:
                outs.append("```python\nprint('n=', len(EXAMPLES))\n```")
            else:
                outs.append(
                    "<think>Wrong draft:\n```python\ndef solve(x):\n    return 0\n```\n"
                    "Wait, weighted sum matches.\n</think>\n"
                    "```python\ndef solve(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n```"
                )
        return {
            "ok": True,
            "outputs": outs,
            "output_token_counts": [len(o.split()) for o in outs],
            "generation_elapsed_sec": 0.2,
            "elapsed_sec": 0.2,
            "tokens_per_sec": 100.0,
        }

    with AirGapGuard():
        res_b = run_arm_b_with_repl(
            [t03],
            generate_fn=_mock_hybrid_gen,
            judge=judge,
            executor=executor,
            num_samples=2,
            temperature=0.6,
            turn1_temperature=0.2,
            turn2_temperature=0.3,
            max_turns=3,
            seed=0,
            budget=BudgetContract(max_turns=3, max_new_tokens=4096),
            non_poly_task_ids=("T0_03",),
            use_thinking_format=False,
            final_turn_use_thinking_format=True,
        )

    # Turn 1 (probe, non-thinking) -> Turn 2 (probe, non-thinking) -> Turn 3 x2 (solve, thinking)
    assert turn_log[0] == (True, False)
    assert turn_log[1] == (True, False)
    assert turn_log[2] == (False, True) and turn_log[3] == (False, True)
    assert res_b["pass_at_4_count"] == 1
    assert res_b["turn3_think_closed_rate"] == 1.0
    extracted = extract_code_after_think(
        "<think>```python\ndef solve(x): return 0\n```</think>\n```python\ndef solve(x): return x + 7\n```"
    )
    assert "return x + 7" in extracted and "return 0" not in extracted


# ==============================================================================
# Test 4: Colab Step 0 Mock Dry-Run, Offline Air-Gap, Zero Leak & SHA-256 Manifest
# ==============================================================================


def test_r2e_4_colab_step0_mock_dry_run_airgap_zero_leak_and_manifest() -> None:
    """Test 4 (RFC_R2E §3.1): Full mock Step 0 verifying offline lock, AirGapGuard, EvalLeak==0 & manifest."""
    split = MathAlgoArena().build_split(seed=0)
    tasks_4 = list(split.train_tasks[:4])  # T0_01, T0_02, T0_03, T0_04
    session_calls: list[dict[str, Any]] = []

    def _mock_qlora_smoke(*args: Any, **kwargs: Any) -> dict[str, Any]:
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        assert kwargs.get("enable_thinking") is False
        return {
            "ok": True,
            "training": {
                "optimizer_name": "PagedAdamW8bit",
                "step_losses": [1.2, 0.9, 0.7, 0.5],
                "step_grad_norms": [0.8, 0.7, 0.6, 0.5],
            },
            "safetensors_adapter": {"roundtrip_exact": True, "roundtrip_max_abs_diff": 0.0},
            "lora_scale_zero_verification": {"max_logit_diff": 0.0},
            "vram_mb": {"peak_torch_allocated_mb": 14200.0, "peak_nvidia_smi_mb": 16500.0},
            "elapsed_sec": 1.2,
        }

    class _MockHybridSession:
        def __init__(self, model_name: str, *, quantize_4bit: bool = True) -> None:
            self.model_name = model_name
            self.quantize_4bit = quantize_4bit

        def __enter__(self) -> "_MockHybridSession":
            assert os.environ.get("HF_HUB_OFFLINE") == "1"
            assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        def generate(self, prompts: list[str], **kwargs: Any) -> dict[str, Any]:
            session_calls.append(
                {
                    "n": len(prompts),
                    "enable_thinking": kwargs.get("enable_thinking"),
                    "max_new_tokens": kwargs.get("max_new_tokens"),
                    "max_thinking_tokens": kwargs.get("max_thinking_tokens"),
                }
            )
            enable_th = kwargs.get("enable_thinking")
            outs: list[str] = []
            for p in prompts:
                if enable_th is False and "EXAMPLES" not in p:
                    # Syntax 6/6 regression tasks
                    if "unique" in p.lower() and "sorted" in p.lower():
                        code = "def solve(x):\n    return sorted(set(x))"
                    elif "vowel" in p.lower():
                        code = "def solve(x):\n    return sum(1 for c in x.lower() if c in 'aeiou')"
                    elif "forwards and backwards" in p.lower():
                        code = "def solve(x):\n    return x == x[::-1]"
                    elif "factorial" in p.lower():
                        code = "def solve(x):\n    r = 1\n    for i in range(2, x + 1):\n        r *= i\n    return r"
                    elif "frequency" in p.lower() or "words" in p.lower():
                        code = "def solve(x):\n    d = {}\n    for w in x:\n        d[w] = d.get(w, 0) + 1\n    return d"
                    else:
                        code = "def solve(x):\n    return [v for row in x for v in row]"
                    outs.append(f"```python\n{code}\n```")
                elif enable_th is False:
                    # Arm B Turn 1 / Turn 2 REPL probe
                    outs.append("```python\nprint('n=', len(EXAMPLES), 'first=', EXAMPLES[0])\n```")
                else:
                    # Natural thinking (`enable_thinking=True`) for Arm A / Arm B Turn 3
                    if "f(0) == -5" in p:
                        code = "import concept_lib\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)"
                    elif "f(0) == 5" in p and "f(1) == 11" in p:
                        code = "import concept_lib\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1, HOLE_2), x)"
                    elif "list[int] -> int" in p:
                        code = "def solve(x):\n    return sum((i + 1) * v for i, v in enumerate(x))"
                    else:
                        code = (
                            "import concept_lib\n"
                            "def solve(x):\n"
                            "    coeffs = (HOLE_0, HOLE_1) if x % 2 == 0 else (HOLE_2, HOLE_3)\n"
                            "    return concept_lib.eval_polynomial(coeffs, x)"
                        )
                    outs.append(f"<think>Natural long-horizon reasoning.</think>\n```python\n{code}\n```")
            return {
                "ok": True,
                "outputs": outs,
                "output_token_counts": [len(o.split()) for o in outs],
                "generation_elapsed_sec": 0.3,
                "elapsed_sec": 0.3,
                "tokens_per_sec": 120.0,
                "forced_think_close_count": 0,
                "vram_mb": {"peak_torch_allocated_mb": 14500.0, "peak_nvidia_smi_mb": 16800.0},
            }

    prev_hf_off = os.environ.get("HF_HUB_OFFLINE")
    prev_tr_off = os.environ.get("TRANSFORMERS_OFFLINE")
    try:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT / ".sandbox_tmp", prefix="r2e_step0_dry_") as td:
            td_p = Path(td)
            out_json = td_p / "stage_r2e_0_a100_ab_seed0.json"
            mirror_dir = td_p / "drive_outputs"
            rep = run_r2e_step0(
                model_name="Qwen/Qwen3-14B",
                seed=0,
                batch_size=4,
                num_samples=2,
                out_path=str(out_json),
                drive_mirror_dir=str(mirror_dir),
                step0_only=True,
                qlora_smoke_fn=_mock_qlora_smoke,
                session_factory=_MockHybridSession,
                tasks_override=tasks_4,
            )

            assert rep["holdout_touched"] is False
            assert rep["eval_leak_audit"]["eval_leak_zero"] is True
            assert rep["airgap_audit"]["external_ai_calls_phase_b"] == 0
            assert rep["offline_env_lock"]["HF_HUB_OFFLINE"] == "1"
            assert rep["offline_env_lock"]["TRANSFORMERS_OFFLINE"] == "1"
            assert rep["phase_a_reuse"]["reused_from"]["source_sha256"] == "8dd24092c4d3"
            assert rep["phase_a_reuse"]["reused_from"]["z3_reverified_count"] == 8
            assert rep["item_a_qlora_smoke_and_syntax"]["syntax_6"]["passed_count"] == 6
            assert rep["step0_gate"]["verdict"] == "GO"
            assert rep["step0_gate"]["best_arm_train_solved"] == 4
            assert rep["step0_gate"]["best_arm_non_poly_solved"] == 2
            assert rep["arm_a_think_closed_rate"] == 1.0
            assert rep["arm_b_turn3_think_closed_rate"] == 1.0
            assert rep["overall_effective_probe_rate"] == 1.0

            # Verify exact hybrid session switching sequence:
            # 0: Syntax 6/6 (think=False, 512)
            # 1: Arm A (think=True, 4096, max_thinking_tokens=None)
            # 2: Arm B Turn 1 (think=False, 512)
            # 3: Arm B Turn 2 (think=False, 512)
            # 4: Arm B Turn 3 (think=True, 4096, max_thinking_tokens=None)
            assert len(session_calls) == 5
            assert session_calls[0]["enable_thinking"] is False and session_calls[0]["max_new_tokens"] == 512
            assert session_calls[1]["enable_thinking"] is True and session_calls[1]["max_new_tokens"] == 4096
            assert session_calls[1]["max_thinking_tokens"] is None
            assert session_calls[2]["enable_thinking"] is False and session_calls[2]["max_new_tokens"] == 512
            assert session_calls[3]["enable_thinking"] is False and session_calls[3]["max_new_tokens"] == 512
            assert session_calls[4]["enable_thinking"] is True and session_calls[4]["max_new_tokens"] == 4096
            assert session_calls[4]["max_thinking_tokens"] is None

            # Verify SHA-256 manifest & Drive mirror byte-exactness
            sha_path = out_json.with_suffix(".sha256.json")
            assert out_json.is_file() and sha_path.is_file()
            assert (mirror_dir / out_json.name).is_file()
            assert (mirror_dir / sha_path.name).is_file()
            expected_sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
            manifest = json.loads(sha_path.read_text(encoding="utf-8"))
            assert manifest["output_sha256_full"] == expected_sha
            assert manifest["output_sha256_12"] == expected_sha[:12]
            assert hashlib.sha256((mirror_dir / out_json.name).read_bytes()).hexdigest() == expected_sha
    finally:
        if prev_hf_off is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_off
        if prev_tr_off is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = prev_tr_off

    # Verify RFC §3.3 strict NO-GO edge cases (think_closed_rate < 0.75, VRAM > 36864, Z3 < 8)
    g_low_think = evaluate_r2e_step0_gate(
        qlora_finite_loss=True,
        qlora_nonzero_grad=True,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=14500.0,
        syntax_passed=6,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls_phase_b=0,
        z3_reverified_count=8,
        arm_a_solved=4,
        arm_a_non_poly=2,
        arm_a_think_closed_rate=0.50,
        arm_b_solved=4,
        arm_b_non_poly=2,
        arm_b_turn3_think_closed_rate=0.60,
    )
    assert g_low_think["verdict"] == "NO-GO"
    assert g_low_think["details"]["best_arm_think_closed_rate_ge_075"] is False

    g_vram_over = evaluate_r2e_step0_gate(
        qlora_finite_loss=True,
        qlora_nonzero_grad=True,
        lora_scale0_diff=0.0,
        ckpt_exact=True,
        peak_proc_mb=38000.0,
        syntax_passed=6,
        holdout_touched=False,
        eval_leak_zero=True,
        external_ai_calls_phase_b=0,
        z3_reverified_count=8,
        arm_a_solved=5,
        arm_a_non_poly=3,
        arm_a_think_closed_rate=1.0,
        arm_b_solved=5,
        arm_b_non_poly=3,
        arm_b_turn3_think_closed_rate=1.0,
    )
    assert g_vram_over["verdict"] == "NO-GO"
    assert g_vram_over["details"]["peak_proc_le_36864"] is False
