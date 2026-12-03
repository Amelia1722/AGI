"""NEURO-RSI Policy C Step 0 — Deterministic Scientific REPL Audit Suite (`audit/test_rsi_repl.py`).

Fast, strictly offline deterministic tests (ZERO network, ZERO model downloads):
1. `test_repl_gate0_purity_zero_pickle_no_app_no_hardcoded_probes`:
   AST proof of ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO domain-specific hardcoded probes.
2. `test_repl_multiturn_popperian_falsification_to_z3_pass`:
   3-turn mock dialogue: Turn 1 PROBE -> Turn 2 wrong HYPOTHESIS falsified on `train_examples` ->
   Turn 3 corrected `solve(x)` passing `ConstitutionalJudge` (Train + OOD + Z3) with `EvalLeak == 0`.
3. `test_repl_concept_lib_non_none_tracing`:
   PROBE calling `concept_lib` helpers returning `None`, `False`, `0`, and int records ONLY non-`None`/non-`False`.
4. `test_repl_sandbox_blocks_unsafe_code_and_recovers`:
   AST shield blocks `import os` & dunder reflection cleanly with error feedback, allowing Turn 3 recovery to PASS.
"""

from __future__ import annotations

import ast
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.constitution import (
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.repl_tool_evolver import (
    ToolMeta,
    generate_generation_azr_tasks,
    init_tool_evolution_state,
    promote_verified_tool,
    run_sleep_tool_evolution,
    update_usage_and_prune,
    verify_checkpoint_exact,
    verify_tool_candidate_5gate,
)
from rsi.rsi_engine import load_seed_genome_codes
from rsi.scientific_repl import (
    execute_repl_turn_isolated,
    extract_repl_code_block,
    extract_repl_code_with_meta,
    run_scientific_repl_task,
)


def test_repl_gate0_purity_zero_pickle_no_app_no_hardcoded_probes() -> None:
    """Gate 0 Purity: ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO hardcoded domain probes."""
    ok, viols = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"RSI core purity audit failed: {viols}"

    repl_files = [
        REPO_ROOT / "rsi" / "scientific_repl.py",
        REPO_ROOT / "rsi" / "repl_tool_evolver.py",
        REPO_ROOT / "rsi_repl_sweetspot_probe.py",
        REPO_ROOT / "rsi_repl_evolve_benchmark.py",
    ]
    forbidden_tokens = (
        "10007",
        "65521",
        "symplectic",
        "tropical",
        "cellular",
        "dfa_transducer",
        "hyperplane_quadratic",
        "fit_polynomial",
        "berlekamp",
        "companion",
        "gaussian_elim",
        "linear_recurrence",
        "T2_01",
        "T3_01",
        "T3_04",
    )

    for fp in repl_files:
        assert fp.is_file(), f"Missing Step 0 file: {fp}"
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in ("app", "pickle")
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in ("app", "pickle")
            elif isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
                if isinstance(node.value, ast.Name):
                    assert node.value.id != "torch", f"Forbidden torch.{node.attr} in {fp.name}"

        low = src.lower()
        for tok in forbidden_tokens:
            assert tok.lower() not in low, f"Forbidden hardcoded domain token `{tok}` found in {fp.name}"


def test_repl_multiturn_popperian_falsification_to_z3_pass() -> None:
    """3-turn Popperian REPL dialogue: Turn 1 PROBE -> Turn 2 falsified HYPOTHESIS -> Turn 3 Z3-proven PASS."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_02 = [t for t in split.train_tasks if t.view.task_id == "T0_02"][0]
    judge = ConstitutionalJudge()

    # Derive exact coefficients from T0_02 blind examples for the mock scientist's Turn 3 hypothesis
    exs = [(e.inp, e.out) for e in t0_02.view.train_examples[:3]]
    (x0, y0), (x1, y1), (x2, y2) = exs
    d = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = int(Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d))
    b = int(Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d))
    c = int(Fraction(y0) - a * x0 * x0 - b * x0)

    seen_prompts: list[str] = []

    def _mock_scientist(prompt: str, turn_idx: int) -> str:
        seen_prompts.append(prompt)
        if turn_idx == 1:
            return (
                "```python\n"
                "diffs = [examples[i+1][1] - examples[i][1] for i in range(len(examples)-1)]\n"
                "print('sample:', examples[:3], 'diffs:', diffs[:3])\n"
                "```"
            )
        if turn_idx == 2:
            assert "PROBE stdout:" in prompt and "sample:" in prompt
            return "```python\ndef solve(x):\n    return 999 * x + 1\n```"
        assert "HYPOTHESIS train_match=" in prompt and "first_mismatch=" in prompt
        return f"```python\ndef solve(x):\n    return ({a}) * x * x + ({b}) * x + ({c})\n```"

    res = run_scientific_repl_task(
        t0_02,
        _mock_scientist,
        judge=judge,
        max_turns=4,
    )
    assert res["passed"] is True
    assert res["z3_proven"] is True
    assert res["turns_used"] == 3
    assert res["probe_turns"] == 1
    assert res["valid_probe_turns"] == 1
    assert res["hypothesis_turns"] == 2
    assert res["train_converged"] is True
    assert res["proposer_errors"] == 0

    leak_ok, leaks = verify_zero_eval_leak(res["prompt_logs"], split.holdout_tasks)
    assert leak_ok, f"EvalLeak detected in REPL prompts: {leaks}"


def test_repl_concept_lib_non_none_tracing() -> None:
    """PROBE calling `concept_lib` helpers traces ONLY non-`None`/non-`False` returns (including `0`)."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    bv = split.train_tasks[0].view.to_blind_prompt_dict()
    seed_clib, _ = load_seed_genome_codes(REPO_ROOT)

    clib = (
        seed_clib
        + "\n\ndef probe_none(exs):\n    return None\n"
        + "\n\ndef probe_false(exs):\n    return False\n"
        + "\n\ndef probe_zero(exs):\n    return 0\n"
        + "\n\ndef probe_count(exs):\n    return len(exs)\n"
    )
    probe_snippet = (
        "import concept_lib\n"
        "a = concept_lib.probe_none(examples)\n"
        "b = concept_lib.probe_false(examples)\n"
        "c = concept_lib.probe_zero(examples)\n"
        "d = concept_lib.probe_count(examples)\n"
        "print(a, b, c, d)\n"
    )
    res = execute_repl_turn_isolated(probe_snippet, bv, concept_lib_code=clib)
    assert res["ok"] is True
    assert res["mode"] == "probe"
    assert "None False 0" in res["stdout"]
    traced = set(res["traced_calls"])
    assert "probe_none" not in traced
    assert "probe_false" not in traced
    assert "probe_zero" in traced
    assert "probe_count" in traced


def test_repl_sandbox_blocks_unsafe_code_and_recovers() -> None:
    """AST shield blocks `import os` & dunder reflection on Turns 1-2 cleanly, and Turn 3 recovers to PASS."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_01 = [t for t in split.train_tasks if t.view.task_id == "T0_01"][0]
    judge = ConstitutionalJudge()

    # Exact linear law of T0_01 from blind examples
    (x0, y0), (x1, y1) = (t0_01.view.train_examples[0].inp, t0_01.view.train_examples[0].out), (
        t0_01.view.train_examples[1].inp,
        t0_01.view.train_examples[1].out,
    )
    slope = (y1 - y0) // (x1 - x0)
    intercept = y0 - slope * x0

    def _mock_unsafe_then_recover(prompt: str, turn_idx: int) -> str:
        if turn_idx == 1:
            return "```python\nimport os\nprint(os.getcwd())\n```"
        if turn_idx == 2:
            assert "ERROR(ast_rejected)" in prompt
            return "```python\nprint(().__class__.__base__.__subclasses__())\n```"
        assert "ERROR(ast_rejected)" in prompt
        return f"```python\ndef solve(x):\n    return ({slope}) * x + ({intercept})\n```"

    res = run_scientific_repl_task(t0_01, _mock_unsafe_then_recover, judge=judge, max_turns=4)
    assert res["passed"] is True
    assert res["turns_used"] == 3
    assert res["transcript"][0]["mode"] == "ast_rejected"
    assert res["transcript"][1]["mode"] == "ast_rejected"
    assert res["transcript"][2]["mode"] == "hypothesis"
    assert res["transcript"][2]["train_all_passed"] is True


def test_repl_p0_1_unclosed_fence_and_truncated_code() -> None:
    """P0-1 regression: unclosed fenced code is preserved (never erased to '') and truncated code returns `truncated_code`."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_01 = [t for t in split.train_tasks if t.view.task_id == "T0_01"][0]
    bv = t0_01.view.to_blind_prompt_dict()

    # Case A: Unclosed fence with valid executable probe
    raw_valid_unclosed = "```python\nprint('len_ex', len(examples))"
    code_a, unclosed_a = extract_repl_code_with_meta(raw_valid_unclosed)
    assert unclosed_a is True
    assert extract_repl_code_block(raw_valid_unclosed) == code_a
    assert "print('len_ex', len(examples))" in code_a

    res_a = execute_repl_turn_isolated(code_a, bv, unclosed_fence=unclosed_a)
    assert res_a["ok"] is True
    assert res_a["mode"] == "probe"
    assert "len_ex" in res_a["stdout"]

    # Case B: Unclosed fence with mid-expression truncated code -> `truncated_code` (NOT `empty_code`)
    raw_trunc = "```python\ndef solve(x):\n    val = (x * 4 + "
    code_b, unclosed_b = extract_repl_code_with_meta(raw_trunc)
    assert unclosed_b is True
    assert code_b.startswith("def solve(x):")
    assert extract_repl_code_block(raw_trunc) == code_b

    for flag in (True, False):
        res_b = execute_repl_turn_isolated(code_b, bv, unclosed_fence=flag)
        assert res_b["ok"] is False
        assert res_b["mode"] == "truncated_code"
        assert "output cut off; write concise executable Python (<=25 lines, NO # comments)" in res_b["error"]

    # Case C: End-to-end REPL loop records `truncated_turns == 1`, `empty_code_turns == 0`, and recovers on Turn 2
    (x0, y0), (x1, y1) = (t0_01.view.train_examples[0].inp, t0_01.view.train_examples[0].out), (
        t0_01.view.train_examples[1].inp,
        t0_01.view.train_examples[1].out,
    )
    slope = (y1 - y0) // (x1 - x0)
    intercept = y0 - slope * x0

    def _mock_trunc_then_recover(prompt: str, turn_idx: int) -> str:
        if turn_idx == 1:
            return raw_trunc
        assert "ERROR(truncated_code): output cut off; write concise executable Python (<=25 lines, NO # comments)" in prompt
        return f"```python\ndef solve(x):\n    return ({slope}) * x + ({intercept})"

    run_res = run_scientific_repl_task(t0_01, _mock_trunc_then_recover, judge=ConstitutionalJudge(), max_turns=4)
    assert run_res["passed"] is True
    assert run_res["z3_proven"] is True
    assert run_res["turns_used"] == 2
    assert run_res["truncated_turns"] == 1
    assert run_res["empty_code_turns"] == 0
    assert run_res["transcript"][0]["mode"] == "truncated_code"
    assert run_res["transcript"][1]["mode"] == "hypothesis"


def test_repl_p0_2_examples_isolated_in_solve_and_recovers_z3() -> None:
    """P0-2 regression: referencing `examples` inside `def solve(x):` fails with NameError in REPL, and Turn 2 recovers to Z3 PASS."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_01 = [t for t in split.train_tasks if t.view.task_id == "T0_01"][0]
    judge = ConstitutionalJudge()

    (x0, y0), (x1, y1) = (t0_01.view.train_examples[0].inp, t0_01.view.train_examples[0].out), (
        t0_01.view.train_examples[1].inp,
        t0_01.view.train_examples[1].out,
    )
    slope = (y1 - y0) // (x1 - x0)
    intercept = y0 - slope * x0

    def _mock_examples_leak_then_fix(prompt: str, turn_idx: int) -> str:
        if turn_idx == 1:
            return (
                "```python\n"
                "def solve(x):\n"
                f"    a, b = {slope}, {intercept}\n"
                "    for inp, out in examples:\n"
                "        assert a * inp + b == out\n"
                "    return a * x + b\n"
                "```"
            )
        assert "NameError" in prompt
        assert "train_match=0/" in prompt
        return f"```python\ndef solve(x):\n    return ({slope}) * x + ({intercept})\n```"

    res = run_scientific_repl_task(t0_01, _mock_examples_leak_then_fix, judge=judge, max_turns=4)
    assert res["passed"] is True
    assert res["z3_proven"] is True
    assert res["turns_used"] == 2
    assert res["hypothesis_turns"] == 2
    assert res["transcript"][0]["train_all_passed"] is False
    assert res["transcript"][0]["train_passed"] == 0
    assert "NameError" in res["transcript"][0]["observation"]
    assert res["transcript"][1]["train_all_passed"] is True


def test_repl_step1_five_gate_rejects_bad_and_promotes_useful_tool() -> None:
    """Step 1 Test 1: 5-fold mechanical gate rejects constant/echo/single-task/crash/unsafe and promotes useful general tool."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    train_tasks = list(split.train_tasks)
    seed_clib, _ = load_seed_genome_codes(REPO_ROOT)
    state = init_tool_evolution_state(seed_clib)

    bad_candidates = {
        "constant": "def bad_const(examples):\n    return {'ok': 42}\n",
        "echo": "def bad_echo(examples):\n    return list(examples)\n",
        "single_task": "def bad_single(examples):\n    return {'y0': examples[0][1]} if len(examples) == 9 else None\n",
        "crash": "def bad_crash(examples):\n    return examples[0][0] / 0\n",
        "unsafe_os": "import os\ndef bad_os(examples):\n    return os.getcwd()\n",
    }
    for label, code in bad_candidates.items():
        vr = verify_tool_candidate_5gate(state, code, train_tasks)
        assert vr["accepted"] is False, f"Expected `{label}` to be rejected, got: {vr}"

    good_tool = (
        "def inspect_io_summary(examples):\n"
        "    if not examples:\n"
        "        return None\n"
        "    ys = [out for _, out in examples if isinstance(out, int)]\n"
        "    if len(ys) < 2:\n"
        "        return None\n"
        "    return {'n': len(examples), 'y_min': min(ys), 'y_max': max(ys), 'd0': ys[1] - ys[0]}\n"
    )
    vr_ok = verify_tool_candidate_5gate(state, good_tool, train_tasks)
    assert vr_ok["accepted"] is True, f"Expected good tool to pass 5-gate, got: {vr_ok}"
    assert vr_ok["valid_tasks_count"] >= 2
    assert vr_ok["distinct_outputs_count"] >= 2
    assert vr_ok["card"].startswith("concept_lib.inspect_io_summary(examples):")
    assert len(vr_ok["card"]) <= 120

    assert promote_verified_tool(state, vr_ok, current_gen=1, source_route="llm_abstract") is True
    assert "inspect_io_summary" in state.tools


def test_repl_step1_natural_selection_prunes_dead_tools() -> None:
    """Step 1 Test 2: Natural selection prunes tools with 0 traced calls for 2 consecutive gens while keeping active tools."""
    seed_clib, _ = load_seed_genome_codes(REPO_ROOT)
    state = init_tool_evolution_state(seed_clib)
    state.concept_lib_code = (
        seed_clib
        + "\n\ndef active_tool(examples):\n    return len(examples)\n"
        + "\n\ndef dead_tool(examples):\n    return len(examples) + 1\n"
    )
    state.tools["active_tool"] = ToolMeta(
        name="active_tool",
        signature="active_tool(examples)",
        card="concept_lib.active_tool(examples): count",
        introduced_gen=1,
        source_route="llm_abstract",
    )
    state.tools["dead_tool"] = ToolMeta(
        name="dead_tool",
        signature="dead_tool(examples)",
        card="concept_lib.dead_tool(examples): count+1",
        introduced_gen=1,
        source_route="llm_abstract",
    )

    # Gen 2 Wake: active_tool used, dead_tool unused (streak -> 1, not pruned yet)
    pruned_g2 = update_usage_and_prune(
        state,
        [{"traced_repl_concept_calls": ["active_tool"], "runtime_solve_concept_calls": []}],
        current_gen=2,
    )
    assert pruned_g2 == []
    assert "dead_tool" in state.tools
    assert state.tools["dead_tool"].zero_use_streak == 1

    # Gen 3 Wake: dead_tool unused again (streak -> 2 -> pruned!)
    pruned_g3 = update_usage_and_prune(
        state,
        [{"traced_repl_concept_calls": ["active_tool"], "runtime_solve_concept_calls": []}],
        current_gen=3,
    )
    assert pruned_g3 == ["dead_tool"]
    assert "dead_tool" not in state.tools
    assert "active_tool" in state.tools
    assert "def dead_tool" not in state.concept_lib_code
    assert "def active_tool" in state.concept_lib_code
    assert len(state.pruning_log) == 1


def test_repl_step1_offline_2gen_mock_evolution_and_ablation() -> None:
    """Step 1 Test 3: Offline 2-gen mock evolution verifies EvalLeak==0, Overlap==0, CkptExact==True, traced>0, and ablation drop."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    train_tasks = list(split.train_tasks)
    holdout_tasks = list(split.holdout_tasks)
    holdout_fps = {t.view.train_fingerprint for t in holdout_tasks}
    seed_clib, _ = load_seed_genome_codes(REPO_ROOT)
    judge = ConstitutionalJudge()

    state = init_tool_evolution_state(seed_clib)
    seen_azr_fps: set[str] = set()
    all_prompts: list[str] = []

    # Prepare one real Hold-out task (T2_04 or T2_01) mock solution derived only via test oracle check
    # Use a verified scalar/linear-like AZR + Train evolution loop, and test Hold-out with T0_01-like check:
    # Actually test real Hold-out T2_01..T2_04? Let's use split.train_tasks[0] exact law for train and
    # verify Hold-out ablation drop using a clean reference oracle from T2_03 / T2_04!
    t0_01 = [t for t in train_tasks if t.view.task_id == "T0_01"][0]
    (x0, y0), (x1, y1) = (t0_01.view.train_examples[0].inp, t0_01.view.train_examples[0].out), (
        t0_01.view.train_examples[1].inp,
        t0_01.view.train_examples[1].out,
    )
    slope = (y1 - y0) // (x1 - x0)
    intercept = y0 - slope * x0
    t0_01_solve = f"def solve(x):\n    return ({slope}) * x + ({intercept})\n"

    # Build a domain-agnostic mock tool proposed in Gen 1 Sleep
    mock_tool_g1 = (
        "```python\n"
        "def summarize_pairs(examples):\n"
        "    if not examples:\n"
        "        return None\n"
        "    return {'count': len(examples), 'first_out': examples[0][1], 'last_out': examples[-1][1]}\n"
        "```"
    )
    mock_tool_g2 = (
        "```python\n"
        "def inspect_input_shapes(examples):\n"
        "    if not examples:\n"
        "        return None\n"
        "    lens = [len(inp) if isinstance(inp, list) else 0 for inp, _ in examples]\n"
        "    return {'n': len(examples), 'min_len': min(lens), 'max_len': max(lens), 'sample0': examples[0][1]}\n"
        "```"
    )

    for gen, tool_resp in ((1, mock_tool_g1), (2, mock_tool_g2)):
        azr = generate_generation_azr_tasks(
            [t0_01_solve],
            seed=0,
            gen=gen,
            holdout_fingerprints=holdout_fps,
            seen_azr_fingerprints=seen_azr_fps,
            num_tasks=2,
        )
        assert len(azr) >= 1
        for at in azr:
            assert at.view.train_fingerprint not in holdout_fps

        wake_recs = [
            {
                "task_id": t0_01.view.task_id,
                "passed": True,
                "final_solve_code": t0_01_solve,
                "valid_probe_turns": 1,
                "best_train_passed": len(t0_01.view.train_examples),
                "traced_repl_concept_calls": state.active_tool_names()[:1],
                "runtime_solve_concept_calls": [],
                "transcript": [{"mode": "probe", "code": "print(len(examples))"}],
            }
        ]
        update_usage_and_prune(state, wake_recs, current_gen=gen)
        sres = run_sleep_tool_evolution(
            state,
            wake_recs,
            train_tasks + azr,
            current_gen=gen,
            propose_tool_fn=lambda _p, _i, _resp=tool_resp: _resp,
            llm_proposals=1,
            prompt_log_sink=all_prompts,
        )
        assert len(sres["promoted"]) == 1

    # Verify Checkpoint Exact Roundtrip (`CkptExact == True`)
    sb_tmp = REPO_ROOT / ".sandbox_tmp"
    sb_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(sb_tmp), prefix="test_repl_", ignore_cleanup_errors=True) as td:
        ckpt_file = Path(td) / "mock_ckpt_g2.json"
        exact, _ = verify_checkpoint_exact(state, ckpt_file)
        assert exact is True
    assert len(state.active_tool_names()) == 2

    # Evaluate on a verified synthetic Hold-out-style task (or T0_01 stand-in + real holdout leak check)
    # Using a mock scientist that solves ONLY when the evolved `summarize_pairs` tool card is present
    def _mock_repl_agent(prompt: str, turn_idx: int) -> str:
        if "concept_lib.summarize_pairs(" in prompt:
            if turn_idx == 1:
                return "```python\nimport concept_lib\nprint(concept_lib.summarize_pairs(examples))\n```"
            return f"```python\n{t0_01_solve}```"
        return "```python\ndef solve(x):\n    return 0\n```"

    res_g2 = run_scientific_repl_task(
        t0_01,
        _mock_repl_agent,
        judge=judge,
        concept_lib_code=state.concept_lib_code,
        evolved_concept_names=state.active_tool_names(),
        concept_tool_cards=state.active_tool_cards(),
        max_turns=4,
    )
    res_ablation = run_scientific_repl_task(
        t0_01,
        _mock_repl_agent,
        judge=judge,
        concept_lib_code=seed_clib,
        evolved_concept_names=(),
        concept_tool_cards=(),
        max_turns=4,
    )
    all_prompts.extend(res_g2["prompt_logs"])
    all_prompts.extend(res_ablation["prompt_logs"])

    assert res_g2["passed"] is True
    assert "summarize_pairs" in res_g2["traced_repl_concept_calls"]
    assert res_ablation["passed"] is False
    assert res_ablation["traced_repl_concept_calls"] == []

    leak_ok, leaks = verify_zero_eval_leak(all_prompts, holdout_tasks)
    assert leak_ok, f"EvalLeak detected: {leaks}"
