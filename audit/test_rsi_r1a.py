"""NEURO-RSI Phase R1a v2 — Anti-Fake-RSI AST Audit, Wake-Sleep, Repair Loop & Fairness Suite (`audit/test_rsi_r1a.py`).

Fast, deterministic audit suite enforcing ALL SPEC §1, §5.4 & §5.5 guarantees:
1. Gate 0 & P0-3 Anti-Fake-RSI AST Audit (ZERO `app/`, ZERO `pickle`, ZERO Tier 2/3 tokens, ZERO `def solve(`
   string literals, ZERO embedded hand-written solver catalogs).
2. Gate 0 Zero-Pickle Archive Checkpoint (`CkptExact == True`) including LLM provenance fields.
3. Gate 1 MDL Compression Gate: rejects single-task ad-hoc helpers and accepts multi-task reused abstractions.
4. P0-2 / P2-1 Strict Fairness Audit: proves `causal_llm` and `random_mutation_dgm_like` have IDENTICAL
   temperature schedules, IDENTICAL max LLM call budget, IDENTICAL Wake/Sleep schedule, and IDENTICAL dual-edit
   capabilities, differing ONLY in causal/error feedback & parent selection.
5. Honest `no_llm_pure_search` (0 LLM calls): bottom-up OE + Plotkin Anti-Unification.
6. Zero-Base LLM Dual-Merge & Provenance Audit.
7. Phase R1a v2 Wake-Sleep Separation Test (mock LLM): Wake builds +1 stepping stones $G_0 -> G_1 -> G_2$, then
   Sleep extracts shared abstraction into `concept_lib.py` passing Gate 1 (`reuse >= 2` + MDL compression).
8. Phase R1a v2 Train-Only In-Generation Repair Loop Test (mock LLM): buggy Round 0 fails with runtime error,
   repaired on Round 1 via Tier 0-1 feedback to pass, and ALL repair prompts satisfy `EvalLeak == 0`.
"""

from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.causal_mutator import (
    CausalDualMutator,
    _parse_dual_code_blocks,
    default_proposer_timeout,
    diagnose_train_failures,
    evaluate_concept_mdl_gate,
    merge_concept_lib_addition,
    merge_concept_lib_addition_detailed,
    merge_solver_strategy_addition,
    merge_solver_strategy_addition_detailed,
    mine_anti_unified_concept,
    neuro_symbolic_solve_task_with_genome,
    proposal_temperature,
    static_solve_task_with_proposer,
)
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    audit_rsi_candidate_ast,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.genome_archive import GenomeArchive, GenomeRecord
from rsi.math_algo_arena import MathAlgoArena
from rsi.rsi_engine import RSIEngine, _adapt_seed_solver_for_isolated_worker, _is_sleep_generation


def test_r1a_gate0_purity_and_p0_3_no_embedded_solver_catalogs() -> None:
    """Gate 0 + P0-3: ZERO `app/`, ZERO `pickle`, ZERO Tier 2/3 tokens, AND ZERO embedded hand-written solver code."""
    ok, viols = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"RSI purity check failed: {viols}"

    r1a_files = [
        REPO_ROOT / "rsi" / "genome_archive.py",
        REPO_ROOT / "rsi" / "causal_mutator.py",
        REPO_ROOT / "rsi" / "rsi_engine.py",
    ]
    forbidden_tokens = (
        "10007",
        "65521",
        "symplectic",
        "tropical",
        "cellular",
        "dfa_transducer",
        "hyperplane_quadratic",
        "math_algo_arena",
        "T2_01",
        "T3_01",
        "T3_04",
        "_GENERAL_CONCEPT_MODULES",
        "_GENERAL_SOLVER_STRATEGIES",
        "bareiss",
        "exact_rational_solve",
        "solve_linear_or_mod",
        "extra_sq_pair",
        "_euclid_q",
        "_xor_freq_step",
        "_max_def_step",
        "binary_pow_assoc",
        "prefix_state_fold",
        "companion",
        "hyperplane",
        "gaussian_elim",
        "linear_recurrence",
    )

    for fp in r1a_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in ("app", "pickle")
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in ("app", "pickle")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                lit = node.value
                assert "def solve(" not in lit, f"P0-3 Violation: embedded `def solve(` string literal in {fp.name}"
                if fp.name == "causal_mutator.py":
                    def_count = sum(1 for ln in lit.splitlines() if ln.lstrip().startswith("def "))
                    assert def_count <= 1, (
                        f"P0-3 Violation: multi-function code catalog ({def_count} defs) embedded in string literal in {fp.name}"
                    )

        low = src.lower()
        for tok in forbidden_tokens:
            assert tok.lower() not in low, f"P0-3/Gate0 Violation: forbidden token `{tok}` found in {fp.name}"


def test_r1a_gate0_zero_pickle_archive_checkpoint_exact() -> None:
    """Gate 0: MAP-Elites `GenomeArchive` saves & restores via zero-pickle `safe_checkpoint` with `CkptExact == True`."""
    arch = GenomeArchive(max_elites=16)
    g0 = GenomeRecord(
        genome_id="g0_hash",
        generation=0,
        parent_id=None,
        concept_lib_code="def add(a, b): return a + b\n",
        solver_genome_code="def synthesize_solution(v): return None\n",
        introduced_concepts=(),
        mutation_kind="seed",
        failure_target="NONE",
        train_solved_ids=("T0_01",),
        train_total=8,
        train_pass_rate=0.125,
        mdl_total_nodes=1200.0,
        strategy_signature="seed",
        proposer_source="seed",
        llm_authored_ratio=0.0,
    )
    g1 = GenomeRecord(
        genome_id="g1_hash",
        generation=1,
        parent_id="g0_hash",
        concept_lib_code="def add(a, b): return a + b\ndef scale_shift(a, b, x): return a * x + b\n",
        solver_genome_code="import concept_lib\ndef synthesize_solution(v): return None\n",
        introduced_concepts=("scale_shift",),
        mutation_kind="sleep_mdl_refactor",
        failure_target="SLEEP_MDL_REFACTOR",
        train_solved_ids=("T0_01", "T0_02"),
        train_total=8,
        train_pass_rate=0.25,
        mdl_total_nodes=900.0,
        concept_reuse_map={"scale_shift": 2},
        strategy_signature="_strategy_affine",
        proposer_source="causal_llm",
        llm_authored_concepts=("scale_shift",),
        llm_authored_strategies=("_strategy_affine",),
        llm_authored_ratio=1.0,
    )
    arch.add(g0)
    arch.add(g1)
    assert [r.genome_id for r in arch.lineage_chain("g1_hash")] == ["g0_hash", "g1_hash"]
    h_before = arch.snapshot_hash()

    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_ckpt_") as td:
        ckpt_path = Path(td) / "archive.safe.ckpt"
        arch.save_checkpoint(ckpt_path)
        restored, _ = GenomeArchive.load_checkpoint(ckpt_path)
        assert restored.snapshot_hash() == h_before
        assert restored.best_genome().genome_id == "g1_hash"
        assert restored.best_genome().llm_authored_ratio == 1.0


def test_r1a_gate1_mdl_rejects_adhoc_and_accepts_reusable_abstraction() -> None:
    """Gate 1: MDL gate MUST reject single-task ad-hoc function and accept multi-task reused abstraction."""
    base_lib = "def add(a, b):\n    return a + b\n"
    adhoc_lib = base_lib + "\ndef adhoc_single_helper(x):\n    return 5 * x + 3\n"
    reusable_lib = base_lib + "\ndef linear_apply(a, b, x):\n    return a * x + b\n"

    sols_before = {"T0_01": "def solve(x):\n    return 5 * x + 3\n"}
    sols_adhoc = {"T0_01": "def solve(x):\n    return adhoc_single_helper(x)\n"}
    res_bad = evaluate_concept_mdl_gate(
        base_lib,
        adhoc_lib,
        task_solutions_before=sols_before,
        task_solutions_after=sols_adhoc,
        min_reuse_tasks=2,
    )
    assert res_bad.accepted is False
    assert "adhoc_single_task_abstraction_rejected" in res_bad.reason

    sols_good = {
        "T0_01": "def solve(x):\n    return linear_apply(5, 3, x)\n",
        "T0_02": "def solve(x):\n    return linear_apply(2, 1, x)\n",
        "T0_04": "def solve(x):\n    return linear_apply(3, 2, x)\n",
    }
    res_ok = evaluate_concept_mdl_gate(
        base_lib,
        reusable_lib,
        task_solutions_before=sols_before,
        task_solutions_after=sols_good,
        min_reuse_tasks=2,
    )
    assert res_ok.accepted is True
    assert res_ok.reused_counts["linear_apply"] == 3
    assert res_ok.compression_gain > 0.0


def test_r1a_p0_2_p2_1_strict_fairness_causal_vs_random_control() -> None:
    """P0-2 + P2-1 Strict Fairness: identical temperature schedule, max LLM call budget, Wake/Sleep schedule,
    and dual-edit capabilities — differing ONLY in causal/error feedback & parent selection."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    engine = RSIEngine(repo_root=REPO_ROOT)

    g0_tr = engine.evaluate_genome_on_tasks(engine.seed_concept_code, engine.seed_solver_code, split.train_tasks)
    diag = diagnose_train_failures([t.view for t in split.train_tasks], list(g0_tr.verdicts.values()))
    assert diag.dominant_category.value == "EXPRESSIVITY_GAP"
    assert len(diag.failed_blind_traces) >= 1

    # Mock LLM returning invalid empty text so BOTH arms exhaust their exact max repair/retry budget identically!
    def _empty_mock(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        return ""

    m_causal = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_empty_mock)
    m_rand = CausalDualMutator(mode="random_mutation_dgm_like", proposals_per_gen=1, mock_llm_fn=_empty_mock)

    run_c = engine.evolve_on_train(
        split.train_tasks[:3],
        mode="causal_llm",
        seed=0,
        generations=3,
        proposals_per_gen=1,
        max_repair_rounds=2,
        sleep_interval=3,
        mutator=m_causal,
    )
    run_r = engine.evolve_on_train(
        split.train_tasks[:3],
        mode="random_mutation_dgm_like",
        seed=0,
        generations=3,
        proposals_per_gen=1,
        max_repair_rounds=2,
        sleep_interval=3,
        mutator=m_rand,
    )

    # Identical total LLM calls AND 100% identical temperature sequence (P2-1)!
    assert run_c.llm_calls == run_r.llm_calls == 9
    assert run_c.temperature_logs == run_r.temperature_logs
    assert run_c.temperature_logs[:3] == [proposal_temperature(0, 0), proposal_temperature(0, 1), proposal_temperature(0, 2)]
    assert [g["phase"] for g in run_c.generation_history] == [g["phase"] for g in run_r.generation_history]
    assert _is_sleep_generation(3, 8, 3) is True and _is_sleep_generation(2, 8, 3) is False

    # Prompt audit: ONLY causal_llm receives causal diagnosis; BOTH allow identical 2-block output; ZERO EvalLeak
    assert any("CAUSAL FAILURE DIAGNOSIS" in p for p in run_c.prompt_logs)
    assert all("CAUSAL FAILURE DIAGNOSIS" not in p for p in run_r.prompt_logs)
    assert all("python:concept_lib_addition" in p and "python:solver_strategy_addition" in p for p in run_c.prompt_logs + run_r.prompt_logs)
    ok_leak, leaks = verify_zero_eval_leak(run_c.prompt_logs + run_r.prompt_logs, split.holdout_tasks)
    assert ok_leak, f"EvalLeak detected: {leaks}"


def test_r1a_no_llm_pure_symbolic_search_and_anti_unification() -> None:
    """Honest `no_llm_pure_search`: 0 LLM calls, Plotkin Anti-Unification + bottom-up OE runs cleanly & constitutionally."""
    sols = {
        "T0_01": "import concept_lib\ndef solve(x):\n    return concept_lib.add(concept_lib.mul(3, x), 2)\n",
        "T0_02": "import concept_lib\ndef solve(x):\n    return concept_lib.add(concept_lib.mul(5, x), 7)\n",
    }
    au_name, au_src = mine_anti_unified_concept(sols, {"add", "mul"})
    assert au_name == "concept_au_1"
    assert au_src is not None and "def concept_au_1(" in au_src and "concept_lib.add" in au_src

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    split.assert_zero_overlap()

    engine = RSIEngine(integrity_guard=guard, repo_root=REPO_ROOT)
    run = engine.evolve_on_train(split.train_tasks, mode="no_llm_pure_search", seed=0, generations=2)
    assert run.llm_calls == 0
    assert run.best_genome.llm_authored_ratio == 0.0
    assert run.best_genome.train_pass_rate >= 0.125

    ok_c, rc = audit_rsi_candidate_ast(run.best_genome.concept_lib_code, allow_concept_lib=False, forbid_memorization=True)
    ok_s, rs = audit_rsi_candidate_ast(
        _adapt_seed_solver_for_isolated_worker(run.best_genome.solver_genome_code),
        allow_concept_lib=True,
        forbid_memorization=True,
    )
    assert ok_c and ok_s, f"Pure search genome failed AST audit: c={rc}, s={rs}"
    guard.assert_integrity()


def test_r1a_zero_base_llm_dual_merge_and_provenance() -> None:
    """Verify mechanical AST merger cleanly composes LLM-authored 2-block output & executes inside OS isolation."""
    engine = RSIEngine(repo_root=REPO_ROOT)
    c_add = "def eval_affine(a, b, x):\n    return a * x + b\n"
    s_add = (
        "def _strategy_fit_affine_via_lib(examples):\n"
        "    if len(examples) < 2:\n"
        "        return None\n"
        "    if not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    x0, y0 = examples[0]\n"
        "    x1, y1 = examples[1]\n"
        "    if x1 == x0 or (y1 - y0) % (x1 - x0) != 0:\n"
        "        return None\n"
        "    a = (y1 - y0) // (x1 - x0)\n"
        "    b = y0 - a * x0\n"
        "    if all(concept_lib.eval_affine(a, b, x) == y for x, y in examples):\n"
        "        return f'import concept_lib\\ndef ' + f'solve(x):\\n    return concept_lib.eval_affine({a}, {b}, x)\\n'\n"
        "    return None\n"
    )
    merged_c, added_c = merge_concept_lib_addition(engine.seed_concept_code, c_add)
    merged_s, added_s = merge_solver_strategy_addition(engine.seed_solver_code, s_add)
    assert added_c == ["eval_affine"]
    assert added_s == ["_strategy_fit_affine_via_lib"]

    ok_c, rc = audit_rsi_candidate_ast(merged_c, allow_concept_lib=False, forbid_memorization=True)
    ok_s, rs = audit_rsi_candidate_ast(merged_s, allow_concept_lib=True, forbid_memorization=True)
    assert ok_c and ok_s, f"Merged genome failed AST audit: c={rc}, s={rs}"

    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_01 = [t for t in split.train_tasks if t.view.task_id == "T0_01"]
    bundle = engine.evaluate_genome_on_tasks(merged_c, merged_s, t0_01)
    assert "T0_01" in bundle.solved_ids
    assert "eval_affine" in bundle.traced_task_calls.get("T0_01", set())


def test_r1a_v2_wake_sleep_separation_and_mdl_promotion() -> None:
    """Phase R1a v2 Mock-LLM Test 1: Wake promotes +1 train stepping stones without concept_lib changes,
    then Sleep extracts a shared `concept_lib.py` abstraction passing Gate 1 (`reuse >= 2` + MDL compression)."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    # Focused subset of 2 Tier-0 tasks (`T0_01` affine solved by G_0, `T0_02` quadratic unsolved by G_0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02")]
    assert len(subset) == 2

    wake_quad = (
        "```python:concept_lib_addition\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_quad_scalar(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        "        return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(ai * x * x + bi * x + ci == y for x, y in examples):\n"
        "        # Unfactored verbose polynomial expression (extra nodes to be compressed by Sleep)\n"
        "        return f'def solve(x):\\n    t2 = ({ai}) * (x * x)\\n    t1 = ({bi}) * x\\n    t0 = ({ci})\\n    return t2 + t1 + t0\\n'\n"
        "    return None\n"
        "```\n"
    )
    sleep_refactor = (
        "```python:concept_lib_addition\n"
        "def eval_poly2(a: int, b: int, c: int, x: int) -> int:\n"
        "    return (a * x + b) * x + c\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_quad_scalar(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        "        return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(concept_lib.eval_poly2(ai, bi, ci, x) == y for x, y in examples):\n"
        "        return f'import concept_lib\\ndef solve(x):\\n    return concept_lib.eval_poly2({ai}, {bi}, {ci}, x)\\n'\n"
        "    return None\n"
        "```\n"
    )

    def _mock_wake_sleep(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        if phase == "sleep":
            return sleep_refactor
        return wake_quad

    engine = RSIEngine(repo_root=REPO_ROOT)
    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_wake_sleep)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=3,
        proposals_per_gen=1,
        max_repair_rounds=1,
        sleep_interval=3,
        mutator=mut,
    )

    assert run.wake_sleep_stats["wake_promoted"] >= 1
    assert run.wake_sleep_stats["sleep_promoted"] >= 1
    assert run.mdl_acceptances >= 1
    assert run.best_genome.train_pass_rate == 1.0
    assert "eval_poly2" in run.best_genome.introduced_concepts
    assert run.best_genome.concept_reuse_map.get("eval_poly2", 0) >= 2
    assert run.best_genome.llm_authored_ratio == 1.0

    # Verify Gate 3 ablation drops when concept_lib is stripped back to G_0
    abls = engine.build_ablations(run.best_genome)
    abl_c = engine.evaluate_genome_on_tasks(
        abls["ablation_no_concept_lib"].concept_lib_code, abls["ablation_no_concept_lib"].solver_genome_code, subset
    )
    assert abl_c.pass_rate < run.best_genome.train_pass_rate


def test_r1a_v2_in_gen_repair_loop_and_zero_eval_leak() -> None:
    """Phase R1a v2 Mock-LLM Test 2: Round 0 fails with runtime exception, Train-Only Repair Round 1 receives
    the exact runtime error feedback and fixes it to pass, with `EvalLeak == 0` across all repair prompts."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02")]

    buggy_round0 = (
        "```python:concept_lib_addition\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "def _strategy_buggy_quad(examples):\n"
        "    # Intentional TypeError on scalar int input!\n"
        "    vals = [list(x) for x, _ in examples]\n"
        "    return None\n"
        "```\n"
    )
    fixed_round1 = (
        "```python:concept_lib_addition\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_buggy_quad(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        "        return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(ai * x * x + bi * x + ci == y for x, y in examples):\n"
        "        return f'def solve(x):\\n    return ({ai}) * x * x + ({bi}) * x + ({ci})\\n'\n"
        "    return None\n"
        "```\n"
    )

    repair_prompts_seen: list[str] = []

    def _mock_repair(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        if repair_round == 0:
            return buggy_round0
        repair_prompts_seen.append(prompt)
        return fixed_round1

    engine = RSIEngine(repo_root=REPO_ROOT)
    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_repair)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=1,
        proposals_per_gen=1,
        max_repair_rounds=2,
        sleep_interval=0,
        mutator=mut,
    )

    assert run.wake_sleep_stats["repair_triggered"] >= 1
    assert run.wake_sleep_stats["repair_succeeded"] >= 1
    assert run.wake_sleep_stats["wake_promoted"] >= 1
    assert run.best_genome.train_pass_rate == 1.0
    assert run.best_genome.llm_authored_ratio == 1.0
    assert len(repair_prompts_seen) >= 1
    assert "TRAIN-ONLY EXECUTION REPAIR" in repair_prompts_seen[0]
    assert "not iterable" in repair_prompts_seen[0]

    ok_leak, leaks = verify_zero_eval_leak(run.prompt_logs, split.holdout_tasks)
    assert ok_leak, f"EvalLeak detected in repair prompts: {leaks}"


def test_r1a_v2_p2_a_structured_errors_and_focused_repair_feedback() -> None:
    """P2-A Deterministic Test: A strategy that raises TypeError on unrelated scalar shapes while cleanly returning
    `None` on the focused `fixed_vec_2` task MUST NOT be misclassified as `runtime_exception`, and the repair prompt
    MUST prioritize the focused task diagnosis."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    # Include scalar T0_01 (already solved by G_0) + fixed_vec_2 T0_03 (ONLY unsolved task -> guaranteed focused!)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_03")]
    assert len(subset) == 2

    # Strategy crashes with TypeError on scalar T0_01 (`inp[0]`), but returns None cleanly on list T0_03!
    cross_shape_strategy = (
        "```python:concept_lib_addition\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "def _strategy_vec2_returns_none(examples):\n"
        "    # Raises TypeError on scalar T0_01, returns None cleanly on list T0_03\n"
        "    _ = examples[0][0][0]\n"
        "    return None\n"
        "```\n"
    )

    repair_prompts_seen: list[str] = []

    def _mock_p2a(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        if repair_round > 0:
            repair_prompts_seen.append(prompt)
        return cross_shape_strategy

    engine = RSIEngine(repo_root=REPO_ROOT)
    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_p2a)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=1,
        proposals_per_gen=1,
        max_repair_rounds=1,
        sleep_interval=0,
        mutator=mut,
    )

    # Harmless cross-shape TypeError on T0_01 must NOT trigger `runtime_exception`; must classify as `no_train_gain`!
    assert run.rejection_breakdown["runtime_exception"] == 0, f"Misclassified cross-shape error: {run.rejection_breakdown}"
    assert run.rejection_breakdown["no_train_gain"] >= 1
    assert len(repair_prompts_seen) >= 1
    assert "FOCUSED TARGET TASKS" in repair_prompts_seen[0]
    assert "T0_03" in repair_prompts_seen[0]
    assert "returned None" in repair_prompts_seen[0]

    # Also verify structured_errors captures exact (task_id, input_shape, strategy_name, exc_type, msg)
    merged_s, _ = merge_solver_strategy_addition(
        engine.seed_solver_code,
        "def _strategy_vec2_returns_none(examples):\n    _ = examples[0][0][0]\n    return None\n",
    )
    ev = engine.evaluate_genome_on_tasks(engine.seed_concept_code, merged_s, subset)
    t01_errs = [e for e in ev.structured_errors if e["task_id"] == "T0_01"]
    assert len(t01_errs) >= 1
    assert t01_errs[0]["input_shape"] == "int_to_int"
    assert t01_errs[0]["strategy_name"] == "_strategy_vec2_returns_none"
    assert t01_errs[0]["exc_type"] == "TypeError"


def test_r1a_v2_p2_b_timeout_propagation_and_codex_backend() -> None:
    """P2-B Test: Verify unified `proposer_timeout` defaults & propagation across causal/random/codex + `proposer_error` bucket."""
    assert default_proposer_timeout("agy") == 180.0
    assert default_proposer_timeout("codex") == 180.0
    assert default_proposer_timeout("ollama") == 75.0

    m_causal = CausalDualMutator(mode="causal_llm", proposer_backend="agy", agy_model="gemini-3.8-flash-medium", proposer_timeout=180.0)
    m_rand = CausalDualMutator(mode="random_mutation_dgm_like", proposer_backend="agy", agy_model="gemini-3.8-flash-medium", proposer_timeout=180.0)
    assert m_causal.proposer_timeout == m_rand.proposer_timeout == 180.0
    assert m_causal.agy_model == m_rand.agy_model == "gemini-3.8-flash-medium"

    m_codex = CausalDualMutator(mode="causal_llm", proposer_backend="codex", codex_model="o4-mini")
    assert m_codex.proposer_backend == "codex"
    assert m_codex.codex_model == "o4-mini"
    assert m_codex.proposer_timeout == 180.0

    # Verify proposer_error telemetry increments when CLI/backend call raises/fails
    def _failing_mock(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        raise TimeoutError("simulated_cli_timeout")

    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    engine = RSIEngine(repo_root=REPO_ROOT)
    m_fail = CausalDualMutator(mode="causal_llm", proposer_backend="agy", proposer_timeout=180.0, mock_llm_fn=_failing_mock)
    run = engine.evolve_on_train(
        split.train_tasks[:2],
        mode="causal_llm",
        seed=0,
        generations=1,
        proposals_per_gen=1,
        max_repair_rounds=1,
        sleep_interval=0,
        mutator=m_fail,
    )
    assert run.rejection_breakdown["proposer_error"] == 2
    assert run.rejection_breakdown["parse_empty"] == 0


def test_r1a_v2_p1_2_robust_parser_and_merge_error_separation() -> None:
    """P1-2 Deterministic Test: Robust Markdown/AST parser handles heading-preceded 2-blocks & mixed 1-block,
    and separates `merge_syntax_error` / `no_effective_diff` (e.g. private `_` concept) from `parse_empty`,
    feeding concrete error details into in-generation repair."""
    # 1a. Heading-preceded standard ```python blocks
    md_heading = (
        "### concept_lib_addition\n"
        "```python\n"
        "def helper_lin(a, b, x):\n"
        "    return a * x + b\n"
        "```\n\n"
        "**solver_strategy_addition**\n"
        "```python\n"
        "def _strategy_lin(examples):\n"
        "    return None\n"
        "```\n"
    )
    c1, s1 = _parse_dual_code_blocks(md_heading)
    assert "def helper_lin" in c1 and "def _strategy_lin" in s1

    # 1b. Two plain blocks where block 1 is comment-only and block 2 is strategy
    md_plain = (
        "```python\n# empty\n```\n"
        "```python\ndef _strategy_only(examples):\n    return None\n```\n"
    )
    c2, s2 = _parse_dual_code_blocks(md_plain)
    assert "# empty" in c2 and "def _strategy_only" in s2

    # 1c. Single mixed block containing both public helper & `_strategy_*`
    md_mixed = (
        "```python\n"
        "def shared_mul(a, b):\n"
        "    return a * b\n\n"
        "def _strategy_mixed(examples):\n"
        "    return None\n"
        "```\n"
    )
    c3, s3 = _parse_dual_code_blocks(md_mixed)
    assert "def shared_mul" in c3 and "def _strategy_mixed" in s3

    # 2. Merge detailed separation: SyntaxError vs private `_`-prefixed concept
    engine = RSIEngine(repo_root=REPO_ROOT)
    _, _, eb_syn, ed_syn = merge_solver_strategy_addition_detailed(
        engine.seed_solver_code, "def _strategy_broken(examples:\n    return None\n"
    )
    assert eb_syn == "merge_syntax_error" and "SyntaxError" in ed_syn

    _, _, eb_priv, ed_priv = merge_concept_lib_addition_detailed(
        engine.seed_concept_code, "def _private_only(x):\n    return x\n"
    )
    assert eb_priv == "no_effective_diff" and "private" in ed_priv

    # 3. End-to-end mock-LLM repair from `merge_syntax_error` on Round 0 -> fixed on Round 1 (ZERO `parse_empty`!)
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02")]

    syntax_err_round0 = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "def _strategy_quad_fix(examples:\n"
        "    return None\n"
        "```\n"
    )
    fixed_round1 = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_quad_fix(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        "        return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(ai * x * x + bi * x + ci == y for x, y in examples):\n"
        "        return f'def solve(x):\\n    return ({ai}) * x * x + ({bi}) * x + ({ci})\\n'\n"
        "    return None\n"
        "```\n"
    )
    repair_seen: list[str] = []

    def _mock_syn_repair(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        if repair_round == 0:
            return syntax_err_round0
        repair_seen.append(prompt)
        return fixed_round1

    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_syn_repair)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=1,
        proposals_per_gen=1,
        max_repair_rounds=1,
        sleep_interval=0,
        mutator=mut,
    )
    assert run.rejection_breakdown["merge_syntax_error"] == 1
    assert run.rejection_breakdown["parse_empty"] == 0
    assert run.wake_sleep_stats["repair_succeeded"] == 1
    assert run.best_genome.train_pass_rate == 1.0
    assert len(repair_seen) == 1 and "SyntaxError" in repair_seen[0]
    assert any(sp.get("parse_detail") and sp.get("raw_response_excerpt") for sp in run.sample_proposals)

    ok_leak, leaks = verify_zero_eval_leak(run.prompt_logs, split.holdout_tasks)
    assert ok_leak, f"EvalLeak detected: {leaks}"


def test_r1a_v3_skip_redundant_sleep_when_no_new_wake() -> None:
    """Phase R1a v3 Deterministic Test 1: Redundant Sleep MUST be skipped and converted to Wake when no new Wake
    strategy promoted since the previous Sleep, and re-enabled once a new Wake promotion lands."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02", "T0_04")]
    assert len(subset) == 3

    wake_quad = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_quad_v3(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        "        return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(ai * x * x + bi * x + ci == y for x, y in examples):\n"
        "        return f'def solve(x):\\n    return ({ai}) * x * x + ({bi}) * x + ({ci})\\n'\n"
        "    return None\n"
        "```\n"
    )
    wake_piecewise = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_piecewise_mod_v3(examples):\n"
        "    if not examples or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    for m in (2, 3):\n"
        "        rmap, ok = {}, True\n"
        "        for r in range(m):\n"
        "            sub = [(x, y) for x, y in examples if x % m == r]\n"
        "            if len(sub) < 2:\n"
        "                ok = False\n"
        "                break\n"
        "            (x0, y0), (x1, y1) = sub[0], sub[1]\n"
        "            if x1 == x0:\n"
        "                ok = False\n"
        "                break\n"
        "            sl = Fraction(y1 - y0, x1 - x0)\n"
        "            ic = Fraction(y0) - sl * x0\n"
        "            if sl.denominator != 1 or ic.denominator != 1:\n"
        "                ok = False\n"
        "                break\n"
        "            a, b = int(sl), int(ic)\n"
        "            if not all(a * x + b == y for x, y in sub):\n"
        "                ok = False\n"
        "                break\n"
        "            rmap[r] = (a, b)\n"
        "        if ok:\n"
        "            lines = ['def solve(x):']\n"
        "            for r in range(m):\n"
        "                a, b = rmap[r]\n"
        "                cl = f'if x % {m} == {r}:' if r < m - 1 else 'else:'\n"
        "                lines.append(f'    {cl}\\n        return ({a}) * x + ({b})')\n"
        "            return '\\n'.join(lines) + '\\n'\n"
        "    return None\n"
        "```\n"
    )
    noop_strat = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "def _strategy_noop_v3(examples):\n"
        "    return None\n"
        "```\n"
    )

    call_gen = [0]

    def _mock_schedule(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        call_gen[0] += 1
        if call_gen[0] == 1:
            # Gen 1 Wake -> promotes T0_02 (now 2/3 solved)
            return wake_quad
        if phase == "sleep":
            # Gen 2 Sleep -> returns noop (no compression)
            return noop_strat
        if call_gen[0] == 4:
            # Gen 4 (was scheduled Sleep, skipped to Wake!) -> promotes T0_04 (now 3/3 solved!)
            return wake_piecewise
        return noop_strat

    engine = RSIEngine(repo_root=REPO_ROOT)
    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_schedule)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=6,
        proposals_per_gen=1,
        max_repair_rounds=0,
        sleep_interval=2,
        mutator=mut,
    )

    phases = [g["phase"] for g in run.generation_history[1:]]
    # Gen 1: wake (+1), Gen 2: sleep (1st sleep), Gen 3: wake (noop), Gen 4: SKIPPED sleep -> wake (+1!), Gen 5: wake, Gen 6: sleep (re-enabled!)
    assert phases[0] == "wake"
    assert phases[1] == "sleep"
    assert phases[3] == "wake", f"Expected Gen 4 redundant Sleep to be skipped to Wake, got phases={phases}"
    assert phases[5] == "sleep", f"Expected Gen 6 Sleep to re-trigger after Gen 4 Wake promotion, got phases={phases}"
    assert run.wake_sleep_stats["sleep_skipped_no_new_wake"] == 1
    assert run.wake_sleep_stats["sleep_proposals"] == 2


def test_r1a_v3_two_axis_neuro_symbolic_and_concept_ablation() -> None:
    """Phase R1a v3 Deterministic Test 2: Axis 2 (`neuro_symbolic`) executes `concept_lib.py` in OS sandbox,
    records `solved_via` and `used_evolved_concepts`, drops on `ablation_no_concept_lib`, and short-circuits on fastpath."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_02 = [t for t in split.train_tasks if t.view.task_id == "T0_02"][0]
    engine = RSIEngine(repo_root=REPO_ROOT)

    evolved_clib = (
        engine.seed_concept_code
        + "\n\ndef eval_poly_horner(coeffs: list[int], x: int) -> int:\n"
        + "    acc = 0\n"
        + "    for c in coeffs:\n"
        + "        acc = acc * x + c\n"
        + "    return acc\n"
    )
    # Find exact quadratic coefficients of T0_02 from its blind examples to build a realistic mock LLM output
    from fractions import Fraction
    exs = [(e.inp, e.out) for e in t0_02.view.train_examples[:3]]
    (x0, y0), (x1, y1), (x2, y2) = exs
    d = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = int(Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d))
    b = int(Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d))
    c = int(Fraction(y0) - a * x0 * x0 - b * x0)

    mock_solution_using_lib = (
        "```python\n"
        "import concept_lib\n"
        "def solve(x):\n"
        f"    return concept_lib.eval_poly_horner([{a}, {b}, {c}], x)\n"
        "```\n"
    )

    # 1. With evolved `concept_lib.py`: MUST PASS with `solved_via == "synth_script_with_concept_lib"` and `runtime_solve_concepts`!
    res_evolved = neuro_symbolic_solve_task_with_genome(
        t0_02.view.to_blind_prompt_dict(),
        concept_lib_code=evolved_clib,
        evolved_concept_names=["eval_poly_horner"],
        judge_fn=lambda code: engine.judge.verify_candidate(t0_02, code, concept_lib_code=evolved_clib, check_constitution=False),
        max_iters=1,
        mock_llm_fn=lambda prompt, temp, it: mock_solution_using_lib,
    )
    assert res_evolved["passed"] is True
    assert res_evolved["solved_via"] == "synth_script_with_concept_lib"
    assert res_evolved["runtime_solve_concepts"] == ["eval_poly_horner"]
    assert res_evolved["used_evolved_concepts"] == ["eval_poly_horner"]
    assert res_evolved["llm_calls"] == 1

    # 2. Ablation (`concept_lib` stripped back to G_0): calling `eval_poly_horner` MUST FAIL!
    res_ablated = neuro_symbolic_solve_task_with_genome(
        t0_02.view.to_blind_prompt_dict(),
        concept_lib_code=engine.seed_concept_code,
        evolved_concept_names=[],
        judge_fn=lambda code: engine.judge.verify_candidate(t0_02, code, concept_lib_code=engine.seed_concept_code, check_constitution=False),
        max_iters=1,
        mock_llm_fn=lambda prompt, temp, it: mock_solution_using_lib,
    )
    assert res_ablated["passed"] is False
    assert res_ablated["solved_via"] == "unsolved"

    # 3. Symbolic fastpath short-circuit: 0 LLM calls when fastpath verdict already passed!
    res_fast = neuro_symbolic_solve_task_with_genome(
        t0_02.view.to_blind_prompt_dict(),
        concept_lib_code=evolved_clib,
        evolved_concept_names=["eval_poly_horner"],
        judge_fn=lambda code: engine.judge.verify_candidate(t0_02, code, concept_lib_code=evolved_clib, check_constitution=False),
        fastpath_verdict=res_evolved["verdict"],
        fastpath_solution=f"import concept_lib\ndef solve(x):\n    return concept_lib.eval_poly_horner([{a}, {b}, {c}], x)\n",
        max_iters=3,
        mock_llm_fn=lambda prompt, temp, it: (_ for _ in ()).throw(AssertionError("LLM must NOT be called on fastpath hit")),
    )
    assert res_fast["passed"] is True
    assert res_fast["solved_via"] == "symbolic_fastpath"
    assert res_fast["llm_calls"] == 0
    assert res_fast["used_evolved_concepts"] == ["eval_poly_horner"]


def test_r1a_v4_synth_script_isolated_and_concept_lib_runtime_trace() -> None:
    """Phase R1a v4 Deterministic Test 1: `synthesize(examples)` calls an evolved `concept_lib` function during
    synthesis and emits a PURE `solve(x)` (not importing `concept_lib`). Verifies `traced_synthesis_concepts`
    captures it, `solved_via == 'synth_script_with_concept_lib'`, and `ablation_no_concept_lib` fails."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_02 = [t for t in split.train_tasks if t.view.task_id == "T0_02"][0]
    engine = RSIEngine(repo_root=REPO_ROOT)

    evolved_clib = (
        engine.seed_concept_code
        + "\n\nfrom fractions import Fraction\n\n"
        + "def fit_quad_exact(points):\n"
        + "    (x0, y0), (x1, y1), (x2, y2) = points[0], points[1], points[2]\n"
        + "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        + "    if d == 0:\n"
        + "        return None\n"
        + "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        + "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        + "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        + "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        + "        return None\n"
        + "    return (int(a), int(b), int(c))\n"
    )

    synth_script_using_lib = (
        "```python\n"
        "import concept_lib\n"
        "def synthesize(examples):\n"
        "    coeffs = concept_lib.fit_quad_exact(examples[:3])\n"
        "    if coeffs is None:\n"
        "        return None\n"
        "    a, b, c = coeffs\n"
        "    if all(a * x * x + b * x + c == y for x, y in examples):\n"
        "        return f'def solve(x):\\n    return ({a}) * x * x + ({b}) * x + ({c})\\n'\n"
        "    return None\n"
        "```\n"
    )

    res_ok = neuro_symbolic_solve_task_with_genome(
        t0_02.view.to_blind_prompt_dict(),
        concept_lib_code=evolved_clib,
        evolved_concept_names=["fit_quad_exact"],
        judge_fn=lambda code: engine.judge.verify_candidate(t0_02, code, concept_lib_code=evolved_clib, check_constitution=False),
        max_iters=1,
        mock_llm_fn=lambda prompt, temp, it: synth_script_using_lib,
    )
    assert res_ok["passed"] is True
    assert res_ok["solved_via"] == "synth_script_with_concept_lib"
    assert res_ok["traced_synthesis_concepts"] == ["fit_quad_exact"]
    assert res_ok["runtime_solve_concepts"] == []
    assert res_ok["used_evolved_concepts"] == ["fit_quad_exact"]

    # Ablation (`G_0` seed concept_lib lacking `fit_quad_exact`): MUST FAIL!
    res_abl = neuro_symbolic_solve_task_with_genome(
        t0_02.view.to_blind_prompt_dict(),
        concept_lib_code=engine.seed_concept_code,
        evolved_concept_names=[],
        judge_fn=lambda code: engine.judge.verify_candidate(t0_02, code, concept_lib_code=engine.seed_concept_code, check_constitution=False),
        max_iters=1,
        mock_llm_fn=lambda prompt, temp, it: synth_script_using_lib,
    )
    assert res_abl["passed"] is False
    assert res_abl["solved_via"] == "unsolved"


def test_r1a_v4_fair_static_synth_script_and_cache_key_isolation() -> None:
    """Phase R1a v4 Deterministic Test 2: `static_same_model` gets identical OS-isolated `synthesize(examples)`
    execution privilege (ZERO `concept_lib`), AND `--static-cache` rejects legacy v3 entries lacking `synth_script_v4`."""
    from rsi_r1_evolution_benchmark import (
        AXIS2_PROTOCOL_VERSION,
        _load_or_run_static_cached,
        build_static_cache_key,
        parse_axis2_arms,
    )

    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t0_02 = [t for t in split.train_tasks if t.view.task_id == "T0_02"][0]
    engine = RSIEngine(repo_root=REPO_ROOT)

    standalone_synth_script = (
        "```python\n"
        "from fractions import Fraction\n"
        "def synthesize(examples):\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    a = int(Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d))\n"
        "    b = int(Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d))\n"
        "    c = int(Fraction(y0) - a * x0 * x0 - b * x0)\n"
        "    return f'def solve(x):\\n    return ({a}) * x * x + ({b}) * x + ({c})\\n'\n"
        "```\n"
    )
    res_static = static_solve_task_with_proposer(
        t0_02.view.to_blind_prompt_dict(),
        judge_fn=lambda code: engine.judge.verify_candidate(t0_02, code, check_constitution=False),
        max_iters=1,
        mock_llm_fn=lambda prompt, temp, it: standalone_synth_script,
    )
    assert res_static["passed"] is True
    assert res_static["solved_via"] == "synth_script_standalone"
    assert res_static["traced_synthesis_concepts"] == []

    # Verify `--axis2-arms` parsing and strict `axis2_protocol="synth_script_v4"` cache isolation
    assert parse_axis2_arms("causal,ablation_no_concept,static") == [
        "neuro_rsi_causal",
        "ablation_no_concept_lib",
        "static_same_model",
    ]
    k_v3 = build_static_cache_key(
        backend="agy", model="gemini-3.8-flash-medium", timeout=150.0, static_iters=2, seed=0, arena_fp="abc", axis2_protocol="v3"
    )
    k_v4 = build_static_cache_key(
        backend="agy", model="gemini-3.8-flash-medium", timeout=150.0, static_iters=2, seed=0, arena_fp="abc", axis2_protocol=AXIS2_PROTOCOL_VERSION
    )
    assert k_v3 != k_v4

    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_v4_cache_") as td:
        cp = Path(td) / "cache.json"
        cp.write_text(f'{{"{k_v3.replace(chr(34), chr(92) + chr(34))}": {{"stale": true}}}}', encoding="utf-8")
        # Legacy v3 key MUST NOT hit for v4 query!
        val1, hit1 = _load_or_run_static_cached(cp, k_v4, lambda: {"fresh_v4": True})
        assert hit1 is False and val1 == {"fresh_v4": True}
        # Subsequent identical v4 query MUST hit!
        val2, hit2 = _load_or_run_static_cached(cp, k_v4, lambda: {"should_not_run": True})
        assert hit2 is True and val2 == {"fresh_v4": True}


def test_r1a_v4_1_sleep_repair_nonempty_and_final_gen_guaranteed_sleep() -> None:
    """Phase R1a v4.1 P1-1 Deterministic Test:
    1. `build_sleep_prompt` is compact (<= 3400 chars) and forbids empty `concept_lib_addition`.
    2. `build_repair_prompt(phase='sleep')` contains `MUST NOT be empty` and NEVER `empty in WAKE`.
    3. Final generation (`gen == generations`) MUST force Sleep when >= 2 train tasks are solved and 0 concepts exist."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02")]
    engine = RSIEngine(repo_root=REPO_ROOT)

    mut_p = CausalDualMutator(mode="causal_llm", proposals_per_gen=1)
    rep_sleep = mut_p.build_repair_prompt(
        phase="sleep",
        prev_concept_addition="",
        prev_solver_addition="def _strategy_x(examples): return None",
        train_error_feedback="sleep_no_new_concept_defined",
        repair_round=1,
    )
    assert "MUST NOT be empty" in rep_sleep
    assert "empty in WAKE" not in rep_sleep

    # Compact Sleep prompt check
    big_strat = "def _strategy_big(examples):\n" + ("    x = 1\n" * 120) + "    return None\n"
    merged_s, _ = merge_solver_strategy_addition(engine.seed_solver_code, big_strat)
    rec = GenomeRecord(
        genome_id="rec_sleep_sz",
        generation=2,
        parent_id=None,
        concept_lib_code=engine.seed_concept_code,
        solver_genome_code=merged_s,
        introduced_concepts=(),
        mutation_kind="wake_solver_mut",
        failure_target="EXPRESSIVITY_GAP",
        train_solved_ids=("T0_01", "T0_02"),
        train_total=2,
        train_pass_rate=1.0,
        mdl_total_nodes=500.0,
    )
    sp = mut_p.build_sleep_prompt(rec, {"T0_01": "def f(x): return x", "T0_02": "def f(x): return x*x"}, step_idx=3)
    assert len(sp) <= 3400, f"Sleep prompt too long: {len(sp)} chars"
    assert "MUST NOT be empty" in sp

    # Final-generation guaranteed Sleep even when `sleep_interval=0` (not scheduled!)
    wake_quad = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_quad_final(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = examples[0], examples[1], examples[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0: return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator != 1 or b.denominator != 1 or c.denominator != 1: return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(ai * x * x + bi * x + ci == y for x, y in examples):\n"
        "        return f'def solve(x):\\n    return ({ai}) * x * x + ({bi}) * x + ({ci})\\n'\n"
        "    return None\n"
        "```\n"
    )
    seen_phases: list[str] = []

    def _mock_final_sleep(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        seen_phases.append(phase)
        if phase == "wake":
            return wake_quad
        return "```python:concept_lib_addition\n```\n```python:solver_strategy_addition\ndef _strategy_noop(examples): return None\n```\n"

    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_final_sleep)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=2,
        proposals_per_gen=1,
        max_repair_rounds=0,
        sleep_interval=0,
        mutator=mut,
    )
    assert seen_phases == ["wake", "sleep"], f"Expected forced Sleep on final gen, got {seen_phases}"
    assert run.wake_sleep_stats["sleep_proposals"] == 1


def test_r1a_v4_1_skip_identical_ablation_when_no_concepts() -> None:
    """Phase R1a v4.1 P1-2 Test: Skip redundant `ablation_no_concept_lib` when 0 concepts evolved, run normally when >= 1."""
    from rsi_r1_evolution_benchmark import run_or_skip_ablation_no_concept_lib

    causal_dummy = {
        "t2_rate": 0.75,
        "t3_rate": 0.25,
        "holdout_rate": 0.5,
        "solved_ids": ["T2_01", "T2_03", "T2_04", "T3_03"],
        "llm_calls": 12,
        "proposer_errors": 4,
    }
    called = [0]

    def _runner() -> dict[str, object]:
        called[0] += 1
        return {
            "t2_rate": 0.5,
            "t3_rate": 0.0,
            "holdout_rate": 0.25,
            "solved_ids": ["T2_03", "T2_04"],
            "llm_calls": 10,
            "proposer_errors": 2,
        }

    # 1. Zero evolved concepts -> MUST skip runner & record skipped_identical_to_causal_no_concepts=True
    res_skip = run_or_skip_ablation_no_concept_lib((), causal_dummy, _runner)
    assert called[0] == 0
    assert res_skip["skipped_identical_to_causal_no_concepts"] is True
    assert res_skip["llm_calls"] == 0
    assert res_skip["holdout_rate"] == 0.5

    # 2. Non-empty evolved concepts -> MUST invoke runner & record skipped_identical_to_causal_no_concepts=False
    res_run = run_or_skip_ablation_no_concept_lib(("solve_linear_system",), causal_dummy, _runner)
    assert called[0] == 1
    assert res_run["skipped_identical_to_causal_no_concepts"] is False
    assert res_run["llm_calls"] == 10
    assert res_run["holdout_rate"] == 0.25


def test_r1a_v4_2_p1_a_archive_prevents_branch_forgetting() -> None:
    """Phase R1a v4.2 P1-A Test: `dgm_balanced` MUST NOT regress to a concept-zero parent covered by a
    concept-holding elite with identical (or superset) `train_solved_ids`, while `uniform` stays unchanged."""
    import random

    arch = GenomeArchive(max_elites=16)
    seed = GenomeRecord(
        genome_id="g_seed",
        generation=0,
        parent_id=None,
        concept_lib_code="# seed",
        solver_genome_code="# seed",
        introduced_concepts=(),
        mutation_kind="seed",
        failure_target="NONE",
        train_solved_ids=("T0_01",),
        train_total=8,
        train_pass_rate=0.125,
        mdl_total_nodes=300.0,
        strategy_signature="seed",
    )
    no_concept = GenomeRecord(
        genome_id="g_no_concept",
        generation=2,
        parent_id="g_seed",
        concept_lib_code="# seed",
        solver_genome_code="# s1",
        introduced_concepts=(),
        mutation_kind="wake_solver_mut",
        failure_target="EXPRESSIVITY_GAP",
        train_solved_ids=("T0_01", "T0_02", "T0_03"),
        train_total=8,
        train_pass_rate=0.375,
        mdl_total_nodes=480.0,
        strategy_signature="s1",
    )
    with_concept = GenomeRecord(
        genome_id="g_with_concept",
        generation=3,
        parent_id="g_no_concept",
        concept_lib_code="# seed + solve_linear_system",
        solver_genome_code="# s1_ref",
        introduced_concepts=("solve_linear_system",),
        mutation_kind="sleep_mdl_refactor",
        failure_target="SLEEP_MDL_REFACTOR",
        train_solved_ids=("T0_01", "T0_02", "T0_03"),
        train_total=8,
        train_pass_rate=0.375,
        mdl_total_nodes=420.0,
        concept_reuse_map={"solve_linear_system": 2},
        strategy_signature="s1_ref",
    )
    arch.add(seed)
    arch.add(no_concept)
    arch.add(with_concept)

    # 1. `dgm_balanced` MUST always pick `with_concept` (never regress to `no_concept` or `seed`)
    rng = random.Random(42)
    picks = [arch.select_parent(rng, strategy="dgm_balanced").genome_id for _ in range(50)]
    assert set(picks) == {"g_with_concept"}, f"dgm_balanced regressed to concept-zero parent: {set(picks)}"

    # 2. `uniform` (random control) MUST remain unaffected and still sample all elites
    rng_u = random.Random(7)
    u_picks = {arch.select_parent(rng_u, strategy="uniform").genome_id for _ in range(60)}
    assert {"g_seed", "g_no_concept", "g_with_concept"}.issubset(u_picks)

    # 3. Stepping stone with a UNIQUE uncovered task is STILL eligible for `dgm_balanced`
    unique_stone = GenomeRecord(
        genome_id="g_unique_stone",
        generation=4,
        parent_id="g_seed",
        concept_lib_code="# seed",
        solver_genome_code="# s_unique",
        introduced_concepts=(),
        mutation_kind="wake_solver_mut",
        failure_target="EXPRESSIVITY_GAP",
        train_solved_ids=("T0_01", "T0_04"),
        train_total=8,
        train_pass_rate=0.25,
        mdl_total_nodes=450.0,
        strategy_signature="s_unique",
    )
    arch.add(unique_stone)
    rng_div = random.Random(123)
    div_picks = {arch.select_parent(rng_div, strategy="dgm_balanced").genome_id for _ in range(80)}
    assert "g_no_concept" not in div_picks and "g_seed" not in div_picks
    assert "g_with_concept" in div_picks and "g_unique_stone" in div_picks


def test_r1a_v4_2_p1_c_non_none_trace_prevents_reuse_inflation() -> None:
    """Phase R1a v4.2 P1-C Test: Returning `None` or `False` from a `concept_lib` helper MUST NOT be counted in
    `traced_task_calls` or `concept_reuse_map`, whereas valid non-None / non-False returns (including `0`) ARE counted."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02")]
    engine = RSIEngine(repo_root=REPO_ROOT)

    helper_code = (
        "from fractions import Fraction\n"
        "def fit_strict_quad_only(pts):\n"
        "    if len(pts) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in pts):\n"
        "        return None\n"
        "    (x0, y0), (x1, y1), (x2, y2) = pts[0], pts[1], pts[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a == 0 or a.denominator != 1 or b.denominator != 1 or c.denominator != 1:\n"
        "        return None\n"
        "    ai, bi, ci = int(a), int(b), int(c)\n"
        "    if all(ai * x * x + bi * x + ci == y for x, y in pts):\n"
        "        return (ai, bi, ci)\n"
        "    return None\n"
        "\n"
        "def always_false_check(pts):\n"
        "    return False\n"
        "\n"
        "def return_zero_tag(pts):\n"
        "    return 0\n"
    )
    strat_code = (
        "import concept_lib\n"
        "def _strategy_test_p1c(examples):\n"
        "    _ = concept_lib.always_false_check(examples)\n"
        "    _z = concept_lib.return_zero_tag(examples)\n"
        "    res = concept_lib.fit_strict_quad_only(examples)\n"
        "    if res is not None:\n"
        "        a, b, c = res\n"
        "        return f'def solve(x):\\n    return ({a}) * x * x + ({b}) * x + ({c})\\n'\n"
        "    return None\n"
    )
    merged_c, _ = merge_concept_lib_addition(engine.seed_concept_code, helper_code)
    merged_s, _ = merge_solver_strategy_addition(engine.seed_solver_code, strat_code)

    ev_before = engine.evaluate_genome_on_tasks(engine.seed_concept_code, engine.seed_solver_code, subset)
    ev_after = engine.evaluate_genome_on_tasks(merged_c, merged_s, subset)

    # T0_01 is linear (fit_strict_quad_only returns None -> falls back to seed solver); T0_02 is quadratic (returns non-None tuple)
    assert set(ev_after.solved_ids) == {"T0_01", "T0_02"}
    assert "fit_strict_quad_only" not in ev_after.traced_task_calls.get("T0_01", [])
    assert "fit_strict_quad_only" in ev_after.traced_task_calls.get("T0_02", [])
    assert "always_false_check" not in ev_after.traced_task_calls.get("T0_01", [])
    assert "always_false_check" not in ev_after.traced_task_calls.get("T0_02", [])
    # Integer 0 is NOT None and NOT False, so legitimate 0 return MUST still be traced
    assert "return_zero_tag" in ev_after.traced_task_calls.get("T0_01", [])
    assert "return_zero_tag" in ev_after.traced_task_calls.get("T0_02", [])
    assert ev_after.concept_reuse_map.get("fit_strict_quad_only", 0) == 1

    # Strict MDL gate MUST reject `fit_strict_quad_only` as single-task (reuse=1, NOT inflated to 2!)
    mdl = evaluate_concept_mdl_gate(
        engine.seed_concept_code,
        merged_c,
        task_solutions_before=ev_before.solutions,
        task_solutions_after=ev_after.solutions,
        traced_task_calls=ev_after.traced_task_calls,
        min_reuse_tasks=2,
    )
    assert mdl.accepted is False
    assert "adhoc_single_task_abstraction_rejected" in mdl.reason


def test_r1a_v4_2_p1_b_multi_concept_sleep_accumulation() -> None:
    """Phase R1a v4.2 P1-B Test (Mock LLM): Across 2 Sleep cycles, `introduced_concepts` accumulates >= 2
    distinct public concepts without losing the 1st concept, and `build_sleep_prompt` stays compact and domain-agnostic."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02", "T0_03", "T0_04")]
    engine = RSIEngine(repo_root=REPO_ROOT)

    # Gen 1 (Wake): bloated inline quadratic + piecewise strategy solving T0_01, T0_02, T0_04 (3/4)
    wake1 = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_poly_mod_v42(examples):\n"
        "    if len(examples) < 3 or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    # Verbose inline polynomial interpolation repeated twice so Sleep #1 achieves clear MDL compression\n"
        "    pts_a = examples[:3]\n"
        "    x0, y0 = pts_a[0]\n"
        "    x1, y1 = pts_a[1]\n"
        "    x2, y2 = pts_a[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d != 0:\n"
        "        a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "        b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "        c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "        if a.denominator == 1 and b.denominator == 1 and c.denominator == 1:\n"
        "            ai, bi, ci = int(a), int(b), int(c)\n"
        "            if all(ai * x * x + bi * x + ci == y for x, y in examples):\n"
        "                return f'def solve(x):\\n    return ({ai}) * x * x + ({bi}) * x + ({ci})\\n'\n"
        "    for m in (2, 3):\n"
        "        grp = {r: [(x, y) for x, y in examples if x % m == r] for r in range(m)}\n"
        "        if any(len(v) < 2 for v in grp.values()):\n"
        "            continue\n"
        "        fits = {}\n"
        "        ok = True\n"
        "        for r, pts in grp.items():\n"
        "            p0, p1 = pts[0], pts[1]\n"
        "            if p1[0] == p0[0]:\n"
        "                ok = False\n"
        "                break\n"
        "            sl = Fraction(p1[1] - p0[1], p1[0] - p0[0])\n"
        "            ic = Fraction(p0[1]) - sl * p0[0]\n"
        "            if sl.denominator != 1 or ic.denominator != 1:\n"
        "                ok = False\n"
        "                break\n"
        "            sa, sb = int(sl), int(ic)\n"
        "            if not all(sa * x + sb == y for x, y in pts):\n"
        "                ok = False\n"
        "                break\n"
        "            fits[r] = (sa, sb)\n"
        "        if ok:\n"
        "            lines = ['def solve(x):']\n"
        "            for r in range(m):\n"
        "                sa, sb = fits[r]\n"
        "                cl = f'if x % {m} == {r}:' if r < m - 1 else 'else:'\n"
        "                lines.append(f'    {cl}\\n        return ({sa}) * x + ({sb})')\n"
        "            return '\\n'.join(lines) + '\\n'\n"
        "    return None\n"
        "```\n"
    )

    # Gen 2 (Sleep #1): extracts `fit_exact_poly` reused across T0_01, T0_02, T0_04 (reuse >= 2) with clear AST compression
    sleep1 = (
        "```python:concept_lib_addition\n"
        "from fractions import Fraction\n"
        "def fit_exact_poly(pts):\n"
        "    if len(pts) < 2:\n"
        "        return None\n"
        "    (x0, y0), (x1, y1) = pts[0], pts[1]\n"
        "    if x1 != x0:\n"
        "        s = Fraction(y1 - y0, x1 - x0)\n"
        "        c = Fraction(y0) - s * x0\n"
        "        if s.denominator == 1 and c.denominator == 1 and all(int(s) * x + int(c) == y for x, y in pts):\n"
        "            return (0, int(s), int(c))\n"
        "    if len(pts) < 3:\n"
        "        return None\n"
        "    x2, y2 = pts[2]\n"
        "    d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "    if d == 0:\n"
        "        return None\n"
        "    a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "    b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "    c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "    if a.denominator == 1 and b.denominator == 1 and c.denominator == 1:\n"
        "        ai, bi, ci = int(a), int(b), int(c)\n"
        "        if all(ai * x * x + bi * x + ci == y for x, y in pts):\n"
        "            return (ai, bi, ci)\n"
        "    return None\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "import concept_lib\n"
        "def _strategy_poly_mod_v42(examples):\n"
        "    if not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    c = concept_lib.fit_exact_poly(examples)\n"
        "    if c is not None:\n"
        "        return f'def solve(x):\\n    return ({c[0]}) * x * x + ({c[1]}) * x + ({c[2]})\\n'\n"
        "    for m in (2, 3):\n"
        "        fs = [concept_lib.fit_exact_poly([(x, y) for x, y in examples if x % m == r]) for r in range(m)]\n"
        "        if all(f is not None for f in fs):\n"
        "            ls = ['def solve(x):'] + [f'    {\"if x % \" + str(m) + \" == \" + str(r) + \":\" if r < m - 1 else \"else:\"}\\n        return ({f[1]}) * x + ({f[2]})' for r, f in enumerate(fs)]\n"
        "            return '\\n'.join(ls) + '\\n'\n"
        "    return None\n"
        "```\n"
    )

    # Gen 3 (Wake): adds verbose sequence-linear strategy solving T0_03 (now 4/4 solved) while inheriting `fit_exact_poly`
    wake2 = (
        "```python:concept_lib_addition\n```\n"
        "```python:solver_strategy_addition\n"
        "from fractions import Fraction\n"
        "def _strategy_seq_linear_v42(examples):\n"
        "    if not examples or not all(isinstance(x, (list, tuple)) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    rows = []\n"
        "    targets = []\n"
        "    for inp, out in examples:\n"
        "        s0 = 0\n"
        "        s1 = 0\n"
        "        for idx_i, val_i in enumerate(inp):\n"
        "            s0 = s0 + val_i\n"
        "            s1 = s1 + idx_i * val_i\n"
        "        rows.append([s0, s1])\n"
        "        targets.append(out)\n"
        "    for i in range(len(rows)):\n"
        "        for j in range(i + 1, len(rows)):\n"
        "            r1 = rows[i]\n"
        "            r2 = rows[j]\n"
        "            det = r1[0] * r2[1] - r2[0] * r1[1]\n"
        "            if det != 0:\n"
        "                na = targets[i] * r2[1] - targets[j] * r1[1]\n"
        "                nb = r1[0] * targets[j] - r2[0] * targets[i]\n"
        "                if na % det == 0 and nb % det == 0:\n"
        "                    wa = na // det\n"
        "                    wb = nb // det\n"
        "                    if all(wa * r[0] + wb * r[1] == t for r, t in zip(rows, targets)):\n"
        "                        return f'def solve(x):\\n    return ({wa}) * sum(x) + ({wb}) * sum(i * v for i, v in enumerate(x))\\n'\n"
        "    return None\n"
        "```\n"
    )

    # Gen 4 (Sleep #2): extracts 2nd general concept `emit_poly_fn` reused across T0_01, T0_02, T0_04 AND compresses `_strategy_seq_linear_v42` (keeps `fit_exact_poly`!)
    sleep2 = (
        "```python:concept_lib_addition\n"
        "def emit_poly_fn(c):\n"
        "    return f'def solve(x):\\n    return ({c[0]}) * x * x + ({c[1]}) * x + ({c[2]})\\n'\n"
        "```\n"
        "```python:solver_strategy_addition\n"
        "import concept_lib\n"
        "def _strategy_poly_mod_v42(examples):\n"
        "    if not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    c = concept_lib.fit_exact_poly(examples)\n"
        "    if c is not None:\n"
        "        return concept_lib.emit_poly_fn(c)\n"
        "    for m in (2, 3):\n"
        "        fs = [concept_lib.fit_exact_poly([(x, y) for x, y in examples if x % m == r]) for r in range(m)]\n"
        "        if all(f is not None for f in fs):\n"
        "            ls = ['def solve(x):'] + [f'    {\"if x % \" + str(m) + \" == \" + str(r) + \":\" if r < m - 1 else \"else:\"}\\n        return ({f[1]}) * x + ({f[2]})' for r, f in enumerate(fs)]\n"
        "            return '\\n'.join(ls) + '\\n'\n"
        "    return None\n"
        "\n"
        "def _strategy_seq_linear_v42(examples):\n"
        "    if not examples or not all(isinstance(x, (list, tuple)) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    rs = [(sum(a), sum(i * v for i, v in enumerate(a)), y) for a, y in examples]\n"
        "    for i in range(len(rs)):\n"
        "        for j in range(i + 1, len(rs)):\n"
        "            a1, b1, y1 = rs[i]\n"
        "            a2, b2, y2 = rs[j]\n"
        "            d = a1 * b2 - a2 * b1\n"
        "            if d != 0 and (y1 * b2 - y2 * b1) % d == 0 and (a1 * y2 - a2 * y1) % d == 0:\n"
        "                wa, wb = (y1 * b2 - y2 * b1) // d, (a1 * y2 - a2 * y1) // d\n"
        "                if all(wa * u + wb * v == t for u, v, t in rs):\n"
        "                    return f'def solve(x):\\n    return ({wa}) * sum(x) + ({wb}) * sum(i * v for i, v in enumerate(x))\\n'\n"
        "    return None\n"
        "```\n"
    )

    sleep_prompts_seen: list[str] = []
    call_idx = [0]

    def _mock_multi(prompt: str, temp: float, phase: str, repair_round: int) -> str:
        call_idx[0] += 1
        if phase == "sleep":
            sleep_prompts_seen.append(prompt)
            return sleep1 if len(sleep_prompts_seen) == 1 else sleep2
        return wake1 if call_idx[0] == 1 else wake2

    mut = CausalDualMutator(mode="causal_llm", proposals_per_gen=1, mock_llm_fn=_mock_multi)
    run = engine.evolve_on_train(
        subset,
        mode="causal_llm",
        seed=0,
        generations=4,
        proposals_per_gen=1,
        max_repair_rounds=0,
        sleep_interval=2,
        mutator=mut,
    )
    assert len(sleep_prompts_seen) == 2
    assert all("NEVER delete or overwrite" in p for p in sleep_prompts_seen)
    assert "fit_exact_poly" in sleep_prompts_seen[1]
    assert run.wake_sleep_stats["sleep_promoted"] == 2
    assert set(run.best_genome.introduced_concepts) >= {"fit_exact_poly", "emit_poly_fn"}
    assert len(run.best_genome.introduced_concepts) >= 2
    assert set(run.best_genome.train_solved_ids) == {"T0_01", "T0_02", "T0_03", "T0_04"}
