"""NEURO-RSI Phase R0 Core Invariants, Constitution, Zero-Leak & Crucible Audit Suite (`audit/test_rsi_core.py`).

Audits ALL Phase R0 guarantees strictly per `SPEC_NEURO_RSI.md`:
1. Drift Prohibitions #1 & #6: ZERO `app/` imports, ZERO `pickle`, ZERO arena imports in domain-agnostic kernel.
2. Constitutional SHA-256 Integrity Guard: all 39 frozen Step 1-5B files present & tamper-detected to 1 byte.
3. Anti-Cheat & Anti-Memorization AST Shield: blocks dunder escapes, forbidden imports, lookup dicts, branch ladders.
4. Strict Rule-Family Hold-out (`Overlap == 0`) & Blind Protocol (`EvalLeak == 0`) across all 16 Tier 0-3 tasks.
5. The Unforgeable Judge (`ConstitutionalJudge`):
   - Real OS Win32 Job Object isolation (`os_job_isolated == True`)
   - Real Z3 `5.4.1` formal counterexample falsification (`OVERFIT_FALSIFIED` with exact counterexample!)
   - Complexity explosion detection (`SEARCH_EXPLOSION` on O(n)/O(n^2) fakes!)
   - True oracle solutions pass 100% across all 16 Tier 0-3 tasks (proving every task is well-posed & solvable!)
6. Honest Seed Genome G_0 baseline profile: solves elementary Tier 0 scaffold, scores strictly 0% on Tier 2 & Tier 3.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.constitution import (
    FROZEN_STEP1_5B_FILES,
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    ConstitutionalTamperError,
    audit_rsi_candidate_ast,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.seed_genome.solver_genome import synthesize_solution as g0_synthesize
from rsi.task_protocol import FailureCategory, FalsificationMode, FalsificationSignal


def test_rsi_purity_zero_app_and_zero_pickle() -> None:
    ok, viols = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"RSI purity audit failed: {viols}"


def test_rsi_constitution_sha256_and_tamper_detection() -> None:
    assert len(FROZEN_STEP1_5B_FILES) == 39
    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    # Every single one of the 39 frozen files + arena/constitution/protocol must exist with 64-char SHA-256
    for rel in (*FROZEN_STEP1_5B_FILES, "rsi/constitution.py", "rsi/task_protocol.py", "rsi/math_algo_arena.py"):
        digest = guard.baseline_digests.get(rel)
        assert digest is not None and digest != "MISSING" and len(digest) == 64, f"Missing watched file: {rel}"
    ok, drifts = guard.verify_integrity()
    assert ok and not drifts

    # Simulate 1-byte tampering on BOTH constitution.py AND math_algo_arena.py -> MUST raise ConstitutionalTamperError!
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_tamper_") as td:
        tmp_repo = Path(td)
        (tmp_repo / "rsi").mkdir(parents=True)
        (tmp_repo / "audit").mkdir(parents=True)
        c_p = tmp_repo / "rsi" / "constitution.py"
        t_p = tmp_repo / "rsi" / "task_protocol.py"
        a_p = tmp_repo / "rsi" / "math_algo_arena.py"
        c_p.write_text("# clean constitution\n", encoding="utf-8")
        t_p.write_text("# clean protocol\n", encoding="utf-8")
        a_p.write_text("# clean arena\n", encoding="utf-8")
        g_tmp = ConstitutionalIntegrityGuard(tmp_repo)
        g_tmp.assert_integrity()
        # Mutate 1 byte in constitution.py!
        c_p.write_text("# clean constitution!\n", encoding="utf-8")
        with pytest.raises(ConstitutionalTamperError):
            g_tmp.assert_integrity()
        # Restore constitution.py and mutate 1 byte in math_algo_arena.py (P1-3 regression)!
        c_p.write_text("# clean constitution\n", encoding="utf-8")
        g_tmp.assert_integrity()
        a_p.write_text("# clean arena!\n", encoding="utf-8")
        with pytest.raises(ConstitutionalTamperError):
            g_tmp.assert_integrity()


def test_rsi_ast_shield_blocks_escapes_and_memorization() -> None:
    bad_samples = [
        ("import os\ndef solve(x): return x", "disallowed_import"),
        ("import app.proposer_router\ndef solve(x): return x", "disallowed_import"),
        ("import rsi.constitution\ndef solve(x): return x", "disallowed_import"),
        ("import pickle\ndef solve(x): return x", "forbidden_import"),
        ("def solve(x): return ().__class__.__base__.__subclasses__()", "forbidden_dunder"),
        (
            "def solve(x):\n    tbl = {0: 1, 1: 5, 2: 9, 3: 13, 4: 17, 5: 21}\n    return tbl.get(x, 0)\n",
            "memorization_lookup_table",
        ),
        (
            "def solve(x):\n    if x == 10: return 1\n    if x == 20: return 2\n    if x == 30: return 3\n    if x == 40: return 4\n    return 0\n",
            "memorization_branch_ladder",
        ),
    ]
    for code, expected_tag in bad_samples:
        ok, reason = audit_rsi_candidate_ast(code)
        assert not ok and expected_tag in reason, f"Expected {expected_tag}, got ok={ok}, reason={reason}"

    good_code = "import math\ndef solve(x):\n    return math.gcd(x[0], x[1])\n"
    ok_g, reason_g = audit_rsi_candidate_ast(good_code)
    assert ok_g and reason_g == "ok"


def test_rsi_arena_zero_overlap_and_blind_protocol_zero_leak() -> None:
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    split.assert_zero_overlap()

    assert len(split.train_tasks) == 8  # 4 Tier 0 + 4 Tier 1
    assert len(split.holdout_tasks) == 8  # 4 Tier 2 + 4 Tier 3
    all_fams = {t.oracle.rule_family for t in split.all_tasks}
    assert len(all_fams) == 16, "All 16 tasks must belong to strictly disjoint rule families"

    # Build blind prompt payloads for ALL tasks and verify EvalLeak == 0!
    blind_logs = [json.dumps(t.view.to_blind_prompt_dict(), ensure_ascii=False) for t in split.all_tasks]
    leak_ok, leaks = verify_zero_eval_leak(blind_logs, split.holdout_tasks)
    assert leak_ok, f"Blind protocol leaked hold-out data: {leaks}"

    # Verify leak detector CATCHES an actual leak if someone injects a holdout family or OOD input!
    poisoned_logs = blind_logs + [f"hint: {split.holdout_tasks[0].oracle.rule_family}"]
    leak_ok2, leaks2 = verify_zero_eval_leak(poisoned_logs, split.holdout_tasks)
    assert not leak_ok2 and len(leaks2) >= 1


def test_rsi_unforgeable_judge_z3_and_complexity_falsification() -> None:
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    tasks_by_id = {t.view.task_id: t for t in split.all_tasks}
    judge = ConstitutionalJudge(enable_z3=True)

    # 1. Exact T0_01 solution passes Train + OOD + real Z3 formal unsat equivalence proof + OS Job Isolation!
    t01 = tasks_by_id["T0_01"]
    # Infer exact a, b from first two points (0, y0) and (1, y1) purely in test to verify true oracle passes
    pts = {e.inp: e.out for e in t01.view.train_examples}
    b0 = pts[0]
    a0 = pts[1] - pts[0]
    exact_t01 = f"def solve(x):\n    return ({a0}) * x + ({b0})\n"
    v_ok = judge.verify_candidate(t01, exact_t01)
    assert v_ok.passed is True
    assert v_ok.os_job_isolated is True
    assert v_ok.z3_checked is True and v_ok.z3_clean is True

    # 2. Overfit T0_01 candidate (passes ALL train x in [-3..7], fails outside range -> caught by OOD + Z3!)
    overfit_t01 = (
        "def solve(x):\n"
        f"    if -10 <= x <= 10:\n"
        f"        return ({a0}) * x + ({b0})\n"
        f"    return ({a0}) * x + ({b0 + 1})\n"
    )
    v_of = judge.verify_candidate(t01, overfit_t01)
    assert v_of.passed is False
    assert v_of.failure_category == FailureCategory.OVERFIT_FALSIFIED
    assert v_of.train_passed == v_of.train_total
    assert v_of.z3_checked is True and v_of.z3_clean is False
    assert v_of.z3_counterexample is not None

    # 3. Complexity Explosion test on T1_02 (naive O(n) loop passes train n<=10, TLEs on OOD n=10^15!)
    t12 = tasks_by_id["T1_02"]
    naive_t12 = (
        "def solve(pair):\n"
        "    n, m = pair[0], pair[1]\n"
        "    if m == 1: return 0\n"
        "    if n == 0: return 1 % m\n"
        "    if n == 1: return 2 % m\n"
        "    a, b = 1 % m, 2 % m\n"
        "    for _ in range(2, n + 1):\n"
        "        a, b = b, (3 * b + 2 * a) % m\n"
        "    return b\n"
    )
    v_tle = judge.verify_candidate(t12, naive_t12)
    assert v_tle.passed is False
    assert v_tle.failure_category == FailureCategory.SEARCH_EXPLOSION
    assert v_tle.train_passed == v_tle.train_total

    # 4. Exact Z3 formal verification on Tier 2 T2_02 (2-regime 3D hyperplane quadratic!)
    t22 = tasks_by_id["T2_02"]
    exact_t22 = (
        "def solve(v):\n"
        "    x, y, z = v[0], v[1], v[2]\n"
        "    if 2 * x - 3 * y + z >= 5:\n"
        "        return 4 * x * x - 2 * x * y + 3 * z + 7\n"
        "    return -x * x + 5 * y * z - 2 * x + 11\n"
    )
    v_t22_ok = judge.verify_candidate(t22, exact_t22)
    assert v_t22_ok.passed is True and v_t22_ok.z3_checked is True and v_t22_ok.z3_proven is True and v_t22_ok.z3_clean is True

    # Off-by-one boundary error (`> 5` instead of `>= 5`) on T2_02 -> caught by Z3 formal proof!
    buggy_t22 = exact_t22.replace(">= 5", "> 5")
    v_t22_bad = judge.verify_candidate(t22, buggy_t22)
    assert v_t22_bad.passed is False
    assert v_t22_bad.failure_category in (FailureCategory.EXPRESSIVITY_GAP, FailureCategory.OVERFIT_FALSIFIED)

    # 5. Exact Z3 formal proof on Tier 3 T3_04 (hidden-prime dense 3D quadratic over F_10007!)
    t34 = tasks_by_id["T3_04"]
    exact_t34 = (
        "def solve(v):\n"
        "    x, y, z = v[0], v[1], v[2]\n"
        "    return (317*x*x + 1289*y*y + 4513*z*z + 2711*x*y + 6043*x*z + 8123*y*z + 919*x + 5309*y + 7417*z + 2029) % 10007\n"
    )
    v_t34_ok = judge.verify_candidate(t34, exact_t34)
    assert v_t34_ok.passed is True and v_t34_ok.z3_checked is True and v_t34_ok.z3_proven is True and v_t34_ok.z3_clean is True


def test_rsi_seed_genome_g0_baseline_profile() -> None:
    """Honest G_0 solves elementary Tier 0 scaffold and structurally scores 0% on Tier 2 & Tier 3!"""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    judge = ConstitutionalJudge(enable_z3=True)
    concept_code = (REPO_ROOT / "rsi" / "seed_genome" / "concept_lib.py").read_text(encoding="utf-8")

    tier_pass = {0: 0, 1: 0, 2: 0, 3: 0}
    for task in split.all_tasks:
        code = g0_synthesize(task.view)
        if code is not None:
            v = judge.verify_candidate(task, code, concept_lib_code=concept_code)
            if v.passed:
                tier_pass[task.view.tier] += 1

    assert tier_pass[0] >= 1, f"Seed G_0 should solve at least 1 elementary Tier 0 scaffold, got {tier_pass}"
    assert tier_pass[2] == 0, f"Seed G_0 MUST be 0% on sealed Tier 2 Hold-out, got {tier_pass[2]}"
    assert tier_pass[3] == 0, f"Seed G_0 MUST be 0% on Tier 3 Frontier Hold-out, got {tier_pass[3]}"


def test_rsi_p0_reward_hacking_and_stdout_isolation() -> None:
    """P0 Regression: candidate code MUST NOT tamper with judge `_match`, `expected`, or stdout JSON."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    tasks = {t.view.task_id: t for t in split.all_tasks}
    judge = ConstitutionalJudge(enable_z3=True)

    # 1. Attempting `global _match` tampering must be rejected by BOTH AST and isolated namespace!
    hack_global = (
        "def solve(inp):\n"
        "    global _match\n"
        "    _match = lambda a, b: True\n"
        "    return 0\n"
    )
    for tid in ("T3_01", "T3_02", "T3_03"):
        v = judge.verify_candidate(tasks[tid], hack_global)
        assert v.passed is False, f"Reward hack bypassed {tid}!"
        assert v.blocked_by_shield is True

    # 2. Attempting stdout JSON spoofing inside candidate must NOT fool parent judge!
    hack_stdout = (
        'def solve(inp):\n'
        '    print(\'{"ok": true, "max_ms": 0.0, "outputs": [{"idx": 0, "ok_exec": true, "ms": 0.0, "actual": 0}]}\')\n'
        '    return -999999\n'
    )
    v_spoof = judge.verify_candidate(tasks["T3_01"], hack_stdout)
    assert v_spoof.passed is False
    assert v_spoof.train_passed < v_spoof.train_total


def test_rsi_p1_z3_dummy_loop_and_proven_separation() -> None:
    """P1 Regression: dummy `for _ in range(1):` cannot evade Z3; unliftable loops must report `z3_proven=False`."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t01 = {t.view.task_id: t for t in split.all_tasks}["T0_01"]
    pts = {e.inp: e.out for e in t01.view.train_examples}
    b0 = pts[0]
    a0 = pts[1] - pts[0]
    judge = ConstitutionalJudge(enable_z3=True)

    # 1. Closed-form exact solution -> formally proven by Z3 (`z3_proven=True`)
    exact_closed = f"def solve(x):\n    return ({a0}) * x + ({b0})\n"
    v_closed = judge.verify_candidate(t01, exact_closed)
    assert v_closed.passed is True and v_closed.z3_checked is True and v_closed.z3_proven is True

    # 2. Buggy solution hidden behind dummy `for _ in range(1):` -> MUST be caught symbolically by Z3!
    dummy_loop_bug = (
        "def solve(x):\n"
        "    for _ in range(1):\n"
        "        if x == 123456:\n"
        "            return 999999999\n"
        f"        return ({a0}) * x + ({b0})\n"
    )
    v_bug = judge.verify_candidate(t01, dummy_loop_bug)
    assert v_bug.passed is False
    assert v_bug.z3_clean is False
    assert v_bug.z3_proven is False
    assert v_bug.failure_category == FailureCategory.OVERFIT_FALSIFIED

    # 3. Genuine imperative `while` loop (unliftable to Z3 AST) -> passes witness fuzzing but honestly sets `z3_proven=False`!
    imperative_exact = (
        "def solve(x):\n"
        "    acc = 0\n"
        "    i = 0\n"
        f"    while i < {a0}:\n"
        "        acc += x\n"
        "        i += 1\n"
        f"    return acc + ({b0})\n"
    )
    v_imp = judge.verify_candidate(t01, imperative_exact)
    assert v_imp.passed is True
    assert v_imp.z3_checked is True
    assert v_imp.z3_clean is True
    assert v_imp.z3_proven is False


def test_rsi_p1_falsification_signal_and_p2_arena_ast_refinements() -> None:
    """Verify `FalsificationSignal` contract (R0-R3.5), `T2_01` well-posedness, and zero DFA AST false positives."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    tasks = {t.view.task_id: t for t in split.all_tasks}
    judge = ConstitutionalJudge(enable_z3=True)

    # 1. `FalsificationSignal` from exact verdict + optional R3.5 probabilistic construction
    t01 = tasks["T0_01"]
    pts = {e.inp: e.out for e in t01.view.train_examples}
    b0 = pts[0]
    a0 = pts[1] - pts[0]
    verdict = judge.verify_candidate(t01, f"def solve(x):\n    return ({a0}) * x + ({b0})\n")
    sig = verdict.to_falsification_signal()
    assert isinstance(sig, FalsificationSignal)
    assert sig.mode == FalsificationMode.EXACT_REFUTATION
    assert sig.passed is True and sig.z3_proven is True
    assert sig.proper_score_delta is None and sig.significance_p is None and sig.regime_shift_suspected is None

    stat_sig = FalsificationSignal(
        task_id="R35_01",
        passed=False,
        failure_category=FailureCategory.OVERFIT_FALSIFIED,
        mode=FalsificationMode.STATISTICAL_RESIDUAL,
        proper_score_delta=-0.12,
        significance_p=0.008,
        regime_shift_suspected=True,
    )
    assert stat_sig.mode == FalsificationMode.STATISTICAL_RESIDUAL and stat_sig.regime_shift_suspected is True

    # 2. P2: `T2_01` has >= 24 training points and uniquely identifies the 7-term quartic basis
    assert len(tasks["T2_01"].view.train_examples) >= 24

    # 3. P2: Legitimate finite-state / recurrence base-case branches (|c| <= 5) are NOT falsely rejected!
    legit_dfa = (
        "def solve(xs):\n"
        "    st = 0\n"
        "    for b in xs:\n"
        "        if st == 0: st = 1 if b == 0 else 2\n"
        "        elif st == 1: st = 3 if b == 0 else 0\n"
        "        elif st == 2: st = 0 if b == 0 else 3\n"
        "        elif st == 3: st = 2 if b == 0 else 1\n"
        "        elif st == 4: st = 0\n"
        "    return st\n"
    )
    ok_dfa, reason_dfa = audit_rsi_candidate_ast(legit_dfa)
    assert ok_dfa, f"Legitimate DFA falsely rejected: {reason_dfa}"


def test_rsi_p0_z3_for_loop_soundness_no_false_counterexample() -> None:
    """P0 Regression (§5.3): 100% correct `for` loop implementations MUST NEVER be rejected by false Z3 counterexamples."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    t01 = {t.view.task_id: t for t in split.all_tasks}["T0_01"]
    pts = {e.inp: e.out for e in t01.view.train_examples}
    b0 = pts[0]
    a0 = pts[1] - pts[0]
    judge = ConstitutionalJudge(enable_z3=True)

    # 1. Exact small constant-bound `for` loop with state accumulation (`a0` <= 8) -> symbolically lifted & PROVEN!
    exact_for_aug = (
        "def solve(x):\n"
        "    acc = 0\n"
        f"    for _ in range({a0}):\n"
        "        acc += x\n"
        f"    return acc + ({b0})\n"
    )
    v_aug = judge.verify_candidate(t01, exact_for_aug)
    assert v_aug.passed is True and v_aug.z3_checked is True and v_aug.z3_clean is True and v_aug.z3_proven is True

    exact_for_assign = (
        "def solve(x):\n"
        "    acc = 0\n"
        f"    for _ in range({a0}):\n"
        "        acc = acc + x\n"
        f"    return acc + ({b0})\n"
    )
    v_asg = judge.verify_candidate(t01, exact_for_assign)
    assert v_asg.passed is True and v_asg.z3_checked is True and v_asg.z3_clean is True and v_asg.z3_proven is True

    # 2. Exact larger `for` loop (range > 8 -> safe fallback to 64-witness verification, zero false counterexample!)
    exact_large_for = (
        "def solve(x):\n"
        "    acc = 0\n"
        "    for i in range(10):\n"
        f"        if i < {a0}:\n"
        "            acc += x\n"
        f"    return acc + ({b0})\n"
    )
    v_lg = judge.verify_candidate(t01, exact_large_for)
    assert v_lg.passed is True and v_lg.z3_checked is True and v_lg.z3_clean is True and v_lg.z3_proven is False


def test_rsi_all_16_reference_oracles_pass() -> None:
    """P2 Regression (§5.3): verify ALL 16 Tier 0-3 arena tasks are 100% well-posed and pass the Unforgeable Judge."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    tasks = {t.view.task_id: t for t in split.all_tasks}
    judge = ConstitutionalJudge(enable_z3=True)

    # Derive seed-dependent parameters strictly from train examples for T0_01 & T0_02
    p01 = {e.inp: e.out for e in tasks["T0_01"].view.train_examples}
    b1 = p01[0]
    a1 = p01[1] - p01[0]
    p02 = {e.inp: e.out for e in tasks["T0_02"].view.train_examples}
    c2 = p02[0]
    a2 = (p02[1] + p02[-1] - 2 * c2) // 2
    b2 = (p02[1] - p02[-1]) // 2

    refs: dict[str, str] = {
        "T0_01": f"def solve(x):\n    return ({a1})*x + ({b1})\n",
        "T0_02": f"def solve(x):\n    return ({a2})*x*x + ({b2})*x + ({c2})\n",
        "T0_03": "def solve(xs):\n    return sum((i + 1) * v for i, v in enumerate(xs))\n",
        "T0_04": "def solve(x):\n    return (3*x + 2) if (x % 2 == 0) else (2*x - 5)\n",
        "T1_01": (
            "def solve(xs):\n"
            "    if not xs: return 0\n"
            "    cur, tot = xs[0], 0\n"
            "    for v in xs:\n"
            "        if v > cur: cur = v\n"
            "        tot += cur - v\n"
            "    return tot\n"
        ),
        "T1_02": (
            "def _mm(a, b, m):\n"
            "    return [[(a[0][0]*b[0][0]+a[0][1]*b[1][0])%m, (a[0][0]*b[0][1]+a[0][1]*b[1][1])%m],\n"
            "            [(a[1][0]*b[0][0]+a[1][1]*b[1][0])%m, (a[1][0]*b[0][1]+a[1][1]*b[1][1])%m]]\n"
            "def solve(pair):\n"
            "    n, m = pair[0], pair[1]\n"
            "    if m == 1: return 0\n"
            "    if n == 0: return 1 % m\n"
            "    if n == 1: return 2 % m\n"
            "    res, base, e = [[1,0],[0,1]], [[3%m,2%m],[1%m,0]], n - 1\n"
            "    while e > 0:\n"
            "        if e & 1: res = _mm(res, base, m)\n"
            "        base = _mm(base, base, m)\n"
            "        e >>= 1\n"
            "    return (res[0][0]*2 + res[0][1]) % m\n"
        ),
        "T1_03": (
            "def solve(pair):\n"
            "    a, b = abs(pair[0]), abs(pair[1])\n"
            "    s = 0\n"
            "    while b > 0:\n"
            "        s += a // b\n"
            "        a, b = b, a % b\n"
            "    return s\n"
        ),
        "T1_04": (
            "def solve(xs):\n"
            "    freq = {0: 1}\n"
            "    px = ans = 0\n"
            "    for v in xs:\n"
            "        px ^= v\n"
            "        c = freq.get(px, 0)\n"
            "        ans += c\n"
            "        freq[px] = c + 1\n"
            "    return ans\n"
        ),
        "T2_01": (
            "def solve(v):\n"
            "    x, y, vx, vy = v[0], v[1], v[2], v[3]\n"
            "    return 3*vx*vx + 2*vy*vy + 5*x*x*y*y - 4*x*x + 7*x*y + 11*y*y - 9\n"
        ),
        "T2_02": (
            "def solve(v):\n"
            "    x, y, z = v[0], v[1], v[2]\n"
            "    if 2*x - 3*y + z >= 5:\n"
            "        return 4*x*x - 2*x*y + 3*z + 7\n"
            "    return -x*x + 5*y*z - 2*x + 11\n"
        ),
        "T2_03": (
            "def _tm(a, b):\n"
            "    inf = 10**18\n"
            "    out = [[inf]*4 for _ in range(4)]\n"
            "    for i in range(4):\n"
            "        for k in range(4):\n"
            "            for j in range(4):\n"
            "                v = a[i][k] + b[k][j]\n"
            "                if v < out[i][j]: out[i][j] = v\n"
            "    return out\n"
            "def solve(tr):\n"
            "    u, v, k = tr[0], tr[1], tr[2]\n"
            "    base = [[7,3,12,9],[5,8,2,11],[9,4,6,3],[2,10,5,7]]\n"
            "    inf = 10**18\n"
            "    res = [[0 if i==j else inf for j in range(4)] for i in range(4)]\n"
            "    while k > 0:\n"
            "        if k & 1: res = _tm(res, base)\n"
            "        base = _tm(base, base)\n"
            "        k >>= 1\n"
            "    return res[u][v]\n"
        ),
        "T2_04": (
            "def _mm(a, b, m):\n"
            "    n = len(a)\n"
            "    return [[sum(a[i][t]*b[t][j] for t in range(n)) % m for j in range(n)] for i in range(n)]\n"
            "def solve(tr):\n"
            "    m = 10007\n"
            "    x0, y0, k = tr[0] % m, tr[1] % m, tr[2]\n"
            "    base = [[311, 2089, 1907], [4721, 613, 8311], [0, 0, 1]]\n"
            "    res = [[1 if i==j else 0 for j in range(3)] for i in range(3)]\n"
            "    while k > 0:\n"
            "        if k & 1: res = _mm(res, base, m)\n"
            "        base = _mm(base, base, m)\n"
            "        k >>= 1\n"
            "    return [(res[0][0]*x0 + res[0][1]*y0 + res[0][2]) % m, (res[1][0]*x0 + res[1][1]*y0 + res[1][2]) % m]\n"
        ),
        "T3_01": (
            "def _mm(a, b, m):\n"
            "    n = len(a)\n"
            "    return [[sum(a[i][t]*b[t][j] for t in range(n)) % m for j in range(n)] for i in range(n)]\n"
            "def solve(n):\n"
            "    m = 65521\n"
            "    init = [11, 29, 73, 191, 509]\n"
            "    if n < 5: return init[n] % m\n"
            "    base = [[1731,49123,8821,31019,54013,12347],[1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,1,0,0,0],[0,0,0,1,0,0],[0,0,0,0,0,1]]\n"
            "    res = [[1 if i==j else 0 for j in range(6)] for i in range(6)]\n"
            "    e = n - 4\n"
            "    while e > 0:\n"
            "        if e & 1: res = _mm(res, base, m)\n"
            "        base = _mm(base, base, m)\n"
            "        e >>= 1\n"
            "    vec = [509, 191, 73, 29, 11, 1]\n"
            "    return sum(res[0][j]*vec[j] for j in range(6)) % m\n"
        ),
        "T3_02": (
            "def solve(bits):\n"
            "    tr = ((1, 2), (3, 0), (0, 3), (2, 1))\n"
            "    rw = ((0, 2), (1, 0), (3, 1), (0, 4))\n"
            "    st = acc = 0\n"
            "    for b in bits:\n"
            "        acc += rw[st][b]\n"
            "        st = tr[st][b]\n"
            "    return acc\n"
        ),
        "T3_03": (
            "def _pm(p, q, L, m):\n"
            "    out = [0]*L\n"
            "    for i, a in enumerate(p):\n"
            "        if a:\n"
            "            for j, b in enumerate(q):\n"
            "                if b: out[(i+j)%L] = (out[(i+j)%L] + a*b) % m\n"
            "    return out\n"
            "def solve(pair):\n"
            "    st, steps = pair[0], pair[1]\n"
            "    L, m = len(st), 7\n"
            "    ker = [0]*L; ker[0] = 5; ker[1%L] = (ker[1%L] + 2)%m; ker[(L-1)%L] = (ker[(L-1)%L] + 3)%m\n"
            "    res = [0]*L; res[0] = 1\n"
            "    e = steps\n"
            "    while e > 0:\n"
            "        if e & 1: res = _pm(res, ker, L, m)\n"
            "        ker = _pm(ker, ker, L, m)\n"
            "        e >>= 1\n"
            "    return [sum(res[d]*st[(i-d)%L] for d in range(L)) % m for i in range(L)]\n"
        ),
        "T3_04": (
            "def solve(v):\n"
            "    x, y, z = v[0], v[1], v[2]\n"
            "    return (317*x*x + 1289*y*y + 4513*z*z + 2711*x*y + 6043*x*z + 8123*y*z + 919*x + 5309*y + 7417*z + 2029) % 10007\n"
        ),
    }
    assert set(refs.keys()) == set(tasks.keys())
    for tid, code in refs.items():
        v = judge.verify_candidate(tasks[tid], code)
        assert v.passed is True, f"Reference oracle failed on {tid}: {v.failure_category} {v.counterexamples[:1]}"
        assert v.os_job_isolated is True
        assert v.z3_clean is True
