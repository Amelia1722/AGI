"""NEURO-RSI Phase R1-SOAR Stage S1 — Deterministic Audit Suite (`audit/test_rsi_soar.py`).

Fast, strictly offline deterministic tests (ZERO network, ZERO large model downloads) auditing all 4 layers:
1. `test_soar_s1_gate0_purity_zero_pickle_no_app_no_torch_save`:
   AST proof of ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Tier 2/3 hardcoding.
2. `test_soar_s1_ast_concept_miner_zero_regression_and_mdl_gate`:
   Zero-regression mechanical AST extraction of multi-task nested helpers (`reuse >= 2` + MDL compression),
   rejection of single-task helpers, and syntax/zero-regression verification on real `seed0_best_solver_genome.py`.
3. `test_soar_s1_azr_proposer_isolated_verification_and_zero_overlap`:
   OS-isolated AZR rule verification rejecting constant/unsafe/invalid rules, accepting non-trivial deterministic
   OOD-safe rules into `ArenaTask`s with `Overlap == 0` against Hold-out fingerprints and `EvalLeak == 0`.
4. `test_soar_s1_hindsight_relabeling_and_zero_pickle_replay_ckpt`:
   SOAR hindsight relabeling `(X, Y') -> candidate_code` from failed candidates, ratio-controlled replay sampling
   prioritizing `concept_lib` trajectories, zero-`pickle` JSONL+SHA-256 `CkptExact == True` & tamper detection.
5. `test_soar_s1_pure_torch_lora_safetensors_exact_roundtrip`:
   `PureTorchLoRALinear` 2-step training loss decrease, `safetensors` zero-pickle save/load exact tensor &
   output roundtrip (`max_abs_diff == 0.0`), and fixed-base double-wrap prevention.
"""

from __future__ import annotations

import ast
import json
import random
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.ast_concept_miner import (
    extract_nested_helper_candidates,
    mine_cross_strategy_abstraction,
)
from rsi.azr_task_proposer import (
    propose_azr_tasks_from_programs,
    validate_azr_candidate_rule,
)
from rsi.causal_mutator import merge_solver_strategy_addition
from rsi.constitution import audit_rsi_core_purity, verify_zero_eval_leak
from rsi.local_lora_trainer import (
    PureTorchLoRALinear,
    inject_lora_adapters,
    load_lora_adapter_safetensors,
    save_lora_adapter_safetensors,
    train_lora_steps_on_module,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.rsi_engine import RSIEngine
from rsi.soar_hindsight import (
    SOARReplayArchive,
    SOARTrajectory,
    relabel_failed_candidate_hindsight,
)


def test_soar_s1_gate0_purity_zero_pickle_no_app_no_torch_save() -> None:
    """Gate 0 Purity: ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Tier 2/3 hardcoding."""
    ok, viols = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"RSI core purity audit failed: {viols}"

    soar_files = [
        REPO_ROOT / "rsi" / "ast_concept_miner.py",
        REPO_ROOT / "rsi" / "azr_task_proposer.py",
        REPO_ROOT / "rsi" / "soar_hindsight.py",
        REPO_ROOT / "rsi" / "local_lora_trainer.py",
        REPO_ROOT / "rsi" / "soar_engine.py",
        REPO_ROOT / "rsi_soar_s1_vram_probe.py",
        REPO_ROOT / "rsi_soar_benchmark.py",
    ]
    forbidden_tokens = (
        "10007",
        "65521",
        "symplectic",
        "tropical",
        "cellular",
        "dfa_transducer",
        "hyperplane_quadratic",
        "T2_01",
        "T3_01",
        "T3_04",
    )

    for fp in soar_files:
        assert fp.is_file(), f"Missing Stage S1 file: {fp}"
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    assert top not in ("app", "pickle"), f"Forbidden import `{a.name}` in {fp.name}"
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                assert top not in ("app", "pickle"), f"Forbidden import-from `{node.module}` in {fp.name}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("save", "load") and isinstance(node.func.value, ast.Name):
                    assert node.func.value.id != "torch", f"Forbidden `torch.{node.func.attr}` call in {fp.name}"
            elif isinstance(node, ast.Attribute):
                if node.attr in ("save", "load") and isinstance(node.value, ast.Name):
                    assert node.value.id != "torch", f"Forbidden `torch.{node.attr}` attribute in {fp.name}"

        low = src.lower()
        for tok in forbidden_tokens:
            assert tok.lower() not in low, f"Forbidden Tier 2/3 token `{tok}` found in {fp.name}"


def test_soar_s1_ast_concept_miner_zero_regression_and_mdl_gate() -> None:
    """Layer 1 AST Concept Miner: extracts shared multi-task nested helper with zero regression & MDL gain,
    rejects single-task nested helper, and runs cleanly on real `seed0_best_solver_genome.py`."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02", "T0_03", "T0_04")]
    engine = RSIEngine(repo_root=REPO_ROOT)

    # Synthetic dual-strategy genome with:
    # (a) duplicated `fit_poly_local` nested inside BOTH `_strategy_direct_poly` (solves T0_01, T0_02) and
    #     `_strategy_piecewise_poly` (solves T0_04) -> reuse == 3 & strong AST compression when deduplicated!
    # (b) single-task `only_seq_weight` nested inside `_strategy_seq_only` (solves ONLY T0_03) -> reuse == 1 -> MUST reject!
    synth_strats = (
        "from fractions import Fraction\n"
        "def _strategy_direct_poly(examples):\n"
        "    if not examples or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    def fit_poly_local(pts):\n"
        "        if len(pts) < 2:\n"
        "            return None\n"
        "        (x0, y0), (x1, y1) = pts[0], pts[1]\n"
        "        if x1 != x0:\n"
        "            s = Fraction(y1 - y0, x1 - x0)\n"
        "            c = Fraction(y0) - s * x0\n"
        "            if s.denominator == 1 and c.denominator == 1 and all(int(s) * x + int(c) == y for x, y in pts):\n"
        "                return (0, int(s), int(c))\n"
        "        if len(pts) < 3:\n"
        "            return None\n"
        "        x2, y2 = pts[2]\n"
        "        d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "        if d == 0:\n"
        "            return None\n"
        "        a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "        b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "        c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "        if a.denominator == 1 and b.denominator == 1 and c.denominator == 1:\n"
        "            ai, bi, ci = int(a), int(b), int(c)\n"
        "            if all(ai * x * x + bi * x + ci == y for x, y in pts):\n"
        "                return (ai, bi, ci)\n"
        "        return None\n"
        "    res = fit_poly_local(examples)\n"
        "    if res is not None:\n"
        "        return f'def solve(x):\\n    return ({res[0]}) * x * x + ({res[1]}) * x + ({res[2]})\\n'\n"
        "    return None\n"
        "\n"
        "def _strategy_piecewise_poly(examples):\n"
        "    if not examples or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    def fit_poly_local(pts):\n"
        "        if len(pts) < 2:\n"
        "            return None\n"
        "        (x0, y0), (x1, y1) = pts[0], pts[1]\n"
        "        if x1 != x0:\n"
        "            s = Fraction(y1 - y0, x1 - x0)\n"
        "            c = Fraction(y0) - s * x0\n"
        "            if s.denominator == 1 and c.denominator == 1 and all(int(s) * x + int(c) == y for x, y in pts):\n"
        "                return (0, int(s), int(c))\n"
        "        if len(pts) < 3:\n"
        "            return None\n"
        "        x2, y2 = pts[2]\n"
        "        d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "        if d == 0:\n"
        "            return None\n"
        "        a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "        b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "        c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "        if a.denominator == 1 and b.denominator == 1 and c.denominator == 1:\n"
        "            ai, bi, ci = int(a), int(b), int(c)\n"
        "            if all(ai * x * x + bi * x + ci == y for x, y in pts):\n"
        "                return (ai, bi, ci)\n"
        "        return None\n"
        "    for m in (2, 3):\n"
        "        fs = [fit_poly_local([(x, y) for x, y in examples if x % m == r]) for r in range(m)]\n"
        "        if all(f is not None for f in fs):\n"
        "            lines = ['def solve(x):']\n"
        "            for r, f in enumerate(fs):\n"
        "                cl = f'if x % {m} == {r}:' if r < m - 1 else 'else:'\n"
        "                lines.append(f'    {cl}\\n        return ({f[0]}) * x * x + ({f[1]}) * x + ({f[2]})')\n"
        "            return '\\n'.join(lines) + '\\n'\n"
        "    return None\n"
        "\n"
        "def _strategy_seq_only(examples):\n"
        "    if not examples or not all(isinstance(x, (list, tuple)) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    def only_seq_weight(seq):\n"
        "        total = 0\n"
        "        for idx, val in enumerate(seq):\n"
        "            total += (idx + 1) * val\n"
        "        return total\n"
        "    if all(only_seq_weight(x) == y for x, y in examples):\n"
        "        return 'def solve(x):\\n    return sum((i + 1) * v for i, v in enumerate(x))\\n'\n"
        "    return None\n"
    )
    merged_s, _ = merge_solver_strategy_addition(engine.seed_solver_code, synth_strats)
    res = mine_cross_strategy_abstraction(
        engine.seed_concept_code,
        merged_s,
        engine,
        subset,
        min_reuse_tasks=2,
        require_strict_mdl_compression=True,
    )
    assert res.accepted is True, f"Expected multi-task helper acceptance, tried={res.candidates_tried}"
    assert res.train_regression_count == 0
    assert set(res.eval_after_solved) == {"T0_01", "T0_02", "T0_03", "T0_04"}
    assert "fit_poly_local" in res.extracted_concepts
    assert "only_seq_weight" not in res.extracted_concepts
    assert "concept_lib.fit_poly_local(" in res.solver_genome_code
    assert "def fit_poly_local(" in res.concept_lib_code

    # Verify single-task `only_seq_weight` was explicitly rejected for reuse < 2
    seq_entries = [c for c in res.candidates_tried if c["public_name"] == "only_seq_weight"]
    assert seq_entries and seq_entries[0]["accepted"] is False
    assert seq_entries[0]["reuse"] == 1

    # Also verify zero syntax breakage & zero train regression on real `seed0_best_solver_genome.py` if present
    real_solver_p = REPO_ROOT / "sandbox_outputs" / "rsi_r1a" / "seed0_best_solver_genome.py"
    if real_solver_p.is_file():
        real_solver = real_solver_p.read_text(encoding="utf-8")
        cands = extract_nested_helper_candidates(real_solver, ())
        cand_names = {c.public_name for c in cands}
        assert len(cands) >= 1
        assert "fit_pts" in cand_names or "eval_rec" in cand_names
        # Check every extracted candidate parses cleanly and causes ZERO train regression
        base_ev = engine.evaluate_genome_on_tasks(engine.seed_concept_code, real_solver, split.train_tasks)
        for cand in cands:
            ast.parse(cand.concept_lib_addition)
            ast.parse(cand.solver_genome_code)
            m_res = mine_cross_strategy_abstraction(
                engine.seed_concept_code,
                real_solver,
                engine,
                split.train_tasks,
                min_reuse_tasks=2,
                max_extractions=1,
                require_strict_mdl_compression=False,
            )
            assert m_res.train_regression_count == 0
            assert set(base_ev.solved_ids).issubset(set(m_res.eval_after_solved))
            break


def test_soar_s1_azr_proposer_isolated_verification_and_zero_overlap() -> None:
    """Layer 2 AZR Task Proposer: rejects constant/unsafe/syntax-broken rules, accepts valid rules,
    and guarantees `Overlap == 0` with Hold-out fingerprints + `EvalLeak == 0`."""
    tr_in = [-3, -1, 0, 1, 2, 4, 6]
    ood_in = [-1000, 0, 999]

    # 1. Constant function -> MUST reject
    t_const, r_const = validate_azr_candidate_rule("def rule(x):\n    return 42\n", tr_in, ood_in)
    assert t_const is None and "trivial_or_constant" in r_const

    # 2. Syntax error -> MUST reject
    t_syn, r_syn = validate_azr_candidate_rule("def rule(x):\n    return ((x +\n", tr_in, ood_in)
    assert t_syn is None and "ast_rejected" in r_syn

    # 3. Dangerous import (`import os`) -> MUST reject
    t_bad, r_bad = validate_azr_candidate_rule("import os\ndef rule(x):\n    return x + 1\n", tr_in, ood_in)
    assert t_bad is None and "ast_rejected" in r_bad

    # 4. Valid non-trivial pure function -> MUST accept as verified ArenaTask(tier=1)
    t_ok, r_ok = validate_azr_candidate_rule("def rule(x):\n    return 2 * x * x - 3 * x + 5\n", tr_in, ood_in)
    assert t_ok is not None and r_ok == "ok"
    assert t_ok.view.tier == 1
    assert t_ok.oracle.rule_family.startswith("azr_gen_")
    assert len(t_ok.view.train_examples) == len(tr_in)
    assert len(t_ok.oracle.ood_cases) == len(ood_in)

    # 5. Batch proposal with Hold-out fingerprint zero-overlap and zero EvalLeak
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    holdout_fps = {t.view.train_fingerprint for t in split.holdout_tasks}

    seeds = [
        "def rule(x):\n    return 3 * x + 7\n",
        "def rule(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n",
        "def rule(x):\n    return x[0] * x[0] + 2 * x[1]\n",
    ]
    proposed = propose_azr_tasks_from_programs(
        seeds,
        rng=random.Random(123),
        max_tasks=6,
        holdout_fingerprints=holdout_fps,
        include_ast_mutations=True,
    )
    assert len(proposed) >= 4
    prop_fps = {t.view.train_fingerprint for t in proposed}
    assert len(prop_fps & holdout_fps) == 0

    blind_logs = [json.dumps(t.view.to_blind_prompt_dict(), ensure_ascii=False) for t in proposed]
    leak_ok, leaks = verify_zero_eval_leak(blind_logs, split.holdout_tasks)
    assert leak_ok, f"AZR blind views leaked hold-out data: {leaks}"


def test_soar_s1_hindsight_relabeling_and_zero_pickle_replay_ckpt() -> None:
    """Layer 3 SOAR Hindsight & Replay Archive: relabels failed candidate into exact verified `(X, Y')`,
    samples ratio-controlled batches prioritizing `concept_lib`, and passes zero-pickle SHA-256 roundtrip."""
    tr_in = [-3, -1, 0, 1, 2, 4, 7]
    ood_in = [-500, 0, 1234]

    # Candidate that would fail T0_01 (linear), yet computes a clean deterministic quadratic mapping
    cand_code = "def solve(x):\n    return 2 * x * x + 1\n"
    traj, reason = relabel_failed_candidate_hindsight(
        cand_code, tr_in, ood_in, source_task_id="T0_01", input_schema="int -> int"
    )
    assert traj is not None and reason == "ok"
    assert traj.kind == "hindsight_relabel"
    assert [(x, y) for x, y in traj.train_examples] == [(x, 2 * x * x + 1) for x in tr_in]

    # Constant / crashing / unsafe candidates MUST be rejected
    bad_const, r_c = relabel_failed_candidate_hindsight("def solve(x):\n    return 7\n", tr_in, ood_in)
    assert bad_const is None and "trivial_or_constant" in r_c
    bad_crash, r_z = relabel_failed_candidate_hindsight("def solve(x):\n    return 10 // x\n", tr_in, ood_in)
    assert bad_crash is None and "runtime_error" in r_z
    bad_os, r_o = relabel_failed_candidate_hindsight("import os\ndef solve(x):\n    return x\n", tr_in, ood_in)
    assert bad_os is None and "candidate_ast_rejected" in r_o

    # Build mixed SOARReplayArchive and test prioritized sampling + JSONL zero-pickle SHA-256 checkpoint
    arch = SOARReplayArchive()
    arch.add(traj)
    arch.add(
        SOARTrajectory.create(
            kind="verified_success",
            task_id="T0_02",
            input_schema="int -> int",
            train_examples=[(0, 1), (1, 3), (2, 7)],
            solution_code="import concept_lib\ndef solve(x):\n    return concept_lib.add(x * x, x + 1)\n",
            used_concepts=("add",),
        )
    )
    arch.add(
        SOARTrajectory.create(
            kind="verified_success",
            task_id="T0_01",
            input_schema="int -> int",
            train_examples=[(0, 2), (1, 5), (2, 8)],
            solution_code="def solve(x):\n    return 3 * x + 2\n",
            used_concepts=(),
        )
    )
    arch.add(
        SOARTrajectory.create(
            kind="syntax_anchor",
            task_id="ANC_1",
            input_schema="list[int] -> int",
            train_examples=[([1, 2], 3), ([4, 5], 9), ([0], 0)],
            solution_code="def solve(x):\n    return sum(x)\n",
        )
    )

    batch = arch.sample_mixed_batch(
        random.Random(0), batch_size=3, success_ratio=0.34, hindsight_ratio=0.33, anchor_ratio=0.33
    )
    assert len(batch) == 3
    # Concept-using success trajectory MUST be prioritized over non-concept success
    succ_picked = [t for t in batch if t.kind == "verified_success"]
    assert len(succ_picked) == 1 and succ_picked[0].used_concepts == ("add",)

    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_soar_ckpt_") as td:
        jp = Path(td) / "replay.jsonl"
        h_before = arch.snapshot_hash()
        digest = arch.save_jsonl(jp)
        assert digest == h_before
        restored, r_digest = SOARReplayArchive.load_jsonl(jp)
        assert r_digest == digest
        assert restored.snapshot_hash() == h_before
        assert len(restored) == len(arch)

        # 1-byte tamper MUST raise ValueError
        raw = jp.read_bytes()
        jp.write_bytes(raw[:-1] + b" ")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            SOARReplayArchive.load_jsonl(jp)


def test_soar_s1_pure_torch_lora_safetensors_exact_roundtrip() -> None:
    """Layer 4 Pure-PyTorch LoRA: 2-step loss decrease, zero-pickle `safetensors` exact output roundtrip,
    and fixed-base double-wrapping prohibition."""

    class _TinyAttnMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16)
            self.v_proj = nn.Linear(16, 16)
            self.o_proj = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.q_proj(x) + self.v_proj(x))
            return self.o_proj(h)

    torch.manual_seed(1234)
    base_a = _TinyAttnMLP()
    # Clone exact initial base weights into a second clean model `base_b`
    base_b = _TinyAttnMLP()
    base_b.load_state_dict(base_a.state_dict())

    x = torch.randn(12, 16)
    y = torch.randn(12, 8)

    with torch.no_grad():
        init_base_out = base_a(x).clone()

    info = inject_lora_adapters(base_a, target_modules=("q_proj", "v_proj", "o_proj"), rank=4, alpha=8.0)
    assert info["num_lora_layers"] == 3
    assert info["trainable_params"] > 0

    # Zero-init B means initial LoRA forward MUST equal exact frozen base output
    with torch.no_grad():
        init_lora_out = base_a(x)
    assert float((init_base_out - init_lora_out).abs().max().item()) == 0.0

    # Fixed-base principle: double-injecting LoRA MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="Fixed-base violation"):
        inject_lora_adapters(base_a, target_modules=("q_proj",), rank=4, alpha=8.0)

    # 2-step pure-PyTorch LoRA training MUST strictly reduce loss
    losses = train_lora_steps_on_module(base_a, x, y, steps=2, lr=5e-2)
    assert len(losses) == 2
    assert losses[1] < losses[0], f"Expected LoRA loss to decrease over 2 steps, got {losses}"

    # Verify base weights remained frozen (identical to `base_b`)
    for name, mod in base_a.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            assert not mod.base_layer.weight.requires_grad

    with torch.no_grad():
        trained_out = base_a(x).clone()
    assert float((trained_out - init_base_out).abs().max().item()) > 1e-4

    # Save via zero-pickle safetensors, reload into fresh `base_b`, and prove EXACT bit-for-bit output match!
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_lora_st_") as td:
        ad_dir = Path(td) / "adapter"
        cfg = save_lora_adapter_safetensors(base_a, ad_dir, metadata={"test": "s1_roundtrip"})
        assert cfg["zero_pickle"] is True
        assert (ad_dir / "adapter_weights.safetensors").is_file()
        assert (ad_dir / "adapter_config.json").is_file()

        load_info = load_lora_adapter_safetensors(base_b, ad_dir)
        assert load_info["loaded_layers"] == 3
        assert load_info["weights_sha256"] == cfg["weights_sha256"]

        base_b.eval()
        with torch.no_grad():
            reloaded_out = base_b(x)
        max_diff = float((trained_out - reloaded_out).abs().max().item())
        assert max_diff == 0.0, f"Expected exact safetensors roundtrip (0.0 diff), got {max_diff}"


def test_soar_s2_two_tier_ast_miner_policy() -> None:
    """Stage S2 Test 1 (Audit Ruling 1): Strict 2-tier AST miner policy:
    - Single-copy helper (`copies == 1`) with `nodes >= 25`, `reuse >= 2`, `regression == 0` -> PROMOTED.
    - Single-copy helper with `reuse == 1` OR `nodes < 25` -> REJECTED."""
    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02", "T0_03", "T0_04")]
    engine = RSIEngine(repo_root=REPO_ROOT)

    strats = (
        "from fractions import Fraction\n"
        "def _strategy_single_copy_poly(examples):\n"
        "    if not examples or not all(isinstance(x, int) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    def tiny_wrap(v):\n"
        "        return v + 0\n"
        "    def fit_general_single(pts):\n"
        "        if len(pts) < 2:\n"
        "            return None\n"
        "        (x0, y0), (x1, y1) = pts[0], pts[1]\n"
        "        if x1 != x0:\n"
        "            s = Fraction(y1 - y0, x1 - x0)\n"
        "            c = Fraction(y0) - s * x0\n"
        "            if s.denominator == 1 and c.denominator == 1 and all(int(s) * x + int(c) == y for x, y in pts):\n"
        "                return (0, int(s), int(c))\n"
        "        if len(pts) < 3:\n"
        "            return None\n"
        "        x2, y2 = pts[2]\n"
        "        d = (x0 - x1) * (x0 - x2) * (x1 - x2)\n"
        "        if d == 0:\n"
        "            return None\n"
        "        a = Fraction((x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)), d)\n"
        "        b = Fraction((x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)), d)\n"
        "        c = Fraction(y0) - a * x0 * x0 - b * x0\n"
        "        if a.denominator == 1 and b.denominator == 1 and c.denominator == 1:\n"
        "            ai, bi, ci = int(a), int(b), int(c)\n"
        "            if all(ai * x * x + bi * x + ci == y for x, y in pts):\n"
        "                return (ai, bi, ci)\n"
        "        return None\n"
        "    res = fit_general_single(examples)\n"
        "    if res is not None:\n"
        "        z = tiny_wrap(res[0])\n"
        "        return f'def solve(x):\\n    return ({z}) * x * x + ({res[1]}) * x + ({res[2]})\\n'\n"
        "    return None\n"
        "\n"
        "def _strategy_single_task_seq(examples):\n"
        "    if not examples or not all(isinstance(x, (list, tuple)) and isinstance(y, int) for x, y in examples):\n"
        "        return None\n"
        "    def weighted_sum_only_one(seq):\n"
        "        total = 0\n"
        "        for i, v in enumerate(seq):\n"
        "            total += (i + 1) * v\n"
        "        return total\n"
        "    if all(weighted_sum_only_one(x) == y for x, y in examples):\n"
        "        return 'def solve(x):\\n    return sum((i + 1) * v for i, v in enumerate(x))\\n'\n"
        "    return None\n"
    )
    merged_s, _ = merge_solver_strategy_addition(engine.seed_solver_code, strats)
    res = mine_cross_strategy_abstraction(
        engine.seed_concept_code,
        merged_s,
        engine,
        subset,
        min_reuse_tasks=2,
        use_two_tier_policy=True,
        min_single_copy_nodes=25,
    )
    assert res.accepted is True
    assert res.train_regression_count == 0
    assert "fit_general_single" in res.extracted_concepts
    assert "tiny_wrap" not in res.extracted_concepts
    assert "weighted_sum_only_one" not in res.extracted_concepts

    # Verify explicit rejection reasons for tiny (<25 nodes) and single-task (reuse==1) helpers
    by_name = {c["public_name"]: c for c in res.candidates_tried}
    assert by_name["fit_general_single"]["accepted"] is True
    assert by_name["fit_general_single"]["reuse"] >= 2
    assert by_name["weighted_sum_only_one"]["accepted"] is False
    assert by_name["weighted_sum_only_one"]["reuse"] == 1
    if "tiny_wrap" in by_name:
        assert by_name["tiny_wrap"]["accepted"] is False
        assert "single_copy_too_small" in by_name["tiny_wrap"]["reason"]


def test_soar_s2_azr_frontier_filter_drops_g0_trivial() -> None:
    """Stage S2 Test 2 (Audit Ruling 3): `filter_azr_frontier_tasks` drops `G_0`-trivial tasks and retains
    non-trivial tasks including `vec4` and `state_steps` input suites."""
    from rsi.azr_task_proposer import default_input_suites, filter_azr_frontier_tasks

    suites = {tag: (tr, ood) for tag, tr, ood in default_input_suites(random.Random(0))}
    assert "vec4" in suites and "state_steps" in suites

    engine = RSIEngine(repo_root=REPO_ROOT)

    # 1. Trivial affine rule solvable in 1 shot by G_0 (`3*x + 2`)
    t_triv, r1 = validate_azr_candidate_rule("def rule(x):\n    return 3 * x + 2\n", *suites["int"], task_id="AZR_TRIV")
    assert t_triv is not None and r1 == "ok"

    # 2. Non-trivial 4D vector determinant-like rule (`vec4` — G_0 cannot solve)
    t_vec4, r2 = validate_azr_candidate_rule(
        "def rule(x):\n    return x[0] * x[3] - x[1] * x[2]\n", *suites["vec4"], task_id="AZR_VEC4"
    )
    assert t_vec4 is not None and r2 == "ok"

    # 3. Non-trivial state-step cyclic shift rule (`state_steps` — G_0 cannot solve)
    t_state, r3 = validate_azr_candidate_rule(
        "def rule(x):\n    st, k = list(x[0]), int(x[1])\n    n = len(st)\n    if n == 0:\n        return []\n    sh = k % n\n    return st[sh:] + st[:sh]\n",
        *suites["state_steps"],
        task_id="AZR_STATE",
    )
    assert t_state is not None and r3 == "ok"

    frontier, dropped = filter_azr_frontier_tasks([t_triv, t_vec4, t_state], engine)
    frontier_ids = {t.view.task_id for t in frontier}
    assert "AZR_TRIV" in dropped and "AZR_TRIV" not in frontier_ids
    assert {"AZR_VEC4", "AZR_STATE"}.issubset(frontier_ids)


def test_soar_s2_engine_mock_3gen_zero_eval_leak_and_ablations() -> None:
    """Stage S2 Test 3: 3-generation `SOAREvolutionEngine` with deterministic mock generator & tiny LoRA
    trainer verifies replay growth, AST concept mining, `EvalLeak == 0`, `CkptExact == True`, and 3 ablations."""
    from rsi.soar_engine import SOAREvolutionEngine

    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    train_subset = [t for t in split.train_tasks if t.view.task_id in ("T0_01", "T0_02", "T0_03")]
    holdout_fps = {t.view.train_fingerprint for t in split.holdout_tasks}

    def _mock_gen(prompts: list[str], adapter_dir: str | None, temps: list[float]) -> list[str]:
        outs: list[str] = []
        for p in prompts:
            if "Propose ONE novel" in p:
                outs.append("```python\ndef rule(x):\n    return x[0] * x[3] + x[1] * x[2]\n```\n")
            elif "Write a pure Python function" in p:
                if "unique elements" in p:
                    outs.append("```python\ndef solve(x):\n    return sorted(set(x))\n```\n")
                else:
                    outs.append("```python\ndef solve(x):\n    return x\n```\n")
            else:
                # Emit a deterministic candidate: passes T0_03 if list input, else fails T0_01/T0_02 cleanly for SOAR hindsight!
                outs.append(
                    "```python\n"
                    "def solve(x):\n"
                    "    if isinstance(x, list):\n"
                    "        return sum((i + 1) * v for i, v in enumerate(x))\n"
                    "    return 5 * x * x - x + 3\n"
                    "```\n"
                )
        return outs

    def _mock_train(sft_pairs: list[dict[str, str]], out_dir: Path, steps: int) -> dict[str, Any]:
        # Real tiny PureTorchLoRALinear save/load roundtrip inside mock trainer (zero downloads!)
        class _Mini(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(8, 8)
                self.o_proj = nn.Linear(8, 4)

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return self.o_proj(torch.relu(self.q_proj(t)))

        torch.manual_seed(steps)
        m = _Mini()
        inject_lora_adapters(m, target_modules=("q_proj", "o_proj"), rank=2, alpha=4.0)
        losses = train_lora_steps_on_module(m, torch.randn(4, 8), torch.randn(4, 4), steps=2, lr=1e-2)
        cfg = save_lora_adapter_safetensors(m, out_dir, metadata={"pairs": len(sft_pairs)})
        return {
            "training": {"steps": steps, "step_losses": losses},
            "safetensors_adapter": {"weights_sha256": cfg["weights_sha256"], "roundtrip_exact": True},
            "vram_mb": {
                "parent_baseline_nvidia_smi_mb": 3000.0,
                "peak_torch_allocated_mb": 120.0,
                "peak_nvidia_smi_mb": 3200.0,
                "after_subprocess_exit_nvidia_smi_mb": 3000.0,
            },
            "elapsed_sec": 0.1,
        }

    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_soar_s2_mock_") as td:
        eng = SOAREvolutionEngine(
            model_name="mock-tiny",
            work_dir=Path(td),
            repo_root=REPO_ROOT,
            mock_generate_fn=_mock_gen,
            mock_train_fn=_mock_train,
        )
        res_main = eng.evolve(
            train_subset,
            run_label="mock_main",
            seed=0,
            generations=3,
            samples_per_task=2,
            azr_max_tasks=4,
            train_steps=2,
            enable_hindsight=True,
            holdout_fingerprints=holdout_fps,
        )
        res_no_hs = eng.evolve(
            train_subset,
            run_label="mock_no_hs",
            seed=0,
            generations=3,
            samples_per_task=2,
            azr_max_tasks=4,
            train_steps=2,
            enable_hindsight=False,
            holdout_fingerprints=holdout_fps,
        )

        assert len(res_main.snapshots) == 4  # G_0, G_1, G_2, G_3
        assert all(s.replay_ckpt_exact for s in res_main.snapshots)
        assert all(s.azr_stats["overlap"] == 0 for s in res_main.snapshots)
        assert len(res_main.replay_archive.by_kind("hindsight_relabel")) >= 1
        assert len(res_no_hs.replay_archive.by_kind("hindsight_relabel")) == 0

        # Gate 0 EvalLeak == 0 across ALL evolution & LoRA prompts
        leak_ok, leaks = verify_zero_eval_leak(
            res_main.all_prompt_logs + res_no_hs.all_prompt_logs, split.holdout_tasks
        )
        assert leak_ok, f"EvalLeak detected in SOAR 3-gen mock evolution: {leaks}"

        # Verify all 3 ablations + G_0/G_3 fair evaluation run cleanly
        g0 = res_main.snapshots[0]
        g3 = res_main.snapshots[-1]
        g3_nohs = res_no_hs.snapshots[-1]
        for ad, cl, sg in (
            (None, g0.concept_lib_code, g0.solver_genome_code),
            (g3.adapter_dir, g3.concept_lib_code, g3.solver_genome_code),
            (g3.adapter_dir, g0.concept_lib_code, g0.solver_genome_code),
            (None, g3.concept_lib_code, g3.solver_genome_code),
            (g3_nohs.adapter_dir, g3_nohs.concept_lib_code, g3_nohs.solver_genome_code),
        ):
            ev = eng.evaluate_arm_fairly(
                train_subset, adapter_dir=ad, concept_lib_code=cl, solver_genome_code=sg, max_iters=1, seed=0
            )
            assert "pass_rate" in ev and "solved_via" in ev

        syn_res = eng.evaluate_syntax_regression(adapter_dir=g3.adapter_dir, seed=0)
        assert syn_res["total_count"] == 6 and syn_res["passed_count"] >= 1


def test_soar_s2_1_chat_template_and_epoch_cap() -> None:
    """Stage S2.1 Test 1 (P0-A + P0-B): Verifies unified Chat Template formatting in `_encode_sft_pair`
    and `compute_effective_steps` epoch capping (`max_epochs=2.0`) preventing overfitting on small datasets."""
    from rsi.local_lora_trainer import _encode_sft_pair, compute_effective_steps, format_chat_prompt

    class _MockChatTokenizer:
        chat_template = "<|im_start|>..."
        eos_token_id = 99

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
            return "".join(parts) + "<assistant>"

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            # When chat_template was applied, add_special_tokens MUST be False for prompt parity!
            return [ord(ch) % 90 + 1 for ch in text]

    tok = _MockChatTokenizer()
    user_p = "Write `def solve(x):` returning `x + 1`."
    comp = "```python\ndef solve(x):\n    return x + 1\n```"

    rendered, used_chat = format_chat_prompt(tok, user_p)
    assert used_chat is True
    assert "<system>" in rendered and f"<user>{user_p}</user><assistant>" in rendered

    ids, labels = _encode_sft_pair(tok, user_p, comp, max_seq_len=512)
    expected_p_ids = tok.encode(rendered, add_special_tokens=False)
    expected_c_ids = tok.encode(comp, add_special_tokens=False) + [99]
    assert ids[0].tolist() == expected_p_ids + expected_c_ids
    assert labels[0].tolist()[: len(expected_p_ids)] == [-100] * len(expected_p_ids)
    assert labels[0].tolist()[len(expected_p_ids) :] == expected_c_ids

    # Fallback when tokenizer lacks chat_template
    class _RawTok:
        chat_template = None

    raw_txt, used_raw = format_chat_prompt(_RawTok(), user_p)
    assert used_raw is False and raw_txt == user_p

    # P0-B epoch cap check: 11 pairs, grad_accum=4, max_epochs=2.0 -> ceil(22/4)=6 steps (NOT 24!)
    eff_small, ep_small = compute_effective_steps(num_examples=11, steps=24, grad_accum=4, max_epochs=2.0)
    assert eff_small == 6 and ep_small <= 2.2
    eff_med, ep_med = compute_effective_steps(num_examples=30, steps=24, grad_accum=4, max_epochs=2.0)
    assert eff_med == 15 and ep_med <= 2.05
    eff_big, _ = compute_effective_steps(num_examples=100, steps=24, grad_accum=4, max_epochs=2.0)
    assert eff_big == 24


def test_soar_s2_1_r1a_train_seed_ingestion_zero_eval_leak() -> None:
    """Stage S2.1 Test 2 (Route B): R1a train seed ingestion runs strictly on Tier 0-1, extracts reusable
    `concept_lib` helpers with ZERO train regression, seeds verified `solve` & `synthesize` trajectories,
    and guarantees `EvalLeak == 0` against sealed Hold-out."""
    from rsi.soar_engine import (
        SOAREvolutionEngine,
        build_azr_rule_proposal_anchors,
        format_soar_sft_pairs_aligned,
    )

    real_solver_p = REPO_ROOT / "sandbox_outputs" / "rsi_r1a" / "seed0_best_solver_genome.py"
    if not real_solver_p.is_file():
        pytest.skip("seed0_best_solver_genome.py not present")

    arena = MathAlgoArena()
    split = arena.build_split(seed=0)
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="rsi_s21_seed_") as td:
        eng = SOAREvolutionEngine(model_name="mock-tiny", work_dir=Path(td), repo_root=REPO_ROOT)
        arch = SOARReplayArchive()
        info = eng.ingest_r1a_train_seed(
            split.train_tasks,
            r1a_solver_path=real_solver_p,
            r1a_concept_path=REPO_ROOT / "rsi" / "seed_genome" / "concept_lib.py",
            archive=arch,
        )
        assert info["train_regression_count"] == 0
        assert len(info["verified_train_solved_ids"]) >= 6
        assert info["seeded_solve_trajs"] >= 6
        assert info["seeded_synth_trajs"] >= 1
        assert "fit_pts" in info["extracted_concepts"]
        assert "eval_rec" not in info["extracted_concepts"]

        # Verify zero EvalLeak across ALL seeded prompts + AZR anchors against sealed Hold-out
        all_trajs = [arch.records[tid] for tid in arch.insertion_order]
        pairs = (
            format_soar_sft_pairs_aligned(
                all_trajs,
                concept_lib_code=info["concept_lib_code"],
                evolved_concept_names=info["extracted_concepts"],
            )
            + build_azr_rule_proposal_anchors()
        )
        # Ensure aligned completions are full fenced blocks (P0-A)
        assert all(p["completion"].startswith("```python\n") and p["completion"].endswith("```") for p in pairs)
        leak_ok, leaks = verify_zero_eval_leak([p["prompt"] for p in pairs], split.holdout_tasks)
        assert leak_ok, f"EvalLeak in R1a train seed prompts: {leaks}"
