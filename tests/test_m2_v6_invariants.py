"""Tier 0 invariant test suite for NEURO-RSI / M2 v6.

Verifies:
  1. G0(lib_off) vs BP_RMSProp bit-level parity (max_abs_diff < 1e-12)
  2. 100 random 8-head AST genomes have ZERO token-bucket overshoot (sum(spent) <= T * rate)
  3. Static AST audit: zero pickle / torch.save / torch.load & zero-byte transfer isolation
  4. GenomeStateV6 JSON round-trip exact equality
  5. Sign-symmetry & constant-folding / bytecode VM semantic invariance
"""

from __future__ import annotations

import ast
import copy
import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from ulla.ast_vm import (
    ASTNode,
    CompiledAST,
    ComputeAccountant,
    compute_normalized_grad_moments,
    random_ast,
    simplify_ast,
)
from ulla.m2_v6_core import (
    CONTROL_TERMINALS,
    HEAD_NAMES,
    HEAD_TERMINALS,
    RETAIN_TERMINALS,
    SCORE_TERMINALS,
    UPDATE_TERMINALS,
    BPRMSPropRunner,
    EngineConfig,
    GenomeStateV6,
    M2V6Engine,
    ModuleLibrary,
    ModuleStage,
    SymbolicASTOptimizer,
    decode_prog_adapt,
    make_neutral_g0,
)
from ulla.m2_v6_meta_evolver import (
    ArchiveEntry,
    EvalMetrics,
    MapElites3D,
    MetaEvolverConfig,
    compute_bd_cell,
    evaluate_genome_on_meta_tasks,
    run_meta_evolution,
    stratified_init_genomes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_mlp(seed: int = 0) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(8, 16),
        nn.Tanh(),
        nn.Linear(16, 4),
    )
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.25)
    return net.double()


def _random_genome(rng: random.Random, max_depth: int = 3) -> GenomeStateV6:
    heads = {
        name: random_ast(HEAD_TERMINALS[name], rng, max_depth=max_depth)
        for name in HEAD_NAMES
    }
    return GenomeStateV6(
        prog_adapt=heads["prog_adapt"],
        prog_route=heads["prog_route"],
        prog_consolidate=heads["prog_consolidate"],
        prog_reset=heads["prog_reset"],
        prog_replay=heads["prog_replay"],
        prog_score=heads["prog_score"],
        prog_retain=heads["prog_retain"],
        prog_update=heads["prog_update"],
        version="v6",
        metadata={"tag": "random_test"},
    )


# ---------------------------------------------------------------------------
# Invariant 1: G0(lib_off) vs BP_RMSProp bit-level parity (< 1e-12)
# ---------------------------------------------------------------------------


def test_g0_lib_off_matches_bp_rmsprop_bit_exact() -> None:
    """When library_enabled=False, calibrated G0 must match BP_RMSProp to < 1e-12."""
    model_bp = _make_tiny_mlp(seed=42)
    model_g0 = copy.deepcopy(model_bp)

    rate = 4.0
    cfg = EngineConfig(
        rate=rate,
        c_fwd=1.0,
        c_bwd=2.0,
        b_max_mult=6.0,
        lr=1e-2,
        beta1=0.9,
        beta2=0.99,
        eps=1e-8,
        library_enabled=False,
    )
    k_burst = ComputeAccountant(rate=rate, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0).k_burst
    g0 = make_neutral_g0(k_burst=k_burst)

    runner_bp = BPRMSPropRunner(
        model_bp,
        rate=rate,
        c_fwd=1.0,
        c_bwd=2.0,
        b_max_mult=6.0,
        lr=1e-2,
        beta1=0.9,
        beta2=0.99,
        eps=1e-8,
    )
    engine_g0 = M2V6Engine(model_g0, g0, config=cfg)
    loss_fn = nn.MSELoss()

    gen = torch.Generator().manual_seed(1234)
    max_loss_diff = 0.0
    for step_idx in range(30):
        x = torch.randn((4, 8), generator=gen, dtype=torch.float64)
        y = torch.randn((4, 4), generator=gen, dtype=torch.float64)
        loss_bp = runner_bp.step(x, y, loss_fn)
        tel_g0 = engine_g0.step(x, y, loss_fn)

        assert tel_g0.k_req == 1, f"G0 k_req expected 1, got {tel_g0.k_req} at step {step_idx}"
        assert tel_g0.k_exec == 1, f"G0 k_exec expected 1, got {tel_g0.k_exec} at step {step_idx}"
        max_loss_diff = max(max_loss_diff, abs(loss_bp - tel_g0.eval_loss))

    max_weight_diff = 0.0
    for p_bp, p_g0 in zip(model_bp.parameters(), model_g0.parameters()):
        diff = float(torch.max(torch.abs(p_bp.data - p_g0.data)).item())
        max_weight_diff = max(max_weight_diff, diff)

    assert max_loss_diff < 1e-12, f"Loss parity violated: max_loss_diff={max_loss_diff}"
    assert max_weight_diff < 1e-12, f"Weight parity violated: max_weight_diff={max_weight_diff}"
    assert runner_bp.accountant.total_spent == engine_g0.accountant.total_spent
    runner_bp.accountant.assert_invariant()
    engine_g0.accountant.assert_invariant()


# ---------------------------------------------------------------------------
# Invariant 2: 100 Random ASTs Token-Bucket Zero Overshoot
# ---------------------------------------------------------------------------


def test_100_random_asts_zero_token_bucket_overshoot() -> None:
    """100 random 8-head AST genomes must never exceed T * rate compute budget."""
    rng = random.Random(20260606)
    gen = torch.Generator().manual_seed(999)
    loss_fn = nn.MSELoss()

    # Fixed small batch sequence reused across all 100 genomes for fast execution
    horizon = 12
    batches = [
        (
            torch.randn((2, 8), generator=gen, dtype=torch.float32),
            torch.randn((2, 4), generator=gen, dtype=torch.float32),
        )
        for _ in range(horizon)
    ]

    base_model = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 4))
    rates = (4.0, 7.0, 10.0)

    for idx in range(100):
        rate = rates[idx % len(rates)]
        genome = _random_genome(rng, max_depth=3)
        model = copy.deepcopy(base_model)
        cfg = EngineConfig(
            rate=rate,
            c_fwd=1.0,
            c_bwd=2.0,
            b_max_mult=6.0,
            lr=1e-3,
            grad_clip=5.0,
            k_max=6,
            max_route_candidates=3,
            library_enabled=True,
        )
        engine = M2V6Engine(model, genome, config=cfg)

        for x, y in batches:
            tel = engine.step(x, y, loss_fn, has_plan=(idx % 2 == 0))
            assert 0.0 <= tel.b_fill <= 1.0
            assert 0.0 <= tel.b_overflow <= 1.0
            assert tel.k_exec <= tel.k_req
            engine.accountant.assert_invariant()

        assert engine.accountant.total_spent <= horizon * rate, (
            f"Genome #{idx} overshot budget: spent={engine.accountant.total_spent} > "
            f"T*rate={horizon * rate}"
        )


def test_compute_accountant_b_overflow_and_decode_bounds() -> None:
    """Verify exact b_overflow formula and decode_prog_adapt extreme inputs."""
    acc = ComputeAccountant(rate=4.0, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0)
    assert acc.b_max == 24.0
    assert acc.k_burst == 8

    # Refill 5 steps without spending -> tokens = 20.0 -> next inflow +4 hits 24.0 -> overflow = 0.0
    for _ in range(5):
        acc.begin_step()
    assert math.isclose(acc.tokens, 20.0, abs_tol=1e-12)
    assert math.isclose(acc.b_overflow, 0.0, abs_tol=1e-12)

    # 6th step -> tokens = 24.0 -> next inflow +4 would overflow all 4 -> b_overflow = 1.0
    acc.begin_step()
    assert math.isclose(acc.tokens, 24.0, abs_tol=1e-12)
    assert math.isclose(acc.b_overflow, 1.0, abs_tol=1e-12)

    # Extreme decode inputs
    k_req_hi, k_exec_hi = decode_prog_adapt(100.0, acc)
    assert k_req_hi == acc.k_burst
    assert k_exec_hi == acc.k_burst

    k_req_lo, k_exec_lo = decode_prog_adapt(-100.0, acc)
    assert k_req_lo == 0 and k_exec_lo == 0


# ---------------------------------------------------------------------------
# Invariant 3: Static AST Audit (Zero pickle/torch.save & Zero-Byte Transfer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel_path", ["ulla/ast_vm.py", "ulla/m2_v6_core.py", "ulla/m2_v6_meta_evolver.py"])
def test_zero_pickle_and_zero_byte_transfer_ast_audit(rel_path: str) -> None:
    """Verify zero pickle/torch.save/torch.load and zero benchmark/env/app imports."""
    src_path = REPO_ROOT / rel_path
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    forbidden_modules = {
        "pickle",
        "cPickle",
        "dill",
        "cloudpickle",
        "shelve",
        "marshal",
        "app",
        "envs.continuous_physics_adapter",
        "ulla.benchmark.tasks",
        "ulla.benchmark",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                assert name not in forbidden_modules, f"Forbidden import {name!r} in {rel_path}"
                assert not name.startswith("app."), f"Forbidden app import {name!r} in {rel_path}"
                assert not name.startswith("envs."), f"Forbidden env import {name!r} in {rel_path}"
                assert not name.startswith("ulla.benchmark"), f"Forbidden benchmark import {name!r} in {rel_path}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in forbidden_modules, f"Forbidden import-from {mod!r} in {rel_path}"
            assert not mod.startswith("app."), f"Forbidden app import-from {mod!r} in {rel_path}"
            assert not mod.startswith("envs."), f"Forbidden env import-from {mod!r} in {rel_path}"
            assert not mod.startswith("ulla.benchmark"), f"Forbidden benchmark import-from {mod!r} in {rel_path}"
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                assert node.attr not in {"save", "load"}, (
                    f"Forbidden torch.{node.attr} usage in {rel_path}"
                )


# ---------------------------------------------------------------------------
# Invariant 4: GenomeStateV6 JSON Round-Trip Exact Equality
# ---------------------------------------------------------------------------


def test_genome_state_v6_json_roundtrip(tmp_path: Path) -> None:
    """GenomeStateV6 must survive to_json/from_json and save_json/load_json identically."""
    rng = random.Random(777)
    genomes = [make_neutral_g0(k_burst=8), _random_genome(rng, max_depth=4)]

    for idx, g in enumerate(genomes):
        raw = g.to_json()
        g_mem = GenomeStateV6.from_json(raw)
        assert g_mem == g
        assert g_mem.sha256() == g.sha256()

        out_file = tmp_path / f"genome_{idx}.json"
        g.save_json(out_file)
        g_disk = GenomeStateV6.load_json(out_file)
        assert g_disk == g
        assert g_disk.sha256() == g.sha256()

        # Compiled bytecode outputs also match identically
        c1 = g.compile_all()
        c2 = g_disk.compile_all()
        for head in HEAD_NAMES:
            if head == "prog_update":
                ref = torch.tensor([0.3, -0.7, 1.2], dtype=torch.float64)
                env_t = {
                    "g_norm": ref,
                    "m_norm": ref * 0.5,
                    "align": ref * ref * 0.5,
                    "belief_norm": ref * 0.8,
                    "z_surp": 0.25,
                    "b_fill": 0.6,
                }
                assert torch.equal(c1[head].eval_tensor(env_t, ref), c2[head].eval_tensor(env_t, ref))
            else:
                env_s = {name: 0.1 * (i + 1) for i, name in enumerate(HEAD_TERMINALS[head])}
                assert c1[head].eval_scalar(env_s) == c2[head].eval_scalar(env_s)


# ---------------------------------------------------------------------------
# Invariant 5: Sign-Symmetry & Constant-Folding / Bytecode VM Invariance
# ---------------------------------------------------------------------------


def test_constant_folding_and_bytecode_vm_equivalence() -> None:
    """simplify_ast and CompiledAST must preserve exact scalar and tensor semantics."""
    rng = random.Random(314159)
    terminals = CONTROL_TERMINALS

    # Explicit algebraic-identity stress tree
    x = ASTNode.var("r_loss")
    y = ASTNode.var("d_loss")
    identity_trees = [
        ASTNode.binary("ADD", x, ASTNode.const(0.0)),
        ASTNode.binary("SUB", x, ASTNode.const(0.0)),
        ASTNode.binary("SUB", x, x),
        ASTNode.binary("MUL", x, ASTNode.const(1.0)),
        ASTNode.binary("MUL", x, ASTNode.const(0.0)),
        ASTNode.unary("NEG", ASTNode.unary("NEG", x)),
        ASTNode.unary("ABS", ASTNode.unary("ABS", y)),
        ASTNode.binary("MAX", x, x),
        ASTNode.binary("MIN", y, y),
        ASTNode.binary(
            "ADD",
            ASTNode.binary("MUL", ASTNode.const(2.0), ASTNode.const(3.0)),
            ASTNode.unary("NEG", ASTNode.const(1.5)),
        ),
    ]
    random_trees = [random_ast(terminals, rng, max_depth=4) for _ in range(50)]

    env_s = {name: rng.uniform(-2.0, 2.0) for name in terminals}
    ref = torch.tensor([-1.5, -0.2, 0.0, 0.4, 2.1], dtype=torch.float64)
    env_t = {name: ref * (0.2 * (i + 1) - 0.7) for i, name in enumerate(terminals)}

    for tree in identity_trees + random_trees:
        simp = simplify_ast(tree)
        comp = CompiledAST(tree, terminals, fold_constants=True)
        comp_nofold = CompiledAST(tree, terminals, fold_constants=False)

        v_direct = tree.eval_scalar(env_s)
        v_simp = simp.eval_scalar(env_s)
        v_vm = comp.eval_scalar(env_s)
        v_vm_nofold = comp_nofold.eval_scalar(env_s)

        assert math.isclose(v_direct, v_simp, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(v_direct, v_vm, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(v_direct, v_vm_nofold, rel_tol=1e-11, abs_tol=1e-11)

        t_direct = tree.eval_tensor(env_t, ref)
        t_simp = simp.eval_tensor(env_t, ref)
        t_vm = comp.eval_tensor(env_t, ref)
        assert torch.allclose(t_direct, t_simp, rtol=1e-11, atol=1e-11)
        assert torch.allclose(t_direct, t_vm, rtol=1e-11, atol=1e-11)

    # Constant subtree actually folds to a single CONST node
    const_expr = ASTNode.binary("ADD", ASTNode.const(2.0), ASTNode.binary("MUL", ASTNode.const(3.0), ASTNode.const(4.0)))
    folded = simplify_ast(const_expr)
    assert folded == ASTNode.const(14.0)


def test_grad_moments_and_odd_prog_update_sign_symmetry() -> None:
    """compute_normalized_grad_moments and odd prog_update ASTs must preserve sign symmetry."""
    gen = torch.Generator().manual_seed(2026)
    g = torch.randn((6, 6), generator=gen, dtype=torch.float64)
    m = torch.randn((6, 6), generator=gen, dtype=torch.float64) * 0.5
    v = torch.rand((6, 6), generator=gen, dtype=torch.float64) + 1e-3
    s = torch.rand((6, 6), generator=gen, dtype=torch.float64) + 1e-3

    pos = compute_normalized_grad_moments(g, m, v, s, t=5)
    neg = compute_normalized_grad_moments(-g, -m, v, s, t=5)

    assert torch.max(torch.abs(pos.g_norm + neg.g_norm)).item() < 1e-12
    assert torch.max(torch.abs(pos.m_norm + neg.m_norm)).item() < 1e-12
    assert torch.max(torch.abs(pos.belief_norm + neg.belief_norm)).item() < 1e-12
    assert torch.max(torch.abs(pos.align - neg.align)).item() < 1e-12

    odd_asts = [
        ASTNode.var("g_norm"),
        ASTNode.binary("ADD", ASTNode.var("g_norm"), ASTNode.var("m_norm")),
        ASTNode.binary("ADD", ASTNode.var("g_norm"), ASTNode.unary("TANH", ASTNode.var("m_norm"))),
        ASTNode.binary("ADD", ASTNode.var("g_norm"), ASTNode.var("belief_norm")),
    ]
    for prog in odd_asts:
        comp = CompiledAST(prog, UPDATE_TERMINALS)
        out_pos = comp.eval_tensor(
            {
                "g_norm": pos.g_norm,
                "m_norm": pos.m_norm,
                "align": pos.align,
                "belief_norm": pos.belief_norm,
                "z_surp": 0.3,
                "b_fill": 0.7,
            },
            ref_tensor=g,
        )
        out_neg = comp.eval_tensor(
            {
                "g_norm": neg.g_norm,
                "m_norm": neg.m_norm,
                "align": neg.align,
                "belief_norm": neg.belief_norm,
                "z_surp": 0.3,
                "b_fill": 0.7,
            },
            ref_tensor=g,
        )
        assert torch.max(torch.abs(out_pos + out_neg)).item() < 1e-12


def test_module_library_three_stage_lifecycle() -> None:
    """Verify PROBATIONARY -> ACTIVE -> ARCHIVED transitions and k_max eviction."""
    lib = ModuleLibrary(k_max=2, promote_wins=2)
    net = nn.Linear(4, 2)
    retain_pos = CompiledAST(ASTNode.var("mod_win_rate"), RETAIN_TERMINALS)
    retain_neg = CompiledAST(ASTNode.const(-1.0), RETAIN_TERMINALS)

    m0 = lib.add_probationary(net, step=1, compiled_retain=retain_pos, z_surp=0.0, b_fill=0.5)
    assert m0.stage == ModuleStage.PROBATIONARY

    lib.record_eval(m0, mod_r_loss=0.5, won=True, step=2)
    assert m0.stage == ModuleStage.PROBATIONARY
    lib.record_eval(m0, mod_r_loss=0.4, won=True, step=3)
    assert m0.stage == ModuleStage.ACTIVE

    # After >= 3 evals with negative prog_retain score, ACTIVE -> ARCHIVED
    lib.record_eval(m0, mod_r_loss=1.2, won=False, step=4)
    lib.maintain_lifecycle(step=5, compiled_retain=retain_neg, z_surp=0.0, b_fill=0.5)
    assert m0.stage == ModuleStage.ARCHIVED

    # Adding beyond k_max=2 evicts lowest retention module
    lib.add_probationary(net, step=6, compiled_retain=retain_pos, z_surp=0.0, b_fill=0.5)
    lib.add_probationary(net, step=7, compiled_retain=retain_pos, z_surp=0.0, b_fill=0.5)
    assert len(lib) == 2


# ---------------------------------------------------------------------------
# M2 v6.1 Pre-Registered Invariant Tests (4 tests)
# ---------------------------------------------------------------------------


def test_symbolic_optimizer_odd_symmetry_and_trust_region_bound() -> None:
    """SymbolicASTOptimizer must enforce exact odd symmetry and RMS/elementwise bounds."""
    # Deliberately non-odd and explosive AST: (1.5 + align) + 50.0 * g_norm
    non_odd_ast = ASTNode.binary(
        "ADD",
        ASTNode.binary("ADD", ASTNode.const(1.5), ASTNode.var("align")),
        ASTNode.binary("MUL", ASTNode.const(50.0), ASTNode.var("g_norm")),
    )
    comp = CompiledAST(non_odd_ast, UPDATE_TERMINALS, fold_constants=True)

    lr = 0.05
    max_step_scale = 2.0
    max_elem_step = 4.0

    p_pos = nn.Parameter(torch.zeros((8, 8), dtype=torch.float64))
    p_neg = nn.Parameter(torch.zeros((8, 8), dtype=torch.float64))
    opt_pos = SymbolicASTOptimizer(
        [p_pos], comp, lr=lr, max_step_scale=max_step_scale, max_elem_step=max_elem_step
    )
    opt_neg = SymbolicASTOptimizer(
        [p_neg], comp, lr=lr, max_step_scale=max_step_scale, max_elem_step=max_elem_step
    )

    gen = torch.Generator().manual_seed(20260607)
    for _ in range(5):
        g = torch.randn((8, 8), generator=gen, dtype=torch.float64) * 3.0
        p_pos_before = p_pos.data.clone()
        p_neg_before = p_neg.data.clone()

        p_pos.grad = g.clone()
        p_neg.grad = (-g).clone()
        opt_pos.step(z_surp=0.4, b_fill=0.7)
        opt_neg.step(z_surp=0.4, b_fill=0.7)

        delta_pos = (p_pos_before - p_pos.data) / lr
        delta_neg = (p_neg_before - p_neg.data) / lr

        # Exact odd symmetry: step(+g) == -step(-g)
        assert float(torch.max(torch.abs(delta_pos + delta_neg)).item()) < 1e-12
        # Elementwise trust region
        assert float(torch.max(torch.abs(delta_pos)).item()) <= max_elem_step + 1e-12
        # RMS trust region
        s_rms = float(torch.sqrt(torch.mean(delta_pos * delta_pos)).item())
        assert s_rms <= max_elem_step + 1e-12

    # Purely even AST (CONST + align) must cancel to exactly zero under odd projection
    even_ast = ASTNode.binary("ADD", ASTNode.const(2.5), ASTNode.var("align"))
    p_even = nn.Parameter(torch.zeros((4, 4), dtype=torch.float64))
    opt_even = SymbolicASTOptimizer([p_even], CompiledAST(even_ast, UPDATE_TERMINALS), lr=0.1)
    p_even.grad = torch.ones((4, 4), dtype=torch.float64)
    opt_even.step(z_surp=1.0, b_fill=0.5)
    assert float(torch.max(torch.abs(p_even.data)).item()) == 0.0


def test_belief_norm_bounded_under_constant_gradient() -> None:
    """belief_norm must remain bounded and scale-invariant even when g is constant (s_hat -> 0)."""
    g_base = torch.tensor([[1.0, -2.0, 0.5, -0.25]], dtype=torch.float64)
    results = []
    for scale in (1e-3, 1.0, 1e3):
        g = g_base * scale
        m = torch.zeros_like(g)
        v = torch.zeros_like(g)
        s = torch.zeros_like(g)
        last = None
        for t in range(1, 35):
            last = compute_normalized_grad_moments(g, m, v, s, t=t)
            m, v, s = last.m_new, last.v_new, last.s_new
        assert last is not None
        assert torch.all(torch.isfinite(last.belief_norm))
        # Upper bound is 1 / sqrt(0.1) ~= 3.1623
        assert float(torch.max(torch.abs(last.belief_norm)).item()) <= (1.0 / math.sqrt(0.1)) + 1e-4
        results.append(last.belief_norm)

    # Scale invariance across 6 orders of magnitude (within eps/denom_s tolerance)
    assert float(torch.max(torch.abs(results[0] - results[1])).item()) < 5e-4
    assert float(torch.max(torch.abs(results[1] - results[2])).item()) < 1e-6


def test_route_library_resets_stale_first_moment_on_adoption() -> None:
    """Adopting a library module must zero stale 1st moment (m) and residual variance (s) while keeping v."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.0)

    k_burst = ComputeAccountant(rate=4.0, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0).k_burst
    g0 = make_neutral_g0(k_burst=k_burst)
    genome = GenomeStateV6(
        prog_adapt=g0.prog_adapt,
        prog_route=ASTNode.const(1.0),
        prog_consolidate=ASTNode.const(-1.0),
        prog_reset=ASTNode.const(-1.0),
        prog_replay=ASTNode.const(-1.0),
        prog_score=ASTNode.const(1.0),
        prog_retain=ASTNode.const(1.0),
        prog_update=g0.prog_update,
        version="v6",
    )
    cfg = EngineConfig(rate=4.0, library_enabled=True, lr=1e-2)
    engine = M2V6Engine(model, genome, config=cfg)

    # Store a known-good module (target weights = 1.0) in library
    good_model = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        good_model.weight.fill_(1.0)
    engine.library.add_probationary(
        good_model,
        step=0,
        compiled_retain=engine.compiled["prog_retain"],
        z_surp=0.0,
        b_fill=0.5,
    )

    # Run one gradient step so optimizer has non-zero m, v, s
    x = torch.ones((4, 4), dtype=torch.float32)
    y = x @ good_model.weight.detach().T
    loss_fn = nn.MSELoss()
    pred = model(x)
    loss = loss_fn(pred, y)
    engine.optimizer.zero_grad()
    loss.backward()
    engine.optimizer.step()

    pid = id(model.weight)
    st_before = engine.optimizer._state[pid]
    assert float(torch.max(torch.abs(st_before.m)).item()) > 0.0
    v_before = st_before.v.clone()
    assert float(torch.max(torch.abs(v_before)).item()) > 0.0

    # Trigger _route_library directly with sufficient budget
    engine.accountant.begin_step()
    ctrl_env = {"r_loss": 1.0, "z_surp": 2.0, "b_fill": engine.accountant.b_fill}
    current_loss = float(loss_fn(model(x), y).item())
    adopted = engine._route_library(x, y, loss_fn, current_loss=current_loss, ctrl_env=ctrl_env)

    assert adopted is True
    st_after = engine.optimizer._state[pid]
    assert float(torch.max(torch.abs(st_after.m)).item()) == 0.0
    assert float(torch.max(torch.abs(st_after.s)).item()) == 0.0
    assert torch.equal(st_after.v, v_before)


def test_meta_evolver_revisits_has_plan_and_zero_divergence_smoke() -> None:
    """Verify 4-tier route_adopt_rate BD cell, parent priority, has_plan excitation, and smoke evolution."""
    # 1. compute_bd_cell separates write-only (bd_lib=1) from route-active (bd_lib>=2)
    assert compute_bd_cell(0.0, 0.5, 0.0, route_adopt_rate=0.0)[0] == 0
    assert compute_bd_cell(0.2, 0.5, 0.0, route_adopt_rate=0.0)[0] == 1
    assert compute_bd_cell(0.2, 0.5, 0.0, route_adopt_rate=0.05)[0] == 2
    assert compute_bd_cell(0.2, 0.5, 0.0, route_adopt_rate=0.20)[0] == 3

    # 2. MapElites3D.select_parent prioritizes bd_lib >= 2
    archive = MapElites3D()
    g0 = make_neutral_g0(k_burst=8)
    for bd_lib, tag in ((0, "idle"), (1, "write_only"), (2, "route_active")):
        m = EvalMetrics(
            fitness=1.0,
            raw_geom_ratio=1.0,
            loss_s1=1.0,
            loss_s2=1.0,
            lib_usage=0.0 if bd_lib == 0 else 0.1,
            util=0.7,
            burst_rate=0.1,
            bd_cell=(bd_lib, 1, 1),
            total_nodes=10,
            nan_inf_count=0,
            budget_overshoot=0,
            route_adopt_rate=0.05 if bd_lib == 2 else 0.0,
        )
        g_tagged = GenomeStateV6(
            prog_adapt=g0.prog_adapt,
            prog_route=g0.prog_route,
            prog_consolidate=g0.prog_consolidate,
            prog_reset=g0.prog_reset,
            prog_replay=g0.prog_replay,
            prog_score=g0.prog_score,
            prog_retain=g0.prog_retain,
            prog_update=g0.prog_update,
            metadata={"tag": tag},
        )
        archive.try_insert(g_tagged, m, stage=1, eval_id=bd_lib)

    rng = random.Random(42)
    picks = [archive.select_parent(rng).genome.metadata["tag"] for _ in range(200)]
    assert picks.count("route_active") > picks.count("write_only")

    # 3. has_plan excitation affects evaluation when prog_adapt reads has_plan
    # prog_adapt = -4.0 + 8.0 * has_plan: idle (k_req=0) when has_plan=0, active when has_plan=1
    g_plan = GenomeStateV6(
        prog_adapt=ASTNode.binary(
            "ADD",
            ASTNode.const(-4.0),
            ASTNode.binary("MUL", ASTNode.const(8.0), ASTNode.var("has_plan")),
        ),
        prog_route=g0.prog_route,
        prog_consolidate=g0.prog_consolidate,
        prog_reset=g0.prog_reset,
        prog_replay=g0.prog_replay,
        prog_score=g0.prog_score,
        prog_retain=g0.prog_retain,
        prog_update=g0.prog_update,
    )
    m_plan = evaluate_genome_on_meta_tasks(g_plan, [101, 102], [201, 202], horizon=32)
    # Half episodes have has_plan=False (util=0.25) and half have has_plan=True (util~1.0)
    assert 0.35 < m_plan.util < 0.90
    assert m_plan.budget_overshoot == 0

    # 4. Ultra-small smoke evolution completes cleanly with zero budget overshoot
    res = run_meta_evolution(MetaEvolverConfig(evo_seed=0, budget_scale=0.05, workers=1))
    assert res.budget_overshoot_total == 0
    assert math.isfinite(res.best_meta_val_metrics.fitness)
    assert res.archive_occupied >= 1


# ---------------------------------------------------------------------------
# M2 v6.2 Pre-Registered Invariant Tests (4 tests)
# ---------------------------------------------------------------------------


def test_v6_2_default_max_step_scale_is_1_and_blocks_lr_inflation() -> None:
    """Default max_step_scale must be 1.0 and cap rms(step_dir) <= rms(g_norm)."""
    assert EngineConfig().max_step_scale == 1.0

    inflating_ast = ASTNode.binary(
        "ADD",
        ASTNode.binary("MUL", ASTNode.const(10.0), ASTNode.var("g_norm")),
        ASTNode.binary("MUL", ASTNode.const(5.0), ASTNode.var("m_norm")),
    )
    comp = CompiledAST(inflating_ast, UPDATE_TERMINALS, fold_constants=True)
    lr = 0.02
    p = nn.Parameter(torch.zeros((8, 8), dtype=torch.float64))
    opt = SymbolicASTOptimizer([p], comp, lr=lr)
    assert opt.max_step_scale == 1.0

    # Mirror moment tracking to verify strict rms(step_dir) <= 1.0 * rms(g_norm)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    s = torch.zeros_like(p)
    gen = torch.Generator().manual_seed(20261224)
    for t in range(1, 8):
        g = torch.randn((8, 8), generator=gen, dtype=torch.float64) * (0.5 + 0.3 * t)
        moments = compute_normalized_grad_moments(g, m, v, s, t=t, beta1=opt.beta1, beta2=opt.beta2, eps=opt.eps)
        m, v, s = moments.m_new, moments.v_new, moments.s_new
        g_rms = float(torch.sqrt(torch.mean(moments.g_norm * moments.g_norm) + 1e-12).item())

        p_before = p.data.clone()
        p.grad = g.clone()
        opt.step(z_surp=0.5, b_fill=0.5)
        step_dir = (p_before - p.data) / lr
        s_rms = float(torch.sqrt(torch.mean(step_dir * step_dir) + 1e-12).item())
        assert s_rms <= g_rms + 1e-9, f"LR inflation leak at t={t}: s_rms={s_rms} > g_rms={g_rms}"


def test_v6_2_decode_prog_adapt_centered_banking_and_bursting() -> None:
    """Centered decode_prog_adapt maps 0->1, negative->0 (bank), positive->burst (>=2)."""
    acc = ComputeAccountant(rate=4.0, c_fwd=1.0, c_bwd=2.0, b_max_mult=6.0)
    for _ in range(6):
        acc.begin_step()
    assert acc.k_burst == 8

    g0 = make_neutral_g0(k_burst=acc.k_burst)
    assert g0.prog_adapt == ASTNode.const(0.0)

    k_req_0, k_exec_0 = decode_prog_adapt(0.0, acc)
    assert k_req_0 == 1 and k_exec_0 == 1

    k_req_neg, k_exec_neg = decode_prog_adapt(-1.0, acc)
    assert k_req_neg == 0 and k_exec_neg == 0

    k_req_pos, k_exec_pos = decode_prog_adapt(1.0, acc)
    assert k_req_pos >= 2 and k_exec_pos >= 2

    # Edge case: k_burst <= 1
    acc_small = ComputeAccountant(rate=3.0, c_fwd=1.0, c_bwd=2.0, b_max_mult=1.0)
    acc_small.begin_step()
    assert acc_small.k_burst == 1
    assert decode_prog_adapt(0.0, acc_small) == (1, 1)
    assert decode_prog_adapt(-0.5, acc_small) == (0, 0)


def test_v6_2_consolidation_charges_compute_accountant() -> None:
    """Library consolidation must deduct c_consolidate tokens and skip when unaffordable."""
    assert EngineConfig().c_consolidate == 1.0

    g0 = make_neutral_g0(k_burst=8)
    g_cons = GenomeStateV6(
        prog_adapt=ASTNode.const(-10.0),
        prog_route=ASTNode.const(-10.0),
        prog_consolidate=ASTNode.const(4.0),
        prog_reset=ASTNode.const(-10.0),
        prog_replay=ASTNode.const(-10.0),
        prog_score=g0.prog_score,
        prog_retain=g0.prog_retain,
        prog_update=g0.prog_update,
    )
    loss_fn = nn.MSELoss()
    x = torch.ones((2, 4), dtype=torch.float32)
    y = torch.zeros((2, 2), dtype=torch.float32)

    # Affordable consolidation: 1.0 (fwd) + 1.0 (consolidate) = 2.0 spent
    model_ok = nn.Linear(4, 2)
    eng_ok = M2V6Engine(
        model_ok,
        g_cons,
        config=EngineConfig(rate=4.0, c_fwd=1.0, c_bwd=2.0, c_consolidate=1.0, library_enabled=True),
    )
    tel_ok = eng_ok.step(x, y, loss_fn)
    assert tel_ok.consolidated is True
    assert len(eng_ok.library) == 1
    assert math.isclose(eng_ok.accountant.total_spent, 2.0, abs_tol=1e-12)
    eng_ok.accountant.assert_invariant()

    # Unaffordable consolidation: c_consolidate=10.0 exceeds remaining tokens (3.0)
    model_skip = nn.Linear(4, 2)
    eng_skip = M2V6Engine(
        model_skip,
        g_cons,
        config=EngineConfig(rate=4.0, c_fwd=1.0, c_bwd=2.0, c_consolidate=10.0, library_enabled=True),
    )
    tel_skip = eng_skip.step(x, y, loss_fn)
    assert tel_skip.consolidated is False
    assert len(eng_skip.library) == 0
    assert math.isclose(eng_skip.accountant.total_spent, 1.0, abs_tol=1e-12)
    eng_skip.accountant.assert_invariant()


def test_v6_2_multi_lr_meta_eval_and_partial_head_init() -> None:
    """Verify v6.2 MetaEvolverConfig defaults, partial-head stratified init, and multi-LR meta eval."""
    cfg = MetaEvolverConfig()
    assert math.isclose(cfg.lr, 2e-2, abs_tol=1e-12)
    assert cfg.low_fi_horizon == 44

    # Partial-head stratified initialization: first third mutates 2..3 heads, rest mutates all active heads
    g0 = make_neutral_g0(k_burst=8)
    active_7 = (
        "prog_adapt",
        "prog_route",
        "prog_consolidate",
        "prog_reset",
        "prog_replay",
        "prog_score",
        "prog_retain",
    )
    n_init = 12
    pop = stratified_init_genomes(n_init, g0, active_7, random.Random(20261224))
    assert len(pop) == n_init
    base_heads = g0.head_map()
    partial_cutoff = max(2, n_init // 3)

    partial_unchanged_seen = False
    for idx in range(1, partial_cutoff + 1):
        h_map = pop[idx].head_map()
        changed = sum(1 for h in active_7 if h_map[h] != base_heads[h])
        assert changed <= 3
        if changed < len(active_7):
            partial_unchanged_seen = True
    assert partial_unchanged_seen is True

    # Multi-LR evaluation across 3 episodes (lr_mult = 1.0, 0.5, 1.5)
    metrics = evaluate_genome_on_meta_tasks(g0, [11, 12, 13], [21, 22, 23], horizon=24, lr=2e-2)
    assert metrics.budget_overshoot == 0
    assert metrics.nan_inf_count == 0
    assert math.isfinite(metrics.fitness)
