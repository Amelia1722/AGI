"""Unit and smoke tests for ULLA core package and 3-axis benchmark suite."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from ulla.benchmark.models import BPFrozenWrapper, RSB6Model
from ulla.benchmark.run_3axis import ARMS, _build_backbone, main as run_3axis_main
from ulla.core import (
    KolenPollackLinear,
    SeparatedEligibilityTrace,
    ULLAConfig,
    VariationalMDLRegularizer,
)
from ulla.curvature import (
    BlockKFACMemoryCurvature,
    CurvatureConfig,
    block_mdl_prune_indices,
    compute_true_fisher_output_blocks,
    prune_linear_pair_blocks,
    zero_contribution_grow_pair,
)
from ulla.gate import GateConfig, SurpriseChangePointGate
from ulla.serialization import (
    load_module_checkpoint,
    load_ulla_checkpoint,
    save_module_checkpoint,
    verify_checkpoint_integrity,
)


def test_kp_symmetrization_convergence_and_device_agnostic() -> None:
    torch.manual_seed(42)
    layer = KolenPollackLinear(64, 32, bias=True)
    initial_diff = layer.symmetry_l2_diff()
    initial_cos = layer.symmetry_cosine()

    x = torch.randn(16, 64)
    for _ in range(40):
        _ = layer(x)
        err = torch.randn(16, 32)
        info = layer.kp_step(
            post_error=err,
            lr=0.1,
            weight_decay=0.5,
            use_trace=False,
        )
        assert info["weight_finite"] == 1.0
        assert info["feedback_finite"] == 1.0

    final_diff = layer.symmetry_l2_diff()
    final_cos = layer.symmetry_cosine()
    assert final_diff < initial_diff * 0.25
    assert final_cos > initial_cos
    assert final_cos > 0.90

    if torch.cuda.is_available():
        gpu_layer = KolenPollackLinear(32, 16, bias=True).cuda()
        gx = torch.randn(8, 32, device="cuda")
        _ = gpu_layer(gx)
        g_err = torch.randn(8, 16, device="cuda")
        g_info = gpu_layer.kp_step(post_error=g_err, lr=0.05, weight_decay=0.5)
        assert g_info["weight_finite"] == 1.0
        assert gpu_layer.weight.device.type == "cuda"


def test_variational_mdl_and_separated_eligibility_trace() -> None:
    torch.manual_seed(7)
    mdl = VariationalMDLRegularizer(beta=1e-3, prior_std=0.5, posterior_std=0.05)
    w = torch.randn(16, 32)
    dl = mdl.description_length(w)
    pen = mdl.penalty(w)
    g = mdl.grad(w)
    assert torch.isfinite(dl) and dl.item() > 0.0
    assert torch.isfinite(pen) and pen.item() > 0.0
    assert g.shape == w.shape and torch.isfinite(g).all()
    # Gradient should align with weight sign (shrinkage toward zero)
    assert (g * w).sum().item() > 0.0

    trace = SeparatedEligibilityTrace(decay_fast=0.4, decay_slow=0.9, slow_mix=0.3)
    g1 = torch.ones(4, 4)
    t1 = trace.update(g1)
    assert torch.isfinite(t1).all()
    # After initial unit impulse and several zero steps, slow trace retains more energy than fast trace
    for _ in range(10):
        _ = trace.update(torch.zeros(4, 4))
    assert trace.fast_trace is not None and trace.slow_trace is not None
    assert trace.slow_trace.abs().mean().item() > trace.fast_trace.abs().mean().item()


def test_zero_contribution_growth_pair_and_rsb6_error_le_1e6() -> None:
    torch.manual_seed(123)
    gen = torch.Generator().manual_seed(123)
    l1 = KolenPollackLinear(64, 192, bias=True)
    l2 = KolenPollackLinear(192, 64, bias=True)
    x = torch.randn(16, 64)

    with torch.no_grad():
        y_before = l2(torch.nn.functional.gelu(l1(x)))
        l1_g, l2_g = zero_contribution_grow_pair(l1, l2, add_width=32, max_width=256, generator=gen)
        assert l1_g.out_features == 224
        assert l2_g.in_features == 224
        y_after = l2_g(torch.nn.functional.gelu(l1_g(x)))
        max_err = (y_after - y_before).abs().max().item()
        assert max_err <= 1e-6

    # Full RSB-6 dynamic model growth from d0=192 -> 224 -> 256
    model = RSB6Model(in_dim=64, num_classes=16, d_model=256, block_width=192, min_width=64, max_width=256)
    model.eval()
    with torch.no_grad():
        logits_before = model(x)
        grew = model.blocks[0].grow_blocks(add_blocks=1, generator=gen)
        assert grew is True
        assert model.blocks[0].block_width == 224
        logits_after = model(x)
        model_err = (logits_after - logits_before).abs().max().item()
        assert model_err <= 1e-6


def test_true_fisher_block_mdl_pruning() -> None:
    torch.manual_seed(99)
    gen = torch.Generator().manual_seed(99)
    # Test true Fisher output block scoring
    logits = torch.randn(32, 64)
    pre_act = torch.randn(32, 64)
    weight = torch.randn(64, 64)
    # Zero out second block [32:64] so its Fisher score is zero
    weight[32:64].zero_()
    scores = compute_true_fisher_output_blocks(logits, pre_act, weight, block_size=32, num_samples=4, generator=gen)
    assert scores.shape == (2,)
    assert scores[1].item() == 0.0
    assert scores[0].item() > 0.0

    # Prune zeroed hidden block from a pair
    l1 = KolenPollackLinear(64, 128, bias=True)
    l2 = KolenPollackLinear(128, 64, bias=True)
    with torch.no_grad():
        l1.weight.data[64:96].zero_()
        l2.weight.data[:, 64:96].zero_()

    block_scores = torch.tensor([1.5, 1.2, 0.0, 0.9])
    prune_idx = block_mdl_prune_indices(block_scores, block_size=32, mdl_threshold=1e-2, min_blocks=2)
    assert prune_idx == [2]

    l1_p, l2_p = prune_linear_pair_blocks(l1, l2, prune_blocks=prune_idx, block_size=32)
    assert l1_p.out_features == 96
    assert l2_p.in_features == 96

    # Test RSBBlock pruning respects min_width=64
    model = RSB6Model(in_dim=64, num_classes=16, d_model=256, block_width=128, min_width=64, max_width=256)
    with torch.no_grad():
        # Zero out first block of block 0 so it gets selected for pruning
        unit = model.blocks[0].block_size * model.blocks[0].mlp_mult
        model.blocks[0].fc1.weight.data[:unit].zero_()
        n_pruned = model.blocks[0].prune_blocks(mdl_threshold=1e-2, max_prune_blocks=1)
        assert n_pruned == 1
        assert model.blocks[0].block_width == 96


def test_block_kfac_memory_curvature_synthesis() -> None:
    torch.manual_seed(11)
    curv = BlockKFACMemoryCurvature(CurvatureConfig(block_size=32, damping=1e-2, memory_weight=0.5))
    w = torch.randn(64, 64)
    for _ in range(5):
        a = torch.randn(16, 64)
        g = torch.randn(16, 64)
        curv.update(a, g)

    raw_grad = torch.randn(64, 64)
    pre_grad = curv.precondition_grad(raw_grad)
    assert pre_grad.shape == raw_grad.shape
    assert torch.isfinite(pre_grad).all()

    curv.consolidate_memory(w)
    assert curv.consolidations == 1

    w_moved = w + 0.5 * torch.randn_like(w)
    pen_grad = curv.memory_penalty_grad(w_moved)
    assert pen_grad.shape == w.shape
    assert torch.isfinite(pen_grad).all()
    # Memory penalty gradient must oppose drift (positive inner product with w_moved - w)
    assert ((w_moved - w) * pen_grad).sum().item() > 0.0


def test_surprise_change_point_gate() -> None:
    gate = SurpriseChangePointGate(
        GateConfig(warmup_steps=8, z_threshold=2.5, cusum_threshold=3.5, cooldown_steps=5)
    )
    # Stationary regime: no change points should fire
    for i in range(25):
        out = gate.observe(1.0 + 0.05 * ((i % 3) - 1))
        assert out.change_point is False
        assert out.consolidate_memory is False

    # Inject abrupt upward surprise shift
    detected = False
    for _ in range(6):
        out = gate.observe(4.5)
        if out.change_point and out.consolidate_memory:
            detected = True
            break
    assert detected is True
    assert gate.change_points_detected >= 1

    # Non-finite input must be safely guarded with plasticity_scale == 0.0
    nan_out = gate.observe(float("nan"))
    assert nan_out.plasticity_scale == 0.0
    assert nan_out.change_point is False


def test_rsb6_numerical_stability_and_param_budget() -> None:
    torch.manual_seed(42)
    model = RSB6Model(in_dim=64, num_classes=16, d_model=256, block_width=256)
    param_count = model.forward_param_count()
    # Standard RSB-6 parameter count must lie in [1.6M, 2.2M]
    assert 1_600_000 <= param_count <= 2_200_000

    cfg = ULLAConfig(lr=5e-3, weight_decay=1e-2, grad_clip_norm=5.0)
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    gate = SurpriseChangePointGate(GateConfig(warmup_steps=3))

    for step in range(10):
        x = torch.randn(16, 64) * (5.0 if step == 5 else 1.0)
        y = torch.randint(0, 16, (16,))
        info = model.local_step(x, y, cfg=cfg, mdl_reg=mdl_reg, gate=gate, use_curvature=True)
        assert info["finite"] == 1.0
        assert torch.isfinite(torch.tensor(info["loss"]))


def test_safetensors_json_sha256_roundtrip_and_no_pickle(tmp_path: Path) -> None:
    torch.manual_seed(55)
    model_a = RSB6Model(in_dim=64, num_classes=16, d_model=64, block_width=64, num_layers=2)
    ckpt_dir = tmp_path / "ulla_ckpt"
    meta_in = {"tag": "unit-test", "step": 12, "widths": model_a.active_block_widths()}
    payload = save_module_checkpoint(ckpt_dir, model_a, metadata=meta_in)

    assert "weights_sha256" in payload
    assert verify_checkpoint_integrity(ckpt_dir) is True

    model_b = RSB6Model(in_dim=64, num_classes=16, d_model=64, block_width=64, num_layers=2)
    meta_out = load_module_checkpoint(ckpt_dir, model_b, device="cpu", strict=True)
    assert meta_out == meta_in

    for (k1, v1), (k2, v2) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)

    # Corrupt 1 byte in weights.safetensors and verify SHA-256 tamper detection
    weights_file = ckpt_dir / "weights.safetensors"
    raw = bytearray(weights_file.read_bytes())
    raw[-1] ^= 0xFF
    weights_file.write_bytes(bytes(raw))
    assert verify_checkpoint_integrity(ckpt_dir) is False
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_ulla_checkpoint(ckpt_dir, device="cpu", verify_hash=True)

    # Static AST check: zero usage of pickle or torch.save / torch.load inside ulla/
    ulla_root = Path(__file__).resolve().parent.parent / "ulla"
    for py_file in ulla_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pickle", f"Forbidden pickle import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "pickle", f"Forbidden pickle import in {py_file}"
            elif isinstance(node, ast.Attribute):
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "torch"
                    and node.attr in ("save", "load")
                ):
                    pytest.fail(f"Forbidden torch.{node.attr} call in {py_file}")


def test_run_3axis_smoke_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_out"
    rc = run_3axis_main(["--smoke", "--device", "cpu", "--seed", "42", "--output-dir", str(out_dir)])
    assert rc == 0

    res_path = out_dir / "results_3axis.json"
    assert res_path.is_file()
    data = json.loads(res_path.read_text(encoding="utf-8"))

    assert data["mode"] == "smoke"
    assert data["sanity_checks"]["nan_inf_zero"] is True
    assert data["sanity_checks"]["vram_within_limit"] is True

    for axis in ("A1", "B1", "B2", "C1"):
        assert axis in data["axes"]
        for arm in ARMS:
            assert arm in data["axes"][axis]
            arm_res = data["axes"][axis][arm]
            assert arm_res["nan_inf_rate"] == 0.0
            assert arm_res["profiler"]["total_flops"] > 0
            assert arm_res["profiler"]["ms_per_step"] >= 0.0

    # Verify C1 harmonic accuracy and BWT fields exist for all arms including BP-Frozen-Wrapper
    std_budget = _build_backbone("BP-Naive", torch.device("cpu"), seed=42).forward_param_count()
    for arm in ARMS:
        c1 = data["axes"]["C1"][arm]
        assert "h_acc" in c1 and "bwt" in c1
        b1 = data["axes"]["B1"][arm]
        assert "tasks_reached_80pct" in b1
        for axis in ("A1", "B1", "B2", "C1"):
            assert data["axes"][axis][arm]["profiler"]["max_param_count"] <= std_budget


def test_gate_positive_extreme_spike_suppressed_and_ema_guarded() -> None:
    cfg = GateConfig(
        warmup_steps=8,
        z_threshold=2.5,
        cusum_threshold=4.0,
        spike_suppress_z=8.0,
        cooldown_steps=5,
        min_plasticity=0.1,
        boost_plasticity=1.5,
    )
    gate = SurpriseChangePointGate(cfg)
    for i in range(15):
        gate.observe(1.0 + 0.02 * ((i % 3) - 1))

    assert gate.cooldown_remaining == 0
    mean_before = gate.ema_mean
    var_before = gate.ema_var
    cusum_before = gate.cusum
    cp_before = gate.change_points_detected

    # Inject huge positive outlier spike (z >> 8.0) while cooldown_remaining == 0
    spike_out = gate.observe(50.0)
    assert spike_out.z_score >= cfg.spike_suppress_z
    assert spike_out.change_point is False
    assert spike_out.consolidate_memory is False
    assert spike_out.plasticity_scale == pytest.approx(cfg.min_plasticity)
    assert gate.change_points_detected == cp_before
    # EMA statistics and CUSUM must remain uncontaminated
    assert gate.ema_mean == pytest.approx(mean_before)
    assert gate.ema_var == pytest.approx(var_before)
    assert gate.cusum == pytest.approx(cusum_before)


def test_structural_growth_and_pruning_preserve_memory_curvature() -> None:
    torch.manual_seed(77)
    gen = torch.Generator().manual_seed(77)
    model = RSB6Model(
        in_dim=64, num_classes=16, d_model=128, block_width=128, num_layers=2, min_width=64, max_width=192
    )
    blk = model.blocks[0]
    x = torch.randn(16, 64)
    y = torch.randint(0, 16, (16,))

    # Populate curvature and consolidate memory
    model.prepare_ulla_transition(x, y)
    assert blk.curv_fc1.a_mem is not None and blk.curv_fc1.g_mem is not None
    assert blk.curv_fc1.anchor_weight is not None and blk.curv_fc1.consolidations == 1
    assert blk.curv_fc2.a_mem is not None and blk.curv_fc2.g_mem is not None
    assert blk.curv_fc2.anchor_weight is not None and blk.curv_fc2.consolidations == 1

    # Grow block and verify memory curvature + anchors survive with resized shapes
    assert blk.grow_blocks(add_blocks=1, generator=gen) is True
    assert blk.block_width == 160
    assert blk.curv_fc1.a_mem is not None and blk.curv_fc1.g_mem is not None
    assert blk.curv_fc1.anchor_weight is not None
    assert blk.curv_fc1.anchor_weight.shape == blk.fc1.weight.shape
    assert blk.curv_fc1.consolidations == 1
    assert blk.curv_fc2.anchor_weight is not None
    assert blk.curv_fc2.anchor_weight.shape == blk.fc2.weight.shape
    assert blk.curv_fc2.consolidations == 1

    # Perturb weights and verify memory penalty still opposes drift
    w_drift = blk.fc1.weight.data + 0.25 * torch.randn_like(blk.fc1.weight.data)
    pen = blk.curv_fc1.memory_penalty_grad(w_drift)
    assert torch.isfinite(pen).all()
    assert ((w_drift - blk.curv_fc1.anchor_weight) * pen).sum().item() > 0.0

    # Zero out one group so prune_blocks selects it, then verify memory curvature survives pruning
    unit = blk.block_size * blk.mlp_mult
    with torch.no_grad():
        blk.fc1.weight.data[:unit].zero_()
    n_pruned = blk.prune_blocks(mdl_threshold=1e-2, max_prune_blocks=1)
    assert n_pruned == 1
    assert blk.block_width == 128
    assert blk.curv_fc1.a_mem is not None and blk.curv_fc1.g_mem is not None
    assert blk.curv_fc1.anchor_weight is not None
    assert blk.curv_fc1.anchor_weight.shape == blk.fc1.weight.shape
    assert blk.curv_fc1.consolidations == 1
    assert blk.curv_fc2.anchor_weight is not None
    assert blk.curv_fc2.anchor_weight.shape == blk.fc2.weight.shape
    assert blk.curv_fc2.consolidations == 1


def test_bp_ulla_hybrid_transition_aligns_feedback_and_consolidates_memory() -> None:
    torch.manual_seed(33)
    model = RSB6Model(in_dim=64, num_classes=16, d_model=128, block_width=128, num_layers=2)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    x = torch.randn(16, 64)
    y = torch.randint(0, 16, (16,))

    # Standard BP steps only update weight, leaving feedback_weight unaligned and curvature empty
    for _ in range(3):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()

    assert model.head.symmetry_l2_diff() > 1e-3
    assert model.curv_head.a_mem is None
    assert model.blocks[0].curv_fc1.a_mem is None

    # Handoff via prepare_ulla_transition must align feedback_weight and consolidate non-empty curvature
    model.prepare_ulla_transition(x, y)
    assert model.input_proj.symmetry_l2_diff() == pytest.approx(0.0, abs=1e-6)
    assert model.head.symmetry_l2_diff() == pytest.approx(0.0, abs=1e-6)
    assert model.curv_in.consolidations == 1 and model.curv_in.a_mem is not None
    assert model.curv_head.consolidations == 1 and model.curv_head.a_mem is not None
    for blk in model.blocks:
        assert blk.fc1.symmetry_l2_diff() == pytest.approx(0.0, abs=1e-6)
        assert blk.fc2.symmetry_l2_diff() == pytest.approx(0.0, abs=1e-6)
        assert blk.rec_proj.symmetry_l2_diff() == pytest.approx(0.0, abs=1e-6)
        assert blk.curv_fc1.consolidations == 1 and blk.curv_fc1.a_mem is not None
        assert blk.curv_fc2.consolidations == 1 and blk.curv_fc2.a_mem is not None
        assert blk.curv_rec.consolidations == 1 and blk.curv_rec.a_mem is not None


def test_flops_and_param_budget_fairness_across_arms() -> None:
    cpu = torch.device("cpu")
    bp_backbone = _build_backbone("BP-Naive", cpu, seed=42)
    wrapper_backbone = _build_backbone("BP-Frozen-Wrapper", cpu, seed=42)
    wrapper = BPFrozenWrapper(wrapper_backbone)

    # Parameter fairness: wrapper includes adapter and stays within standard d=256 budget
    assert wrapper.forward_param_count() > wrapper_backbone.forward_param_count()
    assert wrapper.forward_param_count() <= bp_backbone.forward_param_count()

    # FLOPs fairness:
    # 1) ULLA curvature overhead is strictly accounted on top of base local step FLOPs
    base_flops = bp_backbone.estimate_step_flops(32, include_update=True, include_ulla_curvature=False)
    ulla_flops = bp_backbone.estimate_step_flops(32, include_update=True, include_ulla_curvature=True)
    assert ulla_flops > base_flops

    # 2) Frozen wrapper does not pay backbone backward FLOPs
    wrapper_flops = wrapper.estimate_step_flops(32, include_update=True)
    unfrozen_flops = wrapper_backbone.estimate_step_flops(32, include_update=True)
    assert wrapper_flops < unfrozen_flops


def test_ema_buffers_guard_nonfinite_inputs() -> None:
    trace = SeparatedEligibilityTrace(decay_fast=0.5, decay_slow=0.9, slow_mix=0.3)
    good = torch.ones(4, 4)
    _ = trace.update(good)
    assert trace.fast_trace is not None and trace.slow_trace is not None
    fast_snap = trace.fast_trace.clone()
    slow_snap = trace.slow_trace.clone()

    bad = torch.full((4, 4), float("nan"))
    out = trace.update(bad)
    assert torch.isfinite(out).all()
    assert torch.equal(trace.fast_trace, fast_snap)
    assert torch.equal(trace.slow_trace, slow_snap)

    curv = BlockKFACMemoryCurvature(CurvatureConfig(block_size=16))
    a = torch.randn(8, 32)
    g = torch.randn(8, 32)
    curv.update(a, g)
    assert curv.a_curr is not None and curv.g_curr is not None
    a_snap = curv.a_curr.clone()
    g_snap = curv.g_curr.clone()

    a_inf = a.clone()
    a_inf[0, 0] = float("inf")
    curv.update(a_inf, g)
    assert torch.equal(curv.a_curr, a_snap)
    assert torch.equal(curv.g_curr, g_snap)


def test_serialization_rejects_path_traversal(tmp_path: Path) -> None:
    model = RSB6Model(in_dim=64, num_classes=16, d_model=64, block_width=64, num_layers=1)
    ckpt_dir = tmp_path / "ckpt_safe"
    save_module_checkpoint(ckpt_dir, model, metadata={"ok": True})

    meta_path = ckpt_dir / "metadata.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["weights_file"] = "../outside.safetensors"
    meta_path.write_text(json.dumps(payload), encoding="utf-8")

    assert verify_checkpoint_integrity(ckpt_dir) is False
    with pytest.raises(ValueError, match="Path traversal"):
        load_ulla_checkpoint(ckpt_dir, device="cpu", verify_hash=True)


def test_kfac_inverse_cache_inv_period_and_resize_invalidation() -> None:
    torch.manual_seed(101)
    curv = BlockKFACMemoryCurvature(
        CurvatureConfig(block_size=16, damping=5e-2, mem_strength=0.15, inv_period=10)
    )
    assert curv.cfg.memory_weight == pytest.approx(0.15)
    assert curv.cfg.inv_period == 10

    grad = torch.randn(32, 32)
    for step in range(1, 12):
        a = torch.randn(8, 32)
        g = torch.randn(8, 32)
        curv.update(a, g)
        pre = curv.precondition_grad(grad)
        assert torch.isfinite(pre).all()
        if step == 1:
            assert curv.inv_recomputations == 1
        elif step < 10:
            assert curv.inv_recomputations == 1
        elif step == 10:
            assert curv.inv_recomputations == 2
        else:
            assert curv.inv_recomputations == 2

    # Consolidation invalidates cache -> next step recomputes
    curv.consolidate_memory(torch.randn(32, 32))
    curv.update(torch.randn(8, 32), torch.randn(8, 32))
    _ = curv.precondition_grad(grad)
    assert curv.inv_recomputations == 3

    # Resize invalidates cache -> next step recomputes with new shape
    curv.resize_for_growth(new_out_dim=48, new_in_dim=32)
    assert curv.g_inv is None and curv.a_inv is None
    curv.update(torch.randn(8, 32), torch.randn(8, 48))
    pre_grown = curv.precondition_grad(torch.randn(48, 32))
    assert pre_grown.shape == (48, 32)
    assert torch.isfinite(pre_grown).all()
    assert curv.inv_recomputations == 4

    # Verify estimate_step_flops distinguishes recompute step vs cached step
    model = RSB6Model(
        in_dim=64,
        num_classes=16,
        d_model=64,
        block_width=64,
        num_layers=1,
        curvature_cfg=CurvatureConfig(block_size=32, damping=5e-2, mem_strength=0.15, inv_period=10),
    )
    cfg = ULLAConfig(lr=5e-3, damping=5e-2, mem_strength=0.15, inv_period=10)
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    x = torch.randn(8, 64)
    y = torch.randint(0, 16, (8,))

    flops_step1 = model.estimate_step_flops(8, include_update=True, include_ulla_curvature=True, cfg=cfg)
    _ = model.local_step(x, y, cfg=cfg, mdl_reg=mdl_reg, use_curvature=True)
    flops_step2_cached = model.estimate_step_flops(
        8, include_update=True, include_ulla_curvature=True, cfg=cfg
    )
    assert flops_step1 > flops_step2_cached


def test_mem_strength_damping_and_transition_lr_boost() -> None:
    torch.manual_seed(202)
    cfg = ULLAConfig(
        lr=5e-3,
        damping=5e-2,
        mem_strength=0.15,
        inv_period=10,
        transition_lr_boost=1.8,
        transition_boost_steps=4,
    )
    model = RSB6Model(
        in_dim=64,
        num_classes=16,
        d_model=64,
        block_width=64,
        num_layers=2,
        curvature_cfg=CurvatureConfig(
            block_size=32, damping=cfg.damping, mem_strength=cfg.mem_strength, inv_period=cfg.inv_period
        ),
    )
    mdl_reg = VariationalMDLRegularizer(beta=1e-4)
    x = torch.randn(16, 64)
    y = torch.randint(0, 16, (16,))

    model.prepare_ulla_transition(x, y, cfg=cfg)
    boosts = []
    for _ in range(6):
        info = model.local_step(x, y, cfg=cfg, mdl_reg=mdl_reg, use_curvature=True)
        assert info["finite"] == 1.0
        assert info["structural_scores_computed"] == 0.0
        boosts.append(info["lr_boost"])

    # Step 0 starts at peak 1.8, decays monotonically over 4 steps, then settles to 1.0
    assert boosts[0] == pytest.approx(1.8)
    assert boosts[0] > boosts[1] > boosts[2] > boosts[3] > 1.0
    assert boosts[4] == pytest.approx(1.0)
    assert boosts[5] == pytest.approx(1.0)
