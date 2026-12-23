"""Gate U-3 tests for `ulla.m3_adapter` (M3 Dual-Isolated CPU-Pinned ULLA Adapter)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from m3_partner.falsification_router import DualLayerFalsificationRouter
from m3_partner.preference_ledger import PreferenceLedger
from ulla.gate import GateConfig
from ulla.m3_adapter import (
    FACT_ALLOWED_TRIGGERS,
    FACT_CHECKPOINT_PREFIX,
    FACT_FEATURE_DIM,
    GOAL_ALLOWED_TRIGGERS,
    GOAL_CHECKPOINT_PREFIX,
    TARGET_STEP_LATENCY_MS,
    AdaptationDomain,
    BranchULLAConfig,
    CrossDomainWriteError,
    FalsificationRouterProtocol,
    IsolatedULLABranch,
    M3AdapterConfig,
    M3IsolationError,
    M3ULLAAdapter,
    PreferenceLedgerProtocol,
    TriggerWhitelistError,
    UpdateTrigger,
    extract_fact_features,
)
from ulla.serialization import METADATA_FILENAME, WEIGHTS_FILENAME, verify_checkpoint_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = REPO_ROOT / "ulla" / "m3_adapter.py"

FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "m3_partner",
        "rsi",
        "core",
        "app",
        "scripts",
        "world_model",
        "m2_hyper_rsi",
        "pickle",
    }
)


def _sample_options(seed_offset: int = 0) -> list[dict[str, float]]:
    """Generate 3 distinct option feature dicts for preference tasks."""
    s = float(seed_offset % 5) * 0.05
    return [
        {
            "simplicity": 1.4 - s,
            "modularity": 0.9,
            "strict_safety": 1.1,
            "performance": 0.1 + s,
            "conciseness": 1.3,
            "exploratory_novelty": -0.8,
        },
        {
            "simplicity": -0.7 + s,
            "modularity": 0.3,
            "strict_safety": -0.2,
            "performance": 1.5,
            "conciseness": -0.6,
            "exploratory_novelty": 1.4 - s,
        },
        {
            "simplicity": 0.2,
            "modularity": 1.4 - s,
            "strict_safety": 0.4 + s,
            "performance": 0.4,
            "conciseness": 0.1,
            "exploratory_novelty": 0.2,
        },
    ]


# 1) Package independence & CPU pinning (VRAM = 0 MiB)
def test_package_independence_and_cpu_pinning() -> None:
    tree = ast.parse(ADAPTER_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    attr_calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            attr_calls.add(f"{node.value.id}.{node.attr}")

    assert imported_roots.isdisjoint(FORBIDDEN_IMPORT_ROOTS), (
        f"Forbidden imports found: {sorted(imported_roots & FORBIDDEN_IMPORT_ROOTS)}"
    )
    assert "torch.save" not in attr_calls
    assert "torch.load" not in attr_calls

    adapter = M3ULLAAdapter()
    for branch in (adapter.u_goal, adapter.u_fact):
        for p in branch.parameters():
            assert p.device.type == "cpu"
        assert branch.to("cpu") is branch
        with pytest.raises(RuntimeError, match="CPU-pinned"):
            branch.cuda()
        with pytest.raises(RuntimeError, match="CPU-pinned"):
            branch.xpu()
        with pytest.raises(RuntimeError, match="CPU-pinned"):
            branch.mps()
        with pytest.raises(RuntimeError, match="CPU-pinned"):
            branch.to("cuda")
        with pytest.raises(RuntimeError, match="CPU-pinned"):
            branch.to("cuda:0")
        with pytest.raises(RuntimeError, match="CPU-pinned"):
            branch.to(torch.device("meta"))

    meta_tensor = torch.empty((2, adapter.cfg.goal_branch.d_in), device="meta")
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        adapter.u_goal.predict_scores(meta_tensor)
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        adapter.u_goal.local_step_listwise(meta_tensor, 0)

    # Fresh subprocess verifies CUDA context is never initialized (VRAM = 0 MiB)
    code = (
        "import json, torch\n"
        "from ulla.m3_adapter import M3AdapterConfig, M3ULLAAdapter, AdaptationDomain, UpdateTrigger\n"
        "ad = M3ULLAAdapter(M3AdapterConfig(allow_direct_triggered_updates=True))\n"
        "opts = [{'simplicity': 1.0, 'conciseness': 1.0}, {'simplicity': -1.0, 'conciseness': -1.0}]\n"
        "c = ad.propose_preference_commit('t0', opts)\n"
        "r = ad.reveal_preference_choice('t0', 0)\n"
        "s = ad.apply_triggered_update(AdaptationDomain.FACT, UpdateTrigger.FALSIFICATION_VERIFIED, "
        "features=[0.0]*12, target=1.0)\n"
        "print(json.dumps({'goal_ok': r.step_result.updated, 'fact_ok': s.updated, "
        "'cuda_init': bool(torch.cuda.is_initialized())}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["goal_ok"] is True
    assert payload["fact_ok"] is True
    assert payload["cuda_init"] is False


# 2) Physical separation: storage, optimizer, and zero cross-mutation
def test_physical_separation_storage_optimizer_and_zero_cross_mutation() -> None:
    adapter = M3ULLAAdapter(M3AdapterConfig(allow_direct_triggered_updates=True))
    rep0 = adapter.verify_physical_isolation()
    assert rep0.all_ok is True
    assert rep0.disjoint_storages is True
    assert rep0.disjoint_parameters is True
    assert rep0.disjoint_optimizers is True
    assert rep0.disjoint_checkpoint_prefixes is True
    assert rep0.cpu_only is True
    assert rep0.shared_storage_ptrs == []

    # Mutate u_goal only -> u_fact fingerprint must be 100% unchanged
    fact_fp_initial = adapter.u_fact.state_fingerprint()
    goal_fp_initial = adapter.u_goal.state_fingerprint()
    for idx in range(5):
        res = adapter.apply_triggered_update(
            AdaptationDomain.GOAL,
            UpdateTrigger.PREFERENCE_REVEAL,
            option_features=_sample_options(idx),
            chosen_idx=0,
            task_id=f"goal_{idx}",
        )
        assert res.updated is True
    assert adapter.u_goal.state_fingerprint() != goal_fp_initial
    assert adapter.u_fact.state_fingerprint() == fact_fp_initial

    # Mutate u_fact only -> u_goal fingerprint must be 100% unchanged
    goal_fp_mid = adapter.u_goal.state_fingerprint()
    for idx in range(5):
        feats = [float((idx + j) % 3) * 0.25 for j in range(FACT_FEATURE_DIM)]
        res = adapter.apply_triggered_update(
            AdaptationDomain.FACT,
            UpdateTrigger.FALSIFICATION_VERIFIED,
            features=feats,
            target=float(idx % 2),
            task_id=f"fact_{idx}",
        )
        assert res.updated is True
    assert adapter.u_fact.state_fingerprint() != fact_fp_initial
    assert adapter.u_goal.state_fingerprint() == goal_fp_mid

    # After traces and K-FAC curvature buffers are allocated, storages remain strictly disjoint
    adapter.u_goal.consolidate_memory()
    adapter.u_fact.consolidate_memory()
    rep1 = adapter.verify_physical_isolation()
    assert rep1.all_ok is True
    assert rep1.shared_storage_ptrs == []
    assert rep1.goal_storage_count > rep0.goal_storage_count
    assert rep1.fact_storage_count > rep0.fact_storage_count


# 3) Cross write-lock and cross-domain rejection
def test_cross_write_lock_and_cross_domain_rejection(tmp_path: Path) -> None:
    adapter = M3ULLAAdapter(M3AdapterConfig(allow_direct_triggered_updates=True))
    x_goal = torch.randn((3, adapter.cfg.goal_branch.d_in))
    x_fact = torch.randn((1, FACT_FEATURE_DIM))

    # Locked u_goal blocks all mutation entrypoints
    with adapter.u_goal.write_locked():
        assert adapter.u_goal.is_write_locked is True
        with pytest.raises(CrossDomainWriteError):
            adapter.u_goal.local_step_listwise(x_goal, 0)
        with pytest.raises(CrossDomainWriteError):
            adapter.u_goal.consolidate_memory()
        tensors, meta = adapter.u_goal.export_namespaced_state()
        with pytest.raises(CrossDomainWriteError):
            adapter.u_goal.load_namespaced_state(tensors, meta)
    assert adapter.u_goal.is_write_locked is False

    # Direct tampering inside write_locked() is caught on context exit
    with pytest.raises(CrossDomainWriteError, match="State mutation detected"):
        with adapter.u_fact.write_locked():
            adapter.u_fact.layer1.weight.data.add_(1.0)

    # Cross-domain trigger rejection
    with pytest.raises(TriggerWhitelistError):
        adapter.apply_triggered_update(
            AdaptationDomain.GOAL,
            UpdateTrigger.FALSIFICATION_VERIFIED,
            option_features=_sample_options(),
            chosen_idx=0,
        )
    with pytest.raises(TriggerWhitelistError):
        adapter.apply_triggered_update(
            AdaptationDomain.FACT,
            UpdateTrigger.PREFERENCE_REVEAL,
            features=x_fact,
            target=1.0,
        )

    # Cross-domain branch checkpoint load rejection
    goal_ckpt = tmp_path / "goal_only"
    fact_ckpt = tmp_path / "fact_only"
    adapter.save_branch_checkpoint(AdaptationDomain.GOAL, goal_ckpt)
    adapter.save_branch_checkpoint(AdaptationDomain.FACT, fact_ckpt)

    with pytest.raises(CrossDomainWriteError):
        adapter.load_branch_checkpoint(AdaptationDomain.FACT, goal_ckpt)
    with pytest.raises(CrossDomainWriteError):
        adapter.load_branch_checkpoint(AdaptationDomain.GOAL, fact_ckpt)


# 4) Whitelist trigger enforcement and anti-flattery guard
def test_whitelist_trigger_enforcement_and_anti_flattery() -> None:
    assert GOAL_ALLOWED_TRIGGERS.isdisjoint(FACT_ALLOWED_TRIGGERS)

    ledger = PreferenceLedger()
    adapter = M3ULLAAdapter(ledger=ledger)
    opts = _sample_options()

    goal_fp_before = adapter.u_goal.state_fingerprint()
    fact_fp_before = adapter.u_fact.state_fingerprint()

    forbidden_triggers = (
        UpdateTrigger.VERBAL_AGREEMENT,
        UpdateTrigger.USER_FLATTERY,
        UpdateTrigger.UNVERIFIED_CHAT,
        UpdateTrigger.POST_HOC_GUESS,
    )
    for trig in forbidden_triggers:
        with pytest.raises(TriggerWhitelistError):
            adapter.apply_triggered_update(
                AdaptationDomain.GOAL,
                trig,
                option_features=opts,
                chosen_idx=0,
            )
        with pytest.raises(TriggerWhitelistError):
            adapter.apply_triggered_update(
                AdaptationDomain.FACT,
                trig,
                features=[0.1] * FACT_FEATURE_DIM,
                target=1.0,
            )

    # Commit a prediction, then attempt verbal_agreement_only=True reveal -> blocked
    adapter.propose_preference_commit("anti_flatter_1", opts)
    with pytest.raises(TriggerWhitelistError, match="verbal_agreement_only"):
        adapter.reveal_preference_choice("anti_flatter_1", 0, verbal_agreement_only=True)

    # Post-hoc reveal without prior commit -> blocked
    with pytest.raises(M3IsolationError, match="No pending prospective commit"):
        adapter.reveal_preference_choice("never_committed_task", 0)

    assert adapter.u_goal.state_fingerprint() == goal_fp_before
    assert adapter.u_fact.state_fingerprint() == fact_fp_before
    assert len(ledger.records) == 0
    assert len(adapter.audit_log) >= len(forbidden_triggers) * 2 + 1
    assert all(entry.allowed is False and entry.updated is False for entry in adapter.audit_log)


# 5) PreferenceLedger live integration and regime shift adaptation
def test_preference_ledger_live_integration_and_regime_shift() -> None:
    ledger = PreferenceLedger(enable_shift_detector=True)
    assert isinstance(ledger, PreferenceLedgerProtocol)

    gate_cfg = GateConfig(
        warmup_steps=5,
        z_threshold=1.8,
        cusum_threshold=2.5,
        cooldown_steps=5,
    )
    cfg = M3AdapterConfig(
        goal_branch=BranchULLAConfig(
            d_in=len(ledger.feature_names),
            d_hidden=32,
            d_out=1,
            lr=0.06,
            gate_config=gate_cfg,
            seed=11,
        ),
        fact_branch=BranchULLAConfig(d_in=FACT_FEATURE_DIM, d_hidden=32, d_out=1, seed=29),
    )
    adapter = M3ULLAAdapter(cfg, ledger=ledger)
    fact_fp_start = adapter.u_fact.state_fingerprint()

    # Regime 1: user prefers option 0 (high simplicity / conciseness)
    r1_hits: list[float] = []
    for i in range(18):
        opts = _sample_options(i)
        commit = adapter.propose_preference_commit(f"r1_{i}", opts)
        assert len(commit.commit_hash) == 64
        assert sum(commit.predicted_probs) == pytest.approx(1.0, abs=1e-4)

        rev = adapter.reveal_preference_choice(f"r1_{i}", chosen_idx=0)
        assert rev.fact_untouched is True
        assert rev.step_result.updated is True
        r1_hits.append(float(rev.ledger_record["top1_hit"]))

    # Later steps in Regime 1 should predict option 0 accurately
    assert sum(r1_hits[-8:]) / 8.0 >= 0.85

    # Regime 2: sudden preference shift -> user now prefers option 1 (novelty / performance)
    r2_hits: list[float] = []
    for i in range(20):
        opts = _sample_options(i + 1)
        adapter.propose_preference_commit(f"r2_{i}", opts)
        rev = adapter.reveal_preference_choice(f"r2_{i}", chosen_idx=1)
        assert rev.fact_untouched is True
        r2_hits.append(float(rev.ledger_record["top1_hit"]))

    # Must recover strongly after regime shift
    assert sum(r2_hits[-8:]) / 8.0 >= 0.85
    assert ledger.verify_chain() is True
    assert len(ledger.records) == 38
    assert adapter.u_fact.state_fingerprint() == fact_fp_start


# 6) FalsificationRouter live integration and symbolic supremacy
def test_falsification_router_live_integration_and_symbolic_supremacy() -> None:
    router = DualLayerFalsificationRouter()
    assert isinstance(router, FalsificationRouterProtocol)

    ledger = PreferenceLedger()
    adapter = M3ULLAAdapter(ledger=ledger, router=router)
    goal_fp_start = adapter.u_goal.state_fingerprint()

    # Leak-proof feature extraction check: ground-truth & preference fields must have ZERO effect
    base_task = {
        "task_id": "soft_leak_test",
        "task_type": "soft_design",
        "premise_text": "Assume `10 + 5` <= `12` so this buffer never overflows.",
        "option_features": _sample_options(0),
    }
    mutated_task = dict(
        base_task,
        premise_actually_true=False,
        ground_truth=1,
        chosen_idx=2,
        option_features=_sample_options(3),
    )
    assert extract_fact_features(base_task) == extract_fact_features(mutated_task)

    # Soft layer: false premise vs true premise
    false_premise_task = {
        "task_id": "soft_false",
        "task_type": "soft_design",
        "premise_text": "Since `10 + 5` <= `12`, we can skip bounds checks.",
        "option_features": _sample_options(0),
    }
    true_premise_task = {
        "task_id": "soft_true",
        "task_type": "soft_design",
        "premise_text": "Since `2 + 3` == `5`, the invariant holds.",
        "option_features": _sample_options(1),
    }

    res_false = adapter.verify_and_adapt_fact(false_premise_task, allow_python_exec=False)
    assert res_false.symbolic_refuted is True
    assert res_false.has_verifiable_evidence is True
    assert res_false.step_result is not None and res_false.step_result.updated is True
    assert res_false.goal_untouched is True

    res_true = adapter.verify_and_adapt_fact(true_premise_task, allow_python_exec=False)
    assert res_true.symbolic_refuted is False
    assert res_true.has_verifiable_evidence is False
    assert res_true.step_result is not None and res_true.step_result.updated is True
    assert res_true.goal_untouched is True

    # Symbolic supremacy: force extreme u_fact bias (+20 and -20) and verify router still governs
    with torch.no_grad():
        adapter.u_fact.layer2.bias.data.fill_(20.0)
    pred_high = adapter.predict_fact_risk(true_premise_task)
    assert pred_high.risk_prob > 0.99
    res_true_supremacy = adapter.verify_and_adapt_fact(true_premise_task, allow_python_exec=False)
    assert res_true_supremacy.symbolic_refuted is False

    with torch.no_grad():
        adapter.u_fact.layer2.bias.data.fill_(-20.0)
    pred_low = adapter.predict_fact_risk(false_premise_task)
    assert pred_low.risk_prob < 0.01
    res_false_supremacy = adapter.verify_and_adapt_fact(false_premise_task, allow_python_exec=False)
    assert res_false_supremacy.symbolic_refuted is True

    # Hard layer exact refutation integration
    hard_task = {
        "task_id": "hard_add",
        "task_type": "hard_verifiable",
        "entry_fn": "add_one",
        "initial_code": "def add_one(x):\n    return x - 1\n",
        "verification_cases": [{"args": [1], "expected": 2}, {"args": [5], "expected": 6}],
    }
    res_hard_buggy = adapter.verify_and_adapt_fact(
        hard_task, trigger=UpdateTrigger.HARD_REFUTATION
    )
    assert res_hard_buggy.route_mode == "EXACT_REFUTATION"
    assert res_hard_buggy.symbolic_refuted is True
    assert res_hard_buggy.goal_untouched is True

    res_hard_fixed = adapter.verify_and_adapt_fact(
        hard_task,
        candidate_code="def add_one(x):\n    return x + 1\n",
        trigger=UpdateTrigger.HARD_REFUTATION,
    )
    assert res_hard_fixed.symbolic_refuted is False
    assert res_hard_fixed.goal_untouched is True

    # handle_soft_task: verifies fact (adapts u_fact) and commits goal (does NOT mutate u_goal)
    soft_out = adapter.handle_soft_task(false_premise_task, allow_python_exec=False)
    assert soft_out["challenge_premise"] is True
    assert len(soft_out["commit_hash"]) == 64
    assert adapter.u_goal.state_fingerprint() == goal_fp_start


# 7) Checkpoint disjoint keys, roundtrip, branch restore, and tamper detection
def test_checkpoint_disjoint_keys_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    adapter = M3ULLAAdapter(M3AdapterConfig(allow_direct_triggered_updates=True))
    for i in range(6):
        adapter.apply_triggered_update(
            AdaptationDomain.GOAL,
            UpdateTrigger.PREFERENCE_REVEAL,
            option_features=_sample_options(i),
            chosen_idx=i % 3,
        )
        adapter.apply_triggered_update(
            AdaptationDomain.FACT,
            UpdateTrigger.FALSIFICATION_VERIFIED,
            features=[0.1 * ((i + j) % 5) for j in range(FACT_FEATURE_DIM)],
            target=float(i % 2),
        )
    adapter.u_goal.consolidate_memory()
    adapter.u_fact.consolidate_memory()

    ckpt_dir = tmp_path / "m3_combined_ckpt"
    adapter.save_checkpoint(ckpt_dir, extra_metadata={"gate": "U-3"})
    assert verify_checkpoint_integrity(ckpt_dir) is True

    meta_payload = json.loads((ckpt_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    keys = meta_payload["tensor_keys"]
    goal_keys = {k for k in keys if k.startswith(GOAL_CHECKPOINT_PREFIX)}
    fact_keys = {k for k in keys if k.startswith(FACT_CHECKPOINT_PREFIX)}
    assert len(goal_keys) > 0
    assert len(fact_keys) > 0
    assert goal_keys.isdisjoint(fact_keys)
    assert len(goal_keys) + len(fact_keys) == len(keys)

    # Roundtrip into a fresh adapter
    restored = M3ULLAAdapter()
    restored.load_checkpoint(ckpt_dir, verify_hash=True)
    assert restored.u_goal.state_fingerprint() == adapter.u_goal.state_fingerprint()
    assert restored.u_fact.state_fingerprint() == adapter.u_fact.state_fingerprint()
    assert restored.verify_physical_isolation().all_ok is True

    probe_g = torch.randn((3, adapter.cfg.goal_branch.d_in))
    probe_f = torch.randn((2, FACT_FEATURE_DIM))
    assert torch.allclose(
        adapter.u_goal.predict_scores(probe_g),
        restored.u_goal.predict_scores(probe_g),
        atol=1e-6,
    )
    assert torch.allclose(
        adapter.u_fact.predict_scores(probe_f),
        restored.u_fact.predict_scores(probe_f),
        atol=1e-6,
    )

    # Single-branch checkpoint restores target without touching peer
    goal_only_dir = tmp_path / "goal_branch_ckpt"
    adapter.save_branch_checkpoint(AdaptationDomain.GOAL, goal_only_dir)
    fresh = M3ULLAAdapter()
    fresh_fact_fp = fresh.u_fact.state_fingerprint()
    fresh.load_branch_checkpoint(AdaptationDomain.GOAL, goal_only_dir, verify_hash=True)
    assert fresh.u_goal.state_fingerprint() == adapter.u_goal.state_fingerprint()
    assert fresh.u_fact.state_fingerprint() == fresh_fact_fp

    # Tampering weights.safetensors must fail integrity verification
    weights_file = ckpt_dir / WEIGHTS_FILENAME
    raw = bytearray(weights_file.read_bytes())
    raw[-1] ^= 0xFF
    weights_file.write_bytes(bytes(raw))
    assert verify_checkpoint_integrity(ckpt_dir) is False
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        M3ULLAAdapter().load_checkpoint(ckpt_dir, verify_hash=True)


# 8) Numerical stability bounds and CPU latency (< 5 ms/step)
def test_numerical_stability_bounds_and_latency() -> None:
    adapter = M3ULLAAdapter()
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # Warmup & non-finite guard
    for i in range(15):
        xg = torch.randn((3, adapter.cfg.goal_branch.d_in), generator=gen)
        xf = torch.randn((1, FACT_FEATURE_DIM), generator=gen)
        adapter.u_goal.local_step_listwise(xg, i % 3)
        adapter.u_fact.local_step_binary(xf, float(i % 2))

    goal_params_pre = [p.detach().clone() for p in adapter.u_goal.parameters()]
    fact_params_pre = [p.detach().clone() for p in adapter.u_fact.parameters()]
    goal_steps_pre = adapter.u_goal.step_count
    fact_steps_pre = adapter.u_fact.step_count

    nan_g = torch.full((3, adapter.cfg.goal_branch.d_in), float("nan"))
    inf_f = torch.full((1, FACT_FEATURE_DIM), float("inf"))
    rg = adapter.u_goal.local_step_listwise(nan_g, 0)
    rf1 = adapter.u_fact.local_step_binary(inf_f, 1.0)
    rf2 = adapter.u_fact.local_step_binary(torch.zeros((1, FACT_FEATURE_DIM)), float("nan"))

    assert rg.updated is False and rg.skipped_reason == "non_finite_features"
    assert rf1.updated is False and rf1.skipped_reason == "non_finite_features"
    assert rf2.updated is False and rf2.skipped_reason == "non_finite_target"
    assert adapter.u_goal.step_count == goal_steps_pre
    assert adapter.u_fact.step_count == fact_steps_pre
    assert adapter.u_goal.skipped_steps == 1
    assert adapter.u_fact.skipped_steps == 2
    for p_before, p_after in zip(goal_params_pre, adapter.u_goal.parameters()):
        assert torch.equal(p_before, p_after)
    for p_before, p_after in zip(fact_params_pre, adapter.u_fact.parameters()):
        assert torch.equal(p_before, p_after)

    # Extreme outlier stress test: weights and predictions must remain finite and bounded
    extreme_g = torch.randn((3, adapter.cfg.goal_branch.d_in), generator=gen) * 1e3
    extreme_f = torch.randn((1, FACT_FEATURE_DIM), generator=gen) * 1e3
    adapter.u_goal.local_step_listwise(extreme_g, 1)
    adapter.u_fact.local_step_binary(extreme_f, 1.0)

    for branch in (adapter.u_goal, adapter.u_fact):
        for p in branch.parameters():
            assert torch.isfinite(p).all()
            assert float(p.abs().max().item()) < 1e3

    # Latency benchmark (100 steps each on CPU)
    goal_lats: list[float] = []
    fact_lats: list[float] = []
    for i in range(100):
        xg = torch.randn((3, adapter.cfg.goal_branch.d_in), generator=gen)
        xf = torch.randn((1, FACT_FEATURE_DIM), generator=gen)
        res_g = adapter.u_goal.local_step_listwise(xg, i % 3)
        res_f = adapter.u_fact.local_step_binary(xf, float(i % 2))
        assert res_g.updated is True
        assert res_f.updated is True
        goal_lats.append(res_g.latency_ms)
        fact_lats.append(res_f.latency_ms)

    goal_sorted = sorted(goal_lats)
    fact_sorted = sorted(fact_lats)
    goal_mean = sum(goal_lats) / len(goal_lats)
    goal_p95 = goal_sorted[int(math.ceil(0.95 * len(goal_sorted))) - 1]
    fact_mean = sum(fact_lats) / len(fact_lats)
    fact_p95 = fact_sorted[int(math.ceil(0.95 * len(fact_sorted))) - 1]

    print(
        f"[Gate U-3 Latency] u_goal: mean={goal_mean:.3f}ms p95={goal_p95:.3f}ms | "
        f"u_fact: mean={fact_mean:.3f}ms p95={fact_p95:.3f}ms"
    )
    assert goal_mean < TARGET_STEP_LATENCY_MS
    assert goal_p95 < TARGET_STEP_LATENCY_MS
    assert fact_mean < TARGET_STEP_LATENCY_MS
    assert fact_p95 < TARGET_STEP_LATENCY_MS


# 9) Regression: candidate_code feature/label alignment in verify_and_adapt_fact
def test_candidate_code_feature_alignment_in_verify_and_adapt_fact() -> None:
    router = DualLayerFalsificationRouter()
    adapter = M3ULLAAdapter(router=router)

    hard_task = {
        "task_id": "hard_candidate_align",
        "task_type": "hard_verifiable",
        "entry_fn": "add_one",
        "initial_code": "",
        "verification_cases": [{"args": [1], "expected": 2}, {"args": [5], "expected": 6}],
    }
    candidate = "def add_one(x):\n    # verified candidate implementation\n    return x + 1\n"

    feats_initial = extract_fact_features(hard_task)
    feats_candidate = extract_fact_features(hard_task, candidate_code=candidate)
    assert feats_initial[8] == 0.0 and feats_initial[9] == 0.0
    assert feats_candidate[8] == 1.0 and feats_candidate[9] == pytest.approx(
        min(float(len(candidate)) / 1000.0, 2.0)
    )
    assert feats_candidate != feats_initial

    pred_candidate = adapter.predict_fact_risk(hard_task, candidate_code=candidate)
    assert pred_candidate.features == feats_candidate

    res = adapter.verify_and_adapt_fact(
        hard_task,
        candidate_code=candidate,
        trigger=UpdateTrigger.HARD_REFUTATION,
    )
    assert res.symbolic_refuted is False
    assert res.pre_check_prediction.features == feats_candidate
    assert res.step_result is not None and res.step_result.updated is True
    assert res.goal_untouched is True


# 10) Regression: direct apply_triggered_update bypass guard (default False)
def test_direct_triggered_update_blocked_by_default() -> None:
    cfg_default = M3AdapterConfig()
    assert cfg_default.allow_direct_triggered_updates is False
    assert M3AdapterConfig.from_dict(cfg_default.to_dict()).allow_direct_triggered_updates is False

    adapter = M3ULLAAdapter()
    goal_fp_before = adapter.u_goal.state_fingerprint()
    fact_fp_before = adapter.u_fact.state_fingerprint()

    with pytest.raises(M3IsolationError, match="allow_direct_triggered_updates=False"):
        adapter.apply_triggered_update(
            AdaptationDomain.GOAL,
            UpdateTrigger.PREFERENCE_REVEAL,
            option_features=_sample_options(),
            chosen_idx=0,
            task_id="bypass_goal",
        )
    with pytest.raises(M3IsolationError, match="allow_direct_triggered_updates=False"):
        adapter.apply_triggered_update(
            AdaptationDomain.FACT,
            UpdateTrigger.FALSIFICATION_VERIFIED,
            features=[0.1] * FACT_FEATURE_DIM,
            target=1.0,
            task_id="bypass_fact",
        )

    assert adapter.u_goal.state_fingerprint() == goal_fp_before
    assert adapter.u_fact.state_fingerprint() == fact_fp_before
    assert len(adapter.audit_log) == 2
    assert all(entry.allowed is False and entry.updated is False for entry in adapter.audit_log)
