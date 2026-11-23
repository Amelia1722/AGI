"""NEURO-AIF Step 7 Audit Suite (`audit/test_step7_law_discovery.py`).

Verifies every SPEC_STEP7 gate without modifying any frozen Step 1-5B file:
1. SPEC_STEP7 presence, zero `pickle`, and zero domain/regime/formula hardcoding inside core agent AST.
2. Pure exogenous noise rejection (`FDR == 0%`), `z_exo` channel exclusion (`100%`), and channel permutation invariance.
3. EFE Crucial Experiment efficiency vs random intervention + SVD nullspace conservation invariant discovery.
4. D3 Multi-Regime Sleep consolidation, zero-forgetting abrupt switching, `safe_checkpoint` tamper rejection, & `FreezeBitExact`.
5. End-to-end 5-seed benchmark gates on BOTH standard and `--permute-channels` (including sealed `law_holdout_lorentz_sat`).
"""

from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.symbolic_law_discovery_agent import Step7LawDiscoveryAgent
from envs.symbolic_law_discovery_env import SymbolicLawPhysicsEnv
from step7_law_discovery_benchmark import run_benchmark


STEP7_FILES: tuple[str, ...] = (
    "envs/symbolic_law_discovery_env.py",
    "core/symbolic_law_discovery_agent.py",
    "step7_law_discovery_benchmark.py",
    "audit/test_step7_law_discovery.py",
)

FORBIDDEN_CORE_STRINGS: tuple[str, ...] = (
    "nonlinear_drag",
    "coupled_energy_field",
    "law_holdout_lorentz_sat",
    "pure_exo_noise",
)


def test_step7_spec_zero_pickle_and_zero_hardcoding_ast() -> None:
    assert (REPO_ROOT / "SPEC_STEP7.md").is_file()
    for rel in STEP7_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle", f"Forbidden pickle import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "pickle", f"Forbidden pickle import in {rel}"

    # Verify core agent NEVER hardcodes any regime ID or domain formula name!
    core_src = (REPO_ROOT / "core" / "symbolic_law_discovery_agent.py").read_text(encoding="utf-8")
    core_tree = ast.parse(core_src, filename="core/symbolic_law_discovery_agent.py")
    for node in ast.walk(core_tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for bad in FORBIDDEN_CORE_STRINGS:
                assert bad not in node.value, f"Hardcoded regime string '{bad}' found in Step 7 core!"


def test_step7_exo_noise_rejection_and_channel_permutation_invariance() -> None:
    # 1. Pure exogenous noise MUST NOT trigger false law discovery
    for perm in (False, True):
        env_n = SymbolicLawPhysicsEnv("pure_exo_noise", seed=1, permute_channels=perm)
        ds_n, ov_n = env_n.generate_dataset()
        assert ov_n == 0
        ag = Step7LawDiscoveryAgent(mode="step7_full", seed=1)
        out_n = ag.discover_and_evaluate(
            regime_id="pure_exo_noise",
            passive_s=ds_n.passive_s,
            passive_u=ds_n.passive_u,
            passive_r=ds_n.passive_r,
            probe_fn=env_n.probe_experiment,
            ood_s=ds_n.ood_s,
            ood_u=ds_n.ood_u,
            ood_r_true=ds_n.ood_r_true,
            true_terms_for_audit=ds_n.true_active_terms_hint,
        )
        assert out_n.anomaly_detected is False
        assert out_n.trials_used == 0

    # 2. Sealed Law Hold-out under blind channel permutation MUST exclude z_exo and recover exact law!
    env_p = SymbolicLawPhysicsEnv("law_holdout_lorentz_sat", seed=2, permute_channels=True)
    ds_p, ov_p = env_p.generate_dataset()
    assert ov_p == 0
    ag_p = Step7LawDiscoveryAgent(mode="step7_full", seed=2)
    out_p = ag_p.discover_and_evaluate(
        regime_id="law_holdout_lorentz_sat",
        passive_s=ds_p.passive_s,
        passive_u=ds_p.passive_u,
        passive_r=ds_p.passive_r,
        probe_fn=env_p.probe_experiment,
        ood_s=ds_p.ood_s,
        ood_u=ds_p.ood_u,
        ood_r_true=ds_p.ood_r_true,
        true_terms_for_audit=ds_p.true_active_terms_hint,
    )
    assert ds_p.exo_channel_idx in out_p.excluded_exo_channels
    assert out_p.exact_terms_recovered is True
    assert out_p.ood_rmse < 0.05


def test_step7_efe_crucial_experiment_and_conservation_invariant() -> None:
    env = SymbolicLawPhysicsEnv("coupled_energy_field", seed=0, permute_channels=True)
    ds, ov = env.generate_dataset()
    assert ov == 0
    assert ds.unforced_traj_s is not None

    ag = Step7LawDiscoveryAgent(mode="step7_full", seed=0)
    out = ag.discover_and_evaluate(
        regime_id="coupled_energy_field",
        passive_s=ds.passive_s,
        passive_u=ds.passive_u,
        passive_r=ds.passive_r,
        probe_fn=env.probe_experiment,
        ood_s=ds.ood_s,
        ood_u=ds.ood_u,
        ood_r_true=ds.ood_r_true,
        true_terms_for_audit=ds.true_active_terms_hint,
        unforced_traj_s=ds.unforced_traj_s,
    )
    assert out.exact_terms_recovered is True
    assert out.ood_rmse < 0.25  # < 1.2% relative error on cubic OOD [2.8, 4.6] (signal std ~22)
    assert out.conservation is not None
    assert out.conservation.discovered is True
    assert out.conservation.relative_std < 0.05
    # P0 Regression: verify genuine non-trivial Hamiltonian E = 0.5*v^2 + 0.5*kc*q*x^2 + 0.25*k3*x^4 (NOT 0 === 0!)
    assert out.conservation.nontrivial_ratio > 0.50, f"Trivial identity detected: {out.conservation}"
    ix, iv, iq = env._inv_perm[0], env._inv_perm[1], env._inv_perm[2]
    expected_energy_terms = {f"s{iv}^2", f"s{ix}^4", f"s{ix}^2*s{iq}"}
    assert set(out.conservation.terms) == expected_energy_terms, (
        f"Expected Hamiltonian terms {expected_energy_terms}, got {out.conservation.terms} ({out.conservation.formula_str})"
    )
    # Verify exact physical coefficient ratios against env ground truth (within 5%!)
    cmap = dict(zip(out.conservation.terms, out.conservation.coeffs))
    norm_v = cmap[f"s{iv}^2"]
    kc_est = cmap[f"s{ix}^2*s{iq}"] / norm_v  # true = k_couple
    k3_est = 2.0 * cmap[f"s{ix}^4"] / norm_v  # true = k_cubic
    assert abs(kc_est - env._params["k_couple"]) < 0.05, f"kc mismatch: {kc_est} vs {env._params['k_couple']}"
    assert abs(k3_est - env._params["k_cubic"]) < 0.05, f"k3 mismatch: {k3_est} vs {env._params['k_cubic']}"

    # Also verify a single constant-q trajectory NEVER produces a trivial zero identity!
    single_q_traj = ds.unforced_traj_s[0]  # 2D (T, D) where q is constant
    cons_single = ag.discoverer.discover_conservation_invariant(single_q_traj, [ix, iv, iq])
    if cons_single.discovered:
        assert cons_single.nontrivial_ratio > 0.50
        assert f"s{ix}^4" in cons_single.terms and f"s{iv}^2" in cons_single.terms


def test_step7_multi_regime_sleep_checkpoint_and_freeze() -> None:
    ag = Step7LawDiscoveryAgent(mode="step7_full", seed=0)
    ds_map = {}
    for reg in ("nonlinear_drag", "coupled_energy_field"):
        env = SymbolicLawPhysicsEnv(reg, seed=0, permute_channels=False)
        ds, ov = env.generate_dataset()
        assert ov == 0
        ds_map[reg] = ds
        out = ag.discover_and_evaluate(
            regime_id=reg,
            passive_s=ds.passive_s,
            passive_u=ds.passive_u,
            passive_r=ds.passive_r,
            probe_fn=env.probe_experiment,
            ood_s=ds.ood_s,
            ood_u=ds.ood_u,
            ood_r_true=ds.ood_r_true,
            true_terms_for_audit=ds.true_active_terms_hint,
        )
        assert out.exact_terms_recovered is True

    sleep_rep = ag.run_sleep_consolidation()
    assert sleep_rep["after"] == 2
    assert sleep_rep["raw_logs_cleared"] == 2

    # Zero-pickle safe_checkpoint roundtrip & 1-byte tamper rejection
    snap0 = ag.get_long_term_state_snapshot()
    sandbox_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_root, prefix="s7_test_") as td:
        cp = Path(td) / "s7.safe.ckpt"
        ag.save_checkpoint(cp)
        reloaded = Step7LawDiscoveryAgent(mode="step7_full", seed=0)
        reloaded.load_checkpoint(cp)
        assert reloaded.get_long_term_state_snapshot() == snap0

        raw = bytearray(cp.read_bytes())
        raw[-1] ^= 0xFF
        cp.write_bytes(bytes(raw))
        with pytest.raises(ValueError):
            Step7LawDiscoveryAgent().load_checkpoint(cp)

    # Frozen abrupt switching back to Regime A then Regime B -> zero forgetting & FreezeBitExact == True
    reloaded.set_eval_frozen(True)
    snap_f0 = reloaded.get_long_term_state_snapshot()
    for reg in ("nonlinear_drag", "coupled_energy_field", "nonlinear_drag"):
        ds = ds_map[reg]
        pred, key = reloaded.predict_with_regime_bank(
            ds.ood_s[:3], ds.ood_u[:3], ds.ood_r_true[:3], ds.ood_s[3:], ds.ood_u[3:]
        )
        rmse = float(np.sqrt(np.mean((ds.ood_r_true[3:] - pred) ** 2)))
        assert key == "|".join(sorted(ds.true_active_terms_hint))
        assert rmse < 0.10
    assert reloaded.get_long_term_state_snapshot() == snap_f0


def test_step7_five_seed_ood_and_law_holdout_gates() -> None:
    for perm in (False, True):
        rep = run_benchmark(num_seeds=5, permute_channels=perm, verbose=False)
        assert rep["overlap"] == 0
        assert rep["freeze_bit_exact"] is True
        assert rep["ckpt_exact"] is True
        assert rep["all_gates_pass"] is True, f"perm={perm} Failed gates: {rep['gates']} | summary={rep['summary']}"
