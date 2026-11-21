"""Audit-Proof Invariant Tests for Step 4B Continuous Physics Identification & Adaptive MPPI/MPC."""

from __future__ import annotations

import inspect
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_STEP4B_PATH = REPO_ROOT / "SPEC_STEP4B.md"
BENCHMARK_PATH = REPO_ROOT / "step4b_continuous_mpc_benchmark.py"

FORBIDDEN_ORACLE_KEYS = frozenset(
    {
        "xi_gt",
        "friction",
        "mass",
        "actuator_gain",
        "gain",
        "control_delay",
        "delay",
        "shift_step",
        "regime",
        "oracle",
        "ground_truth",
        "layout_fp",
        "layout_fingerprint",
        "action_perm",
        "action_sign",
    }
)

_CANONICAL_PHYSICS_MAP = {
    "friction": "friction",
    "mass": "mass",
    "actuator_gain": "actuator_gain",
    "gain": "actuator_gain",
    "control_delay": "control_delay",
    "delay": "control_delay",
}


def _assert_no_oracle_leak(info: Any, path: str = "info") -> None:
    """Recursively verify public env info contains zero oracle or audit-only keys."""
    if isinstance(info, dict):
        for k, v in info.items():
            key_l = str(k).lower()
            assert key_l not in FORBIDDEN_ORACLE_KEYS, f"Oracle key leaked at {path}.{k}"
            assert "oracle" not in key_l and "ground_truth" not in key_l, f"Oracle key leaked at {path}.{k}"
            _assert_no_oracle_leak(v, path=f"{path}.{k}")
    elif isinstance(info, (list, tuple)):
        for idx, item in enumerate(info):
            _assert_no_oracle_leak(item, path=f"{path}[{idx}]")


def _collect_audit_physics(obj: Any, found: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recursively collect canonical physics parameter values from get_audit_info()."""
    if found is None:
        found = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            canon = _CANONICAL_PHYSICS_MAP.get(str(k).lower())
            if canon is not None and canon not in found:
                if isinstance(v, (int, float, np.number)) and math.isfinite(float(v)):
                    found[canon] = float(v)
                elif isinstance(v, (list, tuple, np.ndarray)):
                    arr = np.asarray(v, dtype=np.float64)
                    if arr.size > 0 and np.all(np.isfinite(arr)):
                        found[canon] = arr
            _collect_audit_physics(v, found)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_audit_physics(item, found)
    return found


def _find_shift_step(obj: Any) -> int | None:
    """Recursively locate shift_step in audit metadata if present."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() == "shift_step" and isinstance(v, (int, np.integer)):
                return int(v)
            nested = _find_shift_step(v)
            if nested is not None:
                return nested
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            nested = _find_shift_step(item)
            if nested is not None:
                return nested
    return None


def _get_action_dim(adapter: Any) -> int:
    for attr in ("action_dim", "n_actions"):
        val = getattr(adapter, attr, None)
        if isinstance(val, int) and val >= 1:
            return val
    raise AssertionError("Adapter must expose positive integer action_dim or n_actions")


def _call_compat(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call fn passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _make_agent(agent_cls: type[Any], adapter: Any, *, seed: int = 0, device: str = "cpu") -> Any:
    obs_dim = int(np.prod(adapter.obs_shape))
    action_dim = _get_action_dim(adapter)
    return _call_compat(
        agent_cls,
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=device,
        seed=seed,
    )


def _extract_factor_belief(agent: Any, obs: np.ndarray) -> Any:
    """Extract FactorBelief through documented public accessors without private internals."""
    from neuro_aif_general_planner import FactorBelief

    targets = [agent]
    for sub_attr in ("xi_estimator", "estimator"):
        sub = getattr(agent, sub_attr, None)
        if sub is not None:
            targets.append(sub)

    for target in targets:
        for method_name in ("get_factor_belief", "build_factor_belief", "to_factor_belief"):
            fn = getattr(target, method_name, None)
            if callable(fn):
                sig = inspect.signature(fn)
                pos_params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
                belief = fn(obs) if len(required_pos) >= 1 else fn()
                if isinstance(belief, FactorBelief):
                    return belief
        for attr_name in ("last_belief", "current_belief", "factor_belief", "belief"):
            val = getattr(target, attr_name, None)
            if isinstance(val, FactorBelief):
                return val
    raise AssertionError(
        "AdaptiveMPPIAgent / OnlineXiEstimator must expose a FactorBelief with continuous_xi"
    )


def _snapshots_equal(a: Any, b: Any) -> bool:
    """Bit-exact recursive equality for nested tensors, numpy arrays, bytes, and mappings."""
    if type(a) is not type(b):
        return False
    if a is None or isinstance(a, (bytes, bytearray, str, int, bool)):
        return bool(a == b)
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or (a == b)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, torch.Tensor):
        ta = a.detach().cpu()
        tb = b.detach().cpu()
        return ta.dtype == tb.dtype and ta.shape == tb.shape and bool(torch.equal(ta, tb))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_snapshots_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_snapshots_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)):
        return a == b
    return bool(a == b)


def _run_continuous_episode(
    adapter: Any,
    agent: Any,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
    collect_xi: bool = False,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=ep_seed)
    _call_compat(agent.reset_episode, obs, info, freeze_learning=freeze_learning)

    costs: list[float] = []
    xi_trace: list[np.ndarray] = []
    total_return = 0.0
    action_dim = _get_action_dim(adapter)

    for _ in range(max_steps):
        raw_action = _call_compat(agent.select_action, obs, eval_mode=eval_mode)
        action = np.asarray(raw_action, dtype=np.float32).reshape(action_dim)
        assert np.all(np.isfinite(action)), "Agent produced non-finite continuous action"

        nobs, reward, done, step_info = adapter.step(action)
        _call_compat(
            agent.observe_transition,
            obs,
            action,
            nobs,
            float(reward),
            bool(done),
            step_info,
            freeze_learning=freeze_learning,
        )

        total_return += float(reward)
        if isinstance(step_info, dict) and isinstance(step_info.get("cost"), (int, float)):
            costs.append(float(step_info["cost"]))
        else:
            costs.append(-float(reward))

        obs = nobs
        if collect_xi:
            belief = _extract_factor_belief(agent, obs)
            assert belief.continuous_xi is not None
            xi_trace.append(np.asarray(belief.continuous_xi, dtype=np.float32).copy())

        if done:
            break

    if hasattr(agent, "end_episode") and callable(agent.end_episode):
        _call_compat(agent.end_episode, freeze_learning=freeze_learning)

    audit = adapter.get_audit_info()
    return {
        "costs": costs,
        "total_return": total_return,
        "steps": len(costs),
        "xi_trace": xi_trace,
        "audit": audit,
    }


def _compute_post_shift_metrics(costs: list[float], shift_step: int) -> tuple[float, int]:
    """Compute (PostShiftCost, RecoverySteps) from per-step cost trajectory."""
    assert len(costs) > 0
    s = min(max(int(shift_step), 0), len(costs) - 1)
    post_costs = costs[s:]
    post_shift_cost = float(np.mean(post_costs))

    if s > 0:
        pre_ref = float(np.median(costs[:s]))
    else:
        pre_ref = float(np.percentile(costs, 25))
    recovery_thresh = max(pre_ref * 1.25, pre_ref + 0.15)

    recovery_steps = len(post_costs)
    for idx in range(len(post_costs)):
        window = post_costs[idx : min(idx + 3, len(post_costs))]
        if float(np.mean(window)) <= recovery_thresh:
            recovery_steps = idx
            break
    return post_shift_cost, recovery_steps


def test_spec_step4b_documentation_complete() -> None:
    """Verify SPEC_STEP4B.md exists and documents all required Step 4B contracts and gates."""
    assert SPEC_STEP4B_PATH.is_file(), "SPEC_STEP4B.md must exist at workspace root"
    text = SPEC_STEP4B_PATH.read_text(encoding="utf-8")
    assert len(text.strip()) > 200

    required_tokens = [
        "envs/continuous_physics_adapter.py",
        "world_model/continuous_mpc.py",
        "step4b_continuous_mpc_benchmark.py",
        "FactorBelief",
        "continuous_xi",
        "MPPI",
        "EFE",
        "fixed_mpc",
        "model_free",
        "adaptive_mppi",
        "freeze_learning",
        "2.5",
        "get_audit_info",
        "get_layout_fingerprint_for_audit",
    ]
    for token in required_tokens:
        assert token in text, f"SPEC_STEP4B.md missing required token: {token}"

    text_l = text.lower()
    assert "no-cheat" in text_l or "no cheat" in text_l
    assert "vram" in text_l


def test_continuous_physics_adapter_no_cheat_audit_and_permutation() -> None:
    """Verify REGIMES, strict No-Cheat isolation, audit metadata, SHA-256 fp, and permute_actions."""
    from envs.continuous_physics_adapter import (
        REGIMES,
        ContinuousPhysicsAdapter,
        ContinuousPhysicsConfig,
    )

    assert tuple(REGIMES) == ("nominal", "mid_episode_shift", "unseen_eval_shift")

    for regime in REGIMES:
        for permute_actions in (False, True):
            cfg = ContinuousPhysicsConfig(
                regime=regime,
                permute_actions=permute_actions,
                seed=7,
                max_steps=40,
            )
            adapter = ContinuousPhysicsAdapter(cfg)
            action_dim = _get_action_dim(adapter)

            obs, info = adapter.reset(seed=101)
            assert isinstance(obs, np.ndarray)
            assert obs.dtype == np.float32
            assert obs.shape == adapter.obs_shape
            assert np.all(np.isfinite(obs))
            assert isinstance(info, dict)
            _assert_no_oracle_leak(info, path=f"reset[{regime},perm={permute_actions}]")

            rng = np.random.default_rng(19)
            for step_i in range(25):
                act = rng.uniform(-0.8, 0.8, size=(action_dim,)).astype(np.float32)
                nobs, rew, done, step_info = adapter.step(act)
                assert isinstance(nobs, np.ndarray)
                assert nobs.dtype == np.float32
                assert nobs.shape == adapter.obs_shape
                assert np.all(np.isfinite(nobs))
                assert isinstance(rew, (int, float)) and math.isfinite(float(rew))
                assert isinstance(done, bool)
                assert isinstance(step_info, dict)
                _assert_no_oracle_leak(
                    step_info, path=f"step[{regime},perm={permute_actions},t={step_i}]"
                )
                if done:
                    break

            audit = adapter.get_audit_info()
            assert isinstance(audit, dict)
            phys = _collect_audit_physics(audit)
            assert len(phys) >= 3, (
                f"get_audit_info() must expose >= 3 physics parameters (friction, mass, "
                f"actuator_gain, control_delay); found keys={sorted(phys.keys())}"
            )

            fp1 = adapter.get_layout_fingerprint_for_audit()
            assert isinstance(fp1, str) and len(fp1) == 64
            assert re.fullmatch(r"[0-9a-f]{64}", fp1) is not None
            adapter.reset(seed=101)
            fp2 = adapter.get_layout_fingerprint_for_audit()
            assert fp1 == fp2, "Layout fingerprint must be deterministic for identical reset seed"

    # Verify permute_actions=True alters physical action response relative to permute_actions=False
    base_adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="nominal", permute_actions=False, seed=0, max_steps=30)
    )
    action_dim = _get_action_dim(base_adapter)
    probe_actions = [
        np.linspace(0.75, -0.45, num=action_dim, dtype=np.float32) * (1.0 if i % 2 == 0 else -0.6)
        for i in range(10)
    ]

    altered = False
    for perm_seed in range(6):
        perm_adapter = ContinuousPhysicsAdapter(
            ContinuousPhysicsConfig(regime="nominal", permute_actions=True, seed=perm_seed, max_steps=30)
        )
        obs_base, _ = base_adapter.reset(seed=42)
        obs_perm, _ = perm_adapter.reset(seed=42)
        assert np.allclose(obs_base, obs_perm, atol=1e-6)

        for act in probe_actions:
            nobs_b, _, done_b, _ = base_adapter.step(act)
            nobs_p, _, done_p, _ = perm_adapter.step(act)
            if not np.allclose(nobs_b, nobs_p, atol=1e-5):
                altered = True
                break
            if done_b or done_p:
                break
        if altered:
            break

    assert altered, "permute_actions=True must alter physical action response"


def test_step4b_eval_first_disjoint_splits_zero_overlap() -> None:
    """Verify sample_disjoint_eval_seeds_step4b guarantees Overlap == 0 and disjoint SHA-256 fps."""
    from envs.continuous_physics_adapter import (
        ContinuousPhysicsAdapter,
        ContinuousPhysicsConfig,
        sample_disjoint_eval_seeds_step4b,
    )

    adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="unseen_eval_shift", seed=0, max_steps=40)
    )
    split_res = sample_disjoint_eval_seeds_step4b(adapter, n_eval=8, n_train=16)
    assert isinstance(split_res, tuple) and len(split_res) in (3, 4)

    if len(split_res) == 4:
        train_seeds, eval_seeds, eval_fps, overlap = split_res
        assert len(eval_fps) == 8
    else:
        train_seeds, eval_seeds, overlap = split_res

    assert overlap == 0
    assert len(train_seeds) == 16
    assert len(eval_seeds) == 8

    re_eval_fps: set[str] = set()
    for s in eval_seeds:
        adapter.reset(seed=int(s))
        fp = adapter.get_layout_fingerprint_for_audit()
        assert isinstance(fp, str) and re.fullmatch(r"[0-9a-f]{64}", fp) is not None
        re_eval_fps.add(fp)

    re_train_fps: set[str] = set()
    for s in train_seeds:
        adapter.reset(seed=int(s))
        fp = adapter.get_layout_fingerprint_for_audit()
        assert isinstance(fp, str) and re.fullmatch(r"[0-9a-f]{64}", fp) is not None
        re_train_fps.add(fp)

    assert len(re_eval_fps) == 8
    assert len(re_train_fps) == 16
    assert len(re_eval_fps & re_train_fps) == 0


def test_factor_belief_continuous_xi_contract() -> None:
    """Verify AdaptiveMPPIAgent / OnlineXiEstimator produces valid FactorBelief.continuous_xi."""
    from envs.continuous_physics_adapter import ContinuousPhysicsAdapter, ContinuousPhysicsConfig
    from neuro_aif_general_planner import FactorBelief
    from world_model.continuous_mpc import (
        AdaptiveMPPIAgent,
        EnsembleDynamicsModel,
        OnlineXiEstimator,
    )

    assert EnsembleDynamicsModel is not None
    assert OnlineXiEstimator is not None

    adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="mid_episode_shift", seed=0, max_steps=40)
    )
    agent = _make_agent(AdaptiveMPPIAgent, adapter, seed=0, device="cpu")

    obs, info = adapter.reset(seed=21)
    _call_compat(agent.reset_episode, obs, info, freeze_learning=False)

    action_dim = _get_action_dim(adapter)
    for _ in range(12):
        act = np.asarray(_call_compat(agent.select_action, obs, eval_mode=False), dtype=np.float32).reshape(
            action_dim
        )
        nobs, rew, done, step_info = adapter.step(act)
        _call_compat(
            agent.observe_transition,
            obs,
            act,
            nobs,
            float(rew),
            bool(done),
            step_info,
            freeze_learning=False,
        )
        obs = nobs
        if done:
            break

    belief = _extract_factor_belief(agent, obs)
    assert isinstance(belief, FactorBelief)
    assert isinstance(belief.discrete_factors, np.ndarray)
    assert isinstance(belief.factor_conf, np.ndarray)
    assert isinstance(belief.working_mem, tuple)

    xi = belief.continuous_xi
    assert xi is not None, "FactorBelief.continuous_xi must not be None"
    assert isinstance(xi, np.ndarray)
    assert xi.dtype == np.float32
    assert xi.ndim == 1
    assert xi.shape[0] >= 3
    assert np.all(np.isfinite(xi))


def test_freeze_learning_invariance_and_online_xi_adaptation() -> None:
    """Verify bit-exact long-term snapshot freeze under freeze_learning=True while q(xi_t) adapts."""
    from envs.continuous_physics_adapter import ContinuousPhysicsAdapter, ContinuousPhysicsConfig
    from world_model.continuous_mpc import AdaptiveMPPIAgent

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="mid_episode_shift", seed=0, max_steps=50)
    )
    fresh_agent = _make_agent(AdaptiveMPPIAgent, train_adapter, seed=0, device=device)
    snap_fresh = fresh_agent.get_long_term_state_snapshot()

    agent = _make_agent(AdaptiveMPPIAgent, train_adapter, seed=0, device=device)
    for ep_seed in range(1000, 1006):
        _run_continuous_episode(
            train_adapter,
            agent,
            ep_seed=ep_seed,
            max_steps=50,
            eval_mode=False,
            freeze_learning=False,
        )

    snap_before_eval = agent.get_long_term_state_snapshot()
    assert not _snapshots_equal(snap_fresh, snap_before_eval), (
        "get_long_term_state_snapshot() must reflect learned long-term parameters after training"
    )

    eval_adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="mid_episode_shift", seed=77, max_steps=80)
    )
    max_xi_drift = 0.0
    for ep_seed in (50011, 50012):
        ep_res = _run_continuous_episode(
            eval_adapter,
            agent,
            ep_seed=ep_seed,
            max_steps=80,
            eval_mode=True,
            freeze_learning=True,
            collect_xi=True,
        )
        xi_trace = ep_res["xi_trace"]
        assert len(xi_trace) >= 10
        shift_step = _find_shift_step(ep_res["audit"])
        if shift_step is None or not (2 <= shift_step < len(xi_trace) - 2):
            shift_step = len(xi_trace) // 2

        pre_mean = np.mean(np.stack(xi_trace[:shift_step], axis=0), axis=0)
        post_diffs = [float(np.linalg.norm(xi - pre_mean)) for xi in xi_trace[shift_step:]]
        max_xi_drift = max(max_xi_drift, max(post_diffs))

    snap_after_eval = agent.get_long_term_state_snapshot()
    assert _snapshots_equal(snap_before_eval, snap_after_eval), (
        "freeze_learning=True must preserve long-term state snapshot bit-identically"
    )
    assert max_xi_drift > 1e-3, (
        f"Online continuous_xi estimate did not adapt after mid-episode shift (max_drift={max_xi_drift:.6f})"
    )


def test_perturbation_adaptation_adaptive_mppi_beats_fixed_mpc() -> None:
    """Verify adaptive_mppi beats fixed_mpc on unseen_eval_shift and model_free respects freeze."""
    from envs.continuous_physics_adapter import (
        ContinuousPhysicsAdapter,
        ContinuousPhysicsConfig,
        sample_disjoint_eval_seeds_step4b,
    )
    from world_model.continuous_mpc import (
        AdaptiveMPPIAgent,
        FixedMPCAgent,
        ModelFreeSACAgent,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    max_steps = 80
    train_adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="mid_episode_shift", seed=0, max_steps=max_steps)
    )
    eval_adapter = ContinuousPhysicsAdapter(
        ContinuousPhysicsConfig(regime="unseen_eval_shift", seed=0, max_steps=max_steps)
    )

    split_res = _call_compat(
        sample_disjoint_eval_seeds_step4b,
        eval_adapter,
        n_eval=4,
        n_train=10,
        eval_regime="unseen_eval_shift",
        train_regime="mid_episode_shift",
    )
    train_seeds, eval_seeds = split_res[0], split_res[1]
    overlap = split_res[-1]
    assert overlap == 0

    results: dict[str, dict[str, float]] = {}
    for name, cls in (("fixed_mpc", FixedMPCAgent), ("adaptive_mppi", AdaptiveMPPIAgent)):
        agent = _make_agent(cls, train_adapter, seed=0, device=device)
        for s in train_seeds:
            _run_continuous_episode(
                train_adapter,
                agent,
                ep_seed=int(s),
                max_steps=max_steps,
                eval_mode=False,
                freeze_learning=False,
            )

        snap_before = agent.get_long_term_state_snapshot()
        post_costs: list[float] = []
        rec_steps: list[int] = []
        for s in eval_seeds:
            ep = _run_continuous_episode(
                eval_adapter,
                agent,
                ep_seed=int(s),
                max_steps=max_steps,
                eval_mode=True,
                freeze_learning=True,
            )
            assert ep["audit"].get("regime") == "unseen_eval_shift"
            shift_step = _find_shift_step(ep["audit"])
            if shift_step is None:
                shift_step = ep["steps"] // 2
            psc, rs = _compute_post_shift_metrics(ep["costs"], shift_step)
            post_costs.append(psc)
            rec_steps.append(rs)

        snap_after = agent.get_long_term_state_snapshot()
        assert _snapshots_equal(snap_before, snap_after), f"{name} mutated state under freeze_learning=True"
        results[name] = {
            "post_shift_cost": float(np.mean(post_costs)),
            "recovery_steps": float(np.mean(rec_steps)),
        }

    assert (
        results["adaptive_mppi"]["post_shift_cost"] < results["fixed_mpc"]["post_shift_cost"]
    ), f"Expected adaptive_mppi to improve PostShiftCost over fixed_mpc on unseen_eval_shift: {results}"

    # Verify ModelFreeSACAgent baseline contract & freeze_learning=True invariance
    sac_agent = _make_agent(ModelFreeSACAgent, train_adapter, seed=0, device=device)
    for s in train_seeds[:3]:
        _run_continuous_episode(
            train_adapter,
            sac_agent,
            ep_seed=int(s),
            max_steps=40,
            eval_mode=False,
            freeze_learning=False,
        )
    sac_before = sac_agent.get_long_term_state_snapshot()
    _run_continuous_episode(
        eval_adapter,
        sac_agent,
        ep_seed=int(eval_seeds[0]),
        max_steps=40,
        eval_mode=True,
        freeze_learning=True,
    )
    sac_after = sac_agent.get_long_term_state_snapshot()
    assert _snapshots_equal(sac_before, sac_after), "ModelFreeSACAgent violated freeze_learning=True"


def test_step4b_benchmark_cli_help_and_smoke() -> None:
    """Verify benchmark CLI flags via --help and run a fast CPU smoke execution."""
    from step4b_continuous_mpc_benchmark import run_step4b_benchmark

    assert callable(run_step4b_benchmark)

    help_proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(BENCHMARK_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, f"--help failed: {help_proc.stderr}"
    help_text = help_proc.stdout + help_proc.stderr
    for flag in (
        "--seeds",
        "--train-eps",
        "--eval-eps",
        "--max-steps",
        "--device",
        "--permute-actions",
    ):
        assert flag in help_text, f"Missing CLI flag {flag} in step4b_continuous_mpc_benchmark.py"

    smoke_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(BENCHMARK_PATH),
            "--seeds",
            "1",
            "--train-eps",
            "4",
            "--eval-eps",
            "2",
            "--max-steps",
            "50",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke_proc.returncode == 0, (
        f"Smoke benchmark failed (rc={smoke_proc.returncode}):\n"
        f"STDOUT:\n{smoke_proc.stdout}\nSTDERR:\n{smoke_proc.stderr}"
    )
    out = smoke_proc.stdout + smoke_proc.stderr
    for label in (
        "Overlap",
        "PostShiftCost",
        "RecoverySteps",
        "fixed_mpc",
        "model_free",
        "adaptive_mppi",
    ):
        assert label in out, f"Benchmark output missing expected label: {label}"
