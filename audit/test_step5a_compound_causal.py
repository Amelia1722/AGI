"""Audit-Proof Invariant Tests for Step 5A Multi-Object Compound Causal Learning & Adaptive Sparse Factor Graph Inference."""

from __future__ import annotations

import dataclasses
import inspect
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_STEP5A_PATH = REPO_ROOT / "SPEC_STEP5A.md"
BENCHMARK_PATH = REPO_ROOT / "step5a_compound_causal_benchmark.py"

FORBIDDEN_EXACT_KEYS = frozenset(
    {
        "rule",
        "rules",
        "rule_mode",
        "rule_type",
        "rule_expr",
        "rule_expression",
        "oracle",
        "ground_truth",
        "and_or",
        "and_or_type",
        "required",
        "required_objects",
        "required_objs",
        "required_indices",
        "required_categories",
        "required_vars",
        "layout_fp",
        "layout_fingerprint",
        "fingerprint",
        "seed",
        "raw_seed",
        "ep_seed",
        "action_perm",
        "_action_perm",
        "solution",
    }
)

FORBIDDEN_KEY_SUBSTRINGS = (
    "oracle",
    "ground_truth",
    "layout_fp",
    "fingerprint",
    "action_perm",
    "and_or",
    "rule_mode",
    "rule_expr",
    "rule_type",
    "required_obj",
    "required_idx",
    "required_cat",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _call_compat(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _assert_no_cheat_public_info(
    info: Any,
    *,
    audit_fp: str | None = None,
    path: str = "info",
) -> None:
    """Recursively verify public env info leaks no rule, oracle, seed, perm, or fingerprint."""
    if isinstance(info, dict):
        for k, v in info.items():
            key_l = str(k).lower()
            assert key_l not in FORBIDDEN_EXACT_KEYS, f"Forbidden No-Cheat key leaked at {path}.{k}"
            for sub in FORBIDDEN_KEY_SUBSTRINGS:
                assert sub not in key_l, f"Forbidden No-Cheat substring {sub!r} leaked at {path}.{k}"
            _assert_no_cheat_public_info(v, audit_fp=audit_fp, path=f"{path}.{k}")
    elif isinstance(info, (list, tuple)):
        for idx, item in enumerate(info):
            _assert_no_cheat_public_info(item, audit_fp=audit_fp, path=f"{path}[{idx}]")
    elif isinstance(info, str):
        val_l = info.lower()
        if audit_fp is not None:
            assert audit_fp not in val_l, f"Layout fingerprint value leaked at {path}"
        for leaked_mode in ("and_or_mix", "empty_hand_and"):
            assert leaked_mode not in val_l, f"Rule mode value {leaked_mode!r} leaked at {path}"


def _snapshots_equal(a: Any, b: Any) -> bool:
    """Bit-exact recursive equality for nested numpy arrays, mappings, sequences, and dataclasses."""
    if type(a) is not type(b):
        return False
    if a is None or isinstance(a, (bytes, bytearray, str, int, bool, np.bool_, np.integer)):
        return bool(a == b)
    if isinstance(a, (float, np.floating)):
        fa, fb = float(a), float(b)
        return (math.isnan(fa) and math.isnan(fb)) or (fa == fb)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_snapshots_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_snapshots_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (set, frozenset)):
        return a == b
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return all(
            _snapshots_equal(getattr(a, f.name), getattr(b, f.name))
            for f in dataclasses.fields(a)
        )
    return bool(a == b)


def _sample_disjoint_seeds(
    rule_mode: str,
    *,
    train_n_objects: int,
    eval_n_objects: int,
    n_train: int,
    n_eval: int,
    shuffle_actions: bool = False,
    seed: int = 0,
    max_steps: int = 50,
) -> tuple[Any, Any, list[int], list[int], int]:
    """Create train/eval adapters and sample Eval-first Overlap == 0 seeds."""
    from envs.compound_causal_adapter import (
        CompoundCausalAdapter,
        CompoundCausalConfig,
        sample_disjoint_eval_seeds_step5a,
    )

    train_adapter = CompoundCausalAdapter(
        CompoundCausalConfig(
            rule_mode=rule_mode,
            n_objects=train_n_objects,
            shuffle_actions=shuffle_actions,
            seed=seed,
            max_steps=max_steps,
        )
    )
    eval_adapter = CompoundCausalAdapter(
        CompoundCausalConfig(
            rule_mode=rule_mode,
            n_objects=eval_n_objects,
            shuffle_actions=shuffle_actions,
            seed=seed,
            max_steps=max_steps,
        )
    )

    sig = inspect.signature(sample_disjoint_eval_seeds_step5a)
    param_names = list(sig.parameters.keys())
    if len(param_names) >= 2 and "train" in param_names[0] and "eval" in param_names[1]:
        split_res = _call_compat(
            sample_disjoint_eval_seeds_step5a,
            train_adapter,
            eval_adapter,
            n_train=n_train,
            n_eval=n_eval,
        )
    elif len(param_names) >= 1 and param_names[0] in ("adapter", "env", "train_adapter"):
        split_res = _call_compat(
            sample_disjoint_eval_seeds_step5a,
            train_adapter,
            eval_adapter=eval_adapter,
            n_train=n_train,
            n_eval=n_eval,
            train_n_objects=train_n_objects,
            eval_n_objects=eval_n_objects,
            train_objects=train_n_objects,
            eval_objects=eval_n_objects,
        )
    else:
        split_res = _call_compat(
            sample_disjoint_eval_seeds_step5a,
            rule_mode=rule_mode,
            n_train=n_train,
            n_eval=n_eval,
            train_n_objects=train_n_objects,
            eval_n_objects=eval_n_objects,
            train_objects=train_n_objects,
            eval_objects=eval_n_objects,
            n_objects=train_n_objects,
            shuffle_actions=shuffle_actions,
            seed=seed,
            max_steps=max_steps,
        )

    assert isinstance(split_res, tuple) and len(split_res) in (3, 4), (
        f"Expected (train_seeds, eval_seeds[, eval_fps], overlap), got {type(split_res)}"
    )
    train_seeds = [int(s) for s in split_res[0]]
    eval_seeds = [int(s) for s in split_res[1]]
    overlap = int(split_res[-1])
    return train_adapter, eval_adapter, train_seeds, eval_seeds, overlap


def _make_agent(agent_cls: type[Any], adapter: Any, *, seed: int = 0) -> Any:
    obs_shape = getattr(adapter, "obs_shape", None)
    obs_dim = int(np.prod(obs_shape)) if obs_shape is not None else None
    n_objects = getattr(adapter, "n_objects", getattr(getattr(adapter, "cfg", None), "n_objects", 5))
    return _call_compat(
        agent_cls,
        n_actions=int(adapter.n_actions),
        obs_shape=obs_shape,
        obs_dim=obs_dim,
        n_objects=int(n_objects),
        seed=seed,
    )


def _get_agent_belief(agent: Any, obs: np.ndarray) -> Any:
    sig = inspect.signature(agent.get_belief)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
    if len(required_pos) >= 1:
        return agent.get_belief(obs)
    return agent.get_belief()


def _run_episode(
    adapter: Any,
    agent: Any,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=int(ep_seed))
    _call_compat(agent.reset_episode, obs, info, freeze_learning=freeze_learning)

    solved = False
    steps = 0
    for _ in range(max_steps):
        action = int(_call_compat(agent.select_action, obs, eval_mode=eval_mode))
        assert 0 <= action < int(adapter.n_actions)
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
        steps += 1
        obs = nobs
        if isinstance(step_info, dict):
            if "solved" in step_info:
                solved = solved or bool(step_info["solved"])
            elif "success" in step_info:
                solved = solved or bool(step_info["success"])
            elif "goal_reached" in step_info:
                solved = solved or bool(step_info["goal_reached"])
            elif float(reward) > 0.0:
                solved = True
        elif float(reward) > 0.0:
            solved = True
        if done:
            break

    belief = _get_agent_belief(agent, obs)
    return {"solved": bool(solved), "steps": steps, "belief": belief}


def _extract_rule_vars(rule: Any) -> frozenset[int]:
    for attr in ("var_indices", "variables", "vars", "factor_indices", "precond_vars", "inputs", "indices"):
        val = getattr(rule, attr, None)
        if val is not None:
            return frozenset(int(x) for x in val)
    v_i = getattr(rule, "var_i", None)
    v_j = getattr(rule, "var_j", None)
    if v_i is not None:
        return frozenset([int(v_i)] if v_j is None else [int(v_i), int(v_j)])
    raise AssertionError(f"Could not extract variable indices from CausalRuleNode: {rule!r}")


def _extract_rule_type(rule: Any) -> str:
    for attr in ("rule_type", "logic_op", "op", "kind", "operator", "combinator"):
        val = getattr(rule, attr, None)
        if isinstance(val, str) and val:
            return val.lower()
    raise AssertionError(f"Could not extract rule_type from CausalRuleNode: {rule!r}")


def _induce_rules_and_schemas(
    inducer: Any,
    features: np.ndarray,
    outcomes: np.ndarray,
    *,
    action_id: int = 0,
) -> tuple[list[Any], list[Any]]:
    induce_fn = None
    for name in ("induce", "induce_rules", "fit", "fit_rules", "learn_rules"):
        fn = getattr(inducer, name, None)
        if callable(fn):
            induce_fn = fn
            break
    assert induce_fn is not None, "CompoundCausalInducer must expose an induce/induce_rules/fit method"

    sig = inspect.signature(induce_fn)
    params = list(sig.parameters.keys())
    kw: dict[str, Any] = {}
    if "action_id" in params:
        kw["action_id"] = action_id
    if "target_id" in params:
        kw["target_id"] = 0
    if "target_var" in params:
        kw["target_var"] = 0

    raw_res = induce_fn(features, outcomes, **kw)
    if isinstance(raw_res, tuple) and len(raw_res) == 2:
        rules, schemas = list(raw_res[0]), list(raw_res[1])
        return rules, schemas

    rules = list(raw_res)
    schemas: list[Any] = []
    for export_name in (
        "export_operator_schemas",
        "to_operator_schemas",
        "export_schemas",
        "get_operator_schemas",
    ):
        export_fn = getattr(inducer, export_name, None)
        if callable(export_fn):
            esig = inspect.signature(export_fn)
            eparams = [
                p
                for p in esig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            required = [p for p in eparams if p.default is inspect.Parameter.empty]
            if len(required) >= 1:
                schemas = list(_call_compat(export_fn, rules, action_id=action_id))
            else:
                schemas = list(_call_compat(export_fn, rules=rules, action_id=action_id))
            break

    if not schemas:
        for rule in rules:
            for r_export in ("to_operator_schema", "export_operator_schema"):
                fn = getattr(rule, r_export, None)
                if callable(fn):
                    schemas.append(_call_compat(fn, action_id=action_id))
                    break

    return rules, schemas


def _unpack_synthetic_graph(graph_obj: Any, n_nodes: int) -> tuple[list[Any], dict[int, int], np.ndarray | None]:
    """Extract `(factors, var_dims, ref_marginals)` from `build_synthetic_cyclic_factor_graph` output."""
    factors: list[Any] | None = None
    var_dims: dict[int, int] | None = None
    ref_raw: Any = None

    if isinstance(graph_obj, dict):
        factors = list(graph_obj["factors"])
        if "var_dims" in graph_obj:
            vd = graph_obj["var_dims"]
            var_dims = dict(vd) if isinstance(vd, dict) else {i: int(d) for i, d in enumerate(vd)}
        for k in ("exact_marginals", "reference_marginals", "ref_marginals", "ground_truth_marginals", "marginals"):
            if k in graph_obj and graph_obj[k] is not None:
                ref_raw = graph_obj[k]
                break
    elif isinstance(graph_obj, tuple):
        if len(graph_obj) == 2:
            a, b = graph_obj
            if isinstance(a, (list, tuple)) and (not a or not isinstance(a[0], (int, np.integer))):
                factors, ref_raw = list(a), b
            else:
                if isinstance(a, dict):
                    var_dims = {int(k): int(v) for k, v in a.items()}
                factors = list(b)
        elif len(graph_obj) >= 3:
            a, b, c = graph_obj[0], graph_obj[1], graph_obj[2]
            if isinstance(a, (list, tuple)) and (not a or not isinstance(a[0], (int, np.integer))):
                factors = list(a)
                if isinstance(b, dict) and all(isinstance(v, (int, np.integer)) for v in b.values()):
                    var_dims = {int(k): int(v) for k, v in b.items()}
                    ref_raw = c
                else:
                    ref_raw = b
            else:
                if isinstance(a, dict):
                    var_dims = {int(k): int(v) for k, v in a.items()}
                elif isinstance(a, (list, tuple)):
                    var_dims = {i: int(d) for i, d in enumerate(a)}
                factors = list(b)
                ref_raw = c
    elif isinstance(graph_obj, list):
        factors = list(graph_obj)
    else:
        factors = list(getattr(graph_obj, "factors"))
        vd = getattr(graph_obj, "var_dims", None)
        if vd is not None:
            var_dims = dict(vd) if isinstance(vd, dict) else {i: int(d) for i, d in enumerate(vd)}
        for attr in ("exact_marginals", "reference_marginals", "ref_marginals", "marginals"):
            val = getattr(graph_obj, attr, None)
            if val is not None:
                ref_raw = val
                break

    assert factors is not None and len(factors) > 0, "Synthetic cyclic factor graph must contain FactorNodes"
    if var_dims is None:
        var_dims = {i: 2 for i in range(n_nodes)}
    ref_arr = _marginals_to_array(ref_raw, n_nodes) if ref_raw is not None else None
    return factors, var_dims, ref_arr


def _marginals_to_array(marginals: Any, n_nodes: int) -> np.ndarray:
    if isinstance(marginals, dict):
        rows = [np.asarray(marginals[i], dtype=np.float64).reshape(-1) for i in range(n_nodes)]
        return np.stack(rows, axis=0)
    arr = np.asarray(marginals, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == n_nodes:
        return np.stack([1.0 - arr, arr], axis=-1)
    assert arr.ndim == 2 and arr.shape[0] == n_nodes, f"Unexpected marginals shape {arr.shape} for n_nodes={n_nodes}"
    return arr


def _run_factor_graph_inference(
    factors: list[Any],
    var_dims: dict[int, int],
    *,
    mode: str,
    exact_node_limit: int = 30,
) -> Any:
    from core.compound_causal_graph import AdaptiveFactorGraphInference

    engine = _call_compat(
        AdaptiveFactorGraphInference,
        exact_node_limit=exact_node_limit,
        mode=mode,
    )
    infer_fn = None
    for name in ("infer", "run", "solve", "compute_marginals", "query"):
        fn = getattr(engine, name, None)
        if callable(fn):
            infer_fn = fn
            break
    assert infer_fn is not None, "AdaptiveFactorGraphInference must expose an infer/run/solve method"

    sig = inspect.signature(infer_fn)
    params = list(sig.parameters.keys())
    if params and params[0] in ("n_vars", "n_nodes", "num_vars", "num_nodes"):
        return _call_compat(
            infer_fn,
            len(var_dims),
            factors,
            var_dims=var_dims,
            mode=mode,
        )
    return _call_compat(
        infer_fn,
        factors,
        n_vars=len(var_dims),
        n_nodes=len(var_dims),
        num_vars=len(var_dims),
        var_dims=var_dims,
        mode=mode,
    )


def _collect_keys_recursive(obj: Any, target_lower: set[str], out: list[Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in target_lower:
                out.append(v)
            _collect_keys_recursive(v, target_lower, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_keys_recursive(item, target_lower, out)


def test_spec_step5a_documentation_complete() -> None:
    """Verify SPEC_STEP5A.md exists and documents all required Step 5A specifications and gates."""
    assert SPEC_STEP5A_PATH.is_file(), "SPEC_STEP5A.md must exist at workspace root"
    text = SPEC_STEP5A_PATH.read_text(encoding="utf-8")
    assert len(text.strip()) > 300

    required_tokens = [
        "envs/compound_causal_adapter.py",
        "core/compound_causal_graph.py",
        "step5a_compound_causal_benchmark.py",
        "RULE_MODES",
        "and_or_mix",
        "empty_hand_and",
        "n_objects",
        "shuffle_actions",
        "Synergy",
        "I(Succ; Z_i, Z_j)",
        "30",
        "O(E)",
        "single_precond",
        "compound_causal",
        "damped_svmp",
        "adaptive",
        "freeze_learning",
        "SHA-256",
        "Overlap == 0",
    ]
    for token in required_tokens:
        assert token in text, f"SPEC_STEP5A.md missing required token: {token}"

    text_l = text.lower()
    assert "no-cheat" in text_l or "no cheat" in text_l
    assert "sum-product" in text_l or "sum product" in text_l
    assert "damped svmp" in text_l or "loopy bp" in text_l
    assert "eval-first" in text_l or "eval first" in text_l
    assert "max-degree" in text_l or "max_degree" in text_l or "sparsity" in text_l
    assert "reversible" in text_l
    assert "unseen" in text_l


def test_adapter_no_cheat_sha256_and_eval_first_disjoint_split() -> None:
    """Verify No-Cheat isolation, raw-seed-free SHA-256 fingerprints, and Eval-first Overlap == 0 splits."""
    from envs.compound_causal_adapter import (
        RULE_MODES,
        CompoundCausalAdapter,
        CompoundCausalConfig,
    )

    assert tuple(RULE_MODES) == ("and", "or", "and_or_mix", "empty_hand_and")

    # Fixed n_actions across variable n_objects
    a4 = CompoundCausalAdapter(CompoundCausalConfig(rule_mode="and", n_objects=4, seed=0, max_steps=30))
    a5 = CompoundCausalAdapter(CompoundCausalConfig(rule_mode="and", n_objects=5, seed=0, max_steps=30))
    a8 = CompoundCausalAdapter(CompoundCausalConfig(rule_mode="and", n_objects=8, seed=0, max_steps=30))
    assert a4.n_actions == a5.n_actions == a8.n_actions and a5.n_actions >= 4

    for mode in RULE_MODES:
        for shuffle_actions in (False, True):
            adapter = CompoundCausalAdapter(
                CompoundCausalConfig(
                    rule_mode=mode,
                    n_objects=5,
                    shuffle_actions=shuffle_actions,
                    seed=7,
                    max_steps=30,
                )
            )
            obs, info = adapter.reset(seed=101)
            fp1 = adapter.get_layout_fingerprint_for_audit()
            audit = adapter.get_audit_info()

            assert isinstance(obs, np.ndarray) and np.all(np.isfinite(obs))
            assert isinstance(info, dict)
            assert isinstance(audit, dict) and len(audit) > 0
            assert isinstance(fp1, str) and HEX64_RE.match(fp1) is not None
            _assert_no_cheat_public_info(info, audit_fp=fp1, path=f"reset[{mode},shuf={shuffle_actions}]")

            for step_i in range(min(15, adapter.n_actions * 2)):
                act = step_i % adapter.n_actions
                nobs, rew, done, step_info = adapter.step(act)
                assert isinstance(nobs, np.ndarray) and np.all(np.isfinite(nobs))
                assert isinstance(rew, (int, float, np.number)) and math.isfinite(float(rew))
                assert isinstance(done, (bool, np.bool_))
                assert isinstance(step_info, dict)
                _assert_no_cheat_public_info(
                    step_info,
                    audit_fp=fp1,
                    path=f"step[{mode},shuf={shuffle_actions},t={step_i}]",
                )
                if done:
                    break

            # Determinism for identical layout
            adapter.reset(seed=101)
            fp2 = adapter.get_layout_fingerprint_for_audit()
            assert fp1 == fp2

            # Fingerprint must exclude raw seed / cfg.seed / _action_perm
            other_adapter = CompoundCausalAdapter(
                CompoundCausalConfig(
                    rule_mode=mode,
                    n_objects=5,
                    shuffle_actions=not shuffle_actions,
                    seed=999,
                    max_steps=30,
                )
            )
            other_adapter.reset(seed=101)
            assert other_adapter.get_layout_fingerprint_for_audit() == fp1

            # Audit fingerprint payload (if exposed) must not contain raw seed
            for payload_key in ("fingerprint_payload", "layout_payload", "fp_payload"):
                if payload_key in audit and isinstance(audit[payload_key], dict):
                    for k in audit[payload_key]:
                        assert "seed" not in str(k).lower(), f"Raw seed leaked into {payload_key}"

            # Changing internal episode seed without changing layout must not alter recomputed fp
            for seed_attr in ("_ep_seed", "_seed"):
                if hasattr(adapter, seed_attr):
                    orig_seed = getattr(adapter, seed_attr)
                    try:
                        setattr(adapter, seed_attr, int(orig_seed) + 123456)
                        recomp_fn = getattr(adapter, "_compute_layout_fingerprint", None)
                        if callable(recomp_fn):
                            assert recomp_fn() == fp1
                        assert adapter.get_layout_fingerprint_for_audit() == fp1
                    finally:
                        setattr(adapter, seed_attr, orig_seed)

            # Distinct layouts should yield distinct fingerprints across a range of seeds
            distinct_fps = set()
            for s in range(200, 208):
                adapter.reset(seed=s)
                distinct_fps.add(adapter.get_layout_fingerprint_for_audit())
            assert len(distinct_fps) >= 4, "Layout fingerprint appears degenerate/constant"

    # Eval-first disjoint split: same n_objects (5 -> 5) and unseen n_objects (5 -> 8)
    for train_n, eval_n in ((5, 5), (5, 8)):
        t_ad, e_ad, train_seeds, eval_seeds, overlap = _sample_disjoint_seeds(
            "and_or_mix",
            train_n_objects=train_n,
            eval_n_objects=eval_n,
            n_train=12,
            n_eval=6,
            seed=0,
            max_steps=30,
        )
        assert overlap == 0
        assert len(train_seeds) == 12
        assert len(eval_seeds) == 6

        train_fps: set[str] = set()
        for s in train_seeds:
            t_ad.reset(seed=s)
            fp = t_ad.get_layout_fingerprint_for_audit()
            assert HEX64_RE.match(fp) is not None
            train_fps.add(fp)

        eval_fps: set[str] = set()
        for s in eval_seeds:
            e_ad.reset(seed=s)
            fp = e_ad.get_layout_fingerprint_for_audit()
            assert HEX64_RE.match(fp) is not None
            eval_fps.add(fp)

        assert len(eval_fps) == 6
        assert len(train_fps & eval_fps) == 0


def test_action_permutation_invariance_bit_exact() -> None:
    """Verify aligned rollouts under shuffle_actions=True produce bit-exact identical trajectories."""
    from envs.compound_causal_adapter import (
        RULE_MODES,
        CompoundCausalAdapter,
        CompoundCausalConfig,
    )

    for mode in RULE_MODES:
        unshuf = CompoundCausalAdapter(
            CompoundCausalConfig(rule_mode=mode, n_objects=5, shuffle_actions=False, seed=11, max_steps=30)
        )
        shuf = CompoundCausalAdapter(
            CompoundCausalConfig(rule_mode=mode, n_objects=5, shuffle_actions=True, seed=11, max_steps=30)
        )
        assert unshuf.n_actions == shuf.n_actions

        perm = [int(x) for x in shuf._action_perm]
        assert sorted(perm) == list(range(shuf.n_actions))
        assert perm != list(range(shuf.n_actions)), "shuffle_actions=True must produce a non-identity _action_perm"
        inv_perm = {canonical: idx for idx, canonical in enumerate(perm)}

        obs_u, _ = unshuf.reset(seed=321)
        obs_s, _ = shuf.reset(seed=321)
        assert np.array_equal(obs_u, obs_s), f"Initial obs mismatch for mode={mode}"

        rng = np.random.default_rng(55)
        canonical_seq = [int(x) for x in rng.integers(0, unshuf.n_actions, size=24)]
        for a_canon in canonical_seq:
            a_shuf = inv_perm[a_canon]
            assert perm[a_shuf] == a_canon
            obs_u, rew_u, done_u, _ = unshuf.step(a_canon)
            obs_s, rew_s, done_s, _ = shuf.step(a_shuf)
            assert np.array_equal(obs_u, obs_s), f"Aligned obs diverged on mode={mode}"
            assert float(rew_u) == float(rew_s), f"Aligned reward diverged on mode={mode}"
            assert bool(done_u) == bool(done_s), f"Aligned done diverged on mode={mode}"
            if done_u:
                break

        # Confirm raw unmapped actions physically diverge
        unshuf.reset(seed=321)
        shuf.reset(seed=321)
        diverged = False
        for a_raw in range(unshuf.n_actions * 3):
            act = a_raw % unshuf.n_actions
            ou, _, du, _ = unshuf.step(act)
            os_, _, ds, _ = shuf.step(act)
            if not np.array_equal(ou, os_) or du != ds:
                diverged = True
                break
            if du or ds:
                break
        assert diverged, f"shuffle_actions=True did not alter unmapped dynamics on mode={mode}"


def test_compound_causal_inducer_synergy_and_operator_schemas() -> None:
    """Verify single-factor MI first, Synergy-triggered 2-var AND/OR induction, sparsity, and OperatorSchema export."""
    from core.compound_causal_graph import CausalRuleNode, CompoundCausalInducer
    from neuro_aif_general_planner import OperatorSchema

    rng = np.random.default_rng(42)
    n_samples, n_vars = 500, 6
    z = rng.integers(0, 2, size=(n_samples, n_vars), dtype=np.int32)

    # 1. Pure AND dataset: y = Z_1 AND Z_4
    y_and = (z[:, 1] & z[:, 4]).astype(np.int32)
    inducer_and = _call_compat(CompoundCausalInducer, max_degree=2)
    and_rules, and_schemas = _induce_rules_and_schemas(inducer_and, z, y_and, action_id=2)
    assert len(and_rules) >= 1
    assert all(isinstance(r, CausalRuleNode) for r in and_rules)
    assert any(_extract_rule_type(r) == "and" and _extract_rule_vars(r) == frozenset({1, 4}) for r in and_rules), (
        f"Expected AND rule on {{1, 4}}, got {and_rules!r}"
    )
    assert all(len(_extract_rule_vars(r)) <= 2 for r in and_rules), "max_degree=2 sparsity violated"
    assert len(and_schemas) >= 1 and all(isinstance(s, OperatorSchema) for s in and_schemas)

    # 2. Pure OR dataset: y = Z_0 OR Z_3
    y_or = (z[:, 0] | z[:, 3]).astype(np.int32)
    inducer_or = _call_compat(CompoundCausalInducer, max_degree=2)
    or_rules, or_schemas = _induce_rules_and_schemas(inducer_or, z, y_or, action_id=3)
    assert len(or_rules) >= 1
    assert all(isinstance(r, CausalRuleNode) for r in or_rules)
    assert any(_extract_rule_type(r) == "or" and _extract_rule_vars(r) == frozenset({0, 3}) for r in or_rules), (
        f"Expected OR rule on {{0, 3}}, got {or_rules!r}"
    )
    assert all(len(_extract_rule_vars(r)) <= 2 for r in or_rules), "max_degree=2 sparsity violated"
    assert len(or_schemas) >= 1 and all(isinstance(s, OperatorSchema) for s in or_schemas)

    # 3. Single-factor dataset: y = Z_2 (zero synergy -> induces 'single', not spurious 'and'/'or')
    y_single = z[:, 2].astype(np.int32)
    inducer_single = _call_compat(CompoundCausalInducer, max_degree=2)
    single_rules, single_schemas = _induce_rules_and_schemas(inducer_single, z, y_single, action_id=1)
    assert len(single_rules) >= 1
    assert all(isinstance(r, CausalRuleNode) for r in single_rules)
    assert any(_extract_rule_type(r) == "single" and _extract_rule_vars(r) == frozenset({2}) for r in single_rules), (
        f"Expected single rule on {{2}}, got {single_rules!r}"
    )
    assert not any(_extract_rule_type(r) in ("and", "or") for r in single_rules), (
        f"Single-factor data should not induce spurious 2-var AND/OR rules: {single_rules!r}"
    )
    assert len(single_schemas) >= 1 and all(isinstance(s, OperatorSchema) for s in single_schemas)


def test_adaptive_factor_graph_inference_exact_and_damped_svmp() -> None:
    """Verify exact Sum-Product VE for N <= 30 (MAE == 0.0) and Damped SVMP for cyclic N > 30."""
    from core.compound_causal_graph import (
        FactorNode,
        InferenceResult,
        build_synthetic_cyclic_factor_graph,
    )

    # Small graphs (N <= 30): adaptive selects 'exact' and matches exact with MAE == 0.0
    for n_small in (10, 14):
        graph_obj = _call_compat(build_synthetic_cyclic_factor_graph, n_nodes=n_small, seed=n_small)
        factors, var_dims, _ = _unpack_synthetic_graph(graph_obj, n_small)
        assert all(isinstance(f, FactorNode) for f in factors)

        res_exact = _run_factor_graph_inference(factors, var_dims, mode="exact", exact_node_limit=30)
        res_adapt = _run_factor_graph_inference(factors, var_dims, mode="adaptive", exact_node_limit=30)
        assert isinstance(res_exact, InferenceResult)
        assert isinstance(res_adapt, InferenceResult)
        assert res_exact.backend_used == "exact"
        assert res_adapt.backend_used == "exact"
        assert res_adapt.converged is True
        assert math.isfinite(float(res_adapt.elapsed_ms)) and float(res_adapt.elapsed_ms) >= 0.0

        m_exact = _marginals_to_array(res_exact.marginals, n_small)
        m_adapt = _marginals_to_array(res_adapt.marginals, n_small)
        assert np.all(np.isfinite(m_adapt))
        assert np.all(m_adapt >= -1e-9) and np.all(m_adapt <= 1.0 + 1e-9)
        assert np.allclose(np.sum(m_adapt, axis=-1), 1.0, atol=1e-5)

        mae = float(np.mean(np.abs(m_adapt - m_exact)))
        assert mae == 0.0, f"Expected exact MAE == 0.0 for N={n_small}, got {mae}"

        # Also validate damped_svmp accuracy against exact reference on small cyclic graph
        res_svmp = _run_factor_graph_inference(factors, var_dims, mode="damped_svmp", exact_node_limit=30)
        assert isinstance(res_svmp, InferenceResult)
        assert res_svmp.backend_used == "damped_svmp"
        assert res_svmp.converged is True
        m_svmp = _marginals_to_array(res_svmp.marginals, n_small)
        assert np.all(np.isfinite(m_svmp))
        assert np.allclose(np.sum(m_svmp, axis=-1), 1.0, atol=1e-5)
        svmp_mae = float(np.mean(np.abs(m_svmp - m_exact)))
        assert svmp_mae < 0.10, f"Damped SVMP MAE too large on cyclic N={n_small}: {svmp_mae:.4f}"

    # Large cyclic graphs (N > 30): adaptive selects 'damped_svmp' O(E) with bounded MAE < 0.10
    for n_large in (40, 60):
        graph_obj = _call_compat(build_synthetic_cyclic_factor_graph, n_nodes=n_large, seed=n_large)
        factors, var_dims, ref_marginals = _unpack_synthetic_graph(graph_obj, n_large)
        assert all(isinstance(f, FactorNode) for f in factors)

        res_adapt = _run_factor_graph_inference(factors, var_dims, mode="adaptive", exact_node_limit=30)
        assert isinstance(res_adapt, InferenceResult)
        assert res_adapt.backend_used == "damped_svmp"
        assert res_adapt.converged is True
        assert math.isfinite(float(res_adapt.elapsed_ms)) and float(res_adapt.elapsed_ms) >= 0.0

        m_adapt = _marginals_to_array(res_adapt.marginals, n_large)
        assert np.all(np.isfinite(m_adapt))
        assert np.all(m_adapt >= -1e-9) and np.all(m_adapt <= 1.0 + 1e-9)
        assert np.allclose(np.sum(m_adapt, axis=-1), 1.0, atol=1e-5)

        if ref_marginals is not None:
            mae_large = float(np.mean(np.abs(m_adapt - ref_marginals)))
            assert mae_large < 0.10, f"Damped SVMP MAE >= 0.10 on cyclic N={n_large}: {mae_large:.4f}"


def test_control_performance_unseen_objects_and_freeze_immutability() -> None:
    """Verify CompoundCausalEFEAgent beats SinglePreconditionBaselineAgent, generalizes 5->8, and obeys freeze_learning."""
    from core.compound_causal_graph import (
        CompoundCausalEFEAgent,
        SinglePreconditionBaselineAgent,
    )
    from neuro_aif_general_planner import FactorBelief

    scenarios = [
        ("and", 5, 5, False),
        ("or", 5, 5, False),
        ("empty_hand_and", 5, 5, False),
        ("and", 5, 8, False),
    ]
    n_train, n_eval, max_steps = 24, 8, 50

    for rule_mode, train_n, eval_n, shuffle_actions in scenarios:
        train_adapter, eval_adapter, train_seeds, eval_seeds, overlap = _sample_disjoint_seeds(
            rule_mode,
            train_n_objects=train_n,
            eval_n_objects=eval_n,
            n_train=n_train,
            n_eval=n_eval,
            shuffle_actions=shuffle_actions,
            seed=0,
            max_steps=max_steps,
        )
        assert overlap == 0

        eval_scores: dict[str, float] = {}
        for label, agent_cls in (
            ("single_precond", SinglePreconditionBaselineAgent),
            ("compound_causal", CompoundCausalEFEAgent),
        ):
            agent = _make_agent(agent_cls, train_adapter, seed=0)
            snap_init = agent.get_long_term_state_snapshot()

            for s in train_seeds:
                _run_episode(
                    train_adapter,
                    agent,
                    ep_seed=s,
                    max_steps=max_steps,
                    eval_mode=False,
                    freeze_learning=False,
                )

            snap_before_eval = agent.get_long_term_state_snapshot()
            assert not _snapshots_equal(snap_init, snap_before_eval), (
                f"{label} snapshot did not change after training on {rule_mode} ({train_n}->{eval_n})"
            )

            solves: list[bool] = []
            for s in eval_seeds:
                ep = _run_episode(
                    eval_adapter,
                    agent,
                    ep_seed=s,
                    max_steps=max_steps,
                    eval_mode=True,
                    freeze_learning=True,
                )
                belief = ep["belief"]
                assert isinstance(belief, FactorBelief)
                assert np.all(np.isfinite(belief.discrete_factors))
                assert np.all(np.isfinite(belief.factor_conf))
                solves.append(ep["solved"])

            snap_after_eval = agent.get_long_term_state_snapshot()
            assert _snapshots_equal(snap_before_eval, snap_after_eval), (
                f"{label} mutated long-term state under freeze_learning=True on {rule_mode} ({train_n}->{eval_n})"
            )
            eval_scores[label] = float(np.mean(solves))

        assert eval_scores["compound_causal"] > eval_scores["single_precond"], (
            f"Expected compound_causal > single_precond on {rule_mode} ({train_n}->{eval_n}): {eval_scores}"
        )
        assert eval_scores["compound_causal"] >= 0.50, (
            f"Expected compound_causal EvalSolve >= 0.50 on {rule_mode} ({train_n}->{eval_n}): {eval_scores}"
        )

    # Verify CompoundCausalEFEAgent learns and solves under shuffle_actions=True with freeze immutability
    t_shuf, e_shuf, shuf_train, shuf_eval, shuf_overlap = _sample_disjoint_seeds(
        "and",
        train_n_objects=5,
        eval_n_objects=5,
        n_train=24,
        n_eval=6,
        shuffle_actions=True,
        seed=3,
        max_steps=50,
    )
    assert shuf_overlap == 0
    shuf_agent = _make_agent(CompoundCausalEFEAgent, t_shuf, seed=3)
    for s in shuf_train:
        _run_episode(t_shuf, shuf_agent, ep_seed=s, max_steps=50, eval_mode=False, freeze_learning=False)

    snap_shuf_before = shuf_agent.get_long_term_state_snapshot()
    shuf_solves: list[bool] = []
    for s in shuf_eval:
        ep = _run_episode(e_shuf, shuf_agent, ep_seed=s, max_steps=50, eval_mode=True, freeze_learning=True)
        assert isinstance(ep["belief"], FactorBelief)
        shuf_solves.append(ep["solved"])
    snap_shuf_after = shuf_agent.get_long_term_state_snapshot()

    assert _snapshots_equal(snap_shuf_before, snap_shuf_after), "freeze_learning=True violated under shuffle_actions"
    assert float(np.mean(shuf_solves)) >= 0.50, (
        f"CompoundCausalEFEAgent failed to solve under shuffle_actions=True: EvalSolve={np.mean(shuf_solves):.2f}"
    )


def test_step5a_benchmark_cli_help_and_inprocess_smoke() -> None:
    """Verify benchmark CLI exposes all 7 required flags and in-process smoke run meets Step 5A gates."""
    from step5a_compound_causal_benchmark import run_step5a_benchmark

    assert callable(run_step5a_benchmark)

    help_proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(BENCHMARK_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0, f"--help failed: {help_proc.stderr}"
    help_text = help_proc.stdout + help_proc.stderr
    for flag in (
        "--seeds",
        "--train-eps",
        "--eval-eps",
        "--max-steps",
        "--shuffle-actions",
        "--train-objects",
        "--eval-objects",
    ):
        assert flag in help_text, f"Missing CLI flag {flag} in step5a_compound_causal_benchmark.py"

    result = _call_compat(
        run_step5a_benchmark,
        seeds=(0,),
        train_eps=10,
        eval_eps=4,
        max_steps=40,
        train_objects=5,
        eval_objects=8,
        rule_modes=("and", "or"),
        small_graph_sizes=(8,),
        large_graph_sizes=(36,),
    )
    assert isinstance(result, dict)
    assert "part1_control" in result and result["part1_control"]
    assert "part2_inference" in result and result["part2_inference"]

    overlaps: list[Any] = []
    _collect_keys_recursive(result, {"overlap"}, overlaps)
    assert len(overlaps) >= 1, "Benchmark result must report Overlap"
    assert all(int(v) == 0 for v in overlaps), f"Expected Overlap == 0 across benchmark, got {overlaps}"

    freeze_flags: list[Any] = []
    _collect_keys_recursive(result, {"freezebitexact", "freeze_bit_exact", "freeze_exact"}, freeze_flags)
    assert len(freeze_flags) >= 1, "Benchmark result must report FreezeBitExact"
    assert all(bool(v) is True for v in freeze_flags), (
        f"Expected FreezeBitExact == True across benchmark, got {freeze_flags}"
    )
