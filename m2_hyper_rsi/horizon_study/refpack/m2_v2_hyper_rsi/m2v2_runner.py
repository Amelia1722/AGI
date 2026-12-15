"""Phase M2 v2: Step 0 Verification Runner + Stage 2 Hold-out Statistical Harness (`m2v2_runner.py`).

- `--mode step0` (default): Executes Step 0 with 0 external API calls and 0 sealed Hold-out reads.
  Saves atomic JSON report to `sandbox_outputs/m2_v2_hyper_rsi/step0_verification_seed0.json`.
- `--mode stage2`: Executes Stage M2V2-2 (0 external API calls) with SHA-256 0-byte immutability
  proof across 5 arms (E_0, E_uniform, E_flat_best, E_best_ablated, E_best) x seeds on both
  Domain B (R3-I) and Domain A (R3-E), exact 2^N two-sided paired sign-flip permutation tests,
  M3 mock compatibility (G-M2V2-4), and 6-decimal determinism verification.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from adapter_m3_mock import M3MockAdapter
from adapter_r3e import R3EAdapter
from adapter_r3i import R3IAdapter
from contracts import (
    BudgetExceededError,
    ContractViolationError,
    FeedbackPacket,
    ImmutableEnvAPI,
    audit_hyper_engine_code,
)
import hyper_engine_e0
import hyper_engine_uniform

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
R3I_TRAIN8_PATH = REPO_ROOT / "r3i_symbolic" / "data" / "train8_sym_worlds.json"
R3E_TRAIN4_PATH = REPO_ROOT / "r3e_multigen" / "data" / "train4_hard.json"
R3I_HOLDOUT16B_PATH = REPO_ROOT / "r3i_symbolic" / "data" / "holdout16b_sym_worlds_sealed.json"
R3E_HOLDOUT16_PATH = REPO_ROOT / "r3e_multigen" / "data" / "holdout16_hard_sealed.json"
OUT_DIR = REPO_ROOT / "sandbox_outputs" / "m2_v2_hyper_rsi"

# Frozen M1 reference scores from AUDIT_LOG_NEURO_RSI.md (§5.47, §5.65, §5.68)
M1_REFERENCES = {
    "r3i_train8_v_rsi_i2": 64.91,
    "r3i_holdout16b_v_rsi_i2": 43.86,
    "r3e_holdout16_v_flat_r1": 22.38,
    "r3e_holdout16_v_rsi_r1": 64.89,
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_engine_module(path: Path, alias: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load engine module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run_engine"):
        raise RuntimeError(f"Engine module {path} missing run_engine(env_api, budget, seed)")
    return mod


def exact_paired_permutation_test(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    """Exact 2^N two-sided paired sign-flip permutation test (for Stage 2 Hold-out 16)."""
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    diffs = [float(b) - float(a) for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    obs = sum(diffs) / n
    extreme = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        val = sum(s * d for s, d in zip(signs, diffs)) / n
        if abs(val) >= abs(obs) - 1e-12:
            extreme += 1
    return {
        "n": n,
        "mean_diff_b_minus_a": round(obs, 6),
        "p_value_two_sided": extreme / total,
        "wins_b": sum(1 for d in diffs if d > 1e-12),
        "losses_b": sum(1 for d in diffs if d < -1e-12),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-12),
    }


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _run_destructive_tests(r3i_adapter: R3IAdapter) -> dict[str, bool]:
    # 1. Budget +1 -> BudgetExceededError
    env_b = ImmutableEnvAPI(r3i_adapter, max_evals=1, max_wall_sec=60.0)
    ids = env_b.get_initial_pool()
    _ = env_b.evaluate(ids[0])
    t1_budget = False
    try:
        env_b.evaluate(ids[0])
    except BudgetExceededError:
        t1_budget = True

    # 2. Missing/invalid DisclosureRecord -> ContractViolationError
    t2_disclosure = False
    try:
        bad_pkt = FeedbackPacket(
            candidate_id="bad",
            score_mean=0.0,
            score_per_task={"E1": 0.0},
            calibration_loss=None,
            overconf_rate=None,
            wall_ms=1.0,
            ast_stmts=1,
            disclosure=None,  # type: ignore[arg-type]
        )
        bad_pkt.validate()
    except ContractViolationError:
        t2_disclosure = True

    # 3. R3-I Phase 2 experiment() -> ProtocolViolationError
    t3_phase2 = r3i_adapter.run_phase2_isolation_self_test()

    # 4. Dummy if-only fake E_1 -> G-M2V2-2 FAIL
    fake_if_code = """
def run_engine(env_api, budget, seed):
    delta_stmts = 150
    if delta_stmts > 120:
        return None
    return None
"""
    audit_res = audit_hyper_engine_code(fake_if_code, require_structural_evolution=True)
    t4_fake_if_rejected = (not audit_res["passed"]) and any(
        "magic_if_rejection_guard" in v for v in audit_res["violations"]
    )

    return {
        "budget_exceeded_error_fired": t1_budget,
        "contract_violation_error_fired": t2_disclosure,
        "protocol_violation_error_fired": t3_phase2,
        "fake_if_only_rejected_by_g_m2v2_2": t4_fake_if_rejected,
    }


def _eval_engine(
    engine_mod: Any,
    adapter_cls: Any,
    dataset_path: Path,
    budget: int,
    seed: int,
    *,
    max_wall_sec: float = 60.0,
) -> dict[str, Any]:
    adapter = adapter_cls(dataset_path, seed=seed)
    env = ImmutableEnvAPI(adapter, max_evals=budget, max_wall_sec=max_wall_sec)
    t0 = time.perf_counter()
    out = engine_mod.run_engine(env, budget=budget, seed=seed)
    elapsed_sec = round(time.perf_counter() - t0, 4)

    init_pkts = env.eval_history[: len(adapter.get_initial_pool())]
    init_mean = round(sum(p.score_mean for p in init_pkts) / max(1, len(init_pkts)), 6)
    best_pkt = next(p for p in env.eval_history if p.candidate_id == out.best_candidate_id)
    return {
        "best_candidate_id": out.best_candidate_id,
        "init_pool_mean": init_mean,
        "best_score_mean": best_pkt.score_mean,
        "gain_over_init": round(best_pkt.score_mean - init_mean, 6),
        "best_score_per_task": best_pkt.score_per_task,
        "calibration_loss": best_pkt.calibration_loss,
        "overconf_rate": best_pkt.overconf_rate,
        "crash_count": best_pkt.disclosure.crash_count,
        "timeout_count": best_pkt.disclosure.timeout_count,
        "budget_used": env.budget_used,
        "elapsed_sec": elapsed_sec,
        "graph_trace": out.graph_trace,
        "ledger_entries": len(env.ledger_records()),
    }


def run_step0(budget_r3i: int = 24, budget_r3e: int = 24, seed: int = 0) -> dict[str, Any]:
    r3i_probe = R3IAdapter(R3I_TRAIN8_PATH, seed=seed)
    destructive = _run_destructive_tests(r3i_probe)

    e0_code = (THIS_DIR / "hyper_engine_e0.py").read_text(encoding="utf-8")
    eu_code = (THIS_DIR / "hyper_engine_uniform.py").read_text(encoding="utf-8")
    audit_e0 = audit_hyper_engine_code(e0_code, require_structural_evolution=False)
    audit_eu = audit_hyper_engine_code(eu_code, require_structural_evolution=False)

    r3i_e0 = _eval_engine(hyper_engine_e0, R3IAdapter, R3I_TRAIN8_PATH, budget_r3i, seed)
    r3i_eu = _eval_engine(hyper_engine_uniform, R3IAdapter, R3I_TRAIN8_PATH, budget_r3i, seed)
    r3e_e0 = _eval_engine(hyper_engine_e0, R3EAdapter, R3E_TRAIN4_PATH, budget_r3e, seed)
    r3e_eu = _eval_engine(hyper_engine_uniform, R3EAdapter, R3E_TRAIN4_PATH, budget_r3e, seed)

    r3i_e0_rep = _eval_engine(hyper_engine_e0, R3IAdapter, R3I_TRAIN8_PATH, budget_r3i, seed)
    r3i_eu_rep = _eval_engine(hyper_engine_uniform, R3IAdapter, R3I_TRAIN8_PATH, budget_r3i, seed)
    r3e_e0_rep = _eval_engine(hyper_engine_e0, R3EAdapter, R3E_TRAIN4_PATH, budget_r3e, seed)
    r3e_eu_rep = _eval_engine(hyper_engine_uniform, R3EAdapter, R3E_TRAIN4_PATH, budget_r3e, seed)

    determinism = {
        "r3i_e0_exact_6dp": abs(r3i_e0["best_score_mean"] - r3i_e0_rep["best_score_mean"]) < 1e-6,
        "r3i_eu_exact_6dp": abs(r3i_eu["best_score_mean"] - r3i_eu_rep["best_score_mean"]) < 1e-6,
        "r3e_e0_exact_6dp": abs(r3e_e0["best_score_mean"] - r3e_e0_rep["best_score_mean"]) < 1e-6,
        "r3e_eu_exact_6dp": abs(r3e_eu["best_score_mean"] - r3e_eu_rep["best_score_mean"]) < 1e-6,
    }

    m3_e0_env = ImmutableEnvAPI(M3MockAdapter(n_tasks=8, seed=seed), max_evals=16, max_wall_sec=30.0)
    m3_e0_out = hyper_engine_e0.run_engine(m3_e0_env, budget=16, seed=seed)
    m3_eu_env = ImmutableEnvAPI(M3MockAdapter(n_tasks=8, seed=seed), max_evals=16, max_wall_sec=30.0)
    m3_eu_out = hyper_engine_uniform.run_engine(m3_eu_env, budget=16, seed=seed)
    m3_mock = {
        "e0_ok": bool(m3_e0_out.best_candidate_id),
        "e0_best_score": next(p.score_mean for p in m3_e0_env.eval_history if p.candidate_id == m3_e0_out.best_candidate_id),
        "eu_ok": bool(m3_eu_out.best_candidate_id),
        "eu_best_score": next(p.score_mean for p in m3_eu_env.eval_history if p.candidate_id == m3_eu_out.best_candidate_id),
    }

    all_passed = (
        all(destructive.values())
        and audit_e0["passed"]
        and audit_eu["passed"]
        and all(determinism.values())
        and m3_mock["e0_ok"]
        and m3_mock["eu_ok"]
        and r3i_e0["elapsed_sec"] < 60.0
        and r3i_eu["elapsed_sec"] < 60.0
        and r3e_e0["elapsed_sec"] < 60.0
        and r3e_eu["elapsed_sec"] < 60.0
    )

    report = {
        "rev": "1.2",
        "mode": "step0",
        "platform": platform.platform(),
        "external_api_calls": 0,
        "sealed_holdout_touched": False,
        "step0_all_passed": all_passed,
        "destructive_tests": destructive,
        "static_audits": {"E_0": audit_e0, "E_uniform": audit_eu},
        "domain_b_r3i_train8": {"E_0": r3i_e0, "E_uniform": r3i_eu},
        "domain_a_r3e_train4_hard": {"E_0": r3e_e0, "E_uniform": r3e_eu},
        "m1_reference_comparison": M1_REFERENCES,
        "determinism_6dp": determinism,
        "m3_mock_compatibility": m3_mock,
    }
    _save_atomic(OUT_DIR / f"step0_verification_seed{seed}.json", report)
    return report


def run_stage2_holdout(
    e_best_path: Path,
    e_ablated_path: Path,
    e_flat_path: Path,
    *,
    r3i_dataset: Path = R3I_HOLDOUT16B_PATH,
    r3e_dataset: Path = R3E_HOLDOUT16_PATH,
    budget: int = 56,
    seeds: tuple[int, ...] = (0, 1, 2),
    max_wall_sec: float = 60.0,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Stage M2V2-2 (0 API): 0-byte transfer evaluation + exact 2^N paired permutation tests."""
    arm_paths: dict[str, Path] = {
        "E_0": THIS_DIR / "hyper_engine_e0.py",
        "E_uniform": THIS_DIR / "hyper_engine_uniform.py",
        "E_flat_best": Path(e_flat_path),
        "E_best_ablated": Path(e_ablated_path),
        "E_best": Path(e_best_path),
    }

    pre_hashes = {name: _sha256_file(p) for name, p in arm_paths.items()}
    mods = {name: _load_engine_module(p, f"m2v2_arm_{name}") for name, p in arm_paths.items()}

    audits = {
        "E_best": audit_hyper_engine_code(arm_paths["E_best"].read_text(encoding="utf-8"), require_structural_evolution=True),
        "E_flat_best": audit_hyper_engine_code(arm_paths["E_flat_best"].read_text(encoding="utf-8"), require_structural_evolution=False),
        "E_best_ablated": audit_hyper_engine_code(arm_paths["E_best_ablated"].read_text(encoding="utf-8"), require_structural_evolution=False),
    }

    def _eval_domain(adapter_cls: Any, ds_path: Path) -> dict[str, Any]:
        per_arm_runs: dict[str, list[dict[str, Any]]] = {name: [] for name in arm_paths}
        for s in seeds:
            for name, mod in mods.items():
                per_arm_runs[name].append(
                    _eval_engine(mod, adapter_cls, ds_path, budget=budget, seed=s, max_wall_sec=max_wall_sec)
                )

        arm_summary: dict[str, Any] = {}
        task_keys = sorted(per_arm_runs["E_best"][0]["best_score_per_task"].keys())
        per_task_means: dict[str, list[float]] = {}

        for name, runs in per_arm_runs.items():
            t_means = [
                round(sum(r["best_score_per_task"][tk] for r in runs) / len(runs), 6)
                for tk in task_keys
            ]
            per_task_means[name] = t_means
            arm_summary[name] = {
                "mean_score": round(sum(r["best_score_mean"] for r in runs) / len(runs), 6),
                "seed_scores": [r["best_score_mean"] for r in runs],
                "per_task_mean": dict(zip(task_keys, t_means)),
                "max_elapsed_sec": max(r["elapsed_sec"] for r in runs),
                "total_crashes": sum(r["crash_count"] for r in runs),
                "total_timeouts": sum(r["timeout_count"] for r in runs),
                "seed0_graph_trace": runs[0]["graph_trace"],
            }

        perm_tests: dict[str, Any] = {}
        for opp in ("E_0", "E_uniform", "E_flat_best", "E_best_ablated"):
            perm_tests[f"E_best_vs_{opp}"] = exact_paired_permutation_test(
                per_task_means[opp], per_task_means["E_best"]
            )

        # 6-decimal determinism repeat check on E_best (seed 0)
        rep0 = _eval_engine(mods["E_best"], adapter_cls, ds_path, budget=budget, seed=seeds[0], max_wall_sec=max_wall_sec)
        det_ok = abs(rep0["best_score_mean"] - per_arm_runs["E_best"][0]["best_score_mean"]) < 1e-6

        return {
            "dataset": ds_path.name,
            "n_tasks": len(task_keys),
            "arms": arm_summary,
            "permutation_tests": perm_tests,
            "e_best_seed0_determinism_6dp": det_ok,
        }

    dom_b = _eval_domain(R3IAdapter, Path(r3i_dataset))
    dom_a = _eval_domain(R3EAdapter, Path(r3e_dataset))

    # G-M2V2-4: M3 mock compatibility on E_best (0-byte unmodified)
    m3_env = ImmutableEnvAPI(M3MockAdapter(n_tasks=8, seed=seeds[0]), max_evals=16, max_wall_sec=30.0)
    m3_out = mods["E_best"].run_engine(m3_env, budget=16, seed=seeds[0])
    m3_best = next(p for p in m3_env.eval_history if p.candidate_id == m3_out.best_candidate_id)
    m3_compat = {
        "passed": bool(m3_out.best_candidate_id) and m3_best.disclosure.crash_count == 0,
        "best_score_mean": m3_best.score_mean,
        "calibration_loss": m3_best.calibration_loss,
        "overconf_rate": m3_best.overconf_rate,
    }

    post_hashes = {name: _sha256_file(p) for name, p in arm_paths.items()}
    zero_byte_immutable = (pre_hashes == post_hashes)

    # Gate checks (p < 0.01 against E_0, E_uniform, E_flat_best on both domains)
    def _domain_gate_pass(dom: dict[str, Any]) -> bool:
        pts = dom["permutation_tests"]
        e_best_arm = dom["arms"]["E_best"]
        return (
            all(pts[f"E_best_vs_{opp}"]["p_value_two_sided"] < 0.01 and pts[f"E_best_vs_{opp}"]["mean_diff_b_minus_a"] > 0.0 for opp in ("E_0", "E_uniform", "E_flat_best"))
            and pts["E_best_vs_E_best_ablated"]["mean_diff_b_minus_a"] > 0.0
            and e_best_arm["total_crashes"] == 0
            and e_best_arm["total_timeouts"] == 0
            and dom["e_best_seed0_determinism_6dp"]
        )

    report = {
        "rev": "1.2",
        "mode": "stage2_holdout",
        "platform": platform.platform(),
        "external_api_calls": 0,
        "budget": budget,
        "seeds": list(seeds),
        "zero_byte_immutable_sha256": zero_byte_immutable,
        "sha256_pre": pre_hashes,
        "sha256_post": post_hashes,
        "static_audits": audits,
        "domain_b_r3i": dom_b,
        "domain_a_r3e": dom_a,
        "g_m2v2_4_m3_mock": m3_compat,
        "gate_summary": {
            "g_m2v2_2_ast_passed": audits["E_best"]["passed"],
            "g_m2v2_3_domain_b_passed": _domain_gate_pass(dom_b),
            "g_m2v2_3_domain_a_passed": _domain_gate_pass(dom_a),
            "g_m2v2_4_m3_passed": m3_compat["passed"],
            "zero_byte_sha256_verified": zero_byte_immutable,
        },
    }
    target_out = Path(output_path) if output_path is not None else (OUT_DIR / "stage2_holdout_verification.json")
    _save_atomic(target_out, report)
    return report


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase M2 v2 Step 0 & Stage 2 Runner (0 external API calls)")
    ap.add_argument("--mode", choices=("step0", "stage2"), default="step0")
    ap.add_argument("--budget", type=int, default=56)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--e-best", type=str, default="")
    ap.add_argument("--e-ablated", type=str, default="")
    ap.add_argument("--e-flat", type=str, default="")
    ap.add_argument("--r3i-dataset", type=str, default=str(R3I_HOLDOUT16B_PATH))
    ap.add_argument("--r3e-dataset", type=str, default=str(R3E_HOLDOUT16_PATH))
    ap.add_argument("--output", type=str, default="")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.mode == "step0":
        rep = run_step0(budget_r3i=24, budget_r3e=24, seed=0)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        if not (args.e_best and args.e_ablated and args.e_flat):
            raise SystemExit("--mode stage2 requires --e-best, --e-ablated, and --e-flat")
        seed_tuple = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        rep = run_stage2_holdout(
            e_best_path=Path(args.e_best),
            e_ablated_path=Path(args.e_ablated),
            e_flat_path=Path(args.e_flat),
            r3i_dataset=Path(args.r3i_dataset),
            r3e_dataset=Path(args.r3e_dataset),
            budget=args.budget,
            seeds=seed_tuple,
            output_path=Path(args.output) if args.output else None,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
