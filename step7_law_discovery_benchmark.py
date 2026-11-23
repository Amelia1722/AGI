"""NEURO-AIF Step 7 — 5-Seed Benchmark: Symbolic Law / Conservation Discovery, EFE Crucial Experiments & Multi-Regime Bank.

Compares 4 fair conditions across 5 independent seeds (standard & `--permute-channels`) with 95% CI and `pass^3`:
1. `fixed_model`
2. `mlp_residual` (PyTorch 2-layer MLP residual baseline)
3. `random_intervention` (same Symbolic MDL discoverer without EFE Crucial Experiments)
4. `step7_full` (Residual Separator + Symbolic MDL + EFE Crucial Experiments + Multi-Regime Sleep Bank)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.symbolic_law_discovery_agent import Step7LawDiscoveryAgent
from envs.symbolic_law_discovery_env import SymbolicLawPhysicsEnv

CONDITIONS: tuple[str, ...] = (
    "fixed_model",
    "mlp_residual",
    "random_intervention",
    "step7_full",
)

LAW_REGIMES: tuple[str, ...] = (
    "nonlinear_drag",
    "coupled_energy_field",
    "law_holdout_lorentz_sat",
)


def bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1 or float(arr.std()) == 0.0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def run_benchmark(*, num_seeds: int = 5, permute_channels: bool = False, verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(range(int(num_seeds)))

    total_overlap = 0
    freeze_all_exact = True
    ckpt_all_exact = True

    metrics: dict[str, dict[str, list[float]]] = {
        c: {
            "ood_rmse_all": [],
            "ood_rmse_holdout": [],
            "exact_recovery": [],
            "trials": [],
            "false_discovery": [],
            "exo_excluded": [],
            "pass3_recovery": [],
        }
        for c in CONDITIONS
    }
    conservation_rel_stds: list[float] = []
    conservation_found: list[float] = []
    switch_acc_list: list[float] = []
    switch_ood_rmses: list[float] = []

    sandbox_tmp_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_tmp_root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        # Generate all 4 regime environments & datasets for this seed
        envs = {
            reg: SymbolicLawPhysicsEnv(reg, seed=seed, permute_channels=permute_channels)
            for reg in SymbolicLawPhysicsEnv.REGIMES
        }
        datasets = {}
        for reg, env in envs.items():
            ds, ov = env.generate_dataset(n_passive=28, n_ood=64)
            total_overlap += ov
            datasets[reg] = ds

        for cond in CONDITIONS:
            agent = Step7LawDiscoveryAgent(mode=cond, max_experiments=18, probe_bound=2.2, seed=seed)

            # 1. Pure Exogenous Noise Control Gate
            ds_noise = datasets["pure_exo_noise"]
            out_noise = agent.discover_and_evaluate(
                regime_id="pure_exo_noise",
                passive_s=ds_noise.passive_s,
                passive_u=ds_noise.passive_u,
                passive_r=ds_noise.passive_r,
                probe_fn=envs["pure_exo_noise"].probe_experiment,
                ood_s=ds_noise.ood_s,
                ood_u=ds_noise.ood_u,
                ood_r_true=ds_noise.ood_r_true,
                true_terms_for_audit=ds_noise.true_active_terms_hint,
            )
            metrics[cond]["false_discovery"].append(1.0 if out_noise.anomaly_detected else 0.0)

            # 2. Law Discovery across Dev Regimes + Sealed Law Hold-out
            seed_exact_hits = 0
            for reg in LAW_REGIMES:
                ds = datasets[reg]
                out = agent.discover_and_evaluate(
                    regime_id=reg,
                    passive_s=ds.passive_s,
                    passive_u=ds.passive_u,
                    passive_r=ds.passive_r,
                    probe_fn=envs[reg].probe_experiment,
                    ood_s=ds.ood_s,
                    ood_u=ds.ood_u,
                    ood_r_true=ds.ood_r_true,
                    true_terms_for_audit=ds.true_active_terms_hint,
                    unforced_traj_s=ds.unforced_traj_s,
                )
                metrics[cond]["ood_rmse_all"].append(out.ood_rmse)
                if reg == "law_holdout_lorentz_sat":
                    metrics[cond]["ood_rmse_holdout"].append(out.ood_rmse)
                metrics[cond]["exact_recovery"].append(1.0 if out.exact_terms_recovered else 0.0)
                metrics[cond]["trials"].append(float(out.trials_used))
                metrics[cond]["exo_excluded"].append(1.0 if (ds.exo_channel_idx in out.excluded_exo_channels) else 0.0)
                if out.exact_terms_recovered:
                    seed_exact_hits += 1

                if cond == "step7_full" and reg == "coupled_energy_field" and out.conservation is not None:
                    conservation_found.append(1.0 if out.conservation.discovered else 0.0)
                    conservation_rel_stds.append(float(out.conservation.relative_std))

            seed_rec_p = seed_exact_hits / float(len(LAW_REGIMES))
            metrics[cond]["pass3_recovery"].append(seed_rec_p ** 3)

            # 3. D3 Multi-Regime Sleep Consolidation, Safe Checkpoint & Abrupt Switching Test (`step7_full`)
            if cond == "step7_full":
                agent.run_sleep_consolidation()

                if seed == 0:
                    snap0 = agent.get_long_term_state_snapshot()
                    with tempfile.TemporaryDirectory(dir=sandbox_tmp_root, prefix="s7_ckpt_") as td:
                        cp = Path(td) / "step7.safe.ckpt"
                        agent.save_checkpoint(cp)
                        reloaded = Step7LawDiscoveryAgent(mode="step7_full", seed=seed)
                        reloaded.load_checkpoint(cp)
                        if reloaded.get_long_term_state_snapshot() != snap0:
                            ckpt_all_exact = False
                        agent = reloaded

                # Frozen abrupt switching across all 3 stored physics regimes using ONLY a 3-point context window!
                agent.set_eval_frozen(True)
                snap_eval_before = agent.get_long_term_state_snapshot()
                for reg in LAW_REGIMES:
                    ds = datasets[reg]
                    # 3-point observation window from OOD/probe domain to identify active regime
                    win_s = ds.ood_s[:3]
                    win_u = ds.ood_u[:3]
                    win_r = ds.ood_r_true[:3]
                    q_s = ds.ood_s[3:]
                    q_u = ds.ood_u[3:]
                    q_r = ds.ood_r_true[3:]
                    pred_q, chosen_key = agent.predict_with_regime_bank(win_s, win_u, win_r, q_s, q_u)
                    expected_key = "|".join(sorted(ds.true_active_terms_hint))
                    switch_acc_list.append(1.0 if chosen_key == expected_key else 0.0)
                    switch_ood_rmses.append(float(np.sqrt(np.mean((q_r - pred_q) ** 2))))
                snap_eval_after = agent.get_long_term_state_snapshot()
                if snap_eval_after != snap_eval_before:
                    freeze_all_exact = False

    summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        m = metrics[cond]
        rmse_m, rmse_lo, rmse_hi = bootstrap_ci(m["ood_rmse_all"])
        ho_m, ho_lo, ho_hi = bootstrap_ci(m["ood_rmse_holdout"])
        rec_m, rec_lo, rec_hi = bootstrap_ci(m["exact_recovery"])
        tr_m, tr_lo, tr_hi = bootstrap_ci(m["trials"])
        fdr_m = float(np.mean(m["false_discovery"]))
        exo_m = float(np.mean(m["exo_excluded"]))
        p3_m = float(np.mean(m["pass3_recovery"]))
        summary[cond] = {
            "ood_rmse": round(rmse_m, 4),
            "ood_rmse_ci95": [round(rmse_lo, 4), round(rmse_hi, 4)],
            "holdout_ood_rmse": round(ho_m, 4),
            "holdout_ood_ci95": [round(ho_lo, 4), round(ho_hi, 4)],
            "exact_recovery": round(rec_m, 4),
            "exact_recovery_ci95": [round(rec_lo, 4), round(rec_hi, 4)],
            "mean_trials": round(tr_m, 2),
            "trials_ci95": [round(tr_lo, 2), round(tr_hi, 2)],
            "false_discovery_rate": round(fdr_m, 4),
            "exo_exclusion_rate": round(exo_m, 4),
            "pass3_recovery": round(p3_m, 4),
        }

    full = summary["step7_full"]
    mlp = summary["mlp_residual"]
    rnd = summary["random_intervention"]
    fix = summary["fixed_model"]

    cons_rate = float(np.mean(conservation_found)) if conservation_found else 0.0
    cons_rel = float(np.mean(conservation_rel_stds)) if conservation_rel_stds else 1.0
    sw_acc = float(np.mean(switch_acc_list)) if switch_acc_list else 0.0
    sw_rmse = float(np.mean(switch_ood_rmses)) if switch_ood_rmses else 999.0

    ood_red_vs_mlp = 1.0 - (full["ood_rmse"] / max(1e-9, mlp["ood_rmse"]))

    gates = {
        "zero_false_discovery_and_exo_excluded": (
            full["false_discovery_rate"] == 0.0 and full["exo_exclusion_rate"] == 1.0
        ),
        "ood_beats_mlp_and_fixed": (
            full["ood_rmse"] < 0.10
            and full["holdout_ood_rmse"] < 0.10
            and ood_red_vs_mlp >= 0.75
            and full["ood_rmse"] < fix["ood_rmse"]
        ),
        "exact_recovery_ge_90": full["exact_recovery"] >= 0.90 and full["pass3_recovery"] >= 0.80,
        "efe_fewer_trials_than_random": full["mean_trials"] <= 0.65 * rnd["mean_trials"],
        "conservation_law_discovered": cons_rate >= 0.90 and cons_rel < 0.05,
        "multi_regime_switch_pass": sw_acc >= 0.95 and sw_rmse < 0.10,
        "invariants_pass": (total_overlap == 0 and freeze_all_exact and ckpt_all_exact),
    }

    report = {
        "num_seeds": int(num_seeds),
        "permute_channels": bool(permute_channels),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overlap": total_overlap,
        "freeze_bit_exact": freeze_all_exact,
        "ckpt_exact": ckpt_all_exact,
        "ood_reduction_vs_mlp": round(ood_red_vs_mlp, 4),
        "conservation": {"discovery_rate": round(cons_rate, 4), "mean_rel_std": round(cons_rel, 6)},
        "multi_regime_switch": {"switch_acc": round(sw_acc, 4), "switch_ood_rmse": round(sw_rmse, 5)},
        "summary": summary,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }

    if verbose:
        tag = "PERMUTED" if permute_channels else "STANDARD"
        print(
            f"\n=== NEURO-AIF Step 7 Benchmark [{tag}] ({num_seeds} seeds, Overlap={total_overlap}, "
            f"FreezeBitExact={freeze_all_exact}, CkptExact={ckpt_all_exact}, Elapsed={report['elapsed_sec']}s) ==="
        )
        hdr = f"{'Condition':<21} | {'OOD_RMSE':>8} {'95%CI':>15} | {'Holdout':>8} | {'ExactRec':>8} | {'Trials':>6} {'95%CI':>12} | {'FDR':>5} | {'ExoEx':>5} | {'pass^3':>6}"
        print(hdr)
        print("-" * len(hdr))
        for cond in CONDITIONS:
            s = summary[cond]
            ci_r = f"[{s['ood_rmse_ci95'][0]:5.3f},{s['ood_rmse_ci95'][1]:6.3f}]"
            ci_t = f"[{s['trials_ci95'][0]:4.1f},{s['trials_ci95'][1]:4.1f}]"
            print(
                f"{cond:<21} | {s['ood_rmse']:8.4f} {ci_r:>15} | {s['holdout_ood_rmse']:8.4f} | "
                f"{s['exact_recovery']*100:7.1f}% | {s['mean_trials']:6.2f} {ci_t:>12} | "
                f"{s['false_discovery_rate']*100:4.0f}% | {s['exo_exclusion_rate']*100:4.0f}% | {s['pass3_recovery']*100:5.1f}%"
            )
        print(
            f"\nOOD Error Reduction vs MLP: {ood_red_vs_mlp*100:.1f}% | "
            f"Conservation Law: {cons_rate*100:.1f}% (RelStd={cons_rel:.5f}) | "
            f"D3 Multi-Regime Switch: Acc={sw_acc*100:.1f}%, OOD_RMSE={sw_rmse:.5f}"
        )
        print(f"Gates: {gates}")
        print(f"VERDICT: {'PASS' if report['all_gates_pass'] else 'FAIL'}")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEURO-AIF Step 7 Symbolic Law Discovery & EFE Crucial Experiment Benchmark")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--permute-channels", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    rep = run_benchmark(num_seeds=args.seeds, permute_channels=args.permute_channels, verbose=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
