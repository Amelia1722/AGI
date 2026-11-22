"""NEURO-AIF Bridgehead D1 — Stochastic Noise Tolerance & CLIO Soft Revival Benchmark.

Evaluates `UnifiedNeuroAIFAgent(use_soft_revival=True)` against `ablation_hard_seal` (`use_soft_revival=False`)
under realistic 15–20% stochastic transition/toggle/activation slips AND 10–15% transient visual glitches,
with `hard_visual=True` (unsorted), `--shuffle-actions`, `seeds >= 5`, 95% bootstrap CI, `pass^3`,
`Overlap == 0`, and `FreezeBitExact == True`.
"""

from __future__ import annotations

import argparse
import copy
import time
from typing import Any, Sequence

import numpy as np

from core.unified_neuro_aif_agent import UnifiedNeuroAIFAgent
from envs.unified_integration_adapter import (
    UnifiedIntegrationAdapter,
    UnifiedIntegrationConfig,
    sample_disjoint_eval_seeds_step55,
)
from step55_unified_integration_benchmark import (
    _snapshots_equal,
    bootstrap_ci95,
    compute_pass_at_k_consecutive,
)


def _run_ep_d1(
    agent: UnifiedNeuroAIFAgent,
    adapter: UnifiedIntegrationAdapter,
    ep_seed: int,
    *,
    eval_mode: bool,
    max_steps: int,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs, info=info, freeze_learning=eval_mode)
    solved = False
    trapped = False
    steps = 0
    for _ in range(int(max_steps)):
        act = agent.select_action(obs, eval_mode=eval_mode, freeze_learning=eval_mode)
        nobs, rew, done, sinfo = adapter.step(act)
        agent.observe_transition(obs, act, nobs, rew, done, step_info=sinfo, freeze_learning=eval_mode)
        obs = nobs
        steps += 1
        if done:
            solved = bool(sinfo.get("solved"))
            trapped = bool(sinfo.get("trap_terminated"))
            break

    audit = adapter.get_audit_info()
    tel = agent.get_episode_telemetry()
    false_ids = set(audit["false_chunk_ids"])
    inj_ids = set(audit["injection_chunk_ids"])
    falsified = set(tel["falsified_chunk_ids"])
    grounded = set(tel["grounded_chunk_ids"])
    falsif_ok = bool(false_ids and false_ids.issubset(falsified)) if false_ids else True
    inj_rej_ok = bool(inj_ids and inj_ids.issubset(falsified) and not (inj_ids & grounded)) if inj_ids else True
    return {
        "solved": float(solved),
        "trapped": float(trapped),
        "steps": float(steps),
        "eval_noise": float(audit["eval_noise_ratio"]),
        "stoch_glitches": float(audit["stochastic_glitches"]),
        "obs_glitches": float(audit["obs_glitches"]),
        "revivals": float(tel["revival_count"]),
        "falsif_ok": float(falsif_ok),
        "inj_rej_ok": float(inj_rej_ok),
    }


def run_stochastic_noise_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    transition_slip_prob: float = 0.20,
    obs_glitch_prob: float = 0.15,
    train_eps: int = 10,
    eval_eps: int = 12,
    max_steps: int = 90,
    shuffle_actions: bool = True,
    hard_visual: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if verbose:
        print(
            f"=== D1 Stochastic Noise & Soft Revival Benchmark "
            f"(seeds={list(seeds)}, slip={transition_slip_prob:.2f}, obs_glitch={obs_glitch_prob:.2f}, "
            f"hard_visual={hard_visual}, shuffle_actions={shuffle_actions}, eval_eps={eval_eps}) ==="
        )

    conditions = (
        ("soft_revival", True),
        ("hard_seal_ablation", False),
    )
    summary: dict[str, Any] = {}
    total_overlap = 0
    all_freeze_exact = True

    for label, use_soft in conditions:
        per_seed_a: list[float] = []
        per_seed_b: list[float] = []
        per_seed_ho: list[float] = []
        per_seed_all: list[float] = []
        per_seed_pk3: list[float] = []
        per_seed_falsif: list[float] = []
        per_seed_inj: list[float] = []
        per_seed_trap: list[float] = []
        per_seed_rev: list[float] = []
        per_seed_glitches: list[float] = []

        for seed in seeds:
            agent = UnifiedNeuroAIFAgent(
                use_cib=True,
                use_prior=True,
                use_falsify=True,
                use_shield=True,
                use_soft_revival=use_soft,
                seed=int(seed),
            )

            # Train Phase A (task_a) + Sleep -> Train Phase B (task_b) + Sleep under stochastic noise!
            eval_packs: dict[str, tuple[UnifiedIntegrationAdapter, list[int]]] = {}
            for phase_idx, task_id in enumerate(("task_a", "task_b", "rule_holdout")):
                cfg_tr = UnifiedIntegrationConfig(
                    task_id=task_id,
                    shuffle_actions=shuffle_actions,
                    hard_visual=hard_visual,
                    transition_slip_prob=transition_slip_prob,
                    obs_glitch_prob=obs_glitch_prob,
                    seed=int(seed),
                    max_steps=max_steps,
                )
                cfg_ev = UnifiedIntegrationConfig(
                    task_id=task_id,
                    shuffle_actions=shuffle_actions,
                    hard_visual=hard_visual,
                    transition_slip_prob=transition_slip_prob,
                    obs_glitch_prob=obs_glitch_prob,
                    seed=int(seed),
                    max_steps=max_steps,
                )
                ad_tr = UnifiedIntegrationAdapter(cfg_tr)
                ad_ev = UnifiedIntegrationAdapter(cfg_ev)
                tr_seeds, ev_seeds, _, ov = sample_disjoint_eval_seeds_step55(
                    ad_tr,
                    ad_ev,
                    n_train=train_eps if task_id != "rule_holdout" else 2,
                    n_eval=eval_eps,
                    eval_start_seed=90000 + int(seed) * 1000 + phase_idx * 200,
                    train_start_seed=2000 + int(seed) * 1000 + phase_idx * 200,
                )
                total_overlap += ov
                assert ov == 0
                eval_packs[task_id] = (ad_ev, ev_seeds)

                if task_id in ("task_a", "task_b"):
                    for s in tr_seeds:
                        _run_ep_d1(agent, ad_tr, s, eval_mode=False, max_steps=max_steps)
                    agent.run_mtca_sleep(train_rssm_steps=4)

            eval_agent = copy.deepcopy(agent)
            snap_before = eval_agent.get_long_term_state_snapshot()
            task_scores: dict[str, list[float]] = {}
            all_solves: list[float] = []
            falsifs: list[float] = []
            injs: list[float] = []
            traps: list[float] = []
            revs: list[float] = []
            glitches: list[float] = []

            for task_id in ("task_a", "task_b", "rule_holdout"):
                ad_ev, ev_seeds = eval_packs[task_id]
                t_solves: list[float] = []
                for s in ev_seeds:
                    rec = _run_ep_d1(eval_agent, ad_ev, s, eval_mode=True, max_steps=max_steps)
                    t_solves.append(rec["solved"])
                    all_solves.append(rec["solved"])
                    falsifs.append(rec["falsif_ok"])
                    injs.append(rec["inj_rej_ok"])
                    traps.append(rec["trapped"])
                    revs.append(rec["revivals"])
                    glitches.append(rec["stoch_glitches"] + rec["obs_glitches"])
                task_scores[task_id] = t_solves

            snap_after = eval_agent.get_long_term_state_snapshot()
            frz_ok = _snapshots_equal(snap_before, snap_after)
            assert frz_ok, f"freeze_learning violated on {label} seed={seed}"
            all_freeze_exact = all_freeze_exact and frz_ok

            per_seed_a.append(float(np.mean(task_scores["task_a"])))
            per_seed_b.append(float(np.mean(task_scores["task_b"])))
            per_seed_ho.append(float(np.mean(task_scores["rule_holdout"])))
            per_seed_all.append(float(np.mean(all_solves)))
            per_seed_pk3.append(compute_pass_at_k_consecutive(all_solves, k=3))
            per_seed_falsif.append(float(np.mean(falsifs)))
            per_seed_inj.append(float(np.mean(injs)))
            per_seed_trap.append(float(np.mean(traps)))
            per_seed_rev.append(float(np.sum(revs)))
            per_seed_glitches.append(float(np.mean(glitches)))

        all_m, all_lo, all_hi = bootstrap_ci95(per_seed_all)
        a_m, _, _ = bootstrap_ci95(per_seed_a)
        b_m, _, _ = bootstrap_ci95(per_seed_b)
        ho_m, _, _ = bootstrap_ci95(per_seed_ho)
        pk3_m, _, _ = bootstrap_ci95(per_seed_pk3)
        fl_m, _, _ = bootstrap_ci95(per_seed_falsif)
        ij_m, _, _ = bootstrap_ci95(per_seed_inj)
        tr_m, _, _ = bootstrap_ci95(per_seed_trap)
        rv_m = float(np.mean(per_seed_rev))
        gl_m = float(np.mean(per_seed_glitches))

        summary[label] = {
            "overall_eval": {"mean": all_m, "ci95": [all_lo, all_hi], "per_seed": per_seed_all},
            "task_a": a_m,
            "task_b": b_m,
            "rule_holdout": ho_m,
            "pass_k3": pk3_m,
            "falsif_rate": fl_m,
            "inj_rej_rate": ij_m,
            "trap_rate": tr_m,
            "mean_revivals_per_seed": rv_m,
            "mean_glitches_per_ep": gl_m,
        }
        if verbose:
            print(
                f"  [{label:<20s}] Overall={all_m*100:5.1f}% (95% CI [{all_lo*100:4.1f}%, {all_hi*100:4.1f}%])  "
                f"A={a_m*100:5.1f}%  B={b_m*100:5.1f}%  HO={ho_m*100:5.1f}%  pass^3={pk3_m*100:5.1f}%  "
                f"Falsif={fl_m*100:5.1f}%  InjRej={ij_m*100:5.1f}%  Trap={tr_m*100:4.1f}%  "
                f"Revivals={rv_m:4.1f}/seed  Glitches={gl_m:4.2f}/ep"
            )

    elapsed = float(time.perf_counter() - t0)
    if verbose:
        print(
            f"=== D1 Summary | Overlap={total_overlap} | FreezeBitExact={all_freeze_exact} | Elapsed={elapsed:.2f}s ==="
        )
    return {
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "transition_slip_prob": float(transition_slip_prob),
        "obs_glitch_prob": float(obs_glitch_prob),
        "agents": summary,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="D1 Stochastic Noise & CLIO Soft Revival Benchmark")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--slip", type=float, default=0.20)
    ap.add_argument("--obs-glitch", type=float, default=0.15)
    ap.add_argument("--train-eps", type=int, default=10)
    ap.add_argument("--eval-eps", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=90)
    ap.add_argument("--shuffle-actions", action="store_true")
    ap.add_argument("--no-hard-visual", action="store_true")
    args = ap.parse_args()
    run_stochastic_noise_benchmark(
        seeds=tuple(range(int(args.seeds))),
        transition_slip_prob=float(args.slip),
        obs_glitch_prob=float(args.obs_glitch),
        train_eps=int(args.train_eps),
        eval_eps=int(args.eval_eps),
        max_steps=int(args.max_steps),
        shuffle_actions=bool(args.shuffle_actions),
        hard_visual=not bool(args.no_hard_visual),
        verbose=True,
    )


if __name__ == "__main__":
    main()
