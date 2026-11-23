"""NEURO-AIF G3/D6 — Third-Party Official Crafter (ICLR 2022) Benchmark & Strong Baseline Comparison.

Compares `neuro_aif_crafter` (Zero-Hardcoding Equivariant Causal Active Inference) directly against
strong external GPU-accelerated RL baselines (`random`, `ppo_cnn`, `dyna_wm_dqn`) on official `crafter 1.8.3`
under IDENTICAL environment interaction budgets, reporting:
- Official Hafner (ICLR 2022) Crafter Geometric Score (%) with 95% bootstrap CI across `seeds >= 5`
- Mean Achievements Unlocked / episode, Mean Episode Return, and `pass^3` (>= 4 achievements unlocked)
- Per-Achievement Unlock Rate breakdown across all 22 standard Crafter achievements
- `Overlap == 0` (eval-first SHA-256 initial-world fingerprinting)
- `FreezeBitExact == True` (strict `freeze_learning=True` snapshot verification)
- `--shuffle-actions` permutation invariance across all 17 discrete actions
"""

from __future__ import annotations

import argparse
import copy
import time
from typing import Any, Sequence

import numpy as np
import torch

from core.crafter_baselines import (
    DynaWorldModelDQNCrafterAgent,
    PPOCNNCrafterAgent,
    RandomCrafterAgent,
)
from core.crafter_neuro_aif_agent import CrafterNeuroAIFAgent
from envs.crafter_blackbox_adapter import (
    CrafterBlackBoxAdapter,
    compute_crafter_score,
    sample_disjoint_crafter_seeds,
)
from step55_unified_integration_benchmark import (
    _snapshots_equal,
    bootstrap_ci95,
    compute_pass_at_k_consecutive,
)


def _make_agent(label: str, *, n_actions: int, seed: int) -> Any:
    if label == "random":
        return RandomCrafterAgent(n_actions=n_actions, seed=seed)
    if label == "ppo_cnn":
        return PPOCNNCrafterAgent(n_actions=n_actions, seed=seed)
    if label == "dyna_wm_dqn":
        return DynaWorldModelDQNCrafterAgent(n_actions=n_actions, seed=seed)
    if label == "neuro_aif_crafter":
        return CrafterNeuroAIFAgent(n_actions=n_actions, seed=seed)
    raise ValueError(f"Unknown Crafter agent label: {label!r}")


def _run_eval_episode(
    agent: Any,
    adapter: CrafterBlackBoxAdapter,
    ep_seed: int,
    *,
    max_ep_steps: int,
) -> dict[str, Any]:
    obs, _ = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs)
    for _ in range(int(max_ep_steps)):
        act = agent.select_action(obs, eval_mode=True)
        nobs, rew, done, _ = adapter.step(act)
        agent.observe_transition(obs, act, nobs, rew, done, freeze_learning=True)
        obs = nobs
        if done:
            break
    return adapter.get_audit_info()


def run_crafter_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    train_steps: int = 12000,
    eval_episodes: int = 10,
    max_ep_steps: int = 350,
    shuffle_actions: bool = False,
    agents: Sequence[str] = ("random", "ppo_cnn", "dyna_wm_dqn", "neuro_aif_crafter"),
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if verbose:
        print(
            f"=== G3/D6 Official Crafter Benchmark (seeds={list(seeds)}, train_steps={train_steps}, "
            f"eval_eps={eval_episodes}, max_ep_steps={max_ep_steps}, shuffle_actions={shuffle_actions}) ==="
        )

    # Pre-sample disjoint train/eval worlds per seed once so ALL agents face the EXACT same worlds!
    seed_world_packs: dict[int, tuple[list[int], list[int], list[int]]] = {}
    total_overlap = 0
    for seed in seeds:
        ad_tr = CrafterBlackBoxAdapter(seed=int(seed), shuffle_actions=shuffle_actions, max_steps=max_ep_steps)
        ad_ev = CrafterBlackBoxAdapter(seed=int(seed), shuffle_actions=shuffle_actions, max_steps=max_ep_steps)
        n_tr_pool = min(14, max(8, int(train_steps // max(80, max_ep_steps)) + 4))
        tr_seeds, ev_seeds, ov = sample_disjoint_crafter_seeds(
            ad_tr,
            ad_ev,
            n_train=n_tr_pool,
            n_eval=int(eval_episodes),
            eval_start_seed=60000 + int(seed) * 1000,
            train_start_seed=1000 + int(seed) * 1000,
        )
        total_overlap += ov
        assert ov == 0
        seed_world_packs[int(seed)] = (tr_seeds, ev_seeds, list(ad_tr._action_perm))

    summary: dict[str, Any] = {}
    all_freeze_exact = True

    for label in agents:
        per_seed_scores: list[float] = []
        per_seed_ach_n: list[float] = []
        per_seed_ret: list[float] = []
        per_seed_pk3: list[float] = []
        all_eval_achs: list[dict[str, int]] = []

        for seed in seeds:
            tr_seeds, ev_seeds, perm = seed_world_packs[int(seed)]
            ad_tr = CrafterBlackBoxAdapter(seed=int(seed), shuffle_actions=shuffle_actions, max_steps=max_ep_steps)
            ad_ev = CrafterBlackBoxAdapter(seed=int(seed), shuffle_actions=shuffle_actions, max_steps=max_ep_steps)
            ad_tr._action_perm = list(perm)
            ad_ev._action_perm = list(perm)

            agent = _make_agent(label, n_actions=ad_tr.n_actions, seed=int(seed))

            # Train strictly up to `train_steps` environment interactions
            steps_done = 0
            ep_idx = 0
            while steps_done < int(train_steps):
                ws = tr_seeds[ep_idx % len(tr_seeds)]
                ep_idx += 1
                obs, _ = ad_tr.reset(seed=ws)
                agent.reset_episode(obs)
                for _ in range(int(max_ep_steps)):
                    if steps_done >= int(train_steps):
                        break
                    act = agent.select_action(obs, eval_mode=False)
                    nobs, rew, done, _ = ad_tr.step(act)
                    agent.observe_transition(obs, act, nobs, rew, done, freeze_learning=False)
                    obs = nobs
                    steps_done += 1
                    if done:
                        break

            # Frozen held-out evaluation on unseen Crafter worlds (`Overlap == 0`)
            eval_agent = copy.deepcopy(agent)
            snap_before = (
                eval_agent.get_long_term_state_snapshot()
                if isinstance(eval_agent, CrafterNeuroAIFAgent)
                else None
            )

            seed_achs: list[dict[str, int]] = []
            seed_ach_counts: list[float] = []
            seed_rets: list[float] = []
            seed_pass4: list[float] = []
            for ws in ev_seeds:
                au = _run_eval_episode(eval_agent, ad_ev, ws, max_ep_steps=max_ep_steps)
                seed_achs.append(au["achievements"])
                all_eval_achs.append(au["achievements"])
                seed_ach_counts.append(float(au["unlocked_count"]))
                seed_rets.append(float(au["episode_return"]))
                seed_pass4.append(1.0 if int(au["unlocked_count"]) >= 4 else 0.0)

            if isinstance(eval_agent, CrafterNeuroAIFAgent):
                snap_after = eval_agent.get_long_term_state_snapshot()
                frz_ok = _snapshots_equal(snap_before, snap_after)
                assert frz_ok, f"freeze_learning=True violated on {label} seed={seed}"
                all_freeze_exact = all_freeze_exact and frz_ok

            c_score, _ = compute_crafter_score(seed_achs)
            per_seed_scores.append(c_score)
            per_seed_ach_n.append(float(np.mean(seed_ach_counts)))
            per_seed_ret.append(float(np.mean(seed_rets)))
            per_seed_pk3.append(compute_pass_at_k_consecutive(seed_pass4, k=3))

        sc_m, sc_lo, sc_hi = bootstrap_ci95(per_seed_scores)
        an_m, an_lo, an_hi = bootstrap_ci95(per_seed_ach_n)
        rt_m, _, _ = bootstrap_ci95(per_seed_ret)
        pk3_m, _, _ = bootstrap_ci95(per_seed_pk3)
        pooled_score, pooled_rates = compute_crafter_score(all_eval_achs)
        unlocked_types = sorted([(k, v) for k, v in pooled_rates.items() if v > 0.0], key=lambda kv: -kv[1])

        summary[label] = {
            "crafter_score": {"mean": sc_m, "ci95": [sc_lo, sc_hi], "per_seed": per_seed_scores},
            "pooled_crafter_score": pooled_score,
            "mean_achievements": {"mean": an_m, "ci95": [an_lo, an_hi]},
            "mean_return": rt_m,
            "pass_k3_ge4": pk3_m,
            "achievement_rates": pooled_rates,
            "distinct_achievements_unlocked": len(unlocked_types),
        }
        if verbose:
            top_str = ", ".join(f"{k}:{v:.0f}%" for k, v in unlocked_types[:6])
            print(
                f"  [{label:<18s}] CrafterScore={sc_m:5.2f}% (95% CI [{sc_lo:4.2f}%, {sc_hi:4.2f}%])  "
                f"Ach/ep={an_m:4.2f}  Ret={rt_m:5.2f}  pass^3(>=4)={pk3_m*100:5.1f}%  "
                f"Distinct={len(unlocked_types):2d}/22  Top=[{top_str}]",
                flush=True,
            )

    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    elapsed = float(time.perf_counter() - t0)
    if verbose:
        print(
            f"=== G3/D6 Summary | real_crafter=True | Overlap={total_overlap} | "
            f"FreezeBitExact={all_freeze_exact} | PeakCUDA_VRAM={peak_vram_gb:.4f} GB | Elapsed={elapsed:.2f}s ===",
            flush=True,
        )
    return {
        "using_real_crafter": True,
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "peak_cuda_vram_gb": peak_vram_gb,
        "agents": summary,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="G3/D6 Official Crafter Benchmark vs Strong RL Baselines")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-steps", type=int, default=12000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--max-ep-steps", type=int, default=350)
    ap.add_argument("--shuffle-actions", action="store_true")
    ap.add_argument("--agents", nargs="+", default=["random", "ppo_cnn", "dyna_wm_dqn", "neuro_aif_crafter"])
    args = ap.parse_args()
    run_crafter_benchmark(
        seeds=tuple(range(int(args.seeds))),
        train_steps=int(args.train_steps),
        eval_episodes=int(args.eval_episodes),
        max_ep_steps=int(args.max_ep_steps),
        shuffle_actions=bool(args.shuffle_actions),
        agents=tuple(args.agents),
        verbose=True,
    )


if __name__ == "__main__":
    main()
