"""Continual C4 Benchmark for Step 1 GeneralFactorCausalPlanner (`general_continual_c4.py`).

Reproduces the preregistered Continual C4 protocol (Task 1 -> Sleep -> Erase ->
Task 2 -> Sleep -> Erase -> Task 1 Retention + Combined Zero-Shot) across
`plastic`, `sws_only`, and `mtca_sws_rem` under both standard and
`--shuffle-actions` regimes, verifying P1..P4 gates and 0% layout overlap.
"""

from __future__ import annotations

import argparse
import copy
import sys
from typing import Any

import numpy as np

from neuro_aif_continual_c4 import BlackBoxContinualAdapter, _sample_disjoint_eval_seeds
from neuro_aif_general_planner import GeneralFactorCausalPlanner

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _run_ep(
    agent: GeneralFactorCausalPlanner,
    adapter: BlackBoxContinualAdapter,
    seed: int,
    eval_mode: bool,
    max_ep_t: int = 250,
) -> tuple[bool, int, float]:
    obs = adapter.reset(seed=seed)
    agent.reset_episode()
    _, u_t = agent.encode_latent(obs, prev_act=None)
    solved = False
    noise_cnt = 0
    for step in range(max_ep_t):
        act = agent.select_action(u_t, eval_mode=eval_mode)
        if adapter.is_noisy_action(act):
            noise_cnt += 1
        next_obs, rew, done = adapter.step(act)
        u_t = agent.observe_transition(
            obs, u_t, act, rew, next_obs, freeze_learning=eval_mode, done=done
        )
        obs = next_obs
        if done:
            solved = rew > 0.0
            return solved, step + 1, noise_cnt / max(1, step + 1)
    return False, max_ep_t, noise_cnt / max(1, max_ep_t)


def _train_phase(
    agent: GeneralFactorCausalPlanner,
    adapter: BlackBoxContinualAdapter,
    base_seed: int,
    episodes: int,
    max_ep_t: int = 250,
) -> tuple[set[tuple[Any, ...]], float]:
    seen: set[tuple[Any, ...]] = set()
    noises: list[float] = []
    for ep in range(episodes):
        s = base_seed + ep
        _, _, nr = _run_ep(agent, adapter, s, eval_mode=False, max_ep_t=max_ep_t)
        seen.add(adapter.get_layout_fingerprint_for_audit())
        noises.append(nr)
    return seen, float(np.mean(noises))


def _eval_task(
    agent: GeneralFactorCausalPlanner,
    adapter: BlackBoxContinualAdapter,
    eval_seeds: list[int],
    max_ep_t: int = 250,
) -> tuple[float, float, float]:
    eval_agent = copy.deepcopy(agent)
    solves, steps, noises = [], [], []
    for s in eval_seeds:
        ok, st, nr = _run_ep(eval_agent, adapter, s, eval_mode=True, max_ep_t=max_ep_t)
        solves.append(1.0 if ok else 0.0)
        steps.append(st)
        noises.append(nr)
    return float(np.mean(solves)), float(np.mean(steps)), float(np.mean(noises))


def run_continual_c4(
    train_episodes: int = 60,
    eval_episodes: int = 16,
    seeds: int = 3,
    shuffle_actions: bool = False,
    continual_cap: int = 24,
) -> dict[str, dict[str, float]]:
    print(
        f"=== GeneralFactorCausalPlanner Continual C4 "
        f"(train_ep={train_episodes}, eval_ep={eval_episodes}, seeds={seeds}, "
        f"shuffle_actions={shuffle_actions}) ==="
    )
    results: dict[str, dict[str, float]] = {}
    for cond in ("plastic", "sws_only", "mtca_sws_rem"):
        t1_pre_l, t1_post_l, t2_l, comb_l, tr_n_l, ev_n_l = [], [], [], [], [], []
        overlap_total = 0
        for seed in range(seeds):
            base = 1000 * (seed + 1)
            a1 = BlackBoxContinualAdapter("task1", seed=seed, shuffle_actions=shuffle_actions)
            a2 = BlackBoxContinualAdapter("task2", seed=seed + 100, shuffle_actions=shuffle_actions)
            ac = BlackBoxContinualAdapter("combined", seed=seed + 200, shuffle_actions=shuffle_actions)
            if shuffle_actions and hasattr(a1, "_action_perm"):
                a2._action_perm = list(a1._action_perm)
                ac._action_perm = list(a1._action_perm)
            agent = GeneralFactorCausalPlanner(
                obs_dim=a1.obs_dim,
                sleep_condition=cond,
                continual_cap=continual_cap,
                seed=seed,
            )

            seen1, n1 = _train_phase(agent, a1, base, train_episodes)
            ev1, ov1 = _sample_disjoint_eval_seeds(a1, seen1, base + 50000, eval_episodes)
            overlap_total += ov1
            t1_pre, _, en1 = _eval_task(agent, a1, ev1)

            agent.sleep_consolidate()
            agent.start_new_task_phase()

            seen2, n2 = _train_phase(agent, a2, base + 10000, train_episodes)
            ev2, ov2 = _sample_disjoint_eval_seeds(a2, seen2, base + 70000, eval_episodes)
            overlap_total += ov2
            t2, _, en2 = _eval_task(agent, a2, ev2)

            agent.sleep_consolidate()
            agent.start_new_task_phase()

            t1_post, _, en1p = _eval_task(agent, a1, ev1)
            evc, ovc = _sample_disjoint_eval_seeds(ac, seen1 | seen2, base + 90000, eval_episodes)
            overlap_total += ovc
            comb, _, enc = _eval_task(agent, ac, evc)

            t1_pre_l.append(t1_pre)
            t1_post_l.append(t1_post)
            t2_l.append(t2)
            comb_l.append(comb)
            tr_n_l.append(0.5 * (n1 + n2))
            ev_n_l.append(float(np.mean([en1, en2, en1p, enc])))

        t1p = float(np.mean(t1_pre_l))
        t1q = float(np.mean(t1_post_l))
        ret = t1q / max(1e-6, t1p)
        t2m = float(np.mean(t2_l))
        cm = float(np.mean(comb_l))
        trn = float(np.mean(tr_n_l))
        evn = float(np.mean(ev_n_l))
        results[cond] = {
            "t1_pre": t1p,
            "t1_post": t1q,
            "ret": ret,
            "t2": t2m,
            "comb": cm,
            "tr_noise": trn,
            "ev_noise": evn,
            "overlap": float(overlap_total),
        }
        print(
            f"  {cond:13s} | T1_Pre={t1p*100:5.1f}% T1_Post={t1q*100:5.1f}% Ret={ret*100:5.1f}% | "
            f"T2={t2m*100:5.1f}% | CombZS={cm*100:5.1f}% | "
            f"Noise(tr/ev)={trn:.3f}/{evn:.3f} | Ov={overlap_total}"
        )

    pl = results["plastic"]
    sw = results["sws_only"]
    rm = results["mtca_sws_rem"]
    p1 = (rm["t1_post"] >= 0.80) and (rm["ret"] >= 0.85) and (rm["t1_post"] > pl["t1_post"] + 0.30)
    p2 = rm["t2"] >= 0.80
    p3 = (rm["comb"] >= 0.80) and (rm["comb"] > sw["comb"] + 0.10)
    p4 = (rm["overlap"] == 0.0) and (rm["tr_noise"] <= 0.05) and (rm["ev_noise"] <= 0.05)
    print(
        f"  Gates: P1={'PASS' if p1 else 'FAIL'} P2={'PASS' if p2 else 'FAIL'} "
        f"P3={'PASS' if p3 else 'FAIL'} P4={'PASS' if p4 else 'FAIL'} "
        f"| ALL={'PASS' if (p1 and p2 and p3 and p4) else 'FAIL'}"
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Continual C4 benchmark for GeneralFactorCausalPlanner.")
    ap.add_argument("--train-episodes", type=int, default=60)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shuffle-actions", action="store_true")
    ap.add_argument("--both", action="store_true", help="Run both standard and --shuffle-actions.")
    args = ap.parse_args()
    if args.both:
        run_continual_c4(args.train_episodes, args.eval_episodes, args.seeds, shuffle_actions=False)
        run_continual_c4(args.train_episodes, args.eval_episodes, args.seeds, shuffle_actions=True)
    else:
        run_continual_c4(args.train_episodes, args.eval_episodes, args.seeds, shuffle_actions=args.shuffle_actions)


if __name__ == "__main__":
    main()