"""Step 2b Benchmark: Flat vs Hierarchical Planning on Long-Horizon 8-Action Environments (`step2_benchmark.py`).

Evaluates `flat` (`use_hierarchy=False`) vs `hierarchical` (`use_hierarchy=True`)
using `HierarchicalCausalPlanner` over `BlackBoxStep2Adapter` (8 actions including
`drop`, initial-layout full-grid SHA-256 fingerprinting captured immediately after
`reset()`, optional `--shuffle-actions`, and atomic checkpointing).
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

from core.checkpoint import load_checkpoint, save_checkpoint_atomic
from core.hierarchical_planner import HierarchicalCausalPlanner
from envs.blackbox_step2_adapter import BlackBoxStep2Adapter, sample_disjoint_eval_seeds_step2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _run_ep(
    agent: HierarchicalCausalPlanner,
    adapter: BlackBoxStep2Adapter,
    seed: int,
    eval_mode: bool,
    max_ep_t: int,
) -> tuple[bool, int, float, str]:
    obs = adapter.reset(seed=seed)
    init_fp = adapter.get_layout_fingerprint_for_audit()
    agent.reset_episode()
    _, u_t = agent.encode_latent(obs, prev_act=None)
    noise_cnt = 0
    for step in range(max_ep_t):
        act = agent.select_action(u_t, eval_mode=eval_mode)
        if adapter.is_noisy_action(act):
            noise_cnt += 1
        nobs, rew, done = adapter.step(act)
        u_t = agent.observe_transition(obs, u_t, act, rew, nobs, freeze_learning=eval_mode, done=done)
        obs = nobs
        if done:
            return rew > 0.0, step + 1, noise_cnt / max(1, step + 1), init_fp
    return False, max_ep_t, noise_cnt / max(1, max_ep_t), init_fp


def run_step2_env(
    env_id: str,
    train_episodes: int = 40,
    eval_episodes: int = 16,
    seeds: int = 3,
    shuffle_actions: bool = False,
    ckpt_dir: str | None = None,
) -> dict[str, dict[str, float]]:
    print(
        f"\n=== Step 2b Benchmark: {env_id} "
        f"(train_ep={train_episodes}, eval_ep={eval_episodes}, seeds={seeds}, "
        f"shuffle_actions={shuffle_actions}) ==="
    )
    summary: dict[str, dict[str, float]] = {}
    for label, use_h in (("flat", False), ("hierarchical", True)):
        tr_solves, ev_solves, ev_steps, ev_noises = [], [], [], []
        ov_total = 0
        for seed in range(seeds):
            ad_tr = BlackBoxStep2Adapter(env_id=env_id, seed=seed, shuffle_actions=shuffle_actions)
            ad_ev = BlackBoxStep2Adapter(env_id=env_id, seed=seed + 100, shuffle_actions=shuffle_actions)
            if shuffle_actions:
                ad_ev._action_perm = list(ad_tr._action_perm)
            max_ep_t = ad_tr._max_steps

            agent = HierarchicalCausalPlanner(
                obs_dim=ad_tr.obs_dim,
                n_actions=ad_tr.n_actions,
                use_hierarchy=use_h,
                seed=seed + 200,
            )

            seen_fps: set[str] = set()
            tr_ok = 0
            for ep in range(train_episodes):
                s = seed * 10000 + ep
                ok, _, _, init_fp = _run_ep(agent, ad_tr, s, eval_mode=False, max_ep_t=max_ep_t)
                seen_fps.add(init_fp)
                if ok:
                    tr_ok += 1

            if ckpt_dir is not None and seed == 0:
                ck_path = Path(ckpt_dir) / f"{env_id.replace('-', '_')}_{label}_s{seed}.pkl"
                save_checkpoint_atomic(ck_path, {"agent": agent, "env_id": env_id, "label": label})
                loaded, _ = load_checkpoint(ck_path)
                eval_agent = loaded["agent"]
            else:
                eval_agent = copy.deepcopy(agent)

            ev_seeds, ov = sample_disjoint_eval_seeds_step2(ad_ev, seen_fps, seed * 10000 + 50000, eval_episodes)
            ov_total += ov
            ev_ok, steps_l, noises_l = 0, [], []
            for s in ev_seeds:
                ok, st, nr, _ = _run_ep(eval_agent, ad_ev, s, eval_mode=True, max_ep_t=max_ep_t)
                if ok:
                    ev_ok += 1
                steps_l.append(st)
                noises_l.append(nr)

            tr_solves.append(tr_ok / max(1, train_episodes))
            ev_solves.append(ev_ok / max(1, eval_episodes))
            ev_steps.append(float(np.mean(steps_l)))
            ev_noises.append(float(np.mean(noises_l)))

        tr_m = float(np.mean(tr_solves))
        ev_m = float(np.mean(ev_solves))
        st_m = float(np.mean(ev_steps))
        ns_m = float(np.mean(ev_noises))
        summary[label] = {
            "train_solve": tr_m,
            "eval_solve": ev_m,
            "mean_steps": st_m,
            "eval_noise": ns_m,
            "overlap": float(ov_total),
        }
        print(
            f"  {label:13s} | TrainSolve={tr_m*100:5.1f}%  EvalSolve={ev_m*100:5.1f}%  "
            f"MeanSteps={st_m:5.1f}  EvalNoise={ns_m:.3f}  Overlap={ov_total}/{seeds*eval_episodes}"
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2b Flat vs Hierarchical benchmark.")
    ap.add_argument("--envs", nargs="+", default=["MiniGrid-MultiRoom-N6-v0", "MiniGrid-ObstructedMaze-1Dlhb-v0"])
    ap.add_argument("--train-episodes", type=int, default=40)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shuffle-actions", action="store_true")
    ap.add_argument("--ckpt-dir", type=str, default=None)
    args = ap.parse_args()
    for env_id in args.envs:
        run_step2_env(
            env_id=env_id,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            seeds=args.seeds,
            shuffle_actions=args.shuffle_actions,
            ckpt_dir=args.ckpt_dir,
        )


if __name__ == "__main__":
    main()