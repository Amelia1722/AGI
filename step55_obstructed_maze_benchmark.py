"""D8① Benchmark: Step 5A Compound Spatial-Causal Breakthrough on Real `MiniGrid-ObstructedMaze-1Dlhb-v0`.

Compares `step2b_hierarchical` (frozen Step 2b baseline, previously 2.1%) vs `compound_hierarchical`
(`core/compound_hierarchical_planner.py`) under standard and `--shuffle-actions` conditions, with:
- Real `MiniGrid-ObstructedMaze-1Dlhb-v0` (`using_real_gym=True`) + regression on `MiniGrid-MultiRoom-N6-v0`
- `seeds >= 5`, 95% bootstrap confidence intervals, `pass^3` consecutive reliability
- Full-grid + `box.contains` SHA-256 `Overlap == 0`
- Bit-exact `freeze_learning=True` long-term state snapshot invariance
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import time
from typing import Any, Sequence

import numpy as np

from core.compound_hierarchical_planner import CompoundHierarchicalPlanner
from core.hierarchical_planner import HierarchicalCausalPlanner
from envs.blackbox_step2_adapter import BlackBoxStep2Adapter, sample_disjoint_eval_seeds_step2
from step55_unified_integration_benchmark import bootstrap_ci95, compute_pass_at_k_consecutive


def _snapshots_equal(a: Any, b: Any) -> bool:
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
        return all(_snapshots_equal(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    return bool(a == b)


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


def run_obstructed_maze_benchmark(
    *,
    env_id: str = "MiniGrid-ObstructedMaze-1Dlhb-v0",
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    train_episodes: int = 30,
    eval_episodes: int = 16,
    shuffle_actions: bool = False,
    agents: Sequence[str] = ("step2b_hierarchical", "compound_hierarchical"),
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if verbose:
        print(
            f"=== D8① Compound Spatial-Causal Benchmark: {env_id} "
            f"(seeds={list(seeds)}, train_ep={train_episodes}, eval_ep={eval_episodes}, "
            f"shuffle_actions={shuffle_actions}) ==="
        )

    summary: dict[str, Any] = {}
    total_overlap = 0
    all_freeze_exact = True
    using_real_gym = True

    for label in agents:
        per_seed_tr: list[float] = []
        per_seed_ev: list[float] = []
        per_seed_st: list[float] = []
        per_seed_ns: list[float] = []
        per_seed_pk3: list[float] = []

        for seed in seeds:
            ad_tr = BlackBoxStep2Adapter(env_id=env_id, seed=int(seed), shuffle_actions=bool(shuffle_actions))
            ad_ev = BlackBoxStep2Adapter(env_id=env_id, seed=int(seed) + 100, shuffle_actions=bool(shuffle_actions))
            using_real_gym = using_real_gym and ad_tr.using_real_gym
            if shuffle_actions:
                ad_ev._action_perm = list(ad_tr._action_perm)
            max_ep_t = ad_tr._max_steps

            if label == "step2b_hierarchical":
                agent: HierarchicalCausalPlanner = HierarchicalCausalPlanner(
                    obs_dim=ad_tr.obs_dim,
                    n_actions=ad_tr.n_actions,
                    use_hierarchy=True,
                    seed=int(seed) + 200,
                )
            else:
                agent = CompoundHierarchicalPlanner(
                    obs_dim=ad_tr.obs_dim,
                    n_actions=ad_tr.n_actions,
                    use_hierarchy=True,
                    use_compound_causal=True,
                    seed=int(seed) + 200,
                )

            seen_fps: set[str] = set()
            tr_ok = 0
            for ep in range(int(train_episodes)):
                s = int(seed) * 10000 + ep
                ok, _, _, init_fp = _run_ep(agent, ad_tr, s, eval_mode=False, max_ep_t=max_ep_t)
                seen_fps.add(init_fp)
                if ok:
                    tr_ok += 1

            eval_agent = copy.deepcopy(agent)
            ev_seeds, ov = sample_disjoint_eval_seeds_step2(
                ad_ev, seen_fps, int(seed) * 10000 + 50000, int(eval_episodes)
            )
            total_overlap += ov
            assert ov == 0

            snap_before = (
                eval_agent.get_long_term_state_snapshot()
                if isinstance(eval_agent, CompoundHierarchicalPlanner)
                else None
            )
            ev_solves, steps_l, noises_l = [], [], []
            for s in ev_seeds:
                ok, st, nr, _ = _run_ep(eval_agent, ad_ev, s, eval_mode=True, max_ep_t=max_ep_t)
                ev_solves.append(float(ok))
                steps_l.append(float(st))
                noises_l.append(float(nr))

            if isinstance(eval_agent, CompoundHierarchicalPlanner):
                snap_after = eval_agent.get_long_term_state_snapshot()
                frz_ok = _snapshots_equal(snap_before, snap_after)
                assert frz_ok, f"freeze_learning=True violated on {label} seed={seed}"
                all_freeze_exact = all_freeze_exact and frz_ok

            per_seed_tr.append(tr_ok / max(1, int(train_episodes)))
            per_seed_ev.append(float(np.mean(ev_solves)))
            per_seed_st.append(float(np.mean(steps_l)))
            per_seed_ns.append(float(np.mean(noises_l)))
            per_seed_pk3.append(compute_pass_at_k_consecutive(ev_solves, k=3))

        ev_m, ev_lo, ev_hi = bootstrap_ci95(per_seed_ev)
        tr_m, _, _ = bootstrap_ci95(per_seed_tr)
        st_m, _, _ = bootstrap_ci95(per_seed_st)
        ns_m, _, _ = bootstrap_ci95(per_seed_ns)
        pk3_m, _, _ = bootstrap_ci95(per_seed_pk3)

        summary[label] = {
            "train_solve": tr_m,
            "eval_solve": {"mean": ev_m, "ci95": [ev_lo, ev_hi], "per_seed": per_seed_ev},
            "mean_steps": st_m,
            "eval_noise": ns_m,
            "pass_k3": pk3_m,
        }
        if verbose:
            print(
                f"  [{label:<22s}] Train={tr_m*100:5.1f}%  Eval={ev_m*100:5.1f}% "
                f"(95% CI [{ev_lo*100:4.1f}%, {ev_hi*100:4.1f}%])  "
                f"pass^3={pk3_m*100:5.1f}%  Steps={st_m:5.1f}  Noise={ns_m:.3f}"
            )

    elapsed = float(time.perf_counter() - t0)
    if verbose:
        print(
            f"=== D8① Summary | real_gym={using_real_gym} | Overlap={total_overlap} | "
            f"FreezeBitExact={all_freeze_exact} | Elapsed={elapsed:.2f}s ==="
        )
    return {
        "env_id": env_id,
        "using_real_gym": bool(using_real_gym),
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "agents": summary,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="D8① Compound Spatial-Causal ObstructedMaze-1Dlhb Benchmark")
    ap.add_argument("--envs", nargs="+", default=["MiniGrid-ObstructedMaze-1Dlhb-v0"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-episodes", type=int, default=30)
    ap.add_argument("--eval-episodes", type=int, default=16)
    ap.add_argument("--shuffle-actions", action="store_true")
    args = ap.parse_args()
    for env_id in args.envs:
        run_obstructed_maze_benchmark(
            env_id=env_id,
            seeds=tuple(range(int(args.seeds))),
            train_episodes=int(args.train_episodes),
            eval_episodes=int(args.eval_episodes),
            shuffle_actions=bool(args.shuffle_actions),
            verbose=True,
        )


if __name__ == "__main__":
    main()
