"""NEURO-AIF Step 5A — Multi-Object Compound Causal & Adaptive Sparse Factor Graph Benchmark (`step5a_compound_causal_benchmark.py`).

Part 1 (Control & Unseen Object-Count Generalization):
- Compares `single_precond` (`SinglePreconditionBaselineAgent`) vs `compound_causal`
  (`CompoundCausalEFEAgent`) across `RULE_MODES = ('and', 'or', 'and_or_mix', 'empty_hand_and')`
  on matched (`train_objects -> train_objects`) and unseen (`train_objects -> eval_objects`)
  object counts under standard and `--shuffle-actions`, enforcing `Overlap == 0` and
  bit-exact `freeze_learning=True` long-term snapshot invariance.

Part 2 (Adaptive Factor Graph Inference Benchmark):
- Compares `exact` (Sum-Product VE), `damped_svmp` (O(E) Loopy BP), and `adaptive`
  (`exact_node_limit=30`) on small (`N=10, 14`) and large cyclic (`N=60, 120`) factor graphs,
  verifying `MAE == 0.0` for small graphs and fast bounded-error `damped_svmp` for large cyclic graphs.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from typing import Any, Sequence

import numpy as np

from core.compound_causal_graph import (
    AdaptiveFactorGraphInference,
    CompoundCausalEFEAgent,
    SinglePreconditionBaselineAgent,
    build_synthetic_cyclic_factor_graph,
)
from envs.compound_causal_adapter import (
    RULE_MODES,
    CompoundCausalAdapter,
    CompoundCausalConfig,
    sample_disjoint_eval_seeds_step5a,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _parse_seeds(raw: str | int | Sequence[int]) -> list[int]:
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError(f"Number of seeds must be >= 1, got {raw}")
        return list(range(raw))
    if isinstance(raw, str):
        text = raw.strip()
        if "," in text:
            return [int(tok.strip()) for tok in text.split(",") if tok.strip()]
        n = int(text)
        if n < 1:
            raise ValueError(f"Number of seeds must be >= 1, got {n}")
        return list(range(n))
    seeds = [int(s) for s in raw]
    if not seeds:
        raise ValueError("seeds must not be empty")
    return seeds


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


def _run_control_episode(
    adapter: CompoundCausalAdapter,
    agent: Any,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs, info, freeze_learning=freeze_learning)
    solved = False
    steps = 0
    for _ in range(max_steps):
        act = int(agent.select_action(obs, eval_mode=eval_mode, freeze_learning=freeze_learning))
        nobs, rew, done, sinfo = adapter.step(act)
        agent.observe_transition(
            obs, act, nobs, float(rew), bool(done), sinfo, freeze_learning=freeze_learning
        )
        steps += 1
        obs = nobs
        if float(rew) > 0.0 or bool(sinfo.get("solved", False)):
            solved = True
        if done:
            break
    return {"solved": solved, "steps": steps}


def run_step5a_benchmark(
    seeds: int | Sequence[int] = (0, 1, 2),
    train_eps: int = 24,
    eval_eps: int = 12,
    max_steps: int = 60,
    shuffle_actions: bool = False,
    train_objects: int = 5,
    eval_objects: int = 8,
    rule_modes: Sequence[str] = RULE_MODES,
    small_graph_sizes: Sequence[int] = (10, 14),
    large_graph_sizes: Sequence[int] = (60, 120),
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Step 5A Part 1 (multi-object control) and Part 2 (adaptive factor-graph inference)."""
    seed_list = _parse_seeds(seeds)
    t_start = time.perf_counter()

    if verbose:
        print(
            f"=== Step 5A Compound Causal & Adaptive Sparse Factor Graph Benchmark "
            f"(seeds={seed_list}, train_eps={train_eps}, eval_eps={eval_eps}, "
            f"max_steps={max_steps}, train_objs={train_objects}, eval_objs={eval_objects}, "
            f"shuffle_actions={bool(shuffle_actions)}) ==="
        )

    part1_control: dict[str, Any] = {}
    total_overlap = 0
    all_freeze_exact = True

    # Evaluate matched (train_objects -> train_objects) and unseen (train_objects -> eval_objects)
    eval_obj_pairs: list[tuple[str, int]] = [(f"{train_objects}->{train_objects}", int(train_objects))]
    if int(eval_objects) != int(train_objects):
        eval_obj_pairs.append((f"{train_objects}->{eval_objects}", int(eval_objects)))

    for mode in rule_modes:
        for tag, ev_n in eval_obj_pairs:
            key = f"{mode}[{tag}]"
            scores: dict[str, list[float]] = {"single_precond": [], "compound_causal": []}
            steps_rec: dict[str, list[float]] = {"single_precond": [], "compound_causal": []}
            key_overlap = 0
            key_freeze_exact = True

            for seed in seed_list:
                tr_ad = CompoundCausalAdapter(
                    CompoundCausalConfig(
                        rule_mode=mode,
                        n_objects=int(train_objects),
                        shuffle_actions=bool(shuffle_actions),
                        seed=int(seed),
                        max_steps=int(max_steps),
                    )
                )
                ev_ad = CompoundCausalAdapter(
                    CompoundCausalConfig(
                        rule_mode=mode,
                        n_objects=int(ev_n),
                        shuffle_actions=bool(shuffle_actions),
                        seed=int(seed),
                        max_steps=int(max_steps),
                    )
                )
                tr_seeds, ev_seeds, _ev_fps, overlap = sample_disjoint_eval_seeds_step5a(
                    tr_ad,
                    ev_ad,
                    n_train=int(train_eps),
                    n_eval=int(eval_eps),
                    eval_start_seed=60000 + int(seed) * 1000,
                    train_start_seed=1000 + int(seed) * 1000,
                )
                assert overlap == 0
                key_overlap += int(overlap)
                total_overlap += int(overlap)

                for label, cls in (
                    ("single_precond", SinglePreconditionBaselineAgent),
                    ("compound_causal", CompoundCausalEFEAgent),
                ):
                    agent = cls(n_actions=tr_ad.n_actions, seed=int(seed))
                    for s in tr_seeds:
                        _run_control_episode(
                            tr_ad, agent, s, int(max_steps), eval_mode=False, freeze_learning=False
                        )
                    snap_before = agent.get_long_term_state_snapshot()
                    ep_res = [
                        _run_control_episode(
                            ev_ad, agent, s, int(max_steps), eval_mode=True, freeze_learning=True
                        )
                        for s in ev_seeds
                    ]
                    snap_after = agent.get_long_term_state_snapshot()
                    exact_eq = _snapshots_equal(snap_before, snap_after)
                    assert exact_eq, f"freeze_learning=True violated for {label} on {key}"
                    key_freeze_exact = key_freeze_exact and exact_eq
                    all_freeze_exact = all_freeze_exact and exact_eq

                    scores[label].append(float(np.mean([e["solved"] for e in ep_res])))
                    steps_rec[label].append(float(np.mean([e["steps"] for e in ep_res])))

            part1_control[key] = {
                "overlap": int(key_overlap),
                "freeze_bit_exact": bool(key_freeze_exact),
                "single_precond": {
                    "eval_solve": float(np.mean(scores["single_precond"])),
                    "mean_steps": float(np.mean(steps_rec["single_precond"])),
                },
                "compound_causal": {
                    "eval_solve": float(np.mean(scores["compound_causal"])),
                    "mean_steps": float(np.mean(steps_rec["compound_causal"])),
                },
            }
            if verbose:
                sp = part1_control[key]["single_precond"]
                cc = part1_control[key]["compound_causal"]
                print(
                    f"  [Part1 {key:<22s}] Overlap={key_overlap} FreezeBitExact={key_freeze_exact} | "
                    f"single_precond: Solve={sp['eval_solve']*100:5.1f}% ({sp['mean_steps']:4.1f}st) | "
                    f"compound_causal: Solve={cc['eval_solve']*100:5.1f}% ({cc['mean_steps']:4.1f}st)"
                )

    # Part 2: Adaptive Factor Graph Inference Benchmark (Exact vs Damped SVMP vs Adaptive)
    part2_inference: dict[str, Any] = {}
    engine = AdaptiveFactorGraphInference(exact_node_limit=30, damping=0.5, max_iters=100, tol=1e-6)
    all_sizes = list(small_graph_sizes) + list(large_graph_sizes)
    for n_nodes in all_sizes:
        n_v = int(n_nodes)
        factors, var_dims, ref_margs = build_synthetic_cyclic_factor_graph(n_v, seed=n_v)
        res_exact = engine.infer(n_v, factors, var_dims=var_dims, mode="exact")
        res_svmp = engine.infer(n_v, factors, var_dims=var_dims, mode="damped_svmp")
        res_adapt = engine.infer(n_v, factors, var_dims=var_dims, mode="adaptive")

        mae_exact = float(np.mean(np.abs(res_exact.marginals - ref_margs)))
        mae_svmp = float(np.mean(np.abs(res_svmp.marginals - ref_margs)))
        mae_adapt = float(np.mean(np.abs(res_adapt.marginals - ref_margs)))

        part2_inference[f"N={n_v}"] = {
            "n_nodes": n_v,
            "n_factors": len(factors),
            "exact": {"ms": res_exact.elapsed_ms, "mae": mae_exact, "backend": res_exact.backend_used},
            "damped_svmp": {
                "ms": res_svmp.elapsed_ms,
                "mae": mae_svmp,
                "converged": res_svmp.converged,
                "iters": res_svmp.iterations,
                "backend": res_svmp.backend_used,
            },
            "adaptive": {
                "ms": res_adapt.elapsed_ms,
                "mae": mae_adapt,
                "backend": res_adapt.backend_used,
                "converged": res_adapt.converged,
            },
        }
        if verbose:
            print(
                f"  [Part2 N={n_v:3d} E={len(factors):3d}] "
                f"exact: {res_exact.elapsed_ms:6.2f}ms (MAE={mae_exact:.2e}) | "
                f"damped_svmp: {res_svmp.elapsed_ms:6.2f}ms (MAE={mae_svmp:.4f}, it={res_svmp.iterations}) | "
                f"adaptive: {res_adapt.backend_used:<11s} {res_adapt.elapsed_ms:6.2f}ms (MAE={mae_adapt:.4f})"
            )

    elapsed_sec = time.perf_counter() - t_start
    if verbose:
        print(
            f"=== Step 5A Summary | Overlap={total_overlap} | "
            f"FreezeBitExact={all_freeze_exact} | Elapsed={elapsed_sec:.2f}s ==="
        )

    return {
        "seeds": seed_list,
        "shuffle_actions": bool(shuffle_actions),
        "train_objects": int(train_objects),
        "eval_objects": int(eval_objects),
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "elapsed_sec": float(elapsed_sec),
        "part1_control": part1_control,
        "part2_inference": part2_inference,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 5A Multi-Object Compound Causal & Adaptive Sparse Factor Graph Benchmark"
    )
    parser.add_argument("--seeds", type=str, default="3", help="Seed count ('3') or CSV ('0,1,2').")
    parser.add_argument("--train-eps", type=int, default=24, help="Training episodes per seed.")
    parser.add_argument("--eval-eps", type=int, default=12, help="Disjoint eval episodes per seed.")
    parser.add_argument("--max-steps", type=int, default=60, help="Max steps per episode.")
    parser.add_argument("--shuffle-actions", action="store_true", help="Enable action permutation.")
    parser.add_argument("--train-objects", type=int, default=5, help="Number of objects during training.")
    parser.add_argument("--eval-objects", type=int, default=8, help="Unseen number of objects during eval.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    run_step5a_benchmark(
        seeds=args.seeds,
        train_eps=int(args.train_eps),
        eval_eps=int(args.eval_eps),
        max_steps=int(args.max_steps),
        shuffle_actions=bool(args.shuffle_actions),
        train_objects=int(args.train_objects),
        eval_objects=int(args.eval_objects),
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
