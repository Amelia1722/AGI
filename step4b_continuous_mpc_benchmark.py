"""Step 4B Continuous Physics Identification & Adaptive MPPI/MPC Benchmark (`step4b_continuous_mpc_benchmark.py`).

Fair apples-to-apples comparison of:
- `fixed_mpc` (`FixedMPCAgent`): E >= 4 MLP ensemble + GPU-parallel MPPI with fixed nominal xi = 0.
- `model_free` (`ModelFreeSACAgent`): Continuous Soft Actor-Critic trained under identical transition budget.
- `adaptive_mppi` (`AdaptiveMPPIAgent`): E >= 4 MLP ensemble + closed-loop online Bayesian q(xi_t)
  inference (`FactorBelief.continuous_xi`) + GPU-parallel MPPI continuous EFE control.

Enforces:
- Eval-first SHA-256 disjoint train/eval seed splits (`Overlap == 0`) across
  `train_regime='mid_episode_shift'` and `eval_regime='unseen_eval_shift'`.
- Identical `--permute-actions` hidden actuator permutation across all baselines.
- Bit-exact `freeze_learning=True` long-term weight snapshot invariance during evaluation.
- Peak VRAM reporting via `torch.cuda.max_memory_allocated()` (`<= 2.5 GB` budget).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

from envs.continuous_physics_adapter import (
    ContinuousPhysicsAdapter,
    ContinuousPhysicsConfig,
    sample_disjoint_eval_seeds_step4b,
)
from world_model.continuous_mpc import (
    AdaptiveMPPIAgent,
    ContinuousMPCConfig,
    FixedMPCAgent,
    ModelFreeSACAgent,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _parse_seeds(raw: str | int | Sequence[int]) -> list[int]:
    """Parse `--seeds 3` -> `[0, 1, 2]` or `--seeds 0,1,2` -> `[0, 1, 2]`."""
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
    """Bit-exact recursive equality check for freeze_learning=True snapshot assertions."""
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
    return bool(a == b)


def _compute_post_shift_metrics(
    costs: list[float],
    shift_step: int,
    recovery_thresh: float = 0.65,
    sustain_window: int = 8,
    min_post_idx: int = 3,
) -> tuple[float, int]:
    """Compute `(PostShiftCost, RecoverySteps)` with fair sustained post-shift recovery.

    Uses a policy-independent cost threshold (`recovery_thresh=0.65`) and requires
    sustained recovery starting at `idx >= min_post_idx` (preventing false `idx=0`
    hits before the shifted physics pushes the payload off-orbit): a rolling window
    of `sustain_window` consecutive steps must average `<= recovery_thresh` AND the
    remaining tail `post_costs[idx:]` must stay `<= 1.15 * recovery_thresh`.
    """
    s = min(max(int(shift_step), 0), len(costs) - 1)
    post_costs = costs[s:]
    n_post = len(post_costs)
    post_shift_cost = float(np.mean(post_costs))

    if n_post == 0:
        return post_shift_cost, 0

    start_idx = min(int(min_post_idx), max(0, n_post - 1))
    k_win = min(int(sustain_window), max(1, n_post - start_idx))
    tail_cap = 1.15 * float(recovery_thresh)

    recovery_steps = n_post
    for idx in range(start_idx, n_post - k_win + 1):
        if post_costs[idx] > recovery_thresh:
            continue
        win = post_costs[idx : idx + k_win]
        tail = post_costs[idx:]
        if float(np.mean(win)) <= recovery_thresh and float(np.mean(tail)) <= tail_cap:
            recovery_steps = idx
            break
    return post_shift_cost, int(recovery_steps)


def _run_episode(
    adapter: ContinuousPhysicsAdapter,
    agent: Any,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
    sync_cuda: bool = False,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs, info, freeze_learning=freeze_learning)

    costs: list[float] = []
    total_return = 0.0

    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(max_steps):
        action = agent.select_action(obs, eval_mode=eval_mode)
        nobs, reward, done, step_info = adapter.step(action)
        agent.observe_transition(
            obs,
            action,
            nobs,
            float(reward),
            bool(done),
            step_info,
            freeze_learning=freeze_learning,
        )
        total_return += float(reward)
        costs.append(float(step_info["cost"]) if "cost" in step_info else -float(reward))
        obs = nobs
        if done:
            break

    if hasattr(agent, "end_episode") and callable(agent.end_episode):
        agent.end_episode(freeze_learning=freeze_learning)

    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    audit = adapter.get_audit_info()
    shift_step = audit.get("shift_step")
    if shift_step is None:
        shift_step = len(costs) // 2

    post_shift_cost, recovery_steps = _compute_post_shift_metrics(costs, int(shift_step))
    return {
        "post_shift_cost": float(post_shift_cost),
        "eval_return": float(total_return),
        "recovery_steps": int(recovery_steps),
        "steps": len(costs),
        "elapsed_sec": float(elapsed_sec),
    }


def _evaluate_agent_one_seed(
    agent_name: str,
    agent_cls: type[Any],
    train_adapter: ContinuousPhysicsAdapter,
    eval_adapter: ContinuousPhysicsAdapter,
    train_seeds: Sequence[int],
    eval_seeds: Sequence[int],
    *,
    max_steps: int,
    device: str,
    seed: int,
) -> dict[str, Any]:
    obs_dim = int(np.prod(train_adapter.obs_shape))
    action_dim = int(train_adapter.action_dim)
    mpc_cfg = ContinuousMPCConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=device,
        seed=int(seed),
    )
    agent = agent_cls(cfg=mpc_cfg)

    for s in train_seeds:
        _run_episode(
            train_adapter,
            agent,
            ep_seed=int(s),
            max_steps=max_steps,
            eval_mode=False,
            freeze_learning=False,
            sync_cuda=False,
        )

    snap_before = agent.get_long_term_state_snapshot()

    post_costs: list[float] = []
    returns: list[float] = []
    rec_steps: list[int] = []
    total_eval_steps = 0
    total_eval_sec = 0.0
    use_cuda_sync = str(device).startswith("cuda") and torch.cuda.is_available()

    for s in eval_seeds:
        ep = _run_episode(
            eval_adapter,
            agent,
            ep_seed=int(s),
            max_steps=max_steps,
            eval_mode=True,
            freeze_learning=True,
            sync_cuda=use_cuda_sync,
        )
        post_costs.append(float(ep["post_shift_cost"]))
        returns.append(float(ep["eval_return"]))
        rec_steps.append(int(ep["recovery_steps"]))
        total_eval_steps += int(ep["steps"])
        total_eval_sec += float(ep["elapsed_sec"])

    snap_after = agent.get_long_term_state_snapshot()
    assert _snapshots_equal(snap_before, snap_after), (
        f"{agent_name} violated freeze_learning=True long-term snapshot invariance!"
    )

    ms_per_step = (1000.0 * total_eval_sec) / max(total_eval_steps, 1)
    return {
        "seed": int(seed),
        "post_shift_cost": float(np.mean(post_costs)),
        "eval_return": float(np.mean(returns)),
        "recovery_steps": float(np.mean(rec_steps)),
        "ms_per_step": float(ms_per_step),
    }


def run_step4b_benchmark(
    seeds: int | Sequence[int] = (0, 1, 2),
    train_eps: int = 16,
    eval_eps: int = 8,
    max_steps: int = 120,
    device: str = "cuda",
    permute_actions: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run fair Step 4B comparison of `fixed_mpc`, `model_free`, and `adaptive_mppi`."""
    seed_list = _parse_seeds(seeds)
    resolved_device = "cuda" if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"

    if resolved_device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()

    if verbose:
        print(
            f"=== Step 4B Continuous Physics Identification & Adaptive MPPI Benchmark "
            f"(seeds={seed_list}, train_eps={train_eps}, eval_eps={eval_eps}, "
            f"max_steps={max_steps}, device={resolved_device}, "
            f"permute_actions={bool(permute_actions)}) ==="
        )

    agent_specs: tuple[tuple[str, type[Any]], ...] = (
        ("fixed_mpc", FixedMPCAgent),
        ("model_free", ModelFreeSACAgent),
        ("adaptive_mppi", AdaptiveMPPIAgent),
    )

    per_agent_runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in agent_specs}
    total_overlap = 0

    for seed in seed_list:
        train_adapter = ContinuousPhysicsAdapter(
            ContinuousPhysicsConfig(
                regime="mid_episode_shift",
                max_steps=int(max_steps),
                permute_actions=bool(permute_actions),
                seed=int(seed),
            )
        )
        eval_adapter = ContinuousPhysicsAdapter(
            ContinuousPhysicsConfig(
                regime="unseen_eval_shift",
                max_steps=int(max_steps),
                permute_actions=bool(permute_actions),
                seed=int(seed),
            )
        )
        train_seeds, eval_seeds, _eval_fps, overlap = sample_disjoint_eval_seeds_step4b(
            eval_adapter,
            n_eval=int(eval_eps),
            n_train=int(train_eps),
            eval_start_seed=60000 + int(seed) * 1000,
            train_start_seed=1000 + int(seed) * 1000,
            eval_regime="unseen_eval_shift",
            train_regime="mid_episode_shift",
        )
        assert overlap == 0, f"Disjoint split violation for seed={seed}: Overlap={overlap}"
        total_overlap += int(overlap)

        for name, cls in agent_specs:
            res = _evaluate_agent_one_seed(
                name,
                cls,
                train_adapter,
                eval_adapter,
                train_seeds,
                eval_seeds,
                max_steps=int(max_steps),
                device=resolved_device,
                seed=int(seed),
            )
            per_agent_runs[name].append(res)
            if verbose:
                print(
                    f"  [seed={seed}] {name:<14s} | "
                    f"PostShiftCost={res['post_shift_cost']:.4f} | "
                    f"EvalReturn={res['eval_return']:.2f} | "
                    f"RecoverySteps={res['recovery_steps']:.2f} | "
                    f"ms/step={res['ms_per_step']:.2f}"
                )

    total_runtime_sec = time.perf_counter() - t_start
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated()) / float(1024**3)
        if resolved_device == "cuda"
        else 0.0
    )

    summary: dict[str, dict[str, float]] = {}
    for name, _ in agent_specs:
        runs = per_agent_runs[name]
        summary[name] = {
            "post_shift_cost": float(np.mean([r["post_shift_cost"] for r in runs])),
            "post_shift_cost_std": float(np.std([r["post_shift_cost"] for r in runs])),
            "eval_return": float(np.mean([r["eval_return"] for r in runs])),
            "recovery_steps": float(np.mean([r["recovery_steps"] for r in runs])),
            "recovery_steps_std": float(np.std([r["recovery_steps"] for r in runs])),
            "ms_per_step": float(np.mean([r["ms_per_step"] for r in runs])),
        }

    if verbose:
        print("\n--- Step 4B Summary (mean across seeds, freeze_learning=True) ---")
        print(
            f"Overlap: {total_overlap} | Device: {resolved_device} | "
            f"Peak VRAM: {peak_vram_gb:.4f} GB (budget <= 2.50 GB) | "
            f"Total runtime: {total_runtime_sec:.2f} sec"
        )
        print(
            f"{'Agent':<15s} | {'PostShiftCost':>14s} | {'EvalReturn':>11s} | "
            f"{'RecoverySteps':>14s} | {'ms/step':>9s}"
        )
        print("-" * 74)
        for name, _ in agent_specs:
            s = summary[name]
            print(
                f"{name:<15s} | {s['post_shift_cost']:14.4f} | {s['eval_return']:11.2f} | "
                f"{s['recovery_steps']:14.2f} | {s['ms_per_step']:9.2f}"
            )

    assert peak_vram_gb <= 2.5, f"Peak VRAM {peak_vram_gb:.4f} GB exceeded 2.5 GB budget!"

    return {
        "seeds": seed_list,
        "device": resolved_device,
        "permute_actions": bool(permute_actions),
        "overlap": int(total_overlap),
        "peak_vram_gb": float(peak_vram_gb),
        "total_runtime_sec": float(total_runtime_sec),
        "summary": summary,
        "per_seed": per_agent_runs,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 4B Continuous Physics Identification & Adaptive MPPI/MPC Benchmark"
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="3",
        help="Number of seeds (e.g. '3' -> [0,1,2]) or comma-separated seed list (e.g. '0,1,2').",
    )
    parser.add_argument("--train-eps", type=int, default=16, help="Training episodes per seed.")
    parser.add_argument("--eval-eps", type=int, default=8, help="Held-out unseen-shift eval episodes per seed.")
    parser.add_argument("--max-steps", type=int, default=120, help="Episode horizon in steps.")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device ('cuda' or 'cpu').")
    parser.add_argument(
        "--permute-actions",
        action="store_true",
        help="Enable hidden continuous actuator axis/sign permutation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    run_step4b_benchmark(
        seeds=args.seeds,
        train_eps=int(args.train_eps),
        eval_eps=int(args.eval_eps),
        max_steps=int(args.max_steps),
        device=str(args.device),
        permute_actions=bool(args.permute_actions),
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
