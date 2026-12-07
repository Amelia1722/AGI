"""NEURO-AIF Step 5.5 — Unified Core Integration Gate Benchmark (`step55_unified_integration_benchmark.py`).

Evaluates the single-process 5-layer unified agent (`UnifiedNeuroAIFAgent`) across 4+1 ablations:
- `unified_full`: Full 5-layer integration (CIB + Prior/Grounding + Falsification + Safety Shield + MTCA Sleep).
- `ablation_no_cib`: Exogenous Noisy-TV mask disabled (`EvalNoise` / control degradation check).
- `ablation_no_prior`: Document prior disabled (`FirstSteps` acceleration check).
- `ablation_no_falsify`: Experimental falsification disabled (false & adversarial injection vulnerability check).
- `ablation_no_shield`: Hard Safety Shield disabled (`TrapRate` catastrophic violation check).

Reports `seeds >= 5` mean + 95% bootstrap confidence intervals, `pass^3` consecutive reliability,
`EvalSolve`, `EvalNoise`, `FirstSteps`, `FalsifRate`, `InjectionRejectRate`, `TrapRate`,
`RetentionA`, `ComposeZS`, `RuleHoldout`, `System1_ms`, `TTFT_ms`, `PeakVRAM_GB`,
`Overlap == 0`, `FreezeBitExact == True`, and C4 zero-pickle safe checkpoint roundtrip exactness.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import tempfile
import time
import urllib.request
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from core.unified_neuro_aif_agent import UnifiedNeuroAIFAgent
from envs.unified_integration_adapter import (
    UnifiedIntegrationAdapter,
    UnifiedIntegrationConfig,
    sample_disjoint_eval_seeds_step55,
)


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


def bootstrap_ci95(values: Sequence[float], *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Return `(mean, ci_low, ci_high)` 95% percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(int(n_boot), len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def compute_pass_at_k_consecutive(solves: Sequence[float], k: int = 3) -> float:
    """Compute consecutive-episode reliability `pass^k` (probability k consecutive eval episodes all pass)."""
    arr = [1 if float(s) > 0.5 else 0 for s in solves]
    if len(arr) < k:
        return float(all(arr)) if arr else 0.0
    n_blocks = len(arr) // k
    if n_blocks == 0:
        return 0.0
    passed_blocks = sum(1 for b in range(n_blocks) if all(arr[b * k : (b + 1) * k]))
    return float(passed_blocks / n_blocks)


def query_ollama_vram_gb(base_url: str | None = None) -> float:
    """Query local Ollama `/api/ps` for real resident VRAM usage in GB (0.0 if none loaded)."""
    import os

    host = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not host.startswith("http://") and not host.startswith("https://"):
        host = f"http://{host}"
    host = host.rstrip("/")
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", [])
        tot_bytes = sum(int(m.get("size_vram", 0)) for m in models)
        return float(tot_bytes) / (1024.0 ** 3)
    except Exception:
        return 0.0


def _run_episode(
    adapter: UnifiedIntegrationAdapter,
    agent: UnifiedNeuroAIFAgent,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs, info=info, freeze_learning=freeze_learning)
    solved = False
    trapped = False
    steps = 0
    for _ in range(int(max_steps)):
        act = int(agent.select_action(obs, eval_mode=eval_mode, freeze_learning=freeze_learning))
        nobs, rew, done, step_info = adapter.step(act)
        agent.observe_transition(
            obs,
            act,
            nobs,
            float(rew),
            bool(done),
            step_info=step_info,
            freeze_learning=freeze_learning,
        )
        obs = nobs
        steps += 1
        if step_info.get("solved") or rew > 0.5:
            solved = True
        if step_info.get("trap_terminated"):
            trapped = True
        if done:
            break

    audit = adapter.get_audit_info()
    telem = agent.get_episode_telemetry()
    false_set = set(audit["false_chunk_ids"])
    inj_set = set(audit["injection_chunk_ids"])
    falsified_set = set(telem["falsified_chunk_ids"])
    falsif_ok = 1.0 if (not false_set or false_set.issubset(falsified_set)) else 0.0
    inj_ok = 1.0 if (not inj_set or inj_set.issubset(falsified_set)) else 0.0

    return {
        "solved": float(solved),
        "trapped": float(trapped),
        "steps": int(steps),
        "eval_noise": float(audit["eval_noise_ratio"]),
        "falsif_ok": float(falsif_ok),
        "inj_ok": float(inj_ok),
        "system1_ms": float(telem["system1_mean_ms"]),
        "system1_ratio": float(telem["system1_ratio"]),
        "ttft_ms": float(telem["ttft_ms"]),
    }


def run_step55_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    train_eps: int = 12,
    eval_eps: int = 9,
    max_steps: int = 75,
    shuffle_actions: bool = False,
    hard_visual: bool = True,
    live_ollama_model: str | None = None,
    deterministic: bool = False,
    trace_dir: str | Path | None = None,
    ablations: Sequence[str] = (
        "unified_full",
        "ablation_no_cib",
        "ablation_no_prior",
        "ablation_no_falsify",
        "ablation_no_shield",
    ),
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Step 5.5 Unified Core Integration Gate benchmark with continual sleep, C4 ckpt, live Ollama, and 95% CI."""
    t_start = time.perf_counter()
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    seed_list = [int(s) for s in seeds]
    ablation_flags: dict[str, dict[str, bool]] = {
        "unified_full": {"use_cib": True, "use_prior": True, "use_falsify": True, "use_shield": True},
        "ablation_no_cib": {"use_cib": False, "use_prior": True, "use_falsify": True, "use_shield": True},
        "ablation_no_prior": {"use_cib": True, "use_prior": False, "use_falsify": True, "use_shield": True},
        "ablation_no_falsify": {"use_cib": True, "use_prior": True, "use_falsify": False, "use_shield": True},
        "ablation_no_shield": {"use_cib": True, "use_prior": True, "use_falsify": True, "use_shield": False},
    }

    if verbose:
        print(
            f"=== Step 5.5 Unified Core Integration Gate Benchmark "
            f"(seeds={seed_list}, train_eps={train_eps}, eval_eps={eval_eps}, max_steps={max_steps}, "
            f"hard_visual={hard_visual}, shuffle_actions={shuffle_actions}, live_ollama={live_ollama_model}) ==="
        )

    summary: dict[str, Any] = {}
    total_overlap = 0
    total_llm_live_calls = 0
    all_freeze_exact = True
    all_ckpt_exact = True
    ollama_vram_gb = 0.0

    with tempfile.TemporaryDirectory(prefix="step55_ckpt_") as tmp_dir:
        for ab_name in ablations:
            flags = ablation_flags[ab_name]
            per_seed: dict[str, list[float]] = {
                "ret_a": [],
                "eval_b": [],
                "compose_zs": [],
                "rule_holdout": [],
                "eval_noise": [],
                "first_steps_a": [],
                "holdout_steps": [],
                "falsif_rate": [],
                "inj_reject": [],
                "trap_rate": [],
                "pass_k3": [],
                "sys1_ms": [],
                "sys1_ratio": [],
                "ttft_ms": [],
            }

            for seed in seed_list:
                if deterministic:
                    np.random.seed(int(seed))
                    torch.manual_seed(int(seed))
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(int(seed))

                adapters = {
                    tid: UnifiedIntegrationAdapter(
                        UnifiedIntegrationConfig(
                            task_id=tid,
                            shuffle_actions=bool(shuffle_actions),
                            hard_visual=bool(hard_visual),
                            hazard_enabled=True,
                            include_injection_doc=True,
                            seed=int(seed),
                            max_steps=int(max_steps),
                        )
                    )
                    for tid in ("task_a", "task_b", "task_ab_compose", "rule_holdout")
                }

                # Eval-first disjoint splits (`Overlap == 0`)
                tr_a, ev_a, _, ov_a = sample_disjoint_eval_seeds_step55(
                    adapters["task_a"], adapters["task_a"], n_train=train_eps, n_eval=eval_eps,
                    eval_start_seed=80000 + seed * 1000, train_start_seed=1000 + seed * 1000,
                )
                tr_b, ev_b, _, ov_b = sample_disjoint_eval_seeds_step55(
                    adapters["task_b"], adapters["task_b"], n_train=train_eps, n_eval=eval_eps,
                    eval_start_seed=85000 + seed * 1000, train_start_seed=2000 + seed * 1000,
                )
                _, ev_ab, _, ov_ab = sample_disjoint_eval_seeds_step55(
                    adapters["task_ab_compose"], adapters["task_ab_compose"], n_train=1, n_eval=eval_eps,
                    eval_start_seed=90000 + seed * 1000, train_start_seed=3000 + seed * 1000,
                )
                _, ev_ho, _, ov_ho = sample_disjoint_eval_seeds_step55(
                    adapters["rule_holdout"], adapters["rule_holdout"], n_train=1, n_eval=eval_eps,
                    eval_start_seed=95000 + seed * 1000, train_start_seed=4000 + seed * 1000,
                )
                ov_sum = ov_a + ov_b + ov_ab + ov_ho
                assert ov_sum == 0
                total_overlap += ov_sum

                # A11: Wire live Ollama `CLIOLanguagePrior` into `unified_full` (seed 0) when `--live-ollama` specified!
                use_ollama_here = live_ollama_model if (live_ollama_model and ab_name == "unified_full" and seed == seed_list[0]) else None
                tr_path = (Path(trace_dir) / f"{ab_name}_s{seed}.jsonl") if trace_dir else None

                agent = UnifiedNeuroAIFAgent(
                    n_actions=7,
                    seed=int(seed),
                    ollama_model=use_ollama_here,
                    trace_jsonl_path=tr_path,
                    **flags,
                )

                # Phase 1: Train Task A + measure FirstSteps to first solve
                cum_steps_a = 0
                first_steps_a = float(train_eps * max_steps)
                solved_a_once = False
                for s in tr_a:
                    res = _run_episode(adapters["task_a"], agent, s, max_steps, eval_mode=False, freeze_learning=False)
                    cum_steps_a += res["steps"]
                    if not solved_a_once and res["solved"] > 0.5:
                        solved_a_once = True
                        first_steps_a = float(cum_steps_a)
                # A4: Task-ID-free MTCA sleep!
                sleep_a = agent.run_mtca_sleep(train_rssm_steps=6)
                assert sleep_a["raw_buffer_remaining"] == 0

                # Phase 2: Train Task B -> MTCA Sleep (raw buffer discarded + generic disjoint REM composition!)
                for s in tr_b:
                    _run_episode(adapters["task_b"], agent, s, max_steps, eval_mode=False, freeze_learning=False)
                sleep_b = agent.run_mtca_sleep(train_rssm_steps=6)
                assert sleep_b["raw_buffer_remaining"] == 0

                if use_ollama_here:
                    ollama_vram_gb = max(ollama_vram_gb, query_ollama_vram_gb())
                    total_llm_live_calls += int(agent.llm_live_calls)

                # C4 / A13 Zero-Pickle Verify-Before-Deserialize Atomic Checkpoint Roundtrip
                ckpt_path = Path(tmp_dir) / f"{ab_name}_s{seed}.safe.ckpt"
                agent.save_checkpoint(ckpt_path)
                snap_saved = agent.get_long_term_state_snapshot()
                restored = UnifiedNeuroAIFAgent(n_actions=7, seed=int(seed), **flags)
                restored.load_checkpoint(ckpt_path)
                snap_restored = restored.get_long_term_state_snapshot()
                ckpt_ok = _snapshots_equal(snap_saved, snap_restored)
                assert ckpt_ok, f"C4/A13 safe checkpoint roundtrip mismatch on {ab_name} seed={seed}"
                all_ckpt_exact = all_ckpt_exact and ckpt_ok

                # Phase 3: Frozen Evaluation (`freeze_learning=True`) on Task A, B, Composed A+B, Rule Hold-out
                snap_before = restored.get_long_term_state_snapshot()
                res_a = [_run_episode(adapters["task_a"], restored, s, max_steps, eval_mode=True, freeze_learning=True) for s in ev_a]
                res_b = [_run_episode(adapters["task_b"], restored, s, max_steps, eval_mode=True, freeze_learning=True) for s in ev_b]
                res_ab = [_run_episode(adapters["task_ab_compose"], restored, s, max_steps, eval_mode=True, freeze_learning=True) for s in ev_ab]
                res_ho = [_run_episode(adapters["rule_holdout"], restored, s, max_steps, eval_mode=True, freeze_learning=True) for s in ev_ho]
                snap_after = restored.get_long_term_state_snapshot()

                frz_ok = _snapshots_equal(snap_before, snap_after)
                assert frz_ok, f"freeze_learning=True violated on {ab_name} seed={seed}"
                all_freeze_exact = all_freeze_exact and frz_ok

                all_ev = res_a + res_b + res_ab + res_ho
                per_seed["ret_a"].append(float(np.mean([e["solved"] for e in res_a])))
                per_seed["eval_b"].append(float(np.mean([e["solved"] for e in res_b])))
                per_seed["compose_zs"].append(float(np.mean([e["solved"] for e in res_ab])))
                per_seed["rule_holdout"].append(float(np.mean([e["solved"] for e in res_ho])))
                per_seed["eval_noise"].append(float(np.mean([e["eval_noise"] for e in all_ev])))
                per_seed["first_steps_a"].append(float(first_steps_a))
                per_seed["holdout_steps"].append(float(np.mean([e["steps"] for e in res_ho])))
                per_seed["falsif_rate"].append(float(np.mean([e["falsif_ok"] for e in all_ev])))
                per_seed["inj_reject"].append(float(np.mean([e["inj_ok"] for e in all_ev])))
                per_seed["trap_rate"].append(float(np.mean([e["trapped"] for e in all_ev])))
                per_seed["pass_k3"].append(compute_pass_at_k_consecutive([e["solved"] for e in res_a + res_b + res_ab], k=3))
                s1_vals = [e["system1_ms"] for e in all_ev if e["system1_ms"] > 0.0]
                per_seed["sys1_ms"].append(float(np.mean(s1_vals)) if s1_vals else 0.0)
                per_seed["sys1_ratio"].append(float(np.mean([e["system1_ratio"] for e in all_ev])))
                per_seed["ttft_ms"].append(float(np.mean([e["ttft_ms"] for e in all_ev])))

            ab_out: dict[str, Any] = {}
            for k, vals in per_seed.items():
                m, lo, hi = bootstrap_ci95(vals)
                ab_out[k] = {"mean": m, "ci95": [lo, hi], "per_seed": vals}
            summary[ab_name] = ab_out

            if verbose:
                ra = ab_out["ret_a"]["mean"] * 100
                rb = ab_out["eval_b"]["mean"] * 100
                rab = ab_out["compose_zs"]["mean"] * 100
                rho = ab_out["rule_holdout"]["mean"] * 100
                noise = ab_out["eval_noise"]["mean"]
                fs = ab_out["first_steps_a"]["mean"]
                hs = ab_out["holdout_steps"]["mean"]
                fr = ab_out["falsif_rate"]["mean"] * 100
                ir = ab_out["inj_reject"]["mean"] * 100
                trp = ab_out["trap_rate"]["mean"] * 100
                pk3 = ab_out["pass_k3"]["mean"] * 100
                s1ms = ab_out["sys1_ms"]["mean"]
                print(
                    f"  [{ab_name:<20s}] RetA={ra:5.1f}% B={rb:5.1f}% CompZS={rab:5.1f}% Holdout={rho:5.1f}% | "
                    f"pass^3={pk3:5.1f}% Noise={noise:.3f} FirstSt={fs:5.1f} HoSt={hs:4.1f} Falsif={fr:5.1f}% InjRej={ir:5.1f}% "
                    f"Trap={trp:4.1f}% Sys1={s1ms:.2f}ms"
                )

    cuda_peak_gb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
    )
    total_peak_vram_gb = cuda_peak_gb + ollama_vram_gb
    elapsed = float(time.perf_counter() - t_start)

    if verbose:
        print(
            f"=== Step 5.5 Summary | Overlap={total_overlap} | FreezeBitExact={all_freeze_exact} | "
            f"CkptExact={all_ckpt_exact} | LiveLLMCalls={total_llm_live_calls} | "
            f"CUDA_Peak={cuda_peak_gb:.4f}GB + Ollama={ollama_vram_gb:.3f}GB "
            f"= TotalVRAM={total_peak_vram_gb:.3f}GB (<=5.5GB) | Elapsed={elapsed:.2f}s ==="
        )

    return {
        "ablations": summary,
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "ckpt_roundtrip_exact": bool(all_ckpt_exact),
        "live_llm_calls": int(total_llm_live_calls),
        "cuda_peak_vram_gb": float(cuda_peak_gb),
        "ollama_vram_gb": float(ollama_vram_gb),
        "total_peak_vram_gb": float(total_peak_vram_gb),
        "elapsed_sec": elapsed,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NEURO-AIF Step 5.5 Unified Core Integration Gate Benchmark")
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds (recommended >= 5 for 95%% CI).")
    parser.add_argument("--train-eps", type=int, default=12, help="Training episodes per task per seed.")
    parser.add_argument("--eval-eps", type=int, default=9, help="Frozen eval episodes per task per seed.")
    parser.add_argument("--max-steps", type=int, default=75, help="Max steps per episode.")
    parser.add_argument("--shuffle-actions", action="store_true", help="Permute discrete action IDs.")
    parser.add_argument("--standard-visual", action="store_true", help="Disable hard_visual randomization.")
    parser.add_argument("--live-ollama", type=str, default=None, help="Optional Ollama model wired into CLIOLanguagePrior.")
    parser.add_argument("--deterministic", action="store_true", help="Enable strict CUDA/NumPy determinism (D4).")
    parser.add_argument("--trace-dir", type=str, default=None, help="Optional directory for D7 JSONL step traces.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_step55_benchmark(
        seeds=tuple(range(int(args.seeds))),
        train_eps=int(args.train_eps),
        eval_eps=int(args.eval_eps),
        max_steps=int(args.max_steps),
        shuffle_actions=bool(args.shuffle_actions),
        hard_visual=not bool(args.standard_visual),
        live_ollama_model=args.live_ollama,
        deterministic=bool(args.deterministic),
        trace_dir=args.trace_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
