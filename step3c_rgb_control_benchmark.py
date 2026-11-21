"""Step 3c End-to-End Raw RGB 64x64 Latent EFE Control Benchmark (`step3c_rgb_control_benchmark.py`).

Evaluates end-to-end raw RGB control (`BlackBoxRGBAdapter` with 16x16 animated
pixel exogenous distractor + 8 actions including `ACT_NOISY_TV`) across:
- `random`: uniform random 8-action baseline
- `no_cib`: `RGBLatentEFEPlanner` with CIB disabled (`beta_exo=5.0, lambda_inv=0, lambda_ortho=0`)
- `cib_rssm`: `RGBLatentEFEPlanner` with Step 3b CIB-RSSM (`beta_exo=0.001, lambda_inv=1.5, lambda_ortho=2.0`)

Strict Audit-Proof Protocols:
- Eval-first disjoint layout partitioning (`Overlap == 0` guaranteed).
- FP32 unpadded uniform world-model replay (`sample_wm_batch`) + 50-step
  `lambda_ortho` warmup (`wm_warmup_steps=600`) + Phase A warmup health gate.
- Transition-aligned Active Inference Ambiguity scoring (`planner.score_outcome(nobs)`).
- 32 held-out probe sequences (`N_train = 384 > 256` features) for well-conditioned
  Ridge `R^2_exo(endo)` vs `R^2_exo(exo)` (`ridge=0.1`).
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np
import torch

from core.rgb_latent_planner import RGBLatentEFEPlanner, RGBLatentPlannerConfig
from envs.rgb_minigrid_adapter import BlackBoxRGBAdapter
from train_step3_world_model import _evaluate_disentanglement
from world_model.factorized_rssm import RSSMConfig
from world_model.latent_efe_heads import EFEHeadsConfig

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _sample_eval_first_disjoint_seeds(
    adapter: BlackBoxRGBAdapter,
    n_eval: int,
    n_train: int,
    eval_start_seed: int = 50000,
    train_start_seed: int = 1000,
) -> tuple[list[int], list[int], set[str], int]:
    """Sample `n_eval` unique held-out layouts FIRST, then `n_train` seeds disjoint from `eval_fps`."""
    eval_seeds: list[int] = []
    eval_fps: set[str] = set()
    cand = eval_start_seed
    while len(eval_seeds) < n_eval:
        adapter.reset(seed=cand)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            eval_seeds.append(cand)
            eval_fps.add(fp)
        cand += 1

    train_seeds: list[int] = []
    train_fps: set[str] = set()
    cand = train_start_seed
    while len(train_seeds) < n_train:
        adapter.reset(seed=cand)
        fp = adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            train_seeds.append(cand)
            train_fps.add(fp)
        cand += 1

    overlap = len(train_fps & eval_fps)
    assert overlap == 0, f"Disjoint train/eval layout invariant violated: overlap={overlap}"
    return train_seeds, eval_seeds, eval_fps, overlap


def _run_episode(
    adapter: BlackBoxRGBAdapter,
    planner: RGBLatentEFEPlanner | None,
    seed: int,
    max_steps: int,
    eval_mode: bool,
    explore_only: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    obs = adapter.reset(seed=seed)
    if planner is not None:
        planner.reset_episode()

    rgbs = [obs]
    acts, rews, epis, dones = [], [], [], []
    audits = [adapter.get_audit_info()]
    noisy_steps = 0
    solved = False

    for _ in range(max_steps):
        if planner is None:
            a = int(rng.integers(0, adapter.n_actions))
        else:
            a, _belief, _epi_prev = planner.select_action(obs, eval_mode=eval_mode, explore_only=explore_only)

        if adapter.is_noisy_action(a):
            noisy_steps += 1
        nobs, rew, done = adapter.step(a)

        # Score outcome `(s_t, a_t -> s_{t+1})` strictly on `nobs` so ambiguity cost aligns with `a_t`
        epi_t = 0.0 if (planner is None or eval_mode) else planner.score_outcome(nobs)

        acts.append(a)
        rews.append(float(rew))
        epis.append(float(epi_t))
        dones.append(1.0 if done else 0.0)
        rgbs.append(nobs)
        audits.append(adapter.get_audit_info())
        obs = nobs
        if rew > 0.0:
            solved = True
        if done:
            break

    steps = len(acts)
    return {
        "rgbs": np.stack(rgbs, axis=0),
        "acts": np.array(acts, dtype=np.int64),
        "rews": np.array(rews, dtype=np.float32),
        "epis": np.array(epis, dtype=np.float32),
        "dones": np.array(dones, dtype=np.float32),
        "audits": audits,
        "solved": solved,
        "steps": steps,
        "noisy_rate": float(noisy_steps) / max(1, steps),
    }


def _build_fixed_eval_probe_sequences(
    adapter: BlackBoxRGBAdapter,
    eval_seeds: list[int],
    seq_len: int,
    rng: np.random.Generator,
    min_probe_seqs: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Collect >=32 fixed-length held-out sequences (`N_train >= 384 > 256`) for well-conditioned Ridge probes."""
    clean_actions = [a for a in range(adapter.n_actions) if not adapter.is_noisy_action(a)]
    rgbs, acts, audits = [], [], []
    reps = max(1, (min_probe_seqs + len(eval_seeds) - 1) // max(1, len(eval_seeds)))
    probe_seed_list = (eval_seeds * reps)[: max(min_probe_seqs, len(eval_seeds))]
    for s in probe_seed_list:
        obs = adapter.reset(seed=s)
        ep_rgb = [obs]
        ep_act = []
        ep_aud = [adapter.get_audit_info()]
        for _ in range(seq_len - 1):
            a = int(rng.choice(clean_actions))
            nobs, _r, done = adapter.step(a)
            ep_act.append(a)
            ep_rgb.append(nobs)
            ep_aud.append(adapter.get_audit_info())
            if done:
                obs = adapter.reset(seed=s)
                ep_rgb[-1] = obs
                ep_aud[-1] = adapter.get_audit_info()
        rgbs.append(np.stack(ep_rgb, axis=0))
        acts.append(np.array(ep_act, dtype=np.int64))
        audits.extend(ep_aud)
    return np.stack(rgbs, axis=0), np.stack(acts, axis=0), audits


def run_step3c_benchmark(
    env_id: str = "MiniGrid-Empty-Random-6x6-v0",
    warmup_eps: int = 60,
    online_eps: int = 80,
    eval_eps: int = 16,
    max_steps: int = 120,
    wm_warmup_steps: int = 600,
    ortho_warmup_steps: int = 50,
    wm_steps_per_ep: int = 1,
    efe_steps_per_ep: int = 6,
    seed: int = 0,
    shuffle_actions: bool = False,
    ckpt_path: str | None = None,
) -> dict[str, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Step 3c End-to-End Raw RGB Latent EFE Control ({env_id}, device={device}, fp32=True, "
        f"warmup={warmup_eps}, online={online_eps}, eval={eval_eps}, wm_warmup={wm_warmup_steps}, "
        f"ortho_warmup={ortho_warmup_steps}, shuffle_actions={shuffle_actions}) ==="
    )

    ad_tr = BlackBoxRGBAdapter(env_id=env_id, seed=seed, shuffle_actions=shuffle_actions, exo_distractor=True)
    ad_ev = BlackBoxRGBAdapter(env_id=env_id, seed=seed + 100, shuffle_actions=shuffle_actions, exo_distractor=True)
    if shuffle_actions:
        ad_ev._action_perm = list(ad_tr._action_perm)

    total_train_eps = warmup_eps + online_eps
    train_seeds, eval_seeds, _eval_fps, overlap = _sample_eval_first_disjoint_seeds(
        ad_ev, n_eval=eval_eps, n_train=total_train_eps
    )
    probe_rng = np.random.default_rng(seed + 777)
    rgb_probe, act_probe, aud_probe = _build_fixed_eval_probe_sequences(
        ad_ev, eval_seeds, seq_len=16, rng=probe_rng, min_probe_seqs=32
    )
    print(
        f"  Disjoint split ready | Overlap={overlap}/{eval_eps} | "
        f"probe_seqs={rgb_probe.shape[0]} | using_real_gym={ad_tr.using_real_gym}"
    )

    results: dict[str, dict[str, float]] = {}

    # 1. Random baseline on identical held-out eval_seeds
    rand_rng = np.random.default_rng(seed + 11)
    rand_eps = [_run_episode(ad_ev, None, s, max_steps, True, False, rand_rng) for s in eval_seeds]
    results["random"] = {
        "eval_solve": float(np.mean([e["solved"] for e in rand_eps])),
        "mean_steps": float(np.mean([e["steps"] for e in rand_eps])),
        "eval_noise": float(np.mean([e["noisy_rate"] for e in rand_eps])),
        "overlap": float(overlap),
    }
    print(
        f"  {'random':10s} | EvalSolve={results['random']['eval_solve']*100:5.1f}% | "
        f"MeanSteps={results['random']['mean_steps']:5.1f} | EvalNoise={results['random']['eval_noise']:.3f}"
    )

    # 2. Fair ablation: `no_cib` vs `cib_rssm` (identical planner, heads, seeds, and budget)
    rssm_configs = {
        "no_cib": RSSMConfig(
            n_actions=ad_tr.n_actions,
            lambda_recon=100.0,
            beta_endo=0.05,
            beta_exo=5.0,
            lambda_inv=0.0,
            lambda_ortho=0.0,
        ),
        "cib_rssm": RSSMConfig(
            n_actions=ad_tr.n_actions,
            lambda_recon=100.0,
            beta_endo=0.10,
            beta_exo=0.001,
            lambda_inv=1.5,
            lambda_ortho=2.0,
        ),
    }

    planner_cfg = RGBLatentPlannerConfig(
        seq_len=16,
        wm_batch_size=32,
        efe_batch_size=32,
        ortho_warmup_steps=ortho_warmup_steps,
        train_eps_decay_episodes=max(1, online_eps),
        use_bf16=False,
    )
    efe_cfg = EFEHeadsConfig()

    for label, r_cfg in rssm_configs.items():
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        planner = RGBLatentEFEPlanner(
            rssm_cfg=r_cfg,
            efe_cfg=efe_cfg,
            planner_cfg=planner_cfg,
            device=device,
            seed=seed,
        )
        ep_rng = np.random.default_rng(seed + 22)

        # Phase A: Warmup exploration + FP32 unpadded world-model training with 50-step L_ortho warmup
        warmup_solves = 0
        for s in train_seeds[:warmup_eps]:
            ep = _run_episode(ad_tr, planner, s, max_steps, eval_mode=False, explore_only=True, rng=ep_rng)
            planner.replay.add_episode(ep["rgbs"], ep["acts"], ep["rews"], ep["epis"], ep["dones"])
            warmup_solves += int(ep["solved"])
        planner.train_world_model_steps(n_steps=wm_warmup_steps)
        warm_m = _evaluate_disentanglement(planner.rssm, rgb_probe, act_probe, aud_probe, device)
        print(
            f"    [Warmup Gate {label:8s}] Codes/K={warm_m['mean_unique_codes']:.2f} | "
            f"InvHead={warm_m['inv_head_acc']*100:5.1f}% (Blk={warm_m['black_inv_acc']*100:4.1f}%) | "
            f"R2_exo(endo)={warm_m['r2_exo_endo']:5.3f} | R2_exo(exo)={warm_m['r2_exo_exo']:5.3f} | "
            f"exo16={warm_m['mse_exo_patch']:.4f}"
        )
        planner.train_efe_heads_steps(n_steps=80)

        # Phase B: Online Latent EFE Control + Joint Replay Training
        online_solves = 0
        for s in train_seeds[warmup_eps:]:
            ep = _run_episode(ad_tr, planner, s, max_steps, eval_mode=False, explore_only=False, rng=ep_rng)
            planner.replay.add_episode(ep["rgbs"], ep["acts"], ep["rews"], ep["epis"], ep["dones"])
            planner.episodes_seen += 1
            online_solves += int(ep["solved"])
            if wm_steps_per_ep > 0:
                planner.train_world_model_steps(n_steps=wm_steps_per_ep)
            if efe_steps_per_ep > 0:
                planner.train_efe_heads_steps(n_steps=efe_steps_per_ep)

        # Evaluation on strictly disjoint held-out layouts (deterministic 2-step EFE + loop/ambiguity avoidance)
        eval_runs = [
            _run_episode(ad_ev, planner, s, max_steps, eval_mode=True, explore_only=False, rng=ep_rng)
            for s in eval_seeds
        ]
        dis_m = _evaluate_disentanglement(planner.rssm, rgb_probe, act_probe, aud_probe, device)
        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
        wall_sec = time.perf_counter() - t0

        m = {
            "eval_solve": float(np.mean([e["solved"] for e in eval_runs])),
            "mean_steps": float(np.mean([e["steps"] for e in eval_runs])),
            "eval_noise": float(np.mean([e["noisy_rate"] for e in eval_runs])),
            "train_warmup_solve": float(warmup_solves) / max(1, warmup_eps),
            "train_online_solve": float(online_solves) / max(1, online_eps),
            "r2_exo_endo": dis_m["r2_exo_endo"],
            "r2_exo_exo": dis_m["r2_exo_exo"],
            "inv_head_acc": dis_m["inv_head_acc"],
            "black_inv_acc": dis_m["black_inv_acc"],
            "mean_unique_codes": dis_m["mean_unique_codes"],
            "mse_exo_patch": dis_m["mse_exo_patch"],
            "peak_vram_gb": peak_gb,
            "wall_sec": wall_sec,
            "overlap": float(overlap),
        }
        results[label] = m
        print(
            f"  {label:10s} | EvalSolve={m['eval_solve']*100:5.1f}% | MeanSteps={m['mean_steps']:5.1f} | "
            f"EvalNoise={m['eval_noise']:.3f} | Codes/K={m['mean_unique_codes']:.2f} | "
            f"InvHead={m['inv_head_acc']*100:4.1f}% (Blk={m['black_inv_acc']*100:4.1f}%) | "
            f"R2_exo(endo)={m['r2_exo_endo']:5.3f} | R2_exo(exo)={m['r2_exo_exo']:5.3f} | "
            f"exo16={m['mse_exo_patch']:.4f} | VRAM={peak_gb:.2f}GB | {wall_sec:.1f}s"
        )

        if label == "cib_rssm" and ckpt_path is not None:
            d1 = planner.save_atomic(ckpt_path, extra={"env_id": env_id, "metrics": m})
            _, d2 = planner.load_atomic(ckpt_path)
            assert d1 == d2
            print(f"  Atomic checkpoint saved & verified: {ckpt_path} (sha256={d1})")

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 3c End-to-End Raw RGB Latent EFE Control Benchmark.")
    ap.add_argument("--env-id", type=str, default="MiniGrid-Empty-Random-6x6-v0")
    ap.add_argument("--warmup-eps", type=int, default=60)
    ap.add_argument("--online-eps", type=int, default=80)
    ap.add_argument("--eval-eps", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--wm-warmup-steps", type=int, default=600)
    ap.add_argument("--ortho-warmup-steps", type=int, default=50)
    ap.add_argument("--wm-steps-per-ep", type=int, default=1)
    ap.add_argument("--efe-steps-per-ep", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-actions", action="store_true")
    ap.add_argument("--ckpt-path", type=str, default="ckpts_step3c/rgb_efe_planner.pkl")
    args = ap.parse_args()
    run_step3c_benchmark(
        env_id=args.env_id,
        warmup_eps=args.warmup_eps,
        online_eps=args.online_eps,
        eval_eps=args.eval_eps,
        max_steps=args.max_steps,
        wm_warmup_steps=args.wm_warmup_steps,
        ortho_warmup_steps=args.ortho_warmup_steps,
        wm_steps_per_ep=args.wm_steps_per_ep,
        efe_steps_per_ep=args.efe_steps_per_ep,
        seed=args.seed,
        shuffle_actions=args.shuffle_actions,
        ckpt_path=args.ckpt_path,
    )


if __name__ == "__main__":
    main()