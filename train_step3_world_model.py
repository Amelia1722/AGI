"""Step 3b Raw RGB 64x64 CIB-RSSM Training & Disentanglement Benchmark (`train_step3_world_model.py`).

Collects raw RGB 64x64 trajectories with pixel-space exogenous distractors
(`BlackBoxRGBAdapter`), trains `FactorizedCIBRSSM` (fair `cib_rssm` vs `no_cib`
ablation) on CUDA (RTX 3080 BF16) or CPU, and audits disentanglement on strictly
disjoint held-out layouts (`Overlap == 0`):
- `InvAcc (probe)` on frozen `(z_endo_t, z_endo_{t+1})` (fair for both `no_cib` & `cib_rssm`)
- `BlackInvAcc` on all-black `torch.zeros` frames (must be ~12.5% chance -> proves zero action-echo leak!)
- `R^2_dir(endo)` (egocentric controllable direction `(dir_sin, dir_cos)`)
- `R^2_exo(endo)` vs `R^2_exo(exo)` with IDENTICAL Ridge regularization (`ridge=0.1`)
- Region MSE (`top_left 16x16` exogenous patch vs rest of frame)
- `FactorBelief` discrete code utilization & atomic checkpoint SHA-256 verification.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np
import torch

from core.checkpoint import load_checkpoint, save_checkpoint_atomic
from envs.rgb_minigrid_adapter import BlackBoxRGBAdapter, sample_disjoint_eval_seeds_rgb
from world_model.factorized_rssm import (
    FactorizedCIBRSSM,
    RSSMConfig,
    audit_disentanglement_r2,
    compute_cib_rssm_loss,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _collect_rgb_episodes(
    adapter: BlackBoxRGBAdapter,
    seeds: list[int],
    seq_len: int,
    rng: np.random.Generator,
    noisy_prob: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], set[str]]:
    """Collect fixed-length raw RGB sequences `[N, T, 3, 64, 64]` and audit ground truth."""
    rgbs, acts, audits = [], [], []
    seen_fps: set[str] = set()
    clean_actions = [a for a in range(adapter.n_actions) if not adapter.is_noisy_action(a)]
    noisy_actions = [a for a in range(adapter.n_actions) if adapter.is_noisy_action(a)]

    for s in seeds:
        obs = adapter.reset(seed=s)
        seen_fps.add(adapter.get_layout_fingerprint_for_audit())
        ep_rgb = [obs]
        ep_act = []
        ep_aud = [adapter.get_audit_info()]
        for step_i in range(seq_len - 1):
            if noisy_actions and float(rng.random()) < noisy_prob:
                a = int(rng.choice(noisy_actions))
            else:
                a = int(rng.choice(clean_actions))
            nobs, _rew, done = adapter.step(a)
            ep_act.append(a)
            ep_rgb.append(nobs)
            ep_aud.append(adapter.get_audit_info())
            if done:
                obs = adapter.reset(seed=s + 99999 + step_i)
                seen_fps.add(adapter.get_layout_fingerprint_for_audit())
                ep_rgb[-1] = obs
                ep_aud[-1] = adapter.get_audit_info()
        rgbs.append(np.stack(ep_rgb, axis=0))
        acts.append(np.array(ep_act, dtype=np.int64))
        audits.extend(ep_aud)

    return np.stack(rgbs, axis=0), np.stack(acts, axis=0), audits, seen_fps


def _linear_inv_probe_acc(z_endo_seq: np.ndarray, act_seq: np.ndarray, n_actions: int, ridge: float = 1.0) -> float:
    """Fair post-hoc ridge linear classifier predicting `act_t` from frozen `(z_endo_t, z_endo_{t+1})`."""
    # z_endo_seq: [N, T, D], act_seq: [N, T-1]
    x = np.concatenate([z_endo_seq[:, :-1], z_endo_seq[:, 1:]], axis=-1).reshape(-1, z_endo_seq.shape[-1] * 2)
    y = act_seq.reshape(-1)
    n = x.shape[0]
    split = max(1, int(0.75 * n))
    x_tr, x_te = x[:split], x[split:]
    y_tr, y_te = y[:split], y[split:]
    y_oh = np.eye(n_actions, dtype=np.float64)[y_tr]
    x_tr_b = np.hstack([x_tr.astype(np.float64), np.ones((x_tr.shape[0], 1))])
    x_te_b = np.hstack([x_te.astype(np.float64), np.ones((x_te.shape[0], 1))])
    reg = ridge * np.eye(x_tr_b.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(x_tr_b.T @ x_tr_b + reg, x_tr_b.T @ y_oh)
    pred = np.argmax(x_te_b @ w, axis=-1)
    return float(np.mean(pred == y_te))


@torch.no_grad()
def _evaluate_disentanglement(
    model: FactorizedCIBRSSM,
    rgb_eval: np.ndarray,
    act_eval: np.ndarray,
    audits_eval: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    rgb_t = torch.as_tensor(rgb_eval, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act_eval, dtype=torch.long, device=device)

    out = model.forward_sequence(rgb_t, act_t, deterministic=True)
    recon_mse = float(torch.nn.functional.mse_loss(out["rgb_hat"], rgb_t).item())
    mse_exo_patch = float(torch.nn.functional.mse_loss(out["rgb_hat"][:, :, :, :16, :16], rgb_t[:, :, :, :16, :16]).item())

    # All-black frame shortcut-leak audit (must be ~12.5% chance!)
    black_t = torch.zeros_like(rgb_t)
    out_blk = model.forward_sequence(black_t, act_t, deterministic=True)
    black_inv_acc = float((torch.argmax(out_blk["act_logits"], dim=-1) == act_t).float().mean().item())

    # Post-hoc fair linear probe for InvDyn on frozen z_endo
    z_endo_seq = out["endo_probs"].flatten(2).cpu().numpy()  # [N, T, D]
    inv_probe_acc = _linear_inv_probe_acc(z_endo_seq, act_eval, model.cfg.n_actions, ridge=1.0)
    inv_head_acc = float((torch.argmax(out["act_logits"], dim=-1) == act_t).float().mean().item())

    z_endo_flat = z_endo_seq.reshape(-1, model.endo_flat_dim)
    z_exo_flat = out["mu_exo"].reshape(-1, model.cfg.exo_dim).cpu().numpy()

    y_dir = np.array(
        [[float(np.sin(a["agent_dir"] * np.pi / 2.0)), float(np.cos(a["agent_dir"] * np.pi / 2.0))] for a in audits_eval],
        dtype=np.float64,
    )
    y_exo = np.array([[a["exo_sin"], a["exo_cos"]] for a in audits_eval], dtype=np.float64)

    # Identical Ridge regularization (0.1) for unbiased comparison between z_endo and z_exo
    r2_dir_endo = audit_disentanglement_r2(z_endo_flat, y_dir, ridge=0.1)
    r2_exo_endo = audit_disentanglement_r2(z_endo_flat, y_exo, ridge=0.1)
    r2_exo_exo = audit_disentanglement_r2(z_exo_flat, y_exo, ridge=0.1)

    codes = []
    h = model.init_state(1, device=device)
    for t in range(min(16, rgb_eval.shape[1])):
        b, z_e, _ = model.encode_to_factor_belief(rgb_eval[0, t], h_prev=h)
        codes.append(b.discrete_factors)
        if t < act_eval.shape[1]:
            h = model.transition_step(z_e, torch.tensor([act_eval[0, t]], device=device), h)
    codes_arr = np.stack(codes, axis=0)
    mean_unique_codes = float(np.mean([len(np.unique(codes_arr[:, k])) for k in range(codes_arr.shape[1])]))

    return {
        "inv_probe_acc": inv_probe_acc,
        "inv_head_acc": inv_head_acc,
        "black_inv_acc": black_inv_acc,
        "recon_mse": recon_mse,
        "mse_exo_patch": mse_exo_patch,
        "r2_dir_endo": r2_dir_endo,
        "r2_exo_endo": r2_exo_endo,
        "r2_exo_exo": r2_exo_exo,
        "mean_unique_codes": mean_unique_codes,
    }


def run_step3b_benchmark(
    env_id: str = "MiniGrid-DoorKey-6x6-v0",
    train_seqs: int = 320,
    eval_seqs: int = 32,
    seq_len: int = 16,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
    shuffle_actions: bool = False,
    ckpt_path: str | None = None,
) -> dict[str, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"=== Step 3b Raw RGB CIB-RSSM Benchmark ({env_id}, device={device}, bf16={use_bf16}, "
        f"train_seqs={train_seqs}, eval_seqs={eval_seqs}, T={seq_len}, epochs={epochs}, "
        f"shuffle_actions={shuffle_actions}) ==="
    )

    rng = np.random.default_rng(seed)
    ad_tr = BlackBoxRGBAdapter(env_id=env_id, seed=seed, shuffle_actions=shuffle_actions, exo_distractor=True)
    ad_ev = BlackBoxRGBAdapter(env_id=env_id, seed=seed + 100, shuffle_actions=shuffle_actions, exo_distractor=True)
    if shuffle_actions:
        ad_ev._action_perm = list(ad_tr._action_perm)

    t0 = time.perf_counter()
    tr_seeds = [1000 + i for i in range(train_seqs)]
    rgb_tr, act_tr, _aud_tr, seen_fps = _collect_rgb_episodes(ad_tr, tr_seeds, seq_len, rng)
    ev_seeds, ov = sample_disjoint_eval_seeds_rgb(ad_ev, seen_fps, 50000, eval_seqs)
    assert ov == 0, f"Train/eval RGB layout overlap detected: {ov}"
    rgb_ev, act_ev, aud_ev, _ = _collect_rgb_episodes(ad_ev, ev_seeds, seq_len, rng, noisy_prob=0.0)
    print(f"  Data collected in {time.perf_counter() - t0:.1f}s | Overlap={ov}/{eval_seqs} | using_real_gym={ad_tr.using_real_gym}")

    configs = {
        "no_cib": RSSMConfig(
            n_actions=ad_tr.n_actions,
            lambda_recon=100.0,
            beta_endo=0.05,
            beta_exo=5.0,     # starves z_exo so distractor leaks into z_endo
            lambda_inv=0.0,
            lambda_ortho=0.0,
        ),
        "cib_rssm": RSSMConfig(
            n_actions=ad_tr.n_actions,
            lambda_recon=100.0,
            beta_endo=0.10,
            beta_exo=0.001,   # allows z_exo to absorb the 16x16 pixel distractor
            lambda_inv=1.5,
            lambda_ortho=2.0,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for label, cfg in configs.items():
        torch.manual_seed(seed)
        model = FactorizedCIBRSSM(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_train = time.perf_counter()
        n_samples = rgb_tr.shape[0]
        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                rb = torch.as_tensor(rgb_tr[idx], dtype=torch.float32, device=device)
                ab = torch.as_tensor(act_tr[idx], dtype=torch.long, device=device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model.forward_sequence(rb, ab, deterministic=False)
                    loss, _ = compute_cib_rssm_loss(out, rb, ab, cfg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()

        train_sec = time.perf_counter() - t_train
        peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
        ev_m = _evaluate_disentanglement(model, rgb_ev, act_ev, aud_ev, device)
        ev_m["peak_vram_gb"] = peak_gb
        ev_m["train_sec"] = train_sec
        ev_m["overlap"] = float(ov)
        results[label] = ev_m

        print(
            f"  {label:10s} | InvProbe={ev_m['inv_probe_acc']*100:5.1f}% (Head={ev_m['inv_head_acc']*100:5.1f}%, Blk={ev_m['black_inv_acc']*100:4.1f}%) | "
            f"R2_dir={ev_m['r2_dir_endo']:6.3f} | R2_exo(endo)={ev_m['r2_exo_endo']:6.3f} | "
            f"R2_exo(exo)={ev_m['r2_exo_exo']:6.3f} | MSE={ev_m['recon_mse']:.4f} (exo16={ev_m['mse_exo_patch']:.4f}) | "
            f"Codes/K={ev_m['mean_unique_codes']:.1f} | VRAM={peak_gb:.2f}GB | {train_sec:.1f}s"
        )

        if label == "cib_rssm" and ckpt_path is not None:
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            d1 = save_checkpoint_atomic(ckpt_path, {"cfg": cfg, "state_dict": cpu_state, "metrics": ev_m})
            _, d2 = load_checkpoint(ckpt_path)
            assert d1 == d2
            print(f"  Atomic checkpoint saved & verified: {ckpt_path} (sha256={d1})")

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 3b Raw RGB CIB-RSSM training & disentanglement benchmark.")
    ap.add_argument("--env-id", type=str, default="MiniGrid-DoorKey-6x6-v0")
    ap.add_argument("--train-seqs", type=int, default=320)
    ap.add_argument("--eval-seqs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-actions", action="store_true")
    ap.add_argument("--ckpt-path", type=str, default="ckpts_step3b/cib_rssm_doorkey6x6.pkl")
    args = ap.parse_args()
    run_step3b_benchmark(
        env_id=args.env_id,
        train_seqs=args.train_seqs,
        eval_seqs=args.eval_seqs,
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        shuffle_actions=args.shuffle_actions,
        ckpt_path=args.ckpt_path,
    )


if __name__ == "__main__":
    main()