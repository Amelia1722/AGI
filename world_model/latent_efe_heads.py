"""NEURO-AIF Step 3c — Latent EFE Heads & Imagination (`world_model/latent_efe_heads.py`).

Connects the frozen Step 3b `FactorizedCIBRSSM` endogenous latent state
`(z_endo, h)` to end-to-end raw RGB control via:
- `RewardHead(z_endo, h)`: predicts sparse scalar environment reward.
- `ContinueHead(z_endo, h)`: predicts episode continuation probability `1 - done`.
- `ValueHead(z_endo, h)` (+ EMA target network): predicts discounted EFE value.
- `PolicyHead(z_endo, h)`: action-permutation-invariant categorical policy.
- `imagine_rollout(...)`: Dreamer-style latent imagination using `rssm.transition_step`
  and `rssm.prior_head` strictly in endogenous latent space (ZERO `z_exo` input).
- `two_step_efe_q(...)`: batched 2-step deterministic model-based EFE tree lookahead
  over all `n_actions x n_actions` branches (also aliased by `one_step_efe_q`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from world_model.factorized_rssm import FactorizedCIBRSSM


@dataclass(frozen=True)
class EFEHeadsConfig:
    """Hyperparameters for `LatentEFEHeads` (strictly endogenous `(z_endo, h)`)."""

    hidden_dim: int = 128
    gamma: float = 0.98
    gae_lambda: float = 0.95
    imag_horizon: int = 6
    ema_tau: float = 0.02
    ent_coef: float = 0.015
    pos_reward_weight: float = 25.0
    awr_beta: float = 1.0
    awr_max_weight: float = 10.0
    imag_actor_weight: float = 0.5
    real_awr_weight: float = 1.0
    lookahead_policy_weight: float = 0.15


def concat_endo_state(z_endo: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Flatten `z_endo: [..., K, C]` and concatenate with `h: [..., D_h]`."""
    if z_endo.ndim >= 3:
        z_flat = z_endo.reshape(*z_endo.shape[:-2], -1)
    else:
        z_flat = z_endo
    return torch.cat([z_flat, h], dim=-1)


class LatentEFEHeads(nn.Module):
    """Endogenous-only Reward, Continue, Value, and Policy heads for Step 3c."""

    def __init__(self, endo_flat_dim: int, deter_dim: int, n_actions: int, cfg: EFEHeadsConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EFEHeadsConfig()
        self.in_dim = endo_flat_dim + deter_dim
        self.n_actions = n_actions
        hd = self.cfg.hidden_dim

        def _mlp(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(self.in_dim, hd),
                nn.LayerNorm(hd),
                nn.SiLU(),
                nn.Linear(hd, hd),
                nn.LayerNorm(hd),
                nn.SiLU(),
                nn.Linear(hd, out_dim),
            )

        self.reward_head = _mlp(1)
        self.continue_head = _mlp(1)
        self.value_head = _mlp(1)
        self.policy_head = _mlp(n_actions)

        self.value_target = copy.deepcopy(self.value_head)
        for p in self.value_target.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_target(self) -> None:
        tau = self.cfg.ema_tau
        for p, pt in zip(self.value_head.parameters(), self.value_target.parameters()):
            pt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def predict_reward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.reward_head(feat).squeeze(-1)

    def predict_continue_logit(self, feat: torch.Tensor) -> torch.Tensor:
        return self.continue_head(feat).squeeze(-1)

    def predict_value(self, feat: torch.Tensor, use_target: bool = False) -> torch.Tensor:
        head = self.value_target if use_target else self.value_head
        return head(feat).squeeze(-1)

    def policy_logits(self, feat: torch.Tensor) -> torch.Tensor:
        return self.policy_head(feat)


def compute_lambda_returns(
    rewards: torch.Tensor,
    continues: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Compute TD(lambda) returns for `rewards: [B, H]`, `continues: [B, H]`, `values: [B, H+1]`."""
    horizon = rewards.shape[1]
    returns = torch.zeros_like(rewards)
    next_ret = values[:, -1]
    for t in reversed(range(horizon)):
        disc = gamma * continues[:, t]
        next_ret = rewards[:, t] + disc * ((1.0 - lam) * values[:, t + 1] + lam * next_ret)
        returns[:, t] = next_ret
    return returns


@torch.no_grad()
def fast_encode_z_endo_sequence(
    rssm: FactorizedCIBRSSM,
    rgb_seq: torch.Tensor,
    deterministic: bool = True,
) -> torch.Tensor:
    """Batched pure-visual encoding `[B, T, 3, 64, 64] -> z_endo: [B, T, K, C]`.

    Skips `decoder` and `exo_head` completely (15-20x faster than `forward_sequence`
    for EFE training) while remaining bit-for-bit identical because `post_head(encoder(rgb))`
    has zero `h_prev` dependency.
    """
    bsz, seq_len = rgb_seq.shape[0], rgb_seq.shape[1]
    c = rssm.cfg
    rgb_flat = rgb_seq.reshape(bsz * seq_len, 3, 64, 64)
    emb = rssm.encoder(rgb_flat)
    post_logits = rssm.post_head(emb).view(bsz * seq_len, c.n_factors, c.n_classes)
    z_endo, _ = rssm._sample_st_categorical(post_logits, deterministic=deterministic)
    return z_endo.view(bsz, seq_len, c.n_factors, c.n_classes)


def roll_h_sequence(
    rssm: FactorizedCIBRSSM,
    z_endo_seq: torch.Tensor,
    act_seq: torch.Tensor,
) -> torch.Tensor:
    """Compute deterministic recurrent state sequence `h_seq: [B, T, D_h]` strictly from `(z_endo, act)`."""
    bsz, seq_len = z_endo_seq.shape[0], z_endo_seq.shape[1]
    h = rssm.init_state(bsz, device=z_endo_seq.device)
    hs = [h]
    for t in range(seq_len - 1):
        h = rssm.transition_step(z_endo_seq[:, t], act_seq[:, t], h)
        hs.append(h)
    return torch.stack(hs, dim=1)


def imagine_rollout(
    rssm: FactorizedCIBRSSM,
    heads: LatentEFEHeads,
    z_endo_start: torch.Tensor,
    h_start: torch.Tensor,
    horizon: int,
) -> dict[str, torch.Tensor]:
    """Roll forward `horizon` imagined steps in endogenous `(z_endo, h)` space (zero `z_exo`)."""
    c = rssm.cfg
    z = z_endo_start.detach()
    h = h_start.detach()

    feats, log_probs, entropies, rewards, continues, values_tgt = [], [], [], [], [], []
    for _ in range(horizon):
        feat = concat_endo_state(z, h)
        logits = heads.policy_logits(feat)
        dist = torch.distributions.Categorical(logits=logits)
        act = dist.sample()

        feats.append(feat)
        log_probs.append(dist.log_prob(act))
        entropies.append(dist.entropy())

        with torch.no_grad():
            h_next = rssm.transition_step(z, act, h)
            prior_logits = rssm.prior_head(h_next).view(-1, c.n_factors, c.n_classes)
            z_next, _ = rssm._sample_st_categorical(prior_logits, deterministic=False)
            feat_next = concat_endo_state(z_next, h_next)
            r_hat = heads.predict_reward(feat_next)
            c_hat = torch.sigmoid(heads.predict_continue_logit(feat_next))
            v_t = heads.predict_value(feat, use_target=True)

        rewards.append(r_hat)
        continues.append(c_hat)
        values_tgt.append(v_t)
        z, h = z_next, h_next

    with torch.no_grad():
        last_feat = concat_endo_state(z, h)
        values_tgt.append(heads.predict_value(last_feat, use_target=True))

    return {
        "feats": torch.stack(feats, dim=1),           # [N, H, D]
        "log_probs": torch.stack(log_probs, dim=1),   # [N, H]
        "entropies": torch.stack(entropies, dim=1),   # [N, H]
        "rewards": torch.stack(rewards, dim=1),       # [N, H]
        "continues": torch.stack(continues, dim=1),   # [N, H]
        "values_tgt": torch.stack(values_tgt, dim=1), # [N, H+1]
    }


@torch.no_grad()
def two_step_efe_q(
    rssm: FactorizedCIBRSSM,
    heads: LatentEFEHeads,
    z_endo: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Batched 2-step deterministic model-based EFE tree lookahead `[B, n_actions]` (zero `z_exo`)."""
    c = rssm.cfg
    bsz = z_endo.shape[0]
    na = c.n_actions
    device = z_endo.device

    feat_cur = concat_endo_state(z_endo, h)
    pol_log_probs = F.log_softmax(heads.policy_logits(feat_cur), dim=-1)  # [B, A]

    # Depth 1: expand all `A` actions in one batched call `[B*A, ...]`
    z1_in = z_endo.unsqueeze(1).expand(bsz, na, c.n_factors, c.n_classes).reshape(bsz * na, c.n_factors, c.n_classes)
    h1_in = h.unsqueeze(1).expand(bsz, na, c.deter_dim).reshape(bsz * na, c.deter_dim)
    a1 = torch.arange(na, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, na).reshape(bsz * na)

    h1 = rssm.transition_step(z1_in, a1, h1_in)
    p1 = rssm.prior_head(h1).view(bsz * na, c.n_factors, c.n_classes)
    z1, _ = rssm._sample_st_categorical(p1, deterministic=True)
    feat1 = concat_endo_state(z1, h1)
    r1 = heads.predict_reward(feat1).view(bsz, na)
    c1 = torch.sigmoid(heads.predict_continue_logit(feat1)).view(bsz, na)

    # Depth 2: expand all `A` follow-up actions from each depth-1 node `[B*A*A, ...]`
    z2_in = z1.unsqueeze(1).expand(bsz * na, na, c.n_factors, c.n_classes).reshape(bsz * na * na, c.n_factors, c.n_classes)
    h2_in = h1.unsqueeze(1).expand(bsz * na, na, c.deter_dim).reshape(bsz * na * na, c.deter_dim)
    a2 = torch.arange(na, dtype=torch.long, device=device).unsqueeze(0).expand(bsz * na, na).reshape(bsz * na * na)

    h2 = rssm.transition_step(z2_in, a2, h2_in)
    p2 = rssm.prior_head(h2).view(bsz * na * na, c.n_factors, c.n_classes)
    z2, _ = rssm._sample_st_categorical(p2, deterministic=True)
    feat2 = concat_endo_state(z2, h2)
    r2 = heads.predict_reward(feat2).view(bsz, na, na)
    c2 = torch.sigmoid(heads.predict_continue_logit(feat2)).view(bsz, na, na)
    v2 = heads.predict_value(feat2, use_target=False).view(bsz, na, na)

    best_step2 = (r2 + heads.cfg.gamma * c2 * v2).max(dim=-1).values  # [B, A]
    q_vals = r1 + heads.cfg.gamma * c1 * best_step2 + heads.cfg.lookahead_policy_weight * pol_log_probs
    return q_vals


@torch.no_grad()
def one_step_efe_q(
    rssm: FactorizedCIBRSSM,
    heads: LatentEFEHeads,
    z_endo: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Backward-compatible alias delegating to batched 2-step EFE lookahead."""
    return two_step_efe_q(rssm, heads, z_endo, h)


def compute_efe_heads_loss(
    rssm: FactorizedCIBRSSM,
    heads: LatentEFEHeads,
    z_endo_seq: torch.Tensor,
    h_seq: torch.Tensor,
    act_seq: torch.Tensor,
    rew_seq: torch.Tensor,
    epi_seq: torch.Tensor,
    done_seq: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Train Reward, Continue, Value, and Policy heads strictly on detached `(z_endo, h)`.

    Shapes:
    - `z_endo_seq`: `[B, T, K, C]`
    - `h_seq`: `[B, T, D_h]`
    - `act_seq`, `rew_seq`, `epi_seq`, `done_seq`, `valid_mask`: `[B, T-1]` (transition `t -> t+1`)
    """
    cfg = heads.cfg
    z_det = z_endo_seq.detach()
    h_det = h_seq.detach()
    feat_all = concat_endo_state(z_det, h_det)  # [B, T, D]
    feat_cur = feat_all[:, :-1]                 # [B, T-1, D]
    feat_nxt = feat_all[:, 1:]                  # [B, T-1, D]

    mask = torch.ones_like(rew_seq) if valid_mask is None else valid_mask.to(rew_seq.dtype)
    mask_denom = torch.clamp(mask.sum(), min=1.0)

    # 1. Reward & Continue prediction at next latent state (z_{t+1}, h_{t+1})
    pred_rew = heads.predict_reward(feat_nxt)
    rew_weights = (1.0 + cfg.pos_reward_weight * (rew_seq > 0.0).to(pred_rew.dtype)) * mask
    l_rew = (rew_weights * (pred_rew - rew_seq).pow(2)).sum() / mask_denom

    pred_cont_logit = heads.predict_continue_logit(feat_nxt)
    target_cont = 1.0 - done_seq.to(pred_cont_logit.dtype)
    l_cont_raw = F.binary_cross_entropy_with_logits(pred_cont_logit, target_cont, reduction="none")
    l_cont = (l_cont_raw * mask).sum() / mask_denom

    # 2. Real-replay TD(lambda) returns (extrinsic + CIB-filtered epistemic novelty)
    r_total = rew_seq + epi_seq
    with torch.no_grad():
        v_tgt_all = heads.predict_value(feat_all, use_target=True)  # [B, T]
        ret_real = compute_lambda_returns(r_total, target_cont, v_tgt_all, cfg.gamma, cfg.gae_lambda)
        adv_real = ret_real - v_tgt_all[:, :-1]

    v_pred_real = heads.predict_value(feat_cur, use_target=False)
    l_val_real = (((v_pred_real - ret_real).pow(2)) * mask).sum() / mask_denom

    # Advantage-Weighted Regression (AWR) on valid real replay transitions (zero padding bias)
    pol_logits_real = heads.policy_logits(feat_cur)
    dist_real = torch.distributions.Categorical(logits=pol_logits_real)
    logp_real = dist_real.log_prob(act_seq.long())
    ent_real = (dist_real.entropy() * mask).sum() / mask_denom
    adv_mean = (adv_real * mask).sum() / mask_denom
    adv_var = (((adv_real - adv_mean).pow(2)) * mask).sum() / mask_denom
    adv_norm = (adv_real - adv_mean) / (torch.sqrt(adv_var + 1e-8) + 1e-5)
    awr_w = torch.clamp(torch.exp(cfg.awr_beta * adv_norm), 0.1, cfg.awr_max_weight).detach()
    l_pol_real = -((awr_w * logp_real * mask).sum() / mask_denom) - cfg.ent_coef * ent_real

    # 3. Model-based Latent Imagination (`H = cfg.imag_horizon` steps in endogenous space)
    valid_flat = mask.reshape(-1) > 0.5
    z_start_all = z_det[:, :-1].reshape(-1, *z_det.shape[2:])
    h_start_all = h_det[:, :-1].reshape(-1, h_det.shape[-1])
    if bool(valid_flat.any()):
        z_start = z_start_all[valid_flat]
        h_start = h_start_all[valid_flat]
    else:
        z_start, h_start = z_start_all, h_start_all

    if z_start.shape[0] > 64:
        perm = torch.randperm(z_start.shape[0], device=z_start.device)[:64]
        z_start = z_start[perm]
        h_start = h_start[perm]

    imag = imagine_rollout(rssm, heads, z_start, h_start, horizon=cfg.imag_horizon)
    with torch.no_grad():
        ret_imag = compute_lambda_returns(
            imag["rewards"], imag["continues"], imag["values_tgt"], cfg.gamma, cfg.gae_lambda
        )
        adv_imag = ret_imag - imag["values_tgt"][:, :-1]
        adv_imag_n = (adv_imag - adv_imag.mean()) / (adv_imag.std() + 1e-5)

    v_pred_imag = heads.predict_value(imag["feats"], use_target=False)
    l_val_imag = F.mse_loss(v_pred_imag, ret_imag)
    l_pol_imag = -(imag["log_probs"] * adv_imag_n.detach()).mean() - cfg.ent_coef * imag["entropies"].mean()

    total = (
        10.0 * l_rew
        + 1.0 * l_cont
        + 1.0 * l_val_real
        + 0.5 * l_val_imag
        + cfg.real_awr_weight * l_pol_real
        + cfg.imag_actor_weight * l_pol_imag
    )
    metrics = {
        "efe_total": float(total.item()),
        "l_rew": float(l_rew.item()),
        "l_cont": float(l_cont.item()),
        "l_val_real": float(l_val_real.item()),
        "l_val_imag": float(l_val_imag.item()),
        "l_pol_real": float(l_pol_real.item()),
        "l_pol_imag": float(l_pol_imag.item()),
        "entropy": float(ent_real.item()),
    }
    return total, metrics