"""NEURO-AIF Step 3a — Factorized Discrete CIB-RSSM World Model (`world_model/factorized_rssm.py`).

Implements the raw RGB 64x64 -> FactorBelief world model specified in `SPEC_STEP3.md`:
- Spatial Conv2d encoder (`[B, 3, 64, 64] -> [B, 256]`) and ConvTranspose2d decoder.
- Factorized discrete endogenous posterior `z_endo: [B, K, C]` (Straight-Through
  Categorical) coupled to an action-conditioned GRU prior and an Inverse Dynamics
  head `p(a_t | z_endo_t, z_endo_{t+1})`.
- Continuous Gaussian exogenous encoder `z_exo: [B, D_exo]` strictly isolated
  from dynamics & inverse dynamics (`detach()` boundaries enforced) to absorb
  uncontrollable pixel-space distractors.
- `encode_to_factor_belief()` outputs the exact Step 1/2 `FactorBelief` contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_aif_general_planner import FactorBelief


@dataclass(frozen=True)
class RSSMConfig:
    """Hyperparameters for `FactorizedCIBRSSM` (sized for RTX 3080 10GB VRAM)."""

    n_actions: int = 8
    n_factors: int = 16       # K discrete factor slots
    n_classes: int = 16       # C categorical classes per slot
    exo_dim: int = 16         # D_exo continuous exogenous bottleneck
    deter_dim: int = 128      # D_h GRU hidden state
    embed_dim: int = 256      # D_e CNN visual embedding
    kl_balance: float = 0.8   # KL balancing alpha (DreamerV2/V3 style)
    lambda_recon: float = 100.0
    beta_endo: float = 0.1
    beta_exo: float = 0.002
    lambda_inv: float = 1.0
    lambda_ortho: float = 1.0


class _ConvEncoder64(nn.Module):
    """64x64x3 RGB -> 256-D embedding."""

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),    # 32x32
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1), # 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.net(rgb)


class _ConvDecoder64(nn.Module):
    """(z_endo_flat + z_exo) -> 64x64x3 RGB in [0, 1]."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 128 * 4 * 4), nn.SiLU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1), # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z_cat: torch.Tensor) -> torch.Tensor:
        x = self.fc(z_cat).view(z_cat.shape[0], 128, 4, 4)
        return self.deconv(x)


class FactorizedCIBRSSM(nn.Module):
    """Factorized Discrete RSSM with strict Endogenous/Exogenous CIB isolation."""

    def __init__(self, cfg: RSSMConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RSSMConfig()
        c = self.cfg
        self.endo_flat_dim = c.n_factors * c.n_classes

        self.encoder = _ConvEncoder64(embed_dim=c.embed_dim)
        # Pure visual posterior head (NO h_prev input -> structurally eliminates action-echo shortcut leak!)
        self.post_head = nn.Sequential(
            nn.Linear(c.embed_dim, 256),
            nn.SiLU(),
            nn.Linear(256, self.endo_flat_dim),
        )
        self.exo_head = nn.Sequential(
            nn.Linear(c.embed_dim, 128),
            nn.SiLU(),
            nn.Linear(128, c.exo_dim * 2),
        )
        self.gru = nn.GRUCell(self.endo_flat_dim + c.n_actions, c.deter_dim)
        self.prior_head = nn.Sequential(
            nn.Linear(c.deter_dim, 256),
            nn.SiLU(),
            nn.Linear(256, self.endo_flat_dim),
        )
        self.inv_dyn_head = nn.Sequential(
            nn.Linear(self.endo_flat_dim * 2, 256),
            nn.SiLU(),
            nn.Linear(256, c.n_actions),
        )
        self.decoder = _ConvDecoder64(self.endo_flat_dim + c.exo_dim)

    def init_state(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.cfg.deter_dim, dtype=torch.float32, device=device)

    def _sample_st_categorical(self, logits: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Straight-Through Categorical sample `[B, K, C]` with DreamerV3 1% Unimix."""
        probs = 0.99 * F.softmax(logits, dim=-1) + (0.01 / float(self.cfg.n_classes))
        if deterministic:
            idx = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs=probs)
            idx = dist.sample()
        one_hot = F.one_hot(idx, num_classes=self.cfg.n_classes).to(probs.dtype)
        st_sample = one_hot + (probs - probs.detach())
        return st_sample, probs

    def observe_step(
        self,
        rgb: torch.Tensor,
        h_prev: torch.Tensor,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode a single RGB frame `[B, 3, 64, 64]` given prior recurrent state `h_prev`."""
        c = self.cfg
        assert rgb.ndim == 4 and rgb.shape[1:] == (3, 64, 64), f"Expected [B, 3, 64, 64], got {tuple(rgb.shape)}"
        emb = self.encoder(rgb)
        post_logits = self.post_head(emb).view(-1, c.n_factors, c.n_classes)
        z_endo, endo_probs = self._sample_st_categorical(post_logits, deterministic=deterministic)

        exo_params = self.exo_head(emb)
        mu_exo, logvar_exo = torch.chunk(exo_params, 2, dim=-1)
        logvar_exo = torch.clamp(logvar_exo, -6.0, 2.0)
        if deterministic:
            z_exo = mu_exo
        else:
            z_exo = mu_exo + torch.randn_like(mu_exo) * torch.exp(0.5 * logvar_exo)

        prior_logits = self.prior_head(h_prev).view(-1, c.n_factors, c.n_classes)
        rgb_hat = self.decoder(torch.cat([z_endo.flatten(1), z_exo], dim=-1))

        return {
            "post_logits": post_logits,
            "prior_logits": prior_logits,
            "z_endo": z_endo,
            "endo_probs": endo_probs,
            "mu_exo": mu_exo,
            "logvar_exo": logvar_exo,
            "z_exo": z_exo,
            "rgb_hat": rgb_hat,
        }

    def transition_step(self, z_endo: torch.Tensor, act: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Advance action-conditioned endogenous dynamics (strictly zero exogenous input)."""
        a_oh = F.one_hot(act.long(), num_classes=self.cfg.n_actions).to(z_endo.dtype)
        return self.gru(torch.cat([z_endo.flatten(1), a_oh], dim=-1), h_prev)

    def forward_sequence(
        self,
        rgb_seq: torch.Tensor,
        act_seq: torch.Tensor,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Roll forward a sequence `rgb_seq: [B, T, 3, 64, 64]`, `act_seq: [B, T-1]`."""
        bsz, seq_len = rgb_seq.shape[0], rgb_seq.shape[1]
        h = self.init_state(bsz, device=rgb_seq.device)

        post_logits_l, prior_logits_l, z_endo_l, endo_probs_l = [], [], [], []
        mu_exo_l, logvar_exo_l, rgb_hat_l = [], [], []

        for t in range(seq_len):
            out = self.observe_step(rgb_seq[:, t], h, deterministic=deterministic)
            post_logits_l.append(out["post_logits"])
            prior_logits_l.append(out["prior_logits"])
            z_endo_l.append(out["z_endo"])
            endo_probs_l.append(out["endo_probs"])
            mu_exo_l.append(out["mu_exo"])
            logvar_exo_l.append(out["logvar_exo"])
            rgb_hat_l.append(out["rgb_hat"])
            if t < seq_len - 1:
                h = self.transition_step(out["z_endo"], act_seq[:, t], h)

        z_endo_seq = torch.stack(z_endo_l, dim=1)  # [B, T, K, C]
        # Inverse dynamics predicts act_t strictly from (z_endo_t, z_endo_{t+1})
        z_pair = torch.cat([z_endo_seq[:, :-1].flatten(2), z_endo_seq[:, 1:].flatten(2)], dim=-1)
        act_logits = self.inv_dyn_head(z_pair)  # [B, T-1, n_actions]

        return {
            "post_logits": torch.stack(post_logits_l, dim=1),
            "prior_logits": torch.stack(prior_logits_l, dim=1),
            "z_endo": z_endo_seq,
            "endo_probs": torch.stack(endo_probs_l, dim=1),
            "mu_exo": torch.stack(mu_exo_l, dim=1),
            "logvar_exo": torch.stack(logvar_exo_l, dim=1),
            "rgb_hat": torch.stack(rgb_hat_l, dim=1),
            "act_logits": act_logits,
        }

    @torch.no_grad()
    def encode_to_factor_belief(
        self,
        rgb_np: np.ndarray,
        h_prev: torch.Tensor | None = None,
        working_mem: tuple[int, ...] = (),
    ) -> tuple[FactorBelief, torch.Tensor, torch.Tensor]:
        """Bridge raw RGB `[3, 64, 64]` to unified Step 1/2 `FactorBelief` contract."""
        device = next(self.parameters()).device
        if h_prev is None:
            h_prev = self.init_state(1, device=device)
        rgb_t = torch.as_tensor(rgb_np, dtype=torch.float32, device=device)
        if rgb_t.ndim == 3:
            rgb_t = rgb_t.unsqueeze(0)
        out = self.observe_step(rgb_t, h_prev, deterministic=True)
        probs = out["endo_probs"][0]  # [K, C]
        conf, factors = torch.max(probs, dim=-1)
        belief = FactorBelief(
            discrete_factors=factors.cpu().numpy().astype(np.int32),
            factor_conf=conf.cpu().numpy().astype(np.float32),
            working_mem=working_mem,
        )
        return belief, out["z_endo"], h_prev


def _categorical_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    c = float(p_logits.shape[-1])
    p = 0.99 * F.softmax(p_logits, dim=-1) + (0.01 / c)
    q = 0.99 * F.softmax(q_logits, dim=-1) + (0.01 / c)
    return torch.sum(p * (torch.log(p) - torch.log(q)), dim=-1).mean()


def compute_cib_rssm_loss(
    out: dict[str, torch.Tensor],
    rgb_seq: torch.Tensor,
    act_seq: torch.Tensor,
    cfg: RSSMConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute CIB-RSSM loss with KL balancing and strict `z_endo.detach()` orthogonality."""
    l_recon = F.mse_loss(out["rgb_hat"], rgb_seq)

    # Balanced KL on t >= 1 (action-conditioned prior transitions)
    post_l = out["post_logits"][:, 1:]
    prior_l = out["prior_logits"][:, 1:]
    kl_prior = _categorical_kl(post_l.detach(), prior_l)
    kl_post = _categorical_kl(post_l, prior_l.detach())
    l_kl_endo = cfg.kl_balance * kl_prior + (1.0 - cfg.kl_balance) * kl_post

    # Inverse dynamics cross-entropy strictly on z_endo
    act_logits = out["act_logits"].reshape(-1, cfg.n_actions)
    l_inv = F.cross_entropy(act_logits, act_seq.reshape(-1).long())

    # Gaussian KL bottleneck on z_exo
    mu_e = out["mu_exo"]
    lv_e = out["logvar_exo"]
    l_kl_exo = (-0.5 * (1.0 + lv_e - mu_e.pow(2) - lv_e.exp())).mean()

    # Normalized squared-correlation orthogonality penalty (z_endo detached so exo yields to endo!)
    ze = out["endo_probs"].flatten(2).reshape(-1, cfg.n_factors * cfg.n_classes).detach()
    zx = mu_e.reshape(-1, cfg.exo_dim)
    ze_c = ze - ze.mean(dim=0, keepdim=True)
    zx_c = zx - zx.mean(dim=0, keepdim=True)
    ze_n = ze_c / (ze_c.std(dim=0, keepdim=True, unbiased=False) + 1e-5)
    zx_n = zx_c / (zx_c.std(dim=0, keepdim=True, unbiased=False) + 1e-5)
    corr = (ze_n.T @ zx_n) / max(1.0, float(ze_n.shape[0]))
    l_ortho = (corr ** 2).mean()

    total = (
        cfg.lambda_recon * l_recon
        + cfg.beta_endo * l_kl_endo
        + cfg.lambda_inv * l_inv
        + cfg.beta_exo * l_kl_exo
        + cfg.lambda_ortho * l_ortho
    )
    metrics = {
        "total": float(total.item()),
        "recon": float(l_recon.item()),
        "kl_endo": float(l_kl_endo.item()),
        "inv": float(l_inv.item()),
        "kl_exo": float(l_kl_exo.item()),
        "ortho": float(l_ortho.item()),
    }
    return total, metrics


def audit_disentanglement_r2(z_features: np.ndarray, y_target: np.ndarray, ridge: float = 1e-2) -> float:
    """Closed-form Ridge R^2 probe for auditing `R^2_struct` and `R^2_exo`."""
    x = np.asarray(z_features, dtype=np.float64)
    y = np.asarray(y_target, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n = x.shape[0]
    split = max(1, int(0.75 * n))
    x_tr, x_te = x[:split], x[split:]
    y_tr, y_te = y[:split], y[split:]
    x_tr_b = np.hstack([x_tr, np.ones((x_tr.shape[0], 1))])
    x_te_b = np.hstack([x_te, np.ones((x_te.shape[0], 1))])
    reg = ridge * np.eye(x_tr_b.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(x_tr_b.T @ x_tr_b + reg, x_tr_b.T @ y_tr)
    pred = x_te_b @ w
    ss_res = float(np.sum((y_te - pred) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)