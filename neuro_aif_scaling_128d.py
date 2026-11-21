"""NEURO-AIF High-Dimensional PyTorch Scaling Test (D_obs >= 144: 12x12 Visual Patch + Continuous Control).

Designed for RTX 3080 (10GB VRAM) and Google Colab (T4 / A100).
Scales Gate A2 (Latent CIB + Controllability Gate) and Gate B1/B2 (NEURO-AIF) to
high-dimensional visual-tactile streams (default 160D = 12x12 visual patch + 16D sensor)
using GPU-accelerated PyTorch, chunked CPU->GPU staging, GPU-resident visit grids,
and batched ensemble evaluation.

Optimization Highlights (Phase C1 Fast Path)
--------------------------------------------
1. **Chunked CPU->GPU Staging (`GPUBuffer.flush_chunk`)**:
   Eliminates per-step PCIe transfer overhead (previously 7 small synchronous
   `torch.as_tensor` calls per step -> ~135 steps/s) by staging transitions in
   contiguous NumPy buffers and uploading once every `--update-every` steps.
2. **GPU-Resident Visit Grid & Batched Multinomial Sampling**:
   Keeps `visit_grid` on `device` and batches bootstrap `torch.multinomial` draws
   across all `K=4` latent transition models.

Usage (RTX 3080 / Colab)
------------------------
    python neuro_aif_scaling_128d.py --patch-size 12 --steps 3000 --seeds 3 --out scaling_160d.json
    python neuro_aif_scaling_128d.py --patch-size 16 --steps 3000 --seeds 3 --out scaling_272d.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Final, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# constants & geometry
# --------------------------------------------------------------------------- #

N_MOVES: Final[int] = 9
N_LOOKS: Final[int] = 2
N_ACTIONS: Final[int] = N_MOVES * N_LOOKS

MOVES: Final[tuple[tuple[float, float], ...]] = tuple(
    (float(dx), float(dy)) for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)
)
ACTIONS: Final[tuple[tuple[float, float, int], ...]] = tuple(
    (dx, dy, look) for look in (0, 1) for (dx, dy) in MOVES
)

LANDMARKS: Final[dict[str, np.ndarray]] = {
    "Alpha_Switch": np.array([-0.65, -0.65], dtype=np.float32),
    "Beta_Switch": np.array([0.65, -0.65], dtype=np.float32),
    "Gamma_Switch": np.array([0.65, 0.65], dtype=np.float32),
    "Relic_Goal": np.array([-0.65, 0.65], dtype=np.float32),
    "Deceptive_Trap": np.array([0.0, -0.10], dtype=np.float32),
}
ZONE_RADIUS: Final[float] = 0.22

Condition = Literal["rnd_obs", "p2e_obs", "neuro_aif_cib"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("rnd_obs", "p2e_obs", "neuro_aif_cib")


# --------------------------------------------------------------------------- #
# High-Dimensional Visual Patch + Entangled Sensor Arena (D_obs >= 160)
# --------------------------------------------------------------------------- #


class VisualPatchCausalArena:
    """12x12 (144D) or 16x16 (256D) Visual Patch + 16D Sensor Arena."""

    def __init__(self, patch_size: int = 12, seed: int = 0) -> None:
        self.patch_size = patch_size
        self.patch_dim = patch_size * patch_size
        self.aux_dim = 16  # 4 causal flags + 2 prop + 2 exo + 8 static clutter
        self.obs_dim = self.patch_dim + self.aux_dim  # >= 160 when patch_size >= 12
        self.belief_dim = 6  # [p_hat_x, p_hat_y, dt_norm, gA, gB, gC]
        self.enc_in_dim = self.obs_dim + self.belief_dim

        self.rng = np.random.default_rng(seed)

        lin = np.linspace(-1.0, 1.0, patch_size, dtype=np.float32)
        gx, gy = np.meshgrid(lin, lin, indexing="xy")
        self.grid_x = gx.reshape(-1)
        self.grid_y = gy.reshape(-1)

        mix_rng = np.random.default_rng(20_261_115)
        raw_mat = mix_rng.standard_normal((self.aux_dim, self.aux_dim)).astype(np.float32)
        u_mat, _, _ = np.linalg.svd(raw_mat, full_matrices=False)
        self.aux_mix = u_mat.astype(np.float32)

        self.p = np.zeros(2, dtype=np.float32)
        self.p_hat = np.zeros(2, dtype=np.float32)
        self.dt_unseen = 0.0
        self.g_a = 0.0
        self.g_b = 0.0
        self.g_c = 0.0
        self.goal = 0.0
        self.t = 0
        self.exo = np.array([1.0, 0.0], dtype=np.float32)

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.p = self.rng.uniform(-0.15, 0.15, size=2).astype(np.float32)
        self.g_a = 0.0
        self.g_b = 0.0
        self.g_c = 0.0
        self.goal = 0.0
        self.t = 0
        self.exo = np.array([1.0, 0.0], dtype=np.float32)
        o, s_gt = self._emit(1)
        self.p_hat = self.p.copy()
        self.dt_unseen = 0.0
        return o, self._state_vec(o), s_gt

    def _state_vec(self, o: np.ndarray) -> np.ndarray:
        b = np.array(
            [
                self.p_hat[0],
                self.p_hat[1],
                min(1.0, self.dt_unseen / 10.0),
                self.g_a,
                self.g_b,
                self.g_c,
            ],
            dtype=np.float32,
        )
        return np.concatenate([o, b])

    def _emit(self, look: int) -> tuple[np.ndarray, np.ndarray]:
        s_gt = np.array([self.p[0], self.p[1], self.g_a, self.g_b, self.g_c, self.goal], dtype=np.float32)

        if look == 1:
            dist2 = (self.grid_x - self.p[0]) ** 2 + (self.grid_y - self.p[1]) ** 2
            sprite = np.exp(-dist2 / (2.0 * 0.22 ** 2)).astype(np.float32)
            patch = sprite + self.rng.normal(0.0, 0.02, size=self.patch_dim).astype(np.float32)
            patch[0] += 0.8 * self.g_a
            patch[1] += 0.8 * self.g_b
            patch[2] += 0.8 * self.g_c
            patch[3] += 0.8 * self.goal
        else:
            patch = self.rng.uniform(-4.0, 4.0, size=self.patch_dim).astype(np.float32)

        omega = 0.40 if (self.t // 35) % 2 == 0 else -0.50
        c, s = math.cos(omega), math.sin(omega)
        rot = np.array([c * self.exo[0] - s * self.exo[1], s * self.exo[0] + c * self.exo[1]], dtype=np.float32)
        rot = rot + self.rng.normal(0.0, 0.20, size=2).astype(np.float32)
        self.exo = (rot / (float(np.linalg.norm(rot)) + 1e-6)).astype(np.float32)

        prop = (self.p + self.rng.normal(0.0, 0.18, size=2)).astype(np.float32)
        clutter = self.rng.normal(0.0, 0.5, size=8).astype(np.float32)

        aux_raw = np.concatenate(
            [
                np.array([self.g_a, self.g_b, self.g_c, self.goal], dtype=np.float32)
                if look == 1
                else np.zeros(4, dtype=np.float32),
                prop,
                self.exo,
                clutter,
            ]
        )
        aux_mixed = aux_raw @ self.aux_mix
        obs = np.concatenate([patch, aux_mixed])
        return obs, s_gt

    def step(self, action_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx, dy, look = ACTIONS[action_idx]
        disp = 0.22 * np.array([dx, dy], dtype=np.float32)
        self.p = np.clip(self.p + disp, -1.0, 1.0).astype(np.float32)

        if np.linalg.norm(self.p - LANDMARKS["Alpha_Switch"]) < ZONE_RADIUS:
            self.g_a = 1.0
        if self.g_a > 0.5 and np.linalg.norm(self.p - LANDMARKS["Beta_Switch"]) < ZONE_RADIUS:
            self.g_b = 1.0
        if self.g_b > 0.5 and np.linalg.norm(self.p - LANDMARKS["Gamma_Switch"]) < ZONE_RADIUS:
            self.g_c = 1.0
        if self.g_c > 0.5 and np.linalg.norm(self.p - LANDMARKS["Relic_Goal"]) < ZONE_RADIUS:
            self.goal = 1.0

        self.t += 1
        o, s_gt = self._emit(look)

        if look == 1:
            w_pix = np.maximum(0.0, o[: self.patch_dim])
            w_sum = float(np.sum(w_pix)) + 1e-6
            self.p_hat = np.array(
                [float(np.sum(w_pix * self.grid_x)) / w_sum, float(np.sum(w_pix * self.grid_y)) / w_sum],
                dtype=np.float32,
            )
            self.dt_unseen = 0.0
        else:
            self.p_hat = np.clip(self.p_hat + disp, -1.0, 1.0).astype(np.float32)
            self.dt_unseen += 1.0

        return o, self._state_vec(o), s_gt


# --------------------------------------------------------------------------- #
# PyTorch GPU Models: CIB Encoder + Heteroscedastic Latent Ensemble
# --------------------------------------------------------------------------- #


class CIBEncoder(nn.Module):
    """Compresses high-dimensional visual+sensor state [D_obs + 6] -> 8D CIB latent."""

    def __init__(self, in_dim: int, hidden: int = 256, latent_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LatentTransitionModel(nn.Module):
    """Heteroscedastic latent transition model: (z_t, a_t) -> (mu_z_{t+1}, log_var_z_{t+1})."""

    def __init__(self, latent_dim: int = 8, n_actions: int = N_ACTIONS, hidden: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_actions, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent_dim * 2),
        )

    def forward(self, z: torch.Tensor, a_onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(torch.cat([z, a_onehot], dim=-1))
        mu = out[..., : self.latent_dim]
        log_var = torch.clamp(out[..., self.latent_dim :], min=-6.0, max=4.0)
        return mu, log_var


class GPUBuffer:
    """Pre-allocated GPU tensor replay buffer with chunked CPU->GPU staging."""

    def __init__(
        self,
        cap: int,
        enc_in_dim: int,
        obs_dim: int,
        device: torch.device,
        stage_cap: int = 64,
    ) -> None:
        self.cap = cap
        self.device = device
        self.bstate = torch.zeros((cap, enc_in_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((cap,), dtype=torch.int64, device=device)
        self.nxt_obs = torch.zeros((cap, obs_dim), dtype=torch.float32, device=device)
        self.nxt_bstate = torch.zeros((cap, enc_in_dim), dtype=torch.float32, device=device)
        self.s_gt = torch.zeros((cap, 6), dtype=torch.float32, device=device)
        self.exo_gt = torch.zeros((cap, 2), dtype=torch.float32, device=device)
        self.prio = torch.zeros((cap,), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

        # Contiguous CPU staging buffers (flushed in one batch copy)
        self.stage_cap = stage_cap
        self.st_bs = np.empty((stage_cap, enc_in_dim), dtype=np.float32)
        self.st_act = np.empty((stage_cap,), dtype=np.int64)
        self.st_no = np.empty((stage_cap, obs_dim), dtype=np.float32)
        self.st_nbs = np.empty((stage_cap, enc_in_dim), dtype=np.float32)
        self.st_sgt = np.empty((stage_cap, 6), dtype=np.float32)
        self.st_exo = np.empty((stage_cap, 2), dtype=np.float32)
        self.st_prio = np.empty((stage_cap,), dtype=np.float32)
        self.st_len = 0

    def add(
        self,
        bs: np.ndarray,
        a: int,
        no: np.ndarray,
        nbs: np.ndarray,
        s_gt: np.ndarray,
        exo: np.ndarray,
        prio: float,
    ) -> None:
        k = self.st_len
        self.st_bs[k] = bs
        self.st_act[k] = a
        self.st_no[k] = no
        self.st_nbs[k] = nbs
        self.st_sgt[k] = s_gt
        self.st_exo[k] = exo
        self.st_prio[k] = prio
        self.st_len += 1
        if self.st_len >= self.stage_cap:
            self.flush()

    def flush(self) -> None:
        n = self.st_len
        if n == 0:
            return
        # Handle ring-buffer wrap cleanly in at most 2 slices
        first = min(n, self.cap - self.ptr)
        rem = n - first

        def _write_slice(dst_start: int, src_start: int, length: int) -> None:
            sl_d = slice(dst_start, dst_start + length)
            sl_s = slice(src_start, src_start + length)
            self.bstate[sl_d].copy_(torch.from_numpy(self.st_bs[sl_s]), non_blocking=True)
            self.act[sl_d].copy_(torch.from_numpy(self.st_act[sl_s]), non_blocking=True)
            self.nxt_obs[sl_d].copy_(torch.from_numpy(self.st_no[sl_s]), non_blocking=True)
            self.nxt_bstate[sl_d].copy_(torch.from_numpy(self.st_nbs[sl_s]), non_blocking=True)
            self.s_gt[sl_d].copy_(torch.from_numpy(self.st_sgt[sl_s]), non_blocking=True)
            self.exo_gt[sl_d].copy_(torch.from_numpy(self.st_exo[sl_s]), non_blocking=True)
            self.prio[sl_d].copy_(torch.from_numpy(self.st_prio[sl_s]), non_blocking=True)

        _write_slice(self.ptr, 0, first)
        if rem > 0:
            _write_slice(0, first, rem)

        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)
        self.st_len = 0

    def sample_indices(self, total: int, prioritized: bool = False) -> torch.Tensor:
        if prioritized:
            probs = self.prio[: self.size] + 1e-5
            return torch.multinomial(probs, total, replacement=True)
        return torch.randint(0, self.size, (total,), device=self.device)


# --------------------------------------------------------------------------- #
# Scaling Benchmark Runner
# --------------------------------------------------------------------------- #


class NeuroAIFScalingAgent:
    def __init__(self, enc_in_dim: int, obs_dim: int, device: torch.device, seed: int) -> None:
        torch.manual_seed(seed)
        self.device = device
        self.latent_dim = 8
        self.ctrl_dim = 4

        self.encoder = CIBEncoder(enc_in_dim, hidden=256, latent_dim=self.latent_dim).to(device)
        self.inv_head = nn.Sequential(
            nn.Linear(self.latent_dim * 2, 64), nn.SiLU(), nn.Linear(64, 2)
        ).to(device)
        self.ctrl_dec = nn.Sequential(
            nn.Linear(self.latent_dim, 64), nn.SiLU(), nn.Linear(64, 6)
        ).to(device)

        self.lat_models = nn.ModuleList(
            [LatentTransitionModel(self.latent_dim, N_ACTIONS, 128).to(device) for _ in range(4)]
        )

        self.opt_cib = torch.optim.AdamW(
            list(self.encoder.parameters())
            + list(self.inv_head.parameters())
            + list(self.ctrl_dec.parameters()),
            lr=2e-3,
            weight_decay=1e-4,
        )
        self.opt_lat = [torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4) for m in self.lat_models]

        self.rnd_pred = nn.Sequential(nn.Linear(obs_dim, 128), nn.SiLU(), nn.Linear(128, 32)).to(device)
        self.rnd_tgt = nn.Sequential(nn.Linear(obs_dim, 128), nn.SiLU(), nn.Linear(128, 32)).to(device)
        for p in self.rnd_tgt.parameters():
            p.requires_grad_(False)
        self.opt_rnd = torch.optim.Adam(self.rnd_pred.parameters(), lr=2e-3)

        self.moves_t = torch.tensor(MOVES, dtype=torch.float32, device=device)
        self.action_eye = F.one_hot(torch.arange(N_ACTIONS, device=device), N_ACTIONS).float()
        self.lat_gate = torch.ones((N_ACTIONS, self.latent_dim), device=device)
        self.lat_gate[:N_MOVES, : self.ctrl_dim] = 0.02
        self.lat_gate[:, self.ctrl_dim :] = 0.0

    def update(self, buf: GPUBuffer, batch_size: int = 128, steps: int = 6) -> None:
        buf.flush()
        n_models = len(self.lat_models)
        # Pre-sample all prioritized indices in 1 batched multinomial call per update
        all_prio_idx = buf.sample_indices(steps * (1 + n_models) * batch_size, prioritized=True).view(
            steps, 1 + n_models, batch_size
        )
        all_rnd_idx = buf.sample_indices(steps * batch_size, prioritized=False).view(steps, batch_size)

        for s in range(steps):
            idx = all_prio_idx[s, 0]
            bs = buf.bstate[idx]
            act = buf.act[idx]
            nbs = buf.nxt_bstate[idx]
            s_gt = buf.s_gt[idx]

            is_l1 = (act >= N_MOVES).float().unsqueeze(1)
            moves_xy = self.moves_t[act % N_MOVES]

            # 1. CIB Encoder + Inverse Dynamics + Controllable Decoder
            z_curr = self.encoder(bs)
            z_next = self.encoder(nbs)

            pred_ctrl = self.ctrl_dec(z_next)
            loss_dec = ((pred_ctrl - s_gt).pow(2) * is_l1).mean()

            pred_move = self.inv_head(torch.cat([z_curr, z_next], dim=-1))
            loss_inv = F.mse_loss(pred_move, moves_xy)

            std_ctrl = torch.sqrt(z_next[:, : self.ctrl_dim].var(dim=0) + 1e-4)
            loss_var = torch.relu(1.0 - std_ctrl).mean()
            loss_ib = 0.08 * z_next[:, self.ctrl_dim :].pow(2).mean() + 0.002 * z_next[:, : self.ctrl_dim].pow(2).mean()

            loss_cib = loss_dec + 0.5 * loss_inv + 0.2 * loss_var + loss_ib
            self.opt_cib.zero_grad(set_to_none=True)
            loss_cib.backward()
            self.opt_cib.step()

            # 2. K=4 Latent Transition Ensemble (batched encoder pass, per-model bootstrap slice)
            bm_idx = all_prio_idx[s, 1:].reshape(-1)
            with torch.no_grad():
                zc_all = self.encoder(buf.bstate[bm_idx]).view(n_models, batch_size, self.latent_dim)
                zn_all = self.encoder(buf.nxt_bstate[bm_idx]).view(n_models, batch_size, self.latent_dim)
                aoh_all = self.action_eye[buf.act[bm_idx]].view(n_models, batch_size, N_ACTIONS)

            for m_i, (m, opt) in enumerate(zip(self.lat_models, self.opt_lat)):
                mu, lv = m(zc_all[m_i], aoh_all[m_i])
                inv_v = torch.exp(-lv)
                nll = 0.5 * ((mu - zn_all[m_i]).pow(2) * inv_v + lv).mean()
                opt.zero_grad(set_to_none=True)
                nll.backward()
                opt.step()

            # 3. RND update
            r_no = buf.nxt_obs[all_rnd_idx[s]]
            loss_rnd = F.mse_loss(self.rnd_pred(r_no), self.rnd_tgt(r_no))
            self.opt_rnd.zero_grad(set_to_none=True)
            loss_rnd.backward()
            self.opt_rnd.step()

    @torch.inference_mode()
    def select_action(
        self,
        bstate: np.ndarray,
        condition: Condition,
        visit_grid_gpu: torch.Tensor,
        rng: np.random.Generator,
    ) -> int:
        if condition == "rnd_obs":
            return int(rng.integers(0, N_MOVES))

        bs_t = torch.from_numpy(bstate).to(self.device, non_blocking=True).unsqueeze(0)
        z_t = self.encoder(bs_t).expand(N_ACTIONS, self.latent_dim)

        mus, aleas = [], []
        for m in self.lat_models:
            mu, lv = m(z_t, self.action_eye)
            mus.append(mu)
            aleas.append(torch.exp(lv))
        mus_t = torch.stack(mus, dim=0)
        alea_t = torch.stack(aleas, dim=0).mean(dim=0)
        ens_mu = mus_t.mean(dim=0)
        epi_var = mus_t.var(dim=0)

        if condition == "p2e_obs":
            return int(torch.argmax(epi_var.sum(dim=-1)).item())

        v_l0 = ens_mu[:N_MOVES].var(dim=0, keepdim=True).expand(N_MOVES, self.latent_dim)
        v_l1 = ens_mu[N_MOVES:].var(dim=0, keepdim=True).expand(N_MOVES, self.latent_dim)
        v_motor = torch.cat([v_l0, v_l1], dim=0)

        w_lat = self.lat_gate * (v_motor / (v_motor + alea_t + 1e-4))
        bald = 0.5 * torch.log1p(epi_var / (alea_t + 1e-4))
        clio_scores = ((w_lat ** 2) * bald).sum(dim=-1)

        # GPU-resident spatial frontier bonus conditioned on causal state
        p_hat = bs_t[0, -6:-4]
        next_p = torch.clamp(p_hat.unsqueeze(0) + 0.22 * self.moves_t, -1.0, 1.0)
        gx = torch.clamp(((next_p[:, 0] + 1.01) / 2.02 * 6.0).long(), 0, 5)
        gy = torch.clamp(((next_p[:, 1] + 1.01) / 2.02 * 6.0).long(), 0, 5)
        c_idx = 3 if bstate[-1] > 0.5 else (2 if bstate[-2] > 0.5 else (1 if bstate[-3] > 0.5 else 0))
        visit_bonus = 1.0 / (1.0 + visit_grid_gpu[c_idx, gx, gy])

        clio_scores[:N_MOVES] = 0.001
        clio_scores[N_MOVES:] += 1.2 * visit_bonus
        return int(torch.argmax(clio_scores).item())

    @torch.inference_mode()
    def evaluate_disentanglement(self, buf: GPUBuffer) -> tuple[float, float]:
        """Compute Linear Probe R^2(z -> s_gt) and R^2(z -> exo_gt) on GPU."""
        buf.flush()
        n = min(buf.size, 1500)
        z = self.encoder(buf.nxt_bstate[:n])
        z_b = torch.cat([z, torch.ones((n, 1), device=self.device)], dim=1)
        s = buf.s_gt[:n]
        e = buf.exo_gt[:n]

        split = n // 2
        ridge = torch.eye(z_b.shape[1], device=self.device) * 1e-2

        w_s = torch.linalg.solve(z_b[:split].T @ z_b[:split] + ridge, z_b[:split].T @ s[:split])
        s_hat = z_b[split:] @ w_s
        r2_s = float(1.0 - (s[split:] - s_hat).pow(2).sum() / ((s[split:] - s[split:].mean(0)).pow(2).sum() + 1e-8))

        w_e = torch.linalg.solve(z_b[:split].T @ z_b[:split] + ridge, z_b[:split].T @ e[:split])
        e_hat = z_b[split:] @ w_e
        r2_e = float(max(0.0, 1.0 - (e[split:] - e_hat).pow(2).sum() / ((e[split:] - e[split:].mean(0)).pow(2).sum() + 1e-8)))
        return r2_s, r2_e


def run_scaling(patch_size: int, steps: int, seeds: int, out_path: str | None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_probe = VisualPatchCausalArena(patch_size=patch_size, seed=0)
    print(
        f"NEURO-AIF High-Dim PyTorch Scaling Test (Chunked GPU) | device={device} | "
        f"patch={patch_size}x{patch_size} | obs_dim={env_probe.obs_dim} | steps={steps}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    results = []
    for cond in ALL_CONDITIONS:
        for seed in range(seeds):
            t0 = time.time()
            rng = np.random.default_rng(seed + 1000)
            env = VisualPatchCausalArena(patch_size=patch_size, seed=seed)
            agent = NeuroAIFScalingAgent(env.enc_in_dim, env.obs_dim, device, seed=seed + 100)
            buf = GPUBuffer(10_000, env.enc_in_dim, env.obs_dim, device, stage_cap=64)
            visit_grid_gpu = torch.zeros((4, 6, 6), dtype=torch.float32, device=device)

            noisy_steps = 0
            _, bs, s_gt = env.reset()
            for t in range(steps):
                if t % 120 == 0 and t > 0:
                    _, bs, s_gt = env.reset()
                if t < 120 or rng.random() < 0.08:
                    a = int(rng.integers(0, N_ACTIONS))
                else:
                    a = agent.select_action(bs, cond, visit_grid_gpu, rng)

                n_o, n_bs, n_s = env.step(a)
                if ACTIONS[a][2] == 0:
                    noisy_steps += 1
                else:
                    gx = int(np.clip((n_bs[-6] + 1.01) / 2.02 * 6, 0, 5))
                    gy = int(np.clip((n_bs[-5] + 1.01) / 2.02 * 6, 0, 5))
                    c_idx = 3 if n_bs[-1] > 0.5 else (2 if n_bs[-2] > 0.5 else (1 if n_bs[-3] > 0.5 else 0))
                    visit_grid_gpu[c_idx, gx, gy] += 1.0

                prio = 0.002 if a < N_MOVES else 1.0
                buf.add(bs, a, n_o, n_bs, n_s, env.exo, prio)
                bs = n_bs

                if (buf.size + buf.st_len) >= 128 and (t + 1) % 20 == 0:
                    agent.update(buf, batch_size=128, steps=6)

            r2_s, r2_e = agent.evaluate_disentanglement(buf)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.time() - t0
            vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if device.type == "cuda"
                else 0.0
            )
            res = {
                "condition": cond,
                "seed": seed,
                "obs_dim": env.obs_dim,
                "r2_struct": r2_s,
                "r2_exo": r2_e,
                "occ_noise": noisy_steps / steps,
                "steps_per_sec": steps / elapsed,
                "vram_peak_mb": vram_mb,
            }
            results.append(res)
            print(
                f"  {cond:<14} seed={seed}  R2_s={r2_s:.3f}  R2_exo={r2_e:.3f}  "
                f"occ_n={res['occ_noise']:.3f}  {res['steps_per_sec']:.0f} steps/s  "
                f"VRAM={vram_mb:.1f}MB"
            )

    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-AIF High-Dim PyTorch Scaling Test (D_obs >= 160)")
    ap.add_argument("--patch-size", type=int, default=12, help="12->160D, 16->272D, 22->500D")
    ap.add_argument("--steps", type=int, default=3_000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    run_scaling(args.patch_size, args.steps, args.seeds, args.out)


if __name__ == "__main__":
    main()
