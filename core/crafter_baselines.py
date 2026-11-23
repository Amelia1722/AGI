"""NEURO-AIF D6 — Strong External GPU-Accelerated RL Baselines for Official Crafter (`core/crafter_baselines.py`).

Provides fair, standard external RL baselines operating on the EXACT same raw `float32[3, 64, 64]` RGB input,
same 17 discrete actions, same RTX 3080 CUDA GPU, and identical environment step budget:
1. `RandomCrafterAgent`: Uniform random baseline (literature anchor).
2. `PPOCNNCrafterAgent`: Standard Nature-CNN Actor-Critic with GAE, PPO clipped surrogate, value & entropy losses.
3. `DynaWorldModelDQNCrafterAgent`: CNN Double-DQN + learned latent World Model (`z_t, a_t -> z_{t+1}, r_t`)
   performing Dyna imagination rollouts on CUDA.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _CrafterCNNEncoder(nn.Module):
    """Standard 3-layer Nature/Impala-style CNN encoder for `3×64×64` raw RGB frames."""

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 16, out_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class RandomCrafterAgent:
    """Uniform random policy baseline."""

    def __init__(self, n_actions: int = 17, *, seed: int = 0) -> None:
        self.n_actions = int(n_actions)
        self.rng = np.random.default_rng(int(seed) * 313 + 7)

    def reset_episode(self, obs: np.ndarray | None = None) -> None:
        _ = obs

    def select_action(self, obs: np.ndarray, *, eval_mode: bool = False) -> int:
        _ = (obs, eval_mode)
        return int(self.rng.integers(0, self.n_actions))

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        *,
        freeze_learning: bool = False,
    ) -> None:
        _ = (obs, action, next_obs, reward, done, freeze_learning)


class _PPOActorCritic(nn.Module):
    def __init__(self, n_actions: int = 17, hidden: int = 128) -> None:
        super().__init__()
        self.enc = _CrafterCNNEncoder(hidden)
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class PPOCNNCrafterAgent:
    """Standard CNN Proximal Policy Optimization (PPO) baseline with GAE on CUDA."""

    def __init__(
        self,
        n_actions: int = 17,
        *,
        seed: int = 0,
        rollout_len: int = 256,
        epochs: int = 3,
        batch_size: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        device: str | None = None,
    ) -> None:
        self.n_actions = int(n_actions)
        self.rollout_len = int(rollout_len)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.ent_coef = float(ent_coef)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed) * 997 + 19)
        self.net = _PPOActorCritic(self.n_actions, hidden=128).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(lr))

        self._buf_obs: list[np.ndarray] = []
        self._buf_act: list[int] = []
        self._buf_logp: list[float] = []
        self._buf_val: list[float] = []
        self._buf_rew: list[float] = []
        self._buf_done: list[float] = []
        self._last_logp: float = 0.0
        self._last_val: float = 0.0

    def reset_episode(self, obs: np.ndarray | None = None) -> None:
        _ = obs

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, *, eval_mode: bool = False) -> int:
        self.net.eval()
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, val = self.net(x)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        if eval_mode:
            # Softmax sampling at low temperature avoids degenerate single-action loops while staying deterministic-biased
            act_t = torch.distributions.Categorical(logits=logits / 0.35).sample()
        else:
            act_t = dist.sample()
        self._last_logp = float(dist.log_prob(act_t).item())
        self._last_val = float(val.item())
        return int(act_t.item())

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        *,
        freeze_learning: bool = False,
    ) -> None:
        if freeze_learning:
            return
        self._buf_obs.append(obs.astype(np.float32, copy=True))
        self._buf_act.append(int(action))
        self._buf_logp.append(self._last_logp)
        self._buf_val.append(self._last_val)
        self._buf_rew.append(float(reward))
        self._buf_done.append(1.0 if done else 0.0)

        if len(self._buf_obs) >= self.rollout_len:
            self._ppo_update(next_obs, done)

    def _ppo_update(self, last_obs: np.ndarray, last_done: bool) -> None:
        with torch.no_grad():
            if last_done:
                next_val = 0.0
            else:
                x = torch.as_tensor(last_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                _, v = self.net(x)
                next_val = float(v.item())

        n = len(self._buf_obs)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            non_term = 1.0 - self._buf_done[t]
            nv = next_val if t == n - 1 else self._buf_val[t + 1]
            delta = self._buf_rew[t] + self.gamma * nv * non_term - self._buf_val[t]
            gae = delta + self.gamma * self.gae_lambda * non_term * gae
            adv[t] = gae
        ret = adv + np.asarray(self._buf_val, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(np.stack(self._buf_obs, axis=0), dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(self._buf_act, dtype=torch.long, device=self.device)
        old_logp_t = torch.as_tensor(self._buf_logp, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)

        self.net.train()
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                logits, vals = self.net(obs_t[idx])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(act_t[idx])
                ratio = torch.exp(new_logp - old_logp_t[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * F.mse_loss(vals, ret_t[idx])
                ent = dist.entropy().mean()
                loss = pi_loss + 0.5 * v_loss - self.ent_coef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()

        self._buf_obs.clear()
        self._buf_act.clear()
        self._buf_logp.clear()
        self._buf_val.clear()
        self._buf_rew.clear()
        self._buf_done.clear()


class _DynaWMNet(nn.Module):
    """CNN encoder + Q-head + latent world model `(z, a) -> (z_next, r_hat)`."""

    def __init__(self, n_actions: int = 17, z_dim: int = 128) -> None:
        super().__init__()
        self.n_actions = int(n_actions)
        self.enc = _CrafterCNNEncoder(z_dim)
        self.q_head = nn.Linear(z_dim, n_actions)
        self.wm_trans = nn.Sequential(nn.Linear(z_dim + n_actions, 128), nn.ReLU(), nn.Linear(128, z_dim))
        self.wm_rew = nn.Sequential(nn.Linear(z_dim + n_actions, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def q_from_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.q_head(z)

    def imagine_step(self, z: torch.Tensor, act_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_oh = F.one_hot(act_idx, num_classes=self.n_actions).float()
        za = torch.cat([z, a_oh], dim=-1)
        z_next = z + self.wm_trans(za)
        r_hat = self.wm_rew(za).squeeze(-1)
        return z_next, r_hat


class DynaWorldModelDQNCrafterAgent:
    """Model-Based Latent World-Model + Dyna Imagination Double-DQN baseline on CUDA."""

    def __init__(
        self,
        n_actions: int = 17,
        *,
        seed: int = 0,
        replay_cap: int = 8000,
        batch_size: int = 64,
        update_every: int = 8,
        target_sync: int = 200,
        gamma: float = 0.99,
        lr: float = 3e-4,
        device: str | None = None,
    ) -> None:
        self.n_actions = int(n_actions)
        self.batch_size = int(batch_size)
        self.update_every = int(update_every)
        self.target_sync = int(target_sync)
        self.gamma = float(gamma)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(int(seed) + 101)
        self.rng = np.random.default_rng(int(seed) * 1237 + 53)
        self.net = _DynaWMNet(self.n_actions, z_dim=128).to(self.device)
        self.target_net = _DynaWMNet(self.n_actions, z_dim=128).to(self.device)
        self.target_net.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(lr))

        self._replay: deque[tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=int(replay_cap))
        self._steps: int = 0

    def reset_episode(self, obs: np.ndarray | None = None) -> None:
        _ = obs

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, *, eval_mode: bool = False) -> int:
        eps = 0.08 if eval_mode else max(0.10, 1.0 - self._steps / 8000.0)
        if float(self.rng.random()) < eps:
            return int(self.rng.integers(0, self.n_actions))
        self.net.eval()
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.net.q_from_z(self.net.encode(x))
        return int(torch.argmax(q, dim=-1).item())

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        *,
        freeze_learning: bool = False,
    ) -> None:
        if freeze_learning:
            return
        self._steps += 1
        self._replay.append((obs.astype(np.float32, copy=True), int(action), float(reward), next_obs.astype(np.float32, copy=True), 1.0 if done else 0.0))
        if len(self._replay) >= max(256, self.batch_size) and self._steps % self.update_every == 0:
            self._train_step()
        if self._steps % self.target_sync == 0:
            self.target_net.load_state_dict(self.net.state_dict())

    def _train_step(self) -> None:
        n = len(self._replay)
        idxs = self.rng.integers(0, n, size=self.batch_size)
        batch = [self._replay[int(i)] for i in idxs]
        obs_b = torch.as_tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=self.device)
        act_b = torch.as_tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        rew_b = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        nobs_b = torch.as_tensor(np.stack([b[3] for b in batch]), dtype=torch.float32, device=self.device)
        done_b = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=self.device)

        self.net.train()
        z = self.net.encode(obs_b)
        with torch.no_grad():
            z_next_gt = self.net.encode(nobs_b)
            next_acts = torch.argmax(self.net.q_from_z(z_next_gt), dim=-1)
            q_next_targ = self.target_net.q_from_z(self.target_net.encode(nobs_b)).gather(1, next_acts.unsqueeze(1)).squeeze(1)
            q_targ = rew_b + self.gamma * (1.0 - done_b) * q_next_targ

        # 1. Real Double-DQN TD loss
        q_pred = self.net.q_from_z(z).gather(1, act_b.unsqueeze(1)).squeeze(1)
        dqn_loss = F.smooth_l1_loss(q_pred, q_targ)

        # 2. Latent World-Model loss (`z_t, a_t -> z_{t+1}, r_t`)
        z_next_pred, r_hat = self.net.imagine_step(z, act_b)
        wm_loss = F.mse_loss(z_next_pred, z_next_gt.detach()) + F.smooth_l1_loss(r_hat, rew_b)

        # 3. Dyna 1-step imagination TD rollout in latent space
        imag_a = torch.randint(0, self.n_actions, (self.batch_size,), device=self.device)
        with torch.no_grad():
            z_im_next, r_im = self.net.imagine_step(z.detach(), imag_a)
            q_im_next = self.target_net.q_from_z(z_im_next).max(dim=-1).values
            q_im_targ = r_im + self.gamma * q_im_next
        q_im_pred = self.net.q_from_z(z.detach()).gather(1, imag_a.unsqueeze(1)).squeeze(1)
        dyna_loss = 0.25 * F.smooth_l1_loss(q_im_pred, q_im_targ)

        loss = dqn_loss + 0.5 * wm_loss + dyna_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        self.opt.step()
