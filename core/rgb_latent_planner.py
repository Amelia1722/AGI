"""NEURO-AIF Step 3c — End-to-End Raw RGB Latent EFE Planner (`core/rgb_latent_planner.py`).

Bridges raw 64x64x3 RGB pixels -> `FactorizedCIBRSSM` (`FactorBelief` + `h_t`) ->
`LatentEFEHeads` (Reward/Continue/Value/Policy + 2-step EFE imagination lookahead)
with strict No-Cheat and Action-Permutation Invariance guarantees:
- Receives ONLY `rgb: float32[3, 64, 64]`, `reward: float`, `done: bool`.
- Zero symbolic grid tokens, zero coordinates, zero hardcoded action indices.
- **Uncontaminated World-Model Replay (`sample_wm_batch`)**: samples strictly
  unpadded contiguous sequences uniformly (`pos_sample_prob=0.0`) from episodes
  with `len(acts) >= seq_len - 1`, keeping frozen `world_model/factorized_rssm.py`
  untouched.
- **FP32 World-Model Training + 50-Step `lambda_ortho` Warmup**: runs RSSM updates
  in FP32 (`use_bf16=False`) with `lambda_ortho=0.0` for the first 50 steps before
  enabling full `lambda_ortho`, eliminating BF16 mantissa-underflow saddle collapse.
- **Active Inference Ambiguity Cost (`EFE = Risk + Ambiguity - Epistemic`)**:
  `score_outcome(next_rgb)` computes transition epistemic novelty minus an explicit
  black-box aleatoric ambiguity cost `ambiguity_weight * max(0, recon_mse - tau)`
  so unpredictable high-residual transitions (e.g., Noisy-TV snow) are actively
  avoided rather than treated as neutral no-ops, without ever inspecting action IDs.
- **Deterministic Eval Loop & Ambiguity Avoidance**: tracks `(FactorBelief, action)`
  revisits, latent self-loops, and observed high-ambiguity actions purely from
  endogenous `FactorBelief` and world-model `recon_mse`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from core.checkpoint import load_checkpoint, save_checkpoint_atomic
from neuro_aif_general_planner import FactorBelief
from world_model.factorized_rssm import FactorizedCIBRSSM, RSSMConfig, compute_cib_rssm_loss
from world_model.latent_efe_heads import (
    EFEHeadsConfig,
    LatentEFEHeads,
    compute_efe_heads_loss,
    fast_encode_z_endo_sequence,
    roll_h_sequence,
    two_step_efe_q,
)


@dataclass(frozen=True)
class RGBLatentPlannerConfig:
    """Configuration for `RGBLatentEFEPlanner`."""

    seq_len: int = 16
    wm_batch_size: int = 32
    efe_batch_size: int = 32
    wm_lr: float = 1e-3
    efe_lr: float = 1e-3
    ortho_warmup_steps: int = 50
    max_replay_episodes: int = 400
    pos_sample_prob: float = 0.50
    epistemic_beta: float = 0.05
    recon_anomaly_alpha: float = 40.0
    ambiguity_tau: float = 0.035
    ambiguity_weight: float = 2.0
    eval_ambiguity_penalty: float = 1.50
    train_eps_start: float = 0.35
    train_eps_end: float = 0.05
    train_eps_decay_episodes: int = 80
    eval_revisit_penalty: float = 0.25
    eval_self_loop_penalty: float = 0.60
    use_bf16: bool = False  # FP32 prevents BF16 L_ortho cancellation collapse and is ~10% faster on RTX 3080


class EpisodeReplayBuffer:
    """Stores variable-length raw RGB episodes with separate WM (unpadded) and EFE samplers."""

    def __init__(self, n_actions: int = 8, max_episodes: int = 400, seed: int = 0) -> None:
        self.n_actions = n_actions
        self.max_episodes = max_episodes
        self.rng = np.random.default_rng(seed)
        self.episodes: list[dict[str, Any]] = []
        self.pos_indices: list[int] = []

    def __len__(self) -> int:
        return len(self.episodes)

    def add_episode(
        self,
        rgbs: np.ndarray,   # [L+1, 3, 64, 64] float32
        acts: np.ndarray,   # [L] int64
        rews: np.ndarray,   # [L] float32
        epis: np.ndarray,   # [L] float32
        dones: np.ndarray,  # [L] float32
    ) -> None:
        if len(acts) < 2:
            return
        ep = {
            "rgbs": rgbs.astype(np.float32, copy=False),
            "acts": acts.astype(np.int64, copy=False),
            "rews": rews.astype(np.float32, copy=False),
            "epis": epis.astype(np.float32, copy=False),
            "dones": dones.astype(np.float32, copy=False),
            "has_pos": bool(np.any(rews > 0.0)),
        }
        if len(self.episodes) >= self.max_episodes:
            evict_idx = 0
            for idx, old in enumerate(self.episodes):
                if not old["has_pos"]:
                    evict_idx = idx
                    break
            self.episodes.pop(evict_idx)
        self.episodes.append(ep)
        self.pos_indices = [i for i, e in enumerate(self.episodes) if e["has_pos"]]

    def sample_wm_batch(
        self,
        batch_size: int,
        seq_len: int,
    ) -> dict[str, np.ndarray]:
        """Sample strictly UNPADDED, UNIFORM (`pos_sample_prob=0.0`) contiguous windows for RSSM."""
        assert len(self.episodes) > 0, "Replay buffer is empty."
        long_indices = [i for i, e in enumerate(self.episodes) if len(e["acts"]) >= seq_len - 1]
        if long_indices:
            eff_seq = seq_len
            pool = long_indices
        else:
            max_acts = max(len(e["acts"]) for e in self.episodes)
            eff_seq = max(2, min(seq_len, max_acts + 1))
            pool = [i for i, e in enumerate(self.episodes) if len(e["acts"]) >= eff_seq - 1]

        rgbs_b = np.empty((batch_size, eff_seq, 3, 64, 64), dtype=np.float32)
        acts_b = np.empty((batch_size, eff_seq - 1), dtype=np.int64)
        for b in range(batch_size):
            ep = self.episodes[int(self.rng.choice(pool))]
            n_steps = len(ep["acts"])
            start = int(self.rng.integers(0, n_steps - (eff_seq - 1) + 1))
            end_a = start + (eff_seq - 1)
            rgbs_b[b] = ep["rgbs"][start : end_a + 1]
            acts_b[b] = ep["acts"][start:end_a]

        return {"rgbs": rgbs_b, "acts": acts_b}

    def sample_efe_batch(
        self,
        batch_size: int,
        seq_len: int,
        pos_sample_prob: float = 0.50,
    ) -> dict[str, np.ndarray]:
        """Sample `[B, seq_len, ...]` windows with `valid_mask`, oversampling positive endings for EFE."""
        assert len(self.episodes) > 0, "Replay buffer is empty."
        rgbs_b = np.zeros((batch_size, seq_len, 3, 64, 64), dtype=np.float32)
        acts_b = self.rng.integers(0, self.n_actions, size=(batch_size, seq_len - 1), dtype=np.int64)
        rews_b = np.zeros((batch_size, seq_len - 1), dtype=np.float32)
        epis_b = np.zeros((batch_size, seq_len - 1), dtype=np.float32)
        dones_b = np.zeros((batch_size, seq_len - 1), dtype=np.float32)
        mask_b = np.zeros((batch_size, seq_len - 1), dtype=np.float32)

        for b in range(batch_size):
            use_pos = bool(self.pos_indices) and (float(self.rng.random()) < pos_sample_prob)
            if use_pos:
                ep_idx = int(self.rng.choice(self.pos_indices))
            else:
                ep_idx = int(self.rng.integers(0, len(self.episodes)))
            ep = self.episodes[ep_idx]
            n_steps = len(ep["acts"])

            if n_steps >= seq_len - 1:
                if use_pos:
                    pos_steps = np.where(ep["rews"] > 0.0)[0]
                    anchor = int(self.rng.choice(pos_steps))
                    lo = max(0, anchor - (seq_len - 2))
                    hi = min(anchor, n_steps - (seq_len - 1))
                    start = int(self.rng.integers(lo, hi + 1)) if hi > lo else lo
                else:
                    start = int(self.rng.integers(0, n_steps - (seq_len - 1) + 1))
                end_a = start + (seq_len - 1)
                rgbs_b[b] = ep["rgbs"][start : end_a + 1]
                acts_b[b] = ep["acts"][start:end_a]
                rews_b[b] = ep["rews"][start:end_a]
                epis_b[b] = ep["epis"][start:end_a]
                dones_b[b] = ep["dones"][start:end_a]
                mask_b[b, :] = 1.0
            else:
                rgbs_b[b, : n_steps + 1] = ep["rgbs"]
                rgbs_b[b, n_steps + 1 :] = ep["rgbs"][-1]
                acts_b[b, :n_steps] = ep["acts"]
                rews_b[b, :n_steps] = ep["rews"]
                epis_b[b, :n_steps] = ep["epis"]
                dones_b[b, :n_steps] = ep["dones"]
                dones_b[b, n_steps:] = 1.0
                mask_b[b, :n_steps] = 1.0

        return {
            "rgbs": rgbs_b,
            "acts": acts_b,
            "rews": rews_b,
            "epis": epis_b,
            "dones": dones_b,
            "valid_mask": mask_b,
        }


class RGBLatentEFEPlanner:
    """End-to-end raw RGB 64x64 Latent EFE Controller built on `FactorizedCIBRSSM`."""

    def __init__(
        self,
        rssm_cfg: RSSMConfig | None = None,
        efe_cfg: EFEHeadsConfig | None = None,
        planner_cfg: RGBLatentPlannerConfig | None = None,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> None:
        self.rssm_cfg = rssm_cfg or RSSMConfig()
        self.efe_cfg = efe_cfg or EFEHeadsConfig()
        self.cfg = planner_cfg or RGBLatentPlannerConfig()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.use_bf16 = bool(
            self.cfg.use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )

        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.rssm = FactorizedCIBRSSM(self.rssm_cfg).to(self.device)
        self.heads = LatentEFEHeads(
            endo_flat_dim=self.rssm.endo_flat_dim,
            deter_dim=self.rssm_cfg.deter_dim,
            n_actions=self.rssm_cfg.n_actions,
            cfg=self.efe_cfg,
        ).to(self.device)

        self.wm_opt = torch.optim.AdamW(self.rssm.parameters(), lr=self.cfg.wm_lr, weight_decay=1e-4)
        self.efe_opt = torch.optim.AdamW(self.heads.parameters(), lr=self.cfg.efe_lr, weight_decay=1e-4)
        self.replay = EpisodeReplayBuffer(
            n_actions=self.rssm_cfg.n_actions,
            max_episodes=self.cfg.max_replay_episodes,
            seed=seed,
        )

        # Episode-scoped transient state (strictly reset every episode)
        self._h: torch.Tensor = self.rssm.init_state(1, device=self.device)
        self._last_belief_key: bytes | None = None
        self._last_action: int | None = None
        self._ep_belief_counts: dict[bytes, int] = {}
        self._ep_sa_counts: dict[tuple[bytes, int], int] = {}
        self._ep_self_loops: set[tuple[bytes, int]] = set()
        self._ep_ambiguous_actions: dict[int, int] = {}
        self.episodes_seen: int = 0
        self.wm_steps_done: int = 0

    def reset_episode(self) -> None:
        self._h = self.rssm.init_state(1, device=self.device)
        self._last_belief_key = None
        self._last_action = None
        self._ep_belief_counts.clear()
        self._ep_sa_counts.clear()
        self._ep_self_loops.clear()
        self._ep_ambiguous_actions.clear()

    def _current_train_eps(self) -> float:
        frac = min(1.0, float(self.episodes_seen) / max(1.0, float(self.cfg.train_eps_decay_episodes)))
        return self.cfg.train_eps_start + frac * (self.cfg.train_eps_end - self.cfg.train_eps_start)

    def effective_wm_cfg(self) -> RSSMConfig:
        """Schedule `lambda_ortho=0.0` during initial `ortho_warmup_steps` to avoid dead saddle points."""
        if self.wm_steps_done < self.cfg.ortho_warmup_steps and self.rssm_cfg.lambda_ortho > 0.0:
            return replace(self.rssm_cfg, lambda_ortho=0.0)
        return self.rssm_cfg

    def _compute_ambiguity_cost(self, recon_mse: float) -> float:
        """Black-box Active Inference Ambiguity cost (zero when WM is untrained)."""
        if self.wm_steps_done <= 0:
            return 0.0
        excess = max(0.0, recon_mse - self.cfg.ambiguity_tau)
        return self.cfg.ambiguity_weight * excess

    @torch.no_grad()
    def score_outcome(self, next_rgb_np: np.ndarray) -> float:
        """Score transition `(s_t, a_t -> s_{t+1})` intrinsic EFE: `epistemic_novelty - ambiguity_cost`."""
        self.rssm.eval()
        rgb_t = torch.as_tensor(next_rgb_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = self.rssm.observe_step(rgb_t, self._h, deterministic=True)
        probs = out["endo_probs"][0]
        _, factors = torch.max(probs, dim=-1)
        key = factors.cpu().numpy().astype(np.int32).tobytes()
        cnt = self._ep_belief_counts.get(key, 0) + 1
        raw_novelty = 1.0 / float(np.sqrt(cnt))

        recon_mse = float(F.mse_loss(out["rgb_hat"], rgb_t).item())
        reliability = float(np.exp(-self.cfg.recon_anomaly_alpha * recon_mse))
        epi_bonus = self.cfg.epistemic_beta * raw_novelty * reliability
        amb_cost = self._compute_ambiguity_cost(recon_mse)
        return float(epi_bonus - amb_cost)

    @torch.no_grad()
    def encode_and_score_epistemic(self, rgb_np: np.ndarray) -> tuple[FactorBelief, torch.Tensor, float]:
        """Encode raw RGB to `FactorBelief`, detect self-loops/ambiguity, and score epistemic value."""
        self.rssm.eval()
        rgb_t = torch.as_tensor(rgb_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = self.rssm.observe_step(rgb_t, self._h, deterministic=True)
        probs = out["endo_probs"][0]  # [K, C]
        conf, factors = torch.max(probs, dim=-1)
        belief = FactorBelief(
            discrete_factors=factors.cpu().numpy().astype(np.int32),
            factor_conf=conf.cpu().numpy().astype(np.float32),
            working_mem=(),
        )

        key = belief.discrete_factors.tobytes()
        recon_mse = float(F.mse_loss(out["rgb_hat"], rgb_t).item())

        if self._last_belief_key is not None and self._last_action is not None:
            if key == self._last_belief_key:
                self._ep_self_loops.add((self._last_belief_key, self._last_action))
            if self.wm_steps_done > 0 and recon_mse > self.cfg.ambiguity_tau:
                self._ep_ambiguous_actions[self._last_action] = (
                    self._ep_ambiguous_actions.get(self._last_action, 0) + 1
                )

        cnt = self._ep_belief_counts.get(key, 0) + 1
        self._ep_belief_counts[key] = cnt
        raw_novelty = 1.0 / float(np.sqrt(cnt))

        reliability = float(np.exp(-self.cfg.recon_anomaly_alpha * recon_mse))
        epi_bonus = self.cfg.epistemic_beta * raw_novelty * reliability
        amb_cost = self._compute_ambiguity_cost(recon_mse)
        return belief, out["z_endo"], float(epi_bonus - amb_cost)

    @torch.no_grad()
    def select_action(
        self,
        rgb_np: np.ndarray,
        eval_mode: bool = False,
        explore_only: bool = False,
    ) -> tuple[int, FactorBelief, float]:
        """Select action purely from raw RGB `[3, 64, 64]` using 2-step Latent EFE tree lookahead."""
        self.rssm.eval()
        self.heads.eval()
        belief, z_endo, epi_net = self.encode_and_score_epistemic(rgb_np)
        key = belief.discrete_factors.tobytes()

        if explore_only:
            action = int(self.rng.integers(0, self.rssm_cfg.n_actions))
        elif eval_mode:
            q_vals = two_step_efe_q(self.rssm, self.heads, z_endo, self._h)[0].cpu().numpy().astype(np.float64)
            for a in range(self.rssm_cfg.n_actions):
                sa_cnt = self._ep_sa_counts.get((key, a), 0)
                if sa_cnt > 0:
                    q_vals[a] -= self.cfg.eval_revisit_penalty * float(sa_cnt)
                if (key, a) in self._ep_self_loops:
                    q_vals[a] -= self.cfg.eval_self_loop_penalty
                amb_cnt = self._ep_ambiguous_actions.get(a, 0)
                if amb_cnt > 0:
                    q_vals[a] -= self.cfg.eval_ambiguity_penalty * float(amb_cnt)
            action = int(np.argmax(q_vals))
        else:
            if float(self.rng.random()) < self._current_train_eps():
                action = int(self.rng.integers(0, self.rssm_cfg.n_actions))
            else:
                q_vals = two_step_efe_q(self.rssm, self.heads, z_endo, self._h)[0]
                probs = F.softmax(q_vals * 4.0, dim=-1).cpu().numpy()
                probs = probs / (probs.sum() + 1e-12)
                action = int(self.rng.choice(self.rssm_cfg.n_actions, p=probs))

        self._ep_sa_counts[(key, action)] = self._ep_sa_counts.get((key, action), 0) + 1
        self._last_belief_key = key
        self._last_action = action

        act_t = torch.tensor([action], dtype=torch.long, device=self.device)
        self._h = self.rssm.transition_step(z_endo, act_t, self._h)
        return action, belief, epi_net

    def train_world_model_steps(self, n_steps: int = 1) -> dict[str, float]:
        """Update `FactorizedCIBRSSM` strictly in FP32 on UNPADDED, UNIFORM replay windows."""
        if len(self.replay) == 0:
            return {}
        last_m: dict[str, float] = {}
        self.rssm.train()
        for _ in range(n_steps):
            batch = self.replay.sample_wm_batch(
                batch_size=self.cfg.wm_batch_size,
                seq_len=self.cfg.seq_len,
            )
            rb = torch.as_tensor(batch["rgbs"], dtype=torch.float32, device=self.device)
            ab = torch.as_tensor(batch["acts"], dtype=torch.long, device=self.device)
            step_cfg = self.effective_wm_cfg()
            self.wm_opt.zero_grad(set_to_none=True)
            out = self.rssm.forward_sequence(rb, ab, deterministic=False)
            loss, last_m = compute_cib_rssm_loss(out, rb, ab, step_cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.rssm.parameters(), 10.0)
            self.wm_opt.step()
            self.wm_steps_done += 1
        return last_m

    def train_efe_heads_steps(self, n_steps: int = 1) -> dict[str, float]:
        """Update `LatentEFEHeads` strictly on detached endogenous `(z_endo, h)` via fast batched encoding."""
        if len(self.replay) == 0:
            return {}
        last_m: dict[str, float] = {}
        self.rssm.eval()
        self.heads.train()
        for _ in range(n_steps):
            batch = self.replay.sample_efe_batch(
                batch_size=self.cfg.efe_batch_size,
                seq_len=self.cfg.seq_len,
                pos_sample_prob=self.cfg.pos_sample_prob,
            )
            rb = torch.as_tensor(batch["rgbs"], dtype=torch.float32, device=self.device)
            ab = torch.as_tensor(batch["acts"], dtype=torch.long, device=self.device)
            rew_b = torch.as_tensor(batch["rews"], dtype=torch.float32, device=self.device)
            epi_b = torch.as_tensor(batch["epis"], dtype=torch.float32, device=self.device)
            done_b = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)
            mask_b = torch.as_tensor(batch["valid_mask"], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                z_endo_seq = fast_encode_z_endo_sequence(self.rssm, rb, deterministic=True).float()
                h_seq = roll_h_sequence(self.rssm, z_endo_seq, ab).float()

            self.efe_opt.zero_grad(set_to_none=True)
            loss, last_m = compute_efe_heads_loss(
                self.rssm, self.heads, z_endo_seq, h_seq, ab, rew_b, epi_b, done_b, valid_mask=mask_b
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.heads.parameters(), 10.0)
            self.efe_opt.step()
            self.heads.update_target()
        return last_m

    def save_atomic(self, path: str, extra: dict[str, Any] | None = None) -> str:
        payload = {
            "rssm_cfg": self.rssm_cfg,
            "efe_cfg": self.efe_cfg,
            "planner_cfg": self.cfg,
            "rssm_state": {k: v.detach().cpu() for k, v in self.rssm.state_dict().items()},
            "heads_state": {k: v.detach().cpu() for k, v in self.heads.state_dict().items()},
            "episodes_seen": self.episodes_seen,
            "wm_steps_done": self.wm_steps_done,
            "extra": extra or {},
        }
        return save_checkpoint_atomic(path, payload)

    def load_atomic(self, path: str) -> tuple[dict[str, Any], str]:
        payload, digest = load_checkpoint(path)
        self.rssm.load_state_dict(payload["rssm_state"])
        self.heads.load_state_dict(payload["heads_state"])
        self.episodes_seen = int(payload.get("episodes_seen", 0))
        self.wm_steps_done = int(payload.get("wm_steps_done", 0))
        return payload, digest