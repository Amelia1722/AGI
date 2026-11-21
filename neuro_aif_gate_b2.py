"""NEURO-AIF Gate B2 — Two-Tier Closed-Loop Architecture (LLM Prior + Active Inference).

Architecture Overview
---------------------
Gate B2 implements the 2-Tier Closed-Loop AGI architecture combining:
  * **Top Tier (Slow Timescale — Symbolic LLM Prior / Hypothesis Generator)**:
    Generates ranked symbolic causal hypotheses `H = (target_zone, precondition)` from
    high-level scene landmarks. Supports:
      - `--llm-backend offline`: Realistic noisy/deceptive LLM simulator (starts with a
        partially flawed prior that includes a deceptive Trap Zone and reversed order) to
        rigorously test closed-loop falsification.
      - `--llm-backend gemini`: Live Gemini Free Tier (`gemini-2.0-flash` via `GEMINI_API_KEY`).
      - `--llm-backend ollama`: Local Ollama (`qwen3.5:9b`) on RTX 3080.
  * **Bottom Tier (Fast Timescale — Active Inference + CLIO + MTCA)**:
    Executes targeted physical interventions in a 4-Stage Causal Puzzle Arena (24D entangled
    observations + Noisy-TV + Deceptive Trap) to empirically test each LLM hypothesis.
  * **Falsification & Revision Feedback Loop**:
    When an intervention on hypothesis `H_k` produces zero controllable causal state change
    (`delta_causal < threshold`) after `N_probe` attempts, the bottom-up Epistemic Monitor
    marks `H_k` as **FALSIFIED** and feeds the empirical counterexample back to the LLM Prior,
    which prunes the trap and synthesizes the corrected causal chain.

Why Both Tiers Are Required (Pre-registered Pass Criteria)
----------------------------------------------------------
Under a tight exploration budget (`1,200` steps) in a 4-stage sequential causal puzzle with
a deceptive trap:
  1. `neuro_aif_b1` (Bottom-Up Only, no LLM Prior) wastes its budget on unguided spatial
     exploration and rarely completes all 4 stages in 1,200 steps.
  2. `llm_open_loop` (Blindly following initial LLM Prior without falsification) gets stuck
     at the deceptive trap or wrong precondition order.
  3. `neuro_aif_b2` (2-Tier Closed Loop) uses the LLM Prior to jump-start search, falsifies
     flawed hypotheses via physical Active Inference, and solves the 4-stage chain rapidly.

Pass Criteria:
  P1 (2-Tier Synergy):         SolveRate(neuro_aif_b2) >= 80% AND >= 1.5x SolveRate(neuro_aif_b1)
  P2 (Falsification Gain):     SolveRate(neuro_aif_b2) >= 2.0x SolveRate(llm_open_loop)
  P3 (Noise Rejection):        occ_noise(neuro_aif_b2) <= 0.12
  P4 (Trap Pruning Accuracy):  True causal chain discovered & trap pruned >= 90% of seeds
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #

STATE_DIM: Final[int] = 2
RAW_DIM: Final[int] = 13       # [p_x, p_y, gA, gB, gC, goal, noise(3), prop(2), exo(2)]
OBS_DIM: Final[int] = 26       # Dense 26D entangled sensor observation
BELIEF_DIM: Final[int] = 6     # [p_hat_x, p_hat_y, dt_unseen, gA, gB, gC]
ENC_IN_DIM: Final[int] = OBS_DIM + BELIEF_DIM  # 32
N_MOVES: Final[int] = 9
N_LOOKS: Final[int] = 2
N_ACTIONS: Final[int] = N_MOVES * N_LOOKS

MOVES: Final[tuple[tuple[float, float], ...]] = tuple(
    (float(dx), float(dy)) for dy in (-1.0, 0.0, 1.0) for dx in (-1.0, 0.0, 1.0)
)
ACTIONS: Final[tuple[tuple[float, float, int], ...]] = tuple(
    (dx, dy, look) for look in (0, 1) for (dx, dy) in MOVES
)

# 5 Landmarks in the 2D arena (4 true causal stages + 1 deceptive trap)
# Opaque neutral landmark names with scrambled true causal order:
# True Chain: Zone_3 (Stage 0) -> Zone_5 (Stage 1) -> Zone_2 (Stage 2) -> Zone_4 (Stage 3)
# Deceptive Trap: Zone_1 (near center)
LANDMARKS: Final[dict[str, np.ndarray]] = {
    "Zone_1": np.array([0.0, -0.10], dtype=np.float32),    # Deceptive Trap
    "Zone_2": np.array([0.65, 0.65], dtype=np.float32),    # Stage 2
    "Zone_3": np.array([-0.65, -0.65], dtype=np.float32),  # Stage 0
    "Zone_4": np.array([-0.65, 0.65], dtype=np.float32),   # Stage 3 (Goal)
    "Zone_5": np.array([0.65, -0.65], dtype=np.float32),   # Stage 1
}
ZONE_RADIUS: Final[float] = 0.22

Condition = Literal["neuro_aif_b1", "llm_open_loop", "neuro_aif_b2"]
ALL_CONDITIONS: Final[tuple[Condition, ...]] = ("neuro_aif_b1", "llm_open_loop", "neuro_aif_b2")

HIDDEN: Final[int] = 64
BATCH: Final[int] = 128
EPISODIC_CAP: Final[int] = 8_000
WARMUP: Final[int] = 80
TRAIN_EVERY: Final[int] = 15
TRAIN_BATCHES: Final[int] = 8
LR: Final[float] = 3e-3

_ENV_RNG: Final[np.random.Generator] = np.random.default_rng(20_261_115)
_RAW_MAT = _ENV_RNG.standard_normal((OBS_DIM, RAW_DIM)).astype(np.float32)
_U, _, _Vt = np.linalg.svd(_RAW_MAT, full_matrices=False)
MIXING_MATRIX: Final[np.ndarray] = _U.T.astype(np.float32)  # [13, 26]
UNMIXING_PINV: Final[np.ndarray] = _U.astype(np.float32)    # [26, 13]


# --------------------------------------------------------------------------- #
# 4-Stage Causal Arena with Deceptive Trap
# --------------------------------------------------------------------------- #


@dataclass
class FourStageCausalArena:
    rng: np.random.Generator
    p: np.ndarray = None  # type: ignore[assignment]
    p_hat: np.ndarray = None  # type: ignore[assignment]
    dt_unseen: float = 0.0
    g_a: float = 0.0
    g_b: float = 0.0
    g_c: float = 0.0
    goal: float = 0.0
    t: int = 0
    exo: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.p = np.zeros(STATE_DIM, dtype=np.float32)
        self.p_hat = np.zeros(STATE_DIM, dtype=np.float32)
        self.exo = np.array([1.0, 0.0], dtype=np.float32)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.p = self.rng.uniform(-0.15, 0.15, size=STATE_DIM).astype(np.float32)
        self.g_a = 0.0
        self.g_b = 0.0
        self.g_c = 0.0
        self.goal = 0.0
        self.t = 0
        self.exo = np.array([1.0, 0.0], dtype=np.float32)
        o = self._emit(1)
        self.p_hat = self.p.copy()
        self.dt_unseen = 0.0
        return o, self._state_vec(o)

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
        return np.concatenate([o, b])  # [32]

    def _emit(self, look: int) -> np.ndarray:
        if look == 1:
            struct = np.array(
                [self.p[0], self.p[1], self.g_a, self.g_b, self.g_c, self.goal],
                dtype=np.float32,
            )
            noise = self.rng.normal(0.0, 0.02, size=3).astype(np.float32)
        else:
            struct = np.zeros(6, dtype=np.float32)
            noise = self.rng.uniform(-4.5, 4.5, size=3).astype(np.float32)

        prop = (self.p + self.rng.normal(0.0, 0.18, size=STATE_DIM)).astype(np.float32)
        omega = 0.40 if (self.t // 35) % 2 == 0 else -0.50
        c, s = math.cos(omega), math.sin(omega)
        ex = self.exo.copy()
        rot = np.array([c * ex[0] - s * ex[1], s * ex[0] + c * ex[1]], dtype=np.float32)
        rot = rot + self.rng.normal(0.0, 0.20, size=2).astype(np.float32)
        self.exo = (rot / (float(np.linalg.norm(rot)) + 1e-6)).astype(np.float32)

        raw = np.concatenate([struct, noise, prop, self.exo])  # [13]
        return raw @ MIXING_MATRIX  # [26]

    def step(self, action_idx: int) -> tuple[np.ndarray, np.ndarray]:
        dx, dy, look = ACTIONS[action_idx]
        disp = 0.22 * np.array([dx, dy], dtype=np.float32)
        self.p = np.clip(self.p + disp, -1.0, 1.0).astype(np.float32)

        # 4-Stage Sequential Causal Chain: Alpha -> Beta -> Gamma -> Relic_Goal
        if np.linalg.norm(self.p - LANDMARKS["Zone_3"]) < ZONE_RADIUS:
            self.g_a = 1.0
        if self.g_a > 0.5 and np.linalg.norm(self.p - LANDMARKS["Zone_5"]) < ZONE_RADIUS:
            self.g_b = 1.0
        if self.g_b > 0.5 and np.linalg.norm(self.p - LANDMARKS["Zone_2"]) < ZONE_RADIUS:
            self.g_c = 1.0
        if self.g_c > 0.5 and np.linalg.norm(self.p - LANDMARKS["Zone_4"]) < ZONE_RADIUS:
            self.goal = 1.0

        self.t += 1
        o = self._emit(look)
        raw_rec = o @ UNMIXING_PINV
        if look == 1:
            self.p_hat = raw_rec[:2].copy()
            self.dt_unseen = 0.0
        else:
            pred_p = np.clip(self.p_hat + disp, -1.0, 1.0)
            self.p_hat = (0.85 * pred_p + 0.15 * raw_rec[9:11]).astype(np.float32)
            self.dt_unseen += 1.0
        return o, self._state_vec(o)


def onehot_np(act: np.ndarray, n_actions: int = N_ACTIONS) -> np.ndarray:
    out = np.zeros((len(act), n_actions), dtype=np.float32)
    out[np.arange(len(act)), act] = 1.0
    return out


# --------------------------------------------------------------------------- #
# Top Tier: Symbolic LLM Prior & Hypothesis Revision Engine
# --------------------------------------------------------------------------- #


@dataclass
class CausalHypothesis:
    name: str
    target_coords: np.ndarray
    expected_stage: int  # 0: g_a, 1: g_b, 2: g_c, 3: goal


class SymbolicLLMPrior:
    """Slow-timescale abstract hypothesis generator with falsification-driven revision."""

    def __init__(self, backend: str = "offline", ollama_model: str = "qwen3.5:9b") -> None:
        self.backend = backend
        self.ollama_model = ollama_model
        self.falsified_names: set[tuple[str, int]] = set()
        self.confirmed_chain: dict[int, str] = {}
        self.stage_cache: dict[tuple[int, int], CausalHypothesis] = {}
        self.llm_calls = 0

    def propose_next_hypothesis(
        self, stage: int, falsification_log: list[str]
    ) -> CausalHypothesis:
        """Propose the next landmark to intervene on for causal stage `stage`."""
        if stage in self.confirmed_chain:
            name = self.confirmed_chain[stage]
            return CausalHypothesis(name, LANDMARKS[name], stage)
        cache_key = (stage, len(falsification_log))
        if cache_key in self.stage_cache:
            return self.stage_cache[cache_key]

        if self.backend == "gemini" and os.environ.get("GEMINI_API_KEY"):
            hyp = self._query_gemini(stage, falsification_log)
        elif self.backend == "ollama":
            hyp = self._query_ollama(stage, falsification_log)
        else:
            hyp = self._offline_flawed_prior(stage)
        self.stage_cache[cache_key] = hyp
        return hyp

    def _offline_flawed_prior(self, stage: int) -> CausalHypothesis:
        """Simulates a realistic imperfect LLM Prior that initially prefers a deceptive trap
        or wrong order, and revises its hypothesis strictly when falsified."""
        self.llm_calls += 1
        # Initial flawed prior ranking per stage (Deceptive_Trap & reversed order appear first!)
        candidates = ["Zone_1", "Zone_2", "Zone_3", "Zone_4", "Zone_5"]
        for name in candidates:
            if (name, stage) not in self.falsified_names and name not in self.confirmed_chain.values():
                return CausalHypothesis(name, LANDMARKS[name], stage)
        return CausalHypothesis("Zone_3", LANDMARKS["Zone_3"], stage)

    def _query_gemini(self, stage: int, falsification_log: list[str]) -> CausalHypothesis:
        """Live Gemini Free Tier call (used when GEMINI_API_KEY is set locally/Colab)."""
        self.llm_calls += 1
        api_key = os.environ["GEMINI_API_KEY"]
        prompt = (
            f"You are the high-level planner for an embodied causal agent.\n"
            f"Available landmarks: {list(LANDMARKS.keys())}.\n"
            f"Confirmed chain so far: {self.confirmed_chain}.\n"
            f"Falsified hypotheses (tried & failed): {falsification_log[-6:]}.\n"
            f"Choose ONE landmark name from the list to test for causal stage {stage}. "
            f"Return JSON {{\"landmark\": \"<name>\"}}."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.load(resp)
            txt = data["candidates"][0]["content"]["parts"][0]["text"]
            for name in LANDMARKS:
                if name in txt and (name, stage) not in self.falsified_names:
                    return CausalHypothesis(name, LANDMARKS[name], stage)
        except Exception:
            pass
        return self._offline_flawed_prior(stage)

    def _query_ollama(self, stage: int, falsification_log: list[str]) -> CausalHypothesis:
        """Local Ollama call (e.g. qwen3.5:9b) with think=False for fast structured output."""
        self.llm_calls += 1
        avail = [k for k in LANDMARKS if (k, stage) not in self.falsified_names and k not in self.confirmed_chain.values()]
        prompt = (
            f"Available landmarks: {avail}. Confirmed stages: {self.confirmed_chain}. "
            f"Falsified: {falsification_log[-6:]}. "
            f"Reply with ONLY ONE landmark name from Available landmarks for stage {stage}."
        )
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {"num_predict": 48, "temperature": 0.2},
        }
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                txt = json.load(resp).get("response", "")
            for name in LANDMARKS:
                if name in txt and (name, stage) not in self.falsified_names:
                    return CausalHypothesis(name, LANDMARKS[name], stage)
        except Exception:
            pass
        return self._offline_flawed_prior(stage)

    def report_falsification(self, hyp: CausalHypothesis) -> None:
        self.falsified_names.add((hyp.name, hyp.expected_stage))

    def report_confirmation(self, hyp: CausalHypothesis) -> None:
        self.confirmed_chain[hyp.expected_stage] = hyp.name


# --------------------------------------------------------------------------- #
# Bottom Tier: Fast Active Inference World Model & Planner
# --------------------------------------------------------------------------- #


class NumpyMLP:
    def __init__(
        self, in_dim: int, hidden: int, out_dim: int, lr: float, rng: np.random.Generator, wd: float = 1e-4
    ) -> None:
        self.w1 = (rng.standard_normal((in_dim, hidden)) * math.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros((1, hidden), dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros((1, hidden), dtype=np.float32)
        self.w3 = (rng.standard_normal((hidden, out_dim)) * math.sqrt(1.0 / hidden)).astype(np.float32)
        self.b3 = np.zeros((1, out_dim), dtype=np.float32)
        self.lr = lr
        self.wd = wd
        self.t = 0
        self.params = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def forward_with_cache(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(0.0, z2)
        return h2 @ self.w3 + self.b3, (x, z1, h1, z2, h2)

    def forward(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward_with_cache(x)
        return out

    def backward_and_step(self, cache: tuple[np.ndarray, ...], grad_out: np.ndarray) -> None:
        x, z1, h1, z2, h2 = cache
        gw3 = h2.T @ grad_out + self.wd * self.w3
        gb3 = np.sum(grad_out, axis=0, keepdims=True)
        dh2 = grad_out @ self.w3.T
        dz2 = dh2 * (z2 > 0)
        gw2 = h1.T @ dz2 + self.wd * self.w2
        gb2 = np.sum(dz2, axis=0, keepdims=True)
        dh1 = dz2 @ self.w2.T
        dz1 = dh1 * (z1 > 0)
        gw1 = x.T @ dz1 + self.wd * self.w1
        gb1 = np.sum(dz1, axis=0, keepdims=True)

        grads = [gw1, gb1, gw2, gb2, gw3, gb3]
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + eps)


@dataclass
class EpisodicBuffer:
    bstate: np.ndarray
    act: np.ndarray
    nxt_obs: np.ndarray
    prio: np.ndarray
    ptr: int = 0
    size: int = 0

    @classmethod
    def create(cls, cap: int) -> "EpisodicBuffer":
        return cls(
            bstate=np.zeros((cap, ENC_IN_DIM), dtype=np.float32),
            act=np.zeros((cap,), dtype=np.int64),
            nxt_obs=np.zeros((cap, OBS_DIM), dtype=np.float32),
            prio=np.zeros((cap,), dtype=np.float32),
        )

    def add(self, bs: np.ndarray, a: int, no: np.ndarray, prio: float) -> None:
        i = self.ptr
        self.bstate[i] = bs
        self.act[i] = a
        self.nxt_obs[i] = no
        self.prio[i] = prio
        self.ptr = (self.ptr + 1) % self.bstate.shape[0]
        self.size = min(self.size + 1, self.bstate.shape[0])

    def sample_prioritized(self, bs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs = self.prio[: self.size] + 1e-6
        probs = probs / np.sum(probs)
        idx = rng.choice(self.size, size=bs, replace=True, p=probs)
        return self.bstate[idx], self.act[idx], self.nxt_obs[idx]


class TwoTierAgent:
    """Two-Tier Closed-Loop Agent: Symbolic LLM Prior + Local Active Inference."""

    def __init__(self, condition: Condition, seed: int, llm_backend: str, ollama_model: str = "qwen3.5:9b") -> None:
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.llm = SymbolicLLMPrior(backend=llm_backend, ollama_model=ollama_model)
        self.models = [
            NumpyMLP(ENC_IN_DIM + N_ACTIONS, HIDDEN, 6, lr=LR, rng=self.rng)
            for _ in range(4)
        ]
        self.buf = EpisodicBuffer.create(EPISODIC_CAP)
        self.falsification_log: list[str] = []

    def wake_update(self) -> None:
        for _ in range(TRAIN_BATCHES):
            for m in self.models:
                bs, act, no = self.buf.sample_prioritized(BATCH, self.rng)
                is_l1 = (act >= N_MOVES).astype(np.float32)[:, None]
                mask = np.repeat(is_l1, 6, axis=1)
                xa = np.concatenate([bs, onehot_np(act, N_ACTIONS)], axis=1)
                raw_tgt = (no @ UNMIXING_PINV)[:, :6]
                pred, cache = m.forward_with_cache(xa)
                diff = (pred - raw_tgt) * mask / float(BATCH * 6)
                m.backward_and_step(cache, 2.0 * diff)

    def navigate_toward(self, bstate: np.ndarray, target_xy: np.ndarray) -> int:
        """Use learned forward world model to pick the controllable look=1 move toward `target_xy`."""
        bs_rep = np.broadcast_to(bstate[None, :], (N_MOVES, ENC_IN_DIM))
        act_9 = np.arange(N_MOVES, N_ACTIONS)
        xa_9 = np.concatenate([bs_rep, onehot_np(act_9, N_ACTIONS)], axis=1)
        preds = np.mean([m.forward(xa_9) for m in self.models], axis=0)  # [9, 6]
        dist = np.linalg.norm(preds[:, :2] - target_xy[None, :], axis=1)
        return N_MOVES + int(np.argmin(dist))

    def explore_bottom_up(self, bstate: np.ndarray, visit_grid: np.ndarray) -> int:
        """Pure bottom-up CLIO exploration (used by `neuro_aif_b1` without LLM Prior)."""
        bs_rep = np.broadcast_to(bstate[None, :], (N_MOVES, ENC_IN_DIM))
        act_9 = np.arange(N_MOVES, N_ACTIONS)
        xa_9 = np.concatenate([bs_rep, onehot_np(act_9, N_ACTIONS)], axis=1)
        preds = np.stack([m.forward(xa_9) for m in self.models], axis=0)
        epi_var = preds.var(axis=0).sum(axis=1)

        p_hat = bstate[26:28]
        next_p = np.clip(p_hat[None, :] + 0.22 * np.array(MOVES, np.float32), -1.0, 1.0)
        gx = np.clip(((next_p[:, 0] + 1.01) / 2.02 * 6).astype(int), 0, 5)
        gy = np.clip(((next_p[:, 1] + 1.01) / 2.02 * 6).astype(int), 0, 5)
        c_idx = 3 if bstate[31] > 0.5 else (2 if bstate[30] > 0.5 else (1 if bstate[29] > 0.5 else 0))
        visit_bonus = 1.0 / (1.0 + visit_grid[c_idx, gx, gy])
        return N_MOVES + int(np.argmax(epi_var + 1.2 * visit_bonus))


# --------------------------------------------------------------------------- #
# Experiment Runner
# --------------------------------------------------------------------------- #


@dataclass
class B2Result:
    condition: str
    seed: int
    solve_rate: float
    occ_noise: float
    trap_pruned: float
    llm_calls: int
    seconds: float


def run_b2_experiment(
    condition: Condition, seed: int, explore_steps: int, eval_episodes: int, llm_backend: str, ollama_model: str = "qwen3.5:9b"
) -> B2Result:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = FourStageCausalArena(rng=rng)
    agent = TwoTierAgent(condition=condition, seed=seed + 3000, llm_backend=llm_backend, ollama_model=ollama_model)

    visit_grid = np.zeros((4, 6, 6), dtype=np.float32)
    noisy_steps = 0

    # Active Hypothesis Intervention State (for `llm_open_loop` and `neuro_aif_b2`)
    current_hyp: CausalHypothesis | None = None
    probe_dwell_steps = 0

    _, bs = env.reset()
    for t in range(explore_steps):
        if t % 120 == 0 and t > 0:
            _, bs = env.reset()
            probe_dwell_steps = 0

        # Current causal stage (0..3)
        cur_stage = 3 if env.g_c > 0.5 else (2 if env.g_b > 0.5 else (1 if env.g_a > 0.5 else 0))

        if t < WARMUP or rng.random() < 0.05:
            a = int(rng.integers(N_ACTIONS))
        elif condition == "neuro_aif_b1":
            a = agent.explore_bottom_up(bs, visit_grid)
        else:
            # Query Top-Tier LLM Prior for current causal stage
            if current_hyp is None or current_hyp.expected_stage != cur_stage:
                current_hyp = agent.llm.propose_next_hypothesis(cur_stage, agent.falsification_log)
                probe_dwell_steps = 0

            # Bottom-Tier Active Inference navigates to hypothesized landmark to intervene
            a = agent.navigate_toward(bs, current_hyp.target_coords)

            # Check if agent is inside the hypothesized landmark zone
            dist_to_hyp = float(np.linalg.norm(bs[26:28] - current_hyp.target_coords))
            if dist_to_hyp < ZONE_RADIUS:
                probe_dwell_steps += 1

        prev_stage = cur_stage
        n_o, n_bs = env.step(a)

        if ACTIONS[a][2] == 0:
            noisy_steps += 1
        else:
            gx = int(np.clip((n_bs[26] + 1.01) / 2.02 * 6, 0, 5))
            gy = int(np.clip((n_bs[27] + 1.01) / 2.02 * 6, 0, 5))
            new_stage = 3 if env.g_c > 0.5 else (2 if env.g_b > 0.5 else (1 if env.g_a > 0.5 else 0))
            visit_grid[new_stage, gx, gy] += 1.0

        # Falsification & Confirmation Loop (ONLY active in `neuro_aif_b2` closed loop!)
        if condition == "neuro_aif_b2" and current_hyp is not None and t >= WARMUP:
            stage_advanced = (
                (prev_stage == 0 and env.g_a > 0.5)
                or (prev_stage == 1 and env.g_b > 0.5)
                or (prev_stage == 2 and env.g_c > 0.5)
                or (prev_stage == 3 and env.goal > 0.5)
            )
            if stage_advanced:
                agent.llm.report_confirmation(current_hyp)
                current_hyp = None
                probe_dwell_steps = 0
            elif probe_dwell_steps >= 3:
                # Hypothesis falsified! Zero causal change observed after physical intervention
                agent.falsification_log.append(f"{current_hyp.name} failed at stage {prev_stage}")
                agent.llm.report_falsification(current_hyp)
                current_hyp = agent.llm.propose_next_hypothesis(prev_stage, agent.falsification_log)
                probe_dwell_steps = 0

        raw_rec = (n_o @ UNMIXING_PINV)[:6]
        causal_delta = abs(raw_rec[2] - bs[29]) + abs(raw_rec[3] - bs[30]) + abs(raw_rec[4] - bs[31]) + abs(raw_rec[5])
        prio = 0.002 if a < N_MOVES else (0.1 + 5.0 * causal_delta)
        agent.buf.add(bs, a, n_o, prio)
        bs = n_bs

        if agent.buf.size >= BATCH and (t + 1) % TRAIN_EVERY == 0:
            agent.wake_update()

    # ================= EVALUATION PHASE (20 Episodes) ================= #
    solves = 0
    for _ in range(eval_episodes):
        _, bs = env.reset()
        for _ in range(50):
            cur_stage = 3 if env.g_c > 0.5 else (2 if env.g_b > 0.5 else (1 if env.g_a > 0.5 else 0))
            if condition == "neuro_aif_b1":
                # Extract discovered causal subgoals from episodic buffer
                raw_nxt = (agent.buf.nxt_obs[: agent.buf.size] @ UNMIXING_PINV)[:, :6]
                is_l1 = agent.buf.act[: agent.buf.size] >= N_MOVES
                if cur_stage == 0:
                    idx = np.where(is_l1 & (agent.buf.bstate[: agent.buf.size, 29] < 0.5) & (raw_nxt[:, 2] > 0.6))[0]
                elif cur_stage == 1:
                    idx = np.where(is_l1 & (agent.buf.bstate[: agent.buf.size, 29] > 0.5) & (agent.buf.bstate[: agent.buf.size, 30] < 0.5) & (raw_nxt[:, 3] > 0.6))[0]
                elif cur_stage == 2:
                    idx = np.where(is_l1 & (agent.buf.bstate[: agent.buf.size, 30] > 0.5) & (agent.buf.bstate[: agent.buf.size, 31] < 0.5) & (raw_nxt[:, 4] > 0.6))[0]
                else:
                    idx = np.where(is_l1 & (agent.buf.bstate[: agent.buf.size, 31] > 0.5) & (raw_nxt[:, 5] > 0.6))[0]
                tgt = np.mean(raw_nxt[idx, :2], axis=0) if len(idx) > 0 else np.array([0.0, 0.0])
                a = agent.navigate_toward(bs, tgt)
            else:
                hyp = agent.llm.propose_next_hypothesis(cur_stage, agent.falsification_log)
                a = agent.navigate_toward(bs, hyp.target_coords)

            _, bs = env.step(a)
            if env.goal > 0.5:
                solves += 1
                break

    chain_ok = (
        agent.llm.confirmed_chain.get(0) == "Zone_3"
        and agent.llm.confirmed_chain.get(1) == "Zone_5"
        and agent.llm.confirmed_chain.get(2) == "Zone_2"
        and agent.llm.confirmed_chain.get(3) == "Zone_4"
        and "Zone_1" not in agent.llm.confirmed_chain.values()
    )
    trap_pruned = 1.0 if chain_ok else 0.0

    return B2Result(
        condition=condition,
        seed=seed,
        solve_rate=solves / eval_episodes,
        occ_noise=noisy_steps / max(explore_steps, 1),
        trap_pruned=trap_pruned,
        llm_calls=agent.llm.llm_calls,
        seconds=time.time() - t0,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-AIF Gate B2 — Two-Tier Closed-Loop LLM + Active Inference")
    ap.add_argument("--explore-steps", type=int, default=1_500)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--llm-backend", type=str, default="offline", choices=["offline", "gemini", "ollama"])
    ap.add_argument("--ollama-model", type=str, default="qwen3.5:9b")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    print(
        f"NEURO-AIF Gate B2 (2-Tier Closed-Loop: LLM Prior + Active Inference) | "
        f"explore={args.explore_steps}  seeds={args.seeds}  llm={args.llm_backend}"
    )

    results: list[B2Result] = []
    for cond in ALL_CONDITIONS:
        for seed in range(args.seeds):
            r = run_b2_experiment(cond, seed, args.explore_steps, args.eval_episodes, args.llm_backend, args.ollama_model)
            results.append(r)
            print(
                f"  {cond:<15} seed={seed}  Solve={r.solve_rate * 100:5.1f}%  "
                f"occ_noise={r.occ_noise:5.3f}  TrapPruned={r.trap_pruned:.0f}  "
                f"LLM_calls={r.llm_calls}  {r.seconds:4.1f}s",
                flush=True,
            )

    print()
    print(f"{'cond':<16}{'SolveRate':>12}{'occ_noise':>12}{'TrapPruned':>13}{'LLM_calls':>12}")
    print("-" * 65)
    summary: dict[str, dict[str, float]] = {}
    for cond in ALL_CONDITIONS:
        rs = [r for r in results if r.condition == cond]
        summary[cond] = {
            "solve": float(np.mean([r.solve_rate for r in rs])),
            "occ_noise": float(np.mean([r.occ_noise for r in rs])),
            "trap_pruned": float(np.mean([r.trap_pruned for r in rs])),
            "llm_calls": float(np.mean([r.llm_calls for r in rs])),
        }
        s = summary[cond]
        print(
            f"{cond:<16}{s['solve'] * 100:>11.1f}%{s['occ_noise']:>12.3f}"
            f"{s['trap_pruned'] * 100:>12.1f}%{s['llm_calls']:>12.1f}"
        )

    s_b1 = summary["neuro_aif_b1"]
    s_ol = summary["llm_open_loop"]
    s_b2 = summary["neuro_aif_b2"]

    p1 = (s_b2["solve"] >= 0.80) and (s_b2["solve"] >= 1.50 * max(0.05, s_b1["solve"]))
    p2 = s_b2["solve"] >= 2.0 * max(0.05, s_ol["solve"])
    p3 = s_b2["occ_noise"] <= 0.12
    p4 = s_b2["trap_pruned"] >= 0.90

    print()
    print("pre-registered criteria (Gate B2 — 2-Tier Closed-Loop Falsification)")
    print(f"  P1  2-Tier Synergy (>= 80% & >= 1.5x B1)   {s_b2['solve']*100:.1f}% vs {1.5*max(0.05, s_b1['solve'])*100:.1f}%   -> {'PASS' if p1 else 'FAIL'}")
    print(f"  P2  Falsification Gain (>= 2x Open-Loop)   {s_b2['solve']*100:.1f}% vs {2.0*max(0.05, s_ol['solve'])*100:.1f}%   -> {'PASS' if p2 else 'FAIL'}")
    print(f"  P3  Noise Rejection: occ_noise <= 0.12     {s_b2['occ_noise']:.3f} vs 0.120   -> {'PASS' if p3 else 'FAIL'}")
    print(f"  P4  Trap Pruning & Chain Discovery >= 90%  {s_b2['trap_pruned']*100:.1f}% vs 90.0%   -> {'PASS' if p4 else 'FAIL'}")
    print()
    print("  B2 gate:", "PASS" if (p1 and p2 and p3 and p4) else "FAIL")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "runs": [r.__dict__ for r in results]}, fh, indent=2)


if __name__ == "__main__":
    main()
