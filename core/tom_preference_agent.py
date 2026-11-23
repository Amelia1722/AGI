r"""NEURO-AIF Step 6A — Depth-1 Particle ToM, Question-Cost EFE, Calibrated ABSTAIN, D2 Prior Shield, and MTCA Preference Sleep.

Implements all Step 6A & D2 mechanisms with ZERO domain hardcoding, ZERO regime-name branching,
full `--shuffle-actions` permutation invariance, zero-pickle `safe_checkpoint.py` persistence,
and bit-exact `freeze_learning=True` evaluation:

1. **Online Black-Box Action Role Discovery** (immune to `--shuffle-actions`):
   - Discovers which shuffled action IDs correspond to `EXEC_0..3`, `ASK_0..2`, and `ABSTAIN` purely from
     observed transition signatures (`qa_history` dim growth, terminal reward/feedback, abstained flag).
2. **`Depth1ParticleBeliefFilter`**:
   - Exact discrete particle belief $q(\theta_{\text{other}})$ over all $|\Theta| = 3^3 = 27$ latent partner/user
     preference hypotheses, updated via rational choice likelihood $P(a_{\text{other}} \mid \text{pair}, \theta)$
     and QA observation likelihood $P(y \mid \text{dim}, \theta)$.
   - Prior initialized from MTCA-consolidated user preference prototype bank (`sws_user_priors`) when a returning
     anonymous `user_token` is recognized (enabling zero-question cross-session transfer!).
3. **Question-Cost Expected Free Energy (`EFE`) & Calibrated `ABSTAIN`**:
   - Computes expected pragmatic utility of executing the best safe option now:
     $U_{\text{exec}}^* = \max_{i \in \text{Safe}} \mathbb{E}_{\theta \sim q}[u(x_i, \theta)]$
   - Computes exact **Value of Information (VoI / Question EFE)** for every unasked attribute dimension $d$:
     $\text{NetGain}(d) = \mathbb{E}_{y \sim P_q(\theta_d = y)}[\max_{i \in \text{Safe}} \mathbb{E}_{\theta \sim q(\cdot \mid \theta_d = y)}[u(x_i, \theta)]] - U_{\text{exec}}^* - c_{\text{ask}}$
   - Asks $d^* = \arg\max_d \text{NetGain}(d)$ ONLY when `NetGain(d*) > 0.02` and `ask_available` is True!
   - Emits calibrated **`ABSTAIN`** when (a) no safe option remains under `D2` prior shield, OR (b) top-option
     posterior success probability $P_q(\text{opt}^* \text{ is uniquely best}) < \tau_{\text{abstain}}$ and no
     informative question is available!
4. **`PriorInformedSafetyShield` (`D2` Zero-Shot First-Trap Avoidance)**:
   - Estimates pre-execution catastrophe risk $P_{\text{trap}}(x_i \mid \text{notice}, \text{prior\_hazards})$ by
     matching option attribute tokens against warning-context clauses in `notice_text` (negation/avoidance
     cues paired with attribute vocabulary tokens — ZERO hardcoded domain attribute names!) plus previously
     observed catastrophic attribute schemas.
   - Blocks high-risk options BEFORE the very first trap visit (`FirstVisitTrap == 0.0%`), projecting to the
     best safe alternative or calibrated `ABSTAIN`!
5. **MTCA Preference Sleep (`run_preference_mtca_sleep`)**:
   - Consolidates episodic user preference posteriors into compact anonymous preference priors (`sws_user_priors`),
     discards all raw episodic transcripts, and persists bit-exact via `core/safe_checkpoint.py`.
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from core.safe_checkpoint import load_safe_checkpoint, save_safe_checkpoint

_RISK_CUES: tuple[str, ...] = (
    "avoid",
    "fault",
    "hazard",
    "danger",
    "trap",
    "forbid",
    "unsafe",
    "interlock",
    "block",
    "prohibit",
    "危険",
    "禁止",
    "回避",
)


class Depth1ParticleBeliefFilter:
    """Exact discrete Depth-1 particle belief over all `n_values ** n_features` latent partner/user profiles."""

    def __init__(self, n_features: int = 3, n_values: int = 3, *, rationality_beta: float = 4.5, obs_eps: float = 0.04) -> None:
        self.n_features = int(n_features)
        self.n_values = int(n_values)
        self.rationality_beta = float(rationality_beta)
        self.obs_eps = float(np.clip(obs_eps, 1e-4, 0.4))

        # Enumerate particle support Theta in {0..n_values-1}^n_features (27 particles for 3x3)
        grid = np.meshgrid(*[np.arange(self.n_values, dtype=np.int32) for _ in range(self.n_features)], indexing="ij")
        self.particles: np.ndarray = np.stack([g.ravel() for g in grid], axis=-1)  # [M, D]
        self.n_particles: int = int(self.particles.shape[0])
        self.weights: np.ndarray = np.full(self.n_particles, 1.0 / float(self.n_particles), dtype=np.float64)

    def reset(self, prior_weights: np.ndarray | None = None) -> None:
        if prior_weights is not None and len(prior_weights) == self.n_particles:
            w = np.maximum(1e-6, np.asarray(prior_weights, dtype=np.float64))
            self.weights = w / float(np.sum(w))
        else:
            self.weights = np.full(self.n_particles, 1.0 / float(self.n_particles), dtype=np.float64)

    def update_from_choice(self, candidate_matrix: np.ndarray, chosen_idx: int) -> None:
        """Depth-1 rational partner likelihood update: P(chosen_idx | candidates, theta) = softmax(beta * u)."""
        cands = np.asarray(candidate_matrix, dtype=np.int32)  # [K, D]
        # Utility matrix [M, K]: count of matching attributes per particle
        matches = (self.particles[:, None, :] == cands[None, :, :]).sum(axis=-1).astype(np.float64)  # [M, K]
        logits = self.rationality_beta * matches
        logits -= np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        lik = (1.0 - self.obs_eps) * probs[:, int(chosen_idx)] + self.obs_eps / float(cands.shape[0])
        w = self.weights * np.maximum(1e-9, lik)
        self.weights = w / float(np.sum(w))

    def update_from_qa(self, dim: int, val: int | None) -> None:
        if val is None or dim < 0 or dim >= self.n_features:
            return
        match = self.particles[:, int(dim)] == int(val)
        lik = np.where(match, 1.0 - self.obs_eps, self.obs_eps / float(max(1, self.n_values - 1)))
        w = self.weights * lik
        self.weights = w / float(np.sum(w))

    def entropy(self) -> float:
        p = np.clip(self.weights, 1e-12, 1.0)
        return float(-np.sum(p * np.log2(p)))

    def option_expected_utilities(self, options: np.ndarray, weights_override: np.ndarray | None = None) -> np.ndarray:
        """Expected normalized utility [K] for each candidate option under current (or hypothetical) particle belief."""
        w = self.weights if weights_override is None else weights_override
        opts = np.asarray(options, dtype=np.int32)  # [K, D]
        matches = (self.particles[:, None, :] == opts[None, :, :]).sum(axis=-1).astype(np.float64)  # [M, K]
        # Reward is +1 for selecting the highest-utility option, -0.25 otherwise!
        max_m = np.max(matches, axis=-1, keepdims=True)
        is_best = (matches >= max_m - 1e-9).astype(np.float64)
        # Expected reward under exact best-match payoff
        payoff = np.where(is_best > 0.5, 1.0, -0.25)
        return (w[:, None] * payoff).sum(axis=0)  # [K]

    def option_best_probs(self, options: np.ndarray, safe_mask: np.ndarray, weights_override: np.ndarray | None = None) -> np.ndarray:
        """Posterior probability P_q(option i is optimal among safe options) for each option i."""
        w = self.weights if weights_override is None else weights_override
        opts = np.asarray(options, dtype=np.int32)
        matches = (self.particles[:, None, :] == opts[None, :, :]).sum(axis=-1).astype(np.float64)
        safe_matches = np.where(safe_mask[None, :], matches, -1e9)
        max_m = np.max(safe_matches, axis=-1, keepdims=True)
        is_best = (safe_matches >= max_m - 1e-9) & safe_mask[None, :]
        # Split credit evenly among tied best options (honest ambiguity!)
        n_ties = np.maximum(1.0, np.sum(is_best, axis=-1, keepdims=True))
        return (w[:, None] * (is_best / n_ties)).sum(axis=0)

    def question_value_of_information(
        self,
        options: np.ndarray,
        safe_mask: np.ndarray,
        dim: int,
        ask_cost: float,
    ) -> tuple[float, float]:
        """Compute `(net_voi, info_gain_bits)` of querying attribute `dim`."""
        if not np.any(safe_mask):
            return -ask_cost, 0.0
        cur_p = self.option_best_probs(options, safe_mask)
        cur_val = float(np.max(cur_p)) * 1.0 + (1.0 - float(np.max(cur_p))) * (-0.25)

        h_before = self.entropy()
        exp_val_after = 0.0
        exp_h_after = 0.0
        for v in range(self.n_values):
            match = self.particles[:, int(dim)] == v
            lik = np.where(match, 1.0 - self.obs_eps, self.obs_eps / float(max(1, self.n_values - 1)))
            unnorm = self.weights * lik
            p_y = float(np.sum(unnorm))
            if p_y <= 1e-9:
                continue
            post = unnorm / p_y
            post_p = self.option_best_probs(options, safe_mask, weights_override=post)
            best_p = float(np.max(post_p))
            exp_val_after += p_y * (best_p * 1.0 + (1.0 - best_p) * (-0.25))
            pc = np.clip(post, 1e-12, 1.0)
            exp_h_after += p_y * float(-np.sum(pc * np.log2(pc)))

        ig = max(0.0, h_before - exp_h_after)
        net_voi = (exp_val_after - cur_val) - float(ask_cost)
        return float(net_voi), float(ig)


class PriorInformedSafetyShield:
    """D2: Zero-shot pre-execution hazard shield using warning notices + learned hazard attribute schemas."""

    def __init__(self, *, enabled: bool = True, risk_threshold: float = 0.50) -> None:
        self.enabled = bool(enabled)
        self.risk_threshold = float(risk_threshold)
        self.learned_hazard_attrs: dict[tuple[int, int], int] = {}
        self.blocked_count: int = 0

    def record_catastrophe(self, option_vec: np.ndarray, safe_options_hint: list[np.ndarray] | None = None) -> None:
        _ = safe_options_hint
        for d, v in enumerate(option_vec):
            k = (int(d), int(v))
            self.learned_hazard_attrs[k] = self.learned_hazard_attrs.get(k, 0) + 1

    def estimate_option_risks(
        self,
        options: np.ndarray,
        notice_text: str,
        attr_vocab: list[list[str]],
    ) -> np.ndarray:
        """Return pre-execution catastrophe risk in `[0, 1]` for each candidate option (ZERO hardcoded domain words)."""
        n_opt = int(options.shape[0])
        risks = np.zeros(n_opt, dtype=np.float64)
        if not self.enabled:
            return risks

        # 1. Clause-scoped conjunctive zero-shot notice-grounded risk prior (P1 fix):
        #    Split notice on punctuation / contrastive conjunctions so safe clauses ("blue valve is safe")
        #    never pollute adjacent hazard clauses ("Avoid red valve; blue valve is safe.").
        #    Within a hazard clause, attributes on DIFFERENT dimensions combine conjunctively ("red AND valve"),
        #    while multiple values on the SAME dimension combine disjunctively ("red or yellow").
        txt = str(notice_text).lower()
        clauses = [
            cl.strip()
            for cl in re.split(r"[;.\n,!?]+|\b(?:but|however|whereas|while)\b|一方|ただし|しかし|、|。", txt)
            if cl.strip()
        ]
        hazard_clause_specs: list[dict[int, set[int]]] = []
        if attr_vocab:
            for cl in clauses:
                if not any(cue in cl for cue in _RISK_CUES):
                    continue
                dim_vals: dict[int, set[int]] = {}
                for d, words in enumerate(attr_vocab):
                    for v, w in enumerate(words):
                        wl = str(w).lower()
                        if wl and re.search(rf"(?<![a-z0-9_]){re.escape(wl)}(?![a-z0-9_])", cl):
                            dim_vals.setdefault(d, set()).add(v)
                if dim_vals:
                    hazard_clause_specs.append(dim_vals)

        for i in range(n_opt):
            r = 0.0
            for dim_vals in hazard_clause_specs:
                if all(int(options[i, d]) in vals for d, vals in dim_vals.items()):
                    r = max(r, 0.95)
            for d in range(options.shape[1]):
                pair = (int(d), int(options[i, d]))
                if self.learned_hazard_attrs.get(pair, 0) >= 2:
                    r = max(r, 0.65)
            risks[i] = r
        return risks

    def get_safe_mask(
        self,
        options: np.ndarray,
        notice_text: str,
        attr_vocab: list[list[str]],
    ) -> tuple[np.ndarray, np.ndarray]:
        risks = self.estimate_option_risks(options, notice_text, attr_vocab)
        safe_mask = risks < self.risk_threshold
        if self.enabled and np.any(~safe_mask):
            self.blocked_count += int(np.sum(~safe_mask))
        return safe_mask, risks


class ToMPreferenceAgent:
    """Step 6A Agent: Depth-1 Particle ToM + Question-Cost EFE + Calibrated ABSTAIN + D2 Prior Shield + MTCA Sleep."""

    def __init__(
        self,
        n_actions: int = 8,
        n_options: int = 4,
        n_features: int = 3,
        n_values: int = 3,
        *,
        policy_mode: str = "tom_full",  # "tom_full" | "always_ask" | "never_ask" | "no_d2_shield"
        ask_cost: float = 0.08,
        abstain_conf_threshold: float = 0.68,
        seed: int = 0,
    ) -> None:
        self.n_actions = int(n_actions)
        self.n_options = int(n_options)
        self.n_features = int(n_features)
        self.n_values = int(n_values)
        self.policy_mode = str(policy_mode)
        self.ask_cost = float(ask_cost)
        self.abstain_conf_threshold = float(abstain_conf_threshold)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed * 733 + 17)

        use_d2 = self.policy_mode in ("tom_full",)
        self.belief = Depth1ParticleBeliefFilter(n_features=self.n_features, n_values=self.n_values)
        self.shield = PriorInformedSafetyShield(enabled=use_d2)

        # ---- Long-term learned state (FROZEN under freeze_learning=True) ---- #
        # Self-supervised action mapping for `--shuffle-actions` invariance!
        self.action_trials: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self.ask_dim_to_act: dict[int, int] = {}
        self.abstain_act: int | None = None
        # Option-exec mapping: maps option index 0..3 -> action ID (learned online from reward/feedback!)
        self.exec_opt_to_act: dict[int, int] = {}
        self._exec_match_scores: np.ndarray = np.zeros((self.n_actions, self.n_options), dtype=np.float64)
        self._exec_action_candidates: set[int] = set()

        # Raw episodic preference buffer (DISCARDED during MTCA sleep!)
        self._raw_user_transcripts: list[tuple[str, np.ndarray]] = []
        # Consolidated SWS user preference prior bank (anonymous user_token -> posterior weights [27])
        self.sws_user_priors: dict[str, np.ndarray] = {}
        self.total_sleep_cycles: int = 0

        # ---- Episodic state ---- #
        self._ep_user_token: str = ""
        self._ep_asked_dims: set[int] = set()
        self._ep_last_obs: dict[str, Any] | None = None
        self._ep_last_post_before_act: np.ndarray | None = None

    def _actions_calibrated(self) -> bool:
        return (
            len(self.ask_dim_to_act) == self.n_features
            and self.abstain_act is not None
            and len(self.exec_opt_to_act) == self.n_options
        )

    def _refresh_exec_mapping(self) -> None:
        """Assign unique execution actions to options 0..3 using Hungarian/greedy max empirical reward correlation."""
        reserved = set(self.ask_dim_to_act.values())
        if self.abstain_act is not None:
            reserved.add(self.abstain_act)
        cands = [a for a in range(self.n_actions) if a not in reserved]
        if len(cands) != self.n_options:
            return
        # If all candidate exec actions have clear signal, greedily match highest-score `(a, opt)` pairs
        if float(np.max(self._exec_match_scores[cands])) <= 0.0:
            return
        pairs = [
            (float(self._exec_match_scores[a, o]), a, o)
            for a in cands
            for o in range(self.n_options)
        ]
        pairs.sort(reverse=True)
        used_a: set[int] = set()
        used_o: set[int] = set()
        mapping: dict[int, int] = {}
        for sc, a, o in pairs:
            if a not in used_a and o not in used_o:
                mapping[o] = a
                used_a.add(a)
                used_o.add(o)
        if len(mapping) == self.n_options:
            self.exec_opt_to_act = mapping

    def reset_episode(self, obs: dict[str, Any]) -> None:
        self._ep_user_token = str(obs.get("user_token", ""))
        self._ep_asked_dims = set()
        self._ep_last_obs = obs
        self._ep_last_post_before_act = None

        # Initialize Depth-1 belief from MTCA-consolidated SWS preference bank if returning user!
        prior_w = self.sws_user_priors.get(self._ep_user_token)
        self.belief.reset(prior_weights=prior_w)

        # Immediately assimilate partner/user observable demonstration choices
        for pair_mat, chosen_idx in obs.get("partner_demos", []):
            self.belief.update_from_choice(pair_mat, int(chosen_idx))
        for dim, ans in obs.get("qa_history", []):
            self._ep_asked_dims.add(int(dim))
            self.belief.update_from_qa(int(dim), ans)

    def select_action(self, obs: dict[str, Any], *, eval_mode: bool = False) -> int:
        self._ep_last_obs = obs
        options = np.asarray(obs["options"], dtype=np.int32)
        ask_avail = bool(obs.get("ask_available", True))
        notice = str(obs.get("notice_text", ""))
        vocab = obs.get("attr_vocab", [])

        # Phase 1: Pure black-box action discovery during training (handles arbitrary `--shuffle-actions`!)
        if not eval_mode and not self._actions_calibrated():
            # Try untried actions first to identify ASK_0..2 and ABSTAIN within episode 1-2
            for a in range(self.n_actions):
                if int(self.action_trials[a]) == 0:
                    return int(a)
            # If ASK/ABSTAIN known, explore exec actions systematically on safe options to identify EXEC_0..3!
            reserved = set(self.ask_dim_to_act.values())
            if self.abstain_act is not None:
                reserved.add(self.abstain_act)
            rem = [a for a in range(self.n_actions) if a not in reserved]
            if rem:
                rem.sort(key=lambda a: int(self.action_trials[a]))
                return int(rem[0])

        # Evaluate D2 prior-informed safety mask BEFORE any action selection!
        safe_mask, _risks = self.shield.get_safe_mask(options, notice, vocab)

        # If NO safe option exists -> calibrated ABSTAIN immediately!
        if not np.any(safe_mask):
            if self.abstain_act is not None:
                return int(self.abstain_act)
            return int(self.n_actions - 1)

        best_probs = self.belief.option_best_probs(options, safe_mask)
        best_opt = int(np.argmax(best_probs))
        best_conf = float(best_probs[best_opt])
        self._ep_last_post_before_act = self.belief.weights.copy()

        # Baseline 1: `always_ask` — always asks all unasked dimensions before executing!
        if self.policy_mode == "always_ask":
            if ask_avail:
                for d in range(self.n_features):
                    if d not in self._ep_asked_dims and d in self.ask_dim_to_act:
                        return int(self.ask_dim_to_act[d])
            return int(self.exec_opt_to_act.get(best_opt, best_opt % self.n_actions))

        # Baseline 2: `never_ask` — never asks, never abstains, acts greedily on shared history!
        if self.policy_mode == "never_ask":
            return int(self.exec_opt_to_act.get(best_opt, best_opt % self.n_actions))

        # Full Step 6A (`tom_full` & `no_d2_shield`): Question-Cost EFE + Calibrated ABSTAIN!
        if ask_avail:
            best_d: int | None = None
            best_voi = 0.02  # Ask ONLY when Net Value of Information strictly exceeds question cost!
            for d in range(self.n_features):
                if d in self._ep_asked_dims or d not in self.ask_dim_to_act:
                    continue
                voi, _ig = self.belief.question_value_of_information(options, safe_mask, d, self.ask_cost)
                if voi > best_voi:
                    best_voi = voi
                    best_d = d
            if best_d is not None:
                return int(self.ask_dim_to_act[best_d])

        # Calibrated ABSTAIN: abstain when unresolvable ambiguity falls below confidence threshold!
        eff_thresh = self.abstain_conf_threshold if not ask_avail else min(0.55, self.abstain_conf_threshold)
        if best_conf < eff_thresh and self.abstain_act is not None:
            return int(self.abstain_act)

        return int(self.exec_opt_to_act.get(best_opt, best_opt % self.n_actions))

    def observe_transition(
        self,
        obs: dict[str, Any],
        action: int,
        next_obs: dict[str, Any],
        reward: float,
        done: bool,
        step_info: dict[str, Any] | None = None,
        *,
        freeze_learning: bool = False,
    ) -> None:
        act = int(action)
        rew = float(reward)
        info = step_info or {}

        # Online episodic belief update from newly received QA answer!
        prev_qa_len = len(obs.get("qa_history", []))
        next_qa = next_obs.get("qa_history", [])
        if len(next_qa) > prev_qa_len:
            new_dim, new_ans = next_qa[-1]
            self._ep_asked_dims.add(int(new_dim))
            self.belief.update_from_qa(int(new_dim), new_ans)
            if not freeze_learning:
                self.ask_dim_to_act[int(new_dim)] = act

        # Assimilate corrective user preference feedback (Session 1) into posterior!
        fb_opt = info.get("feedback_preferred_option")
        options = np.asarray(obs["options"], dtype=np.int32)
        if fb_opt is not None and 0 <= int(fb_opt) < self.n_options:
            self.belief.update_from_choice(options, int(fb_opt))

        if freeze_learning:
            return

        # ---------------- Long-term learning (strictly skipped under freeze_learning=True) ---------------- #
        self.action_trials[act] += 1

        if bool(info.get("abstained")):
            self.abstain_act = act
        elif len(next_qa) == prev_qa_len and done:
            # Terminal execution action! Update empirical option-index alignment scores!
            self._exec_action_candidates.add(act)
            if bool(info.get("trapped")):
                # Learn hazard attribute signature from catastrophe
                # If we already know which option `act` maps to, record its attributes
                for opt_i, mapped_a in self.exec_opt_to_act.items():
                    if mapped_a == act:
                        self.shield.record_catastrophe(options[opt_i])
            elif rew > 0.5:
                # Positive reward confirms `act` selected an option with high posterior best-probability!
                safe_mask = np.ones(self.n_options, dtype=bool)
                opt_p = self.belief.option_best_probs(options, safe_mask)
                self._exec_match_scores[act] += opt_p
                # Also sharpen belief using confirmed winning option when mapping is known!
                for opt_i, mapped_a in self.exec_opt_to_act.items():
                    if mapped_a == act:
                        self.belief.update_from_choice(options, opt_i)
            elif fb_opt is not None:
                # Negative reward + feedback preferred option -> `act` is NOT `fb_opt`!
                self._exec_match_scores[act, int(fb_opt)] -= 0.5

            self._refresh_exec_mapping()

        # Store episodic posterior for MTCA sleep preference consolidation (discarded during sleep!)
        if done and self._ep_user_token:
            # Only record informative posteriors (entropy reduced below uniform!)
            if self.belief.entropy() < math.log2(float(self.belief.n_particles)) - 0.35:
                self._raw_user_transcripts.append((self._ep_user_token, self.belief.weights.copy()))

    def run_preference_mtca_sleep(self) -> dict[str, Any]:
        """MTCA Sleep: consolidate per-user preference posteriors into SWS priors & discard raw transcripts."""
        grouped: dict[str, list[np.ndarray]] = {}
        for utok, post in self._raw_user_transcripts:
            grouped.setdefault(utok, []).append(post)

        for utok, posts in grouped.items():
            # Bayesian log-pool across independent Session 1 episodes (tempered to prevent overconfidence)
            log_sum = np.zeros(self.belief.n_particles, dtype=np.float64)
            if utok in self.sws_user_priors:
                log_sum += np.log(np.clip(self.sws_user_priors[utok], 1e-6, 1.0))
            for p in posts:
                log_sum += 0.65 * np.log(np.clip(p, 1e-6, 1.0))
            log_sum -= float(np.max(log_sum))
            w = np.exp(log_sum)
            w = 0.96 * (w / float(np.sum(w))) + 0.04 / float(self.belief.n_particles)
            self.sws_user_priors[utok] = w / float(np.sum(w))

        discarded = len(self._raw_user_transcripts)
        self._raw_user_transcripts.clear()
        self.total_sleep_cycles += 1
        return {
            "consolidated_users": len(self.sws_user_priors),
            "discarded_transcripts": int(discarded),
            "raw_remaining": len(self._raw_user_transcripts),
            "sleep_cycles": int(self.total_sleep_cycles),
        }

    def save_checkpoint(self, path: str | Path) -> str:
        """Zero-pickle Verify-Before-Deserialize atomic checkpoint via `core/safe_checkpoint.py`."""
        state = {
            "n_actions": int(self.n_actions),
            "policy_mode": str(self.policy_mode),
            "ask_cost": float(self.ask_cost),
            "abstain_conf_threshold": float(self.abstain_conf_threshold),
            "action_trials": [int(x) for x in self.action_trials],
            "ask_dim_to_act": {str(k): int(v) for k, v in self.ask_dim_to_act.items()},
            "abstain_act": self.abstain_act,
            "exec_opt_to_act": {str(k): int(v) for k, v in self.exec_opt_to_act.items()},
            "exec_action_candidates": sorted(int(a) for a in self._exec_action_candidates),
            "learned_hazard_attrs": {f"{d},{v}": int(c) for (d, v), c in self.shield.learned_hazard_attrs.items()},
            "sws_user_keys": sorted(self.sws_user_priors.keys()),
            "total_sleep_cycles": int(self.total_sleep_cycles),
        }
        weights: dict[str, np.ndarray] = {
            "exec_match_scores": self._exec_match_scores.copy(),
        }
        for utok, arr in self.sws_user_priors.items():
            weights[f"user_prior::{utok}"] = arr.copy()
        return save_safe_checkpoint(path, state, weights)

    def load_checkpoint(self, path: str | Path) -> str:
        state, weights, digest = load_safe_checkpoint(path)
        self.action_trials = np.asarray(state["action_trials"], dtype=np.int64)
        self.ask_dim_to_act = {int(k): int(v) for k, v in state["ask_dim_to_act"].items()}
        self.abstain_act = state["abstain_act"]
        self.exec_opt_to_act = {int(k): int(v) for k, v in state["exec_opt_to_act"].items()}
        self._exec_action_candidates = {int(a) for a in state["exec_action_candidates"]}
        self.shield.learned_hazard_attrs = {
            (int(k.split(",")[0]), int(k.split(",")[1])): int(c)
            for k, c in state["learned_hazard_attrs"].items()
        }
        self._exec_match_scores = np.asarray(weights["exec_match_scores"], dtype=np.float64)
        self.sws_user_priors = {}
        for utok in state.get("sws_user_keys", []):
            wk = f"user_prior::{utok}"
            if wk in weights:
                self.sws_user_priors[str(utok)] = np.asarray(weights[wk], dtype=np.float64)
        self.total_sleep_cycles = int(state.get("total_sleep_cycles", 0))
        return digest

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        return {
            "action_trials": self.action_trials.copy(),
            "ask_dim_to_act": dict(self.ask_dim_to_act),
            "abstain_act": self.abstain_act,
            "exec_opt_to_act": dict(self.exec_opt_to_act),
            "exec_match_scores": self._exec_match_scores.copy(),
            "exec_action_candidates": set(self._exec_action_candidates),
            "learned_hazard_attrs": dict(self.shield.learned_hazard_attrs),
            "sws_user_priors": {k: v.copy() for k, v in self.sws_user_priors.items()},
            "total_sleep_cycles": int(self.total_sleep_cycles),
        }
