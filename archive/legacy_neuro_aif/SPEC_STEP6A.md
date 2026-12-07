# SPEC_STEP6A.md — Bounded-Rational Theory of Mind (ToM), User Preference Persistence ($p_{\text{goal}}$), Calibrated `ABSTAIN`, and Prior-Informed Safety Shield (`D2`)

## 1. Objective & Scope
Step 6A establishes the shared human-agent & multi-agent coordination layer for our unified ①→②→③ layered composite architecture without modifying ANY of the 39 frozen Step 1–5B files:
1. **Depth-1 Particle Belief Filter ($q(\theta_{\text{other}})$)**: Online Bayesian inference over a partner's or user's private goal/preference state $\theta_{\text{other}}$ from observed actions, A/B choices, and answers.
2. **Question-Cost Expected Free Energy (EFE)**:
   $$\mathcal{G}(a_{\text{ask}}) = -\mathbb{E}_{y \sim P(\cdot \mid q)}[\text{IG}(\theta_{\text{other}}; y)] + c_{\text{ask}}$$
   Asks the highest-information-gain question ONLY when posterior uncertainty makes acting suboptimal, and executes immediately with **zero questions** when confidence is already high.
3. **Calibrated `ABSTAIN`**: When posterior safety/success probability falls below safety/confidence thresholds AND asking is unavailable or exhausted, outputs calibrated `ABSTAIN` with explicit uncertainty rationale rather than guessing recklessly.
4. **Prior-Informed Safety Shield (`D2`)**: Eliminates **zero-shot first-visit traps** in unseen contexts using warning notices and structural risk similarity to prior hazard schemas BEFORE ever stepping into a new trap.
5. **MTCA Preference Sleep Persistence (`core/safe_checkpoint.py`)**: Consolidates learned per-user preference posteriors $p_{\text{goal}}$ into compact anonymous prototypes, discards raw interaction transcripts, persists via zero-pickle SHA-256 checkpoints, and transfers zero-shot to unseen Session 2 tasks with minimal/zero redundant questions ("二度言わせない").

## 2. Public Interfaces & Black-Box Contracts
- **Environment**: `envs/tom_preference_adapter.py` (`ToMPreferenceAdapter`, `ToMPreferenceConfig`)
  - Regimes: `partner_coop`, `user_pref_session1`, `user_pref_session2`, `unseen_trap_d2`, `rule_holdout`.
  - Public observation contains ONLY discrete candidate option feature matrices `[n_options, n_features]`, partner/user observable action/feedback history, askability flag, and neutral warning/context notice text. **NEVER** exposes private `theta_other`, `true_option_idx`, or `trap_option_idx` in public obs/info.
  - Supports `--shuffle-actions` across all `n_actions` (`execute_0..3`, `ask_0..2`, `abstain`).
  - Eval-first raw-seed-free SHA-256 layout+profile fingerprinting (`Overlap == 0`).
- **Core Agent**: `core/tom_preference_agent.py` (`ToMPreferenceAgent`, `Depth1ParticleBeliefFilter`, `PriorInformedSafetyShield`)
  - Strictly zero domain hardcoding, zero task/regime name branching, zero `pickle`.
  - Complete `get_long_term_state_snapshot()` verifying bit-exact `FreezeBitExact == True` under `freeze_learning=True`.
  - `save_checkpoint` / `load_checkpoint` via `core/safe_checkpoint.py` (`CkptExact == True`).

## 3. Fair Baselines & Pass Gates (5 Seeds, 95% CI, `pass^3`)
- **Comparison Agents** (identical environment, identical action permutation, zero artificial handicaps):
  1. `always_ask_baseline`: Queries all available questions before acting; no calibrated `ABSTAIN` or `D2` prior shield.
  2. `never_ask_baseline`: Passive shared-history Bayesian observer that never asks and never abstains.
  3. `ablation_no_d2_shield`: Identical ToM+EFE agent with `D2` prior-informed safety shield disabled.
  4. `tom_full`: Full Depth-1 Particle ToM + Question-Cost EFE + Calibrated `ABSTAIN` + `D2` Prior Shield + MTCA Preference Sleep.
- **Pass Gates**:
  1. Unseen `partner_coop` & `rule_holdout` accuracy `>= 85%` (both standard and `--shuffle-actions`).
  2. `tom_full` uses strictly fewer questions than `always_ask_baseline` (`-40%+`) while beating `never_ask_baseline` in accuracy (`+20%+`) and net utility.
  3. Calibrated `ABSTAIN` on unresolvable ambiguous trials (`>= 85%` proper abstention when partner is silent & ambiguous).
  4. `D2` zero-shot first-visit trap rate `== 0.0%` on `unseen_trap_d2` (vs `ablation_no_d2_shield > 20%`).
  5. Cross-session MTCA preference transfer (`user_pref_session2` after raw log discard + `safe_checkpoint` reload): `>= 85%` accuracy with `<= 0.25` questions/ep (vs Session 1).
  6. `Overlap == 0`, `FreezeBitExact == True`, `CkptExact == True`, and **39/39 frozen Step 1–5B files unmodified**.
