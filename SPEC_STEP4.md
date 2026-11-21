# SPEC_STEP4.md — Step 4A: CLIO-LLM Semantic Prior Injection, Closed-Loop Bayesian Falsification & Audit Benchmark

## 1. Objective & Architectural Role
Step 4A integrates natural-language semantic priors from a local lightweight LLM (`qwen3.5:4b` via Ollama) into the unified NEURO-AIF Active Inference architecture (`FactorBelief` / `OperatorSchema` / single-objective EFE) without allowing the LLM to directly output raw action IDs or override physical reality.

Core principles:
1. **Soft Bayesian Prior Only (No Raw Action Control)**: The LLM maps natural-language hints and candidate descriptions solely into bounded soft `Beta(alpha_0, beta_0)` hypothesis priors over interactable semantic candidates — never raw action IDs (`action_id`, `raw_action`).
2. **Closed-Loop Physical Falsification**: Every physical trial updates candidate posteriors via exact Beta-Bernoulli evidence accumulation. True hints accelerate first solve (`FirstSolveSteps` / `FirstSolveEp`); false/decoy hints are automatically falsified within **1–2 failed physical trials** (`FalsificationRate >= 90%`) and fall back to epistemic exploration with non-degraded `EvalSolve`.
3. **Strict No-Cheat & Action-Permutation Invariance**: Agents observe only black-box numeric observations and public text (`hint_text`, `candidate_descriptions`), learn movement/activation operators purely from transitions, remain fully invariant to `--shuffle-actions` (`_action_perm`), and freeze all long-term learned state during evaluation (`freeze_learning=True`).

---

## 2. Module Interface Contracts

### 2.1 Black-Box Semantic-Hint Environment (`envs/semantic_hint_adapter.py`)
- **`HINT_MODES`**: `('true', 'false', 'none')`.
- **`SemanticHintConfig`**: dataclass configuring `hint_mode`, `shuffle_actions=False`, `seed=0`, `n_candidates=6` (`>= 3`), and `max_steps=80`.
- **`SemanticHintAdapter`**:
  - `obs_shape: tuple[int, ...] = (4 + 4 * n_candidates,)`, `n_actions: int = 6` (4 spatial moves + 1 physical activation + 1 exogenous noisy-sensor distractor), permuted transparently through `_action_perm` when `shuffle_actions=True`.
  - `reset(seed=None, goal_instruction=None) -> (obs: float32[obs_dim], public_info: dict)`:
    - Deterministic strictly from episode `seed` (independent of `_action_perm` so aligned `(unshuffled, shuffled)` rollouts produce bit-identical observations and public info).
    - `public_info` exposes **only** `{"hint_text", "candidate_descriptions", "n_candidates", "step"}`.
    - `hint_text == ""` when `hint_mode == "none"`; otherwise a natural-language hint referencing `true_idx` (`'true'`) or `decoy_idx != true_idx` (`'false'`) using unique multi-attribute object descriptions (zero anonymous `Sym_1/Sym_2` tokens, zero raw action IDs).
  - `step(action: int) -> (obs, reward: float, done: bool, public_info: dict)`:
    - Executes `raw_action = _action_perm[action]` and returns strictly public black-box feedback (zero oracle fields).
  - **Audit-Only Isolation**:
    - `get_layout_fingerprint_for_audit() -> str`: 64-char lowercase SHA-256 hex digest of full episode layout (`hint_mode`, stations, spawn, `true_idx`, `decoy_idx`, descriptions, hint text).
    - `get_audit_info() -> dict`: audit-only metadata (`hint_mode`, `true_candidate_idx`, `decoy_candidate_idx`, `layout_fingerprint`, `action_perm`, `agent_pos`, `steps`, `seed`). Never passed to agents.
- **`sample_disjoint_eval_seeds_step4a(adapter, n_eval, n_train, eval_start_seed=50000, train_start_seed=1000) -> (train_seeds, eval_seeds, eval_fps, overlap)`**:
  - Eval-first SHA-256 layout partitioning guaranteeing `Overlap == 0` between held-out evaluation layouts and training layouts.

### 2.2 CLIO-LLM Semantic Prior & Causal EFE Agent (`core/clio_llm_prior.py`)
- **`PriorConfig`**: dataclass with defaults:
  - `model = "qwen3.5:4b"`, `ollama_url = "http://127.0.0.1:11434/api/generate"`, `timeout_sec = 20.0`, `keep_alive = "5m"`, `offline_only = False`, `use_llm = True`, `allow_offline_fallback = True`
  - Soft Beta bounds: `base_alpha = 1.0`, `base_beta = 1.0`, `alpha_min = 0.5`, `alpha_max = 2.5`, `beta_min = 1.0`, `beta_max = 2.5`, `offline_boost_alpha = 1.8`
  - Falsification & EFE weights: `reject_posterior_threshold = 0.48`, `pragmatic_weight = 1.0`, `epistemic_weight = 0.25`.
- **`CandidatePrior`**: dataclass storing `(candidate_id, alpha_0, beta_0, n_succ, n_fail, prior_boosted, falsified)` with read-only properties `posterior_mean`, `posterior_var`, `posterior_std`. Strictly omits `action_id`, `raw_action`, and `action`.
- **`parse_llm_prior_json(raw_text, n_candidates, cfg=None) -> dict[int, CandidatePrior]`**:
  - Parses plain or markdown-fenced JSON without ever raising exceptions.
  - Drops out-of-range/non-integer `candidate_id`, non-finite (`NaN`/`Inf`) parameters, and forbidden action keys; clamps finite `(alpha_0, beta_0)` into `[alpha_min, alpha_max] x [beta_min, beta_max]` (strictly within `[0.1, 6.0]`).
- **`CLIOLanguagePrior`**:
  - `propose_priors(hint_text, candidate_descriptions, mode='clio_llm') -> dict[int, CandidatePrior]`
  - `update(candidate_id, success) -> CandidatePrior` and `update_from_trial(candidate_id, succeeded, freeze_learning=False) -> CandidatePrior`
  - `get_posterior_mean(candidate_id)`, `get_posterior_var(candidate_id)`, `is_falsified(candidate_id)`
  - `score_candidate_efe(candidate_id)`, `score_candidates_efe()`
  - `unload_ollama_model(model=None) -> bool` (explicit `keep_alive=0` VRAM release).
- **`Step4AEFEAgent`**:
  - Integrates unified `FactorBelief` and `OperatorSchema` contracts from `neuro_aif_general_planner.py`.
  - Methods: `reset_episode(obs, info, freeze_learning=False)`, `select_action(obs, eval_mode=False)`, `observe_transition(obs, action, next_obs, reward, done, step_info=None, freeze_learning=False)`, `get_long_term_state_snapshot()`.
  - Induces movement, physical activation, and CIB exogenous-noise operators solely from black-box transitions (zero hardcoded action IDs).
  - Under `freeze_learning=True`, skips all updates to long-term operator tables/schemas (`snap_after_eval == snap_before_eval` bit-identically) while continuing closed-loop episodic Bayesian belief updating within each episode.

### 2.3 Falsification Audit Benchmark (`step4a_llm_falsification_benchmark.py`)
- Exposes `run_step4a_benchmark(...)` and CLI flags `--model` (default `qwen3.5:4b`), `--seeds`, `--shuffle-actions`, `--offline-only`, `--keep-alive`, `--train-eps`, `--eval-eps`, `--max-steps`.
- Compares `no_prior` vs `clio_llm` under identical budgets and disjoint splits (`Overlap == 0`) across `'true'`, `'false'`, and `'none'` modes, reporting `FirstSolveEp`, `FirstSolveSteps`, `FalsificationRate`, `EvalSolve`, and peak VRAM.

---

## 3. Ollama `qwen3.5:4b` Structured JSON Schema & Offline Fallback

### 3.1 Structured JSON Schema (`format` constraint on `/api/generate`)
```json
{
  "type": "object",
  "properties": {
    "candidates": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "candidate_id": { "type": "integer" },
          "alpha_0": { "type": "number" },
          "beta_0": { "type": "number" }
        },
        "required": ["candidate_id", "alpha_0", "beta_0"]
      }
    }
  },
  "required": ["candidates"]
}
```
Requests use `stream=False`, `think=False`, `temperature=0.0`, and `keep_alive=cfg.keep_alive`. Any extra keys emitted by an LLM (e.g., `action_id`, `raw_action`) are discarded by `parse_llm_prior_json`.

### 3.2 Deterministic Offline Semantic Fallback
When `--offline-only` (`offline_only=True`) is enabled or the local Ollama server is unreachable / returns malformed or empty JSON (with `allow_offline_fallback=True`), `CLIOLanguagePrior` deterministically falls back to an IDF-weighted content-token and bigram overlap matcher between `hint_text` and `candidate_descriptions`. If a unique top semantic match exists, it assigns soft prior `(alpha_0=1.8, beta_0=1.0)` to that candidate and neutral `(1.0, 1.0)` to all others — requiring zero network I/O and zero GPU VRAM.

---

## 4. Beta-Bernoulli Bayesian Falsification & Single-Objective EFE

For candidate $c$ with bounded prior $(\alpha_0, \beta_0) \in [0.5, 2.5] \times [1.0, 2.5]$ and physical trial counts $(n_{\text{succ}}, n_{\text{fail}})$:

$$\text{posterior\_mean}(c) = \frac{\alpha_0 + n_{\text{succ}}}{\alpha_0 + \beta_0 + n_{\text{succ}} + n_{\text{fail}}}$$

$$\text{posterior\_var}(c) = \frac{(\alpha_0 + n_{\text{succ}})(\beta_0 + n_{\text{fail}})}{S^2 (S + 1)}, \quad S = \alpha_0 + \beta_0 + n_{\text{succ}} + n_{\text{fail}}$$

**Single-Objective Candidate EFE Utility** (higher = lower Expected Free Energy):
$$U_{\text{EFE}}(c) = w_{\text{prag}} \cdot \text{posterior\_mean}(c) + w_{\text{epi}} \cdot \sqrt{\text{posterior\_var}(c)} - w_{\text{step}} \cdot d_{\text{learned}}(p_t, c)$$
with defaults $w_{\text{prag}} = 1.0$, $w_{\text{epi}} = 0.25$, $w_{\text{step}} = 0.008$.

**1–2 Trial Falsification Guarantee**:
- Neutral untested candidate (`alpha_0=1.0, beta_0=1.0`): $\text{mean} = 0.500$, $\text{std} = 0.289$, $U_{\text{neutral}} = 0.572$.
- Offline soft boost (`alpha_0=1.8, beta_0=1.0`): initial $\text{mean} = 0.643$, $U = 0.704 > 0.572$. After **1 failed trial** (`n_fail=1`): $\text{mean} = 1.8 / 3.8 = 0.474 < 0.48$, $U = 0.531 < 0.572$ $\implies$ immediately falsified.
- Maximum LLM soft boost (`alpha_0=2.5, beta_0=1.0`): initial $\text{mean} = 0.714$, $U = 0.768$. After **2 failed trials** (`n_fail=2`): $\text{mean} = 2.5 / 5.5 = 0.455 < 0.48$, $U = 0.503 < 0.572$ $\implies$ falsified within 2 trials.
- A candidate is marked `falsified = True` whenever `n_fail >= 1` and either `posterior_mean < reject_posterior_threshold (0.48)` or `(n_succ == 0 and score_candidate_efe(c) < U_neutral)`.

---

## 5. No-Cheat Contract & Audit Verification Gates

1. **Zero Oracle Leakage**: `reset()` and `step()` never expose `true_candidate_idx`, `decoy_candidate_idx`, `action_perm`, `layout_fingerprint`, or any `*oracle*` / `*ground_truth*` key. Hints and candidate descriptions never mention raw action IDs.
2. **Action-Permutation Invariance**: Under `--shuffle-actions`, `_action_perm` permutes raw action IDs while keeping observations and hints identical across aligned steps. `Step4AEFEAgent` learns movement/activation operators strictly from transitions.
3. **Zero Train/Eval Layout Overlap**: `Overlap == 0` verified by SHA-256 full-layout fingerprints via `get_layout_fingerprint_for_audit()`.
4. **Evaluation Freeze Invariant**: Running evaluation episodes with `freeze_learning=True` leaves `Step4AEFEAgent.get_long_term_state_snapshot()` identically unchanged before and after evaluation.
5. **Acceptance Gates** (`audit/test_step4a_llm_prior.py`):
   - `'true'` hints: `clio_llm` strictly reduces `FirstSolveSteps` (or `FirstSolveEp`) vs `no_prior` in both standard and `--shuffle-actions` modes.
   - `'false'` hints: `clio_llm` achieves decoy `FalsificationRate >= 90%` (`>= 0.90`) and `EvalSolve >= no_prior`.
   - `'none'` hints: `clio_llm` achieves `EvalSolve >= no_prior`.

---

## 6. RTX 3080 (10 GB) VRAM Budget & `keep_alive` Management

| Operating Mode | Components | VRAM Budget | `keep_alive` Policy |
|---|---|---|---|
| **Offline Fallback (`--offline-only`)** | `Step4AEFEAgent` + IDF semantic fallback (CPU) | `0.0 GB` (`<= 5.5 GB`) | N/A (`keep_alive="0"`) |
| **Resident Hybrid 4B (Default)** | World model / EFE planner (`<= 2.2 GB`) + Ollama `qwen3.5:4b` Q4 (`~2.6–3.2 GB`) | **`<= 5.5 GB`** | `keep_alive="5m"` (resident inference, avoiding reload latency) |
| **Heavy 9B Escalation (Optional)** | Reduced planner (`<= 0.8 GB`) + `qwen3.5:9b` (`~6.2 GB`) | **`<= 7.5 GB`** | Mandatory `unload_ollama_model()` (`keep_alive=0`) + CUDA cache release before training/sleep phases |

Peak VRAM is measured via PyTorch CUDA peak allocation (`torch.cuda.max_memory_allocated()`) combined with Ollama `/api/ps` resident `size_vram` reporting.
