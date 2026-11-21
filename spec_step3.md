# SPEC_STEP3.md — Step 3a–3c: Raw RGB 64×64 Factorized CIB-RSSM World Model & Latent EFE Control

## 1. Objective & Interface Contract
Step 3 removes the symbolic `(7, 7, 3)` MiniGrid token observation and connects **raw `64×64×3` RGB pixels** (`float32` in `[0, 1]`, NCHW `[B, 3, 64, 64]`) directly to the unified `FactorBelief` contract defined in `MASTER_TECHNICAL_BLUEPRINT.md`:
- **Input to World Model**: `rgb_t: float32[B, 3, 64, 64]`, `act_t: int64[B]` (`0 <= act_t < n_actions`), `h_prev: float32[B, D_h]`.
- **Output to Planner (`core/`)**: `FactorBelief(discrete_factors: int32[K], factor_conf: float32[K], working_mem: tuple[int, ...])`.
- **No-Cheat Invariant**: Neither the RGB encoder nor the RSSM receives symbolic grid tokens, agent coordinates, or exogenous distractor phases. Audit ground truth (`exo_phase`, `layout_fp`) is exposed exclusively through `get_audit_info()` / `get_layout_fingerprint_for_audit()`.

## 2. Tensor Shapes & Architecture (`world_model/factorized_rssm.py`)
Default configuration (`RSSMConfig`, RTX 3080 10GB VRAM budget `< 1.5 GB` peak):
- `obs_shape = (3, 64, 64)`
- `n_actions = 8` (supports 6 or 8 actions; action-permutation invariant)
- `n_factors (K) = 16`, `n_classes (C) = 16` (factorized discrete endogenous latent `z_endo` of shape `[B, K, C]`, flattened `[B, 256]`)
- `exo_dim (D_exo) = 16` (continuous Gaussian exogenous latent `z_exo ~ N(mu_exo, sigma_exo^2)`, shape `[B, 16]`)
- `deter_dim (D_h) = 128` (GRU deterministic recurrent state `h_t`, shape `[B, 128]`)
- `embed_dim (D_e) = 256` (4-layer strided Conv2d encoder `64 -> 32 -> 16 -> 8 -> 4`, flattened `128*4*4 -> Linear -> 256`)

### Forward Pass & Exact `detach()` Boundaries
1. **Visual Embedding**: `e_t = EncoderCNN(rgb_t)` → `[B, 256]`.
2. **Endogenous Posterior (Pure Visual — Zero Action-Echo Leak)**: `post_logits_t = PostHead(e_t)` → `[B, K, C]`.
   - Straight-Through Categorical sample with DreamerV3 1% Unimix: `z_endo_t = one_hot + (probs - probs.detach())` → `[B, K, C]`.
   - In `eval_mode`: deterministic `argmax` one-hot (zero sampling noise).
3. **Exogenous Posterior (Pixel Distractor Absorber)**: `mu_exo_t, logvar_exo_t = ExoHead(e_t)` → `[B, D_exo]`.
   - Reparameterized sample: `z_exo_t = mu_exo_t + eps * exp(0.5 * logvar_exo_t)`.
   - **Boundary 1 (No Exogenous Leak to Dynamics)**: `z_exo_t` is NEVER passed into `GRUCell`, `PriorHead`, or `InverseDynamicsHead`.
4. **Action-Conditioned Deterministic Transition & Prior**:
   - `h_{t+1} = GRUCell(cat([z_endo_t.flatten(1), one_hot(act_t)]), h_t)` → `[B, D_h]`.
   - `prior_logits_{t+1} = PriorHead(h_{t+1})` → `[B, K, C]`.
5. **Inverse Dynamics Head (Controllability Pressure on `z_endo`)**:
   - `act_logits_t = InvDynHead(cat([z_endo_t.flatten(1), z_endo_{t+1}.flatten(1)]))` → `[B, n_actions]`.
   - Forces `z_endo` to encode action-controllable causal factors while ignoring uncontrollable exogenous distractors.
6. **Factorized RGB Decoder**:
   - `rgb_hat_t = DecoderCNN(cat([z_endo_t.flatten(1), z_exo_t]))` → `[B, 3, 64, 64]` in `[0, 1]`.
7. **Loss Composition (`compute_cib_rssm_loss`)**:
   - `L_recon = MSE(rgb_hat, rgb)` (`lambda_recon = 100.0`)
   - `L_kl_endo = KL_balanced(post_endo || prior_endo)` with **KL balancing (`alpha = 0.8`)**:
     `0.8 * KL(post.detach() || prior) + 0.2 * KL(post || prior.detach())`.
   - `L_inv = CrossEntropy(act_logits, act_t)` (`lambda_inv = 1.5` in CIB-RSSM).
   - `L_kl_exo = KL(N(mu_exo, sigma_exo^2) || N(0, I))` (`beta_exo = 0.001`, allows `z_exo` to absorb pixel distractors).
   - `L_ortho = (corr(z_endo_probs.flatten(1).detach(), mu_exo) ** 2).mean()` (normalized squared-correlation, `lambda_ortho = 2.0`; **Boundary 2**: `z_endo` is detached so `z_exo` yields to `z_endo`).

## 3. Audit & Acceptance Gates (Step 3a / 3b — PASSED)
- **A1 (RGB Adapter No-Cheat & Overlap=0)**: `obs.shape == (3, 64, 64)`, `obs.dtype == float32`, range `[0, 1]`, full-grid SHA-256 (`enc.shape` + `box.contains`) `Overlap == 0`, `_ep_steps` truncation on `ACT_NOISY_TV`.
- **A2 (Tensor Shapes, Gradients & `detach()` Boundaries)**: Verified `grad(z_exo) == 0.0` from `L_inv` and `L_kl_endo`, all-black `z_diff < 1e-6`, `BlackInvAcc <= 20%`.
- **A3 (CIB Disentanglement Probe on RTX 3080)**: `R^2_exo(endo) <= 0.05` (std) / `<= 0.10` (shuf), `R^2_exo(exo) >= 0.70`, `Codes/K >= 2.0`.
- **A4 (`FactorBelief` Contract & VRAM)**: `encode_to_factor_belief()` returns valid `FactorBelief(int32[K], float32[K], ())`; peak training VRAM on RTX 3080 `< 2.0 GB`.

## 4. Step 3c: End-to-End Raw RGB Latent EFE Control (`world_model/latent_efe_heads.py`, `core/rgb_latent_planner.py`)
Step 3c connects the frozen Step 3b `FactorizedCIBRSSM` directly to end-to-end raw RGB 64×64 control with zero symbolic observations and full action-permutation invariance:
- **Endogenous-Only Latent State**: `s_t = cat([z_endo_t.flatten(), h_t])` (`dim = 256 + 128 = 384`). `z_exo` is NEVER passed to `RewardHead`, `ContinueHead`, `ValueHead`, or `PolicyHead`.
- **Gradient Isolation Boundary**: `(z_endo, h)` is detached before entering `LatentEFEHeads`, guaranteeing `grad(z_exo) == 0.0` and `grad(rssm) == 0.0` from EFE losses.
- **Unpadded Uniform World-Model Replay (`sample_wm_batch`)**: World-model updates sample strictly unpadded contiguous sequences uniformly (`pos_sample_prob = 0.0`, `len(acts) >= seq_len - 1`) to prevent short-episode frozen-frame padding collapse, while EFE updates use prioritized `sample_efe_batch` with `valid_mask` and fast batched visual encoding (`fast_encode_z_endo_sequence`).
- **Training Objective (`compute_efe_heads_loss`)**:
  - Weighted MSE `RewardHead` (25× positive-reward weighting for sparse goals) + BCE `ContinueHead`.
  - Real-replay TD(λ) critic + Advantage-Weighted Regression (AWR) policy update using extrinsic reward plus CIB-filtered episodic `FactorBelief` novelty (`beta / sqrt(N(belief)) * exp(-40 * recon_mse)`).
  - Dreamer-style endogenous latent imagination (`H = 6` steps via `rssm.transition_step` + `rssm.prior_head`) updating `ValueHead` and `PolicyHead`.
- **Evaluation Action Selection**: Deterministic 2-step batched model-based EFE tree lookahead (`two_step_efe_q`) with symmetric endogenous `(FactorBelief, action)` revisit & self-loop avoidance (zero exploration noise).
- **Step 3c Acceptance Gates (RTX 3080 / `real_minigrid 3.2.0`)**:
  - **C1 (Gradient, Unpadded WM & Leak Isolation)**: `pytest audit/test_step3c_rgb_control.py` ALL PASS (`grad(z_exo) == 0.0`, `grad(rssm) == 0.0`, unpadded WM sampler verified, eval determinism, checkpoint round-trip, `Overlap == 0`).
  - **C2 (End-to-End Raw RGB Control & Non-Collapsed CIB)**: On `MiniGrid-Empty-Random-6x6-v0` (standard and `--shuffle-actions`) under `16x16` pixel exogenous distractor + `ACT_NOISY_TV`, `cib_rssm` achieves `EvalSolve >= 75%` (outperforming `random` and `no_cib`), `EvalNoise <= 0.05`, and preserves non-collapsed CIB (`Codes/K >= 2.0`, `InvHead >= 40%`, `R^2_exo(exo) >= 0.65`, `R^2_exo(endo) <= 0.10`, `BlackInvAcc <= 25%`).
  - **C3 (VRAM & Non-Regression)**: Peak VRAM `< 2.0 GB` on RTX 3080; zero modification to frozen Step 3b files.
