# SPEC_STEP4B.md — Step 4B: Online Physical Parameter $\xi$ Identification & Adaptive MPPI/MPC

## 1. Objective & Architectural Role

Step 4B implements online continuous physical parameter identification and adaptive Model Predictive Path Integral (MPPI) control within the unified NEURO-AIF / CLIO Active Inference architecture (`MASTER_TECHNICAL_BLUEPRINT.md` Sections 2.1 & 7.2, `HANDOVER_REPORT.md` Section 6).

Core architectural invariants:
1. **Strict Black-Box & No-Cheat Isolation**: Agents interact with the continuous physics environment exclusively through bounded numeric observations $s_t \in \mathbb{R}^6$, continuous actions $a_t \in [-1, 1]^2$, and scalar rewards $r_t = -c_t$. Public `reset()` / `step()` outputs never expose oracle physical parameters (`xi_gt`, `friction`, `mass`, `actuator_gain`, `gain`, `control_delay`, `delay`, `shift_step`, `regime`, `oracle`, `ground_truth`, `layout_fp`, `layout_fingerprint`, `action_perm`, `action_sign`). Audit metadata is strictly isolated inside `get_audit_info()` and `get_layout_fingerprint_for_audit()`.
2. **Unified `FactorBelief.continuous_xi` Contract**: Online inferred physical latent means $\mu_{\xi, t} \in \mathbb{R}^{D_\xi}$ (`float32`) populate `neuro_aif_general_planner.FactorBelief.continuous_xi` without modifying any frozen Step 1–4A modules.
3. **Zero Artificial CMN-SR Coupling**: Step 4B is completely decoupled from legacy CMN-SR/ARC code; continuous control adaptation is evaluated purely on physical perturbation benchmarks against fair baselines.
4. **Action-Permutation Resilience (`--permute-actions`)**: All models (learned ensemble dynamics, learned cost head, online Bayesian $\xi_t$ estimator, and MPPI/SAC controllers) are fully black-box and invariant/equivariant to hidden actuator axis permutations and polarity sign flips.
5. **Strict Evaluation Freezing (`freeze_learning=True`)**: Long-term learned weights (ensemble MLPs, optimizers, replay buffers, normalization/reference Jacobian tensors) remain bit-identically frozen during evaluation (`get_long_term_state_snapshot()` invariance), while episodic latent posterior inference $q(\xi_t) = \mathcal{N}(\mu_{\xi, t}, \Sigma_{\xi, t})$ continues updating closed-loop within each episode.

---

## 2. Continuous Physics Environment Specification (`envs/continuous_physics_adapter.py`)

### 2.1 Dynamics & Unknown Physical Parameters ($\xi_{\text{gt}} \in \mathbb{R}^5$ across 4 canonical parameter groups)
Pure-NumPy 2D continuous planar payload trajectory-tracking simulator with state $s_t = [p_x, p_y, v_x, v_y, g_x, g_y] \in \mathbb{R}^6$ (`float32`), continuous action $a_t \in [-1, 1]^2$, and time step $\Delta t = 0.05$:

- **Optional Hidden Action Permutation (`permute_actions=True`)**:
  $$u_t = \text{sign} \odot \text{clip}(a_t, -1, 1)[\text{perm}]$$
  where $(\text{perm}, \text{sign})$ is a deterministic non-identity signed permutation fixed per adapter instance from `cfg.seed`, never leaked in public outputs, and independent of `reset(seed=...)` initial states.
- **Continuous Control Delay (`control_delay` $d \in [0.0, 1.5]$)**:
  Effective delayed actuator input interpolated from the internal FIFO buffer $(u_t, u_{t-1}, u_{t-2})$:
  $$u_{\text{eff}, t} = \begin{cases} (1 - d) u_t + d \, u_{t-1} & d \in [0, 1] \\ (2 - d) u_{t-1} + (d - 1) u_{t-2} & d \in (1, 2] \end{cases}$$
- **Nonlinear Payload Kinematics (`friction` $c_f$, `mass` $m$, `actuator_gain` $k_a = [k_{a,x}, k_{a,y}]$)**:
  $$v_{t+1} = \text{clip}\!\left(v_t + \Delta t \cdot \frac{k_a \odot \tanh(1.15 \, u_{\text{eff}, t}) - c_f \left(v_t + 0.20 \|v_t\|_2 v_t\right)}{m},\; -6.0,\; 6.0\right)$$
  $$p_{t+1} = \text{clip}\!\left(p_t + \Delta t \cdot v_{t+1},\; -4.0,\; 4.0\right)$$
- **Deterministic Smooth Reference Orbit ($g_t$)**:
  $$g_{t+1} = \begin{bmatrix} \cos(\omega \Delta t) & -\sin(\omega \Delta t) \\ \sin(\omega \Delta t) & \cos(\omega \Delta t) \end{bmatrix} g_t, \quad \omega = 0.85\text{ rad/s}, \; R \in [0.80, 1.05]$$
- **Physics-Invariant Step Cost & Reward**:
  $$e_{t+1} = p_{t+1} - g_{t+1}, \quad d_{t+1} = \sqrt{\|e_{t+1}\|_2^2 + 10^{-4}}$$
  $$c_t = d_{t+1} + 0.5 \, d_{t+1}^2 + 0.05 \|a_t\|_2^2, \quad r_t = -c_t$$

### 2.2 Perturbation Regimes (`REGIMES`)
`REGIMES = ('nominal', 'mid_episode_shift', 'unseen_eval_shift')`:
1. **`nominal`**: Constant near-nominal physics throughout the episode ($m \approx 1.0$, $c_f \approx 0.6$, $k_a \approx [+5.0, +5.0]$, $d = 0.0$).
2. **`mid_episode_shift`**: Nominal physics for $t < t_{\text{shift}}$ ($t_{\text{shift}}$ sampled within `shift_step_range=(35, 55)`, safely scaled when `max_steps` is smaller), shifting at $t = t_{\text{shift}}$ across diverse altered mass, friction, per-axis gain/polarity, and control delay ($d \in [0.25, 0.65]$).
3. **`unseen_eval_shift`**: Nominal physics for $t < t_{\text{shift}}$, shifting at $t = t_{\text{shift}}$ to held-out out-of-distribution parameter regimes strictly disjoint from `mid_episode_shift` ($m \in [2.15, 2.75]$, $c_f \in [2.60, 3.50]$, high-magnitude inverted/asymmetric $|k_a| \in [8.8, 11.4]$, $d \in [0.70, 1.00]$).

### 2.3 Public API & Eval-First SHA-256 Disjoint Splits
- `ContinuousPhysicsConfig(regime='mid_episode_shift', max_steps=120, dt=0.05, action_dim=2, permute_actions=False, seed=0, target_tol=0.15, shift_step_range=(35, 55))`
- `ContinuousPhysicsAdapter`: exposes `obs_shape`, `n_actions` (`== action_dim`), `action_dim`, `action_low`, `action_high`, `reset(seed=None, goal_instruction=None, regime=None)`, `step(action)`, `get_audit_info()`, and `get_layout_fingerprint_for_audit()` (deterministic 64-char lowercase SHA-256 hex digest of the episode's initial state, orbit, and physics schedule).
- `sample_disjoint_eval_seeds_step4b(adapter, n_eval, n_train, eval_start_seed=60000, train_start_seed=1000, eval_regime=None, train_regime=None) -> (train_seeds, eval_seeds, eval_fps, overlap)`: Eval-first SHA-256 layout partitioning guaranteeing `Overlap == 0`.

---

## 3. World Model, Online $q(\xi_t)$ Inference & Adaptive MPPI (`world_model/continuous_mpc.py`)

### 3.1 Configuration (`ContinuousMPCConfig`)
Defaults: `obs_dim=6`, `action_dim=2`, `xi_dim=4`, `ensemble_size=4` ($E \ge 4$), `hidden_dim=128`, `history_len=16`, `horizon=15`, `num_samples=512`, `mppi_lambda=0.5`, `mppi_noise_std=0.35`, `epistemic_weight=0.15`, `device='cuda'`, `seed=0`.

### 3.2 Batched $E \ge 4$ Ensemble Dynamics & Physics-Invariant Cost Model (`EnsembleDynamicsModel`)
Implemented as vectorized batched PyTorch MLPs (`[E, in_dim, out_dim]` via `torch.bmm`) for low-latency GPU-parallel MPPI rollouts:
1. **Base Dynamics Ensemble** $\Delta \hat{s}_{\text{base}}^{(e)}(s_t, a_t, a_{t-1})$ ($e = 1, \dots, E$): predicts nominal/base state delta using bootstrap-weighted mini-batch training.
2. **Bounded $\xi$-Conditioned Nonlinear Residual Ensemble** $\Delta \hat{s}_{\xi}^{(e)}(s_t, a_t, a_{t-1}, \mu_{\xi, t})$: bounded via `0.15 * tanh(...)` and trained exclusively on the remaining nonlinear residual $\Delta s_t - \bar{f}_{\text{base}} - W_t^\top \psi_t$ (zero double-counting, zero OOD blowup).
3. **Physics-Invariant Cost Head** $\hat{c}^{(e)}(s_{t+1}, a_t) \approx -r_t$: learned directly from black-box scalar rewards on the **resulting next state** $s_{t+1}$ and action $a_t$ (zero hardcoded observation indices; remains valid under arbitrary physics shifts).

### 3.3 Online Latent Physics Posterior $q(\xi_t) = \mathcal{N}(\mu_{\xi, t}, \Sigma_{\xi, t})$ (`OnlineXiEstimator`)
Purely black-box episodic inference from the recent $H = 16$ transitions $(s_k, a_k, a_{k-1}, s_{k+1})$ with zero `xi_gt` supervision:
- Given nominal ensemble prediction $\Delta \hat{s}_{\text{base}, t}$ and transition residual $y_t = (s_{t+1} - s_t) - \Delta \hat{s}_{\text{base}, t}$, form the local physical response basis $\psi_t = [a_t, a_{t-1}, s_t, 1] \in \mathbb{R}^{p}$ ($p = 2 d_a + d_s + 1$).
- Maintain an episodic Gaussian posterior $\mathcal{N}(W_t, P_t)$ via **innovation-adaptive Exponentially-Weighted Recursive Least Squares (EW-RLS / Kalman filter)** in Joseph covariance form:
  $$e_t = y_t - W_{t-1}^\top \psi_t, \qquad \text{NIS}_t = \frac{\frac{1}{d_s}\|e_t\|_2^2}{\hat{\sigma}_e^2 (1 + \psi_t^\top P_{t-1} \psi_t)}$$
  - Under stationary or post-shock cooldown dynamics: $P_{t|t-1} = \lambda_t^{-1} P_{t-1} + q_t P_0$ with $\lambda_t \in \{0.75, 0.85, 0.92\}$ ($0.75$ during the first 6 steps of cooldown, $0.85$ during remaining cooldown or when $\text{NIS}_t > 3.0$, $0.92$ otherwise; $q_t \in \{0.004, 0.006, 0.012\}$).
  - Under sudden mid-episode shift ($t \ge 5$, cooldown $= 0$, either 2 consecutive steps with $\text{NIS}_t > 6.0$ and $\text{innov\_sq} > 6\times 10^{-4}$ or a single large jump $\text{NIS}_t > 14.0$ and $\text{innov\_sq} > 2.5\times 10^{-3}$): covariance inflation $P_{t|t-1} \leftarrow 0.25 P_{t-1} + 0.90 P_0$, mild weight damping $W_{t-1} \leftarrow 0.50 W_{t-1}$, noise-variance floor lift $\hat{\sigma}_e^2 \leftarrow \max(\hat{\sigma}_e^2, 0.50 \cdot \text{innov\_sq}, 2\times 10^{-3})$, one-shot MPPI warm-start release, and 16-step cooldown (preventing false-positive shock-reset thrashing under nonlinear/high-delay regimes).
  - Measurement update:
    $$K_t = \frac{P_{t|t-1} \psi_t}{r_{\text{obs}} + \psi_t^\top P_{t|t-1} \psi_t}, \quad W_t = W_{t-1} + K_t e_t^\top$$
    $$P_t = (I - K_t \psi_t^\top) P_{t|t-1} (I - K_t \psi_t^\top)^\top + r_{\text{obs}} K_t K_t^\top$$
- Project the 4 physical parameter blocks $(W_{\text{act}}, W_{\text{delay}}, W_{\text{state}}, W_{\text{bias}})$ into permutation-invariant latent coordinates $\mu_{\xi, t} \in \mathbb{R}^{D_\xi}$ (using frozen nominal action Jacobian $J_{a, \text{nom}}$ inner products, state-block trace, and Frobenius perturbation norms) and diagonal posterior covariance $\Sigma_{\xi, t} \in \mathbb{R}^{D_\xi \times D_\xi}$ from block traces of $P_t \cdot \hat{\sigma}_e^2$.
- `to_factor_belief(obs)` returns `neuro_aif_general_planner.FactorBelief(discrete_factors, factor_conf, working_mem, continuous_xi=mu_xi.astype(np.float32))`.

### 3.4 GPU-Parallel MPPI Continuous EFE Control (`AdaptiveMPPIAgent`)
At each step $t$, roll out $K = 512$ action trajectories $\mathbf{a}^{(k)}_{0:H-1}$ ($H = 15$, warm-started + opposite-polarity/fresh exploration mix) in parallel across all $E = 4$ ensemble members:
$$\Delta \hat{s}_\tau^{(e, k)} = \Delta \hat{s}_{\text{base}}^{(e)}(s_\tau^{(k)}, a_\tau^{(k)}, a_{\tau-1}^{(k)}) + \Delta \hat{s}_{\xi}^{(e)}(s_\tau^{(k)}, a_\tau^{(k)}, a_{\tau-1}^{(k)}, \mu_{\xi, t}) + W_t^\top \psi_\tau^{(k)}$$
$$\hat{s}_{\tau+1}^{(k)} = \text{clip}\!\left(s_\tau^{(k)} + \frac{1}{E}\sum_{e=1}^E \Delta \hat{s}_\tau^{(e, k)},\; -6.0,\; 6.0\right)$$
Continuous Expected Free Energy (EFE) per trajectory:
$$\mathcal{G}^{(k)} = \sum_{\tau=0}^{H-1} \gamma^\tau w_\tau \left[ \underbrace{\frac{1}{E}\sum_{e=1}^E \hat{c}^{(e)}(\hat{s}_{\tau+1}^{(k)}, a_\tau^{(k)})}_{\text{Pragmatic Tracking Cost}} \pm \beta_{\text{epi}} \underbrace{\left(\text{Std}_e(\Delta \hat{s}_\tau^{(e, k)}) + 0.25 \sqrt{\hat{\sigma}_e^2 \psi_\tau^{(k)\top} P_t \psi_\tau^{(k)}}\right)}_{\text{Epistemic Ensemble Disagreement & } q(\xi_t) \text{ Uncertainty}} \right]$$
(`+` risk-averse ambiguity penalty during `eval_mode=True`; bounded `-` epistemic exploration bonus during `eval_mode=False`). Path-integral optimal action sequence:
$$\mathbf{a}^* = \sum_{k=1}^K \frac{\exp\!\left(-(\mathcal{G}^{(k)} - \min_j \mathcal{G}^{(j)}) / \lambda_{\text{MPPI}}\right)}{\sum_m \exp\!\left(-(\mathcal{G}^{(m)} - \min_j \mathcal{G}^{(j)}) / \lambda_{\text{MPPI}}\right)} \mathbf{a}^{(k)}$$

---

## 4. Fair Baselines & `freeze_learning=True` Invariants

All three agents share the identical control contract (`reset_episode`, `select_action`, `observe_transition`, `get_belief` / `get_factor_belief`, `get_long_term_state_snapshot`) and train on identical disjoint episode/step budgets:
1. **`fixed_mpc` (`FixedMPCAgent`)**: Identical `EnsembleDynamicsModel` ($E = 4$) and GPU-parallel MPPI controller with $\xi_t \equiv \mathbf{0}$ and $W_t \equiv \mathbf{0}$ (no online $\xi_t$ adaptation).
2. **`model_free` (`ModelFreeSACAgent`)**: Continuous Soft Actor-Critic (squashed Gaussian actor, twin Q-networks with Polyak target networks, automatic entropy temperature $\alpha$, replay buffer) trained on the identical transitions.
3. **`adaptive_mppi` (`AdaptiveMPPIAgent`)**: Full $E = 4$ ensemble dynamics + online closed-loop $q(\xi_t)$ inference + GPU-parallel MPPI continuous EFE control.

Under `freeze_learning=True`:
- All long-term parameters (neural network weights, optimizer state dicts, replay buffers, normalization/reference Jacobian tensors) are completely frozen (`snap_before == snap_after` bit-exact).
- Episodic `OnlineXiEstimator` state (`W_t`, `P_t`, `mu_xi`, `cov_xi`, recent history) is reset at `reset_episode()` and adapts closed-loop at every evaluation step.

---

## 5. Benchmark Protocol (`step4b_continuous_mpc_benchmark.py`), VRAM Budget & Pass Gates

- **CLI Flags**: `--seeds`, `--train-eps`, `--eval-eps`, `--max-steps`, `--device`, `--permute-actions`.
- **Reported Metrics**: `Overlap` (must be `0`), `PostShiftCost` (mean cost for $t \ge t_{\text{shift}}$, lower is better), `EvalReturn` (mean episode return, higher is better), `RecoverySteps` (first step `idx >= 3` after $t_{\text{shift}}$ with `post_costs[idx] <= 0.65` where an 8-step window averages $\le 0.65$ and the remaining tail averages $\le 1.15 \times 0.65$; `len(post_costs)` if sustained recovery is not achieved, lower is better), `ms/step`, total runtime (sec), and Peak VRAM via `torch.cuda.max_memory_allocated()`.
- **RTX 3080 VRAM Budget**: Peak VRAM $\le \mathbf{2.5\text{ GB}}$.
- **Acceptance Pass Gates**:
  1. Zero modifications to any existing tracked Step 1–4A files or `pytest.ini`.
  2. Full single-process pytest suite (`audit/test_step4b_continuous_mpc.py` + all 23 existing Step 2–4A audit tests) passes 100%.
  3. Both standard (`--seeds 3`) and permuted-action (`--seeds 3 --permute-actions`) RTX 3080 CUDA benchmarks satisfy `Overlap == 0`, `Peak VRAM <= 2.5 GB`, bit-exact `freeze_learning=True` snapshot invariance, and `adaptive_mppi` significantly outperforming both `fixed_mpc` and `model_free` on `PostShiftCost` (lower) and `RecoverySteps` (lower/faster).
