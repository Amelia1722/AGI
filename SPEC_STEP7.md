# SPEC_STEP7.md — Systematic Residual-Driven Law / Variable / Conservation Discovery + EFE Crucial Experiments + Multi-Regime Bank

## 1. Objective & Scope (Scientific Discovery Layer ②)
Step 7 extends Step 3 (CIB exogenous noise rejection), Step 4B (continuous physics online $\xi$ adaptation), and Step 5A (compound causal discovery) to **autonomous discovery of unmodeled nonlinear physical laws and conservation invariants via SINDy/EBIC sparse symbolic selection over a known linear-in-parameters mathematical primitive basis**, without modifying ANY of the 39 frozen Step 1–5B files:
> **Honest Scope Boundary**: Step 7 validates channel-permutation-invariant sparse selection over a known primitive library (`1, s_i, u, s_i^2, s_i^3, s_i*|s_i|, sin(s_i), cos(s_i), s_i*s_j, s_i*u, s_i/(1+s_j^2)`), non-trivial SVD conservation-law discovery across distinct parameter trajectories, and Law-of-Total-Variance EFE active disambiguation. Fitting **nonlinear inner parameters** outside the basis (e.g. $\sin(\omega x + \phi)$) and inventing **completely unobserved hidden state variables $z_{\text{hidden}}$** absent from observation channels remain explicit future-research frontiers.
1. **Stage 1 — Exogenous Noise vs. Systematic Residual Separation (`ResidualAnomalyDetector`)**:
   - Separates uncontrollable stochastic / exogenous channels ($z_{\text{exo}}$) from deterministic unmodeled dynamics using cross-validated explainable residual variance and permutation-invariant per-channel dependence screening.
   - Guarantees **0% False Discovery Rate** on pure exogenous noise regimes and **100% exclusion of $z_{\text{exo}}$** prior to symbolic search.
2. **Stage 2 — Pure-NumPy Sparse Symbolic Regression + MDL (`SymbolicMDLDiscoverer`)**:
   - Searches a generic, **channel-permutation-invariant** primitive library (`1, s_i, u, s_i^2, s_i^3, s_i*|s_i|, sin(s_i), cos(s_i), s_i*s_j, s_i*u, s_i/(1+s_j^2)`) via Sparse Orthogonal Matching Pursuit / Ridge + Minimum Description Length (MDL) scoring to extract a posterior ensemble of competing sparse symbolic laws `{h_1, ..., h_K}`.
   - Also discovers **unforced conservation invariants** $I(s) = \text{const}$ via SVD nullspace analysis on trajectory time-differences $\Delta\Phi(s_t)$ with MDL sparsification.
3. **Stage 3 — EFE Crucial Experiment Design (`EFECrucialExperimentDesigner`)**:
   - Selects optimal active experimental probes maximizing epistemic Expected Free Energy (posterior predictive variance across competing symbolic hypotheses) to break low-amplitude observational confounding in minimal trials.
4. **Stage 4 — Context-Gated Multi-Regime Bank & MTCA Sleep (`MultiRegimeLawBank`, `D3`)**:
   - Consolidates verified symbolic laws into a persistent regime bank during sleep (deduplicating and discarding raw trajectory logs) without overwriting prior laws; switches regimes instantaneously via short-window predictive log-likelihood when environment physics abruptly shifts.
   - Uses zero-pickle `core/safe_checkpoint.py` (`CkptExact == True`) and enforces `FreezeBitExact == True` during frozen evaluation.

## 2. Fair Baselines & Pass Gates (5 Seeds, Standard & `--permute-channels`, 95% CI, `pass^3`)
- **Comparison Conditions**:
  1. `fixed_model`: Nominal base physics model without residual learning.
  2. `mlp_residual`: Strong black-box PyTorch 2-layer MLP residual model trained with Adam on the exact same passive + active data budget (strong in-distribution, tests OOD extrapolation failure!).
  3. `random_intervention`: Identical symbolic MDL discoverer paired with uniform random experimental probes instead of EFE Crucial Experiments.
  4. `step7_full`: Full 3-stage Residual Separator + Symbolic MDL + EFE Crucial Experiments + Multi-Regime Sleep Bank.
- **Pass Gates**:
  1. **False Discovery Gate (`pure_exo_noise`)**: False Discovery Rate `== 0.0%` AND `z_exo` channel exclusion `== 100.0%`.
  2. **OOD Extrapolation & Law Hold-out (`nonlinear_drag`, `coupled_energy_field`, sealed `law_holdout_lorentz_sat`)**:
     - `step7_full` OOD RMSE `< 0.10` across all regimes AND `>= 75%` OOD RMSE reduction vs `mlp_residual` and `fixed_model`.
     - Exact symbolic recovery rate `>= 90%` (`pass^3 >= 80%`) on BOTH standard and `--permute-channels`.
  3. **EFE Crucial Experiment Efficiency**: `step7_full` achieves strictly fewer experimental probes to convergence than `random_intervention` (non-overlapping 95% CI on mean trials or `>= 35%` fewer trials).
  4. **Conservation Law Discovery**: Discovers invariant on unforced `coupled_energy_field` trajectories with relative invariance error `< 0.05`.
  5. **Multi-Regime No-Forgetting (`D3`)**: After `Regime A -> Sleep -> Regime B -> Sleep -> abrupt A/B switch`, instant regime identification accuracy `>= 95%` and OOD RMSE `< 0.10` on both regimes.
  6. `Overlap == 0`, `FreezeBitExact == True`, `CkptExact == True`, zero `pickle`, and **39/39 frozen Step 1–5B files unmodified**.
