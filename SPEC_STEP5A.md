# SPEC_STEP5A.md — Step 5A: Multi-Object AND/OR Compound Causal Learning & Adaptive Sparse Factor Graph Inference

## 1. Objective & Architectural Role

Step 5A overcomes the single-precondition limitation carried over from Step 1 (`reversible_switch`) and Step 2b (`ObstructedMaze-1Dlhb` empty-hand compound precondition) by introducing:
1. **Synergy / Conditional-MI Compound Causal Rule Induction (`core/compound_causal_graph.py`)**: Induces single-factor rules first, and introduces sparse 2-variable conjunctive (`AND`) and disjunctive (`OR`) factor nodes (`max_degree = 2` sparsity guarantee) strictly when single-factor explanation is insufficient.
2. **Adaptive-Dispatch Sparse Factor Graph Inference (`AdaptiveFactorGraphInference`)**: Automatically runs **exact Sum-Product Variable Elimination** when the active subgraph has $N_{\text{sub}} \le 30$ variables (`MAE == 0.0`), and dispatches to **Damped SVMP / Loopy BP** ($O(E)$ per iteration) on large cyclic factor graphs ($N_{\text{sub}} > 30$).
3. **Variable-Object Generalization & Action-Permutation Invariance (`envs/compound_causal_adapter.py`)**: Zero-shot generalization from training object counts (`n_objects = 5`) to unseen object counts (`n_objects = 8`) under `shuffle_actions=False/True`, strict No-Cheat isolation, `Overlap == 0` Eval-first SHA-256 splits, and bit-exact `freeze_learning=True` long-term state snapshots.

---

## 2. Multi-Object Compound Causal Environment (`envs/compound_causal_adapter.py`)

### 2.1 Rule Regimes (`RULE_MODES`)
`RULE_MODES = ('and', 'or', 'and_or_mix', 'empty_hand_and')`:
- **`and`**: Reversible-switch conjunctive precondition (`Z_1 == 1 AND Z_3 == 1`).
- **`or`**: Disjunctive availability-gated precondition (`Z_0 == 1 OR Z_2 == 1`) where only one of `{0, 2}` is instantiated per episode, causing single-precondition baselines to fail ~50% of held-out episodes.
- **`and_or_mix`**: Mixed conjunctive + disjunctive precondition (`Z_1 == 1 AND (Z_0 == 1 OR Z_2 == 1)`).
- **`empty_hand_and`**: Compound empty-hand + reversible-switch precondition (`Z_1 == 1 AND Z_6 == 0`, starting with `hand_full = Z_6 = 1`), modeling Step 2b `ObstructedMaze-1Dlhb`'s drop-before-interact constraint.

### 2.2 Fixed Black-Box Contract Across Variable `n_objects`
- `CompoundCausalConfig(rule_mode='and', n_objects=5, shuffle_actions=False, seed=0, max_steps=60)`
- Fixed `n_actions = 6` (`NEXT`, `PREV`, `TOGGLE` [reversible `0 <-> 1`], `PICKUP`, `DROP`, `ACTIVATE`, transparently permuted via `_action_perm` under `shuffle_actions=True`) and fixed `obs_shape = (16,)` across arbitrary `n_objects >= 4`.
- **Strict No-Cheat Isolation**: `reset()` and `step()` return only numeric `obs: float32[16]` and public metadata `{"step", "n_objects", "solved"}`. Ground-truth rules, required categories, `_action_perm`, and layout fingerprints are isolated strictly inside `get_audit_info()` and `get_layout_fingerprint_for_audit()`.
- **Eval-First Raw-Seed-Free SHA-256 Partitioning**: `get_layout_fingerprint_for_audit()` hashes strictly physical/object layout, initial states, hand state, cursor, and rule structure (excluding raw `seed` and `_action_perm`). `sample_disjoint_eval_seeds_step5a(...)` enforces `Overlap == 0`.

---

## 3. Synergy-Driven AND/OR Rule Induction & Adaptive Factor Graph Inference (`core/compound_causal_graph.py`)

### 3.1 Synergy / Conditional Mutual Information Induction (`CompoundCausalInducer`)
Given binary controllable factor observations $Z = (Z_0, \dots, Z_{M-1})$ and activation outcomes $\text{Succ} \in \{0, 1\}$:
1. **Single-Factor Mutual Information First**: Compute $I(\text{Succ}; Z_i)$ for every factor $i$. If a single factor $i^*$ explains the outcome cleanly ($\text{accuracy} \ge 0.95$ and maximal pair synergy $< \tau_{\text{syn}}$), induce only `CausalRuleNode(rule_type='single', var_indices=(i*,))` (zero spurious compound rules).
2. **Synergy-Triggered 2-Variable AND/OR Factor Nodes**: Compute pairwise interaction **Synergy**:
   `Synergy(i, j) = I(Succ; Z_i, Z_j) - max(I(Succ; Z_i), I(Succ; Z_j))`
   When single-factor accuracy is insufficient and `Synergy(i, j) >= tau_syn`, evaluate all polarity assignments for 2-variable conjunctive (`and`) and disjunctive (`or`) nodes while enforcing **max-degree sparsity** (`max_degree = 2`, bounding edge count $E = O(N)$). For mixed `AND-OR` rules, necessary single preconditions ($P(\text{Succ}=1 \mid Z_i \neq v_i) = 0$) are paired with a conditional 2-variable `or` factor node over remaining variables.
3. **Unified Contract Bridge**: Every induced `CausalRuleNode` exports cleanly to `neuro_aif_general_planner.OperatorSchema`, and agents emit `neuro_aif_general_planner.FactorBelief` at every step.

### 3.2 Adaptive-Dispatch Sparse Factor Graph Inference (`AdaptiveFactorGraphInference`)
For a sparse factor graph with $N_{\text{sub}}$ active variables and edge count $E$:
- **Small Active Subgraph ($N_{\text{sub}} \le 30$, `exact_node_limit=30`)**: Dispatches to **exact Sum-Product Variable Elimination** (min-degree elimination order), guaranteeing `backend_used == 'exact'` and `MAE == 0.0`.
- **Large Cyclic Subgraph ($N_{\text{sub}} > 30$)**: Automatically dispatches to **Damped SVMP / Loopy BP** (`backend_used == 'damped_svmp'`, log-domain damped factor-to-variable and variable-to-factor message passing with damping $\eta = 0.5$, complexity **$O(E)$** per iteration), achieving fast convergence and bounded marginal approximation error (`MAE < 0.10`) relative to exact bounded-treewidth references (`build_synthetic_cyclic_factor_graph`).

---

## 4. Fair Comparison Agents & `freeze_learning=True` Invariance

- **`single_precond` (`SinglePreconditionBaselineAgent`)**: Identical black-box action-operator discovery, identical training/evaluation episode budgets, and identical `FactorBelief` / EFE navigation, restricted strictly to `max_degree = 1` single-factor preconditions.
- **`compound_causal` (`CompoundCausalEFEAgent`)**: Full `CompoundCausalInducer(max_degree=2)` + `AdaptiveFactorGraphInference` conditioned on episode-available object categories + EFE planning.
- **`freeze_learning=True` Invariant**: Both agents expose `get_long_term_state_snapshot()` covering all learned operator maps, causal intervention datasets, induced rules, and schemas; evaluation episodes under `freeze_learning=True` leave snapshots **bit-exact** identical before and after evaluation.

---

## 5. Benchmark Protocol (`step5a_compound_causal_benchmark.py`) & Acceptance Gates

- **CLI Flags**: `--seeds`, `--train-eps`, `--eval-eps`, `--max-steps`, `--shuffle-actions`, `--train-objects`, `--eval-objects`.
- **Part 1 (Multi-Object Control & Unseen Object-Count Generalization)**: Compares `single_precond` vs `compound_causal` across `'and'`, `'or'`, `'and_or_mix'`, `'empty_hand_and'` on both matched (`5 -> 5`) and unseen (`5 -> 8`) object counts under standard and `--shuffle-actions`.
- **Part 2 (Adaptive Factor Graph Inference Speed & Accuracy)**: Compares `exact`, `damped_svmp`, and `adaptive` on small ($N = 10, 14$) and large cyclic ($N = 60, 120$) factor graphs.
- **Acceptance Gates**:
  1. `Overlap == 0` across all train/eval splits (Eval-first raw-seed-free SHA-256).
  2. `FreezeBitExact == True` for all agents during evaluation.
  3. `compound_causal` achieves `EvalSolve >= 80%` across AND/OR/mixed/empty-hand regimes and unseen object counts (`5 -> 8`), decisively outperforming `single_precond`.
  4. `adaptive` selects `exact` (`MAE == 0.0`) for $N \le 30$ and `damped_svmp` ($O(E)$, faster than exact on large graphs, `MAE < 0.10`) for $N > 30$.
  5. Zero modifications to frozen Step 1–4B files or `pytest.ini`.
