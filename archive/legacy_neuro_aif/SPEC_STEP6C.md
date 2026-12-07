# SPEC_STEP6C.md — Practical Showcase ③: One-Shot Proposer vs. NEURO-AIF Falsification & ToM Preference Loop

## 1. Objective & Scope (External Core-Plugin Showcase ③)
Step 6C sits cleanly **outside the frozen Step 1–5B core** under `plugins/` and composes **Step 6A (`Depth1ParticleBeliefFilter` + MTCA preference persistence)** with **Step 6B (structured counterexample falsification + `ToolExecutionProtocol` allowlist safety)** to prove practical superiority over one-shot generation using the **EXACT SAME underlying proposer**:
1. **Plugin A — Deterministic Visual-Rendering Slide Falsifier + ToM Preference Loop**:
   - Renders slide layouts to a real `540x960x3` RGB canvas and checks 6 deterministic visual/accessibility invariants:
     1. Zero canvas/margin overflow (`overflow_px == 0`)
     2. Zero element bounding-box & pixel overlap (`overlap_area == 0`)
     3. WCAG 2.1 sRGB linearized contrast ratio `>= 4.5:1` on every text element
     4. Readability font floor (`font_pt >= 14`) & text-to-box fit (zero truncation)
     5. Grid alignment consistency (`align_error <= 8 px`)
     6. Cross-session Step 6A ToM user style preference alignment ($3^3 = 27$ style particles persisted via `safe_checkpoint.py`)
2. **Plugin B — Automated Playtest & EFE Flow-Band Game Level Falsifier**:
   - Runs 3 automated playtesters on every generated 2D key-door-hazard puzzle level:
     1. Exact BFS solver `(r, c, has_key)` -> guarantees `0.0%` soft-locks / unwinnable levels and target optimal path length `[8, 32]`
     2. Random playtester (20 rollouts) -> rejects trivial levels (`random_win_rate <= 0.25`)
     3. Bounded EFE / learning playtester (20 rollouts) -> guarantees **Flow-Band Learning Progress** (`learner_win_rate >= 0.70`, `learner - random >= 0.45`)

## 2. Fair Controlled Comparison & Pass Gates (5 Seeds, 95% CI, `pass^3`)
- **Comparison Conditions (IDENTICAL Proposer!)**:
  1. `proposer_one_shot`: Accepts the proposer's first draft directly without falsification or ToM preference updates.
  2. `falsify_no_tom`: Runs deterministic visual/playtest falsification loop WITHOUT Step 6A ToM preference persistence.
  3. `neuro_aif_step6c_full`: Runs the EXACT SAME proposer inside the full visual/playtest falsification loop + Step 6A ToM preference learning + MTCA sleep persistence.
- **Pass Gates**:
  1. **Slide Visual Defect Rate**: `neuro_aif_step6c_full == 0.0%` (WCAG `>= 4.5`, zero overlap, zero overflow) vs `proposer_one_shot >= 50%` defects.
  2. **Slide Session-2 Style Preference Match**: `neuro_aif_step6c_full >= 90%` (`> falsify_no_tom` and `> proposer_one_shot`) after raw session log discard & `safe_checkpoint` reload.
  3. **Game Level Playability & Flow Band**: `neuro_aif_step6c_full` Soft-Lock Rate `== 0.0%`, Flow-Band Pass Rate `>= 90%` (`pass^3 >= 80%`) vs `proposer_one_shot <= 40%`.
  4. **Invariants**: `Overlap == 0`, `FreezeBitExact == True`, `CkptExact == True`, zero `pickle`, and **39/39 frozen Step 1–5B files unmodified**.
