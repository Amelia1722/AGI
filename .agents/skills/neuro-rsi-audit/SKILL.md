---
name: neuro-rsi-audit
description: >-
  Use this skill when performing an independent audit of NEURO-RSI experimental
  results, benchmark runs, evolved genomes, or specification compliance against
  SPEC_NEURO_RSI.md (§0 North-Star, §1 Six Prohibited Drifts, §2.1 Eight Walls)
  and immutable asset invariants.
---

# NEURO-RSI Independent Audit Skill

Use this runbook whenever implementation results, JSON reports, or evolved `solver_genome` / `search_genome` artifacts are submitted for independent audit.

## Mandatory Role Boundary
- NEVER edit `rsi/`, `core/`, `audit/`, the 39 frozen Step 1–5B files, immutable 3 files, frozen manifests, or past output JSONs.
- Audit ONLY via read-only inspection, hash verification, and recording judgments in `AUDIT_LOG_NEURO_RSI.md` (plus `SPEC_NEURO_RSI.md` / `specs/RFC_*.md` when updating specifications).

## Step-by-Step Audit Procedure

0. **Pre-Run Design, Wiring & Anti-Wrapper Gate (BEFORE Implementing or Running Any Experiment, GEMINI.md Rule 6)**:
   - NEVER approve or begin implementation/execution of an experiment without verifying all 5 pre-run gates on the RFC / codebase:
     1. **Exact Wiring & Observability Check**: Verify exact return dict keys of upstream evaluators and exact fields passed into `eval_report`, `history`, `archive`, `domain_contract`, and verifier hooks. Require a Step 0 mechanical assertion proving zero `None`/dummy telemetry and live downstream consumption (`WIRING FAIL` if any signal is stripped or unconsumed).
     2. **Computational Graph Substance Check (Anti-`if`-Wrapper)**: Reject any design that only formats prompt text and stacks `if-elif` score thresholds around a 1-shot LLM call. Confirm what concrete execution graph (runtime search, automated counterexample/test generation, problem decomposition, external solver/verifier, or verified skill synthesis) is actually executed and mutated.
     3. **Anti-Inferior-Copy Gate**: State in 1 falsifiable paragraph + quantitative metric how the target system beats a vanilla commercial LLM/IDE (ChatGPT / Claude Code / Cursor) running the same base model and strong standard test-time search (`M_0_FAIR`, e.g., multi-island Reflexion). If it cannot beat them in principle, mark `INFERIOR-COPY NO-GO` before spending compute.
     4. **Physical Proposer Isolation Check (Anti-Context-Leak)**: Confirm that the Outer Proposer is physically isolated from the parent development thread (zero access to development conversation history, sealed holdout post-mortems, or repository files outside the emitted outer prompt string). Reject immediately (`CONTEXT-LEAK NO-GO`) if the parent thread itself generates evolved candidate code.
     5. **Minimal Frozen Host Check (True 2nd-Order Agency)**: Confirm that the immutable host provides ONLY minimal primitives (sandboxed execution, raw LLM call, strict primitive budget enforcement, public/sealed judge) and does NOT hardcode search schedules, multi-island routing, test-gen workflows, helper registries, or repair heuristics. Reject immediately (`HOST-ADAS NO-GO`) if strategy logic resides in the host rather than the editable 2nd-order module.

1. **Run the One-Command Invariant Verifier**:
   Execute [verify_invariants.py](./scripts/verify_invariants.py) against the submitted report JSON:
   ```powershell
   python -B -X utf8 .agents/skills/neuro-rsi-audit/scripts/verify_invariants.py --json <report_json_path>
   ```
   Verify that ALL of the following pass:
   - `audit/run_all_audits.py --mode frozen` == PASS (39/39 unmodified)
   - Immutable 3 files (`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`), frozen manifests, and past JSON SHA-256 match
   - `audit_rsi_core_purity` == True (0 violations)
   - Reported artifact SHA-256 hashes match local files byte-for-byte
   - `EvalLeakZero == True` with **100% of emitted prompts** (including cached-resume runs) audited
   - `r2f_holdout_touched == False`, `Peak GPU Total <= 9,216 MiB`, `python_gpu_procs == 0`, `ollama ps == 0.0 MiB`

2. **Direct Visual Anatomy, Wiring & Anti-`if`-Wrapper Audit (GEMINI.md Rules 10, 15 & 6)**:
   - NEVER rely solely on summary tables, and NEVER certify "non-wrapper PASS" merely because AST statement/branch counts increased with 0 crashes. Directly inspect:
     1. Actual emitted prompts (especially Meta-Modifier / Outer Loop prompts and task `fn_spec_text`) to verify ZERO task-specific algorithm hints, **ZERO recipe-hint enumeration** (e.g., listing "optimize BALD, regime-shift detection, MDL BMA" in outer prompts), ZERO hidden-OOD leakage, ZERO `None`/missing telemetry, and ZERO artificial handicap on baselines (§1 Prohibitions ①, ④, ⑤).
     2. **Zero-Tolerance Anti-Cheating & Anti-Overstatement Audit (GEMINI.md Rule 6 — ANY hit = INSTANT `REJECTED / NO-GO`)**:
        - **Hidden Eval / Compute Asymmetry**: Verify exact primitive objective-evaluation / oracle-query / hypothesis-synthesis counts are mechanically asserted equal (`arm_a == arm_b`), with zero hidden internal probes inside any operator.
        - **Fake LOO / Strawman Baseline Handicap**: Inspect likelihood/CV scoring functions line-by-line to verify no in-sample evaluation is mislabeled as LOO/CV, verify `M_0` has fair standard regularization/smoothing (never self-destructing below passive `0.0` solely from unregularized overfit), and require component-level ablation against a strong classical baseline (e.g., `M_0_BIC`) before any `PASS`.
        - **Fake Evolution / Static Array / Context Contamination / Untested Branch**: Reject immediately if `_proposer` ignores `prompt` and returns a pre-written static candidate array (`cands[step-1]`), if evolved code/docstrings/comments contain ANY reference to information absent from the emitted outer prompt (e.g., past version labels, sealed holdout scores, or dev-thread failure analyses), or if code branches claimed as "zero-byte evolved transfer" (e.g., `discrete` branch) were never executed or selected during Domain A evolution.
        - **Host-Driven Manual Engineering & Sealed-Set Feedback Loop**: Reject immediately if the host harness was modified using sealed-set failure analysis and re-evaluated on the same sealed set, if the host file SHA-256 changed between `M_0_FAIR` and outer evolution steps, or if strategy logic (search schedules, test-gen, helper registries, repairs) was hardcoded in the host instead of the editable 2nd-order module.
        - **Post-Hoc Benchmark Switching & Unverified Claims**: Reject immediately if a replacement benchmark was added after failing pre-registered OOD domains without user approval and multiple-testing correction, or if any claimed compatibility (e.g., adapter loadability) lacks a live execution test.
        - **Dual-Audit Separation**: NEVER certify Gate `PASS` or `READY FOR M*` from code/diff hygiene alone; BOTH code/invariant hygiene AND scientific fairness (above 4 checks) must pass independently.
     3. Actual end-to-end wiring: verify every claimed signal (e.g., `per_task_deltas`, `edit_summary`, verifier counterexamples, archive stones) is physically transmitted AND measurably alters downstream execution (`WIRING FAIL` if disconnected).
     4. Actual evolved genome code (`solver_genome` / `search_genome` / `meta_agent`) and its `unified_diff` from the parent: check for hardcoded IDs/constants/domain names, Wall ⑦ code bloat, and **Pseudo-Structural `if` Wrapping** (flag `WRAPPER / BLOAT NO-GO` if changes only stack `if-elif` prompt/threshold heuristics without modifying the execution/search/verification graph or advancing live scores).
     5. At least 3 failed or low-scoring candidate codes and exception lines.

3. **North-Star & M1→M4 Strategic Alignment Audit (Mandatory — Separated from Immediate Task Score, GEMINI.md Rule 4)**:
   - NEVER certify a run solely because it beat the immediate mini-benchmark or local objective.
   - In EVERY audit report and EVERY `AUDIT_LOG_NEURO_RSI.md` entry, explicitly write a **「北極星・上位目標乖離監査」** section evaluating all **5 mandatory checkpoints** against `SPEC_NEURO_RSI.md` §0.1–§0.5, §1, and §2.1:
     1. **M1→M4 Milestone Progression (Anti-Local-Optimum Check)**: State concretely which milestone (`M1/M2/M3/M4` in §0.5) was advanced and by how much. Flag `DRIFT WARNING` immediately if work is proliferating detached synthetic mini-benchmarks or repeating already-proven capabilities.
     2. **Priority Alignment (`1 > 4 > 2 = 3`)**: Verify alignment with the frozen priority hierarchy:
        - Priority 1 (2nd-order recursiveness): Is the actual search/verification/decomposition/synthesis computation graph improving, or did it regress into human-handcrafted ADAS or a prompt-text `if` wrapper?
        - Priority 4 (Non-sycophancy / real-task relevance): Does it resist sycophancy via objective falsification rather than subjective approval?
        - Priority 2=3 (Concept compression & local autonomy): Is single-file `if`-bloat or unbounded API dependence creeping in?
     3. **End-to-End Real Efficacy Check**: Separate offline proxy/replay gains from live end-to-end utility (real LLM + real sandbox + unseen cross-domain / real-task transfer). Never overstate proxy gains as real-world superiority.
     4. **Six Prohibited Drifts (§1 ①–⑥) & Eight Walls (§2.1)**: Explicitly check all 6 drifts; any real drift or unresolved warning triggers `CONDITIONAL / DRIFT WARNING` or `FAIL` even if immediate benchmark scores passed.
     5. **Anti-Inferior-Copy & Non-`if`-Wrapper Substance Check**: Explicitly state whether this system/component genuinely exceeds a vanilla commercial LLM/IDE on the same base model via verifiable computation/search/falsification, or risks becoming an inferior wrapper (`WRAPPER NO-GO` / `INFERIOR-COPY NO-GO`).

4. **Three-Layer Root Cause Classification on Failures (GEMINI.md Rule 2)**:
   - Classify any shortfall strictly with measured evidence and exact code line numbers into:
     - Layer ①: Implementation / wiring / key-mismatch / crash bug (excluded from design-retry count; fix with mechanical Step 0 assert), OR
     - Layer ②: Harness observability / environment design gap (stripped history, under-sized budget — never misattribute to agent limit), OR
     - Layer ③: Architecture / principle / expressivity / data limit (e.g., ceiling of `if`-prompt framework itself → cut sunk costs and pivot computation graph).

5. **Log & Report**:
   - Append the concise audit entry to `AUDIT_LOG_NEURO_RSI.md` with exact SHA-256 (first 12 hex chars) and PASS / CONDITIONAL / NO-GO verdict.
   - Present conclusion first, followed by audit evidence, critical caveats, and numbered next-step options with time estimates (Rule 6).
