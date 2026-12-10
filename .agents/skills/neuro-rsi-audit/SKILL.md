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

2. **Direct Visual Anatomy (GEMINI.md Rule 10 & Zero-Hint Check)**:
   - NEVER rely solely on summary tables. Directly inspect:
     1. Actual emitted prompts (especially Meta-Modifier / Outer Loop prompts and task `fn_spec_text`) to verify ZERO task-specific algorithm hints, ZERO hidden-OOD leakage, and ZERO artificial handicap on baselines (§1 Prohibitions ①, ④, ⑤).
     2. Actual evolved genome code (`solver_genome` / `search_genome`) and its `unified_diff` from the parent genome (check for hardcoded IDs, constants, domain names, and Wall ⑦ code bloat).
     3. At least 3 failed or low-scoring candidate codes and exception lines.

3. **North-Star & M1→M4 Strategic Alignment Audit (Mandatory — Separated from Immediate Task Score, GEMINI.md Rule 4)**:
   - NEVER certify a run solely because it beat the immediate mini-benchmark or local objective.
   - In EVERY audit report and EVERY `AUDIT_LOG_NEURO_RSI.md` entry, explicitly write a **「北極星・上位目標乖離監査」** section evaluating all 4 mandatory checkpoints against `SPEC_NEURO_RSI.md` §0.1–§0.5, §1, and §2.1:
     1. **M1→M4 Milestone Progression (Anti-Local-Optimum Check)**: State concretely which milestone (`M1/M2/M3/M4` in §0.5) was advanced and by how much. Flag `DRIFT WARNING` immediately if work is proliferating detached synthetic mini-benchmarks or repeating already-proven capabilities.
     2. **Priority Alignment (`1 > 4 > 2 = 3`)**: Verify alignment with the frozen priority hierarchy:
        - Priority 1 (2nd-order recursiveness): Is the meta-evolution / diagnosis / verification process itself improving, or did it quietly fall back to human-handcrafted static meta-loops (ADAS)?
        - Priority 4 (Aesthetic / ambiguous domain non-sycophancy): Does the design stay compatible with plugging into the M3 human-aligned non-sycophantic partner without overfitting to narrow toy formats?
        - Priority 2=3 (Concept compression & local autonomy): Is single-file bloat or unbounded API dependence creeping in?
     3. **End-to-End Real Efficacy Check**: Separate offline proxy/replay gains from live end-to-end utility (real LLM + real sandbox + unseen cross-domain / real-task transfer). Never overstate proxy gains as real-world superiority.
     4. **Six Prohibited Drifts (§1 ①–⑥) & Eight Walls (§2.1)**: Explicitly check all 6 drifts; any real drift or unresolved warning triggers `CONDITIONAL / DRIFT WARNING` or `FAIL` even if immediate benchmark scores passed.

4. **Two-Way Root Cause Classification on Failures (GEMINI.md Rule 2)**:
   - Classify any shortfall strictly with measured evidence into:
     - Implementation / instrumentation / crash / initialization bug, OR
     - Principle / expressivity / model / data limit.

5. **Log & Report**:
   - Append the concise audit entry to `AUDIT_LOG_NEURO_RSI.md` with exact SHA-256 (first 12 hex chars) and PASS / CONDITIONAL / NO-GO verdict.
   - Present conclusion first, followed by audit evidence, critical caveats, and numbered next-step options with time estimates (Rule 6).
