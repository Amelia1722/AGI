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

3. **North-Star & Drift Check (GEMINI.md Rule 4)**:
   - Re-check `SPEC_NEURO_RSI.md` §0 (North-Star), §1 (Six Prohibited Drifts), and §2.1 (Eight Structural Walls).
   - Explicitly separate genuine breakthroughs from limitations (e.g., Wall ⑦ code bloat, Wall ⑧ small-sample / single-seed variance, fixed-decoder ceiling). Never overstate gains or understate risks.

4. **Two-Way Root Cause Classification on Failures (GEMINI.md Rule 2)**:
   - Classify any shortfall strictly with measured evidence into:
     - Implementation / instrumentation / crash / initialization bug, OR
     - Principle / expressivity / model / data limit.

5. **Log & Report**:
   - Append the concise audit entry to `AUDIT_LOG_NEURO_RSI.md` with exact SHA-256 (first 12 hex chars) and PASS / CONDITIONAL / NO-GO verdict.
   - Present conclusion first, followed by audit evidence, critical caveats, and numbered next-step options with time estimates (Rule 6).
