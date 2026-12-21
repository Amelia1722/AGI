# Governance, Process Health & Finding Closure Audit (`references/governance-process.md`)

Load per `SKILL.md §3` (Tier 1: §2 conditionally; Tier 3: §2–§3; Tier 4: all). All findings require primary evidence (`SKILL.md §2`) and `AUD-YYYYMMDD-NN` tracking.

## §1 Team & Process Health Audit
Audit adherence to repository routing, workflow, and low-token hygiene rules:
- **4-Layer Routing Compliance (`.agents/rules/auto-routing.md`)**:
  - Verify the parent thread did NOT directly edit code/specs, invent designs/algorithms, or perform >2-file cross-reads.
  - Verify `architect` output was passed verbatim (unmodified, unsummarized) to `implementer` and `auditor`.
- **Workflow Compliance (`/run-workflow`)**:
  - Confirm pre-check `git status --short` diff-contamination guard ran before edits.
  - Confirm `implementer` retry cap (max 2 invocations, max 1 bounce-back) and `.ai/verify.ps1` execution.
  - Confirm Pre-Run Step 0 `APPROVED` preceded experiment start and Dual-Audit Separation was respected.
- **Low-Token Hygiene (`GEMINI.md §3–§4`)**:
  - Confirm zero unauthorized reads of weights (`*.safetensors`, `*.pt`, `*.bin`, `*.ckpt`), bulk logs, datasets, or caches.
  - Confirm `.ai/STATE.md` remains within the 50-line budget.

## §2 Spec-to-Code Drift Audit
Cross-check four sources for exact alignment:
1. `SPEC_NEURO_RSI.md` (north-star, prohibitions, milestones, constraints).
2. Active `specs/RFC_*.md` (pre-registered protocol, seeds, budgets, metrics).
3. `.ai/SPEC.md` (immutable/frozen asset boundaries and invariants).
4. Live code: host ABI, primitive budget enforcement, evaluation metrics, data splits, and hashes registered in `scripts/verify_invariants.py`.

- **Flagging Rule**: Whenever implementation runs ahead of SPEC/RFC updates, or a SPEC/RFC constraint is NOT mechanically enforced in code, flag **`SPEC DRIFT`** with exact `file:line` references for both sides.
- Unresolved `SPEC DRIFT` affecting budgets, splits, or immutable host boundaries blocks `PASS` (`REJECTED / NO-GO`); documentation-only lag triggers `CONDITIONAL` with a mandatory Finding ID.

## §3 Follow-Up & Closure Tracking (`AUDIT_LOG_NEURO_RSI.md`)
Track every audit finding across sessions using a uniform schema:
- **Finding ID**: `AUD-YYYYMMDD-NN` (unique, monotonic per date).
- **Severity**: `BLOCKER` | `MAJOR` | `WARNING`.
- **Status**: `OPEN` | `IN_PROGRESS` | `VERIFIED_CLOSED` | `WONTFIX_APPROVED`.
- **Closure Evidence**: exact commit/diff, `file:line`, SHA-256 (first 12 hex chars), or passing test output.

### Mandatory Closure Procedure
1. **Audit-Start Sweep**: Before issuing any Tier 3 or Tier 4 verdict, scan recent `AUDIT_LOG_NEURO_RSI.md` entries for all `OPEN` / `IN_PROGRESS` findings and verify whether primary closure evidence now exists.
2. **Evidence-Based Closing**: Transition a finding to `VERIFIED_CLOSED` ONLY after directly verifying the fix; never close based on self-reported status.
3. **Milestone Promotion Gate**: If ANY `BLOCKER` linked to the target milestone remains `OPEN`, milestone promotion (`M*`) MUST be `REJECTED`.
4. **Recurrence Escalation**: If the same finding recurs in 2 consecutive audits, escalate as a systemic process defect (`MAJOR` or `BLOCKER`) and require a mechanical guard (Step 0 assert or verifier check) before closure.
