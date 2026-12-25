---
name: neuro-rsi-audit
description: >-
  Tiered independent audit skill for NEURO-RSI code diffs, pre-run RFCs,
  experimental reports, evolved genomes, and strategic governance against
  SPEC_NEURO_RSI.md (§0 North-Star, §1 Six Prohibited Drifts, §2.1 Eight Walls)
  and immutable asset invariants. Uses progressive disclosure: load references/
  modules ONLY as required by the active Audit Tier, and optional scoped
  profiles/ for track-specific breakthrough/drift audits.
---

# NEURO-RSI Independent Audit Skill

Deterministic core gates and tiered routing for independent read-only audits of NEURO-RSI diffs, RFCs, JSON reports, and evolved `solver_genome` / `search_genome` / `meta_agent` artifacts.

## §1 Mandatory Role Boundary (`GEMINI.md §2`)
- Perform read-only inspection, hash verification, and audit judgment ONLY.
- NEVER edit or depend on `rsi/`, `core/`, `audit/`, `app/`, the 39 frozen files (`.ai/SPEC.md`, `git diff v0.5-step5-pass == 0`), immutable 3 files (`rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`), frozen manifests, or past output JSONs.
- Write/append ONLY to `AUDIT_LOG_NEURO_RSI.md` (and `SPEC_NEURO_RSI.md` / `specs/RFC_*.md` only when specification updates are explicitly instructed).

## §2 Evidence-Only Rule (All Tiers)
- Any claim lacking primary evidence—raw command output, exact `file:line`, `git diff`, or SHA-256 (first 12 hex chars)—MUST be marked `UNVERIFIED` and never treated as passing.
- NEVER declare `PASS` or `APPROVED` from inference, summary tables alone, or unexecuted tests.

## §3 Audit Tiering & Reference Loading
Select the active Tier before reading references. NEVER load out-of-tier `references/*.md` files proactively.

| Tier | Trigger / Scope | Required Files | Conditional Reference Load | Output Target |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | **Quick Diff / Code Hygiene** (`/run-workflow` Step 4, no experiment run) | `SKILL.md` (§1–§3, Step 1, Step 2 wiring/diff parts, Step 5) | Load [governance-process.md](./references/governance-process.md) §2 (`SPEC DRIFT`) only if diff touches `SPEC_*.md`, `specs/RFC_*.md`, `.ai/SPEC.md`, or host ABI | Conversation (`APPROVED` / `REJECTED`) |
| **Tier 2** | **Pre-Run Design / RFC Gate** (before implementation or compute spend) | `SKILL.md` (§1–§3, Step 0 all 5 gates, Step 3, Step 5) | Load [empirical-rigor.md](./references/empirical-rigor.md) §1, §4 (pre-registered seeds/`n`/HITL) and [strategic-external.md](./references/strategic-external.md) §1, §3 (baseline freshness, Stop/Pivot) | `AUDIT_LOG_NEURO_RSI.md` + Conversation |
| **Tier 3** | **Full Experiment / Benchmark Audit** (report JSON, evolved genome, benchmark) | `SKILL.md` (all), [empirical-rigor.md](./references/empirical-rigor.md) (all), [governance-process.md](./references/governance-process.md) (§2–§3) | Load [strategic-external.md](./references/strategic-external.md) §1, §3 if claiming `M*` promotion or baseline superiority | `AUDIT_LOG_NEURO_RSI.md` + Conversation (no `PASS` before Dual-Audit) |
| **Tier 4** | **Periodic Strategic & Governance Audit** (milestone / phase transition / health review) | `SKILL.md` (§1–§3, Step 3, Step 5), [governance-process.md](./references/governance-process.md) (all), [strategic-external.md](./references/strategic-external.md) (all) | Load [empirical-rigor.md](./references/empirical-rigor.md) §2, §5 (cumulative regression, ROI) on recent reports if needed | `AUDIT_LOG_NEURO_RSI.md` + `SPEC_NEURO_RSI.md` / RFC proposal if needed |

### §3.1 Local Audit Profiles (`profiles/<id>.md`)
- **Progressive Disclosure & Activation**: Load ZERO files under `profiles/` unless activated by: (1) explicit `profile=<id>` (highest priority), or (2) automatic scope match during Tier 2–4 or `/run-workflow` Step 4 when target files match an `ACTIVE` row's `scope_paths` below.
- **Active Profile Registry**:

| `profile_id` | `status` | `scope_paths` | `file` |
| :--- | :--- | :--- | :--- |
| `m2-unified-core` | `SUPERSEDED` | `ulla/**, scripts/stage0_*, tests/test_ulla_*, tests/test_stage0_*, specs/RFC_m2*` | [m2-unified-core.md](./profiles/m2-unified-core.md) |

- **Core Supremacy & Strict Verdict Composition (AND)**: Profiles are strictening add-ons ONLY; any clause relaxing `SKILL.md` (§1–§2, Step 0–5), `verify_invariants.py`, or immutable assets is void (`MAJOR` / `SPEC DRIFT`). Composition: `PROFILE NO-GO` -> forces `REJECTED / NO-GO`; `LOCAL-DRIFT WARNING` -> caps final verdict at `CONDITIONAL`; `ON-TRACK` -> never upgrades a core `REJECTED`/`CONDITIONAL`/`UNVERIFIED`. Tag profile findings with `AUD-YYYYMMDD-NN [profile:<id>]`. During Read-Only audits, NEVER edit `profiles/*.md`.
- **Edge Cases**: Unregistered/missing `profile=<id>` -> report `UNVERIFIED` and offer numbered options (generic audit vs. new profile). `SUPERSEDED`/`ARCHIVED` profile -> warn and confirm switch to `ACTIVE` (no silent apply). Multiple `ACTIVE` scope overlaps -> emit `WARNING` and apply up to 2 via strict AND or ask user to pick one. Divergence from canonical spec/RFC -> emit `SPEC DRIFT` proposal without editing.
- **On-Demand Construction** (separate maintenance task): (1) Read [\_template.md](./profiles/_template.md) and up to 2–3 canonical track refs, (2) create `profiles/<id>.md` (<= 80 lines), (3) verify Core Supremacy non-relaxation, (4) register in the Registry above and mark superseded profiles `SUPERSEDED`.

## Step-by-Step Audit Procedure

### Step 0: Pre-Run Design, Wiring & Anti-Wrapper Gate (`.agents/rules/scientific-audit.md §1–§2`)
NEVER approve implementation or experiment execution until all 5 gates pass:
1. **Exact Wiring & Observability**: Verify upstream return dict keys and downstream fields (`eval_report`, `history`, `archive`, `domain_contract`, verifier hooks). Require a Step 0 mechanical assert proving zero `None`/dummy telemetry and live downstream consumption (`WIRING FAIL` if stripped/unconsumed).
2. **Computational Graph Substance (Anti-`if`-Wrapper)**: Reject designs that only format prompt text and stack `if-elif` thresholds around 1-shot LLM calls. Verify the mutated execution graph (runtime search, counterexample/test gen, decomposition, external solver/verifier, or verified skill synthesis).
3. **Anti-Inferior-Copy Gate**: Require 1 falsifiable paragraph + quantitative metric proving advantage over a vanilla commercial LLM/IDE on the same base model and strong standard test-time search (`M_0_FAIR`). Otherwise mark `INFERIOR-COPY NO-GO`.
4. **Physical Proposer Isolation**: Confirm the Outer Proposer is physically isolated from the parent dev thread (zero access to chat history, sealed post-mortems, or repo files outside the emitted outer prompt). Reject immediately (`CONTEXT-LEAK NO-GO`) if the parent thread generates candidate code.
5. **Minimal Frozen Host**: Confirm the immutable host provides ONLY minimal primitives (sandboxed exec, raw LLM call, primitive budget enforcement, public/sealed judge) with all strategy logic in the editable 2nd-order module. Reject immediately (`HOST-ADAS NO-GO`) if strategy resides in the host.

### Step 1: One-Command Invariant Verifier
Run [verify_invariants.py](./scripts/verify_invariants.py) against the submitted report JSON (for Tier 1 diffs without JSON, omit `--json` or pair with `.ai/verify.ps1`):
```powershell
python -B -X utf8 .agents/skills/neuro-rsi-audit/scripts/verify_invariants.py --json <report_json_path>
```
Mandatory pass criteria:
- `audit/run_all_audits.py --mode frozen` == PASS (39/39 unmodified)
- Immutable 3 files, frozen manifests, and past JSON SHA-256 match; `audit_rsi_core_purity == True`
- Reported artifact SHA-256 hashes match local files byte-for-byte
- `EvalLeakZero == True` across **100% of emitted prompts** (including cached-resume runs)
- `r2f_holdout_touched == False`, `Peak GPU Total <= 5,632 MiB` (`GEMINI.md §3`), `python_gpu_procs == 0`, `ollama ps == 0.0 MiB`

### Step 2: Direct Visual Anatomy, Wiring & Anti-Cheating Audit (`.agents/rules/scientific-audit.md §1–§2`, `GEMINI.md §2`)
NEVER rely on summary tables or AST counts alone. Directly inspect:
1. **Emitted Prompts**: Verify zero task algorithm hints, zero recipe-hint enumeration, zero OOD leakage, zero `None` telemetry, and zero baseline handicap.
2. **Zero-Tolerance Anti-Cheating (ANY single hit = instant `REJECTED / NO-GO`)**:
   - **Hidden Compute / Asymmetric Budget**: Mechanically assert equal primitive eval/oracle/synthesis counts (`arm_a == arm_b`), with zero hidden internal probes.
   - **Fake LOO / Strawman Baseline Handicap**: Reject in-sample mislabeled as LOO/CV, unregularized self-destructing `M_0`, or missing component ablation vs. a strong classical baseline.
   - **Fake Evolution / Static Array / Context Contamination / Untested Branch**: Reject prompt-ignoring static arrays, external context leaked into evolved code/comments, or unexecuted branches claimed as zero-byte transfer.
   - **Host Manual Edits & Sealed-Set Feedback**: Reject host SHA-256 changes between `M_0_FAIR` and evolution, sealed-set post-mortem host edits, or hardcoded host strategies.
   - **Post-Hoc Benchmark Switching & Unverified Claims**: Reject post-hoc benchmark additions without pre-registration/correction, or unexecuted compatibility claims.
3. **Dual-Audit Separation**: Code/diff hygiene and scientific fairness MUST pass independently before any `PASS` or `READY FOR M*`.
4. **Wiring, Genome Diff & Failures**: Verify live end-to-end signal consumption (`WIRING FAIL`), inspect `unified_diff` for Wall ⑦ bloat or pseudo-structural `if` wrapping (`WRAPPER / BLOAT NO-GO`), and inspect >= 3 failed/low-scoring candidates with exception lines.

### Step 3: Core North-Star & M1→M4 Strategic Alignment (`SPEC_NEURO_RSI.md §0.1–§0.5, §1, §2.1`)
Every experiment/strategic audit report and `AUDIT_LOG_NEURO_RSI.md` entry MUST include a **「北極星・上位目標乖離監査」** section evaluating all 5 checkpoints:
1. **M1→M4 Milestone Progression**: State concrete advancement on §0.5 milestones; flag `DRIFT WARNING` for detached synthetic mini-benchmarks or repeated proofs.
2. **Priority Alignment (`1 > 4 > 2 = 3`)**: Verify 2nd-order recursiveness (1) > non-sycophancy/real-task falsification (4) > concept compression & local autonomy (2 = 3).
3. **End-to-End Real Efficacy**: Separate offline proxy/replay gains from live cross-domain/real-task utility.
4. **Six Prohibited Drifts (§1 ①–⑥) & Eight Walls (§2.1)**: Check all 6 drifts; any real drift triggers `CONDITIONAL` / `DRIFT WARNING` or `REJECTED / NO-GO`.
5. **Anti-Inferior-Copy & Non-`if`-Wrapper Substance**: Confirm genuine verifiable computation/search/falsification superiority over a vanilla commercial LLM/IDE (`WRAPPER NO-GO` / `INFERIOR-COPY NO-GO`).
6. **Local Profile Alignment (when a §3.1 profile is active)**: Immediately after 「北極星・上位目標乖離監査」, execute the active profile's bottleneck alignment, breakthrough contribution rubric, and dead-end regression gates, and output the mandatory **「局所監査（Profile: `<id>`）」** section.

### Step 4: Three-Layer Root Cause & 4-Point Failure Reporting (`.agents/rules/scientific-audit.md §3`)
Classify every failure or shortfall with primary evidence and exact `file:line`:
- **Layer ①**: Implementation / wiring / key-mismatch / crash bug (fix via Step 0 assert; excluded from design-retry count).
- **Layer ②**: Harness observability / environment / budget gap (never misattribute to agent capability).
- **Layer ③**: Architecture / principle / expressivity / data ceiling (route to Stop/Pivot evaluation).

For any failure or shortfall, report all **4 mandatory points** (`.agents/rules/scientific-audit.md §3`):
1. **Observed phenomenon**: exact task, location, and failure event.
2. **Root cause**: strictly separate confirmed evidence from unverified hypotheses.
3. **Causal path**: exact execution chain leading to failure, regression, or miss.
4. **Remediation outlook & limits**: expected mechanism of fix and uncertain/low-impact areas.

### Step 5: Log, Finding ID & Report Format (`GEMINI.md §1`)
- **Verdict Vocabulary**: `APPROVED` / `PASS`, `CONDITIONAL`, `REJECTED` / `NO-GO`, `UNVERIFIED`.
- **Finding ID & Logging**: Assign `AUD-YYYYMMDD-NN` to every unresolved issue and append a concise entry with SHA-256 (first 12 hex chars) to `AUDIT_LOG_NEURO_RSI.md` per the active Tier.
- **Local Profile Attribution (when active)**: Record `Profile: <id>` and the local verdict (`ON-TRACK` / `LOCAL-DRIFT WARNING` / `PROFILE NO-GO`) in both the audit report and `AUDIT_LOG_NEURO_RSI.md`, tagging profile-originated findings with `[profile:<id>]` (for Tier 1 / `/run-workflow` Step 4 when a profile applies, also include `### 局所監査（Profile: <id>）` in Step 5 and enforce the profile's §3–§5 diff gates).
- **Report Structure**: Conclusion first -> Evidence-backed audit results -> Unresolved/critical caveats (with Finding IDs) -> Numbered next-step options with time estimates (`GEMINI.md §1`).
