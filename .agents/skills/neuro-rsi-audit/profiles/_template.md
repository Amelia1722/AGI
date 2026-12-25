# Local Audit Profile Template (`profiles/<id>.md`, max 80 lines)

## Metadata
- `profile_id`: `<kebab-case-id>`
- `target_milestone`: `<M1|M2|M3|M4>`
- `status`: `ACTIVE` (`ACTIVE` | `SUPERSEDED` | `ARCHIVED`)
- `scope_paths`: `<comma-separated glob patterns>`
- `canonical_refs`: `<up to 3 canonical spec/RFC files>`
- `required_min_tier`: `Tier 1 (diff), Tier 2 (design/RFC), Tier 3 (experiment)`

## §1 Core Supremacy Clause
Strictening add-on ONLY. NEVER relax or bypass `SKILL.md` (§1–§2, Step 0–5), `verify_invariants.py`, immutable assets, Anti-Cheating, Evidence-Only, or Tier gates; any relaxing clause is void (`MAJOR` / `SPEC DRIFT`).

## §2 Track Mission & Breakthrough Bottleneck
- Bottleneck 1: `<concrete falsifiable bottleneck to break in current phase>`
- Bottleneck 2: `<next concrete milestone gate after Bottleneck 1 passes>`

## §3 Scope Alignment & Anti-Drift Gates
- **Local Drift (`LOCAL-DRIFT WARNING` -> caps verdict at `CONDITIONAL`)**:
  - `<work detached from current bottleneck, premature next-phase work, or unfalsifiable side-quest>`
- **Dead-End Regression (`PROFILE NO-GO` -> forces `REJECTED / NO-GO`)**:
  - `<rejected approach #1 synced with canonical_refs>`
  - `<rejected approach #2 synced with canonical_refs>`

## §4 Breakthrough Contribution Rubric
1. **Experiment / Falsification**: Real contribution = fair baseline comparison targeting §2 bottleneck with falsifiable pass/kill outcome; Wasteful = proxy tweak or asymmetric budget without bottleneck test.
2. **Core Implementation / Verification**: Real contribution = minimal wiring/tests directly unblocking §2; Wasteful = speculative refactor, wrapper bloat, or premature optimization.
3. **Theory / RFC Construction**: Real contribution = explicit mechanism, falsifiable predictions, and numeric Kill Criteria; Wasteful = abstract framing without testable predictions.

## §5 Local Hard Gates & Kill Criteria
- Hard Gate 1: `<mandatory symmetry, control group, or resource cap -> violation = PROFILE NO-GO>`
- Kill Criterion 1: `<quantitative stop/pivot trigger>`

## §6 Output Block & Retirement Trigger
- **Mandatory Output Block** (appended after Step 3 North-Star section):
  - `### 局所監査（Profile: <profile_id>）`: Local Verdict (`ON-TRACK` | `LOCAL-DRIFT WARNING` | `PROFILE NO-GO`), Bottleneck Alignment, Dead-End Check, Findings (`AUD-YYYYMMDD-NN [profile:<profile_id>]`).
- **Retirement Trigger**: Transition `status` to `SUPERSEDED` (or `ARCHIVED`) upon milestone promotion approval or official RFC pivot.
