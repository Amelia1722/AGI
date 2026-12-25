# Local Audit Profile: M2 Unified Core (`m2-unified-core`)

## Metadata
- `profile_id`: `m2-unified-core`
- `target_milestone`: `M2`
- `status`: `SUPERSEDED`
- `scope_paths`: `ulla/**, scripts/stage0_*, tests/test_ulla_*, tests/test_stage0_*, specs/RFC_m2*`
- `canonical_refs`: `.ai/SPEC.md §4, neuro_rsi_m2_pivot_master_summary.md (§9-§11)`
- `required_min_tier`: `Tier 1 (diff), Tier 2 (design/RFC), Tier 3 (experiment)`

## §1 Core Supremacy Clause
Strictening add-on ONLY. NEVER relax or bypass `SKILL.md` (§1–§2, Step 0–5), `verify_invariants.py`, immutable assets, Anti-Cheating, Evidence-Only, or Tier gates; any relaxing clause is void (`MAJOR` / `SPEC DRIFT`).

## §2 Track Mission & Breakthrough Bottleneck
- **Current Baseline (Phase 4/5A/5B -> M2 v5 8-Head Symbolic AST)**: `G-M4-1/3 PASS`, `G-M4-2 FAIL` after `BP-RMSProp` fairness fix, `G-M4-4` (`RTX 3080` PyTorch/CUDA/`safetensors`/VRAM `<= 5,632 MiB`) `PENDING_LOCAL_RTX3080`; Phase 5A (`ulla/rssm_dynamics_adapter.py`, frozen `FactorizedCIBRSSM` unmodified, `z_exo` isolated) and Phase 5B (`evolved_align`) established; main M2 thrust pivoted to unrestricted 8-head 2nd-order Symbolic AST evolution (`m2_evolved_core_v3.py`, sign-symmetric 8D meta-env, 0-byte transfer across 4 unseen benchmarks × 3 evolution seeds).
- **Active Breakthrough Bottlenecks (§11.4)**:
  1. **Compute Budget Under-Utilization**: `prog_adapt` leaves 22%–36% of allowed token-bucket compute unused, blocking `p_holm < 0.01` cumulative-loss wins vs. `BP_RMSProp`.
  2. **Multi-Seed Stability**: Stage-2 budget shortfall causes seed collapse to library-off (`c1_l0`), dragging 3-seed means.
  3. **Self-Referential Closure (§3.2) & Local RTX 3080 Verification (`G-M4-4`)**: Next-stage gates after CPU M2 breakthrough.

## §3 Scope Alignment & Anti-Drift Gates
- **Dead-End Regression (ANY hit = instant `PROFILE NO-GO` -> `REJECTED / NO-GO`, synced with `.ai/SPEC.md §4` & `§11`)**:
  1. Reverting to, depending on, or patching quarantined legacy M2-v2..v15 (`archive/m2_legacy_v2_to_v15/`) or `m2_cg`.
  2. Unbounded append-only accumulation lacking the 3-stage lifecycle (`Tentative -> Protected -> Consolidation/Pruning`).
  3. Continuous Softmax weight averaging of crystallized modules instead of discrete competitive selection.
  4. Reverting to ULLA KP-only non-BP track or external `m2_sidecar` (`d_in <= 64`) framing.
  5. Reintroducing rejected `Meta-MLP` (OOD collapse; AST-only) or single-objective Greedy GP (library-off local optimum collapse).
  6. Reintroducing hardcoded `0.45` safety valves or template-based mutations that distort unrestricted 2nd-order AST evolution.
- **Unverified Promotion Drift**: Claiming `OFFICIAL_GM4_PASS` or `READY FOR M3` without local RTX 3080 `G-M4-4 = PASS` or multi-seed `p_holm < 0.01` wins vs. fair `BP_RMSProp` = `PROFILE NO-GO`.

## §4 Breakthrough Contribution Rubric
1. **Experiment / Falsification**: Real contribution = fair 8-head AST ablations or multi-seed 4-benchmark audits attacking `prog_adapt` under-utilization, `c1_l0` seed collapse, or `G-M4-4` RTX 3080 verification under token-bucket parity; Wasteful (`LOCAL-DRIFT WARNING`) = single-seed cherry-picks, fixed 1st-order tuning, or step-capped starvation sweeps.
2. **Core Implementation / Verification**: Real contribution = minimal `ulla/` / AST wiring, `bc1/bc2` parity fixes, token-bucket enforcement, `z_exo` isolation, or Step 0 assertions directly serving §2 bottlenecks; Wasteful (`LOCAL-DRIFT WARNING`) = speculative refactor or wrapper bloat detached from M2 bottlenecks.
3. **Theory / RFC Construction**: Real contribution = falsifiable designs for `prog_adapt` utilization, QD/co-evolution seed stability, or §3.2 self-referential closure with Kill Criteria; Wasteful (`LOCAL-DRIFT WARNING`) = abstract narrative lacking testable predictions or Kill Criteria.

## §5 Local Hard Gates & Kill Criteria
- **Hard Gates (ANY violation = `PROFILE NO-GO`)**:
  - **Amortized Token-Bucket Equal-Compute Contract** (`total <= T * rate`, zero hidden probes) and exact `bc1/bc2` bias-correction parity with `BP_RMSProp`.
  - All mandatory live controls present (`BP_RMSProp`, `BP_ULLA_Reset`, `Human_DualCore`, `G0`) under 0-byte transfer and multi-seed evaluation (`p_holm < 0.01`).
  - Zero `pickle` / `torch.save` / `torch.load` (`safetensors` + JSON only), `Peak GPU Total <= 5,632 MiB`, frozen `FactorizedCIBRSSM` unmodified, and strict `z_exo` isolation.
- **Kill Criteria**: If unrestricted 8-head AST fails to close the `prog_adapt` budget gap and beat `BP_RMSProp` (`p_holm < 0.01`) across unseen domains after clean Layer ①/② verification, trigger Layer ③ Stop/Pivot review.

## §6 Output Block & Retirement Trigger
- **Mandatory Output Block**: Output `### 局所監査（Profile: m2-unified-core）` immediately after Step 3 North-Star section (or in Step 5 for Tier 1) with Local Verdict (`ON-TRACK` | `LOCAL-DRIFT WARNING` | `PROFILE NO-GO`), §2 Bottleneck Check, Dead-End Check (6 items), and `AUD-YYYYMMDD-NN [profile:m2-unified-core]` findings.
- **Retirement Trigger**: Set `status: SUPERSEDED` upon M2 promotion (`READY FOR M3`) approval or official RFC confirming an M2 pivot.
