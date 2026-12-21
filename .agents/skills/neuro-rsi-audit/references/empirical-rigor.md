# Empirical Rigor, Risk, Autonomy & ROI Audit (`references/empirical-rigor.md`)

Load per `SKILL.md §3` (Tier 2: §1, §4; Tier 3: all; Tier 4: §2, §5 as needed). All checks follow `SKILL.md §2` (Evidence-Only Rule): missing measurements MUST be marked `UNVERIFIED`.

## §1 Statistical Rigor & Reproducibility
- **Seeds & Sample Size (`n`)**: Require explicit seed count, exact seed list, and task denominator `n` in both RFC and report JSON.
  - Any superiority claim backed by a single seed or tiny `n` without pre-registered justification MUST be capped at `CONDITIONAL` or `UNVERIFIED`.
- **Dispersion & Paired Deltas**: Require variance reporting alongside point estimates—SD / IQR or 95% confidence interval (bootstrap CI for small/skewed `n`)—plus per-task `paired delta` against `M_0_FAIR`.
- **Multiplicity & Pre-Registration**: Verify multiple-testing correction (e.g., Holm-Bonferroni / FDR) or strict pre-registration when comparing multiple domains, arms, or evolved candidates.
- **Determinism Check**: Confirm same-seed re-execution reproduces metrics within declared stochastic tolerance; flag undocumented nondeterminism with `AUD-YYYYMMDD-NN`.

## §2 Regression & Side-Effect Audit
- **Non-Forgetting & Existing Domains**: Verify performance retention on prior baselines and Non-Forgetting Holdout tasks. If unmeasured, explicitly state `UNVERIFIED (regression untested)` rather than assuming zero regression.
- **System Side-Effects**: Check regressions in:
  - Wall-clock latency (median and tail) and peak GPU VRAM (`<= 5,632 MiB`, `GEMINI.md §3`).
  - Disk footprint, artifact bloat, and newly added third-party dependencies.
  - Backward compatibility of adapters, host ABI, CLI flags, and existing JSON schemas.
- Any silent regression on a frozen/prior capability requires `CONDITIONAL` or `REJECTED / NO-GO` depending on severity.

## §3 Worst-Case & Tail-Risk Audit
Do NOT certify runs from mean score alone. Inspect the worst-performing tail:
- **Tail Latency & Floor Score**: Record p95 / p99 latency, minimum task score, and worst-case `paired delta` vs. baseline.
- **Catastrophic Failures**: Count and inspect crashes, sandbox escape attempts, infinite/degenerate loops, timeout rate, and silent exception swallowing (`except: pass` / fallback masking).
- **Ungrounded Hallucination / False-Positive Rate**: Measure instances where nonexistent functions, specs, or metrics are treated as valid or passing.
- Severe tail failure or ungrounded false-positive risk forces `CONDITIONAL` or `REJECTED / NO-GO` even when mean scores exceed baseline.

## §4 Human-in-the-Loop (HITL) Intervention Count
Audit actual autonomy by counting every human intervention (`hitl_interventions`) from experiment start to completion across 5 categories:
1. Manual prompt edits or hint injections.
2. Manual rescue/patching of failed generated code.
3. Mid-run manual restarts or state resets.
4. Mid-run hyperparameter, budget, or threshold tuning.
5. Cherry-picking runs, seeds, or candidates for reporting.

- **Zero-Intervention Claims**: Any claim of autonomous evolution / zero-intervention RSI requires primary log evidence proving `hitl_interventions == 0`.
- **Mandatory Disclosure**: If `hitl_interventions > 0`, the exact count and categorized breakdown MUST appear in the result table and `AUDIT_LOG_NEURO_RSI.md`; omission triggers instant `REJECTED / NO-GO`.

## §5 Cost & Resource ROI Audit
Evaluate capability gain (`Δscore` and concrete milestone contribution) against realized resource cost:
- **Cost Ledger**: Record wall-clock duration, peak GPU VRAM (`<= 5,632 MiB`), LLM call count, input/output token totals, and estimated API/compute cost.
- **Diminishing Returns Check**: Compare marginal `Δscore` per unit compute/tokens against `M_0_FAIR` and prior iterations.
- **Trigger**: If compute/token spend rises while marginal utility plateaus within noise (CI width), attach `ROI WARNING` and route directly to `strategic-external.md §3` (Quantitative Stop / Pivot Criteria).
