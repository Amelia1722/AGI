# Strategic & External Reality Audit (`references/strategic-external.md`)

Load per `SKILL.md §3` (Tier 2: §1, §3; Tier 3: §1, §3 conditionally; Tier 4: all). Prevents internal local optima, outdated baselines, and sunk-cost continuation.

## §1 Baseline Staleness Audit
Verify that comparison baselines (`M_0`, `M_0_FAIR`, and external reference methods) remain current and competitive:
- **Frontier & Open-Weight Parity**: Check whether `M_0_FAIR` reflects current commercial frontier LLM/IDE workflows (ChatGPT / Claude Code / Cursor), recent open-weight models, and standard test-time search (Reflexion, Best-of-N, Tree Search, verifier-guided repair).
- **Equal-Footed Comparison**: Confirm baselines receive fair regularization, standard prompting, and identical primitive compute/token budgets.
- **Verdict Impact**:
  - Claiming superiority solely by beating an outdated, unregularized, or weak baseline triggers **`STALE BASELINE WARNING`**.
  - For any `M*` milestone promotion or external superiority claim, an unresolved `STALE BASELINE WARNING` caps the verdict at `CONDITIONAL` (or `REJECTED / NO-GO` if baseline handicapping is confirmed under `SKILL.md` Step 2).

## §2 External Trend & Assumption Re-Evaluation
Periodically re-test the core assumptions in `SPEC_NEURO_RSI.md` against external model and research progress:
- **Core Assumptions to Audit**:
  1. Local model reasoning ceilings and VRAM-bounded (`<= 5,632 MiB`) feasibility.
  2. Structural comparative advantage of 2nd-order self-modification over 1st-order prompting, tool use, or standard test-time search.
  3. Division of labor between evolved 2nd-order code and external deterministic verifiers/solvers.
- **Action on Invalidated Assumptions**: If an assumption is falsified or rendered obsolete by external advances, do NOT patch around it in experiment code—file a `SPEC_NEURO_RSI.md` / `specs/RFC_*.md` revision proposal with primary evidence.

## §3 Quantitative Stop / Pivot Criteria
Enforce objective continuation gates to cut sunk costs immediately. Pre-registered RFC thresholds take precedence; otherwise apply these default triggers:
1. **Consecutive Layer ③ Ceiling**: After eliminating Layer ① (implementation/wiring) and Layer ② (harness/observability) defects, 2 consecutive design iterations still fail to beat `M_0_FAIR` or pre-registered targets with statistical significance.
2. **Anti-Inferior-Copy Failure**: The approach fails to demonstrate structural advantage over a standard commercial LLM/IDE workflow on the same base model.
3. **ROI Collapse**: Consuming `>= 50%` of the allocated compute/token budget yields a capability gain smaller than measurement noise (CI width) or triggers `ROI WARNING` (`empirical-rigor.md §5`).

### Mandatory Response When Triggered
- Issue **`STOP / PIVOT RECOMMENDED`** immediately—do NOT approve further parameter tweaks on the same computation graph.
- Present numbered options (`GEMINI.md §1`) covering: (1) a concrete alternative computation graph, (2) scope reduction / RFC pivot, or (3) clean track termination.
