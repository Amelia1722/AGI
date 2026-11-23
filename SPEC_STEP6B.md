# SPEC_STEP6B.md — OS-Isolated ToolExecutionProtocol (`G7`/`D5`), Execution-Guided Synthesis, OR-Tools/Z3 Dual-Falsification (`G2`), and Long-Term Sleep Compression (`D3`)

## 1. Objective & Scope (Primary Killer Use-Case `G9` ①)
Step 6B delivers the primary v1 killer use-case — a **Verified & Falsified Code / Combinatorial Optimization Agent** operating inside an OS-isolated sandbox — without modifying ANY of the 39 frozen Step 1–5B files or the main Python 3.14 environment:
1. **OS-Isolated `ToolExecutionProtocol` (`G7` / `D5`)**:
   - Subprocess execution with strict wall-clock timeouts, bounded retries, **Dry-Run / Undo transaction logging**, and **pre-execution Safety Shield**.
   - **Windows OS-Level Job Object Isolation**: enforces hard process memory ceilings, active-process limits, and guaranteed process-tree termination on timeout/close (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), combined with **sanitized environment variables** (zero host secret leakage), **isolated temporary working directory**, **dunder-reflection-hardened AST pre-execution shield**, and **Python-level outbound network socket blocking** *(note: adversarial native C-extension threat models require pairing with OS firewall / container `--network=none` isolation)*.
   - **Strict Allowlist Core Immutability Boundary**: ONLY `.sandbox_tmp/` and `sandbox_outputs/` inside the workspace are writable; ALL `core/`, `envs/`, `world_model/`, `audit/`, `scripts/`, `.git/`, root source files, and paths outside the repo are hard-blocked.
2. **External Exact Oracles (`G2` Isolated `.venv_solvers`) + CLIO Dual-Falsification**:
   - Invokes **real OR-Tools CP-SAT** and **real Z3 SMT** inside an isolated Python 3.13 virtual environment (`.venv_solvers`) via JSON stdin/stdout (keeping Python 3.14 `requirements-lock-py314.txt` untouched!), validated up to **300-variable** structured allocation/scheduling stress problems.
   - **Dual-Falsification Loop**:
     - *UNSAT Path*: Extracts minimal Z3 **UNSAT Core** constraint labels and feeds structured conflict diagnosis back to `HypothesisProposer`.
     - *SAT / Optimal Path (Silent Wrong Constraint & Objective Defense)*: Never blindly trusts solver `SAT`/`OPTIMAL`; validates every candidate solution AND objective formulation against an **independent executable specification checker**, rejecting BOTH *Silent Wrong Constraints* (missing constraints) AND *Silent Wrong Objectives* (inverted `min`/`max` sense or omitted objective terms) and repairing them cleanly.
   - Optional **`Lean4OraclePlugin`**: activates automatically when `lean` is present on PATH; non-blocking otherwise.
3. **Solutions A / B / C + `D3` Long-Term Sleep Memory Compression**:
   - **A (`HypothesisProposer` Protocol)**: Separates candidate generation from verification (`DeterministicLocalProposer` for 100% reproducible audits; optional `OllamaEscalationProposer` for System 2 escalation).
   - **B (`VerifiedSkillStructuralRAG`)**: Retrieves structurally similar verified constraint templates & synthesized tools.
   - **C (`ExecutionFeedbackRefiner`)**: Multi-candidate counterexample-driven refinement loop for both code synthesis and solver formulation.
   - **`D3` Sleep Compression & Aging**: Stitch-style deduplication/merging, utility-decay pruning (`max_bank_size`), and context-gated regime partitioning to prevent skill bloat and stale-skill pollution.

## 2. Fair Baselines & Pass Gates (5 Seeds, 95% CI, `pass^3`)
- **Comparison Conditions**:
  1. `single_pass_no_dual_falsify`: Single-shot solver/proposer without UNSAT-core repair or independent spec checker (exposes Silent Wrong Formulations!).
  2. `fixed_enum_baseline`: Fixed enumerative tool/formulation search without structural RAG or counterexample refinement.
  3. `no_rag_ablation`: Dual-falsification + counterexample refinement WITHOUT `VerifiedSkillStructuralRAG`.
  4. `step6b_full`: Full OS-isolated `ToolExecutionProtocol` + `HypothesisProposer` + `VerifiedSkillStructuralRAG` + OR-Tools/Z3 Dual-Falsification + `D3` Sleep Compression.
- **Pass Gates**:
  1. **Silent Wrong Formulation Rate == `0.0%`** on both OR-Tools CP-SAT and Z3 SMT suites (vs `single_pass_no_dual_falsify >= 30%`).
  2. Verified solve accuracy `>= 90%` on unseen Layout Hold-out AND unseen Rule Hold-out optimization & code-synthesis tasks, strictly outperforming `fixed_enum_baseline` and using fewer refinement iterations than `no_rag_ablation`.
  3. All `D5`/`G7` OS-sandbox security tests PASS (timeout kill, env secret isolation, network block, hard core-file write block, Dry-Run/Undo).
  4. `D3` sleep compression maintains bounded bank size (`<= max_bank_size`), `< 5 ms` retrieval latency, and `0%` stale-skill pollution across regimes.
  5. `Overlap == 0`, `FreezeBitExact == True`, `CkptExact == True`, and **39/39 frozen Step 1–5B files unmodified**.
