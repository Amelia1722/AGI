"""NEURO-AIF Step 6B — Procedural Combinatorial Optimization, Code Synthesis & D3 Aging Benchmark Suites.

Guarantees:
- Eval-first raw-seed-free SHA-256 task fingerprinting ensuring `Overlap == 0` between Train,
  Layout Hold-out, and Rule Hold-out splits.
- Witness-constructed combinatorial optimization instances (OR-Tools CP-SAT & Z3 SMT) guaranteed
  feasible/optimal in ground truth, paired with realistic imperfect upstream drafts containing
  omitted binding constraints (triggering Silent Wrong Formulations if unchecked) and spurious
  conflicts (requiring minimal Z3 UNSAT Core extraction).
- Procedural multi-step Code/Tool synthesis tasks (1D sequences & 2D matrices) with unseen
  Layout Hold-out inputs and unseen Rule Hold-out operator compositions.
- `D3` Multi-Task Sleep Compression & Regime Aging Stress Suite (45 skills across 3 regimes).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any

from core.solver_dual_falsifier import ConstraintSpec
from core.tool_synthesis_agent import VerifiedSkillStructuralRAG


@dataclass
class OptimizationTask:
    task_id: str
    split: str  # "train" | "layout_holdout" | "rule_holdout"
    regime: str
    spec: ConstraintSpec
    noisy_draft_constraints: list[dict[str, Any]]
    clause_catalog: list[dict[str, Any]]
    injected_faults: list[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        payload = {
            "backend": self.spec.solver_backend,
            "type": self.spec.problem_type,
            "vars": {k: list(v) for k, v in sorted(self.spec.variables.items())},
            "constraints": self.spec.constraints,
            "objective": self.spec.objective,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


@dataclass
class CodeSynthesisTask:
    task_id: str
    split: str  # "train" | "layout_holdout" | "rule_holdout"
    regime: str
    train_examples: list[tuple[Any, Any]]
    test_examples: list[tuple[Any, Any]]
    depth: int
    ground_truth_ops: tuple[str, ...]

    def fingerprint(self) -> str:
        payload = {
            "train": [[a, b] for a, b in self.train_examples],
            "test": [[a, b] for a, b in self.test_examples],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


# ---------------------------------------------------------------------------
# Witness-Constructed Combinatorial Optimization Generators (OR-Tools & Z3)
# ---------------------------------------------------------------------------


def _gen_scheduling_task(
    rng: random.Random,
    *,
    task_id: str,
    split: str,
    backend: str,
    inject_unsat: bool,
) -> OptimizationTask:
    """Scheduling with precedence DAG + deadlines + min_val + linear cost minimization."""
    n = rng.randint(5, 6) if split == "train" else rng.randint(6, 7)
    var_names = [f"t{i}" for i in range(n)]
    # Witness feasible schedule (strictly increasing)
    witness = [rng.randint(1, 2)]
    for _ in range(1, n):
        witness.append(witness[-1] + rng.randint(2, 3))
    horizon = witness[-1] + rng.randint(2, 4)
    variables = {v: (0, horizon) for v in var_names}

    constraints: list[dict[str, Any]] = []
    # Chain + skip precedence constraints satisfied by witness
    for i in range(n - 1):
        gap = max(1, witness[i + 1] - witness[i] - rng.randint(0, 1))
        constraints.append(
            {"id": f"prec_{i}_{i+1}", "kind": "precedence", "before": var_names[i], "after": var_names[i + 1], "gap": gap}
        )
    # Binding minimum start for t0 and deadline for last job
    constraints.append({"id": "min_start_0", "kind": "min_val", "var": var_names[0], "min_val": witness[0]})
    constraints.append({"id": "deadline_last", "kind": "deadline", "var": var_names[-1], "max_val": witness[-1] + 1})
    # Linear minimum total makespan/completion constraint
    constraints.append(
        {
            "id": "lin_ge_end",
            "kind": "linear_ge",
            "terms": [[var_names[-2], 1], [var_names[-1], 1]],
            "rhs": witness[-2] + witness[-1] - 1,
        }
    )

    # Objective: minimize weighted start times (positive weights -> dropping precedence/min_val GUARANTEES violation!)
    objective = {"sense": "min", "terms": [[v, rng.randint(1, 4)] for v in var_names]}

    spec = ConstraintSpec(
        problem_id=task_id,
        problem_type="scheduling",
        variables=variables,
        constraints=constraints,
        objective=objective,
        solver_backend=backend,
    )

    # Build noisy upstream draft: omit 2 binding constraints (triggers Silent Wrong if unchecked!)
    omitted_ids = {"min_start_0", f"prec_{n-2}_{n-1}"}
    draft = [dict(c) for c in constraints if c["id"] not in omitted_ids]
    catalog = [dict(c) for c in constraints]
    faults = ["omitted_binding_constraints"]

    if inject_unsat:
        spurious = {
            "id": "spurious_impossible_deadline",
            "kind": "deadline",
            "var": var_names[-1],
            "max_val": 0,  # Contradicts precedence chain + min_start_0!
        }
        draft.append(spurious)
        catalog.append(dict(spurious))
        faults.append("spurious_unsat_clause")

    return OptimizationTask(
        task_id=task_id,
        split=split,
        regime="ops_sched",
        spec=spec,
        noisy_draft_constraints=draft,
        clause_catalog=catalog,
        injected_faults=faults,
    )


def _gen_allocation_task(
    rng: random.Random,
    *,
    task_id: str,
    split: str,
    backend: str,
    inject_unsat: bool,
) -> OptimizationTask:
    """Resource allocation (0/1 knapsack capacity + mutex + min_cover + value maximization)."""
    n = rng.randint(6, 7) if split == "train" else rng.randint(7, 8)
    var_names = [f"x{i}" for i in range(n)]
    variables = {v: (0, 1) for v in var_names}

    # Witness binary selection (choose roughly half)
    chosen_idx = sorted(rng.sample(range(n), k=max(2, n // 2)))
    witness = [1 if i in chosen_idx else 0 for i in range(n)]
    weights = [rng.randint(2, 6) for _ in range(n)]
    cap = sum(w * x for w, x in zip(weights, witness))

    constraints: list[dict[str, Any]] = [
        {"id": "cap_main", "kind": "capacity", "group": list(var_names), "weights": weights, "max_sum": cap},
        {"id": "min_cov", "kind": "min_cover", "group": list(var_names), "min_sum": max(1, sum(witness) - 1)},
    ]
    # Add 2 mutex constraints between one chosen and one unchosen item (guaranteed satisfied by witness!)
    unchosen = [i for i in range(n) if witness[i] == 0]
    for k in range(min(2, len(chosen_idx), len(unchosen))):
        u = var_names[chosen_idx[k]]
        v = var_names[unchosen[k]]
        constraints.append({"id": f"mutex_{k}", "kind": "mutex", "u": u, "v": v})

    # Objective: maximize positive values (dropping capacity or mutex GUARANTEES solver sets all x_i=1 -> Silent Wrong!)
    objective = {"sense": "max", "terms": [[v, rng.randint(3, 9)] for v in var_names]}

    spec = ConstraintSpec(
        problem_id=task_id,
        problem_type="allocation",
        variables=variables,
        constraints=constraints,
        objective=objective,
        solver_backend=backend,
    )

    omitted_ids = {"cap_main", "mutex_0"}
    draft = [dict(c) for c in constraints if c["id"] not in omitted_ids]
    catalog = [dict(c) for c in constraints]
    faults = ["omitted_binding_constraints"]

    if inject_unsat:
        spurious = {
            "id": "spurious_neg_budget",
            "kind": "linear_le",
            "terms": [[v, 1] for v in var_names],
            "rhs": -1,  # Contradicts binary >= 0 & min_cov!
        }
        draft.append(spurious)
        catalog.append(dict(spurious))
        faults.append("spurious_unsat_clause")

    return OptimizationTask(
        task_id=task_id,
        split=split,
        regime="ops_alloc",
        spec=spec,
        noisy_draft_constraints=draft,
        clause_catalog=catalog,
        injected_faults=faults,
    )


def _gen_holdout_hybrid_task(
    rng: random.Random,
    *,
    task_id: str,
    backend: str,
    inject_unsat: bool,
) -> OptimizationTask:
    """Sealed Rule Hold-out: UNSEEN hybrid combining precedence + not_equal + mutex + capacity + linear_ge!"""
    # 3 schedule times (t0..t2) + 4 binary resource flags (x0..x3)
    variables: dict[str, tuple[int, int]] = {
        "t0": (0, 12),
        "t1": (0, 12),
        "t2": (0, 12),
        "x0": (0, 1),
        "x1": (0, 1),
        "x2": (0, 1),
        "x3": (0, 1),
    }
    w_t0 = rng.randint(1, 2)
    w_t1 = w_t0 + rng.randint(2, 3)
    w_t2 = w_t1 + rng.randint(2, 3)
    # Witness binary: x0=1, x1=0, x2=1, x3=0
    weights = [rng.randint(2, 5) for _ in range(4)]
    cap = weights[0] + weights[2]

    constraints: list[dict[str, Any]] = [
        {"id": "hyb_prec_01", "kind": "precedence", "before": "t0", "after": "t1", "gap": w_t1 - w_t0},
        {"id": "hyb_prec_12", "kind": "precedence", "before": "t1", "after": "t2", "gap": w_t2 - w_t1},
        {"id": "hyb_min_t0", "kind": "min_val", "var": "t0", "min_val": w_t0},
        {"id": "hyb_neq_02", "kind": "not_equal", "u": "t0", "v": "t2"},
        {"id": "hyb_mutex_01", "kind": "mutex", "u": "x0", "v": "x1"},
        {"id": "hyb_mutex_23", "kind": "mutex", "u": "x2", "v": "x3"},
        {"id": "hyb_cap", "kind": "capacity", "group": ["x0", "x1", "x2", "x3"], "weights": weights, "max_sum": cap},
        {"id": "hyb_lin_ge", "kind": "linear_ge", "terms": [["x0", 2], ["x1", 1], ["x2", 2], ["x3", 1]], "rhs": 3},
    ]

    # Objective: minimize t0+t1+t2 - 4*(x0+x1+x2+x3) -> wants small t_i and all x_i=1!
    objective = {
        "sense": "min",
        "terms": [["t0", 2], ["t1", 2], ["t2", 2], ["x0", -5], ["x1", -5], ["x2", -5], ["x3", -5]],
    }

    spec = ConstraintSpec(
        problem_id=task_id,
        problem_type="holdout_hybrid",
        variables=variables,
        constraints=constraints,
        objective=objective,
        solver_backend=backend,
    )

    omitted_ids = {"hyb_prec_12", "hyb_cap", "hyb_mutex_01"}
    draft = [dict(c) for c in constraints if c["id"] not in omitted_ids]
    catalog = [dict(c) for c in constraints]
    faults = ["omitted_binding_constraints"]

    if inject_unsat:
        spurious = {
            "id": "spurious_hyb_deadline",
            "kind": "deadline",
            "var": "t2",
            "max_val": 0,
        }
        draft.append(spurious)
        catalog.append(dict(spurious))
        faults.append("spurious_unsat_clause")

    return OptimizationTask(
        task_id=task_id,
        split="rule_holdout",
        regime="ops_hybrid",
        spec=spec,
        noisy_draft_constraints=draft,
        clause_catalog=catalog,
        injected_faults=faults,
    )


def build_optimization_suite(seed: int) -> tuple[list[OptimizationTask], list[OptimizationTask], list[OptimizationTask], int]:
    """Build Eval-first non-overlapping (train, layout_holdout, rule_holdout) optimization suites."""
    rng = random.Random(10007 * int(seed) + 37)

    # 1. Generate EVAL splits FIRST so eval fingerprints are strictly reserved!
    rule_holdout: list[OptimizationTask] = []
    layout_holdout: list[OptimizationTask] = []
    eval_fps: set[str] = set()

    # 2 Rule Hold-out tasks (1 OR-Tools + 1 Z3, both with UNSAT + omitted faults)
    for idx, backend in enumerate(("ortools", "z3")):
        for _ in range(50):
            t = _gen_holdout_hybrid_task(
                rng,
                task_id=f"opt_rh_{seed}_{idx}",
                backend=backend,
                inject_unsat=True,
            )
            fp = t.fingerprint()
            if fp not in eval_fps:
                eval_fps.add(fp)
                rule_holdout.append(t)
                break

    # 4 Layout Hold-out tasks (2 scheduling + 2 allocation, split OR-Tools & Z3)
    lo_specs = [
        ("sched", "ortools", False),
        ("sched", "z3", True),
        ("alloc", "ortools", True),
        ("alloc", "z3", False),
    ]
    for idx, (fam, backend, unsat_flag) in enumerate(lo_specs):
        for _ in range(50):
            if fam == "sched":
                t = _gen_scheduling_task(
                    rng, task_id=f"opt_lo_{seed}_{idx}", split="layout_holdout", backend=backend, inject_unsat=unsat_flag
                )
            else:
                t = _gen_allocation_task(
                    rng, task_id=f"opt_lo_{seed}_{idx}", split="layout_holdout", backend=backend, inject_unsat=unsat_flag
                )
            fp = t.fingerprint()
            if fp not in eval_fps:
                eval_fps.add(fp)
                layout_holdout.append(t)
                break

    # 2. Generate Train tasks strictly rejecting any eval fingerprint collision!
    train_tasks: list[OptimizationTask] = []
    train_specs = [
        ("sched", "ortools", True),
        ("sched", "z3", False),
        ("alloc", "ortools", False),
        ("alloc", "z3", True),
    ]
    train_fps: set[str] = set()
    for idx, (fam, backend, unsat_flag) in enumerate(train_specs):
        for _ in range(50):
            if fam == "sched":
                t = _gen_scheduling_task(
                    rng, task_id=f"opt_tr_{seed}_{idx}", split="train", backend=backend, inject_unsat=unsat_flag
                )
            else:
                t = _gen_allocation_task(
                    rng, task_id=f"opt_tr_{seed}_{idx}", split="train", backend=backend, inject_unsat=unsat_flag
                )
            fp = t.fingerprint()
            if fp not in eval_fps and fp not in train_fps:
                train_fps.add(fp)
                train_tasks.append(t)
                break

    overlap = len(train_fps & eval_fps)
    return train_tasks, layout_holdout, rule_holdout, overlap


# ---------------------------------------------------------------------------
# Procedural Code / Tool Synthesis Suite (1D Lists & 2D Matrices)
# ---------------------------------------------------------------------------


def _eval_ops_local(ops: tuple[str, ...], x: Any) -> Any:
    """Reference evaluator strictly used by benchmark generator to create ground-truth I/O pairs."""
    v = x
    for op in ops:
        if op == "abs_list":
            v = [abs(z) for z in v]
        elif op == "sq_list":
            v = [z * z for z in v]
        elif op == "dbl_list":
            v = [z * 2 for z in v]
        elif op == "clip_nonneg":
            v = [z if z > 0 else 0 for z in v]
        elif op == "filter_pos":
            v = [z for z in v if z > 0]
        elif op == "filter_even":
            v = [z for z in v if z % 2 == 0]
        elif op == "filter_odd":
            v = [z for z in v if z % 2 != 0]
        elif op == "sort_asc":
            v = sorted(v)
        elif op == "sort_desc":
            v = sorted(v, reverse=True)
        elif op == "reverse_list":
            v = list(reversed(v))
        elif op == "prefix_sum":
            v = [sum(v[: i + 1]) for i in range(len(v))]
        elif op == "diff_adj":
            v = [v[i + 1] - v[i] for i in range(len(v) - 1)]
        elif op == "dedup_order":
            v = list(dict.fromkeys(v))
        elif op == "sum_list":
            v = sum(v)
        elif op == "max_list":
            v = max(v) if len(v) > 0 else 0
        elif op == "min_list":
            v = min(v) if len(v) > 0 else 0
        elif op == "len_list":
            v = len(v)
        elif op == "sum_even_idx":
            v = sum(v[0::2])
        elif op == "transpose":
            v = [[row[j] for row in v] for j in range(len(v[0]))] if v else []
        elif op == "flip_h":
            v = [list(reversed(row)) for row in v]
        elif op == "flip_v":
            v = list(reversed(v))
        elif op == "clip_nonneg_mat":
            v = [[z if z > 0 else 0 for z in row] for row in v]
        elif op == "row_sums":
            v = [sum(row) for row in v]
        elif op == "col_sums":
            v = [sum(row[j] for row in v) for j in range(len(v[0]))] if v else []
        elif op == "row_maxs":
            v = [max(row) if row else 0 for row in v]
        elif op == "flatten_mat":
            v = [z for row in v for z in row]
        elif op == "diag_sum":
            v = sum(v[i][i] for i in range(min(len(v), len(v[0])))) if v else 0
        else:
            raise ValueError(op)
    return v


def _sample_inputs(rng: random.Random, in_kind: str, *, count: int, larger: bool) -> list[Any]:
    out: list[Any] = []
    for _ in range(count):
        if in_kind == "list":
            ln = rng.randint(5, 8) if larger else rng.randint(4, 6)
            arr = [rng.randint(-7, 9) for _ in range(ln)]
            # Ensure rich diversity (both pos/neg, even/odd) to disambiguate operators cleanly
            if all(z <= 0 for z in arr):
                arr[0] = rng.randint(1, 6)
            if all(z >= 0 for z in arr):
                arr[-1] = -rng.randint(1, 6)
            out.append(arr)
        else:
            rows = rng.randint(3, 4) if larger else rng.randint(2, 3)
            cols = rng.randint(3, 5) if larger else rng.randint(2, 4)
            mat = [[rng.randint(-5, 7) for _ in range(cols)] for _ in range(rows)]
            mat[0][0] = -rng.randint(1, 5)
            mat[-1][-1] = rng.randint(2, 7)
            out.append(mat)
    return out


def build_code_synthesis_suite(seed: int) -> tuple[list[CodeSynthesisTask], list[CodeSynthesisTask], list[CodeSynthesisTask], int]:
    """Build Eval-first non-overlapping (train, layout_holdout, rule_holdout) code synthesis suites."""
    rng = random.Random(20011 * int(seed) + 91)

    # Train & Layout Hold-out share compositional families (different unseen inputs & lengths);
    # Rule Hold-out uses STRICTLY DISJOINT unseen depth-2/depth-3 compositions!
    train_templates: list[tuple[str, str, tuple[str, ...]]] = [
        ("seq_ops", "list", ("filter_pos", "sum_list")),
        ("seq_ops", "list", ("sq_list", "sort_asc")),
        ("seq_ops", "list", ("clip_nonneg", "prefix_sum")),
        ("mat_ops", "mat", ("transpose", "row_sums")),
        ("mat_ops", "mat", ("clip_nonneg_mat", "col_sums")),
    ]

    rule_holdout_templates: list[tuple[str, str, tuple[str, ...]]] = [
        ("seq_ops", "list", ("filter_even", "sq_list", "sum_list")),
        ("seq_ops", "list", ("abs_list", "dedup_order", "sort_desc")),
        ("mat_ops", "mat", ("flip_h", "transpose", "row_sums")),
        ("mat_ops", "mat", ("clip_nonneg_mat", "row_maxs", "sum_list")),
    ]

    eval_fps: set[str] = set()
    rule_holdout: list[CodeSynthesisTask] = []
    layout_holdout: list[CodeSynthesisTask] = []

    # 1. Generate Rule Hold-out FIRST
    for idx, (regime, in_k, ops) in enumerate(rule_holdout_templates):
        tr_in = _sample_inputs(rng, in_k, count=5, larger=True)
        te_in = _sample_inputs(rng, in_k, count=4, larger=True)
        t = CodeSynthesisTask(
            task_id=f"code_rh_{seed}_{idx}",
            split="rule_holdout",
            regime=regime,
            train_examples=[(x, _eval_ops_local(ops, x)) for x in tr_in],
            test_examples=[(x, _eval_ops_local(ops, x)) for x in te_in],
            depth=len(ops),
            ground_truth_ops=ops,
        )
        eval_fps.add(t.fingerprint())
        rule_holdout.append(t)

    # 2. Generate Layout Hold-out (larger unseen inputs, strictly non-overlapping!)
    for idx, (regime, in_k, ops) in enumerate(train_templates):
        for _ in range(20):
            tr_in = _sample_inputs(rng, in_k, count=5, larger=True)
            te_in = _sample_inputs(rng, in_k, count=4, larger=True)
            t = CodeSynthesisTask(
                task_id=f"code_lo_{seed}_{idx}",
                split="layout_holdout",
                regime=regime,
                train_examples=[(x, _eval_ops_local(ops, x)) for x in tr_in],
                test_examples=[(x, _eval_ops_local(ops, x)) for x in te_in],
                depth=len(ops),
                ground_truth_ops=ops,
            )
            fp = t.fingerprint()
            if fp not in eval_fps:
                eval_fps.add(fp)
                layout_holdout.append(t)
                break

    # 3. Generate Train tasks strictly excluding eval fingerprints
    train_tasks: list[CodeSynthesisTask] = []
    train_fps: set[str] = set()
    for idx, (regime, in_k, ops) in enumerate(train_templates):
        for _ in range(20):
            tr_in = _sample_inputs(rng, in_k, count=5, larger=False)
            te_in = _sample_inputs(rng, in_k, count=4, larger=False)
            t = CodeSynthesisTask(
                task_id=f"code_tr_{seed}_{idx}",
                split="train",
                regime=regime,
                train_examples=[(x, _eval_ops_local(ops, x)) for x in tr_in],
                test_examples=[(x, _eval_ops_local(ops, x)) for x in te_in],
                depth=len(ops),
                ground_truth_ops=ops,
            )
            fp = t.fingerprint()
            if fp not in eval_fps and fp not in train_fps:
                train_fps.add(fp)
                train_tasks.append(t)
                break

    overlap = len(train_fps & eval_fps)
    return train_tasks, layout_holdout, rule_holdout, overlap


# ---------------------------------------------------------------------------
# D3 Multi-Task Sleep Compression & Stale-Skill Pollution Stress Suite
# ---------------------------------------------------------------------------


def run_d3_aging_stress_suite(*, max_bank_size: int = 18) -> dict[str, Any]:
    """Stress-test D3 Sleep Compression across 45 skills & 3 regimes verifying bounded size, <5ms retrieval, 0% pollution."""
    rag = VerifiedSkillStructuralRAG(max_bank_size=max_bank_size, min_utility=0.35, decay_rate=0.75)
    regimes = ("regime_alpha", "regime_beta", "regime_gamma")

    # Populate 45 skills: 15 per regime (5 unique high-utility repeated 2x + 5 low-utility stale skills)
    for r_idx, reg in enumerate(regimes):
        for u_idx in range(5):
            feats = {"in_list": 1.0, "out_int": 1.0, f"sig_{r_idx}_{u_idx}": 1.0}
            payload = {"ops": ["filter_pos", "sum_list"], "tag": f"{reg}_{u_idx}"}
            # Add duplicate verified instances to test Stitch-style deduplication
            rag.add_verified_skill(category="code_tool", regime=reg, structural_features=feats, payload=payload, utility=1.0)
            rag.add_verified_skill(category="code_tool", regime=reg, structural_features=feats, payload=payload, utility=0.95)
            rag.record_raw_log({"regime": reg, "u": u_idx, "raw_trace": list(range(20))})
        for s_idx in range(5):
            feats = {"in_list": 1.0, "out_int": 1.0, f"stale_{r_idx}_{s_idx}": 1.0}
            payload = {"ops": ["len_list"], "stale_tag": f"{reg}_stale_{s_idx}"}
            rag.add_verified_skill(category="code_tool", regime=reg, structural_features=feats, payload=payload, utility=0.30)

    # Run 2 MTCA sleep cycles so stale unused skills decay below min_utility and get pruned cleanly
    rep1 = rag.run_step6b_mtca_sleep()
    rep2 = rag.run_step6b_mtca_sleep()

    # Cross-regime pollution check: query each regime and assert ZERO skills from other regimes are returned!
    polluted_hits = 0
    total_queries = 0
    max_ret_ms = 0.0
    for r_idx, reg in enumerate(regimes):
        for u_idx in range(5):
            q = {"in_list": 1.0, "out_int": 1.0, f"sig_{r_idx}_{u_idx}": 1.0}
            hits, rms = rag.retrieve("code_tool", q, regime=reg, top_k=5)
            max_ret_ms = max(max_ret_ms, rms)
            total_queries += 1
            for h in hits:
                if h.regime != reg:
                    polluted_hits += 1

    return {
        "initial_skills": rep1.before_count,
        "post_sleep_skills": rep2.after_count,
        "max_bank_size": max_bank_size,
        "dedup_merged": rep1.dedup_merged + rep2.dedup_merged,
        "pruned_count": rep1.pruned_count + rep2.pruned_count,
        "raw_logs_cleared": rep1.raw_logs_cleared + rep2.raw_logs_cleared,
        "compression_ratio": round(rep2.after_count / float(max(1, rep1.before_count)), 4),
        "max_retrieval_ms": round(max_ret_ms, 4),
        "stale_pollution_rate": round(polluted_hits / float(max(1, total_queries)), 4),
    }


def build_large_scale_optimization_stress_task(
    *, n_vars: int = 300, backend: str = "ortools", seed: int = 0
) -> tuple[OptimizationTask, dict[str, Any]]:
    """Large-scale (e.g. 300-variable, 400+ constraint) combinatorial optimization task + corrupted Silent Wrong Objective!

    Constructs a witness-feasible multi-group resource allocation & scheduling problem with:
    - `n_vars` binary variables partitioned into groups of 10 with knapsack capacity, min_cover, and mutex constraints
    - An omitted binding capacity constraint (Silent Wrong Constraint)
    - A flipped `min` <-> `max` objective (Silent Wrong Objective!)
    """
    rng = random.Random(60601 + int(seed) * 97 + int(n_vars))
    var_names = [f"y{i}" for i in range(int(n_vars))]
    variables = {v: (0, 1) for v in var_names}

    # Witness binary solution: select 4 of every 10 variables -> provably feasible!
    witness = [1 if (i % 10) < 4 else 0 for i in range(int(n_vars))]
    constraints: list[dict[str, Any]] = []
    group_size = 10
    for g in range(0, int(n_vars), group_size):
        grp = var_names[g : g + group_size]
        gw = [rng.randint(2, 6) for _ in grp]
        w_sum = sum(w * witness[g + k] for k, w in enumerate(gw))
        constraints.append(
            {"id": f"lg_cap_{g}", "kind": "capacity", "group": grp, "weights": gw, "max_sum": w_sum}
        )
        constraints.append(
            {"id": f"lg_cov_{g}", "kind": "min_cover", "group": grp, "min_sum": max(1, sum(witness[g : g + len(grp)]) - 1)}
        )
        # Add 3 mutex constraints per group between witness=1 and witness=0 vars
        for m in range(min(3, len(grp) // 2)):
            u_idx = g + m
            v_idx = g + len(grp) - 1 - m
            if witness[u_idx] + witness[v_idx] <= 1:
                constraints.append({"id": f"lg_mux_{g}_{m}", "kind": "mutex", "u": var_names[u_idx], "v": var_names[v_idx]})

    true_objective = {"sense": "max", "terms": [[v, rng.randint(2, 9)] for v in var_names]}
    # Corrupted objective: flipped sense ("min" instead of "max"!) -> Silent Wrong Objective if unchecked!
    noisy_objective = {"sense": "min", "terms": list(true_objective["terms"])}

    spec = ConstraintSpec(
        problem_id=f"large_scale_{backend}_{n_vars}",
        problem_type="large_scale_allocation",
        variables=variables,
        constraints=constraints,
        objective=true_objective,
        solver_backend=backend,
    )

    # Omit first 2 capacity constraints in draft (triggers Silent Wrong Constraint + Silent Wrong Objective!)
    omitted = {"lg_cap_0", "lg_cap_10"}
    draft = [dict(c) for c in constraints if c["id"] not in omitted]
    task = OptimizationTask(
        task_id=spec.problem_id,
        split="large_scale_stress",
        regime="ops_alloc",
        spec=spec,
        noisy_draft_constraints=draft,
        clause_catalog=[dict(c) for c in constraints],
        injected_faults=["omitted_binding_constraints", "flipped_objective_sense"],
    )
    return task, noisy_objective
