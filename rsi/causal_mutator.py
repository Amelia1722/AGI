"""NEURO-RSI Phase R1a v2 — Wake-Sleep Dual-Genome Mutator, Train-Only Repair & MDL Gate (`rsi/causal_mutator.py`).

Implements Phase R1a v2 (SPEC §5.5) with ZERO human hand-written solver catalogs:
1. Wake-Sleep 2-Stage Separation:
   - Wake: focused causal diagnosis over 1-2 unsolved Tier 0-1 tasks (same input-shape class) to evolve
     general induction strategies (`_strategy_*`) in `solver_genome.py` incrementally (+1 train task stepping stones).
   - Sleep: once `>= 2` Tier 0-1 tasks are solved, refactor shared algorithmic structure from multiple solved
     strategies/solutions into a reusable `concept_lib.py` abstraction strictly gated by Gate 1 MDL (`reuse >= 2`).
2. Train-Only In-Generation Execution Repair (`max_repair_rounds <= 2`, $K <= 3$ total attempts):
   - Feeds ONLY the candidate's own code and Tier 0-1 public execution/verifier feedback (`EvalLeak == 0`).
3. P0-2 / P2-1 Strict Fairness:
   - `causal_llm` and `random_mutation_dgm_like` share IDENTICAL `proposal_temperature`, IDENTICAL Wake/Sleep rhythm,
     IDENTICAL max LLM call budget per generation (`proposals_per_gen * (1 + max_repair_rounds)`), and IDENTICAL
     dual-edit parser/merger — differing ONLY in parent selection and causal/repair feedback supply.
4. `no_llm_pure_search`: ZERO LLM calls — bottom-up Observational-Equivalence (OE) expression-tree search strictly
   over `concept_lib.py` seed primitives + Plotkin Anti-Unification MDL abstraction mining.

IRON AUDIT GUARANTEES (SPEC §1, §5.4, §5.5):
- ZERO hand-authored concept/solver catalog dictionaries or templates.
- ZERO imports from `app/`, ZERO `pickle`, ZERO references to external arena modules, ZERO Tier 2/3 knowledge.
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import httpx

from rsi.constitution import audit_rsi_candidate_ast
from rsi.genome_archive import GenomeRecord, ast_node_complexity, extract_top_level_functions
from rsi.task_protocol import BlindTaskView, FailureCategory, FalsificationSignal, VerificationVerdict

_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "collections",
        "itertools",
        "functools",
        "bisect",
        "heapq",
        "fractions",
        "decimal",
        "operator",
        "typing",
        "dataclasses",
        "statistics",
        "copy",
        "re",
    }
)

_SEED_SOLVER_RESERVED_FNS: frozenset[str] = frozenset(
    {"_canon", "_fits_all_train", "_seed_synthesize_solution", "synthesize_solution"}
)


# ==============================================================================
# 0. P2-1 Shared Temperature Schedule (100% Identical Across Causal & Random!)
# ==============================================================================


def proposal_temperature(attempt_idx: int, repair_round: int = 0) -> float:
    """Strictly identical deterministic temperature schedule for BOTH `causal_llm` and `random_mutation_dgm_like`."""
    base = 0.25 + 0.15 * (int(attempt_idx) % 3)
    return round(min(0.65, base + 0.10 * int(repair_round)), 2)


def default_proposer_timeout(proposer_backend: str) -> float:
    """Default per-call proposer timeout (P2-B): 180s for CLI backends (`agy`/`codex`), 75s for local `ollama`."""
    return 180.0 if proposer_backend in ("agy", "codex") else 75.0


# ==============================================================================
# 1. Causal Failure Diagnosis (STRICTLY Train Tier 0-1 Blind Feedback Only!)
# ==============================================================================


@dataclass
class CausalDiagnosis:
    """Domain-agnostic causal diagnosis derived strictly from Tier 0-1 train verdicts."""

    dominant_category: FailureCategory
    category_counts: dict[str, int]
    failed_task_ids: list[str]
    solved_task_ids: list[str]
    observed_input_shapes: list[str]
    public_feedback_samples: list[dict[str, Any]]
    failed_blind_traces: list[dict[str, Any]] = field(default_factory=list)
    structural_deficits: list[str] = field(default_factory=list)


def _classify_input_shape(view: BlindTaskView) -> str:
    if not view.train_examples:
        return "unknown"
    x0 = view.train_examples[0].inp
    y0 = view.train_examples[0].out
    in_t = "int" if isinstance(x0, int) else ("list_int" if isinstance(x0, list) and all(isinstance(v, int) for v in x0) else "nested")
    out_t = "int" if isinstance(y0, int) else "list"
    if in_t == "list_int":
        lens = {len(e.inp) for e in view.train_examples if isinstance(e.inp, list)}
        if len(lens) == 1:
            return f"fixed_vec_{next(iter(lens))}_to_{out_t}"
        return f"var_seq_to_{out_t}"
    return f"{in_t}_to_{out_t}"


def diagnose_train_failures(
    train_views: Sequence[BlindTaskView],
    verdicts: Sequence[VerificationVerdict],
) -> CausalDiagnosis:
    """Analyze Tier 0-1 training verdicts into the 4 canonical causal failure categories."""
    view_by_id = {v.task_id: v for v in train_views}
    counts: dict[str, int] = {
        FailureCategory.EXPRESSIVITY_GAP.value: 0,
        FailureCategory.SEARCH_EXPLOSION.value: 0,
        FailureCategory.OVERFIT_FALSIFIED.value: 0,
        FailureCategory.BLIND_SPOT.value: 0,
        FailureCategory.SYNTAX_OR_SHIELD.value: 0,
    }
    failed_ids: list[str] = []
    solved_ids: list[str] = []
    shapes: set[str] = set()
    fb_samples: list[dict[str, Any]] = []
    failed_blind_traces: list[dict[str, Any]] = []
    deficits: set[str] = set()

    for verd in verdicts:
        sig: FalsificationSignal = verd.to_falsification_signal()
        if sig.passed:
            solved_ids.append(verd.task_id)
            continue
        failed_ids.append(verd.task_id)
        cat_val = sig.failure_category.value
        counts[cat_val] = counts.get(cat_val, 0) + 1
        v = view_by_id.get(verd.task_id)
        sh = _classify_input_shape(v) if v is not None else "unknown"
        if v is not None:
            shapes.add(sh)
            if sh.startswith("int_to_int"):
                deficits.add("scalar_transform")
            elif sh.startswith("fixed_vec_"):
                deficits.add("fixed_vector_transform")
            elif sh.startswith("var_seq"):
                deficits.add("variable_sequence_transform")
            else:
                deficits.add("nested_structure_transform")
        if sig.failure_category == FailureCategory.SEARCH_EXPLOSION:
            deficits.add("asymptotic_complexity_speedup")
        elif sig.failure_category in (FailureCategory.OVERFIT_FALSIFIED, FailureCategory.BLIND_SPOT):
            deficits.add("generalization_and_boundary_guard")

        pub_fb = verd.to_public_train_feedback()
        if len(fb_samples) < 8:
            fb_samples.append(pub_fb)
        if v is not None and len(failed_blind_traces) < 8:
            sample_pairs = [{"input": ex.inp, "output": ex.out} for ex in v.train_examples[:8]]
            failed_blind_traces.append(
                {
                    "task_id": verd.task_id,
                    "train_slot": len(failed_blind_traces) + 1,
                    "shape": sh,
                    "failure_category": cat_val,
                    "train_passed": f"{verd.train_passed}/{verd.train_total}",
                    "ood_passed": f"{verd.ood_passed}/{verd.ood_total}",
                    "complexity_passed": f"{verd.complexity_passed}/{verd.complexity_total}",
                    "edge_passed": f"{verd.edge_passed}/{verd.edge_total}",
                    "counterexample": pub_fb.get("counterexample"),
                    "sample_io": sample_pairs,
                }
            )

    if not failed_ids:
        dom = FailureCategory.PASS
    else:
        ordered = [
            FailureCategory.SEARCH_EXPLOSION,
            FailureCategory.OVERFIT_FALSIFIED,
            FailureCategory.BLIND_SPOT,
            FailureCategory.EXPRESSIVITY_GAP,
            FailureCategory.SYNTAX_OR_SHIELD,
        ]
        dom = max(ordered, key=lambda c: counts.get(c.value, 0))

    return CausalDiagnosis(
        dominant_category=dom,
        category_counts=counts,
        failed_task_ids=failed_ids,
        solved_task_ids=solved_ids,
        observed_input_shapes=sorted(shapes),
        public_feedback_samples=fb_samples,
        failed_blind_traces=failed_blind_traces,
        structural_deficits=sorted(deficits),
    )


def select_focused_train_traces(
    diagnosis: CausalDiagnosis,
    *,
    step_idx: int = 1,
    max_tasks: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Select 1-2 unsolved Tier 0-1 traces sharing the same input-shape class (rotating cleanly across steps)."""
    if not diagnosis.failed_blind_traces:
        return "none", []
    by_shape: dict[str, list[dict[str, Any]]] = {}
    for tr in diagnosis.failed_blind_traces:
        by_shape.setdefault(str(tr.get("shape", "unknown")), []).append(tr)
    # Deterministic shape ordering: prefer shapes with >=2 unsolved tasks first, then alphabetical
    ordered_shapes = sorted(by_shape.keys(), key=lambda sh: (-len(by_shape[sh]), sh))
    chosen_shape = ordered_shapes[(max(1, int(step_idx)) - 1) % len(ordered_shapes)]
    return chosen_shape, by_shape[chosen_shape][: max(1, int(max_tasks))]


# ==============================================================================
# 2. Gate 1 — MDL Abstraction Compression Gate for `concept_lib.py`
# ==============================================================================


@dataclass
class MDLGateResult:
    """Verdict of the Minimum Description Length (MDL) gate for proposed `concept_lib.py` abstractions."""

    accepted: bool
    reason: str
    new_functions: list[str]
    reused_counts: dict[str, int]
    mdl_before: float
    mdl_after: float
    compression_gain: float


def count_concept_references(code: str, fn_names: Sequence[str]) -> set[str]:
    """Return subset of `fn_names` actually called/referenced in `code` via AST inspection."""
    if not code or not fn_names:
        return set()
    target = set(fn_names)
    found: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in target:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in target:
            found.add(node.attr)
    return found


def evaluate_concept_mdl_gate(
    old_concept_lib: str,
    new_concept_lib: str,
    *,
    task_solutions_before: dict[str, str],
    task_solutions_after: dict[str, str],
    traced_task_calls: dict[str, set[str]] | None = None,
    solver_code_before: str = "",
    solver_code_after: str = "",
    min_reuse_tasks: int = 2,
) -> MDLGateResult:
    """Gate 1 MDL Compression Gate:
    - Rejects any AST-unsafe `concept_lib.py`.
    - Rejects single-task ad-hoc functions: EVERY newly added public function MUST be genuinely used across
      >= `min_reuse_tasks` distinct solved tasks (either called in synthesized runtime code OR traced as executed
      inside `concept_lib` during synthesis on solved tasks).
    - Requires strict solve gain OR strict two-part MDL compression across `(concept_lib + solver_genome + solutions)`.
    """
    ok_ast, reason_ast = audit_rsi_candidate_ast(new_concept_lib, allow_concept_lib=False, forbid_memorization=True)
    if not ok_ast:
        return MDLGateResult(False, f"ast_rejected:{reason_ast}", [], {}, 0.0, 0.0, 0.0)

    old_fns = set(extract_top_level_functions(old_concept_lib))
    new_fns_all = extract_top_level_functions(new_concept_lib)
    added_fns = [f for f in new_fns_all if f not in old_fns]

    if not added_fns:
        return MDLGateResult(False, "no_new_abstraction_defined", [], {}, 0.0, 0.0, 0.0)

    per_fn_tasks: dict[str, set[str]] = {f: set() for f in added_fns}
    for tid, sol_code in task_solutions_after.items():
        for f in count_concept_references(sol_code, added_fns):
            per_fn_tasks[f].add(tid)
        if traced_task_calls and tid in traced_task_calls:
            for f in traced_task_calls[tid]:
                if f in per_fn_tasks:
                    per_fn_tasks[f].add(tid)

    reuse_counts: dict[str, int] = {f: len(tids) for f, tids in per_fn_tasks.items()}

    unsolved_pen = 220.0
    all_tids = sorted(set(task_solutions_before.keys()) | set(task_solutions_after.keys()))
    solver_before_nodes = float(ast_node_complexity(solver_code_before)) if solver_code_before.strip() else 0.0
    solver_after_nodes = float(ast_node_complexity(solver_code_after)) if solver_code_after.strip() else 0.0

    mdl_before = (
        float(ast_node_complexity(old_concept_lib))
        + solver_before_nodes
        + sum(
            float(ast_node_complexity(task_solutions_before[t])) if t in task_solutions_before else unsolved_pen
            for t in all_tids
        )
    )
    mdl_after = (
        float(ast_node_complexity(new_concept_lib))
        + solver_after_nodes
        + sum(
            float(ast_node_complexity(task_solutions_after[t])) if t in task_solutions_after else unsolved_pen
            for t in all_tids
        )
    )
    gain = round(mdl_before - mdl_after, 2)

    adhoc_fns = [f for f in added_fns if reuse_counts[f] < min_reuse_tasks]
    if adhoc_fns:
        return MDLGateResult(
            accepted=False,
            reason=f"adhoc_single_task_abstraction_rejected:{adhoc_fns} reuse={reuse_counts}",
            new_functions=added_fns,
            reused_counts=reuse_counts,
            mdl_before=mdl_before,
            mdl_after=mdl_after,
            compression_gain=gain,
        )

    solved_gain = len(task_solutions_after) - len(task_solutions_before)
    if gain <= 0.0 and solved_gain <= 0:
        return MDLGateResult(
            accepted=False,
            reason=f"no_mdl_compression_or_solve_gain:gain={gain},solved_gain={solved_gain}",
            new_functions=added_fns,
            reused_counts=reuse_counts,
            mdl_before=mdl_before,
            mdl_after=mdl_after,
            compression_gain=gain,
        )

    return MDLGateResult(
        accepted=True,
        reason=f"mdl_accepted:reused={reuse_counts},gain={gain},solved_gain={solved_gain}",
        new_functions=added_fns,
        reused_counts=reuse_counts,
        mdl_before=mdl_before,
        mdl_after=mdl_after,
        compression_gain=gain,
    )


# ==============================================================================
# 3. Pure Mechanical AST Genome Merger (ZERO Domain / Solver Logic!)
# ==============================================================================


def _filter_safe_imports(tree: ast.Module, *, allow_concept_lib: bool) -> list[str]:
    allowed = set(_ALLOWED_IMPORTS)
    if allow_concept_lib:
        allowed.add("concept_lib")
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            keep = [a for a in node.names if a.name.split(".")[0] in allowed]
            if keep:
                lines.append(ast.unparse(ast.Import(names=keep)))
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in allowed and node.level == 0:
                lines.append(ast.unparse(node))
    return lines


def _extract_top_level_defs(code: str) -> tuple[list[str], dict[str, str], list[str]]:
    tree = ast.parse(code)
    imports = _filter_safe_imports(tree, allow_concept_lib=True)
    funcs: dict[str, str] = {}
    order: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            src = ast.get_source_segment(code, node) or ast.unparse(node)
            if node.name not in funcs:
                order.append(node.name)
            funcs[node.name] = src.strip()
    return imports, funcs, order


def _has_executable_statements(code: str) -> bool:
    """Return True if `code` has any non-comment, non-blank line."""
    for ln in code.splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            return True
    return False


def merge_concept_lib_addition_detailed(
    parent_concept_code: str,
    addition_code: str,
) -> tuple[str, list[str], str, str]:
    """Mechanically merge functions into `concept_lib.py`, returning `(merged, added_public, err_bucket, err_detail)`."""
    if not addition_code or not _has_executable_statements(addition_code):
        return parent_concept_code, [], "", ""
    try:
        add_tree = ast.parse(addition_code)
    except SyntaxError as exc:
        return parent_concept_code, [], "merge_syntax_error", f"concept_lib SyntaxError line {exc.lineno}: {exc.msg}"

    base_tree = ast.parse(parent_concept_code)
    base_imports = _filter_safe_imports(base_tree, allow_concept_lib=False)
    add_imports = _filter_safe_imports(add_tree, allow_concept_lib=False)

    all_imports: list[str] = []
    for imp in base_imports + add_imports:
        if imp not in all_imports:
            all_imports.append(imp)

    base_funcs: dict[str, str] = {}
    order: list[str] = []
    for node in base_tree.body:
        if isinstance(node, ast.FunctionDef):
            src = ast.get_source_segment(parent_concept_code, node) or ast.unparse(node)
            base_funcs[node.name] = src.strip()
            order.append(node.name)

    added_or_updated: list[str] = []
    private_only: list[str] = []
    for node in add_tree.body:
        if isinstance(node, ast.FunctionDef):
            src = ast.get_source_segment(addition_code, node) or ast.unparse(node)
            if node.name not in base_funcs:
                order.append(node.name)
            base_funcs[node.name] = src.strip()
            if node.name.startswith("_"):
                private_only.append(node.name)
            else:
                added_or_updated.append(node.name)

    if not added_or_updated:
        if private_only:
            return (
                parent_concept_code,
                [],
                "no_effective_diff",
                f"concept_lib_addition defined only private (_-prefixed) functions {private_only}; public functions must NOT start with '_'",
            )
        return parent_concept_code, [], "no_effective_diff", "concept_lib_addition defined zero top-level functions"

    parts: list[str] = ['"""NEURO-RSI Evolved Concept Library (mechanically merged)."""']
    if all_imports:
        parts.append("\n".join(all_imports))
    for name in order:
        parts.append(base_funcs[name])
    merged = "\n\n\n".join(parts) + "\n"
    if merged == parent_concept_code:
        return parent_concept_code, [], "no_effective_diff", "concept_lib_addition produced no change vs parent"
    return merged, added_or_updated, "", ""


def merge_concept_lib_addition(parent_concept_code: str, addition_code: str) -> tuple[str, list[str]]:
    """Mechanically merge LLM-authored or anti-unified functions into `concept_lib.py`."""
    merged, added, _, _ = merge_concept_lib_addition_detailed(parent_concept_code, addition_code)
    return merged, added


def _normalize_parent_solver_code(parent_solver_code: str) -> tuple[list[str], dict[str, str], list[str]]:
    cleaned = "\n".join(
        ln
        for ln in parent_solver_code.splitlines()
        if not ln.strip().startswith("from __future__ import")
        and "from rsi.task_protocol import" not in ln
    )
    cleaned = cleaned.replace(": BlindTaskView", ": Any")
    imports, funcs, order = _extract_top_level_defs(cleaned)
    if "import concept_lib" not in imports:
        imports.append("import concept_lib")
    if "from typing import Any" not in imports:
        imports.insert(0, "from typing import Any")

    if "_seed_synthesize_solution" not in funcs and "synthesize_solution" in funcs:
        seed_src = funcs["synthesize_solution"].replace(
            "def synthesize_solution(", "def _seed_synthesize_solution(", 1
        )
        funcs["_seed_synthesize_solution"] = seed_src
        order = [n for n in order if n != "synthesize_solution"] + ["_seed_synthesize_solution"]
        funcs.pop("synthesize_solution", None)
    else:
        funcs.pop("synthesize_solution", None)
        order = [n for n in order if n != "synthesize_solution"]
    return imports, funcs, order


def extract_evolved_strategy_names(solver_code: str) -> list[str]:
    """Return ordered list of evolved strategy function names registered in `solver_genome.py`."""
    try:
        tree = ast.parse(solver_code)
    except SyntaxError:
        return []
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in _SEED_SOLVER_RESERVED_FNS:
            if node.name.startswith(("_strategy_", "strategy_", "try_", "synth_")):
                names.append(node.name)
    return names


def merge_solver_strategy_addition_detailed(
    parent_solver_code: str,
    addition_code: str,
) -> tuple[str, list[str], str, str]:
    """Mechanically merge authored strategy function(s) into `solver_genome.py`, returning `(merged, strats, err_bucket, err_detail)`."""
    if not addition_code or not _has_executable_statements(addition_code):
        return parent_solver_code, [], "", ""
    try:
        add_tree = ast.parse(addition_code)
    except SyntaxError as exc:
        return parent_solver_code, [], "merge_syntax_error", f"solver_strategy SyntaxError line {exc.lineno}: {exc.msg}"

    base_imports, funcs, order = _normalize_parent_solver_code(parent_solver_code)
    add_imports = _filter_safe_imports(add_tree, allow_concept_lib=True)
    for imp in add_imports:
        if imp not in base_imports:
            base_imports.append(imp)

    new_defs: list[str] = []
    strategy_candidates: list[str] = []
    for node in add_tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in ("_canon", "_fits_all_train", "_seed_synthesize_solution"):
                continue
            src = ast.get_source_segment(addition_code, node) or ast.unparse(node)
            fn_name = node.name
            if fn_name == "synthesize_solution":
                fn_name = f"_strategy_custom_{len(order)}"
                src = src.replace("def synthesize_solution(", f"def {fn_name}(", 1)
            if fn_name not in funcs:
                order.append(fn_name)
            funcs[fn_name] = src.strip()
            new_defs.append(fn_name)
            if fn_name.startswith(("_strategy_", "strategy_", "try_", "synth_")):
                strategy_candidates.append(fn_name)

    if not new_defs:
        return parent_solver_code, [], "no_effective_diff", "solver_strategy_addition defined zero top-level functions"

    if not strategy_candidates:
        for node in add_tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in new_defs and len(node.args.args) == 1:
                if not node.name.startswith("_"):
                    new_name = f"_strategy_{node.name}"
                    funcs[new_name] = funcs.pop(node.name).replace(f"def {node.name}(", f"def {new_name}(", 1)
                    order = [new_name if x == node.name else x for x in order]
                    new_defs = [new_name if x == node.name else x for x in new_defs]
                    strategy_candidates.append(new_name)
                    break

    all_strategies = [
        n for n in order if n not in _SEED_SOLVER_RESERVED_FNS and n.startswith(("_strategy_", "strategy_", "try_", "synth_"))
    ]
    if not all_strategies:
        return (
            parent_solver_code,
            [],
            "no_effective_diff",
            f"solver_strategy_addition defined {new_defs} but none matched `_strategy_<name>(examples)`",
        )

    # Purely mechanical dispatcher (ZERO solver/math logic; records per-strategy exceptions cleanly without dunder attrs)
    strat_pairs = ", ".join(f"({n!r}, {n})" for n in reversed(all_strategies))
    dispatcher_lines = [
        "_LAST_STRATEGY_ERRORS: list[tuple[str, Any]] = []",
        "def synthesize_solution(view: Any) -> str | None:",
        "    _LAST_STRATEGY_ERRORS.clear()",
        "    if isinstance(view, dict):",
        "        raw_ex = view.get('train_examples', [])",
        "        examples = [(ex['input'], ex['output']) for ex in raw_ex]",
        "    else:",
        "        examples = [(ex.inp, ex.out) for ex in view.train_examples]",
        "    if not examples:",
        "        return None",
        f"    for _sname, _fn in ({strat_pairs},):",
        "        try:",
        "            cand = _fn(examples)",
        "        except Exception as _exc:",
        "            if len(_LAST_STRATEGY_ERRORS) < 8:",
        "                _LAST_STRATEGY_ERRORS.append((_sname, _exc))",
        "            cand = None",
        "        if isinstance(cand, str) and len(cand.strip()) > 0:",
        "            return cand",
        "    if isinstance(view, dict):",
        "        class _ExObj:",
        "            def __init__(self, d): self.inp = d['input']; self.out = d['output']",
        "        class _ViewObj:",
        "            def __init__(self, d): self.train_examples = [_ExObj(e) for e in d.get('train_examples', [])]",
        "        return _seed_synthesize_solution(_ViewObj(view))",
        "    return _seed_synthesize_solution(view)",
    ]

    parts: list[str] = ['"""NEURO-RSI Evolved Solver Genome (mechanically merged)."""']
    if base_imports:
        parts.append("\n".join(base_imports))
    for name in order:
        parts.append(funcs[name])
    parts.append("\n".join(dispatcher_lines))
    merged = "\n\n\n".join(parts) + "\n"
    if merged == parent_solver_code:
        return parent_solver_code, [], "no_effective_diff", "solver_strategy_addition produced no change vs parent"
    return merged, strategy_candidates or new_defs, "", ""


def merge_solver_strategy_addition(parent_solver_code: str, addition_code: str) -> tuple[str, list[str]]:
    """Mechanically merge authored strategy function(s) into `solver_genome.py` with a minimal generic dispatcher."""
    merged, added, _, _ = merge_solver_strategy_addition_detailed(parent_solver_code, addition_code)
    return merged, added


# ==============================================================================
# 4. Honest Pure Symbolic Search (`no_llm_pure_search`): Bottom-Up OE + Anti-Unification
# ==============================================================================


def _anti_unify_ast(
    a: ast.AST,
    b: ast.AST,
    subs: dict[tuple[str, str], str],
    counter: list[int],
) -> ast.AST:
    """Plotkin's Anti-Unification (Most Specific Generalization) over two Python expression ASTs."""
    da = ast.dump(a, include_attributes=False)
    db = ast.dump(b, include_attributes=False)
    if da == db:
        return a

    if isinstance(a, ast.BinOp) and isinstance(b, ast.BinOp) and type(a.op) is type(b.op):
        return ast.BinOp(
            left=_anti_unify_ast(a.left, b.left, subs, counter),
            op=a.op,
            right=_anti_unify_ast(a.right, b.right, subs, counter),
        )

    if (
        isinstance(a, ast.Call)
        and isinstance(b, ast.Call)
        and ast.dump(a.func) == ast.dump(b.func)
        and len(a.args) == len(b.args)
        and not a.keywords
        and not b.keywords
    ):
        return ast.Call(
            func=a.func,
            args=[_anti_unify_ast(xa, xb, subs, counter) for xa, xb in zip(a.args, b.args)],
            keywords=[],
        )

    key = (da, db)
    if key not in subs:
        subs[key] = f"p{counter[0]}"
        counter[0] += 1
    return ast.Name(id=subs[key], ctx=ast.Load())


def mine_anti_unified_concept(
    solved_solutions: dict[str, str],
    existing_concept_names: set[str],
) -> tuple[str | None, str | None]:
    """Mine a genuine Plotkin Anti-Unified MDL abstraction from >= 2 solved expression ASTs."""
    exprs: list[tuple[str, ast.AST]] = []
    for tid, code in sorted(solved_solutions.items()):
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and len(node.body) == 1 and isinstance(node.body[0], ast.Return):
                if node.body[0].value is not None:
                    exprs.append((tid, node.body[0].value))

    if len(exprs) < 2:
        return None, None

    best_score = 0
    best_fn_src: str | None = None
    best_fn_name: str | None = None

    idx = 1
    while f"concept_au_{idx}" in existing_concept_names:
        idx += 1
    cand_name = f"concept_au_{idx}"

    for i in range(len(exprs)):
        for j in range(i + 1, len(exprs)):
            subs: dict[tuple[str, str], str] = {}
            counter = [0]
            gen_ast = _anti_unify_ast(exprs[i][1], exprs[j][1], subs, counter)
            params = [f"p{k}" for k in range(counter[0])]
            if not (1 <= len(params) <= 4):
                continue
            node_count = sum(1 for _ in ast.walk(gen_ast))
            if node_count < 4:
                continue
            body_src = ast.unparse(gen_ast)
            fn_src = f"def {cand_name}({', '.join(params)}):\n    return {body_src}\n"
            score = node_count - len(params)
            if score > best_score:
                best_score = score
                best_fn_src = fn_src
                best_fn_name = cand_name

    return best_fn_name, best_fn_src


def _build_pure_oe_enumerator_strategy(
    *,
    max_depth: int,
    const_bound: int,
    enable_seq_combinators: bool,
    step_tag: int,
) -> str:
    """Build a purely symbolic bottom-up Observational-Equivalence expression enumerator over `concept_lib` primitives.

    Strictly ZERO hand-written high-level solvers, ZERO domain formulas, ZERO embedded target-function literals.
    """
    fn_name = f"_strategy_oe_d{max_depth}_c{const_bound}_s{int(enable_seq_combinators)}"
    lines = [
        f"def {fn_name}(examples):",
        "    if not examples:",
        "        return None",
        "    xs = [p[0] for p in examples]",
        "    ys = [p[1] for p in examples]",
        "    if not all(isinstance(y, int) for y in ys):",
        "        return None",
        "    target = tuple(ys)",
        "    bin_ops = [('add', concept_lib.add), ('sub', concept_lib.sub), ('mul', concept_lib.mul), ('safe_mod', concept_lib.safe_mod)]",
        "    bank = []",
        "    seen = set()",
        "    def _add(expr_s, vals):",
        "        if vals in seen:",
        "            return False",
        "        seen.add(vals)",
        "        bank.append((expr_s, vals))",
        "        return vals == target",
        "    def _emit(expr_s):",
        "        return 'import concept_lib\\n' + 'def ' + 'solve(x):\\n    return ' + expr_s + '\\n'",
        "    sample = xs[0]",
        "    if isinstance(sample, int):",
        "        if _add('x', tuple(xs)):",
        "            return _emit('x')",
        "    elif isinstance(sample, list) and all(isinstance(v, int) for v in sample):",
        "        lens = tuple(len(r) for r in xs)",
        "        if _add('len(x)', lens):",
        "            return _emit('len(x)')",
        "        sums = tuple(concept_lib.seq_sum(r) for r in xs)",
        "        if _add('concept_lib.seq_sum(x)', sums):",
        "            return _emit('concept_lib.seq_sum(x)')",
        "        min_l = min(lens) if lens else 0",
        "        for idx in range(min(min_l, 4)):",
        "            col = tuple(r[idx] for r in xs)",
        "            if _add(f'x[{idx}]', col):",
        "                return _emit(f'x[{idx}]')",
        f"        if {bool(enable_seq_combinators)}:",
        "            for op_n, op_f in (('mul', concept_lib.mul), ('add', concept_lib.add)):",
        "                try:",
        "                    sq_s = tuple(concept_lib.seq_sum(concept_lib.map_seq(lambda t: op_f(t, t), r)) for r in xs)",
        "                    ex_s = f'concept_lib.seq_sum(concept_lib.map_seq(lambda t: concept_lib.{op_n}(t, t), x))'",
        "                    if _add(ex_s, sq_s):",
        "                        return _emit(ex_s)",
        "                except Exception:",
        "                    pass",
        "    else:",
        "        return None",
        f"    for c in range(-{int(const_bound)}, {int(const_bound) + 1}):",
        "        if _add(str(c), tuple(c for _ in xs)):",
        "            return _emit(str(c))",
        f"    for _d in range({int(max_depth)}):",
        "        snap = list(bank[:42])",
        "        for e1, v1 in snap:",
        "            for e2, v2 in snap:",
        "                for op_n, op_f in bin_ops:",
        "                    try:",
        "                        out_v = tuple(op_f(a, b) for a, b in zip(v1, v2))",
        "                    except Exception:",
        "                        continue",
        "                    if any(abs(z) > 10**12 for z in out_v):",
        "                        continue",
        "                    expr_s = f'concept_lib.{op_n}({e1}, {e2})'",
        "                    if _add(expr_s, out_v):",
        "                        return _emit(expr_s)",
        "                if len(bank) >= 260:",
        "                    break",
        "            if len(bank) >= 260:",
        "                break",
        "    return None",
    ]
    _ = step_tag
    return "\n".join(lines) + "\n"


# ==============================================================================
# 5. VRAM Telemetry & Explicit Unload (SPEC §5.3)
# ==============================================================================


def read_gpu_vram_mb() -> float:
    """Query live NVIDIA GPU VRAM usage (MB) via `nvidia-smi`."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            return float(p.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return -1.0


def read_ollama_ps_vram_mb(host: str | None = None) -> float:
    """Query currently loaded Ollama models' total VRAM via `/api/ps`."""
    base = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    try:
        r = httpx.get(f"{base}/api/ps", timeout=5.0)
        if r.status_code == 200:
            models = r.json().get("models", [])
            total = sum(float(m.get("size_vram", 0)) for m in models)
            return round(total / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return -1.0


def unload_ollama_model(model: str, host: str | None = None) -> bool:
    """Explicitly unload an Ollama model (`keep_alive=0`) to release GPU VRAM cleanly."""
    base = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    try:
        r = httpx.post(
            f"{base}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=15.0,
        )
        time.sleep(0.3)
        return r.status_code == 200
    except Exception:
        return False


# ==============================================================================
# 6. Structured LLM Output Parser & Proposer Backends (Ollama `think=False` / `agy`)
# ==============================================================================


def _split_mixed_python_block(code: str) -> tuple[str, str]:
    """Mechanically split a single Python block into `(concept_helpers, solver_strategies)` by AST def name."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, ""
    c_parts: list[str] = []
    s_parts: list[str] = []
    imps = _filter_safe_imports(tree, allow_concept_lib=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            seg = ast.get_source_segment(code, node) or ast.unparse(node)
            if node.name.startswith(("_strategy_", "strategy_", "try_", "synth_")) or node.name == "synthesize_solution":
                s_parts.append(seg.strip())
            else:
                c_parts.append(seg.strip())
    if s_parts:
        c_imps = [i for i in imps if "concept_lib" not in i]
        c_out = ("\n".join(c_imps) + "\n\n" + "\n\n".join(c_parts)).strip() if c_parts else ""
        s_out = ("\n".join(imps) + "\n\n" + "\n\n".join(s_parts)).strip()
        return c_out, s_out
    return code, ""


def _parse_dual_code_blocks(raw_text: str) -> tuple[str, str]:
    """Extract `(concept_lib_addition, solver_strategy_addition)` robustly from structured LLM Markdown/JSON output."""
    if not raw_text or not raw_text.strip():
        return "", ""

    c_code = ""
    s_code = ""

    # 1. Tagged fences: ```python:concept_lib_addition & ```python:solver_strategy_addition
    m_c = re.search(
        r"```(?:python)?[:_\-\s]+concept_lib(?:_addition)?[^\n]*\n(.*?)(?:```|\Z)",
        raw_text,
        re.DOTALL | re.IGNORECASE,
    )
    m_s = re.search(
        r"```(?:python)?[:_\-\s]+solver_(?:strategy|genome)(?:_addition)?[^\n]*\n(.*?)(?:```|\Z)",
        raw_text,
        re.DOTALL | re.IGNORECASE,
    )
    if m_c:
        c_code = m_c.group(1).strip()
    if m_s:
        s_code = m_s.group(1).strip()

    # 2. Heading-preceded standard ```python blocks (e.g., `### concept_lib_addition` / `**solver_strategy_addition**`)
    if not c_code and not s_code:
        mh_c = re.search(
            r"(?:^|\n)[#*\s`]*concept_lib(?:_addition)?[*`:\s]*\n+```(?:python)?[^\n]*\n(.*?)(?:```|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        mh_s = re.search(
            r"(?:^|\n)[#*\s`]*solver_(?:strategy|genome)(?:_addition)?[*`:\s]*\n+```(?:python)?[^\n]*\n(.*?)(?:```|\Z)",
            raw_text,
            re.DOTALL | re.IGNORECASE,
        )
        if mh_c:
            c_code = mh_c.group(1).strip()
        if mh_s:
            s_code = mh_s.group(1).strip()

    # 3. JSON object with concept_lib_addition / solver_strategy_addition keys
    if not c_code and not s_code:
        try:
            j_m = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if j_m:
                obj = json.loads(j_m.group(0))
                if isinstance(obj, dict):
                    c_code = str(obj.get("concept_lib_addition") or obj.get("concept_lib") or "").strip()
                    s_code = str(obj.get("solver_strategy_addition") or obj.get("solver_genome") or "").strip()
        except Exception:
            pass

    # 4. Plain ```python blocks (2 blocks, or 1 mixed block split by AST def name)
    if not c_code and not s_code:
        blocks = re.findall(r"```(?:python)?[^\n]*\n(.*?)(?:```|\Z)", raw_text, re.DOTALL | re.IGNORECASE)
        if len(blocks) >= 2:
            c_code, s_code = blocks[0].strip(), blocks[1].strip()
        elif len(blocks) == 1:
            c_code = blocks[0].strip()

    # Purely mechanical AST routing if `_strategy_*` appeared inside `c_code` while `s_code` is empty
    if c_code and not _has_executable_statements(s_code):
        c_split, s_split = _split_mixed_python_block(c_code)
        if s_split:
            c_code, s_code = c_split, s_split

    return c_code, s_code


def _extract_single_python_code(raw_text: str) -> str:
    if not raw_text:
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return raw_text.strip()


def _invoke_ollama_raw(
    prompt: str,
    *,
    model: str,
    temperature: float,
    timeout_sec: float = 75.0,
    num_predict: int = 1600,
    host: str | None = None,
) -> tuple[bool, str, str]:
    base = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an autonomous algorithm inventor. Output ONLY valid, concise Python code "
                    "in the exact fenced blocks requested. Never include explanations outside code blocks."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,  # SPEC §5.3 mandatory default
        "options": {"temperature": float(temperature), "num_predict": int(num_predict)},
    }
    try:
        r = httpx.post(f"{base}/api/chat", json=payload, timeout=float(timeout_sec))
        if r.status_code != 200:
            return False, "", f"http_{r.status_code}"
        msg = (r.json().get("message") or {}).get("content", "")
        return True, str(msg), ""
    except Exception as exc:
        return False, "", f"{type(exc).__name__}:{str(exc)[:120]}"


def _invoke_agy_raw(
    prompt: str,
    *,
    model: str = "gemini-3.8-flash-medium",
    timeout_sec: float = 180.0,
) -> tuple[bool, str, str]:
    """Invoke official `agy` CLI in pure text print mode inside an isolated empty TemporaryDirectory (P1-1)."""
    exe = shutil.which("agy") or shutil.which("agy.cmd")
    if not exe:
        return False, "", "agy_cli_not_found"
    sandbox_base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".sandbox_tmp")
    os.makedirs(sandbox_base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_agy_", ignore_cleanup_errors=True) as td:
        cmd = [
            exe,
            "--output-format",
            "text",
            "--model",
            model,
            "--disable-slash-commands",
            "-p",
            prompt,
        ]
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=td,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            out_txt, err_raw = proc.communicate(timeout=float(timeout_sec))
            out_txt = out_txt or ""
            err_txt = (err_raw or "").strip()
            if proc.returncode != 0:
                return False, "", f"agy_rc_{proc.returncode}:{err_txt[:180]}"
            if not out_txt.strip() and err_txt:
                # Catch headless tool-permission auto-denial (rc=0, empty stdout, non-empty stderr) as explicit proposer_error!
                return False, "", f"agy_tool_or_empty_stdout:{err_txt[:180]}"
            return True, out_txt, ""
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            capture_output=True,
                            timeout=5,
                        )
                    else:
                        proc.kill()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.communicate(timeout=3)
                except Exception:
                    pass
            return False, "", f"agy_timeout_{int(timeout_sec)}s"
        except Exception as exc:
            return False, "", f"{type(exc).__name__}:{str(exc)[:120]}"


def _invoke_codex_raw(
    prompt: str,
    *,
    model: str = "",
    timeout_sec: float = 180.0,
) -> tuple[bool, str, str]:
    """Invoke official `codex` CLI strictly in ephemeral read-only mode inside an empty TemporaryDirectory."""
    exe = shutil.which("codex") or shutil.which("codex.cmd")
    if not exe:
        return False, "", "codex_cli_not_found"
    sandbox_base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".sandbox_tmp")
    os.makedirs(sandbox_base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_codex_") as td:
        out_file = os.path.join(td, "codex_last_msg.txt")
        cmd = [
            exe,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-C",
            td,
            "-o",
            out_file,
        ]
        if model and model.strip():
            cmd.extend(["-m", model.strip()])
        cmd.append("-")
        try:
            proc = subprocess.run(
                cmd,
                cwd=td,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout_sec),
            )
            if proc.returncode != 0:
                return False, "", f"codex_rc_{proc.returncode}:{(proc.stderr or '')[:160]}"
            if os.path.isfile(out_file):
                with open(out_file, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
                if text.strip():
                    return True, text, ""
            return True, proc.stdout or "", ""
        except subprocess.TimeoutExpired:
            return False, "", f"codex_timeout_{int(timeout_sec)}s"
        except Exception as exc:
            return False, "", f"{type(exc).__name__}:{str(exc)[:120]}"


# ==============================================================================
# 7. Zero-Base Wake-Sleep Dual-Genome Mutator (`causal_llm` / `random` / `no_llm`)
# ==============================================================================


@dataclass
class MutationProposal:
    """Single candidate dual-genome `(concept_lib.py, solver_genome.py)` mutation."""

    concept_lib_code: str
    solver_genome_code: str
    mutation_kind: str
    failure_target: str
    strategy_signature: str
    proposer_source: str  # "causal_llm" | "random_mutation_dgm_like" | "no_llm_pure_search"
    phase: str = "wake"  # "wake" | "sleep" | "pure_oe"
    authored_concepts: tuple[str, ...] = ()
    authored_strategies: tuple[str, ...] = ()
    raw_concept_addition: str = ""
    raw_solver_addition: str = ""
    is_llm_authored: bool = False
    ast_ok: bool = True
    ast_error: str = ""
    notes: str = ""


class CausalDualMutator:
    """Phase R1a v2 Zero-Base Wake-Sleep Mutator with P0-2 / P2-1 Strict Fairness & Train-Only Repair."""

    def __init__(
        self,
        *,
        mode: str = "causal_llm",
        proposer_backend: str = "ollama",
        ollama_model: str = "qwen3.5:9b",
        agy_model: str = "gemini-3.8-flash-medium",
        codex_model: str = "",
        proposals_per_gen: int = 1,
        ollama_host: str | None = None,
        proposer_timeout: float | None = None,
        timeout_sec: float | None = None,
        mock_llm_fn: Callable[[str, float, str, int], str] | None = None,
    ) -> None:
        if mode not in ("causal_llm", "no_llm_pure_search", "random_mutation_dgm_like"):
            raise ValueError(f"Unknown mutator mode: {mode}")
        if proposer_backend not in ("ollama", "agy", "codex"):
            raise ValueError(f"Unknown proposer_backend: {proposer_backend}")
        self.mode = mode
        self.proposer_backend = proposer_backend
        self.ollama_model = ollama_model
        self.agy_model = agy_model
        self.codex_model = codex_model
        self.proposals_per_gen = max(1, int(proposals_per_gen))
        self.ollama_host = ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        resolved_timeout = (
            float(proposer_timeout)
            if proposer_timeout is not None
            else (float(timeout_sec) if timeout_sec is not None else default_proposer_timeout(proposer_backend))
        )
        self.proposer_timeout: float = resolved_timeout
        self.timeout_sec: float = resolved_timeout
        self.mock_llm_fn = mock_llm_fn

        self.prompt_logs: list[str] = []
        self.temperature_logs: list[float] = []
        self.llm_calls: int = 0
        self.llm_valid_ast_count: int = 0
        self.proposer_error_count: int = 0
        self.last_call_error: str = ""
        self.last_raw_response: str = ""
        self.last_parse_bucket: str = ""
        self.last_parse_detail: str = ""
        self.last_raw_concept_addition: str = ""
        self.last_raw_solver_addition: str = ""
        self.peak_gpu_vram_mb: float = -1.0
        self.peak_ollama_vram_mb: float = -1.0

    def _record_vram(self) -> None:
        if self.proposer_backend != "ollama" or self.mock_llm_fn is not None:
            return
        g = read_gpu_vram_mb()
        o = read_ollama_ps_vram_mb(self.ollama_host)
        if g > self.peak_gpu_vram_mb:
            self.peak_gpu_vram_mb = g
        if o > self.peak_ollama_vram_mb:
            self.peak_ollama_vram_mb = o

    def _clean_solver_excerpt(
        self,
        parent: GenomeRecord,
        *,
        max_chars: int = 3600,
        prefer_unextracted: bool = False,
    ) -> str:
        """Return ONLY the evolved `_strategy_*` function bodies (omitting G_0 seed `BlindTaskView` boilerplate)."""
        existing_strategies = extract_evolved_strategy_names(parent.solver_genome_code)
        if not existing_strategies:
            return (
                "# Seed G_0 currently runs only minimal fallback checks (small scalar affine/quadratic and flat list sum/len/max/min).\n"
                "# No evolved `_strategy_<name>(examples)` functions exist yet."
            )
        try:
            tree = ast.parse(parent.solver_genome_code)
            strat_set = set(existing_strategies[-4:])
            blocks: list[str] = []
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in strat_set:
                    seg = ast.get_source_segment(parent.solver_genome_code, node) or ast.unparse(node)
                    blocks.append(seg.strip())
            if blocks:
                if prefer_unextracted and parent.introduced_concepts:
                    # Put strategies that do NOT yet call already-evolved concepts first so Sleep extracts a NEW helper
                    evolved_tokens = tuple(f"concept_lib.{c}" for c in parent.introduced_concepts)
                    blocks.sort(key=lambda b: (1 if any(tok in b for tok in evolved_tokens) else 0))
                joined = "\n\n".join(blocks)
                if len(joined) <= int(max_chars):
                    return joined
                if prefer_unextracted and len(blocks) > 1:
                    # Allocate fair slice per strategy so later strategies are visible during Sleep
                    per_block = max(320, (int(max_chars) - 4 * len(blocks)) // len(blocks))
                    clipped = [b[:per_block] for b in blocks]
                    return "\n\n".join(clipped)[: int(max_chars)]
                return joined[: int(max_chars)]
        except SyntaxError:
            pass
        lines = [
            ln
            for ln in parent.solver_genome_code.strip().splitlines()
            if "rsi.task_protocol" not in ln and not ln.strip().startswith("from __future__ import")
        ]
        return "\n".join(lines)[: min(2800, int(max_chars))]

    @staticmethod
    def _compact_concept_lib_summary(concept_lib_code: str) -> str:
        """Compact summary of `concept_lib.py`: 1-line signatures for seed primitives + concise defs for evolved concepts."""
        seed_names = {"add", "sub", "mul", "safe_mod", "fold_left", "map_seq", "zip_seq", "seq_sum"}
        try:
            tree = ast.parse(concept_lib_code)
        except SyntaxError:
            return concept_lib_code.strip()[:600]
        seed_sigs: list[str] = []
        evolved_defs: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                args = ", ".join(a.arg for a in node.args.args)
                if node.name in seed_names:
                    seed_sigs.append(f"{node.name}({args})")
                else:
                    seg = ast.get_source_segment(concept_lib_code, node) or ast.unparse(node)
                    evolved_defs.append(seg.strip())
        lines = [f"Seed primitives (already defined): {', '.join(seed_sigs)}"]
        if evolved_defs:
            lines.append("Evolved public helpers:\n" + "\n\n".join(evolved_defs)[:700])
        return "\n".join(lines)

    @staticmethod
    def _no_tool_contract(single_block: bool = False) -> str:
        target = "the single fenced Python code block" if single_block else "the exact two fenced Python code blocks"
        return (
            "STRICT EXECUTION CONTRACT: DO NOT inspect the filesystem, DO NOT call any tools, "
            "DO NOT execute any shell or python commands, DO NOT write files, and DO NOT output prose; "
            f"print ONLY {target} directly to stdout.\n\n"
        )

    def build_wake_prompt(
        self,
        parent: GenomeRecord,
        diagnosis: CausalDiagnosis | None,
        *,
        step_idx: int = 1,
        last_rejection_hint: str = "",
    ) -> str:
        """Build Wake-phase prompt focused on `solver_genome.py` stepping-stone strategy synthesis.

        P0-2 Fairness Guarantee:
        - `causal_llm` receives a focused 1-2 task causal diagnosis trace (same shape class) on Tier 0-1 ONLY.
        - `random_mutation_dgm_like` receives ZERO failure diagnosis, ZERO failed task I/O traces, ZERO Z3 counterexamples.
        """
        existing_concepts = extract_top_level_functions(parent.concept_lib_code)
        existing_strategies = extract_evolved_strategy_names(parent.solver_genome_code)
        clean_solver_excerpt = self._clean_solver_excerpt(parent)

        header = (
            self._no_tool_contract(single_block=False)
            + "PHASE: WAKE (Solver Strategy Discovery)\n"
            "You are evolving a general-purpose program synthesis agent (`concept_lib.py` + `solver_genome.py`).\n"
            "In WAKE mode, focus on inventing ONE clean, exact, general synthesis strategy `_strategy_<name>(examples)` "
            "in `solver_genome.py` that discovers a general rule from blind `(inp, out)` examples and returns Python source "
            "defining a top-level function named `solve` taking one argument.\n"
            "CONTRACT:\n"
            "- `examples` is ALREADY a plain list of `(inp, out)` tuples: `[(inp0, out0), ...]`. Never import `rsi` or access `.train_examples`.\n"
            "- Use exact integer / `fractions.Fraction` arithmetic (avoid floating-point rounding drift on large inputs).\n"
            "- Verify your discovered general rule on EVERY `(inp, out)` in `examples` before returning; otherwise return `None`.\n"
            "- NEVER hardcode input-output lookup tables (`if x == ...`) or task-specific constants.\n"
            "- Generalization principles (domain-agnostic CS):\n"
            "  1. Prefer algorithms over arbitrary sequence length and arbitrary input dimension `d` rather than hardcoding a fixed length (e.g. `len == 2`).\n"
            "  2. Guard empty/boundary inputs cleanly and prefer O(log N) or O(N) complexity (e.g. repeated squaring or iterative transitions for large scales) so N >= 10^6 does not time out.\n"
            "  3. Reuse already-evolved public functions in `concept_lib.py` via `concept_lib.<fn>(...)` instead of re-implementing them.\n"
            "- In WAKE mode, leave `concept_lib_addition` EMPTY unless you are confident the helper will be reused across >= 2 distinct solved tasks.\n"
            "- Allowed imports ONLY: math, collections, itertools, functools, bisect, heapq, fractions, decimal, operator, typing, statistics, copy, re, concept_lib.\n"
            "- Forbidden: open, eval, exec, compile, globals, locals, getattr, os, sys, rsi, dunder attributes.\n\n"
            f"Current `concept_lib.py` public functions: {existing_concepts}\n"
            f"Current `solver_genome.py` evolved strategies: {existing_strategies}\n\n"
            "=== CURRENT concept_lib.py ===\n"
            f"{parent.concept_lib_code.strip()}\n\n"
            "=== CURRENT solver_genome.py (excerpt) ===\n"
            f"{clean_solver_excerpt}\n\n"
        )

        if self.mode == "causal_llm" and diagnosis is not None:
            focused_shape, focused_traces = select_focused_train_traces(diagnosis, step_idx=step_idx, max_tasks=2)
            diag_block = (
                "=== FOCUSED CAUSAL FAILURE DIAGNOSIS (TRAIN TIER 0-1 ONLY) ===\n"
                f"Solved so far: {len(diagnosis.solved_task_ids)} / {len(diagnosis.solved_task_ids) + len(diagnosis.failed_task_ids)}\n"
                f"Dominant failure category: {diagnosis.dominant_category.value}\n"
                f"Focused input-shape class: {focused_shape}\n"
            )
            if last_rejection_hint:
                diag_block += f"Previous gate note: {last_rejection_hint[:240]}\n"
            diag_block += "Target failing training examples (discover a GENERAL synthesis algorithm, NOT a hardcoded answer):\n"
            for tr in focused_traces:
                diag_block += json.dumps(tr, ensure_ascii=False)[:750] + "\n"
            diag_block += "\n"
        else:
            diag_block = (
                f"=== UNDIRECTED WAKE MUTATION STEP {step_idx} ===\n"
                "Propose ONE creative, general-purpose induction strategy `_strategy_<name>(examples)` for `solver_genome.py` "
                "using exact integer/rational arithmetic to broaden the class of general rules the synthesizer can discover.\n\n"
            )

        footer = (
            "Respond with EXACTLY these two fenced blocks (keep `concept_lib_addition` empty during WAKE unless reused on >= 2 tasks; "
            "keep `_strategy_<name>` <= 70 lines, no verbose docstrings):\n"
            "```python:concept_lib_addition\n"
            "# optional (prefer empty in WAKE)\n"
            "```\n"
            "```python:solver_strategy_addition\n"
            "# 1 concise def _strategy_<name>(examples): function\n"
            "```\n"
        )
        return header + diag_block + footer

    def build_sleep_prompt(
        self,
        parent: GenomeRecord,
        parent_solutions: dict[str, str],
        *,
        step_idx: int = 1,
        concise_retry_hint: str = "",
    ) -> str:
        """Build lightweight Sleep-phase prompt (<= ~3,400 chars) for arbitrary-dimension multi-concept accumulation."""
        existing_strategies = extract_evolved_strategy_names(parent.solver_genome_code)
        clean_solver_excerpt = self._clean_solver_excerpt(parent, max_chars=1400, prefer_unextracted=True)
        compact_lib = self._compact_concept_lib_summary(parent.concept_lib_code)
        evolved_names = list(parent.introduced_concepts)

        header = (
            self._no_tool_contract(single_block=False)
            + "PHASE: SLEEP (MDL Arbitrary-Dimension Concept Accumulation)\n"
            "In SLEEP, `concept_lib_addition` MUST NOT be empty. NEVER delete or overwrite existing evolved concepts.\n"
            "Define 1 NEW concise, arbitrary-dimension/size PUBLIC helper (<= 35 lines, name NOT starting with `_`, distinct from existing concepts) "
            "and refactor >= 1 `_strategy_*` (same name, keeping existing `concept_lib` calls) to call `concept_lib.<new_fn>(...)` "
            "so it returns non-None on >= 2 solved tasks with strictly fewer total AST nodes.\n"
            "- Avoid fixed-2D narrow wrappers (e.g., `solve_linear_2d`); prefer arbitrary-dimension/degree primitives "
            "(exact N x N linear solver `(rows, targets)`, modular matrix power `(mat, exp, mod)`, or arbitrary-degree polynomial fit).\n"
            "- `examples` is `[(inp, out), ...]`. Preserve 100% of solved train tasks (zero regression).\n"
            "- Allowed imports: math, collections, itertools, functools, bisect, heapq, fractions, decimal, operator, typing, statistics, copy, re, concept_lib.\n"
            "- Forbidden: open, eval, exec, compile, globals, locals, getattr, type, os, sys, rsi, dunder attrs.\n\n"
            f"Already evolved concepts (keep intact; extract a NEW helper): {evolved_names}\n"
            f"Current `concept_lib.py`: {compact_lib}\n"
            f"Evolved strategies: {existing_strategies}\n\n"
            "=== EVOLVED STRATEGIES (unextracted prioritized) ===\n"
            f"{clean_solver_excerpt}\n\n"
        )

        if self.mode == "causal_llm" and parent_solutions:
            sol_block = "=== SOLVED TRAIN PROGRAMS (sample <= 3) ===\n"
            for idx, (_, sol_src) in enumerate(sorted(parent_solutions.items())[:3], start=1):
                sol_block += f"# Solved {idx}:\n{sol_src.strip()[:160]}\n"
            sol_block += "\n"
        else:
            sol_block = (
                f"=== UNDIRECTED SLEEP REFACTORING STEP {step_idx} ===\n"
                "Extract one NEW arbitrary-dimension reusable PUBLIC helper into `concept_lib.py` (keeping existing concepts intact) "
                "and refactor solver strategies to call it.\n\n"
            )

        retry_line = f"{concise_retry_hint.strip()}\n" if concise_retry_hint.strip() else ""
        footer = (
            retry_line
            + "Respond with EXACTLY these two fenced blocks:\n"
            "```python:concept_lib_addition\n"
            "# REQUIRED: 1 NEW concise arbitrary-dimension public helper function (MUST NOT be empty)\n"
            "```\n"
            "```python:solver_strategy_addition\n"
            "# refactored _strategy_* function(s) calling concept_lib.<new_fn>(...)\n"
            "```\n"
        )
        return header + sol_block + footer

    def build_repair_prompt(
        self,
        *,
        phase: str,
        prev_concept_addition: str,
        prev_solver_addition: str,
        train_error_feedback: str,
        repair_round: int,
    ) -> str:
        """Build Train-Only Execution Repair prompt (STRICTLY candidate code + Tier 0-1 public feedback; EvalLeak == 0)."""
        is_sleep = phase == "sleep"
        sleep_mandate = (
            "In SLEEP phase, `concept_lib_addition` MUST NOT be empty. NEVER delete or overwrite existing evolved concepts. "
            "Define EXACTLY ONE NEW concise arbitrary-dimension/size general PUBLIC helper (<= 35 lines, name NOT starting with `_`; "
            "avoid narrow fixed-2D wrappers, prefer general N x N linear solver / arbitrary-size modular matrix power / arbitrary-degree polynomial interpolation) "
            "and refactor >= 1 `_strategy_*` function to call `concept_lib.<new_fn>(...)` so it returns a non-None result across >= 2 solved tasks with strictly fewer total AST nodes.\n"
            if is_sleep
            else ""
        )
        concept_placeholder = (
            "# REQUIRED: 1 NEW concise arbitrary-dimension public helper function (MUST NOT be empty)"
            if is_sleep
            else "# corrected public helper (or empty in WAKE)"
        )
        return (
            self._no_tool_contract(single_block=False)
            + f"PHASE: {phase.upper()} — TRAIN-ONLY EXECUTION REPAIR (Round {repair_round})\n"
            "Your previous candidate failed verification on Tier 0-1 training tasks.\n"
            + sleep_mandate
            + "Fix the exact bug / generalization defect / syntax error / concept reuse issue using ONLY the training feedback below.\n"
            "Rules: exact integer/Fraction arithmetic, `examples` is a plain list of `(inp, out)` tuples, handle both scalar and list inputs safely "
            "(check `isinstance(x, int)` before iterating!), public `concept_lib` function names must NOT start with `_`, "
            "verify on ALL `examples`, never hardcode lookup tables, allowed stdlib + `concept_lib` only.\n\n"
            "=== PREVIOUS concept_lib_addition ===\n"
            f"{prev_concept_addition.strip() or '# (empty)'}\n\n"
            "=== PREVIOUS solver_strategy_addition ===\n"
            f"{prev_solver_addition.strip() or '# (empty)'}\n\n"
            "=== TRAIN-ONLY VERIFICATION FEEDBACK ===\n"
            f"{train_error_feedback[:1200]}\n\n"
            "Respond with EXACTLY these two corrected fenced blocks:\n"
            "```python:concept_lib_addition\n"
            f"{concept_placeholder}\n"
            "```\n"
            "```python:solver_strategy_addition\n"
            "# corrected def _strategy_<name>(examples): function\n"
            "```\n"
        )

    def _call_llm(self, prompt: str, *, temperature: float, phase: str, repair_round: int) -> tuple[bool, str, str]:
        self.prompt_logs.append(prompt)
        self.temperature_logs.append(float(temperature))
        self.llm_calls += 1
        self.last_call_error = ""

        if self.mock_llm_fn is not None:
            try:
                return True, str(self.mock_llm_fn(prompt, float(temperature), phase, int(repair_round))), ""
            except Exception as exc:
                self.proposer_error_count += 1
                self.last_call_error = f"mock_err:{exc}"
                return False, "", self.last_call_error

        if self.proposer_backend == "ollama":
            ok, raw, err = _invoke_ollama_raw(
                prompt,
                model=self.ollama_model,
                temperature=temperature,
                timeout_sec=self.proposer_timeout,
                host=self.ollama_host,
            )
            self._record_vram()
        elif self.proposer_backend == "agy":
            ok, raw, err = _invoke_agy_raw(prompt, model=self.agy_model, timeout_sec=self.proposer_timeout)
        else:
            ok, raw, err = _invoke_codex_raw(prompt, model=self.codex_model, timeout_sec=self.proposer_timeout)

        if not ok:
            self.proposer_error_count += 1
            self.last_call_error = err or f"{self.proposer_backend}_error"
        return ok, raw, err

    def _assemble_proposal_from_raw(
        self,
        parent: GenomeRecord,
        raw: str,
        *,
        phase: str,
        failure_target: str,
        step_idx: int,
    ) -> MutationProposal | None:
        self.last_raw_response = raw or ""
        self.last_parse_bucket = ""
        self.last_parse_detail = ""
        self.last_raw_concept_addition = ""
        self.last_raw_solver_addition = ""

        if not raw or not raw.strip():
            self.last_parse_bucket = "parse_empty"
            self.last_parse_detail = "empty_stdout"
            return None

        c_add, s_add = _parse_dual_code_blocks(raw)
        self.last_raw_concept_addition = c_add
        self.last_raw_solver_addition = s_add
        if not c_add and not s_add:
            self.last_parse_bucket = "parse_empty"
            self.last_parse_detail = "no_code_blocks"
            return None

        new_c_code, added_concepts, c_err_b, c_err_d = merge_concept_lib_addition_detailed(parent.concept_lib_code, c_add)
        new_s_code, added_strats, s_err_b, s_err_d = merge_solver_strategy_addition_detailed(parent.solver_genome_code, s_add)

        if c_err_b == "merge_syntax_error" or s_err_b == "merge_syntax_error":
            self.last_parse_bucket = "merge_syntax_error"
            self.last_parse_detail = "; ".join(x for x in (c_err_d, s_err_d) if x)
            return None

        if new_c_code == parent.concept_lib_code and new_s_code == parent.solver_genome_code:
            self.last_parse_bucket = "no_effective_diff"
            self.last_parse_detail = "; ".join(x for x in (c_err_d, s_err_d) if x) or "merged_code_identical_to_parent"
            return None

        if phase == "sleep" and c_err_b == "no_effective_diff":
            self.last_parse_bucket = "no_effective_diff"
            self.last_parse_detail = c_err_d
            return None

        ok_c, rc = audit_rsi_candidate_ast(new_c_code, allow_concept_lib=False, forbid_memorization=True)
        s_for_audit = "\n".join(
            ln
            for ln in new_s_code.splitlines()
            if "rsi.task_protocol" not in ln and not ln.strip().startswith("from __future__ import")
        )
        ok_s, rs = audit_rsi_candidate_ast(s_for_audit, allow_concept_lib=True, forbid_memorization=True)
        ast_ok = bool(ok_c and ok_s)
        ast_err = "" if ast_ok else f"concept={rc}, solver={rs}"
        if ast_ok:
            self.llm_valid_ast_count += 1

        if phase == "sleep":
            mkind = "sleep_mdl_refactor" if self.mode == "causal_llm" else "random_sleep_refactor"
        elif added_concepts and added_strats:
            mkind = "wake_dual_mut" if self.mode == "causal_llm" else "random_wake_dual_mut"
        elif added_concepts:
            mkind = "concept_mdl_add" if self.mode == "causal_llm" else "random_concept_mut"
        else:
            mkind = "wake_solver_mut" if self.mode == "causal_llm" else "random_wake_solver_mut"

        sig_names = extract_evolved_strategy_names(new_s_code)
        sig = "+".join(sig_names[-3:]) if sig_names else "seed"

        active_model_tag = (
            self.ollama_model
            if self.proposer_backend == "ollama"
            else (self.agy_model if self.proposer_backend == "agy" else (self.codex_model or "codex-default"))
        )
        return MutationProposal(
            concept_lib_code=new_c_code,
            solver_genome_code=new_s_code,
            mutation_kind=mkind,
            failure_target=failure_target if self.mode == "causal_llm" else "RANDOM",
            strategy_signature=sig,
            proposer_source=self.mode,
            phase=phase,
            authored_concepts=tuple(added_concepts),
            authored_strategies=tuple(added_strats),
            raw_concept_addition=c_add,
            raw_solver_addition=s_add,
            is_llm_authored=True,
            ast_ok=ast_ok,
            ast_error=ast_err,
            notes=f"{self.proposer_backend}:{active_model_tag}:{phase}:gen{step_idx}",
        )

    def propose_one_llm(
        self,
        parent: GenomeRecord,
        *,
        phase: str,
        diagnosis: CausalDiagnosis | None,
        parent_solutions: dict[str, str],
        step_idx: int,
        attempt_idx: int,
        repair_round: int = 0,
        prev_proposal: MutationProposal | None = None,
        train_error_feedback: str = "",
        last_rejection_hint: str = "",
    ) -> MutationProposal | None:
        """Generate ONE Wake, Sleep, or Repair candidate using identical temperature schedule across modes."""
        temp = proposal_temperature(attempt_idx, repair_round)

        if self.mode == "causal_llm" and repair_round > 0 and prev_proposal is not None and train_error_feedback:
            prompt = self.build_repair_prompt(
                phase=phase,
                prev_concept_addition=prev_proposal.raw_concept_addition,
                prev_solver_addition=prev_proposal.raw_solver_addition,
                train_error_feedback=train_error_feedback,
                repair_round=repair_round,
            )
        elif phase == "sleep":
            retry_hint = (
                "Keep the helper <= 25 lines and keep output concise to finish well within timeout."
                if (repair_round > 0 and prev_proposal is None)
                else ""
            )
            prompt = self.build_sleep_prompt(
                parent,
                parent_solutions if self.mode == "causal_llm" else {},
                step_idx=step_idx,
                concise_retry_hint=retry_hint,
            )
        else:
            prompt = self.build_wake_prompt(
                parent,
                diagnosis if self.mode == "causal_llm" else None,
                step_idx=step_idx,
                last_rejection_hint=last_rejection_hint if self.mode == "causal_llm" else "",
            )

        ok, raw, _ = self._call_llm(prompt, temperature=temp, phase=phase, repair_round=repair_round)
        if not ok:
            self.last_raw_response = ""
            self.last_parse_bucket = "proposer_error"
            self.last_parse_detail = self.last_call_error or "proposer_call_failed"
            return None

        ftarget = (
            "SLEEP_MDL_REFACTOR"
            if phase == "sleep"
            else (diagnosis.dominant_category.value if (self.mode == "causal_llm" and diagnosis is not None) else "RANDOM")
        )
        return self._assemble_proposal_from_raw(
            parent,
            raw,
            phase=phase,
            failure_target=ftarget,
            step_idx=step_idx,
        )

    def _propose_pure_symbolic(
        self,
        parent: GenomeRecord,
        parent_solutions: dict[str, str],
        rng: random.Random,
        *,
        step_idx: int,
    ) -> list[MutationProposal]:
        """Honest `no_llm_pure_search` (0 LLM calls): bottom-up OE enumeration + Plotkin Anti-Unification."""
        existing_c = set(extract_top_level_functions(parent.concept_lib_code))
        existing_s = set(extract_evolved_strategy_names(parent.solver_genome_code))

        au_name, au_src = mine_anti_unified_concept(parent_solutions, existing_c)
        new_c_code = parent.concept_lib_code
        added_c: list[str] = []
        if au_name and au_src:
            new_c_code, added_c = merge_concept_lib_addition(parent.concept_lib_code, au_src)

        configs = [(2, 3, False), (2, 4, True), (3, 3, True), (3, 5, True)]
        chosen_cfg = None
        for depth, cbound, seq_f in configs:
            cand_fn = f"_strategy_oe_d{depth}_c{cbound}_s{int(seq_f)}"
            if cand_fn not in existing_s:
                chosen_cfg = (depth, cbound, seq_f)
                break
        if chosen_cfg is None:
            chosen_cfg = (rng.choice((2, 3)), rng.choice((3, 4, 5)), True)

        oe_src = _build_pure_oe_enumerator_strategy(
            max_depth=chosen_cfg[0],
            const_bound=chosen_cfg[1],
            enable_seq_combinators=chosen_cfg[2],
            step_tag=step_idx,
        )
        new_s_code, added_s = merge_solver_strategy_addition(parent.solver_genome_code, oe_src)
        sig_names = extract_evolved_strategy_names(new_s_code)
        sig = "+".join(sig_names[-2:]) if sig_names else "oe_seed"

        return [
            MutationProposal(
                concept_lib_code=new_c_code,
                solver_genome_code=new_s_code,
                mutation_kind="pure_oe_dual" if added_c else "pure_oe_search",
                failure_target="PURE_OE_SYMBOLIC",
                strategy_signature=sig,
                proposer_source="no_llm_pure_search",
                phase="pure_oe",
                authored_concepts=tuple(added_c),
                authored_strategies=tuple(added_s),
                is_llm_authored=False,
                ast_ok=True,
                notes=f"pure_oe_depth={chosen_cfg[0]}_c={chosen_cfg[1]}_seq={chosen_cfg[2]}",
            )
        ]

    # Backward-compatible helper wrapper
    def build_prompt(
        self,
        parent: GenomeRecord,
        diagnosis: CausalDiagnosis | None,
        *,
        last_rejection_hint: str = "",
        step_idx: int = 1,
    ) -> str:
        return self.build_wake_prompt(parent, diagnosis, step_idx=step_idx, last_rejection_hint=last_rejection_hint)

    def propose(
        self,
        parent: GenomeRecord,
        diagnosis: CausalDiagnosis | None,
        rng: random.Random,
        *,
        step_idx: int = 1,
        parent_solutions: dict[str, str] | None = None,
        last_rejection_hint: str = "",
        phase: str = "wake",
    ) -> list[MutationProposal]:
        if self.mode == "no_llm_pure_search":
            return self._propose_pure_symbolic(parent, parent_solutions or {}, rng, step_idx=step_idx)
        out: list[MutationProposal] = []
        for k in range(self.proposals_per_gen):
            p = self.propose_one_llm(
                parent,
                phase=phase,
                diagnosis=diagnosis,
                parent_solutions=parent_solutions or {},
                step_idx=step_idx,
                attempt_idx=k,
                repair_round=0,
                last_rejection_hint=last_rejection_hint,
            )
            if p is not None:
                out.append(p)
        return out


# ==============================================================================
# 8. Gate 4 Fair Static Single-Model Baseline (Same Model, Blind Protocol, Zero Handicaps)
# ==============================================================================


def _extract_public_concept_lib_excerpt(concept_lib_code: str) -> str:
    """Extract clean imports + public `def` definitions from `concept_lib.py` for Axis 2 execution-backed synthesis."""
    if not concept_lib_code or not concept_lib_code.strip():
        return ""
    try:
        tree = ast.parse(concept_lib_code)
    except SyntaxError:
        return concept_lib_code.strip()[:2600]
    imps = _filter_safe_imports(tree, allow_concept_lib=False)
    defs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            seg = ast.get_source_segment(concept_lib_code, node) or ast.unparse(node)
            defs.append(seg.strip())
    parts: list[str] = []
    if imps:
        parts.append("\n".join(imps))
    parts.extend(defs)
    return "\n\n".join(parts)[:3200]


def _build_blind_task_synthesis_prompt(
    blind_view_dict: dict[str, Any],
    *,
    concept_lib_code: str | None = None,
    feedback_note: str = "",
) -> str:
    """Phase R1a v4 shared blind-task prompt (IDENTICAL base contract for `static_same_model` and Axis 2 `G_k` arms)."""
    allowed_str = "math, collections, itertools, functools, bisect, heapq, fractions, decimal, operator, typing, statistics, copy, re"
    if concept_lib_code is not None and concept_lib_code.strip():
        allowed_str += ", concept_lib"

    prompt = (
        CausalDualMutator._no_tool_contract(single_block=True)
        + "You are solving a blind rule-induction task inside an OS-isolated Python sandbox.\n"
        "Output ONLY a single Python code block defining `def synthesize(examples) -> str | None:`.\n"
        "- `examples` is the list of `(inp, out)` pairs from `train_examples` below.\n"
        "- Inside `synthesize(examples)`, run exact Python computation (e.g. `fractions.Fraction`, `math`, modular arithmetic, "
        "recurrence/matrix fitting) to infer the general mathematical/algorithmic rule, verify it on EVERY `(inp, out)` in `examples`, "
        "and return a Python source string defining a top-level function named `solve` taking one input argument that generalizes "
        "to arbitrary unseen and large inputs (O(log N) or O(N) when large scales appear; never hardcode lookup tables).\n"
        "- (For simple rules where no runtime fitting is needed, defining the top-level function named `solve` directly is also accepted as a fallback.)\n"
        f"- Allowed imports ONLY: {allowed_str}.\n"
        "- Forbidden: open, eval, exec, compile, globals, locals, getattr, type, os, sys, rsi, dunder attributes.\n\n"
        f"Blind task specification:\n{json.dumps(blind_view_dict, ensure_ascii=False)}\n"
    )
    if concept_lib_code is not None and concept_lib_code.strip():
        pub_src = _extract_public_concept_lib_excerpt(concept_lib_code)
        prompt += (
            "\nAvailable executable `concept_lib` module (you may `import concept_lib` inside `synthesize(examples)` "
            "— and inside the returned `solve` source if needed — to call these functions directly for exact computation):\n"
            f"```python\n{pub_src}\n```\n"
        )
    if feedback_note:
        prompt += f"\nPrevious attempt feedback (train-only):\n{feedback_note}\nFix the synthesis script or algorithm.\n"
    return prompt


def _run_synth_script_v4_loop(
    blind_view_dict: dict[str, Any],
    *,
    concept_lib_code: str | None,
    evolved_concept_names: Sequence[str],
    judge_fn: Any,
    proposer_backend: str,
    ollama_model: str,
    agy_model: str,
    codex_model: str,
    max_iters: int,
    proposer_timeout: float,
    ollama_host: str | None,
    script_timeout_sec: float = 10.0,
    script_runner_fn: Any = None,
    mock_llm_fn: Callable[[str, float, int], str] | None = None,
) -> dict[str, Any]:
    """Unified Phase R1a v4 OS-isolated synthesis-script execution loop (IDENTICAL for `static_same_model` and Axis 2 `G_k`)."""
    if script_runner_fn is None:
        from rsi.rsi_engine import execute_synthesis_script_isolated as _default_runner
        script_runner_fn = _default_runner

    evolved_set = set(evolved_concept_names)
    last_verdict: VerificationVerdict | None = None
    feedback_note = ""
    calls = 0
    proposer_errors = 0

    for it in range(max(1, int(max_iters))):
        prompt = _build_blind_task_synthesis_prompt(
            blind_view_dict,
            concept_lib_code=concept_lib_code,
            feedback_note=feedback_note,
        )
        calls += 1
        if mock_llm_fn is not None:
            try:
                ok, raw, err = True, str(mock_llm_fn(prompt, proposal_temperature(0, it), it)), ""
            except Exception as exc:
                ok, raw, err = False, "", f"mock_err:{exc}"
        elif proposer_backend == "ollama":
            ok, raw, err = _invoke_ollama_raw(
                prompt,
                model=ollama_model,
                temperature=proposal_temperature(0, it),
                timeout_sec=proposer_timeout,
                num_predict=1400,
                host=ollama_host,
            )
        elif proposer_backend == "agy":
            ok, raw, err = _invoke_agy_raw(prompt, model=agy_model, timeout_sec=proposer_timeout)
        else:
            ok, raw, err = _invoke_codex_raw(prompt, model=codex_model, timeout_sec=proposer_timeout)

        if not ok:
            proposer_errors += 1
            feedback_note = f"Proposer error ({err[:120]})."
            continue
        if not raw.strip():
            feedback_note = "Proposer returned empty output."
            continue

        script_code = _extract_single_python_code(raw)
        exec_res = script_runner_fn(
            script_code,
            blind_view_dict,
            concept_lib_code=concept_lib_code,
            timeout_sec=float(script_timeout_sec),
        )
        if not exec_res.get("ok"):
            feedback_note = f"Synthesis script execution failed ({exec_res.get('mode')}): {exec_res.get('error', '')[:280]}"
            continue

        cand_code = str(exec_res.get("candidate_code") or "")
        exec_mode = str(exec_res.get("mode") or "synth_script")
        traced_raw = set(exec_res.get("traced_synthesis_calls") or set())

        v: VerificationVerdict = judge_fn(cand_code)
        last_verdict = v
        if v.passed:
            traced_evolved = sorted(traced_raw & evolved_set)
            runtime_evolved = sorted(count_concept_references(cand_code, list(evolved_set)))
            used_all = sorted(set(traced_evolved) | set(runtime_evolved))
            if used_all:
                solved_via = "synth_script_with_concept_lib"
            elif exec_mode == "direct_solve_fallback":
                solved_via = "direct_solve_fallback"
            else:
                solved_via = "synth_script_standalone"
            return {
                "passed": True,
                "verdict": v,
                "llm_calls": calls,
                "proposer_errors": proposer_errors,
                "solved_via": solved_via,
                "used_evolved_concepts": used_all,
                "traced_synthesis_concepts": traced_evolved,
                "runtime_solve_concepts": runtime_evolved,
            }
        feedback_note = json.dumps(v.to_public_train_feedback(), ensure_ascii=False)[:600]

    return {
        "passed": False,
        "verdict": last_verdict,
        "llm_calls": calls,
        "proposer_errors": proposer_errors,
        "solved_via": "unsolved",
        "used_evolved_concepts": [],
        "traced_synthesis_concepts": [],
        "runtime_solve_concepts": [],
    }


def static_solve_task_with_proposer(
    blind_view_dict: dict[str, Any],
    *,
    judge_fn: Any,
    proposer_backend: str = "ollama",
    ollama_model: str = "qwen3.5:9b",
    agy_model: str = "gemini-3.8-flash-medium",
    codex_model: str = "",
    max_iters: int = 3,
    proposer_timeout: float | None = None,
    timeout_sec: float | None = None,
    ollama_host: str | None = None,
    script_runner_fn: Any = None,
    mock_llm_fn: Callable[[str, float, int], str] | None = None,
) -> dict[str, Any]:
    """Fair Gate 4 static baseline with IDENTICAL OS-isolated `synthesize(examples)` execution privilege (ZERO `concept_lib`, ZERO fastpath)."""
    resolved_timeout = (
        float(proposer_timeout)
        if proposer_timeout is not None
        else (float(timeout_sec) if timeout_sec is not None else default_proposer_timeout(proposer_backend))
    )
    return _run_synth_script_v4_loop(
        blind_view_dict,
        concept_lib_code=None,
        evolved_concept_names=(),
        judge_fn=judge_fn,
        proposer_backend=proposer_backend,
        ollama_model=ollama_model,
        agy_model=agy_model,
        codex_model=codex_model,
        max_iters=max_iters,
        proposer_timeout=resolved_timeout,
        ollama_host=ollama_host,
        script_runner_fn=script_runner_fn,
        mock_llm_fn=mock_llm_fn,
    )


def neuro_symbolic_solve_task_with_genome(
    blind_view_dict: dict[str, Any],
    *,
    concept_lib_code: str,
    evolved_concept_names: Sequence[str],
    judge_fn: Any,
    fastpath_verdict: VerificationVerdict | None = None,
    fastpath_solution: str | None = None,
    fastpath_traced_calls: set[str] | None = None,
    proposer_backend: str = "ollama",
    ollama_model: str = "qwen3.5:9b",
    agy_model: str = "gemini-3.8-flash-medium",
    codex_model: str = "",
    max_iters: int = 3,
    proposer_timeout: float | None = None,
    timeout_sec: float | None = None,
    ollama_host: str | None = None,
    script_runner_fn: Any = None,
    mock_llm_fn: Callable[[str, float, int], str] | None = None,
) -> dict[str, Any]:
    """Phase R1a v4 Axis 2 (`synth_script_v4`) evaluation under IDENTICAL budget/model/timeout as `static_same_model`:
    1. Stage 1 (0 LLM calls): check evolved `(concept_lib, solver_genome)` symbolic fastpath verdict.
    2. Stage 2 (<= `max_iters`): run identical OS-isolated `synthesize(examples)` loop with executable `concept_lib.py`
       and live `traced_synthesis_calls` recording.
    """
    evolved_set = set(evolved_concept_names)

    # Stage 1: Symbolic Fastpath (0 LLM calls)
    if fastpath_verdict is not None and fastpath_verdict.passed:
        runtime_evolved = sorted(count_concept_references(fastpath_solution or "", list(evolved_set)))
        traced_evolved = sorted(set(fastpath_traced_calls or set()) & evolved_set)
        used_all = sorted(set(traced_evolved) | set(runtime_evolved))
        return {
            "passed": True,
            "verdict": fastpath_verdict,
            "llm_calls": 0,
            "proposer_errors": 0,
            "solved_via": "symbolic_fastpath",
            "used_evolved_concepts": used_all,
            "traced_synthesis_concepts": traced_evolved,
            "runtime_solve_concepts": runtime_evolved,
        }

    # Stage 2: Synthesis-Time Script Execution with Executable `concept_lib.py`
    resolved_timeout = (
        float(proposer_timeout)
        if proposer_timeout is not None
        else (float(timeout_sec) if timeout_sec is not None else default_proposer_timeout(proposer_backend))
    )
    return _run_synth_script_v4_loop(
        blind_view_dict,
        concept_lib_code=concept_lib_code,
        evolved_concept_names=evolved_concept_names,
        judge_fn=judge_fn,
        proposer_backend=proposer_backend,
        ollama_model=ollama_model,
        agy_model=agy_model,
        codex_model=codex_model,
        max_iters=max_iters,
        proposer_timeout=resolved_timeout,
        ollama_host=ollama_host,
        script_runner_fn=script_runner_fn,
        mock_llm_fn=mock_llm_fn,
    )
