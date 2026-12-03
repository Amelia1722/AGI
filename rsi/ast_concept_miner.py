"""NEURO-RSI Phase R1-SOAR Layer 1 — Zero-Regression AST Mechanical Concept Miner (`rsi/ast_concept_miner.py`).

Replaces fragile LLM full-rewrite Sleep with 100% deterministic AST mechanical extraction:
- Detects reusable nested helper functions (`ast.FunctionDef`) inside evolved `_strategy_*` functions
  (both pure helpers and read-only closures whose free variables can be lifted into explicit arguments).
- Supports cross-strategy deduplication (folding structurally identical helpers across >= 2 strategies
  into a single `concept_lib.<name>(...)` primitive for strict two-part MDL compression).
- Carries required safe stdlib imports into `concept_lib.py` and prunes newly unused imports in
  `solver_genome.py`, guaranteeing syntactic integrity.
- Verifies EVERY extracted candidate on Tier 0-1 training tasks ONLY (`EvalLeak == 0`) with strict
  zero-regression (`train_regression == 0`), AST safety (`audit_rsi_candidate_ast`), and Gate 1 MDL
  gating (non-`None` contributing calls `reuse >= min_reuse_tasks` + AST compression).

ZERO `app/` imports, ZERO `pickle`, ZERO Hold-out access, ZERO hardcoded domain formulas.
"""

from __future__ import annotations

import ast
import builtins
import copy
from dataclasses import dataclass, field
from typing import Any, Sequence

from rsi.causal_mutator import (
    _ALLOWED_IMPORTS,
    evaluate_concept_mdl_gate,
    merge_concept_lib_addition_detailed,
)
from rsi.constitution import audit_rsi_candidate_ast
from rsi.genome_archive import ast_node_complexity, extract_top_level_functions
from rsi.rsi_engine import RSIEngine, _adapt_seed_solver_for_isolated_worker
from rsi.task_protocol import ArenaTask

_RESERVED_SOLVER_FNS: frozenset[str] = frozenset(
    {"_canon", "_fits_all_train", "_seed_synthesize_solution", "synthesize_solution"}
)
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))


@dataclass(frozen=True)
class NestedHelperCandidate:
    """One deterministic AST extraction candidate from `solver_genome.py` into `concept_lib.py`."""

    strategy_names: tuple[str, ...]
    original_name: str
    public_name: str
    free_vars: tuple[str, ...]
    concept_lib_addition: str
    solver_genome_code: str
    concept_ast_nodes: int
    cross_strategy_copies: int = 1


@dataclass
class ConceptMiningResult:
    """Verified outcome of mechanical AST concept mining on Tier 0-1 train tasks."""

    accepted: bool
    concept_lib_code: str
    solver_genome_code: str
    extracted_concepts: list[str]
    candidates_tried: list[dict[str, Any]]
    eval_before_solved: list[str]
    eval_after_solved: list[str]
    train_regression_count: int
    notes: str = ""
    concept_reuse_map: dict[str, int] = field(default_factory=dict)


def _collect_import_bindings(nodes: Sequence[ast.stmt]) -> dict[str, str]:
    """Map imported local symbol names -> canonical safe import statement strings."""
    bindings: dict[str, str] = {}
    for stmt in nodes:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".")[0]
                if root in _ALLOWED_IMPORTS:
                    local = alias.asname or root
                    bindings[local] = (
                        f"import {alias.name} as {alias.asname}" if alias.asname else f"import {alias.name}"
                    )
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            root = mod.split(".")[0]
            if root in _ALLOWED_IMPORTS and stmt.level == 0:
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    part = f"{alias.name} as {alias.asname}" if alias.asname else alias.name
                    bindings[local] = f"from {mod} import {part}"
    return bindings


def _collect_bound_and_loaded(fn_node: ast.FunctionDef) -> tuple[set[str], set[str], bool]:
    """Analyze a nested FunctionDef to find `(bound_names, loaded_names, has_nonlocal_or_global)`."""
    bound: set[str] = {fn_node.name}
    args = fn_node.args
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        bound.add(a.arg)
    if args.vararg:
        bound.add(args.vararg.arg)
    if args.kwarg:
        bound.add(args.kwarg.arg)

    loaded: set[str] = set()
    has_scope_escape = False

    for node in ast.walk(fn_node):
        if isinstance(node, (ast.Nonlocal, ast.Global)):
            has_scope_escape = True
        elif isinstance(node, ast.FunctionDef) and node is not fn_node:
            bound.add(node.name)
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                bound.add(a.arg)
            if node.args.vararg:
                bound.add(node.args.vararg.arg)
            if node.args.kwarg:
                bound.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                bound.add(a.arg)
            if node.args.vararg:
                bound.add(node.args.vararg.arg)
            if node.args.kwarg:
                bound.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                loaded.add(node.id)

    return bound, loaded, has_scope_escape


def _collect_outer_bound_names(outer_fn: ast.FunctionDef, exclude_nested: ast.FunctionDef) -> set[str]:
    """Collect names bound in the enclosing strategy function (excluding the target nested def)."""
    bound: set[str] = set()
    for a in list(outer_fn.args.posonlyargs) + list(outer_fn.args.args) + list(outer_fn.args.kwonlyargs):
        bound.add(a.arg)
    if outer_fn.args.vararg:
        bound.add(outer_fn.args.vararg.arg)
    if outer_fn.args.kwarg:
        bound.add(outer_fn.args.kwarg.arg)

    def _visit(node: ast.AST) -> None:
        if node is exclude_nested:
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.FunctionDef) and node is not outer_fn:
            bound.add(node.name)
            return
        for ch in ast.iter_child_nodes(node):
            _visit(ch)

    for stmt in outer_fn.body:
        _visit(stmt)
    return bound


def _make_public_name(raw_name: str, existing: set[str]) -> str:
    base = raw_name.lstrip("_") or "helper_fn"
    if not base[0].isalpha():
        base = f"fn_{base}"
    cand = base
    idx = 2
    while cand in existing:
        cand = f"{base}_{idx}"
        idx += 1
    return cand


def _normalized_helper_fingerprint(fn_node: ast.FunctionDef, free_vars: tuple[str, ...]) -> str:
    """Structural fingerprint ignoring only the function's own name (so duplicates across strategies match)."""
    clone = copy.deepcopy(fn_node)
    clone.name = "__HELPER__"
    clone.decorator_list = []
    # Rename self-recursive calls to canonical placeholder
    orig = fn_node.name
    for node in ast.walk(clone):
        if isinstance(node, ast.Name) and node.id == orig and isinstance(node.ctx, ast.Load):
            node.id = "__HELPER__"
    return ast.dump(clone, include_attributes=False) + f"|fv={free_vars}"


class _ReplaceHelperCalls(ast.NodeTransformer):
    """Replace calls/references to a removed nested helper with `concept_lib.<public_name>(...)`."""

    def __init__(self, target_local: str, public_name: str, free_vars: tuple[str, ...], *, use_concept_prefix: bool = True) -> None:
        self.target_local = target_local
        self.public_name = public_name
        self.free_vars = free_vars
        self.use_concept_prefix = use_concept_prefix

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST | None:
        # Remove the extracted nested definition itself when visiting outer body
        if self.use_concept_prefix and node.name == self.target_local:
            return None
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if isinstance(node.func, ast.Name) and node.func.id == self.target_local:
            if self.use_concept_prefix:
                node.func = ast.Attribute(
                    value=ast.Name(id="concept_lib", ctx=ast.Load()),
                    attr=self.public_name,
                    ctx=ast.Load(),
                )
            else:
                node.func = ast.Name(id=self.public_name, ctx=ast.Load())
            for fv in self.free_vars:
                node.args.append(ast.Name(id=fv, ctx=ast.Load()))
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.target_local and isinstance(node.ctx, ast.Load) and not self.free_vars:
            if self.use_concept_prefix:
                return ast.Attribute(
                    value=ast.Name(id="concept_lib", ctx=ast.Load()),
                    attr=self.public_name,
                    ctx=ast.Load(),
                )
            return ast.Name(id=self.public_name, ctx=ast.Load())
        return node


def _prune_unused_module_imports(mod_tree: ast.Module) -> None:
    """Remove top-level imports (other than `concept_lib` and `Any`) no longer referenced in module body."""
    used_names: set[str] = set()
    for stmt in mod_tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                used_names.add(node.id)

    new_body: list[ast.stmt] = []
    has_concept_import = False
    for stmt in mod_tree.body:
        if isinstance(stmt, ast.Import):
            kept = []
            for a in stmt.names:
                local = a.asname or a.name.split(".")[0]
                if a.name == "concept_lib":
                    has_concept_import = True
                    kept.append(a)
                elif local in used_names:
                    kept.append(a)
            if kept:
                stmt.names = kept
                new_body.append(stmt)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "typing" and any(a.name == "Any" for a in stmt.names):
                new_body.append(stmt)
                continue
            kept = [a for a in stmt.names if (a.asname or a.name) in used_names]
            if kept:
                stmt.names = kept
                new_body.append(stmt)
        else:
            new_body.append(stmt)

    if not has_concept_import:
        insert_at = 1 if (new_body and isinstance(new_body[0], ast.Expr)) else 0
        new_body.insert(insert_at, ast.Import(names=[ast.alias(name="concept_lib", asname=None)]))
    mod_tree.body = new_body


def _build_extracted_helper_code(
    fn_node: ast.FunctionDef,
    public_name: str,
    free_vars: tuple[str, ...],
    needed_imports: list[str],
) -> tuple[str, int]:
    """Construct standalone public `concept_lib.py` helper source and its AST node count."""
    fn_clone = copy.deepcopy(fn_node)
    orig_name = fn_clone.name
    fn_clone.name = public_name
    fn_clone.decorator_list = []

    for fv in free_vars:
        fn_clone.args.args.append(ast.arg(arg=fv, annotation=None))

    # Rewrite any self-recursive calls inside the extracted helper
    if orig_name != public_name or free_vars:
        rewriter = _ReplaceHelperCalls(orig_name, public_name, free_vars, use_concept_prefix=False)
        fn_clone.body = [rewriter.visit(s) for s in fn_clone.body]  # type: ignore[misc]

    ast.fix_missing_locations(fn_clone)
    fn_src = ast.unparse(fn_clone)
    imp_lines = sorted(set(needed_imports))
    full_src = ("\n".join(imp_lines) + "\n\n" + fn_src + "\n") if imp_lines else (fn_src + "\n")
    return full_src, ast_node_complexity(full_src)


def extract_nested_helper_candidates(
    solver_code: str,
    existing_concept_names: Sequence[str] | set[str] = (),
    *,
    min_helper_nodes: int = 8,
    max_free_vars: int = 3,
) -> list[NestedHelperCandidate]:
    """Deterministically extract pure/liftable nested helpers from evolved strategies in `solver_genome.py`.

    Returns cross-strategy deduplicated candidates first (highest MDL compression potential), followed by
    single-strategy nested helper candidates ordered by descending AST size.
    """
    try:
        mod_tree = ast.parse(solver_code)
    except SyntaxError:
        return []

    existing_set = set(existing_concept_names)
    mod_imports = _collect_import_bindings(mod_tree.body)
    top_level_names = {
        n.name for n in mod_tree.body if isinstance(n, ast.FunctionDef)
    }

    # Discover all eligible nested helper occurrences across evolved strategies
    raw_occurrences: list[dict[str, Any]] = []
    for top_node in mod_tree.body:
        if not isinstance(top_node, ast.FunctionDef) or top_node.name in _RESERVED_SOLVER_FNS:
            continue
        outer_imports = {**mod_imports, **_collect_import_bindings(top_node.body)}
        sibling_nested = {
            stmt.name for stmt in top_node.body if isinstance(stmt, ast.FunctionDef)
        }

        for stmt in top_node.body:
            if not isinstance(stmt, ast.FunctionDef):
                continue
            nodes_cnt = sum(1 for _ in ast.walk(stmt))
            if nodes_cnt < min_helper_nodes:
                continue

            bound, loaded, has_escape = _collect_bound_and_loaded(stmt)
            if has_escape:
                continue

            unresolved = loaded - bound - _BUILTIN_NAMES
            # Skip helpers calling other unextracted sibling nested defs or module-private helpers
            other_siblings = sibling_nested - {stmt.name}
            if unresolved & other_siblings:
                continue
            if unresolved & (top_level_names - {stmt.name}):
                continue
            if "concept_lib" in unresolved:
                # concept_lib helpers must be self-contained without importing `concept_lib`
                continue

            needed_imports: list[str] = []
            remaining_free: list[str] = []
            outer_bound = _collect_outer_bound_names(top_node, stmt)
            valid = True
            for name in sorted(unresolved):
                if name in outer_imports:
                    needed_imports.append(outer_imports[name])
                elif name in outer_bound:
                    remaining_free.append(name)
                else:
                    valid = False
                    break
            if not valid or len(remaining_free) > max_free_vars:
                continue

            # If free_vars exist, ensure target isn't used as bare non-call reference (which cannot accept extra args)
            if remaining_free:
                bare_ref = False
                for node in ast.walk(top_node):
                    if node is stmt:
                        continue
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == stmt.name:
                        continue
                    for ch in ast.iter_child_nodes(node):
                        if (
                            isinstance(ch, ast.Name)
                            and ch.id == stmt.name
                            and isinstance(ch.ctx, ast.Load)
                            and not (isinstance(node, ast.Call) and node.func is ch)
                        ):
                            bare_ref = True
                if bare_ref:
                    continue

            fv_tuple = tuple(remaining_free)
            fp = _normalized_helper_fingerprint(stmt, fv_tuple)
            raw_occurrences.append(
                {
                    "strategy_name": top_node.name,
                    "fn_node": stmt,
                    "original_name": stmt.name,
                    "free_vars": fv_tuple,
                    "needed_imports": needed_imports,
                    "fingerprint": fp,
                    "nodes": nodes_cnt,
                }
            )

    if not raw_occurrences:
        return []

    # Group by structural fingerprint so duplicate helpers across >= 2 strategies fold into ONE extraction
    grouped: dict[str, list[dict[str, Any]]] = {}
    for occ in raw_occurrences:
        grouped.setdefault(occ["fingerprint"], []).append(occ)

    candidates: list[NestedHelperCandidate] = []
    for _, group in grouped.items():
        rep = group[0]
        pub_name = _make_public_name(rep["original_name"], existing_set)
        all_imports = sorted({imp for item in group for imp in item["needed_imports"]})
        concept_add, concept_nodes = _build_extracted_helper_code(
            rep["fn_node"], pub_name, rep["free_vars"], all_imports
        )

        # Build rewritten solver_genome AST removing every occurrence in this group
        new_mod = copy.deepcopy(mod_tree)
        targets_by_strat: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
        for item in group:
            targets_by_strat.setdefault(item["strategy_name"], []).append(
                (item["original_name"], item["free_vars"])
            )

        for top_node in new_mod.body:
            if isinstance(top_node, ast.FunctionDef) and top_node.name in targets_by_strat:
                for orig_n, fvs in targets_by_strat[top_node.name]:
                    tr = _ReplaceHelperCalls(orig_n, pub_name, fvs, use_concept_prefix=True)
                    new_body: list[ast.stmt] = []
                    for s in top_node.body:
                        res = tr.visit(s)
                        if res is not None:
                            new_body.append(res)  # type: ignore[arg-type]
                    top_node.body = new_body

        _prune_unused_module_imports(new_mod)
        ast.fix_missing_locations(new_mod)
        rewritten_solver = ast.unparse(new_mod) + "\n"

        # Guarantee valid syntax
        try:
            ast.parse(rewritten_solver)
            ast.parse(concept_add)
        except SyntaxError:
            continue

        candidates.append(
            NestedHelperCandidate(
                strategy_names=tuple(sorted({item["strategy_name"] for item in group})),
                original_name=rep["original_name"],
                public_name=pub_name,
                free_vars=rep["free_vars"],
                concept_lib_addition=concept_add,
                solver_genome_code=rewritten_solver,
                concept_ast_nodes=concept_nodes,
                cross_strategy_copies=len(group),
            )
        )

    # Prioritize multi-strategy duplicates (guaranteed strong MDL gain), then largest helpers
    candidates.sort(key=lambda c: (c.cross_strategy_copies, c.concept_ast_nodes), reverse=True)
    return candidates


def mine_cross_strategy_abstraction(
    concept_lib_code: str,
    solver_genome_code: str,
    engine: RSIEngine,
    train_tasks: Sequence[ArenaTask],
    *,
    min_reuse_tasks: int = 2,
    max_extractions: int = 4,
    require_strict_mdl_compression: bool = True,
    use_two_tier_policy: bool = True,
    min_single_copy_nodes: int = 25,
) -> ConceptMiningResult:
    """Mechanically mine reusable `concept_lib.py` abstractions with ZERO train regression & 2-tier Gate 1 policy.

    Stage S2 Two-Tier Audit Policy (SPEC §5.13):
    - `cross_strategy_copies >= 2`: requires strict `mdl_gain > 0` + non-`None` `reuse >= min_reuse_tasks` + `train_regression == 0`.
    - `cross_strategy_copies == 1`: when `use_two_tier_policy=True`, permits promotion ONLY if
      `concept_ast_nodes >= min_single_copy_nodes` (25) AND non-`None` `reuse >= min_reuse_tasks` (2)
      AND `train_regression == 0` (rejecting single-task or tiny <25-node wrappers).

    Evaluates strictly on `train_tasks` (Tier 0-1 ONLY; ZERO Hold-out access).
    """
    cur_concept = concept_lib_code
    cur_solver = solver_genome_code
    cur_eval = engine.evaluate_genome_on_tasks(cur_concept, cur_solver, train_tasks)
    baseline_solved = list(cur_eval.solved_ids)

    extracted: list[str] = []
    tried_log: list[dict[str, Any]] = []
    rejected_fps: set[str] = set()

    for _ in range(max(1, int(max_extractions))):
        existing_fns = set(extract_top_level_functions(cur_concept))
        cands = extract_nested_helper_candidates(cur_solver, existing_fns)
        progressed = False

        for cand in cands:
            fp_key = f"{cand.strategy_names}:{cand.original_name}:{cand.public_name}"
            if fp_key in rejected_fps:
                continue

            merged_c, added_fns, err_b, err_d = merge_concept_lib_addition_detailed(
                cur_concept, cand.concept_lib_addition
            )
            if err_b or not added_fns:
                rejected_fps.add(fp_key)
                tried_log.append(
                    {
                        "public_name": cand.public_name,
                        "strategies": list(cand.strategy_names),
                        "copies": cand.cross_strategy_copies,
                        "concept_ast_nodes": cand.concept_ast_nodes,
                        "accepted": False,
                        "reason": f"merge_failed:{err_b}:{err_d}",
                        "train_regression": 0,
                        "reuse": 0,
                        "mdl_gain": 0.0,
                    }
                )
                continue

            ok_c, rc = audit_rsi_candidate_ast(merged_c, allow_concept_lib=False, forbid_memorization=True)
            s_for_audit = "\n".join(
                ln
                for ln in cand.solver_genome_code.splitlines()
                if "rsi.task_protocol" not in ln and not ln.strip().startswith("from __future__ import")
            )
            ok_s, rs = audit_rsi_candidate_ast(s_for_audit, allow_concept_lib=True, forbid_memorization=True)
            if not (ok_c and ok_s):
                rejected_fps.add(fp_key)
                tried_log.append(
                    {
                        "public_name": cand.public_name,
                        "strategies": list(cand.strategy_names),
                        "copies": cand.cross_strategy_copies,
                        "concept_ast_nodes": cand.concept_ast_nodes,
                        "accepted": False,
                        "reason": f"ast_rejected:c={rc},s={rs}",
                        "train_regression": 0,
                        "reuse": 0,
                        "mdl_gain": 0.0,
                    }
                )
                continue

            cand_eval = engine.evaluate_genome_on_tasks(merged_c, cand.solver_genome_code, train_tasks)
            lost = sorted(set(cur_eval.solved_ids) - set(cand_eval.solved_ids))
            if lost:
                rejected_fps.add(fp_key)
                tried_log.append(
                    {
                        "public_name": cand.public_name,
                        "strategies": list(cand.strategy_names),
                        "copies": cand.cross_strategy_copies,
                        "concept_ast_nodes": cand.concept_ast_nodes,
                        "accepted": False,
                        "reason": f"train_regression:lost={lost}",
                        "train_regression": len(lost),
                        "reuse": 0,
                        "mdl_gain": 0.0,
                    }
                )
                continue

            mdl_res = evaluate_concept_mdl_gate(
                cur_concept,
                merged_c,
                task_solutions_before=cur_eval.solutions,
                task_solutions_after=cand_eval.solutions,
                traced_task_calls=cand_eval.traced_task_calls,
                solver_code_before=_adapt_seed_solver_for_isolated_worker(cur_solver),
                solver_code_after=_adapt_seed_solver_for_isolated_worker(cand.solver_genome_code),
                min_reuse_tasks=min_reuse_tasks,
            )
            reuse_cnt = mdl_res.reused_counts.get(cand.public_name, 0)

            if cand.cross_strategy_copies >= 2:
                accepted_here = bool(mdl_res.accepted)
                reason_str = mdl_res.reason
            else:
                if reuse_cnt < int(min_reuse_tasks):
                    accepted_here = False
                    reason_str = mdl_res.reason
                elif mdl_res.accepted:
                    accepted_here = True
                    reason_str = mdl_res.reason
                elif use_two_tier_policy and cand.concept_ast_nodes >= int(min_single_copy_nodes):
                    accepted_here = True
                    reason_str = (
                        f"two_tier_single_copy_accepted:nodes={cand.concept_ast_nodes}>={min_single_copy_nodes},"
                        f"reuse={reuse_cnt},gain={mdl_res.compression_gain}"
                    )
                elif (not require_strict_mdl_compression) and cand.concept_ast_nodes >= int(min_single_copy_nodes):
                    accepted_here = True
                    reason_str = (
                        f"reuse_accepted_zero_regression:nodes={cand.concept_ast_nodes},"
                        f"reuse={reuse_cnt},gain={mdl_res.compression_gain}"
                    )
                else:
                    accepted_here = False
                    if cand.concept_ast_nodes < int(min_single_copy_nodes):
                        reason_str = f"single_copy_too_small:nodes={cand.concept_ast_nodes}<{min_single_copy_nodes}"
                    else:
                        reason_str = mdl_res.reason

            tried_log.append(
                {
                    "public_name": cand.public_name,
                    "strategies": list(cand.strategy_names),
                    "copies": cand.cross_strategy_copies,
                    "concept_ast_nodes": cand.concept_ast_nodes,
                    "accepted": bool(accepted_here),
                    "reason": reason_str,
                    "train_regression": 0,
                    "reuse": reuse_cnt,
                    "mdl_gain": mdl_res.compression_gain,
                }
            )
            if accepted_here:
                cur_concept = merged_c
                cur_solver = cand.solver_genome_code
                cur_eval = cand_eval
                extracted.append(cand.public_name)
                progressed = True
                break
            else:
                rejected_fps.add(fp_key)

        if not progressed:
            break

    final_lost = len(set(baseline_solved) - set(cur_eval.solved_ids))
    return ConceptMiningResult(
        accepted=len(extracted) > 0 and final_lost == 0,
        concept_lib_code=cur_concept,
        solver_genome_code=cur_solver,
        extracted_concepts=extracted,
        candidates_tried=tried_log,
        eval_before_solved=baseline_solved,
        eval_after_solved=list(cur_eval.solved_ids),
        train_regression_count=final_lost,
        notes=f"extracted={extracted}" if extracted else "no_candidate_passed_mdl_gate",
        concept_reuse_map=dict(cur_eval.concept_reuse_map),
    )


def _extract_helpers_from_program(code: str, *, min_nodes: int = 16) -> list[dict[str, Any]]:
    """Extract pure helper `ast.FunctionDef` definitions from a verified `solve` or `synthesize` program."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    mod_imports = _collect_import_bindings(tree.body)
    top_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    found: list[dict[str, Any]] = []

    def _inspect_fn(fn_node: ast.FunctionDef, scope_imports: dict[str, str], is_top_level: bool) -> None:
        if fn_node.name in ("solve", "synthesize"):
            return
        nodes_cnt = sum(1 for _ in ast.walk(fn_node))
        if nodes_cnt < min_nodes:
            return
        bound, loaded, has_escape = _collect_bound_and_loaded(fn_node)
        if has_escape:
            return
        unresolved = loaded - bound - _BUILTIN_NAMES
        if "concept_lib" in unresolved:
            return
        if unresolved & (top_names - {fn_node.name}):
            return
        needed_imps: list[str] = []
        for nm in sorted(unresolved):
            if nm in scope_imports:
                needed_imps.append(scope_imports[nm])
            else:
                return  # Only extract self-contained pure helpers across trajectories
        fp = _normalized_helper_fingerprint(fn_node, ())
        found.append(
            {
                "fn_node": fn_node,
                "original_name": fn_node.name,
                "needed_imports": needed_imps,
                "fingerprint": fp,
                "nodes": nodes_cnt,
                "is_top_level": is_top_level,
            }
        )

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name not in ("solve", "synthesize"):
                _inspect_fn(node, mod_imports, is_top_level=True)
            else:
                inner_imps = {**mod_imports, **_collect_import_bindings(node.body)}
                for stmt in node.body:
                    if isinstance(stmt, ast.FunctionDef):
                        _inspect_fn(stmt, inner_imps, is_top_level=False)
    return found


def _rewrite_program_with_concept(code: str, orig_name: str, public_name: str) -> str | None:
    """Remove `orig_name` definition from a program and rewrite calls to `concept_lib.<public_name>(...)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    tr = _ReplaceHelperCalls(orig_name, public_name, (), use_concept_prefix=True)
    new_body: list[ast.stmt] = []
    for stmt in tree.body:
        res = tr.visit(stmt)
        if res is not None:
            new_body.append(res)  # type: ignore[arg-type]
    tree.body = new_body
    _prune_unused_module_imports(tree)
    ast.fix_missing_locations(tree)
    try:
        out = ast.unparse(tree) + "\n"
        ast.parse(out)
        return out
    except SyntaxError:
        return None


def mine_concepts_from_verified_solutions(
    concept_lib_code: str,
    verified_solutions: dict[str, str],
    tasks_by_id: dict[str, ArenaTask],
    engine: RSIEngine,
    *,
    min_reuse_tasks: int = 2,
    min_nodes: int = 25,
    max_extractions: int = 3,
) -> dict[str, Any]:
    """Cross-trajectory AST concept miner over verified Tier 0-1 / AZR solutions (`EvalLeak == 0`).

    1. Scans verified solution / synthesis scripts for reusable pure helper `ast.FunctionDef` blocks.
    2. Deduplicates structurally identical helpers across >= `min_reuse_tasks` tasks (or extracts
       reusable >= `min_nodes` helpers shared by >= 2 verified programs) into `concept_lib.py`.
    3. Rewrites each calling solution to `concept_lib.<name>(...)` and re-verifies 100% pass via
       `engine.judge.verify_candidate` (ZERO regression guarantee).
    4. Falls back to Plotkin Anti-Unification (`mine_anti_unified_concept`) if no helper defs match
       across >= 2 single-expression solutions.
    """
    from rsi.causal_mutator import mine_anti_unified_concept

    cur_concept = concept_lib_code
    cur_solutions = dict(verified_solutions)
    extracted: list[str] = []
    refactored_by_tid: dict[str, str] = {}
    tried_log: list[dict[str, Any]] = []
    reuse_map: dict[str, int] = {}

    for _ in range(max(1, int(max_extractions))):
        existing_fns = set(extract_top_level_functions(cur_concept))
        by_fp: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for tid, code in sorted(cur_solutions.items()):
            for h in _extract_helpers_from_program(code, min_nodes=min_nodes):
                by_fp.setdefault(h["fingerprint"], []).append((tid, h))

        # Rank groups by distinct task count, then AST size
        groups = sorted(
            by_fp.values(),
            key=lambda g: (len({tid for tid, _ in g}), g[0][1]["nodes"]),
            reverse=True,
        )

        promoted_this_round = False
        for grp in groups:
            distinct_tids = sorted({tid for tid, _ in grp})
            rep = grp[0][1]
            pub_name = _make_public_name(rep["original_name"], existing_fns)
            if len(distinct_tids) < int(min_reuse_tasks):
                tried_log.append(
                    {
                        "public_name": pub_name,
                        "source": "verified_solutions_helper",
                        "tasks": distinct_tids,
                        "nodes": rep["nodes"],
                        "accepted": False,
                        "reason": f"insufficient_cross_task_reuse:{len(distinct_tids)}<{min_reuse_tasks}",
                    }
                )
                continue

            all_imps = sorted({imp for _, h in grp for imp in h["needed_imports"]})
            c_add, c_nodes = _build_extracted_helper_code(rep["fn_node"], pub_name, (), all_imps)
            merged_c, added_fns, err_b, err_d = merge_concept_lib_addition_detailed(cur_concept, c_add)
            if err_b or not added_fns:
                continue
            ok_c, rc = audit_rsi_candidate_ast(merged_c, allow_concept_lib=False, forbid_memorization=True)
            if not ok_c:
                tried_log.append(
                    {
                        "public_name": pub_name,
                        "source": "verified_solutions_helper",
                        "tasks": distinct_tids,
                        "nodes": c_nodes,
                        "accepted": False,
                        "reason": f"concept_ast_rejected:{rc}",
                    }
                )
                continue

            # Rewrite & re-verify EVERY task in this group (ZERO regression)
            rewritten_ok: dict[str, str] = {}
            all_passed = True
            for tid, h in grp:
                if tid not in tasks_by_id:
                    continue
                rw = _rewrite_program_with_concept(cur_solutions[tid], h["original_name"], pub_name)
                if not rw:
                    all_passed = False
                    break
                ok_rw, _ = audit_rsi_candidate_ast(rw, allow_concept_lib=True, forbid_memorization=True)
                if not ok_rw:
                    all_passed = False
                    break
                verdict = engine.judge.verify_candidate(
                    tasks_by_id[tid], rw, concept_lib_code=merged_c, check_constitution=False
                )
                if not verdict.passed:
                    all_passed = False
                    break
                rewritten_ok[tid] = rw

            if all_passed and len(rewritten_ok) >= int(min_reuse_tasks):
                cur_concept = merged_c
                cur_solutions.update(rewritten_ok)
                refactored_by_tid.update(rewritten_ok)
                extracted.append(pub_name)
                reuse_map[pub_name] = len(rewritten_ok)
                tried_log.append(
                    {
                        "public_name": pub_name,
                        "source": "verified_solutions_helper",
                        "tasks": sorted(rewritten_ok.keys()),
                        "nodes": c_nodes,
                        "accepted": True,
                        "reason": f"cross_trajectory_promoted:reuse={len(rewritten_ok)},nodes={c_nodes}",
                    }
                )
                promoted_this_round = True
                break
            else:
                tried_log.append(
                    {
                        "public_name": pub_name,
                        "source": "verified_solutions_helper",
                        "tasks": distinct_tids,
                        "nodes": c_nodes,
                        "accepted": False,
                        "reason": "refactor_verification_failed",
                    }
                )

        if not promoted_this_round:
            break

    # Optional Plotkin Anti-Unification over single-return solutions if we still have room
    if len(extracted) < int(max_extractions) and len(cur_solutions) >= int(min_reuse_tasks):
        existing_fns = set(extract_top_level_functions(cur_concept))
        au_name, au_src = mine_anti_unified_concept(cur_solutions, existing_fns)
        if au_name and au_src and ast_node_complexity(au_src) >= 12:
            merged_c, added_fns, err_b, _ = merge_concept_lib_addition_detailed(cur_concept, au_src)
            if not err_b and added_fns:
                ok_c, _ = audit_rsi_candidate_ast(merged_c, allow_concept_lib=False, forbid_memorization=True)
                if ok_c:
                    # Try rewriting matching single-expression `solve(x)` programs via AST unification
                    try:
                        au_tree = ast.parse(au_src)
                        au_fn = au_tree.body[0]
                        if isinstance(au_fn, ast.FunctionDef) and len(au_fn.body) == 1 and isinstance(au_fn.body[0], ast.Return):
                            pattern_expr = au_fn.body[0].value
                            param_names = [a.arg for a in au_fn.args.args]
                            matched_rw: dict[str, str] = {}

                            def _match_expr(pat: ast.AST, expr: ast.AST, env: dict[str, ast.AST]) -> bool:
                                if isinstance(pat, ast.Name) and pat.id in param_names:
                                    if pat.id in env:
                                        return ast.dump(env[pat.id], include_attributes=False) == ast.dump(expr, include_attributes=False)
                                    env[pat.id] = expr
                                    return True
                                if type(pat) is not type(expr):
                                    return False
                                if isinstance(pat, ast.BinOp) and isinstance(expr, ast.BinOp):
                                    return (
                                        type(pat.op) is type(expr.op)
                                        and _match_expr(pat.left, expr.left, env)
                                        and _match_expr(pat.right, expr.right, env)
                                    )
                                if isinstance(pat, ast.Call) and isinstance(expr, ast.Call):
                                    return (
                                        ast.dump(pat.func, include_attributes=False) == ast.dump(expr.func, include_attributes=False)
                                        and len(pat.args) == len(expr.args)
                                        and not pat.keywords
                                        and not expr.keywords
                                        and all(_match_expr(pa, ea, env) for pa, ea in zip(pat.args, expr.args))
                                    )
                                return ast.dump(pat, include_attributes=False) == ast.dump(expr, include_attributes=False)

                            for tid, code in sorted(cur_solutions.items()):
                                if tid not in tasks_by_id or pattern_expr is None:
                                    continue
                                try:
                                    st = ast.parse(code)
                                except SyntaxError:
                                    continue
                                fn0 = next((n for n in st.body if isinstance(n, ast.FunctionDef) and n.name == "solve"), None)
                                if fn0 is None or len(fn0.body) != 1 or not isinstance(fn0.body[0], ast.Return) or fn0.body[0].value is None:
                                    continue
                                env: dict[str, ast.AST] = {}
                                if _match_expr(pattern_expr, fn0.body[0].value, env) and len(env) == len(param_names):
                                    call_args = ", ".join(ast.unparse(env[p]) for p in param_names)
                                    arg_sig = ", ".join(a.arg for a in fn0.args.args)
                                    rw_code = f"import concept_lib\ndef solve({arg_sig}):\n    return concept_lib.{au_name}({call_args})\n"
                                    verdict = engine.judge.verify_candidate(
                                        tasks_by_id[tid], rw_code, concept_lib_code=merged_c, check_constitution=False
                                    )
                                    if verdict.passed:
                                        matched_rw[tid] = rw_code

                            if len(matched_rw) >= int(min_reuse_tasks):
                                cur_concept = merged_c
                                cur_solutions.update(matched_rw)
                                refactored_by_tid.update(matched_rw)
                                extracted.append(au_name)
                                reuse_map[au_name] = len(matched_rw)
                                tried_log.append(
                                    {
                                        "public_name": au_name,
                                        "source": "plotkin_anti_unification",
                                        "tasks": sorted(matched_rw.keys()),
                                        "nodes": ast_node_complexity(au_src),
                                        "accepted": True,
                                        "reason": f"anti_unification_promoted:reuse={len(matched_rw)}",
                                    }
                                )
                    except Exception:
                        pass

    return {
        "accepted": len(extracted) > 0,
        "concept_lib_code": cur_concept,
        "extracted_concepts": extracted,
        "refactored_solutions": refactored_by_tid,
        "concept_reuse_map": reuse_map,
        "tried_log": tried_log,
    }
