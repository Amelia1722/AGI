"""NEURO-RSI Phase R2 Stage R2-F — Domain-Agnostic VeRPO & Spec-Synthesis Engine (`rsi/r2f_comp_spec_engine.py`).

Implements RFC R2-F §3, §4.1 & §4.2:
- 100% domain-agnostic core: ZERO benchmark/task IDs, ZERO domain vocabulary, ZERO `pickle`,
  ZERO `torch.save`/`torch.load`, ZERO `app/` imports (`audit_rsi_core_purity` PASS).
- 2-turn OS-isolated execution-falsification loop (`run_spec_two_turn_eval`):
  Turn 1 synthesis -> visible-only execution + bounded `<= 240`-char failure summary -> Turn 2 self-repair.
- VeRPO dense verification reward & group-relative GRPO advantage computation (`compute_verpo_dense_reward`,
  `compute_grpo_group_advantages`) while enforcing strict 100% full-pass promotion gates.
- AST-audited `concept_lib` extraction, AutoDoc injection, refactoring & zero-regression promotion
  (`extract_and_promote_concepts`, `build_gen1_concept_lib_and_refactor`).
- Domain-agnostic AZR 2-stage compositional curriculum synthesis (`generate_azr_compositional_tasks`)
  with OS-isolated execution verification and strict zero-leak checking (`EvalLeak == 0`).
- Cold-start SFT pair builder, on-policy VeRPO GRPO rollout collector (`collect_r2f_verpo_grpo_groups`),
  non-`None` `reuse >= 2` concept audit (`compute_concept_reuse_audit`), and strict Step 0 / Step 1 gates.
- Zero-LLM pure-search baseline (`run_no_llm_pure_search`) under identical `SpecBudgetContract` & `AirGapGuard`.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy
from rsi.airgap_guard import get_active_airgap_guard
from rsi.constitution import audit_rsi_candidate_ast
from rsi.r2b_bootstrap_engine import (
    count_function_ast_nodes_no_docstring,
    format_autodoc_concept_summary,
    is_single_builtin_alias_or_trivial,
    normalize_concept_lib_import,
)
from rsi.r2d_repl_cegis_engine import compute_token_length_stats, extract_code_after_think

MAX_FEEDBACK_CHARS: int = 240

SPEC_SOLVER_SYSTEM_PROMPT: str = (
    "You are a rigorous Python algorithm engineer. "
    "Read the exact specification, edge cases, return schema, and complexity requirement carefully. "
    "Output exactly ONE clean, self-contained ```python ... ``` block defining `def solve(x):` with no extra prose. "
    "Use only Python builtins and safe standard library modules (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`). "
    "Do NOT call `type(...)` (use `isinstance(...)` instead) and do NOT hardcode lookup tables. "
    "Reuse `concept_lib` helpers via `import concept_lib` whenever helpful."
)


@dataclass(frozen=True)
class SpecBudgetContract:
    """Shared fairness budget contract across all Stage R2-F evaluation arms."""

    max_turns: int = 2
    max_new_tokens: int = 768
    sandbox_timeout_sec: float = 3.0
    sandbox_max_memory_mb: int = 512
    enable_z3: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turns": int(self.max_turns),
            "max_new_tokens": int(self.max_new_tokens),
            "sandbox_timeout_sec": float(self.sandbox_timeout_sec),
            "sandbox_max_memory_mb": int(self.sandbox_max_memory_mb),
            "enable_z3": bool(self.enable_z3),
        }


def _truncate_feedback(text: str, limit: int = MAX_FEEDBACK_CHARS) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


# ==============================================================================
# 1. Domain-Agnostic Blind Prompt Builders (Turn 1 & Turn 2 Repair)
# ==============================================================================


def build_spec_turn1_prompt(
    task: Any,
    *,
    concept_summary: str = "",
) -> str:
    """Build Turn-1 specification prompt strictly from `task.view` (ZERO hidden/oracle access)."""
    v = task.view
    ex_lines = [
        f"  Example {i + 1}: solve({json.dumps(e.inp, ensure_ascii=False)}) == {json.dumps(e.out, ensure_ascii=False)}"
        for i, e in enumerate(v.visible_examples)
    ]
    parts = [
        f"Implement pure Python function `def {v.entrypoint}(x):` matching signature `{v.input_schema}`.",
        "",
        "Specification:",
        v.spec_text.strip(),
        "",
        "Visible examples:",
        *ex_lines,
    ]
    if getattr(v, "z3_property_hint", ""):
        parts.extend(["", f"Formal invariant to satisfy: {v.z3_property_hint.strip()}"])
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available reusable `concept_lib` helpers (`import concept_lib` to call `concept_lib.<fn>(...)`):",
                "Note: Only call a helper when its exact input/output schema matches the task or subproblem; adapt arguments/results carefully instead of passing mismatched schemas blindly.",
                concept_summary.strip(),
            ]
        )
    parts.extend(
        [
            "",
            f"Output ONLY one clean ```python ... ``` block defining `def {v.entrypoint}(x):`.",
        ]
    )
    return "\n".join(parts)


def build_spec_turn2_repair_prompt(
    task: Any,
    *,
    prev_code: str,
    failure_summary: str,
    concept_summary: str = "",
) -> str:
    """Build Turn-2 execution-falsification repair prompt with bounded `<= 240`-char feedback."""
    v = task.view
    base = build_spec_turn1_prompt(task, concept_summary=concept_summary)
    code_snip = str(prev_code or "").strip()
    if len(code_snip) > 1200:
        code_snip = code_snip[:1197].rstrip() + "..."
    fb = _truncate_feedback(failure_summary, MAX_FEEDBACK_CHARS)
    parts = [
        base,
        "",
        "Your Turn 1 attempt:",
        f"```python\n{code_snip or '# (no valid code extracted)'}\n```",
        "",
        f"Execution / verification feedback on visible examples (<= 240 chars): {fb}",
        f"Fix the bug carefully and output ONLY one corrected ```python ... ``` block defining `def {v.entrypoint}(x):`.",
    ]
    return "\n".join(parts)


# ==============================================================================
# 2. VeRPO Dense Verification Reward & GRPO Group Advantages (RFC_R2F §3.3)
# ==============================================================================


def compute_verpo_dense_reward(
    *,
    visible_pass_frac: float,
    all_train_pass: bool,
    concept_lib_used: bool = False,
    z3_checked: bool = False,
    z3_prop_ok: bool = False,
) -> float:
    """Compute exact RFC_R2F §3.3 VeRPO dense reward:
    R = 0.5 * visible_pass_frac + 1.0 * I[all_train_pass] + 0.25 * I[all_train_pass & concept_used] + 0.15 * I[z3_prop_ok].
    """
    frac = max(0.0, min(1.0, float(visible_pass_frac)))
    r = 0.5 * frac
    if bool(all_train_pass):
        r += 1.0
        if bool(concept_lib_used):
            r += 0.25
    if bool(z3_checked) and bool(z3_prop_ok):
        r += 0.15
    return round(r, 6)


def compute_grpo_group_advantages(rewards: Sequence[float]) -> tuple[list[float], bool]:
    """Compute group-normalized GRPO advantages and whether the group has non-zero variance (`active_group`)."""
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n <= 1:
        return [0.0] * n, False
    mean = sum(vals) / float(n)
    var = sum((v - mean) ** 2 for v in vals) / float(n)
    std = math.sqrt(max(0.0, var))
    if std <= 1e-8:
        return [0.0] * n, False
    advs = [round((v - mean) / std, 6) for v in vals]
    return advs, True


# ==============================================================================
# 3. Concept Library AST Extraction, Deduplication & Zero-Regression Promotion
# ==============================================================================


def _count_ast_nodes(node: ast.AST) -> int:
    if isinstance(node, ast.FunctionDef):
        return count_function_ast_nodes_no_docstring(node)
    return sum(1 for _ in ast.walk(node))


def _is_nontrivial_helper(fn_node: ast.FunctionDef, *, min_ast_nodes: int = 15) -> bool:
    if count_function_ast_nodes_no_docstring(fn_node) < int(min_ast_nodes):
        return False
    if is_single_builtin_alias_or_trivial(fn_node):
        return False
    return True


def _normalized_func_signature_hash(fn_node: ast.FunctionDef) -> str:
    """Produce a name- and docstring-invariant structural AST dump of a helper function body for deduplication."""
    body = [
        st
        for idx, st in enumerate(fn_node.body)
        if not (
            idx == 0
            and isinstance(st, ast.Expr)
            and isinstance(st.value, ast.Constant)
            and isinstance(st.value.value, str)
        )
    ]
    clone = ast.FunctionDef(
        name="_fn",
        args=copy.deepcopy(fn_node.args),
        body=body,
        decorator_list=[],
        returns=None,
    )
    return ast.dump(clone, include_attributes=False)


def _attach_autodoc_docstring(fn_node: ast.FunctionDef, autodoc: str) -> ast.FunctionDef:
    doc = " ".join(str(autodoc or "").split()).strip()
    if not doc:
        return fn_node
    clone = copy.deepcopy(fn_node)
    if (
        clone.body
        and isinstance(clone.body[0], ast.Expr)
        and isinstance(clone.body[0].value, ast.Constant)
        and isinstance(clone.body[0].value.value, str)
    ):
        return clone
    doc_stmt = ast.Expr(value=ast.Constant(value=doc[:220]))
    clone.body = [doc_stmt, *clone.body]
    ast.fix_missing_locations(clone)
    return clone


def extract_and_promote_concepts(
    solved_records: Sequence[dict[str, Any]],
    *,
    existing_concept_lib_code: str = "",
    regression_check_fn: Callable[[str], int] | None = None,
    min_ast_nodes: int = 15,
    max_new_concepts: int = 8,
) -> dict[str, Any]:
    """Extract non-trivial AST helpers ONLY from strictly `passed==True` solutions with zero regression.

    - Strictly ignores any candidate with `passed != True` (RFC_R2F §3.3 & §4.1 Test 4).
    - Enforces `ast_nodes >= min_ast_nodes` (default 15, docstring excluded), non-triviality, AST safety,
      and structural deduplication.
    - Optionally attaches an AutoDoc summary docstring from `rec.get("autodoc")`.
    - Verifies `regression_check_fn(candidate_lib_code) == 0` before accepting each promoted helper.
    """
    existing_src = str(existing_concept_lib_code or "").strip()
    existing_names: set[str] = set()
    existing_hashes: set[str] = set()
    if existing_src:
        try:
            et = ast.parse(existing_src)
            for node in et.body:
                if isinstance(node, ast.FunctionDef):
                    existing_names.add(node.name)
                    existing_hashes.add(_normalized_func_signature_hash(node))
        except SyntaxError:
            pass

    promoted_names: list[str] = []
    promoted_meta: list[dict[str, Any]] = []
    source_to_helper_map: dict[str, str] = {}
    rejected_reasons: list[dict[str, str]] = []
    current_lib = existing_src

    for rec in solved_records:
        if len(promoted_names) >= int(max_new_concepts):
            break
        tid = str(rec.get("task_id", ""))
        if not bool(rec.get("passed", False)):
            rejected_reasons.append({"task_id": tid, "reason": "not_strict_full_pass"})
            continue
        code = str(rec.get("code") or "").strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            rejected_reasons.append({"task_id": tid, "reason": "syntax_error"})
            continue

        # Collect non-entrypoint top-level defs; if none, promote `solve` under a unique helper name
        candidate_fns: list[tuple[str, ast.FunctionDef, bool]] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name != "solve":
                candidate_fns.append((node.name, node, False))
        if not candidate_fns:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "solve":
                    safe_suffix = "".join(ch if ch.isalnum() else "_" for ch in (tid or "fn")).lower()
                    promoted_name = f"helper_{safe_suffix}"
                    renamed = ast.FunctionDef(
                        name=promoted_name,
                        args=copy.deepcopy(node.args),
                        body=copy.deepcopy(node.body),
                        decorator_list=[],
                        returns=copy.deepcopy(node.returns),
                    )
                    ast.fix_missing_locations(renamed)
                    candidate_fns.append((promoted_name, renamed, True))

        autodoc = str(rec.get("autodoc") or "").strip()
        for fn_name, fn_node, from_entrypoint in candidate_fns:
            if len(promoted_names) >= int(max_new_concepts):
                break
            if fn_name in existing_names:
                continue
            if not _is_nontrivial_helper(fn_node, min_ast_nodes=min_ast_nodes):
                rejected_reasons.append({"task_id": tid, "reason": f"trivial_or_small:{fn_name}"})
                continue
            h_sig = _normalized_func_signature_hash(fn_node)
            if h_sig in existing_hashes:
                rejected_reasons.append({"task_id": tid, "reason": f"duplicate_ast:{fn_name}"})
                continue

            fn_with_doc = _attach_autodoc_docstring(fn_node, autodoc) if (autodoc and from_entrypoint) else fn_node
            ast_nodes_val = count_function_ast_nodes_no_docstring(fn_with_doc)
            fn_src = ast.unparse(fn_with_doc)
            ok_ast, reason_ast = audit_rsi_candidate_ast(fn_src, allow_concept_lib=False, forbid_memorization=True)
            if not ok_ast:
                rejected_reasons.append({"task_id": tid, "reason": f"ast_reject:{reason_ast}"})
                continue

            # Preserve safe top-level imports used by the source module if needed
            safe_imports: list[str] = []
            for stmt in tree.body:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    imp_line = ast.unparse(stmt)
                    if "concept_lib" not in imp_line and imp_line not in current_lib:
                        safe_imports.append(imp_line)
            prefix = ("\n".join(safe_imports) + "\n") if safe_imports else ""
            candidate_lib = (prefix + current_lib + "\n\n" + fn_src).strip() if current_lib else (prefix + fn_src).strip()

            ok_lib, r_lib = audit_rsi_candidate_ast(candidate_lib, allow_concept_lib=False, forbid_memorization=False)
            if not ok_lib:
                rejected_reasons.append({"task_id": tid, "reason": f"lib_ast_reject:{r_lib}"})
                continue
            if regression_check_fn is not None:
                reg_cnt = int(regression_check_fn(candidate_lib))
                if reg_cnt > 0:
                    rejected_reasons.append({"task_id": tid, "reason": f"train_regression:{reg_cnt}"})
                    continue

            current_lib = candidate_lib
            existing_names.add(fn_name)
            existing_hashes.add(h_sig)
            promoted_names.append(fn_name)
            if tid and from_entrypoint and tid not in source_to_helper_map:
                source_to_helper_map[tid] = fn_name
            promoted_meta.append(
                {
                    "fn_name": fn_name,
                    "source_task_id": tid,
                    "ast_nodes": int(ast_nodes_val),
                    "from_entrypoint": bool(from_entrypoint),
                    "autodoc": autodoc[:220],
                }
            )

    return {
        "concept_lib_code": current_lib,
        "promoted_names": promoted_names,
        "promoted_count": len(promoted_names),
        "promoted_meta": promoted_meta,
        "source_to_helper_map": source_to_helper_map,
        "total_concepts": len(existing_names),
        "rejected": rejected_reasons,
    }


# ==============================================================================
# 4. Two-Turn Execution-Falsification Evaluation Loop (AirGapGuard ON)
# ==============================================================================


def run_spec_two_turn_eval(
    tasks: Sequence[Any],
    *,
    generate_fn: Callable[[list[str], list[float], int], dict[str, Any]],
    judge: Any,
    concept_lib_code: str = "",
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.4,
    seed: int = 0,
    budget: SpecBudgetContract | None = None,
    emitted_prompts_sink: list[str] | None = None,
) -> dict[str, Any]:
    """Run domain-agnostic 2-turn execution-guided self-correction loop under `AirGapGuard`."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: run_spec_two_turn_eval must execute inside AirGapGuard")

    t0 = time.perf_counter()
    b = budget or SpecBudgetContract()
    concept_summary = format_autodoc_concept_summary(concept_lib_code)

    # Turn 1
    t1_prompts = [build_spec_turn1_prompt(t, concept_summary=concept_summary) for t in tasks]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(t1_prompts)

    g1 = generate_fn(t1_prompts, [float(turn1_temperature)] * len(t1_prompts), int(seed) + 100)
    t1_outs = list(g1.get("outputs") or [""] * len(t1_prompts))
    t1_toks = list(g1.get("output_token_counts") or [len(str(o).split()) for o in t1_outs])
    t1_gen_sec = float(g1.get("generation_elapsed_sec") or g1.get("elapsed_sec") or 0.0)

    t1_codes: list[str] = []
    t1_vis_verdicts: list[Any] = []
    need_t2_indices: list[int] = []
    t2_prompts: list[str] = []

    for idx, (task, raw1) in enumerate(zip(tasks, t1_outs)):
        code1 = extract_code_after_think(raw1, prefer_solve=True)
        code1 = normalize_concept_lib_import(code1, concept_lib_code) if code1 else ""
        t1_codes.append(code1)
        if code1 and "def solve" in code1:
            v1 = judge.evaluate_visible_only(
                task,
                code1,
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
        else:
            v1 = judge.evaluate_visible_only(
                task,
                "def solve(x):\n    return None\n",
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
            v1.passed = False
            v1.ast_ok = False
            v1.visible_passed = 0
            v1.failure_category = "NO_CODE_EXTRACTED"
            v1.failure_summary = "No valid ```python``` block defining `def solve(x):` was extracted."
        t1_vis_verdicts.append(v1)
        if b.max_turns >= 2 and not v1.passed:
            need_t2_indices.append(idx)
            t2_prompts.append(
                build_spec_turn2_repair_prompt(
                    task,
                    prev_code=code1,
                    failure_summary=v1.failure_summary or v1.failure_category,
                    concept_summary=concept_summary,
                )
            )

    # Turn 2 (self-correction only for Turn 1 visible failures)
    t2_codes: dict[int, str] = {}
    t2_vis_verdicts: dict[int, Any] = {}
    t2_toks: list[int] = []
    t2_gen_sec = 0.0
    g2: dict[str, Any] | None = None

    if need_t2_indices:
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(t2_prompts)
        g2 = generate_fn(t2_prompts, [float(turn2_temperature)] * len(t2_prompts), int(seed) + 200)
        t2_outs = list(g2.get("outputs") or [""] * len(t2_prompts))
        t2_toks = list(g2.get("output_token_counts") or [len(str(o).split()) for o in t2_outs])
        t2_gen_sec = float(g2.get("generation_elapsed_sec") or g2.get("elapsed_sec") or 0.0)
        for orig_idx, raw2 in zip(need_t2_indices, t2_outs):
            code2 = extract_code_after_think(raw2, prefer_solve=True)
            code2 = normalize_concept_lib_import(code2, concept_lib_code) if code2 else ""
            t2_codes[orig_idx] = code2
            if code2 and "def solve" in code2:
                v2 = judge.evaluate_visible_only(
                    tasks[orig_idx],
                    code2,
                    concept_lib_code=concept_lib_code,
                    timeout_sec=b.sandbox_timeout_sec,
                    max_memory_mb=b.sandbox_max_memory_mb,
                )
            else:
                v2 = judge.evaluate_visible_only(
                    tasks[orig_idx],
                    "def solve(x):\n    return None\n",
                    concept_lib_code=concept_lib_code,
                    timeout_sec=b.sandbox_timeout_sec,
                    max_memory_mb=b.sandbox_max_memory_mb,
                )
                v2.passed = False
                v2.ast_ok = False
                v2.visible_passed = 0
                v2.failure_category = "NO_CODE_EXTRACTED"
                v2.failure_summary = "No valid ```python``` block defining `def solve(x):` was extracted."
            t2_vis_verdicts[orig_idx] = v2

    # Select best candidate strictly by visible score, then grade via unforgeable `verify_full`
    per_task: list[dict[str, Any]] = []
    solved_code_map: dict[str, str] = {}
    turn1_full_pass_ids: list[str] = []
    final_pass_ids: list[str] = []
    turn2_repaired_ids: list[str] = []
    tier_stats: dict[str, dict[str, int]] = {}
    concept_used_ids: list[str] = []
    z3_checked_cnt = 0
    z3_passed_cnt = 0

    for idx, task in enumerate(tasks):
        tid = task.view.task_id
        tier_k = str(task.view.tier)
        tier_stats.setdefault(tier_k, {"solved": 0, "total": 0})
        tier_stats[tier_k]["total"] += 1

        c1 = t1_codes[idx]
        v1 = t1_vis_verdicts[idx]
        chosen_turn = 1
        chosen_code = c1
        if idx in t2_vis_verdicts:
            v2 = t2_vis_verdicts[idx]
            s1 = (1 if v1.passed else 0, int(v1.visible_passed), 1 if (v1.z3_checked and v1.z3_prop_ok) else 0)
            s2 = (1 if v2.passed else 0, int(v2.visible_passed), 1 if (v2.z3_checked and v2.z3_prop_ok) else 0)
            if s2 >= s1 and t2_codes[idx]:
                chosen_turn = 2
                chosen_code = t2_codes[idx]

        # Grade Turn 1 alone for transparent pass@Turn1 metric
        full_t1 = (
            judge.verify_full(
                task,
                c1,
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
            if (c1 and "def solve" in c1)
            else None
        )
        t1_passed = bool(full_t1 is not None and full_t1.passed)
        if t1_passed:
            turn1_full_pass_ids.append(tid)

        if chosen_turn == 1 and full_t1 is not None:
            full_chosen = full_t1
        elif chosen_code and "def solve" in chosen_code:
            full_chosen = judge.verify_full(
                task,
                chosen_code,
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
        else:
            full_chosen = judge.verify_full(
                task,
                "def solve(x):\n    return None\n",
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
            full_chosen.passed = False
            full_chosen.failure_category = "NO_CODE_EXTRACTED"

        if full_chosen.z3_checked:
            z3_checked_cnt += 1
            if full_chosen.z3_prop_ok:
                z3_passed_cnt += 1
        if full_chosen.passed:
            final_pass_ids.append(tid)
            solved_code_map[tid] = chosen_code
            tier_stats[tier_k]["solved"] += 1
            if chosen_turn == 2 and not t1_passed:
                turn2_repaired_ids.append(tid)
            if full_chosen.concept_lib_used:
                concept_used_ids.append(tid)

        dense_r = compute_verpo_dense_reward(
            visible_pass_frac=full_chosen.visible_pass_frac,
            all_train_pass=full_chosen.passed,
            concept_lib_used=full_chosen.concept_lib_used,
            z3_checked=full_chosen.z3_checked,
            z3_prop_ok=full_chosen.z3_prop_ok,
        )
        row = full_chosen.to_dict()
        row["turn1_passed"] = t1_passed
        row["chosen_turn"] = chosen_turn
        row["turn2_attempted"] = idx in t2_vis_verdicts
        row["turn2_repaired"] = bool(full_chosen.passed and chosen_turn == 2 and not t1_passed)
        row["verpo_reward"] = dense_r
        per_task.append(row)

    all_toks = list(t1_toks) + list(t2_toks)
    tok_stats = compute_token_length_stats(all_toks)
    gen_sec = t1_gen_sec + t2_gen_sec
    tps = round(tok_stats["total"] / max(1e-4, gen_sec), 2) if tok_stats["total"] > 0 else 0.0

    return {
        "total_count": len(tasks),
        "solved_count": len(final_pass_ids),
        "pass_rate": round(len(final_pass_ids) / max(1, len(tasks)), 4),
        "solved_ids": final_pass_ids,
        "turn1_solved_count": len(turn1_full_pass_ids),
        "turn1_solved_ids": turn1_full_pass_ids,
        "turn2_attempted_count": len(need_t2_indices),
        "turn2_repaired_count": len(turn2_repaired_ids),
        "turn2_repaired_ids": turn2_repaired_ids,
        "tier_breakdown": tier_stats,
        "concept_used_solved_count": len(concept_used_ids),
        "concept_used_solved_ids": concept_used_ids,
        "z3_checked_count": z3_checked_cnt,
        "z3_passed_count": z3_passed_cnt,
        "mean_verpo_reward": round(
            sum(r["verpo_reward"] for r in per_task) / max(1, len(per_task)), 4
        ),
        "token_length_stats": tok_stats,
        "tokens_per_sec": tps,
        "generation_elapsed_sec": round(gen_sec, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "budget_contract": b.to_dict(),
        "solved_code_map": solved_code_map,
        "per_task": per_task,
        "turn1_gen_meta": {k: g1.get(k) for k in ("tokens_per_sec", "elapsed_sec", "vram_mb")},
        "turn2_gen_meta": (
            {k: g2.get(k) for k in ("tokens_per_sec", "elapsed_sec", "vram_mb")} if g2 is not None else None
        ),
    }


# ==============================================================================
# 5. Zero-LLM Pure-Search Control (`no_llm_pure_search`, RFC_R2F §4.1 Test 5)
# ==============================================================================


_GENERIC_SEARCH_CANDIDATES: tuple[str, ...] = (
    "def solve(x):\n    return x\n",
    "def solve(x):\n    return []\n",
    "def solve(x):\n    return 0\n",
    "def solve(x):\n    return {}\n",
    "def solve(x):\n    return sorted(x) if isinstance(x, list) else x\n",
    "def solve(x):\n    return list(reversed(x)) if isinstance(x, list) else x\n",
    "def solve(x):\n    return sum(x) if isinstance(x, list) and all(isinstance(v, int) for v in x) else 0\n",
    "def solve(x):\n    return len(x) if hasattr(x, '__len__') else 0\n",
)


def run_no_llm_pure_search(
    tasks: Sequence[Any],
    *,
    judge: Any,
    concept_lib_code: str = "",
    budget: SpecBudgetContract | None = None,
) -> dict[str, Any]:
    """Zero-LLM domain-agnostic enumerative search control under identical `SpecBudgetContract` & `AirGapGuard`."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: run_no_llm_pure_search must execute inside AirGapGuard")

    t0 = time.perf_counter()
    b = budget or SpecBudgetContract()
    # Filter candidates through AST shield cleanly (e.g. drop any candidate with dunders)
    candidates: list[str] = []
    for c in _GENERIC_SEARCH_CANDIDATES:
        ok_a, _ = audit_rsi_candidate_ast(c, allow_concept_lib=False, forbid_memorization=True)
        if ok_a:
            candidates.append(c)

    # Also include direct calls to any promoted `concept_lib` helpers if provided
    if concept_lib_code.strip():
        try:
            tree = ast.parse(concept_lib_code)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and len(node.args.args) == 1:
                    candidates.append(f"import concept_lib\ndef solve(x):\n    return concept_lib.{node.name}(x)\n")
        except SyntaxError:
            pass

    solved_ids: list[str] = []
    per_task: list[dict[str, Any]] = []
    for task in tasks:
        best_code = candidates[0]
        best_score = (-1, -1)
        for cand in candidates:
            vis = judge.evaluate_visible_only(
                task,
                cand,
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
            sc = (1 if vis.passed else 0, int(vis.visible_passed))
            if sc > best_score:
                best_score = sc
                best_code = cand
            if vis.passed:
                break
        full = judge.verify_full(
            task,
            best_code,
            concept_lib_code=concept_lib_code,
            timeout_sec=b.sandbox_timeout_sec,
            max_memory_mb=b.sandbox_max_memory_mb,
        )
        if full.passed:
            solved_ids.append(task.view.task_id)
        per_task.append(full.to_dict())

    return {
        "arm": "no_llm_pure_search",
        "llm_calls": 0,
        "candidates_tested_per_task_cap": len(candidates),
        "total_count": len(tasks),
        "solved_count": len(solved_ids),
        "pass_rate": round(len(solved_ids) / max(1, len(tasks)), 4),
        "solved_ids": solved_ids,
        "budget_contract": b.to_dict(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "per_task": per_task,
    }


# ==============================================================================
# 6. Step 0 Calibration Quantitative Go / No-Go Gate (RFC_R2F §4.1)
# ==============================================================================


def evaluate_r2f_step0_gate(
    *,
    train16_solved: int,
    tier1_solved: int,
    syntax_passed: int,
    peak_proc_mb: float,
    peak_gpu_mb: float,
    python_gpu_procs: int,
    ollama_ps_mb: float,
    holdout_touched: bool,
    eval_leak_zero: bool,
    external_ai_calls: int,
    manifest_verified: bool,
) -> dict[str, Any]:
    """Evaluate strict RFC_R2F §4.1 Step 0 calibration difficulty-window and hygiene gate."""
    checks = {
        "manifest_verified": bool(manifest_verified),
        "holdout_touched_false": not bool(holdout_touched),
        "eval_leak_zero": bool(eval_leak_zero),
        "external_ai_calls_zero": int(external_ai_calls) == 0,
        "syntax_6_of_6": int(syntax_passed) >= 6,
        "peak_proc_le_5632": float(peak_proc_mb) <= 5632.0,
        "peak_gpu_le_9216": float(peak_gpu_mb) <= 9216.0,
        "python_gpu_procs_zero": int(python_gpu_procs) == 0,
        "ollama_ps_zero": float(ollama_ps_mb) == 0.0,
        "train16_ge_4": int(train16_solved) >= 4,
        "train16_le_12": int(train16_solved) <= 12,
        "tier1_le_5": int(tier1_solved) <= 5,
    }
    difficulty_ok = checks["train16_ge_4"] and checks["train16_le_12"] and checks["tier1_le_5"]
    hygiene_ok = all(
        checks[k]
        for k in (
            "manifest_verified",
            "holdout_touched_false",
            "eval_leak_zero",
            "external_ai_calls_zero",
            "syntax_6_of_6",
            "peak_proc_le_5632",
            "peak_gpu_le_9216",
            "python_gpu_procs_zero",
            "ollama_ps_zero",
        )
    )
    verdict = "GO" if (difficulty_ok and hygiene_ok) else "NO-GO"
    return {
        "verdict": verdict,
        "step0_pass": verdict == "GO",
        "difficulty_window_pass": difficulty_ok,
        "hygiene_and_isolation_pass": hygiene_ok,
        "train16_solved": int(train16_solved),
        "tier1_solved": int(tier1_solved),
        "details": checks,
    }


# ==============================================================================
# 7. Domain-Agnostic Synthetic Task Structures & Gen 1/2 Concept Refactoring
# ==============================================================================


@dataclass(frozen=True)
class SyntheticSpecExample:
    inp: Any
    out: Any


@dataclass(frozen=True)
class SyntheticBlindSpecView:
    task_id: str
    tier: int
    split: str
    entrypoint: str
    input_schema: str
    spec_text: str
    visible_examples: tuple[SyntheticSpecExample, ...]
    z3_property_hint: str = ""


@dataclass(frozen=True)
class SyntheticSpecOracle:
    hidden_tests: tuple[SyntheticSpecExample, ...]
    reference_code: str
    oracle_fingerprint: str
    families: tuple[str, ...]
    z3_property_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class SyntheticSpecTask:
    view: SyntheticBlindSpecView
    oracle: SyntheticSpecOracle


def _make_task_autodoc(task: Any) -> str:
    v = task.view
    first_line = ""
    for ln in str(v.spec_text or "").splitlines():
        s = ln.strip()
        if s:
            first_line = s
            break
    if len(first_line) > 130:
        first_line = first_line[:127].rstrip() + "..."
    schema = " ".join(str(v.input_schema or "").split())[:70]
    return f"Schema: {schema}. {first_line}".strip()


def build_gen1_concept_lib_and_refactor(
    train_tasks: Sequence[Any],
    verified_code_map: dict[str, str],
    *,
    judge: Any,
    existing_concept_lib_code: str = "",
    existing_source_to_helper_map: dict[str, str] | None = None,
    budget: SpecBudgetContract | None = None,
    min_ast_nodes: int = 15,
    max_new_concepts: int = 8,
    max_promote_elapsed_ms: float | None = 1500.0,
) -> dict[str, Any]:
    """Promote verified, latency-stable solutions to `concept_lib` with AutoDoc, refactor callers & prove `train_regression == 0`."""
    b = budget or SpecBudgetContract()
    task_by_id = {t.view.task_id: t for t in train_tasks}

    # Re-verify every candidate strictly via `judge.verify_full` (prefer lower-tier primitives first)
    ordered_tasks = sorted(train_tasks, key=lambda t: (int(t.view.tier), str(t.view.task_id)))
    verified_records: list[dict[str, Any]] = []
    verified_original_map: dict[str, str] = {}
    slow_verified_ids: list[str] = []
    for task in ordered_tasks:
        tid = task.view.task_id
        code = str(verified_code_map.get(tid) or "").strip()
        if not code:
            continue
        v = judge.verify_full(
            task,
            code,
            concept_lib_code=existing_concept_lib_code,
            timeout_sec=b.sandbox_timeout_sec,
            max_memory_mb=b.sandbox_max_memory_mb,
        )
        if v.passed:
            if max_promote_elapsed_ms is not None and float(v.elapsed_ms) > float(max_promote_elapsed_ms):
                slow_verified_ids.append(tid)
                continue
            verified_original_map[tid] = code
            verified_records.append(
                {
                    "task_id": tid,
                    "passed": True,
                    "code": code,
                    "autodoc": _make_task_autodoc(task),
                }
            )

    def _check_regression(candidate_lib: str) -> int:
        reg = 0
        for tid, orig_code in verified_original_map.items():
            vr = judge.verify_full(
                task_by_id[tid],
                orig_code,
                concept_lib_code=candidate_lib,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
            if not vr.passed:
                reg += 1
        return reg

    promo = extract_and_promote_concepts(
        verified_records,
        existing_concept_lib_code=existing_concept_lib_code,
        regression_check_fn=_check_regression,
        min_ast_nodes=int(min_ast_nodes),
        max_new_concepts=int(max_new_concepts),
    )
    concept_lib_code = str(promo["concept_lib_code"])
    source_to_helper = dict(existing_source_to_helper_map or {})
    source_to_helper.update(dict(promo.get("source_to_helper_map") or {}))

    # Refactor every promoted task into a clean `concept_lib` caller and verify 100% pass + non-None call trace
    refactored_code_map: dict[str, str] = dict(verified_original_map)
    refactored_traces: dict[str, list[str]] = {}
    regression_count = 0

    for tid, orig_code in verified_original_map.items():
        task = task_by_id[tid]
        helper_name = source_to_helper.get(tid)
        if helper_name:
            cand_ref = f"import concept_lib\n\ndef {task.view.entrypoint}(x):\n    return concept_lib.{helper_name}(x)\n"
            vr = judge.verify_full(
                task,
                cand_ref,
                concept_lib_code=concept_lib_code,
                timeout_sec=b.sandbox_timeout_sec,
                max_memory_mb=b.sandbox_max_memory_mb,
            )
            if vr.passed and vr.concept_lib_used and helper_name in vr.called_concepts_non_none:
                refactored_code_map[tid] = cand_ref
                refactored_traces[tid] = list(vr.called_concepts_non_none)
                continue
        # Fallback: verify original code still passes under updated `concept_lib`
        vo = judge.verify_full(
            task,
            orig_code,
            concept_lib_code=concept_lib_code,
            timeout_sec=b.sandbox_timeout_sec,
            max_memory_mb=b.sandbox_max_memory_mb,
        )
        if not vo.passed:
            regression_count += 1
        elif vo.called_concepts_non_none:
            refactored_traces[tid] = list(vo.called_concepts_non_none)

    return {
        "concept_lib_code": concept_lib_code,
        "promoted_names": list(promo["promoted_names"]),
        "promoted_count": int(promo["promoted_count"]),
        "promoted_meta": list(promo.get("promoted_meta") or []),
        "total_concepts": int(promo["total_concepts"]),
        "source_to_helper_map": source_to_helper,
        "verified_train_count": len(verified_original_map),
        "verified_train_ids": sorted(verified_original_map.keys()),
        "slow_verified_excluded_ids": sorted(slow_verified_ids),
        "refactored_code_map": refactored_code_map,
        "refactored_traces": refactored_traces,
        "train_regression_count": int(regression_count),
        "rejected": list(promo.get("rejected") or []),
    }


# ==============================================================================
# 8. Domain-Agnostic AZR 2-Stage Compositional Curriculum Generator (EvalLeak==0)
# ==============================================================================

_AZR_EXEC_WORKER = r"""
import builtins, contextlib, copy, io, json, sys, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "type", "object", "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_missing")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    inputs = list(payload.get("inputs") or [])
    non_none_calls = {}
    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    if callable(v):
                        def _wrap(fn, fn_name):
                            def _wrapped(*args, **kwargs):
                                res = fn(*args, **kwargs)
                                if res is not None:
                                    non_none_calls[fn_name] = non_none_calls.get(fn_name, 0) + 1
                                return res
                            return _wrapped
                        setattr(concept_mod, k, _wrap(v, k))
                    else:
                        setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"clib:{exc}"}))
            return
    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__azr__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, "<azr_ref>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"exec:{exc}"}))
        return
    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "error": "missing_solve"}))
        return
    outs = []
    for inp in inputs:
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                out = fn(copy.deepcopy(inp))
            json.dumps(out)
            outs.append(out)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"run:{exc}"}))
            return
    print(json.dumps({"ok": True, "outputs": outs, "non_none_calls": non_none_calls}))

if __name__ == "__main__":
    _main()
"""


def _azr_pairwise_ref_code(fn_a: str, fn_b: str) -> str:
    return (
        "import concept_lib\n\n"
        "def _measure(val):\n"
        "    if isinstance(val, bool):\n"
        "        return 1 if val else 0\n"
        "    if isinstance(val, int):\n"
        "        return val\n"
        "    if isinstance(val, (list, tuple, dict, str)):\n"
        "        return len(val)\n"
        "    return 0\n\n"
        "def solve(x):\n"
        f"    res_a = concept_lib.{fn_a}(x[\"first\"])\n"
        f"    res_b = concept_lib.{fn_b}(x[\"second\"])\n"
        "    ma = _measure(res_a)\n"
        "    mb = _measure(res_b)\n"
        "    if x[\"mode\"] == 0:\n"
        "        return {\"first_out\": res_a, \"second_out\": res_b, \"metric\": ma + mb}\n"
        "    return {\"first_out\": res_b, \"second_out\": res_a, \"metric\": ma - mb}\n"
    )


def _azr_batch_map_ref_code(fn_a: str) -> str:
    return (
        "import concept_lib\n\n"
        "def _is_nonempty(val):\n"
        "    if val is None or val is False:\n"
        "        return False\n"
        "    if isinstance(val, (list, tuple, dict, str)):\n"
        "        return len(val) > 0\n"
        "    return True\n\n"
        "def solve(x):\n"
        f"    mapped = [concept_lib.{fn_a}(item) for item in x[\"items\"]]\n"
        "    if x[\"reverse\"]:\n"
        "        mapped = list(reversed(mapped))\n"
        "    non_empty = sum(1 for v in mapped if _is_nonempty(v))\n"
        "    return {\"results\": mapped, \"count\": len(mapped), \"non_empty\": non_empty}\n"
    )


def generate_azr_compositional_tasks(
    train_tasks: Sequence[Any],
    source_to_helper_map: dict[str, str],
    concept_lib_code: str,
    *,
    judge: Any,
    executor: Any,
    holdout_tasks: Sequence[Any] = (),
    leak_check_fn: Callable[[Sequence[str], Sequence[Any]], tuple[bool, list[str]]] | None = None,
    seed: int = 0,
    max_tasks: int = 10,
    budget: SpecBudgetContract | None = None,
) -> dict[str, Any]:
    """Generate domain-agnostic 2-stage compositional AZR tasks strictly from Train visible examples + `concept_lib`.

    Guarantees:
    - ZERO hidden test access (uses `task.view.visible_examples` ONLY).
    - Every generated task has 4 visible + 8 hidden OS-isolated verified I/O cases, non-constant outputs,
      real non-`None` `concept_lib` call verification via `judge.verify_full`, and `EvalLeak == 0`.
    """
    b = budget or SpecBudgetContract()
    rng = random.Random(int(seed))
    task_by_id = {t.view.task_id: t for t in train_tasks}

    # Build ordered list of (helper_name, source_task, visible_inputs) strictly from Train visible examples
    avail: list[tuple[str, Any, list[Any]]] = []
    for tid in sorted(source_to_helper_map.keys()):
        if tid not in task_by_id:
            continue
        t = task_by_id[tid]
        vis_inps = [copy.deepcopy(ex.inp) for ex in t.view.visible_examples]
        if len(vis_inps) >= 2:
            avail.append((str(source_to_helper_map[tid]), t, vis_inps))

    if not avail or not concept_lib_code.strip():
        return {
            "tasks": [],
            "stats": {
                "generated_count": 0,
                "attempted_count": 0,
                "eval_leak_count": 0,
                "eval_leak_zero": True,
                "per_task_called_concepts": {},
                "concept_azr_reuse_map": {},
            },
        }

    # Construct candidate compositional specifications:
    # 1) Pairwise dual-concept compositions (covers helpers across distinct pairs)
    # 2) Diverse batch-map compositions over single helpers (ensures unseen template diversity for GRPO)
    # 3) Stride-2 pairwise compositions as additional supplement
    candidates: list[dict[str, Any]] = []
    n_h = len(avail)
    if n_h >= 2:
        for i in range(min(n_h, 6)):
            j = (i + 1) % n_h
            fn_a, t_a, inps_a = avail[i]
            fn_b, t_b, inps_b = avail[j]
            raw_inps: list[dict[str, Any]] = []
            for idx_a, ia in enumerate(inps_a):
                for idx_b, ib in enumerate(inps_b):
                    raw_inps.append(
                        {
                            "first": copy.deepcopy(ia),
                            "second": copy.deepcopy(ib),
                            "mode": (idx_a + idx_b) % 2,
                        }
                    )
            rng.shuffle(raw_inps)
            chosen_inps = raw_inps[:12]
            if len(chosen_inps) < 12:
                continue
            ref_code = _azr_pairwise_ref_code(fn_a, fn_b)
            spec_text = (
                f"Two-stage joint composition using `concept_lib.{fn_a}` and `concept_lib.{fn_b}`.\n"
                f"Given a dict x with keys 'first' (input schema: {t_a.view.input_schema}), "
                f"'second' (input schema: {t_b.view.input_schema}), and 'mode' (int in {{0, 1}}):\n"
                f"1. Compute res_a = concept_lib.{fn_a}(x['first']) and res_b = concept_lib.{fn_b}(x['second']).\n"
                f"2. Define _measure(val): 1 if val is True else (0 if val is False else (val if isinstance(val, int) "
                f"else (len(val) if isinstance(val, (list, tuple, dict, str)) else 0))).\n"
                f"3. Let ma = _measure(res_a) and mb = _measure(res_b).\n"
                f"4. If x['mode'] == 0, return {{'first_out': res_a, 'second_out': res_b, 'metric': ma + mb}}; "
                f"otherwise return {{'first_out': res_b, 'second_out': res_a, 'metric': ma - mb}}."
            )
            candidates.append(
                {
                    "kind": "pairwise_dual",
                    "expected_helpers": sorted({fn_a, fn_b}),
                    "input_schema": "dict{first, second, mode} -> dict{first_out, second_out, metric}",
                    "spec_text": spec_text,
                    "ref_code": ref_code,
                    "inputs": chosen_inps,
                }
            )

    for fn_a, t_a, inps_a in avail:
        batch_inps: list[dict[str, Any]] = []
        m = len(inps_a)
        for i in range(m):
            for rev in (False, True):
                batch_inps.append({"items": [copy.deepcopy(inps_a[i]), copy.deepcopy(inps_a[(i + 1) % m])], "reverse": rev})
            batch_inps.append(
                {
                    "items": [copy.deepcopy(inps_a[i]), copy.deepcopy(inps_a[(i + 1) % m]), copy.deepcopy(inps_a[(i + 2) % m])],
                    "reverse": bool(i % 2 == 1),
                }
            )
        batch_inps.append({"items": [], "reverse": False})
        rng.shuffle(batch_inps)
        chosen_inps = batch_inps[:12]
        if len(chosen_inps) < 12:
            continue
        ref_code = _azr_batch_map_ref_code(fn_a)
        spec_text = (
            f"Two-stage batch composition using `concept_lib.{fn_a}`.\n"
            f"Given a dict x with keys 'items' (list of inputs, each matching {t_a.view.input_schema}) and 'reverse' (bool):\n"
            f"1. Apply concept_lib.{fn_a}(item) to each element of x['items'] in order to build `mapped`.\n"
            f"2. If x['reverse'] is True, reverse the list `mapped`.\n"
            f"3. Count `non_empty`: elements v of `mapped` that are neither None nor False, and if isinstance(v, (list, tuple, dict, str)) have len(v) > 0.\n"
            f"4. Return {{'results': mapped, 'count': len(mapped), 'non_empty': non_empty}}."
        )
        candidates.append(
            {
                "kind": "batch_map",
                "expected_helpers": [fn_a],
                "input_schema": "dict{items, reverse} -> dict{results, count, non_empty}",
                "spec_text": spec_text,
                "ref_code": ref_code,
                "inputs": chosen_inps,
            }
        )

    if n_h >= 3:
        for i in range(n_h):
            j = (i + 2) % n_h
            if i == j:
                continue
            fn_a, t_a, inps_a = avail[i]
            fn_b, t_b, inps_b = avail[j]
            raw_inps = []
            for idx_a, ia in enumerate(inps_a):
                for idx_b, ib in enumerate(inps_b):
                    raw_inps.append(
                        {
                            "first": copy.deepcopy(ia),
                            "second": copy.deepcopy(ib),
                            "mode": (idx_a + idx_b + 1) % 2,
                        }
                    )
            rng.shuffle(raw_inps)
            chosen_inps = raw_inps[:12]
            if len(chosen_inps) < 12:
                continue
            ref_code = _azr_pairwise_ref_code(fn_a, fn_b)
            spec_text = (
                f"Two-stage joint composition using `concept_lib.{fn_a}` and `concept_lib.{fn_b}`.\n"
                f"Given a dict x with keys 'first' (input schema: {t_a.view.input_schema}), "
                f"'second' (input schema: {t_b.view.input_schema}), and 'mode' (int in {{0, 1}}):\n"
                f"1. Compute res_a = concept_lib.{fn_a}(x['first']) and res_b = concept_lib.{fn_b}(x['second']).\n"
                f"2. Define _measure(val): 1 if val is True else (0 if val is False else (val if isinstance(val, int) "
                f"else (len(val) if isinstance(val, (list, tuple, dict, str)) else 0))).\n"
                f"3. Let ma = _measure(res_a) and mb = _measure(res_b).\n"
                f"4. If x['mode'] == 0, return {{'first_out': res_a, 'second_out': res_b, 'metric': ma + mb}}; "
                f"otherwise return {{'first_out': res_b, 'second_out': res_a, 'metric': ma - mb}}."
            )
            candidates.append(
                {
                    "kind": "pairwise_dual_s2",
                    "expected_helpers": sorted({fn_a, fn_b}),
                    "input_schema": "dict{first, second, mode} -> dict{first_out, second_out, metric}",
                    "spec_text": spec_text,
                    "ref_code": ref_code,
                    "inputs": chosen_inps,
                }
            )

    tasks_out: list[SyntheticSpecTask] = []
    per_task_called: dict[str, list[str]] = {}
    concept_azr_reuse_map: dict[str, list[str]] = {}
    eval_leak_count = 0
    attempted = 0
    seen_sigs: set[str] = set()

    for cand in candidates:
        if len(tasks_out) >= int(max_tasks):
            break
        attempted += 1
        res = executor.execute_python_json(
            _AZR_EXEC_WORKER,
            payload={
                "code": cand["ref_code"],
                "concept_lib_code": concept_lib_code,
                "inputs": cand["inputs"],
            },
            policy=SandboxPolicy(
                timeout_sec=float(b.sandbox_timeout_sec),
                max_memory_mb=int(b.sandbox_max_memory_mb),
                max_processes=2,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if not res.ok or not isinstance(res.parsed_json, dict) or not bool(res.parsed_json.get("ok", False)):
            continue
        outputs = list(res.parsed_json.get("outputs") or [])
        if len(outputs) != 12:
            continue
        # Reject trivial constant-output tasks
        uniq_outs = {json.dumps(o, sort_keys=True, ensure_ascii=False) for o in outputs}
        if len(uniq_outs) < 2:
            continue
        sig_key = hashlib.sha256(
            (cand["spec_text"] + json.dumps(cand["inputs"][:4], sort_keys=True)).encode("utf-8")
        ).hexdigest()[:16]
        if sig_key in seen_sigs:
            continue

        task_id = f"AZR_COMP_{len(tasks_out) + 1:02d}"
        vis_exs = tuple(SyntheticSpecExample(inp=cand["inputs"][k], out=outputs[k]) for k in range(4))
        hid_exs = tuple(SyntheticSpecExample(inp=cand["inputs"][k], out=outputs[k]) for k in range(4, 12))
        azr_task = SyntheticSpecTask(
            view=SyntheticBlindSpecView(
                task_id=task_id,
                tier=1,
                split="azr_train",
                entrypoint="solve",
                input_schema=str(cand["input_schema"]),
                spec_text=str(cand["spec_text"]),
                visible_examples=vis_exs,
                z3_property_hint="",
            ),
            oracle=SyntheticSpecOracle(
                hidden_tests=hid_exs,
                reference_code=str(cand["ref_code"]),
                oracle_fingerprint=f"azr_{sig_key}",
                families=tuple(cand["expected_helpers"]),
                z3_property_spec=None,
            ),
        )

        # Strict full verification via judge (visible 4 + hidden 8 + non-None concept trace)
        verdict = judge.verify_full(
            azr_task,
            cand["ref_code"],
            concept_lib_code=concept_lib_code,
            timeout_sec=b.sandbox_timeout_sec,
            max_memory_mb=b.sandbox_max_memory_mb,
        )
        if not verdict.passed or not verdict.concept_lib_used:
            continue
        called_set = set(verdict.called_concepts_non_none)
        if not all(h in called_set for h in cand["expected_helpers"]):
            continue

        # Mandatory zero-leak verification against Sealed Hold-out before acceptance
        if leak_check_fn is not None and holdout_tasks:
            azr_prompt = build_spec_turn1_prompt(azr_task, concept_summary=format_autodoc_concept_summary(concept_lib_code))
            ok_leak, leaks = leak_check_fn([azr_prompt], holdout_tasks)
            if not ok_leak or leaks:
                eval_leak_count += len(leaks) if leaks else 1
                continue

        seen_sigs.add(sig_key)
        tasks_out.append(azr_task)
        per_task_called[task_id] = sorted(called_set)
        for h in sorted(called_set):
            concept_azr_reuse_map.setdefault(h, []).append(task_id)

    return {
        "tasks": tasks_out,
        "stats": {
            "generated_count": len(tasks_out),
            "attempted_count": attempted,
            "eval_leak_count": int(eval_leak_count),
            "eval_leak_zero": int(eval_leak_count) == 0,
            "task_ids": [t.view.task_id for t in tasks_out],
            "per_task_called_concepts": per_task_called,
            "concept_azr_reuse_map": concept_azr_reuse_map,
        },
    }


# ==============================================================================
# 9. Cold-Start SFT Pair Builder & On-Policy VeRPO GRPO Rollout Collector
# ==============================================================================


def build_r2f_coldstart_sft_pairs(
    train_tasks: Sequence[Any],
    refactored_code_map: dict[str, str],
    azr_sft_tasks: Sequence[Any],
    *,
    concept_lib_code: str,
    syntax_sft_pairs: Sequence[dict[str, str]] = (),
) -> list[dict[str, str]]:
    """Build 100% self-generated Cold-Start SFT pairs (refactored Train + AZR + syntax anchors)."""
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    pairs: list[dict[str, str]] = []

    for task in train_tasks:
        tid = task.view.task_id
        code = str(refactored_code_map.get(tid) or "").strip()
        if not code:
            continue
        pr = build_spec_turn1_prompt(task, concept_summary=concept_summary)
        pairs.append({"prompt": pr, "completion": f"```python\n{code}\n```"})

    for azr_t in azr_sft_tasks:
        ref_code = str(azr_t.oracle.reference_code or "").strip()
        if not ref_code:
            continue
        pr = build_spec_turn1_prompt(azr_t, concept_summary=concept_summary)
        pairs.append({"prompt": pr, "completion": f"```python\n{ref_code}\n```"})

    for sp in syntax_sft_pairs:
        if str(sp.get("prompt", "")).strip() and str(sp.get("completion", "")).strip():
            pairs.append({"prompt": str(sp["prompt"]), "completion": str(sp["completion"])})

    return pairs


def collect_r2f_verpo_grpo_groups(
    rollout_tasks: Sequence[Any],
    *,
    generate_fn: Callable[[list[str], list[float], int], dict[str, Any]],
    judge: Any,
    concept_lib_code: str = "",
    group_size: int = 4,
    temperature: float = 0.7,
    seed: int = 0,
    budget: SpecBudgetContract | None = None,
    emitted_prompts_sink: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Collect on-policy VeRPO dense-reward GRPO groups strictly via visible examples + public Z3 (ZERO hidden access)."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: collect_r2f_verpo_grpo_groups must execute inside AirGapGuard")

    t0 = time.perf_counter()
    b = budget or SpecBudgetContract()
    g_sz = max(2, int(group_size))
    concept_summary = format_autodoc_concept_summary(concept_lib_code)

    base_prompts = [build_spec_turn1_prompt(t, concept_summary=concept_summary) for t in rollout_tasks]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(base_prompts)

    flat_prompts: list[str] = []
    flat_temps: list[float] = []
    for pr in base_prompts:
        for _ in range(g_sz):
            flat_prompts.append(pr)
            flat_temps.append(float(temperature))

    gen_rep = generate_fn(flat_prompts, flat_temps, int(seed) + 700)
    raw_outs = list(gen_rep.get("outputs") or [""] * len(flat_prompts))
    tok_counts = list(gen_rep.get("output_token_counts") or [len(str(o).split()) for o in raw_outs])

    groups: list[dict[str, Any]] = []
    on_policy_sft_pairs: list[dict[str, str]] = []
    active_groups = 0
    azr_active_groups = 0
    total_rollouts = 0
    passed_rollouts = 0
    azr_passed_rollouts = 0
    concept_called_passed_rollouts = 0
    passed_concept_task_traces: dict[str, list[str]] = {}
    per_group_summary: list[dict[str, Any]] = []

    for idx, (task, pr) in enumerate(zip(rollout_tasks, base_prompts)):
        tid = task.view.task_id
        is_azr = str(task.view.split).startswith("azr")
        slice_outs = raw_outs[idx * g_sz : (idx + 1) * g_sz]
        comps: list[str] = []
        rews: list[float] = []
        best_pass_code: str = ""
        best_pass_priority: tuple[int, int] = (-1, -1)

        for raw in slice_outs:
            total_rollouts += 1
            raw_s = str(raw or "").strip()
            code = extract_code_after_think(raw_s, prefer_solve=True)
            code = normalize_concept_lib_import(code, concept_lib_code) if code else ""
            if code and "def solve" in code:
                v = judge.evaluate_visible_only(
                    task,
                    code,
                    concept_lib_code=concept_lib_code,
                    timeout_sec=b.sandbox_timeout_sec,
                    max_memory_mb=b.sandbox_max_memory_mb,
                )
                r = compute_verpo_dense_reward(
                    visible_pass_frac=v.visible_pass_frac,
                    all_train_pass=v.passed,
                    concept_lib_used=v.concept_lib_used,
                    z3_checked=v.z3_checked,
                    z3_prop_ok=v.z3_prop_ok,
                )
                if v.passed:
                    passed_rollouts += 1
                    if is_azr:
                        azr_passed_rollouts += 1
                    if v.concept_lib_used:
                        concept_called_passed_rollouts += 1
                        for fn_nm in v.called_concepts_non_none:
                            passed_concept_task_traces.setdefault(fn_nm, [])
                            if tid not in passed_concept_task_traces[fn_nm]:
                                passed_concept_task_traces[fn_nm].append(tid)
                    prio = (1 if v.concept_lib_used else 0, -len(code))
                    if prio > best_pass_priority:
                        best_pass_priority = prio
                        best_pass_code = code
                comp_text = raw_s if raw_s else f"```python\n{code}\n```"
            else:
                r = 0.0
                comp_text = raw_s if raw_s else "```python\ndef solve(x):\n    return None\n```"

            comps.append(comp_text)
            rews.append(float(r))

        if best_pass_code:
            on_policy_sft_pairs.append({"prompt": pr, "completion": f"```python\n{best_pass_code}\n```"})

        advs, is_act = compute_grpo_group_advantages(rews)
        if is_act:
            active_groups += 1
            if is_azr:
                azr_active_groups += 1

        groups.append(
            {
                "task_id": tid,
                "prompt": pr,
                "completions": comps,
                "rewards": rews,
                "is_off_policy": [False] * len(comps),
            }
        )
        per_group_summary.append(
            {
                "task_id": tid,
                "is_azr": is_azr,
                "rewards": rews,
                "advantages": advs,
                "active": bool(is_act),
            }
        )

    tok_stats = compute_token_length_stats(tok_counts)
    gen_sec = float(gen_rep.get("generation_elapsed_sec") or gen_rep.get("elapsed_sec") or 0.0)
    stats = {
        "total_groups": len(groups),
        "active_groups": int(active_groups),
        "azr_active_groups": int(azr_active_groups),
        "total_rollouts": int(total_rollouts),
        "passed_rollouts": int(passed_rollouts),
        "azr_passed_rollouts": int(azr_passed_rollouts),
        "concept_called_passed_rollouts": int(concept_called_passed_rollouts),
        "on_policy_sft_collected": len(on_policy_sft_pairs),
        "passed_concept_task_traces": passed_concept_task_traces,
        "token_length_stats": tok_stats,
        "tokens_per_sec": round(tok_stats["total"] / max(1e-4, gen_sec), 2) if tok_stats["total"] > 0 else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "per_group": per_group_summary,
    }
    return groups, on_policy_sft_pairs, stats


# ==============================================================================
# 10. Non-None Concept Reuse Audit & Step 1 Quantitative Go / No-Go Gate (RFC §4.2)
# ==============================================================================


def compute_concept_reuse_audit(
    concept_lib_code: str,
    *,
    task_to_called_concepts: dict[str, Sequence[str]],
    min_ast_nodes: int = 15,
) -> dict[str, Any]:
    """Audit AST size (docstring excluded) and real non-`None` cross-task reuse count per `concept_lib` function."""
    ast_nodes_map: dict[str, int] = {}
    if concept_lib_code.strip():
        try:
            tree = ast.parse(concept_lib_code)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    ast_nodes_map[node.name] = count_function_ast_nodes_no_docstring(node)
        except SyntaxError:
            pass

    fn_to_tasks: dict[str, set[str]] = {fn: set() for fn in ast_nodes_map}
    for tid, called_fns in task_to_called_concepts.items():
        for fn in called_fns:
            if fn in fn_to_tasks:
                fn_to_tasks[fn].add(str(tid))

    per_concept: dict[str, dict[str, Any]] = {}
    nontrivial_reuse_ge2_names: list[str] = []
    for fn, nodes in sorted(ast_nodes_map.items()):
        tids = sorted(fn_to_tasks.get(fn, set()))
        ok_nt = int(nodes) >= int(min_ast_nodes)
        ok_r2 = len(tids) >= 2
        if ok_nt and ok_r2:
            nontrivial_reuse_ge2_names.append(fn)
        per_concept[fn] = {
            "ast_nodes": int(nodes),
            "nontrivial": bool(ok_nt),
            "reuse_count": len(tids),
            "reuse_task_ids": tids,
            "meets_reuse_ge2": bool(ok_nt and ok_r2),
        }

    return {
        "total_concepts": len(ast_nodes_map),
        "nontrivial_reuse_ge2_count": len(nontrivial_reuse_ge2_names),
        "nontrivial_reuse_ge2_names": nontrivial_reuse_ge2_names,
        "per_concept": per_concept,
    }


def evaluate_r2f_step1_gate(
    *,
    g0_train16_solved: int,
    gen2_train16_solved: int,
    gen2_concept_used_solved: int,
    promoted_nontrivial_reuse_ge2: int,
    train_regression_count: int,
    grpo_active_groups: int,
    max_abs_weight_delta: float,
    kl_ref_mode: str,
    mean_kl_vs_ref: float,
    syntax_passed: int,
    lora_scale0_diff: float,
    ckpt_exact: bool,
    peak_proc_mb: float,
    peak_gpu_mb: float,
    python_gpu_procs: int,
    ollama_ps_mb: float,
    holdout_touched: bool,
    eval_leak_zero: bool,
    external_ai_calls: int,
    manifest_verified: bool,
) -> dict[str, Any]:
    """Evaluate strict RFC_R2F §4.2 Step 1 2-generation self-evolution GO/NO-GO gate."""
    checks = {
        "manifest_verified": bool(manifest_verified),
        "holdout_touched_false": not bool(holdout_touched),
        "eval_leak_zero": bool(eval_leak_zero),
        "external_ai_calls_zero": int(external_ai_calls) == 0,
        "concept_nontrivial_reuse_ge2_ge_3": int(promoted_nontrivial_reuse_ge2) >= 3,
        "train_regression_zero": int(train_regression_count) == 0,
        "grpo_active_groups_ge_4": int(grpo_active_groups) >= 4,
        "weight_delta_gt_0": float(max_abs_weight_delta) > 0.0,
        "kl_ref_mode_init_adapter": str(kl_ref_mode) == "init_adapter",
        "mean_kl_vs_ref_le_0_50": 0.0 <= float(mean_kl_vs_ref) <= 0.50,
        "syntax_6_of_6": int(syntax_passed) >= 6,
        "lora_scale0_diff_zero": float(lora_scale0_diff) == 0.0,
        "ckpt_exact_true": bool(ckpt_exact),
        "train16_gain_ge_2": int(gen2_train16_solved) >= int(g0_train16_solved) + 2,
        "concept_used_solved_ge_3": int(gen2_concept_used_solved) >= 3,
        "peak_proc_le_5632": float(peak_proc_mb) <= 5632.0,
        "peak_gpu_le_9216": float(peak_gpu_mb) <= 9216.0,
        "python_gpu_procs_zero": int(python_gpu_procs) == 0,
        "ollama_ps_zero": float(ollama_ps_mb) == 0.0,
    }
    all_ok = all(checks.values())
    failed_checks = [k for k, v in checks.items() if not v]
    verdict = "GO" if all_ok else "NO-GO"
    return {
        "verdict": verdict,
        "step1_pass": all_ok,
        "g0_train16_solved": int(g0_train16_solved),
        "gen2_train16_solved": int(gen2_train16_solved),
        "train16_delta": int(gen2_train16_solved) - int(g0_train16_solved),
        "gen2_concept_used_solved": int(gen2_concept_used_solved),
        "promoted_nontrivial_reuse_ge2": int(promoted_nontrivial_reuse_ge2),
        "failed_checks": failed_checks,
        "details": checks,
    }


# ==============================================================================
# 11. Exact Paired McNemar Test, Fair 6-Arm Hold-out Evaluator & Multi-Seed Aggregator
# ==============================================================================

SIX_ARM_NAMES: tuple[str, ...] = (
    "G_0",
    "ablation_train_only",
    "ablation_no_concept_lib",
    "ablation_no_weight_update",
    "no_llm_pure_search",
    "G_local_final",
)


def compute_exact_paired_mcnemar(
    vec_a: Sequence[int | bool],
    vec_b: Sequence[int | bool],
) -> dict[str, Any]:
    """Compute exact two-sided & one-sided paired McNemar binomial test comparing `vec_a` vs `vec_b`."""
    a = [1 if bool(v) else 0 for v in vec_a]
    b = [1 if bool(v) else 0 for v in vec_b]
    if len(a) != len(b):
        raise ValueError(f"McNemar length mismatch: len(a)={len(a)} vs len(b)={len(b)}")
    n_total = len(a)
    both_pass = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    a_only = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b_only = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    both_fail = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    n_disc = a_only + b_only

    if n_disc == 0:
        p_two = 1.0
        p_one_gt = 1.0
    else:
        denom = float(1 << n_disc)
        k_min = min(a_only, b_only)
        tail_min = sum(math.comb(n_disc, i) for i in range(k_min + 1)) / denom
        p_two = min(1.0, 2.0 * tail_min)
        p_one_gt = sum(math.comb(n_disc, i) for i in range(a_only, n_disc + 1)) / denom

    a_solved = sum(a)
    b_solved = sum(b)
    rate_a = a_solved / float(max(1, n_total))
    rate_b = b_solved / float(max(1, n_total))
    return {
        "n_total": int(n_total),
        "a_solved": int(a_solved),
        "b_solved": int(b_solved),
        "a_rate": round(rate_a, 4),
        "b_rate": round(rate_b, 4),
        "delta_solved": int(a_solved - b_solved),
        "delta_pct_pt": round((rate_a - rate_b) * 100.0, 2),
        "both_pass": int(both_pass),
        "a_only_pass": int(a_only),
        "b_only_pass": int(b_only),
        "both_fail": int(both_fail),
        "discordant": int(n_disc),
        "p_two_sided": round(float(p_two), 8),
        "p_one_sided_a_gt_b": round(float(p_one_gt), 8),
    }


def _normalize_arm_summary(
    arm_name: str,
    raw_res: dict[str, Any],
    tasks: Sequence[Any],
    *,
    arm_config: dict[str, Any],
) -> dict[str, Any]:
    """Attach canonical `pass_vector`, `tier_breakdown`, `concept_used_solved_count` and Z3 counts to any arm result."""
    per_task = list(raw_res.get("per_task") or [])
    task_ids = [t.view.task_id for t in tasks]
    pass_vec = [1 if bool(r.get("passed", False)) else 0 for r in per_task]
    tier_stats: dict[str, dict[str, int]] = {}
    concept_used_ids: list[str] = []
    z3_checked = 0
    z3_passed = 0
    for t, row in zip(tasks, per_task):
        tk = str(t.view.tier)
        tier_stats.setdefault(tk, {"solved": 0, "total": 0})
        tier_stats[tk]["total"] += 1
        if row.get("z3_checked"):
            z3_checked += 1
            if row.get("z3_prop_ok"):
                z3_passed += 1
        if row.get("passed"):
            tier_stats[tk]["solved"] += 1
            if row.get("concept_lib_used"):
                concept_used_ids.append(str(t.view.task_id))

    out = dict(raw_res)
    out["arm_name"] = arm_name
    out["arm_config"] = dict(arm_config)
    out["task_ids"] = task_ids
    out["pass_vector"] = pass_vec
    out["solved_count"] = int(sum(pass_vec))
    out["total_count"] = len(tasks)
    out["pass_rate"] = round(sum(pass_vec) / float(max(1, len(tasks))), 4)
    out["pass_rate_pct"] = round(sum(pass_vec) * 100.0 / float(max(1, len(tasks))), 2)
    out["tier_breakdown"] = tier_stats
    out["concept_used_solved_count"] = len(concept_used_ids)
    out["concept_used_solved_ids"] = concept_used_ids
    out["z3_checked_count"] = int(z3_checked)
    out["z3_passed_count"] = int(z3_passed)
    return out


def evaluate_r2f_six_arms_fair(
    holdout_tasks: Sequence[Any],
    *,
    make_generate_fn: Callable[[str, str | None, float], Callable[[list[str], list[float], int], dict[str, Any]]],
    judge: Any,
    evolved_concept_lib_code: str,
    evolved_adapter_dir: str,
    train_only_adapter_dir: str,
    budget: SpecBudgetContract | None = None,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.4,
    seed: int = 0,
    on_arm_complete: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 RFC_R2F §4.3 arms on Hold-out under strictly identical `SpecBudgetContract` & `AirGapGuard`."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: evaluate_r2f_six_arms_fair must execute inside AirGapGuard")

    t0 = time.perf_counter()
    b = budget or SpecBudgetContract()
    b_dict = b.to_dict()

    arm_specs: list[dict[str, Any]] = [
        {
            "arm_name": "G_0",
            "kind": "llm",
            "adapter_dir": None,
            "lora_scale": 1.0,
            "concept_lib_code": "",
        },
        {
            "arm_name": "ablation_train_only",
            "kind": "llm",
            "adapter_dir": str(train_only_adapter_dir),
            "lora_scale": 1.0,
            "concept_lib_code": "",
        },
        {
            "arm_name": "ablation_no_concept_lib",
            "kind": "llm",
            "adapter_dir": str(evolved_adapter_dir),
            "lora_scale": 1.0,
            "concept_lib_code": "",
        },
        {
            "arm_name": "ablation_no_weight_update",
            "kind": "llm",
            "adapter_dir": str(evolved_adapter_dir),
            "lora_scale": 0.0,
            "concept_lib_code": str(evolved_concept_lib_code),
        },
        {
            "arm_name": "no_llm_pure_search",
            "kind": "pure_search",
            "adapter_dir": None,
            "lora_scale": 0.0,
            "concept_lib_code": str(evolved_concept_lib_code),
        },
        {
            "arm_name": "G_local_final",
            "kind": "llm",
            "adapter_dir": str(evolved_adapter_dir),
            "lora_scale": 1.0,
            "concept_lib_code": str(evolved_concept_lib_code),
        },
    ]

    arms: dict[str, dict[str, Any]] = {}
    for spec in arm_specs:
        arm_name = str(spec["arm_name"])
        clib = str(spec["concept_lib_code"])
        cfg = {
            "arm_name": arm_name,
            "kind": spec["kind"],
            "adapter_dir": spec["adapter_dir"],
            "lora_scale": float(spec["lora_scale"]),
            "has_concept_lib": bool(clib.strip()),
            "concept_lib_len": len(clib),
            "budget_contract": b_dict,
        }
        if spec["kind"] == "pure_search":
            raw = run_no_llm_pure_search(
                holdout_tasks,
                judge=judge,
                concept_lib_code=clib,
                budget=b,
            )
        else:
            gen_fn = make_generate_fn(arm_name, spec["adapter_dir"], float(spec["lora_scale"]))
            raw = run_spec_two_turn_eval(
                holdout_tasks,
                generate_fn=gen_fn,
                judge=judge,
                concept_lib_code=clib,
                turn1_temperature=float(turn1_temperature),
                turn2_temperature=float(turn2_temperature),
                seed=int(seed),
                budget=b,
            )
        norm = _normalize_arm_summary(arm_name, raw, holdout_tasks, arm_config=cfg)
        arms[arm_name] = norm
        if on_arm_complete is not None:
            on_arm_complete(arm_name, norm)

    budget_sigs = {json.dumps(arms[nm]["budget_contract"], sort_keys=True) for nm in SIX_ARM_NAMES}
    all_budgets_identical = len(budget_sigs) == 1

    final_vec = arms["G_local_final"]["pass_vector"]
    mcnemar_vs_final: dict[str, dict[str, Any]] = {}
    for other_name in SIX_ARM_NAMES:
        if other_name == "G_local_final":
            continue
        mcnemar_vs_final[other_name] = compute_exact_paired_mcnemar(
            final_vec,
            arms[other_name]["pass_vector"],
        )

    return {
        "seed": int(seed),
        "total_holdout_tasks": len(holdout_tasks),
        "task_ids": [t.view.task_id for t in holdout_tasks],
        "budget_contract": b_dict,
        "all_budgets_identical": bool(all_budgets_identical),
        "arms": arms,
        "mcnemar_vs_final": mcnemar_vs_final,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def aggregate_r2f_multiseed_holdout_reports(
    seed_reports: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate 1..N per-seed Step 2 hold-out reports into pooled metrics, exact McNemar & RFC_R2F §4.3 gates."""
    if not seed_reports:
        raise ValueError("seed_reports must be non-empty")

    seeds = [int(r["seed"]) for r in seed_reports]
    pooled_arms: dict[str, dict[str, Any]] = {}
    all_budgets_identical = True

    for arm_name in SIX_ARM_NAMES:
        pooled_vec: list[int] = []
        tier_totals: dict[str, dict[str, int]] = {}
        concept_used_sum = 0
        z3_checked_sum = 0
        z3_passed_sum = 0
        per_seed_solved: dict[str, int] = {}

        for rep in seed_reports:
            six = rep["six_arms_holdout"]
            if not bool(six.get("all_budgets_identical", False)):
                all_budgets_identical = False
            arm = six["arms"][arm_name]
            vec = [int(x) for x in arm["pass_vector"]]
            pooled_vec.extend(vec)
            per_seed_solved[str(rep["seed"])] = int(sum(vec))
            concept_used_sum += int(arm.get("concept_used_solved_count", 0))
            z3_checked_sum += int(arm.get("z3_checked_count", 0))
            z3_passed_sum += int(arm.get("z3_passed_count", 0))
            for tk, tb in (arm.get("tier_breakdown") or {}).items():
                tier_totals.setdefault(str(tk), {"solved": 0, "total": 0})
                tier_totals[str(tk)]["solved"] += int(tb.get("solved", 0))
                tier_totals[str(tk)]["total"] += int(tb.get("total", 0))

        n_tot = len(pooled_vec)
        n_sol = int(sum(pooled_vec))
        pooled_arms[arm_name] = {
            "solved_count": n_sol,
            "total_count": n_tot,
            "pass_rate": round(n_sol / float(max(1, n_tot)), 4),
            "pass_rate_pct": round(n_sol * 100.0 / float(max(1, n_tot)), 2),
            "per_seed_solved": per_seed_solved,
            "tier_breakdown": tier_totals,
            "concept_used_solved_count": int(concept_used_sum),
            "z3_checked_count": int(z3_checked_sum),
            "z3_passed_count": int(z3_passed_sum),
            "pass_vector": pooled_vec,
        }

    final_vec = pooled_arms["G_local_final"]["pass_vector"]
    mcnemar_pooled: dict[str, dict[str, Any]] = {}
    for other_name in SIX_ARM_NAMES:
        if other_name == "G_local_final":
            continue
        mcnemar_pooled[other_name] = compute_exact_paired_mcnemar(
            final_vec,
            pooled_arms[other_name]["pass_vector"],
        )

    mc_g0 = mcnemar_pooled["G_0"]
    gate2_checks = {
        "final_gt_g0": pooled_arms["G_local_final"]["solved_count"] > pooled_arms["G_0"]["solved_count"],
        "delta_pct_pt_ge_10": float(mc_g0["delta_pct_pt"]) >= 10.0,
        "mcnemar_p_lt_0_01": float(mc_g0["p_two_sided"]) < 0.01,
    }
    gate3_checks = {
        "final_gt_ablation_train_only": (
            pooled_arms["G_local_final"]["solved_count"] > pooled_arms["ablation_train_only"]["solved_count"]
        ),
        "final_gt_ablation_no_concept_lib": (
            pooled_arms["G_local_final"]["solved_count"] > pooled_arms["ablation_no_concept_lib"]["solved_count"]
        ),
        "final_gt_ablation_no_weight_update": (
            pooled_arms["G_local_final"]["solved_count"] > pooled_arms["ablation_no_weight_update"]["solved_count"]
        ),
        "final_gt_no_llm_pure_search": (
            pooled_arms["G_local_final"]["solved_count"] > pooled_arms["no_llm_pure_search"]["solved_count"]
        ),
    }

    return {
        "seeds": seeds,
        "num_seeds": len(seeds),
        "total_evals_per_arm": len(final_vec),
        "all_budgets_identical": bool(all_budgets_identical),
        "pooled_arms": pooled_arms,
        "mcnemar_vs_final_pooled": mcnemar_pooled,
        "gate2_holdout_improvement": {
            "pass": all(gate2_checks.values()),
            "details": gate2_checks,
        },
        "gate3_triple_ablation": {
            "pass": all(gate3_checks.values()),
            "details": gate3_checks,
        },
    }
