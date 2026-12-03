"""NEURO-RSI Phase R2 Stage R2-C — Neurosymbolic Sketching × Z3 CEGIS Engine (`rsi/r2c_sketch_engine.py`).

Implements RFC_R2C_SKETCH_Z3_CEGIS.md §1–§4:
- System 1 (local 4-bit Qwen3-4B LoRA) proposes concise mathematical program sketches using symbolic
  holes `HOLE_0..HOLE_K` and LILO AutoDoc `concept_lib` helpers.
- System 2 (`.venv_solvers` real Z3 via `rsi/z3_sketch_synthesizer.py`) fills `HOLE_0..K` strictly
  from visible `train_examples` ONLY (`EvalLeak == 0`), burning concrete integers into pure Python.
- 2-turn CEGIS falsification loop (`solver_genome`) feeds `Z3_UNSAT` / visible counterexamples back
  to Turn 2 to revise sketch structure under a unified `BudgetContract`.
- Pure on-policy Sketch-CEGIS GRPO (`allow_off_policy=False`, Cold-Start reference KL `mean_kl_vs_ref`)
  over Train + unseen AZR tasks strictly inside `AirGapGuard` (`external_ai_calls_phase_b == 0`).

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO domain/benchmark vocabulary.
"""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import ToolExecutionProtocol
from rsi.airgap_guard import get_active_airgap_guard
from rsi.constitution import ConstitutionalJudge, FailureCategory, audit_rsi_candidate_ast
from rsi.grpo_trainer import compute_binary_reward
from rsi.r2b_bootstrap_engine import (
    BudgetContract,
    extract_python_code_block,
    format_autodoc_concept_summary,
    normalize_concept_lib_import,
    trace_concept_lib_calls_isolated,
    trim_to_closed_solve_fence,
)
from rsi.seed_genome.solver_genome import synthesize_solution as seed_synthesize_solution
from rsi.task_protocol import ArenaTask
from rsi.z3_sketch_synthesizer import (
    SketchSynthesisResult,
    abstract_program_to_sketch,
    compute_max_holes,
    find_sketch_holes,
    solve_sketch_with_z3,
)

SKETCH_SOLVER_SYSTEM_PROMPT: str = (
    "You are a neurosymbolic algorithm sketching engine. "
    "First write 3-5 concise lines identifying the mathematical structure (polynomial, piecewise rule, prefix scan, or state recurrence). "
    "Then output exactly one ```python ... ``` block defining `def solve(x):`. "
    "Whenever exact integer coefficients or parameters are unknown, write symbolic holes `HOLE_0`, `HOLE_1`, ... "
    "(an external Z3 SMT solver will compute their exact integer values from the examples). "
    "Reuse `concept_lib` helpers whenever helpful and stop immediately after the closing ```."
)


# ==============================================================================
# 1. Blind Sketch Prompts & CEGIS Turn-2 Feedback Prompts (`EvalLeak == 0`)
# ==============================================================================


def build_sketch_prompt(
    task: ArenaTask,
    *,
    concept_summary: str = "",
) -> str:
    """Build strictly blind prompt from `BlindTaskView` ONLY inviting symbolic `HOLE_0..K` sketches."""
    v = task.view
    max_h = compute_max_holes(len(v.train_examples))
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    parts = [
        f"Synthesize a pure Python function sketch `def {v.entrypoint}(x):` for input schema `{v.input_schema}`.",
        "Observed input/output examples:",
        *ex_lines,
        f"You may leave up to {max_h} unknown integer parameters as `HOLE_0`, `HOLE_1`, ... (do not define them; Z3 will solve their exact integer values from the examples).",
        "Identify the structural family first (constant first differences -> 2-hole linear; constant second differences -> 3-hole quadratic; parity/condition split -> piecewise branches; sequence -> prefix scan; pair -> iterative state convergence).",
        "The concrete function must generalize to arbitrary valid/large inputs in fast time using builtins or safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`).",
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available reusable `concept_lib` helpers (`import concept_lib`, then call `concept_lib.<fn>(...)` whenever helpful):",
                concept_summary.strip(),
            ]
        )
    parts.append(
        "First write 3-5 concise lines analyzing the structure, then output one ```python ... ``` block defining `def solve(x):` and stop after ```."
    )
    return "\n".join(parts)


def build_sketch_cegis_repair_prompt(
    task: ArenaTask,
    prev_sketch: str,
    synth_res: SketchSynthesisResult,
    trace_res: dict[str, Any] | None,
    *,
    concept_summary: str = "",
) -> str:
    """Build Turn-2 CEGIS repair prompt strictly from Z3 status & visible `train_examples` (`EvalLeak == 0`)."""
    v = task.view
    max_h = compute_max_holes(len(v.train_examples))
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    clipped_prev = prev_sketch.strip()
    if len(clipped_prev) > 800:
        clipped_prev = clipped_prev[:800] + "\n# ... (truncated)"

    diag_lines: list[str] = []
    if not synth_res.ok:
        if synth_res.status == "UNSAT":
            diag_lines.append(
                f"  - Z3_UNSAT: No integer assignment to {synth_res.hole_names} satisfies all observed examples. "
                "The structural family/degree/branching is wrong. Do NOT repeat the same sketch: try a higher polynomial degree (3 holes), "
                "a parity/condition piecewise split (e.g. `if x % 2 == 0:` with separate holes per branch), or a sequence scan / state convergence matching the input schema."
            )
        elif synth_res.status == "TOO_MANY_HOLES":
            diag_lines.append(
                f"  - TOO_MANY_HOLES: used {synth_res.num_holes} holes, max allowed is {max_h}. Use <= {max_h} holes."
            )
        else:
            diag_lines.append(f"  - Z3_SYNTH_{synth_res.status}: {synth_res.error}")
    elif trace_res is not None:
        diag_lines.append(
            f"  - Passed {trace_res.get('train_passed', 0)}/{trace_res.get('train_total', 0)} visible examples."
        )
        for f in (trace_res.get("failures") or [])[:3]:
            inp = f.get("inp")
            exp = f.get("expected")
            act = f.get("actual")
            err = f.get("err", "")
            if inp is None:
                diag_lines.append(f"  - error: {err}")
            else:
                diag_lines.append(
                    f"  - input={json.dumps(inp)} expected={json.dumps(exp)} got={json.dumps(act)} ({err})"
                )

    parts = [
        f"Revise the Python sketch `def {v.entrypoint}(x):` for input schema `{v.input_schema}`.",
        "Observed input/output examples:",
        *ex_lines,
        "",
        "Previous sketch:",
        f"```python\n{clipped_prev or '# empty'}\n```",
        "CEGIS / Execution diagnostics:",
        *diag_lines,
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available `concept_lib` helpers (`import concept_lib`, call `concept_lib.<fn>(...)`):",
                concept_summary.strip(),
            ]
        )
    parts.append(
        f"In 3-4 concise lines choose a revised structure (using <= {max_h} `HOLE_k` parameters if needed), "
        "then output one corrected ```python ... ``` block defining `def solve(x):` and stop after ```."
    )
    return "\n".join(parts)


# ==============================================================================
# 2. Phase A AST Sketch Abstraction & Cold-Start SFT Pair Builder
# ==============================================================================


def abstract_phase_a_solutions_to_sketches(
    train_tasks: Sequence[ArenaTask],
    refactored_solutions: dict[str, str],
    *,
    concept_lib_code: str,
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
) -> dict[str, Any]:
    """Deterministically convert Phase A verified solutions into Z3-verified `HOLE_k` sketches (0 external AI calls)."""
    task_by_id = {t.view.task_id: t for t in train_tasks}
    sketches_by_id: dict[str, str] = {}
    restored_ids: list[str] = []
    per_task: dict[str, Any] = {}

    for tid, code in sorted(refactored_solutions.items()):
        t = task_by_id.get(tid)
        if t is None:
            continue
        norm_code = normalize_concept_lib_import(str(code), concept_lib_code)
        abs_res = abstract_program_to_sketch(
            norm_code,
            t.view.train_examples,
            executor=executor,
            concept_lib_code=concept_lib_code,
            entrypoint=t.view.entrypoint,
            timeout_sec=3.0,
        )
        z3_judge_ok = False
        if abs_res["abstracted"]:
            v = judge.verify_candidate(t, abs_res["restored_concrete_code"], concept_lib_code=concept_lib_code)
            z3_judge_ok = bool(v.passed)
        if abs_res["abstracted"] and z3_judge_ok:
            sketches_by_id[tid] = str(abs_res["sketch_code"]).strip()
            restored_ids.append(tid)
        else:
            # Parameter-free structure kept as transparent 0-hole sketch
            sketches_by_id[tid] = norm_code
        per_task[tid] = {
            "abstracted": bool(abs_res["abstracted"]),
            "z3_judge_restored_ok": z3_judge_ok,
            "num_holes": int(abs_res.get("num_holes", 0)),
            "hole_names": list(abs_res.get("hole_names") or []),
            "original_values": dict(abs_res.get("original_values") or {}),
            "restored_values": dict(abs_res.get("restored_values") or {}),
            "reason": str(abs_res.get("reason", "")),
        }

    return {
        "restored_count": len(restored_ids),
        "total_count": len(train_tasks),
        "restored_ids": restored_ids,
        "sketches_by_id": sketches_by_id,
        "per_task": per_task,
    }


def _describe_sketch_structure(sketch: str, input_schema: str, n_examples: int) -> tuple[str, str, str]:
    """Derive generic, domain-agnostic 3-line structural analysis purely from the sketch AST."""
    holes = find_sketch_holes(sketch)
    called_names = sorted(set(re.findall(r"concept_lib\.([a-zA-Z_][a-zA-Z0-9_]*)", sketch)))
    has_branch = False
    has_mod = False
    has_dict_or_xor = False
    has_seed_first = "seed_from_first=True" in sketch
    has_divmod = "divmod(" in sketch
    has_nested_fn = False
    try:
        tree = ast.parse(sketch)
        fn_count = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.IfExp)):
                has_branch = True
            elif isinstance(node, ast.Mod):
                has_mod = True
            elif isinstance(node, (ast.Dict, ast.BitXor)):
                has_dict_or_xor = True
            elif isinstance(node, ast.FunctionDef):
                fn_count += 1
        has_nested_fn = fn_count >= 2
    except SyntaxError:
        pass

    l1 = f"Step 1: Inspect input schema `{input_schema}` across {n_examples} observed examples."
    traits: list[str] = []
    if called_names:
        traits.append(f"use `concept_lib` helper(s) ({', '.join(called_names)})")
    if has_branch and has_mod and not has_nested_fn:
        traits.append("split into conditional modular branches")
    elif has_branch and has_seed_first:
        traits.append("scan sequence seeded from first element with conditional update")
    elif has_dict_or_xor:
        traits.append("maintain a prefix frequency dictionary during sequence scan")
    elif has_divmod:
        traits.append("apply iterative quotient-remainder state convergence")
    elif has_nested_fn and has_mod:
        traits.append("use modular binary-exponentiation state convergence")
    elif len(holes) == 2 and "eval_polynomial" in called_names:
        traits.append("degree-1 linear polynomial form")
    elif len(holes) == 3 and "eval_polynomial" in called_names:
        traits.append("degree-2 quadratic polynomial form")
    elif "accumulate_prefix_scan" in called_names:
        traits.append("indexed accumulator prefix scan")
    else:
        traits.append("compact general algorithmic structure")
    l2 = "Step 2: Structural family — " + "; ".join(traits) + "."

    if holes:
        l3 = f"Step 3: Leave {len(holes)} unknown integer parameter(s) ({', '.join(holes)}) for exact Z3 synthesis."
    else:
        l3 = "Step 3: Parameter-free exact structure (0 symbolic holes needed)."
    return l1, l2, l3


def build_sketch_coldstart_sft_pairs(
    train_tasks: Sequence[ArenaTask],
    sketches_by_id: dict[str, str],
    *,
    concept_lib_code: str = "",
    syntax_sft_pairs: Sequence[dict[str, str]] = (),
) -> list[dict[str, str]]:
    """Build Sketch Cold-Start SFT pairs hiding concrete non-trivial Train coefficients behind `HOLE_k`."""
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    pairs: list[dict[str, str]] = []
    for task in train_tasks:
        tid = task.view.task_id
        sketch = str(sketches_by_id.get(tid) or "").strip()
        if not sketch:
            continue
        sketch = normalize_concept_lib_import(sketch, concept_lib_code)
        prompt = build_sketch_prompt(task, concept_summary=concept_summary)
        l1, l2, l3 = _describe_sketch_structure(sketch, task.view.input_schema, len(task.view.train_examples))
        comp = f"{l1}\n{l2}\n{l3}\n```python\n{sketch}\n```"
        pairs.append({"prompt": prompt, "completion": comp, "task_id": tid})

    for sp in syntax_sft_pairs:
        pairs.append(
            {
                "prompt": str(sp["prompt"]),
                "completion": str(sp["completion"]),
                "task_id": str(sp.get("task_id", "SYNTAX_ANCHOR")),
            }
        )
    return pairs


# ==============================================================================
# 3. Two-Turn Sketch-CEGIS Solver (`solver_genome`) & On-Policy GRPO Collector
# ==============================================================================


def _concretize_and_trace_sketch(
    executor: ToolExecutionProtocol,
    raw_output: str,
    task: ArenaTask,
    *,
    concept_lib_code: str,
    budget: BudgetContract,
    enable_z3_sketch: bool = True,
) -> tuple[str, SketchSynthesisResult, dict[str, Any]]:
    """Extract sketch, fill `HOLE_k` via real Z3 (`.venv_solvers`), and trace visible examples + `concept_lib`."""
    sketch_code = normalize_concept_lib_import(extract_python_code_block(raw_output), concept_lib_code)
    if not sketch_code:
        empty_synth = SketchSynthesisResult(
            ok=False,
            status="ERROR",
            concrete_code="",
            num_holes=0,
            max_holes_allowed=compute_max_holes(len(task.view.train_examples)),
            error="empty_code",
        )
        empty_tr = {
            "ok": False,
            "ast_ok": False,
            "all_train_passed": False,
            "train_passed": 0,
            "train_total": len(task.view.train_examples),
            "concept_non_none_calls": {},
            "called_concepts": [],
            "failures": [{"inp": None, "expected": None, "actual": None, "err": "empty_code"}],
        }
        return "", empty_synth, empty_tr

    if enable_z3_sketch:
        synth = solve_sketch_with_z3(
            executor,
            sketch_code,
            task.view.train_examples,
            concept_lib_code=concept_lib_code,
            entrypoint=task.view.entrypoint,
            timeout_sec=float(min(3.0, budget.sandbox_timeout_sec)),
            max_memory_mb=int(min(512, budget.sandbox_max_memory_mb)),
        )
    else:
        holes = find_sketch_holes(sketch_code)
        if holes:
            synth = SketchSynthesisResult(
                ok=False,
                status="ERROR",
                concrete_code="",
                num_holes=len(holes),
                hole_names=holes,
                max_holes_allowed=compute_max_holes(len(task.view.train_examples)),
                error="z3_sketch_disabled",
            )
        else:
            ok_a, r_a = audit_rsi_candidate_ast(
                sketch_code, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
            )
            synth = SketchSynthesisResult(
                ok=ok_a,
                status="PASSTHROUGH" if ok_a else "AST_REJECTED",
                concrete_code=sketch_code if ok_a else "",
                num_holes=0,
                max_holes_allowed=compute_max_holes(len(task.view.train_examples)),
                error="" if ok_a else r_a,
            )

    if not synth.ok or not synth.concrete_code:
        fail_tr = {
            "ok": False,
            "ast_ok": synth.status != "AST_REJECTED",
            "all_train_passed": False,
            "train_passed": 0,
            "train_total": len(task.view.train_examples),
            "concept_non_none_calls": {},
            "called_concepts": [],
            "failures": [{"inp": None, "expected": None, "actual": None, "err": f"{synth.status}:{synth.error}"}],
        }
        return sketch_code, synth, fail_tr

    tr = trace_concept_lib_calls_isolated(
        executor,
        synth.concrete_code,
        task.view.train_examples,
        concept_lib_code=concept_lib_code,
        entrypoint=task.view.entrypoint,
        budget=budget,
    )
    return sketch_code, synth, tr


def solve_tasks_sketch_cegis(
    tasks: Sequence[ArenaTask],
    *,
    generate_fn: Callable[[list[str], list[float], int], dict[str, Any]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    budget: BudgetContract | None = None,
    temperature: float = 0.0,
    seed: int = 0,
    enable_z3_sketch: bool = True,
    emitted_prompts_sink: list[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic 2-turn Neurosymbolic Sketch-CEGIS loop under a unified `BudgetContract`."""
    b = budget or BudgetContract()
    t0 = time.perf_counter()
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    t1_prompts = [build_sketch_prompt(t, concept_summary=concept_summary) for t in tasks]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(t1_prompts)

    g1 = generate_fn(t1_prompts, [float(temperature)] * len(t1_prompts), int(seed))
    t1_raws = list(g1.get("outputs") or [""] * len(tasks))

    t1_sketches: list[str] = []
    t1_synths: list[SketchSynthesisResult] = []
    t1_traces: list[dict[str, Any]] = []
    need_t2_indices: list[int] = []
    t2_prompts: list[str] = []

    for i, (task, raw1) in enumerate(zip(tasks, t1_raws)):
        sk1, sy1, tr1 = _concretize_and_trace_sketch(
            executor,
            raw1,
            task,
            concept_lib_code=concept_lib_code,
            budget=b,
            enable_z3_sketch=enable_z3_sketch,
        )
        t1_sketches.append(sk1)
        t1_synths.append(sy1)
        t1_traces.append(tr1)
        if int(b.max_turns) >= 2 and not (sy1.ok and tr1.get("all_train_passed", False)):
            need_t2_indices.append(i)
            t2_prompts.append(
                build_sketch_cegis_repair_prompt(task, sk1, sy1, tr1, concept_summary=concept_summary)
            )

    t2_synths_by_idx: dict[int, SketchSynthesisResult] = {}
    t2_traces_by_idx: dict[int, dict[str, Any]] = {}
    g2_rep: dict[str, Any] | None = None
    if need_t2_indices and t2_prompts:
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(t2_prompts)
        g2_rep = generate_fn(t2_prompts, [float(temperature)] * len(t2_prompts), int(seed) + 1000)
        t2_raws = list(g2_rep.get("outputs") or [""] * len(t2_prompts))
        for idx, raw2 in zip(need_t2_indices, t2_raws):
            _, sy2, tr2 = _concretize_and_trace_sketch(
                executor,
                raw2,
                tasks[idx],
                concept_lib_code=concept_lib_code,
                budget=b,
                enable_z3_sketch=enable_z3_sketch,
            )
            t2_synths_by_idx[idx] = sy2
            t2_traces_by_idx[idx] = tr2

    solved_ids: list[str] = []
    tier3_solved_ids: list[str] = []
    concept_used_task_ids: list[str] = []
    z3_filled_solved_ids: list[str] = []
    concept_call_counts: dict[str, int] = {}
    per_task: list[dict[str, Any]] = []
    solved_code_map: dict[str, str] = {}
    fail_cats: dict[str, int] = {}
    z3_sat_cnt = 0
    z3_unsat_cnt = 0

    for i, task in enumerate(tasks):
        sy = t1_synths[i]
        tr = t1_traces[i]
        chosen_turn = 1
        if i in t2_synths_by_idx:
            sy2 = t2_synths_by_idx[i]
            tr2 = t2_traces_by_idx[i]
            if sy2.ok and (
                tr2.get("all_train_passed", False)
                or int(tr2.get("train_passed", 0)) > int(tr.get("train_passed", 0))
                or (not sy.ok)
            ):
                sy = sy2
                tr = tr2
                chosen_turn = 2

        if sy.status == "SAT":
            z3_sat_cnt += 1
        elif sy.status == "UNSAT":
            z3_unsat_cnt += 1

        concrete_code = sy.concrete_code if sy.ok else ""
        if not concrete_code:
            passed = False
            cat = "SYNTAX_OR_SHIELD" if sy.status in ("AST_REJECTED", "TOO_MANY_HOLES") else "EXPRESSIVITY_GAP"
            z3_proven = False
            z3_disproved = False
        else:
            v = judge.verify_candidate(task, concrete_code, concept_lib_code=concept_lib_code)
            passed = bool(v.passed)
            cat = v.failure_category.value
            z3_proven = bool(v.z3_proven)
            z3_disproved = bool(v.z3_checked and not v.z3_clean)

        fail_cats[cat] = fail_cats.get(cat, 0) + 1
        called = list(tr.get("called_concepts") or [])
        if passed:
            solved_ids.append(task.view.task_id)
            solved_code_map[task.view.task_id] = concrete_code
            if int(task.view.tier) >= 3:
                tier3_solved_ids.append(task.view.task_id)
            if sy.z3_used and sy.status == "SAT":
                z3_filled_solved_ids.append(task.view.task_id)
            if called:
                concept_used_task_ids.append(task.view.task_id)
                for fn_name, cnt in (tr.get("concept_non_none_calls") or {}).items():
                    concept_call_counts[fn_name] = concept_call_counts.get(fn_name, 0) + int(cnt)

        per_task.append(
            {
                "task_id": task.view.task_id,
                "tier": int(task.view.tier),
                "passed": passed,
                "failure_category": cat,
                "chosen_turn": chosen_turn,
                "turn2_invoked": i in t2_synths_by_idx,
                "sketch_status": sy.status,
                "num_holes": sy.num_holes,
                "hole_values": dict(sy.hole_values),
                "z3_proven": z3_proven,
                "z3_disproved": z3_disproved,
                "called_concepts_non_none": called,
            }
        )

    return {
        "solved_count": len(solved_ids),
        "total_count": len(tasks),
        "pass_rate": round(len(solved_ids) / max(1, len(tasks)), 4),
        "solved_ids": solved_ids,
        "tier3_solved_count": len(tier3_solved_ids),
        "tier3_solved_ids": tier3_solved_ids,
        "z3_filled_solved_count": len(z3_filled_solved_ids),
        "z3_filled_solved_ids": z3_filled_solved_ids,
        "z3_sat_count": z3_sat_cnt,
        "z3_unsat_count": z3_unsat_cnt,
        "concept_used_solved_count": len(concept_used_task_ids),
        "concept_used_solved_ids": concept_used_task_ids,
        "concept_non_none_call_counts": concept_call_counts,
        "failure_categories": dict(sorted(fail_cats.items())),
        "turn2_repairs_invoked": len(need_t2_indices),
        "budget_contract": b.to_dict(),
        "solved_code_map": solved_code_map,
        "per_task": per_task,
        "turn1_gen_meta": {
            "tokens_per_sec": g1.get("tokens_per_sec"),
            "elapsed_sec": g1.get("elapsed_sec"),
            "vram_mb": g1.get("vram_mb"),
        },
        "turn2_gen_meta": (
            {
                "tokens_per_sec": g2_rep.get("tokens_per_sec"),
                "elapsed_sec": g2_rep.get("elapsed_sec"),
                "vram_mb": g2_rep.get("vram_mb"),
            }
            if g2_rep is not None
            else None
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def collect_on_policy_sketch_grpo_groups(
    tasks: Sequence[ArenaTask],
    *,
    generate_fn: Callable[[list[str], list[float], int], dict[str, Any]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    group_size: int = 4,
    temperature: float = 0.7,
    seed: int = 0,
    budget: BudgetContract | None = None,
    enable_turn2_repair: bool = True,
    emitted_prompts_sink: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Collect on-policy Sketch-CEGIS GRPO groups strictly inside `AirGapGuard` (`external_ai_calls_phase_b == 0`)."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: collect_on_policy_sketch_grpo_groups must run inside AirGapGuard")

    b = budget or BudgetContract()
    t0 = time.perf_counter()
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    G = max(2, int(group_size))

    task_prompts = [build_sketch_prompt(t, concept_summary=concept_summary) for t in tasks]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(task_prompts)

    rep_prompts = [p for p in task_prompts for _ in range(G)]
    g_rep = generate_fn(rep_prompts, [float(temperature)] * len(rep_prompts), int(seed))
    raw_outs = list(g_rep.get("outputs") or [""] * len(rep_prompts))

    groups: list[dict[str, Any]] = []
    verified_on_policy_sft: list[dict[str, str]] = []
    seen_sft_task_ids: set[str] = set()
    active_groups = 0
    azr_active_groups = 0
    train_active_groups = 0
    total_passed_rollouts = 0
    azr_passed_rollouts = 0
    concept_called_rollouts = 0
    z3_sat_passed_rollouts = 0
    turn2_repair_specs: list[tuple[ArenaTask, str]] = []

    def _grade_sketch_rollout(task: ArenaTask, prompt_str: str, raw: str, is_azr: bool) -> tuple[str, float, bool, str, SketchSynthesisResult, dict[str, Any]]:
        nonlocal total_passed_rollouts, azr_passed_rollouts, concept_called_rollouts, z3_sat_passed_rollouts
        trimmed = trim_to_closed_solve_fence(raw)
        sk_code, sy, tr = _concretize_and_trace_sketch(
            executor,
            raw,
            task,
            concept_lib_code=concept_lib_code,
            budget=b,
            enable_z3_sketch=True,
        )
        has_solve = "def solve" in sk_code
        ast_valid = bool(sk_code) and (sy.status not in ("AST_REJECTED", "TOO_MANY_HOLES"))
        passed = False
        timed_out = sy.status == "TIMEOUT"
        if sy.ok and sy.concrete_code:
            v = judge.verify_candidate(task, sy.concrete_code, concept_lib_code=concept_lib_code)
            passed = bool(v.passed)
            timed_out = timed_out or (v.failure_category == FailureCategory.SEARCH_EXPLOSION)
            if passed:
                total_passed_rollouts += 1
                if is_azr:
                    azr_passed_rollouts += 1
                if sy.z3_used and sy.status == "SAT":
                    z3_sat_passed_rollouts += 1
                if tr.get("called_concepts"):
                    concept_called_rollouts += 1
                if task.view.task_id not in seen_sft_task_ids:
                    seen_sft_task_ids.add(task.view.task_id)
                    verified_on_policy_sft.append(
                        {"prompt": prompt_str, "completion": trimmed or f"```python\n{sk_code}\n```", "task_id": task.view.task_id}
                    )
        rew = compute_binary_reward(
            ast_valid=ast_valid,
            has_solve_entrypoint=has_solve,
            train_all_passed=passed,
            timed_out=timed_out,
        )
        comp_out = trimmed or (f"```python\n{sk_code}\n```" if sk_code else "```python\npass\n```")
        return comp_out, rew, passed, sk_code, sy, tr

    for t_idx, task in enumerate(tasks):
        p = task_prompts[t_idx]
        is_azr = task.view.task_id.startswith("AZR_")
        chunk = raw_outs[t_idx * G : (t_idx + 1) * G]
        completions: list[str] = []
        rewards: list[float] = []
        is_off: list[bool] = []
        best_fail: tuple[int, str, SketchSynthesisResult, dict[str, Any]] | None = None

        for raw in chunk:
            comp, rew, passed, sk_code, sy, tr = _grade_sketch_rollout(task, p, raw, is_azr)
            completions.append(comp)
            rewards.append(rew)
            is_off.append(False)
            if not passed:
                vp = int(tr.get("train_passed", 0))
                if best_fail is None or vp > best_fail[0]:
                    best_fail = (vp, sk_code, sy, tr)

        if len(set(rewards)) > 1:
            active_groups += 1
            if is_azr:
                azr_active_groups += 1
            else:
                train_active_groups += 1
        groups.append(
            {
                "task_id": task.view.task_id,
                "prompt": p,
                "completions": completions,
                "rewards": rewards,
                "is_off_policy": is_off,
            }
        )
        if enable_turn2_repair and int(b.max_turns) >= 2 and best_fail is not None and sum(1 for r in rewards if r >= 0.99) < G:
            _, f_sk, f_sy, f_tr = best_fail
            rp = build_sketch_cegis_repair_prompt(task, f_sk, f_sy, f_tr, concept_summary=concept_summary)
            turn2_repair_specs.append((task, rp))

    t2_gen_meta: dict[str, Any] | None = None
    turn2_passed_rollouts = 0
    G_t2 = max(2, min(G, 2))
    print(
        f"      [Sketch-GRPO] Turn-1 DONE ({round(time.perf_counter()-t0, 1)}s | tok/s={g_rep.get('tokens_per_sec')}) | "
        f"passed={total_passed_rollouts}/{len(rep_prompts)} (azr={azr_passed_rollouts}, z3_sat={z3_sat_passed_rollouts}, concept={concept_called_rollouts}) | "
        f"active_groups={active_groups} (azr={azr_active_groups}, train={train_active_groups}) | "
        f"queuing Turn-2 CEGIS for {len(turn2_repair_specs)} tasks (G_t2={G_t2})...",
        flush=True,
    )

    if turn2_repair_specs:
        t2_rep_prompts = [rp for _, rp in turn2_repair_specs for _ in range(G_t2)]
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(rp for _, rp in turn2_repair_specs)
        g2_rep = generate_fn(t2_rep_prompts, [float(temperature)] * len(t2_rep_prompts), int(seed) + 500)
        t2_raws = list(g2_rep.get("outputs") or [""] * len(t2_rep_prompts))
        t2_gen_meta = {
            "tokens_per_sec": g2_rep.get("tokens_per_sec"),
            "elapsed_sec": g2_rep.get("elapsed_sec"),
            "vram_mb": g2_rep.get("vram_mb"),
        }
        for s_idx, (task, rp) in enumerate(turn2_repair_specs):
            is_azr = task.view.task_id.startswith("AZR_")
            chunk = t2_raws[s_idx * G_t2 : (s_idx + 1) * G_t2]
            t2_comps: list[str] = []
            t2_rews: list[float] = []
            t2_offs: list[bool] = []
            for raw in chunk:
                comp, rew, passed, _, _, _ = _grade_sketch_rollout(task, rp, raw, is_azr)
                if passed:
                    turn2_passed_rollouts += 1
                t2_comps.append(comp)
                t2_rews.append(rew)
                t2_offs.append(False)
            if len(set(t2_rews)) > 1:
                active_groups += 1
                if is_azr:
                    azr_active_groups += 1
                else:
                    train_active_groups += 1
            groups.append(
                {
                    "task_id": f"{task.view.task_id}_t2",
                    "prompt": rp,
                    "completions": t2_comps,
                    "rewards": t2_rews,
                    "is_off_policy": t2_offs,
                }
            )

    stats = {
        "num_tasks": len(tasks),
        "group_size": G,
        "turn1_rollouts": len(rep_prompts),
        "turn2_groups": len(turn2_repair_specs),
        "turn2_passed_rollouts": turn2_passed_rollouts,
        "total_rollouts": len(rep_prompts) + len(turn2_repair_specs) * G_t2,
        "passed_rollouts": total_passed_rollouts,
        "azr_passed_rollouts": azr_passed_rollouts,
        "z3_sat_passed_rollouts": z3_sat_passed_rollouts,
        "active_dapo_groups": active_groups,
        "azr_active_dapo_groups": azr_active_groups,
        "train_active_dapo_groups": train_active_groups,
        "concept_called_passed_rollouts": concept_called_rollouts,
        "gen_meta": {
            "tokens_per_sec": g_rep.get("tokens_per_sec"),
            "elapsed_sec": g_rep.get("elapsed_sec"),
            "vram_mb": g_rep.get("vram_mb"),
        },
        "turn2_gen_meta": t2_gen_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return groups, verified_on_policy_sft, stats


# ==============================================================================
# 4. Zero-LLM Generic Sketch Search Control (`no_llm_pure_search`)
# ==============================================================================


def run_no_llm_sketch_search_arm(
    tasks: Sequence[ArenaTask],
    *,
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    budget: BudgetContract | None = None,
) -> dict[str, Any]:
    """Zero-LLM control trying generic elementary polynomial sketches + seed genome via Z3 hole-filling."""
    b = budget or BudgetContract()
    t0 = time.perf_counter()
    has_eval_poly = "def eval_polynomial(" in (concept_lib_code or "")
    generic_scalar_sketches = (
        [
            "import concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1), x)",
            "import concept_lib\n\ndef solve(x):\n    return concept_lib.eval_polynomial((HOLE_0, HOLE_1, HOLE_2), x)",
        ]
        if has_eval_poly
        else [
            "def solve(x):\n    return HOLE_0 * x + HOLE_1",
            "def solve(x):\n    return HOLE_0 * x * x + HOLE_1 * x + HOLE_2",
        ]
    )

    solved_ids: list[str] = []
    tier3_solved_ids: list[str] = []
    concept_used_ids: list[str] = []
    fail_cats: dict[str, int] = {}
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        chosen_code = ""
        chosen_called: list[str] = []
        # 1. Try seed genome enumerator
        try:
            seed_c = str(seed_synthesize_solution(task.view) or "").strip()
        except Exception:
            seed_c = ""
        if seed_c:
            tr0 = trace_concept_lib_calls_isolated(
                executor, seed_c, task.view.train_examples, concept_lib_code=concept_lib_code, budget=b
            )
            if tr0.get("all_train_passed", False):
                chosen_code = seed_c
                chosen_called = list(tr0.get("called_concepts") or [])
        # 2. Try generic 1D affine/quadratic Z3 sketches on scalar integer tasks
        if not chosen_code and task.view.train_examples and type(task.view.train_examples[0].inp) is int:
            for sk in generic_scalar_sketches:
                sy = solve_sketch_with_z3(
                    executor,
                    sk,
                    task.view.train_examples,
                    concept_lib_code=concept_lib_code,
                    entrypoint=task.view.entrypoint,
                    timeout_sec=float(min(3.0, b.sandbox_timeout_sec)),
                )
                if sy.ok and sy.concrete_code:
                    tr_s = trace_concept_lib_calls_isolated(
                        executor, sy.concrete_code, task.view.train_examples, concept_lib_code=concept_lib_code, budget=b
                    )
                    if tr_s.get("all_train_passed", False):
                        chosen_code = sy.concrete_code
                        chosen_called = list(tr_s.get("called_concepts") or [])
                        break

        if not chosen_code:
            passed = False
            cat = "EMPTY_CODE"
        else:
            v = judge.verify_candidate(task, chosen_code, concept_lib_code=concept_lib_code)
            passed = bool(v.passed)
            cat = v.failure_category.value

        fail_cats[cat] = fail_cats.get(cat, 0) + 1
        if passed:
            solved_ids.append(task.view.task_id)
            if int(task.view.tier) >= 3:
                tier3_solved_ids.append(task.view.task_id)
            if chosen_called:
                concept_used_ids.append(task.view.task_id)
        per_task.append(
            {
                "task_id": task.view.task_id,
                "tier": int(task.view.tier),
                "passed": passed,
                "failure_category": cat,
                "called_concepts_non_none": chosen_called,
            }
        )

    return {
        "solved_count": len(solved_ids),
        "total_count": len(tasks),
        "pass_rate": round(len(solved_ids) / max(1, len(tasks)), 4),
        "solved_ids": solved_ids,
        "tier3_solved_count": len(tier3_solved_ids),
        "tier3_solved_ids": tier3_solved_ids,
        "concept_used_solved_count": len(concept_used_ids),
        "concept_used_solved_ids": concept_used_ids,
        "failure_categories": dict(sorted(fail_cats.items())),
        "budget_contract": b.to_dict(),
        "per_task": per_task,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 5. Fair 7-Arm Evaluation Harness & RFC_R2C §4.2 Step 1 Fail-Fast Gate
# ==============================================================================


def evaluate_fair_seven_arms_r2c(
    holdout_tasks: Sequence[ArenaTask],
    *,
    concept_lib_code: str,
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    local_generate_for_adapter: Callable[[str | None, list[str], list[float], int], dict[str, Any]],
    external_1shot_fn: Callable[[str, str], tuple[str, dict[str, Any]]] | None,
    final_adapter_dir: str | Path | None,
    distill_adapter_dir: str | Path | None,
    budget: BudgetContract | None = None,
    seed: int = 0,
    run_local_arms: bool = True,
    run_external_ref: bool = True,
) -> dict[str, Any]:
    """Run RFC_R2C §4.3 fair 7-arm Hold-out comparison under unified `BudgetContract`."""
    b = budget or BudgetContract()
    arms: dict[str, Any] = {}

    if run_local_arms:
        if get_active_airgap_guard() is None:
            raise RuntimeError("AIR_GAP_REQUIRED: local evaluation arms must run inside AirGapGuard")

        def _mk_gen(ad_dir: str | Path | None) -> Callable[[list[str], list[float], int], dict[str, Any]]:
            ad_str = str(ad_dir) if ad_dir else None
            return lambda prompts, temps, sd: local_generate_for_adapter(ad_str, prompts, temps, sd)

        # 1. G_0_local: frozen theta_0, empty concept_lib, Z3 hole-filling ON, 2 turns
        arms["G_0_local"] = solve_tasks_sketch_cegis(
            holdout_tasks,
            generate_fn=_mk_gen(None),
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b,
            temperature=0.0,
            seed=int(seed) + 10,
            enable_z3_sketch=True,
        )
        # 2. G_local_final: evolved LoRA + LILO concept_lib + Z3 hole-filling CEGIS
        arms["G_local_final"] = solve_tasks_sketch_cegis(
            holdout_tasks,
            generate_fn=_mk_gen(final_adapter_dir),
            judge=judge,
            executor=executor,
            concept_lib_code=concept_lib_code,
            budget=b,
            temperature=0.0,
            seed=int(seed) + 20,
            enable_z3_sketch=True,
        )
        # 4. ablation_sft_distill_only: Cold-Start SFT only, empty concept_lib, no RLVR
        arms["ablation_sft_distill_only"] = solve_tasks_sketch_cegis(
            holdout_tasks,
            generate_fn=_mk_gen(distill_adapter_dir),
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b,
            temperature=0.0,
            seed=int(seed) + 30,
            enable_z3_sketch=True,
        )
        # 5. ablation_no_concept_lib: evolved LoRA retained, concept_lib stripped
        arms["ablation_no_concept_lib"] = solve_tasks_sketch_cegis(
            holdout_tasks,
            generate_fn=_mk_gen(final_adapter_dir),
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b,
            temperature=0.0,
            seed=int(seed) + 40,
            enable_z3_sketch=True,
        )
        # 6. ablation_no_weight_update: frozen theta_0 (`lora_scale=0.0`), concept_lib + Z3 sketch retained
        arms["ablation_no_weight_update"] = solve_tasks_sketch_cegis(
            holdout_tasks,
            generate_fn=_mk_gen(None),
            judge=judge,
            executor=executor,
            concept_lib_code=concept_lib_code,
            budget=b,
            temperature=0.0,
            seed=int(seed) + 50,
            enable_z3_sketch=True,
        )
        # 7. no_llm_pure_search: zero LLM calls
        arms["no_llm_pure_search"] = run_no_llm_sketch_search_arm(
            holdout_tasks,
            judge=judge,
            executor=executor,
            concept_lib_code=concept_lib_code,
            budget=b,
        )

    if run_external_ref and external_1shot_fn is not None:
        # 3. agy_1shot_ref: pure 1-shot external reference (outside Phase B AirGapGuard, never fed back)
        b_1shot = BudgetContract(
            max_turns=1,
            max_new_tokens=b.max_new_tokens,
            sandbox_timeout_sec=b.sandbox_timeout_sec,
            sandbox_max_memory_mb=b.sandbox_max_memory_mb,
            enable_z3=b.enable_z3,
        )

        def _ext_gen(prompts: list[str], temps: list[float], sd: int) -> dict[str, Any]:
            outs: list[str] = []
            t_s = time.perf_counter()
            for idx, pr in enumerate(prompts):
                txt, _ = external_1shot_fn(pr, f"r2c_agy_1shot_ref_{idx}")
                outs.append(txt)
            return {"outputs": outs, "elapsed_sec": round(time.perf_counter() - t_s, 2)}

        arms["agy_1shot_ref"] = solve_tasks_sketch_cegis(
            holdout_tasks,
            generate_fn=_ext_gen,
            judge=judge,
            executor=executor,
            concept_lib_code="",
            budget=b_1shot,
            temperature=0.0,
            seed=int(seed) + 60,
            enable_z3_sketch=False,
        )

    return arms


def evaluate_r2c_step1_failfast_gate(
    *,
    phase_a_solved: int,
    concept_lib_count: int,
    concept_duplicate_count: int,
    concept_train_regression: int,
    z3_sketch_restored_count: int,
    phase_b_train_solved: int,
    phase_b_concept_used_tasks: int,
    grpo_active_groups: int,
    grpo_azr_active_groups: int,
    concept_called_passed_rollouts: int,
    azr_unseen_count: int,
    azr_holdout_overlap: int,
    external_ai_calls_phase_b: int,
    max_abs_weight_delta: float,
    mean_kl_vs_ref: float,
    peak_proc_mb: float,
    peak_gpu_mb: float,
    syntax_passed: int,
    ckpt_exact: bool,
    lora_scale0_diff: float,
    eval_leak_zero: bool,
) -> dict[str, Any]:
    """Evaluate strict RFC_R2C §4.2 Step 1 Fail-Fast 3 conditions (Hold-out untouched)."""
    cond1 = (
        int(phase_a_solved) >= 6
        and int(concept_lib_count) >= 2
        and int(concept_duplicate_count) == 0
        and int(concept_train_regression) == 0
        and int(z3_sketch_restored_count) >= 4
    )
    cond2 = (
        int(external_ai_calls_phase_b) == 0
        and int(phase_b_train_solved) >= 4
        and int(phase_b_concept_used_tasks) >= 3
        and int(grpo_active_groups) >= 3
        and int(grpo_azr_active_groups) >= 1
        and int(concept_called_passed_rollouts) >= 3
        and int(azr_unseen_count) >= 10
        and int(azr_holdout_overlap) == 0
    )
    cond3 = (
        float(max_abs_weight_delta) > 0.0
        and float(mean_kl_vs_ref) <= 0.50
        and float(peak_proc_mb) <= 5632.0
        and float(peak_gpu_mb) <= 9216.0
        and int(syntax_passed) == 6
        and bool(ckpt_exact)
        and float(lora_scale0_diff) == 0.0
        and bool(eval_leak_zero)
    )
    return {
        "step1_pass": bool(cond1 and cond2 and cond3),
        "cond1_phase_a_and_z3_sketch_restore": cond1,
        "cond2_phase_b_cegis_train_concept_and_azr": cond2,
        "cond3_weight_kl_vram_syntax_ckpt_leak": cond3,
        "details": {
            "phase_a_solved_ge_6": int(phase_a_solved) >= 6,
            "concept_lib_count_ge_2": int(concept_lib_count) >= 2,
            "concept_duplicate_zero": int(concept_duplicate_count) == 0,
            "concept_train_regression_zero": int(concept_train_regression) == 0,
            "z3_sketch_restored_ge_4": int(z3_sketch_restored_count) >= 4,
            "external_ai_calls_phase_b_zero": int(external_ai_calls_phase_b) == 0,
            "phase_b_train_solved_ge_4": int(phase_b_train_solved) >= 4,
            "phase_b_concept_used_ge_3": int(phase_b_concept_used_tasks) >= 3,
            "grpo_active_groups_ge_3": int(grpo_active_groups) >= 3,
            "grpo_azr_active_groups_ge_1": int(grpo_azr_active_groups) >= 1,
            "concept_called_passed_rollouts_ge_3": int(concept_called_passed_rollouts) >= 3,
            "azr_unseen_count_ge_10": int(azr_unseen_count) >= 10,
            "azr_holdout_overlap_zero": int(azr_holdout_overlap) == 0,
            "weight_delta_gt_0": float(max_abs_weight_delta) > 0.0,
            "mean_kl_vs_ref_le_0_50": float(mean_kl_vs_ref) <= 0.50,
            "peak_proc_le_5632": float(peak_proc_mb) <= 5632.0,
            "peak_gpu_le_9216": float(peak_gpu_mb) <= 9216.0,
            "syntax_6_of_6": int(syntax_passed) == 6,
            "ckpt_exact": bool(ckpt_exact),
            "lora_scale0_diff_zero": float(lora_scale0_diff) == 0.0,
            "eval_leak_zero": bool(eval_leak_zero),
        },
    }
