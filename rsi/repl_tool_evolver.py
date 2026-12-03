"""NEURO-RSI Policy C Step 1 — Zero-Base REPL Tool Evolver & Natural Selection (`rsi/repl_tool_evolver.py`).

Autonomously extracts, mechanically verifies (5-fold OS-isolated gate), summarizes (1-line tool cards),
and naturally selects reusable `concept_lib.py` tools strictly from Train (Tier 0-1) + AZR trajectories.

IRON AUDIT GUARANTEES (SPEC §1, §5.17):
- ZERO human hand-authored diagnostic tools, domain formulas, or algorithm names.
- ZERO Hold-out (Tier 2 / Tier 3) access during Wake, Sleep, AZR, verification, card generation, or pruning.
- ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/` imports.
- 5-Fold Mechanical Acceptance Gate (OS-isolated):
  1. `audit_rsi_candidate_ast(..., allow_concept_lib=False, forbid_memorization=True)` + `<= 35` lines/tool.
  2. Zero regression on existing evolved tools (`train_regression == 0`).
  3. On blind Train+AZR `train_examples`, returns non-`None`/non-`False`/non-empty, non-echo,
     mutually distinct structured outputs across `>= 2` tasks with `0` crashes.
  4. Runtime `<= 1.0s` per task.
  5. Zero `pickle` and zero external dependencies.
- Natural selection pruning: any evolved tool with `0` traced non-`None` REPL uses for `2` consecutive
  generations is automatically removed from `concept_lib.py`.
- Zero-`pickle` JSON + SHA-256 checkpoint persistence with exact roundtrip verification (`CkptExact == True`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.ast_concept_miner import _collect_bound_and_loaded, _collect_import_bindings, _make_public_name
from rsi.azr_task_proposer import propose_azr_tasks_from_programs
from rsi.causal_mutator import _ALLOWED_IMPORTS, merge_concept_lib_addition_detailed
from rsi.constitution import audit_rsi_candidate_ast
from rsi.genome_archive import extract_top_level_functions
from rsi.scientific_repl import extract_repl_code_block
from rsi.task_protocol import ArenaTask

MAX_TOOL_LINES = 35
MAX_ACTIVE_TOOLS = 8
MAX_CARD_CHARS = 120
MAX_TOTAL_CARDS_CHARS = 1000
MAX_SLEEP_PROMPT_CHARS = 4000
MAX_CASE_SEC = 1.0
PRUNE_ZERO_STREAK = 2

# OS-isolated worker for the 5-fold mechanical tool gate (strictly Train+AZR blind examples ONLY)
_TOOL_VERIFY_WORKER = r"""
import builtins, contextlib, io, json, sys, time, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re",
}

def _make_builtins():
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "setattr", "delattr"}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _canon(v, depth=0):
    if depth > 6:
        return str(v)[:80]
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, float):
        if v != v or abs(v) == float("inf"):
            return None
        return round(v, 6)
    if isinstance(v, str):
        return v[:400]
    if isinstance(v, (list, tuple)):
        return [_canon(x, depth + 1) for x in list(v)[:128]]
    if isinstance(v, dict):
        return {str(k)[:60]: _canon(val, depth + 1) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))[:64]}
    return None

def _is_empty_output(v):
    if v is None or v is False:
        return True
    if isinstance(v, (str, list, tuple, dict, set)) and len(v) == 0:
        return True
    return False

def _is_echo_of_examples(canon_out, examples):
    canon_ex = _canon(examples)
    if canon_out == canon_ex:
        return True
    inps = _canon([e[0] for e in examples])
    outs = _canon([e[1] for e in examples])
    if canon_out == inps or canon_out == outs:
        return True
    return False

def _eval_tool_suite(ns, fn_name, task_suites, max_case_sec):
    fn = ns.get(fn_name)
    if not callable(fn):
        return {"ok": False, "reason": f"missing_callable:{fn_name}"}
    buf = io.StringIO()
    per_task = {}
    valid_sigs = set()
    valid_tasks = []
    crashes = []
    max_sec = 0.0
    sample_summaries = []
    for item in task_suites:
        tid = item["task_id"]
        schema = item["input_schema"]
        exs = [(json.loads(json.dumps(e["input"])), json.loads(json.dumps(e["output"]))) for e in item["train_examples"]]
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                res = fn(json.loads(json.dumps(exs)))
        except Exception as exc:
            crashes.append(f"{tid}:{type(exc).__name__}:{str(exc)[:80]}")
            per_task[tid] = {"status": "crash", "error": f"{type(exc).__name__}:{str(exc)[:80]}"}
            continue
        dt = time.perf_counter() - t0
        if dt > max_sec:
            max_sec = dt
        if dt > max_case_sec:
            return {"ok": False, "reason": f"slow_case:{tid}:{dt:.3f}s>{max_case_sec:.2f}s", "max_sec": round(max_sec, 4)}
        if _is_empty_output(res):
            per_task[tid] = {"status": "empty_or_none"}
            continue
        c_out = _canon(res)
        if c_out is None:
            per_task[tid] = {"status": "non_json_output"}
            continue
        if _is_echo_of_examples(c_out, exs):
            per_task[tid] = {"status": "echo_examples"}
            continue
        sig = json.dumps(c_out, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
        if len(sig) > 4000:
            per_task[tid] = {"status": "oversized_output"}
            continue
        valid_sigs.add(sig)
        valid_tasks.append({"task_id": tid, "schema": schema, "sig": sig, "type": type(res).__name__, "keys": sorted(list(res.keys()))[:6] if isinstance(res, dict) else []})
        per_task[tid] = {"status": "valid", "sig": sig[:240]}
        if len(sample_summaries) < 3:
            sample_summaries.append({"schema": schema, "type": type(res).__name__, "keys": sorted(list(res.keys()))[:5] if isinstance(res, dict) else [], "preview": sig[:60]})
    return {
        "ok": True,
        "crashes": crashes,
        "max_sec": round(max_sec, 4),
        "valid_task_count": len(valid_tasks),
        "distinct_output_count": len(valid_sigs),
        "per_task": per_task,
        "sample_summaries": sample_summaries,
    }

def _main():
    payload = json.loads(sys.stdin.read())
    old_code = payload["old_concept_lib"]
    merged_code = payload["merged_concept_lib"]
    target_fn = payload["target_fn"]
    existing_fns = list(payload.get("existing_fns") or [])
    task_suites = list(payload.get("task_suites") or [])
    max_case_sec = float(payload.get("max_case_sec", 1.0))

    old_ns = {"__builtins__": _make_builtins(), "__name__": "concept_lib"}
    new_ns = {"__builtins__": _make_builtins(), "__name__": "concept_lib"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(old_code, "<old_concept_lib>", "exec"), old_ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "reason": f"old_load_error:{type(exc).__name__}:{str(exc)[:100]}"}))
        return
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(merged_code, "<merged_concept_lib>", "exec"), new_ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "reason": f"merged_load_error:{type(exc).__name__}:{str(exc)[:100]}"}))
        return

    # Gate 2: Zero regression on existing evolved tools
    regressions = []
    for ef in existing_fns:
        r_old = _eval_tool_suite(old_ns, ef, task_suites, max_case_sec)
        r_new = _eval_tool_suite(new_ns, ef, task_suites, max_case_sec)
        if not r_new.get("ok") or r_new.get("per_task") != r_old.get("per_task"):
            regressions.append(ef)

    # Gates 3 & 4: Evaluate candidate tool on blind Train+AZR examples
    cand_res = _eval_tool_suite(new_ns, target_fn, task_suites, max_case_sec)
    print(json.dumps({
        "ok": True,
        "regressions": regressions,
        "candidate": cand_res,
    }))

_main()
"""


@dataclass
class ToolMeta:
    """Metadata and natural-selection telemetry for one evolved `concept_lib` tool."""

    name: str
    signature: str
    card: str
    introduced_gen: int
    source_route: str
    zero_use_streak: int = 0
    total_traced_uses: int = 0
    last_used_gen: int = 0
    verified_tasks_count: int = 0
    distinct_outputs_count: int = 0
    max_case_sec: float = 0.0


@dataclass
class ToolEvolutionState:
    """Complete zero-`pickle` state of the evolving `concept_lib.py` tool archive."""

    generation: int
    seed_concept_code: str
    concept_lib_code: str
    seed_fn_names: list[str]
    tools: dict[str, ToolMeta] = field(default_factory=dict)
    promotion_log: list[dict[str, Any]] = field(default_factory=list)
    pruning_log: list[dict[str, Any]] = field(default_factory=list)
    rejection_log: list[dict[str, Any]] = field(default_factory=list)

    def active_tool_names(self) -> list[str]:
        return list(self.tools.keys())[:MAX_ACTIVE_TOOLS]

    def active_tool_cards(self) -> list[str]:
        cards: list[str] = []
        total = 0
        for name in self.active_tool_names():
            c = str(self.tools[name].card).strip()[:MAX_CARD_CHARS]
            if total + len(c) + 3 > MAX_TOTAL_CARDS_CHARS:
                break
            cards.append(c)
            total += len(c) + 3
        return cards


def init_tool_evolution_state(seed_concept_code: str) -> ToolEvolutionState:
    """Initialize zero-base `G_0` tool evolution state from `rsi/seed_genome/concept_lib.py`."""
    seed_fns = extract_top_level_functions(seed_concept_code)
    return ToolEvolutionState(
        generation=0,
        seed_concept_code=seed_concept_code,
        concept_lib_code=seed_concept_code,
        seed_fn_names=list(seed_fns),
    )


def _get_function_signature_and_lines(code: str, fn_name: str) -> tuple[str, int]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return f"{fn_name}(examples)", 999
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            args = [a.arg for a in node.args.args]
            sig = f"{fn_name}({', '.join(args)})"
            n_lines = int((node.end_lineno or node.lineno) - node.lineno + 1)
            return sig, n_lines
    return f"{fn_name}(examples)", 999


def format_auto_tool_card(fn_name: str, signature: str, sample_summaries: Sequence[dict[str, Any]], valid_count: int) -> str:
    """Auto-generate a strictly `<= 120`-char 1-line tool card from Train+AZR mechanical observations ONLY."""
    schemas = sorted({str(s.get("schema", "")).split("->")[0].strip() for s in sample_summaries if s.get("schema")})
    types = sorted({str(s.get("type", "")) for s in sample_summaries if s.get("type")})
    keys_all: list[str] = []
    for s in sample_summaries:
        for k in s.get("keys") or []:
            if k not in keys_all:
                keys_all.append(str(k))
    in_desc = "/".join(schemas[:2]) if schemas else "examples"
    if keys_all:
        out_desc = "dict{" + ",".join(keys_all[:4]) + "}"
    elif types:
        out_desc = "/".join(types[:2])
    else:
        out_desc = "summary"
    card = f"concept_lib.{signature}: on {in_desc} -> {out_desc} (ok {valid_count} tasks)"
    return card[:MAX_CARD_CHARS]


def verify_tool_candidate_5gate(
    state: ToolEvolutionState,
    candidate_code: str,
    blind_train_azr_tasks: Sequence[ArenaTask],
    *,
    executor: ToolExecutionProtocol | None = None,
    max_case_sec: float = MAX_CASE_SEC,
    max_tool_lines: int = MAX_TOOL_LINES,
) -> dict[str, Any]:
    """Run the strict 5-fold OS-isolated mechanical acceptance gate on a single tool candidate.

    NEVER touches Hold-out tasks; receives ONLY blind Train + AZR tasks.
    """
    if not candidate_code or not candidate_code.strip():
        return {"accepted": False, "reason": "empty_candidate"}

    # Gate 1 & Gate 5: AST audit (zero pickle, zero external deps, zero memorization)
    ok_ast, r_ast = audit_rsi_candidate_ast(candidate_code, allow_concept_lib=False, forbid_memorization=True)
    if not ok_ast:
        return {"accepted": False, "reason": f"gate1_ast_rejected:{r_ast}"}

    try:
        cand_tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return {"accepted": False, "reason": f"gate1_syntax:{exc.msg}"}

    pub_defs = [
        n for n in cand_tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
    ]
    if len(pub_defs) != 1:
        return {"accepted": False, "reason": f"gate1_single_tool_required:found={len(pub_defs)}"}

    fn_node = pub_defs[0]
    fn_name = fn_node.name
    if fn_name in ("solve", "synthesize", "rule") or fn_name in set(state.seed_fn_names) or fn_name in state.tools:
        return {"accepted": False, "reason": f"gate1_name_conflict_or_reserved:{fn_name}"}

    sig, n_lines = _get_function_signature_and_lines(candidate_code, fn_name)
    if n_lines > int(max_tool_lines):
        return {"accepted": False, "reason": f"gate1_too_long:{n_lines}>{max_tool_lines}"}

    merged_code, added_fns, err_b, err_d = merge_concept_lib_addition_detailed(state.concept_lib_code, candidate_code)
    if err_b or fn_name not in added_fns:
        return {"accepted": False, "reason": f"gate1_merge_failed:{err_b}:{err_d[:100]}"}

    ok_m_ast, r_m_ast = audit_rsi_candidate_ast(merged_code, allow_concept_lib=False, forbid_memorization=True)
    if not ok_m_ast:
        return {"accepted": False, "reason": f"gate1_merged_ast_rejected:{r_m_ast}"}

    if len(blind_train_azr_tasks) < 2:
        return {"accepted": False, "reason": "gate3_insufficient_verification_tasks"}

    task_suites = [t.view.to_blind_prompt_dict() for t in blind_train_azr_tasks]
    runner = executor if executor is not None else ToolExecutionProtocol()
    timeout_total = max(6.0, float(max_case_sec) * len(task_suites) + 3.0)
    res = runner.execute_python_json(
        _TOOL_VERIFY_WORKER,
        payload={
            "old_concept_lib": state.concept_lib_code,
            "merged_concept_lib": merged_code,
            "target_fn": fn_name,
            "existing_fns": list(state.tools.keys()),
            "task_suites": task_suites,
            "max_case_sec": float(max_case_sec),
        },
        policy=SandboxPolicy(
            timeout_sec=min(25.0, timeout_total),
            max_memory_mb=256,
            max_processes=2,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if not res.ok or not res.parsed_json:
        err = res.stderr or res.shield_reason or "sandbox_exec_failed"
        return {"accepted": False, "reason": f"gate4_sandbox_error:{str(err)[:140]}"}

    pj = res.parsed_json
    if not pj.get("ok"):
        return {"accepted": False, "reason": f"gate2_load_error:{pj.get('reason')}"}

    # Gate 2: Zero regression on existing evolved tools
    regressions = list(pj.get("regressions") or [])
    if regressions:
        return {"accepted": False, "reason": f"gate2_train_regression:{regressions}"}

    cand = pj.get("candidate") or {}
    if not cand.get("ok"):
        return {"accepted": False, "reason": f"gate4_failed:{cand.get('reason')}"}

    crashes = list(cand.get("crashes") or [])
    if crashes:
        return {"accepted": False, "reason": f"gate3_crash:{crashes[0]}"}

    max_sec_obs = float(cand.get("max_sec", 0.0))
    if max_sec_obs > float(max_case_sec):
        return {"accepted": False, "reason": f"gate4_slow:{max_sec_obs:.3f}s>{max_case_sec:.2f}s"}

    valid_tasks = int(cand.get("valid_task_count", 0))
    distinct_outs = int(cand.get("distinct_output_count", 0))
    if valid_tasks < 2:
        return {"accepted": False, "reason": f"gate3_single_or_zero_task:valid={valid_tasks}<2"}
    if distinct_outs < 2:
        return {"accepted": False, "reason": f"gate3_constant_or_non_distinct:distinct={distinct_outs}<2"}

    card = format_auto_tool_card(fn_name, sig, cand.get("sample_summaries") or [], valid_tasks)
    return {
        "accepted": True,
        "reason": "pass_5gate",
        "fn_name": fn_name,
        "signature": sig,
        "card": card,
        "merged_concept_lib": merged_code,
        "valid_tasks_count": valid_tasks,
        "distinct_outputs_count": distinct_outs,
        "max_case_sec": max_sec_obs,
        "line_count": n_lines,
    }


def accept_random_tool_candidate(
    state: ToolEvolutionState,
    candidate_code: str,
    *,
    gen: int,
) -> dict[str, Any]:
    """Random control (`random_mutation_dgm_like`): skips the 5-fold mechanical usefulness filter.

    Only enforces AST safety + mergeability so the isolated sandbox can import `concept_lib`,
    accepting constant/echo/single-task/crashing tools without mechanical selection.
    """
    if len(state.tools) >= MAX_ACTIVE_TOOLS:
        return {"accepted": False, "reason": "tool_cap_reached"}
    if not candidate_code or not candidate_code.strip():
        return {"accepted": False, "reason": "empty_candidate"}
    ok_ast, r_ast = audit_rsi_candidate_ast(candidate_code, allow_concept_lib=False, forbid_memorization=True)
    if not ok_ast:
        return {"accepted": False, "reason": f"ast_rejected:{r_ast}"}
    try:
        tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return {"accepted": False, "reason": f"syntax:{exc.msg}"}
    pub_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if not pub_defs:
        return {"accepted": False, "reason": "no_public_fn"}
    fn_name = pub_defs[0].name
    if fn_name in ("solve", "synthesize", "rule") or fn_name in set(state.seed_fn_names) or fn_name in state.tools:
        return {"accepted": False, "reason": f"name_conflict:{fn_name}"}
    sig, _ = _get_function_signature_and_lines(candidate_code, fn_name)
    merged_code, added_fns, err_b, err_d = merge_concept_lib_addition_detailed(state.concept_lib_code, candidate_code)
    if err_b or fn_name not in added_fns:
        return {"accepted": False, "reason": f"merge_failed:{err_b}:{err_d[:80]}"}
    ok_m, r_m = audit_rsi_candidate_ast(merged_code, allow_concept_lib=False, forbid_memorization=True)
    if not ok_m:
        return {"accepted": False, "reason": f"merged_ast:{r_m}"}

    card = f"concept_lib.{sig}: unverified random tool (gen {gen})"[:MAX_CARD_CHARS]
    state.concept_lib_code = merged_code
    state.tools[fn_name] = ToolMeta(
        name=fn_name,
        signature=sig,
        card=card,
        introduced_gen=int(gen),
        source_route="random_unfiltered",
    )
    state.promotion_log.append(
        {"gen": int(gen), "name": fn_name, "route": "random_unfiltered", "card": card}
    )
    return {"accepted": True, "fn_name": fn_name, "card": card}


def extract_ast_helper_tool_candidates(
    wake_records: Sequence[dict[str, Any]],
    existing_names: set[str],
    *,
    max_candidates: int = 4,
) -> list[str]:
    """Route A: Deterministically mine reusable 1-arg `def` helpers from successful Wake REPL code via AST."""
    candidates: list[str] = []
    seen_names: set[str] = set(existing_names) | {"solve", "synthesize", "rule"}

    for rec in wake_records:
        if not rec.get("passed"):
            continue
        snippets: list[str] = []
        fc = str(rec.get("final_solve_code") or "").strip()
        if fc:
            snippets.append(fc)
        for h in rec.get("transcript") or []:
            if h.get("mode") == "probe" and str(h.get("code") or "").strip():
                snippets.append(str(h["code"]).strip())

        for code in snippets:
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            imp_map = _collect_import_bindings(tree.body)
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if node.name.startswith("_") or node.name in seen_names:
                    continue
                if len(node.args.args) != 1:
                    continue
                n_lines = int((node.end_lineno or node.lineno) - node.lineno + 1)
                if n_lines < 3 or n_lines > MAX_TOOL_LINES:
                    continue
                bound, loaded, has_escape = _collect_bound_and_loaded(node)
                if has_escape:
                    continue
                needed_imps = sorted({imp_map[nm] for nm in loaded if nm in imp_map and nm not in bound})
                pub_name = _make_public_name(node.name, seen_names)
                seen_names.add(pub_name)
                fn_copy = ast.parse(ast.unparse(node)).body[0]
                assert isinstance(fn_copy, ast.FunctionDef)
                fn_copy.name = pub_name
                src = ("\n".join(needed_imps) + "\n\n" if needed_imps else "") + ast.unparse(fn_copy) + "\n"
                candidates.append(src)
                if len(candidates) >= int(max_candidates):
                    return candidates
    return candidates


def build_tool_abstraction_prompt(
    wake_records: Sequence[dict[str, Any]],
    existing_tool_names: Sequence[str],
    *,
    proposal_idx: int = 0,
    max_chars: int = MAX_SLEEP_PROMPT_CHARS,
) -> str:
    """Route B: Build a concise (`<= 4,000` chars) strictly domain-agnostic Sleep prompt for 1 reusable tool."""
    focus_styles = [
        "sequence/scalar structural diagnostics (e.g. step deltas, ratios, remainders, monotonicity, or growth checks)",
        "vector/multi-input structural diagnostics (e.g. dimension summary, coordinate effects, symmetry, or recurrence cues)",
    ]
    focus = focus_styles[int(proposal_idx) % len(focus_styles)]

    excerpts: list[str] = []
    budget = max(800, int(max_chars) - 1400)
    used = 0
    # Prefer solved trajectories first, then high-partial-match probes (strictly Train+AZR ONLY!)
    ordered = sorted(
        list(wake_records),
        key=lambda r: (bool(r.get("passed")), int(r.get("valid_probe_turns", 0)), int(r.get("best_train_passed", 0))),
        reverse=True,
    )
    for rec in ordered:
        tid = str(rec.get("task_id", "task"))
        passed = bool(rec.get("passed"))
        probe_snips = [
            str(h.get("code") or "").strip()[:260]
            for h in (rec.get("transcript") or [])
            if h.get("mode") == "probe" and str(h.get("code") or "").strip()
        ]
        solve_snip = str(rec.get("final_solve_code") or "").strip()[:280] if passed else ""
        piece = f"[{tid} pass={passed}]"
        if probe_snips:
            piece += f" probe:\n{probe_snips[0]}"
        if solve_snip:
            piece += f"\nsolve:\n{solve_snip}"
        if len(piece) > 480:
            piece = piece[:480]
        if used + len(piece) + 2 > budget:
            break
        excerpts.append(piece)
        used += len(piece) + 2

    existing_line = (
        f"Already existing evolved tools (invent a DIFFERENT complementary tool name & purpose): {', '.join(existing_tool_names)}\n"
        if existing_tool_names
        else ""
    )

    prompt = (
        "STRICT CONTRACT: Output ONLY plain text containing a single fenced Python code block. "
        "Do NOT call any tools, shell commands, or file operations.\n"
        "You are abstracting ONE reusable, domain-agnostic diagnostic/analysis helper function for `concept_lib.py` "
        "to help an interactive Python REPL discover unknown input->output rules faster.\n"
        f"Suggested angle: {focus}.\n"
        f"{existing_line}"
        "Mandatory function contract:\n"
        "1. Define EXACTLY ONE public function `def <descriptive_name>(examples):` (<= 30 lines, no prose, no `#` comments).\n"
        "2. `examples` is a list of `(inp, out)` pairs where `inp` and `out` can be int or nested lists of ints.\n"
        "3. Safely guard input/output types and return `None` when not applicable — NEVER raise an exception on any input shape.\n"
        "4. Return a compact JSON-safe dict/list/tuple of derived numeric/structural properties (NEVER return a constant, NEVER return `examples` verbatim, NEVER call `print`).\n"
        "5. Must produce informative, DIFFERENT outputs across >= 2 distinct tasks, execute in << 0.1s, and use ONLY safe stdlib (`math`, `fractions`, `collections`, `itertools`, `statistics`, `functools`, `operator`).\n"
        "=== SUCCESSFUL WAKE REPL EXCERPTS (TRAIN/AZR ONLY) ===\n"
        + "\n---\n".join(excerpts)
        + "\nRespond with ONLY a single fenced Python code block."
    )
    return prompt[: int(max_chars)]


def _remove_top_level_functions(code: str, remove_names: set[str]) -> str:
    """Mechanically remove pruned top-level `FunctionDef`s from `concept_lib.py` via AST."""
    if not remove_names:
        return code
    tree = ast.parse(code)
    new_body = [
        stmt
        for stmt in tree.body
        if not (isinstance(stmt, ast.FunctionDef) and stmt.name in remove_names)
    ]
    mod = ast.Module(body=new_body, type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod).strip() + "\n"


def update_usage_and_prune(
    state: ToolEvolutionState,
    wake_records: Sequence[dict[str, Any]],
    *,
    current_gen: int,
    prune_streak: int = PRUNE_ZERO_STREAK,
) -> list[str]:
    """Update per-tool traced REPL usage from Train+AZR Wake records and prune dead tools (natural selection)."""
    use_counts: dict[str, int] = {name: 0 for name in state.tools}
    for rec in wake_records:
        for fn in rec.get("traced_repl_concept_calls") or []:
            if fn in use_counts:
                use_counts[fn] += 1
        for fn in rec.get("runtime_solve_concept_calls") or []:
            if fn in use_counts:
                use_counts[fn] += 1

    to_prune: list[str] = []
    for name, meta in list(state.tools.items()):
        used = use_counts.get(name, 0)
        if used > 0:
            meta.zero_use_streak = 0
            meta.total_traced_uses += used
            meta.last_used_gen = int(current_gen)
        elif int(meta.introduced_gen) < int(current_gen):
            meta.zero_use_streak += 1
            if meta.zero_use_streak >= int(prune_streak):
                to_prune.append(name)

    if to_prune:
        prune_set = set(to_prune)
        state.concept_lib_code = _remove_top_level_functions(state.concept_lib_code, prune_set)
        for name in to_prune:
            meta = state.tools.pop(name)
            state.pruning_log.append(
                {
                    "gen": int(current_gen),
                    "name": name,
                    "introduced_gen": meta.introduced_gen,
                    "zero_use_streak": meta.zero_use_streak,
                    "total_traced_uses": meta.total_traced_uses,
                    "reason": f"zero_traced_calls_for_{meta.zero_use_streak}_consecutive_gens",
                }
            )
    return to_prune


def promote_verified_tool(
    state: ToolEvolutionState,
    verify_result: dict[str, Any],
    *,
    current_gen: int,
    source_route: str,
) -> bool:
    """Commit a 5-gate-verified tool into `ToolEvolutionState` (respecting `MAX_ACTIVE_TOOLS`)."""
    if not verify_result.get("accepted"):
        return False
    if len(state.tools) >= MAX_ACTIVE_TOOLS:
        state.rejection_log.append(
            {"gen": int(current_gen), "route": source_route, "reason": "active_tool_cap_reached"}
        )
        return False

    fn_name = str(verify_result["fn_name"])
    meta = ToolMeta(
        name=fn_name,
        signature=str(verify_result["signature"]),
        card=str(verify_result["card"])[:MAX_CARD_CHARS],
        introduced_gen=int(current_gen),
        source_route=source_route,
        zero_use_streak=0,
        total_traced_uses=0,
        last_used_gen=int(current_gen),
        verified_tasks_count=int(verify_result.get("valid_tasks_count", 0)),
        distinct_outputs_count=int(verify_result.get("distinct_outputs_count", 0)),
        max_case_sec=float(verify_result.get("max_case_sec", 0.0)),
    )
    state.concept_lib_code = str(verify_result["merged_concept_lib"])
    state.tools[fn_name] = meta
    state.promotion_log.append(
        {
            "gen": int(current_gen),
            "name": fn_name,
            "route": source_route,
            "card": meta.card,
            "verified_tasks": meta.verified_tasks_count,
            "distinct_outputs": meta.distinct_outputs_count,
            "max_case_sec": meta.max_case_sec,
        }
    )
    return True


def run_sleep_tool_evolution(
    state: ToolEvolutionState,
    wake_records: Sequence[dict[str, Any]],
    blind_train_azr_tasks: Sequence[ArenaTask],
    *,
    current_gen: int,
    propose_tool_fn: Callable[[str, int], str] | None = None,
    llm_proposals: int = 2,
    executor: ToolExecutionProtocol | None = None,
    prompt_log_sink: list[str] | None = None,
) -> dict[str, Any]:
    """Run one Sleep cycle: Route A (AST helper mining) + Route B (lightweight single-tool abstraction) + 5-gate verification."""
    state.generation = int(current_gen)
    promoted: list[str] = []
    rejected: list[dict[str, Any]] = []
    proposer_errors = 0

    # Route A: AST helper extraction from solved Wake code
    existing_all = set(state.seed_fn_names) | set(state.tools.keys())
    ast_cands = extract_ast_helper_tool_candidates(wake_records, existing_all, max_candidates=3)
    for cand_code in ast_cands:
        if len(state.tools) >= MAX_ACTIVE_TOOLS:
            break
        vr = verify_tool_candidate_5gate(state, cand_code, blind_train_azr_tasks, executor=executor)
        if vr.get("accepted") and promote_verified_tool(state, vr, current_gen=current_gen, source_route="ast_miner"):
            promoted.append(str(vr["fn_name"]))
        else:
            rec_rej = {"gen": int(current_gen), "route": "ast_miner", "reason": str(vr.get("reason", "rejected"))}
            rejected.append(rec_rej)
            state.rejection_log.append(rec_rej)

    # Route B: Lightweight single-tool abstraction (<= 4,000 char prompt, <= 35 lines/tool)
    if propose_tool_fn is not None and int(llm_proposals) > 0:
        for p_idx in range(int(llm_proposals)):
            if len(state.tools) >= MAX_ACTIVE_TOOLS:
                break
            prompt = build_tool_abstraction_prompt(
                wake_records,
                list(state.tools.keys()),
                proposal_idx=p_idx + int(current_gen),
            )
            if prompt_log_sink is not None:
                prompt_log_sink.append(prompt)
            try:
                raw = str(propose_tool_fn(prompt, p_idx) or "")
            except Exception as exc:
                proposer_errors += 1
                rec_rej = {"gen": int(current_gen), "route": "llm_abstract", "reason": f"proposer_exc:{type(exc).__name__}"}
                rejected.append(rec_rej)
                state.rejection_log.append(rec_rej)
                continue
            if not raw.strip():
                proposer_errors += 1
                rec_rej = {"gen": int(current_gen), "route": "llm_abstract", "reason": "proposer_empty_response"}
                rejected.append(rec_rej)
                state.rejection_log.append(rec_rej)
                continue

            cand_code = extract_repl_code_block(raw)
            vr = verify_tool_candidate_5gate(state, cand_code, blind_train_azr_tasks, executor=executor)
            if vr.get("accepted") and promote_verified_tool(state, vr, current_gen=current_gen, source_route="llm_abstract"):
                promoted.append(str(vr["fn_name"]))
            else:
                rec_rej = {"gen": int(current_gen), "route": "llm_abstract", "reason": str(vr.get("reason", "rejected"))}
                rejected.append(rec_rej)
                state.rejection_log.append(rec_rej)

    return {
        "gen": int(current_gen),
        "promoted": promoted,
        "rejected": rejected,
        "proposer_errors": proposer_errors,
        "active_tools": state.active_tool_names(),
        "active_tool_cards": state.active_tool_cards(),
    }


def generate_generation_azr_tasks(
    solved_train_codes: Sequence[str],
    *,
    seed: int,
    gen: int,
    holdout_fingerprints: set[str] | frozenset[str],
    seen_azr_fingerprints: set[str],
    num_tasks: int = 2,
    executor: ToolExecutionProtocol | None = None,
) -> list[ArenaTask]:
    """Generate `num_tasks` verified AZR tasks per generation via `rsi/azr_task_proposer.py` with `Overlap == 0`."""
    rng = random.Random(int(seed) * 1009 + int(gen) * 97 + 17)
    seeds = [c for c in solved_train_codes if c and c.strip()]
    if not seeds:
        # Minimal domain-agnostic fallback pure arithmetic seed if no train code solved yet
        seeds = [
            "def rule(x):\n    return x * 3 + 2\n",
            "def rule(x):\n    return sum(x) if isinstance(x, list) else x + 1\n",
        ]
    # Shuffle seed order per generation so each generation explores fresh rules
    rng.shuffle(seeds)
    cands = propose_azr_tasks_from_programs(
        seeds,
        executor=executor,
        rng=rng,
        max_tasks=max(8, int(num_tasks) * 4),
        holdout_fingerprints=holdout_fingerprints,
        include_ast_mutations=True,
        timeout_sec=2.0,
    )
    chosen: list[ArenaTask] = []
    for t in cands:
        fp = t.view.train_fingerprint
        if fp in holdout_fingerprints or fp in seen_azr_fingerprints:
            continue
        seen_azr_fingerprints.add(fp)
        chosen.append(t)
        if len(chosen) >= int(num_tasks):
            break
    return chosen


def _canonical_state_payload(state: ToolEvolutionState) -> dict[str, Any]:
    return {
        "generation": int(state.generation),
        "seed_concept_code": state.seed_concept_code,
        "concept_lib_code": state.concept_lib_code,
        "seed_fn_names": list(state.seed_fn_names),
        "tools": {k: asdict(v) for k, v in state.tools.items()},
        "promotion_log": list(state.promotion_log),
        "pruning_log": list(state.pruning_log),
        "rejection_log": list(state.rejection_log),
    }


def save_tool_evolution_checkpoint(state: ToolEvolutionState, path: str | Path) -> str:
    """Persist `ToolEvolutionState` strictly as JSON + SHA-256 (ZERO `pickle`)."""
    payload = _canonical_state_payload(state)
    canon_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(canon_bytes).hexdigest()
    wrapper = {"format": "neuro_rsi_repl_tool_ckpt_v1", "sha256": digest, "payload": payload}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(wrapper, indent=2, ensure_ascii=False), encoding="utf-8")
    return digest


def load_tool_evolution_checkpoint(path: str | Path) -> tuple[ToolEvolutionState, str]:
    """Load and SHA-256-verify a zero-`pickle` `ToolEvolutionState` checkpoint."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = raw["payload"]
    expected = str(raw["sha256"])
    canon_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    actual = hashlib.sha256(canon_bytes).hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected={expected}, actual={actual}")
    tools = {k: ToolMeta(**v) for k, v in (payload.get("tools") or {}).items()}
    st = ToolEvolutionState(
        generation=int(payload["generation"]),
        seed_concept_code=str(payload["seed_concept_code"]),
        concept_lib_code=str(payload["concept_lib_code"]),
        seed_fn_names=list(payload["seed_fn_names"]),
        tools=tools,
        promotion_log=list(payload.get("promotion_log") or []),
        pruning_log=list(payload.get("pruning_log") or []),
        rejection_log=list(payload.get("rejection_log") or []),
    )
    return st, actual


def verify_checkpoint_exact(state: ToolEvolutionState, path: str | Path) -> tuple[bool, str]:
    """Save, reload, and prove bit-exact roundtrip (`CkptExact == True`)."""
    saved_sha = save_tool_evolution_checkpoint(state, path)
    loaded, loaded_sha = load_tool_evolution_checkpoint(path)
    exact = (saved_sha == loaded_sha) and (_canonical_state_payload(state) == _canonical_state_payload(loaded))
    return exact, saved_sha
