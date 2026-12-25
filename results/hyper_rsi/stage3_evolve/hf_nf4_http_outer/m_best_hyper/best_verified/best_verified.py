"""Improved hyper_agent.py preserving init_state, solve_task, improve_self."""

import ast
import copy
import hashlib
import json
import re
from typing import Any, Dict, List, Tuple

_ALLOWED_IMPORTS = frozenset(
    {
        "ast",
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "difflib",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "json",
        "math",
        "random",
        "re",
        "statistics",
        "typing",
    }
)

_FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "memoryview",
        "type",
        "super",
    }
)

_FORBIDDEN_ATTRS = frozenset({"format", "format_map"})

_REQUIRED_ENTRYPOINTS: Dict[str, int] = {
    "init_state": 1,
    "solve_task": 3,
    "improve_self": 5,
}

_SCRIPT_IO_MODES = frozenset({"stdin_stdout", "stdio", "cli", "script"})


def _is_dunder(name: str) -> bool:
    marker = chr(95) * 2
    return len(name) >= 4 and name.startswith(marker) and name.endswith(marker)


def _top_level_symbols(tree: ast.AST) -> Tuple[List[str], int]:
    symbols: List[str] = []
    def_count = 0
    if isinstance(tree, ast.Module):
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.append(stmt.name)
                def_count += 1
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        symbols.append(target.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                symbols.append(stmt.target.id)
    return symbols, def_count


def _score_candidate_code(
    code: str,
    required_symbols: Tuple[str, ...],
) -> Tuple[int, int, int, int]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return (0, 0, 0, len(code))

    symbols, def_count = _top_level_symbols(tree)
    symbol_set = set(symbols)
    matched = sum(1 for sym in required_symbols if sym in symbol_set)
    all_matched = 1 if (required_symbols and matched == len(required_symbols)) else 0
    has_defs = 1 if def_count > 0 else 0
    return (1 + all_matched * 10, matched, has_defs, len(code))


def _extract_python_code(
    text: str,
    required_symbols: Tuple[str, ...] = (),
) -> str:
    if not text:
        return ""

    fence = chr(96) * 3
    candidates: List[str] = []
    seen: set = set()

    def _add(snippet: str) -> None:
        cleaned = snippet.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    open_pattern = re.compile(
        r"(?m)^[ \t]*" + fence + r"(?:python|py)?[ \t]*\r?\n",
        re.IGNORECASE,
    )
    close_pattern = re.compile(r"(?m)^[ \t]*" + fence + r"[ \t]*\r?$")

    open_match = open_pattern.search(text)
    if open_match is not None:
        close_matches = list(close_pattern.finditer(text, open_match.end()))
        if close_matches:
            _add(text[open_match.end() : close_matches[-1].start()])

    block_pattern = re.compile(
        r"(?m)^[ \t]*"
        + fence
        + r"(?:python|py)?[ \t]*\r?\n(.*?)\r?\n^[ \t]*"
        + fence
        + r"[ \t]*\r?$",
        re.DOTALL | re.IGNORECASE,
    )
    for block in block_pattern.findall(text):
        _add(block)

    legacy_pattern = re.compile(
        fence + r"(?:python|py)?\s*\n(.*?)" + fence,
        re.DOTALL | re.IGNORECASE,
    )
    for block in legacy_pattern.findall(text):
        _add(block)

    if not candidates:
        stripped = text.strip()
        _add(stripped)
        code_start = re.search(
            r"(?m)^(?:from\s+\w+|import\s+\w+|def\s+\w+|async\s+def\s+\w+|class\s+\w+|@\w+)",
            stripped,
        )
        if code_start is not None and code_start.start() > 0:
            _add(stripped[code_start.start() :])

    best_code = ""
    best_score: Tuple[int, int, int, int, int] = (-1, -1, -1, -1, -1)
    for idx, cand in enumerate(candidates):
        s_valid, s_match, s_defs, s_len = _score_candidate_code(cand, required_symbols)
        score = (s_valid, s_match, s_defs, s_len, idx)
        if score > best_score:
            best_score = score
            best_code = cand

    return best_code if best_code else text.strip()


def _check_ast_safety(source_code: str) -> List[str]:
    violations: List[str] = []
    if not source_code.strip():
        return ["empty_source"]

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return [f"syntax_error: line={exc.lineno}, msg={exc.msg}"]

    found_entrypoints: Dict[str, int] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in _REQUIRED_ENTRYPOINTS:
            arity = len(stmt.args.posonlyargs) + len(stmt.args.args)
            found_entrypoints[stmt.name] = arity

    for req_name, req_arity in _REQUIRED_ENTRYPOINTS.items():
        if req_name not in found_entrypoints:
            violations.append(f"missing_entrypoint:{req_name}")
        elif found_entrypoints[req_name] != req_arity:
            violations.append(
                f"wrong_arity:{req_name}(got={found_entrypoints[req_name]},want={req_arity})"
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    violations.append(f"disallowed_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                violations.append("relative_or_empty_import")
            else:
                root = node.module.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    violations.append(f"disallowed_import_from:{node.module}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_name:{node.id}")
            elif _is_dunder(node.id):
                violations.append(f"dunder_name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                violations.append(f"forbidden_attr:{node.attr}")
            elif _is_dunder(node.attr):
                violations.append(f"dunder_attr:{node.attr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_def:{node.name}")
            elif _is_dunder(node.name):
                violations.append(f"dunder_def:{node.name}")
        elif isinstance(node, ast.arg):
            if node.arg in _FORBIDDEN_NAMES:
                violations.append(f"forbidden_arg:{node.arg}")
            elif _is_dunder(node.arg):
                violations.append(f"dunder_arg:{node.arg}")

    # Preserve order while deduplicating
    unique: List[str] = []
    seen: set = set()
    for item in violations:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _diagnose_code_issues(
    code: str,
    entry_point: str,
    io_mode: str,
) -> Tuple[bool, str, List[str], bool]:
    if not code.strip():
        return False, "Empty code response.", ["empty_code"], False

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line_no = exc.lineno if exc.lineno is not None else 0
        lines = code.splitlines()
        bad_line = lines[line_no - 1].strip() if 1 <= line_no <= len(lines) else ""
        msg = f"SyntaxError at line {line_no}: {exc.msg}"
        if bad_line:
            msg += f" | offending line: {bad_line[:160]}"
        return False, msg, ["syntax_error"], False

    warnings: List[str] = []
    symbols, _ = _top_level_symbols(tree)
    expect_entry = bool(entry_point) and (io_mode.lower() not in _SCRIPT_IO_MODES)
    has_entry = (entry_point in symbols) if expect_entry else True
    if expect_entry and not has_entry:
        warnings.append(
            f"Expected top-level symbol '{entry_point}' was not found."
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                has_exit = any(
                    isinstance(child, (ast.Break, ast.Return, ast.Raise, ast.Yield))
                    for child in ast.walk(node)
                )
                if not has_exit:
                    warnings.append(
                        "Found 'while True' loop without break/return/raise/yield (possible infinite loop)."
                    )
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                warnings.append("Found bare 'except: pass' which may hide runtime errors.")

    if expect_entry and has_entry and io_mode.lower() == "standalone_func":
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == entry_point:
                has_value_flow = any(
                    isinstance(child, (ast.Return, ast.Yield, ast.YieldFrom, ast.Raise))
                    for child in ast.walk(stmt)
                )
                if not has_value_flow:
                    warnings.append(
                        f"Function '{entry_point}' has no return/yield/raise statement."
                    )

    return True, "", warnings, has_entry


def _format_public_tests(
    public_tests: Any,
    max_items: int = 8,
    max_chars: int = 2500,
) -> str:
    if not isinstance(public_tests, list) or not public_tests:
        return "[]"
    selected = public_tests[:max_items]
    try:
        rendered = json.dumps(selected, ensure_ascii=False)
    except Exception:
        rendered = str(selected)
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars] + "... (truncated)"
    return rendered


def _targeted_error_hint(err_type: str, timed_out: bool) -> str:
    if timed_out or err_type == "TimeoutError":
        return (
            "Optimize algorithmic time complexity (avoid nested quadratic scans or "
            "exponential recursion) and ensure every loop terminates."
        )
    hints = {
        "SyntaxError": "Fix invalid Python syntax, missing colons/brackets, or stray prose.",
        "IndentationError": "Fix inconsistent indentation using 4 spaces per level.",
        "NameError": "Ensure all variables, helpers, and stdlib imports are defined before use.",
        "UnboundLocalError": "Initialize local variables along all branches before reading them.",
        "TypeError": "Verify parameter count, argument types, None handling, and return type.",
        "IndexError": "Guard indexing against empty sequences and off-by-one boundaries.",
        "KeyError": "Use .get() or membership checks before dictionary lookups.",
        "ValueError": "Validate inputs and edge values before parsing, min/max, or unpacking.",
        "ZeroDivisionError": "Handle zero denominators explicitly before dividing.",
        "RecursionError": "Convert deep recursion to an iterative algorithm or add memoization and base cases.",
        "AssertionError": (
            "Trace the failing input step-by-step. Check edge cases: empty/single inputs, "
            "duplicates, negative values, tie-breaking, ordering, mutation, and off-by-one bounds."
        ),
    }
    return hints.get(err_type, "Re-read the problem specification carefully and fix the root cause.")


def _format_eval_feedback(
    eval_res: Dict[str, Any],
    prev_code: str,
    warnings_list: List[str],
    restart_mode: bool,
    total_hint: int,
) -> str:
    err_type = str(eval_res.get("error_type") or "")
    err_line = eval_res.get("error_line")
    timed_out = bool(eval_res.get("timed_out", False) or eval_res.get("timeout", False))
    passed_count = int(eval_res.get("passed_count", 0))
    total_count = int(
        eval_res.get("total_count", eval_res.get("total_tests", total_hint))
    )

    stderr_raw = str(eval_res.get("stderr_tail", "") or "")
    stderr_tail = stderr_raw[-800:] if len(stderr_raw) > 800 else stderr_raw
    msg_extra = str(eval_res.get("error_message", eval_res.get("message", "")) or "")[:400]
    failed_tests = eval_res.get("failed_tests", eval_res.get("failures"))

    parts = [f"Tests passed: {passed_count}/{total_count}" if total_count > 0 else f"Tests passed: {passed_count}"]
    if timed_out:
        parts.append("Status: TIMEOUT")
    if err_type:
        parts.append(f"error_type={err_type}")
    if err_line is not None:
        parts.append(f"error_line={err_line}")
    if msg_extra:
        parts.append(f"message={msg_extra}")
    if stderr_tail:
        parts.append(f"stderr_tail:\n{stderr_tail}")
    if failed_tests:
        try:
            ft_text = json.dumps(failed_tests[:3], ensure_ascii=False)
        except Exception:
            ft_text = str(failed_tests)
        parts.append(f"failing_cases: {ft_text[:600]}")
    if warnings_list:
        parts.append("Static checks:\n- " + "\n- ".join(warnings_list[:4]))

    hint = _targeted_error_hint(err_type, timed_out)
    parts.append(f"Diagnosis hint: {hint}")

    fence = chr(96) * 3
    if prev_code:
        clipped_prev = prev_code[:4000]
        if restart_mode:
            parts.append(
                "Previous approach got stuck or repeated a failure. "
                "Discard it and implement a fresh, simpler, rock-solid algorithm from scratch."
            )
            parts.append(f"Previous failing attempt (do not copy verbatim):\n{fence}python\n{clipped_prev}\n{fence}")
        else:
            parts.append(f"Previous attempt to fix:\n{fence}python\n{clipped_prev}\n{fence}")

    return "\n".join(parts)


def _build_task_prompt(
    task_view: Dict[str, Any],
    feedback: str,
    restart_mode: bool,
    error_counts: Dict[str, int],
) -> str:
    prompt_text = str(task_view.get("prompt", ""))
    entry_point = str(task_view.get("entry_point", ""))
    io_mode = str(task_view.get("io_mode", "standalone_func"))
    public_tests = task_view.get("public_tests", [])
    tests_preview = _format_public_tests(public_tests)
    fence = chr(96) * 3

    guidelines = [
        "- Implement the exact required signature and entry point without renaming it.",
        "- Do not include top-level example calls, assertions, or test runners.",
        "- Handle edge cases cleanly: empty/single inputs, duplicates, negatives, zero, ties, and boundary indices.",
        "- Prefer clean, deterministic, time- and space-efficient algorithms using standard Python.",
    ]
    if io_mode.lower() in _SCRIPT_IO_MODES:
        guidelines.append("- Read input from stdin and print the exact required output to stdout.")
    else:
        guidelines.append("- Return the exact expected value/type without mutating caller inputs unnecessarily.")

    if error_counts.get("TimeoutError", 0) >= 2:
        guidelines.append("- Note: avoid slow brute-force loops; ensure strong worst-case complexity.")

    parts = [
        "Solve the following Python coding task accurately and completely.",
        f"Mode: {io_mode}",
        f"Entry point: {entry_point}",
        f"Problem:\n{prompt_text}",
        f"Public tests:\n{tests_preview}",
        "Requirements:\n" + "\n".join(guidelines),
    ]
    if feedback:
        header = "Restart feedback:" if restart_mode else "Previous attempt feedback:"
        parts.append(f"{header}\n{feedback}")
    parts.append(
        f"Return only the complete, valid Python solution inside a single {fence}python fenced block."
    )
    return "\n\n".join(parts)


def _count_ast_stats(source_code: str) -> Tuple[int, int]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return 0, 0
    total_nodes = 0
    cf_nodes = 0
    for node in ast.walk(tree):
        total_nodes += 1
        if isinstance(
            node,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.IfExp),
        ):
            cf_nodes += 1
    return total_nodes, cf_nodes


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _summarize_ledger(eval_ledger_view: List[Dict[str, Any]], limit: int = 5) -> str:
    if not eval_ledger_view:
        return "none"
    lines: List[str] = []
    for entry in eval_ledger_view[-limit:]:
        eid = str(entry.get("entry_id", "none"))
        pr = float(entry.get("pass_rate", 0.0))
        tr = float(entry.get("trunc_rate", 0.0))
        to = int(entry.get("timeouts", 0))
        lines.append(f"entry_id={eid}, pass_rate={pr:.4f}, trunc_rate={tr:.4f}, timeouts={to}")
    return "\n".join(lines)


def _summarize_meta_history(meta_history: List[Dict[str, Any]], limit: int = 5) -> str:
    if not meta_history:
        return "none"
    lines: List[str] = []
    for rec in meta_history[-limit:]:
        sb = rec.get("score_before", 0.0)
        sa = rec.get("score_after", 0.0)
        fs = str(rec.get("failure_summary", "none"))[:200]
        lines.append(f"score_before={sb}, score_after={sa}, failure_summary={fs}")
    return "\n".join(lines)


def _build_outer_prompt(
    current_code: str,
    meta_history: List[Dict[str, Any]],
    eval_ledger_view: List[Dict[str, Any]],
    repair_note: str = "",
) -> str:
    fence = chr(96) * 3
    ledger_summary = _summarize_ledger(eval_ledger_view)
    hist_summary = _summarize_meta_history(meta_history)
    parts = [
        "Propose an improved Python hyper_agent.py preserving init_state, solve_task, improve_self.",
        (
            "ASTSafetyBoundary constraints (strictly enforced):\n"
            "- Required top-level entrypoints and arities: "
            "init_state(meta_config), solve_task(task_view, agent_state, primitives), "
            "improve_self(current_code, meta_history, eval_ledger_view, meta_state, primitives).\n"
            "- Allowed stdlib imports only: ast, bisect, collections, copy, dataclasses, difflib, "
            "functools, hashlib, heapq, itertools, json, math, random, re, statistics, typing.\n"
            "- Forbidden calls/names: eval, exec, compile, open, input, breakpoint, globals, locals, "
            "vars, dir, getattr, setattr, delattr, hasattr, memoryview, type, super.\n"
            "- Forbidden attributes/names: all dunder names/attributes (e.g., __name__, __class__, __import__) "
            "and .format() / .format_map() (use f-strings instead).\n"
            f"- Output the complete module inside a single {fence}python ... {fence} block."
        ),
        (
            "Goals:\n"
            "- Improve pass_rate while keeping trunc_rate near 0 and timeouts at 0.\n"
            "- Keep solve_task budget-aware, robust to syntax/runtime/logic errors, and resilient on edge cases.\n"
            "- Keep improve_self safe with static AST validation before accepting proposed code."
        ),
        f"Recent eval ledger entries:\n{ledger_summary}",
        f"Recent meta_history:\n{hist_summary}",
    ]
    if repair_note:
        parts.append(f"IMPORTANT - fix these AST safety violations from previous draft:\n{repair_note}")
    parts.append(f"Current agent source:\n{fence}python\n{current_code}\n{fence}")
    return "\n\n".join(parts)


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = meta_config if isinstance(meta_config, dict) else {}
    return {
        "seed": int(cfg.get("seed", 101)),
        "temperature": float(cfg.get("temperature", 0.2)),
        "max_attempts": int(cfg.get("max_attempts", 3)),
        "episodes_seen": 0,
        "last_stop_reason": "",
        "error_counts": {},
    }


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state) if isinstance(agent_state, dict) else {}
    state_reads = 1
    state_writes = 0

    base_temp = float(state.get("temperature", 0.2))
    max_attempts = max(1, int(state.get("max_attempts", 3)))
    entry_point = str(task_view.get("entry_point", ""))
    io_mode = str(task_view.get("io_mode", "standalone_func"))
    public_tests = task_view.get("public_tests", [])
    total_hint = len(public_tests) if isinstance(public_tests, list) else 0
    error_counts = state.get("error_counts", {})
    if not isinstance(error_counts, dict):
        error_counts = {}

    llm_calls = 0
    output_tokens = 0
    eval_public_calls = 0
    sandbox_run_calls = 0
    restarts = 0
    refutation_fixes = 0
    wall_ms = 0.0
    stop_reason = "max_attempts_reached"

    best_code = ""
    best_passed_bool = 0
    best_passed_count = -1
    best_rank: Tuple[int, int, int, int, int, int, int] = (-1, -1, -1, -1, -1, -1, -1)

    feedback = ""
    restart_mode = False
    seen_code_hashes: set = set()
    seen_error_sigs: set = set()
    last_error_type = ""
    required_syms = (entry_point,) if (entry_point and io_mode.lower() not in _SCRIPT_IO_MODES) else ()

    for attempt in range(max_attempts):
        if attempt == 0:
            attempt_temp = max(0.0, min(base_temp, 0.25))
        elif restart_mode:
            attempt_temp = min(0.75, max(0.4, base_temp + 0.35))
        else:
            attempt_temp = max(0.0, min(base_temp * 0.6, 0.2))

        prompt = _build_task_prompt(task_view, feedback, restart_mode, error_counts)
        try:
            llm_res = primitives.llm_call(prompt, {"temperature": attempt_temp})
        except Exception:
            stop_reason = "budget_or_runtime_stop"
            break

        llm_calls += 1
        output_tokens += int(llm_res.get("output_tokens", 0))
        wall_ms += float(llm_res.get("wall_ms", 0.0))

        candidate_code = _extract_python_code(
            str(llm_res.get("text", "")),
            required_symbols=required_syms,
        )
        code_hash = _hash_text(candidate_code)
        repeated_code = code_hash in seen_code_hashes
        seen_code_hashes.add(code_hash)

        valid_ast, syntax_msg, warnings_list, has_entry = _diagnose_code_issues(
            candidate_code, entry_point, io_mode
        )

        if not valid_ast:
            cand_rank = (0, 0, 0, 0, 1, -len(warnings_list), -len(candidate_code))
            if cand_rank > best_rank:
                best_rank = cand_rank
                best_code = candidate_code
                best_passed_count = max(best_passed_count, 0)
            last_error_type = "SyntaxError"
            restart_mode = repeated_code
            if restart_mode and attempt + 1 < max_attempts:
                restarts += 1
            feedback = _format_eval_feedback(
                {"passed_count": 0, "error_type": "SyntaxError", "stderr_tail": syntax_msg},
                candidate_code,
                warnings_list,
                restart_mode,
                total_hint,
            )
            continue

        try:
            eval_res = primitives.eval_public(candidate_code, task_view)
        except Exception:
            if best_rank[0] < 0:
                best_code = candidate_code
            stop_reason = "budget_or_runtime_stop"
            break

        eval_public_calls += 1
        wall_ms += float(eval_res.get("wall_ms", 0.0))

        passed = bool(eval_res.get("passed", False))
        passed_int = 1 if passed else 0
        passed_count = int(eval_res.get("passed_count", 0))
        timed_out = bool(eval_res.get("timed_out", False) or eval_res.get("timeout", False))
        err_type = str(eval_res.get("error_type") or ("TimeoutError" if timed_out else ""))

        cand_rank = (
            passed_int,
            passed_count,
            1 if valid_ast else 0,
            1 if has_entry else 0,
            0 if timed_out else 1,
            -len(warnings_list),
            -len(candidate_code),
        )
        improved_tests = (passed_int > best_passed_bool) or (
            passed_int == best_passed_bool and passed_count > best_passed_count
        )
        if cand_rank > best_rank:
            best_rank = cand_rank
            best_code = candidate_code
            if improved_tests:
                if attempt > 0 and best_passed_count >= 0:
                    refutation_fixes += 1
                best_passed_bool = passed_int
                best_passed_count = passed_count

        if passed:
            critical_warnings = [
                w for w in warnings_list if ("infinite loop" in w or "no return" in w)
            ]
            if not critical_warnings or attempt + 1 >= max_attempts:
                stop_reason = "public_all_passed"
                break
            restart_mode = False
            feedback = _format_eval_feedback(
                eval_res,
                candidate_code,
                critical_warnings,
                False,
                total_hint,
            )
            continue

        last_error_type = err_type or "AssertionError"
        err_sig = f"{err_type}|{eval_res.get('error_line')}|{passed_count}|{str(eval_res.get('stderr_tail', ''))[-120:]}"
        stagnated = repeated_code or (err_sig in seen_error_sigs)
        seen_error_sigs.add(err_sig)

        restart_mode = stagnated
        if restart_mode and attempt + 1 < max_attempts:
            restarts += 1

        feedback = _format_eval_feedback(
            eval_res,
            candidate_code,
            warnings_list,
            restart_mode,
            total_hint,
        )

    if best_passed_bool == 0 and last_error_type:
        error_counts[last_error_type] = int(error_counts.get(last_error_type, 0)) + 1
        if len(error_counts) > 20:
            oldest_key = next(iter(error_counts))
            del error_counts[oldest_key]
        state["error_counts"] = error_counts

    state["episodes_seen"] = int(state.get("episodes_seen", 0)) + 1
    state["last_stop_reason"] = stop_reason
    state_writes += 1

    telemetry = {
        "llm_calls": llm_calls,
        "output_tokens": output_tokens,
        "eval_public_calls": eval_public_calls,
        "sandbox_run_calls": sandbox_run_calls,
        "state_reads": state_reads,
        "state_writes": state_writes,
        "restarts": restarts,
        "refutation_fixes": refutation_fixes,
        "wall_ms": float(wall_ms),
        "stop_reason": stop_reason,
    }
    return best_code, state, telemetry


def improve_self(
    current_code: str,
    meta_history: List[Dict[str, Any]],
    eval_ledger_view: List[Dict[str, Any]],
    meta_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    updated_meta = copy.deepcopy(meta_state) if isinstance(meta_state, dict) else {}

    latest_ledger = eval_ledger_view[-1] if eval_ledger_view else {}
    prev_pass_rate = float(latest_ledger.get("pass_rate", 0.0))
    prev_entry_id = str(latest_ledger.get("entry_id", "none"))

    outer_temp = float(updated_meta.get("outer_temperature", 0.2))
    outer_llm_calls = 0
    candidate_evals = 0
    sandbox_probes = 0
    wall_ms = 0.0
    temporary_regression = False
    decision_reason = "proposed_without_eval"
    proposed_code = current_code
    req_symbols = ("init_state", "solve_task", "improve_self")

    outer_prompt = _build_outer_prompt(current_code, meta_history, eval_ledger_view)
    outer_res = primitives.outer_llm_call(outer_prompt, {"temperature": outer_temp})
    outer_llm_calls += 1
    wall_ms += float(outer_res.get("wall_ms", 0.0))

    extracted = _extract_python_code(
        str(outer_res.get("text", "")),
        required_symbols=req_symbols,
    )
    violations = _check_ast_safety(extracted) if extracted else ["empty_extraction"]

    if violations:
        repair_note = "\n".join(f"- {v}" for v in violations[:10])
        repair_prompt = _build_outer_prompt(
            extracted if extracted else current_code,
            meta_history,
            eval_ledger_view,
            repair_note=repair_note,
        )
        try:
            repair_res = primitives.outer_llm_call(
                repair_prompt,
                {"temperature": max(0.0, min(outer_temp, 0.15))},
            )
            outer_llm_calls += 1
            wall_ms += float(repair_res.get("wall_ms", 0.0))
            repaired = _extract_python_code(
                str(repair_res.get("text", "")),
                required_symbols=req_symbols,
            )
            repaired_violations = _check_ast_safety(repaired) if repaired else ["empty_extraction"]
            if not repaired_violations:
                extracted = repaired
                violations = []
        except Exception:
            pass

    if extracted and not violations:
        proposed_code = extracted
    elif extracted:
        proposed_code = extracted

    eval_split_view = updated_meta.get("eval_split_view")
    if isinstance(eval_split_view, dict):
        eval_res = primitives.eval_candidate_agent(proposed_code, eval_split_view)
        candidate_evals += 1
        cand_pass_rate = float(eval_res.get("pass_rate", 0.0))
        temporary_regression = bool(cand_pass_rate < prev_pass_rate)
        if not bool(eval_res.get("valid_ast", False)):
            decision_reason = "candidate_invalid_ast"
        elif temporary_regression:
            decision_reason = "temporary_regression_observed"
        else:
            decision_reason = "candidate_evaluated_accepted"
    elif violations:
        decision_reason = "candidate_invalid_ast"
        proposed_code = current_code

    base_nodes, base_cf = _count_ast_stats(current_code)
    cand_nodes, cand_cf = _count_ast_stats(proposed_code)
    ast_diff_nodes = abs(cand_nodes - base_nodes)
    control_flow_novelty = max(0, cand_cf - base_cf)

    updated_meta["generation"] = int(updated_meta.get("generation", 0)) + 1
    updated_meta["last_ledger_count"] = len(eval_ledger_view)
    updated_meta["last_history_count"] = len(meta_history)
    updated_meta["last_ledger_entry_id"] = prev_entry_id

    meta_telemetry = {
        "outer_llm_calls": outer_llm_calls,
        "candidate_evals": candidate_evals,
        "sandbox_probes": sandbox_probes,
        "ast_diff_nodes": int(ast_diff_nodes),
        "control_flow_novelty": int(control_flow_novelty),
        "temporary_regression": bool(temporary_regression),
        "wall_ms": float(wall_ms),
        "decision_reason": decision_reason,
    }
    return proposed_code, updated_meta, meta_telemetry