"""M_0_SEED: Minimal 3-entrypoint seed agent (pure stdlib, passes ASTSafetyBoundary)."""

import ast
import copy
import json
import re
from typing import Any, Dict, List, Tuple


def _extract_python_code(text: str) -> str:
    fence = chr(96) * 3

    open_pattern = re.compile(
        r"(?m)^[ \t]*" + fence + r"(?:python|py)?[ \t]*\r?\n",
        re.IGNORECASE,
    )
    close_pattern = re.compile(r"(?m)^[ \t]*" + fence + r"[ \t]*\r?$")

    open_match = open_pattern.search(text)
    if open_match is not None:
        close_matches = list(close_pattern.finditer(text, open_match.end()))
        if close_matches:
            outer_span = text[open_match.end() : close_matches[-1].start()].strip()
            if outer_span:
                try:
                    ast.parse(outer_span)
                    return outer_span
                except SyntaxError:
                    pass

    block_pattern = re.compile(
        r"(?m)^[ \t]*" + fence + r"(?:python|py)?[ \t]*\r?\n(.*?)\r?\n^[ \t]*" + fence + r"[ \t]*\r?$",
        re.DOTALL | re.IGNORECASE,
    )
    blocks = block_pattern.findall(text)
    if blocks:
        for block in reversed(blocks):
            candidate = block.strip()
            if candidate:
                try:
                    ast.parse(candidate)
                    return candidate
                except SyntaxError:
                    pass
        return blocks[-1].strip()

    legacy_pattern = re.compile(
        fence + r"(?:python|py)?\s*\n(.*?)" + fence,
        re.DOTALL | re.IGNORECASE,
    )
    matches = legacy_pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def _build_task_prompt(task_view: Dict[str, Any], feedback: str) -> str:
    prompt_text = str(task_view.get("prompt", ""))
    entry_point = str(task_view.get("entry_point", ""))
    io_mode = str(task_view.get("io_mode", "standalone_func"))
    public_tests = task_view.get("public_tests", [])
    tests_preview = json.dumps(public_tests[:3], ensure_ascii=False)
    fence = chr(96) * 3
    parts = [
        "Solve the following Python coding task.",
        f"Mode: {io_mode}",
        f"Entry point: {entry_point}",
        f"Problem:\n{prompt_text}",
        f"Public tests sample: {tests_preview}",
    ]
    if feedback:
        parts.append(f"Previous attempt feedback:\n{feedback}")
    parts.append(f"Return valid Python code inside a {fence}python fenced block.")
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


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = meta_config if isinstance(meta_config, dict) else {}
    return {
        "seed": int(cfg.get("seed", 101)),
        "temperature": float(cfg.get("temperature", 0.2)),
        "max_attempts": int(cfg.get("max_attempts", 2)),
        "episodes_seen": 0,
        "last_stop_reason": "",
    }


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state)
    state_reads = 1
    state_writes = 0

    temperature = float(state.get("temperature", 0.2))
    max_attempts = max(1, int(state.get("max_attempts", 2)))

    llm_calls = 0
    output_tokens = 0
    eval_public_calls = 0
    sandbox_run_calls = 0
    restarts = 0
    refutation_fixes = 0
    wall_ms = 0.0
    stop_reason = "max_attempts_reached"

    best_code = ""
    best_passed = -1
    feedback = ""

    for attempt in range(max_attempts):
        prompt = _build_task_prompt(task_view, feedback)
        try:
            llm_res = primitives.llm_call(prompt, {"temperature": temperature})
        except Exception:
            stop_reason = "budget_or_runtime_stop"
            break

        llm_calls += 1
        output_tokens += int(llm_res.get("output_tokens", 0))
        wall_ms += float(llm_res.get("wall_ms", 0.0))

        candidate_code = _extract_python_code(str(llm_res.get("text", "")))
        if best_passed < 0:
            best_code = candidate_code

        try:
            eval_res = primitives.eval_public(candidate_code, task_view)
        except Exception:
            stop_reason = "budget_or_runtime_stop"
            break

        eval_public_calls += 1
        wall_ms += float(eval_res.get("wall_ms", 0.0))

        passed_count = int(eval_res.get("passed_count", 0))
        if passed_count > best_passed:
            best_passed = passed_count
            best_code = candidate_code
            if attempt > 0:
                refutation_fixes += 1

        if bool(eval_res.get("passed", False)):
            stop_reason = "public_all_passed"
            break

        err_type = eval_res.get("error_type")
        err_line = eval_res.get("error_line")
        stderr_tail = str(eval_res.get("stderr_tail", ""))[:300]
        feedback = f"error_type={err_type}, error_line={err_line}, detail={stderr_tail}"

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
    latest_hist = meta_history[-1] if meta_history else {}

    prev_pass_rate = float(latest_ledger.get("pass_rate", 0.0))
    prev_passed_count = int(latest_ledger.get("passed_count", 0))
    prev_total_count = int(latest_ledger.get("total_count", 0))
    prev_trunc_rate = float(latest_ledger.get("trunc_rate", 0.0))
    prev_timeouts = int(latest_ledger.get("timeouts", 0))
    prev_compute_units = float(latest_ledger.get("compute_units", 0.0))
    prev_is_best_verified = bool(latest_ledger.get("is_best_verified", False))
    prev_entry_id = str(latest_ledger.get("entry_id", "none"))

    score_before = latest_hist.get("score_before", 0.0)
    score_after = latest_hist.get("score_after", 0.0)
    failure_summary = str(latest_hist.get("failure_summary", "none"))

    fence = chr(96) * 3
    outer_prompt = (
        "Propose an improved Python hyper_agent.py preserving init_state, solve_task, improve_self.\n"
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
        "Runtime and PrimitivesABI contract:\n"
        "- primitives.llm_call(prompt, params=None) -> dict keys: "
        "text, finish_reason, truncated, prompt_tokens, output_tokens, wall_ms, cache_hit, billed_cu.\n"
        "- primitives.eval_public(candidate_code, task_view) -> dict keys: "
        "passed, passed_count, total_count, error_type, error_line, stderr_tail, wall_ms, timed_out.\n"
        "- primitives.sandbox_run(script, inputs=None, limits=None) -> dict keys: "
        "ok, stdout, stderr, exit_code, wall_ms, timed_out, peak_mem_mb.\n"
        "- primitives.outer_llm_call(prompt, params=None) -> dict keys: "
        "text, prompt_sha256, response_sha256, tool_call_count, eval_leak_clean, "
        "isolation_verified, output_tokens, wall_ms.\n"
        "- primitives.eval_candidate_agent(code, split_view) -> dict keys: "
        "valid_ast, ast_error, pass_rate, passed_count, total_count, trunc_rate, timeouts, "
        "ledger_entry_id, best_verified_updated, compute_units.\n"
        "- task_view keys: task_id, domain, prompt, entry_point, io_mode, public_tests, "
        "time_limit_ms, memory_limit_mb, metadata (optional: prelude_extra, test_imports).\n"
        "- agent_state lifecycle: initialized once per split via init_state(meta_config), "
        "passed to solve_task across tasks and returned updated; must be a JSON-serializable dict "
        "of UTF-8 encoded size <= 256 KiB.\n"
        "- solve_telemetry exact required keys: llm_calls (int), output_tokens (int), "
        "eval_public_calls (int), sandbox_run_calls (int), state_reads (int, count of reads from agent_state), "
        "state_writes (int, count of writes to agent_state), restarts (int), refutation_fixes (int), "
        "wall_ms (float), stop_reason (str).\n"
        "- meta_telemetry exact required keys: outer_llm_calls (int), candidate_evals (int), "
        "sandbox_probes (int), ast_diff_nodes (int), control_flow_novelty (int), "
        "temporary_regression (bool), wall_ms (float), decision_reason (str).\n"
        f"- Output the complete module inside a single {fence}python ... {fence} block.\n"
        f"Latest ledger summary: entry_id={prev_entry_id}, pass_rate={prev_pass_rate:.4f} "
        f"({prev_passed_count}/{prev_total_count}), trunc_rate={prev_trunc_rate:.4f}, "
        f"timeouts={prev_timeouts}, compute_units={prev_compute_units:.2f}, "
        f"is_best_verified={prev_is_best_verified}.\n"
        f"Latest meta_history: score_before={score_before}, score_after={score_after}, "
        f"failure_summary={failure_summary}.\n"
        f"Current agent source:\n{fence}python\n{current_code}\n{fence}"
    )

    outer_temp = float(updated_meta.get("outer_temperature", 0.2))
    outer_llm_calls = 0
    candidate_evals = 0
    sandbox_probes = 0
    wall_ms = 0.0
    temporary_regression = False
    decision_reason = "proposed_without_eval"
    proposed_code = current_code

    outer_res = primitives.outer_llm_call(outer_prompt, {"temperature": outer_temp})
    outer_llm_calls += 1
    wall_ms += float(outer_res.get("wall_ms", 0.0))

    extracted = _extract_python_code(str(outer_res.get("text", "")))
    if extracted:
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
