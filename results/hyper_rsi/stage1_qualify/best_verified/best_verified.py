"""M_0_FAIR_MI_REFL: Multi-Island Stochastic Reflexion baseline + 9-point ORACLE_TUNED_GRID."""

import copy
import json
import random
import re
from typing import Any, Dict, List, Tuple

ORACLE_TUNED_GRID: List[Dict[str, Any]] = [
    {"temperature": temp, "stagnation_limit": stag, "max_islands": 3}
    for temp in (0.0, 0.2, 0.4)
    for stag in (1, 2, 3)
]


def _extract_python_code(text: str) -> str:
    pattern = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def _build_reflexion_prompt(
    task_view: Dict[str, Any],
    island_idx: int,
    reflections: List[str],
) -> str:
    prompt_text = str(task_view.get("prompt", ""))
    entry_point = str(task_view.get("entry_point", ""))
    io_mode = str(task_view.get("io_mode", "standalone_func"))
    public_tests = task_view.get("public_tests", [])
    tests_preview = json.dumps(public_tests[:4], ensure_ascii=False)
    sections = [
        f"Solve the Python coding task (island={island_idx}).",
        f"Mode: {io_mode}",
        f"Entry point: {entry_point}",
        f"Problem:\n{prompt_text}",
        f"Public tests: {tests_preview}",
    ]
    if reflections:
        joined = "\n".join(f"- {item}" for item in reflections[-3:])
        sections.append(f"Reflexion trace from prior attempts on this island:\n{joined}")
    sections.append("Return complete Python code inside a ```python fenced block.")
    return "\n\n".join(sections)


def _island_temperature(base_temp: float, seed: int, island_idx: int) -> float:
    if island_idx == 0:
        return max(0.0, min(0.8, float(base_temp)))
    rng = random.Random(seed + island_idx * 31)
    delta = rng.uniform(-0.15, 0.25)
    return round(max(0.0, min(0.8, float(base_temp) + delta)), 4)


def init_state(meta_config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = meta_config if isinstance(meta_config, dict) else {}
    return {
        "temperature": float(cfg.get("temperature", 0.2)),
        "stagnation_limit": max(1, int(cfg.get("stagnation_limit", 2))),
        "max_islands": max(1, int(cfg.get("max_islands", 3))),
        "max_attempts": max(1, int(cfg.get("max_attempts", 6))),
        "seed": int(cfg.get("seed", 101)),
        "episodes_seen": 0,
        "total_restarts": 0,
    }


def solve_task(
    task_view: Dict[str, Any],
    agent_state: Dict[str, Any],
    primitives: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    state = copy.deepcopy(agent_state)
    state_reads = 1
    state_writes = 0

    base_temp = float(state.get("temperature", 0.2))
    stagnation_limit = max(1, int(state.get("stagnation_limit", 2)))
    max_islands = max(1, int(state.get("max_islands", 3)))
    max_attempts = max(1, int(state.get("max_attempts", 6)))
    seed = int(state.get("seed", 101))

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

    island_idx = 0
    island_best_passed = -1
    stagnation_count = 0
    reflections: List[str] = []

    for attempt in range(max_attempts):
        temp = _island_temperature(base_temp, seed, island_idx)
        prompt = _build_reflexion_prompt(task_view, island_idx, reflections)
        try:
            llm_res = primitives.llm_call(prompt, {"temperature": temp})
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
        timed_out = bool(eval_res.get("timed_out", False))

        if passed_count > best_passed:
            best_passed = passed_count
            best_code = candidate_code
            if attempt > 0:
                refutation_fixes += 1

        if bool(eval_res.get("passed", False)):
            stop_reason = "public_all_passed"
            break

        if passed_count > island_best_passed:
            island_best_passed = passed_count
            stagnation_count = 0
        else:
            stagnation_count += 1

        if (stagnation_count >= stagnation_limit or timed_out) and (
            island_idx + 1 < max_islands
        ):
            restarts += 1
            island_idx += 1
            island_best_passed = -1
            stagnation_count = 0
            reflections = []
        else:
            err_type = eval_res.get("error_type")
            err_line = eval_res.get("error_line")
            stderr_tail = str(eval_res.get("stderr_tail", ""))[:240]
            reflections.append(
                f"error_type={err_type}, error_line={err_line}, detail={stderr_tail}"
            )

    state["episodes_seen"] = int(state.get("episodes_seen", 0)) + 1
    state["total_restarts"] = int(state.get("total_restarts", 0)) + restarts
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
    updated_meta["last_ledger_count"] = len(eval_ledger_view)
    updated_meta["last_history_count"] = len(meta_history)
    meta_telemetry = {
        "outer_llm_calls": 0,
        "candidate_evals": 0,
        "sandbox_probes": 0,
        "ast_diff_nodes": 0,
        "control_flow_novelty": 0,
        "temporary_regression": False,
        "wall_ms": 0.0,
        "decision_reason": "fixed_baseline_no_self_modify",
    }
    return current_code, updated_meta, meta_telemetry
