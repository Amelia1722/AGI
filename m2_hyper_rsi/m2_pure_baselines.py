"""Phase M2-v13: Fair Standard Baselines (`M_0_SIMPLE`, `M_0_FAIR`) on the 2-Function Pure ABI.

Both baselines execute on the EXACT SAME immutable minimal host (`m2_pure_host.py`)
and obey the exact same constitutional AST & contamination rules as evolved candidates:
- `M_0_SIMPLE_CODE`: Standard deterministic Reflexion (temperature=0.0, stop immediately on 100% public pass).
- `M_0_FAIR_CODE`: Strong standard multi-island + stochastic Reflexion matching RFC §3.1 pseudocode
  (stop immediately on 100% public pass at any step; on stagnation >= 2 or timeout, alternate independent
  island restart and stochastic best-parent Reflexion at temperature=0.55 and reset stagnation = 0).
"""
from __future__ import annotations

M_0_SIMPLE_CODE = r'''"""Standard Deterministic Reflexion Baseline (2-function pure ABI)."""
from __future__ import annotations

import re


def init_meta_state(meta_cfg: dict) -> dict:
    return {"budget_llm": int(meta_cfg.get("budget_llm", 8))}


def _extract_code(raw: str) -> str:
    txt = str(raw or "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip() + "\n"
    m = re.search(r"```(?:python|py)?\s*\n(.*)", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return txt.strip() + "\n"


def _build_initial_prompt(task: dict) -> str:
    pub = "\n".join(list(task.get("public_asserts") or [])[:4])
    return (
        "Write a clean, correct, efficient Python 3 solution.\n"
        "Return ONLY a single ```python ... ``` code block.\n\n"
        f"Problem:\n{task.get('spec_text', '')}\n\n"
        f"Starter code:\n```python\n{task.get('starter_code', '')}\n```\n\n"
        f"Public tests:\n{pub}\n"
    )


def _format_failures(ev: dict) -> str:
    if not ev.get("ast_ok"):
        return f"Syntax/AST error: {ev.get('error', '')}"
    if ev.get("timed_out"):
        return "Execution timed out; use a more time-efficient algorithm."
    if ev.get("error"):
        return f"Runtime error: {ev.get('error', '')}"
    lines = []
    for tr in (ev.get("traces") or []):
        if not tr.get("ok"):
            lines.append(
                f"- Test `{tr.get('assert_src', '')}` failed: {tr.get('error_type', '')} {tr.get('error_msg', '')}"
            )
            if len(lines) >= 3:
                break
    return "\n".join(lines) if lines else "Failed public tests."


def _build_reflexion_prompt(task: dict, parent: dict) -> str:
    fb = _format_failures(parent)
    return (
        "Fix the Python 3 solution below so it passes all tests accurately and efficiently.\n"
        "Return ONLY a single ```python ... ``` code block.\n\n"
        f"Problem:\n{task.get('spec_text', '')}\n\n"
        f"Previous attempt:\n```python\n{parent.get('code', '')}\n```\n\n"
        f"Observed failure:\n{fb}\n"
    )


def _select_best(archive: list[dict]) -> dict:
    best = archive[0]
    best_k = (-1, -1.0, -1, -1, -10**9)
    for item in archive:
        k = (
            1 if item.get("ast_ok") else 0,
            float(item.get("pass_rate", 0.0)),
            1 if int(item.get("crashes", 0)) == 0 else 0,
            0 if item.get("timed_out") else 1,
            -int(item.get("ast_stmts", 999)),
        )
        if k > best_k:
            best_k = k
            best = item
    return best


def solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict:
    budget_llm = int(budget.get("budget_llm", 8))
    archive: list[dict] = []
    best_idx: int | None = None
    best_pr = -1.0

    for step in range(budget_llm):
        if step == 0 or best_idx is None:
            prompt = _build_initial_prompt(task)
        else:
            prompt = _build_reflexion_prompt(task, archive[best_idx])

        resp = tools.llm_call(prompt, temperature=0.0, stop_fence=True)
        if not resp.get("ok"):
            break
        cand_code = _extract_code(resp.get("text", ""))
        ev = tools.eval_public(cand_code, "")
        if ev.get("error") == "budget_eval_exceeded":
            break
        entry = {"code": cand_code, **ev}
        archive.append(entry)
        cur_idx = len(archive) - 1
        if ev.get("ast_ok") and float(ev.get("pass_rate", 0.0)) > best_pr:
            best_pr = float(ev.get("pass_rate", 0.0))
            best_idx = cur_idx
        elif best_idx is None:
            best_idx = cur_idx

        if ev.get("ast_ok") and float(ev.get("pass_rate", 0.0)) >= 100.0 and int(ev.get("crashes", 0)) == 0 and not ev.get("timed_out"):
            break

    chosen = _select_best(archive) if archive else {"code": ""}
    return {
        "code": str(chosen.get("code", "")),
        "prelude_extra": "",
        "meta_state": dict(meta_state),
        "trace_summary": {
            "strategy_tag": "m0_simple_reflexion",
            "used_sandbox_run": False,
            "used_meta_state": False,
            "n_candidates_tried": len(archive),
        },
    }
'''


M_0_FAIR_CODE = r'''"""Strong Standard Multi-Island + Stochastic Reflexion Baseline (2-function pure ABI)."""
from __future__ import annotations

import re


def init_meta_state(meta_cfg: dict) -> dict:
    return {"budget_llm": int(meta_cfg.get("budget_llm", 8))}


def _extract_code(raw: str) -> str:
    txt = str(raw or "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip() + "\n"
    m = re.search(r"```(?:python|py)?\s*\n(.*)", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return txt.strip() + "\n"


def _build_initial_prompt(task: dict) -> str:
    pub = "\n".join(list(task.get("public_asserts") or [])[:4])
    return (
        "Write a clean, correct, efficient Python 3 solution.\n"
        "Return ONLY a single ```python ... ``` code block.\n\n"
        f"Problem:\n{task.get('spec_text', '')}\n\n"
        f"Starter code:\n```python\n{task.get('starter_code', '')}\n```\n\n"
        f"Public tests:\n{pub}\n"
    )


def _format_failures(ev: dict) -> str:
    if not ev.get("ast_ok"):
        return f"Syntax/AST error: {ev.get('error', '')}"
    if ev.get("timed_out"):
        return "Execution timed out; use a more time-efficient algorithm."
    if ev.get("error"):
        return f"Runtime error: {ev.get('error', '')}"
    lines = []
    for tr in (ev.get("traces") or []):
        if not tr.get("ok"):
            lines.append(
                f"- Test `{tr.get('assert_src', '')}` failed: {tr.get('error_type', '')} {tr.get('error_msg', '')}"
            )
            if len(lines) >= 3:
                break
    return "\n".join(lines) if lines else "Failed public tests."


def _build_reflexion_prompt(task: dict, parent: dict) -> str:
    fb = _format_failures(parent)
    return (
        "Fix the Python 3 solution below so it passes all tests accurately and efficiently.\n"
        "Return ONLY a single ```python ... ``` code block.\n\n"
        f"Problem:\n{task.get('spec_text', '')}\n\n"
        f"Previous attempt:\n```python\n{parent.get('code', '')}\n```\n\n"
        f"Observed failure:\n{fb}\n"
    )


def _select_best(archive: list[dict]) -> dict:
    best = archive[0]
    best_k = (-1, -1.0, -1, -1, -10**9)
    for item in archive:
        k = (
            1 if item.get("ast_ok") else 0,
            float(item.get("pass_rate", 0.0)),
            1 if int(item.get("crashes", 0)) == 0 else 0,
            0 if item.get("timed_out") else 1,
            -int(item.get("ast_stmts", 999)),
        )
        if k > best_k:
            best_k = k
            best = item
    return best


def solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict:
    budget_llm = int(budget.get("budget_llm", 8))
    archive: list[dict] = []
    best_idx: int | None = None
    best_pr = -1.0
    stagnation = 0
    island_toggle = 0

    for step in range(budget_llm):
        if step == 0 or best_idx is None:
            prompt = _build_initial_prompt(task)
            temp = 0.0
        elif stagnation >= 2 or (archive and bool(archive[-1].get("timed_out"))):
            if island_toggle % 2 == 0:
                prompt = _build_initial_prompt(task)
            else:
                prompt = _build_reflexion_prompt(task, archive[best_idx])
            temp = 0.55
            island_toggle += 1
            stagnation = 0
        else:
            prompt = _build_reflexion_prompt(task, archive[best_idx])
            temp = 0.0

        resp = tools.llm_call(prompt, temperature=temp, stop_fence=True)
        if not resp.get("ok"):
            break
        cand_code = _extract_code(resp.get("text", ""))
        ev = tools.eval_public(cand_code, "")
        if ev.get("error") == "budget_eval_exceeded":
            break
        entry = {"code": cand_code, **ev}
        archive.append(entry)
        cur_idx = len(archive) - 1
        if ev.get("ast_ok") and float(ev.get("pass_rate", 0.0)) > best_pr:
            best_pr = float(ev.get("pass_rate", 0.0))
            best_idx = cur_idx
            stagnation = 0
        else:
            if best_idx is None:
                best_idx = cur_idx
            stagnation += 1

        if ev.get("ast_ok") and float(ev.get("pass_rate", 0.0)) >= 100.0 and int(ev.get("crashes", 0)) == 0 and not ev.get("timed_out"):
            break

    chosen = _select_best(archive) if archive else {"code": ""}
    return {
        "code": str(chosen.get("code", "")),
        "prelude_extra": "",
        "meta_state": dict(meta_state),
        "trace_summary": {
            "strategy_tag": "m0_fair_multi_island",
            "used_sandbox_run": False,
            "used_meta_state": False,
            "n_candidates_tried": len(archive),
        },
    }
'''
