"""NEURO-RSI Phase R2 Stage R2-D — Thinking-Model Interactive REPL × Z3 Sketch CEGIS Engine (`rsi/r2d_repl_cegis_engine.py`).

Implements RFC_R2D_THINKING_REPL_Z3_CEGIS.md §1–§4:
- Post-`</think>` priority code extraction (`extract_code_after_think`) preventing scratchpad code
  fragments inside `<think>...</think>` from contaminating candidate synthesis.
- Domain-agnostic OS-isolated Python scientific experiment REPL (`execute_scientific_repl_probe`):
  * Receives visible `train_examples` ONLY (`EXAMPLES = [(inp_i, out_i), ...]`, `EvalLeak == 0`).
  * Runs under `ToolExecutionProtocol` (`timeout_sec=2.0`, `max_memory_mb=256`, `allow_network=False`)
    with `audit_rsi_candidate_ast` pre-audit.
  * Hard-truncates returned stdout to `<= 240` characters to physically block context contamination.
  * Direct-answer fallback: if Turn 1 emits `def solve(x):` (or a `HOLE_k` sketch) that passes Z3
    hole-filling + all visible `train_examples`, skips Turn 2 immediately.
- Air-gapped (`AirGapGuard`, `external_ai_calls_phase_b == 0`) Step 0 A/B comparison harness:
  * Arm A (No REPL): Thinking 4B parallel `N=4` -> Z3 hole-filling + visible Train filter.
  * Arm B (With REPL): Turn 1 scientific experiment probe (1 round, `stdout <= 240` chars) ->
    Turn 2 parallel `N=4` with observation -> Z3 hole-filling + visible Train filter.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO domain/benchmark vocabulary or task IDs.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.airgap_guard import get_active_airgap_guard
from rsi.constitution import ConstitutionalJudge, audit_rsi_candidate_ast
from rsi.r2b_bootstrap_engine import (
    BudgetContract,
    format_autodoc_concept_summary,
    normalize_concept_lib_import,
    trace_concept_lib_calls_isolated,
)
from rsi.task_protocol import ArenaTask, ExamplePair
from rsi.z3_sketch_synthesizer import (
    SketchSynthesisResult,
    compute_max_holes,
    solve_sketch_with_z3,
)

MAX_REPL_STDOUT_CHARS: int = 240
DEFAULT_REPL_TIMEOUT_SEC: float = 2.0
DEFAULT_REPL_MEMORY_MB: int = 256

THINKING_SOLVER_SYSTEM_PROMPT: str = (
    "You are a neurosymbolic algorithm synthesis engine. "
    "Reason carefully inside your thinking block, then AFTER `</think>` output exactly ONE clean, "
    "self-contained ```python ... ``` block defining `def solve(x):`. "
    "Whenever exact integer coefficients or parameters are unknown, you may leave symbolic holes "
    "`HOLE_0`, `HOLE_1`, ... (do not define them; an external Z3 SMT solver fills their exact integer values from the examples). "
    "Reuse `concept_lib` helpers via `import concept_lib` whenever helpful."
)

THINKING_REPL_PROBE_SYSTEM_PROMPT: str = (
    "You are a scientific algorithm synthesis engine with an isolated Python REPL preloaded with "
    "`EXAMPLES = [(inp_i, out_i), ...]` (the observed input/output pairs). "
    "Think briefly inside your thinking block, then AFTER `</think>` output ONE concise ```python ... ``` block: "
    "EITHER a short diagnostic probe script that computes and `print(...)`s numerical properties of `EXAMPLES` "
    "(such as differences, ratios, remainders, XOR/prefix patterns, or testing a structural hypothesis — keep printed output under 200 characters), "
    "OR if you are already certain of the exact general algorithm, output `def solve(x):` directly."
)

INSTRUCT_SOLVER_SYSTEM_PROMPT: str = (
    "You are a precise neurosymbolic algorithm synthesis engine. "
    "Output exactly ONE clean, self-contained ```python ... ``` block defining `def solve(x):` with no extra prose. "
    "Whenever exact integer coefficients or parameters are unknown, you may leave symbolic holes "
    "`HOLE_0`, `HOLE_1`, ... (do not define them; an external Z3 SMT solver fills their exact integer values from the examples). "
    "Reuse `concept_lib` helpers via `import concept_lib` whenever helpful."
)

INSTRUCT_REPL_PROBE_SYSTEM_PROMPT: str = (
    "You are a scientific algorithm synthesis engine with an isolated Python REPL preloaded with "
    "`EXAMPLES = [(inp_i, out_i), ...]` (the observed input/output pairs) and `concept_lib`. "
    "Output ONE concise ```python ... ``` block with no extra prose: "
    "EITHER a short diagnostic Python script that inspects `EXAMPLES` (computing exact differences, ratios, remainders, "
    "parity/index splits, running/prefix/bitwise aggregates, or testing candidate formulas and residuals) and `print(...)`s "
    "a compact summary under 200 characters, "
    "OR if you are already certain of the exact general rule, output `def solve(x):` directly (optional `HOLE_0`, `HOLE_1`, ... for Z3)."
)


# ==============================================================================
# 1. Post-`</think>` Priority Code Extractor (RFC_R2D §2.2)
# ==============================================================================


def has_think_close(raw_text: str) -> bool:
    """Return True iff `</think>` appears in `raw_text`."""
    return "</think>" in (raw_text or "")


def strip_think_block(raw_text: str) -> str:
    """Return the portion strictly after the last `</think>` tag (or full text if absent)."""
    txt = str(raw_text or "")
    if "</think>" in txt:
        return txt.split("</think>")[-1].strip()
    return txt.strip()


def _extract_fenced_blocks(text: str) -> list[str]:
    """Return all fenced code blocks (preferring python-tagged or untagged) in order of appearance."""
    blocks: list[str] = []
    for m in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        body = m.group(1).strip()
        if body:
            blocks.append(body)
    return blocks


def _is_parsable_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _select_best_block_from_segment(segment: str, *, prefer_solve: bool = True) -> str:
    """Pick the last valid fenced Python block in `segment` (preferring blocks defining `def solve`)."""
    blocks = _extract_fenced_blocks(segment)
    if blocks:
        if prefer_solve:
            solve_valid = [b for b in blocks if "def solve" in b and _is_parsable_python(b)]
            if solve_valid:
                return solve_valid[-1]
            solve_any = [b for b in blocks if "def solve" in b]
            if solve_any:
                return solve_any[-1]
        valid = [b for b in blocks if _is_parsable_python(b)]
        if valid:
            return valid[-1]
        return blocks[-1]

    # Handle an unclosed trailing ```python fence (e.g., hit max_new_tokens right at closing fence)
    unclosed = re.findall(r"```(?:python|py)?\s*\n(.*)", segment, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        tail = unclosed[-1].strip()
        if tail and _is_parsable_python(tail):
            return tail

    # Bare `def solve(` fallback strictly within this segment
    m = re.search(r"(?:^|\n)((?:import\s+[^\n]+\n|from\s+[^\n]+\n)*def\s+solve\s*\(.*)", segment, flags=re.DOTALL)
    if m:
        cand = m.group(1).strip()
        if _is_parsable_python(cand):
            return cand
    return ""


def extract_code_after_think(raw_text: str, *, prefer_solve: bool = True) -> str:
    """Extract the last valid Python code block strictly AFTER `</think>` when present (RFC_R2D §2.2).

    - If `</think>` is present in `raw_text`, extracts EXCLUSIVELY from the text after the last
      `</think>` tag so scratchpad code fragments inside `<think>...</think>` are never picked.
    - Only if `</think>` is absent from `raw_text` does it extract the last valid block from full text.
    """
    txt = str(raw_text or "").strip()
    if not txt:
        return ""
    if "</think>" in txt:
        post = txt.split("</think>")[-1].strip()
        return _select_best_block_from_segment(post, prefer_solve=prefer_solve)
    return _select_best_block_from_segment(txt, prefer_solve=prefer_solve)


# ==============================================================================
# 2. OS-Isolated Scientific Experiment REPL Probe Executor (RFC_R2D §3)
# ==============================================================================


_REPL_PROBE_WORKER = r"""
import builtins, contextlib, io, json, sys, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "statistics", "copy", "re", "concept_lib",
}

def _make_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr",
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
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    raw_examples = payload.get("examples") or []
    examples = [(item[0], item[1]) for item in raw_examples]

    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception:
            concept_mod = None

    ns = {
        "__builtins__": _make_builtins(concept_mod),
        "__name__": "__repl_probe__",
        "EXAMPLES": examples,
        "examples": examples,
    }
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    ok = True
    err_msg = ""
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(compile(code, "<repl_probe>", "exec"), ns)
    except Exception as exc:
        ok = False
        err_msg = f"{type(exc).__name__}: {exc}"

    print(json.dumps({
        "ok": ok,
        "stdout": out_buf.getvalue(),
        "stderr": err_buf.getvalue(),
        "error": err_msg,
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


def _truncate_repl_text(text: str, max_chars: int = MAX_REPL_STDOUT_CHARS) -> tuple[str, bool]:
    """Normalize newlines and hard-truncate REPL output strictly to `<= max_chars` characters."""
    limit = max(16, int(max_chars))
    cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [ln.rstrip() for ln in cleaned.split("\n")]
    norm = "\n".join(lines).strip()
    if len(norm) <= limit:
        return norm, False
    suffix = "..."
    return norm[: max(0, limit - len(suffix))].rstrip() + suffix, True


def execute_scientific_repl_probe(
    executor: ToolExecutionProtocol,
    probe_code: str,
    train_examples: Sequence[ExamplePair],
    *,
    concept_lib_code: str = "",
    timeout_sec: float = DEFAULT_REPL_TIMEOUT_SEC,
    max_memory_mb: int = DEFAULT_REPL_MEMORY_MB,
    max_stdout_chars: int = MAX_REPL_STDOUT_CHARS,
) -> dict[str, Any]:
    """Execute a domain-agnostic diagnostic Python probe on visible `train_examples` ONLY (RFC_R2D §3).

    - Pre-audits via `audit_rsi_candidate_ast` (blocks filesystem/network/dunder escapes).
    - Runs inside OS-isolated `ToolExecutionProtocol` (`timeout_sec <= 2.0s`, `max_memory_mb <= 256`, `allow_network=False`).
    - Hard-truncates returned stdout to `<= 240` characters.
    """
    t0 = time.perf_counter()
    code = str(probe_code or "").strip()
    cap = min(int(max_stdout_chars), MAX_REPL_STDOUT_CHARS)
    if not code:
        return {
            "ok": False,
            "ast_ok": False,
            "effective_probe": False,
            "stdout": "",
            "stdout_truncated": False,
            "error": "empty_probe_code",
            "elapsed_sec": 0.0,
        }

    ast_ok, ast_reason = audit_rsi_candidate_ast(
        code,
        allow_concept_lib=bool(concept_lib_code.strip()),
        forbid_memorization=False,
    )
    if not ast_ok:
        err_s, _ = _truncate_repl_text(f"ast_rejected:{ast_reason}", cap)
        return {
            "ok": False,
            "ast_ok": False,
            "effective_probe": False,
            "stdout": "",
            "stdout_truncated": False,
            "error": err_s,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    policy = SandboxPolicy(
        timeout_sec=float(min(DEFAULT_REPL_TIMEOUT_SEC, max(0.5, float(timeout_sec)))),
        max_memory_mb=int(min(DEFAULT_REPL_MEMORY_MB, max(64, int(max_memory_mb)))),
        allow_network=False,
        trusted_solver_worker=True,
    )
    payload = {
        "code": code,
        "concept_lib_code": str(concept_lib_code or ""),
        "examples": [[e.inp, e.out] for e in train_examples],
    }
    res = executor.execute_python_json(_REPL_PROBE_WORKER, payload, policy=policy)
    elapsed = round(time.perf_counter() - t0, 3)

    if res.timed_out:
        return {
            "ok": False,
            "ast_ok": True,
            "effective_probe": False,
            "stdout": "",
            "stdout_truncated": False,
            "error": "repl_timeout",
            "elapsed_sec": elapsed,
        }
    if not res.ok or not isinstance(res.parsed_json, dict):
        err_s, _ = _truncate_repl_text(res.stderr or res.stdout or "repl_exec_error", cap)
        return {
            "ok": False,
            "ast_ok": True,
            "effective_probe": False,
            "stdout": "",
            "stdout_truncated": False,
            "error": err_s,
            "elapsed_sec": elapsed,
        }

    pj = res.parsed_json
    raw_out = str(pj.get("stdout") or "")
    out_s, trunc = _truncate_repl_text(raw_out, cap)
    err_raw = str(pj.get("error") or "")
    err_s, _ = _truncate_repl_text(err_raw, cap) if err_raw else ("", False)
    ok_exec = bool(pj.get("ok", False))
    eff = bool(ok_exec and len(out_s) > 0)
    return {
        "ok": ok_exec,
        "ast_ok": True,
        "effective_probe": eff,
        "stdout": out_s,
        "stdout_truncated": trunc,
        "error": err_s,
        "elapsed_sec": elapsed,
    }


# ==============================================================================
# 3. Strictly Blind Prompts (`EvalLeak == 0`)
# ==============================================================================


def build_thinking_solver_prompt(
    task: ArenaTask,
    *,
    concept_summary: str = "",
    repl_probe_code: str = "",
    repl_observation: str = "",
    repl_history: Sequence[dict[str, Any]] | None = None,
    use_thinking_format: bool = True,
) -> str:
    """Build strictly blind prompt from `BlindTaskView` ONLY (with `<= 240`-char bounded REPL observations)."""
    v = task.view
    max_h = compute_max_holes(len(v.train_examples))
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    parts = [
        f"Synthesize a pure Python function `def {v.entrypoint}(x):` for input schema `{v.input_schema}`.",
        "Observed input/output examples:",
        *ex_lines,
        f"You may leave up to {max_h} unknown integer parameters as `HOLE_0`, `HOLE_1`, ... (do not define them; an external Z3 SMT solver computes their exact integer values from the examples), OR write a complete concrete function.",
        "The function must generalize to arbitrary valid/large inputs in fast time using builtins or safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`).",
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available reusable `concept_lib` helpers (`import concept_lib`, then call `concept_lib.<fn>(...)` whenever helpful):",
                concept_summary.strip(),
            ]
        )
    if repl_history:
        for entry in repl_history:
            t_idx = entry.get("turn", "?")
            obs_raw = str(entry.get("observation") or "").strip()
            err_raw = str(entry.get("error") or "").strip()
            if obs_raw:
                obs_capped, _ = _truncate_repl_text(obs_raw, MAX_REPL_STDOUT_CHARS)
                parts.extend(
                    [
                        "",
                        f"Turn {t_idx} Python REPL observation (executed on visible EXAMPLES only):",
                        f"```text\n{obs_capped}\n```",
                    ]
                )
            elif err_raw:
                err_capped, _ = _truncate_repl_text(err_raw, MAX_REPL_STDOUT_CHARS)
                parts.extend(
                    [
                        "",
                        f"Turn {t_idx} REPL feedback (visible EXAMPLES only): {err_capped}",
                    ]
                )
    elif repl_observation.strip():
        obs_capped, _ = _truncate_repl_text(repl_observation, MAX_REPL_STDOUT_CHARS)
        parts.extend(
            [
                "",
                "Python REPL experiment output (executed on visible EXAMPLES only):",
                f"```text\n{obs_capped}\n```",
            ]
        )
    elif repl_probe_code.strip():
        parts.extend(
            [
                "",
                "Note: your previous REPL probe produced no stdout; deduce the exact structure directly from the examples above.",
            ]
        )
    if use_thinking_format:
        parts.append(
            f"After `</think>`, output exactly one clean ```python ... ``` block defining `def {v.entrypoint}(x):`."
        )
    else:
        parts.append(
            f"Output exactly one clean ```python ... ``` block defining `def {v.entrypoint}(x):` with no extra explanation."
        )
    return "\n".join(parts)


def build_thinking_repl_probe_prompt(
    task: ArenaTask,
    *,
    concept_summary: str = "",
    use_thinking_format: bool = True,
) -> str:
    """Build Turn-1 scientific experiment REPL probe prompt strictly from `BlindTaskView` ONLY."""
    v = task.view
    max_h = compute_max_holes(len(v.train_examples))
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    parts = [
        f"Analyze the unknown function `f(x)` for input schema `{v.input_schema}` using an isolated Python REPL.",
        "Observed input/output examples (preloaded in the REPL as `EXAMPLES = [(inp, out), ...]`):",
        *ex_lines,
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available `concept_lib` helpers (also importable in the REPL):",
                concept_summary.strip(),
            ]
        )
    lead = "After `</think>`, output ONE concise ```python ... ``` block:" if use_thinking_format else "Output ONE concise ```python ... ``` block:"
    parts.extend(
        [
            "",
            lead,
            "- Option 1 (Recommended for non-trivial patterns): write a short Python script inspecting `EXAMPLES` (e.g., testing finite differences, parity/index splits, ratios, remainders, bitwise/digit properties, prefix/running aggregates, or testing candidate formulas and printing residuals) and `print(...)` concise results (under 200 characters).",
            f"- Option 2 (Direct answer): if you already know the exact general rule, output `def {v.entrypoint}(x):` directly (up to {max_h} `HOLE_k` parameters allowed for Z3).",
        ]
    )
    return "\n".join(parts)


def build_repl_turn2_probe_prompt(
    task: ArenaTask,
    *,
    concept_summary: str = "",
    turn1_code: str = "",
    turn1_observation: str = "",
    turn1_error: str = "",
    use_thinking_format: bool = False,
) -> str:
    """Build Turn-2 self-correction / follow-up REPL probe prompt strictly from `BlindTaskView` ONLY (RFC v2.0 §4.5)."""
    v = task.view
    max_h = compute_max_holes(len(v.train_examples))
    ex_lines = [f"  f({json.dumps(e.inp)}) == {json.dumps(e.out)}" for e in v.train_examples]
    parts = [
        f"Continue analyzing the unknown function `f(x)` for input schema `{v.input_schema}` in the isolated Python REPL (`EXAMPLES` preloaded).",
        "Observed input/output examples:",
        *ex_lines,
    ]
    if concept_summary.strip():
        parts.extend(
            [
                "",
                "Available `concept_lib` helpers:",
                concept_summary.strip(),
            ]
        )
    if turn1_code.strip():
        code_snippet = turn1_code.strip()
        if len(code_snippet) > 600:
            code_snippet = code_snippet[:597].rstrip() + "..."
        parts.extend(["", "Your Turn 1 script:", f"```python\n{code_snippet}\n```"])
    if turn1_error.strip():
        err_capped, _ = _truncate_repl_text(turn1_error, MAX_REPL_STDOUT_CHARS)
        parts.extend(
            [
                "",
                "Turn 1 execution error / mismatch (<= 240 chars):",
                f"```text\n{err_capped}\n```",
                "Self-correct the error or revise your hypothesis based on the feedback above.",
            ]
        )
    elif turn1_observation.strip():
        obs_capped, _ = _truncate_repl_text(turn1_observation, MAX_REPL_STDOUT_CHARS)
        parts.extend(
            [
                "",
                "Turn 1 Python REPL stdout observation (<= 240 chars):",
                f"```text\n{obs_capped}\n```",
            ]
        )
    else:
        parts.extend(["", "Turn 1 produced no stdout; make sure your script calls `print(...)`."])

    lead = "After `</think>`, output ONE concise ```python ... ``` block:" if use_thinking_format else "Output ONE concise ```python ... ``` block:"
    parts.extend(
        [
            "",
            lead,
            "- Option 1 (Follow-up experiment / self-correction): write a fixed or deeper Python probe testing a concrete candidate rule against every `(x, y)` in `EXAMPLES` and `print(...)` concise results (under 200 characters).",
            f"- Option 2 (Direct answer): if the Turn 1 observation already reveals the exact general rule, output `def {v.entrypoint}(x):` directly (up to {max_h} `HOLE_k` parameters allowed for Z3).",
        ]
    )
    return "\n".join(parts)


def _format_train_mismatch_summary(
    synth: SketchSynthesisResult,
    tr: dict[str, Any],
    *,
    max_chars: int = MAX_REPL_STDOUT_CHARS,
) -> str:
    """Build a strictly visible-Train-only `<= 240`-char mismatch summary for Turn-2 self-correction."""
    if not synth.ok:
        msg = f"Direct solve sketch failed ({synth.status}): {synth.error}"
        s, _ = _truncate_repl_text(msg, max_chars)
        return s
    failures = list(tr.get("failures") or [])
    if failures:
        first = failures[0]
        if first.get("err"):
            msg = f"Direct solve failed on visible example f({json.dumps(first.get('inp'))}): {first.get('err')}"
        else:
            msg = (
                f"Direct solve mismatch ({tr.get('train_passed', 0)}/{tr.get('train_total', 0)} passed): "
                f"f({json.dumps(first.get('inp'))}) returned {json.dumps(first.get('actual'))}, expected {json.dumps(first.get('expected'))}"
            )
        s, _ = _truncate_repl_text(msg, max_chars)
        return s
    s, _ = _truncate_repl_text("Direct solve failed visible train examples.", max_chars)
    return s


# ==============================================================================
# 4. Token Stats, Candidate Evaluation & Step 0 A/B Harness (AirGapGuard ON)
# ==============================================================================


def compute_token_length_stats(token_counts: Sequence[int]) -> dict[str, Any]:
    """Compute p50 / p95 / max / mean / total over generated token counts."""
    vals = sorted(int(v) for v in token_counts if v is not None)
    if not vals:
        return {"count": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0, "total": 0}

    def _pct(p: float) -> int:
        idx = int(math.ceil(p * len(vals))) - 1
        idx = max(0, min(len(vals) - 1, idx))
        return int(vals[idx])

    return {
        "count": len(vals),
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "max": int(vals[-1]),
        "mean": round(sum(vals) / float(len(vals)), 1),
        "total": int(sum(vals)),
    }


def _evaluate_thinking_candidate(
    executor: ToolExecutionProtocol,
    raw_output: str,
    task: ArenaTask,
    *,
    concept_lib_code: str,
    budget: BudgetContract,
    enable_z3_sketch: bool = True,
) -> tuple[str, SketchSynthesisResult, dict[str, Any]]:
    """Extract post-`</think>` code, fill `HOLE_k` via real Z3, and trace visible `train_examples`."""
    extracted = extract_code_after_think(raw_output, prefer_solve=True)
    code = normalize_concept_lib_import(extracted, concept_lib_code) if extracted else ""
    if not code or "def solve" not in code:
        empty_sy = SketchSynthesisResult(
            ok=False,
            status="ERROR",
            concrete_code="",
            num_holes=0,
            max_holes_allowed=compute_max_holes(len(task.view.train_examples)),
            error="no_solve_after_think" if has_think_close(raw_output) else "no_solve_extracted",
        )
        empty_tr = {
            "ok": False,
            "ast_ok": False,
            "all_train_passed": False,
            "train_passed": 0,
            "train_total": len(task.view.train_examples),
            "concept_non_none_calls": {},
            "called_concepts": [],
            "failures": [{"inp": None, "expected": None, "actual": None, "err": empty_sy.error}],
        }
        return code, empty_sy, empty_tr

    if enable_z3_sketch:
        synth = solve_sketch_with_z3(
            executor,
            code,
            task.view.train_examples,
            concept_lib_code=concept_lib_code,
            entrypoint=task.view.entrypoint,
            timeout_sec=float(min(3.0, budget.sandbox_timeout_sec)),
            max_memory_mb=int(min(512, budget.sandbox_max_memory_mb)),
        )
    else:
        ok_a, r_a = audit_rsi_candidate_ast(
            code, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
        )
        synth = SketchSynthesisResult(
            ok=ok_a,
            status="PASSTHROUGH" if ok_a else "AST_REJECTED",
            concrete_code=code if ok_a else "",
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
        return code, synth, fail_tr

    tr = trace_concept_lib_calls_isolated(
        executor,
        synth.concrete_code,
        task.view.train_examples,
        concept_lib_code=concept_lib_code,
        entrypoint=task.view.entrypoint,
        budget=budget,
    )
    return code, synth, tr


def _grade_n_candidates_for_task(
    task: ArenaTask,
    raw_candidates: Sequence[str],
    *,
    executor: ToolExecutionProtocol,
    judge: ConstitutionalJudge,
    concept_lib_code: str,
    budget: BudgetContract,
    enable_z3_sketch: bool = True,
) -> dict[str, Any]:
    """Filter `N` candidates strictly by Z3 hole-filling + visible `train_examples`, then verify via Judge."""
    evals: list[tuple[int, str, SketchSynthesisResult, dict[str, Any]]] = []
    z3_sat_cnt = 0
    train_passing_indices: list[int] = []
    think_closed_cnt = 0

    for idx, raw in enumerate(raw_candidates):
        if has_think_close(raw):
            think_closed_cnt += 1
        sk, sy, tr = _evaluate_thinking_candidate(
            executor,
            raw,
            task,
            concept_lib_code=concept_lib_code,
            budget=budget,
            enable_z3_sketch=enable_z3_sketch,
        )
        if sy.z3_used and sy.status == "SAT":
            z3_sat_cnt += 1
        if sy.ok and tr.get("all_train_passed", False):
            train_passing_indices.append(idx)
        evals.append((idx, sk, sy, tr))

    # Select winning candidate STRICTLY from visible `train_examples` (ZERO oracle peeking)
    if train_passing_indices:
        # Prefer earliest candidate passing all train examples (tie-break: fewest holes, then earliest)
        chosen_idx = min(
            train_passing_indices,
            key=lambda ci: (0 if evals[ci][2].num_holes == 0 else 1, ci),
        )
    else:
        chosen_idx = max(
            range(len(evals)),
            key=lambda ci: (int(evals[ci][3].get("train_passed", 0)), 1 if evals[ci][2].ok else 0, -ci),
        ) if evals else 0

    # Grade candidate #0 for strict `pass@1`
    pass_at_1 = False
    if evals:
        _, _, sy0, _ = evals[0]
        if sy0.ok and sy0.concrete_code:
            v0 = judge.verify_candidate(task, sy0.concrete_code, concept_lib_code=concept_lib_code)
            pass_at_1 = bool(v0.passed)

    # Grade train-selected candidate for deployed `pass@N`
    _, chosen_sk, chosen_sy, chosen_tr = evals[chosen_idx]
    selected_passed = False
    failure_cat = "EXPRESSIVITY_GAP"
    z3_proven = False
    z3_disproved = False
    if chosen_sy.ok and chosen_sy.concrete_code:
        vc = judge.verify_candidate(task, chosen_sy.concrete_code, concept_lib_code=concept_lib_code)
        selected_passed = bool(vc.passed)
        failure_cat = vc.failure_category.value
        z3_proven = bool(vc.z3_proven)
        z3_disproved = bool(vc.z3_checked and not vc.z3_clean)
    else:
        failure_cat = "SYNTAX_OR_SHIELD" if chosen_sy.status in ("AST_REJECTED", "TOO_MANY_HOLES") else "EXPRESSIVITY_GAP"

    # Also check if any other train-passing candidate passed judge (transparent diagnostic)
    any_passed = selected_passed or pass_at_1
    if not any_passed:
        for ci in train_passing_indices:
            if ci in (0, chosen_idx):
                continue
            sy_i = evals[ci][2]
            if sy_i.ok and sy_i.concrete_code:
                vi = judge.verify_candidate(task, sy_i.concrete_code, concept_lib_code=concept_lib_code)
                if vi.passed:
                    any_passed = True
                    break

    return {
        "task_id": task.view.task_id,
        "tier": int(task.view.tier),
        "pass_at_1": pass_at_1,
        "passed": selected_passed,
        "any_of_n_passed": any_passed,
        "failure_category": failure_cat,
        "chosen_candidate_idx": int(chosen_idx),
        "train_passing_candidates": len(train_passing_indices),
        "think_closed_candidates": think_closed_cnt,
        "z3_sat_candidates": z3_sat_cnt,
        "sketch_status": chosen_sy.status,
        "z3_used": bool(chosen_sy.z3_used),
        "num_holes": int(chosen_sy.num_holes),
        "hole_values": dict(chosen_sy.hole_values),
        "z3_proven": z3_proven,
        "z3_disproved": z3_disproved,
        "called_concepts_non_none": list(chosen_tr.get("called_concepts") or []),
        "concept_non_none_calls": dict(chosen_tr.get("concept_non_none_calls") or {}),
        "concrete_code": chosen_sy.concrete_code if selected_passed else "",
    }


def _aggregate_arm_report(
    arm_name: str,
    per_task: list[dict[str, Any]],
    *,
    token_counts: Sequence[int],
    gen_elapsed_sec: float,
    total_elapsed_sec: float,
    num_samples: int,
    budget: BudgetContract,
    non_poly_task_ids: Sequence[str] = (),
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    non_poly_set = set(non_poly_task_ids)
    p1_ids = [r["task_id"] for r in per_task if r["pass_at_1"]]
    p4_ids = [r["task_id"] for r in per_task if r["passed"]]
    any_ids = [r["task_id"] for r in per_task if r["any_of_n_passed"]]
    non_poly_ids = [tid for tid in p4_ids if tid in non_poly_set]
    z3_filled_ids = [r["task_id"] for r in per_task if r["passed"] and r["z3_used"] and r["sketch_status"] == "SAT"]
    concept_used_ids = [r["task_id"] for r in per_task if r["passed"] and r["called_concepts_non_none"]]
    concept_call_totals: dict[str, int] = {}
    for r in per_task:
        if r["passed"]:
            for fn_name, cnt in (r.get("concept_non_none_calls") or {}).items():
                concept_call_totals[fn_name] = concept_call_totals.get(fn_name, 0) + int(cnt)
    z3_sat_total = sum(int(r.get("z3_sat_candidates", 0)) for r in per_task)
    tok_stats = compute_token_length_stats(token_counts)
    tps = round(tok_stats["total"] / max(1e-4, float(gen_elapsed_sec)), 2) if tok_stats["total"] > 0 else 0.0

    solved_code_map = {r["task_id"]: r["concrete_code"] for r in per_task if r["passed"] and r.get("concrete_code")}
    clean_per_task = [{k: v for k, v in r.items() if k != "concrete_code"} for r in per_task]

    rep: dict[str, Any] = {
        "arm": arm_name,
        "num_samples": int(num_samples),
        "total_count": len(per_task),
        "pass_at_1_count": len(p1_ids),
        "pass_at_1_rate": round(len(p1_ids) / max(1, len(per_task)), 4),
        "pass_at_1_ids": p1_ids,
        "pass_at_4_count": len(p4_ids),
        "pass_at_4_rate": round(len(p4_ids) / max(1, len(per_task)), 4),
        "solved_count": len(p4_ids),
        "pass_rate": round(len(p4_ids) / max(1, len(per_task)), 4),
        "solved_ids": p4_ids,
        "any_of_4_judge_pass_count": len(any_ids),
        "any_of_4_judge_pass_ids": any_ids,
        "non_poly_solved_count": len(non_poly_ids),
        "non_poly_solved_ids": non_poly_ids,
        "concept_used_solved_count": len(concept_used_ids),
        "concept_used_solved_ids": concept_used_ids,
        "concept_non_none_call_counts": concept_call_totals,
        "z3_filled_solved_count": len(z3_filled_ids),
        "z3_filled_solved_ids": z3_filled_ids,
        "z3_sat_candidate_count": z3_sat_total,
        "token_length_stats": tok_stats,
        "tokens_per_sec": tps,
        "generation_elapsed_sec": round(float(gen_elapsed_sec), 2),
        "elapsed_sec": round(float(total_elapsed_sec), 2),
        "budget_contract": budget.to_dict(),
        "solved_code_map": solved_code_map,
        "per_task": clean_per_task,
    }
    if extra_fields:
        rep.update(extra_fields)
    return rep


def run_arm_a_no_repl(
    tasks: Sequence[ArenaTask],
    *,
    generate_fn: Callable[[list[str], list[float], int, bool], dict[str, Any]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    num_samples: int = 4,
    temperature: float = 0.6,
    seed: int = 0,
    budget: BudgetContract | None = None,
    non_poly_task_ids: Sequence[str] = (),
    emitted_prompts_sink: list[str] | None = None,
    use_thinking_format: bool = True,
) -> dict[str, Any]:
    """Arm A (No REPL): Parallel `N=4` -> real Z3 hole-filling + Train filter (AirGapGuard ON)."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: run_arm_a_no_repl must execute inside AirGapGuard")

    t0 = time.perf_counter()
    b = budget or BudgetContract(max_turns=1, max_new_tokens=2048, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512, enable_z3=True)
    N = max(1, int(num_samples))
    concept_summary = format_autodoc_concept_summary(concept_lib_code)
    base_prompts = [
        build_thinking_solver_prompt(
            t,
            concept_summary=concept_summary,
            use_thinking_format=bool(use_thinking_format),
        )
        for t in tasks
    ]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(base_prompts)

    rep_prompts = [p for p in base_prompts for _ in range(N)]
    temps = [float(temperature)] * len(rep_prompts)
    gen_rep = generate_fn(rep_prompts, temps, int(seed), False)
    raw_outs = list(gen_rep.get("outputs") or [""] * len(rep_prompts))
    tok_counts = list(gen_rep.get("output_token_counts") or [len(str(o).split()) for o in raw_outs])
    gen_sec = float(gen_rep.get("generation_elapsed_sec") or gen_rep.get("elapsed_sec") or 0.0)
    forced_close_cnt = int(gen_rep.get("forced_think_close_count", 0))
    think_closed_cnt = sum(1 for o in raw_outs if has_think_close(o))
    think_closed_tot = len(raw_outs)
    think_closed_rate = round(think_closed_cnt / max(1, think_closed_tot), 4)

    per_task: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        chunk = raw_outs[idx * N : (idx + 1) * N]
        row = _grade_n_candidates_for_task(
            task,
            chunk,
            executor=executor,
            judge=judge,
            concept_lib_code=concept_lib_code,
            budget=b,
            enable_z3_sketch=True,
        )
        per_task.append(row)

    return _aggregate_arm_report(
        "Arm_A_No_REPL",
        per_task,
        token_counts=tok_counts,
        gen_elapsed_sec=gen_sec,
        total_elapsed_sec=time.perf_counter() - t0,
        num_samples=N,
        budget=b,
        non_poly_task_ids=non_poly_task_ids,
        extra_fields={
            "think_closed_count": think_closed_cnt,
            "think_closed_total": think_closed_tot,
            "think_closed_rate": think_closed_rate,
            "forced_think_close_count": forced_close_cnt,
            "gen_meta": {
                k: gen_rep.get(k) for k in ("tokens_per_sec", "elapsed_sec", "vram_mb", "forced_think_close_count")
            },
        },
    )


def run_arm_b_with_repl(
    tasks: Sequence[ArenaTask],
    *,
    generate_fn: Callable[[list[str], list[float], int, bool], dict[str, Any]],
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    concept_lib_code: str = "",
    num_samples: int = 4,
    temperature: float = 0.6,
    seed: int = 0,
    budget: BudgetContract | None = None,
    repl_timeout_sec: float = DEFAULT_REPL_TIMEOUT_SEC,
    repl_max_memory_mb: int = DEFAULT_REPL_MEMORY_MB,
    non_poly_task_ids: Sequence[str] = (),
    emitted_prompts_sink: list[str] | None = None,
    max_turns: int | None = None,
    turn1_temperature: float | None = None,
    turn2_temperature: float | None = None,
    use_thinking_format: bool = True,
    final_turn_use_thinking_format: bool | None = None,
) -> dict[str, Any]:
    """Arm B (With REPL): 2-turn or 3-turn OS-isolated REPL (stdout<=240 chars) -> final parallel `N=4` + Z3 (AirGapGuard ON)."""
    if get_active_airgap_guard() is None:
        raise RuntimeError("AIR_GAP_REQUIRED: run_arm_b_with_repl must execute inside AirGapGuard")

    t0 = time.perf_counter()
    b = budget or BudgetContract(max_turns=2, max_new_tokens=2048, sandbox_timeout_sec=3.0, sandbox_max_memory_mb=512, enable_z3=True)
    eff_max_turns = max(2, min(3, int(max_turns if max_turns is not None else b.max_turns)))
    N = max(1, int(num_samples))
    t1_temp = float(turn1_temperature) if turn1_temperature is not None else float(temperature)
    t2_temp = float(turn2_temperature) if turn2_temperature is not None else float(temperature)
    final_thinking_fmt = (
        bool(use_thinking_format)
        if final_turn_use_thinking_format is None
        else bool(final_turn_use_thinking_format)
    )
    concept_summary = format_autodoc_concept_summary(concept_lib_code)

    def _exec_probe_or_direct(task: ArenaTask, raw_out: str, turn_num: int) -> dict[str, Any]:
        code = extract_code_after_think(raw_out, prefer_solve=False)
        is_direct = "def solve" in code
        if is_direct:
            _, sy, tr = _evaluate_thinking_candidate(
                executor,
                raw_out,
                task,
                concept_lib_code=concept_lib_code,
                budget=b,
                enable_z3_sketch=True,
            )
            if sy.ok and tr.get("all_train_passed", False):
                row = _grade_n_candidates_for_task(
                    task,
                    [raw_out],
                    executor=executor,
                    judge=judge,
                    concept_lib_code=concept_lib_code,
                    budget=b,
                    enable_z3_sketch=True,
                )
                row["direct_answer_skip"] = True
                row["solved_at_turn"] = int(turn_num)
                return {
                    "direct_solved": True,
                    "direct_row": row,
                    "code": code,
                    "mode": f"DIRECT_SOLVE_SKIP_T{turn_num + 1}",
                    "effective_probe": False,
                    "had_error": False,
                    "stdout": "",
                    "stdout_len": 0,
                    "stdout_truncated": False,
                    "error": "",
                    "obs_text": "",
                    "err_text": "",
                }

            mismatch = _format_train_mismatch_summary(sy, tr, max_chars=MAX_REPL_STDOUT_CHARS)
            if "print(" in code and "HOLE_" not in code:
                probe_res = execute_scientific_repl_probe(
                    executor,
                    code,
                    task.view.train_examples,
                    concept_lib_code=concept_lib_code,
                    timeout_sec=repl_timeout_sec,
                    max_memory_mb=repl_max_memory_mb,
                    max_stdout_chars=MAX_REPL_STDOUT_CHARS,
                )
                if probe_res["effective_probe"]:
                    obs_combined, _ = _truncate_repl_text(
                        f"{probe_res['stdout']} | {mismatch}", MAX_REPL_STDOUT_CHARS
                    )
                    return {
                        "direct_solved": False,
                        "direct_row": None,
                        "code": code,
                        "mode": f"DIRECT_SOLVE_WITH_PROBE_T{turn_num}",
                        "effective_probe": True,
                        "had_error": True,
                        "stdout": str(probe_res["stdout"]),
                        "stdout_len": len(str(probe_res["stdout"])),
                        "stdout_truncated": bool(probe_res["stdout_truncated"]),
                        "error": mismatch,
                        "obs_text": obs_combined,
                        "err_text": mismatch,
                    }

            return {
                "direct_solved": False,
                "direct_row": None,
                "code": code,
                "mode": f"DIRECT_SOLVE_FAILED_T{turn_num}",
                "effective_probe": False,
                "had_error": True,
                "stdout": "",
                "stdout_len": 0,
                "stdout_truncated": False,
                "error": mismatch,
                "obs_text": "",
                "err_text": mismatch,
            }

        probe_res = execute_scientific_repl_probe(
            executor,
            code,
            task.view.train_examples,
            concept_lib_code=concept_lib_code,
            timeout_sec=repl_timeout_sec,
            max_memory_mb=repl_max_memory_mb,
            max_stdout_chars=MAX_REPL_STDOUT_CHARS,
        )
        eff = bool(probe_res["effective_probe"])
        if eff:
            obs_text = str(probe_res["stdout"])
            err_text = ""
            had_error = False
        elif probe_res["error"]:
            obs_text = ""
            err_text, _ = _truncate_repl_text(f"REPL error: {probe_res['error']}", MAX_REPL_STDOUT_CHARS)
            had_error = True
        else:
            obs_text = ""
            err_text = "REPL probe ran without printing output (call print(...) to observe values)."
            had_error = True
        return {
            "direct_solved": False,
            "direct_row": None,
            "code": code,
            "mode": "REPL_PROBE",
            "effective_probe": eff,
            "had_error": had_error,
            "stdout": str(probe_res["stdout"]),
            "stdout_len": len(str(probe_res["stdout"])),
            "stdout_truncated": bool(probe_res["stdout_truncated"]),
            "error": str(probe_res["error"]),
            "obs_text": obs_text,
            "err_text": err_text,
        }

    # ------------------------------------------------------------------
    # Turn 1: Scientific experiment probe (or direct-answer fallback)
    # ------------------------------------------------------------------
    t1_prompts = [
        build_thinking_repl_probe_prompt(
            t,
            concept_summary=concept_summary,
            use_thinking_format=bool(use_thinking_format),
        )
        for t in tasks
    ]
    if emitted_prompts_sink is not None:
        emitted_prompts_sink.extend(t1_prompts)

    g1 = generate_fn(t1_prompts, [t1_temp] * len(t1_prompts), int(seed) + 100, True)
    t1_outs = list(g1.get("outputs") or [""] * len(t1_prompts))
    t1_toks = list(g1.get("output_token_counts") or [len(str(o).split()) for o in t1_outs])
    t1_gen_sec = float(g1.get("generation_elapsed_sec") or g1.get("elapsed_sec") or 0.0)
    t1_forced_close = int(g1.get("forced_think_close_count", 0))
    t1_closed_cnt = sum(1 for o in t1_outs if has_think_close(o))

    direct_rows: dict[int, dict[str, Any]] = {}
    t1_states: dict[int, dict[str, Any]] = {}
    t2_states: dict[int, dict[str, Any]] = {}
    need_after_t1: list[int] = []
    direct_skip_t1 = 0
    direct_skip_t2 = 0
    t1_eff_cnt = 0
    t1_err_cnt = 0

    for idx, (task, raw1) in enumerate(zip(tasks, t1_outs)):
        st1 = _exec_probe_or_direct(task, raw1, turn_num=1)
        t1_states[idx] = st1
        if st1["direct_solved"]:
            direct_skip_t1 += 1
            direct_rows[idx] = st1["direct_row"]
        else:
            if st1["effective_probe"]:
                t1_eff_cnt += 1
            if st1["had_error"]:
                t1_err_cnt += 1
            need_after_t1.append(idx)

    # ------------------------------------------------------------------
    # Optional Turn 2 (eff_max_turns == 3): Self-correction / follow-up probe or direct solve
    # ------------------------------------------------------------------
    t2_probe_toks: list[int] = []
    t2_probe_outs: list[str] = []
    t2_probe_gen_sec = 0.0
    t2_probe_forced_close = 0
    g2_probe: dict[str, Any] | None = None
    t2_eff_cnt = 0
    self_correction_success_cnt = 0
    probe_error_self_correction_cnt = 0
    need_final_indices: list[int] = []

    if eff_max_turns >= 3 and need_after_t1:
        t2_probe_prompts: list[str] = []
        for orig_idx in need_after_t1:
            st1 = t1_states[orig_idx]
            p2 = build_repl_turn2_probe_prompt(
                tasks[orig_idx],
                concept_summary=concept_summary,
                turn1_code=st1["code"],
                turn1_observation=st1["obs_text"],
                turn1_error=st1["err_text"],
                use_thinking_format=bool(use_thinking_format),
            )
            t2_probe_prompts.append(p2)
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(t2_probe_prompts)

        g2_probe = generate_fn(t2_probe_prompts, [t2_temp] * len(t2_probe_prompts), int(seed) + 150, True)
        t2_probe_outs = list(g2_probe.get("outputs") or [""] * len(t2_probe_prompts))
        t2_probe_toks = list(g2_probe.get("output_token_counts") or [len(str(o).split()) for o in t2_probe_outs])
        t2_probe_gen_sec = float(g2_probe.get("generation_elapsed_sec") or g2_probe.get("elapsed_sec") or 0.0)
        t2_probe_forced_close = int(g2_probe.get("forced_think_close_count", 0))

        for orig_idx, raw2 in zip(need_after_t1, t2_probe_outs):
            st1 = t1_states[orig_idx]
            st2 = _exec_probe_or_direct(tasks[orig_idx], raw2, turn_num=2)
            t2_states[orig_idx] = st2
            if st2["direct_solved"]:
                direct_skip_t2 += 1
                direct_rows[orig_idx] = st2["direct_row"]
                if st1["had_error"]:
                    self_correction_success_cnt += 1
            else:
                if st2["effective_probe"]:
                    t2_eff_cnt += 1
                    if st1["had_error"]:
                        self_correction_success_cnt += 1
                        if st1["mode"] == "REPL_PROBE":
                            probe_error_self_correction_cnt += 1
                need_final_indices.append(orig_idx)
    else:
        need_final_indices = list(need_after_t1)

    # ------------------------------------------------------------------
    # Final Turn (Turn 2 if max_turns==2, Turn 3 if max_turns==3): Parallel N=4 synthesis + Z3
    # ------------------------------------------------------------------
    final_base_prompts: list[str] = []
    for orig_idx in need_final_indices:
        st1 = t1_states[orig_idx]
        if eff_max_turns >= 3:
            history: list[dict[str, Any]] = [
                {
                    "turn": 1,
                    "code": st1["code"],
                    "observation": st1["obs_text"],
                    "error": st1["err_text"],
                }
            ]
            if orig_idx in t2_states:
                st2 = t2_states[orig_idx]
                history.append(
                    {
                        "turn": 2,
                        "code": st2["code"],
                        "observation": st2["obs_text"],
                        "error": st2["err_text"],
                    }
                )
            pf = build_thinking_solver_prompt(
                tasks[orig_idx],
                concept_summary=concept_summary,
                repl_history=history,
                use_thinking_format=final_thinking_fmt,
            )
        else:
            obs_legacy = st1["obs_text"] or st1["err_text"]
            pf = build_thinking_solver_prompt(
                tasks[orig_idx],
                concept_summary=concept_summary,
                repl_probe_code=st1["code"],
                repl_observation=obs_legacy,
                use_thinking_format=final_thinking_fmt,
            )
        final_base_prompts.append(pf)

    final_toks: list[int] = []
    final_outs: list[str] = []
    final_gen_sec = 0.0
    final_forced_close = 0
    g_final: dict[str, Any] | None = None
    final_rows: dict[int, dict[str, Any]] = {}

    if need_final_indices:
        if emitted_prompts_sink is not None:
            emitted_prompts_sink.extend(final_base_prompts)
        final_rep_prompts = [p for p in final_base_prompts for _ in range(N)]
        g_final = generate_fn(final_rep_prompts, [float(temperature)] * len(final_rep_prompts), int(seed) + 200, False)
        final_outs = list(g_final.get("outputs") or [""] * len(final_rep_prompts))
        final_toks = list(g_final.get("output_token_counts") or [len(str(o).split()) for o in final_outs])
        final_gen_sec = float(g_final.get("generation_elapsed_sec") or g_final.get("elapsed_sec") or 0.0)
        final_forced_close = int(g_final.get("forced_think_close_count", 0))

        for pos, orig_idx in enumerate(need_final_indices):
            chunk = final_outs[pos * N : (pos + 1) * N]
            row = _grade_n_candidates_for_task(
                tasks[orig_idx],
                chunk,
                executor=executor,
                judge=judge,
                concept_lib_code=concept_lib_code,
                budget=b,
                enable_z3_sketch=True,
            )
            row["direct_answer_skip"] = False
            row["solved_at_turn"] = int(eff_max_turns) if row["passed"] else 0
            final_rows[orig_idx] = row

    # Build per-task combined report & per_task_repl records
    per_task: list[dict[str, Any]] = []
    per_task_repl: list[dict[str, Any]] = []
    overall_effective_probe_tasks = 0

    for idx, task in enumerate(tasks):
        st1 = t1_states[idx]
        st2 = t2_states.get(idx)
        any_eff = bool(st1["effective_probe"] or (st2 is not None and st2["effective_probe"]))
        if any_eff:
            overall_effective_probe_tasks += 1
        eff_stdout = (st2["stdout"] if (st2 is not None and st2["stdout"]) else st1["stdout"])
        repl_entry: dict[str, Any] = {
            "task_id": task.view.task_id,
            "mode": st2["mode"] if st2 is not None else st1["mode"],
            "effective_probe": any_eff,
            "stdout": eff_stdout,
            "stdout_len": len(eff_stdout),
            "stdout_truncated": bool(st1["stdout_truncated"] or (st2 is not None and st2["stdout_truncated"])),
            "error": st2["error"] if (st2 is not None and not st2["effective_probe"] and st2["error"]) else st1["error"],
            "turn1": {
                "mode": st1["mode"],
                "effective_probe": bool(st1["effective_probe"]),
                "stdout": str(st1["stdout"]),
                "stdout_len": int(st1["stdout_len"]),
                "stdout_truncated": bool(st1["stdout_truncated"]),
                "error": str(st1["error"]),
            },
        }
        if st2 is not None:
            repl_entry["turn2"] = {
                "mode": st2["mode"],
                "effective_probe": bool(st2["effective_probe"]),
                "stdout": str(st2["stdout"]),
                "stdout_len": int(st2["stdout_len"]),
                "stdout_truncated": bool(st2["stdout_truncated"]),
                "error": str(st2["error"]),
            }
            repl_entry["self_corrected"] = bool(
                st1["had_error"] and (st2["effective_probe"] or st2["direct_solved"])
            )
        per_task_repl.append(repl_entry)

        if idx in direct_rows:
            per_task.append(direct_rows[idx])
        else:
            per_task.append(final_rows[idx])

    direct_skip_total = direct_skip_t1 + direct_skip_t2
    t1_probe_attempted = max(0, len(tasks) - direct_skip_t1)
    t1_eff_rate = round(t1_eff_cnt / float(max(1, t1_probe_attempted)), 4)
    t2_probe_attempted = max(0, len(need_after_t1) - direct_skip_t2) if eff_max_turns >= 3 else 0
    t2_eff_rate = round(t2_eff_cnt / float(max(1, t2_probe_attempted)), 4) if (eff_max_turns >= 3 and t2_probe_attempted > 0) else 0.0
    overall_eff_rate = round(overall_effective_probe_tasks / float(max(1, t1_probe_attempted)), 4)

    all_toks = list(t1_toks) + list(t2_probe_toks) + list(final_toks)
    t2_probe_closed_cnt = sum(1 for o in t2_probe_outs if has_think_close(o))
    final_closed_cnt = sum(1 for o in final_outs if has_think_close(o))
    tot_closed_cnt = t1_closed_cnt + t2_probe_closed_cnt + final_closed_cnt
    tot_cands = len(t1_outs) + len(t2_probe_outs) + len(final_outs)

    extra: dict[str, Any] = {
        "max_turns": int(eff_max_turns),
        "think_closed_count": tot_closed_cnt,
        "think_closed_total": tot_cands,
        "think_closed_rate": round(tot_closed_cnt / max(1, tot_cands), 4),
        "forced_think_close_count": int(t1_forced_close + t2_probe_forced_close + final_forced_close),
        "turn1_think_closed_count": t1_closed_cnt,
        "turn1_think_closed_total": len(t1_outs),
        "turn1_think_closed_rate": round(t1_closed_cnt / max(1, len(t1_outs)), 4),
        "turn1_forced_think_close_count": int(t1_forced_close),
        "turn2_think_closed_count": t2_probe_closed_cnt if eff_max_turns >= 3 else final_closed_cnt,
        "turn2_think_closed_total": len(t2_probe_outs) if eff_max_turns >= 3 else len(final_outs),
        "turn2_think_closed_rate": (
            round(t2_probe_closed_cnt / max(1, len(t2_probe_outs)), 4)
            if eff_max_turns >= 3
            else (round(final_closed_cnt / max(1, len(final_outs)), 4) if final_outs else 1.0)
        ),
        "turn2_forced_think_close_count": int(t2_probe_forced_close if eff_max_turns >= 3 else final_forced_close),
        "effective_probe_count": overall_effective_probe_tasks,
        "effective_probe_rate": overall_eff_rate,
        "turn1_effective_probe_count": t1_eff_cnt,
        "turn1_probe_attempted_count": t1_probe_attempted,
        "turn1_effective_probe_rate": t1_eff_rate,
        "turn2_effective_probe_count": t2_eff_cnt,
        "turn2_probe_attempted_count": t2_probe_attempted,
        "turn2_effective_probe_rate": t2_eff_rate,
        "overall_effective_probe_count": overall_effective_probe_tasks,
        "overall_effective_probe_rate": overall_eff_rate,
        "turn1_error_count": t1_err_cnt,
        "self_correction_success_count": self_correction_success_cnt,
        "probe_error_self_correction_count": probe_error_self_correction_cnt,
        "direct_answer_skip_count": direct_skip_total,
        "direct_answer_skip_turn1_count": direct_skip_t1,
        "direct_answer_skip_turn2_count": direct_skip_t2,
        "turn1_token_length_stats": compute_token_length_stats(t1_toks),
        "turn2_token_length_stats": compute_token_length_stats(t2_probe_toks if eff_max_turns >= 3 else final_toks),
        "per_task_repl": per_task_repl,
        "turn1_gen_meta": {
            k: g1.get(k) for k in ("tokens_per_sec", "elapsed_sec", "vram_mb", "forced_think_close_count")
        },
        "turn2_gen_meta": (
            {
                k: (g2_probe if eff_max_turns >= 3 else g_final).get(k)
                for k in ("tokens_per_sec", "elapsed_sec", "vram_mb", "forced_think_close_count")
            }
            if (g2_probe if eff_max_turns >= 3 else g_final) is not None
            else None
        ),
    }
    if eff_max_turns >= 3:
        extra["turn3_think_closed_count"] = int(final_closed_cnt)
        extra["turn3_think_closed_total"] = len(final_outs)
        extra["turn3_think_closed_rate"] = (
            round(final_closed_cnt / max(1, len(final_outs)), 4) if final_outs else 1.0
        )
        extra["turn3_forced_think_close_count"] = int(final_forced_close)
        extra["turn3_token_length_stats"] = compute_token_length_stats(final_toks)
        extra["turn3_gen_meta"] = (
            {k: g_final.get(k) for k in ("tokens_per_sec", "elapsed_sec", "vram_mb", "forced_think_close_count")}
            if g_final is not None
            else None
        )

    return _aggregate_arm_report(
        "Arm_B_With_REPL",
        per_task,
        token_counts=all_toks,
        gen_elapsed_sec=t1_gen_sec + t2_probe_gen_sec + final_gen_sec,
        total_elapsed_sec=time.perf_counter() - t0,
        num_samples=N,
        budget=b,
        non_poly_task_ids=non_poly_task_ids,
        extra_fields=extra,
    )


# ==============================================================================
# 5. Step 0 Quantitative Go / No-Go Gate Evaluator (RFC_R2D §4.3 & §4.5)
# ==============================================================================


def evaluate_r2d_step0_gate(
    *,
    qlora_finite_loss: bool,
    qlora_nonzero_grad: bool,
    lora_scale0_diff: float,
    ckpt_exact: bool,
    peak_proc_mb: float,
    peak_gpu_mb: float,
    python_gpu_procs: int,
    subproc_delta_median_mb: float,
    ollama_ps_mb: float,
    syntax_passed: int,
    holdout_touched: bool,
    eval_leak_zero: bool,
    external_ai_calls_phase_b: int,
    arm_a_solved: int,
    arm_a_non_poly: int,
    arm_b_solved: int,
    arm_b_non_poly: int,
    arm_b_overall_effective_probe_rate: float | None = None,
    require_arm_b_probe_rate_ge_050: bool = False,
) -> dict[str, Any]:
    """Evaluate strict RFC_R2D §4.3 / §4.5 Step 0 quantitative Go / No-Go gate."""
    qlora_and_hygiene = {
        "qlora_finite_loss": bool(qlora_finite_loss),
        "qlora_nonzero_grad": bool(qlora_nonzero_grad),
        "lora_scale0_diff_zero": float(lora_scale0_diff) == 0.0,
        "ckpt_exact": bool(ckpt_exact),
        "peak_proc_le_5632": float(peak_proc_mb) <= 5632.0,
        "peak_gpu_le_9216": float(peak_gpu_mb) <= 9216.0,
        "python_gpu_procs_zero": int(python_gpu_procs) == 0,
        "subproc_delta_median_le_32": float(subproc_delta_median_mb) <= 32.0,
        "ollama_ps_zero": float(ollama_ps_mb) == 0.0,
        "syntax_6_of_6": int(syntax_passed) >= 6,
    }
    isolation_checks = {
        "holdout_touched_false": not bool(holdout_touched),
        "eval_leak_zero": bool(eval_leak_zero),
        "external_ai_calls_phase_b_zero": int(external_ai_calls_phase_b) == 0,
    }

    arm_b_probe_ok = (
        True
        if not require_arm_b_probe_rate_ge_050
        else (arm_b_overall_effective_probe_rate is not None and float(arm_b_overall_effective_probe_rate) >= 0.50)
    )
    arm_a_meets = int(arm_a_solved) >= 4 and int(arm_a_non_poly) >= 2
    arm_b_meets = int(arm_b_solved) >= 4 and int(arm_b_non_poly) >= 2 and arm_b_probe_ok
    arm_b_strictly_beats_arm_a = (int(arm_b_solved), int(arm_b_non_poly)) > (int(arm_a_solved), int(arm_a_non_poly))

    # Winner selection per RFC §5: prefer Arm B on tie or higher score (when probe gate ok if required)
    if (int(arm_b_solved), int(arm_b_non_poly)) >= (int(arm_a_solved), int(arm_a_non_poly)):
        winner_arm = "Arm_B_With_REPL"
        best_solved = int(arm_b_solved)
        best_non_poly = int(arm_b_non_poly)
        winner_meets = arm_b_meets
    else:
        winner_arm = "Arm_A_No_REPL"
        best_solved = int(arm_a_solved)
        best_non_poly = int(arm_a_non_poly)
        winner_meets = arm_a_meets

    best_arm_meets = arm_a_meets or arm_b_meets
    cond2_ok = all(qlora_and_hygiene.values())
    cond3_ok = all(isolation_checks.values())
    verdict = "GO" if (cond2_ok and cond3_ok and winner_meets) else "NO-GO"

    details: dict[str, Any] = {
        **qlora_and_hygiene,
        **isolation_checks,
        "best_arm_train_ge_4": best_solved >= 4,
        "best_arm_non_poly_ge_2": best_non_poly >= 2,
    }
    if require_arm_b_probe_rate_ge_050:
        details["arm_b_effective_probe_rate_ge_050"] = arm_b_probe_ok

    return {
        "verdict": verdict,
        "step0_pass": verdict == "GO",
        "winner_arm": winner_arm,
        "arm_b_strictly_beats_arm_a": arm_b_strictly_beats_arm_a,
        "best_arm_train_solved": best_solved,
        "best_arm_non_poly_solved": best_non_poly,
        "arm_a_meets_threshold": arm_a_meets,
        "arm_b_meets_threshold": arm_b_meets,
        "cond2_qlora_and_hygiene_pass": cond2_ok,
        "cond3_isolation_pass": cond3_ok,
        "cond4_best_arm_train_and_non_poly_pass": best_arm_meets and winner_meets,
        "details": details,
    }


def evaluate_r2e_step0_gate(
    *,
    qlora_finite_loss: bool,
    qlora_nonzero_grad: bool,
    lora_scale0_diff: float,
    ckpt_exact: bool,
    peak_proc_mb: float,
    syntax_passed: int,
    holdout_touched: bool,
    eval_leak_zero: bool,
    external_ai_calls_phase_b: int,
    z3_reverified_count: int,
    arm_a_solved: int,
    arm_a_non_poly: int,
    arm_a_think_closed_rate: float,
    arm_b_solved: int,
    arm_b_non_poly: int,
    arm_b_turn3_think_closed_rate: float,
    peak_proc_cap_mb: float = 36864.0,
) -> dict[str, Any]:
    """Evaluate strict RFC_R2E §3.3 Colab A100 Step 0 quantitative Go / No-Go gate."""
    qlora_and_hygiene = {
        "qlora_finite_loss": bool(qlora_finite_loss),
        "qlora_nonzero_grad": bool(qlora_nonzero_grad),
        "lora_scale0_diff_zero": float(lora_scale0_diff) == 0.0,
        "ckpt_exact": bool(ckpt_exact),
        "peak_proc_le_36864": float(peak_proc_mb) <= float(peak_proc_cap_mb),
        "syntax_6_of_6": int(syntax_passed) >= 6,
    }
    isolation_checks = {
        "holdout_touched_false": not bool(holdout_touched),
        "eval_leak_zero": bool(eval_leak_zero),
        "external_ai_calls_phase_b_zero": int(external_ai_calls_phase_b) == 0,
        "z3_reverified_8_of_8": int(z3_reverified_count) >= 8,
    }

    arm_a_meets = (
        int(arm_a_solved) >= 4
        and int(arm_a_non_poly) >= 2
        and float(arm_a_think_closed_rate) >= 0.75
    )
    arm_b_meets = (
        int(arm_b_solved) >= 4
        and int(arm_b_non_poly) >= 2
        and float(arm_b_turn3_think_closed_rate) >= 0.75
    )
    arm_b_strictly_beats_arm_a = (int(arm_b_solved), int(arm_b_non_poly)) > (int(arm_a_solved), int(arm_a_non_poly))

    if (int(arm_b_solved), int(arm_b_non_poly)) > (int(arm_a_solved), int(arm_a_non_poly)):
        winner_arm = "Arm_B_With_REPL"
        best_solved = int(arm_b_solved)
        best_non_poly = int(arm_b_non_poly)
        best_think_rate = float(arm_b_turn3_think_closed_rate)
        winner_meets = arm_b_meets
    elif (int(arm_a_solved), int(arm_a_non_poly)) > (int(arm_b_solved), int(arm_b_non_poly)):
        winner_arm = "Arm_A_No_REPL"
        best_solved = int(arm_a_solved)
        best_non_poly = int(arm_a_non_poly)
        best_think_rate = float(arm_a_think_closed_rate)
        winner_meets = arm_a_meets
    else:
        # Tie on (solved, non_poly): prefer Arm B unless only Arm A meets the think-closure threshold
        if arm_a_meets and not arm_b_meets:
            winner_arm = "Arm_A_No_REPL"
            best_solved = int(arm_a_solved)
            best_non_poly = int(arm_a_non_poly)
            best_think_rate = float(arm_a_think_closed_rate)
            winner_meets = arm_a_meets
        else:
            winner_arm = "Arm_B_With_REPL"
            best_solved = int(arm_b_solved)
            best_non_poly = int(arm_b_non_poly)
            best_think_rate = float(arm_b_turn3_think_closed_rate)
            winner_meets = arm_b_meets

    cond2_ok = all(qlora_and_hygiene.values())
    cond3_ok = all(isolation_checks.values())
    verdict = "GO" if (cond2_ok and cond3_ok and winner_meets) else "NO-GO"

    return {
        "verdict": verdict,
        "step0_pass": verdict == "GO",
        "winner_arm": winner_arm,
        "arm_b_strictly_beats_arm_a": arm_b_strictly_beats_arm_a,
        "best_arm_train_solved": best_solved,
        "best_arm_non_poly_solved": best_non_poly,
        "best_arm_natural_think_closed_rate": round(best_think_rate, 4),
        "arm_a_meets_threshold": arm_a_meets,
        "arm_b_meets_threshold": arm_b_meets,
        "cond2_qlora_and_hygiene_pass": cond2_ok,
        "cond3_isolation_pass": cond3_ok,
        "cond4_best_arm_breakthrough_pass": winner_meets,
        "details": {
            **qlora_and_hygiene,
            **isolation_checks,
            "best_arm_train_ge_4": best_solved >= 4,
            "best_arm_non_poly_ge_2": best_non_poly >= 2,
            "best_arm_think_closed_rate_ge_075": best_think_rate >= 0.75,
        },
    }
