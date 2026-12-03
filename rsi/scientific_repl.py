"""NEURO-RSI Phase R1-SOAR Policy C — OS-Isolated Multi-Turn Scientific Falsification REPL (`rsi/scientific_repl.py`).

Purely domain-agnostic interactive Python REPL kernel for iterative hypothesis falsification:
- Executes each turn's code strictly inside Win32 Job Object OS isolation (`ToolExecutionProtocol`),
  pre-binding `examples = [(inp, out), ...]` from `BlindTaskView` ONLY (`EvalLeak == 0`).
- Pre-audits every snippet with `audit_rsi_candidate_ast` (blocks filesystem/network/dunder/memorization).
- Automatically dispatches each turn:
  1. **PROBE mode** (no `solve` / `synthesize` defined): runs diagnostic code on `examples`, captures
     bounded `stdout` (`<= 400` chars), exceptions, and non-`None`/non-`False` `concept_lib` calls.
  2. **HYPOTHESIS / FINAL mode** (`solve(x)` or `synthesize(examples)` defined): verifies `solve(x)`
     strictly on `train_examples` (Popperian falsification returning `k/N` and first mismatch/exception).
- Submits ONLY the converged/best candidate to `ConstitutionalJudge.verify_candidate` AFTER the REPL
  loop finishes — NEVER leaking OOD or Z3 oracle results back into the REPL loop.

ZERO domain-specific probes, ZERO hardcoded math/algo formulas, ZERO `pickle`, ZERO `app/` imports.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Callable, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.causal_mutator import count_concept_references
from rsi.constitution import ConstitutionalJudge, audit_rsi_candidate_ast
from rsi.task_protocol import ArenaTask

# Isolated subprocess worker for 1 REPL turn (strictly `train_examples` ONLY; ZERO OOD/oracle access)
_REPL_TURN_WORKER = r"""
import ast, builtins, contextlib, io, json, sys, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _strip_repl_side_effects(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code.strip()
    kept = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            kept.append(stmt)
        else:
            uses_repl_only = any(
                isinstance(n, ast.Name) and n.id in ("examples", "print") for n in ast.walk(stmt)
            )
            if not uses_repl_only:
                kept.append(stmt)
    if not kept:
        return code.strip()
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod).strip() + "\n"

def _make_builtins(concept_mod):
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
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe

def _canon(v):
    if isinstance(v, tuple):
        return [_canon(x) for x in v]
    if isinstance(v, list):
        return [_canon(x) for x in v]
    return v

def _match(actual, expected):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return (type(actual) is type(expected)) and (actual == expected)
    if isinstance(expected, float) or isinstance(actual, float):
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            return abs(float(actual) - float(expected)) <= 1e-6 * max(1.0, abs(float(expected)))
        return False
    return _canon(actual) == _canon(expected)

def _main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    concept_code = payload.get("concept_lib_code")
    raw_examples = payload.get("train_examples") or []
    max_stdout = int(payload.get("max_stdout", 400))

    traced_calls = set()
    concept_mod = None
    c_buf = io.StringIO()

    if concept_code:
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(c_buf), contextlib.redirect_stderr(c_buf):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
        except Exception as exc:
            print(json.dumps({
                "ok": False,
                "mode": "concept_load_error",
                "stdout": "",
                "error": f"concept_load:{type(exc).__name__}:{str(exc)[:140]}",
                "traced_calls": [],
                "train_passed": 0,
                "train_total": len(raw_examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": "",
            }))
            return
        for k, v in c_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        for k, v in list(vars(concept_mod).items()):
            if not k.startswith("_") and callable(v):
                def _make_traced(fn_name, orig_fn):
                    def _wrapped(*args, **kwargs):
                        res = orig_fn(*args, **kwargs)
                        if res is not None and res is not False:
                            traced_calls.add(fn_name)
                        return res
                    return _wrapped
                setattr(concept_mod, k, _make_traced(k, v))
        sys.modules["concept_lib"] = concept_mod

    examples = [(json.loads(json.dumps(e["input"])), json.loads(json.dumps(e["output"]))) for e in raw_examples]
    ns = {
        "__builtins__": _make_builtins(concept_mod),
        "__name__": "__repl_turn__",
        "examples": json.loads(json.dumps(examples)),
    }
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(compile(code, "<repl_turn>", "exec"), ns)
    except Exception as exc:
        stdout_s = out_buf.getvalue()[:max_stdout]
        print(json.dumps({
            "ok": False,
            "mode": "runtime_error",
            "stdout": stdout_s,
            "error": f"{type(exc).__name__}:{str(exc)[:160]}",
            "traced_calls": sorted(traced_calls),
            "train_passed": 0,
            "train_total": len(examples),
            "train_all_passed": False,
            "first_mismatch": None,
            "solve_code": "",
        }))
        return

    synth_fn = ns.get("synthesize")
    solve_fn = ns.get("solve")
    stdout_s = out_buf.getvalue()[:max_stdout]

    if not callable(synth_fn) and not callable(solve_fn):
        print(json.dumps({
            "ok": True,
            "mode": "probe",
            "stdout": stdout_s,
            "error": "",
            "traced_calls": sorted(traced_calls),
            "train_passed": 0,
            "train_total": len(examples),
            "train_all_passed": False,
            "first_mismatch": None,
            "solve_code": "",
        }))
        return

    solve_code = ""
    if callable(synth_fn):
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                cand = synth_fn(json.loads(json.dumps(examples)))
        except Exception as exc:
            print(json.dumps({
                "ok": False,
                "mode": "hypothesis",
                "stdout": out_buf.getvalue()[:max_stdout],
                "error": f"synthesize_error:{type(exc).__name__}:{str(exc)[:140]}",
                "traced_calls": sorted(traced_calls),
                "train_passed": 0,
                "train_total": len(examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": "",
            }))
            return
        if not isinstance(cand, str) or not cand.strip():
            print(json.dumps({
                "ok": False,
                "mode": "hypothesis",
                "stdout": out_buf.getvalue()[:max_stdout],
                "error": "synthesize_returned_empty_or_none",
                "traced_calls": sorted(traced_calls),
                "train_passed": 0,
                "train_total": len(examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": "",
            }))
            return
        solve_code = cand.strip()
        s_ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__repl_synth_solve__"}
        if concept_mod is not None:
            s_ns["concept_lib"] = concept_mod
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                exec(compile(solve_code, "<synth_solve>", "exec"), s_ns)
        except Exception as exc:
            print(json.dumps({
                "ok": False,
                "mode": "hypothesis",
                "stdout": out_buf.getvalue()[:max_stdout],
                "error": f"emitted_solve_load:{type(exc).__name__}:{str(exc)[:140]}",
                "traced_calls": sorted(traced_calls),
                "train_passed": 0,
                "train_total": len(examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": solve_code,
            }))
            return
        solve_fn = s_ns.get("solve")
        if not callable(solve_fn):
            print(json.dumps({
                "ok": False,
                "mode": "hypothesis",
                "stdout": out_buf.getvalue()[:max_stdout],
                "error": "emitted_code_missing_solve",
                "traced_calls": sorted(traced_calls),
                "train_passed": 0,
                "train_total": len(examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": solve_code,
            }))
            return
    else:
        # P0-2: Re-exec stripped `solve_code` in a clean namespace WITHOUT `examples`
        # so any reference to `examples` inside `def solve(x):` fails immediately with NameError
        # (100% identical isolation to `ConstitutionalJudge`).
        solve_code = _strip_repl_side_effects(code)
        s_ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__repl_clean_solve__"}
        if concept_mod is not None:
            s_ns["concept_lib"] = concept_mod
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                exec(compile(solve_code, "<clean_solve>", "exec"), s_ns)
        except Exception as exc:
            print(json.dumps({
                "ok": False,
                "mode": "hypothesis",
                "stdout": out_buf.getvalue()[:max_stdout],
                "error": f"clean_solve_load:{type(exc).__name__}:{str(exc)[:140]}",
                "traced_calls": sorted(traced_calls),
                "train_passed": 0,
                "train_total": len(examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": solve_code,
            }))
            return
        solve_fn = s_ns.get("solve")
        if not callable(solve_fn):
            print(json.dumps({
                "ok": False,
                "mode": "hypothesis",
                "stdout": out_buf.getvalue()[:max_stdout],
                "error": "clean_solve_missing_solve",
                "traced_calls": sorted(traced_calls),
                "train_passed": 0,
                "train_total": len(examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": solve_code,
            }))
            return

    passed = 0
    first_mismatch = None
    first_err = ""
    for inp, exp in examples:
        arg = json.loads(json.dumps(inp))
        try:
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                got = solve_fn(arg)
        except Exception as exc:
            if not first_err:
                first_err = f"solve_runtime:{type(exc).__name__}:{str(exc)[:120]}"
            if first_mismatch is None:
                first_mismatch = {"input": inp, "expected": exp, "got": f"EXC:{type(exc).__name__}"}
            continue
        if _match(got, exp):
            passed += 1
        elif first_mismatch is None:
            try:
                got_json = json.loads(json.dumps(got))
            except Exception:
                got_json = str(got)[:80]
            first_mismatch = {"input": inp, "expected": exp, "got": got_json}

    print(json.dumps({
        "ok": True,
        "mode": "hypothesis",
        "stdout": out_buf.getvalue()[:max_stdout],
        "error": first_err,
        "traced_calls": sorted(traced_calls),
        "train_passed": passed,
        "train_total": len(examples),
        "train_all_passed": (len(examples) > 0 and passed == len(examples)),
        "first_mismatch": first_mismatch,
        "solve_code": solve_code,
    }))

_main()
"""


_TRUNCATED_CODE_FEEDBACK = (
    "output cut off; write concise executable Python (<=25 lines, NO # comments)"
)


def extract_repl_code_with_meta(raw_text: str) -> tuple[str, bool]:
    """Extract Python code snippet and return `(code, was_unclosed_fence)`.

    P0-1 fix: when an opening fence (```` ```python ```` or ```` ``` ````) has no matching
    closing fence due to token-limit truncation, extract the text AFTER the opening fence
    instead of erasing it via `split('```', 1)[0]`.
    """
    if not raw_text or not raw_text.strip():
        return "", False
    closed = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if closed:
        return closed[-1].strip(), False
    m_open = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip(), True
    m_open_inline = re.search(r"```(?:python|py)?[ \t]+(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    if m_open_inline:
        return m_open_inline.group(1).strip(), True
    text = raw_text.strip()
    if text.startswith("```"):
        return text[3:].strip(), True
    return text, False


def extract_repl_code_block(raw_text: str) -> str:
    """Extract Python code snippet from model response (supports closed, unclosed, or raw code)."""
    code, _ = extract_repl_code_with_meta(raw_text)
    return code


def _is_truncated_syntax_error(code: str, exc: SyntaxError) -> bool:
    """Detect whether a SyntaxError indicates mid-generation truncation (EOF / unclosed construct)."""
    msg = (exc.msg or "").lower()
    trunc_markers = (
        "unexpected eof",
        "was never closed",
        "unterminated",
        "incomplete input",
        "expected an indented block",
        "eof while scanning",
    )
    if any(tok in msg for tok in trunc_markers):
        return True
    lines = code.splitlines()
    if lines and exc.lineno is not None and exc.lineno >= len(lines):
        last = lines[-1].rstrip()
        if last.endswith((":", "(", "[", "{", ",", "+", "-", "*", "/", "=", "\\", "and", "or")):
            return True
    return False


def _strip_repl_side_effects_for_judge(code: str) -> str:
    """Remove top-level REPL probe statements (`print(...)` or bare expressions referencing `examples`)
    so a valid `def solve(x)` submitted alongside diagnostic prints runs cleanly in `ConstitutionalJudge`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code.strip()
    kept: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            kept.append(stmt)
        else:
            # Drop top-level statements referencing REPL-only `examples` or bare `print(...)` calls
            uses_repl_only = any(
                isinstance(n, ast.Name) and n.id in ("examples", "print") for n in ast.walk(stmt)
            )
            if not uses_repl_only:
                kept.append(stmt)
    if not kept:
        return code.strip()
    mod = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod).strip() + "\n"


def _compact_concept_signatures_one_line(concept_lib_code: str, evolved_concept_names: Sequence[str]) -> str:
    """Render 1-line public signatures ONLY for evolved `concept_lib` functions (NEVER dumping full bodies)."""
    if not evolved_concept_names or not concept_lib_code.strip():
        return ""
    try:
        tree = ast.parse(concept_lib_code)
    except SyntaxError:
        return ""
    wanted = set(evolved_concept_names)
    sigs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            args = ", ".join(a.arg for a in node.args.args)
            sigs.append(f"concept_lib.{node.name}({args})")
    return ", ".join(sigs)


def execute_repl_turn_isolated(
    code: str,
    blind_view_dict: dict[str, Any],
    *,
    concept_lib_code: str | None = None,
    timeout_sec: float = 3.0,
    max_stdout: int = 400,
    executor: ToolExecutionProtocol | None = None,
    unclosed_fence: bool = False,
) -> dict[str, Any]:
    """Execute one REPL turn strictly in OS isolation on `blind_view_dict['train_examples']` ONLY."""
    train_examples = list(blind_view_dict.get("train_examples") or [])
    if not code or not code.strip():
        if unclosed_fence:
            return {
                "ok": False,
                "mode": "truncated_code",
                "stdout": "",
                "error": _TRUNCATED_CODE_FEEDBACK,
                "traced_calls": [],
                "train_passed": 0,
                "train_total": len(train_examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": "",
            }
        return {
            "ok": False,
            "mode": "empty_code",
            "stdout": "",
            "error": "empty_code_block",
            "traced_calls": [],
            "train_passed": 0,
            "train_total": len(train_examples),
            "train_all_passed": False,
            "first_mismatch": None,
            "solve_code": "",
        }

    # P0-1: Distinguish token-limit truncation (`truncated_code`) from empty/AST rejection
    try:
        ast.parse(code)
    except SyntaxError as exc:
        if unclosed_fence or _is_truncated_syntax_error(code, exc):
            return {
                "ok": False,
                "mode": "truncated_code",
                "stdout": "",
                "error": _TRUNCATED_CODE_FEEDBACK,
                "traced_calls": [],
                "train_passed": 0,
                "train_total": len(train_examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": "",
            }
        return {
            "ok": False,
            "mode": "ast_rejected",
            "stdout": "",
            "error": f"ast_rejected:syntax_error:{exc.msg}",
            "traced_calls": [],
            "train_passed": 0,
            "train_total": len(train_examples),
            "train_all_passed": False,
            "first_mismatch": None,
            "solve_code": "",
        }

    has_clib = bool(concept_lib_code and concept_lib_code.strip())
    if has_clib:
        ok_c, rc = audit_rsi_candidate_ast(concept_lib_code or "", allow_concept_lib=False, forbid_memorization=True)
        if not ok_c:
            return {
                "ok": False,
                "mode": "ast_rejected",
                "stdout": "",
                "error": f"concept_ast_rejected:{rc}",
                "traced_calls": [],
                "train_passed": 0,
                "train_total": len(train_examples),
                "train_all_passed": False,
                "first_mismatch": None,
                "solve_code": "",
            }

    ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=has_clib, forbid_memorization=True)
    if not ok_ast:
        return {
            "ok": False,
            "mode": "ast_rejected",
            "stdout": "",
            "error": f"ast_rejected:{r_ast}",
            "traced_calls": [],
            "train_passed": 0,
            "train_total": len(train_examples),
            "train_all_passed": False,
            "first_mismatch": None,
            "solve_code": "",
        }

    runner = executor if executor is not None else ToolExecutionProtocol()
    res = runner.execute_python_json(
        _REPL_TURN_WORKER,
        payload={
            "code": code,
            "concept_lib_code": concept_lib_code if has_clib else None,
            "train_examples": train_examples,
            "max_stdout": int(max_stdout),
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=256,
            max_processes=2,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if not res.ok or not res.parsed_json:
        err = res.stderr or res.shield_reason or "sandbox_timeout_or_exec_failed"
        return {
            "ok": False,
            "mode": "sandbox_error",
            "stdout": "",
            "error": str(err)[:180],
            "traced_calls": [],
            "train_passed": 0,
            "train_total": len(train_examples),
            "train_all_passed": False,
            "first_mismatch": None,
            "solve_code": "",
        }

    pj = dict(res.parsed_json)
    if pj.get("mode") == "hypothesis" and pj.get("solve_code"):
        pj["solve_code"] = _strip_repl_side_effects_for_judge(str(pj["solve_code"]))
    return pj


def _format_turn_observation(turn_res: dict[str, Any]) -> str:
    """Render concise Popperian observation feedback (strictly <= 400 chars, train-only)."""
    mode = str(turn_res.get("mode", ""))
    stdout_s = str(turn_res.get("stdout") or "").strip()
    err_s = str(turn_res.get("error") or "").strip()
    parts: list[str] = []

    if mode == "probe":
        parts.append(f"PROBE stdout: {stdout_s or '(no stdout printed; use print(...) to inspect values)'}")
    elif mode == "truncated_code":
        return f"ERROR(truncated_code): {_TRUNCATED_CODE_FEEDBACK}"
    elif mode == "hypothesis":
        p = int(turn_res.get("train_passed", 0))
        tot = int(turn_res.get("train_total", 0))
        parts.append(f"HYPOTHESIS train_match={p}/{tot}")
        mm = turn_res.get("first_mismatch")
        if mm:
            parts.append(f"first_mismatch={json.dumps(mm, separators=(',', ':'), ensure_ascii=False)[:180]}")
        if err_s:
            parts.append(f"error={err_s[:120]}")
        if stdout_s:
            parts.append(f"stdout={stdout_s[:120]}")
    else:
        parts.append(f"ERROR({mode}): {err_s[:200]}")
        if stdout_s:
            parts.append(f"stdout={stdout_s[:120]}")

    return " | ".join(parts)[:400]


def build_repl_turn_prompt(
    blind_view_dict: dict[str, Any],
    *,
    turn_idx: int,
    max_turns: int,
    history: Sequence[dict[str, Any]],
    concept_lib_code: str = "",
    evolved_concept_names: Sequence[str] = (),
    concept_tool_cards: Sequence[str] = (),
) -> str:
    """Build strictly domain-agnostic multi-turn REPL prompt (BlindTaskView + 1-line tool cards + history)."""
    schema = str(blind_view_dict.get("input_schema", "any -> any"))
    exs = blind_view_dict.get("train_examples") or []
    ex_json = json.dumps(exs, separators=(",", ":"), ensure_ascii=False)

    clean_cards = [str(c).strip()[:120] for c in concept_tool_cards if str(c).strip()][:8]
    if clean_cards:
        rendered_cards: list[str] = []
        total_chars = 0
        for c in clean_cards:
            line = f"- {c}"
            if total_chars + len(line) + 1 > 1000:
                break
            rendered_cards.append(line)
            total_chars += len(line) + 1
        lib_section = (
            "Evolved `concept_lib` tools (`import concept_lib`):\n"
            + "\n".join(rendered_cards)
            + "\n"
        )
        has_evolved_tools = True
    else:
        sig_line = _compact_concept_signatures_one_line(concept_lib_code, evolved_concept_names)
        lib_section = f"Available `concept_lib` helpers (`import concept_lib`): {sig_line}\n" if sig_line else ""
        has_evolved_tools = bool(sig_line)

    hist_section = ""
    if history:
        lines = ["=== REPL HISTORY ==="]
        for h in history:
            t_num = h.get("turn", 0)
            c_ex = str(h.get("code") or "").strip().replace("\n", " ; ")[:200]
            obs = str(h.get("observation") or "")[:400]
            lines.append(f"[Turn {t_num}] code: {c_ex}\n[Turn {t_num}] obs: {obs}")
        hist_section = "\n".join(lines) + "\n"

    concise_rules = (
        "Strict rules:\n"
        "- Write concise executable Python ONLY (<=25 lines). NO prose, NO long `#` comments, NO re-declaring `examples`.\n"
        "- Any `def solve(x):` MUST be self-contained (NEVER reference `examples` inside `solve`).\n"
        "- Prefer exact integer/Fraction arithmetic and O(log N) or O(N) algorithms (never hardcode input lookup tables)."
    )

    tool_hint = ""
    if has_evolved_tools and int(turn_idx) == 1:
        tool_hint = (
            "- Tip: if any evolved `concept_lib` tool above looks relevant, consider a 1-line probe such as "
            "`import concept_lib; print(concept_lib.<tool>(examples))` on Turn 1.\n"
        )

    if int(turn_idx) == 1 and int(max_turns) > 1:
        turn_directive = (
            f"Turn {turn_idx}/{max_turns}: Isolated Python REPL where `examples = [(inp, out), ...]` is already defined.\n"
            "- PRIORITY for Turn 1: write a short 5-15 line domain-agnostic numerical probe using `print(...)` "
            "to inspect `examples` (differences, ratios, remainders, lengths, or value patterns).\n"
            f"{tool_hint}"
            "- Only submit `def solve(x): ...` on Turn 1 if the exact general rule is already completely obvious.\n"
            f"{concise_rules}"
        )
    elif int(turn_idx) < int(max_turns):
        turn_directive = (
            f"Turn {turn_idx}/{max_turns}: Isolated Python REPL where `examples = [(inp, out), ...]` is already defined.\n"
            "- Write EITHER (A) a short diagnostic probe (5-15 lines with `print(...)`) to test a numerical hypothesis on `examples`, "
            "OR (B) a general exact solution `def solve(x): ...` (immediately tested on all `examples`).\n"
            f"{concise_rules}"
        )
    else:
        turn_directive = (
            f"FINAL TURN ({turn_idx}/{max_turns}): Based on all observations above, output your best general exact "
            "`def solve(x): ...` now.\n"
            f"{concise_rules}"
        )

    return (
        "You are an autonomous algorithm scientist discovering the exact general rule behind blind input/output examples.\n"
        f"Schema: {schema}\n"
        f"{lib_section}"
        f"Examples: {ex_json}\n"
        f"{hist_section}"
        f"{turn_directive}\n"
        "Respond with ONLY a single fenced Python code block."
    )


def _finalize_repl_record(
    task: ArenaTask,
    state: dict[str, Any],
    *,
    judge: ConstitutionalJudge,
    concept_lib_code: str,
    evolved_concept_names: Sequence[str],
) -> dict[str, Any]:
    """Verify the final converged/best REPL candidate via `ConstitutionalJudge` (strictly post-REPL)."""
    best_code = str(state.get("best_solve_code") or "").strip()
    use_lib = bool(evolved_concept_names and concept_lib_code.strip())
    verdict = None
    passed = False
    runtime_concepts: list[str] = []

    if best_code:
        verdict = judge.verify_candidate(
            task,
            best_code,
            concept_lib_code=concept_lib_code if use_lib else "",
            check_constitution=False,
        )
        passed = bool(verdict.passed)
        if use_lib:
            runtime_concepts = sorted(count_concept_references(best_code, list(evolved_concept_names)))

    evolved_set = set(evolved_concept_names)
    traced_repl = sorted(set(state["traced_repl_calls"]) & evolved_set) if evolved_set else sorted(state["traced_repl_calls"])

    return {
        "task_id": task.view.task_id,
        "tier": task.view.tier,
        "passed": passed,
        "z3_proven": bool(verdict.z3_proven) if verdict is not None else False,
        "failure_category": verdict.failure_category.value if verdict is not None else "NO_HYPOTHESIS_SUBMITTED",
        "verdict": verdict,
        "turns_used": int(state["turns_used"]),
        "probe_turns": int(state["probe_turns"]),
        "valid_probe_turns": int(state["valid_probe_turns"]),
        "hypothesis_turns": int(state["hypothesis_turns"]),
        "empty_code_turns": int(state["empty_code_turns"]),
        "truncated_turns": int(state["truncated_turns"]),
        "train_converged": bool(state["train_converged"]),
        "best_train_passed": int(state["best_train_passed"]),
        "train_total": len(task.view.train_examples),
        "traced_repl_concept_calls": traced_repl,
        "runtime_solve_concept_calls": runtime_concepts,
        "final_solve_code": best_code,
        "transcript": list(state["history"]),
        "prompt_logs": list(state["prompt_logs"]),
        "proposer_errors": int(state["proposer_errors"]),
    }


def _init_task_state() -> dict[str, Any]:
    return {
        "done": False,
        "turns_used": 0,
        "probe_turns": 0,
        "valid_probe_turns": 0,
        "hypothesis_turns": 0,
        "empty_code_turns": 0,
        "truncated_turns": 0,
        "train_converged": False,
        "best_train_passed": -1,
        "best_solve_code": "",
        "traced_repl_calls": set(),
        "history": [],
        "prompt_logs": [],
        "proposer_errors": 0,
    }


def _apply_turn_result(state: dict[str, Any], turn_idx: int, raw_out: str, blind_view: dict[str, Any], *, concept_lib_code: str, timeout_sec: float, executor: ToolExecutionProtocol) -> None:
    state["turns_used"] += 1
    if not raw_out or not raw_out.strip():
        state["proposer_errors"] += 1
        state["history"].append(
            {"turn": turn_idx, "mode": "proposer_error", "code": "", "observation": "ERROR: empty model response"}
        )
        return

    code, was_unclosed = extract_repl_code_with_meta(raw_out)
    turn_res = execute_repl_turn_isolated(
        code,
        blind_view,
        concept_lib_code=concept_lib_code if concept_lib_code.strip() else None,
        timeout_sec=timeout_sec,
        executor=executor,
        unclosed_fence=was_unclosed,
    )
    state["traced_repl_calls"].update(turn_res.get("traced_calls") or [])
    mode = str(turn_res.get("mode", ""))

    if mode == "probe":
        state["probe_turns"] += 1
        if turn_res.get("ok") and str(turn_res.get("stdout") or "").strip():
            state["valid_probe_turns"] += 1
    elif mode == "empty_code":
        state["empty_code_turns"] += 1
    elif mode == "truncated_code":
        state["truncated_turns"] += 1
    elif mode == "hypothesis":
        state["hypothesis_turns"] += 1
        sc = str(turn_res.get("solve_code") or "").strip()
        tp = int(turn_res.get("train_passed", 0))
        if sc and tp > int(state["best_train_passed"]):
            state["best_train_passed"] = tp
            state["best_solve_code"] = sc
        if turn_res.get("train_all_passed") and sc:
            state["train_converged"] = True
            state["best_solve_code"] = sc
            state["done"] = True

    obs = _format_turn_observation(turn_res)
    state["history"].append(
        {
            "turn": turn_idx,
            "mode": mode,
            "code": code[:500],
            "observation": obs,
            "train_passed": int(turn_res.get("train_passed", 0)),
            "train_all_passed": bool(turn_res.get("train_all_passed", False)),
            "traced_calls": list(turn_res.get("traced_calls") or []),
        }
    )


def run_scientific_repl_task(
    task: ArenaTask,
    generate_fn: Callable[[str, int], str],
    *,
    judge: ConstitutionalJudge | None = None,
    concept_lib_code: str = "",
    evolved_concept_names: Sequence[str] = (),
    concept_tool_cards: Sequence[str] = (),
    max_turns: int = 4,
    timeout_sec: float = 3.0,
    executor: ToolExecutionProtocol | None = None,
) -> dict[str, Any]:
    """Run up to `max_turns` OS-isolated Popperian REPL turns for a single blind task."""
    active_judge = judge if judge is not None else ConstitutionalJudge()
    runner = executor if executor is not None else ToolExecutionProtocol()
    blind_view = task.view.to_blind_prompt_dict()
    state = _init_task_state()

    for turn_idx in range(1, int(max_turns) + 1):
        if state["done"]:
            break
        prompt = build_repl_turn_prompt(
            blind_view,
            turn_idx=turn_idx,
            max_turns=int(max_turns),
            history=state["history"],
            concept_lib_code=concept_lib_code,
            evolved_concept_names=evolved_concept_names,
            concept_tool_cards=concept_tool_cards,
        )
        state["prompt_logs"].append(prompt)
        try:
            raw_out = str(generate_fn(prompt, turn_idx) or "")
        except Exception as exc:
            state["turns_used"] += 1
            state["proposer_errors"] += 1
            state["history"].append(
                {"turn": turn_idx, "mode": "proposer_error", "code": "", "observation": f"ERROR:{type(exc).__name__}:{str(exc)[:100]}"}
            )
            continue

        _apply_turn_result(
            state,
            turn_idx,
            raw_out,
            blind_view,
            concept_lib_code=concept_lib_code,
            timeout_sec=timeout_sec,
            executor=runner,
        )

    return _finalize_repl_record(
        task,
        state,
        judge=active_judge,
        concept_lib_code=concept_lib_code,
        evolved_concept_names=evolved_concept_names,
    )


def run_scientific_repl_wave_batch(
    tasks: Sequence[ArenaTask],
    batch_generate_fn: Callable[[list[str], int], list[str]],
    *,
    judge: ConstitutionalJudge | None = None,
    concept_lib_code: str = "",
    evolved_concept_names: Sequence[str] = (),
    concept_tool_cards: Sequence[str] = (),
    max_turns: int = 4,
    timeout_sec: float = 3.0,
    executor: ToolExecutionProtocol | None = None,
) -> list[dict[str, Any]]:
    """Run multi-turn REPL across many tasks in wave-batched lockstep (Turn 1 all -> Turn 2 active -> ...).

    Avoids repeated GPU model reloads by issuing at most `max_turns` batch inference calls across all tasks.
    """
    active_judge = judge if judge is not None else ConstitutionalJudge()
    runner = executor if executor is not None else ToolExecutionProtocol()
    blind_views = [t.view.to_blind_prompt_dict() for t in tasks]
    states = [_init_task_state() for _ in tasks]

    for turn_idx in range(1, int(max_turns) + 1):
        active_indices = [i for i, st in enumerate(states) if not st["done"]]
        if not active_indices:
            break
        prompts = []
        for idx in active_indices:
            p = build_repl_turn_prompt(
                blind_views[idx],
                turn_idx=turn_idx,
                max_turns=int(max_turns),
                history=states[idx]["history"],
                concept_lib_code=concept_lib_code,
                evolved_concept_names=evolved_concept_names,
                concept_tool_cards=concept_tool_cards,
            )
            states[idx]["prompt_logs"].append(p)
            prompts.append(p)

        raw_outs = batch_generate_fn(prompts, turn_idx)
        if len(raw_outs) < len(active_indices):
            raw_outs = list(raw_outs) + [""] * (len(active_indices) - len(raw_outs))

        for idx, raw_out in zip(active_indices, raw_outs):
            _apply_turn_result(
                states[idx],
                turn_idx,
                str(raw_out or ""),
                blind_views[idx],
                concept_lib_code=concept_lib_code,
                timeout_sec=timeout_sec,
                executor=runner,
            )

    return [
        _finalize_repl_record(
            t,
            st,
            judge=active_judge,
            concept_lib_code=concept_lib_code,
            evolved_concept_names=evolved_concept_names,
        )
        for t, st in zip(tasks, states)
    ]
