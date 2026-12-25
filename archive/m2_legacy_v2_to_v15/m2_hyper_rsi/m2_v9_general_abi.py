"""Phase M2-v9: General Python Function Synthesis & Non-Prompt Execution-Graph RSI ABI.

Domain-agnostic 2nd-order RSI harness supporting arbitrary Python tasks (strings, math, dicts,
tuples, lists, recursion, data structures, algorithms) across MBPP, HumanEval, list_functions,
and 1D-ARC under ONE universal unit-test interface:
  - Immutable host-owned 1st-order prompt shared identically across ALL arms (zero prompt edits).
  - Pure-stdlib Win32 Job Object isolated 2nd-order module `meta_graph_v9.py` (<= 600 lines,
    zero benchmark/domain vocabulary, exact 5 functions):
      1. `init_episode(meta_cfg: dict) -> dict`
      2. `propose_pre_llm_candidates(state: dict, task_view: dict, max_candidates: int) -> dict`
      3. `select_reflexion_parent(state: dict, task_view: dict, archive: list[dict], llm_step: int) -> dict`
      4. `propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict`
      5. `on_task_finished(state: dict, task_view: dict, archive: list[dict]) -> dict`

Strict GEMINI.md Rule 6 Guarantees:
  - Mechanical equal primitive budgets on EVERY task and EVERY arm (`llm_calls_used <= budget_llm`,
    `sandbox_evals_used <= budget_eval`; every executed candidate costs exactly 1 sandbox eval).
  - Zero hidden-test leakage: `hidden_test_code` is NEVER exposed to `meta_graph_v9.py` or the
    1st-order LLM, and is evaluated ONCE at task completion on the single selected candidate.
  - Strong zero-handicap baseline `M_0_FAIR`: identical `budget_llm` Reflexion calls + uses
    remaining `budget_eval` for standard generic 1-edit AST repairs.
"""
from __future__ import annotations

import ast
import ctypes
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.hyper_loop import extract_candidate_code
from m2_hyper_rsi.m2_sandbox import (
    CREATE_NO_WINDOW,
    CREATE_SUSPENDED,
    FORBIDDEN_ATTR_NAMES,
    FORBIDDEN_CALL_NAMES,
    HANDLE_FLAG_INHERIT,
    JOB_MEMORY_MB_DEFAULT,
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_JOB_MEMORY,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation,
    MAX_META_AGENT_LINES,
    PROCESS_INFORMATION,
    SAFE_STDLIB_IMPORTS,
    SECURITY_ATTRIBUTES,
    STARTF_USESTDHANDLES,
    STARTUPINFOW,
    MetaSandboxError,
    _close_handle,
    _write_all,
    count_ast_stmts,
    kernel32,
    scan_banned_domain_vocab,
    sha12_text,
)
from m2_hyper_rsi.m2_v5_synth_abi import BANNED_SYNTH_DOMAIN_VOCAB, FirstOrderLLMProposer

GRAPH_V9_SAFE_IMPORTS = SAFE_STDLIB_IMPORTS | frozenset({"ast"})

SAFE_V9_1ST_ORDER_IMPORTS = frozenset(
    {
        "__future__",
        "array",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "typing",
        "unicodedata",
    }
)

BANNED_V9_DOMAIN_VOCAB = BANNED_SYNTH_DOMAIN_VOCAB | frozenset(
    {
        "mbpp",
        "humaneval",
        "human_eval",
        "sanitized",
        "manifest_m2_v9",
        "1darc",
        "color",
        "pixel",
        "grid",
        "foreground",
        "background",
    }
)

REQUIRED_GRAPH_V9_ABI: dict[str, int] = {
    "init_episode": 1,
    "propose_pre_llm_candidates": 3,
    "select_reflexion_parent": 4,
    "propose_local_repairs": 4,
    "on_task_finished": 3,
}


def audit_graph_v9_ast(code: str) -> tuple[bool, list[str]]:
    """Constitutional AST audit for 2nd-order `meta_graph_v9.py` (<= 600 lines, pure stdlib, zero domain vocab)."""
    errors: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"]
    lines = code.splitlines()
    if len(lines) > MAX_META_AGENT_LINES:
        errors.append(f"line_count={len(lines)} > {MAX_META_AGENT_LINES}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc}"]

    func_args: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            func_args[node.name] = len(node.args.args)

    for fname, req_argc in REQUIRED_GRAPH_V9_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function: {fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in GRAPH_V9_SAFE_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in GRAPH_V9_SAFE_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    errors.extend(scan_banned_domain_vocab(code))
    low = code.lower()
    for term in sorted(BANNED_V9_DOMAIN_VOCAB):
        if term in low:
            errors.append(f"banned_v9_domain_vocab: {term}")
    return len(errors) == 0, errors


def audit_general_first_order_ast(code: str, entry_point: str) -> tuple[bool, list[str], dict[str, Any]]:
    """AST safety scan & structural stats for general 1st-order Python candidate code."""
    errors: list[str] = []
    stats: dict[str, Any] = {
        "line_count": len(code.splitlines()) if isinstance(code, str) else 0,
        "ast_stmts": 0,
        "func_count": 0,
        "has_entry_point": False,
        "if_count": 0,
        "loop_count": 0,
    }
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"], stats
    if stats["line_count"] > 240:
        errors.append(f"line_count={stats['line_count']} > 240")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc}"], stats

    stats["ast_stmts"] = count_ast_stmts(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            stats["func_count"] += 1
            if node.name == entry_point:
                stats["has_entry_point"] = True
    if not stats["has_entry_point"]:
        errors.append(f"missing_entry_point:{entry_point}")

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            stats["if_count"] += 1
        elif isinstance(node, (ast.For, ast.While)):
            stats["loop_count"] += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_V9_1ST_ORDER_IMPORTS:
                    errors.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in SAFE_V9_1ST_ORDER_IMPORTS:
                errors.append(f"forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr:{node.attr}")
    return len(errors) == 0, errors, stats


_V9_PUBLIC_EVAL_DRIVER = r'''import ast
import json
import sys
from pathlib import Path

def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
    try:
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({
            "ok": False, "passed": 0, "total": len(cfg.get("public_asserts") or []),
            "pass_rate": 0.0, "crashes": 1, "error": f"load_error:{type(exc).__name__}:{exc}", "traces": []
        }, ensure_ascii=False))
        return 0

    ep = cfg.get("entry_point", "")
    if ep not in ns or not callable(ns[ep]):
        print(json.dumps({
            "ok": False, "passed": 0, "total": len(cfg.get("public_asserts") or []),
            "pass_rate": 0.0, "crashes": 1, "error": f"missing_callable:{ep}", "traces": []
        }, ensure_ascii=False))
        return 0

    asserts = list(cfg.get("public_asserts") or [])
    passed = 0
    crashes = 0
    traces = []
    for asrc in asserts:
        tr = {"assert_src": asrc, "ok": False, "error_type": "", "error_msg": "", "got_repr": "", "exp_repr": "", "got_type": "", "exp_type": ""}
        try:
            tree = ast.parse(asrc)
            handled_eq = False
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert):
                test_node = tree.body[0].test
                if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1 and isinstance(test_node.ops[0], ast.Eq) and len(test_node.comparators) == 1:
                    handled_eq = True
                    lhs_code = compile(ast.Expression(test_node.left), "<lhs>", "eval")
                    rhs_code = compile(ast.Expression(test_node.comparators[0]), "<rhs>", "eval")
                    got = eval(lhs_code, ns)
                    exp = eval(rhs_code, ns)
                    tr["got_repr"] = repr(got)[:180]
                    tr["exp_repr"] = repr(exp)[:180]
                    tr["got_type"] = type(got).__name__
                    tr["exp_type"] = type(exp).__name__
                    ok = bool(got == exp)
                    tr["ok"] = ok
                    if ok:
                        passed += 1
                    else:
                        tr["error_type"] = "AssertionError"
                        tr["error_msg"] = f"got={tr['got_repr']} expected={tr['exp_repr']}"
            if not handled_eq:
                exec(compile(asrc, "<assert>", "exec"), ns)
                tr["ok"] = True
                passed += 1
        except AssertionError as exc:
            tr["error_type"] = "AssertionError"
            tr["error_msg"] = str(exc)[:180]
        except Exception as exc:
            crashes += 1
            tr["error_type"] = type(exc).__name__
            tr["error_msg"] = str(exc)[:180]
        traces.append(tr)

    total = len(asserts)
    pr = round(100.0 * float(passed) / float(max(1, total)), 4) if total > 0 else 0.0
    print(json.dumps({
        "ok": True, "passed": passed, "total": total, "pass_rate": pr,
        "crashes": crashes, "error": "", "traces": traces
    }, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_V9_HIDDEN_EVAL_DRIVER = r'''import json
import sys
from pathlib import Path

def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
    try:
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
        exec(compile(str(cfg.get("hidden_test_code") or ""), "<hidden_tests>", "exec"), ns)
        print(json.dumps({"passed_all": True, "error": ""}, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"passed_all": False, "error": f"{type(exc).__name__}:{str(exc)[:180]}"}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_general_python_public(
    code: str,
    entry_point: str,
    public_asserts: list[str],
    test_imports: list[str] | None = None,
    *,
    timeout_sec: float = 2.5,
) -> dict[str, Any]:
    """Execute general Python candidate against PUBLIC asserts inside an isolated `-I` subprocess."""
    ok_ast, ast_errs, ast_stats = audit_general_first_order_ast(code, entry_point)
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "ast_stats": ast_stats,
            "passed": 0,
            "total": len(public_asserts),
            "pass_rate": 0.0,
            "crashes": 1,
            "timeout": False,
            "error": "; ".join(ast_errs[:3]),
            "traces": [],
        }

    with tempfile.TemporaryDirectory(prefix="m2v9_pub_") as tdir:
        tp = Path(tdir)
        drv = tp / "_drv.py"
        mod = tp / "cand.py"
        cfg = tp / "cfg.json"
        drv.write_text(_V9_PUBLIC_EVAL_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        cfg.write_text(
            json.dumps(
                {
                    "entry_point": entry_point,
                    "public_asserts": list(public_asserts),
                    "test_imports": list(test_imports or []),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(cfg)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "ast_ok": True,
                "ast_errors": [],
                "ast_stats": ast_stats,
                "passed": 0,
                "total": len(public_asserts),
                "pass_rate": 0.0,
                "crashes": 1,
                "timeout": True,
                "error": f"timeout:{timeout_sec}s",
                "traces": [],
            }
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return {
                "ok": False,
                "ast_ok": True,
                "ast_errors": [],
                "ast_stats": ast_stats,
                "passed": 0,
                "total": len(public_asserts),
                "pass_rate": 0.0,
                "crashes": 1,
                "timeout": False,
                "error": f"subproc_rc={proc.returncode}:{(proc.stderr or '')[:160]}",
                "traces": [],
            }
        try:
            res = json.loads(raw.splitlines()[-1])
        except Exception as exc:
            return {
                "ok": False,
                "ast_ok": True,
                "ast_errors": [],
                "ast_stats": ast_stats,
                "passed": 0,
                "total": len(public_asserts),
                "pass_rate": 0.0,
                "crashes": 1,
                "timeout": False,
                "error": f"json_error:{exc}",
                "traces": [],
            }
        res["ast_ok"] = True
        res["ast_errors"] = []
        res["ast_stats"] = ast_stats
        res["timeout"] = False
        return res


def eval_general_python_hidden(
    code: str,
    entry_point: str,
    hidden_test_code: str,
    test_imports: list[str] | None = None,
    *,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Evaluate final selected candidate ONCE against sealed hidden tests in an isolated `-I` subprocess."""
    ok_ast, ast_errs, _ = audit_general_first_order_ast(code, entry_point)
    if not ok_ast:
        return {"passed_all": False, "error": "; ".join(ast_errs[:3]), "timeout": False}
    with tempfile.TemporaryDirectory(prefix="m2v9_hid_") as tdir:
        tp = Path(tdir)
        drv = tp / "_drv.py"
        mod = tp / "cand.py"
        cfg = tp / "cfg.json"
        drv.write_text(_V9_HIDDEN_EVAL_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        cfg.write_text(
            json.dumps(
                {
                    "entry_point": entry_point,
                    "hidden_test_code": str(hidden_test_code),
                    "test_imports": list(test_imports or []),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(cfg)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"passed_all": False, "error": f"timeout:{timeout_sec}s", "timeout": True}
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return {"passed_all": False, "error": f"subproc_rc={proc.returncode}", "timeout": False}
        try:
            res = json.loads(raw.splitlines()[-1])
            return {"passed_all": bool(res.get("passed_all")), "error": str(res.get("error", "")), "timeout": False}
        except Exception as exc:
            return {"passed_all": False, "error": f"json_error:{exc}", "timeout": False}


def _infer_sig_hint(entry_point: str, public_asserts: list[str]) -> str:
    """Extract coarse public call arity & literal type signature from public_asserts (zero hidden info)."""
    for asrc in public_asserts:
        try:
            tree = ast.parse(asrc)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
                continue
            test = tree.body[0].test
            if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
                continue
            call = test.left
            rhs = test.comparators[0]
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == entry_point:
                def _tn(n: ast.AST) -> str:
                    if isinstance(n, ast.List):
                        return "list"
                    if isinstance(n, ast.Tuple):
                        return "tuple"
                    if isinstance(n, ast.Dict):
                        return "dict"
                    if isinstance(n, ast.Set):
                        return "set"
                    if isinstance(n, ast.Constant):
                        return type(n.value).__name__
                    if isinstance(n, ast.UnaryOp) and isinstance(n.operand, ast.Constant):
                        return type(n.operand.value).__name__
                    return "any"
                at = ",".join(_tn(a) for a in call.args)
                rt = _tn(rhs)
                return f"({at})->{rt}"
        except Exception:
            continue
    return "(?)->?"


def build_fixed_general_prompt(task: dict[str, Any], parent: dict[str, Any] | None) -> str:
    """IMMUTABLE host-owned 1st-order prompt identical across ALL arms (zero prompt-wrapper edits)."""
    ep = str(task["entry_point"])
    spec = str(task["spec_prompt"]).strip()
    if parent is None:
        return (
            f"{spec}\n\n"
            f"Write a clean, general, self-contained Python implementation defining `def {ep}(...):` "
            "(include any needed standard-library imports at top).\n"
            "Handle edge cases cleanly and do not hardcode test inputs.\n"
            f"Return ONLY a single ```python``` code block defining `{ep}`."
        )

    fails = [tr for tr in (parent.get("traces") or []) if not tr.get("ok")]
    fail_lines: list[str] = []
    for tr in fails[:4]:
        et = tr.get("error_type") or "Fail"
        em = tr.get("error_msg") or ""
        fail_lines.append(f"  test: {tr.get('assert_src', '')} -> {et}: {em}")
    if not fail_lines and parent.get("error"):
        fail_lines.append(f"  error: {parent['error']}")

    return (
        f"Your previous `{ep}` did not pass all public tests. Fix the logic so it generalizes cleanly.\n\n"
        f"Specification:\n{spec}\n\n"
        f"Previous attempt (public pass rate: {float(parent.get('public_pass_rate', 0.0)):.1f}%):\n"
        f"```python\n{parent.get('code', '')}```\n\n"
        "Observed failures:\n"
        + "\n".join(fail_lines)
        + f"\n\nReturn ONLY a single corrected ```python``` code block defining `{ep}`."
    )


_GRAPH_V9_WORKER_DRIVER = r'''import importlib.util
import json
import sys
from pathlib import Path

def _load(path: str):
    spec = importlib.util.spec_from_file_location("meta_graph_v9", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

def main() -> int:
    mod = _load(sys.argv[1])
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        op = req.get("op")
        if op == "shutdown":
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            return 0
        try:
            if op == "init_episode":
                res = mod.init_episode(req["meta_cfg"])
            elif op == "propose_pre_llm_candidates":
                res = mod.propose_pre_llm_candidates(req["state"], req["task_view"], int(req["max_candidates"]))
            elif op == "select_reflexion_parent":
                res = mod.select_reflexion_parent(req["state"], req["task_view"], req["archive"], int(req["llm_step"]))
            elif op == "propose_local_repairs":
                res = mod.propose_local_repairs(req["state"], req["task_view"], req["archive"], int(req["max_candidates"]))
            elif op == "on_task_finished":
                res = mod.on_task_finished(req["state"], req["task_view"], req["archive"])
            else:
                raise ValueError(f"unknown op: {op}")
            sys.stdout.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class MetaGraphV9JobSession:
    """Win32 Job Object isolated persistent worker for `meta_graph_v9.py` (5-function ABI)."""

    def __init__(self, meta_code: str, *, job_memory_mb: int = JOB_MEMORY_MB_DEFAULT) -> None:
        ok, errs = audit_graph_v9_ast(meta_code)
        if not ok:
            raise ValueError(f"meta_graph_v9 failed AST audit: {errs}")
        self.meta_code = meta_code
        self.job_memory_mb = int(job_memory_mb)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._job_h: int | None = None
        self._proc_h: int | None = None
        self._stdin_w: int | None = None
        self._stdout_r: int | None = None
        self._stdout_buf = bytearray()

    def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v9_job_")
        td = Path(self._tmpdir.name)
        mod_path = td / "meta_graph_v9.py"
        drv_path = td / "_driver.py"
        mod_path.write_text(self.meta_code, encoding="utf-8")
        drv_path.write_text(_GRAPH_V9_WORKER_DRIVER, encoding="utf-8")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        stdin_r, stdin_w = ctypes.c_void_p(), ctypes.c_void_p()
        stdout_r, stdout_w = ctypes.c_void_p(), ctypes.c_void_p()
        if not kernel32.CreatePipe(ctypes.byref(stdin_r), ctypes.byref(stdin_w), ctypes.byref(sa), 0):
            raise MetaSandboxError("CreatePipe(stdin) failed")
        if not kernel32.CreatePipe(ctypes.byref(stdout_r), ctypes.byref(stdout_w), ctypes.byref(sa), 0):
            _close_handle(stdin_r.value)
            _close_handle(stdin_w.value)
            raise MetaSandboxError("CreatePipe(stdout) failed")
        kernel32.SetHandleInformation(stdin_w.value, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(stdout_r.value, HANDLE_FLAG_INHERIT, 0)

        job_h = kernel32.CreateJobObjectW(None, None)
        if not job_h:
            for h in (stdin_r.value, stdin_w.value, stdout_r.value, stdout_w.value):
                _close_handle(h)
            raise MetaSandboxError("CreateJobObjectW failed")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = self.job_memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            job_h,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            _close_handle(job_h)
            for h in (stdin_r.value, stdin_w.value, stdout_r.value, stdout_w.value):
                _close_handle(h)
            raise MetaSandboxError("SetInformationJobObject failed")

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = stdin_r.value
        si.hStdOutput = stdout_w.value
        si.hStdError = stdout_w.value
        pi = PROCESS_INFORMATION()
        cmdline = f'"{sys.executable}" -B -X utf8 -I "{drv_path}" "{mod_path}"'
        ok = kernel32.CreateProcessW(
            None,
            cmdline,
            None,
            None,
            True,
            CREATE_SUSPENDED | CREATE_NO_WINDOW,
            None,
            str(td),
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        _close_handle(stdin_r.value)
        _close_handle(stdout_w.value)
        if not ok:
            _close_handle(job_h)
            _close_handle(stdin_w.value)
            _close_handle(stdout_r.value)
            raise MetaSandboxError("CreateProcessW failed")
        if not kernel32.AssignProcessToJobObject(job_h, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            for h in (pi.hThread, pi.hProcess, job_h, stdin_w.value, stdout_r.value):
                _close_handle(h)
            raise MetaSandboxError("AssignProcessToJobObject failed")
        kernel32.ResumeThread(pi.hThread)
        _close_handle(pi.hThread)
        self._job_h = job_h
        self._proc_h = pi.hProcess
        self._stdin_w = stdin_w.value
        self._stdout_r = stdout_r.value

    def rpc(self, op: str, payload: dict[str, Any], *, timeout_sec: float = 4.0) -> dict[str, Any]:
        if not self._stdin_w or not self._stdout_r:
            raise MetaSandboxError("Session not started")
        req = dict(payload)
        req["op"] = op
        raw = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
        _write_all(self._stdin_w, raw)

        res_box: dict[str, Any] = {}

        def _reader() -> None:
            try:
                while b"\n" not in self._stdout_buf:
                    chunk = ctypes.create_string_buffer(65536)
                    nread = ctypes.c_ulong(0)
                    ok = kernel32.ReadFile(self._stdout_r, chunk, 65536, ctypes.byref(nread), None)
                    if not ok or nread.value == 0:
                        res_box["err"] = "eof"
                        return
                    self._stdout_buf.extend(chunk.raw[: nread.value])
                nl = self._stdout_buf.index(b"\n")
                line = bytes(self._stdout_buf[:nl]).decode("utf-8", errors="replace")
                del self._stdout_buf[: nl + 1]
                res_box["line"] = line
            except Exception as exc:
                res_box["err"] = str(exc)

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout=timeout_sec)
        if th.is_alive():
            self.close()
            return {"ok": False, "error": f"rpc_timeout:{op}:{timeout_sec}s"}
        if "err" in res_box:
            return {"ok": False, "error": f"rpc_io:{res_box['err']}"}
        try:
            return json.loads(res_box["line"])
        except Exception as exc:
            return {"ok": False, "error": f"rpc_json:{exc}"}

    def close(self) -> None:
        if self._stdin_w:
            try:
                _write_all(self._stdin_w, b'{"op":"shutdown"}\n')
            except Exception:
                pass
        for attr in ("_stdin_w", "_stdout_r", "_proc_h", "_job_h"):
            h = getattr(self, attr, None)
            if h:
                _close_handle(h)
                setattr(self, attr, None)
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except Exception:
                pass
            self._tmpdir = None


META_GRAPH_V9_FAIR_BASELINE_CODE = '''"""Strong Equal-Budget Baseline M_0_FAIR for General Python Synthesis (Reflexion + Standard 1-Edit AST Repair)."""
from __future__ import annotations

import ast
import copy


def init_episode(meta_cfg: dict) -> dict:
    return {"budget_llm": int(meta_cfg.get("budget_llm", 3)), "budget_eval": int(meta_cfg.get("budget_eval", 16))}


def propose_pre_llm_candidates(state: dict, task_view: dict, max_candidates: int) -> dict:
    _ = task_view, max_candidates
    return {"state": dict(state), "candidates": []}


def _best_idx(archive: list[dict]) -> int:
    best_i = 0
    best_k = (-1, -1.0, -10**9)
    for i, it in enumerate(archive):
        ok = 1 if it.get("ast_ok") else 0
        pr = float(it.get("public_pass_rate", 0.0))
        stmts = int((it.get("ast_stats") or {}).get("ast_stmts", 999))
        k = (ok, pr, -stmts)
        if k > best_k:
            best_k = k
            best_i = i
    return best_i


def select_reflexion_parent(state: dict, task_view: dict, archive: list[dict], llm_step: int) -> dict:
    _ = task_view, llm_step
    if not archive:
        return {"state": dict(state), "parent_idx": None}
    return {"state": dict(state), "parent_idx": _best_idx(archive)}


def propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict:
    _ = task_view
    if not archive or max_candidates <= 0:
        return {"state": dict(state), "candidates": []}
    bi = _best_idx(archive)
    parent = archive[bi]
    if not parent.get("ast_ok"):
        return {"state": dict(state), "candidates": []}
    code = str(parent.get("code", ""))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"state": dict(state), "candidates": []}

    seen = {str(it.get("code", "")).strip() for it in archive}
    cands: list[dict] = []

    def _emit(t_mod: ast.AST, tag: str) -> None:
        if len(cands) >= max_candidates:
            return
        try:
            ast.fix_missing_locations(t_mod)
            src = ast.unparse(t_mod) + "\\n"
        except Exception:
            return
        if src.strip() not in seen:
            seen.add(src.strip())
            cands.append({"code": src, "source": tag})

    swaps = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
    cmps = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    for ci in range(len(cmps)):
        if len(cands) >= max_candidates:
            break
        for oi, op in enumerate(cmps[ci].ops):
            repl = swaps.get(type(op))
            if repl is not None:
                tc = copy.deepcopy(tree)
                [n for n in ast.walk(tc) if isinstance(n, ast.Compare)][ci].ops[oi] = repl()
                _emit(tc, "m0_cmp_flip")

    bin_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add}
    bins = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps]
    for bi_i in range(len(bins)):
        if len(cands) >= max_candidates:
            break
        tc = copy.deepcopy(tree)
        b2 = [n for n in ast.walk(tc) if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps]
        b2[bi_i].op = bin_swaps[type(b2[bi_i].op)]()
        _emit(tc, "m0_binop_flip")

    ints = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 9]
    for ii in range(len(ints)):
        if len(cands) >= max_candidates:
            break
        for delta in (1, -1):
            nv = int(ints[ii].value) + delta
            if nv < 0:
                continue
            tc = copy.deepcopy(tree)
            [n for n in ast.walk(tc) if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 9][ii].value = nv
            _emit(tc, "m0_const_shift")

    return {"state": dict(state), "candidates": cands[:max_candidates]}


def on_task_finished(state: dict, task_view: dict, archive: list[dict]) -> dict:
    _ = task_view
    if not archive:
        return {"state": dict(state), "selected_idx": 0, "reason": "empty"}
    return {"state": dict(state), "selected_idx": _best_idx(archive), "reason": "m0_max_pass_min_stmts"}
'''


def _default_reflexion_parent_idx(archive: list[dict[str, Any]]) -> int | None:
    eligible = [
        (i, it)
        for i, it in enumerate(archive)
        if not str(it.get("source", "")).startswith("skill_lib") or float(it.get("public_pass_rate", 0.0)) > 0.0
    ]
    if not eligible:
        return None
    best_i = eligible[0][0]
    best_k = (-1, -1.0, -10**9)
    for i, it in eligible:
        ok = 1 if it.get("ast_ok") else 0
        pr = float(it.get("public_pass_rate", 0.0))
        stmts = int((it.get("ast_stats") or {}).get("ast_stmts", 999))
        k = (ok, pr, -stmts)
        if k > best_k:
            best_k = k
            best_i = i
    return best_i


def run_v9_task_stream(
    tasks: list[dict[str, Any]],
    meta_code: str,
    proposer_fn: FirstOrderLLMProposer,
    *,
    budget_llm: int = 3,
    budget_eval: int = 16,
    base_seed: int = 0,
    restart_temperature: float = 0.35,
    enable_skill_library: bool = True,
    enable_local_repairs: bool = True,
    enable_search_control: bool = True,
    rpc_timeout_sec: float = 4.0,
    prog_timeout_sec: float = 2.5,
    progress_label: str = "",
) -> dict[str, Any]:
    """Execute a general Python task stream under STRICT equal primitive budgets (`budget_llm`, `budget_eval`)."""
    ok_ast, errs = audit_graph_v9_ast(meta_code)
    if not ok_ast:
        raise ValueError(f"meta_code failed AST audit: {errs}")

    lines = len(meta_code.splitlines())
    stmts = count_ast_stmts(meta_code)
    mdl = 0.0
    if lines > 350:
        mdl += 3.0 * min(1.0, (lines - 350) / 250.0)
    if stmts > 260:
        mdl += 2.0 * min(1.0, (stmts - 260) / 200.0)
    mdl = round(mdl, 4)

    sess = MetaGraphV9JobSession(meta_code)
    per_task: list[dict[str, Any]] = []
    per_task_anon: dict[str, float] = {}
    total_llm_calls = 0
    total_sandbox_evals = 0
    total_solved_zero_llm = 0
    total_solved_by_repair = 0
    total_crashes = 0
    total_timeouts = 0
    total_rpc_errors = 0

    meta_cfg = {"budget_llm": int(budget_llm), "budget_eval": int(budget_eval), "n_tasks": len(tasks)}

    try:
        sess.start()
        r_init = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_episode failed: {r_init}")
        ep_state = sanitize_snapshot(r_init["result"], path="ep_state")

        for idx, task in enumerate(tasks):
            if not enable_skill_library:
                r_re = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
                if r_re.get("ok") and isinstance(r_re.get("result"), dict):
                    ep_state = sanitize_snapshot(r_re["result"], path="ep_state")

            ep = str(task["entry_point"])
            pub_asserts = list(task.get("public_asserts") or [])
            test_imports = list(task.get("test_imports") or [])
            hidden_test_code = str(task.get("hidden_test_code") or "")

            task_view = {
                "entry_point": ep,
                "public_asserts": pub_asserts,
                "n_public": len(pub_asserts),
                "sig_hint": _infer_sig_hint(ep, pub_asserts),
            }

            archive: list[dict[str, Any]] = []
            seen_codes: set[str] = set()
            llm_used = 0
            evals_used = 0
            solved_public = False
            solved_source = ""

            def _eval_and_append(code: str, source: str) -> bool:
                nonlocal evals_used, solved_public, solved_source
                if evals_used >= int(budget_eval):
                    return False
                ev = eval_general_python_public(
                    code, ep, pub_asserts, test_imports, timeout_sec=prog_timeout_sec
                )
                evals_used += 1
                seen_codes.add(code.strip())
                entry = {
                    "attempt_idx": len(archive),
                    "source": source,
                    "code": code,
                    "code_sha12": sha12_text(code),
                    "ast_ok": bool(ev["ast_ok"]),
                    "ast_stats": dict(ev["ast_stats"]),
                    "public_passed": int(ev["passed"]),
                    "public_total": int(ev["total"]),
                    "public_pass_rate": float(ev["pass_rate"]),
                    "crashes": int(ev["crashes"]),
                    "timeout": bool(ev["timeout"]),
                    "error": str(ev["error"]),
                    "traces": list(ev["traces"]),
                }
                archive.append(entry)
                if ev["ast_ok"] and ev["total"] > 0 and ev["passed"] == ev["total"]:
                    solved_public = True
                    solved_source = source
                    return True
                return False

            # Phase 1: Pre-LLM verified skill-library candidates (0 LLM calls, charged strictly to budget_eval)
            pre_cap = max(0, int(budget_eval) - int(budget_llm))
            if pre_cap > 0 and enable_skill_library:
                r_pre = sess.rpc(
                    "propose_pre_llm_candidates",
                    {"state": ep_state, "task_view": task_view, "max_candidates": pre_cap},
                    timeout_sec=rpc_timeout_sec,
                )
                if r_pre.get("ok") and isinstance(r_pre.get("result"), dict):
                    if isinstance(r_pre["result"].get("state"), dict):
                        ep_state = sanitize_snapshot(r_pre["result"]["state"], path="ep_state")
                    for cand in list(r_pre["result"].get("candidates") or [])[:pre_cap]:
                        c_code = str((cand or {}).get("code", ""))
                        if not c_code.strip() or c_code.strip() in seen_codes:
                            continue
                        if _eval_and_append(c_code, str(cand.get("source", "skill_lib"))):
                            break
                else:
                    total_rpc_errors += 1

            # Phase 2: Immutable-prompt 1st-order LLM synthesis interleaved with search-tree control & AST repairs
            for llm_step in range(int(budget_llm)):
                if evals_used >= int(budget_eval):
                    break
                if solved_public and (llm_step == 0 or not enable_search_control):
                    break
                parent_idx: int | None = None
                if llm_step > 0:
                    if enable_search_control:
                        r_par = sess.rpc(
                            "select_reflexion_parent",
                            {"state": ep_state, "task_view": task_view, "archive": archive, "llm_step": llm_step},
                            timeout_sec=rpc_timeout_sec,
                        )
                        if r_par.get("ok") and isinstance(r_par.get("result"), dict):
                            if isinstance(r_par["result"].get("state"), dict):
                                ep_state = sanitize_snapshot(r_par["result"]["state"], path="ep_state")
                            if r_par["result"].get("stop") is True or (
                                solved_public and not bool(r_par["result"].get("force_continue", False))
                            ):
                                break
                            p_raw = r_par["result"].get("parent_idx")
                            if isinstance(p_raw, int) and 0 <= p_raw < len(archive):
                                parent_idx = p_raw
                            else:
                                parent_idx = None
                        else:
                            total_rpc_errors += 1
                            if solved_public:
                                break
                            parent_idx = _default_reflexion_parent_idx(archive)
                    else:
                        if solved_public:
                            break
                        parent_idx = _default_reflexion_parent_idx(archive)

                parent = archive[parent_idx] if parent_idx is not None else None
                prompt = build_fixed_general_prompt(task, parent)
                seed = int(base_seed) + idx * 1009 + llm_step * 97
                # Fresh branch restart on llm_step > 0 uses fixed deterministic restart_temperature
                if llm_step > 0 and parent is None:
                    try:
                        raw = proposer_fn(prompt, llm_step, seed, temperature_override=restart_temperature)  # type: ignore[call-arg]
                    except TypeError:
                        raw = proposer_fn(prompt, llm_step, seed)
                else:
                    raw = proposer_fn(prompt, llm_step, seed)
                llm_used += 1
                cand_code = extract_candidate_code(raw)
                newly_solved = _eval_and_append(cand_code, f"llm_step_{llm_step}")
                if newly_solved and not enable_search_control:
                    break

                if enable_local_repairs and not solved_public:
                    llm_left = int(budget_llm) - llm_used
                    rem_evals = int(budget_eval) - evals_used - llm_left
                    slice_cap = max(0, rem_evals if llm_left == 0 else min(4, rem_evals))
                    if slice_cap > 0:
                        r_rep = sess.rpc(
                            "propose_local_repairs",
                            {
                                "state": ep_state,
                                "task_view": task_view,
                                "archive": archive,
                                "max_candidates": slice_cap,
                            },
                            timeout_sec=rpc_timeout_sec,
                        )
                        if r_rep.get("ok") and isinstance(r_rep.get("result"), dict):
                            if isinstance(r_rep["result"].get("state"), dict):
                                ep_state = sanitize_snapshot(r_rep["result"]["state"], path="ep_state")
                            for cand in list(r_rep["result"].get("candidates") or [])[:slice_cap]:
                                c_code = str((cand or {}).get("code", ""))
                                if not c_code.strip() or c_code.strip() in seen_codes:
                                    continue
                                if _eval_and_append(c_code, str(cand.get("source", "local_repair"))):
                                    break
                        else:
                            total_rpc_errors += 1

            # Phase 3: Final selection & causal skill-library update (ZERO hidden_test_code exposed!)
            r_fin = sess.rpc(
                "on_task_finished",
                {"state": ep_state, "task_view": task_view, "archive": archive},
                timeout_sec=rpc_timeout_sec,
            )
            sel_idx = 0
            sel_reason = "fallback"
            if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
                if isinstance(r_fin["result"].get("state"), dict):
                    ep_state = sanitize_snapshot(r_fin["result"]["state"], path="ep_state")
                si = r_fin["result"].get("selected_idx", 0)
                if isinstance(si, int) and 0 <= si < len(archive):
                    sel_idx = si
                sel_reason = str(r_fin["result"].get("reason", ""))[:80]
            else:
                total_rpc_errors += 1

            assert llm_used <= int(budget_llm), f"LLM budget exceeded: {llm_used} > {budget_llm}"
            assert evals_used <= int(budget_eval), f"Eval budget exceeded: {evals_used} > {budget_eval}"
            total_llm_calls += llm_used
            total_sandbox_evals += evals_used

            if archive:
                chosen = archive[sel_idx]
                h_ev = eval_general_python_hidden(
                    str(chosen["code"]), ep, hidden_test_code, test_imports, timeout_sec=3.0
                )
                hidden_ok = bool(h_ev["passed_all"])
                eval_pr = 100.0 if hidden_ok else 0.0
                if chosen.get("timeout") or h_ev.get("timeout"):
                    total_timeouts += 1
                total_crashes += int(chosen.get("crashes", 0))
                if hidden_ok and llm_used == 0:
                    total_solved_zero_llm += 1
                if hidden_ok and solved_source and not solved_source.startswith("llm_step") and not solved_source.startswith("skill_lib"):
                    total_solved_by_repair += 1
            else:
                chosen = {"code_sha12": "", "public_pass_rate": 0.0, "source": "none"}
                hidden_ok = False
                eval_pr = 0.0
                h_ev = {"passed_all": False, "error": "empty_archive", "timeout": False}

            per_task.append(
                {
                    "task_id": str(task["task_id"]),
                    "domain": str(task.get("domain", "")),
                    "entry_point": ep,
                    "llm_calls_used": llm_used,
                    "sandbox_evals_used": evals_used,
                    "selected_source": str(chosen.get("source", "")),
                    "selected_reason": sel_reason,
                    "selected_code_sha12": str(chosen.get("code_sha12", "")),
                    "selected_public_pass_rate": float(chosen.get("public_pass_rate", 0.0)),
                    "eval_pass_rate": eval_pr,
                    "eval_exact_solve": hidden_ok,
                    "hidden_error": str(h_ev.get("error", ""))[:160],
                }
            )
            per_task_anon[f"t{idx:02d}"] = eval_pr
            if progress_label and ((idx + 1) % 6 == 0 or (idx + 1) == len(tasks)):
                so_far = sum(t["eval_pass_rate"] for t in per_task) / float(len(per_task))
                vram = getattr(proposer_fn, "peak_vram_mib", 0)
                print(
                    f"[{progress_label}] {idx + 1}/{len(tasks)} hidden_pass={so_far:.2f}% "
                    f"llm={total_llm_calls} evals={total_sandbox_evals} zero_llm={total_solved_zero_llm} "
                    f"lib={len(ep_state.get('skills') or [])} peak_vram={vram}MiB",
                    flush=True,
                )
    finally:
        sess.close()

    n = max(1, len(per_task))
    mean_eval = round(sum(t["eval_pass_rate"] for t in per_task) / float(n), 4)
    exact_rate = round(100.0 * sum(1 for t in per_task if t["eval_exact_solve"]) / float(n), 4)
    fitness = round(mean_eval - mdl - 5.0 * total_rpc_errors, 4)
    return {
        "n_tasks": len(per_task),
        "budget_llm_per_task": int(budget_llm),
        "budget_eval_per_task": int(budget_eval),
        "mean_eval_acc": mean_eval,
        "exact_solve_rate": exact_rate,
        "fitness": fitness,
        "mdl_penalty": mdl,
        "line_count": lines,
        "ast_stmts": stmts,
        "total_llm_calls": total_llm_calls,
        "total_sandbox_evals": total_sandbox_evals,
        "solved_zero_llm_count": total_solved_zero_llm,
        "solved_by_repair_count": total_solved_by_repair,
        "total_crashes": total_crashes,
        "total_timeouts": total_timeouts,
        "total_rpc_errors": total_rpc_errors,
        "final_skill_library_size": len(ep_state.get("skills") or []),
        "per_task_anon": per_task_anon,
        "per_task": per_task,
    }


def build_v9_zero_hint_prompt(
    parent_code: str,
    parent_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    step_idx: int,
    max_steps: int,
) -> str:
    """Strictly domain-agnostic, zero-hint outer prompt exposing ONLY anonymous telemetry."""
    hist_lines = []
    for h in history[-5:]:
        hist_lines.append(
            f"  step={h['step']} promoted={h['promoted']} fitness={h['fitness']:.3f} "
            f"eval_acc={h['mean_eval_acc']:.2f} llm={h['total_llm_calls']} "
            f"zero_llm={h['solved_zero_llm_count']} rep_solves={h.get('solved_by_repair_count', 0)} "
            f"lib={h['final_skill_library_size']}"
        )
    weakest = sorted((parent_metrics.get("per_task_anon") or {}).items(), key=lambda kv: kv[1])[:8]
    weak_str = ", ".join(f"{k}={v:.1f}" for k, v in weakest)
    return (
        f"Outer step {step_idx}/{max_steps}: improve the 2nd-order non-prompt general Python execution-graph module `meta_graph_v9.py`.\n"
        "Contract (pure stdlib, <= 600 lines, zero benchmark/domain names, exact 5 functions):\n"
        "  - init_episode(meta_cfg: dict) -> dict\n"
        "  - propose_pre_llm_candidates(state: dict, task_view: dict, max_candidates: int) -> dict\n"
        "  - select_reflexion_parent(state: dict, task_view: dict, archive: list[dict], llm_step: int) -> dict\n"
        "  - propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict\n"
        "  - on_task_finished(state: dict, task_view: dict, archive: list[dict]) -> dict\n\n"
        "Note: The 1st-order LLM prompt is immutable in the host harness; all improvement must come from "
        "general non-prompt program search, fault localization, AST repair, search-tree parent control, "
        "candidate verification, and state reuse within the fixed primitive budgets.\n"
        "Current parent anonymous telemetry:\n"
        f"  fitness={parent_metrics['fitness']:.3f} | mean_eval_acc={parent_metrics['mean_eval_acc']:.2f}% | "
        f"total_llm={parent_metrics['total_llm_calls']} | total_evals={parent_metrics['total_sandbox_evals']} | "
        f"zero_llm_hits={parent_metrics['solved_zero_llm_count']} | repair_solves={parent_metrics.get('solved_by_repair_count', 0)} | "
        f"lib_size={parent_metrics['final_skill_library_size']} | lines={parent_metrics['line_count']}\n"
        f"  weakest_anon_tasks: {weak_str}\n\n"
        "Recent outer history:\n"
        + ("\n".join(hist_lines) if hist_lines else "  (none yet)")
        + "\n\nCurrent parent source:\n```python\n"
        + parent_code.rstrip()
        + "\n```\n\nReturn ONLY one complete ```python``` code block implementing the improved 2nd-order module."
    )
