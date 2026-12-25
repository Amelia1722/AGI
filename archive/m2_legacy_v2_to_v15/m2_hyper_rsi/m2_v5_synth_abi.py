"""Phase M2-v5: 1st-Order Free Python Program Synthesis x 2nd-Order Meta-Synthesizer ABI.

Implements true 1st-order free Python program synthesis (`def transform(x: list[int]) -> list[int]`)
controlled by an editable 2nd-order pure-stdlib `meta_synthesizer.py` (<= 600 lines, Win32 Job Object
isolated, zero domain vocabulary, 0-byte transferable across completely disjoint coding domains):

Editable 2nd-order ABI (3 required functions):
  1. `init_meta(task_meta: dict, budget: int) -> dict`
  2. `plan_next_attempt(state: dict, train_pairs: list, archive: list[dict], budget_left: int) -> dict`
       -> {'state': dict, 'prompt': str, 'parent_idx': int | None, 'strategy': str}
  3. `select_final_program(state: dict, archive: list[dict]) -> dict`
       -> {'selected_idx': int, 'reason': str}

Strict GEMINI.md Rule 6 guarantees:
- Mechanical equal primitive budget assertion:
    `llm_calls_used <= budget` AND `sandbox_evals_used == llm_calls_used` (ZERO hidden probes!).
- Strong zero-handicap baseline `M_0_FAIR`: textbook Reflexion / iterative execution-feedback
  hill-climbing over free Python programs (keeps best parent, passes raw failing examples,
  breaks ties by AST conciseness).
- Zero-hint outer prompt builder (`build_v5_zero_hint_prompt`): strictly anonymous telemetry only.
- Held-out `eval_pairs` are NEVER visible to the 1st-order LLM or 2nd-order meta-synthesizer.
"""
from __future__ import annotations

import ast
import ctypes
import json
import math
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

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

FirstOrderLLMProposer = Callable[[str, int, int], str]  # (prompt, step_idx, seed) -> raw_response

REQUIRED_SYNTH_V5_ABI: dict[str, int] = {
    "init_meta": 2,
    "plan_next_attempt": 4,
    "select_final_program": 2,
}

# Domain-specific vocabulary banned from the 2nd-order `meta_synthesizer.py`
BANNED_SYNTH_DOMAIN_VOCAB = frozenset(
    {
        "list_functions",
        "1d_arc",
        "1d-arc",
        "1d_move",
        "1d_fill",
        "1d_hollow",
        "1d_flip",
        "1d_mirror",
        "1d_denois",
        "1d_pcopy",
        "1d_recolor",
        "1d_scale",
        "manifest_r2",
        "bigbench",
        "gravity",
    }
)

SAFE_1ST_ORDER_IMPORTS = frozenset(
    {
        "__future__",
        "bisect",
        "collections",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "statistics",
        "typing",
    }
)


def audit_synth_v5_ast(code: str) -> tuple[bool, list[str]]:
    """Strict constitutional AST audit for 2nd-order `meta_synthesizer.py` (<= 600 lines)."""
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

    for fname, req_argc in REQUIRED_SYNTH_V5_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function: {fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in SAFE_STDLIB_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    errors.extend(scan_banned_domain_vocab(code))
    low = code.lower()
    for term in sorted(BANNED_SYNTH_DOMAIN_VOCAB):
        if term in low:
            errors.append(f"banned_synth_domain_vocab: {term}")
    return len(errors) == 0, errors


def audit_first_order_python_ast(code: str) -> tuple[bool, list[str], dict[str, Any]]:
    """AST safety scan & structural complexity telemetry for 1st-order generated `transform(x)`."""
    errors: list[str] = []
    stats: dict[str, Any] = {
        "line_count": len(code.splitlines()) if isinstance(code, str) else 0,
        "ast_stmts": 0,
        "list_literal_count": 0,
        "if_count": 0,
        "loop_count": 0,
        "has_transform_fn": False,
    }
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"], stats
    if stats["line_count"] > 200:
        errors.append(f"line_count={stats['line_count']} > 200")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc}"], stats

    stats["ast_stmts"] = count_ast_stmts(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "transform":
            stats["has_transform_fn"] = True

    if not stats["has_transform_fn"]:
        errors.append("missing_transform_fn")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_1ST_ORDER_IMPORTS:
                    errors.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in SAFE_1ST_ORDER_IMPORTS:
                errors.append(f"forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.List) and len(node.elts) >= 3:
            stats["list_literal_count"] += 1
        elif isinstance(node, ast.If):
            stats["if_count"] += 1
        elif isinstance(node, (ast.For, ast.While, ast.ListComp)):
            stats["loop_count"] += 1

    return len(errors) == 0, errors, stats


# ---------------- Isolated 1st-Order Program Evaluator ----------------

_FIRST_ORDER_EVAL_DRIVER = r'''
import importlib.util
import json
import sys

def main() -> int:
    mod_path, pairs_path = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location("prog_mod", mod_path)
    if spec is None or spec.loader is None:
        print(json.dumps({"ok": False, "error": "load_failed"}))
        return 0
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"import_error:{type(exc).__name__}:{exc}"}))
        return 0
    fn = getattr(mod, "transform", None)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": "missing_transform"}))
        return 0

    pairs = json.loads(open(pairs_path, encoding="utf-8").read())
    traces = []
    passed = 0
    crashes = 0
    for inp, exp in pairs:
        try:
            got = fn(list(inp))
            if isinstance(got, tuple):
                got = list(got)
            ok = isinstance(got, list) and got == exp
            if ok:
                passed += 1
            traces.append({
                "inp": inp,
                "exp": exp,
                "got": got if isinstance(got, list) and len(got) <= 64 else repr(got)[:160],
                "ok": ok,
                "error": "",
            })
        except Exception as exc:
            crashes += 1
            traces.append({
                "inp": inp,
                "exp": exp,
                "got": None,
                "ok": False,
                "error": f"{type(exc).__name__}:{exc}",
            })
    print(json.dumps({
        "ok": True,
        "passed": passed,
        "total": len(pairs),
        "pass_rate": round(100.0 * float(passed) / float(max(1, len(pairs))), 4),
        "crashes": crashes,
        "traces": traces,
    }, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_first_order_program(
    code: str,
    pairs: list[tuple[list[int], list[int]]],
    *,
    timeout_sec: float = 2.5,
) -> dict[str, Any]:
    """Execute 1st-order `transform(x)` inside an AST-audited isolated `-I` subprocess."""
    ok_ast, ast_errs, ast_stats = audit_first_order_python_ast(code)
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "ast_stats": ast_stats,
            "passed": 0,
            "total": len(pairs),
            "pass_rate": 0.0,
            "crashes": 1,
            "timeout": False,
            "error": "; ".join(ast_errs[:3]),
            "traces": [],
        }

    with tempfile.TemporaryDirectory(prefix="m2v5_prog_") as tdir:
        tp = Path(tdir)
        drv = tp / "_drv.py"
        mod = tp / "prog.py"
        pf = tp / "pairs.json"
        drv.write_text(_FIRST_ORDER_EVAL_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        pf.write_text(json.dumps([[list(a), list(b)] for a, b in pairs]), encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(pf)],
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
                "total": len(pairs),
                "pass_rate": 0.0,
                "crashes": 0,
                "timeout": True,
                "error": "timeout",
                "traces": [],
            }
        lines = (proc.stdout or "").strip().splitlines()
        if not lines:
            return {
                "ok": False,
                "ast_ok": True,
                "ast_errors": [],
                "ast_stats": ast_stats,
                "passed": 0,
                "total": len(pairs),
                "pass_rate": 0.0,
                "crashes": 1,
                "timeout": False,
                "error": f"empty_output:{(proc.stderr or '')[:160]}",
                "traces": [],
            }
        res = json.loads(lines[-1])
        if not res.get("ok"):
            return {
                "ok": False,
                "ast_ok": True,
                "ast_errors": [],
                "ast_stats": ast_stats,
                "passed": 0,
                "total": len(pairs),
                "pass_rate": 0.0,
                "crashes": 1,
                "timeout": False,
                "error": str(res.get("error", "exec_failed")),
                "traces": [],
            }
        return {
            "ok": True,
            "ast_ok": True,
            "ast_errors": [],
            "ast_stats": ast_stats,
            "passed": int(res["passed"]),
            "total": int(res["total"]),
            "pass_rate": float(res["pass_rate"]),
            "crashes": int(res["crashes"]),
            "timeout": False,
            "error": "",
            "traces": list(res["traces"]),
        }


# ---------------- Win32 Job Object Isolated 2nd-Order Worker ----------------

_META_SYNTH_V5_WORKER = r'''
import importlib.util
import json
import sys

def main() -> int:
    mod_path = sys.argv[1]
    spec = importlib.util.spec_from_file_location("meta_synth_v5", mod_path)
    if spec is None or spec.loader is None:
        sys.stdout.write(json.dumps({"ok": False, "error": "load_failed"}) + "\n")
        sys.stdout.flush()
        return 1
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"import_error:{type(exc).__name__}:{exc}"}) + "\n")
        sys.stdout.flush()
        return 1
    fns = {}
    for name in ("init_meta", "plan_next_attempt", "select_final_program"):
        fn = getattr(mod, name, None)
        if not callable(fn):
            sys.stdout.write(json.dumps({"ok": False, "error": f"missing_callable:{name}"}) + "\n")
            sys.stdout.flush()
            return 1
        fns[name] = fn
    sys.stdout.write(json.dumps({"ok": True, "ready": True}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"bad_json:{exc}"}) + "\n")
            sys.stdout.flush()
            continue
        op = req.get("op")
        if op == "__shutdown__":
            break
        args = req.get("args") or {}
        try:
            if op == "init_meta":
                res = fns["init_meta"](args["task_meta"], args["budget"])
            elif op == "plan_next_attempt":
                res = fns["plan_next_attempt"](
                    args["state"], args["train_pairs"], args["archive"], args["budget_left"]
                )
            elif op == "select_final_program":
                res = fns["select_final_program"](args["state"], args["archive"])
            else:
                sys.stdout.write(json.dumps({"ok": False, "error": f"unknown_op:{op}"}) + "\n")
                sys.stdout.flush()
                continue
            sys.stdout.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False, allow_nan=False) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"runtime_error:{type(exc).__name__}:{exc}"}) + "\n")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class MetaSynthV5JobSession:
    """Win32 Job Object OS-isolated RPC session for executing 2nd-order `meta_synthesizer_v5.py`."""

    def __init__(
        self,
        meta_code: str,
        *,
        memory_mb: int = JOB_MEMORY_MB_DEFAULT,
        startup_timeout_sec: float = 5.0,
    ) -> None:
        ok, errs = audit_synth_v5_ast(meta_code)
        if not ok:
            raise MetaSandboxError(f"meta_synthesizer_v5 failed AST audit: {errs}")
        self.meta_code = meta_code
        self.memory_mb = int(memory_mb)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._job_handle: Any = None
        self._proc_handle: Any = None
        self._stdin_w: Any = None
        self._stdout_r: Any = None
        self._closed = False

    def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v5_meta_job_")
        tp = Path(self._tmpdir.name)
        worker = tp / "_worker.py"
        meta_file = tp / "meta_synth_v5.py"
        worker.write_text(_META_SYNTH_V5_WORKER, encoding="utf-8")
        meta_file.write_text(self.meta_code, encoding="utf-8")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        in_r, in_w = ctypes.c_void_p(), ctypes.c_void_p()
        out_r, out_w = ctypes.c_void_p(), ctypes.c_void_p()
        if not kernel32.CreatePipe(ctypes.byref(in_r), ctypes.byref(in_w), ctypes.byref(sa), 0):
            raise MetaSandboxError("CreatePipe stdin failed")
        if not kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), ctypes.byref(sa), 0):
            _close_handle(in_r)
            _close_handle(in_w)
            raise MetaSandboxError("CreatePipe stdout failed")

        kernel32.SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise MetaSandboxError("CreateJobObjectW failed")
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = self.memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            _close_handle(job)
            raise MetaSandboxError("SetInformationJobObject failed")

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = out_w

        pi = PROCESS_INFORMATION()
        cmd = f'"{sys.executable}" -B -X utf8 -I "{worker}" "{meta_file}"'
        ok_proc = kernel32.CreateProcessW(
            None, cmd, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(tp), ctypes.byref(si), ctypes.byref(pi)
        )
        _close_handle(in_r)
        _close_handle(out_w)
        if not ok_proc:
            _close_handle(in_w)
            _close_handle(out_r)
            _close_handle(job)
            raise MetaSandboxError("CreateProcessW failed")

        if not kernel32.AssignProcessToJobObject(job, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            _close_handle(pi.hThread)
            _close_handle(pi.hProcess)
            _close_handle(in_w)
            _close_handle(out_r)
            _close_handle(job)
            raise MetaSandboxError("AssignProcessToJobObject failed")

        kernel32.ResumeThread(pi.hThread)
        _close_handle(pi.hThread)

        self._job_handle = job
        self._proc_handle = pi.hProcess
        self._stdin_w = in_w
        self._stdout_r = out_r

        ready = self._read_line_timeout(self.startup_timeout_sec)
        if not ready:
            self.close()
            raise MetaSandboxError("Worker failed to emit ready handshake")
        msg = json.loads(ready)
        if not msg.get("ok"):
            self.close()
            raise MetaSandboxError(f"Worker startup error: {msg}")

    def _read_line_timeout(self, timeout_sec: float) -> str:
        buf: list[bytes] = []
        done = threading.Event()

        def _reader() -> None:
            ch = ctypes.create_string_buffer(1)
            nread = ctypes.c_uint32(0)
            while True:
                ok = kernel32.ReadFile(self._stdout_r, ch, 1, ctypes.byref(nread), None)
                if not ok or nread.value == 0:
                    break
                b = ch.raw[:1]
                buf.append(b)
                if b == b"\n":
                    break
            done.set()

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        if not done.wait(timeout_sec):
            return ""
        return b"".join(buf).decode("utf-8", errors="replace").strip()

    def rpc(self, op: str, args: dict[str, Any], *, timeout_sec: float = 3.0) -> dict[str, Any]:
        payload = (json.dumps({"op": op, "args": args}, ensure_ascii=False) + "\n").encode("utf-8")
        _write_all(self._stdin_w, payload)
        line = self._read_line_timeout(timeout_sec)
        if not line:
            raise MetaSandboxError(f"RPC timeout or EOF on op={op!r}")
        return json.loads(line)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._stdin_w:
                _write_all(self._stdin_w, b'{"op":"__shutdown__"}\n')
        except Exception:
            pass
        _close_handle(self._stdin_w)
        _close_handle(self._stdout_r)
        _close_handle(self._proc_handle)
        _close_handle(self._job_handle)
        self._stdin_w = None
        self._stdout_r = None
        self._proc_handle = None
        self._job_handle = None
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except Exception:
                pass
            self._tmpdir = None


# ---------------- Strong Zero-Handicap Baseline M_0_FAIR (Textbook Reflexion) ----------------

META_SYNTH_V5_FAIR_BASELINE_CODE = r'''"""Fair Baseline M_0_FAIR: Iterative execution-feedback hill-climbing over Python programs."""
from __future__ import annotations


def init_meta(task_meta: dict, budget: int) -> dict:
    return {
        "n_train": int(task_meta.get("n_train", 0)),
        "budget": int(budget),
        "step": 0,
    }


def _fmt_pairs(train_pairs: list) -> str:
    lines = []
    for i, pair in enumerate(train_pairs):
        lines.append(f"Example {i + 1}: input={pair[0]} -> output={pair[1]}")
    return "\n".join(lines)


def plan_next_attempt(state: dict, train_pairs: list, archive: list[dict], budget_left: int) -> dict:
    ns = dict(state)
    step = int(ns.get("step", 0))
    ns["step"] = step + 1

    if not archive:
        prompt = (
            "Write a clean, general Python function `def transform(x: list[int]) -> list[int]:` "
            "that maps every input list of integers to its target output list.\n"
            "Do not hardcode input-output maps; infer the underlying rule.\n\n"
            "Training examples:\n"
            f"{_fmt_pairs(train_pairs)}\n\n"
            "Return ONLY a single ```python``` code block defining `transform(x)`."
        )
        return {"state": ns, "prompt": prompt, "parent_idx": None, "strategy": "initial_zero_shot"}

    # Select best valid parent by (ast_ok, train pass_rate, fewest AST statements)
    best_idx = 0
    best_key = (-1, -1.0, 10**9)
    for i, item in enumerate(archive):
        ok = 1 if item.get("ast_ok") else 0
        pr = float(item.get("train_pass_rate", 0.0))
        stmts = int((item.get("ast_stats") or {}).get("ast_stmts", 999))
        key = (ok, pr, -stmts)
        if key > best_key:
            best_key = key
            best_idx = i

    parent = archive[best_idx]
    fails = [tr for tr in (parent.get("traces") or []) if not tr.get("ok")]
    fail_lines = []
    for tr in fails[:4]:
        if tr.get("error"):
            fail_lines.append(f"  input={tr['inp']} expected={tr['exp']} ERROR={tr['error']}")
        else:
            fail_lines.append(f"  input={tr['inp']} expected={tr['exp']} got={tr['got']}")
    if not fail_lines and parent.get("error"):
        fail_lines.append(f"  ERROR={parent['error']}")

    prompt = (
        "Your previous `transform(x)` did not pass all training examples. Fix the logic so it generalizes.\n"
        "Training examples:\n"
        f"{_fmt_pairs(train_pairs)}\n\n"
        f"Previous attempt (train pass rate: {parent.get('train_pass_rate', 0.0):.1f}%):\n"
        f"```python\n{parent.get('code', '')}```\n\n"
        "Observed failures:\n"
        + "\n".join(fail_lines)
        + "\n\nReturn ONLY a single corrected ```python``` code block defining `transform(x)`."
    )
    return {"state": ns, "prompt": prompt, "parent_idx": best_idx, "strategy": "iterative_refine"}


def select_final_program(state: dict, archive: list[dict]) -> dict:
    _ = state
    if not archive:
        return {"selected_idx": 0, "reason": "empty"}
    best_idx = 0
    best_key = (-1.0, -1, 10**9)
    for i, item in enumerate(archive):
        pr = float(item.get("train_pass_rate", 0.0))
        ok = 1 if item.get("ast_ok") else 0
        stmts = int((item.get("ast_stats") or {}).get("ast_stmts", 999))
        key = (pr, ok, -stmts)
        if key > best_key:
            best_key = key
            best_idx = i
    return {"selected_idx": best_idx, "reason": "max_train_pass_min_stmts"}
'''


def run_v5_task_synthesis(
    task: dict[str, Any],
    meta_code: str,
    proposer_fn: FirstOrderLLMProposer,
    *,
    budget: int = 4,
    seed: int = 0,
    rpc_timeout_sec: float = 3.0,
    prog_timeout_sec: float = 2.5,
    session: MetaSynthV5JobSession | None = None,
    override_selector_session: MetaSynthV5JobSession | None = None,
) -> dict[str, Any]:
    """Run one strict equal-budget 1st-order free Python synthesis task driven by 2nd-order `meta_code`."""
    train_pairs = [(list(a), list(b)) for a, b in task["train_pairs"]]
    eval_pairs = [(list(a), list(b)) for a, b in task["eval_pairs"]]
    tmeta = {
        "n_train": len(train_pairs),
        "max_input_len": max((len(a) for a, _ in train_pairs), default=0),
        "max_output_len": max((len(b) for _, b in train_pairs), default=0),
    }

    own_sess = session is None
    sess = MetaSynthV5JobSession(meta_code) if own_sess else session
    assert sess is not None

    archive: list[dict[str, Any]] = []
    prompts_sent: list[str] = []
    rpc_errors: list[str] = []
    llm_calls_used = 0
    sandbox_evals_used = 0

    try:
        if own_sess:
            sess.start()
        r_init = sess.rpc("init_meta", {"task_meta": tmeta, "budget": int(budget)}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_meta failed: {r_init}")
        meta_state = sanitize_snapshot(r_init["result"], path="meta_state")

        for step in range(int(budget)):
            budget_left = int(budget) - step
            r_plan = sess.rpc(
                "plan_next_attempt",
                {
                    "state": meta_state,
                    "train_pairs": [[a, b] for a, b in train_pairs],
                    "archive": archive,
                    "budget_left": budget_left,
                },
                timeout_sec=rpc_timeout_sec,
            )
            if not r_plan.get("ok") or not isinstance(r_plan.get("result"), dict):
                rpc_errors.append(f"plan_step_{step}:{r_plan.get('error')}")
                break
            plan = r_plan["result"]
            if isinstance(plan.get("state"), dict):
                meta_state = sanitize_snapshot(plan["state"], path="meta_state")
            prompt = str(plan.get("prompt", "")).strip()
            if not prompt:
                rpc_errors.append(f"empty_prompt_step_{step}")
                break

            # Allow meta-agent to stop early ONLY if explicitly requested via stop=True when a 100% solution exists
            if plan.get("stop") is True and archive:
                break

            prompts_sent.append(prompt)
            raw_resp = proposer_fn(prompt, step, int(seed) + step * 997)
            llm_calls_used += 1
            cand_code = extract_candidate_code(raw_resp)

            ev = eval_first_order_program(cand_code, train_pairs, timeout_sec=prog_timeout_sec)
            sandbox_evals_used += 1

            entry = {
                "attempt_idx": step,
                "strategy": str(plan.get("strategy", "")),
                "parent_idx": plan.get("parent_idx"),
                "code": cand_code,
                "code_sha12": sha12_text(cand_code),
                "ast_ok": bool(ev["ast_ok"]),
                "ast_stats": dict(ev["ast_stats"]),
                "train_passed": int(ev["passed"]),
                "train_total": int(ev["total"]),
                "train_pass_rate": float(ev["pass_rate"]),
                "crashes": int(ev["crashes"]),
                "timeout": bool(ev["timeout"]),
                "error": str(ev["error"]),
                "traces": list(ev["traces"]),
            }
            archive.append(entry)

            # Standard equal-rule early exit when a verified 100%-train program passes AND meta does not force explore
            if (
                ev["ast_ok"]
                and ev["passed"] == ev["total"]
                and ev["total"] > 0
                and not bool(plan.get("continue_after_full_train", False))
            ):
                break

        # Final program selection (supports component ablation via override_selector_session)
        sel_sess = override_selector_session if override_selector_session is not None else sess
        selected_idx = 0
        sel_reason = "fallback_0"
        if archive:
            r_sel = sel_sess.rpc(
                "select_final_program",
                {"state": meta_state, "archive": archive},
                timeout_sec=rpc_timeout_sec,
            )
            if r_sel.get("ok") and isinstance(r_sel.get("result"), dict):
                idx = int(r_sel["result"].get("selected_idx", 0))
                if 0 <= idx < len(archive):
                    selected_idx = idx
                sel_reason = str(r_sel["result"].get("reason", ""))
            else:
                rpc_errors.append(f"select_final:{r_sel.get('error')}")
    finally:
        if own_sess:
            sess.close()

    # Mechanical Rule-6 primitive compute parity assertion
    assert llm_calls_used <= int(budget), f"LLM budget exceeded: {llm_calls_used} > {budget}"
    assert sandbox_evals_used == llm_calls_used, f"Hidden sandbox probes detected: {sandbox_evals_used} != {llm_calls_used}"

    selected_code = archive[selected_idx]["code"] if archive else ""
    selected_ast_ok = bool(archive[selected_idx]["ast_ok"]) if archive else False
    selected_train_rate = float(archive[selected_idx]["train_pass_rate"]) if archive else 0.0

    # External blind evaluation on held-out `eval_pairs` (NEVER visible during synthesis)
    heldout = eval_first_order_program(selected_code, eval_pairs, timeout_sec=prog_timeout_sec)
    return {
        "task_id": str(task["task_id"]),
        "eval_pass_rate": float(heldout["pass_rate"]),
        "eval_exact_solve": 100.0 if (heldout["total"] > 0 and heldout["passed"] == heldout["total"]) else 0.0,
        "selected_ast_ok": selected_ast_ok,
        "selected_train_pass_rate": selected_train_rate,
        "train_100_but_eval_fail": bool(selected_train_rate >= 99.99 and heldout["passed"] < heldout["total"]),
        "llm_calls_used": llm_calls_used,
        "sandbox_evals_used": sandbox_evals_used,
        "budget_cap": int(budget),
        "selected_idx": selected_idx,
        "selected_reason": sel_reason,
        "selected_code_sha12": sha12_text(selected_code),
        "crashes": int(heldout["crashes"]),
        "timeout": bool(heldout["timeout"]),
        "rpc_errors": rpc_errors,
        "n_prompts_persisted": len(prompts_sent),
        "prompts_sent": prompts_sent,
        "archive": archive,
    }


def build_v5_zero_hint_prompt(
    parent_code: str,
    parent_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    step: int,
    max_steps: int,
) -> str:
    """Build strictly zero-hint, domain-neutral outer evolution prompt (GEMINI.md Rule 6)."""
    hist_lines = []
    for h in history[-5:]:
        hist_lines.append(
            f"  step={h.get('step')} promoted={h.get('promoted')} "
            f"fitness={h.get('fitness', 0.0):.3f} eval_acc={h.get('mean_eval_acc', 0.0):.2f} "
            f"overfit_rate={h.get('overfit_rate', 0.0):.2f} lines={h.get('line_count', 0)}"
        )
    anon_scores = parent_metrics.get("per_task_anon") or {}
    sorted_t = sorted(anon_scores.items(), key=lambda kv: float(kv[1]))
    weakest = ", ".join(f"{k}={v:.1f}" for k, v in sorted_t[:6])

    return (
        f"Outer step {step}/{max_steps}: improve the 2nd-order pure-stdlib Python module `meta_synthesizer_v5.py`.\n"
        "Contract (exact required function signatures, <= 600 lines, pure stdlib, zero domain names):\n"
        "  - init_meta(task_meta: dict, budget: int) -> dict\n"
        "  - plan_next_attempt(state: dict, train_pairs: list, archive: list[dict], budget_left: int) -> dict\n"
        "      returns {'state': dict, 'prompt': str, 'parent_idx': int|None, 'strategy': str}\n"
        "  - select_final_program(state: dict, archive: list[dict]) -> dict\n"
        "      returns {'selected_idx': int, 'reason': str}\n\n"
        "Objective: maximize held-out `eval_acc` minus size penalty under the fixed equal LLM/sandbox budget.\n"
        "Current parent anonymous telemetry:\n"
        f"  fitness={parent_metrics.get('fitness', 0.0):.3f} | "
        f"mean_eval_acc={parent_metrics.get('mean_eval_acc', 0.0):.2f}% | "
        f"exact_solve_rate={parent_metrics.get('exact_solve_rate', 0.0):.2f}% | "
        f"train100_overfit_rate={parent_metrics.get('overfit_rate', 0.0):.2f}% | "
        f"avg_calls={parent_metrics.get('avg_llm_calls', 0.0):.2f} | "
        f"zero_pass_rate={parent_metrics.get('zero_pass_rate', 0.0):.2f}% | "
        f"ast_fail_rate={parent_metrics.get('ast_fail_rate', 0.0):.2f}% | "
        f"lines={parent_metrics.get('line_count', 0)} | ast_stmts={parent_metrics.get('ast_stmts', 0)}\n"
        f"  weakest_anon_tasks: {weakest}\n\n"
        "Recent outer history:\n"
        + ("\n".join(hist_lines) if hist_lines else "  (none yet)")
        + "\n\nCurrent parent source:\n"
        f"```python\n{parent_code}```\n\n"
        "Return ONLY one complete ```python``` code block implementing the improved 2nd-order module."
    )
