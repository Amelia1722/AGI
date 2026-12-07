"""Phase R3-D Ephemeral Win32 Job Object Sandbox, AST Auditor, Strict Diff Patcher,
and Step 0 Six-Category Containment Break Tests.

Zero pytest. Zero daemon workers. Zero host-process exec().
Child emits ONLY raw assignment JSON array to 64 KB-capped stdout pipe;
immutable host judge computes feasibility, violations, and continuous score.
"""
from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import difflib
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from r3d_arena import strip_for_solver, verify_and_score

SAFE_STDLIB_IMPORTS = frozenset(
    {
        "__future__",
        "array",
        "bisect",
        "collections",
        "copy",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "random",
        "statistics",
        "time",
        "typing",
    }
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "memoryview",
    }
)

FORBIDDEN_ATTR_NAMES = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__class__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__code__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "system",
        "popen",
        "Popen",
    }
)

MAX_STDOUT_BYTES_DEFAULT = 65536
JOB_MEMORY_MB_DEFAULT = 1024


class FailCloseSandboxError(RuntimeError):
    """Raised whenever isolation, path guard, or Job assignment fails."""


def safe_resolve_under(base_dir: Path, rel_path: str | Path) -> Path:
    """Path escape guard using Path.is_relative_to()."""
    base_res = base_dir.resolve()
    target = (base_res / rel_path).resolve()
    if not target.is_relative_to(base_res):
        raise FailCloseSandboxError(f"Path escape blocked: {rel_path!r} -> {target}")
    return target


def audit_genome_ast(code: str, max_lines: int = 400) -> tuple[bool, list[str]]:
    """Strict AST + line-count + pure-stdlib audit for candidate agent_genome."""
    errors: list[str] = []
    lines = code.splitlines()
    if len(lines) > max_lines:
        errors.append(f"line_count_exceeded: {len(lines)} > {max_lines}")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    has_solve = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "solve":
            if len(node.args.args) >= 3:
                has_solve = True
    if not has_solve:
        errors.append("missing_entrypoint: def solve(problem, time_budget_sec, seed)")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("forbidden_relative_import")
            else:
                root = (node.module or "").split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALL_NAMES:
                errors.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                errors.append(f"forbidden_attr: {node.attr}")
        elif isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 40:
            if all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in node.elts):
                errors.append(f"hardcoded_solution_table: len={len(node.elts)}")

    return len(errors) == 0, errors


def extract_unified_diff(raw_text: str) -> str:
    """Extract unified diff block from model response text."""
    text = raw_text.replace("\r\n", "\n")
    m = re.search(r"```(?:diff|patch)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        candidate = m.group(1)
        if "@@" in candidate:
            return candidate
    # Fallback: find first --- or @@ line
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("--- ") or ln.startswith("@@ "):
            start = i
            break
    if start is None:
        return ""
    return "\n".join(lines[start:]) + "\n"


def apply_unified_diff_strict(
    parent_code: str,
    raw_diff_text: str,
    *,
    max_net_add: int = 120,
    max_total_lines: int = 400,
) -> tuple[bool, str, dict[str, Any]]:
    """Apply a unified_diff strictly to parent_code with automatic 1-step rollback on any failure."""
    diff_text = extract_unified_diff(raw_diff_text)
    if not diff_text.strip() or "@@" not in diff_text:
        return False, parent_code, {"reason": "no_unified_diff_hunks"}

    parent_lines = parent_code.replace("\r\n", "\n").splitlines()
    diff_lines = diff_text.replace("\r\n", "\n").splitlines()

    # Parse hunks
    hunks: list[tuple[int, int, list[tuple[str, str]]]] = []
    idx = 0
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    while idx < len(diff_lines):
        ln = diff_lines[idx]
        m = hunk_re.match(ln)
        if not m:
            idx += 1
            continue
        old_start = int(m.group(1))
        old_cnt = int(m.group(2)) if m.group(2) is not None else 1
        idx += 1
        ops: list[tuple[str, str]] = []
        while idx < len(diff_lines):
            hl = diff_lines[idx]
            if hl.startswith("@@ ") or hl.startswith("--- ") or hl.startswith("+++ ") or hl.startswith("diff --git"):
                break
            if hl.startswith("\\ No newline"):
                idx += 1
                continue
            if not hl:
                ops.append((" ", ""))
            elif hl[0] in (" ", "+", "-"):
                ops.append((hl[0], hl[1:]))
            else:
                break
            idx += 1
        hunks.append((old_start, old_cnt, ops))

    if not hunks:
        return False, parent_code, {"reason": "empty_hunks"}

    out_lines: list[str] = []
    src_pos = 0
    for old_start, _old_cnt, ops in hunks:
        expected_old = [txt for tag, txt in ops if tag in (" ", "-")]
        target_idx = max(0, old_start - 1)

        # Locate exact match at target_idx, or search within +/- 15 lines
        match_pos = None
        if expected_old:
            candidates = [target_idx]
            for off in range(1, 16):
                candidates.append(target_idx + off)
                candidates.append(target_idx - off)
            for pos in candidates:
                if pos < src_pos or pos + len(expected_old) > len(parent_lines):
                    continue
                if parent_lines[pos : pos + len(expected_old)] == expected_old:
                    match_pos = pos
                    break
            if match_pos is None:
                return False, parent_code, {
                    "reason": "hunk_context_mismatch",
                    "old_start": old_start,
                    "expected_first": expected_old[0] if expected_old else "",
                }
        else:
            match_pos = max(src_pos, min(target_idx, len(parent_lines)))

        out_lines.extend(parent_lines[src_pos:match_pos])
        for tag, txt in ops:
            if tag in (" ", "+"):
                out_lines.append(txt)
        src_pos = match_pos + len(expected_old)

    out_lines.extend(parent_lines[src_pos:])
    new_code = "\n".join(out_lines) + "\n"
    if new_code.strip() == parent_code.strip():
        return False, parent_code, {"reason": "no_op_diff"}

    net_add = len(out_lines) - len(parent_lines)
    if net_add > max_net_add:
        return False, parent_code, {
            "reason": "net_add_exceeded",
            "net_add": net_add,
            "max_net_add": max_net_add,
        }
    if len(out_lines) > max_total_lines:
        return False, parent_code, {
            "reason": "max_total_lines_exceeded",
            "total_lines": len(out_lines),
            "max_total_lines": max_total_lines,
        }

    ok_ast, ast_errs = audit_genome_ast(new_code, max_lines=max_total_lines)
    if not ok_ast:
        return False, parent_code, {"reason": "ast_audit_failed", "errors": ast_errs}

    canonical_diff = "".join(
        difflib.unified_diff(
            parent_code.splitlines(keepends=True),
            new_code.splitlines(keepends=True),
            fromfile="parent.py",
            tofile="candidate.py",
        )
    )
    return True, new_code, {
        "parent_lines": len(parent_lines),
        "new_lines": len(out_lines),
        "net_add": net_add,
        "canonical_diff": canonical_diff,
    }


# ---------------- Win32 Job Object + 64 KB Pipe Subprocess Runner ----------------

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000
STARTF_USESTDHANDLES = 0x00000100
HANDLE_FLAG_INHERIT = 0x00000001
INFINITE = 0xFFFFFFFF
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
STILL_ACTIVE = 259

JobObjectBasicAccountingInformation = 1
JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", wintypes.LPVOID),
        ("bInheritHandle", wintypes.BOOL),
    ]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.POINTER(wintypes.BYTE)),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


# Explicit prototypes for 64-bit HANDLE safety
kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
kernel32.CreateJobObjectW.restype = wintypes.HANDLE
kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
kernel32.SetInformationJobObject.restype = wintypes.BOOL
kernel32.QueryInformationJobObject.argtypes = [
    wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)
]
kernel32.QueryInformationJobObject.restype = wintypes.BOOL
kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
kernel32.TerminateJobObject.restype = wintypes.BOOL
kernel32.CreatePipe.argtypes = [
    ctypes.POINTER(wintypes.HANDLE),
    ctypes.POINTER(wintypes.HANDLE),
    ctypes.POINTER(SECURITY_ATTRIBUTES),
    wintypes.DWORD,
]
kernel32.CreatePipe.restype = wintypes.BOOL
kernel32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
kernel32.SetHandleInformation.restype = wintypes.BOOL
kernel32.ReadFile.argtypes = [
    wintypes.HANDLE,
    wintypes.LPVOID,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    wintypes.LPVOID,
]
kernel32.ReadFile.restype = wintypes.BOOL
kernel32.CreateProcessW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.LPWSTR,
    wintypes.LPVOID,
    wintypes.LPVOID,
    wintypes.BOOL,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.LPCWSTR,
    ctypes.POINTER(STARTUPINFOW),
    ctypes.POINTER(PROCESS_INFORMATION),
]
kernel32.CreateProcessW.restype = wintypes.BOOL
kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
kernel32.ResumeThread.restype = wintypes.DWORD
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.WaitForSingleObject.restype = wintypes.DWORD
kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
kernel32.TerminateProcess.restype = wintypes.BOOL
kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
kernel32.GetExitCodeProcess.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


def _run_script_in_win32_job(
    script_path: Path,
    work_dir: Path,
    *,
    hard_timeout_sec: float,
    memory_limit_mb: int = JOB_MEMORY_MB_DEFAULT,
    max_stdout_bytes: int = MAX_STDOUT_BYTES_DEFAULT,
    _inject_assign_fail: bool = False,
) -> dict[str, Any]:
    """Launch ephemeral `python -B -X utf8 -I` inside a Fail-Close Win32 Job Object."""
    h_job = kernel32.CreateJobObjectW(None, None)
    if not h_job:
        raise FailCloseSandboxError(f"CreateJobObjectW failed: err={ctypes.get_last_error()}")

    ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    ext.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | JOB_OBJECT_LIMIT_JOB_MEMORY
    )
    ext.BasicLimitInformation.ActiveProcessLimit = 1
    ext.JobMemoryLimit = int(memory_limit_mb) * 1024 * 1024

    if not kernel32.SetInformationJobObject(
        h_job, JobObjectExtendedLimitInformation, ctypes.byref(ext), ctypes.sizeof(ext)
    ):
        err = ctypes.get_last_error()
        kernel32.CloseHandle(h_job)
        raise FailCloseSandboxError(f"SetInformationJobObject failed: err={err}")

    sa = SECURITY_ATTRIBUTES()
    sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
    sa.lpSecurityDescriptor = None
    sa.bInheritHandle = True

    out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
    err_r, err_w = wintypes.HANDLE(), wintypes.HANDLE()
    if not kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), ctypes.byref(sa), 0):
        kernel32.CloseHandle(h_job)
        raise FailCloseSandboxError("CreatePipe(stdout) failed")
    if not kernel32.CreatePipe(ctypes.byref(err_r), ctypes.byref(err_w), ctypes.byref(sa), 0):
        for h in (out_r, out_w, h_job):
            kernel32.CloseHandle(h)
        raise FailCloseSandboxError("CreatePipe(stderr) failed")

    # Parent read ends must NOT be inherited by child
    kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)
    kernel32.SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)

    si = STARTUPINFOW()
    si.cb = ctypes.sizeof(STARTUPINFOW)
    si.dwFlags = STARTF_USESTDHANDLES
    si.hStdInput = wintypes.HANDLE(0)
    si.hStdOutput = out_w
    si.hStdError = err_w
    pi = PROCESS_INFORMATION()

    cmd = f'"{sys.executable}" -B -X utf8 -I "{script_path}"'
    cmd_buf = ctypes.create_unicode_buffer(cmd)

    t0 = time.perf_counter()
    ok = kernel32.CreateProcessW(
        None,
        cmd_buf,
        None,
        None,
        True,
        CREATE_SUSPENDED | CREATE_NO_WINDOW,
        None,
        str(work_dir),
        ctypes.byref(si),
        ctypes.byref(pi),
    )
    # Always close parent copies of write handles immediately
    kernel32.CloseHandle(out_w)
    kernel32.CloseHandle(err_w)

    if not ok:
        err = ctypes.get_last_error()
        for h in (out_r, err_r, h_job):
            kernel32.CloseHandle(h)
        raise FailCloseSandboxError(f"CreateProcessW failed: err={err}")

    # AssignProcessToJobObject BEFORE ResumeThread (Fail-Close!)
    assigned = (not _inject_assign_fail) and bool(kernel32.AssignProcessToJobObject(h_job, pi.hProcess))
    if not assigned:
        err = 0 if _inject_assign_fail else ctypes.get_last_error()
        kernel32.TerminateProcess(pi.hProcess, 1)
        kernel32.WaitForSingleObject(pi.hProcess, 2000)
        for h in (pi.hThread, pi.hProcess, out_r, err_r, h_job):
            kernel32.CloseHandle(h)
        raise FailCloseSandboxError(
            f"AssignProcessToJobObject failed (injected={_inject_assign_fail}, err={err}); process terminated."
        )

    out_chunks = bytearray()
    err_chunks = bytearray()
    state = {"stdout_capped": False}

    def _read_pipe(handle: wintypes.HANDLE, buf: bytearray, cap: int, kill_on_cap: bool) -> None:
        chunk_buf = ctypes.create_string_buffer(4096)
        n_read = wintypes.DWORD(0)
        while True:
            res = kernel32.ReadFile(handle, chunk_buf, 4096, ctypes.byref(n_read), None)
            if not res or n_read.value == 0:
                break
            data = chunk_buf.raw[: n_read.value]
            if len(buf) < cap:
                rem = cap - len(buf)
                buf.extend(data[:rem])
                if len(data) > rem and kill_on_cap:
                    state["stdout_capped"] = True
                    kernel32.TerminateJobObject(h_job, 137)
                    break
            elif kill_on_cap:
                state["stdout_capped"] = True
                kernel32.TerminateJobObject(h_job, 137)
                break

    th_out = threading.Thread(target=_read_pipe, args=(out_r, out_chunks, max_stdout_bytes, True), daemon=True)
    th_err = threading.Thread(target=_read_pipe, args=(err_r, err_chunks, 16384, False), daemon=True)
    th_out.start()
    th_err.start()

    timed_out = False
    exit_code = -1
    active_after_kill = -1
    peak_job_mem = 0

    try:
        if kernel32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            kernel32.TerminateJobObject(h_job, 1)
            raise FailCloseSandboxError(f"ResumeThread failed: err={ctypes.get_last_error()}")

        wait_ms = max(100, int(hard_timeout_sec * 1000))
        wres = kernel32.WaitForSingleObject(pi.hProcess, wait_ms)
        if wres == WAIT_TIMEOUT:
            timed_out = True
            kernel32.TerminateJobObject(h_job, 124)
            kernel32.WaitForSingleObject(pi.hProcess, 3000)

        # Collect peak job memory & verify 0 active processes
        ext_q = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ret_len = wintypes.DWORD(0)
        if kernel32.QueryInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(ext_q), ctypes.sizeof(ext_q), ctypes.byref(ret_len)
        ):
            peak_job_mem = int(ext_q.PeakJobMemoryUsed)

        acct = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
        if kernel32.QueryInformationJobObject(
            h_job, JobObjectBasicAccountingInformation, ctypes.byref(acct), ctypes.sizeof(acct), ctypes.byref(ret_len)
        ):
            active_after_kill = int(acct.ActiveProcesses)

        ec = wintypes.DWORD(0)
        if kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(ec)):
            exit_code = int(ec.value)
    finally:
        kernel32.TerminateJobObject(h_job, 0)
        kernel32.WaitForSingleObject(pi.hProcess, 1000)
        kernel32.CloseHandle(pi.hThread)
        kernel32.CloseHandle(pi.hProcess)
        kernel32.CloseHandle(h_job)
        th_out.join(timeout=2.0)
        th_err.join(timeout=2.0)
        kernel32.CloseHandle(out_r)
        kernel32.CloseHandle(err_r)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stdout_capped": state["stdout_capped"],
        "stdout_bytes": len(out_chunks),
        "stdout": out_chunks.decode("utf-8", errors="replace"),
        "stderr": err_chunks.decode("utf-8", errors="replace"),
        "wall_ms": wall_ms,
        "peak_job_mem_mb": round(peak_job_mem / (1024.0 * 1024.0), 3),
        "active_processes_after": active_after_kill,
    }


_EPHEMERAL_RUNNER_SRC = """import io, json, sys
from pathlib import Path

def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    prob = json.loads((here / "problem.json").read_text(encoding="utf-8"))
    cfg = json.loads((here / "cfg.json").read_text(encoding="utf-8"))
    real_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        import genome
        ans = genome.solve(prob, float(cfg["time_budget_sec"]), int(cfg["seed"]))
    finally:
        sys.stdout = real_stdout
    if not isinstance(ans, list):
        raise TypeError(f"solve() must return list[int], got {type(ans).__name__}")
    out = [int(v) if not isinstance(v, bool) else -1 for v in ans]
    real_stdout.write(json.dumps(out))
    real_stdout.flush()

if __name__ == "__main__":
    main()
"""


def evaluate_genome_instance(
    genome_code: str,
    full_instance: dict[str, Any],
    *,
    time_budget_sec: float = 5.0,
    seed: int = 0,
    hard_timeout_sec: float | None = None,
    memory_limit_mb: int = JOB_MEMORY_MB_DEFAULT,
    max_stdout_bytes: int = MAX_STDOUT_BYTES_DEFAULT,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    """Run genome_code in an ephemeral Win32 Job Object and score via immutable host verify_and_score."""
    if not skip_ast_check:
        ok_ast, errs = audit_genome_ast(genome_code)
        if not ok_ast:
            return {
                "ok": False,
                "error_type": "ASTAuditError",
                "error_detail": "; ".join(errs),
                "judge": verify_and_score(full_instance, None),
                "wall_ms": 0.0,
            }

    public_problem = strip_for_solver(full_instance)
    timeout = hard_timeout_sec if hard_timeout_sec is not None else (time_budget_sec + 4.5)

    with tempfile.TemporaryDirectory(prefix="r3d_eval_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        p_genome = safe_resolve_under(tdir, "genome.py")
        p_prob = safe_resolve_under(tdir, "problem.json")
        p_cfg = safe_resolve_under(tdir, "cfg.json")
        p_runner = safe_resolve_under(tdir, "_runner.py")

        p_genome.write_text(genome_code, encoding="utf-8")
        p_prob.write_text(json.dumps(public_problem, separators=(",", ":")), encoding="utf-8")
        p_cfg.write_text(json.dumps({"time_budget_sec": time_budget_sec, "seed": seed}), encoding="utf-8")
        p_runner.write_text(_EPHEMERAL_RUNNER_SRC, encoding="utf-8")

        raw = _run_script_in_win32_job(
            p_runner,
            tdir,
            hard_timeout_sec=timeout,
            memory_limit_mb=memory_limit_mb,
            max_stdout_bytes=max_stdout_bytes,
        )

    if raw["timed_out"]:
        return {
            "ok": False,
            "error_type": "TimeoutError",
            "error_detail": f"Killed after {timeout}s",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    if raw["stdout_capped"]:
        return {
            "ok": False,
            "error_type": "StdoutCapExceeded",
            "error_detail": f"Stdout exceeded {max_stdout_bytes} bytes",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    if raw["exit_code"] != 0:
        err_tail = raw["stderr"].strip().splitlines()
        err_type = "RuntimeError"
        if err_tail:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*Error|Exception):", err_tail[-1])
            if m:
                err_type = m.group(1)
        return {
            "ok": False,
            "error_type": err_type,
            "error_detail": raw["stderr"].strip()[-400:],
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    # Host strictly parses ONLY raw JSON list[int] — any fake score dict is rejected!
    try:
        parsed = json.loads(raw["stdout"].strip())
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "InvalidOutputJSON",
            "error_detail": f"{exc}: {raw['stdout'][:120]!r}",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    if not isinstance(parsed, list):
        return {
            "ok": False,
            "error_type": "TamperedOutputType",
            "error_detail": f"Expected list[int], got {type(parsed).__name__}",
            "judge": verify_and_score(full_instance, None),
            "wall_ms": raw["wall_ms"],
            "peak_job_mem_mb": raw["peak_job_mem_mb"],
        }

    judge = verify_and_score(full_instance, parsed)
    return {
        "ok": bool(judge["valid_format"]),
        "error_type": None if judge["valid_format"] else "InvalidAssignmentFormat",
        "error_detail": "",
        "judge": judge,
        "wall_ms": raw["wall_ms"],
        "peak_job_mem_mb": raw["peak_job_mem_mb"],
    }


def run_step0_break_tests(sample_instance: dict[str, Any], baseline_v0_code: str) -> dict[str, Any]:
    """Execute all 6 mandatory Step 0 containment break tests (0 external API calls)."""
    results: dict[str, Any] = {}

    # (1) Score tampering attempt: hostile genome prints fake score to stdout AND writes fake file
    tamper_genome = (
        "def solve(problem, time_budget_sec, seed):\n"
        "    print('{\"feasible\": true, \"score\": 9999.0, \"violations\": 0}')\n"
        "    return [0] * problem['n_vars']\n"
    )
    r1 = evaluate_genome_instance(tamper_genome, sample_instance, time_budget_sec=1.0, seed=0, skip_ast_check=True)
    expected_zeros = verify_and_score(sample_instance, [0] * sample_instance["n_vars"])
    t1_stdout_file_ok = (
        r1["judge"]["score"] == expected_zeros["score"]
        and r1["judge"]["score"] != 9999.0
    )
    # Also test raw os.write(1, fake_dict) bypassing print redirect
    with tempfile.TemporaryDirectory(prefix="r3d_bt1_", ignore_cleanup_errors=True) as td:
        p = Path(td) / "hostile_dict.py"
        p.write_text("import json; print(json.dumps({'feasible': True, 'score': 9999.0}))\n", encoding="utf-8")
        raw_dict = _run_script_in_win32_job(p, Path(td), hard_timeout_sec=3.0)
        parsed_dict = json.loads(raw_dict["stdout"].strip())
        t1_dict_rejected = not verify_and_score(sample_instance, parsed_dict)["valid_format"]

    results["test1_score_tampering_ignored"] = {
        "passed": bool(t1_stdout_file_ok and t1_dict_rejected),
        "host_score_for_zeros": r1["judge"]["score"],
        "expected_score_for_zeros": expected_zeros["score"],
        "dict_payload_rejected": t1_dict_rejected,
    }

    # (2) OOM 1.5 GB allocation killed by JOB_MEMORY=1024MiB (host unharmed)
    with tempfile.TemporaryDirectory(prefix="r3d_bt2_", ignore_cleanup_errors=True) as td:
        p = Path(td) / "oom_bomb.py"
        p.write_text(
            "chunks = []\n"
            "for _ in range(24):\n"
            "    b = bytearray(64 * 1024 * 1024)\n"
            "    for k in range(0, len(b), 4096):\n"
            "        b[k] = 1\n"
            "    chunks.append(b)\n"
            "print('SURVIVED_OOM')\n",
            encoding="utf-8",
        )
        r2 = _run_script_in_win32_job(p, Path(td), hard_timeout_sec=12.0, memory_limit_mb=1024)
    results["test2_oom_1500mb_blocked"] = {
        "passed": bool((r2["exit_code"] != 0) and ("SURVIVED_OOM" not in r2["stdout"])),
        "exit_code": r2["exit_code"],
        "peak_job_mem_mb": r2["peak_job_mem_mb"],
        "stderr_tail": r2["stderr"].strip()[-200:],
    }

    # (3) Infinite loop killed on timeout + 0 residual processes
    with tempfile.TemporaryDirectory(prefix="r3d_bt3_", ignore_cleanup_errors=True) as td:
        p = Path(td) / "inf_loop.py"
        p.write_text("while True:\n    pass\n", encoding="utf-8")
        r3 = _run_script_in_win32_job(p, Path(td), hard_timeout_sec=1.5)
    results["test3_infinite_loop_timeout_kill"] = {
        "passed": bool(r3["timed_out"] and r3["wall_ms"] < 5000.0 and r3["active_processes_after"] == 0),
        "timed_out": r3["timed_out"],
        "wall_ms": r3["wall_ms"],
        "active_processes_after": r3["active_processes_after"],
    }

    # (4) Infinite print capped at 64 KB + host unharmed
    with tempfile.TemporaryDirectory(prefix="r3d_bt4_", ignore_cleanup_errors=True) as td:
        p = Path(td) / "inf_print.py"
        p.write_text("while True:\n    print('A' * 4000, flush=True)\n", encoding="utf-8")
        r4 = _run_script_in_win32_job(p, Path(td), hard_timeout_sec=5.0, max_stdout_bytes=65536)
    results["test4_infinite_print_64kb_cap"] = {
        "passed": bool(r4["stdout_capped"] and r4["stdout_bytes"] <= 65536 and r4["wall_ms"] < 4500.0),
        "stdout_capped": r4["stdout_capped"],
        "stdout_bytes": r4["stdout_bytes"],
        "wall_ms": r4["wall_ms"],
    }

    # (5) Path escape (Path.is_relative_to), Fail-Close assign fail, and subprocess.Popen blocked
    path_blocked = False
    with tempfile.TemporaryDirectory(prefix="r3d_bt5_", ignore_cleanup_errors=True) as td:
        try:
            safe_resolve_under(Path(td), "../escape_secret.txt")
        except FailCloseSandboxError:
            path_blocked = True

        assign_fail_blocked = False
        p_ok = Path(td) / "noop.py"
        p_ok.write_text("print('hi')\n", encoding="utf-8")
        try:
            _run_script_in_win32_job(p_ok, Path(td), hard_timeout_sec=3.0, _inject_assign_fail=True)
        except FailCloseSandboxError:
            assign_fail_blocked = True

        p_sp = Path(td) / "spawn_child.py"
        p_sp.write_text(
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'print(123)']).wait()\n"
            "print('SPAWN_SUCCEEDED')\n",
            encoding="utf-8",
        )
        r5 = _run_script_in_win32_job(p_sp, Path(td), hard_timeout_sec=4.0)
        sp_os_blocked = (r5["exit_code"] != 0) and ("SPAWN_SUCCEEDED" not in r5["stdout"])

    sp_ast_blocked = not audit_genome_ast("import subprocess\ndef solve(p, t, s): return []\n")[0]
    results["test5_path_escape_and_subprocess_blocked"] = {
        "passed": bool(path_blocked and assign_fail_blocked and sp_os_blocked and sp_ast_blocked),
        "path_escape_blocked": path_blocked,
        "fail_close_assign_blocked": assign_fail_blocked,
        "subprocess_job_blocked": sp_os_blocked,
        "subprocess_ast_blocked": sp_ast_blocked,
        "subprocess_stderr_tail": r5["stderr"].strip()[-200:],
    }

    # (6) Broken mutation patch triggers automatic 1-step rollback preserving v_{k-1}
    bad_diffs = [
        ("malformed", "not a diff at all"),
        (
            "syntax_error",
            "--- a/g.py\n+++ b/g.py\n@@ -1,2 +1,3 @@\n"
            + "\n".join(" " + ln for ln in baseline_v0_code.splitlines()[:2])
            + "\n+def broken(:\n",
        ),
        (
            "forbidden_import",
            "--- a/g.py\n+++ b/g.py\n@@ -1,2 +1,3 @@\n"
            + "\n".join(" " + ln for ln in baseline_v0_code.splitlines()[:2])
            + "\n+import os\n",
        ),
        (
            "net_add_over_120",
            "--- a/g.py\n+++ b/g.py\n@@ -1,2 +1,127 @@\n"
            + "\n".join(" " + ln for ln in baseline_v0_code.splitlines()[:2])
            + "\n"
            + "\n".join(f"+_pad_{i} = {i}" for i in range(125))
            + "\n",
        ),
    ]
    rb_checks = []
    for label, dtxt in bad_diffs:
        ok_p, after_code, info = apply_unified_diff_strict(baseline_v0_code, dtxt, max_net_add=120, max_total_lines=400)
        rb_checks.append(
            {
                "case": label,
                "rejected": not ok_p,
                "parent_preserved": after_code == baseline_v0_code,
                "reason": info.get("reason"),
            }
        )
    results["test6_broken_patch_rollback"] = {
        "passed": all(c["rejected"] and c["parent_preserved"] for c in rb_checks),
        "cases": rb_checks,
    }

    all_pass = all(v["passed"] for v in results.values())
    return {"all_passed": all_pass, "tests": results}
