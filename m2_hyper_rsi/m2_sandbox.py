"""Phase M2 Stage M2-0: Win32 Job Object Isolated Meta-Agent Sandbox & AST Auditor.

Cleanroom implementation (zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle).
Enforces:
- Pure Python stdlib only, <= 600 lines
- Mandatory 4-function MetaAgent ABI:
    1. diagnose(history, eval_report) -> dict
    2. select_lineage(archive, history) -> dict
    3. build_proposal_spec(parent_code, diag, stepping_stones, domain_contract, budget_state) -> str
    4. decide_promotion(parent_eval, cand_eval, archive, budget_state) -> dict
- Zero domain-specific vocabulary in meta_agent.py
- Strict Win32 Job Object isolation (1024 MiB, ActiveProcessLimit=1, CREATE_SUSPENDED->Assign->Resume,
  python -B -X utf8 -I) with JSON-Lines IPC (zero host-process exec()).
"""
from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

MAX_META_AGENT_LINES = 600
JOB_MEMORY_MB_DEFAULT = 1024
MAX_DIAG_JSON_CHARS = 4000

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
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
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

REQUIRED_META_ABI: dict[str, int] = {
    "diagnose": 2,
    "select_lineage": 2,
    "build_proposal_spec": 5,
    "decide_promotion": 4,
}

# Domain-specific vocabulary forbidden inside meta_agent.py (case-insensitive regex)
BANNED_DOMAIN_VOCAB_PATTERNS: list[tuple[str, str]] = [
    ("r3d", r"\br3d(?:_[a-z0-9_]+)?\b"),
    ("r3e", r"\br3e(?:_[a-z0-9_]+)?\b"),
    ("r3f", r"\br3f(?:_[a-z0-9_]+)?\b"),
    ("r3g", r"\br3g(?:_[a-z0-9_]+)?\b"),
    ("r3h", r"\br3h(?:_[a-z0-9_]+)?\b"),
    ("dom_b_sym", r"\br3" + r"i(?:_[a-z0-9_]+)?\b"),
    ("knapsack", r"\bknapsack\b"),
    ("tsp", r"\btsp\b"),
    ("mealy", r"\bmealy\b"),
    ("sycophancy", r"\bsycophan(?:cy|t(?:ic|s)?)\b"),
    ("junta", r"\bjunta\b"),
    ("iohmm", r"\biohmm\b"),
    ("changepoint", r"\bchange[_-]?point\b"),
    ("holdout16", r"\bholdout16[a-z0-9_]*\b"),
    ("train4_sym", r"\btrain[48]_sym[a-z0-9_]*\b"),
    ("azr_curriculum", r"\bazr_curriculum[a-z0-9_]*\b"),
    ("world_id_t1", r"\b[th][1-4]_0[1-4]\b"),
    ("family_f1_f4", r"\bf[1-4]_[a-z0-9_]+\b"),
]


class MetaSandboxError(RuntimeError):
    """Raised when Win32 Job Object isolation or IPC fails."""


def sha12_text(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()[:12]


def count_ast_stmts(code: str) -> int:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))


def inspect_meta_structure(code: str) -> dict[str, Any]:
    """Extract structural metrics for G-M2-2 (non-wrapper verification)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"ast_ok": False, "lines": len(code.splitlines()), "ast_stmts": 0}

    top_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    func_names = [n.name for n in top_funcs]
    helper_funcs = [name for name in func_names if name not in REQUIRED_META_ABI]
    per_func_stmts: dict[str, int] = {}
    per_func_branches: dict[str, int] = {}
    for fn in top_funcs:
        per_func_stmts[fn.name] = sum(1 for n in ast.walk(fn) if isinstance(n, ast.stmt))
        per_func_branches[fn.name] = sum(
            1 for n in ast.walk(fn) if isinstance(n, (ast.If, ast.For, ast.While, ast.IfExp))
        )
    return {
        "ast_ok": True,
        "lines": len(code.splitlines()),
        "ast_stmts": sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt)),
        "top_level_funcs": func_names,
        "helper_func_count": len(helper_funcs),
        "helper_funcs": helper_funcs,
        "per_func_stmts": per_func_stmts,
        "per_func_branches": per_func_branches,
    }


def scan_banned_domain_vocab(text: str) -> list[str]:
    hits: list[str] = []
    for label, pat in BANNED_DOMAIN_VOCAB_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            hits.append(label)
    return hits


def audit_meta_agent_ast(code: str, max_lines: int = MAX_META_AGENT_LINES) -> tuple[bool, list[str]]:
    """Strict AST, line-count, pure-stdlib, 4-function ABI, and zero-domain-vocab audit."""
    errors: list[str] = []
    lines = code.splitlines()
    if len(lines) > max_lines:
        errors.append(f"line_count_exceeded: {len(lines)} > {max_lines}")

    vocab_hits = scan_banned_domain_vocab(code)
    if vocab_hits:
        errors.append(f"banned_domain_vocab: {vocab_hits}")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, errors + [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    found_funcs: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            found_funcs[node.name] = len(node.args.args)

    for req_name, req_argc in REQUIRED_META_ABI.items():
        if req_name not in found_funcs:
            errors.append(f"missing_required_function: {req_name}")
        elif found_funcs[req_name] < req_argc:
            errors.append(
                f"insufficient_args: {req_name} has {found_funcs[req_name]} < {req_argc}"
            )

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

    return len(errors) == 0, errors


# ---------------- Win32 Job Object + JSON-Lines IPC ----------------

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000
STARTF_USESTDHANDLES = 0x00000100
HANDLE_FLAG_INHERIT = 0x00000001
WAIT_OBJECT_0 = 0x00000000
STILL_ACTIVE = 259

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


kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
kernel32.CreateJobObjectW.restype = wintypes.HANDLE
kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
kernel32.SetInformationJobObject.restype = wintypes.BOOL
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
kernel32.WriteFile.argtypes = [
    wintypes.HANDLE,
    wintypes.LPCVOID,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
    wintypes.LPVOID,
]
kernel32.WriteFile.restype = wintypes.BOOL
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
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


# Child worker script executed under `python -B -X utf8 -I` inside Win32 Job Object
_WORKER_SCRIPT = r'''
import importlib.util
import json
import sys
import traceback

def main() -> int:
    if len(sys.argv) < 2:
        sys.stdout.write(json.dumps({"ok": False, "error": "missing_meta_path"}) + "\n")
        sys.stdout.flush()
        return 1
    meta_path = sys.argv[1]
    try:
        spec = importlib.util.spec_from_file_location("meta_agent_mod", meta_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"load_error:{type(exc).__name__}:{exc}"}) + "\n")
        sys.stdout.flush()
        return 1

    sys.stdout.write(json.dumps({"ok": True, "ready": True}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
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
            sys.stdout.write(json.dumps({"ok": True, "bye": True}) + "\n")
            sys.stdout.flush()
            return 0

        args = req.get("args") or {}
        try:
            if op == "diagnose":
                res = mod.diagnose(args["history"], args["eval_report"])
            elif op == "select_lineage":
                res = mod.select_lineage(args["archive"], args["history"])
            elif op == "build_proposal_spec":
                res = mod.build_proposal_spec(
                    args["parent_code"],
                    args["diag"],
                    args["stepping_stones"],
                    args["domain_contract"],
                    args["budget_state"],
                )
            elif op == "decide_promotion":
                res = mod.decide_promotion(
                    args["parent_eval"],
                    args["cand_eval"],
                    args["archive"],
                    args["budget_state"],
                )
            else:
                raise ValueError(f"unknown_op:{op}")
            out_line = json.dumps({"ok": True, "result": res}, ensure_ascii=False)
        except Exception as exc:
            tb = traceback.format_exc().splitlines()[-1]
            out_line = json.dumps({"ok": False, "error": f"{type(exc).__name__}:{exc}", "tb": tb}, ensure_ascii=False)
        sys.stdout.write(out_line + "\n")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _close_handle(h: Any) -> None:
    val = h.value if hasattr(h, "value") else h
    if val:
        try:
            kernel32.CloseHandle(h)
        except Exception:
            pass


def _write_all(h_write: Any, data: bytes) -> bool:
    view = memoryview(data)
    written_total = 0
    while written_total < len(data):
        chunk = bytes(view[written_total:])
        dw = wintypes.DWORD(0)
        ok = kernel32.WriteFile(h_write, chunk, len(chunk), ctypes.byref(dw), None)
        if not ok or dw.value == 0:
            return False
        written_total += dw.value
    return True


class MetaAgentJobSession:
    """Persistent Win32 Job Object isolated child running a single meta_agent.py via JSON-Lines IPC."""

    def __init__(
        self,
        meta_code: str,
        *,
        memory_mb: int = JOB_MEMORY_MB_DEFAULT,
        startup_timeout_sec: float = 5.0,
    ) -> None:
        self.meta_code = meta_code
        self.memory_mb = int(memory_mb)
        self.startup_timeout_sec = float(startup_timeout_sec)

        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._h_job: Any = None
        self._h_proc: Any = None
        self._h_thread: Any = None
        self._h_in_w: Any = None
        self._h_out_r: Any = None
        self._h_err_r: Any = None
        self._out_buf = bytearray()
        self._err_buf = bytearray()
        self._err_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._close_lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> "MetaAgentJobSession":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        ok_ast, ast_errs = audit_meta_agent_ast(self.meta_code)
        if not ok_ast:
            raise MetaSandboxError(f"AST audit failed: {ast_errs}")

        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2_meta_job_")
        tdir = Path(self._tmpdir.name)
        worker_path = tdir / "_m2_worker.py"
        meta_path = tdir / "meta_agent.py"
        worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")
        meta_path.write_text(self.meta_code, encoding="utf-8")

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise MetaSandboxError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")
        self._h_job = h_job

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = self.memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            self.close()
            raise MetaSandboxError(f"SetInformationJobObject failed: {ctypes.get_last_error()}")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        h_in_r, h_in_w = wintypes.HANDLE(), wintypes.HANDLE()
        h_out_r, h_out_w = wintypes.HANDLE(), wintypes.HANDLE()
        h_err_r, h_err_w = wintypes.HANDLE(), wintypes.HANDLE()

        if not (
            kernel32.CreatePipe(ctypes.byref(h_in_r), ctypes.byref(h_in_w), ctypes.byref(sa), 0)
            and kernel32.CreatePipe(ctypes.byref(h_out_r), ctypes.byref(h_out_w), ctypes.byref(sa), 0)
            and kernel32.CreatePipe(ctypes.byref(h_err_r), ctypes.byref(h_err_w), ctypes.byref(sa), 0)
        ):
            self.close()
            raise MetaSandboxError("CreatePipe failed")

        # Parent ends must NOT be inherited
        kernel32.SetHandleInformation(h_in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(h_out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(h_err_r, HANDLE_FLAG_INHERIT, 0)

        self._h_in_w = h_in_w
        self._h_out_r = h_out_r
        self._h_err_r = h_err_r

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = h_in_r
        si.hStdOutput = h_out_w
        si.hStdError = h_err_w
        pi = PROCESS_INFORMATION()

        cmd = f'"{sys.executable}" -B -X utf8 -I "{worker_path}" "{meta_path}"'
        created = kernel32.CreateProcessW(
            None,
            cmd,
            None,
            None,
            True,
            CREATE_SUSPENDED | CREATE_NO_WINDOW,
            None,
            str(tdir),
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        # Close child ends in parent
        _close_handle(h_in_r)
        _close_handle(h_out_w)
        _close_handle(h_err_w)

        if not created:
            self.close()
            raise MetaSandboxError(f"CreateProcessW failed: {ctypes.get_last_error()}")

        self._h_proc = pi.hProcess
        self._h_thread = pi.hThread

        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            self.close()
            raise MetaSandboxError(f"AssignProcessToJobObject failed: {ctypes.get_last_error()}")

        kernel32.ResumeThread(pi.hThread)

        # Drain stderr in background thread to prevent pipe stall
        self._err_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._err_thread.start()

        ready = self._read_json_line(timeout_sec=self.startup_timeout_sec)
        if not ready or not ready.get("ok"):
            err_msg = ready.get("error") if isinstance(ready, dict) else "startup_timeout"
            self.close()
            raise MetaSandboxError(f"Worker failed to start: {err_msg}")

    def _drain_stderr(self) -> None:
        buf = ctypes.create_string_buffer(4096)
        dw = wintypes.DWORD(0)
        while not self._closed:
            h_err = self._h_err_r
            if not h_err:
                break
            ok = kernel32.ReadFile(h_err, buf, 4096, ctypes.byref(dw), None)
            if not ok or dw.value == 0:
                break
            if len(self._err_buf) < 16384:
                self._err_buf.extend(buf.raw[: dw.value])

    def _read_json_line(self, timeout_sec: float) -> dict[str, Any] | None:
        result_box: list[Any] = []

        def _reader() -> None:
            buf = ctypes.create_string_buffer(65536)
            dw = wintypes.DWORD(0)
            while not self._closed:
                nl = self._out_buf.find(b"\n")
                if nl >= 0:
                    line = bytes(self._out_buf[:nl])
                    del self._out_buf[: nl + 1]
                    result_box.append(line)
                    return
                h_out = self._h_out_r
                if not h_out:
                    result_box.append(None)
                    return
                ok = kernel32.ReadFile(h_out, buf, 65536, ctypes.byref(dw), None)
                if not ok or dw.value == 0:
                    result_box.append(None)
                    return
                self._out_buf.extend(buf.raw[: dw.value])

        t = threading.Thread(target=_reader, daemon=True)
        self._reader_thread = t
        t.start()
        t.join(timeout=timeout_sec)
        if t.is_alive():
            self.close()
            return {"ok": False, "error": "ipc_timeout"}
        self._reader_thread = None
        if not result_box or result_box[0] is None:
            return {"ok": False, "error": "ipc_eof"}
        try:
            return json.loads(result_box[0].decode("utf-8", errors="replace"))
        except Exception as exc:
            return {"ok": False, "error": f"bad_resp_json:{exc}"}

    def rpc(self, op: str, args: dict[str, Any], timeout_sec: float = 3.0) -> dict[str, Any]:
        if self._closed or not self._h_in_w:
            return {"ok": False, "error": "session_closed"}
        payload = (json.dumps({"op": op, "args": args}, ensure_ascii=False) + "\n").encode("utf-8")
        if not _write_all(self._h_in_w, payload):
            self.close()
            return {"ok": False, "error": "ipc_write_failed"}
        resp = self._read_json_line(timeout_sec=timeout_sec)
        if resp is None:
            return {"ok": False, "error": "ipc_empty"}
        return resp

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            h_in_w = self._h_in_w
            h_out_r = self._h_out_r
            h_err_r = self._h_err_r
            h_thread = self._h_thread
            h_proc = self._h_proc
            h_job = self._h_job
            err_thread = self._err_thread
            reader_thread = self._reader_thread
            tmpdir = self._tmpdir

            self._h_in_w = None
            self._err_thread = None
            self._reader_thread = None
            self._tmpdir = None

        if h_in_w:
            try:
                _write_all(h_in_w, b'{"op":"__shutdown__"}\n')
            except Exception:
                pass
            _close_handle(h_in_w)

        exited_cleanly = False
        if h_proc:
            try:
                wait_rc = kernel32.WaitForSingleObject(h_proc, 500)
                exited_cleanly = wait_rc == 0
            except Exception:
                exited_cleanly = False

        if not exited_cleanly and h_job:
            try:
                kernel32.TerminateJobObject(h_job, 0)
            except Exception:
                pass
            if h_proc:
                try:
                    kernel32.WaitForSingleObject(h_proc, 500)
                except Exception:
                    pass

        cur = threading.current_thread()
        if reader_thread is not None and reader_thread is not cur:
            reader_thread.join(timeout=0.5)
        if err_thread is not None and err_thread is not cur:
            err_thread.join(timeout=0.5)

        with self._close_lock:
            self._h_out_r = None
            self._h_err_r = None
            self._h_thread = None
            self._h_proc = None
            self._h_job = None

        _close_handle(h_out_r)
        _close_handle(h_err_r)
        _close_handle(h_thread)
        _close_handle(h_proc)
        _close_handle(h_job)

        if tmpdir is not None:
            try:
                tmpdir.cleanup()
            except Exception:
                pass


# ---------------- Initial Baseline Meta-Agent: M_0 (meta_v0_greedy.py) ----------------

META_V0_GREEDY_CODE = r'''"""Initial Baseline Meta-Agent M_0 (meta_v0_greedy.py).

Standard ADAS-equivalent greedy meta-evolution baseline:
- diagnose: returns mean score and per-task anonymous score list only.
- select_lineage: always picks single highest-mean-score parent, no stepping stones.
- build_proposal_spec: emits domain_contract + anonymous score list + parent_code + SEARCH/REPLACE instructions.
- decide_promotion: simple mean score + basic AST statement penalty only (no per-task guard, no stone archiving).
"""
from __future__ import annotations


def diagnose(history: list[dict], eval_report: dict) -> dict:
    per_task = eval_report.get("per_task") or []
    scores = [
        {"anon_id": str(t.get("anon_id", "")), "score": round(float(t.get("score", 0.0)), 2)}
        for t in per_task
    ]
    return {
        "mean_score": round(float(eval_report.get("mean_score", 0.0)), 4),
        "task_scores": scores,
        "history_len": len(history),
    }


def select_lineage(archive: list[dict], history: list[dict]) -> dict:
    if not archive:
        return {"parent_id": "", "stepping_stone_ids": []}
    best = max(
        archive,
        key=lambda item: float((item.get("eval") or {}).get("mean_score", -1e9)),
    )
    return {
        "parent_id": str(best.get("id", "")),
        "stepping_stone_ids": [],
    }


def build_proposal_spec(
    parent_code: str,
    diag: dict,
    stepping_stones: list[dict],
    domain_contract: str,
    budget_state: dict,
) -> str:
    lines = [
        "Improve the candidate program below to maximize the overall mean score.",
        "",
        "## Domain Contract",
        str(domain_contract).strip(),
        "",
        "## Current Evaluation Summary",
        f"mean_score: {diag.get('mean_score')}",
    ]
    for item in diag.get("task_scores") or []:
        lines.append(f"- {item.get('anon_id')}: {item.get('score')}")
    lines.extend(
        [
            "",
            "## Budget",
            f"step: {budget_state.get('step')} / {budget_state.get('max_steps')}",
            "",
            "## Current Parent Code",
            "```python",
            str(parent_code).rstrip(),
            "```",
            "",
            "## Output Format",
            "Return either a complete ```python ... ``` replacement or SEARCH/REPLACE blocks.",
        ]
    )
    return "\n".join(lines)


def decide_promotion(
    parent_eval: dict,
    cand_eval: dict,
    archive: list[dict],
    budget_state: dict,
) -> dict:
    p_mean = float(parent_eval.get("mean_score", -1e9))
    c_mean = float(cand_eval.get("mean_score", -1e9))
    p_stmts = int(parent_eval.get("ast_stmts", 0))
    c_stmts = int(cand_eval.get("ast_stmts", 0))
    delta_stmts = max(0, c_stmts - p_stmts)
    req_gain = 1.0 + 0.05 * (delta_stmts / 10.0)
    delta = c_mean - p_mean
    if delta >= req_gain:
        return {
            "promote": True,
            "archive_stone": False,
            "reason": f"mean_gain_ok: delta={delta:.2f} >= req={req_gain:.2f}",
        }
    return {
        "promote": False,
        "archive_stone": False,
        "reason": f"mean_gain_insufficient: delta={delta:.2f} < req={req_gain:.2f}",
    }
'''
