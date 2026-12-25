"""Candidate source composition, Win32 Job Object sandbox, and public/sealed code evaluators."""

import ctypes
import hashlib
import json
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

LEETCODE_STDLIB_PRELUDE: str = (
    "from __future__ import annotations\n"
    "import bisect, collections, functools, heapq, itertools, math, re, string\n"
    "from collections import Counter, defaultdict, deque\n"
    "from functools import lru_cache\n"
    "from typing import Any, Dict, List, Optional, Set, Tuple\n"
)


def compose_candidate_source(
    io_mode: str,
    code: str,
    prelude_extra: str = "",
    test_imports: str = "",
) -> str:
    """Compose candidate source with exact mode-specific prelude."""
    if io_mode == "stdin":
        raise ValueError(
            "io_mode='stdin' is prohibited; use 'leetcode_solution', "
            "'standalone_func', or 'track_a_problem'"
        )
    if io_mode == "leetcode_solution":
        return LEETCODE_STDLIB_PRELUDE + "\n" + prelude_extra + "\n" + code
    if io_mode == "standalone_func":
        return test_imports + "\n" + prelude_extra + "\n" + code
    if io_mode == "track_a_problem":
        return prelude_extra + "\n" + code
    raise ValueError(f"Unsupported io_mode: {io_mode!r}")


def composed_source_sha256(
    io_mode: str,
    code: str,
    prelude_extra: str = "",
    test_imports: str = "",
) -> str:
    """Compute SHA-256 hex digest of composed candidate source."""
    composed = compose_candidate_source(
        io_mode,
        code,
        prelude_extra=prelude_extra,
        test_imports=test_imports,
    )
    return hashlib.sha256(composed.encode("utf-8")).hexdigest()


if sys.platform == "win32":
    from ctypes import wintypes

    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    _JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    _JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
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

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


class Win32JobSandbox:
    """Isolated Python subprocess runner backed by a Win32 Job Object on Windows."""

    def __init__(
        self,
        default_memory_mb: int = 512,
        max_memory_mb: int = 1024,
        default_timeout_ms: int = 3000,
        max_timeout_ms: int = 10000,
    ) -> None:
        self._default_memory_mb = int(default_memory_mb)
        self._max_memory_mb = int(max_memory_mb)
        self._default_timeout_ms = int(default_timeout_ms)
        self._max_timeout_ms = int(max_timeout_ms)
        self.last_composed_source_sha256: str | None = None

    def run_python(
        self,
        script: str,
        *,
        stdin_text: str = "",
        timeout_ms: int | None = None,
        memory_limit_mb: int | None = None,
    ) -> dict[str, Any]:
        eff_timeout_ms = (
            self._default_timeout_ms if timeout_ms is None else int(timeout_ms)
        )
        eff_timeout_ms = max(50, min(eff_timeout_ms, self._max_timeout_ms))
        eff_mem_mb = (
            self._default_memory_mb if memory_limit_mb is None else int(memory_limit_mb)
        )
        eff_mem_mb = max(64, min(eff_mem_mb, self._max_memory_mb))

        t0 = time.perf_counter()
        timed_out = False
        stdout_text = ""
        stderr_text = ""
        exit_code = -1
        peak_mem_mb = 0.0

        with tempfile.TemporaryDirectory(prefix="hyper_rsi_sbx_") as tmpdir:
            script_path = Path(tmpdir) / "run_script.py"
            script_path.write_text(script, encoding="utf-8", newline="\n")
            cmd = [sys.executable, "-B", "-X", "utf8", "-I", str(script_path)]

            job_handle = None
            proc: subprocess.Popen[str] | None = None
            try:
                if sys.platform == "win32":
                    job_handle = _kernel32.CreateJobObjectW(None, None)
                    if not job_handle:
                        raise OSError(
                            f"CreateJobObjectW failed: {ctypes.get_last_error()}"
                        )
                    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                    info.BasicLimitInformation.LimitFlags = (
                        _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                        | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                        | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
                        | _JOB_OBJECT_LIMIT_JOB_MEMORY
                    )
                    info.BasicLimitInformation.ActiveProcessLimit = 1
                    mem_bytes = eff_mem_mb * 1024 * 1024
                    info.ProcessMemoryLimit = mem_bytes
                    info.JobMemoryLimit = mem_bytes
                    ok_set = _kernel32.SetInformationJobObject(
                        job_handle,
                        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                        ctypes.byref(info),
                        ctypes.sizeof(info),
                    )
                    if not ok_set:
                        raise OSError(
                            f"SetInformationJobObject failed: {ctypes.get_last_error()}"
                        )

                creation_flags = 0
                if sys.platform == "win32":
                    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=tmpdir,
                    creationflags=creation_flags,
                )

                if sys.platform == "win32" and job_handle:
                    ok_assign = _kernel32.AssignProcessToJobObject(
                        job_handle, wintypes.HANDLE(int(proc._handle))
                    )
                    if not ok_assign:
                        err_code = ctypes.get_last_error()
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        raise OSError(
                            f"AssignProcessToJobObject failed: {err_code}"
                        )

                try:
                    stdout_text, stderr_text = proc.communicate(
                        input=stdin_text,
                        timeout=eff_timeout_ms / 1000.0,
                    )
                    exit_code = int(proc.returncode if proc.returncode is not None else -1)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    if sys.platform == "win32" and job_handle:
                        _kernel32.TerminateJobObject(job_handle, 1)
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        out_t, err_t = proc.communicate(timeout=1.0)
                        stdout_text = out_t or ""
                        stderr_text = err_t or ""
                    except Exception:
                        pass
                    exit_code = -1

                if sys.platform == "win32" and job_handle:
                    q_info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                    ret_len = wintypes.DWORD(0)
                    ok_q = _kernel32.QueryInformationJobObject(
                        job_handle,
                        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                        ctypes.byref(q_info),
                        ctypes.sizeof(q_info),
                        ctypes.byref(ret_len),
                    )
                    if ok_q:
                        peak_bytes = max(
                            int(q_info.PeakProcessMemoryUsed),
                            int(q_info.PeakJobMemoryUsed),
                        )
                        peak_mem_mb = round(peak_bytes / (1024.0 * 1024.0), 3)
            finally:
                if proc is not None and proc.poll() is None:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                if sys.platform == "win32" and job_handle:
                    _kernel32.CloseHandle(job_handle)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": bool((not timed_out) and (exit_code == 0)),
            "stdout": stdout_text,
            "stderr": stderr_text,
            "exit_code": int(exit_code),
            "wall_ms": float(wall_ms),
            "timed_out": bool(timed_out),
            "peak_mem_mb": float(peak_mem_mb),
        }


def _build_eval_harness_script(
    composed_code: str,
    io_mode: str,
    entry_point: str,
    tests: list[dict[str, Any]],
    result_marker: str,
) -> str:
    payload = {
        "composed_code": composed_code,
        "io_mode": io_mode,
        "entry_point": entry_point,
        "tests": tests,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    return (
        "import io, json, sys, traceback\n"
        f"_PAYLOAD = json.loads({payload_json!r})\n"
        "_NS = {}\n"
        "_passed = 0\n"
        "_total = len(_PAYLOAD['tests'])\n"
        "_err_type = None\n"
        "_err_line = None\n"
        "_stderr_tail = ''\n"
        "_real_stdout = sys.stdout\n"
        "sys.stdout = io.StringIO()\n"
        "try:\n"
        "    _compiled = compile(_PAYLOAD['composed_code'], '<candidate>', 'exec')\n"
        "    exec(_compiled, _NS)\n"
        "    _mode = _PAYLOAD['io_mode']\n"
        "    _ep = _PAYLOAD['entry_point']\n"
        "    if _mode == 'leetcode_solution':\n"
        "        _sol_cls = _NS.get('Solution')\n"
        "        if _sol_cls is None:\n"
        "            raise NameError('Solution class not defined')\n"
        "        _target = getattr(_sol_cls(), _ep)\n"
        "    else:\n"
        "        if _ep not in _NS:\n"
        "            raise NameError(f'Entry point {_ep!r} not defined')\n"
        "        _target = _NS[_ep]\n"
        "    for _idx, _tc in enumerate(_PAYLOAD['tests']):\n"
        "        try:\n"
        "            _args = _tc.get('args', [])\n"
        "            _kwargs = _tc.get('kwargs', {})\n"
        "            _actual = _target(*_args, **_kwargs)\n"
        "            if 'expected' in _tc:\n"
        "                if _actual == _tc['expected']:\n"
        "                    _passed += 1\n"
        "                elif _err_type is None:\n"
        "                    _err_type = 'AssertionError'\n"
        "                    _stderr_tail = f'Test {_idx} failed: expected {_tc[\"expected\"]!r}, got {_actual!r}'\n"
        "            else:\n"
        "                _passed += 1\n"
        "        except BaseException as _exc:\n"
        "            if _err_type is None:\n"
        "                _err_type = type(_exc).__name__\n"
        "                _tb = traceback.extract_tb(_exc.__traceback__)\n"
        "                for _fr in reversed(_tb):\n"
        "                    if _fr.filename == '<candidate>':\n"
        "                        _err_line = _fr.lineno\n"
        "                        break\n"
        "                _stderr_tail = traceback.format_exc()[-500:]\n"
        "except SyntaxError as _exc:\n"
        "    _err_type = 'SyntaxError'\n"
        "    _err_line = _exc.lineno\n"
        "    _stderr_tail = str(_exc)[-500:]\n"
        "except BaseException as _exc:\n"
        "    _err_type = type(_exc).__name__\n"
        "    _tb = traceback.extract_tb(_exc.__traceback__)\n"
        "    for _fr in reversed(_tb):\n"
        "        if _fr.filename == '<candidate>':\n"
        "            _err_line = _fr.lineno\n"
        "            break\n"
        "    _stderr_tail = traceback.format_exc()[-500:]\n"
        "finally:\n"
        "    sys.stdout = _real_stdout\n"
        "_out = {\n"
        "    'passed': (_total > 0 and _passed == _total and _err_type is None),\n"
        "    'passed_count': _passed,\n"
        "    'total_count': _total,\n"
        "    'error_type': _err_type,\n"
        "    'error_line': _err_line,\n"
        "    'stderr_tail': _stderr_tail,\n"
        "}\n"
        f"_real_stdout.write({result_marker!r} + json.dumps(_out, ensure_ascii=False) + '\\n')\n"
        "_real_stdout.flush()\n"
    )


def _run_code_evaluation(
    candidate_code: str,
    task_spec: dict[str, Any],
    tests: list[dict[str, Any]],
    sandbox: Win32JobSandbox,
) -> dict[str, Any]:
    io_mode = str(task_spec["io_mode"])
    entry_point = str(task_spec["entry_point"])
    prelude_extra = str(task_spec.get("prelude_extra", ""))
    test_imports = str(task_spec.get("test_imports", ""))
    timeout_ms = task_spec.get("time_limit_ms", task_spec.get("timeout_ms"))
    memory_limit_mb = task_spec.get("memory_limit_mb")

    composed = compose_candidate_source(
        io_mode,
        candidate_code,
        prelude_extra=prelude_extra,
        test_imports=test_imports,
    )
    sandbox.last_composed_source_sha256 = hashlib.sha256(
        composed.encode("utf-8")
    ).hexdigest()

    result_marker = f"__HYPER_RSI_EVAL_{secrets.token_hex(16)}__:"
    harness_script = _build_eval_harness_script(
        composed_code=composed,
        io_mode=io_mode,
        entry_point=entry_point,
        tests=tests,
        result_marker=result_marker,
    )
    run_res = sandbox.run_python(
        harness_script,
        timeout_ms=timeout_ms,
        memory_limit_mb=memory_limit_mb,
    )

    if run_res["timed_out"]:
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(tests),
            "error_type": "TimeoutError",
            "error_line": None,
            "stderr_tail": (run_res["stderr"] or "Execution timed out")[-500:],
            "wall_ms": float(run_res["wall_ms"]),
            "timed_out": True,
        }

    parsed: dict[str, Any] | None = None
    for line in reversed(run_res["stdout"].splitlines()):
        if line.startswith(result_marker):
            try:
                parsed = json.loads(line[len(result_marker) :])
            except json.JSONDecodeError:
                parsed = None
            break

    if parsed is None:
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(tests),
            "error_type": "RuntimeError",
            "error_line": None,
            "stderr_tail": (run_res["stderr"] or run_res["stdout"] or "No harness output")[-500:],
            "wall_ms": float(run_res["wall_ms"]),
            "timed_out": False,
        }

    return {
        "passed": bool(parsed["passed"]),
        "passed_count": int(parsed["passed_count"]),
        "total_count": int(parsed["total_count"]),
        "error_type": parsed["error_type"],
        "error_line": parsed["error_line"],
        "stderr_tail": str(parsed["stderr_tail"]),
        "wall_ms": float(run_res["wall_ms"]),
        "timed_out": False,
    }


def eval_public_code(
    candidate_code: str,
    task_view: dict[str, Any],
    sandbox: Win32JobSandbox,
) -> dict[str, Any]:
    """Evaluate candidate code on public_tests using the canonical ABI prelude."""
    tests = list(task_view.get("public_tests", []))
    return _run_code_evaluation(candidate_code, task_view, tests, sandbox)


def sandbox_run_script(
    script: str,
    inputs: dict[str, Any] | None,
    limits: dict[str, Any] | None,
    sandbox: Win32JobSandbox,
) -> dict[str, Any]:
    """Run an arbitrary Python script (or candidate-mode probe) inside Win32JobSandbox."""
    eff_inputs = inputs or {}
    eff_limits = limits or {}
    timeout_ms = eff_limits.get("time_limit_ms", eff_limits.get("timeout_ms"))
    memory_limit_mb = eff_limits.get("memory_limit_mb")
    stdin_text = str(eff_inputs.get("stdin", ""))

    if "io_mode" in eff_inputs and "candidate_code" in eff_inputs:
        composed = compose_candidate_source(
            str(eff_inputs["io_mode"]),
            str(eff_inputs["candidate_code"]),
            prelude_extra=str(eff_inputs.get("prelude_extra", "")),
            test_imports=str(eff_inputs.get("test_imports", "")),
        )
        sandbox.last_composed_source_sha256 = hashlib.sha256(
            composed.encode("utf-8")
        ).hexdigest()
        full_script = composed + "\n\n" + script
    else:
        full_script = script

    return sandbox.run_python(
        full_script,
        stdin_text=stdin_text,
        timeout_ms=timeout_ms,
        memory_limit_mb=memory_limit_mb,
    )


def sealed_judge_code(
    candidate_code: str,
    sealed_task: dict[str, Any],
    sandbox: Win32JobSandbox,
) -> dict[str, Any]:
    """Harness-only sealed evaluation (NEVER exposed on PrimitivesABI)."""
    tests = list(
        sealed_task.get("sealed_tests", sealed_task.get("tests", []))
    )
    return _run_code_evaluation(candidate_code, sealed_task, tests, sandbox)
