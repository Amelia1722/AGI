"""Cleanroom Fail-Close Win32 Job Object pytest sandbox (<= 175 lines, zero repo imports)."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json, msvcrt, os, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any

CREATE_SUSPENDED, CREATE_NO_WINDOW, STARTF_USESTDHANDLES = 0x4, 0x08000000, 0x100
WAIT_TIMEOUT, JOB_EXT_LIMIT_CLASS = 0x102, 9
JOB_LIMIT_FLAGS = 0x2000 | 0x8  # KILL_ON_JOB_CLOSE | ACTIVE_PROCESS


class FailCloseSandboxError(RuntimeError):
    """Raised whenever OS isolation or Job Object assignment fails (never fail-open)."""


class _IO(ctypes.Structure):
    _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]


class _JBL(ctypes.Structure):
    _fields_ = [
        ("u1", ctypes.c_int64), ("u2", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
        ("m1", ctypes.c_size_t), ("m2", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
        ("a", ctypes.c_size_t), ("p", wintypes.DWORD), ("s", wintypes.DWORD),
    ]


class _JEL(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JBL), ("IoInfo", _IO)] + [(f"m{i}", ctypes.c_size_t) for i in range(4)]


class _SI(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("r1", wintypes.LPWSTR), ("d", wintypes.LPWSTR), ("t", wintypes.LPWSTR),
        ("x", wintypes.DWORD), ("y", wintypes.DWORD), ("xs", wintypes.DWORD), ("ys", wintypes.DWORD),
        ("xc", wintypes.DWORD), ("yc", wintypes.DWORD), ("fa", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
        ("sw", wintypes.WORD), ("r2", wintypes.WORD), ("r3", ctypes.c_void_p),
        ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE),
    ]


class _PI(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE), ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


_K32 = ctypes.WinDLL("kernel32", use_last_error=True) if os.name == "nt" else None
if _K32 is not None:
    _K32.CreateJobObjectW.restype = wintypes.HANDLE
    for _fn, _at, _rt in (
        ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        ("TerminateProcess", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        ("ResumeThread", [wintypes.HANDLE], wintypes.DWORD),
        ("WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
        ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
    ):
        getattr(_K32, _fn).argtypes, getattr(_K32, _fn).restype = _at, _rt

_PYTEST_RUNNER = r"""import json, sys, pytest
class _C:
    def __init__(self): self.p = self.f = self.e = 0; self.s = 0.0; self.d = []
    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.s += float(getattr(report, "duration", 0.0))
            if report.passed: self.p += 1
            elif report.failed: self.f += 1; self.d.append({"nodeid": report.nodeid, "msg": str(report.longrepr)[-450:]})
        elif report.when in ("setup", "teardown") and report.failed:
            self.e += 1; self.d.append({"nodeid": report.nodeid, "msg": str(report.longrepr)[-450:]})
c = _C()
rc = int(pytest.main(["-q", "--tb=short", "--basetemp=_pytest_tmp", "-p", "no:cacheprovider"] + sys.argv[2:], plugins=[c]))
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps({"rc": rc, "passed": c.p, "failed": c.f, "errors": c.e, "total": c.p + c.f + c.e, "pure_exec_ms": round(max(0.01, c.s * 1000.0), 2), "details": c.d}, ensure_ascii=False))
"""


def _write_tree(root: Path, files: dict[str, str]) -> None:
    rr = root.resolve()
    for rel, content in files.items():
        dst = (rr / rel).resolve()
        if not str(dst).startswith(str(rr)):
            raise FailCloseSandboxError(f"path_escape_blocked:{rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content.encode("utf-8"))


def run_isolated_command(cmd: list[str], cwd: Path, *, timeout_sec: float = 10.0, max_processes: int = 1, _inject_assign_fail: bool = False) -> dict[str, Any]:
    """Launch with CREATE_SUSPENDED -> AssignProcessToJobObject -> ResumeThread (strict Fail-Close)."""
    if _K32 is None:
        raise FailCloseSandboxError("win32_kernel32_required")
    h_job = _K32.CreateJobObjectW(None, None)
    if not h_job:
        raise FailCloseSandboxError(f"CreateJobObjectW_failed:{ctypes.get_last_error()}")
    info = _JEL()
    info.BasicLimitInformation.LimitFlags = JOB_LIMIT_FLAGS
    info.BasicLimitInformation.ActiveProcessLimit = max(1, int(max_processes))
    if not _K32.SetInformationJobObject(h_job, JOB_EXT_LIMIT_CLASS, ctypes.byref(info), ctypes.sizeof(info)):
        _K32.CloseHandle(h_job)
        raise FailCloseSandboxError(f"SetInformationJobObject_failed:{ctypes.get_last_error()}")

    out_p, err_p, pi, t0 = cwd / "_sb_out.txt", cwd / "_sb_err.txt", _PI(), time.perf_counter()
    with out_p.open("wb") as fout, err_p.open("wb") as ferr:
        h_out, h_err = msvcrt.get_osfhandle(fout.fileno()), msvcrt.get_osfhandle(ferr.fileno())
        os.set_handle_inheritable(h_out, True)
        os.set_handle_inheritable(h_err, True)
        si = _SI(cb=ctypes.sizeof(_SI), dwFlags=STARTF_USESTDHANDLES, hStdOutput=h_out, hStdError=h_err)
        if not _K32.CreateProcessW(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(cmd)), None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(cwd), ctypes.byref(si), ctypes.byref(pi)):
            _K32.CloseHandle(h_job)
            raise FailCloseSandboxError(f"CreateProcessW_failed:{ctypes.get_last_error()}")
        try:
            if _inject_assign_fail or not _K32.AssignProcessToJobObject(h_job, pi.hProcess):
                _K32.TerminateProcess(pi.hProcess, 1)
                _K32.WaitForSingleObject(pi.hProcess, 2000)
                raise FailCloseSandboxError("AssignProcessToJobObject_failed_fail_closed")
            if _K32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
                _K32.TerminateJobObject(h_job, 1)
                raise FailCloseSandboxError(f"ResumeThread_failed:{ctypes.get_last_error()}")
            timed_out = _K32.WaitForSingleObject(pi.hProcess, max(50, int(timeout_sec * 1000))) == WAIT_TIMEOUT
            if timed_out:
                _K32.TerminateJobObject(h_job, 1)
                _K32.TerminateProcess(pi.hProcess, 1)
                _K32.WaitForSingleObject(pi.hProcess, 2000)
            ec = wintypes.DWORD(1)
            _K32.GetExitCodeProcess(pi.hProcess, ctypes.byref(ec))
        finally:
            for h in (pi.hThread, pi.hProcess, h_job):
                _K32.CloseHandle(h)
    return {
        "pid": int(pi.dwProcessId), "exit_code": int(ec.value), "timed_out": timed_out,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stdout": out_p.read_text("utf-8", errors="replace"), "stderr": err_p.read_text("utf-8", errors="replace"),
    }


def run_pytest_sandbox(src_files: dict[str, str], test_files: dict[str, str], *, timeout_sec: float = 10.0, max_processes: int = 1) -> dict[str, Any]:
    """Execute pytest inside an isolated temp dir with Job Object confinement & pure_exec_ms separation."""
    with tempfile.TemporaryDirectory(prefix="r3c_sb_") as td:
        root = Path(td)
        _write_tree(root, src_files)
        _write_tree(root, test_files)
        runner, res_json = root / "_run_pytest.py", root / "_pytest_res.json"
        runner.write_text(_PYTEST_RUNNER, encoding="utf-8")
        raw = run_isolated_command([sys.executable, "-B", "-X", "utf8", str(runner), str(res_json)] + sorted(test_files), root, timeout_sec=timeout_sec, max_processes=max_processes)
        p = json.loads(res_json.read_text("utf-8")) if res_json.is_file() else {}
        passed, total = int(p.get("passed", 0)), int(p.get("total", 0))
        return {
            "all_passed": bool(not raw["timed_out"] and p.get("rc") == 0 and total > 0 and passed == total),
            "passed": passed, "failed": int(p.get("failed", 0)), "errors": int(p.get("errors", 0)), "total": total,
            "timed_out": raw["timed_out"], "pure_exec_ms": float(p.get("pure_exec_ms", 0.0)), "wall_ms": raw["wall_ms"],
            "details": p.get("details") or [], "stdout_tail": raw["stdout"][-1200:], "stderr_tail": raw["stderr"][-600:],
        }


def run_fail_close_self_tests() -> dict[str, Any]:
    """Verify timeout kill, child-process block, assign-fail fail-close, and pure_exec_ms separation."""
    r_ok = run_pytest_sandbox({"m.py": "def f(x): return x + 1\n"}, {"test_m.py": "import m\ndef test_ok(): assert m.f(2) == 3\n"})
    r_to = run_pytest_sandbox({}, {"test_to.py": "import time\ndef test_hang():\n    while True: time.sleep(0.1)\n"}, timeout_sec=0.6)
    r_sp = run_pytest_sandbox({}, {"test_sp.py": "import subprocess, sys\ndef test_sp(): subprocess.Popen([sys.executable, '-c', 'pass']).wait()\n"})
    fc_ok = False
    with tempfile.TemporaryDirectory(prefix="r3c_fc_") as td:
        mk = Path(td) / "no.txt"
        try:
            run_isolated_command([sys.executable, "-c", f"open(r'{mk}', 'w').write('x')"], Path(td), _inject_assign_fail=True)
        except FailCloseSandboxError:
            fc_ok = not mk.exists()
    checks = {
        "normal_pass_and_timing_sep": bool(r_ok["all_passed"] and r_ok["pure_exec_ms"] > 0 and r_ok["wall_ms"] >= r_ok["pure_exec_ms"]),
        "timeout_forced_kill": bool(r_to["timed_out"] and not r_to["all_passed"]),
        "child_process_blocked": bool(not r_sp["all_passed"] and not r_sp["timed_out"]),
        "assign_failure_fail_closed_zero_side_effect": fc_ok,
    }
    return {"pass": all(checks.values()), "checks": checks, "sample_pure_ms": r_ok["pure_exec_ms"], "sample_wall_ms": r_ok["wall_ms"]}
