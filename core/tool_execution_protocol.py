r"""NEURO-AIF Step 6B — OS-Isolated ToolExecutionProtocol (`G7` / `D5`).

Provides production-grade sandboxed execution for generated code and external exact solvers (OR-Tools / Z3):
- **Timeout & Retry Enforcement** (`timeout_sec`, `max_retries`)
- **Pre-Execution Safety Shield**: AST inspection rejecting dangerous builtins/modules (`ctypes`, `subprocess`,
  `socket`, `urllib`, `http`, `shutil`, `winreg`, `os.system`, etc. unless explicitly trusted solver worker),
  plus a **HARD IMMUTABLE CORE BOUNDARY** forbidding writes to any frozen Step 1–5B file, FEP/CIB/shield core,
  or `audit/` suite!
- **Windows OS-Level Job Object Isolation (`D5`)**:
  Assigns every child process to a Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`,
  `JOB_OBJECT_LIMIT_PROCESS_MEMORY`, `JOB_OBJECT_LIMIT_JOB_MEMORY`, and `JOB_OBJECT_LIMIT_ACTIVE_PROCESS`.
- **Sanitized Environment & Dedicated Temp Directory**:
  Strips all host environment variables (zero API key / credential leakage!), runs in a freshly created temporary
  directory under `D:\AI\AGI\.sandbox_tmp`, and blocks outbound network sockets inside the worker bootstrap.
- **Dry-Run & Undo Transaction Log (`G7`)**:
  Supports `dry_run=True` preflight checks and records reversible file-operation undo entries.
"""

from __future__ import annotations

import ast
import ctypes
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

if sys.platform == "win32":
    import ctypes.wintypes as wt
    resource = None  # type: ignore[assignment]
else:
    wt = None  # type: ignore[assignment]
    import resource

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_solver_python(
    *,
    repo_root: Path = REPO_ROOT,
    platform: str = sys.platform,
    env: Mapping[str, str] | None = None,
    fallback_executable: str | Path = sys.executable,
) -> Path:
    """Resolve the exact-solver Python executable cross-platform (RFC_R2E §2.2).

    - Windows (`win32`): preserves the exact `.venv_solvers/Scripts/python.exe` path.
    - POSIX/Linux (e.g. Google Colab): checks `.venv_solvers/bin/python` ->
      `NEURO_RSI_SOLVER_PYTHON` env var -> `Path(fallback_executable)` in order.
    """
    if str(platform) == "win32":
        return Path(repo_root) / ".venv_solvers" / "Scripts" / "python.exe"

    venv_py = Path(repo_root) / ".venv_solvers" / "bin" / "python"
    if venv_py.is_file():
        return venv_py

    env_map = os.environ if env is None else env
    env_override = str(env_map.get("NEURO_RSI_SOLVER_PYTHON", "") or "").strip()
    if env_override:
        p_env = Path(env_override)
        if p_env.is_file():
            return p_env

    return Path(fallback_executable)


def compute_posix_rlimits(
    max_memory_mb: int,
    timeout_sec: float,
    *,
    use_solver_venv: bool = False,
) -> dict[str, int]:
    """Compute POSIX `RLIMIT_AS` (bytes) and `RLIMIT_CPU` (seconds) bounds for isolated child processes."""
    base_mb = max(64, int(max_memory_mb))
    # Linux `RLIMIT_AS` caps virtual address space; give native C++ Z3 shared-lib mappings 2x VA headroom
    eff_mb = max(512, base_mb * 2) if use_solver_venv else base_mb
    rlimit_as_bytes = eff_mb * 1024 * 1024
    rlimit_cpu_sec = max(1, int(math.ceil(max(0.5, float(timeout_sec)))) + 1)
    return {
        "rlimit_as_bytes": int(rlimit_as_bytes),
        "rlimit_cpu_sec": int(rlimit_cpu_sec),
    }


def make_posix_preexec_fn(
    max_memory_mb: int,
    timeout_sec: float,
    *,
    use_solver_venv: bool = False,
) -> Callable[[], None] | None:
    """Return a POSIX `preexec_fn` enforcing `RLIMIT_AS` & `RLIMIT_CPU` (returns `None` on Windows)."""
    if sys.platform == "win32" or resource is None:
        return None
    limits = compute_posix_rlimits(max_memory_mb, timeout_sec, use_solver_venv=use_solver_venv)
    as_bytes = limits["rlimit_as_bytes"]
    cpu_sec = limits["rlimit_cpu_sec"]

    def _apply_rlimits() -> None:
        assert resource is not None
        for res_key, target in (
            (getattr(resource, "RLIMIT_AS", None), as_bytes),
            (getattr(resource, "RLIMIT_CPU", None), cpu_sec),
        ):
            if res_key is None:
                continue
            try:
                _soft, hard = resource.getrlimit(res_key)
                if hard != resource.RLIM_INFINITY and hard > 0:
                    eff = min(int(target), int(hard))
                    new_hard = int(hard)
                else:
                    eff = int(target)
                    new_hard = int(target)
                resource.setrlimit(res_key, (eff, new_hard))
            except Exception:
                pass

    return _apply_rlimits


SOLVER_VENV_PYTHON = resolve_solver_python()

# Strict allowlist for guarded file writes: ONLY temporary/generated output directories may be written!
# ALL core/, envs/, world_model/, audit/, scripts/, .git/, and root source files are HARD-PROTECTED!
_WRITABLE_ALLOWLIST_PREFIXES: tuple[str, ...] = (
    ".sandbox_tmp/",
    "sandbox_outputs/",
)

# Protected path prefixes also checked inside untrusted AST string literals:
_HARD_PROTECTED_PREFIXES: tuple[str, ...] = (
    "audit/",
    "core/",
    "envs/",
    "world_model/",
    "scripts/",
    ".git/",
    "neuro_aif_general_planner.py",
)

_FORBIDDEN_IMPORTS_UNTRUSTED: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "urllib",
        "urllib3",
        "http",
        "httpx",
        "requests",
        "aiohttp",
        "ftplib",
        "smtplib",
        "ctypes",
        "winreg",
        "shutil",
        "multiprocessing",
        "webbrowser",
        "importlib",
        "pickle",
        "marshal",
        "inspect",
        "gc",
        "builtins",
    }
)

_FORBIDDEN_CALLS_UNTRUSTED: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "system",
        "popen",
        "remove",
        "unlink",
        "rmdir",
        "rmtree",
        "kill",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "breakpoint",
        "input",
        "memoryview",
    }
)

_FORBIDDEN_DUNDER_SUBSTRINGS: tuple[str, ...] = (
    "__class__",
    "__base__",
    "__bases__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__dict__",
    "__code__",
    "__import__",
)


@dataclass
class SandboxPolicy:
    timeout_sec: float = 4.0
    max_memory_mb: int = 512
    max_processes: int = 2
    max_retries: int = 1
    allow_network: bool = False
    trusted_solver_worker: bool = False
    dry_run: bool = False


@dataclass
class ToolExecutionResult:
    ok: bool
    blocked_by_shield: bool = False
    shield_reason: str = ""
    timed_out: bool = False
    dry_run: bool = False
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    parsed_json: dict[str, Any] | None = None
    elapsed_ms: float = 0.0
    attempts: int = 0
    os_job_isolated: bool = False


@dataclass
class UndoEntry:
    action: str  # "create" | "modify"
    path: str
    backup_content: str | None = None
    timestamp: float = field(default_factory=time.time)


if sys.platform == "win32":

    class _WIN_IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_ulonglong)
            for n in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _WIN_BASIC_LIMIT_INFO(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    class _WIN_EXTENDED_LIMIT_INFO(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _WIN_BASIC_LIMIT_INFO),
            ("IoInfo", _WIN_IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class _WindowsJobObject:
    """Minimal ctypes wrapper around Win32 Job Objects for OS-enforced memory & process-tree isolation."""

    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9

    def __init__(self, *, max_memory_mb: int = 512, max_processes: int = 2) -> None:
        self._handle: int | None = None
        self.active: bool = False
        if sys.platform != "win32":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.restype = wt.HANDLE
            k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
            h = k32.CreateJobObjectW(None, None)
            if not h:
                return
            info = _WIN_EXTENDED_LIMIT_INFO()
            flags = (
                self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                | self.JOB_OBJECT_LIMIT_PROCESS_MEMORY
                | self.JOB_OBJECT_LIMIT_JOB_MEMORY
                | self.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            )
            mem_bytes = max(64, int(max_memory_mb)) * 1024 * 1024
            info.BasicLimitInformation.LimitFlags = flags
            info.BasicLimitInformation.ActiveProcessLimit = max(1, int(max_processes))
            info.ProcessMemoryLimit = mem_bytes
            info.JobMemoryLimit = mem_bytes

            k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
            k32.SetInformationJobObject.restype = wt.BOOL
            ok = k32.SetInformationJobObject(
                h,
                self.JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = int(h)
                self.active = True
            else:
                k32.CloseHandle(h)
        except Exception:
            self._handle = None
            self.active = False

    def assign_pid(self, pid: int) -> bool:
        if not self.active or self._handle is None or sys.platform != "win32":
            return False
        try:
            k32 = ctypes.windll.kernel32
            PROCESS_ALL_ACCESS = 0x1F0FFF
            k32.OpenProcess.restype = wt.HANDLE
            k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
            proc_h = k32.OpenProcess(PROCESS_ALL_ACCESS, False, int(pid))
            if not proc_h:
                return False
            try:
                k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
                k32.AssignProcessToJobObject.restype = wt.BOOL
                return bool(k32.AssignProcessToJobObject(self._handle, proc_h))
            finally:
                k32.CloseHandle(proc_h)
        except Exception:
            return False

    def close(self) -> None:
        if self._handle is not None and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None
            self.active = False


def is_protected_core_path(target_path: str | Path) -> bool:
    """Strict allowlist immutability boundary: ONLY `.sandbox_tmp/` and `sandbox_outputs/` inside REPO_ROOT are writable!

    ALL `core/`, `envs/`, `world_model/`, `audit/`, `scripts/`, `.git/`, root source files, and paths outside
    `REPO_ROOT` are strictly protected (prevents new core files from ever slipping past a manual blocklist).
    """
    try:
        p = Path(target_path).resolve()
        rel = p.relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        # Anything outside REPO_ROOT is strictly protected!
        return True
    rel_l = rel.lower()
    for allow in _WRITABLE_ALLOWLIST_PREFIXES:
        if rel_l.startswith(allow.lower()):
            return False
    return True


def audit_untrusted_python_ast(code: str) -> tuple[bool, str]:
    """Pre-execution static AST safety shield blocking dangerous imports, calls, dunder reflection, and core paths.

    Note on network threat model: in-process socket patching blocks Python-level sockets, while this AST shield
    simultaneously blocks `ctypes`/`subprocess`/`socket`/dunder reflection for untrusted synthesized code.
    For adversarial native C-extension threat models, pair with OS firewall / container `--network=none`.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS_UNTRUSTED:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS_UNTRUSTED:
                return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.Attribute):
            # Block ALL dunder reflection escapes: .__class__, .__base__, .__subclasses__, .__globals__, etc.!
            if node.attr.startswith("__"):
                return False, f"forbidden_dunder_attr:{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return False, f"forbidden_dunder_name:{node.id}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _FORBIDDEN_CALLS_UNTRUSTED:
                return False, f"forbidden_call:{fn.id}"
            if isinstance(fn, ast.Attribute) and fn.attr in _FORBIDDEN_CALLS_UNTRUSTED:
                return False, f"forbidden_attr_call:{fn.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_norm = node.value.replace("\\", "/").lower()
            for dunder in _FORBIDDEN_DUNDER_SUBSTRINGS:
                if dunder in val_norm:
                    return False, f"forbidden_dunder_literal:{dunder}"
            for pref in _HARD_PROTECTED_PREFIXES:
                pl = pref.replace("\\", "/").lower()
                if pl in val_norm:
                    return False, f"protected_core_reference:{pl}"
    return True, "ok"


# Worker bootstrap injected into every isolated subprocess: blocks outbound sockets before running payload!
_NETWORK_BLOCK_PREAMBLE = """
import socket as _sb_socket
def _sb_blocked_net(*args, **kwargs):
    raise PermissionError("Sandbox network access blocked by ToolExecutionProtocol (D5)")
_sb_socket.socket.connect = _sb_blocked_net
_sb_socket.socket.connect_ex = _sb_blocked_net
_sb_socket.create_connection = _sb_blocked_net
"""


class ToolExecutionProtocol:
    """G7 / D5: OS-isolated subprocess tool/solver executor with safety shield, timeout, retry, dry-run & undo log."""

    def __init__(self, *, default_policy: SandboxPolicy | None = None) -> None:
        self.default_policy = default_policy if default_policy is not None else SandboxPolicy()
        self.audit_log: list[dict[str, Any]] = []
        self.undo_log: list[UndoEntry] = []

    @staticmethod
    def _sanitized_env(python_exe: Path, *, platform: str | None = None) -> dict[str, str]:
        """Strip all host secrets / API keys; preserve ONLY minimal OS/Python runtime vars."""
        plat = sys.platform if platform is None else str(platform)
        env: dict[str, str] = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "PYTHONNOUSERSITE": "0",
        }
        if plat == "win32":
            for k in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
                v = os.environ.get(k)
                if v:
                    env[k] = v
            # Ensure DLL search path for venv Python binaries on Windows
            env["PATH"] = str(python_exe.parent) + os.pathsep + os.path.join(env.get("SYSTEMROOT", r"C:\Windows"), "System32")
            return env

        # POSIX / Linux (Colab): minimal non-secret runtime vars + bounded glibc malloc arenas for RLIMIT_AS
        for k in ("LANG", "LC_ALL", "LD_LIBRARY_PATH"):
            v = os.environ.get(k)
            if v:
                env[k] = v
        env["PATH"] = f"{python_exe.parent}:/usr/local/bin:/usr/bin:/bin"
        env["MALLOC_ARENA_MAX"] = "2"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        return env

    def _select_python(self, *, use_solver_venv: bool) -> Path:
        if use_solver_venv:
            if SOLVER_VENV_PYTHON.is_file():
                return SOLVER_VENV_PYTHON
            if sys.platform != "win32":
                return resolve_solver_python()
        return Path(sys.executable)

    def write_file_safe(self, target_path: str | Path, content: str, *, dry_run: bool = False) -> tuple[bool, str]:
        """Guarded file write enforcing hard core immutability and recording reversible undo entries."""
        if is_protected_core_path(target_path):
            reason = f"hard_core_protection_blocked:{target_path}"
            self.audit_log.append({"op": "write_file_safe", "blocked": True, "reason": reason})
            return False, reason
        p = Path(target_path)
        if dry_run:
            self.audit_log.append({"op": "write_file_safe", "dry_run": True, "path": str(p)})
            return True, "dry_run_ok"
        if p.exists():
            self.undo_log.append(UndoEntry(action="modify", path=str(p), backup_content=p.read_text(encoding="utf-8")))
        else:
            self.undo_log.append(UndoEntry(action="create", path=str(p), backup_content=None))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        self.audit_log.append({"op": "write_file_safe", "ok": True, "path": str(p)})
        return True, "ok"

    def rollback_last(self) -> bool:
        """Undo the most recent guarded file mutation."""
        if not self.undo_log:
            return False
        entry = self.undo_log.pop()
        p = Path(entry.path)
        if entry.action == "create":
            if p.exists():
                p.unlink()
        elif entry.action == "modify" and entry.backup_content is not None:
            p.write_text(entry.backup_content, encoding="utf-8")
        self.audit_log.append({"op": "rollback", "path": entry.path, "action": entry.action})
        return True

    def execute_python_json(
        self,
        code: str,
        payload: dict[str, Any] | None = None,
        *,
        policy: SandboxPolicy | None = None,
        use_solver_venv: bool = False,
    ) -> ToolExecutionResult:
        """Execute Python snippet in an OS-isolated subprocess receiving JSON on stdin and returning JSON on stdout."""
        pol = policy if policy is not None else self.default_policy
        t0 = time.perf_counter()

        # 1. Pre-execution AST safety shield (strict for untrusted/synthesized code)
        if not pol.trusted_solver_worker:
            safe_ok, reason = audit_untrusted_python_ast(code)
            if not safe_ok:
                res = ToolExecutionResult(
                    ok=False,
                    blocked_by_shield=True,
                    shield_reason=reason,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
                self.audit_log.append({"op": "execute_python_json", "blocked": True, "reason": reason})
                return res

        if pol.dry_run:
            res = ToolExecutionResult(
                ok=True,
                dry_run=True,
                parsed_json={"dry_run": True},
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.audit_log.append({"op": "execute_python_json", "dry_run": True})
            return res

        py_exe = self._select_python(use_solver_venv=use_solver_venv)
        env = self._sanitized_env(py_exe)
        stdin_bytes = json.dumps(payload if payload is not None else {}, ensure_ascii=False).encode("utf-8")

        wrapped = (_NETWORK_BLOCK_PREAMBLE if not pol.allow_network else "") + "\n" + code
        sandbox_parent = REPO_ROOT / ".sandbox_tmp"
        sandbox_parent.mkdir(parents=True, exist_ok=True)

        last_res = ToolExecutionResult(ok=False)
        for attempt in range(1, max(1, int(pol.max_retries)) + 1):
            with tempfile.TemporaryDirectory(dir=sandbox_parent, prefix="job_") as tmpdir:
                script_p = Path(tmpdir) / "worker.py"
                script_p.write_text(wrapped, encoding="utf-8")
                is_win = sys.platform == "win32"
                job = _WindowsJobObject(max_memory_mb=pol.max_memory_mb, max_processes=pol.max_processes)
                proc: subprocess.Popen[bytes] | None = None
                try:
                    popen_kwargs: dict[str, Any] = {
                        "stdin": subprocess.PIPE,
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.PIPE,
                        "cwd": tmpdir,
                        "env": env,
                    }
                    posix_rlimit_fn = None
                    if not is_win:
                        posix_rlimit_fn = make_posix_preexec_fn(
                            pol.max_memory_mb,
                            pol.timeout_sec,
                            use_solver_venv=use_solver_venv,
                        )
                        popen_kwargs["start_new_session"] = True
                        if posix_rlimit_fn is not None:
                            popen_kwargs["preexec_fn"] = posix_rlimit_fn

                    proc = subprocess.Popen(
                        [str(py_exe), "-B", "-X", "utf8", str(script_p)],
                        **popen_kwargs,
                    )
                    job_assigned = job.assign_pid(proc.pid) if is_win else bool(posix_rlimit_fn is not None)
                    timed_out = False
                    try:
                        out_b, err_b = proc.communicate(input=stdin_bytes, timeout=float(pol.timeout_sec))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        if not is_win:
                            try:
                                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                            except Exception:
                                proc.kill()
                        else:
                            proc.kill()
                        out_b, err_b = proc.communicate()

                    out_s = out_b.decode("utf-8", errors="replace").strip()
                    err_s = err_b.decode("utf-8", errors="replace").strip()
                    parsed: dict[str, Any] | None = None
                    if not timed_out and proc.returncode == 0 and out_s:
                        # Parse last JSON line cleanly
                        for line in reversed(out_s.splitlines()):
                            line = line.strip()
                            if line.startswith("{") and line.endswith("}"):
                                try:
                                    parsed = json.loads(line)
                                    break
                                except Exception:
                                    pass
                    last_res = ToolExecutionResult(
                        ok=(not timed_out and proc.returncode == 0 and parsed is not None),
                        timed_out=timed_out,
                        returncode=int(proc.returncode),
                        stdout=out_s[:2000],
                        stderr=err_s[:2000],
                        parsed_json=parsed,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        attempts=attempt,
                        os_job_isolated=bool(job_assigned),
                    )
                    if last_res.ok or timed_out:
                        break
                finally:
                    if not is_win and proc is not None and proc.poll() is None:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                    job.close()

        self.audit_log.append(
            {
                "op": "execute_python_json",
                "ok": last_res.ok,
                "timed_out": last_res.timed_out,
                "os_job_isolated": last_res.os_job_isolated,
                "attempts": last_res.attempts,
                "elapsed_ms": round(last_res.elapsed_ms, 2),
            }
        )
        return last_res

    def export_audit_log(self) -> list[dict[str, Any]]:
        return [dict(x) for x in self.audit_log]
