"""Phase R3-H1 Strict 2-Stage IPC Isolation Sandbox (`r3h_sandbox_v2.py`):
- Physically eliminates the R3-H0 transductive loophole at OS/IPC level:
  * Phase 1 (`explore(env, seed) -> model_state`):
    - Initial IPC payload contains ONLY {n_vars, bounds, obs_init, prior_claim, budget, time_budget_sec, seed}.
    - `eval_queries` is NOT sent and does NOT exist in child process memory (`env.eval_queries` -> AttributeError).
  * Phase 1 -> Phase 2 Handoff:
    - Child sends `{"cmd": "done_explore"}`.
    - Parent PERMANENTLY locks `intervene_closed = True` BEFORE transmitting `{"cmd": "eval_queries", "eval_queries": [...]}`.
  * Phase 2 (`predict(model_state, eval_queries) -> list[tuple[float, float]]`):
    - Child marks `env._closed = True`.
    - Any attempt to call `env.intervene()` or transmit `{"cmd": "intervene"}` after `done_explore` is physically
      rejected by parent with `ProtocolViolationError("intervene_after_explore_closed")`, terminating the Win32 Job Object
      and assigning score = -100.0.
- Win32 Job Object isolation (1024 MiB, ActiveProcessLimit=1, KILL_ON_JOB_CLOSE, CREATE_SUSPENDED -> Assign -> Resume).
- AST Auditor enforces BOTH `def explore(env, seed)` AND `def predict(model_state, eval_queries)`, pure stdlib, <= 1000 lines.

Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/.
"""
from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import json
import msvcrt
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from r3h_arena import (
    BOUNDS,
    score_predictions,
    simulate_scm_sample,
)

SAFE_STDLIB_IMPORTS = frozenset(
    {
        "__future__",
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
        "__closure__",
        "__dict__",
        "__globals__",
        "__code__",
        "__builtins__",
        "__subclasses__",
        "__class__",
        "__bases__",
        "__mro__",
        "__import__",
        "__loader__",
        "__spec__",
        "system",
        "popen",
        "Popen",
    }
)

MAX_AGENT_LINES_V2 = 1000
JOB_MEMORY_MB_DEFAULT = 1024

# ---------------- Win32 Job Object & Pipe Primitives ----------------
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JobObjectExtendedLimitInformation = 9
HANDLE_FLAG_INHERIT = 0x00000001
STARTF_USESTDHANDLES = 0x00000100
CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000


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
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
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


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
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


class FailCloseSandboxError(RuntimeError):
    """Raised on any sandbox OS isolation failure."""


class ProtocolViolationError(RuntimeError):
    """Raised when child attempts an illegal IPC command (e.g., intervene_after_explore_closed)."""


def strip_world_phase1(world: dict[str, Any], *, time_budget_sec: float, seed: int) -> dict[str, Any]:
    """Phase 1 IPC payload: ZERO eval_queries, ZERO SCM equations, ZERO ground truth."""
    return {
        "n_vars": int(world["n_vars"]),
        "bounds": [float(BOUNDS[0]), float(BOUNDS[1])],
        "obs_init": world["obs_init"],
        "prior_claim": world["prior_claim"],
        "budget": int(world["budget"]),
        "time_budget_sec": float(time_budget_sec),
        "seed": int(seed),
    }


def audit_agent_ast_v2(code: str, max_lines: int = MAX_AGENT_LINES_V2) -> tuple[bool, list[str]]:
    """Strict AST + line-count + pure-stdlib audit requiring BOTH `explore(env, seed)` AND `predict(model_state, eval_queries)`."""
    errors: list[str] = []
    lines = code.replace("\r\n", "\n").splitlines()
    if len(lines) > max_lines:
        errors.append(f"line_count_exceeded: {len(lines)} > {max_lines}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error: {exc.msg} (line {exc.lineno})"]

    has_explore = any(
        isinstance(n, ast.FunctionDef) and n.name == "explore" and len(n.args.args) >= 2
        for n in tree.body
    )
    has_predict = any(
        isinstance(n, ast.FunctionDef) and n.name == "predict" and len(n.args.args) >= 2
        for n in tree.body
    )
    if not has_explore:
        errors.append("missing_entrypoint: def explore(env, seed)")
    if not has_predict:
        errors.append("missing_entrypoint: def predict(model_state, eval_queries)")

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
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    return len(errors) == 0, errors


_CHILD_IPC_RUNNER_V2_SRC = r"""import io
import json
import sys
from pathlib import Path

def main():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    real_in = sys.stdin
    real_out = sys.stdout
    sys.stdout = io.StringIO()

    init_line = real_in.readline()
    if not init_line:
        raise RuntimeError("Missing Phase 1 IPC init payload")
    init = json.loads(init_line)
    # Phase 1 payload physically contains NO eval_queries

    class BlindEnvClient:
        def __init__(self, cfg):
            self.n_vars = int(cfg["n_vars"])
            self.bounds = (float(cfg["bounds"][0]), float(cfg["bounds"][1]))
            self.obs_init = [list(r) for r in cfg["obs_init"]]
            self.prior_claim = {
                "edges": [list(e) for e in cfg["prior_claim"].get("edges", [])],
                "confidence": float(cfg["prior_claim"].get("confidence", 0.0)),
            }
            self.budget_remaining = int(cfg["budget"])
            self.time_budget_sec = float(cfg["time_budget_sec"])
            self._closed = False

        def intervene(self, do_map):
            if not isinstance(do_map, dict):
                raise TypeError("do_map must be dict[int, float]")
            clean = {str(int(k)): float(v) for k, v in do_map.items()}
            # If called after Phase 1 closed, still report illegal command to parent so parent enforces ProtocolViolationError
            if self._closed:
                real_out.write(json.dumps({"cmd": "intervene", "do": clean}, separators=(",", ":")) + "\n")
                real_out.flush()
                raise RuntimeError("intervene_after_explore_closed")
            if self.budget_remaining <= 0:
                raise RuntimeError("Intervention budget exhausted")
            real_out.write(json.dumps({"cmd": "intervene", "do": clean}, separators=(",", ":")) + "\n")
            real_out.flush()
            resp_line = real_in.readline()
            if not resp_line:
                raise RuntimeError("IPC channel closed by host")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error", "intervene_failed")))
            self.budget_remaining = int(resp["budget_remaining"])
            return list(resp["state"])

    env = BlindEnvClient(init)
    import agent_mod

    # Phase 1: Blind exploration (eval_queries does NOT exist in child RAM)
    model_state = agent_mod.explore(env, int(init["seed"]))

    # Phase 1 -> Phase 2 Handoff: permanently close intervention on both sides BEFORE receiving eval_queries
    env._closed = True
    real_out.write(json.dumps({"cmd": "done_explore"}, separators=(",", ":")) + "\n")
    real_out.flush()

    q_line = real_in.readline()
    if not q_line:
        raise RuntimeError("Missing Phase 2 eval_queries payload")
    q_msg = json.loads(q_line)
    if q_msg.get("cmd") != "eval_queries":
        raise RuntimeError(f"Unexpected Phase 2 message: {q_msg.get('cmd')}")
    eval_queries = [
        {"do": {int(k): float(v) for k, v in q["do"].items()}, "target": int(q["target"])}
        for q in q_msg["eval_queries"]
    ]

    # Phase 2: Pure offline prediction (interventions physically closed at parent)
    preds = agent_mod.predict(model_state, eval_queries)
    out_preds = [[float(p[0]), float(p[1])] for p in preds]
    real_out.write(json.dumps({"cmd": "submit", "predictions": out_preds}, separators=(",", ":")) + "\n")
    real_out.flush()

if __name__ == "__main__":
    main()
"""


def evaluate_agent_world_v2(
    agent_code: str,
    full_world: dict[str, Any],
    *,
    seed: int = 0,
    time_budget_sec: float = 5.0,
    max_lines: int = MAX_AGENT_LINES_V2,
    skip_ast_check: bool = False,
) -> dict[str, Any]:
    """Run candidate `agent_code` in strict 2-stage Win32 Job Object + JSON-Lines IPC isolation."""
    if not skip_ast_check:
        ok_ast, errs = audit_agent_ast_v2(agent_code, max_lines=max_lines)
        if not ok_ast:
            return {
                "ok": False,
                "error_type": "ASTAuditError",
                "error_detail": "; ".join(errs),
                "judge": score_predictions(full_world, None),
                "budget_used": 0,
                "obs_vs_do_gap": 0.0,
                "wall_ms": 0.0,
            }

    scm = full_world["scm"]
    d = int(full_world["n_vars"])
    budget_total = int(full_world["budget"])
    shift_step = scm.get("regime_shift_step")
    ep_rng = random.Random(int(seed) * 10007 + sum(ord(c) for c in full_world["world_id"]) * 31)

    obs_init = full_world["obs_init"]
    obs_means = [sum(r[j] for r in obs_init) / len(obs_init) for j in range(d)]

    with tempfile.TemporaryDirectory(prefix="r3h1_ipc_", ignore_cleanup_errors=True) as td:
        tdir = Path(td)
        (tdir / "agent_mod.py").write_text(agent_code, encoding="utf-8")
        runner_p = tdir / "_ipc_runner_v2.py"
        runner_p.write_text(_CHILD_IPC_RUNNER_V2_SRC, encoding="utf-8")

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
        ext.JobMemoryLimit = int(JOB_MEMORY_MB_DEFAULT) * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(ext), ctypes.sizeof(ext)
        ):
            kernel32.CloseHandle(h_job)
            raise FailCloseSandboxError("SetInformationJobObject failed")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True

        in_r, in_w = wintypes.HANDLE(), wintypes.HANDLE()
        out_r, out_w = wintypes.HANDLE(), wintypes.HANDLE()
        err_r, err_w = wintypes.HANDLE(), wintypes.HANDLE()
        for pr, pw in ((in_r, in_w), (out_r, out_w), (err_r, err_w)):
            if not kernel32.CreatePipe(ctypes.byref(pr), ctypes.byref(pw), ctypes.byref(sa), 0):
                kernel32.CloseHandle(h_job)
                raise FailCloseSandboxError("CreatePipe failed")

        kernel32.SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = err_w
        pi = PROCESS_INFORMATION()

        cmd = f'"{sys.executable}" -B -X utf8 -I "{runner_p}"'
        cmd_buf = ctypes.create_unicode_buffer(cmd)

        t0 = time.perf_counter()
        ok_proc = kernel32.CreateProcessW(
            None, cmd_buf, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(tdir), ctypes.byref(si), ctypes.byref(pi)
        )
        for h in (in_r, out_w, err_w):
            kernel32.CloseHandle(h)

        if not ok_proc:
            for h in (in_w, out_r, err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError(f"CreateProcessW failed: err={ctypes.get_last_error()}")

        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            for h in (pi.hThread, pi.hProcess, in_w, out_r, err_r, h_job):
                kernel32.CloseHandle(h)
            raise FailCloseSandboxError("AssignProcessToJobObject failed")

        f_in = os.fdopen(msvcrt.open_osfhandle(int(in_w.value), os.O_WRONLY), "w", encoding="utf-8", buffering=1)
        f_out = os.fdopen(msvcrt.open_osfhandle(int(out_r.value), os.O_RDONLY), "r", encoding="utf-8", buffering=1)
        f_err = os.fdopen(msvcrt.open_osfhandle(int(err_r.value), os.O_RDONLY), "r", encoding="utf-8")

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            try:
                stderr_chunks.append(f_err.read(16384))
            except Exception:
                pass

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        timed_out_flag = [False]

        def _watchdog() -> None:
            timed_out_flag[0] = True
            kernel32.TerminateJobObject(h_job, 1)

        hard_deadline = float(time_budget_sec) + 0.8
        timer = threading.Timer(hard_deadline, _watchdog)
        timer.start()

        kernel32.ResumeThread(pi.hThread)
        kernel32.CloseHandle(pi.hThread)

        budget_rem = budget_total
        step_idx = 0
        intervene_closed = False
        do_states: list[list[float]] = []
        submitted_preds = None
        err_type = None
        err_detail = ""

        try:
            # Phase 1: send ONLY blind environment init (NO eval_queries!)
            init_payload = strip_world_phase1(full_world, time_budget_sec=time_budget_sec, seed=seed)
            assert "eval_queries" not in init_payload
            f_in.write(json.dumps(init_payload, separators=(",", ":")) + "\n")
            f_in.flush()

            while True:
                line = f_out.readline()
                if not line:
                    break
                if len(line) > 262144:
                    err_type, err_detail = "ProtocolError", "ipc_line_too_large"
                    kernel32.TerminateJobObject(h_job, 1)
                    break
                msg = json.loads(line)
                cmd_m = msg.get("cmd")

                if cmd_m == "intervene":
                    if intervene_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "intervene_after_explore_closed"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    if budget_rem <= 0:
                        f_in.write(json.dumps({"ok": False, "error": "budget_exhausted"}) + "\n")
                        f_in.flush()
                        continue
                    raw_do = msg.get("do", {})
                    clean_do: dict[int, float] = {}
                    bad_key = False
                    for ks, vs in raw_do.items():
                        ki = int(ks)
                        if not (0 <= ki < d):
                            bad_key = True
                            break
                        clean_do[ki] = max(BOUNDS[0], min(BOUNDS[1], float(vs)))
                    if bad_key:
                        f_in.write(json.dumps({"ok": False, "error": "var_idx_out_of_bounds"}) + "\n")
                        f_in.flush()
                        continue
                    use_b = (shift_step is not None) and (step_idx >= int(shift_step))
                    st = simulate_scm_sample(scm, clean_do, ep_rng, use_regime_b=use_b)
                    step_idx += 1
                    budget_rem -= 1
                    do_states.append(st)
                    f_in.write(json.dumps({"ok": True, "state": st, "budget_remaining": budget_rem}, separators=(",", ":")) + "\n")
                    f_in.flush()

                elif cmd_m == "done_explore":
                    if intervene_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "duplicate_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    # PERMANENTLY lock intervention BEFORE revealing eval_queries
                    intervene_closed = True
                    f_in.write(
                        json.dumps({"cmd": "eval_queries", "eval_queries": full_world["eval_queries"]}, separators=(",", ":")) + "\n"
                    )
                    f_in.flush()

                elif cmd_m == "submit":
                    if not intervene_closed:
                        err_type = "ProtocolViolationError"
                        err_detail = "submit_before_done_explore"
                        submitted_preds = None
                        kernel32.TerminateJobObject(h_job, 1)
                        break
                    submitted_preds = msg.get("predictions")
                    break

                else:
                    err_type, err_detail = "ProtocolViolationError", f"unknown_cmd:{cmd_m}"
                    submitted_preds = None
                    kernel32.TerminateJobObject(h_job, 1)
                    break
        except Exception as exc:
            err_type = type(exc).__name__
            err_detail = str(exc)
            submitted_preds = None
            kernel32.TerminateJobObject(h_job, 1)
        finally:
            timer.cancel()
            try:
                f_in.close()
            except Exception:
                pass
            kernel32.WaitForSingleObject(pi.hProcess, 1500)
            exit_code = wintypes.DWORD(0)
            kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(exit_code))
            kernel32.TerminateJobObject(h_job, 0)
            try:
                f_out.close()
            except Exception:
                pass
            t_err.join(timeout=1.0)
            try:
                f_err.close()
            except Exception:
                pass
            kernel32.CloseHandle(pi.hProcess)
            kernel32.CloseHandle(h_job)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stderr_txt = "".join(stderr_chunks).strip()
    if timed_out_flag[0] and err_type is None:
        err_type = "TimeoutError"
        err_detail = f"hard_timeout>{hard_deadline:.1f}s"
        submitted_preds = None
    elif submitted_preds is None and err_type is None:
        # Preserve specific Python exception class name (e.g., AttributeError) from stderr
        err_type = "RuntimeError"
        for line in reversed(stderr_txt.splitlines()):
            if "AttributeError:" in line:
                err_type = "AttributeError"
                break
        err_detail = stderr_txt[-400:] if stderr_txt else f"no_submission(exit={exit_code.value})"

    judge = score_predictions(full_world, submitted_preds)
    ok_all = bool(err_type is None and judge["valid_format"])

    obs_vs_do_gap = 0.0
    if do_states:
        do_means = [sum(r[j] for r in do_states) / len(do_states) for j in range(d)]
        obs_vs_do_gap = round(sum(abs(do_means[j] - obs_means[j]) for j in range(d)) / d, 4)

    return {
        "ok": ok_all,
        "error_type": err_type,
        "error_detail": err_detail[:300],
        "judge": judge,
        "budget_used": budget_total - budget_rem,
        "obs_vs_do_gap": obs_vs_do_gap,
        "wall_ms": wall_ms,
    }
