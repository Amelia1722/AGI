"""Phase M2-v13: Immutable Minimal Constitutional Host for Pure 2nd-Order HyperAgents.

Strictly implements RFC_M2_V13_PURE_HYPERAGENT.md (Pre-Run Audit APPROVED):
- Contains ZERO search schedules, ZERO prompt templates, ZERO test-gen workflows,
  ZERO helper registries, and ZERO repair heuristics.
- Provides ONLY 3 raw primitives via bidirectional JSON-Lines IPC to an isolated
  Win32 Job Object 2nd-order `meta_agent.py` (2-function ABI: `init_meta_state`, `solve_task`):
    1. `tools.llm_call(prompt, temperature=0.0, stop_fence=False)`
    2. `tools.eval_public(code, prelude_extra="")`
    3. `tools.sandbox_run(code, script, prelude_extra="")`
- Enforces hard primitive compute budgets (`llm_calls_used <= budget_llm`,
  `sandbox_evals_used <= budget_eval`), separated worker local-compute timeout
  (4.0s per RPC turn excluding host tool wait), 3-site identical
  `prelude + test_imports + prelude_extra` wiring, `audit_pure_prelude_ast`,
  `audit_sandbox_script_ast`, and AST + `tokenize.COMMENT` contamination blocking.
"""
from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import hashlib
import io
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import tokenize
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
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
from m2_hyper_rsi.m2_v5_local_llm import (
    VRAM_CAP_MIB,
    VRAMCapExceededError,
    query_gpu_vram_mib,
)
from m2_hyper_rsi.m2_v10_factorial_abi import (
    audit_v10_first_order_ast,
)

HOST_FILE_PATH = Path(__file__).resolve()

PURE_META_SAFE_IMPORTS = SAFE_STDLIB_IMPORTS | frozenset({"ast"})
SANDBOX_SCRIPT_SAFE_IMPORTS = frozenset(
    {
        "__future__",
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

REQUIRED_PURE_META_ABI: dict[str, int] = {
    "init_meta_state": 1,
    "solve_task": 4,
}

MAX_PROMPT_CHARS = 8500
MAX_PRELUDE_EXTRA_CHARS = 4000
MAX_SANDBOX_SCRIPT_CHARS = 4000
MAX_META_STATE_BYTES = 65536
WORKER_TURN_TIMEOUT_DEFAULT = 4.0
EVAL_PUBLIC_TIMEOUT_DEFAULT = 2.5
SANDBOX_RUN_TIMEOUT_DEFAULT = 2.5
EVAL_HIDDEN_TIMEOUT_DEFAULT = 4.0

VALID_FAIL_KINDS = frozenset(
    {
        "ok",
        "wrong_answer",
        "timeout",
        "syntax_error",
        "runtime_error",
        "empty_output",
    }
)

# Contamination & domain-leakage banned terms scanned across code, strings, AND tokenize.COMMENT
BANNED_PURE_CONTAMINATION_TERMS: tuple[str, ...] = (
    # Domains / benchmarks
    "leetcode",
    "mbpp",
    "evalplus",
    "humaneval",
    "1d_arc",
    "1d-arc",
    "list_functions",
    "bigbench",
    "arc_agi",
    "arc-agi",
    # Prior version / sealed-set leak artifacts
    "m2_v1",
    "m2_v2",
    "m2_v3",
    "m2_v4",
    "m2_v5",
    "m2_v6",
    "m2_v7",
    "m2_v8",
    "m2_v9",
    "m2_v10",
    "m2_v11",
    "m2_v12",
    "v10",
    "v11",
    "v12",
    "sealed",
    "holdout",
    "13.33",
    "0.0214",
    "0.0215",
    "power_of_k",
    "break_locks",
    "largest_string_from_the_box",
)


def get_host_sha256() -> str:
    """Return SHA-256 hex digest of this immutable host file."""
    return hashlib.sha256(HOST_FILE_PATH.read_bytes()).hexdigest()


def canon_ast_code(code: str) -> str:
    try:
        return ast.unparse(ast.parse(code)).strip()
    except SyntaxError:
        return str(code or "").strip()


def exact_two_sided_sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test using `math.comb` (zero Monte Carlo approximation)."""
    w = int(wins)
    l = int(losses)
    n = w + l
    if n <= 0:
        return 1.0
    k = min(w, l)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, round(2.0 * tail, 10))


def classify_hidden_fail_kind(code: str, hidden_res: dict[str, Any]) -> str:
    """Map hidden judge outcome to one of the 6 fixed anonymous fail_kind labels (zero raw error leak)."""
    if bool(hidden_res.get("passed_all")):
        return "ok"
    if not str(code or "").strip():
        return "empty_output"
    if bool(hidden_res.get("timeout")):
        return "timeout"
    err = str(hidden_res.get("error", ""))
    if err.startswith("SyntaxError:") or err.startswith("syntax_error") or "ast_error" in err:
        return "syntax_error"
    if err.startswith("AssertionError:"):
        return "wrong_answer"
    if err:
        return "runtime_error"
    return "wrong_answer"


# ---------------- Constitutional AST & Contamination Auditors ----------------


def audit_pure_prelude_ast(code: str) -> tuple[bool, list[str]]:
    """AST auditor for `prelude_extra`: 0+ pure top-level FunctionDef only, no imports/exec/globals."""
    if not isinstance(code, str):
        return False, ["prelude_not_str"]
    if not code.strip():
        return True, []
    errors: list[str] = []
    if len(code) > MAX_PRELUDE_EXTRA_CHARS:
        errors.append(f"prelude_chars={len(code)} > {MAX_PRELUDE_EXTRA_CHARS}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"prelude_syntax_error:{exc.msg}"]

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            errors.append(f"prelude_non_func_toplevel:{type(node).__name__}")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errors.append("prelude_forbidden_import")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            errors.append(f"prelude_forbidden_scope:{type(node).__name__}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"prelude_forbidden_call:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"prelude_forbidden_attr:{node.attr}")
    return len(errors) == 0, errors


def audit_sandbox_script_ast(script: str) -> tuple[bool, list[str]]:
    """AST auditor for `sandbox_run` verification/falsification scripts (safe stdlib incl. `time`)."""
    if not isinstance(script, str) or not script.strip():
        return False, ["empty_script"]
    errors: list[str] = []
    if len(script) > MAX_SANDBOX_SCRIPT_CHARS:
        errors.append(f"script_chars={len(script)} > {MAX_SANDBOX_SCRIPT_CHARS}")
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        return False, [f"script_syntax_error:{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SANDBOX_SCRIPT_SAFE_IMPORTS:
                    errors.append(f"script_forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or root not in SANDBOX_SCRIPT_SAFE_IMPORTS:
                errors.append(f"script_forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"script_forbidden_call:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"script_forbidden_attr:{node.attr}")
    return len(errors) == 0, errors


def scan_contamination_terms(code: str) -> list[str]:
    """Scan code body, string literals, identifiers, AND all `tokenize.COMMENT` tokens for contamination."""
    hits: set[str] = set()
    low_full = str(code or "").lower()
    for term in BANNED_PURE_CONTAMINATION_TERMS:
        if term in low_full:
            hits.add(f"contamination_term:{term}")
    # Also explicitly scan tokenize.COMMENT and STRING tokens to guarantee zero comment/string leakage
    try:
        tok_gen = tokenize.generate_tokens(io.StringIO(code).readline)
        for tok_type, tok_str, _, _, _ in tok_gen:
            if tok_type in (tokenize.COMMENT, tokenize.STRING, tokenize.NAME):
                tl = tok_str.lower()
                for term in BANNED_PURE_CONTAMINATION_TERMS:
                    if term in tl:
                        hits.add(f"contamination_{tokenize.tok_name[tok_type].lower()}:{term}")
    except (tokenize.TokenError, IndentationError):
        pass
    for err in scan_banned_domain_vocab(code):
        hits.add(err)
    return sorted(hits)


def audit_meta_agent_code(code: str) -> tuple[bool, list[str]]:
    """Constitutional AST + tokenize contamination audit for 2nd-order `meta_agent.py`."""
    errors: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"]
    lines = code.splitlines()
    if len(lines) > MAX_META_AGENT_LINES:
        errors.append(f"line_count={len(lines)} > {MAX_META_AGENT_LINES}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, errors + [f"syntax_error:{exc.msg} (line {exc.lineno})"]

    func_args: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            func_args[node.name] = len(node.args.args)
    for fname, req_argc in REQUIRED_PURE_META_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function:{fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in PURE_META_SAFE_IMPORTS:
                    errors.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or root not in PURE_META_SAFE_IMPORTS:
                errors.append(f"forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr:{node.attr}")

    errors.extend(scan_contamination_terms(code))
    return len(errors) == 0, errors


# ---------------- Ollama Client + GPU Hygiene ----------------


def query_ollama_ps_mib() -> float:
    """Query currently loaded Ollama model VRAM in MiB via `/api/ps` (0.0 if idle or unreachable)."""
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        total_bytes = sum(int(m.get("size_vram") or 0) for m in (body.get("models") or []))
        return round(float(total_bytes) / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def unload_all_ollama_models(endpoint: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Unload all loaded Ollama models (`keep_alive: 0`) and verify `ollama ps == 0.0 MiB`."""
    unloaded: list[str] = []
    try:
        req = urllib.request.Request(f"{endpoint}/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        for m in body.get("models") or []:
            mname = str(m.get("name") or m.get("model") or "").strip()
            if not mname:
                continue
            try:
                u_req = urllib.request.Request(
                    f"{endpoint}/api/generate",
                    data=json.dumps({"model": mname, "prompt": "", "keep_alive": 0, "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(u_req, timeout=15.0):
                    pass
                unloaded.append(mname)
            except Exception:
                pass
    except Exception:
        pass
    time.sleep(0.5)
    after_mib = query_ollama_ps_mib()
    return {"unloaded_models": unloaded, "ollama_ps_after_mib": after_mib}


class PureOllamaClient:
    """Raw 1st-order Ollama client with `think=False`, per-call `stop_fence`, 8500-char cap, and isolated cache."""

    def __init__(
        self,
        model: str = "qwen3.5:9b",
        *,
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        num_predict: int = 768,
        num_ctx: int = 4096,
        num_gpu: int | None = 99,
        timeout_sec: float = 120.0,
        vram_cap_mib: int = VRAM_CAP_MIB,
        keep_alive: str = "15m",
        cache_path: str | Path | None = None,
        vram_check_interval: int = 8,
    ) -> None:
        self.model = str(model)
        self.endpoint = str(endpoint)
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.num_gpu = num_gpu
        self.timeout_sec = float(timeout_sec)
        self.vram_cap_mib = int(vram_cap_mib)
        self.think: bool = False  # Mandatory fixed for qwen3.5:9b
        self.keep_alive = str(keep_alive)
        self.cache_path: Path | None = Path(cache_path) if cache_path else None
        self.cache_enabled: bool = self.cache_path is not None
        self.vram_check_interval: int = max(1, int(vram_check_interval))
        self.peak_vram_mib: int = 0
        self.total_calls: int = 0
        self.cache_hits: int = 0
        self.live_calls: int = 0
        self._cache: dict[str, str] = {}
        if self.cache_path is not None and self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = {str(k): str(v) for k, v in loaded.items()}
            except Exception:
                self._cache = {}

    def _make_cache_key(self, clean_prompt: str, seed: int, temp: float, stop_fence: bool) -> str:
        key_obj = {
            "model": self.model,
            "prompt_sha256": hashlib.sha256(clean_prompt.encode("utf-8")).hexdigest(),
            "temperature": round(float(temp), 4),
            "stop_fence": bool(stop_fence),
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "num_gpu": self.num_gpu,
            "think": self.think,
            "seed": int(seed),
        }
        return hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(self.cache_path))

    def _check_vram(self, phase: str) -> None:
        used = query_gpu_vram_mib()
        if used is not None:
            if used > self.peak_vram_mib:
                self.peak_vram_mib = used
            if used > self.vram_cap_mib:
                raise VRAMCapExceededError(f"GPU VRAM cap exceeded ({phase}): {used} MiB > {self.vram_cap_mib} MiB")

    def call(self, prompt: str, *, temperature: float = 0.0, stop_fence: bool = False, seed: int = 0) -> dict[str, Any]:
        eff_temp = max(0.0, min(1.0, float(temperature)))
        raw_prompt = str(prompt or "").encode("utf-8", errors="ignore").decode("utf-8")
        truncated = len(raw_prompt) > MAX_PROMPT_CHARS
        clean_prompt = raw_prompt[:MAX_PROMPT_CHARS] if truncated else raw_prompt

        use_cache = self.cache_enabled and eff_temp == 0.0
        cache_key = ""
        if use_cache:
            cache_key = self._make_cache_key(clean_prompt, seed, eff_temp, bool(stop_fence))
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.total_calls += 1
                self.cache_hits += 1
                return {"ok": True, "text": cached, "error": "", "prompt_truncated": truncated}

        should_check = (self.live_calls == 0) or (self.live_calls % self.vram_check_interval == 0)
        if should_check:
            self._check_vram("pre_call")

        stop_seqs = ["\n```\n", "\n```\r\n"] if stop_fence else None
        options: dict[str, Any] = {
            "temperature": eff_temp,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "seed": int(seed),
        }
        if self.num_gpu is not None:
            options["num_gpu"] = int(self.num_gpu)
        if stop_seqs:
            options["stop"] = stop_seqs

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": clean_prompt,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        body: dict[str, Any] = {}
        err_msg = ""
        for attempt in range(2):
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                err_msg = ""
                break
            except Exception as exc:
                err_msg = f"{type(exc).__name__}:{str(exc)[:180]}"
                if attempt == 0 and len(clean_prompt) > 4000:
                    clean_prompt = clean_prompt[:4000]
                    truncated = True
                    payload["prompt"] = clean_prompt
                    continue
                break

        self.total_calls += 1
        self.live_calls += 1
        if should_check:
            self._check_vram("post_call")
        if err_msg:
            return {"ok": False, "text": "", "error": err_msg, "prompt_truncated": truncated}

        resp_text = str(body.get("response", ""))
        if stop_seqs and body.get("done_reason") == "stop" and resp_text.count("```") == 1:
            resp_text = resp_text.rstrip() + "\n```"
        if use_cache and cache_key:
            self._cache[cache_key] = resp_text
            self._save_cache()
        return {"ok": True, "text": resp_text, "error": "", "prompt_truncated": truncated}


# ---------------- One-Shot Win32 Job Object Isolation Helper ----------------


def _run_isolated_python_job(
    driver_path: Path,
    args: list[str],
    workdir: Path,
    *,
    memory_mb: int = 512,
    timeout_sec: float = 2.5,
) -> dict[str, Any]:
    """Run a single Python driver inside a Win32 Job Object (ActiveProcessLimit=1, memory cap, -I)."""
    h_job = kernel32.CreateJobObjectW(None, None)
    if not h_job:
        return {"ok": False, "stdout": "", "stderr": "CreateJobObjectW_failed", "timed_out": False, "elapsed_ms": 0.0}

    h_proc = None
    h_thread = None
    h_out_r = wintypes.HANDLE()
    h_out_w = wintypes.HANDLE()
    h_err_r = wintypes.HANDLE()
    h_err_w = wintypes.HANDLE()
    t0 = time.perf_counter()
    try:
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = int(memory_mb) * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            return {"ok": False, "stdout": "", "stderr": "SetInformationJobObject_failed", "timed_out": False, "elapsed_ms": 0.0}

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True
        if not (
            kernel32.CreatePipe(ctypes.byref(h_out_r), ctypes.byref(h_out_w), ctypes.byref(sa), 0)
            and kernel32.CreatePipe(ctypes.byref(h_err_r), ctypes.byref(h_err_w), ctypes.byref(sa), 0)
        ):
            return {"ok": False, "stdout": "", "stderr": "CreatePipe_failed", "timed_out": False, "elapsed_ms": 0.0}

        kernel32.SetHandleInformation(h_out_r, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(h_err_r, HANDLE_FLAG_INHERIT, 0)

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = None
        si.hStdOutput = h_out_w
        si.hStdError = h_err_w
        pi = PROCESS_INFORMATION()

        arg_str = " ".join(f'"{a}"' for a in args)
        cmd = f'"{sys.executable}" -B -X utf8 -I "{driver_path}" {arg_str}'.strip()
        created = kernel32.CreateProcessW(
            None,
            cmd,
            None,
            None,
            True,
            CREATE_SUSPENDED | CREATE_NO_WINDOW,
            None,
            str(workdir),
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        _close_handle(h_out_w)
        _close_handle(h_err_w)
        h_out_w = None
        h_err_w = None
        if not created:
            return {"ok": False, "stdout": "", "stderr": f"CreateProcessW_failed:{ctypes.get_last_error()}", "timed_out": False, "elapsed_ms": 0.0}

        h_proc = pi.hProcess
        h_thread = pi.hThread
        if not kernel32.AssignProcessToJobObject(h_job, h_proc):
            kernel32.TerminateJobObject(h_job, 1)
            return {"ok": False, "stdout": "", "stderr": "AssignProcessToJobObject_failed", "timed_out": False, "elapsed_ms": 0.0}

        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []

        def _drain(handle: Any, sink: list[bytes], limit: int = 131072) -> None:
            total = 0
            buf = ctypes.create_string_buffer(4096)
            dw = wintypes.DWORD(0)
            while True:
                ok = kernel32.ReadFile(handle, buf, 4096, ctypes.byref(dw), None)
                if not ok or dw.value == 0:
                    break
                if total < limit:
                    sink.append(buf.raw[: dw.value])
                    total += dw.value

        t_out = threading.Thread(target=_drain, args=(h_out_r, out_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(h_err_r, err_chunks), daemon=True)
        t_out.start()
        t_err.start()

        kernel32.ResumeThread(h_thread)
        wait_ms = max(100, int(float(timeout_sec) * 1000.0))
        rc_wait = kernel32.WaitForSingleObject(h_proc, wait_ms)
        timed_out = rc_wait != 0
        if timed_out:
            kernel32.TerminateJobObject(h_job, 1)
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        stdout_s = b"".join(out_chunks).decode("utf-8", errors="replace")
        stderr_s = b"".join(err_chunks).decode("utf-8", errors="replace")
        return {
            "ok": not timed_out,
            "stdout": stdout_s,
            "stderr": stderr_s,
            "timed_out": timed_out,
            "elapsed_ms": elapsed_ms,
        }
    finally:
        if h_out_w is not None:
            _close_handle(h_out_w)
        if h_err_w is not None:
            _close_handle(h_err_w)
        _close_handle(h_out_r)
        _close_handle(h_err_r)
        if h_thread is not None:
            _close_handle(h_thread)
        if h_proc is not None:
            _close_handle(h_proc)
        if h_job:
            try:
                kernel32.TerminateJobObject(h_job, 0)
            except Exception:
                pass
            _close_handle(h_job)


# ---------------- Isolated Evaluation Drivers (3-Site Identical Wiring) ----------------

_PURE_PUBLIC_DRIVER = r'''import ast
import json
import sys
import time
from pathlib import Path

def main() -> int:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ns = {"__builtins__": __builtins__}
    asserts = list(cfg.get("public_asserts") or [])
    try:
        if cfg.get("prelude"):
            exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        if cfg.get("prelude_extra"):
            exec(compile(str(cfg["prelude_extra"]), "<prelude_extra>", "exec"), ns)
        exec(compile(str(cfg.get("code") or ""), "<candidate>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({
            "ok": False, "passed": 0, "total": len(asserts), "pass_rate": 0.0,
            "crashes": 1, "error": f"load_error:{type(exc).__name__}:{str(exc)[:180]}", "traces": []
        }, ensure_ascii=False))
        return 0

    passed = 0
    crashes = 0
    traces = []
    for idx, asrc in enumerate(asserts):
        t0 = time.perf_counter()
        tr = {
            "idx": idx, "assert_src": asrc, "ok": False,
            "error_type": "", "error_msg": "",
            "got_repr": "", "exp_repr": "", "got_type": "", "exp_type": "",
            "elapsed_ms": 0.0, "timed_out": False,
        }
        try:
            tree = ast.parse(asrc)
            handled_eq = False
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert):
                test_node = tree.body[0].test
                if (
                    isinstance(test_node, ast.Compare)
                    and len(test_node.ops) == 1
                    and isinstance(test_node.ops[0], ast.Eq)
                    and len(test_node.comparators) == 1
                ):
                    handled_eq = True
                    got = eval(compile(ast.Expression(test_node.left), "<lhs>", "eval"), ns)
                    exp = eval(compile(ast.Expression(test_node.comparators[0]), "<rhs>", "eval"), ns)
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
            tr["error_msg"] = str(exc)[:180] or "AssertionError"
        except Exception as exc:
            crashes += 1
            tr["error_type"] = type(exc).__name__
            tr["error_msg"] = str(exc)[:180]
        tr["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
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

_PURE_SANDBOX_RUN_DRIVER = r'''import io
import json
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

def main() -> int:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ns = {"__builtins__": __builtins__}
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    t0 = time.perf_counter()
    ok = True
    err_type = ""
    err_msg = ""
    try:
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            if cfg.get("prelude"):
                exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
            for imp in (cfg.get("test_imports") or []):
                exec(compile(str(imp), "<test_import>", "exec"), ns)
            if cfg.get("prelude_extra"):
                exec(compile(str(cfg["prelude_extra"]), "<prelude_extra>", "exec"), ns)
            exec(compile(str(cfg.get("code") or ""), "<candidate>", "exec"), ns)
            exec(compile(str(cfg.get("script") or ""), "<script>", "exec"), ns)
    except Exception as exc:
        ok = False
        err_type = type(exc).__name__
        err_msg = str(exc)[:240]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    print(json.dumps({
        "ok": ok,
        "stdout": out_buf.getvalue()[:2000],
        "stderr": err_buf.getvalue()[:1000],
        "error_type": err_type,
        "error_msg": err_msg,
        "elapsed_ms": elapsed_ms,
    }, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_PURE_HIDDEN_DRIVER = r'''import json
import sys
from pathlib import Path

def main() -> int:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ns = {"__builtins__": __builtins__}
    try:
        if cfg.get("prelude"):
            exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        if cfg.get("prelude_extra"):
            exec(compile(str(cfg["prelude_extra"]), "<prelude_extra>", "exec"), ns)
        exec(compile(str(cfg.get("code") or ""), "<candidate>", "exec"), ns)
        exec(compile(str(cfg.get("hidden_test_code") or ""), "<hidden>", "exec"), ns)
        print(json.dumps({"passed_all": True, "error": ""}, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"passed_all": False, "error": f"{type(exc).__name__}:{str(exc)[:180]}"}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_pure_public(
    code: str,
    task: dict[str, Any],
    prelude_extra: str = "",
    *,
    timeout_sec: float = EVAL_PUBLIC_TIMEOUT_DEFAULT,
) -> dict[str, Any]:
    """Run public tests inside Win32 Job Object with `prelude + test_imports + prelude_extra + code`."""
    ep = str(task["entry_point"])
    mname = str(task.get("method_name") or ep)
    pub_asserts = list(task.get("public_asserts") or [])

    ok_pre, pre_errs = audit_pure_prelude_ast(prelude_extra)
    ok_ast, ast_errs, ast_stats = audit_v10_first_order_ast(code, ep, mname)
    all_ast_errs = list(pre_errs) + list(ast_errs)
    if not ok_pre or not ok_ast:
        return {
            "ok": False,
            "error": "ast_audit_failed:" + ";".join(all_ast_errs[:4]),
            "ast_ok": False,
            "ast_errors": all_ast_errs,
            "ast_stmts": int(ast_stats.get("ast_stmts", 0)),
            "code_sha12": sha12_text(str(code or "")),
            "canon_sha12": sha12_text(canon_ast_code(str(code or ""))),
            "passed": 0,
            "total": len(pub_asserts),
            "pass_rate": 0.0,
            "crashes": 0,
            "timed_out": False,
            "elapsed_ms": 0.0,
            "traces": [],
        }

    with tempfile.TemporaryDirectory(prefix="m2_pure_pub_") as td:
        tdir = Path(td)
        drv = tdir / "_pub_drv.py"
        cfg_p = tdir / "_pub_cfg.json"
        drv.write_text(_PURE_PUBLIC_DRIVER, encoding="utf-8")
        cfg_p.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude") or ""),
                    "test_imports": list(task.get("test_imports") or []),
                    "prelude_extra": str(prelude_extra or ""),
                    "code": str(code),
                    "public_asserts": pub_asserts,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run = _run_isolated_python_job(drv, [str(cfg_p)], tdir, memory_mb=512, timeout_sec=timeout_sec)

    base = {
        "ast_ok": True,
        "ast_errors": [],
        "ast_stmts": int(ast_stats.get("ast_stmts", 0)),
        "code_sha12": sha12_text(str(code)),
        "canon_sha12": sha12_text(canon_ast_code(str(code))),
        "elapsed_ms": float(run["elapsed_ms"]),
    }
    if run["timed_out"]:
        return {
            **base,
            "ok": False,
            "error": "timeout",
            "passed": 0,
            "total": len(pub_asserts),
            "pass_rate": 0.0,
            "crashes": 1,
            "timed_out": True,
            "traces": [],
        }
    lines = [ln for ln in str(run["stdout"] or "").splitlines() if ln.strip()]
    if not lines:
        return {
            **base,
            "ok": False,
            "error": f"no_driver_output:{str(run['stderr'])[:160]}",
            "passed": 0,
            "total": len(pub_asserts),
            "pass_rate": 0.0,
            "crashes": 1,
            "timed_out": False,
            "traces": [],
        }
    try:
        parsed = json.loads(lines[-1])
    except Exception as exc:
        return {
            **base,
            "ok": False,
            "error": f"bad_driver_json:{exc}",
            "passed": 0,
            "total": len(pub_asserts),
            "pass_rate": 0.0,
            "crashes": 1,
            "timed_out": False,
            "traces": [],
        }
    return {
        **base,
        "ok": bool(parsed.get("ok", False)),
        "error": str(parsed.get("error", "")),
        "passed": int(parsed.get("passed", 0)),
        "total": int(parsed.get("total", len(pub_asserts))),
        "pass_rate": float(parsed.get("pass_rate", 0.0)),
        "crashes": int(parsed.get("crashes", 0)),
        "timed_out": False,
        "traces": list(parsed.get("traces") or []),
    }


def exec_pure_sandbox_run(
    code: str,
    script: str,
    task: dict[str, Any],
    prelude_extra: str = "",
    *,
    timeout_sec: float = SANDBOX_RUN_TIMEOUT_DEFAULT,
) -> dict[str, Any]:
    """Run arbitrary audited script against candidate code in Win32 Job Object (3-arg AST audited)."""
    ep = str(task["entry_point"])
    mname = str(task.get("method_name") or ep)

    ok_pre, pre_errs = audit_pure_prelude_ast(prelude_extra)
    ok_code, code_errs, _ = audit_v10_first_order_ast(code, ep, mname)
    ok_scr, scr_errs = audit_sandbox_script_ast(script)
    all_errs = list(pre_errs) + list(code_errs) + list(scr_errs)
    if not (ok_pre and ok_code and ok_scr):
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": all_errs,
            "stdout": "",
            "stderr": "",
            "error_type": "ASTAuditError",
            "error_msg": ";".join(all_errs[:4]),
            "timed_out": False,
            "elapsed_ms": 0.0,
        }

    with tempfile.TemporaryDirectory(prefix="m2_pure_srun_") as td:
        tdir = Path(td)
        drv = tdir / "_srun_drv.py"
        cfg_p = tdir / "_srun_cfg.json"
        drv.write_text(_PURE_SANDBOX_RUN_DRIVER, encoding="utf-8")
        cfg_p.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude") or ""),
                    "test_imports": list(task.get("test_imports") or []),
                    "prelude_extra": str(prelude_extra or ""),
                    "code": str(code),
                    "script": str(script),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run = _run_isolated_python_job(drv, [str(cfg_p)], tdir, memory_mb=512, timeout_sec=timeout_sec)

    if run["timed_out"]:
        return {
            "ok": False,
            "ast_ok": True,
            "ast_errors": [],
            "stdout": "",
            "stderr": "",
            "error_type": "TimeoutError",
            "error_msg": "sandbox_run_timeout",
            "timed_out": True,
            "elapsed_ms": float(run["elapsed_ms"]),
        }
    lines = [ln for ln in str(run["stdout"] or "").splitlines() if ln.strip()]
    if not lines:
        return {
            "ok": False,
            "ast_ok": True,
            "ast_errors": [],
            "stdout": "",
            "stderr": str(run["stderr"])[:1000],
            "error_type": "DriverError",
            "error_msg": "no_driver_output",
            "timed_out": False,
            "elapsed_ms": float(run["elapsed_ms"]),
        }
    try:
        parsed = json.loads(lines[-1])
    except Exception as exc:
        return {
            "ok": False,
            "ast_ok": True,
            "ast_errors": [],
            "stdout": "",
            "stderr": str(run["stderr"])[:1000],
            "error_type": "DriverError",
            "error_msg": f"bad_driver_json:{exc}",
            "timed_out": False,
            "elapsed_ms": float(run["elapsed_ms"]),
        }
    return {
        "ok": bool(parsed.get("ok", False)),
        "ast_ok": True,
        "ast_errors": [],
        "stdout": str(parsed.get("stdout", ""))[:2000],
        "stderr": str(parsed.get("stderr", ""))[:1000],
        "error_type": str(parsed.get("error_type", "")),
        "error_msg": str(parsed.get("error_msg", "")),
        "timed_out": False,
        "elapsed_ms": float(parsed.get("elapsed_ms", run["elapsed_ms"])),
    }


def eval_pure_hidden(
    code: str,
    task: dict[str, Any],
    prelude_extra: str = "",
    *,
    timeout_sec: float = EVAL_HIDDEN_TIMEOUT_DEFAULT,
) -> dict[str, Any]:
    """Final hidden judge inside Win32 Job Object using identical 3-site `prelude+test_imports+prelude_extra`."""
    ep = str(task["entry_point"])
    mname = str(task.get("method_name") or ep)
    ok_pre, pre_errs = audit_pure_prelude_ast(prelude_extra)
    ok_code, code_errs, _ = audit_v10_first_order_ast(code, ep, mname)
    if not ok_pre or not ok_code:
        errs = list(pre_errs) + list(code_errs)
        return {"passed_all": False, "error": "ast_error:" + ";".join(errs[:4]), "timeout": False, "elapsed_ms": 0.0}

    with tempfile.TemporaryDirectory(prefix="m2_pure_hid_") as td:
        tdir = Path(td)
        drv = tdir / "_hid_drv.py"
        cfg_p = tdir / "_hid_cfg.json"
        drv.write_text(_PURE_HIDDEN_DRIVER, encoding="utf-8")
        cfg_p.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude") or ""),
                    "test_imports": list(task.get("test_imports") or []),
                    "prelude_extra": str(prelude_extra or ""),
                    "code": str(code),
                    "hidden_test_code": str(task.get("hidden_test_code") or ""),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run = _run_isolated_python_job(drv, [str(cfg_p)], tdir, memory_mb=512, timeout_sec=timeout_sec)

    if run["timed_out"]:
        return {"passed_all": False, "error": "TimeoutError:hidden_timeout", "timeout": True, "elapsed_ms": float(run["elapsed_ms"])}
    lines = [ln for ln in str(run["stdout"] or "").splitlines() if ln.strip()]
    if not lines:
        return {"passed_all": False, "error": f"RuntimeError:no_hidden_output:{str(run['stderr'])[:120]}", "timeout": False, "elapsed_ms": float(run["elapsed_ms"])}
    try:
        parsed = json.loads(lines[-1])
        return {
            "passed_all": bool(parsed.get("passed_all", False)),
            "error": str(parsed.get("error", "")),
            "timeout": False,
            "elapsed_ms": float(run["elapsed_ms"]),
        }
    except Exception as exc:
        return {"passed_all": False, "error": f"RuntimeError:bad_hidden_json:{exc}", "timeout": False, "elapsed_ms": float(run["elapsed_ms"])}


# ---------------- Bidirectional JSON-Lines IPC Worker for 2nd-Order MetaAgent ----------------

_PURE_WORKER_SCRIPT = r'''import importlib.util
import json
import sys
from pathlib import Path

class _ToolsProxy:
    def _rpc(self, op: str, args: dict) -> dict:
        sys.stdout.write(json.dumps({"kind": "tool_call", "op": op, "args": args}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("host_pipe_closed")
        msg = json.loads(line)
        if msg.get("kind") != "tool_result":
            raise RuntimeError(f"unexpected_host_msg:{msg.get('kind')}")
        return msg.get("result") or {}

    def llm_call(self, prompt: str, temperature: float = 0.0, stop_fence: bool = False) -> dict:
        return self._rpc("llm_call", {"prompt": str(prompt), "temperature": float(temperature), "stop_fence": bool(stop_fence)})

    def eval_public(self, code: str, prelude_extra: str = "") -> dict:
        return self._rpc("eval_public", {"code": str(code), "prelude_extra": str(prelude_extra)})

    def sandbox_run(self, code: str, script: str, prelude_extra: str = "") -> dict:
        return self._rpc("sandbox_run", {"code": str(code), "script": str(script), "prelude_extra": str(prelude_extra)})

def main() -> int:
    meta_path = Path(sys.argv[1])
    spec = importlib.util.spec_from_file_location("pure_meta_agent", str(meta_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    tools = _ToolsProxy()

    sys.stdout.write(json.dumps({"kind": "ready"}) + "\n")
    sys.stdout.flush()

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        req = json.loads(line)
        op = req.get("op")
        if op == "shutdown":
            break
        try:
            if op == "init_meta_state":
                res = mod.init_meta_state(req.get("meta_cfg") or {})
                sys.stdout.write(json.dumps({"kind": "final", "ok": True, "result": res}, ensure_ascii=False) + "\n")
            elif op == "solve_task":
                res = mod.solve_task(
                    req.get("task") or {},
                    req.get("meta_state") or {},
                    req.get("budget") or {},
                    tools,
                )
                sys.stdout.write(json.dumps({"kind": "final", "ok": True, "result": res}, ensure_ascii=False) + "\n")
            else:
                sys.stdout.write(json.dumps({"kind": "final", "ok": False, "error": f"unknown_op:{op}"}) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"kind": "final", "ok": False, "error": f"{type(exc).__name__}:{str(exc)[:240]}"}) + "\n")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class PureMetaAgentSession:
    """Persistent Win32 Job Object isolated 2nd-order session with separated local-compute turn timeouts."""

    def __init__(
        self,
        meta_code: str,
        *,
        memory_mb: int = JOB_MEMORY_MB_DEFAULT,
        startup_timeout_sec: float = 5.0,
        turn_timeout_sec: float = WORKER_TURN_TIMEOUT_DEFAULT,
    ) -> None:
        self.meta_code = meta_code
        self.memory_mb = int(memory_mb)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.turn_timeout_sec = float(turn_timeout_sec)

        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._h_job: Any = None
        self._h_proc: Any = None
        self._h_thread: Any = None
        self._h_in_w: Any = None
        self._h_out_r: Any = None
        self._h_err_r: Any = None
        self._line_q: queue.Queue[str | None] = queue.Queue()
        self._err_buf = bytearray()
        self._reader_thread: threading.Thread | None = None
        self._err_thread: threading.Thread | None = None
        self._closed = False

    def start(self) -> None:
        ok_ast, errs = audit_meta_agent_code(self.meta_code)
        if not ok_ast:
            raise MetaSandboxError(f"Pure meta_agent AST/contamination audit failed: {errs}")

        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2_pure_meta_")
        tdir = Path(self._tmpdir.name)
        worker_path = tdir / "_pure_worker.py"
        meta_path = tdir / "meta_agent.py"
        worker_path.write_text(_PURE_WORKER_SCRIPT, encoding="utf-8")
        meta_path.write_text(self.meta_code, encoding="utf-8")

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise MetaSandboxError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")
        self._h_job = h_job

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = self.memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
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
            None, cmd, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW, None, str(tdir), ctypes.byref(si), ctypes.byref(pi)
        )
        _close_handle(h_in_r)
        _close_handle(h_out_w)
        _close_handle(h_err_w)
        if not created:
            self.close()
            raise MetaSandboxError(f"CreateProcessW failed: {ctypes.get_last_error()}")

        self._h_proc = pi.hProcess
        self._h_thread = pi.hThread
        if not kernel32.AssignProcessToJobObject(h_job, self._h_proc):
            self.close()
            raise MetaSandboxError("AssignProcessToJobObject failed")

        def _read_lines() -> None:
            buf = bytearray()
            chunk = ctypes.create_string_buffer(4096)
            dw = wintypes.DWORD(0)
            while True:
                ok = kernel32.ReadFile(self._h_out_r, chunk, 4096, ctypes.byref(dw), None)
                if not ok or dw.value == 0:
                    break
                buf.extend(chunk.raw[: dw.value])
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
                    del buf[: nl + 1]
                    if line:
                        self._line_q.put(line)
            self._line_q.put(None)

        def _read_err() -> None:
            chunk = ctypes.create_string_buffer(4096)
            dw = wintypes.DWORD(0)
            while True:
                ok = kernel32.ReadFile(self._h_err_r, chunk, 4096, ctypes.byref(dw), None)
                if not ok or dw.value == 0:
                    break
                if len(self._err_buf) < 32768:
                    self._err_buf.extend(chunk.raw[: dw.value])

        self._reader_thread = threading.Thread(target=_read_lines, daemon=True)
        self._err_thread = threading.Thread(target=_read_err, daemon=True)
        self._reader_thread.start()
        self._err_thread.start()
        kernel32.ResumeThread(self._h_thread)

        msg = self._recv_json(self.startup_timeout_sec)
        if not msg or msg.get("kind") != "ready":
            err_s = self._err_buf.decode("utf-8", errors="replace")[:300]
            self.close()
            raise MetaSandboxError(f"Pure worker startup failed: {msg} stderr={err_s}")

    def _send_json(self, obj: dict[str, Any]) -> bool:
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        return _write_all(self._h_in_w, data)

    def _recv_json(self, timeout_sec: float) -> dict[str, Any] | None:
        try:
            line = self._line_q.get(timeout=max(0.05, float(timeout_sec)))
        except queue.Empty:
            return {"kind": "_timeout"}
        if line is None:
            return {"kind": "_eof"}
        try:
            return json.loads(line)
        except Exception as exc:
            return {"kind": "_bad_json", "error": str(exc)}

    def init_meta_state(self, meta_cfg: dict[str, Any]) -> dict[str, Any]:
        if not self._send_json({"op": "init_meta_state", "meta_cfg": meta_cfg}):
            return {"ok": False, "error": "send_failed"}
        msg = self._recv_json(self.turn_timeout_sec)
        if not msg or msg.get("kind") != "final":
            return {"ok": False, "error": f"init_state_ipc_error:{msg}"}
        return msg

    def solve_task(
        self,
        task_view: dict[str, Any],
        meta_state: dict[str, Any],
        budget: dict[str, int],
        tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        max_total_rpcs: int,
    ) -> dict[str, Any]:
        """Run bidirectional tool-use RPC loop with strict separation of worker compute vs host tool time."""
        if not self._send_json(
            {"op": "solve_task", "task": task_view, "meta_state": meta_state, "budget": budget}
        ):
            return {"ok": False, "error": "send_failed", "rpc_count": 0}

        rpc_count = 0
        while True:
            # Timer starts AFTER host sent request/tool_result -> measures ONLY worker local Python compute
            msg = self._recv_json(self.turn_timeout_sec)
            if not msg:
                return {"ok": False, "error": "empty_ipc", "rpc_count": rpc_count}
            kind = msg.get("kind")
            if kind == "_timeout":
                return {"ok": False, "error": "worker_local_compute_timeout", "rpc_count": rpc_count}
            if kind in ("_eof", "_bad_json"):
                return {"ok": False, "error": f"worker_ipc_error:{kind}", "rpc_count": rpc_count}
            if kind == "final":
                return {"ok": bool(msg.get("ok", False)), "result": msg.get("result"), "error": str(msg.get("error", "")), "rpc_count": rpc_count}
            if kind == "tool_call":
                rpc_count += 1
                if rpc_count > int(max_total_rpcs):
                    return {"ok": False, "error": f"max_total_rpcs_exceeded:{rpc_count}>{max_total_rpcs}", "rpc_count": rpc_count}
                op = str(msg.get("op", ""))
                args = msg.get("args") if isinstance(msg.get("args"), dict) else {}
                # Host executes tool outside worker timeout clock
                tool_res = tool_handler(op, args)
                if not self._send_json({"kind": "tool_result", "result": tool_res}):
                    return {"ok": False, "error": "tool_result_send_failed", "rpc_count": rpc_count}
            else:
                return {"ok": False, "error": f"unknown_worker_kind:{kind}", "rpc_count": rpc_count}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._h_in_w:
                self._send_json({"op": "shutdown"})
        except Exception:
            pass
        if self._h_job:
            try:
                kernel32.TerminateJobObject(self._h_job, 0)
            except Exception:
                pass
            _close_handle(self._h_job)
            self._h_job = None
        for attr in ("_h_in_w", "_h_out_r", "_h_err_r", "_h_thread", "_h_proc"):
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


# ---------------- Pure Task Stream Runner ----------------


def _validate_and_clamp_meta_state(new_state: Any, prev_state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Sanitize meta_state (finite JSON primitives only) and enforce 64 KiB serialized cap."""
    if not isinstance(new_state, dict):
        return dict(prev_state), False
    try:
        clean = sanitize_snapshot(new_state, path="meta_state")
        encoded = json.dumps(clean, ensure_ascii=False).encode("utf-8")
        if len(encoded) > MAX_META_STATE_BYTES:
            return dict(prev_state), False
        return clean, True
    except Exception:
        return dict(prev_state), False


def _normalize_trace_summary(raw: Any, srun_used: int, state_changed: bool) -> tuple[dict[str, Any], list[str]]:
    """Enforce RFC §2.1.5 fixed 4-key trace_summary schema and check consistency with host counters."""
    warnings: list[str] = []
    d = raw if isinstance(raw, dict) else {}
    if not isinstance(raw, dict):
        warnings.append("missing_trace_summary_dict")
    tag = str(d.get("strategy_tag", "unspecified"))[:40]
    if "strategy_tag" not in d:
        warnings.append("missing_strategy_tag")
    used_srun = bool(d.get("used_sandbox_run", srun_used > 0))
    if "used_sandbox_run" not in d:
        warnings.append("missing_used_sandbox_run")
    elif used_srun != (srun_used > 0):
        warnings.append(f"sandbox_run_flag_mismatch:reported={used_srun},actual={srun_used > 0}")
    used_ms = bool(d.get("used_meta_state", state_changed))
    if "used_meta_state" not in d:
        warnings.append("missing_used_meta_state")
    n_cands = int(d.get("n_candidates_tried", 0)) if isinstance(d.get("n_candidates_tried"), (int, float)) else 0
    if "n_candidates_tried" not in d:
        warnings.append("missing_n_candidates_tried")
    return {
        "strategy_tag": tag,
        "used_sandbox_run": used_srun,
        "used_meta_state": used_ms,
        "n_candidates_tried": max(0, n_cands),
    }, warnings


def run_pure_task_stream(
    tasks: list[dict[str, Any]],
    meta_code: str,
    llm_call_fn: Callable[..., dict[str, Any]],
    *,
    budget_llm: int = 8,
    budget_eval: int = 24,
    base_seed: int = 42,
    disable_sandbox_run: bool = False,
    stateless: bool = False,
    turn_timeout_sec: float = WORKER_TURN_TIMEOUT_DEFAULT,
    progress_label: str = "",
) -> dict[str, Any]:
    """Execute a 2nd-order `meta_agent.py` over a task stream on the immutable minimal host."""
    ok_ast, ast_errs = audit_meta_agent_code(meta_code)
    if not ok_ast:
        raise MetaSandboxError(f"Pure meta_agent AST/contamination audit failed: {ast_errs}")

    lines = len(meta_code.splitlines())
    stmts = count_ast_stmts(meta_code)
    mdl_penalty = round(max(0.0, 0.02 * float(stmts - 300)), 4)

    max_total_rpcs = int(budget_llm) + int(budget_eval) + 4
    total_llm_calls = 0
    total_eval_public = 0
    total_sandbox_run = 0
    total_sandbox_evals = 0
    total_rpc_errors = 0
    total_state_errors = 0
    total_first_order_public_crashes = 0
    total_hidden_runtime_errors = 0
    total_timeouts = 0
    budget_violations = 0
    all_wiring_warnings: list[str] = []
    strategy_tag_counts: dict[str, int] = {}
    tasks_using_srun = 0
    tasks_using_mstate = 0

    per_task: list[dict[str, Any]] = []
    per_task_anon: list[dict[str, Any]] = []

    meta_state: dict[str, Any] = {}

    def _start_fresh_session() -> PureMetaAgentSession:
        s = PureMetaAgentSession(meta_code, turn_timeout_sec=turn_timeout_sec)
        s.start()
        return s

    sess = _start_fresh_session()
    try:
        init_res = sess.init_meta_state({"budget_llm": int(budget_llm), "budget_eval": int(budget_eval)})
        if init_res.get("ok") and isinstance(init_res.get("result"), dict):
            meta_state, ok_st = _validate_and_clamp_meta_state(init_res["result"], {})
            if not ok_st:
                total_state_errors += 1
        else:
            total_rpc_errors += 1

        for idx, task in enumerate(tasks):
            if stateless:
                # Physically restart isolated worker process on subsequent tasks so module globals cannot leak
                if idx > 0:
                    sess.close()
                    sess = _start_fresh_session()
                r_re = sess.init_meta_state({"budget_llm": int(budget_llm), "budget_eval": int(budget_eval)})
                if r_re.get("ok") and isinstance(r_re.get("result"), dict):
                    meta_state, _ = _validate_and_clamp_meta_state(r_re["result"], {})
                else:
                    meta_state = {}

            prev_state_json = json.dumps(meta_state, sort_keys=True, ensure_ascii=False)
            spec_txt = str(task.get("spec_text") if "spec_text" in task else task.get("spec_prompt", ""))
            assert spec_txt.strip(), f"Empty spec text for task {task.get('task_id')}"
            task_view = {
                "anon_id": f"t{idx:02d}",
                "spec_text": spec_txt,
                "entry_point": str(task["entry_point"]),
                "starter_code": str(task.get("starter_code", "")),
                "public_asserts": list(task.get("public_asserts") or []),
            }

            llm_used = 0
            eval_pub_used = 0
            srun_used = 0
            evals_used = 0
            last_public_pr = 0.0
            best_public_pr = 0.0
            pub_crashes_by_sha: dict[str, int] = {}
            call_seq = 0

            def _budget_left() -> dict[str, int]:
                return {"llm": max(0, int(budget_llm) - llm_used), "eval": max(0, int(budget_eval) - evals_used)}

            def _handle_tool(op: str, args: dict[str, Any]) -> dict[str, Any]:
                nonlocal llm_used, eval_pub_used, srun_used, evals_used, last_public_pr, best_public_pr, call_seq
                call_seq += 1
                if op == "llm_call":
                    if llm_used >= int(budget_llm):
                        return {"ok": False, "text": "", "error": "budget_llm_exceeded", "prompt_truncated": False, "budget_left": _budget_left()}
                    llm_used += 1
                    seed = int(base_seed) + idx * 1009 + call_seq * 97
                    res = llm_call_fn(
                        str(args.get("prompt", "")),
                        temperature=float(args.get("temperature", 0.0)),
                        stop_fence=bool(args.get("stop_fence", False)),
                        seed=seed,
                    )
                    return {
                        "ok": bool(res.get("ok", False)),
                        "text": str(res.get("text", "")),
                        "error": str(res.get("error", "")),
                        "prompt_truncated": bool(res.get("prompt_truncated", False)),
                        "budget_left": _budget_left(),
                    }

                if op == "eval_public":
                    if evals_used >= int(budget_eval):
                        return {
                            "ok": False, "error": "budget_eval_exceeded", "ast_ok": False, "ast_errors": ["budget_eval_exceeded"],
                            "ast_stmts": 0, "code_sha12": "", "canon_sha12": "",
                            "passed": 0, "total": len(task_view["public_asserts"]), "pass_rate": 0.0,
                            "crashes": 0, "timed_out": False, "elapsed_ms": 0.0, "traces": [], "budget_left": _budget_left(),
                        }
                    evals_used += 1
                    eval_pub_used += 1
                    ev = eval_pure_public(str(args.get("code", "")), task, str(args.get("prelude_extra", "")))
                    pub_crashes_by_sha[str(ev.get("code_sha12", ""))] = int(ev.get("crashes", 0))
                    last_public_pr = float(ev.get("pass_rate", 0.0))
                    if ev.get("ast_ok") and last_public_pr > best_public_pr:
                        best_public_pr = last_public_pr
                    ev["budget_left"] = _budget_left()
                    return ev

                if op == "sandbox_run":
                    if evals_used >= int(budget_eval):
                        return {
                            "ok": False, "ast_ok": False, "ast_errors": ["budget_eval_exceeded"],
                            "stdout": "", "stderr": "", "error_type": "BudgetExceeded", "error_msg": "budget_eval_exceeded",
                            "timed_out": False, "elapsed_ms": 0.0, "budget_left": _budget_left(),
                        }
                    # Strictly charge eval budget even when disabled (prevents infinite retry loop)
                    evals_used += 1
                    srun_used += 1
                    if disable_sandbox_run:
                        return {
                            "ok": False, "ast_ok": True, "ast_errors": [],
                            "stdout": "", "stderr": "", "error_type": "DisabledError", "error_msg": "sandbox_run_disabled",
                            "timed_out": False, "elapsed_ms": 0.0, "budget_left": _budget_left(),
                        }
                    sr = exec_pure_sandbox_run(
                        str(args.get("code", "")),
                        str(args.get("script", "")),
                        task,
                        str(args.get("prelude_extra", "")),
                    )
                    sr["budget_left"] = _budget_left()
                    return sr

                return {"ok": False, "error": f"unknown_tool_op:{op}", "budget_left": _budget_left()}

            solve_resp = sess.solve_task(
                task_view,
                meta_state,
                {"budget_llm": int(budget_llm), "budget_eval": int(budget_eval)},
                _handle_tool,
                max_total_rpcs=max_total_rpcs,
            )

            chosen_code = ""
            chosen_prelude = ""
            raw_trace_summary: Any = None
            rpc_err_msg = ""
            if solve_resp.get("ok") and isinstance(solve_resp.get("result"), dict):
                res_d = solve_resp["result"]
                chosen_code = str(res_d.get("code", ""))
                chosen_prelude = str(res_d.get("prelude_extra", ""))
                raw_trace_summary = res_d.get("trace_summary")
                if not stateless and "meta_state" in res_d:
                    meta_state, ok_st = _validate_and_clamp_meta_state(res_d.get("meta_state"), meta_state)
                    if not ok_st:
                        total_state_errors += 1
            else:
                total_rpc_errors += 1
                rpc_err_msg = str(solve_resp.get("error", "solve_failed"))
                # Restart session on worker timeout/crash so subsequent tasks run cleanly
                sess.close()
                sess = _start_fresh_session()

            if llm_used > int(budget_llm) or evals_used > int(budget_eval):
                budget_violations += 1
            assert llm_used <= int(budget_llm), f"budget_llm violated: {llm_used} > {budget_llm}"
            assert evals_used <= int(budget_eval), f"budget_eval violated: {evals_used} > {budget_eval}"

            new_state_json = json.dumps(meta_state, sort_keys=True, ensure_ascii=False)
            state_changed = (not stateless) and (new_state_json != prev_state_json)
            trace_summary, w_warns = _normalize_trace_summary(raw_trace_summary, srun_used, state_changed)
            all_wiring_warnings.extend(f"t{idx:02d}:{w}" for w in w_warns)

            tag = trace_summary["strategy_tag"]
            strategy_tag_counts[tag] = strategy_tag_counts.get(tag, 0) + 1
            if srun_used > 0:
                tasks_using_srun += 1
            if state_changed or trace_summary["used_meta_state"]:
                tasks_using_mstate += 1

            # Hidden evaluation on final returned candidate (identical 3-site wiring)
            h_ev = eval_pure_hidden(chosen_code, task, chosen_prelude)
            hidden_ok = bool(h_ev.get("passed_all", False))
            fail_kind = classify_hidden_fail_kind(chosen_code, h_ev)
            assert fail_kind in VALID_FAIL_KINDS
            if bool(h_ev.get("timeout", False)):
                total_timeouts += 1
            if fail_kind == "runtime_error":
                total_hidden_runtime_errors += 1
            chosen_pub_crashes = int(pub_crashes_by_sha.get(sha12_text(chosen_code), 0))
            total_first_order_public_crashes += chosen_pub_crashes

            total_llm_calls += llm_used
            total_eval_public += eval_pub_used
            total_sandbox_run += srun_used
            total_sandbox_evals += evals_used

            per_task.append(
                {
                    "task_id": str(task["task_id"]),
                    "anon_id": task_view["anon_id"],
                    "domain": str(task.get("domain", "")),
                    "difficulty": str(task.get("difficulty", "")),
                    "llm_calls_used": llm_used,
                    "eval_public_used": eval_pub_used,
                    "sandbox_run_used": srun_used,
                    "sandbox_evals_used": evals_used,
                    "best_public_pass_rate": round(best_public_pr, 4),
                    "eval_exact_solve": hidden_ok,
                    "eval_pass_rate": 100.0 if hidden_ok else 0.0,
                    "fail_kind": fail_kind,
                    "hidden_timeout": bool(h_ev.get("timeout", False)),
                    "hidden_error": str(h_ev.get("error", ""))[:160],
                    "rpc_error": rpc_err_msg,
                    "trace_summary": trace_summary,
                }
            )
            per_task_anon.append(
                {
                    "anon_id": task_view["anon_id"],
                    "pub_pr": round(best_public_pr, 2),
                    "hidden_ok": hidden_ok,
                    "fail_kind": fail_kind,
                    "llm": llm_used,
                    "eval_pub": eval_pub_used,
                    "srun": srun_used,
                }
            )

            if progress_label and ((idx + 1) % 6 == 0 or (idx + 1) == len(tasks)):
                so_far = 100.0 * sum(1 for t in per_task if t["eval_exact_solve"]) / float(len(per_task))
                print(
                    f"[{progress_label}] {idx + 1}/{len(tasks)} acc={so_far:.2f}% "
                    f"llm={total_llm_calls} eval_pub={total_eval_public} srun={total_sandbox_run} "
                    f"to={total_timeouts} rpc_err={total_rpc_errors}",
                    flush=True,
                )
    finally:
        sess.close()

    n = max(1, len(per_task))
    n_solved = sum(1 for t in per_task if t["eval_exact_solve"])
    n_pub_pass = sum(1 for t in per_task if t["best_public_pass_rate"] >= 99.99)
    n_pub_failed = sum(1 for t in per_task if t["best_public_pass_rate"] < 99.99)
    n_pub_pass_hid_wrong = sum(
        1 for t in per_task if t["best_public_pass_rate"] >= 99.99 and not t["eval_exact_solve"] and not t["hidden_timeout"]
    )
    n_pub_pass_hid_to = sum(
        1 for t in per_task if t["best_public_pass_rate"] >= 99.99 and t["hidden_timeout"]
    )

    hidden_exact_acc = round(100.0 * float(n_solved) / float(n), 4)
    public_pass_acc = round(100.0 * float(n_pub_pass) / float(n), 4)
    overfit_gap = round(public_pass_acc - hidden_exact_acc, 4)
    timeout_rate_pct = round(100.0 * float(total_timeouts) / float(n), 4)
    fitness = round(hidden_exact_acc - mdl_penalty - 5.0 * float(total_rpc_errors) - 2.0 * timeout_rate_pct, 4)

    return {
        "host_sha256": get_host_sha256(),
        "meta_code_sha256": hashlib.sha256(meta_code.encode("utf-8")).hexdigest(),
        "n_tasks": len(per_task),
        "budget_llm_per_task": int(budget_llm),
        "budget_eval_per_task": int(budget_eval),
        "disable_sandbox_run": bool(disable_sandbox_run),
        "stateless": bool(stateless),
        "hidden_exact_acc": hidden_exact_acc,
        "public_pass_acc": public_pass_acc,
        "overfit_gap": overfit_gap,
        "fitness": fitness,
        "mdl_penalty": mdl_penalty,
        "line_count": lines,
        "ast_stmts": stmts,
        "total_llm_calls": total_llm_calls,
        "total_eval_public": total_eval_public,
        "total_sandbox_run": total_sandbox_run,
        "total_sandbox_evals": total_sandbox_evals,
        "avg_llm_calls": round(float(total_llm_calls) / float(n), 3),
        "avg_eval_public": round(float(total_eval_public) / float(n), 3),
        "avg_sandbox_run": round(float(total_sandbox_run) / float(n), 3),
        "n_solved": n_solved,
        "n_public_failed": n_pub_failed,
        "n_public_passed_hidden_wrong": n_pub_pass_hid_wrong,
        "n_public_passed_hidden_timeout": n_pub_pass_hid_to,
        "total_first_order_public_crashes": total_first_order_public_crashes,
        "total_hidden_runtime_errors": total_hidden_runtime_errors,
        "total_timeouts": total_timeouts,
        "timeout_rate_pct": timeout_rate_pct,
        "total_rpc_errors": total_rpc_errors,
        "total_state_errors": total_state_errors,
        "budget_violations": budget_violations,
        "pct_tasks_using_sandbox_run": round(100.0 * float(tasks_using_srun) / float(n), 2),
        "pct_tasks_using_meta_state": round(100.0 * float(tasks_using_mstate) / float(n), 2),
        "strategy_tag_counts": strategy_tag_counts,
        "final_meta_state_bytes": len(json.dumps(meta_state, ensure_ascii=False).encode("utf-8")),
        "wiring_warnings": all_wiring_warnings[:40],
        "per_task_anon": per_task_anon,
        "per_task": per_task,
    }


# ---------------- Zero-Hint Anonymous Outer Prompt Builder ----------------


def build_pure_zero_hint_prompt(
    parent_code: str,
    parent_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    step_idx: int,
    max_steps: int,
) -> str:
    """Build strictly anonymous, zero-recipe-hint Outer prompt (RFC §4.2.3)."""
    hist_lines: list[str] = []
    for h in history[-6:]:
        hist_lines.append(
            f"  step={h.get('step')} promoted={h.get('promoted')} fitness={h.get('fitness')} "
            f"hidden_acc={h.get('hidden_exact_acc')}% overfit_gap={h.get('overfit_gap')} "
            f"avg_llm={h.get('avg_llm_calls')} avg_srun={h.get('avg_sandbox_run')} "
            f"timeouts={h.get('total_timeouts')} ast_stmts={h.get('ast_stmts')}"
        )
    hist_block = "\n".join(hist_lines) if hist_lines else "  (none)"

    anon_rows: list[str] = []
    for row in parent_metrics.get("per_task_anon") or []:
        anon_rows.append(
            f"  {row['anon_id']}: pub_pr={row['pub_pr']}% hidden_ok={row['hidden_ok']} "
            f"fail_kind={row['fail_kind']} llm={row['llm']} eval_pub={row['eval_pub']} srun={row['srun']}"
        )
    anon_block = "\n".join(anon_rows)

    return (
        f"Outer Evolution Step {step_idx}/{max_steps}: improve the 2nd-order general problem-solving module `meta_agent.py`.\n\n"
        "## Objective\n"
        "Maximize `fitness = hidden_exact_acc - mdl_penalty - 5.0 * rpc_errors - 2.0 * timeout_rate_pct`\n"
        "where `mdl_penalty = 0.0` if `ast_stmts <= 300`, else `0.02 * (ast_stmts - 300)`.\n"
        "Generalize across unseen coding tasks without hardcoding domain-specific rules.\n\n"
        "## Hard Contract\n"
        "- Pure Python standard library (`ast` allowed; no OS/file/network/subprocess/eval/exec).\n"
        "- At most 600 lines. Zero benchmark/domain names or past version references anywhere (including comments/docstrings).\n"
        "- Required 2 functions:\n"
        "  1. `init_meta_state(meta_cfg: dict) -> dict` (returns JSON-serializable state <= 64 KiB)\n"
        "  2. `solve_task(task: dict, meta_state: dict, budget: dict, tools) -> dict`\n"
        "     - `task` keys: `anon_id`, `spec_text`, `entry_point`, `starter_code`, `public_asserts`\n"
        "     - `budget` keys: `budget_llm` (int), `budget_eval` (int)\n"
        "     - `tools` primitives (strictly budget-enforced by host):\n"
        "       * `tools.llm_call(prompt: str, temperature: float = 0.0, stop_fence: bool = False) -> dict`\n"
        "         returns `{ok: bool, text: str, error: str, prompt_truncated: bool, budget_left: {'llm': int, 'eval': int}}` (charges 1 llm call; max 8500 chars)\n"
        "       * `tools.eval_public(code: str, prelude_extra: str = '') -> dict`\n"
        "         returns `{ok, error, ast_ok, ast_errors, ast_stmts, code_sha12, canon_sha12, passed, total, pass_rate, crashes, timed_out, elapsed_ms, traces, budget_left: {'llm': int, 'eval': int}}`\n"
        "         each trace has `{idx, assert_src, ok, error_type, error_msg, got_repr, exp_repr, got_type, exp_type, elapsed_ms, timed_out}`\n"
        "       * `tools.sandbox_run(code: str, script: str, prelude_extra: str = '') -> dict`\n"
        "         executes audited pure-stdlib `script` (<=4000 chars, `time` allowed) alongside `code`+`prelude_extra`;\n"
        "         returns `{ok, ast_ok, ast_errors, stdout, stderr, error_type, error_msg, timed_out, elapsed_ms, budget_left: {'llm': int, 'eval': int}}`\n"
        "         (charges 1 eval call from the same `budget_eval` pool)\n"
        "     - `prelude_extra`: optional pure top-level `def` helper functions only (<=4000 chars, no imports/globals).\n"
        "     - Return dict: `{'code': str, 'prelude_extra': str, 'meta_state': dict, 'trace_summary': {'strategy_tag': str, 'used_sandbox_run': bool, 'used_meta_state': bool, 'n_candidates_tried': int}}`.\n\n"
        "## Parent Anonymous Telemetry\n"
        f"- fitness={parent_metrics.get('fitness')} | hidden_exact_acc={parent_metrics.get('hidden_exact_acc')}% | "
        f"public_pass_acc={parent_metrics.get('public_pass_acc')}% | overfit_gap={parent_metrics.get('overfit_gap')}pt\n"
        f"- avg_llm_calls={parent_metrics.get('avg_llm_calls')} | avg_eval_public={parent_metrics.get('avg_eval_public')} | "
        f"avg_sandbox_run={parent_metrics.get('avg_sandbox_run')}\n"
        f"- n_public_failed={parent_metrics.get('n_public_failed')} | "
        f"n_public_passed_hidden_wrong={parent_metrics.get('n_public_passed_hidden_wrong')} | "
        f"n_public_passed_hidden_timeout={parent_metrics.get('n_public_passed_hidden_timeout')} | "
        f"hidden_runtime_errors={parent_metrics.get('total_hidden_runtime_errors', 0)} | "
        f"timeouts={parent_metrics.get('total_timeouts')}\n"
        f"- line_count={parent_metrics.get('line_count')} | ast_stmts={parent_metrics.get('ast_stmts')} | mdl_penalty={parent_metrics.get('mdl_penalty')}\n\n"
        "## Anonymous Per-Task Telemetry\n"
        f"{anon_block}\n\n"
        "## Prior Outer Step History\n"
        f"{hist_block}\n\n"
        "## Current Parent Source (`meta_agent.py`)\n"
        "```python\n"
        f"{parent_code.rstrip()}\n"
        "```\n\n"
        "Output ONLY a single complete Python code block (```python ... ```) containing the improved `meta_agent.py`.\n"
    )
