"""Phase M2-v3: True 2nd-Order Active-Falsification & Hypothesis-Synthesis Meta-ABI.

Cleanroom pure-stdlib module with Win32 Job Object isolation (1024 MiB, ActiveProcessLimit=1,
python -B -X utf8 -I, JSON-Lines persistent worker) and zero domain-specific vocabulary.

Mandatory 4-function MetaFalsifier ABI (<= 600 lines, pure stdlib, zero domain vocab):
  1. init_meta(task_meta, query_budget) -> dict
  2. diagnose_and_focus(state, hyp_traces, step, budget_left) -> {state, obs_weights, hyp_weights}
  3. select_active_query(state, hyp_weights, candidate_preds, budget_left) -> {state, q_idx}
  4. aggregate_posterior(state, hyp_traces, obs_weights, eval_preds) -> {preds}

Every active oracle query and hypothesis-synthesis round is strictly counted and mechanically
asserted identical between baseline M_0 and evolved M_best_v3 (zero hidden probes).
"""
from __future__ import annotations

import abc
import ast
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import threading
from typing import Any, Callable

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.hyper_loop import compute_ast_edit_summary, extract_candidate_code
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

REQUIRED_FALSIFIER_ABI: dict[str, int] = {
    "init_meta": 2,
    "diagnose_and_focus": 4,
    "select_active_query": 4,
    "aggregate_posterior": 4,
}


def audit_falsifier_meta_ast(code: str) -> tuple[bool, list[str]]:
    """Strict constitutional AST audit for M2-v3 meta_falsifier.py (<= 600 lines, zero domain vocab)."""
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

    for fname, req_argc in REQUIRED_FALSIFIER_ABI.items():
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
            if (node.level or 0) > 0:
                errors.append(f"forbidden_relative_import: level={node.level}")
            mod = (node.module or "").split(".")[0]
            if mod not in SAFE_STDLIB_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALL_NAMES:
                errors.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                errors.append(f"forbidden_attr: {node.attr}")
            elif node.attr.startswith("__") and node.attr.endswith("__"):
                if node.attr not in {"__len__", "__iter__", "__name__"}:
                    errors.append(f"forbidden_dunder_attr: {node.attr}")

    for label in scan_banned_domain_vocab(code):
        errors.append(f"banned_domain_vocab: {label}")

    return len(errors) == 0, errors


_FALSIFIER_WORKER_SCRIPT = r'''
import importlib.util
import json
import sys

def main() -> int:
    meta_path = sys.argv[1]
    spec = importlib.util.spec_from_file_location("meta_falsifier_mod", meta_path)
    if spec is None or spec.loader is None:
        sys.stdout.write(json.dumps({"ok": False, "error": "spec_load_failed"}) + "\n")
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
    for name in ("init_meta", "diagnose_and_focus", "select_active_query", "aggregate_posterior"):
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
                res = fns["init_meta"](args["task_meta"], args["query_budget"])
            elif op == "diagnose_and_focus":
                res = fns["diagnose_and_focus"](
                    args["state"],
                    args["hyp_traces"],
                    args["step"],
                    args["budget_left"],
                )
            elif op == "select_active_query":
                res = fns["select_active_query"](
                    args["state"],
                    args["hyp_weights"],
                    args["candidate_preds"],
                    args["budget_left"],
                )
            elif op == "aggregate_posterior":
                res = fns["aggregate_posterior"](
                    args["state"],
                    args["hyp_traces"],
                    args["obs_weights"],
                    args["eval_preds"],
                )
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


class MetaFalsifierJobSession:
    """Win32 Job Object isolated persistent worker for M2-v3 meta_falsifier.py."""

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

    def __enter__(self) -> "MetaFalsifierJobSession":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        ok_ast, ast_errs = audit_falsifier_meta_ast(self.meta_code)
        if not ok_ast:
            raise MetaSandboxError(f"Falsifier AST audit failed: {ast_errs}")

        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v3_falsifier_job_")
        tdir = Path(self._tmpdir.name)
        worker_path = tdir / "_m2v3_worker.py"
        meta_path = tdir / "meta_falsifier.py"
        worker_path.write_text(_FALSIFIER_WORKER_SCRIPT, encoding="utf-8")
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
        self._h_in_w, self._h_out_r, self._h_err_r = h_in_w, h_out_r, h_err_r

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput, si.hStdOutput, si.hStdError = h_in_r, h_out_w, h_err_w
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
        _close_handle(h_in_r)
        _close_handle(h_out_w)
        _close_handle(h_err_w)
        if not created:
            self.close()
            raise MetaSandboxError(f"CreateProcessW failed: {ctypes.get_last_error()}")

        self._h_proc, self._h_thread = pi.hProcess, pi.hThread
        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            self.close()
            raise MetaSandboxError(f"AssignProcessToJobObject failed: {ctypes.get_last_error()}")

        kernel32.ResumeThread(pi.hThread)
        self._err_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._err_thread.start()

        ready = self._read_json_line(timeout_sec=self.startup_timeout_sec)
        if not ready or not ready.get("ok"):
            err_msg = ready.get("error") if isinstance(ready, dict) else "startup_timeout"
            self.close()
            raise MetaSandboxError(f"Falsifier worker failed to start: {err_msg}")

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
        return resp if resp is not None else {"ok": False, "error": "ipc_empty"}

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            h_in_w, h_out_r, h_err_r = self._h_in_w, self._h_out_r, self._h_err_r
            h_thread, h_proc, h_job = self._h_thread, self._h_proc, self._h_job
            err_thread, reader_thread, tmpdir = self._err_thread, self._reader_thread, self._tmpdir
            self._h_in_w = self._err_thread = self._reader_thread = self._tmpdir = None

        if h_in_w:
            try:
                _write_all(h_in_w, b'{"op":"__shutdown__"}\n')
            except Exception:
                pass
            _close_handle(h_in_w)

        exited = False
        if h_proc:
            try:
                exited = kernel32.WaitForSingleObject(h_proc, 500) == 0
            except Exception:
                exited = False
        if not exited and h_job:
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
            self._h_out_r = self._h_err_r = self._h_thread = self._h_proc = self._h_job = None

        for h in (h_out_r, h_err_r, h_thread, h_proc, h_job):
            _close_handle(h)
        if tmpdir is not None:
            try:
                tmpdir.cleanup()
            except Exception:
                pass


class ActiveFalsificationWorldEnv(abc.ABC):
    """Domain-neutral active experimentation & hypothesis-synthesis world environment."""

    @abc.abstractmethod
    def world_id(self) -> str:
        """Anonymous or dataset world identifier."""

    @abc.abstractmethod
    def task_meta(self) -> dict[str, Any]:
        """Return anonymous metadata: mode ('continuous'|'discrete'), n_outputs, n_init_obs, n_eval_queries."""

    @abc.abstractmethod
    def query_budget(self) -> int:
        """Strict equal active-query budget B for this world."""

    @abc.abstractmethod
    def reset(self, seed: int) -> None:
        """Reset episode state to obs_init with deterministic RNG seed."""

    @abc.abstractmethod
    def synthesize_hypotheses(self, obs_weights: list[float] | None) -> list[dict[str, Any]]:
        """Fit 1st-order hypothesis pool on current observations (weighted by obs_weights).

        Returns hyp_traces: list of {'id': str, 'complexity': float, 'll_trace': list[float]}.
        """

    @abc.abstractmethod
    def sample_candidate_queries(self, n_candidates: int) -> list[dict[str, Any]]:
        """Generate n_candidates blind candidate queries and return each hypothesis's predictions on them."""

    @abc.abstractmethod
    def execute_active_query(self, q_idx: int) -> None:
        """Execute active experiment q_idx against the blind oracle and append noisy outcome to trace."""

    @abc.abstractmethod
    def get_eval_predictions(self) -> list[dict[str, Any]]:
        """Return each hypothesis's predictive distributions on all blind eval_queries."""

    @abc.abstractmethod
    def score_final_predictions(self, preds: list[Any]) -> float:
        """Compute strictly proper skill score in [-100, +100] against hidden ground truth."""


# ---------------- Fair Baseline M_0: Standard Uniform Querying + MLE ----------------

META_FALSIFIER_V0_BASELINE_CODE = r'''"""Baseline M_0: Standard uniform querying + uniform observation weights + single MLE hypothesis."""
from __future__ import annotations


def init_meta(task_meta: dict, query_budget: int) -> dict:
    return {
        "mode": str(task_meta.get("mode", "discrete")),
        "n_outputs": int(task_meta.get("n_outputs", 2)),
        "step": 0,
    }


def diagnose_and_focus(state: dict, hyp_traces: list[dict], step: int, budget_left: int) -> dict:
    n_obs = len(hyp_traces[0].get("ll_trace") or []) if hyp_traces else 0
    obs_weights = [1.0] * n_obs
    best_id = str(hyp_traces[0]["id"]) if hyp_traces else ""
    best_ll = -1e18
    for h in hyp_traces:
        ll = sum(float(v) for v in (h.get("ll_trace") or []))
        if ll > best_ll:
            best_ll = ll
            best_id = str(h["id"])
    hyp_weights = {str(h["id"]): (1.0 if str(h["id"]) == best_id else 0.0) for h in hyp_traces}
    ns = dict(state)
    ns["step"] = int(step)
    return {"state": ns, "obs_weights": obs_weights, "hyp_weights": hyp_weights}


def select_active_query(state: dict, hyp_weights: dict, candidate_preds: list[dict], budget_left: int) -> dict:
    step = int(state.get("step", 0))
    idx = step % max(1, len(candidate_preds))
    q_idx = int(candidate_preds[idx].get("q_idx", idx)) if candidate_preds else 0
    return {"state": dict(state), "q_idx": q_idx}


def aggregate_posterior(state: dict, hyp_traces: list[dict], obs_weights: list[float], eval_preds: list[dict]) -> dict:
    mode = str(state.get("mode", "discrete"))
    k_out = max(2, int(state.get("n_outputs", 2)))
    best_id = str(hyp_traces[0]["id"]) if hyp_traces else ""
    best_ll = -1e18
    for h in hyp_traces:
        ll = sum(float(v) for v in (h.get("ll_trace") or []))
        if ll > best_ll:
            best_ll = ll
            best_id = str(h["id"])

    preds = []
    for item in eval_preds:
        if mode == "continuous":
            gmap = item.get("gauss_by_hyp") or {}
            g = gmap.get(best_id) or next(iter(gmap.values()), [0.0, 1.0])
            preds.append([float(g[0]), max(0.05, float(g[1]))])
        else:
            pmap = item.get("probs_by_hyp") or {}
            p = list(pmap.get(best_id) or next(iter(pmap.values()), [1.0 / k_out] * k_out))
            s = sum(max(1e-4, float(v)) for v in p) or 1.0
            preds.append([max(1e-4, float(v)) / s for v in p])
    return {"preds": preds}
'''


def run_active_falsification_episode(
    env: ActiveFalsificationWorldEnv,
    meta_code: str,
    *,
    seed: int = 0,
    n_candidates_per_step: int = 24,
    refit_interval: int = 4,
    rpc_timeout_sec: float = 3.0,
    session: MetaFalsifierJobSession | None = None,
) -> dict[str, Any]:
    """Execute one strictly budget-locked active-falsification episode driven by meta_code."""
    env.reset(seed)
    tmeta = sanitize_snapshot(env.task_meta(), path="task_meta")
    q_budget = int(env.query_budget())
    rpc_errors: list[str] = []
    queries_executed = 0
    synth_rounds = 0

    own_session = session is None
    sess = MetaFalsifierJobSession(meta_code) if own_session else session
    assert sess is not None
    try:
        if own_session:
            sess.start()
        r_init = sess.rpc("init_meta", {"task_meta": tmeta, "query_budget": q_budget}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_meta failed: {r_init}")
        meta_state = sanitize_snapshot(r_init["result"], path="meta_state")

        obs_weights: list[float] | None = None
        hyp_traces = env.synthesize_hypotheses(obs_weights)
        synth_rounds += 1
        hyp_weights: dict[str, float] = {}

        for step in range(q_budget):
            budget_left = q_budget - step
            if step == 0 or (step % max(1, refit_interval) == 0):
                if step > 0:
                    hyp_traces = env.synthesize_hypotheses(obs_weights)
                    synth_rounds += 1
                r_diag = sess.rpc(
                    "diagnose_and_focus",
                    {
                        "state": meta_state,
                        "hyp_traces": hyp_traces,
                        "step": step,
                        "budget_left": budget_left,
                    },
                    timeout_sec=rpc_timeout_sec,
                )
                if not r_diag.get("ok") or not isinstance(r_diag.get("result"), dict):
                    rpc_errors.append(f"step{step}_diag:{r_diag.get('error')}")
                    break
                diag = r_diag["result"]
                if isinstance(diag.get("state"), dict):
                    meta_state = sanitize_snapshot(diag["state"], path="meta_state")
                if isinstance(diag.get("obs_weights"), list) and diag["obs_weights"]:
                    obs_weights = [max(0.0, float(v)) for v in diag["obs_weights"]]
                    # Immediately refit 1st-order hypotheses using meta's diagnosed observation weights
                    hyp_traces = env.synthesize_hypotheses(obs_weights)
                    synth_rounds += 1
                raw_hw = diag.get("hyp_weights") or {}
                if isinstance(raw_hw, dict) and raw_hw:
                    hyp_weights = {str(k): max(0.0, float(v)) for k, v in raw_hw.items()}

            cand_preds = env.sample_candidate_queries(n_candidates_per_step)
            r_sel = sess.rpc(
                "select_active_query",
                {
                    "state": meta_state,
                    "hyp_weights": hyp_weights,
                    "candidate_preds": cand_preds,
                    "budget_left": budget_left,
                },
                timeout_sec=rpc_timeout_sec,
            )
            if not r_sel.get("ok") or not isinstance(r_sel.get("result"), dict):
                rpc_errors.append(f"step{step}_sel:{r_sel.get('error')}")
                break
            sel = r_sel["result"]
            if isinstance(sel.get("state"), dict):
                meta_state = sanitize_snapshot(sel["state"], path="meta_state")
            q_idx = int(sel.get("q_idx", 0))
            if not (0 <= q_idx < len(cand_preds)):
                q_idx = 0
            env.execute_active_query(q_idx)
            queries_executed += 1

        # Final diagnosis + hypothesis synthesis + posterior aggregation after all B queries
        hyp_traces = env.synthesize_hypotheses(obs_weights)
        synth_rounds += 1
        r_fdiag = sess.rpc(
            "diagnose_and_focus",
            {"state": meta_state, "hyp_traces": hyp_traces, "step": q_budget, "budget_left": 0},
            timeout_sec=rpc_timeout_sec,
        )
        if r_fdiag.get("ok") and isinstance(r_fdiag.get("result"), dict):
            fdiag = r_fdiag["result"]
            if isinstance(fdiag.get("state"), dict):
                meta_state = sanitize_snapshot(fdiag["state"], path="meta_state")
            if isinstance(fdiag.get("obs_weights"), list) and fdiag["obs_weights"]:
                obs_weights = [max(0.0, float(v)) for v in fdiag["obs_weights"]]
                hyp_traces = env.synthesize_hypotheses(obs_weights)
                synth_rounds += 1
        else:
            rpc_errors.append(f"final_diag:{r_fdiag.get('error')}")

        eval_preds = env.get_eval_predictions()
        r_agg = sess.rpc(
            "aggregate_posterior",
            {
                "state": meta_state,
                "hyp_traces": hyp_traces,
                "obs_weights": obs_weights or [],
                "eval_preds": eval_preds,
            },
            timeout_sec=rpc_timeout_sec,
        )
        if not r_agg.get("ok") or not isinstance(r_agg.get("result"), dict):
            rpc_errors.append(f"agg:{r_agg.get('error')}")
            score = -100.0
        else:
            preds = r_agg["result"].get("preds") or []
            score = float(env.score_final_predictions(preds))
    finally:
        if own_session:
            sess.close()

    return sanitize_snapshot(
        {
            "world_id": env.world_id(),
            "seed": seed,
            "query_budget": q_budget,
            "queries_executed": queries_executed,
            "synth_rounds": synth_rounds,
            "score": round(score, 4),
            "rpc_errors": rpc_errors,
        },
        path="falsifier_episode",
    )


def evaluate_falsifier_meta_on_envs(
    meta_code: str,
    envs: list[ActiveFalsificationWorldEnv],
    *,
    seeds: tuple[int, ...] = (0, 1),
    n_candidates_per_step: int = 24,
    refit_interval: int = 4,
    soft_line_limit: int = 360,
) -> dict[str, Any]:
    """Evaluate meta_falsifier.py across a suite of active-falsification worlds."""
    line_count = len(meta_code.splitlines())
    ok_ast, ast_errs = audit_falsifier_meta_ast(meta_code)
    if not ok_ast:
        return sanitize_snapshot(
            {
                "constitutional_pass": False,
                "ast_errors": ast_errs,
                "line_count": line_count,
                "ast_stmts": 0,
                "mdl_penalty": 0.0,
                "mean_score": -100.0,
                "worst_score": -100.0,
                "fitness": -100.0,
                "per_world": {},
                "total_queries_executed": 0,
                "rpc_errors": [],
            },
            path="falsifier_eval",
        )

    ast_stmts = count_ast_stmts(meta_code)
    mdl_pen = 0.0
    if line_count > soft_line_limit:
        mdl_pen = 8.0 * min(1.0, float(line_count - soft_line_limit) / float(MAX_META_AGENT_LINES - soft_line_limit))

    per_world: dict[str, float] = {}
    all_rpc_errors: list[str] = []
    tot_queries = 0

    with MetaFalsifierJobSession(meta_code) as sess:
        for env in envs:
            w_scores: list[float] = []
            for s in seeds:
                ep = run_active_falsification_episode(
                    env,
                    meta_code,
                    seed=s,
                    n_candidates_per_step=n_candidates_per_step,
                    refit_interval=refit_interval,
                    session=sess,
                )
                tot_queries += int(ep["queries_executed"])
                w_scores.append(float(ep["score"]))
                for err in ep["rpc_errors"]:
                    all_rpc_errors.append(f"{env.world_id()}_s{s}:{err}")
            per_world[env.world_id()] = round(statistics.mean(w_scores), 4)

    mean_sc = statistics.mean(per_world.values())
    worst_sc = min(per_world.values())
    fitness = (0.75 * mean_sc + 0.25 * worst_sc - mdl_pen) if not all_rpc_errors else -100.0
    return sanitize_snapshot(
        {
            "constitutional_pass": True,
            "ast_errors": [],
            "line_count": line_count,
            "ast_stmts": ast_stmts,
            "mdl_penalty": round(mdl_pen, 4),
            "mean_score": round(mean_sc, 4),
            "worst_score": round(worst_sc, 4),
            "fitness": round(fitness, 4),
            "per_world": per_world,
            "total_queries_executed": tot_queries,
            "rpc_errors": all_rpc_errors,
        },
        path="falsifier_eval",
    )


def build_falsifier_meta_prompt(
    parent_code: str,
    parent_eval: dict[str, Any],
    history: list[dict[str, Any]],
    step: int,
    max_steps: int,
) -> str:
    """Strictly domain-neutral outer evolution prompt from anonymous active-falsification telemetry."""
    lines = [
        "Improve the executable 2nd-order active-falsification & hypothesis-synthesis meta-algorithm below.",
        "",
        "## Constitutional & ABI Constraints",
        f"- Pure Python standard library only, <= {MAX_META_AGENT_LINES} lines (target <= 360 lines for 0 MDL penalty).",
        "- Required 4 functions:",
        "  1. init_meta(task_meta, query_budget) -> dict",
        "  2. diagnose_and_focus(state, hyp_traces, step, budget_left) -> {'state': dict, 'obs_weights': list[float], 'hyp_weights': dict[str, float]}",
        "  3. select_active_query(state, hyp_weights, candidate_preds, budget_left) -> {'state': dict, 'q_idx': int}",
        "  4. aggregate_posterior(state, hyp_traces, obs_weights, eval_preds) -> {'preds': list}",
        "- Must support both continuous (gauss_by_hyp: [mu, sigma]) and discrete (probs_by_hyp: [p_0..p_{K-1}]) worlds.",
        "- Zero domain-specific vocabulary. Optimize active information gain, execution-trace regime-shift detection, MDL Bayesian model averaging, and uncertainty calibration.",
        "",
        f"## Step {step} / {max_steps} Parent Telemetry",
        f"- fitness: {parent_eval['fitness']:.4f} (mean={parent_eval['mean_score']:.4f}, worst={parent_eval['worst_score']:.4f}, mdl={parent_eval['mdl_penalty']:.4f})",
        f"- size: {parent_eval['line_count']} lines, {parent_eval['ast_stmts']} ast_stmts",
        "- anonymous world scores: " + ", ".join(f"w{i}={v:.2f}" for i, v in enumerate(parent_eval["per_world"].values())),
    ]
    if history:
        lines.append("")
        lines.append("## Recent Steps")
        for rec in history[-3:]:
            lines.append(
                f"- step {rec['step']}: pass={rec['constitutional_pass']} fitness={rec['fitness']:.4f} promoted={rec['promoted']}"
            )
    lines.extend(["", "## Current Parent Code", "```python", parent_code.rstrip(), "```", "", "Return one concise complete ```python ... ``` module."])
    return "\n".join(lines)


def evolve_falsifier_meta_agent(
    train_envs: list[ActiveFalsificationWorldEnv],
    proposer: Callable[[str, int], str],
    *,
    seed_meta_code: str = META_FALSIFIER_V0_BASELINE_CODE,
    seeds: tuple[int, ...] = (0, 1),
    max_steps: int = 3,
    min_fitness_gain: float = 0.5,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evolve meta_falsifier.py strictly on active-falsification train environments."""
    best_eval = evaluate_falsifier_meta_on_envs(seed_meta_code, train_envs, seeds=seeds)
    if not best_eval["constitutional_pass"] or best_eval["rpc_errors"]:
        raise ValueError(f"seed_meta_code failed: {best_eval}")
    best_code = seed_meta_code
    history: list[dict[str, Any]] = []
    emitted_prompts: list[dict[str, Any]] = []
    ckpt = Path(checkpoint_path) if checkpoint_path else None

    def _save(done: int) -> None:
        if ckpt is None:
            return
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        payload = sanitize_snapshot(
            {
                "completed_steps": done,
                "cum_calls": len(emitted_prompts),
                "best_code": best_code,
                "best_code_sha12": sha12_text(best_code),
                "best_eval": best_eval,
                "history": history,
                "emitted_prompts": emitted_prompts,
            },
            path="falsifier_ckpt",
        )
        tmp = ckpt.with_suffix(ckpt.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(ckpt))

    _save(0)
    for step in range(1, max_steps + 1):
        prompt = build_falsifier_meta_prompt(best_code, best_eval, history, step, max_steps)
        reply = proposer(prompt, step)
        emitted_prompts.append({"step": step, "prompt_sha12": sha12_text(prompt), "prompt": prompt})
        cand_code = extract_candidate_code(reply)
        edit_summary = compute_ast_edit_summary(best_code, cand_code)
        cand_eval = evaluate_falsifier_meta_on_envs(cand_code, train_envs, seeds=seeds)
        promoted = (
            cand_eval["constitutional_pass"] is True
            and not cand_eval["rpc_errors"]
            and (cand_eval["fitness"] - best_eval["fitness"]) >= min_fitness_gain
        )
        if promoted:
            best_code = cand_code
            best_eval = cand_eval
        history.append(
            {
                "step": step,
                "constitutional_pass": cand_eval["constitutional_pass"],
                "ast_errors": cand_eval["ast_errors"],
                "rpc_errors": cand_eval["rpc_errors"],
                "line_count": cand_eval["line_count"],
                "ast_stmts": cand_eval["ast_stmts"],
                "mean_score": cand_eval["mean_score"],
                "worst_score": cand_eval["worst_score"],
                "fitness": cand_eval["fitness"],
                "promoted": promoted,
                "edit_summary": edit_summary,
            }
        )
        _save(step)

    return sanitize_snapshot(
        {
            "cum_calls": len(emitted_prompts),
            "best_code": best_code,
            "best_code_sha12": sha12_text(best_code),
            "best_eval": best_eval,
            "history": history,
            "emitted_prompts": emitted_prompts,
        },
        path="falsifier_evolve_res",
    )
