"""Phase M2-v2: Executable 0-API Meta-Search ABI, Win32 Isolation & Runner.

Cleanroom standard-library-only module with zero domain-specific vocabulary.
Replaces prompt-only meta-evolution with true executable 2nd-order search:
- Mandatory 4-function MetaSearch ABI (<= 600 lines, pure stdlib, zero domain vocab):
    1. init_state(domain_meta, budget) -> dict
    2. propose_step(state, archive, history, budget_left) -> dict
    3. update_state(state, parent_eval, cand_eval, step_info, archive) -> dict
    4. select_final(archive, history, state) -> dict
- Enforces Win32 Job Object isolation (1024 MiB, ActiveProcessLimit=1, -B -X utf8 -I)
  with persistent single-worker JSON-Lines IPC for fast 100-300 step 0-API runs.
- Deterministic RNG seeding guarantees 100% reproducible, zero-bias G-M2-3 duels.
"""
from __future__ import annotations

import abc
import ast
import copy
import ctypes
from ctypes import wintypes
import json
import math
import random
import tempfile
import threading
from pathlib import Path
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot, validate_eval_report
from m2_hyper_rsi.m2_sandbox import (
    BANNED_DOMAIN_VOCAB_PATTERNS,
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

REQUIRED_SEARCH_ABI: dict[str, int] = {
    "init_state": 2,
    "propose_step": 4,
    "update_state": 5,
    "select_final": 3,
}


def audit_search_meta_ast(code: str) -> tuple[bool, list[str]]:
    """Strict constitutional AST audit for executable M2-v2 meta_agent.py (<= 600 lines)."""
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

    for fname, req_argc in REQUIRED_SEARCH_ABI.items():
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

    vocab_hits = scan_banned_domain_vocab(code)
    for label in vocab_hits:
        errors.append(f"banned_domain_vocab: {label}")

    return len(errors) == 0, errors


_SEARCH_WORKER_SCRIPT = r'''
import importlib.util
import json
import sys

def main() -> int:
    meta_path = sys.argv[1]
    spec = importlib.util.spec_from_file_location("meta_search_mod", meta_path)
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
    for name in ("init_state", "propose_step", "update_state", "select_final"):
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
            if op == "init_state":
                res = fns["init_state"](args["domain_meta"], args["budget"])
            elif op == "propose_step":
                res = fns["propose_step"](args["state"], args["archive"], args["history"], args["budget_left"])
            elif op == "update_state":
                res = fns["update_state"](
                    args["state"],
                    args["parent_eval"],
                    args["cand_eval"],
                    args["step_info"],
                    args["archive"],
                )
            elif op == "select_final":
                res = fns["select_final"](args["archive"], args["history"], args["state"])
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


class MetaSearchJobSession:
    """Win32 Job Object isolated persistent worker for executable M2-v2 meta_agent."""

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

    def __enter__(self) -> "MetaSearchJobSession":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        ok_ast, ast_errs = audit_search_meta_ast(self.meta_code)
        if not ok_ast:
            raise MetaSandboxError(f"Search AST audit failed: {ast_errs}")

        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v2_search_job_")
        tdir = Path(self._tmpdir.name)
        worker_path = tdir / "_m2v2_worker.py"
        meta_path = tdir / "meta_agent.py"
        worker_path.write_text(_SEARCH_WORKER_SCRIPT, encoding="utf-8")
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

        import sys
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

        self._h_proc = pi.hProcess
        self._h_thread = pi.hThread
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
            raise MetaSandboxError(f"Search worker failed to start: {err_msg}")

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

    def rpc(self, op: str, args: dict[str, Any], timeout_sec: float = 2.0) -> dict[str, Any]:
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
                exited_cleanly = kernel32.WaitForSingleObject(h_proc, 500) == 0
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


class SearchDomainAdapter(abc.ABC):
    """Domain-neutral 0-API search adapter for executable M2-v2 meta-agents."""

    @abc.abstractmethod
    def domain_meta(self) -> dict[str, Any]:
        """Return anonymous domain metadata: n_tasks, operator_ids, supports_crossover."""

    @abc.abstractmethod
    def initial_candidate(self) -> dict[str, Any]:
        """Return the deterministic initial candidate state (JSON-safe dict)."""

    @abc.abstractmethod
    def evaluate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Evaluate candidate on the search split and return an eval_report dict."""

    @abc.abstractmethod
    def apply_operator(self, candidate: dict[str, Any], op_id: str, rng: random.Random) -> dict[str, Any]:
        """Apply an anonymous mutation operator op_id to candidate."""

    @abc.abstractmethod
    def crossover(self, cand_a: dict[str, Any], cand_b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        """Combine two parent candidates into a child candidate."""

    def evaluate_validation(self, candidate: dict[str, Any]) -> dict[str, Any] | None:
        """Optional unseen validation evaluation called ONLY once on the selected final candidate."""
        return None

    def consume_extra_eval_cost(self) -> int:
        """Return and reset any hidden internal objective evaluations consumed since last check.

        Strict fairness contract: all operators SHOULD cost 0 extra evaluations so every
        meta-step costs strictly 1 objective evaluation. Any adapter that performs internal
        probes MUST report them here so run_meta_search charges them against eval_budget.
        """
        return 0


# ---------------- Baseline M_0: Standard Greedy Hill-Climbing ----------------

META_SEARCH_V0_GREEDY_CODE = r'''"""Baseline M_0: Standard greedy hill-climbing with uniform round-robin operators."""
from __future__ import annotations


def init_state(domain_meta: dict, budget: int) -> dict:
    ops = list(domain_meta.get("operator_ids") or ["op_0"])
    return {"ops": ops, "step": 0}


def propose_step(state: dict, archive: list[dict], history: list[dict], budget_left: int) -> dict:
    ops = state.get("ops") or ["op_0"]
    step = int(state.get("step") or 0)
    best = max(archive, key=lambda item: float((item.get("eval") or {}).get("score", -1e9)))
    op_id = ops[step % len(ops)]
    return {"action": "mutate", "parent_id": str(best.get("id", "c0")), "op_id": str(op_id)}


def update_state(
    state: dict,
    parent_eval: dict,
    cand_eval: dict,
    step_info: dict,
    archive: list[dict],
) -> dict:
    new_state = dict(state)
    new_state["step"] = int(state.get("step") or 0) + 1
    p_score = float(parent_eval.get("score", -1e9))
    c_score = float(cand_eval.get("score", -1e9))
    improved = c_score > p_score + 1e-9
    return {
        "state": new_state,
        "keep_in_archive": improved,
        "is_stepping_stone": False,
        "promote_champion": improved,
    }


def select_final(archive: list[dict], history: list[dict], state: dict) -> dict:
    best = max(archive, key=lambda item: float((item.get("eval") or {}).get("score", -1e9)))
    return {"candidate_id": str(best.get("id", "c0"))}
'''


def _find_archive_entry(archive: list[dict[str, Any]], cid: str, fallback_id: str) -> dict[str, Any]:
    for item in archive:
        if item["id"] == cid:
            return item
    for item in archive:
        if item["id"] == fallback_id:
            return item
    return archive[0]


def run_meta_search(
    adapter: SearchDomainAdapter,
    meta_code: str,
    *,
    budget: int = 120,
    eval_budget: int | None = None,
    seed: int = 0,
    max_archive_size: int = 24,
    rpc_timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Execute a 100% deterministic, 0-API inner search loop driven by meta_code.

    Enforces exact objective-evaluation accounting: every candidate evaluation plus any
    adapter-reported extra evaluations are counted toward total_objective_evals and
    capped by eval_budget (defaults to budget + 1 when equal-cost, i.e., 1 initial + budget).
    """
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("budget must be int >= 1")
    effective_eval_budget = (budget + 1) if eval_budget is None else int(eval_budget)
    if effective_eval_budget < 2:
        raise ValueError("eval_budget must be >= 2")
    rng = random.Random(seed)
    dmeta = sanitize_snapshot(adapter.domain_meta(), path="domain_meta")
    valid_ops = list(dmeta.get("operator_ids") or [])
    if not valid_ops:
        raise ValueError("domain_meta.operator_ids must be non-empty")

    adapter.consume_extra_eval_cost()
    init_cand = sanitize_snapshot(adapter.initial_candidate(), path="initial_candidate")
    init_eval = validate_eval_report(adapter.evaluate(copy.deepcopy(init_cand)))
    total_obj_evals = 1 + max(0, int(adapter.consume_extra_eval_cost()))
    steps_executed = 0

    archive_full: list[dict[str, Any]] = [
        {
            "id": "c0",
            "candidate": init_cand,
            "eval": init_eval,
            "is_stepping_stone": False,
            "step": 0,
        }
    ]
    champion_id = "c0"
    history: list[dict[str, Any]] = []
    rpc_errors: list[str] = []

    def _archive_view() -> list[dict[str, Any]]:
        return [
            {
                "id": item["id"],
                "eval": item["eval"],
                "is_stepping_stone": item["is_stepping_stone"],
                "step": item["step"],
            }
            for item in archive_full
        ]

    with MetaSearchJobSession(meta_code, startup_timeout_sec=5.0) as sess:
        r_init = sess.rpc("init_state", {"domain_meta": dmeta, "budget": budget}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_state failed: {r_init}")
        try:
            meta_state: dict[str, Any] = sanitize_snapshot(r_init["result"], path="meta_state")
        except ValueError as exc:
            raise MetaSandboxError(f"init_state invalid payload: {exc}") from exc

        for step in range(1, budget + 1):
            if total_obj_evals >= effective_eval_budget:
                break
            budget_left = min(budget - step + 1, effective_eval_budget - total_obj_evals)
            a_view = _archive_view()
            r_prop = sess.rpc(
                "propose_step",
                {
                    "state": meta_state,
                    "archive": a_view,
                    "history": history[-40:],
                    "budget_left": budget_left,
                },
                timeout_sec=rpc_timeout_sec,
            )
            if not r_prop.get("ok") or not isinstance(r_prop.get("result"), dict):
                rpc_errors.append(f"step{step}_propose:{r_prop.get('error')}")
                break
            prop = r_prop["result"]
            action = str(prop.get("action", "mutate"))
            parent_entry = _find_archive_entry(archive_full, str(prop.get("parent_id", champion_id)), champion_id)
            parent_eval = parent_entry["eval"]

            if action == "crossover" and dmeta.get("supports_crossover") and len(archive_full) >= 2:
                partner_entry = _find_archive_entry(
                    archive_full,
                    str(prop.get("partner_id", champion_id)),
                    archive_full[-1]["id"],
                )
                cand_obj = adapter.crossover(
                    copy.deepcopy(parent_entry["candidate"]),
                    copy.deepcopy(partner_entry["candidate"]),
                    rng,
                )
                op_used = "crossover"
                partner_id = partner_entry["id"]
            else:
                op_req = str(prop.get("op_id", valid_ops[0]))
                op_used = op_req if op_req in valid_ops else valid_ops[0]
                cand_obj = adapter.apply_operator(copy.deepcopy(parent_entry["candidate"]), op_used, rng)
                partner_id = ""

            cand_clean = sanitize_snapshot(cand_obj, path="candidate")
            cand_eval = validate_eval_report(adapter.evaluate(copy.deepcopy(cand_clean)))
            step_eval_cost = 1 + max(0, int(adapter.consume_extra_eval_cost()))
            total_obj_evals += step_eval_cost
            steps_executed += 1
            hard_safe = cand_eval["crash_count"] == 0 and cand_eval["timeout_count"] == 0
            delta = float(cand_eval["score"] - parent_eval["score"])
            step_info = {
                "step": step,
                "action": "crossover" if op_used == "crossover" else "mutate",
                "op_id": op_used,
                "parent_id": parent_entry["id"],
                "partner_id": partner_id,
                "score_delta": delta,
                "hard_safe": hard_safe,
            }

            r_upd = sess.rpc(
                "update_state",
                {
                    "state": meta_state,
                    "parent_eval": parent_eval,
                    "cand_eval": cand_eval,
                    "step_info": step_info,
                    "archive": a_view,
                },
                timeout_sec=rpc_timeout_sec,
            )
            if not r_upd.get("ok") or not isinstance(r_upd.get("result"), dict):
                rpc_errors.append(f"step{step}_update:{r_upd.get('error')}")
                break
            upd = r_upd["result"]
            if isinstance(upd.get("state"), dict):
                try:
                    meta_state = sanitize_snapshot(upd["state"], path="meta_state")
                except ValueError as exc:
                    rpc_errors.append(f"step{step}_invalid_state:{exc}")
                    break

            keep = hard_safe and bool(upd.get("keep_in_archive", False))
            is_stone = hard_safe and bool(upd.get("is_stepping_stone", False))
            promote = hard_safe and bool(upd.get("promote_champion", False))

            cid = f"c{step}"
            if keep or is_stone or promote:
                archive_full.append(
                    {
                        "id": cid,
                        "candidate": cand_clean,
                        "eval": cand_eval,
                        "is_stepping_stone": is_stone and not promote,
                        "step": step,
                    }
                )
                if promote:
                    champion_id = cid
                # Bound archive size while always keeping c0, current champion, and top/diverse stones
                if len(archive_full) > max_archive_size:
                    champ_item = _find_archive_entry(archive_full, champion_id, champion_id)
                    pinned = [archive_full[0]] if champion_id == "c0" else [archive_full[0], champ_item]
                    pinned_ids = {p["id"] for p in pinned}
                    others = [x for x in archive_full if x["id"] not in pinned_ids]
                    others.sort(key=lambda x: (x["eval"]["score"], x["step"]), reverse=True)
                    keep_others = others[: max(0, max_archive_size - len(pinned))]
                    archive_full = pinned + keep_others

            per_task_deltas = {
                k: float(cand_eval["per_task_scores"][k] - parent_eval["per_task_scores"][k])
                for k in sorted(set(parent_eval["per_task_scores"]) & set(cand_eval["per_task_scores"]))
            }
            history.append(
                {
                    "step": step,
                    "candidate_id": cid,
                    "parent_id": parent_entry["id"],
                    "partner_id": partner_id,
                    "op_id": op_used,
                    "parent_score": parent_eval["score"],
                    "cand_score": cand_eval["score"],
                    "score_delta": delta,
                    "per_task_deltas": per_task_deltas,
                    "promoted": promote,
                    "archived": keep or is_stone or promote,
                    "is_stepping_stone": is_stone and not promote,
                }
            )

        r_fin = sess.rpc(
            "select_final",
            {"archive": _archive_view(), "history": history[-40:], "state": meta_state},
            timeout_sec=rpc_timeout_sec,
        )
        final_id = champion_id
        if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
            final_id = str(r_fin["result"].get("candidate_id", champion_id))
        else:
            rpc_errors.append(f"select_final:{r_fin.get('error')}")

    final_entry = _find_archive_entry(archive_full, final_id, champion_id)
    val_eval = adapter.evaluate_validation(copy.deepcopy(final_entry["candidate"]))
    val_clean = validate_eval_report(val_eval) if val_eval is not None else None

    return sanitize_snapshot(
        {
            "meta_sha12": sha12_text(meta_code),
            "meta_lines": len(meta_code.splitlines()),
            "meta_stmts": count_ast_stmts(meta_code),
            "budget": budget,
            "eval_budget": effective_eval_budget,
            "steps_executed": steps_executed,
            "total_objective_evals": total_obj_evals,
            "seed": seed,
            "initial_score": init_eval["score"],
            "final_candidate_id": final_entry["id"],
            "final_candidate": final_entry["candidate"],
            "final_train_score": final_entry["eval"]["score"],
            "final_train_eval": final_entry["eval"],
            "final_val_score": val_clean["score"] if val_clean is not None else None,
            "final_val_eval": val_clean,
            "archive_size": len(archive_full),
            "promotions": sum(1 for h in history if h["promoted"]),
            "stones_archived": sum(1 for h in history if h["is_stepping_stone"]),
            "rpc_errors": rpc_errors,
            "history_tail": history[-15:],
        },
        path="meta_search_result",
    )
