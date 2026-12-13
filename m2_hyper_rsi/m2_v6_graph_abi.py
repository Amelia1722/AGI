"""Phase M2-v6: Non-Prompt Execution-Graph & Verified Skill-Library Composition RSI ABI.

Completely eliminates prompt-wording wrapper drift (SPEC §1 Prohibited Drift #2):
- ALL arms share the EXACT SAME immutable, fixed 1st-order prompt template (`build_fixed_first_order_prompt`).
- The editable 2nd-order pure-stdlib module `meta_graph_v6.py` (<= 600 lines, Win32 Job Object
  isolated, zero domain vocabulary) controls ONLY executable non-prompt algorithmic computation:
    1. `init_episode(meta_cfg: dict) -> dict`
    2. `propose_pre_llm_candidates(state: dict, train_pairs: list, max_candidates: int) -> dict`
         -> {'state': dict, 'candidates': [{'code': str, 'source': str}, ...]}
    3. `propose_local_repairs(state: dict, train_pairs: list, archive: list[dict], max_candidates: int) -> dict`
         -> {'state': dict, 'candidates': [{'code': str, 'source': str}, ...]}
    4. `on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict`
         -> {'state': dict, 'selected_idx': int, 'reason': str}

Strict GEMINI.md Rule 6 Guarantees:
- Exact primitive compute budget mechanically asserted on EVERY task and EVERY arm:
    * `llm_calls_used <= budget_llm` (default 3)
    * `sandbox_evals_used <= budget_eval` (default 16)
    * Every executed candidate (pre-LLM library, LLM, or local repair) costs exactly 1 sandbox eval.
- Zero future/eval leakage: `eval_pairs` are NEVER passed to `meta_graph_v6.py` or the 1st-order LLM.
- Strong zero-handicap baseline `M_0_FAIR`: identical `budget_llm` LLM Reflexion calls + uses the
  remaining `budget_eval - budget_llm` sandbox evals for standard uniform generic AST local search.
"""
from __future__ import annotations

import ast
import ctypes
import json
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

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
from m2_hyper_rsi.m2_v5_synth_abi import (
    BANNED_SYNTH_DOMAIN_VOCAB,
    FirstOrderLLMProposer,
    eval_first_order_program,
)

GRAPH_V6_SAFE_IMPORTS = SAFE_STDLIB_IMPORTS | frozenset({"ast"})

REQUIRED_GRAPH_V6_ABI: dict[str, int] = {
    "init_episode": 1,
    "propose_pre_llm_candidates": 3,
    "propose_local_repairs": 4,
    "on_task_finished": 3,
}


def audit_graph_v6_ast(code: str) -> tuple[bool, list[str]]:
    """Strict constitutional AST audit for 2nd-order `meta_graph_v6.py` (<= 600 lines)."""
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

    for fname, req_argc in REQUIRED_GRAPH_V6_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function: {fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in GRAPH_V6_SAFE_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in GRAPH_V6_SAFE_IMPORTS:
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


def build_fixed_first_order_prompt(
    train_pairs: list[tuple[list[int], list[int]]],
    best_parent: dict[str, Any] | None,
) -> str:
    """IMMUTABLE host-owned 1st-order prompt identical across ALL arms (zero prompt-wrapper edits)."""
    pair_lines = "\n".join(
        f"Example {i + 1}: input={list(a)} -> output={list(b)}"
        for i, (a, b) in enumerate(train_pairs)
    )
    if best_parent is None:
        return (
            "Write a clean, general Python function `def transform(x: list[int]) -> list[int]:` "
            "that maps every input list of integers to its target output list.\n"
            "Do not hardcode input-output maps; infer the underlying rule.\n\n"
            f"Training examples:\n{pair_lines}\n\n"
            "Return ONLY a single ```python``` code block defining `transform(x)`."
        )

    fails = [tr for tr in (best_parent.get("traces") or []) if not tr.get("ok")]
    fail_lines: list[str] = []
    for tr in fails[:4]:
        if tr.get("error"):
            fail_lines.append(f"  input={tr['inp']} expected={tr['exp']} ERROR={tr['error']}")
        else:
            fail_lines.append(f"  input={tr['inp']} expected={tr['exp']} got={tr['got']}")
    if not fail_lines and best_parent.get("error"):
        fail_lines.append(f"  ERROR={best_parent['error']}")

    return (
        "Your previous `transform(x)` did not pass all training examples. Fix the logic so it generalizes.\n"
        f"Training examples:\n{pair_lines}\n\n"
        f"Previous attempt (train pass rate: {float(best_parent.get('train_pass_rate', 0.0)):.1f}%):\n"
        f"```python\n{best_parent.get('code', '')}```\n\n"
        "Observed failures:\n"
        + "\n".join(fail_lines)
        + "\n\nReturn ONLY a single corrected ```python``` code block defining `transform(x)`."
    )


# ---------------- Win32 Job Object Isolated 2nd-Order Worker ----------------

_META_GRAPH_V6_WORKER = r'''
import importlib.util
import json
import sys

def main() -> int:
    mod_path = sys.argv[1]
    spec = importlib.util.spec_from_file_location("meta_graph_v6", mod_path)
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
    for name in ("init_episode", "propose_pre_llm_candidates", "propose_local_repairs", "on_task_finished"):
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
            if op == "init_episode":
                res = fns["init_episode"](args["meta_cfg"])
            elif op == "propose_pre_llm_candidates":
                res = fns["propose_pre_llm_candidates"](args["state"], args["train_pairs"], args["max_candidates"])
            elif op == "propose_local_repairs":
                res = fns["propose_local_repairs"](
                    args["state"], args["train_pairs"], args["archive"], args["max_candidates"]
                )
            elif op == "on_task_finished":
                res = fns["on_task_finished"](args["state"], args["train_pairs"], args["archive"])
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


class MetaGraphV6JobSession:
    """Win32 Job Object OS-isolated RPC session for executing 2nd-order `meta_graph_v6.py`."""

    def __init__(
        self,
        meta_code: str,
        *,
        memory_mb: int = JOB_MEMORY_MB_DEFAULT,
        startup_timeout_sec: float = 5.0,
    ) -> None:
        ok, errs = audit_graph_v6_ast(meta_code)
        if not ok:
            raise MetaSandboxError(f"meta_graph_v6 failed AST audit: {errs}")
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
        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v6_graph_job_")
        tp = Path(self._tmpdir.name)
        worker = tp / "_worker.py"
        meta_file = tp / "meta_graph_v6.py"
        worker.write_text(_META_GRAPH_V6_WORKER, encoding="utf-8")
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

    def rpc(self, op: str, args: dict[str, Any], *, timeout_sec: float = 4.0) -> dict[str, Any]:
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


# ---------------- Strong Zero-Handicap Equal-Budget Baseline M_0_FAIR ----------------
# Uses full budget_llm Reflexion calls + uses remaining sandbox evals for standard generic
# 1-edit AST local mutations (compare_op / arith +/-1 / bool flip) around the best LLM draft.

META_GRAPH_V6_FAIR_BASELINE_CODE = r'''"""Strong Equal-Budget Baseline M_0_FAIR: Reflexion + Standard Generic AST Local Mutations (No Skill Library)."""
from __future__ import annotations

import ast
import copy


def init_episode(meta_cfg: dict) -> dict:
    return {"budget_llm": int(meta_cfg.get("budget_llm", 3)), "budget_eval": int(meta_cfg.get("budget_eval", 16))}


def propose_pre_llm_candidates(state: dict, train_pairs: list, max_candidates: int) -> dict:
    _ = train_pairs, max_candidates
    return {"state": dict(state), "candidates": []}


def _best_idx(archive: list[dict]) -> int:
    best_i = 0
    best_k = (-1, -1.0, -10**9)
    for i, it in enumerate(archive):
        ok = 1 if it.get("ast_ok") else 0
        pr = float(it.get("train_pass_rate", 0.0))
        stmts = int((it.get("ast_stats") or {}).get("ast_stmts", 999))
        k = (ok, pr, -stmts)
        if k > best_k:
            best_k = k
            best_i = i
    return best_i


def propose_local_repairs(state: dict, train_pairs: list, archive: list[dict], max_candidates: int) -> dict:
    _ = train_pairs
    if not archive or max_candidates <= 0:
        return {"state": dict(state), "candidates": []}
    bi = _best_idx(archive)
    parent = archive[bi]
    if not parent.get("ast_ok"):
        return {"state": dict(state), "candidates": []}
    code = str(parent.get("code", ""))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"state": dict(state), "candidates": []}

    seen = {str(it.get("code", "")).strip() for it in archive}
    cands: list[dict] = []

    def _emit(t_mod: ast.AST, tag: str) -> None:
        if len(cands) >= max_candidates:
            return
        try:
            ast.fix_missing_locations(t_mod)
            src = ast.unparse(t_mod) + "\n"
        except Exception:
            return
        if src.strip() not in seen:
            seen.add(src.strip())
            cands.append({"code": src, "source": tag})

    # Standard generic 1-edit AST boundary & operator mutations (< <-> <=, > <-> >=, == <-> !=, + <-> -, +/-1)
    swaps = {
        ast.Lt: ast.LtE,
        ast.LtE: ast.Lt,
        ast.Gt: ast.GtE,
        ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
    }
    cmps = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    for ci in range(len(cmps)):
        if len(cands) >= max_candidates:
            break
        for oi, op in enumerate(cmps[ci].ops):
            repl = swaps.get(type(op))
            if repl is not None:
                tc = copy.deepcopy(tree)
                cmps2 = [n for n in ast.walk(tc) if isinstance(n, ast.Compare)]
                cmps2[ci].ops[oi] = repl()
                _emit(tc, "m0_cmp_flip")

    bin_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add}
    bins = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps]
    for bi_idx in range(len(bins)):
        if len(cands) >= max_candidates:
            break
        tc = copy.deepcopy(tree)
        bins2 = [n for n in ast.walk(tc) if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps]
        bins2[bi_idx].op = bin_swaps[type(bins2[bi_idx].op)]()
        _emit(tc, "m0_binop_flip")

    # Small integer constant +/- 1 shifts (0..9)
    ints = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 9
    ]
    for ii in range(len(ints)):
        if len(cands) >= max_candidates:
            break
        for delta in (1, -1):
            new_v = int(ints[ii].value) + delta
            if new_v < 0:
                continue
            tc = copy.deepcopy(tree)
            ints2 = [
                n for n in ast.walk(tc)
                if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 9
            ]
            ints2[ii].value = new_v
            _emit(tc, "m0_const_shift")

    return {"state": dict(state), "candidates": cands[:max_candidates]}


def on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict:
    _ = train_pairs
    if not archive:
        return {"state": dict(state), "selected_idx": 0, "reason": "empty"}
    return {"state": dict(state), "selected_idx": _best_idx(archive), "reason": "m0_max_pass_min_stmts"}
'''


def _trace_elem_sim(entry: dict[str, Any]) -> float:
    traces = entry.get("traces") or []
    if not traces:
        return 0.0
    tot = 0.0
    for tr in traces:
        exp = tr.get("exp")
        got = tr.get("got")
        if isinstance(exp, list) and isinstance(got, list) and exp:
            if len(exp) == len(got):
                tot += sum(1 for a, b in zip(exp, got) if a == b) / float(len(exp))
            else:
                m = min(len(exp), len(got))
                if m > 0:
                    tot += 0.5 * (sum(1 for a, b in zip(exp[:m], got[:m]) if a == b) / float(max(len(exp), len(got))))
    return tot / float(len(traces))


def _select_best_parent_for_fixed_prompt(archive: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not archive:
        return None
    # Exclude 0%-pass pre-LLM library skills from Reflexion parents so failed cross-task
    # skills never displace the LLM's own task-specific draft.
    eligible = [
        it for it in archive
        if not str(it.get("source", "")).startswith("skill_lib") or float(it.get("train_pass_rate", 0.0)) > 0.0
    ]
    if not eligible:
        return None
    best = eligible[0]
    best_k = (-1, -1.0, -1.0, -10**9)
    for it in eligible:
        ok = 1 if it.get("ast_ok") else 0
        pr = float(it.get("train_pass_rate", 0.0))
        sim = round(_trace_elem_sim(it), 4) if ok else 0.0
        stmts = int((it.get("ast_stats") or {}).get("ast_stmts", 999))
        k = (ok, pr, sim, -stmts)
        if k > best_k:
            best_k = k
            best = it
    return best


def run_v6_task_stream(
    tasks: list[dict[str, Any]],
    meta_code: str,
    proposer_fn: FirstOrderLLMProposer,
    *,
    budget_llm: int = 3,
    budget_eval: int = 16,
    base_seed: int = 0,
    enable_skill_library: bool = True,
    enable_local_repairs: bool = True,
    rpc_timeout_sec: float = 4.0,
    prog_timeout_sec: float = 2.0,
    progress_label: str = "",
) -> dict[str, Any]:
    """Execute a causal task stream under STRICT equal primitive budgets (`budget_llm`, `budget_eval`).

    - ALL arms share the EXACT SAME fixed immutable 1st-order prompt (`build_fixed_first_order_prompt`).
    - `eval_pairs` are NEVER exposed to `meta_code` or `proposer_fn`.
    - If `enable_skill_library=False` (ablation), episode state is reset before every task.
    - If `enable_local_repairs=False` (ablation), `propose_local_repairs` is skipped.
    """
    ok_ast, errs = audit_graph_v6_ast(meta_code)
    if not ok_ast:
        raise ValueError(f"meta_code failed AST audit: {errs}")

    lines = len(meta_code.splitlines())
    stmts = count_ast_stmts(meta_code)
    mdl = 0.0
    if lines > 350:
        mdl += 3.0 * min(1.0, (lines - 350) / 250.0)
    if stmts > 260:
        mdl += 2.0 * min(1.0, (stmts - 260) / 200.0)
    mdl = round(mdl, 4)

    sess = MetaGraphV6JobSession(meta_code)
    per_task: list[dict[str, Any]] = []
    per_task_anon: dict[str, float] = {}
    total_llm_calls = 0
    total_sandbox_evals = 0
    total_solved_zero_llm = 0
    total_solved_by_repair = 0
    total_crashes = 0
    total_timeouts = 0
    total_rpc_errors = 0

    meta_cfg = {"budget_llm": int(budget_llm), "budget_eval": int(budget_eval), "n_tasks": len(tasks)}

    try:
        sess.start()
        r_init = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_episode failed: {r_init}")
        ep_state = sanitize_snapshot(r_init["result"], path="ep_state")

        for idx, task in enumerate(tasks):
            if not enable_skill_library:
                r_re = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
                if r_re.get("ok") and isinstance(r_re.get("result"), dict):
                    ep_state = sanitize_snapshot(r_re["result"], path="ep_state")

            train_pairs = [(list(a), list(b)) for a, b in task["train_pairs"]]
            eval_pairs = [(list(a), list(b)) for a, b in task["eval_pairs"]]
            train_json = [[a, b] for a, b in train_pairs]

            archive: list[dict[str, Any]] = []
            seen_codes: set[str] = set()
            llm_used = 0
            evals_used = 0
            solved_train = False
            solved_source = ""

            def _eval_and_append(code: str, source: str) -> bool:
                nonlocal evals_used, solved_train, solved_source
                if evals_used >= int(budget_eval):
                    return False
                ev = eval_first_order_program(code, train_pairs, timeout_sec=prog_timeout_sec)
                evals_used += 1
                seen_codes.add(code.strip())
                entry = {
                    "attempt_idx": len(archive),
                    "source": source,
                    "code": code,
                    "code_sha12": sha12_text(code),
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
                if ev["ast_ok"] and ev["total"] > 0 and ev["passed"] == ev["total"]:
                    solved_train = True
                    solved_source = source
                    return True
                return False

            # Phase 1: Pre-LLM verified skill-library candidates (0 LLM calls, charged strictly to budget_eval!)
            pre_cap = max(0, int(budget_eval) - int(budget_llm))
            if pre_cap > 0 and enable_skill_library:
                r_pre = sess.rpc(
                    "propose_pre_llm_candidates",
                    {"state": ep_state, "train_pairs": train_json, "max_candidates": pre_cap},
                    timeout_sec=rpc_timeout_sec,
                )
                if r_pre.get("ok") and isinstance(r_pre.get("result"), dict):
                    if isinstance(r_pre["result"].get("state"), dict):
                        ep_state = sanitize_snapshot(r_pre["result"]["state"], path="ep_state")
                    for cand in list(r_pre["result"].get("candidates") or [])[:pre_cap]:
                        c_code = str((cand or {}).get("code", ""))
                        if not c_code.strip() or c_code.strip() in seen_codes:
                            continue
                        if _eval_and_append(c_code, str(cand.get("source", "skill_lib"))):
                            break
                else:
                    total_rpc_errors += 1

            # Phase 2: Fixed-prompt 1st-order LLM synthesis interleaved with non-prompt local repairs
            for llm_step in range(int(budget_llm)):
                if solved_train or evals_used >= int(budget_eval):
                    break
                parent = _select_best_parent_for_fixed_prompt(archive) if llm_step > 0 else None
                prompt = build_fixed_first_order_prompt(train_pairs, parent)
                raw = proposer_fn(prompt, llm_step, int(base_seed) + idx * 1009 + llm_step * 97)
                llm_used += 1
                cand_code = extract_candidate_code(raw)
                if _eval_and_append(cand_code, f"llm_step_{llm_step}"):
                    break

                # Allocate a fair slice of remaining non-LLM sandbox evals for local repairs
                if enable_local_repairs and not solved_train:
                    llm_left = int(budget_llm) - llm_used
                    rem_evals = int(budget_eval) - evals_used - llm_left
                    slice_cap = max(0, rem_evals if llm_left == 0 else min(4, rem_evals))
                    if slice_cap > 0:
                        r_rep = sess.rpc(
                            "propose_local_repairs",
                            {
                                "state": ep_state,
                                "train_pairs": train_json,
                                "archive": archive,
                                "max_candidates": slice_cap,
                            },
                            timeout_sec=rpc_timeout_sec,
                        )
                        if r_rep.get("ok") and isinstance(r_rep.get("result"), dict):
                            if isinstance(r_rep["result"].get("state"), dict):
                                ep_state = sanitize_snapshot(r_rep["result"]["state"], path="ep_state")
                            for cand in list(r_rep["result"].get("candidates") or [])[:slice_cap]:
                                c_code = str((cand or {}).get("code", ""))
                                if not c_code.strip() or c_code.strip() in seen_codes:
                                    continue
                                if _eval_and_append(c_code, str(cand.get("source", "local_repair"))):
                                    break
                        else:
                            total_rpc_errors += 1

            # Phase 3: Final program selection & causal skill extraction (strictly from train_pairs!)
            selected_idx = 0
            sel_reason = "fallback_0"
            r_fin = sess.rpc(
                "on_task_finished",
                {"state": ep_state, "train_pairs": train_json, "archive": archive},
                timeout_sec=rpc_timeout_sec,
            )
            if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
                if isinstance(r_fin["result"].get("state"), dict):
                    ep_state = sanitize_snapshot(r_fin["result"]["state"], path="ep_state")
                ci = int(r_fin["result"].get("selected_idx", 0))
                if 0 <= ci < len(archive):
                    selected_idx = ci
                sel_reason = str(r_fin["result"].get("reason", ""))
            else:
                total_rpc_errors += 1

            # Mechanical Rule-6 primitive compute parity assertions
            assert llm_used <= int(budget_llm), f"LLM budget exceeded: {llm_used} > {budget_llm}"
            assert evals_used <= int(budget_eval), f"Sandbox eval budget exceeded: {evals_used} > {budget_eval}"

            sel_code = archive[selected_idx]["code"] if archive else ""
            sel_train_pr = float(archive[selected_idx]["train_pass_rate"]) if archive else 0.0
            sel_source = str(archive[selected_idx]["source"]) if archive else ""

            # External blind evaluation on held-out `eval_pairs`
            heldout = eval_first_order_program(sel_code, eval_pairs, timeout_sec=prog_timeout_sec)
            exact_ok = 100.0 if (heldout["total"] > 0 and heldout["passed"] == heldout["total"]) else 0.0

            total_llm_calls += llm_used
            total_sandbox_evals += evals_used
            total_crashes += int(heldout["crashes"])
            total_timeouts += 1 if heldout["timeout"] else 0
            if exact_ok >= 99.99 and llm_used == 0:
                total_solved_zero_llm += 1
            if exact_ok >= 99.99 and ("repair" in sel_source or "flip" in sel_source or "shift" in sel_source):
                total_solved_by_repair += 1

            per_task.append(
                {
                    "task_id": str(task["task_id"]),
                    "category": str(task.get("category", "")),
                    "eval_pass_rate": float(heldout["pass_rate"]),
                    "eval_exact_solve": exact_ok,
                    "selected_train_pass_rate": sel_train_pr,
                    "selected_source": sel_source,
                    "selected_reason": sel_reason,
                    "llm_calls_used": llm_used,
                    "sandbox_evals_used": evals_used,
                    "selected_code_sha12": sha12_text(sel_code),
                }
            )
            per_task_anon[f"t{idx:02d}"] = float(heldout["pass_rate"])

            if progress_label and ((idx + 1) % 6 == 0 or (idx + 1) == len(tasks)):
                cur_acc = sum(t["eval_pass_rate"] for t in per_task) / float(len(per_task))
                pv = getattr(proposer_fn, "peak_vram_mib", 0)
                lib_sz = len(ep_state.get("skills") or []) if isinstance(ep_state, dict) else 0
                print(
                    f"[{progress_label}] {idx + 1}/{len(tasks)} mean_eval={cur_acc:.2f}% "
                    f"llm={total_llm_calls} evals={total_sandbox_evals} zero_llm_hits={total_solved_zero_llm} "
                    f"lib={lib_sz} peak_vram={pv}MiB",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        sess.close()

    n = max(1, len(per_task))
    mean_eval_acc = sum(t["eval_pass_rate"] for t in per_task) / float(n)
    exact_solve_rate = sum(t["eval_exact_solve"] for t in per_task) / float(n)
    lib_final_size = len(ep_state.get("skills") or []) if isinstance(ep_state, dict) else 0

    return {
        "meta_sha12": sha12_text(meta_code),
        "line_count": lines,
        "ast_stmts": stmts,
        "mdl_penalty": mdl,
        "fitness": round(mean_eval_acc - mdl, 4),
        "mean_eval_acc": round(mean_eval_acc, 4),
        "exact_solve_rate": round(exact_solve_rate, 4),
        "total_llm_calls": total_llm_calls,
        "total_sandbox_evals": total_sandbox_evals,
        "budget_llm_per_task": int(budget_llm),
        "budget_eval_per_task": int(budget_eval),
        "solved_zero_llm_count": total_solved_zero_llm,
        "solved_by_repair_count": total_solved_by_repair,
        "final_skill_library_size": lib_final_size,
        "total_crashes": total_crashes,
        "total_timeouts": total_timeouts,
        "total_rpc_errors": total_rpc_errors,
        "per_task_anon": per_task_anon,
        "per_task": per_task,
    }


def build_v6_zero_hint_prompt(
    parent_code: str,
    parent_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    step: int,
    max_steps: int,
) -> str:
    """Strictly zero-hint outer prompt for non-prompt 2nd-order execution-graph evolution."""
    hist_lines = [
        f"  step={h.get('step')} promoted={h.get('promoted')} fitness={h.get('fitness', 0.0):.3f} "
        f"eval_acc={h.get('mean_eval_acc', 0.0):.2f} llm={h.get('total_llm_calls', 0)} "
        f"zero_llm={h.get('solved_zero_llm_count', 0)} lib={h.get('final_skill_library_size', 0)}"
        for h in history[-5:]
    ]
    anon = parent_metrics.get("per_task_anon") or {}
    weakest = ", ".join(f"{k}={v:.1f}" for k, v in sorted(anon.items(), key=lambda kv: float(kv[1]))[:6])
    return (
        f"Outer step {step}/{max_steps}: improve the 2nd-order non-prompt execution-graph module `meta_graph_v6.py`.\n"
        "Contract (pure stdlib, <= 600 lines, zero domain names, exact 4 functions):\n"
        "  - init_episode(meta_cfg: dict) -> dict\n"
        "  - propose_pre_llm_candidates(state: dict, train_pairs: list, max_candidates: int) -> dict\n"
        "  - propose_local_repairs(state: dict, train_pairs: list, archive: list[dict], max_candidates: int) -> dict\n"
        "  - on_task_finished(state: dict, train_pairs: list, archive: list[dict]) -> dict\n\n"
        "Note: The 1st-order LLM prompt is immutable in the host harness; all improvement must come from "
        "executable non-prompt search, repair, abstraction, and state reuse within the fixed primitive budgets.\n"
        "Current parent anonymous telemetry:\n"
        f"  fitness={parent_metrics.get('fitness', 0.0):.3f} | mean_eval_acc={parent_metrics.get('mean_eval_acc', 0.0):.2f}% | "
        f"exact_solve={parent_metrics.get('exact_solve_rate', 0.0):.2f}% | "
        f"total_llm={parent_metrics.get('total_llm_calls', 0)} | total_evals={parent_metrics.get('total_sandbox_evals', 0)} | "
        f"zero_llm_hits={parent_metrics.get('solved_zero_llm_count', 0)} | lib_size={parent_metrics.get('final_skill_library_size', 0)} | "
        f"lines={parent_metrics.get('line_count', 0)}\n"
        f"  weakest_anon_tasks: {weakest}\n\n"
        "Recent outer history:\n"
        + ("\n".join(hist_lines) if hist_lines else "  (none yet)")
        + f"\n\nCurrent parent source:\n```python\n{parent_code}```\n\n"
        "Return ONLY one complete ```python``` code block implementing the improved 2nd-order module."
    )
