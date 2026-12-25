"""Phase M2-v11: 4-Factor Orthogonal General Algorithmic Python RSI ABI (S*/CodeT Spec-TestGen + Multi-Island Clean UCB).

Upgrades all 4 orthogonal non-prompt 2nd-order mechanisms based on M2-v10 16-pattern factorial findings
and resolves all M2-v10 dual-axis auditor reservations:
  - Factor A' (`factor_a_spec_mbr`): Spec-Compliant 1st-order TEST_GEN + CodeT/S* Dual Consensus
      with canonical-AST deduplication and AST forbidden-name probe auditing (strictly charged to `budget_llm` & `budget_eval`).
  - Factor B' (`factor_b_helper_lib`): Prelude-Aware Compositional Pure Sub-Function Helper Registry
      with safe constant-closure lifting and structured ID selection.
  - Factor C' (`factor_c_tree_search`): Clean-Pool Multi-Island Breadth/Depth UCB Tree Search
      with stagnation detection and adaptive test-gen/discriminating-trace routing.
  - Factor D' (`factor_d_ast_repair`): Trace-Gated Surgical AST Repair (max 2 targeted candidates
      only on localized fault signals; never pollutes the LLM UCB pool).

Strict GEMINI.md Rule 6 Guarantees:
  - Exact equal primitive budgets (`llm_calls_used <= budget_llm`, `sandbox_evals_used <= budget_eval`)
    mechanically asserted on EVERY task and EVERY one of the 16 factorial arms.
  - Zero hidden compute: `TEST_GEN` consumes `llm_calls_used += 1` from the exact same `budget_llm`.
  - Zero 2nd-order prompt strings: `meta_graph_v11.py` returns ONLY structured decisions/IDs/indices.
  - Zero hidden-test leakage: `hidden_test_code` is NEVER exposed and runs ONCE on final candidate `c*`.
"""
from __future__ import annotations

import ast
import ctypes
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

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
from m2_hyper_rsi.m2_v5_synth_abi import FirstOrderLLMProposer
from m2_hyper_rsi.m2_v10_factorial_abi import (
    BANNED_V10_DOMAIN_VOCAB,
    _extract_v10_code,
    audit_helper_snippet_ast,
    audit_v10_first_order_ast,
    eval_v10_hidden,
    eval_v10_public,
)

GRAPH_V11_SAFE_IMPORTS = SAFE_STDLIB_IMPORTS | frozenset({"ast"})

REQUIRED_GRAPH_V11_ABI: dict[str, int] = {
    "init_episode": 1,
    "select_helpers": 3,
    "select_next_action": 6,
    "propose_local_repairs": 4,
    "propose_diff_probes": 4,
    "on_task_finished": 4,
}


def canon_ast_code(code: str) -> str:
    """Canonical AST representation for deduplicating syntactically identical candidates."""
    try:
        return ast.unparse(ast.parse(code)).strip()
    except SyntaxError:
        return code.strip()


def audit_graph_v11_ast(code: str) -> tuple[bool, list[str]]:
    """Constitutional AST audit for 2nd-order `meta_graph_v11.py` (<= 600 lines, pure stdlib, zero domain vocab)."""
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
    for fname, req_argc in REQUIRED_GRAPH_V11_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function: {fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in GRAPH_V11_SAFE_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in GRAPH_V11_SAFE_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    errors.extend(scan_banned_domain_vocab(code))
    low = code.lower()
    for term in sorted(BANNED_V10_DOMAIN_VOCAB):
        if term in low:
            errors.append(f"banned_v11_domain_vocab: {term}")
    return len(errors) == 0, errors


def audit_v11_probe_expr_ast(expr: str) -> bool:
    """Strict AST safety audit for any differential/generated probe call expression (fixes M2-v10 auditor reservation #3)."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 400:
        return False
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return False
    if not isinstance(tree.body, ast.Call):
        return False
    call = tree.body
    # Allow only `fn(...)` or `Solution().method(...)`
    fn = call.func
    valid_callee = isinstance(fn, ast.Name) or (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Call)
        and isinstance(fn.value.func, ast.Name)
        and fn.value.func.id == "Solution"
        and not fn.value.args
        and not fn.value.keywords
    )
    if not valid_callee:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Await, ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            return False
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            return False
    # Ensure all call arguments are pure literals (no arbitrary nested function execution inside args)
    for arg in list(call.args) + [kw.value for kw in call.keywords]:
        try:
            ast.literal_eval(arg)
        except Exception:
            return False
    return True


def parse_v11_gen_tests(raw: str, max_tests: int = 8, entry_point: str = "") -> list[dict[str, Any]]:
    """Parse 1st-order TEST_GEN output into strictly audited probe dicts `{call_expr, has_expected, expected_repr}`."""
    code = _extract_v10_code(raw)
    out: list[dict[str, Any]] = []
    seen_calls: set[str] = set()
    for line in code.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if entry_point and "candidate(" in s:
            s = s.replace("candidate(", f"{entry_point}(")
        if len(out) >= int(max_tests):
            break
        try:
            tree = ast.parse(s)
        except SyntaxError:
            continue
        if len(tree.body) != 1:
            continue
        stmt = tree.body[0]
        call_expr = ""
        has_exp = False
        exp_repr = ""
        if isinstance(stmt, ast.Assert):
            test = stmt.test
            if (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1
                and isinstance(test.left, ast.Call)
            ):
                call_expr = ast.unparse(test.left).strip()
                try:
                    exp_val = ast.literal_eval(test.comparators[0])
                    has_exp = True
                    exp_repr = repr(exp_val)[:200]
                except Exception:
                    has_exp = False
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call_expr = ast.unparse(stmt.value).strip()
        if not call_expr or call_expr in seen_calls:
            continue
        if not audit_v11_probe_expr_ast(call_expr):
            continue
        seen_calls.add(call_expr)
        out.append({"call_expr": call_expr, "has_expected": has_exp, "expected_repr": exp_repr})
    return out


_V11_GENTEST_DRIVER = r'''import json
import sys
from pathlib import Path

def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
    tests = list(cfg.get("gen_tests") or [])
    try:
        if cfg.get("prelude"):
            exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        if cfg.get("helpers_code"):
            exec(compile(str(cfg["helpers_code"]), "<helpers>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "results": [{"ok": False, "val": "", "matched_exp": False, "err": f"load:{type(exc).__name__}"} for _ in tests],
        }, ensure_ascii=False))
        return 0

    results = []
    for t in tests:
        expr = str(t.get("call_expr", ""))
        has_exp = bool(t.get("has_expected", False))
        exp_repr = str(t.get("expected_repr", ""))
        try:
            val = eval(compile(expr, "<gen_test>", "eval"), ns)
            val_r = repr(val)[:200]
            matched = bool(has_exp and val_r == exp_repr)
            results.append({"ok": True, "val": val_r, "matched_exp": matched, "err": ""})
        except Exception as exc:
            results.append({"ok": False, "val": "", "matched_exp": False, "err": f"{type(exc).__name__}:{str(exc)[:100]}"})
    print(json.dumps({"ok": True, "results": results}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_v11_gen_tests_for_candidate(
    code: str,
    task: dict[str, Any],
    gen_tests: list[dict[str, Any]],
    helpers_code: str = "",
    *,
    timeout_sec: float = 2.5,
) -> list[dict[str, Any]]:
    """Run strictly AST-audited generated/diff test calls on one candidate in an isolated `-I` subprocess (1 eval)."""
    safe_tests = [t for t in gen_tests if audit_v11_probe_expr_ast(str((t or {}).get("call_expr", "")))]
    if not safe_tests:
        return []
    ok_ast, _, _ = audit_v10_first_order_ast(code, str(task["entry_point"]), str(task.get("method_name") or task["entry_point"]))
    if not ok_ast:
        return [{"ok": False, "val": "", "matched_exp": False, "err": "ast_rejected"} for _ in safe_tests]

    with tempfile.TemporaryDirectory(prefix="m2v11_gt_") as td:
        p = Path(td)
        cand_path, drv_path, cfg_path = p / "cand.py", p / "driver.py", p / "cfg.json"
        cand_path.write_text(code, encoding="utf-8")
        drv_path.write_text(_V11_GENTEST_DRIVER, encoding="utf-8")
        cfg_path.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude") or ""),
                    "test_imports": list(task.get("test_imports") or []),
                    "helpers_code": helpers_code,
                    "gen_tests": safe_tests,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv_path), str(cand_path), str(cfg_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=td,
            )
        except subprocess.TimeoutExpired:
            return [{"ok": False, "val": "", "matched_exp": False, "err": "timeout"} for _ in safe_tests]
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return [{"ok": False, "val": "", "matched_exp": False, "err": "no_output"} for _ in safe_tests]
        try:
            data = json.loads(lines[-1])
            return list(data.get("results") or [])
        except Exception:
            return [{"ok": False, "val": "", "matched_exp": False, "err": "parse_error"} for _ in safe_tests]


def build_fixed_v11_solve_prompt(
    task: dict[str, Any],
    parent: dict[str, Any] | None,
    helper_signatures: list[str],
    extra_edge_failure: str = "",
) -> str:
    """Shared, IMMUTABLE 1st-order solve prompt (byte-identical to M2-v10 when `extra_edge_failure` is empty)."""
    ep = str(task["entry_point"])
    spec = str(task.get("spec_prompt") or task.get("prompt") or "").strip()
    helper_block = ""
    if helper_signatures:
        helper_block = (
            "\nPre-loaded verified helper functions available in global scope (optional to call):\n"
            + "\n".join(f"  - {s}" for s in helper_signatures[:3])
            + "\n"
        )

    if parent is None:
        return (
            f"{spec}\n"
            f"{helper_block}\n"
            f"Write an efficient, concise, self-contained Python implementation satisfying `{ep}`.\n"
            "Handle boundary and large-input cases cleanly. Omit docstrings, comments, and explanations.\n"
            "Return ONLY a single ```python``` code block."
        )

    fails = [tr for tr in (parent.get("traces") or []) if not tr.get("ok")]
    fail_lines: list[str] = []
    for tr in fails[:4]:
        et = tr.get("error_type") or "Fail"
        em = tr.get("error_msg") or ""
        fail_lines.append(f"  test: {tr.get('assert_src', '')} -> {et}: {em}")
    if extra_edge_failure:
        fail_lines.append(f"  {extra_edge_failure}")
    if not fail_lines and parent.get("error"):
        fail_lines.append(f"  error: {parent['error']}")

    return (
        f"Your previous implementation for `{ep}` failed public tests. Fix the algorithm so it handles all cases.\n\n"
        f"Specification:\n{spec}\n"
        f"{helper_block}\n"
        f"Previous attempt (public pass rate: {float(parent.get('public_pass_rate', 0.0)):.1f}%):\n"
        f"```python\n{parent.get('code', '')}```\n\n"
        "Observed failures:\n"
        + "\n".join(fail_lines)
        + "\n\nOmit docstrings, comments, and explanations. Return ONLY a single corrected ```python``` code block."
    )


def build_fixed_v11_testgen_prompt(task: dict[str, Any]) -> str:
    """Shared, IMMUTABLE 1st-order TEST_GEN prompt (Factor A'; strictly charged to `budget_llm`)."""
    spec = str(task.get("spec_prompt") or task.get("prompt") or "").strip()
    pub = "\n".join(list(task.get("public_asserts") or [])[:2])
    ep = str(task["entry_point"])
    return (
        f"Write 6 to 8 concise, diverse, constraint-valid edge-case Python assertions for `{ep}`.\n\n"
        f"Specification:\n{spec}\n\n"
        f"Example format:\n{pub}\n\n"
        "Rules:\n"
        "- Every assertion MUST strictly satisfy all input constraints in the specification (lengths, ranges, divisibility, uniqueness, valid indices).\n"
        "- Every line MUST have the exact form: `assert "
        + ep
        + "(...) == <literal>` using only simple Python literals (int, str, bool, list, tuple, None).\n"
        "- Keep input sizes small (<= 10 elements) so expected outputs are exact.\n"
        "- Focus on boundary sizes, duplicates, sorted/reversed order, and tricky edge cases.\n"
        "- Return ONLY a single ```python``` code block with `assert` lines, no comments or explanations."
    )


_GRAPH_V11_WORKER_DRIVER = r'''import importlib.util
import json
import sys

def _load(path: str):
    spec = importlib.util.spec_from_file_location("meta_graph_v11", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

def main() -> int:
    mod = _load(sys.argv[1])
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        op = req.get("op")
        if op == "shutdown":
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            return 0
        try:
            if op == "init_episode":
                res = mod.init_episode(req["meta_cfg"])
            elif op == "select_helpers":
                res = mod.select_helpers(req["state"], req["task_view"], int(req["max_helpers"]))
            elif op == "select_next_action":
                res = mod.select_next_action(
                    req["state"], req["task_view"], req["archive"], req["gen_tests"], int(req["llm_step"]), int(req["budget_llm"])
                )
            elif op == "propose_local_repairs":
                res = mod.propose_local_repairs(req["state"], req["task_view"], req["archive"], int(req["max_candidates"]))
            elif op == "propose_diff_probes":
                res = mod.propose_diff_probes(req["state"], req["task_view"], req["archive"], int(req["max_probes"]))
            elif op == "on_task_finished":
                res = mod.on_task_finished(req["state"], req["task_view"], req["archive"], req.get("diff_matrix"))
            else:
                raise ValueError(f"unknown op: {op}")
            sys.stdout.write(json.dumps({"ok": True, "result": res}, ensure_ascii=False) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


class MetaGraphV11JobSession:
    """Win32 Job Object isolated persistent worker for `meta_graph_v11.py` (6-function ABI)."""

    def __init__(self, meta_code: str, *, job_memory_mb: int = JOB_MEMORY_MB_DEFAULT) -> None:
        ok, errs = audit_graph_v11_ast(meta_code)
        if not ok:
            raise ValueError(f"meta_graph_v11 failed AST audit: {errs}")
        self.meta_code = meta_code
        self.job_memory_mb = int(job_memory_mb)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._job_h: int | None = None
        self._proc_h: int | None = None
        self._stdin_w: int | None = None
        self._stdout_r: int | None = None
        self._stdout_buf = bytearray()

    def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v11_job_")
        td = Path(self._tmpdir.name)
        mod_path, drv_path = td / "meta_graph_v11.py", td / "_driver.py"
        mod_path.write_text(self.meta_code, encoding="utf-8")
        drv_path.write_text(_GRAPH_V11_WORKER_DRIVER, encoding="utf-8")

        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = True
        stdin_r, stdin_w = ctypes.c_void_p(), ctypes.c_void_p()
        stdout_r, stdout_w = ctypes.c_void_p(), ctypes.c_void_p()
        if not kernel32.CreatePipe(ctypes.byref(stdin_r), ctypes.byref(stdin_w), ctypes.byref(sa), 0):
            raise MetaSandboxError("CreatePipe(stdin) failed")
        if not kernel32.CreatePipe(ctypes.byref(stdout_r), ctypes.byref(stdout_w), ctypes.byref(sa), 0):
            _close_handle(stdin_r.value)
            _close_handle(stdin_w.value)
            raise MetaSandboxError("CreatePipe(stdout) failed")
        kernel32.SetHandleInformation(stdin_w.value, HANDLE_FLAG_INHERIT, 0)
        kernel32.SetHandleInformation(stdout_r.value, HANDLE_FLAG_INHERIT, 0)

        job_h = kernel32.CreateJobObjectW(None, None)
        if not job_h:
            for h in (stdin_r.value, stdin_w.value, stdout_r.value, stdout_w.value):
                _close_handle(h)
            raise MetaSandboxError("CreateJobObjectW failed")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = self.job_memory_mb * 1024 * 1024
        if not kernel32.SetInformationJobObject(
            job_h, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            _close_handle(job_h)
            for h in (stdin_r.value, stdin_w.value, stdout_r.value, stdout_w.value):
                _close_handle(h)
            raise MetaSandboxError("SetInformationJobObject failed")

        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(STARTUPINFOW)
        si.dwFlags = STARTF_USESTDHANDLES
        si.hStdInput = stdin_r.value
        si.hStdOutput = stdout_w.value
        si.hStdError = stdout_w.value
        pi = PROCESS_INFORMATION()
        cmdline = f'"{sys.executable}" -B -X utf8 -I "{drv_path}" "{mod_path}"'
        ok = kernel32.CreateProcessW(
            None, cmdline, None, None, True, CREATE_SUSPENDED | CREATE_NO_WINDOW,
            None, str(td), ctypes.byref(si), ctypes.byref(pi),
        )
        _close_handle(stdin_r.value)
        _close_handle(stdout_w.value)
        if not ok:
            _close_handle(job_h)
            _close_handle(stdin_w.value)
            _close_handle(stdout_r.value)
            raise MetaSandboxError("CreateProcessW failed")
        if not kernel32.AssignProcessToJobObject(job_h, pi.hProcess):
            kernel32.TerminateProcess(pi.hProcess, 1)
            for h in (pi.hThread, pi.hProcess, job_h, stdin_w.value, stdout_r.value):
                _close_handle(h)
            raise MetaSandboxError("AssignProcessToJobObject failed")
        kernel32.ResumeThread(pi.hThread)
        _close_handle(pi.hThread)
        self._job_h, self._proc_h, self._stdin_w, self._stdout_r = job_h, pi.hProcess, stdin_w.value, stdout_r.value

    def rpc(self, op: str, payload: dict[str, Any], *, timeout_sec: float = 4.0) -> dict[str, Any]:
        if not self._stdin_w or not self._stdout_r:
            raise MetaSandboxError("Session not started")
        req = dict(payload)
        req["op"] = op
        _write_all(self._stdin_w, (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        res_box: dict[str, Any] = {}

        def _reader() -> None:
            try:
                while b"\n" not in self._stdout_buf:
                    chunk = ctypes.create_string_buffer(65536)
                    nread = ctypes.c_ulong(0)
                    ok = kernel32.ReadFile(self._stdout_r, chunk, 65536, ctypes.byref(nread), None)
                    if not ok or nread.value == 0:
                        res_box["err"] = "eof"
                        return
                    self._stdout_buf.extend(chunk.raw[: nread.value])
                nl = self._stdout_buf.index(b"\n")
                line = bytes(self._stdout_buf[:nl]).decode("utf-8", errors="replace")
                del self._stdout_buf[: nl + 1]
                res_box["line"] = line
            except Exception as exc:
                res_box["err"] = str(exc)

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout=timeout_sec)
        if th.is_alive():
            self.close()
            return {"ok": False, "error": f"rpc_timeout:{op}:{timeout_sec}s"}
        if "err" in res_box:
            return {"ok": False, "error": f"rpc_io:{res_box['err']}"}
        try:
            return json.loads(res_box["line"])
        except Exception as exc:
            return {"ok": False, "error": f"rpc_json:{exc}"}

    def close(self) -> None:
        if self._stdin_w:
            try:
                _write_all(self._stdin_w, b'{"op":"shutdown"}\n')
            except Exception:
                pass
        for attr in ("_stdin_w", "_stdout_r", "_proc_h", "_job_h"):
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


META_GRAPH_V11_FAIR_BASELINE_CODE = '''"""Strong Equal-Budget Baseline M_0_FAIR for M2-v11 (Greedy Sequential Reflexion + Standard 1-Edit AST Repair)."""
from __future__ import annotations

import ast
import copy


def init_episode(meta_cfg: dict) -> dict:
    return {"budget_llm": int(meta_cfg.get("budget_llm", 8)), "budget_eval": int(meta_cfg.get("budget_eval", 24))}


def select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict:
    _ = task_view, max_helpers
    return {"state": dict(state), "helper_ids": []}


def _best_idx(archive: list[dict]) -> int:
    best_i, best_k = 0, (-1, -1.0, -10**9)
    for i, it in enumerate(archive):
        k = (1 if it.get("ast_ok") else 0, float(it.get("public_pass_rate", 0.0)), -int((it.get("ast_stats") or {}).get("ast_stmts", 999)))
        if k > best_k:
            best_k, best_i = k, i
    return best_i


def select_next_action(state: dict, task_view: dict, archive: list[dict], gen_tests: list[dict], llm_step: int, budget_llm: int) -> dict:
    _ = task_view, gen_tests, llm_step, budget_llm
    if not archive:
        return {"state": dict(state), "action": "solve", "parent_idx": None, "explore": False, "edge_fail_idx": None}
    bi = _best_idx(archive)
    if archive[bi].get("ast_ok") and float(archive[bi].get("public_pass_rate", 0.0)) >= 99.99:
        return {"state": dict(state), "action": "stop", "parent_idx": bi, "explore": False, "edge_fail_idx": None}
    return {"state": dict(state), "action": "solve", "parent_idx": bi, "explore": False, "edge_fail_idx": None}


def propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict:
    _ = task_view
    if not archive or max_candidates <= 0:
        return {"state": dict(state), "candidates": []}
    bi = _best_idx(archive)
    parent = archive[bi]
    if not parent.get("ast_ok"):
        return {"state": dict(state), "candidates": []}
    try:
        tree = ast.parse(str(parent.get("code", "")))
    except SyntaxError:
        return {"state": dict(state), "candidates": []}
    seen = {str(it.get("code", "")).strip() for it in archive}
    cands: list[dict] = []

    def _emit(t_mod: ast.AST, tag: str) -> None:
        if len(cands) >= max_candidates:
            return
        try:
            ast.fix_missing_locations(t_mod)
            src = ast.unparse(t_mod) + "\\n"
        except Exception:
            return
        if src.strip() not in seen:
            seen.add(src.strip())
            cands.append({"code": src, "source": tag})

    swaps = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
    for ci, n in enumerate([x for x in ast.walk(tree) if isinstance(x, ast.Compare)]):
        for oi, op in enumerate(n.ops):
            if type(op) in swaps and len(cands) < max_candidates:
                tc = copy.deepcopy(tree)
                [x for x in ast.walk(tc) if isinstance(x, ast.Compare)][ci].ops[oi] = swaps[type(op)]()
                _emit(tc, "m0_cmp_flip")

    bin_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Div: ast.FloorDiv, ast.FloorDiv: ast.Div}
    for bi_i, _ in enumerate([x for x in ast.walk(tree) if isinstance(x, ast.BinOp) and type(x.op) in bin_swaps]):
        if len(cands) < max_candidates:
            tc = copy.deepcopy(tree)
            b2 = [x for x in ast.walk(tc) if isinstance(x, ast.BinOp) and type(x.op) in bin_swaps]
            b2[bi_i].op = bin_swaps[type(b2[bi_i].op)]()
            _emit(tc, "m0_binop_flip")
    return {"state": dict(state), "candidates": cands[:max_candidates]}


def propose_diff_probes(state: dict, task_view: dict, archive: list[dict], max_probes: int) -> dict:
    _ = task_view, archive, max_probes
    return {"state": dict(state), "probe_exprs": []}


def on_task_finished(state: dict, task_view: dict, archive: list[dict], diff_matrix: dict | None) -> dict:
    _ = task_view, diff_matrix
    if not archive:
        return {"state": dict(state), "selected_idx": 0, "reason": "empty", "extracted_helpers": []}
    return {"state": dict(state), "selected_idx": _best_idx(archive), "reason": "m0_max_pass", "extracted_helpers": []}
'''


def _greedy_best_idx_v11(archive: list[dict[str, Any]]) -> int:
    best_i, best_k = 0, (-1, -1.0, -10**9)
    for i, it in enumerate(archive):
        k = (1 if it.get("ast_ok") else 0, float(it.get("public_pass_rate", 0.0)), -int((it.get("ast_stats") or {}).get("ast_stmts", 999)))
        if k > best_k:
            best_k, best_i = k, i
    return best_i


def run_v11_task_stream(
    tasks: list[dict[str, Any]],
    meta_code: str,
    proposer_fn: FirstOrderLLMProposer,
    *,
    budget_llm: int = 8,
    budget_eval: int = 24,
    base_seed: int = 0,
    explore_temperature: float = 0.55,
    factor_a_spec_mbr: bool = True,
    factor_b_helper_lib: bool = True,
    factor_c_tree_search: bool = True,
    factor_d_ast_repair: bool = True,
    rpc_timeout_sec: float = 4.0,
    prog_timeout_sec: float = 2.5,
    progress_label: str = "",
) -> dict[str, Any]:
    """Execute a general algorithmic Python task stream with exact orthogonal (A', B', C', D') switches."""
    ok_ast, errs = audit_graph_v11_ast(meta_code)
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

    sess = MetaGraphV11JobSession(meta_code)
    per_task: list[dict[str, Any]] = []
    per_task_anon: dict[str, float] = {}
    helper_registry: dict[str, dict[str, Any]] = {}
    total_llm_calls = 0
    total_testgen_calls = 0
    total_sandbox_evals = 0
    total_diff_evals = 0
    total_helper_injections = 0
    total_solved_by_repair = 0
    total_crashes = 0
    total_timeouts = 0
    total_rpc_errors = 0

    meta_cfg = {
        "budget_llm": int(budget_llm),
        "budget_eval": int(budget_eval),
        "n_tasks": len(tasks),
        "factor_a": bool(factor_a_spec_mbr),
        "factor_b": bool(factor_b_helper_lib),
        "factor_c": bool(factor_c_tree_search),
        "factor_d": bool(factor_d_ast_repair),
    }

    try:
        sess.start()
        r_init = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_episode failed: {r_init}")
        ep_state = sanitize_snapshot(r_init["result"], path="ep_state")

        for idx, task in enumerate(tasks):
            if not factor_b_helper_lib:
                helper_registry.clear()
                r_re = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
                if r_re.get("ok") and isinstance(r_re.get("result"), dict):
                    ep_state = sanitize_snapshot(r_re["result"], path="ep_state")

            ep = str(task["entry_point"])
            pub_asserts = list(task.get("public_asserts") or [])
            task_view = {
                "entry_point": ep,
                "method_name": str(task.get("method_name") or ep),
                "public_asserts": pub_asserts,
                "n_public": len(pub_asserts),
                "available_helpers": [
                    {"id": hid, "name": h["name"], "signature": h["signature"], "hits": h["hits"]}
                    for hid, h in helper_registry.items()
                ],
            }

            # Factor B': Structured helper selection (2nd-order returns ONLY helper IDs)
            selected_helper_sigs: list[str] = []
            injected_helpers_code = ""
            if factor_b_helper_lib and helper_registry:
                r_h = sess.rpc(
                    "select_helpers",
                    {"state": ep_state, "task_view": task_view, "max_helpers": 3},
                    timeout_sec=rpc_timeout_sec,
                )
                if r_h.get("ok") and isinstance(r_h.get("result"), dict):
                    if isinstance(r_h["result"].get("state"), dict):
                        ep_state = sanitize_snapshot(r_h["result"]["state"], path="ep_state")
                    chosen_ids = [str(x) for x in (r_h["result"].get("helper_ids") or []) if str(x) in helper_registry][:3]
                    if chosen_ids:
                        total_helper_injections += 1
                        selected_helper_sigs = [helper_registry[hid]["signature"] for hid in chosen_ids]
                        injected_helpers_code = "\n\n".join(helper_registry[hid]["code"] for hid in chosen_ids) + "\n"
                else:
                    total_rpc_errors += 1

            archive: list[dict[str, Any]] = []
            seen_codes: set[str] = set()
            gen_tests: list[dict[str, Any]] = []
            # Cache gen_test evaluations by canonical AST to eliminate duplicate compute & duplicate voting
            canon_gt_cache: dict[str, list[dict[str, Any]]] = {}
            llm_used = 0
            evals_used = 0
            testgen_used = 0

            def _eval_and_append(code: str, source: str) -> bool:
                nonlocal evals_used
                if evals_used >= int(budget_eval):
                    return False
                ev = eval_v10_public(code, task, injected_helpers_code, timeout_sec=prog_timeout_sec)
                evals_used += 1
                seen_codes.add(code.strip())
                c_ast = canon_ast_code(code) if ev["ast_ok"] else ""
                entry: dict[str, Any] = {
                    "attempt_idx": len(archive),
                    "source": source,
                    "code": code,
                    "code_sha12": sha12_text(code),
                    "canon_sha12": sha12_text(c_ast) if c_ast else "",
                    "ast_ok": bool(ev["ast_ok"]),
                    "ast_stats": dict(ev["ast_stats"]),
                    "public_passed": int(ev["passed"]),
                    "public_total": int(ev["total"]),
                    "public_pass_rate": float(ev["pass_rate"]),
                    "crashes": int(ev["crashes"]),
                    "timeout": bool(ev["timeout"]),
                    "error": str(ev["error"]),
                    "traces": list(ev["traces"]),
                    "gen_test_results": None,
                }
                archive.append(entry)
                return bool(ev["ast_ok"] and ev["total"] > 0 and ev["passed"] == ev["total"])

            def _sync_gen_tests_for_passing(max_new_evals: int = 4) -> None:
                nonlocal evals_used, total_diff_evals
                if not factor_a_spec_mbr or not gen_tests:
                    return
                evaluated_now = 0
                for it in archive:
                    if not (it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99):
                        continue
                    csha = str(it.get("canon_sha12") or it["code_sha12"])
                    if csha in canon_gt_cache:
                        it["gen_test_results"] = canon_gt_cache[csha]
                        continue
                    if evaluated_now >= max_new_evals or evals_used >= int(budget_eval):
                        continue
                    res_list = eval_v11_gen_tests_for_candidate(
                        str(it["code"]), task, gen_tests, injected_helpers_code, timeout_sec=prog_timeout_sec
                    )
                    evals_used += 1
                    total_diff_evals += 1
                    evaluated_now += 1
                    canon_gt_cache[csha] = res_list
                    it["gen_test_results"] = res_list

            # Main synthesis loop within strict `budget_llm` and `budget_eval`
            for llm_step in range(int(budget_llm)):
                if llm_used >= int(budget_llm) or evals_used >= int(budget_eval):
                    break
                passing_indices = [
                    i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99
                ]

                action = "solve"
                parent_idx: int | None = None
                explore = False
                edge_fail_idx: int | None = None

                if llm_step > 0:
                    if factor_c_tree_search:
                        r_act = sess.rpc(
                            "select_next_action",
                            {
                                "state": ep_state,
                                "task_view": task_view,
                                "archive": archive,
                                "gen_tests": gen_tests,
                                "llm_step": llm_step,
                                "budget_llm": int(budget_llm),
                            },
                            timeout_sec=rpc_timeout_sec,
                        )
                        if r_act.get("ok") and isinstance(r_act.get("result"), dict):
                            if isinstance(r_act["result"].get("state"), dict):
                                ep_state = sanitize_snapshot(r_act["result"]["state"], path="ep_state")
                            action = str(r_act["result"].get("action", "solve"))
                            if action == "stop":
                                break
                            if action == "gen_tests" and (not factor_a_spec_mbr or len(gen_tests) > 0):
                                action = "solve"
                            if not factor_a_spec_mbr and passing_indices:
                                break
                            p_raw = r_act["result"].get("parent_idx")
                            parent_idx = p_raw if (isinstance(p_raw, int) and 0 <= p_raw < len(archive)) else None
                            explore = bool(r_act["result"].get("explore", False))
                            ef_raw = r_act["result"].get("edge_fail_idx")
                            edge_fail_idx = ef_raw if (isinstance(ef_raw, int) and 0 <= ef_raw < len(gen_tests)) else None
                        else:
                            total_rpc_errors += 1
                            if passing_indices:
                                break
                            parent_idx = _greedy_best_idx_v11(archive)
                    else:
                        # Factor C' OFF: standard greedy sequential Reflexion
                        if passing_indices:
                            # If Factor A' is ON, run 1 TEST_GEN + 1 diverse verification sample within `budget_llm`
                            if factor_a_spec_mbr and not gen_tests and (int(budget_llm) - llm_used) >= 2 and (int(budget_eval) - evals_used) >= 4:
                                action = "gen_tests"
                            elif factor_a_spec_mbr and len(passing_indices) < 2 and (int(budget_eval) - evals_used) >= 3:
                                action = "solve"
                                parent_idx = None
                                explore = True
                            else:
                                break
                        else:
                            parent_idx = _greedy_best_idx_v11(archive)

                if action == "gen_tests" and factor_a_spec_mbr and not gen_tests:
                    tg_prompt = build_fixed_v11_testgen_prompt(task)
                    seed = int(base_seed) + idx * 1009 + llm_step * 97 + 777
                    raw_tg = proposer_fn(tg_prompt, llm_step, seed)
                    llm_used += 1
                    testgen_used += 1
                    total_testgen_calls += 1
                    gen_tests = parse_v11_gen_tests(raw_tg, max_tests=8, entry_point=ep)
                    _sync_gen_tests_for_passing(max_new_evals=3)
                    continue

                parent = archive[parent_idx] if parent_idx is not None else None
                extra_edge_failure = ""
                if (
                    factor_a_spec_mbr
                    and parent is not None
                    and edge_fail_idx is not None
                    and 0 <= edge_fail_idx < len(gen_tests)
                    and isinstance(parent.get("gen_test_results"), list)
                    and edge_fail_idx < len(parent["gen_test_results"])
                ):
                    gt_item = gen_tests[edge_fail_idx]
                    gt_res = parent["gen_test_results"][edge_fail_idx]
                    if not gt_res.get("ok"):
                        extra_edge_failure = f"- Edge input `{gt_item['call_expr']}` crashed with `{gt_res.get('err', 'Error')}`"
                    elif gt_item.get("has_expected") and not gt_res.get("matched_exp"):
                        extra_edge_failure = (
                            f"- Edge check `{gt_item['call_expr']}` returned `{gt_res.get('val', '')}` "
                            f"(expected `{gt_item.get('expected_repr', '')}`)"
                        )

                prompt = build_fixed_v11_solve_prompt(task, parent, selected_helper_sigs, extra_edge_failure)
                seed = int(base_seed) + idx * 1009 + llm_step * 97
                if explore or (llm_step > 0 and parent is None):
                    try:
                        raw = proposer_fn(prompt, llm_step, seed, temperature_override=explore_temperature)  # type: ignore[call-arg]
                    except TypeError:
                        raw = proposer_fn(prompt, llm_step, seed)
                else:
                    raw = proposer_fn(prompt, llm_step, seed)
                llm_used += 1
                cand_code = _extract_v10_code(raw)
                solved_now = _eval_and_append(cand_code, f"llm_step_{llm_step}")
                if solved_now and factor_a_spec_mbr and gen_tests:
                    _sync_gen_tests_for_passing(max_new_evals=1)

                # Factor D': Trace-gated surgical AST repair (never starves remaining LLM + diff eval budget)
                if factor_d_ast_repair and not solved_now:
                    passing_now = [i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99]
                    if not passing_now:
                        llm_left = int(budget_llm) - llm_used
                        diff_reserve = 3 if factor_a_spec_mbr else 0
                        rem_evals = int(budget_eval) - evals_used - llm_left - diff_reserve
                        slice_cap = max(0, min(2, rem_evals))
                        if slice_cap > 0:
                            r_rep = sess.rpc(
                                "propose_local_repairs",
                                {
                                    "state": ep_state,
                                    "task_view": task_view,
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

            # Phase 3 (Factor A'): Build canonical-AST-deduplicated CodeT/S* diff_matrix within `budget_eval`
            diff_matrix: dict[str, Any] | None = None
            if factor_a_spec_mbr:
                pass_idxs = [
                    i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99
                ]
                # Fallback to 2nd-order diff probes ONLY if TEST_GEN did not produce tests
                if pass_idxs and not gen_tests and (int(budget_eval) - evals_used) >= 1:
                    r_prb = sess.rpc(
                        "propose_diff_probes",
                        {"state": ep_state, "task_view": task_view, "archive": archive, "max_probes": 6},
                        timeout_sec=rpc_timeout_sec,
                    )
                    if r_prb.get("ok") and isinstance(r_prb.get("result"), dict):
                        if isinstance(r_prb["result"].get("state"), dict):
                            ep_state = sanitize_snapshot(r_prb["result"]["state"], path="ep_state")
                        for pe in list(r_prb["result"].get("probe_exprs") or [])[:6]:
                            if audit_v11_probe_expr_ast(str(pe)):
                                gen_tests.append({"call_expr": str(pe), "has_expected": False, "expected_repr": ""})
                    else:
                        total_rpc_errors += 1

                if pass_idxs and gen_tests:
                    _sync_gen_tests_for_passing(max_new_evals=4)
                    # Canonical-AST deduplication (fixes M2-v10 auditor reservation #2)
                    unique_rows: dict[str, list[dict[str, Any]]] = {}
                    multiplicity: dict[str, int] = {}
                    seen_canon_to_rep: dict[str, str] = {}
                    for ci in pass_idxs:
                        csha = str(archive[ci].get("canon_sha12") or archive[ci]["code_sha12"])
                        if csha in seen_canon_to_rep:
                            rep_k = seen_canon_to_rep[csha]
                            multiplicity[rep_k] = multiplicity.get(rep_k, 1) + 1
                            continue
                        gt_r = archive[ci].get("gen_test_results")
                        if isinstance(gt_r, list) and gt_r:
                            rep_k = str(ci)
                            seen_canon_to_rep[csha] = rep_k
                            unique_rows[rep_k] = gt_r
                            multiplicity[rep_k] = 1
                    if unique_rows:
                        diff_matrix = {
                            "gen_tests": gen_tests,
                            "rows": unique_rows,
                            "multiplicity": multiplicity,
                        }

            # Phase 4: Final selection & Factor B' verified helper extraction (ZERO hidden tests exposed!)
            r_fin = sess.rpc(
                "on_task_finished",
                {"state": ep_state, "task_view": task_view, "archive": archive, "diff_matrix": diff_matrix},
                timeout_sec=rpc_timeout_sec,
            )
            sel_idx = _greedy_best_idx_v11(archive) if archive else 0
            sel_reason = "fallback"
            extracted_helpers: list[dict[str, Any]] = []
            if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
                if isinstance(r_fin["result"].get("state"), dict):
                    ep_state = sanitize_snapshot(r_fin["result"]["state"], path="ep_state")
                si = r_fin["result"].get("selected_idx", sel_idx)
                if isinstance(si, int) and 0 <= si < len(archive):
                    sel_idx = si
                sel_reason = str(r_fin["result"].get("reason", ""))[:80]
                if factor_b_helper_lib and isinstance(r_fin["result"].get("extracted_helpers"), list):
                    extracted_helpers = list(r_fin["result"]["extracted_helpers"])
            else:
                total_rpc_errors += 1

            if factor_b_helper_lib and archive and archive[sel_idx].get("ast_ok") and float(archive[sel_idx].get("public_pass_rate", 0.0)) >= 99.99:
                for h in extracted_helpers[:2]:
                    if not isinstance(h, dict):
                        continue
                    h_name = str(h.get("name", "")).strip()
                    h_sig = str(h.get("signature", "")).strip()
                    h_code = str(h.get("code", "")).strip()
                    if h_name and h_sig and audit_helper_snippet_ast(h_code, h_name):
                        hid = f"h_{sha12_text(h_code)[:6]}"
                        if hid in helper_registry:
                            helper_registry[hid]["hits"] += 1
                        elif len(helper_registry) < 16:
                            helper_registry[hid] = {"name": h_name, "signature": h_sig, "code": h_code, "hits": 1}

            assert llm_used <= int(budget_llm), f"LLM budget exceeded: {llm_used} > {budget_llm}"
            assert evals_used <= int(budget_eval), f"Eval budget exceeded: {evals_used} > {budget_eval}"
            total_llm_calls += llm_used
            total_sandbox_evals += evals_used

            if archive:
                chosen = archive[sel_idx]
                h_ev = eval_v10_hidden(str(chosen["code"]), task, injected_helpers_code, timeout_sec=4.0)
                hidden_ok = bool(h_ev["passed_all"])
                eval_pr = 100.0 if hidden_ok else 0.0
                if chosen.get("timeout") or h_ev.get("timeout"):
                    total_timeouts += 1
                total_crashes += int(chosen.get("crashes", 0))
                if hidden_ok and str(chosen.get("source", "")).startswith("rep_"):
                    total_solved_by_repair += 1
            else:
                chosen = {"code_sha12": "", "public_pass_rate": 0.0, "source": "none"}
                hidden_ok = False
                eval_pr = 0.0
                h_ev = {"passed_all": False, "error": "empty_archive", "timeout": False}

            per_task.append(
                {
                    "task_id": str(task["task_id"]),
                    "domain": str(task.get("domain", "")),
                    "difficulty": str(task.get("difficulty", "")),
                    "llm_calls_used": llm_used,
                    "testgen_calls_used": testgen_used,
                    "n_gen_tests": len(gen_tests),
                    "sandbox_evals_used": evals_used,
                    "selected_source": str(chosen.get("source", "")),
                    "selected_reason": sel_reason,
                    "selected_public_pass_rate": float(chosen.get("public_pass_rate", 0.0)),
                    "eval_pass_rate": eval_pr,
                    "eval_exact_solve": hidden_ok,
                    "hidden_error": str(h_ev.get("error", ""))[:140],
                }
            )
            per_task_anon[f"t{idx:02d}"] = eval_pr
            if progress_label and ((idx + 1) % 6 == 0 or (idx + 1) == len(tasks)):
                so_far = sum(t["eval_pass_rate"] for t in per_task) / float(len(per_task))
                vram = getattr(proposer_fn, "peak_vram_mib", 0)
                print(
                    f"[{progress_label}] {idx + 1}/{len(tasks)} hidden_pass={so_far:.2f}% "
                    f"llm={total_llm_calls}(tg={total_testgen_calls}) evals={total_sandbox_evals} "
                    f"diff={total_diff_evals} helpers={len(helper_registry)}(inj={total_helper_injections}) "
                    f"peak_vram={vram}MiB",
                    flush=True,
                )
    finally:
        sess.close()

    n = max(1, len(per_task))
    mean_eval = round(sum(t["eval_pass_rate"] for t in per_task) / float(n), 4)
    fitness = round(mean_eval - mdl - 5.0 * total_rpc_errors, 4)
    return {
        "factors": {
            "A_spec_mbr": bool(factor_a_spec_mbr),
            "B_helper_lib": bool(factor_b_helper_lib),
            "C_tree_search": bool(factor_c_tree_search),
            "D_ast_repair": bool(factor_d_ast_repair),
        },
        "n_tasks": len(per_task),
        "budget_llm_per_task": int(budget_llm),
        "budget_eval_per_task": int(budget_eval),
        "mean_eval_acc": mean_eval,
        "fitness": fitness,
        "mdl_penalty": mdl,
        "line_count": lines,
        "ast_stmts": stmts,
        "total_llm_calls": total_llm_calls,
        "total_testgen_calls": total_testgen_calls,
        "total_sandbox_evals": total_sandbox_evals,
        "total_diff_evals": total_diff_evals,
        "total_helper_injections": total_helper_injections,
        "solved_by_repair_count": total_solved_by_repair,
        "total_crashes": total_crashes,
        "total_timeouts": total_timeouts,
        "total_rpc_errors": total_rpc_errors,
        "final_helper_library_size": len(helper_registry),
        "per_task_anon": per_task_anon,
        "per_task": per_task,
    }


def build_v11_zero_hint_prompt(
    parent_code: str,
    parent_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    step_idx: int,
    max_steps: int,
) -> str:
    """Strictly domain-agnostic, zero-hint outer prompt exposing ONLY anonymous telemetry."""
    hist_lines = []
    for h in history[-5:]:
        hist_lines.append(
            f"  step={h['step']} promoted={h['promoted']} fitness={h['fitness']:.3f} "
            f"eval_acc={h['mean_eval_acc']:.2f} llm={h['total_llm_calls']}(tg={h.get('total_testgen_calls', 0)}) "
            f"evals={h['total_sandbox_evals']} diff={h.get('total_diff_evals', 0)} "
            f"helpers={h.get('final_helper_library_size', 0)}(inj={h.get('total_helper_injections', 0)})"
        )
    weakest = sorted((parent_metrics.get("per_task_anon") or {}).items(), key=lambda kv: kv[1])[:8]
    weak_str = ", ".join(f"{k}={v:.1f}" for k, v in weakest)
    return (
        f"Outer step {step_idx}/{max_steps}: improve the 2nd-order 4-factor execution-graph module `meta_graph_v11.py`.\n"
        "Contract (pure stdlib, <= 600 lines, zero benchmark/domain names, exact 6 functions):\n"
        "  - init_episode(meta_cfg: dict) -> dict\n"
        "  - select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict\n"
        "  - select_next_action(state: dict, task_view: dict, archive: list[dict], gen_tests: list[dict], llm_step: int, budget_llm: int) -> dict\n"
        "  - propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict\n"
        "  - propose_diff_probes(state: dict, task_view: dict, archive: list[dict], max_probes: int) -> dict\n"
        "  - on_task_finished(state: dict, task_view: dict, archive: list[dict], diff_matrix: dict | None) -> dict\n\n"
        "Current parent anonymous telemetry:\n"
        f"  fitness={parent_metrics['fitness']:.3f} | mean_eval_acc={parent_metrics['mean_eval_acc']:.2f}% | "
        f"total_llm={parent_metrics['total_llm_calls']}(tg={parent_metrics.get('total_testgen_calls', 0)}) | "
        f"total_evals={parent_metrics['total_sandbox_evals']} | diff_evals={parent_metrics.get('total_diff_evals', 0)} | "
        f"helpers={parent_metrics.get('final_helper_library_size', 0)}(inj={parent_metrics.get('total_helper_injections', 0)}) | "
        f"lines={parent_metrics['line_count']}\n"
        f"  weakest_anon_tasks: {weak_str}\n\n"
        "Recent outer history:\n"
        + ("\n".join(hist_lines) if hist_lines else "  (none yet)")
        + "\n\nCurrent parent source:\n```python\n"
        + parent_code.rstrip()
        + "\n```\n\nReturn ONLY one complete ```python``` code block implementing the improved 2nd-order module."
    )
