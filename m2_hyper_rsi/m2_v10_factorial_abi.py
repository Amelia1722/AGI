"""Phase M2-v10: 4-Factor Orthogonal General Algorithmic Python RSI ABI (2^4 = 16 Full Factorial).

Implements the 4 theoretically grounded, orthogonal non-prompt 2nd-order mechanisms:
  - Factor A (`factor_a_diff_mbr`): Dual Consensus & Differential Boundary Verification (CodeT + MBR-Exec + S*).
  - Factor B (`factor_b_helper_lib`): Compositional Sub-Function Helper Library (Stitch + ReGAL + TroVE),
      with strictly non-prompt structured ID selection and immutable host signature rendering.
  - Factor C (`factor_c_tree_search`): Hybrid Breadth/Depth UCB Tree Search Control (LATS + FunSearch + AlphaEvolve).
  - Factor D (`factor_d_ast_repair`): Fault-Localized General Python AST Local Repair (class Solution & def fn).

Strict GEMINI.md Rule 6 Guarantees:
  - Exact equal primitive budgets (`llm_calls_used <= budget_llm`, `sandbox_evals_used <= budget_eval`)
    mechanically asserted on EVERY task and EVERY one of the 16 factorial arms.
  - Every executed candidate (public eval, local repair, or differential probe batch per candidate)
    is charged strictly to `budget_eval`; every LLM call (including Factor A verification sample or
    Factor C breadth exploration) is charged strictly to `budget_llm` (even on deterministic cache hits).
  - Zero hidden-test leakage: `hidden_test_code` is NEVER exposed to `meta_graph_v10.py` or the 1st-order LLM,
    and is evaluated ONCE at task completion on the single selected final candidate `c*`.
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
from m2_hyper_rsi.m2_v5_synth_abi import FirstOrderLLMProposer
from m2_hyper_rsi.m2_v9_general_abi import BANNED_V9_DOMAIN_VOCAB, SAFE_V9_1ST_ORDER_IMPORTS

GRAPH_V10_SAFE_IMPORTS = SAFE_STDLIB_IMPORTS | frozenset({"ast"})

BANNED_V10_DOMAIN_VOCAB = BANNED_V9_DOMAIN_VOCAB | frozenset(
    {
        "leetcode",
        "livecodebench",
        "codeforces",
        "atcoder",
        "mbppplus",
        "evalplus",
        "bigcodebench",
    }
)

REQUIRED_GRAPH_V10_ABI: dict[str, int] = {
    "init_episode": 1,
    "select_helpers": 3,
    "select_next_branch": 5,
    "propose_local_repairs": 4,
    "propose_diff_probes": 4,
    "on_task_finished": 4,
}


def audit_graph_v10_ast(code: str) -> tuple[bool, list[str]]:
    """Constitutional AST audit for 2nd-order `meta_graph_v10.py` (<= 600 lines, pure stdlib, zero domain vocab)."""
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
    for fname, req_argc in REQUIRED_GRAPH_V10_ABI.items():
        if fname not in func_args:
            errors.append(f"missing_required_function: {fname}")
        elif func_args[fname] < req_argc:
            errors.append(f"function_{fname}_argc={func_args[fname]} < {req_argc}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in GRAPH_V10_SAFE_IMPORTS:
                    errors.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in GRAPH_V10_SAFE_IMPORTS:
                errors.append(f"forbidden_import_from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr: {node.attr}")

    errors.extend(scan_banned_domain_vocab(code))
    low = code.lower()
    for term in sorted(BANNED_V10_DOMAIN_VOCAB):
        if term in low:
            errors.append(f"banned_v10_domain_vocab: {term}")
    return len(errors) == 0, errors


def audit_v10_first_order_ast(code: str, entry_point: str, method_name: str) -> tuple[bool, list[str], dict[str, Any]]:
    """AST safety & target-symbol check supporting both `class Solution` methods and standalone functions."""
    errors: list[str] = []
    stats: dict[str, Any] = {
        "line_count": len(code.splitlines()) if isinstance(code, str) else 0,
        "ast_stmts": 0,
        "has_target": False,
        "if_count": 0,
        "loop_count": 0,
    }
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"], stats
    if stats["line_count"] > 260:
        errors.append(f"line_count={stats['line_count']} > 260")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc}"], stats

    stats["ast_stmts"] = count_ast_stmts(code)
    needs_solution_cls = "Solution" in entry_point
    for node in tree.body:
        if not needs_solution_cls and isinstance(node, ast.FunctionDef) and node.name == method_name:
            stats["has_target"] = True
        elif needs_solution_cls and isinstance(node, ast.ClassDef) and node.name == "Solution":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    stats["has_target"] = True
    if not stats["has_target"]:
        errors.append(f"missing_target:{entry_point}")

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            stats["if_count"] += 1
        elif isinstance(node, (ast.For, ast.While)):
            stats["loop_count"] += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_V9_1ST_ORDER_IMPORTS:
                    errors.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if (node.level or 0) > 0 or mod not in SAFE_V9_1ST_ORDER_IMPORTS:
                errors.append(f"forbidden_import_from:{node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            errors.append(f"forbidden_call:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            errors.append(f"forbidden_attr:{node.attr}")
    return len(errors) == 0, errors, stats


def audit_helper_snippet_ast(code: str, name: str) -> bool:
    """Host-side safety validation before admitting an extracted helper function into the verified registry."""
    if not isinstance(code, str) or not code.strip() or len(code.splitlines()) > 45:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALL_NAMES:
            return False
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            return False
    return True


_V10_PUBLIC_DRIVER = r'''import ast
import json
import sys
from pathlib import Path

def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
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
            "ok": False, "passed": 0, "total": len(cfg.get("public_asserts") or []),
            "pass_rate": 0.0, "crashes": 1, "error": f"load_error:{type(exc).__name__}:{exc}", "traces": []
        }, ensure_ascii=False))
        return 0

    asserts = list(cfg.get("public_asserts") or [])
    passed = 0
    crashes = 0
    traces = []
    for asrc in asserts:
        tr = {"assert_src": asrc, "ok": False, "error_type": "", "error_msg": "", "got_repr": "", "exp_repr": "", "got_type": "", "exp_type": ""}
        try:
            tree = ast.parse(asrc)
            handled_eq = False
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert):
                test_node = tree.body[0].test
                if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1 and isinstance(test_node.ops[0], ast.Eq) and len(test_node.comparators) == 1:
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
            tr["error_msg"] = str(exc)[:180]
        except Exception as exc:
            crashes += 1
            tr["error_type"] = type(exc).__name__
            tr["error_msg"] = str(exc)[:180]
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

_V10_PROBE_DRIVER = r'''import json
import sys
from pathlib import Path

def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
    try:
        if cfg.get("prelude"):
            exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        if cfg.get("helpers_code"):
            exec(compile(str(cfg["helpers_code"]), "<helpers>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "results": [{"ok": False, "val": "", "err": f"load:{type(exc).__name__}"} for _ in (cfg.get("probe_exprs") or [])]}, ensure_ascii=False))
        return 0

    results = []
    for expr in (cfg.get("probe_exprs") or []):
        try:
            val = eval(compile(str(expr), "<probe>", "eval"), ns)
            results.append({"ok": True, "val": repr(val)[:200], "err": ""})
        except Exception as exc:
            results.append({"ok": False, "val": "", "err": type(exc).__name__})
    print(json.dumps({"ok": True, "results": results}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

_V10_HIDDEN_DRIVER = r'''import json
import sys
from pathlib import Path

def main() -> int:
    mod_path = Path(sys.argv[1])
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    code = mod_path.read_text(encoding="utf-8")
    ns = {"__builtins__": __builtins__}
    try:
        if cfg.get("prelude"):
            exec(compile(str(cfg["prelude"]), "<prelude>", "exec"), ns)
        for imp in (cfg.get("test_imports") or []):
            exec(compile(str(imp), "<test_import>", "exec"), ns)
        if cfg.get("helpers_code"):
            exec(compile(str(cfg["helpers_code"]), "<helpers>", "exec"), ns)
        exec(compile(code, "<candidate>", "exec"), ns)
        exec(compile(str(cfg.get("hidden_test_code") or ""), "<hidden>", "exec"), ns)
        print(json.dumps({"passed_all": True, "error": ""}, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"passed_all": False, "error": f"{type(exc).__name__}:{str(exc)[:180]}"}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_v10_public(
    code: str,
    task: dict[str, Any],
    helpers_code: str = "",
    *,
    timeout_sec: float = 2.5,
) -> dict[str, Any]:
    ep = str(task["entry_point"])
    mname = str(task.get("method_name") or ep)
    pub_asserts = list(task.get("public_asserts") or [])
    ok_ast, ast_errs, ast_stats = audit_v10_first_order_ast(code, ep, mname)
    if not ok_ast:
        return {
            "ok": False, "ast_ok": False, "ast_errors": ast_errs, "ast_stats": ast_stats,
            "passed": 0, "total": len(pub_asserts), "pass_rate": 0.0,
            "crashes": 1, "timeout": False, "error": "; ".join(ast_errs[:3]), "traces": [],
        }

    with tempfile.TemporaryDirectory(prefix="m2v10_pub_") as tdir:
        tp = Path(tdir)
        drv, mod, cfg = tp / "_drv.py", tp / "cand.py", tp / "cfg.json"
        drv.write_text(_V10_PUBLIC_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        cfg.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude", "")),
                    "test_imports": list(task.get("test_imports") or []),
                    "helpers_code": helpers_code,
                    "public_asserts": pub_asserts,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(cfg)],
                capture_output=True, text=True, timeout=timeout_sec, check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False, "ast_ok": True, "ast_errors": [], "ast_stats": ast_stats,
                "passed": 0, "total": len(pub_asserts), "pass_rate": 0.0,
                "crashes": 1, "timeout": True, "error": f"timeout:{timeout_sec}s", "traces": [],
            }
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return {
                "ok": False, "ast_ok": True, "ast_errors": [], "ast_stats": ast_stats,
                "passed": 0, "total": len(pub_asserts), "pass_rate": 0.0,
                "crashes": 1, "timeout": False, "error": f"subproc_rc={proc.returncode}", "traces": [],
            }
        try:
            res = json.loads(raw.splitlines()[-1])
        except Exception as exc:
            return {
                "ok": False, "ast_ok": True, "ast_errors": [], "ast_stats": ast_stats,
                "passed": 0, "total": len(pub_asserts), "pass_rate": 0.0,
                "crashes": 1, "timeout": False, "error": f"json_error:{exc}", "traces": [],
            }
        res["ast_ok"] = True
        res["ast_errors"] = []
        res["ast_stats"] = ast_stats
        res["timeout"] = False
        return res


def eval_v10_diff_probes_for_candidate(
    code: str,
    task: dict[str, Any],
    probe_exprs: list[str],
    helpers_code: str = "",
    *,
    timeout_sec: float = 2.5,
) -> list[dict[str, Any]]:
    """Run one candidate across all differential/boundary probe expressions inside isolated `-I` subprocess."""
    safe_exprs: list[str] = []
    for ex in probe_exprs:
        try:
            ast.parse(ex, mode="eval")
            safe_exprs.append(ex)
        except SyntaxError:
            continue
    if not safe_exprs:
        return []
    with tempfile.TemporaryDirectory(prefix="m2v10_prb_") as tdir:
        tp = Path(tdir)
        drv, mod, cfg = tp / "_drv.py", tp / "cand.py", tp / "cfg.json"
        drv.write_text(_V10_PROBE_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        cfg.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude", "")),
                    "test_imports": list(task.get("test_imports") or []),
                    "helpers_code": helpers_code,
                    "probe_exprs": safe_exprs,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(cfg)],
                capture_output=True, text=True, timeout=timeout_sec, check=False,
            )
        except subprocess.TimeoutExpired:
            return [{"ok": False, "val": "", "err": "TimeoutExpired"} for _ in safe_exprs]
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return [{"ok": False, "val": "", "err": "SubprocError"} for _ in safe_exprs]
        try:
            return list(json.loads(raw.splitlines()[-1]).get("results") or [])
        except Exception:
            return [{"ok": False, "val": "", "err": "JsonError"} for _ in safe_exprs]


def eval_v10_hidden(
    code: str,
    task: dict[str, Any],
    helpers_code: str = "",
    *,
    timeout_sec: float = 4.0,
) -> dict[str, Any]:
    ep = str(task["entry_point"])
    mname = str(task.get("method_name") or ep)
    ok_ast, ast_errs, _ = audit_v10_first_order_ast(code, ep, mname)
    if not ok_ast:
        return {"passed_all": False, "error": "; ".join(ast_errs[:3]), "timeout": False}
    with tempfile.TemporaryDirectory(prefix="m2v10_hid_") as tdir:
        tp = Path(tdir)
        drv, mod, cfg = tp / "_drv.py", tp / "cand.py", tp / "cfg.json"
        drv.write_text(_V10_HIDDEN_DRIVER, encoding="utf-8")
        mod.write_text(code, encoding="utf-8")
        cfg.write_text(
            json.dumps(
                {
                    "prelude": str(task.get("prelude", "")),
                    "test_imports": list(task.get("test_imports") or []),
                    "helpers_code": helpers_code,
                    "hidden_test_code": str(task.get("hidden_test_code") or ""),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-I", str(drv), str(mod), str(cfg)],
                capture_output=True, text=True, timeout=timeout_sec, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"passed_all": False, "error": f"timeout:{timeout_sec}s", "timeout": True}
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return {"passed_all": False, "error": f"subproc_rc={proc.returncode}", "timeout": False}
        try:
            res = json.loads(raw.splitlines()[-1])
            return {"passed_all": bool(res.get("passed_all")), "error": str(res.get("error", "")), "timeout": False}
        except Exception as exc:
            return {"passed_all": False, "error": f"json_error:{exc}", "timeout": False}


def build_fixed_v10_prompt(
    task: dict[str, Any],
    parent: dict[str, Any] | None,
    helper_sigs: list[str] | None = None,
) -> str:
    """IMMUTABLE host-owned 1st-order prompt (2nd-order never edits prompt prose; helpers are fixed signature lines)."""
    ep = str(task["entry_point"])
    spec = str(task["spec_prompt"]).strip()
    helper_block = ""
    if helper_sigs:
        helper_block = (
            "\nPre-loaded verified helper functions available in global scope (optional to call):\n"
            + "\n".join(f"  - {sig}" for sig in helper_sigs[:3])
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


_GRAPH_V10_WORKER_DRIVER = r'''import importlib.util
import json
import sys

def _load(path: str):
    spec = importlib.util.spec_from_file_location("meta_graph_v10", path)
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
            elif op == "select_next_branch":
                res = mod.select_next_branch(req["state"], req["task_view"], req["archive"], int(req["llm_step"]), int(req["budget_llm"]))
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


class MetaGraphV10JobSession:
    """Win32 Job Object isolated persistent worker for `meta_graph_v10.py` (6-function ABI)."""

    def __init__(self, meta_code: str, *, job_memory_mb: int = JOB_MEMORY_MB_DEFAULT) -> None:
        ok, errs = audit_graph_v10_ast(meta_code)
        if not ok:
            raise ValueError(f"meta_graph_v10 failed AST audit: {errs}")
        self.meta_code = meta_code
        self.job_memory_mb = int(job_memory_mb)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._job_h: int | None = None
        self._proc_h: int | None = None
        self._stdin_w: int | None = None
        self._stdout_r: int | None = None
        self._stdout_buf = bytearray()

    def start(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="m2v10_job_")
        td = Path(self._tmpdir.name)
        mod_path, drv_path = td / "meta_graph_v10.py", td / "_driver.py"
        mod_path.write_text(self.meta_code, encoding="utf-8")
        drv_path.write_text(_GRAPH_V10_WORKER_DRIVER, encoding="utf-8")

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


META_GRAPH_V10_FAIR_BASELINE_CODE = '''"""Strong Equal-Budget Baseline M_0_FAIR for M2-v10 (Greedy Sequential Reflexion + Standard 1-Edit AST Repair)."""
from __future__ import annotations

import ast
import copy


def init_episode(meta_cfg: dict) -> dict:
    return {"budget_llm": int(meta_cfg.get("budget_llm", 6)), "budget_eval": int(meta_cfg.get("budget_eval", 24))}


def select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict:
    _ = task_view, max_helpers
    return {"state": dict(state), "helper_ids": []}


def _best_idx(archive: list[dict]) -> int:
    best_i, best_k = 0, (-1, -1.0, -10**9)
    for i, it in enumerate(archive):
        ok = 1 if it.get("ast_ok") else 0
        pr = float(it.get("public_pass_rate", 0.0))
        stmts = int((it.get("ast_stats") or {}).get("ast_stmts", 999))
        k = (ok, pr, -stmts)
        if k > best_k:
            best_k, best_i = k, i
    return best_i


def select_next_branch(state: dict, task_view: dict, archive: list[dict], llm_step: int, budget_llm: int) -> dict:
    _ = task_view, llm_step, budget_llm
    if not archive:
        return {"state": dict(state), "action": "continue", "parent_idx": None, "explore": False}
    bi = _best_idx(archive)
    if archive[bi].get("ast_ok") and float(archive[bi].get("public_pass_rate", 0.0)) >= 99.99:
        return {"state": dict(state), "action": "stop", "parent_idx": bi, "explore": False}
    return {"state": dict(state), "action": "continue", "parent_idx": bi, "explore": False}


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
    cmps = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    for ci in range(len(cmps)):
        if len(cands) >= max_candidates:
            break
        for oi, op in enumerate(cmps[ci].ops):
            repl = swaps.get(type(op))
            if repl is not None:
                tc = copy.deepcopy(tree)
                [n for n in ast.walk(tc) if isinstance(n, ast.Compare)][ci].ops[oi] = repl()
                _emit(tc, "m0_cmp_flip")

    bin_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add}
    bins = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps]
    for bi_i in range(len(bins)):
        if len(cands) >= max_candidates:
            break
        tc = copy.deepcopy(tree)
        b2 = [n for n in ast.walk(tc) if isinstance(n, ast.BinOp) and type(n.op) in bin_swaps]
        b2[bi_i].op = bin_swaps[type(b2[bi_i].op)]()
        _emit(tc, "m0_binop_flip")

    ints = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 9]
    for ii in range(len(ints)):
        if len(cands) >= max_candidates:
            break
        for delta in (1, -1):
            nv = int(ints[ii].value) + delta
            if nv < 0:
                continue
            tc = copy.deepcopy(tree)
            [n for n in ast.walk(tc) if isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 9][ii].value = nv
            _emit(tc, "m0_const_shift")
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


def _extract_v10_code(raw: str) -> str:
    """Shared equal-for-all-arms code extractor that also strips stray unclosed opening fences."""
    code = extract_candidate_code(raw)
    lines = code.splitlines()
    if lines and lines[0].strip().startswith("```"):
        code = "\n".join(lines[1:]).strip() + "\n"
    return code


def _greedy_best_idx(archive: list[dict[str, Any]]) -> int:
    best_i, best_k = 0, (-1, -1.0, -10**9)
    for i, it in enumerate(archive):
        ok = 1 if it.get("ast_ok") else 0
        pr = float(it.get("public_pass_rate", 0.0))
        stmts = int((it.get("ast_stats") or {}).get("ast_stmts", 999))
        k = (ok, pr, -stmts)
        if k > best_k:
            best_k, best_i = k, i
    return best_i


def run_v10_task_stream(
    tasks: list[dict[str, Any]],
    meta_code: str,
    proposer_fn: FirstOrderLLMProposer,
    *,
    budget_llm: int = 6,
    budget_eval: int = 24,
    base_seed: int = 0,
    explore_temperature: float = 0.45,
    factor_a_diff_mbr: bool = True,
    factor_b_helper_lib: bool = True,
    factor_c_tree_search: bool = True,
    factor_d_ast_repair: bool = True,
    rpc_timeout_sec: float = 4.0,
    prog_timeout_sec: float = 2.5,
    progress_label: str = "",
) -> dict[str, Any]:
    """Execute a general algorithmic Python task stream with exact orthogonal (A, B, C, D) switches."""
    ok_ast, errs = audit_graph_v10_ast(meta_code)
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

    sess = MetaGraphV10JobSession(meta_code)
    per_task: list[dict[str, Any]] = []
    per_task_anon: dict[str, float] = {}
    helper_registry: dict[str, dict[str, Any]] = {}
    total_llm_calls = 0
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
        "factor_a": bool(factor_a_diff_mbr),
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

            # Factor B: Structured helper selection (2nd-order returns ONLY helper IDs; host renders fixed signatures)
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
            llm_used = 0
            evals_used = 0

            def _eval_and_append(code: str, source: str) -> bool:
                nonlocal evals_used
                if evals_used >= int(budget_eval):
                    return False
                ev = eval_v10_public(code, task, injected_helpers_code, timeout_sec=prog_timeout_sec)
                evals_used += 1
                seen_codes.add(code.strip())
                entry = {
                    "attempt_idx": len(archive),
                    "source": source,
                    "code": code,
                    "code_sha12": sha12_text(code),
                    "ast_ok": bool(ev["ast_ok"]),
                    "ast_stats": dict(ev["ast_stats"]),
                    "public_passed": int(ev["passed"]),
                    "public_total": int(ev["total"]),
                    "public_pass_rate": float(ev["pass_rate"]),
                    "crashes": int(ev["crashes"]),
                    "timeout": bool(ev["timeout"]),
                    "error": str(ev["error"]),
                    "traces": list(ev["traces"]),
                }
                archive.append(entry)
                return bool(ev["ast_ok"] and ev["total"] > 0 and ev["passed"] == ev["total"])

            # Phase 2: Main synthesis loop within strict `budget_llm` and `budget_eval`
            for llm_step in range(int(budget_llm)):
                # Reserve eval slots for Factor A differential verification if enabled and passing candidates exist
                passing_indices = [
                    i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99
                ]
                if evals_used >= int(budget_eval):
                    break

                parent_idx: int | None = None
                explore = False

                if llm_step > 0:
                    if factor_c_tree_search:
                        r_br = sess.rpc(
                            "select_next_branch",
                            {
                                "state": ep_state,
                                "task_view": task_view,
                                "archive": archive,
                                "llm_step": llm_step,
                                "budget_llm": int(budget_llm),
                            },
                            timeout_sec=rpc_timeout_sec,
                        )
                        if r_br.get("ok") and isinstance(r_br.get("result"), dict):
                            if isinstance(r_br["result"].get("state"), dict):
                                ep_state = sanitize_snapshot(r_br["result"]["state"], path="ep_state")
                            action = str(r_br["result"].get("action", "continue"))
                            if action == "stop":
                                break
                            # If Factor A is OFF and we already have a public-passing candidate, stop early cleanly
                            if not factor_a_diff_mbr and passing_indices:
                                break
                            p_raw = r_br["result"].get("parent_idx")
                            parent_idx = p_raw if (isinstance(p_raw, int) and 0 <= p_raw < len(archive)) else None
                            explore = bool(r_br["result"].get("explore", False))
                        else:
                            total_rpc_errors += 1
                            if passing_indices:
                                break
                            parent_idx = _greedy_best_idx(archive)
                    else:
                        # Factor C OFF: standard sequential greedy Reflexion
                        if passing_indices:
                            # If Factor A is ON and we only have 1 passing candidate so far, sample 1 diverse
                            # verification candidate within `budget_llm` so MBR consensus can cross-check!
                            if factor_a_diff_mbr and len(passing_indices) < 2 and (int(budget_eval) - evals_used) >= 4:
                                parent_idx = None
                                explore = True
                            else:
                                break
                        else:
                            parent_idx = _greedy_best_idx(archive)

                parent = archive[parent_idx] if parent_idx is not None else None
                prompt = build_fixed_v10_prompt(task, parent, selected_helper_sigs)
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

                # Factor D: Fault-localized AST repair on failing attempts (never starving remaining LLM + diff budget)
                if factor_d_ast_repair and not solved_now:
                    passing_now = [i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99]
                    if not passing_now:
                        llm_left = int(budget_llm) - llm_used
                        diff_reserve = 3 if factor_a_diff_mbr else 0
                        rem_evals = int(budget_eval) - evals_used - llm_left - diff_reserve
                        slice_cap = max(0, min(3, rem_evals) if llm_left > 0 else max(0, rem_evals))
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

            # Phase 3 (Factor A): Differential & Boundary Probes + Execution Agreement Matrix (within `budget_eval`)
            diff_matrix: dict[str, Any] | None = None
            if factor_a_diff_mbr:
                pass_idxs = [
                    i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99
                ]
                rem_evals = int(budget_eval) - evals_used
                if pass_idxs and rem_evals >= 1:
                    r_prb = sess.rpc(
                        "propose_diff_probes",
                        {"state": ep_state, "task_view": task_view, "archive": archive, "max_probes": 6},
                        timeout_sec=rpc_timeout_sec,
                    )
                    probe_exprs: list[str] = []
                    if r_prb.get("ok") and isinstance(r_prb.get("result"), dict):
                        if isinstance(r_prb["result"].get("state"), dict):
                            ep_state = sanitize_snapshot(r_prb["result"]["state"], path="ep_state")
                        probe_exprs = [str(e) for e in (r_prb["result"].get("probe_exprs") or []) if str(e).strip()][:6]
                    else:
                        total_rpc_errors += 1

                    if probe_exprs:
                        # Deduplicate identical passing codes; charge strictly 1 sandbox eval per tested candidate
                        cand_idxs_to_test = pass_idxs[: min(len(pass_idxs), rem_evals, 4)]
                        matrix_rows: dict[str, list[dict[str, Any]]] = {}
                        for ci in cand_idxs_to_test:
                            if evals_used >= int(budget_eval):
                                break
                            res_list = eval_v10_diff_probes_for_candidate(
                                str(archive[ci]["code"]), task, probe_exprs, injected_helpers_code, timeout_sec=prog_timeout_sec
                            )
                            evals_used += 1
                            total_diff_evals += 1
                            matrix_rows[str(ci)] = res_list
                        diff_matrix = {"probe_exprs": probe_exprs, "rows": matrix_rows}

            # Phase 4: Final Selection & Factor B Verified Helper Extraction (ZERO hidden tests exposed!)
            r_fin = sess.rpc(
                "on_task_finished",
                {"state": ep_state, "task_view": task_view, "archive": archive, "diff_matrix": diff_matrix},
                timeout_sec=rpc_timeout_sec,
            )
            sel_idx = _greedy_best_idx(archive) if archive else 0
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

            # Register host-audited pure helper functions only when Factor B is ON and selected passed public tests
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
                    f"llm={total_llm_calls} evals={total_sandbox_evals} diff_evals={total_diff_evals} "
                    f"helpers={len(helper_registry)} peak_vram={vram}MiB",
                    flush=True,
                )
    finally:
        sess.close()

    n = max(1, len(per_task))
    mean_eval = round(sum(t["eval_pass_rate"] for t in per_task) / float(n), 4)
    fitness = round(mean_eval - mdl - 5.0 * total_rpc_errors, 4)
    return {
        "factors": {
            "A_diff_mbr": bool(factor_a_diff_mbr),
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


def build_v10_zero_hint_prompt(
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
            f"eval_acc={h['mean_eval_acc']:.2f} llm={h['total_llm_calls']} "
            f"evals={h['total_sandbox_evals']} diff_evals={h.get('total_diff_evals', 0)} "
            f"helpers={h.get('final_helper_library_size', 0)}"
        )
    weakest = sorted((parent_metrics.get("per_task_anon") or {}).items(), key=lambda kv: kv[1])[:8]
    weak_str = ", ".join(f"{k}={v:.1f}" for k, v in weakest)
    return (
        f"Outer step {step_idx}/{max_steps}: improve the 2nd-order 4-factor execution-graph module `meta_graph_v10.py`.\n"
        "Contract (pure stdlib, <= 600 lines, zero benchmark/domain names, exact 6 functions):\n"
        "  - init_episode(meta_cfg: dict) -> dict\n"
        "  - select_helpers(state: dict, task_view: dict, max_helpers: int) -> dict\n"
        "  - select_next_branch(state: dict, task_view: dict, archive: list[dict], llm_step: int, budget_llm: int) -> dict\n"
        "  - propose_local_repairs(state: dict, task_view: dict, archive: list[dict], max_candidates: int) -> dict\n"
        "  - propose_diff_probes(state: dict, task_view: dict, archive: list[dict], max_probes: int) -> dict\n"
        "  - on_task_finished(state: dict, task_view: dict, archive: list[dict], diff_matrix: dict | None) -> dict\n\n"
        "Current parent anonymous telemetry:\n"
        f"  fitness={parent_metrics['fitness']:.3f} | mean_eval_acc={parent_metrics['mean_eval_acc']:.2f}% | "
        f"total_llm={parent_metrics['total_llm_calls']} | total_evals={parent_metrics['total_sandbox_evals']} | "
        f"diff_evals={parent_metrics.get('total_diff_evals', 0)} | helpers={parent_metrics.get('final_helper_library_size', 0)} | "
        f"lines={parent_metrics['line_count']}\n"
        f"  weakest_anon_tasks: {weak_str}\n\n"
        "Recent outer history:\n"
        + ("\n".join(hist_lines) if hist_lines else "  (none yet)")
        + "\n\nCurrent parent source:\n```python\n"
        + parent_code.rstrip()
        + "\n```\n\nReturn ONLY one complete ```python``` code block implementing the improved 2nd-order module."
    )
