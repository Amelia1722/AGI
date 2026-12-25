"""Phase M2-v12: Stress-Timed S*/CodeT TEST_GEN + Progress-Aware Multi-Island Clean UCB (2^4 = 16 Full Factorial).

Minimal, strictly domain-agnostic upgrade over M2-v11 targeting the exact 2 verified failure pathways:
  1. Per-probe wall-time telemetry (`elapsed_ms`, `is_slow`, `timed_out`) + constraint-valid medium-scale
     stress calls inside the fixed immutable 1st-order `TEST_GEN` prompt (strictly charged to `budget_llm`
     and `budget_eval`), enabling Factor A' to detect and repair/filter hidden-test TLE candidates before
     final selection.
  2. Preserves exact 6-function Win32 Job Object 2nd-order ABI (`meta_graph_v11`/`v12`), byte-identical
     1st-order solve prompt (matching M2-v10/v11), canonical-AST deduplication, strict probe AST auditing,
     and strict equal primitive budgets (`budget_llm=8, budget_eval=24`) across all 16 arms.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.m2_sandbox import (
    FORBIDDEN_ATTR_NAMES,
    FORBIDDEN_CALL_NAMES,
    MetaSandboxError,
    count_ast_stmts,
    sha12_text,
)
from m2_hyper_rsi.m2_v5_synth_abi import FirstOrderLLMProposer
from m2_hyper_rsi.m2_v10_factorial_abi import (
    _extract_v10_code,
    audit_helper_snippet_ast,
    audit_v10_first_order_ast,
    eval_v10_hidden,
    eval_v10_public,
)
from m2_hyper_rsi.m2_v11_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    MetaGraphV11JobSession,
    _greedy_best_idx_v11,
    audit_graph_v11_ast,
    build_fixed_v11_solve_prompt,
    build_v11_zero_hint_prompt,
    canon_ast_code,
)


def audit_v12_probe_expr_ast(expr: str) -> bool:
    """Strict AST safety audit for edge & medium-scale literal stress probes (<= 1200 chars, pure literals only)."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 1200:
        return False
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return False
    if not isinstance(tree.body, ast.Call):
        return False
    call = tree.body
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
    for arg in list(call.args) + [kw.value for kw in call.keywords]:
        try:
            ast.literal_eval(arg)
        except Exception:
            return False
    return True


def parse_v12_gen_tests(raw: str, max_tests: int = 8, entry_point: str = "") -> list[dict[str, Any]]:
    """Parse fixed TEST_GEN output into audited edge asserts + bare medium-scale stress calls."""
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
        is_stress = False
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
            is_stress = True
        if not call_expr or call_expr in seen_calls:
            continue
        if not audit_v12_probe_expr_ast(call_expr):
            continue
        seen_calls.add(call_expr)
        out.append({"call_expr": call_expr, "has_expected": has_exp, "expected_repr": exp_repr, "is_stress": is_stress})
    return out


_V12_GENTEST_DRIVER = r'''import json
import sys
import time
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
            "results": [{"ok": False, "val": "", "matched_exp": False, "elapsed_ms": 0.0, "is_slow": False, "timed_out": False, "err": f"load:{type(exc).__name__}"} for _ in tests],
        }, ensure_ascii=False))
        return 0

    results = []
    for t in tests:
        expr = str(t.get("call_expr", ""))
        has_exp = bool(t.get("has_expected", False))
        exp_repr = str(t.get("expected_repr", ""))
        t0 = time.perf_counter()
        try:
            val = eval(compile(expr, "<gen_test>", "eval"), ns)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            val_r = repr(val)[:200]
            matched = bool(has_exp and val_r == exp_repr)
            results.append({"ok": True, "val": val_r, "matched_exp": matched, "elapsed_ms": ms, "is_slow": bool(ms >= 250.0), "timed_out": False, "err": ""})
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append({"ok": False, "val": "", "matched_exp": False, "elapsed_ms": ms, "is_slow": bool(ms >= 250.0), "timed_out": False, "err": f"{type(exc).__name__}:{str(exc)[:100]}"})
    print(json.dumps({"ok": True, "results": results}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def eval_v12_gen_tests_for_candidate(
    code: str,
    task: dict[str, Any],
    gen_tests: list[dict[str, Any]],
    helpers_code: str = "",
    *,
    timeout_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Run strictly AST-audited edge & stress probes on one candidate in an isolated `-I` subprocess (1 eval)."""
    safe_tests = [t for t in gen_tests if audit_v12_probe_expr_ast(str((t or {}).get("call_expr", "")))]
    if not safe_tests:
        return []
    ok_ast, _, _ = audit_v10_first_order_ast(code, str(task["entry_point"]), str(task.get("method_name") or task["entry_point"]))
    if not ok_ast:
        return [{"ok": False, "val": "", "matched_exp": False, "elapsed_ms": 0.0, "is_slow": False, "timed_out": False, "err": "ast_rejected"} for _ in safe_tests]

    with tempfile.TemporaryDirectory(prefix="m2v12_gt_") as td:
        p = Path(td)
        cand_path, drv_path, cfg_path = p / "cand.py", p / "driver.py", p / "cfg.json"
        cand_path.write_text(code, encoding="utf-8")
        drv_path.write_text(_V12_GENTEST_DRIVER, encoding="utf-8")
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
            return [
                {"ok": False, "val": "", "matched_exp": False, "elapsed_ms": round(timeout_sec * 1000.0, 1), "is_slow": True, "timed_out": True, "err": f"timeout:{timeout_sec}s"}
                for _ in safe_tests
            ]
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return [{"ok": False, "val": "", "matched_exp": False, "elapsed_ms": 0.0, "is_slow": False, "timed_out": False, "err": "no_output"} for _ in safe_tests]
        try:
            data = json.loads(lines[-1])
            return list(data.get("results") or [])
        except Exception:
            return [{"ok": False, "val": "", "matched_exp": False, "elapsed_ms": 0.0, "is_slow": False, "timed_out": False, "err": "parse_error"} for _ in safe_tests]


def build_fixed_v12_testgen_prompt(task: dict[str, Any]) -> str:
    """Shared, IMMUTABLE 1st-order TEST_GEN prompt (5-6 small edge asserts + 1-2 constraint-valid medium stress calls)."""
    spec = str(task.get("spec_prompt") or task.get("prompt") or "").strip()
    pub = "\n".join(list(task.get("public_asserts") or [])[:2])
    ep = str(task["entry_point"])
    return (
        f"Write 5 to 6 concise, diverse, constraint-valid edge-case assertions PLUS 1 to 2 medium-scale stress calls for `{ep}`.\n\n"
        f"Specification:\n{spec}\n\n"
        f"Example format:\n{pub}\n\n"
        "Rules:\n"
        "- Every line MUST strictly satisfy all input constraints in the specification (lengths, ranges, divisibility, uniqueness, valid indices).\n"
        f"- The first 5-6 lines MUST have the exact form: `assert {ep}(...) == <literal>` using small inputs (<= 10 elements) and simple Python literals (int, str, bool, list, tuple, None).\n"
        f"- The last 1-2 lines MUST be bare calls `{ep}(...)` (no `assert`, no `==`) with concise medium stress inputs (12-20 elements or 30-60 chars, respecting max bounds in the specification) to expose slow exponential/quadratic solutions.\n"
        "- Use ONLY pure Python literals as arguments (no list comprehensions, no `*` operators, no helper calls).\n"
        "- Return ONLY a single ```python``` code block, no comments or explanations."
    )


def run_v12_task_stream(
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
    prog_timeout_sec: float = 2.0,
    progress_label: str = "",
) -> dict[str, Any]:
    """Execute a general algorithmic Python task stream with stress-timed Factor A' and exact (A', B', C', D') switches."""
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
                    res_list = eval_v12_gen_tests_for_candidate(
                        str(it["code"]), task, gen_tests, injected_helpers_code, timeout_sec=prog_timeout_sec
                    )
                    evals_used += 1
                    total_diff_evals += 1
                    evaluated_now += 1
                    canon_gt_cache[csha] = res_list
                    it["gen_test_results"] = res_list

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
                            if action == "gen_tests" and (not factor_a_spec_mbr or testgen_used > 0):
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
                        if passing_indices:
                            if factor_a_spec_mbr and testgen_used == 0 and (int(budget_llm) - llm_used) >= 2 and (int(budget_eval) - evals_used) >= 4:
                                action = "gen_tests"
                            elif factor_a_spec_mbr and len(passing_indices) < 2 and (int(budget_eval) - evals_used) >= 3:
                                action = "solve"
                                parent_idx = None
                                explore = True
                            else:
                                break
                        else:
                            parent_idx = _greedy_best_idx_v11(archive)

                if action == "gen_tests" and factor_a_spec_mbr and testgen_used == 0:
                    tg_prompt = build_fixed_v12_testgen_prompt(task)
                    seed = int(base_seed) + idx * 1009 + llm_step * 97 + 777
                    raw_tg = proposer_fn(tg_prompt, llm_step, seed)
                    llm_used += 1
                    testgen_used += 1
                    total_testgen_calls += 1
                    gen_tests = parse_v12_gen_tests(raw_tg, max_tests=8, entry_point=ep)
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
                    if gt_res.get("timed_out") or gt_res.get("is_slow"):
                        extra_edge_failure = (
                            f"- Stress input `{gt_item['call_expr'][:120]}` timed out or was too slow "
                            f"({gt_res.get('elapsed_ms', 0)}ms); optimize algorithmic time complexity."
                        )
                    elif not gt_res.get("ok"):
                        extra_edge_failure = f"- Edge input `{gt_item['call_expr'][:120]}` crashed with `{gt_res.get('err', 'Error')}`"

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
                                {"state": ep_state, "task_view": task_view, "archive": archive, "max_candidates": slice_cap},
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

            diff_matrix: dict[str, Any] | None = None
            if factor_a_spec_mbr:
                pass_idxs = [
                    i for i, it in enumerate(archive) if it.get("ast_ok") and float(it.get("public_pass_rate", 0.0)) >= 99.99
                ]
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
                            if audit_v12_probe_expr_ast(str(pe)):
                                gen_tests.append({"call_expr": str(pe), "has_expected": False, "expected_repr": "", "is_stress": False})
                    else:
                        total_rpc_errors += 1

                if pass_idxs and gen_tests:
                    _sync_gen_tests_for_passing(max_new_evals=4)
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
                        diff_matrix = {"gen_tests": gen_tests, "rows": unique_rows, "multiplicity": multiplicity}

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
                    f"to={total_timeouts} peak_vram={vram}MiB",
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


__all__ = [
    "META_GRAPH_V11_FAIR_BASELINE_CODE",
    "audit_graph_v11_ast",
    "audit_v12_probe_expr_ast",
    "build_fixed_v12_testgen_prompt",
    "build_v11_zero_hint_prompt",
    "eval_v12_gen_tests_for_candidate",
    "parse_v12_gen_tests",
    "run_v12_task_stream",
]
