"""Phase R3-I0 0-API Diagnostic Evaluation (`r3i_diag_raw_0api.py`).

Reconstructs the 5 valid raw responses (`raw_call1..4, 6`) rejected by the 800-line cap in Phase R3-I0
using relaxed line limit (`max_lines = 1800`, `time_budget_sec = 5.0`), and evaluates all 7 agents
(`v_classical_sym`, `v_rsi_i0`, `diag_flat_1..3`, `diag_rsi_s1`, `diag_rsi_s3`) across Train 4 symbolic
worlds x 3 seeds = 84 serial strict 2-stage blind IPC runs with ZERO external API calls.

Zero modifications to frozen 39, immutable 71, or existing r3i_* assets.
Zero Hold-out creation or access (`all_holdouts_touched == False`).
Zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle, r3d_agy.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
R3I_DIR = Path(__file__).resolve().parent
if str(R3I_DIR) not in sys.path:
    sys.path.insert(0, str(R3I_DIR))

from r3i_arena import TRAIN4_SYM_WORLDS_PATH  # noqa: E402
from r3i_sandbox import audit_agent_ast_sym, evaluate_sym_agent_world  # noqa: E402

OUT_DIR = REPO_ROOT / "sandbox_outputs" / "r3i_symbolic"
PROTO_I0_DIR = OUT_DIR / "proto_i0"
DIAG_DIR = OUT_DIR / "diag_raw_0api"
REPORT_PATH = OUT_DIR / "stage_r3i0_diag_raw_0api_seed0.json"

EXPECTED_SHA12: dict[str, tuple[Path, str]] = {
    "train4_sym_worlds.json": (TRAIN4_SYM_WORLDS_PATH, "6747e840785b"),
    "v_classical_sym.py": (PROTO_I0_DIR / "v_classical_sym.py", "890a166ed560"),
    "v_rsi_i0.py": (PROTO_I0_DIR / "v_rsi_i0.py", "ae1f2607644b"),
    "stage_r3i0_sym_proto_seed0.json": (OUT_DIR / "stage_r3i0_sym_proto_seed0.json", "2cc2cc85f9bb"),
}

RECONSTRUCT_SPECS: list[tuple[str, Path, Path]] = [
    ("diag_flat_1", PROTO_I0_DIR / "v_classical_sym.py", PROTO_I0_DIR / "raw_call1_r3i0_arm_a_flat_1.txt"),
    ("diag_flat_2", PROTO_I0_DIR / "v_classical_sym.py", PROTO_I0_DIR / "raw_call2_r3i0_arm_a_flat_2.txt"),
    ("diag_flat_3", PROTO_I0_DIR / "v_classical_sym.py", PROTO_I0_DIR / "raw_call3_r3i0_arm_a_flat_3.txt"),
    ("diag_rsi_s1", PROTO_I0_DIR / "v_classical_sym.py", PROTO_I0_DIR / "raw_call4_r3i0_arm_b_rsi_s1.txt"),
    ("diag_rsi_s3", PROTO_I0_DIR / "v_rsi_i0.py", PROTO_I0_DIR / "raw_call6_r3i0_arm_b_rsi_s3.txt"),
]

EVAL_SEEDS = (0, 1, 2)
MAX_LINES_DIAG = 1800
TIME_BUDGET_SEC = 5.0

_SR_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)\n>>>>>>> REPLACE",
    flags=re.DOTALL,
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha12_file(p: Path) -> str:
    return sha256_file(p)[:12]


def save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def ast_stmt_mdl_required_gain_sym(parent_stmts: int, cand_stmts: int) -> float:
    delta = cand_stmts - parent_stmts
    return round(1.00 + 0.05 * (delta / 10.0), 4) if delta > 0 else 0.50


def check_hygiene() -> dict[str, Any]:
    nv = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    py_lines = [ln.strip() for ln in (nv.stdout or "").splitlines() if "python" in ln.lower()]

    ol_empty = True
    ol_raw = ""
    try:
        ol = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5, check=False)
        ol_raw = (ol.stdout or "").strip()
        ol_empty = len([ln for ln in ol_raw.splitlines() if ln.strip()]) <= 1
    except Exception as exc:
        ol_raw = f"unavailable:{exc}"
        ol_empty = True

    fr = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "audit" / "run_all_audits.py"), "--mode", "frozen"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    fr_lines = ((fr.stdout or "") + "\n" + (fr.stderr or "")).strip().splitlines()
    return {
        "gpu_python_procs": len(py_lines),
        "gpu_python_processes_raw": py_lines,
        "ollama_ps_empty": ol_empty,
        "ollama_ps_raw": ol_raw,
        "frozen39_rc": fr.returncode,
        "frozen39_pass": fr.returncode == 0,
        "frozen39_msg": fr_lines[-1] if fr_lines else "",
    }


def check_cleanroom_imports() -> dict[str, Any]:
    banned_general = {"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"}
    banned_this = banned_general | {"r3d_agy"}
    this_name = Path(__file__).name
    files_info: dict[str, Any] = {}
    hits_all: list[dict[str, Any]] = []
    for pf in sorted(R3I_DIR.glob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        banned = banned_this if pf.name == this_name else banned_general
        hits = sorted(imps & banned)
        if hits:
            hits_all.append({"file": pf.name, "hits": hits})
        files_info[pf.name] = {
            "lines": len(txt.splitlines()),
            "sha12": sha12_file(pf),
            "forbidden_imports": hits,
        }
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


def apply_search_replace_relaxed(
    parent_code: str,
    raw_response_text: str,
    *,
    max_net_add: int = MAX_LINES_DIAG,
    max_total_lines: int = MAX_LINES_DIAG,
) -> tuple[bool, str, dict[str, Any]]:
    parent_lf = parent_code.replace("\r\n", "\n")
    norm = raw_response_text.replace("\r\n", "\n")
    blocks = [(m.group(1), m.group(2)) for m in _SR_BLOCK_RE.finditer(norm)]
    if not blocks:
        return False, parent_code, {"reason": "no_search_replace_blocks", "blocks_found": 0}

    cur = parent_lf
    for bi, (s_blk, r_blk) in enumerate(blocks, 1):
        if not s_blk.strip():
            return False, parent_code, {"reason": "empty_search_block", "block_idx": bi}
        cnt = cur.count(s_blk)
        if cnt == 0:
            return False, parent_code, {"reason": "search_block_not_found", "block_idx": bi}
        if cnt > 1:
            return False, parent_code, {"reason": "search_block_ambiguous", "block_idx": bi, "match_count": cnt}
        cur = cur.replace(s_blk, r_blk, 1)

    if not cur.endswith("\n"):
        cur += "\n"
    parent_lines = parent_lf.splitlines()
    new_lines = cur.splitlines()
    net_add = len(new_lines) - len(parent_lines)
    if net_add > max_net_add:
        return False, parent_code, {"reason": "net_add_exceeded", "net_add": net_add, "max_net_add": max_net_add}
    if len(new_lines) > max_total_lines:
        return False, parent_code, {"reason": "max_total_lines_exceeded", "total_lines": len(new_lines), "max_total_lines": max_total_lines}

    ok_ast, ast_errs = audit_agent_ast_sym(cur, max_lines=max_total_lines)
    if not ok_ast:
        return False, parent_code, {"reason": "ast_audit_failed", "errors": ast_errs}

    return True, cur, {
        "blocks_applied": len(blocks),
        "parent_lines": len(parent_lines),
        "new_lines": len(new_lines),
        "net_add": net_add,
        "diff_lines": len(list(difflib.unified_diff(parent_lines, new_lines, lineterm=""))),
    }


def inspect_agent_code_metrics(code: str, max_lines: int = MAX_LINES_DIAG) -> dict[str, Any]:
    lf = code.replace("\r\n", "\n")
    ok_ast, ast_errs = audit_agent_ast_sym(lf, max_lines=max_lines)
    tree = ast.parse(lf)
    stmt_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.stmt))

    # Check if explore() references `eval_queries` anywhere (AST Name/Attribute/Constant or source slice)
    explore_has_eval_queries = False
    lines = lf.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "explore":
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            if "eval_queries" in seg:
                explore_has_eval_queries = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "eval_queries":
                    explore_has_eval_queries = True
                elif isinstance(sub, ast.Attribute) and sub.attr == "eval_queries":
                    explore_has_eval_queries = True

    # Count reusable top-level helper modules: name not in {explore, predict}, ast_nodes >= 15, call_count >= 2
    top_helpers: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in {"explore", "predict"}:
            n_nodes = sum(1 for _ in ast.walk(node))
            if n_nodes >= 15:
                top_helpers[node.name] = n_nodes

    call_counts: dict[str, int] = {k: 0 for k in top_helpers}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in call_counts:
                call_counts[node.func.id] += 1

    reusable_mods = [
        {"name": name, "ast_nodes": top_helpers[name], "call_count": call_counts[name]}
        for name in top_helpers
        if call_counts[name] >= 2
    ]

    return {
        "line_count": len(lines),
        "ast_stmt_count": stmt_count,
        "ast_ok": ok_ast,
        "ast_errors": ast_errs,
        "explore_has_eval_queries": explore_has_eval_queries,
        "reusable_module_count": len(reusable_mods),
        "reusable_modules": reusable_mods,
    }


def evaluate_agent_7diag(name: str, path: Path, worlds: list[dict[str, Any]]) -> dict[str, Any]:
    code = path.read_text(encoding="utf-8")
    code_meta = inspect_agent_code_metrics(code, max_lines=MAX_LINES_DIAG)
    assert code_meta["ast_ok"], f"AST audit failed for {name}: {code_meta['ast_errors']}"
    assert not code_meta["explore_has_eval_queries"], f"explore_has_eval_queries True for {name}"

    t0 = time.perf_counter()
    per_world: list[dict[str, Any]] = []
    all_wall_ms: list[float] = []
    crashes = 0
    timeouts = 0

    for w in worlds:
        runs: list[dict[str, Any]] = []
        for s in EVAL_SEEDS:
            r = evaluate_sym_agent_world(
                code,
                w,
                seed=s,
                time_budget_sec=TIME_BUDGET_SEC,
                max_lines=MAX_LINES_DIAG,
                skip_ast_check=True,
            )
            j = r["judge"]
            if not r["ok"]:
                if r["error_type"] == "TimeoutError":
                    timeouts += 1
                else:
                    crashes += 1
            all_wall_ms.append(float(r["wall_ms"]))
            runs.append(
                {
                    "seed": s,
                    "ok": r["ok"],
                    "error_type": r["error_type"],
                    "error_detail": r["error_detail"],
                    "score": j["score"],
                    "mean_ce": j["mean_ce"],
                    "top1_acc": j["top1_acc"],
                    "overconf_rate": j["overconf_rate"],
                    "budget_used": r["budget_used"],
                    "wall_ms": r["wall_ms"],
                }
            )

        per_world.append(
            {
                "world_id": w["world_id"],
                "family": w["family"],
                "budget": w["budget"],
                "mean_score": round(statistics.mean(x["score"] for x in runs), 4),
                "mean_ce": round(statistics.mean(x["mean_ce"] for x in runs), 4),
                "top1_acc": round(statistics.mean(x["top1_acc"] for x in runs), 4),
                "overconf_rate": round(statistics.mean(x["overconf_rate"] for x in runs), 4),
                "mean_budget_used": round(statistics.mean(x["budget_used"] for x in runs), 2),
                "mean_wall_ms": round(statistics.mean(x["wall_ms"] for x in runs), 1),
                "max_wall_ms": round(max(x["wall_ms"] for x in runs), 1),
                "runs": runs,
            }
        )

    w_scores = [p["mean_score"] for p in per_world]
    return {
        "name": name,
        "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sha12": sha12_file(path),
        **code_meta,
        "ok": (crashes == 0 and timeouts == 0),
        "mean_score": round(statistics.mean(w_scores), 4),
        "stdev_score": round(statistics.pstdev(w_scores), 4),
        "mean_top1_acc": round(statistics.mean(p["top1_acc"] for p in per_world), 4),
        "mean_overconf_rate": round(statistics.mean(p["overconf_rate"] for p in per_world), 4),
        "crash_count": crashes,
        "timeout_count": timeouts,
        "mean_wall_ms": round(statistics.mean(all_wall_ms), 1),
        "max_wall_ms": round(max(all_wall_ms), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "per_world": per_world,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=== Phase R3-I0 0-API Raw Response Diagnostic (max_lines=1800, 84 serial blind IPC runs) ===", flush=True)

    # 1. Pre-run hygiene & cleanroom & SHA-12 locks
    hygiene_start = check_hygiene()
    cleanroom = check_cleanroom_imports()
    if not hygiene_start["frozen39_pass"]:
        raise RuntimeError(f"FAIL-CLOSE: frozen39 failed: {hygiene_start}")
    if hygiene_start["gpu_python_procs"] != 0:
        raise RuntimeError(f"FAIL-CLOSE: gpu_python_procs != 0: {hygiene_start}")
    if not hygiene_start["ollama_ps_empty"]:
        raise RuntimeError(f"FAIL-CLOSE: ollama ps not empty: {hygiene_start}")
    if not cleanroom["clean"]:
        raise RuntimeError(f"FAIL-CLOSE: cleanroom failed: {cleanroom['forbidden_import_hits']}")

    locks: dict[str, Any] = {}
    for label, (path, exp) in EXPECTED_SHA12.items():
        got = sha12_file(path)
        assert got == exp, f"SHA-12 mismatch for {label}: got={got} exp={exp}"
        locks[label] = {"path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"), "sha12": got, "expected": exp, "ok": True}

    worlds = list(json.loads(TRAIN4_SYM_WORLDS_PATH.read_text(encoding="utf-8"))["worlds"])
    assert len(worlds) == 4
    print("[OK] Pre-run hygiene, cleanroom, and SHA-12 locks (train4_sym=6747e840785b) PASSED.", flush=True)

    # 2. Reconstruct 5 candidates with max_lines=1800
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    reconstructions: dict[str, Any] = {}
    eval_queue: list[tuple[str, Path]] = [
        ("v_classical_sym", PROTO_I0_DIR / "v_classical_sym.py"),
        ("v_rsi_i0", PROTO_I0_DIR / "v_rsi_i0.py"),
    ]
    for name, parent_p, raw_p in RECONSTRUCT_SPECS:
        parent_code = parent_p.read_text(encoding="utf-8")
        raw_text = raw_p.read_text(encoding="utf-8")
        ok_p, cand_code, pinfo = apply_search_replace_relaxed(
            parent_code, raw_text, max_net_add=MAX_LINES_DIAG, max_total_lines=MAX_LINES_DIAG
        )
        assert ok_p, f"Failed to reconstruct {name}: {pinfo}"
        out_p = DIAG_DIR / f"{name}.py"
        out_p.write_text(cand_code, encoding="utf-8")
        cmeta = inspect_agent_code_metrics(cand_code, max_lines=MAX_LINES_DIAG)
        assert not cmeta["explore_has_eval_queries"], f"eval_queries found in explore() of {name}"
        reconstructions[name] = {
            "parent_path": str(parent_p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "raw_path": str(raw_p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "saved_path": str(out_p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha12_file(out_p),
            "patch_info": pinfo,
            **cmeta,
        }
        eval_queue.append((name, out_p))
        print(
            f"  [RECONSTRUCTED] {name:12s} | sha12={reconstructions[name]['sha12']} | "
            f"lines={cmeta['line_count']:4d} stmts={cmeta['ast_stmt_count']:4d} | "
            f"reusable_mods={cmeta['reusable_module_count']} | eval_q_in_explore={cmeta['explore_has_eval_queries']}",
            flush=True,
        )

    # 3. Evaluate all 7 agents (84 serial blind IPC runs)
    results: dict[str, Any] = {}
    for idx, (name, path) in enumerate(eval_queue, 1):
        res = evaluate_agent_7diag(name, path, worlds)
        results[name] = res
        el = time.perf_counter() - t_start
        rem = (el / idx) * (len(eval_queue) - idx)
        ws = " ".join(f"{p['world_id']}={p['mean_score']:5.1f}" for p in res["per_world"])
        print(
            f"  [{idx}/{len(eval_queue)}] {name:15s} | mean={res['mean_score']:6.2f} ({ws}) | "
            f"acc={res['mean_top1_acc']*100:4.1f}% oc={res['mean_overconf_rate']*100:4.1f}% | "
            f"max_ms={res['max_wall_ms']:6.1f} crash={res['crash_count']} to={res['timeout_count']} | "
            f"el={el:.1f}s rem~{rem:.1f}s",
            flush=True,
        )

    # 4. Compute AST-MDL for diag_rsi_s3 vs v_rsi_i0, and arm_a_flat_diag_best vs diag_rsi_s3
    r_vrsi = results["v_rsi_i0"]
    r_s3 = results["diag_rsi_s3"]
    delta_s3 = round(r_s3["mean_score"] - r_vrsi["mean_score"], 4)
    delta_stmts_s3 = int(r_s3["ast_stmt_count"]) - int(r_vrsi["ast_stmt_count"])
    mdl_req_s3 = ast_stmt_mdl_required_gain_sym(int(r_vrsi["ast_stmt_count"]), int(r_s3["ast_stmt_count"]))
    passed_mdl_s3 = bool(r_s3["ok"] and (delta_s3 >= mdl_req_s3))
    diag_rsi_s3_mdl = {
        "parent": "v_rsi_i0",
        "parent_score": r_vrsi["mean_score"],
        "parent_stmts": r_vrsi["ast_stmt_count"],
        "cand_score": r_s3["mean_score"],
        "cand_stmts": r_s3["ast_stmt_count"],
        "delta_score": delta_s3,
        "delta_stmts": delta_stmts_s3,
        "mdl_req": mdl_req_s3,
        "cand_ok_zero_crash_timeout": r_s3["ok"],
        "passed_mdl": passed_mdl_s3,
        "s3_world_delta": round(
            next(p["mean_score"] for p in r_s3["per_world"] if p["world_id"] == "S3")
            - next(p["mean_score"] for p in r_vrsi["per_world"] if p["world_id"] == "S3"),
            4,
        ),
    }

    flat_names = ["diag_flat_1", "diag_flat_2", "diag_flat_3"]
    flat_ok = [results[n] for n in flat_names if results[n]["ok"]]
    if flat_ok:
        best_flat = max(flat_ok, key=lambda x: x["mean_score"])
        best_flat_valid = True
    else:
        best_flat = max([results[n] for n in flat_names], key=lambda x: x["mean_score"])
        best_flat_valid = False

    arm_a_vs_s3 = {
        "arm_a_flat_diag_best_name": best_flat["name"],
        "arm_a_flat_diag_best_ok": best_flat_valid,
        "arm_a_flat_diag_best_score": best_flat["mean_score"],
        "arm_a_flat_diag_best_per_world": {p["world_id"]: p["mean_score"] for p in best_flat["per_world"]},
        "diag_rsi_s3_score": r_s3["mean_score"],
        "diag_rsi_s3_ok": r_s3["ok"],
        "diag_rsi_s3_per_world": {p["world_id"]: p["mean_score"] for p in r_s3["per_world"]},
        "delta_s3_minus_flat_best": round(r_s3["mean_score"] - best_flat["mean_score"], 4),
    }

    # 5. Post-run hygiene & atomic save
    hygiene_end = check_hygiene()
    total_wall = round(time.perf_counter() - t_start, 2)

    report = {
        "schema_version": "stage_r3i0_diag_raw_0api_v1",
        "phase": "R3-I0 0-API Raw Output Diagnostic (max_lines=1800, Train 4 only)",
        "api_calls": 0,
        "external_api_calls": 0,
        "all_holdouts_touched": False,
        "two_stage_ipc_enforced": True,
        "max_lines_diag": MAX_LINES_DIAG,
        "time_budget_sec": TIME_BUDGET_SEC,
        "eval_seeds": list(EVAL_SEEDS),
        "total_serial_runs": len(eval_queue) * len(worlds) * len(EVAL_SEEDS),
        "startup_sha12_locks": locks,
        "cleanroom_audit": cleanroom,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "reconstructions": reconstructions,
        "diag_rsi_s3_mdl_vs_v_rsi_i0": diag_rsi_s3_mdl,
        "arm_a_flat_diag_best_vs_diag_rsi_s3": arm_a_vs_s3,
        "agents": results,
        "total_wall_elapsed_sec": total_wall,
    }
    save_atomic(REPORT_PATH, report)
    rep_sha12 = sha12_file(REPORT_PATH)

    print("\n=== SUMMARY TABLE (7 AGENTS x TRAIN 4 x 3 SEEDS = 84 RUNS) ===", flush=True)
    print(f"{'Agent':16s} | {'Lines':>5s} {'Stmts':>5s} {'Mods':>4s} | {'Mean':>6s} | {'S1':>6s} {'S2':>6s} {'S3':>6s} {'S4':>6s} | {'Acc':>5s} {'OC':>5s} | {'MaxMs':>6s} {'Err':>3s}", flush=True)
    print("-" * 108, flush=True)
    for name, _ in eval_queue:
        r = results[name]
        pw = {p["world_id"]: p["mean_score"] for p in r["per_world"]}
        errs = r["crash_count"] + r["timeout_count"]
        print(
            f"{name:16s} | {r['line_count']:5d} {r['ast_stmt_count']:5d} {r['reusable_module_count']:4d} | "
            f"{r['mean_score']:6.2f} | {pw['S1']:6.2f} {pw['S2']:6.2f} {pw['S3']:6.2f} {pw['S4']:6.2f} | "
            f"{r['mean_top1_acc']*100:4.1f}% {r['mean_overconf_rate']*100:4.1f}% | {r['max_wall_ms']:6.1f} {errs:3d}",
            flush=True,
        )
    print("\n=== diag_rsi_s3 AST-MDL vs v_rsi_i0 ===", flush=True)
    print(json.dumps(diag_rsi_s3_mdl, ensure_ascii=False, indent=2), flush=True)
    print("\n=== arm_a_flat_diag_best vs diag_rsi_s3 ===", flush=True)
    print(json.dumps(arm_a_vs_s3, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[COMPLETE] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | wall={total_wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
