"""Phase M2 Stage M2-0 Formal 0-API Diagnostic Evaluation & Candidate Freeze.

- External API calls: STRICTLY 0 (does not import r3d_agy).
- Zero modifications to existing m2_sandbox.py, m2_domain_a_replay.py, m2_0_meta_evolve*.py,
  or any frozen/immutable assets.
- Zero contact with Domain B (domain_b_touched == False).
- Evaluates M_0 (meta_v0_greedy.py) and the 3 existing valid Python outputs from M2-0 / M2-0-R1
  under calibrated line limit MAX_META_AGENT_LINES_DIAG = 1000 inside Win32 Job Object isolation,
  records full Train 6 / hidden internal OOD 6 metrics and G-M2-2 structural diffs, and freezes
  the Train-best candidate as `sandbox_outputs/m2_hyper_rsi/diag_0api/meta_best_m2_0_diag.py`.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
M2_DIR = Path(__file__).resolve().parent

if str(M2_DIR) not in sys.path:
    sys.path.insert(0, str(M2_DIR))

import m2_sandbox  # noqa: E402
from m2_domain_a_replay import (  # noqa: E402
    build_12_replay_episodes,
    load_domain_a_empirical_anchors,
    run_single_episode,
)
from m2_sandbox import (  # noqa: E402
    META_V0_GREEDY_CODE,
    MetaAgentJobSession,
    audit_meta_agent_ast,
    inspect_meta_structure,
    sha12_text,
)

MAX_META_AGENT_LINES_DIAG = 1000
OUT_ROOT = ROOT_DIR / "sandbox_outputs" / "m2_hyper_rsi"
DIAG_DIR = OUT_ROOT / "diag_0api"
REPORT_PATH = OUT_ROOT / "stage_m2_0_diag_0api_seed0.json"

SOURCE_RAW_PATHS = {
    "m2_0_raw_call1": OUT_ROOT / "proto_m2_0" / "raw_call1_m2_0_s1.txt",
    "m2_0_raw_call3": OUT_ROOT / "proto_m2_0" / "raw_call3_m2_0_s3.txt",
    "m2_0_r1_cand_s3": OUT_ROOT / "proto_m2_0_r1" / "meta_cand_step3.py",
    "m2_0_report": OUT_ROOT / "stage_m2_0_meta_evolve_seed0.json",
    "m2_0_r1_report": OUT_ROOT / "stage_m2_0_r1_meta_evolve_seed0.json",
}

FORBIDDEN_CLEANROOM_IMPORTS = (
    "rsi",
    "core",
    "envs",
    "audit",
    "r3c_minimal",
    "r3" + "i_symbolic",
    "r3d_agy",
    "pickle",
)


def _sha12_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def extract_outermost_python(raw_text: str) -> str:
    lines = raw_text.replace("\r\n", "\n").splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        s = ln.strip().lower()
        if s in ("```python", "```py") or s.startswith("```python "):
            start_idx = i + 1
            break
    if start_idx is None:
        return raw_text.replace("\r\n", "\n").rstrip() + "\n"
    end_idx = None
    for j in range(len(lines) - 1, start_idx - 1, -1):
        if lines[j].strip() == "```":
            end_idx = j
            break
    if end_idx is None:
        end_idx = len(lines)
    return "\n".join(lines[start_idx:end_idx]).rstrip() + "\n"


def check_hygiene() -> dict[str, Any]:
    gpu_procs: list[str] = []
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for ln in (cp.stdout or "").splitlines():
            s = ln.strip()
            if s and "python" in s.lower():
                gpu_procs.append(s)
    except Exception:
        pass

    ollama_raw = ""
    ollama_empty = True
    try:
        cp = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10)
        ollama_raw = (cp.stdout or "").strip()
        lines = [ln.strip() for ln in ollama_raw.splitlines() if ln.strip()]
        ollama_empty = len(lines) <= 1
    except Exception:
        ollama_empty = True

    frozen_rc = -1
    frozen_pass = False
    frozen_msg = ""
    try:
        verify_script = ROOT_DIR / ".agents" / "skills" / "neuro-rsi-audit" / "scripts" / "verify_invariants.py"
        cp = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(verify_script)],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(ROOT_DIR),
        )
        frozen_rc = cp.returncode
        out_txt = (cp.stdout or "") + "\n" + (cp.stderr or "")
        frozen_pass = (cp.returncode == 0) and ("[PASS] All 39 frozen" in out_txt)
        for ln in out_txt.splitlines():
            if "frozen Step 1-5B" in ln:
                frozen_msg = ln.strip()
                break
    except Exception as exc:
        frozen_msg = f"error:{exc}"

    return {
        "gpu_python_procs": len(gpu_procs),
        "gpu_python_processes_raw": gpu_procs,
        "ollama_ps_empty": ollama_empty,
        "ollama_ps_raw": ollama_raw,
        "frozen39_rc": frozen_rc,
        "frozen39_pass": frozen_pass,
        "frozen39_msg": frozen_msg,
    }


def run_cleanroom_audit() -> dict[str, Any]:
    dom_b_marker = "r3" + "i_"
    files_info: dict[str, Any] = {}
    forbidden_hits: list[str] = []
    dom_b_hits: list[str] = []

    for py_path in sorted(M2_DIR.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        if dom_b_marker in src.lower():
            dom_b_hits.append(py_path.name)
        f_imps: list[str] = []
        # Only enforce no-r3d_agy strictly on this diag script; other M2 scripts are allowed r3d_agy
        strict_forbid = FORBIDDEN_CLEANROOM_IMPORTS if py_path.name == "m2_0_diag_0api.py" else tuple(
            x for x in FORBIDDEN_CLEANROOM_IMPORTS if x != "r3d_agy"
        )
        try:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.split(".")[0] in strict_forbid:
                            f_imps.append(a.name)
                elif isinstance(node, ast.ImportFrom):
                    if (node.module or "").split(".")[0] in strict_forbid:
                        f_imps.append(str(node.module))
        except SyntaxError as exc:
            f_imps.append(f"syntax_error:{exc}")
        if f_imps:
            forbidden_hits.append(f"{py_path.name}:{f_imps}")
        files_info[py_path.name] = {
            "lines": len(src.splitlines()),
            "sha12": sha12_text(src),
            "forbidden_imports": f_imps,
        }

    return {
        "files": files_info,
        "forbidden_import_hits": forbidden_hits,
        "domain_b_ref_hits": dom_b_hits,
        "domain_b_touched": len(dom_b_hits) > 0,
        "clean": (len(forbidden_hits) == 0 and len(dom_b_hits) == 0),
    }


def evaluate_with_calibrated_cap(
    code: str,
    episodes_by_split: dict[str, list[dict[str, Any]]],
    max_lines: int = MAX_META_AGENT_LINES_DIAG,
) -> dict[str, Any]:
    ok_ast, ast_errs = audit_meta_agent_ast(code, max_lines=max_lines)
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "train_meta_fitness": 0.0,
            "internal_ood_meta_fitness": 0.0,
        }

    orig_audit = m2_sandbox.audit_meta_agent_ast
    m2_sandbox.audit_meta_agent_ast = lambda c, max_lines=max_lines: orig_audit(c, max_lines=max_lines)
    try:
        tr_rows: list[dict[str, Any]] = []
        ood_rows: list[dict[str, Any]] = []
        with MetaAgentJobSession(code) as sess:
            for ep in episodes_by_split["train"]:
                tr_rows.append(run_single_episode(sess, ep))
            for ep in episodes_by_split["internal_ood"]:
                ood_rows.append(run_single_episode(sess, ep))
    finally:
        m2_sandbox.audit_meta_agent_ast = orig_audit

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        return {
            "meta_fitness": round(sum(r["meta_fitness"] for r in rows) / n, 4),
            "ood_final_mean": round(sum(r["final_ood"] for r in rows) / n, 3),
            "ood_gain_mean": round(sum(r["ood_gain"] for r in rows) / n, 3),
            "trap_avoidance_rate": round(sum(r["trap_rate"] for r in rows) / n, 4),
            "stone_synergy_rate": round(sum(r["stone_synergy"] for r in rows) / n, 4),
            "diag_prompt_quality": round(sum(r["diag_prompt_quality"] for r in rows) / n, 4),
            "rpc_errors": sum(r["rpc_errors"] for r in rows),
            "per_episode": rows,
        }

    tr_agg = _agg(tr_rows)
    ood_agg = _agg(ood_rows)
    return {
        "ok": (tr_agg["rpc_errors"] == 0 and ood_agg["rpc_errors"] == 0),
        "ast_ok": True,
        "ast_errors": [],
        "train_meta_fitness": tr_agg["meta_fitness"],
        "internal_ood_meta_fitness": ood_agg["meta_fitness"],
        "train": tr_agg,
        "internal_ood": ood_agg,
    }


def _save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    t0 = time.perf_counter()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    hygiene_start = check_hygiene()
    cleanroom_audit = run_cleanroom_audit()
    if not cleanroom_audit["clean"]:
        raise RuntimeError(f"Cleanroom/Domain-B audit failed: {cleanroom_audit}")

    source_locks: dict[str, str] = {}
    for k, p in SOURCE_RAW_PATHS.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required source artifact: {p}")
        source_locks[k] = _sha12_file(p)

    anchors = load_domain_a_empirical_anchors()
    episodes_by_split = build_12_replay_episodes(anchors)

    candidates: list[tuple[str, str, str]] = [
        ("m0_greedy", "meta_v0_greedy.py", META_V0_GREEDY_CODE),
        (
            "cand_m2_0_s1",
            "cand_m2_0_s1.py",
            extract_outermost_python(SOURCE_RAW_PATHS["m2_0_raw_call1"].read_text(encoding="utf-8")),
        ),
        (
            "cand_m2_0_s3",
            "cand_m2_0_s3.py",
            extract_outermost_python(SOURCE_RAW_PATHS["m2_0_raw_call3"].read_text(encoding="utf-8")),
        ),
        (
            "cand_m2_0_r1_s3",
            "cand_m2_0_r1_s3.py",
            SOURCE_RAW_PATHS["m2_0_r1_cand_s3"].read_text(encoding="utf-8").replace("\r\n", "\n"),
        ),
    ]

    print(f"[M2-0 0-API Formal Diagnostic] Evaluating 4 candidates (cap={MAX_META_AGENT_LINES_DIAG}L, 0 API)...", flush=True)
    results: dict[str, Any] = {}
    best_name = "m0_greedy"
    best_code = META_V0_GREEDY_CODE
    best_train = -1e9

    for name, fname, code in candidates:
        out_file = DIAG_DIR / fname
        out_file.write_text(code, encoding="utf-8")
        struct = inspect_meta_structure(code)
        ev1 = evaluate_with_calibrated_cap(code, episodes_by_split, max_lines=MAX_META_AGENT_LINES_DIAG)
        # Determinism check (run twice)
        ev2 = evaluate_with_calibrated_cap(code, episodes_by_split, max_lines=MAX_META_AGENT_LINES_DIAG)
        det_ok = (
            ev1["ok"]
            and ev2["ok"]
            and ev1["train_meta_fitness"] == ev2["train_meta_fitness"]
            and ev1["internal_ood_meta_fitness"] == ev2["internal_ood_meta_fitness"]
        )
        results[name] = {
            "path": str(out_file.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sha12": sha12_text(code),
            "deterministic_equal": det_ok,
            "structure": struct,
            **ev1,
        }
        print(
            f"  - {name:16s}: ok={ev1['ok']} det={det_ok} | "
            f"Train={ev1['train_meta_fitness']:6.2f} (val={ev1['train']['ood_final_mean']:5.2f}, "
            f"rej={ev1['train']['trap_avoidance_rate']*100:5.1f}%, syn={ev1['train']['stone_synergy_rate']*100:5.1f}%, "
            f"dp={ev1['train']['diag_prompt_quality']*100:5.1f}%) | "
            f"Hidden-OOD={ev1['internal_ood_meta_fitness']:6.2f} (val={ev1['internal_ood']['ood_final_mean']:5.2f}) | "
            f"L={struct['lines']} S={struct['ast_stmts']} helpers={struct['helper_func_count']}",
            flush=True,
        )
        # Select winner strictly by Train 6 meta_fitness (internal OOD never used for selection)
        if ev1["ok"] and det_ok and ev1["train_meta_fitness"] > best_train:
            best_train = ev1["train_meta_fitness"]
            best_name = name
            best_code = code

    best_path = DIAG_DIR / "meta_best_m2_0_diag.py"
    best_path.write_text(best_code, encoding="utf-8")

    m0_res = results["m0_greedy"]
    best_res = results[best_name]
    udiff = list(
        difflib.unified_diff(
            META_V0_GREEDY_CODE.splitlines(),
            best_code.splitlines(),
            fromfile="meta_v0_greedy.py",
            tofile="meta_best_m2_0_diag.py",
            lineterm="",
        )
    )

    hygiene_end = check_hygiene()
    report = {
        "schema_version": "m2_0_diag_0api_v1",
        "phase": "M2-0-DIAG-0API",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "external_api_calls": 0,
        "domain_b_touched": bool(cleanroom_audit["domain_b_touched"]),
        "calibrated_max_meta_agent_lines": MAX_META_AGENT_LINES_DIAG,
        "selection_rule": "strictly_train6_meta_fitness_only",
        "source_sha12_locks": source_locks,
        "domain_a_empirical_anchors": anchors,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "cleanroom_audit": cleanroom_audit,
        "candidates": results,
        "selected_winner": {
            "source_candidate": best_name,
            "frozen_path": str(best_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sha12": sha12_text(best_code),
            "train_meta_fitness": best_res["train_meta_fitness"],
            "internal_ood_meta_fitness": best_res["internal_ood_meta_fitness"],
            "train_gain_vs_m0": round(best_res["train_meta_fitness"] - m0_res["train_meta_fitness"], 4),
            "internal_ood_gain_vs_m0": round(
                best_res["internal_ood_meta_fitness"] - m0_res["internal_ood_meta_fitness"], 4
            ),
            "structure": best_res["structure"],
            "diff_vs_m0_lines": len(udiff),
        },
        "total_wall_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    _save_json_atomic(REPORT_PATH, report)
    rep_sha12 = _sha12_file(REPORT_PATH)
    print(
        f"\n[COMPLETE M2-0 0-API DIAG] Saved -> {REPORT_PATH.relative_to(ROOT_DIR)} (SHA12={rep_sha12}) | "
        f"winner={best_name} ({sha12_text(best_code)}) | "
        f"Train {m0_res['train_meta_fitness']:.2f} -> {best_res['train_meta_fitness']:.2f} | "
        f"Hidden-OOD {m0_res['internal_ood_meta_fitness']:.2f} -> {best_res['internal_ood_meta_fitness']:.2f} | "
        f"external_api_calls=0 | domain_b_touched={report['domain_b_touched']} | wall={report['total_wall_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
