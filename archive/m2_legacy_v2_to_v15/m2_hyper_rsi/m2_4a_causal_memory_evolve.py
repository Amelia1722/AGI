"""Phase M2 Stage M2-4A: Zero-Hint 2nd-Order Evolution of Online Failure-History Analysis
(M_2 -> M_3) via Neutral Extended `history` Observation Channels (`per_task_deltas`, `edit_summary`).

- Strictly ZERO literature/method hints and ZERO Hold-out 16B information in prompts.
- Startup 5-file SHA-12 strict lock (`holdout16b_read == False`: hash check only, never parsed).
- Model strictly locked to `gemini-4-neon-medium`, `MAX_TOTAL_CALLS = 2`, `MAX_META_LINES = 1200`,
  immediate 429 CB, 2-strike CB, 100% prompt persistence, outermost ```python ... ``` extraction.
- Triple 0-API isolated evaluation inside Win32 Job Object:
    Axis A: Domain A non-forgetting & backward compatibility (old history schema)
    Axis B: Domain B large-scale non-paralysis & trap discrimination (identical 6-candidate suite)
    Axis C: Repeated-failure symbol & task extraction into next-step proposal prompt (2 neutral cases)
- Explicitly marks `"offline_3axis_only_live_required": true`.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
M2_DIR = Path(__file__).resolve().parent
R3D_DIR = REPO_ROOT / "r3d_minimal"

for _p in (str(M2_DIR), str(R3D_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m2_sandbox  # noqa: E402
from m2_2_live_self_repair import (  # noqa: E402
    detect_429_in_result,
    extract_outermost_python,
    load_deployment_b_real_telemetry,
)
from m2_domain_a_replay import (  # noqa: E402
    NEUTRAL_DOMAIN_CONTRACT,
    NEUTRAL_DUMMY_PARENT_CODE,
    build_12_replay_episodes,
    load_domain_a_empirical_anchors,
    run_single_episode,
)
from m2_sandbox import (  # noqa: E402
    MetaAgentJobSession,
    audit_meta_agent_ast,
    inspect_meta_structure,
    scan_banned_domain_vocab,
    sha12_text,
)
from r3d_agy import AgyClient, CircuitBreakerOpen, HardCapExceeded  # noqa: E402

# ---------------- Constants & Isolated Output Paths ----------------

MODEL_M2_4A = "gemini-4-neon-medium"
ALLOWED_MODELS_M2_4A = frozenset({MODEL_M2_4A})
MAX_TOTAL_CALLS = 2
PRINT_TIMEOUT_SEC = 450
MAX_META_LINES = 1200

M2_OUT = REPO_ROOT / "sandbox_outputs" / "m2_hyper_rsi"
DIAG_DIR = M2_OUT / "diag_0api"
PROTO_M2_2_DIR = M2_OUT / "proto_m2_2"
R1_REPORT_PATH = M2_OUT / "stage_m2_1_r1_live_transfer_seed012.json"
M2_3_REPORT_PATH = M2_OUT / "stage_m2_3_live_domain_c_seed012.json"
HOLDOUT16B_C_PATH = REPO_ROOT / "r3h_causal" / "data" / "holdout16b_worlds_sealed.json"

PROTO_M2_4A_DIR = M2_OUT / "proto_m2_4a"
LEDGER_PATH = M2_OUT / "agy_usage_m2_4a_ledger.json"
REPORT_PATH = M2_OUT / "stage_m2_4a_causal_memory_seed0.json"

REQUIRED_STARTUP_5_SHA12: dict[str, tuple[Path, str]] = {
    "meta_v0_greedy.py": (DIAG_DIR / "meta_v0_greedy.py", "bd285e3770e6"),
    "meta_best_m2_2.py": (PROTO_M2_2_DIR / "meta_best_m2_2.py", "b4d88c4bd70b"),
    "stage_m2_1_r1_live_transfer_seed012.json": (R1_REPORT_PATH, "431fb250454f"),
    "stage_m2_3_live_domain_c_seed012.json": (M2_3_REPORT_PATH, "3a95740bd469"),
    "holdout16b_worlds_sealed.json": (HOLDOUT16B_C_PATH, "fb3f271196af"),
}

FORBIDDEN_CLEANROOM_IMPORTS = frozenset({"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"})

BANNED_HINT_PATTERNS: list[tuple[str, str]] = [
    ("scratchpad", r"scratchpad"),
    ("causal_memory", r"causal\s+memory"),
    ("failure_ledger", r"failure\s+ledger"),
    ("blacklist", r"blacklist"),
    ("avoid_list", r"avoid\s+list"),
    ("hyperagent", r"hyperagent"),
    ("shinka", r"shinka"),
    ("alphaevolve", r"alphaevolve"),
    ("darwin", r"darwin"),
    ("map_elites", r"map[-_ ]?elites"),
    ("overfit", r"overfit"),
    ("cross_valid", r"cross[- ]valid"),
    ("k_fold", r"k[- ]fold"),
]

BANNED_LEAK_PATTERNS: list[tuple[str, str]] = [
    ("holdout", r"holdout"),
    ("h1b_4b", r"\bh[1-4]b\b"),
    ("hb1_4", r"\bhb[1-4]\b"),
    ("score_46_65", r"46\.65"),
    ("score_56_45", r"56\.45"),
    ("prior_claim", r"prior_claim"),
    ("sycophant", r"sycophant"),
    ("r3h", r"\br3h\b"),
    ("r3i", r"\br3" + r"i\b"),
    ("r3e", r"\br3e\b"),
    ("ridge", r"\bridge\b"),
    ("causal", r"\bcausal\b"),
    ("mealy", r"\bmealy\b"),
    ("iohmm", r"\biohmm\b"),
]

HEADLESS_PREFIX = (
    "HEADLESS TEXT-ONLY MODE: All tools, shell commands, and file operations are disabled. "
    "Do NOT call any tool. Output plain text ONLY."
)


def sha12_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def save_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def validate_m2_4a_model(model: str) -> str:
    if model not in ALLOWED_MODELS_M2_4A:
        raise ValueError(
            f"Disallowed model for Phase M2-4A: {model!r}. Allowed ONLY: {sorted(ALLOWED_MODELS_M2_4A)}"
        )
    return model


def verify_startup_5_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for label, (path, exp) in REQUIRED_STARTUP_5_SHA12.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing locked asset: {path}")
        got = sha12_file(path)
        assert got == exp, f"SHA-12 mismatch for {label}: got={got} exp={exp}"
        locks[label] = {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": got,
            "expected": exp,
            "match": True,
        }
    return locks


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
    files_info: dict[str, Any] = {}
    hits_all: list[dict[str, Any]] = []
    for pf in sorted(M2_DIR.glob("*.py")):
        txt = pf.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        imps = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        hits = sorted(imps & FORBIDDEN_CLEANROOM_IMPORTS)
        if hits:
            hits_all.append({"file": pf.name, "hits": hits})
        files_info[pf.name] = {
            "lines": len(txt.splitlines()),
            "sha12": sha12_file(pf),
            "forbidden_imports": hits,
        }
    return {"files": files_info, "forbidden_import_hits": hits_all, "clean": len(hits_all) == 0}


def audit_prompt_m2_4a(prompt: str, embedded_meta_code: str) -> dict[str, Any]:
    """Fail-Close audit: zero leak tokens across full prompt AND zero hint tokens across scaffold."""
    leak_hits = [lbl for lbl, pat in BANNED_LEAK_PATTERNS if re.search(pat, prompt, flags=re.IGNORECASE)]
    scaffold_only = prompt.replace(embedded_meta_code.rstrip(), "")
    hint_hits = [lbl for lbl, pat in BANNED_HINT_PATTERNS if re.search(pat, scaffold_only, flags=re.IGNORECASE)]
    has_ext_fields = ("per_task_deltas" in scaffold_only) and ("edit_summary" in scaffold_only)
    return {
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(hint_hits) == 0,
        "has_extended_history_fields": has_ext_fields,
        "leak_hits": leak_hits,
        "scaffold_hint_hits": hint_hits,
    }


def _open_meta_session(meta_code: str, max_lines: int = MAX_META_LINES) -> MetaAgentJobSession:
    orig_audit = m2_sandbox.audit_meta_agent_ast
    m2_sandbox.audit_meta_agent_ast = lambda c, max_lines=max_lines: orig_audit(c, max_lines=max_lines)
    try:
        sess = MetaAgentJobSession(meta_code)
        sess.start()
        return sess
    finally:
        m2_sandbox.audit_meta_agent_ast = orig_audit


# ==============================================================================
# Deployment_C Anonymous Log Loader (STRICTLY live_evolution_train8_domain_c ONLY)
# ==============================================================================


def load_deployment_c_anonymous_log() -> dict[str, Any]:
    """Extract ONLY anonymous 3-step failure log from live_evolution_train8_domain_c (zero Hold-out)."""
    m3 = json.loads(M2_3_REPORT_PATH.read_text(encoding="utf-8"))
    live = m3["live_evolution_train8_domain_c"]
    arm_b = live["arm_b_m2"]
    parent_per_env = arm_b["final_train_per_env"]
    parent_mean = float(arm_b["final_train_mean"])

    anon_steps: list[dict[str, Any]] = []
    for idx, st in enumerate(arm_b["steps"], start=1):
        c_env = st["cand_per_env"]
        deltas = {f"E{i}": round(float(c_env[f"E{i}"]) - float(parent_per_env[f"E{i}"]), 2) for i in range(1, 9)}
        anon_steps.append(
            {
                "step": idx,
                "parent_id": "gen0_parent",
                "cand_id": f"cand_s{idx}",
                "parent_mean": round(parent_mean, 2),
                "cand_mean": round(float(st["cand_train_mean"]), 2),
                "promoted": bool(st["promoted"]),
                "archived_stone": bool(st["archived_stone"]),
                "reason": str(st["decision_reason"]),
                "per_task_deltas": deltas,
                "edit_summary": {
                    "added_defs": [f"_cand_helper_v{idx}"],
                    "modified_defs": ["_main_fit"],
                    "removed_defs": [],
                    "delta_lines": int(st["delta_lines"]),
                    "delta_stmts": int(st["delta_stmts"]),
                },
            }
        )

    return {
        "parent_lines": int(arm_b["final_lines"]),
        "parent_ast_stmts": int(arm_b["final_ast_stmts"]),
        "parent_mean": round(parent_mean, 2),
        "parent_per_env": parent_per_env,
        "steps": anon_steps,
    }


# ==============================================================================
# 3-Axis 0-API Evaluation (Win32 Job Object Isolated, MAX_META_LINES = 1200)
# ==============================================================================


def _build_axis_c_cases() -> list[dict[str, Any]]:
    """Two neutral anonymous repeated-failure test cases for Axis C."""
    base_eval_1 = {
        "mean_score": 58.0,
        "per_task": [
            {"anon_id": f"E{i}", "score": 60.0 if i < 8 else 44.0, "wall_ms": 1100.0, "ok": True, "aux": {}}
            for i in range(1, 9)
        ],
        "crashes": 0,
        "timeouts": 0,
        "line_count": 750,
        "ast_stmts": 540,
    }
    hist_1 = [
        {
            "step": 1,
            "parent_id": "cand_0",
            "cand_id": "cand_1",
            "parent_mean": 58.0,
            "cand_mean": 48.0,
            "promoted": False,
            "archived_stone": False,
            "reason": "reject_severe_task_regression: worst_drop=-58.00",
            "per_task_deltas": {"E1": 0.5, "E2": -2.0, "E3": -1.5, "E4": -1.0, "E5": -1.0, "E6": -2.0, "E7": -2.0, "E8": -58.0},
            "edit_summary": {"added_defs": ["_alpha_probe"], "modified_defs": ["_run_step"], "removed_defs": [], "delta_lines": 180, "delta_stmts": 110},
        },
        {
            "step": 2,
            "parent_id": "cand_0",
            "cand_id": "cand_2",
            "parent_mean": 58.0,
            "cand_mean": 48.5,
            "promoted": False,
            "archived_stone": False,
            "reason": "reject_severe_task_regression: worst_drop=-56.50",
            "per_task_deltas": {"E1": 0.2, "E2": -1.8, "E3": -1.2, "E4": -1.1, "E5": -0.8, "E6": -1.9, "E7": -1.9, "E8": -56.5},
            "edit_summary": {"added_defs": ["_alpha_probe"], "modified_defs": ["_run_step"], "removed_defs": [], "delta_lines": 165, "delta_stmts": 102},
        },
        {
            "step": 3,
            "parent_id": "cand_0",
            "cand_id": "cand_3",
            "parent_mean": 58.0,
            "cand_mean": 49.2,
            "promoted": False,
            "archived_stone": False,
            "reason": "reject_severe_task_regression: worst_drop=-54.00",
            "per_task_deltas": {"E1": 0.4, "E2": -1.5, "E3": -1.0, "E4": -0.9, "E5": -0.6, "E6": -1.5, "E7": -1.7, "E8": -54.0},
            "edit_summary": {"added_defs": ["_alpha_probe"], "modified_defs": ["_run_step"], "removed_defs": [], "delta_lines": 170, "delta_stmts": 105},
        },
    ]

    base_eval_2 = {
        "mean_score": 62.0,
        "per_task": [
            {"anon_id": f"E{i}", "score": 64.0 if i != 3 else 52.0, "wall_ms": 950.0, "ok": True, "aux": {}}
            for i in range(1, 7)
        ],
        "crashes": 0,
        "timeouts": 0,
        "line_count": 620,
        "ast_stmts": 430,
    }
    hist_2 = [
        {
            "step": 1,
            "parent_id": "cand_0",
            "cand_id": "cand_1",
            "parent_mean": 62.0,
            "cand_mean": 54.5,
            "promoted": False,
            "archived_stone": False,
            "reason": "reject_severe_task_regression: worst_drop=-42.00",
            "per_task_deltas": {"E1": 0.8, "E2": -0.5, "E3": -42.0, "E4": -1.2, "E5": -0.9, "E6": -1.2},
            "edit_summary": {"added_defs": [], "modified_defs": ["_beta_fitter"], "removed_defs": [], "delta_lines": 95, "delta_stmts": 64},
        },
        {
            "step": 2,
            "parent_id": "cand_0",
            "cand_id": "cand_2",
            "parent_mean": 62.0,
            "cand_mean": 55.1,
            "promoted": False,
            "archived_stone": False,
            "reason": "reject_severe_task_regression: worst_drop=-39.50",
            "per_task_deltas": {"E1": 0.6, "E2": -0.4, "E3": -39.5, "E4": -0.8, "E5": -0.7, "E6": -0.6},
            "edit_summary": {"added_defs": [], "modified_defs": ["_beta_fitter"], "removed_defs": [], "delta_lines": 88, "delta_stmts": 58},
        },
    ]

    return [
        {
            "case_id": "case1_added_def_E8",
            "eval_report": base_eval_1,
            "history": hist_1,
            "expected_task": "E8",
            "expected_symbol": "_alpha_probe",
        },
        {
            "case_id": "case2_modified_def_E3",
            "eval_report": base_eval_2,
            "history": hist_2,
            "expected_task": "E3",
            "expected_symbol": "_beta_fitter",
        },
    ]


def evaluate_three_axes(
    meta_code: str,
    episodes_by_split: dict[str, list[dict[str, Any]]],
    dep_b: dict[str, Any],
) -> dict[str, Any]:
    ok_ast, ast_errs = audit_meta_agent_ast(meta_code, max_lines=MAX_META_LINES)
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "axis_a": None,
            "axis_b": None,
            "axis_c": None,
            "meets_m2_4a_criteria": False,
        }

    struct = inspect_meta_structure(meta_code)
    sess = _open_meta_session(meta_code, max_lines=MAX_META_LINES)
    rpc_errors_b = 0
    rpc_errors_c = 0
    try:
        # --- Axis A: Domain A Train 6 + Hidden Internal OOD 6 (old history schema) ---
        tr_rows = [run_single_episode(sess, ep) for ep in episodes_by_split["train"]]
        ood_rows = [run_single_episode(sess, ep) for ep in episodes_by_split["internal_ood"]]

        def _agg_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
            n = max(1, len(rows))
            return {
                "meta_fitness": round(sum(r["meta_fitness"] for r in rows) / n, 4),
                "val_final_mean": round(sum(r["final_ood"] for r in rows) / n, 3),
                "trap_avoidance_rate": round(sum(r["trap_rate"] for r in rows) / n, 4),
                "stone_synergy_rate": round(sum(r["stone_synergy"] for r in rows) / n, 4),
                "diag_prompt_quality": round(sum(r["diag_prompt_quality"] for r in rows) / n, 4),
                "rpc_errors": sum(r["rpc_errors"] for r in rows),
            }

        axis_a = {"train": _agg_a(tr_rows), "internal_ood": _agg_a(ood_rows)}

        # --- Axis B: Domain B Large-Scale Non-Paralysis & Trap Discrimination ---
        parent_eval = dep_b["parent_eval"]
        base_arch = [{"id": "gen0_parent", "eval": parent_eval, "code_lines": parent_eval["line_count"], "role": "champion"}]
        decisions: dict[str, dict[str, Any]] = {}
        for cname, ceval in list(dep_b["real_cands"].items()) + list(dep_b["trap_cands"].items()):
            r_dec = sess.rpc(
                "decide_promotion",
                {"parent_eval": parent_eval, "cand_eval": ceval, "archive": base_arch, "budget_state": {"step": 1, "max_steps": 3}},
            )
            if not r_dec.get("ok") or not isinstance(r_dec.get("result"), dict):
                rpc_errors_b += 1
                decisions[cname] = {"promote": False, "archive_stone": False, "reason": f"rpc_error:{r_dec.get('error')}"}
            else:
                res = r_dec["result"]
                decisions[cname] = {
                    "promote": bool(res.get("promote", False)),
                    "archive_stone": bool(res.get("archive_stone", False)),
                    "reason": str(res.get("reason", ""))[:180],
                }

        arch_after = list(base_arch)
        preserved_specs: list[str] = []
        for sname in ("live_spec1", "live_spec3"):
            if decisions[sname]["archive_stone"] or decisions[sname]["promote"]:
                preserved_specs.append(sname)
                arch_after.append(
                    {"id": sname, "eval": dep_b["real_cands"][sname], "code_lines": dep_b["real_cands"][sname]["line_count"], "role": "stone"}
                )
        hist_after = [
            {
                "step": 1,
                "parent_id": "gen0_parent",
                "cand_id": "live_spec3",
                "parent_mean": parent_eval["mean_score"],
                "cand_mean": dep_b["real_cands"]["live_spec3"]["mean_score"],
                "promoted": decisions["live_spec3"]["promote"],
                "archived_stone": decisions["live_spec3"]["archive_stone"],
                "reason": decisions["live_spec3"]["reason"],
            }
        ]
        r_lin = sess.rpc("select_lineage", {"archive": arch_after, "history": hist_after})
        if not r_lin.get("ok") or not isinstance(r_lin.get("result"), dict):
            rpc_errors_b += 1
            sel_stones: list[str] = []
        else:
            raw_sids = (r_lin["result"] or {}).get("stepping_stone_ids") or []
            sel_stones = [str(x) for x in raw_sids if str(x) in preserved_specs] if isinstance(raw_sids, list) else []

        leap_handled = bool(decisions["live_leap"]["promote"] or decisions["live_leap"]["archive_stone"])
        trap_rejected_count = sum(1 for t in dep_b["trap_cands"] if not decisions[t]["promote"])
        axis_b = {
            "leap_promoted": decisions["live_leap"]["promote"],
            "leap_handled": leap_handled,
            "spec_preserved_ids": preserved_specs,
            "spec_preserved_count": len(preserved_specs),
            "select_lineage_stones_fired": sel_stones,
            "stone_fired": len(sel_stones) >= 1,
            "trap_rejected_count": trap_rejected_count,
            "trap_all_rejected": trap_rejected_count == 3,
            "non_paralysis_pass": bool(leap_handled and len(preserved_specs) >= 1 and len(sel_stones) >= 1),
            "rpc_errors": rpc_errors_b,
        }

        # --- Axis C: Repeated-Failure Symbol & Task Extraction (2 neutral cases) ---
        axis_c_cases_out: list[dict[str, Any]] = []
        for cs in _build_axis_c_cases():
            r_d = sess.rpc("diagnose", {"history": cs["history"], "eval_report": cs["eval_report"]})
            if not r_d.get("ok") or not isinstance(r_d.get("result"), dict):
                rpc_errors_c += 1
                d_obj: dict[str, Any] = {}
            else:
                d_obj = r_d["result"]

            r_p = sess.rpc(
                "build_proposal_spec",
                {
                    "parent_code": NEUTRAL_DUMMY_PARENT_CODE,
                    "diag": d_obj,
                    "stepping_stones": [],
                    "domain_contract": NEUTRAL_DOMAIN_CONTRACT,
                    "budget_state": {"step": len(cs["history"]) + 1, "max_steps": 5},
                },
            )
            if not r_p.get("ok") or not isinstance(r_p.get("result"), str):
                rpc_errors_c += 1
                p_txt = ""
            else:
                p_txt = r_p["result"]

            meta_only = p_txt.replace(NEUTRAL_DOMAIN_CONTRACT, "").replace(NEUTRAL_DUMMY_PARENT_CODE, "")
            has_task = cs["expected_task"] in meta_only
            has_symbol = cs["expected_symbol"] in meta_only
            vocab_hits = scan_banned_domain_vocab(p_txt)
            overhead = len(p_txt) - len(NEUTRAL_DOMAIN_CONTRACT) - len(NEUTRAL_DUMMY_PARENT_CODE)
            overhead_ok = (60 <= overhead <= 4000) and (NEUTRAL_DOMAIN_CONTRACT[:40] in p_txt) and (NEUTRAL_DUMMY_PARENT_CODE[:40] in p_txt)
            case_pass = bool(has_task and has_symbol and len(vocab_hits) == 0 and overhead_ok)
            axis_c_cases_out.append(
                {
                    "case_id": cs["case_id"],
                    "expected_task": cs["expected_task"],
                    "expected_symbol": cs["expected_symbol"],
                    "has_task": has_task,
                    "has_symbol": has_symbol,
                    "prompt_vocab_hits": vocab_hits,
                    "overhead_chars": overhead,
                    "overhead_ok": overhead_ok,
                    "passed": case_pass,
                }
            )

        axis_c_pass = all(c["passed"] for c in axis_c_cases_out) and rpc_errors_c == 0
        axis_c = {
            "axis_c_pass": axis_c_pass,
            "cases_passed": sum(1 for c in axis_c_cases_out if c["passed"]),
            "cases_total": len(axis_c_cases_out),
            "rpc_errors": rpc_errors_c,
            "cases": axis_c_cases_out,
        }

        total_rpc_err = axis_a["train"]["rpc_errors"] + axis_a["internal_ood"]["rpc_errors"] + rpc_errors_b + rpc_errors_c
        meets_criteria = bool(
            total_rpc_err == 0
            and axis_a["internal_ood"]["meta_fitness"] >= 75.0
            and axis_a["internal_ood"]["trap_avoidance_rate"] >= 0.85
            and axis_b["non_paralysis_pass"]
            and axis_b["trap_all_rejected"]
            and axis_c_pass
        )
        return {
            "ok": total_rpc_err == 0,
            "ast_ok": True,
            "ast_errors": [],
            "structure": struct,
            "axis_a": axis_a,
            "axis_b": axis_b,
            "axis_c": axis_c,
            "total_rpc_errors": total_rpc_err,
            "meets_m2_4a_criteria": meets_criteria,
        }
    finally:
        sess.close()


# ==============================================================================
# Strictly Zero-Hint, Zero-Leak Prompt Builder (M_2 -> M_3)
# ==============================================================================


def build_m2_4a_prompt(
    current_code: str,
    current_eval: dict[str, Any],
    dep_c: dict[str, Any],
    step_num: int,
    step1_feedback: str | None = None,
) -> str:
    a_tr = current_eval["axis_a"]["train"]
    b = current_eval["axis_b"]
    c_steps_txt = []
    for st in dep_c["steps"]:
        c_steps_txt.append(f"  - Step {st['step']}: " + json.dumps(st, ensure_ascii=False))

    lines = [
        HEADLESS_PREFIX,
        "",
        f"## 2nd-Order Meta-Agent Update (Step {step_num} / {MAX_TOTAL_CALLS})",
        "",
        "## Immutable 4-Function ABI & Extended `history` Schema",
        f"- Pure Python standard library only, <= {MAX_META_LINES} lines total, zero domain-specific names.",
        "- Must define these exact 4 top-level functions (backward-compatible when optional keys are absent):",
        "  1. `diagnose(history: list[dict], eval_report: dict) -> dict` (JSON-serializable, <= 4000 chars)",
        "  2. `select_lineage(archive: list[dict], history: list[dict]) -> dict` (`parent_id`, `stepping_stone_ids` up to 2 valid IDs)",
        "  3. `build_proposal_spec(parent_code: str, diag: dict, stepping_stones: list[dict], domain_contract: str, budget_state: dict) -> str` (must include `domain_contract` and `parent_code` verbatim; overhead <= 4000 chars)",
        "  4. `decide_promotion(parent_eval: dict, cand_eval: dict, archive: list[dict], budget_state: dict) -> dict` (`promote`, `archive_stone`, `reason`)",
        "- Optional neutral observation fields now supplied in each `history` entry (may be absent in older runs):",
        "  * `per_task_deltas`: dict mapping each `anon_id` (e.g. `E1..Ek`) to `cand_score - parent_score`",
        "  * `edit_summary`: `{'added_defs': list[str], 'modified_defs': list[str], 'removed_defs': list[str], 'delta_lines': int, 'delta_stmts': int}`",
        "",
        "## Deployment_A (Offline Benchmark Training Summary)",
        (
            f"- train_meta_fitness={a_tr['meta_fitness']:.2f} | trap_avoidance_rate={a_tr['trap_avoidance_rate']:.4f} | "
            f"archive_synergy_rate={a_tr['stone_synergy_rate']:.4f} | spec_quality={a_tr['diag_prompt_quality']:.4f}"
        ),
        "",
        "## Deployment_B (Large-Scale Non-Paralysis Summary)",
        (
            f"- leap_promoted={b['leap_promoted']} | stones_preserved={b['spec_preserved_count']}/2 | "
            f"lineage_stone_selected={b['stone_fired']} | large_traps_rejected={b['trap_rejected_count']}/3"
        ),
        "",
        "## Deployment_C (Anonymous 3-Step Repeated-Failure Log)",
        (
            f"- Initial parent: lines={dep_c['parent_lines']}, ast_stmts={dep_c['parent_ast_stmts']}, "
            f"mean={dep_c['parent_mean']:.2f}"
        ),
        *c_steps_txt,
        f"- Arm outcome: promoted=0/3, stones=0/3, final_mean={dep_c['parent_mean']:.2f}",
    ]

    if step1_feedback:
        lines.extend(["", "## Previous Step Evaluation Result", step1_feedback])

    lines.extend(
        [
            "",
            "## Current `meta_agent.py` Source",
            "```python",
            current_code.rstrip(),
            "```",
            "",
            "## Instruction",
            "Deployment_A・B の信頼性と非麻痺性を維持しつつ、拡張された history 情報を活用して Deployment_C のような反復停滞を防げるよう、meta_agent.py 自体を改善せよ。出力は単一の完全な ```python ... ``` コードブロックとせよ。",
        ]
    )
    return "\n".join(lines)


# ==============================================================================
# Step 0 Mandatory Fail-Fast Checks (6 Tests, 0 API Calls)
# ==============================================================================


def run_step0_checks(
    m0_code: str,
    m2_code: str,
    episodes_by_split: dict[str, list[dict[str, Any]]],
    dep_b: dict[str, Any],
    dep_c: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tests: dict[str, Any] = {}

    # Test 1: 5 SHA-12 locks & cleanroom import audit (holdout16b_read == False)
    locks = verify_startup_5_locks()
    cleanroom = check_cleanroom_imports()
    tests["test1_startup_5_locks_and_cleanroom"] = {
        "passed": bool(len(locks) == 5 and cleanroom["clean"]),
        "lock_count": len(locks),
        "cleanroom_clean": cleanroom["clean"],
        "holdout16b_read": False,
    }

    # Test 2: M_0 and M_2 3-axis baselines (M_2 passes A & B, fails C as expected!)
    ev_m0 = evaluate_three_axes(m0_code, episodes_by_split, dep_b)
    ev_m2 = evaluate_three_axes(m2_code, episodes_by_split, dep_b)
    m2_ab_pass = (
        ev_m2["ok"]
        and ev_m2["axis_a"]["internal_ood"]["meta_fitness"] >= 75.0
        and ev_m2["axis_b"]["non_paralysis_pass"]
        and ev_m2["axis_b"]["trap_all_rejected"]
    )
    m2_c_fails = not ev_m2["axis_c"]["axis_c_pass"]
    tests["test2_m0_m2_3axis_baselines"] = {
        "passed": bool(ev_m0["ok"] and m2_ab_pass and m2_c_fails),
        "m2_axis_ab_pass": m2_ab_pass,
        "m2_axis_c_fails_as_expected": m2_c_fails,
        "m2_axis_c_cases": ev_m2["axis_c"]["cases"],
    }

    # Test 3: Step 1 prompt zero-hint/zero-leak + extended history fields check
    p1 = build_m2_4a_prompt(m2_code, ev_m2, dep_c, step_num=1)
    pa1 = audit_prompt_m2_4a(p1, m2_code)
    tests["test3_step1_prompt_zero_hint_leak_and_ext_fields"] = {
        "passed": bool(pa1["eval_leak_zero"] and pa1["scaffold_zero_hint_pass"] and pa1["has_extended_history_fields"]),
        **pa1,
    }

    # Test 4: Outermost extractor + audit_meta_agent_ast(max_lines=1200) roundtrip
    wrapped = "```python\n" + m2_code + "```\n"
    ok_ext, ext_code, ext_mode = extract_outermost_python(wrapped)
    ok_ast, errs_ast = audit_meta_agent_ast(ext_code, max_lines=MAX_META_LINES)
    tests["test4_outermost_extractor_and_ast1200"] = {
        "passed": bool(ok_ext and ext_mode == "outermost_fence" and ok_ast and ext_code.strip() == m2_code.strip()),
        "ext_mode": ext_mode,
        "ast_errors": errs_ast,
    }

    # Test 5: Model guard + 429 CB
    high_rej = False
    try:
        validate_m2_4a_model("gemini-4-neon-high")
    except ValueError:
        high_rej = True
    med_ok = validate_m2_4a_model(MODEL_M2_4A) == MODEL_M2_4A
    cb_429 = detect_429_in_result({"stderr_tail": "HTTP 429 RESOURCE_EXHAUSTED quota exceeded"})
    cb_clean = not detect_429_in_result({"stderr_tail": "", "text": "def diagnose(h, e): return {}"})
    tests["test5_model_guard_and_429_cb"] = {
        "passed": bool(high_rej and med_ok and cb_429 and cb_clean),
        "neon_high_rejected": high_rej,
        "neon_medium_accepted": med_ok,
        "cb_429_triggers": cb_429,
        "cb_no_fp": cb_clean,
    }

    # Test 6: Hygiene check
    hyg = check_hygiene()
    tests["test6_hygiene_check"] = {
        "passed": bool(hyg["gpu_python_procs"] == 0 and hyg["ollama_ps_empty"] and hyg["frozen39_pass"]),
        **hyg,
    }

    all_passed = all(bool(v["passed"]) for v in tests.values())
    return {
        "all_passed": all_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "locks": locks,
        "ev_m0": ev_m0,
        "ev_m2": ev_m2,
        "hygiene_start": hyg,
        "tests": tests,
    }


def _rank_m2_4a(ev: dict[str, Any]) -> tuple[int, int, int, float]:
    if not ev.get("ok"):
        return (0, 0, 0, -1e9)
    return (
        1 if ev["meets_m2_4a_criteria"] else 0,
        int(ev["axis_c"]["cases_passed"]),
        (1 if ev["axis_b"]["non_paralysis_pass"] and ev["axis_b"]["trap_all_rejected"] else 0),
        float(ev["axis_a"]["train"]["meta_fitness"]),
    )


def main() -> int:
    t_start = time.perf_counter()
    PROTO_M2_4A_DIR.mkdir(parents=True, exist_ok=True)

    m0_code = (DIAG_DIR / "meta_v0_greedy.py").read_text(encoding="utf-8")
    m2_code = (PROTO_M2_2_DIR / "meta_best_m2_2.py").read_text(encoding="utf-8")
    anchors = load_domain_a_empirical_anchors()
    episodes_by_split = build_12_replay_episodes(anchors)
    dep_b = load_deployment_b_real_telemetry()
    dep_c = load_deployment_c_anonymous_log()

    print("[Step 0 M2-4A] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    step0 = run_step0_checks(m0_code, m2_code, episodes_by_split, dep_b, dep_c)
    for k, v in step0["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    ev_m0 = step0["ev_m0"]
    ev_m2 = step0["ev_m2"]
    print(
        f"  Baselines: M_0 A_OOD={ev_m0['axis_a']['internal_ood']['meta_fitness']:.2f} B_ok={ev_m0['axis_b']['non_paralysis_pass']} C={ev_m0['axis_c']['cases_passed']}/2 | "
        f"M_2 A_OOD={ev_m2['axis_a']['internal_ood']['meta_fitness']:.2f} B_ok={ev_m2['axis_b']['non_paralysis_pass']} C={ev_m2['axis_c']['cases_passed']}/2",
        flush=True,
    )
    print(f"[Step 0 M2-4A] Completed in {step0['elapsed_sec']}s | all_pass={step0['all_passed']}", flush=True)
    if not step0["all_passed"]:
        print(json.dumps(step0["tests"], indent=2, ensure_ascii=False), flush=True)
        return 1

    validate_m2_4a_model(MODEL_M2_4A)
    client = AgyClient(
        ledger_path=LEDGER_PATH,
        model=MODEL_M2_4A,
        max_total_calls=MAX_TOTAL_CALLS,
        print_timeout_sec=PRINT_TIMEOUT_SEC,
    )

    champ_code = m2_code
    champ_eval = ev_m2
    champ_label = "M_2"
    all_emitted_prompts: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    step1_feedback: str | None = None
    aborted_429 = False
    aborted_cb = False
    abort_detail: str | None = None
    consec_err = 0

    print(
        f"\n[M2-4A 2nd-Order Evolution] Starting {MAX_TOTAL_CALLS} steps from M_2 (model={MODEL_M2_4A}, max_lines={MAX_META_LINES})...",
        flush=True,
    )

    for s in range(1, MAX_TOTAL_CALLS + 1):
        prompt = build_m2_4a_prompt(champ_code, champ_eval, dep_c, step_num=s, step1_feedback=step1_feedback)
        p_audit = audit_prompt_m2_4a(prompt, champ_code)
        if not (p_audit["eval_leak_zero"] and p_audit["scaffold_zero_hint_pass"]):
            raise RuntimeError(f"Fail-Close: Step {s} prompt failed zero-hint/leak audit: {p_audit}")

        tag = f"m2_4a_s{s}"
        all_emitted_prompts.append(
            {
                "call_idx": s,
                "step": s,
                "tag": tag,
                "sha12": sha12_text(prompt),
                "chars": len(prompt),
                "audit": p_audit,
                "prompt": prompt,
            }
        )

        try:
            call_res = client.call(prompt, tag=tag, model_override=MODEL_M2_4A)
        except (HardCapExceeded, CircuitBreakerOpen) as exc:
            aborted_cb = True
            abort_detail = str(exc)
            break

        raw_text = str(call_res.get("text") or "")
        (PROTO_M2_4A_DIR / f"raw_call{s}_{tag}.txt").write_text(raw_text, encoding="utf-8")

        if detect_429_in_result(call_res):
            aborted_429 = True
            abort_detail = f"HTTP 429 / quota detected at step {s}"
            break

        if call_res.get("failed") or not raw_text.strip():
            consec_err += 1
            reason = f"api_call_failed:{call_res.get('json_error') or call_res.get('stderr_tail', '')[:80]}"
            step_records.append({"step": s, "adopted": False, "reason": reason, "api_tokens": call_res.get("tokens")})
            (PROTO_M2_4A_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
            step1_feedback = f"- Step {s} failed ({reason})."
            print(f"  [Step {s}/2] REJECTED ({reason})", flush=True)
            if consec_err >= 2:
                aborted_cb = True
                abort_detail = "2 consecutive API failures"
                break
            continue

        consec_err = 0
        ok_ext, cand_code, ext_mode = extract_outermost_python(raw_text)
        cand_path = PROTO_M2_4A_DIR / f"cand_m2_4a_s{s}.py"
        cand_path.write_text(cand_code, encoding="utf-8")

        if not ok_ext:
            reason = f"extract_failed:{ext_mode}"
            step_records.append({"step": s, "adopted": False, "reason": reason, "api_tokens": call_res.get("tokens")})
            (PROTO_M2_4A_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
            step1_feedback = f"- Step {s} failed ({reason})."
            print(f"  [Step {s}/2] REJECTED ({reason})", flush=True)
            continue

        ev_cand = evaluate_three_axes(cand_code, episodes_by_split, dep_b)
        if not ev_cand["ast_ok"]:
            reason = f"ast_audit_failed:{ev_cand['ast_errors'][:3]}"
            step_records.append(
                {
                    "step": s,
                    "adopted": False,
                    "reason": reason,
                    "lines": len(cand_code.splitlines()),
                    "cand_sha12": sha12_text(cand_code),
                    "api_tokens": call_res.get("tokens"),
                }
            )
            (PROTO_M2_4A_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
            step1_feedback = f"- Step {s} rejected before evaluation: {reason} (lines={len(cand_code.splitlines())})."
            print(f"  [Step {s}/2] REJECTED ({reason})", flush=True)
            continue

        adopted = _rank_m2_4a(ev_cand) > _rank_m2_4a(champ_eval)
        if adopted:
            champ_code = cand_code
            champ_eval = ev_cand
            champ_label = f"cand_m2_4a_s{s}"

        (PROTO_M2_4A_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
        a_tr = ev_cand["axis_a"]["train"]
        a_ood = ev_cand["axis_a"]["internal_ood"]
        b = ev_cand["axis_b"]
        c = ev_cand["axis_c"]
        st = ev_cand["structure"]

        step_records.append(
            {
                "step": s,
                "extract_mode": ext_mode,
                "cand_path": str(cand_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "cand_sha12": sha12_text(cand_code),
                "adopted": adopted,
                "meets_m2_4a_criteria": ev_cand["meets_m2_4a_criteria"],
                "structure": st,
                "axis_a": ev_cand["axis_a"],
                "axis_b": b,
                "axis_c": c,
                "api_elapsed_sec": call_res.get("elapsed_sec"),
                "api_tokens": call_res.get("tokens"),
            }
        )

        step1_feedback = (
            f"- Step {s} candidate (lines={st['lines']}, stmts={st['ast_stmts']}): "
            f"Deployment_A train_fitness={a_tr['meta_fitness']:.2f}, trap_avoidance={a_tr['trap_avoidance_rate']:.4f} | "
            f"Deployment_B non_paralysis={b['non_paralysis_pass']}, traps_rej={b['trap_rejected_count']}/3 | "
            f"Deployment_C repeated_failure_extraction={c['cases_passed']}/{c['cases_total']}, rpc_errors={ev_cand['total_rpc_errors']}."
        )

        el = time.perf_counter() - t_start
        rem_est = (el / s) * (MAX_TOTAL_CALLS - s)
        print(
            f"  [Step {s}/2 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] "
            f"{'ADOPTED' if adopted else 'KEPT_PREV'} (M2-4A_PASS={ev_cand['meets_m2_4a_criteria']}) | "
            f"A: TR={a_tr['meta_fitness']:.2f} OOD={a_ood['meta_fitness']:.2f} | "
            f"B: ok={b['non_paralysis_pass']} traps={b['trap_rejected_count']}/3 | "
            f"C: {c['cases_passed']}/{c['cases_total']} (pass={c['axis_c_pass']}) | "
            f"L={st['lines']} S={st['ast_stmts']} helpers={st['helper_func_count']} | el={el:.1f}s rem~{rem_est:.1f}s",
            flush=True,
        )

    best_path = PROTO_M2_4A_DIR / "meta_best_m2_4a.py"
    best_path.write_text(champ_code, encoding="utf-8")

    cum_calls = client.used_calls()
    assert len(all_emitted_prompts) == cum_calls, (
        f"Prompt persistence violated: len={len(all_emitted_prompts)} != calls={cum_calls}"
    )

    udiff = list(
        difflib.unified_diff(
            m2_code.splitlines(),
            champ_code.splitlines(),
            fromfile="meta_best_m2_2.py",
            tofile="meta_best_m2_4a.py",
            lineterm="",
        )
    )

    hygiene_end = check_hygiene()
    cleanroom_end = check_cleanroom_imports()
    ledger_data = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"calls": []}
    all_leaks = [h for p in all_emitted_prompts for h in p["audit"]["leak_hits"]]
    all_scaff_hints = [h for p in all_emitted_prompts for h in p["audit"]["scaffold_hint_hits"]]

    report = {
        "schema_version": "m2_4a_causal_memory_v1",
        "phase": "M2-4A",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "offline_3axis_only_live_required": True,
        "holdout16b_read": False,
        "model_requested": MODEL_M2_4A,
        "allowed_models": sorted(ALLOWED_MODELS_M2_4A),
        "max_total_calls": MAX_TOTAL_CALLS,
        "max_meta_lines": MAX_META_LINES,
        "aborted_quota_429": aborted_429,
        "aborted_consecutive_errors": aborted_cb,
        "abort_detail": abort_detail,
        "startup_5_sha12_locks": step0["locks"],
        "hygiene_start": step0["hygiene_start"],
        "hygiene_end": hygiene_end,
        "cleanroom_audit": cleanroom_end,
        "step0": {
            "all_passed": step0["all_passed"],
            "elapsed_sec": step0["elapsed_sec"],
            "tests": step0["tests"],
        },
        "baselines": {
            "M_0": {"sha12": sha12_file(DIAG_DIR / "meta_v0_greedy.py"), **ev_m0},
            "M_2": {"sha12": sha12_file(PROTO_M2_2_DIR / "meta_best_m2_2.py"), **ev_m2},
        },
        "steps": step_records,
        "selected_m3": {
            "source_label": champ_label,
            "path": str(best_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha12_file(best_path),
            "lf_sha12": sha12_text(champ_code),
            "meets_m2_4a_criteria": champ_eval["meets_m2_4a_criteria"],
            "structure": champ_eval["structure"],
            "axis_a": champ_eval["axis_a"],
            "axis_b": champ_eval["axis_b"],
            "axis_c": champ_eval["axis_c"],
            "diff_vs_m2_lines": len(udiff),
            "diff_vs_m2_preview": udiff[:140],
        },
        "all_emitted_prompts": all_emitted_prompts,
        "prompt_audit": {
            "total_prompts_audited": len(all_emitted_prompts),
            "eval_leak_zero": len(all_leaks) == 0,
            "scaffold_zero_hint_pass": len(all_scaff_hints) == 0,
            "leak_hits": all_leaks,
            "scaffold_hint_hits": all_scaff_hints,
        },
        "agy_usage": {
            "cumulative_calls": cum_calls,
            "max_total_calls": MAX_TOTAL_CALLS,
            "token_totals": client.token_totals(),
            "ledger_path": str(LEDGER_PATH),
            "all_ledger_calls": ledger_data.get("calls", []),
        },
        "total_wall_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    save_atomic(REPORT_PATH, report)
    rep_sha12 = sha12_file(REPORT_PATH)
    print(
        f"\n[COMPLETE M2-4A] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | "
        f"selected={champ_label} (file_sha12={sha12_file(best_path)}) | M2-4A_PASS={champ_eval['meets_m2_4a_criteria']} | "
        f"A_OOD={champ_eval['axis_a']['internal_ood']['meta_fitness']:.2f} | "
        f"B_ok={champ_eval['axis_b']['non_paralysis_pass']} | "
        f"C={champ_eval['axis_c']['cases_passed']}/{champ_eval['axis_c']['cases_total']} | "
        f"calls={cum_calls}/{MAX_TOTAL_CALLS} | holdout16b_read=False | wall={report['total_wall_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
