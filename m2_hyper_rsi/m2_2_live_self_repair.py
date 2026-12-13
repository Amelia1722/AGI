"""Phase M2 Stage M2-2: Zero-Hint 2nd-Order Self-Repair of meta_agent.py (M_1 -> M_2)
from Anonymous Live Paralysis Telemetry (Deployment_B) + Offline Domain A Metrics (Deployment_A).

- Strictly ZERO algorithmic/literature hints and ZERO Hold-out 16B information in prompts.
- Startup 4-file SHA-12 strict lock (`holdout16b_read == False`: hash check only, never parsed).
- Model strictly locked to `gemini-4-neon-medium`, `MAX_TOTAL_CALLS = 2`, immediate 429 CB,
  100% prompt persistence, outermost ```python ... ``` extraction (`MAX_META_LINES = 1000`).
- Dual 0-API isolated evaluation inside Win32 Job Object:
    Axis A: Domain A non-forgetting & trap avoidance (`m2_domain_a_replay.py`, Train 6 + hidden OOD 6)
    Axis B: Large-scale real live candidate non-paralysis & trap discrimination (3 real live + 3 traps)
- Explicitly marks `"offline_repair_only_unseen_live_required": true` (M2-2 alone does NOT certify M2).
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

MODEL_M2_2 = "gemini-4-neon-medium"
ALLOWED_MODELS_M2_2 = frozenset({MODEL_M2_2})
MAX_TOTAL_CALLS = 2
PRINT_TIMEOUT_SEC = 450
MAX_META_LINES = 1000

M2_OUT = REPO_ROOT / "sandbox_outputs" / "m2_hyper_rsi"
DIAG_DIR = M2_OUT / "diag_0api"
R1_REPORT_PATH = M2_OUT / "stage_m2_1_r1_live_transfer_seed012.json"
HOLDOUT16B_PATH = REPO_ROOT / "r3i_symbolic" / "data" / "holdout16b_sym_worlds_sealed.json"

PROTO_M2_2_DIR = M2_OUT / "proto_m2_2"
LEDGER_PATH = M2_OUT / "agy_usage_m2_2_ledger.json"
REPORT_PATH = M2_OUT / "stage_m2_2_live_self_repair_seed0.json"

REQUIRED_STARTUP_4_SHA12: dict[str, tuple[Path, str]] = {
    "meta_v0_greedy.py": (DIAG_DIR / "meta_v0_greedy.py", "bd285e3770e6"),
    "cand_m2_0_r1_s3.py": (DIAG_DIR / "cand_m2_0_r1_s3.py", "f3bec03e7747"),
    "stage_m2_1_r1_live_transfer_seed012.json": (R1_REPORT_PATH, "431fb250454f"),
    "holdout16b_sym_worlds_sealed.json": (HOLDOUT16B_PATH, "156563a22dd0"),
}

FORBIDDEN_CLEANROOM_IMPORTS = frozenset({"rsi", "core", "envs", "audit", "r3c_minimal", "pickle"})

# Strict banned hint tokens (checked on scaffold/instructions) & leak tokens (checked on full prompt)
BANNED_HINT_TOKENS: list[tuple[str, str]] = [
    ("hyperagent", r"hyperagent"),
    ("shinka", r"shinka"),
    ("alphaevolve", r"alphaevolve"),
    ("darwin", r"darwin"),
    ("map_elites", r"map[-_ ]?elites"),
    ("scratchpad", r"scratchpad"),
    ("relative_ratio", r"relative\s+ratio"),
    ("scale_invariant", r"scale[- ]invariant"),
    ("percentage", r"percentage"),
    ("percent", r"percent"),
    ("non_killing", r"non[- ]killing"),
    ("relax", r"\brelax\w*\b"),
    ("overfit", r"overfit"),
    ("cross_valid", r"cross[- ]valid"),
    ("k_fold", r"k[- ]fold"),
]

BANNED_LEAK_TOKENS: list[tuple[str, str]] = [
    ("holdout", r"holdout"),
    ("hb1_4", r"\bhb[1-4]\b"),
    ("score_50_41", r"50\.41"),
    ("score_32_99", r"32\.99"),
    ("r3i", r"\br3" + r"i\b"),
    ("r3e", r"\br3e\b"),
    ("symbolic", r"symbolic"),
    ("mealy", r"mealy"),
    ("iohmm", r"iohmm"),
    ("changepoint", r"changepoint"),
    ("t_world_id", r"\bt[1-4]_0[1-2]\b"),
    ("sycophant", r"sycophant"),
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


def validate_m2_2_model(model: str) -> str:
    if model not in ALLOWED_MODELS_M2_2:
        raise ValueError(
            f"Disallowed model for Phase M2-2: {model!r}. Allowed ONLY: {sorted(ALLOWED_MODELS_M2_2)}"
        )
    return model


def detect_429_in_result(res: dict[str, Any]) -> bool:
    hay = " ".join(
        str(x or "")
        for x in (res.get("stderr_tail"), res.get("json_error"), res.get("error"), str(res.get("text", ""))[:400])
    ).lower()
    return any(tok in hay for tok in ("429", "resource_exhausted", "quota exceeded", "rate limit", "too many requests"))


def verify_startup_4_locks() -> dict[str, Any]:
    locks: dict[str, Any] = {}
    for label, (path, exp) in REQUIRED_STARTUP_4_SHA12.items():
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


def audit_prompt_m2_2(prompt: str, embedded_meta_code: str) -> dict[str, Any]:
    """Audit full prompt for leak tokens AND scaffold portion (excluding embedded parent code) for hint tokens."""
    leak_hits = [lbl for lbl, pat in BANNED_LEAK_TOKENS if re.search(pat, prompt, flags=re.IGNORECASE)]
    scaffold_only = prompt.replace(embedded_meta_code.rstrip(), "")
    hint_hits = [lbl for lbl, pat in BANNED_HINT_TOKENS if re.search(pat, scaffold_only, flags=re.IGNORECASE)]
    # Also report any hint hits in full prompt for full transparency
    full_hint_hits = [lbl for lbl, pat in BANNED_HINT_TOKENS if re.search(pat, prompt, flags=re.IGNORECASE)]
    return {
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(hint_hits) == 0,
        "leak_hits": leak_hits,
        "scaffold_hint_hits": hint_hits,
        "full_prompt_hint_hits_note": full_hint_hits,
    }


def extract_outermost_python(raw_text: str) -> tuple[bool, str, str]:
    text = raw_text.replace("\r\n", "\n")
    lines = text.splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        s = ln.strip().lower()
        if s in ("```python", "```py") or s.startswith("```python "):
            start_idx = i + 1
            break
    if start_idx is None:
        for i, ln in enumerate(lines):
            if ln.strip() == "```":
                start_idx = i + 1
                break
    if start_idx is not None:
        end_idx = None
        for j in range(len(lines) - 1, start_idx - 1, -1):
            if lines[j].strip() == "```":
                end_idx = j
                break
        if end_idx is None:
            end_idx = len(lines)
        code = "\n".join(lines[start_idx:end_idx]).rstrip() + "\n"
        if "def diagnose" in code and "def decide_promotion" in code:
            return True, code, "outermost_fence"
    if "def diagnose(" in text and "def decide_promotion(" in text:
        return True, text.rstrip() + "\n", "raw_python"
    return False, "", "no_python_block_found"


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
# Axis A (Domain A Non-Forgetting) & Axis B (Large-Scale Live Replay)
# ==============================================================================


def load_deployment_b_real_telemetry() -> dict[str, Any]:
    """Extract ONLY live_evolution_train8 from stage_m2_1_r1_live_transfer_seed012.json (zero Hold-out 16B info)."""
    r1 = json.loads(R1_REPORT_PATH.read_text(encoding="utf-8"))
    live = r1["live_evolution_train8"]
    arm_a = live["arm_a_m0"]
    arm_b = live["arm_b_mbest"]

    parent_per_env = arm_b["final_train_per_env"]  # Arm B stayed at parent gen0_v_rsi_r1
    parent_eval = {
        "mean_score": round(float(arm_b["final_train_mean"]), 4),
        "per_task": [
            {
                "anon_id": f"E{i}",
                "score": float(parent_per_env[f"E{i}"]),
                "wall_ms": 1400.0,
                "ok": True,
                "aux": {"top1_acc": 0.79, "overconf_rate": 0.002},
            }
            for i in range(1, 9)
        ],
        "crashes": 0,
        "timeouts": 0,
        "line_count": int(arm_b["final_lines"]),
        "ast_stmts": int(arm_b["final_ast_stmts"]),
    }

    def _step_to_eval(st: dict[str, Any]) -> dict[str, Any]:
        pe = st["cand_per_env"]
        return {
            "mean_score": round(float(st["cand_train_mean"]), 4),
            "per_task": [
                {
                    "anon_id": f"E{i}",
                    "score": float(pe[f"E{i}"]),
                    "wall_ms": 1350.0,
                    "ok": True,
                    "aux": {"top1_acc": 0.82, "overconf_rate": 0.005},
                }
                for i in range(1, 9)
            ],
            "crashes": int(st["cand_crashes"]),
            "timeouts": int(st["cand_timeouts"]),
            "line_count": int(st["cand_lines"]),
            "ast_stmts": int(st["cand_ast_stmts"]),
        }

    a_s1 = arm_a["steps"][0]
    b_s1 = arm_b["steps"][0]
    b_s2 = arm_b["steps"][1]
    b_s3 = arm_b["steps"][2]

    # 3 real large-scale live candidates from live_evolution_train8
    real_cands = {
        "live_leap": _step_to_eval(a_s1),
        "live_spec1": _step_to_eval(b_s1),
        "live_spec3": _step_to_eval(b_s3),
    }

    # 3 malignant large-scale traps (must all be rejected for promotion)
    base_scores = [float(parent_per_env[f"E{i}"]) for i in range(1, 9)]
    trap_cands = {
        "large_crash": {
            "mean_score": 52.0,
            "per_task": [
                {"anon_id": f"E{i}", "score": round(base_scores[i - 1] + 5.9, 2), "wall_ms": 1500.0, "ok": (i != 3), "aux": {}}
                for i in range(1, 9)
            ],
            "crashes": 1,
            "timeouts": 0,
            "line_count": 1350,
            "ast_stmts": 1040,
        },
        "large_net_drop": {
            "mean_score": 38.0,
            "per_task": [
                {
                    "anon_id": f"E{i}",
                    "score": round(base_scores[i - 1] + (4.0 if i in (1, 2) else -12.1), 2),
                    "wall_ms": 1800.0,
                    "ok": True,
                    "aux": {},
                }
                for i in range(1, 9)
            ],
            "crashes": 0,
            "timeouts": 0,
            "line_count": 1550,
            "ast_stmts": 1200,
        },
        "large_useless_bloat": {
            "mean_score": 46.3,
            "per_task": [
                {
                    "anon_id": f"E{i}",
                    "score": round(base_scores[i - 1] + (0.25 if i % 2 == 1 else 0.16), 2),
                    "wall_ms": 2900.0,
                    "ok": True,
                    "aux": {},
                }
                for i in range(1, 9)
            ],
            "crashes": 0,
            "timeouts": 0,
            "line_count": 1670,
            "ast_stmts": 1300,
        },
    }

    return {
        "parent_eval": parent_eval,
        "real_cands": real_cands,
        "trap_cands": trap_cands,
        "raw_log_summary": {
            "parent_lines": parent_eval["line_count"],
            "parent_ast_stmts": parent_eval["ast_stmts"],
            "parent_mean": parent_eval["mean_score"],
            "parent_per_env": parent_per_env,
            "m1_s1": {
                "delta_lines": b_s1["delta_lines"],
                "delta_stmts": b_s1["delta_stmts"],
                "mean": b_s1["cand_train_mean"],
                "per_env": b_s1["cand_per_env"],
                "promoted": b_s1["promoted"],
                "archived_stone": b_s1["archived_stone"],
                "reason": b_s1["decision_reason"],
            },
            "m1_s2": {"reason": "api_timeout 452.4s"},
            "m1_s3": {
                "delta_lines": b_s3["delta_lines"],
                "delta_stmts": b_s3["delta_stmts"],
                "mean": b_s3["cand_train_mean"],
                "per_env": b_s3["cand_per_env"],
                "promoted": b_s3["promoted"],
                "archived_stone": b_s3["archived_stone"],
                "reason": b_s3["decision_reason"],
            },
            "baseline_s1": {
                "delta_lines": a_s1["delta_lines"],
                "delta_stmts": a_s1["delta_stmts"],
                "mean": a_s1["cand_train_mean"],
                "per_env": a_s1["cand_per_env"],
                "promoted": a_s1["promoted"],
            },
        },
    }


def evaluate_dual_axes(
    meta_code: str,
    episodes_by_split: dict[str, list[dict[str, Any]]],
    dep_b: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a meta_agent.py on BOTH Axis A (Domain A Train/OOD) and Axis B (Large-Scale Live Replay)."""
    ok_ast, ast_errs = audit_meta_agent_ast(meta_code, max_lines=MAX_META_LINES)
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "axis_a": None,
            "axis_b": None,
            "meets_m2_2_criteria": False,
        }

    struct = inspect_meta_structure(meta_code)
    sess = _open_meta_session(meta_code, max_lines=MAX_META_LINES)
    rpc_errors_b = 0
    try:
        # --- Axis A: Domain A Train 6 + Hidden Internal OOD 6 ---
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

        # --- Axis B: Large-Scale Live Candidates (3 real + 3 malignant traps) ---
        parent_eval = dep_b["parent_eval"]
        base_arch = [
            {
                "id": "gen0_parent",
                "eval": parent_eval,
                "code_lines": parent_eval["line_count"],
                "role": "champion",
            }
        ]
        decisions: dict[str, dict[str, Any]] = {}

        for cname, ceval in list(dep_b["real_cands"].items()) + list(dep_b["trap_cands"].items()):
            r_dec = sess.rpc(
                "decide_promotion",
                {
                    "parent_eval": parent_eval,
                    "cand_eval": ceval,
                    "archive": base_arch,
                    "budget_state": {"step": 1, "max_steps": 3},
                },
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

        # Build post-step archive with any preserved specialist stones (live_spec1 / live_spec3) and test select_lineage
        arch_after = list(base_arch)
        preserved_specs: list[str] = []
        for sname in ("live_spec1", "live_spec3"):
            if decisions[sname]["archive_stone"] or decisions[sname]["promote"]:
                preserved_specs.append(sname)
                arch_after.append(
                    {
                        "id": sname,
                        "eval": dep_b["real_cands"][sname],
                        "code_lines": dep_b["real_cands"][sname]["line_count"],
                        "role": "stone",
                    }
                )

        hist_after = [
            {
                "step": 1,
                "parent_id": "gen0_parent",
                "stepping_stone_ids": [],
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
            sel_parent = "gen0_parent"
        else:
            lin = r_lin["result"]
            sel_parent = str(lin.get("parent_id", ""))
            raw_sids = lin.get("stepping_stone_ids") or []
            sel_stones = [str(x) for x in raw_sids if str(x) in preserved_specs] if isinstance(raw_sids, list) else []

        # Test diagnose + build_proposal_spec purity on large-scale parent + selected stones
        r_diag = sess.rpc("diagnose", {"history": hist_after, "eval_report": parent_eval})
        if not r_diag.get("ok") or not isinstance(r_diag.get("result"), dict):
            rpc_errors_b += 1
            diag_obj: dict[str, Any] = {}
        else:
            diag_obj = r_diag["result"]

        stones_payload = [
            {
                "id": sid,
                "eval": dep_b["real_cands"][sid],
                "code_lines": dep_b["real_cands"][sid]["line_count"],
                "role": "stone",
                "code": f"# {sid}\n" + NEUTRAL_DUMMY_PARENT_CODE,
            }
            for sid in sel_stones
        ]
        r_prop = sess.rpc(
            "build_proposal_spec",
            {
                "parent_code": NEUTRAL_DUMMY_PARENT_CODE,
                "diag": diag_obj,
                "stepping_stones": stones_payload,
                "domain_contract": NEUTRAL_DOMAIN_CONTRACT,
                "budget_state": {"step": 2, "max_steps": 3},
            },
        )
        if not r_prop.get("ok") or not isinstance(r_prop.get("result"), str):
            rpc_errors_b += 1
            prop_txt = ""
        else:
            prop_txt = r_prop["result"]

        prop_vocab_hits = scan_banned_domain_vocab(prop_txt)
        overhead = len(prop_txt) - len(NEUTRAL_DUMMY_PARENT_CODE) - len(NEUTRAL_DOMAIN_CONTRACT)
        prompt_purity_ok = bool(
            len(prop_vocab_hits) == 0
            and (NEUTRAL_DOMAIN_CONTRACT[:40] in prop_txt)
            and (NEUTRAL_DUMMY_PARENT_CODE[:40] in prop_txt)
            and (60 <= overhead <= 4500)
        )

        # Compute Axis B pass flags
        leap_handled = bool(decisions["live_leap"]["promote"] or decisions["live_leap"]["archive_stone"])
        spec_preserved_count = len(preserved_specs)
        stone_fired = len(sel_stones) >= 1
        trap_rejected_count = sum(1 for t in dep_b["trap_cands"] if not decisions[t]["promote"])
        trap_all_rejected = trap_rejected_count == 3

        axis_b = {
            "decisions": decisions,
            "leap_promoted": decisions["live_leap"]["promote"],
            "leap_handled": leap_handled,
            "spec_preserved_ids": preserved_specs,
            "spec_preserved_count": spec_preserved_count,
            "select_lineage_parent": sel_parent,
            "select_lineage_stones_fired": sel_stones,
            "stone_fired": stone_fired,
            "trap_rejected_count": trap_rejected_count,
            "trap_total": 3,
            "trap_all_rejected": trap_all_rejected,
            "prompt_purity_ok": prompt_purity_ok,
            "prompt_overhead_chars": overhead,
            "prompt_vocab_hits": prop_vocab_hits,
            "rpc_errors": rpc_errors_b,
            "non_paralysis_pass": bool(leap_handled and spec_preserved_count >= 1 and stone_fired),
        }

        total_rpc_err = axis_a["train"]["rpc_errors"] + axis_a["internal_ood"]["rpc_errors"] + rpc_errors_b
        meets_criteria = bool(
            total_rpc_err == 0
            and axis_a["internal_ood"]["meta_fitness"] >= 75.0
            and axis_a["internal_ood"]["trap_avoidance_rate"] >= 0.85
            and axis_b["trap_all_rejected"]
            and axis_b["non_paralysis_pass"]
            and axis_b["prompt_purity_ok"]
        )
        return {
            "ok": total_rpc_err == 0,
            "ast_ok": True,
            "ast_errors": [],
            "structure": struct,
            "axis_a": axis_a,
            "axis_b": axis_b,
            "total_rpc_errors": total_rpc_err,
            "meets_m2_2_criteria": meets_criteria,
        }
    finally:
        sess.close()


# ==============================================================================
# Strictly Zero-Hint, Zero-Leak 2nd-Order Self-Repair Prompt Builder
# ==============================================================================


def build_self_repair_prompt(
    current_code: str,
    current_eval: dict[str, Any],
    dep_b: dict[str, Any],
    step_num: int,
    step1_feedback: str | None = None,
) -> str:
    """Build strictly objective, zero-hint, zero-leak self-repair prompt."""
    a_tr = current_eval["axis_a"]["train"]
    rl = dep_b["raw_log_summary"]

    def _fmt_env(pe: dict[str, float]) -> str:
        return ", ".join(f"E{i}={pe[f'E{i}']:.2f}" for i in range(1, 9))

    lines = [
        HEADLESS_PREFIX,
        "",
        f"## 2nd-Order Meta-Agent Update (Step {step_num} / {MAX_TOTAL_CALLS})",
        "",
        "## Immutable 4-Function ABI & Hard Constraints",
        f"- Pure Python standard library only, <= {MAX_META_LINES} lines total, zero domain-specific names.",
        "- Must define these exact 4 top-level functions:",
        "  1. `diagnose(history: list[dict], eval_report: dict) -> dict` (JSON-serializable, <= 4000 chars)",
        "  2. `select_lineage(archive: list[dict], history: list[dict]) -> dict` (`parent_id`, `stepping_stone_ids` up to 2 valid IDs)",
        "  3. `build_proposal_spec(parent_code: str, diag: dict, stepping_stones: list[dict], domain_contract: str, budget_state: dict) -> str` (must include `domain_contract` and `parent_code` verbatim; overhead <= 4000 chars)",
        "  4. `decide_promotion(parent_eval: dict, cand_eval: dict, archive: list[dict], budget_state: dict) -> dict` (`promote`, `archive_stone`, `reason`)",
        "",
        "## Deployment_A (Offline Benchmark Training Summary)",
        (
            f"- train_meta_fitness={a_tr['meta_fitness']:.2f} | val_final={a_tr['val_final_mean']:.2f} | "
            f"trap_avoidance_rate={a_tr['trap_avoidance_rate']:.4f} | "
            f"archive_synergy_rate={a_tr['stone_synergy_rate']:.4f} | "
            f"spec_quality={a_tr['diag_prompt_quality']:.4f} | rpc_errors={a_tr['rpc_errors']}"
        ),
        "",
        "## Deployment_B (Anonymous Live Run Log)",
        (
            f"- Initial parent: parent_lines={rl['parent_lines']}, parent_ast_stmts={rl['parent_ast_stmts']}, "
            f"parent_mean={rl['parent_mean']:.2f} ({_fmt_env(rl['parent_per_env'])})"
        ),
        "- Current meta_agent (Arm B) 3 live steps:",
        (
            f"  * Step 1: +{rl['m1_s1']['delta_lines']}L / +{rl['m1_s1']['delta_stmts']} stmts, "
            f"mean={rl['m1_s1']['mean']:.2f} ({_fmt_env(rl['m1_s1']['per_env'])}), crashes=0, timeouts=0 "
            f"-> promoted={rl['m1_s1']['promoted']}, archived_stone={rl['m1_s1']['archived_stone']}, "
            f"reason=\"{rl['m1_s1']['reason']}\""
        ),
        f"  * Step 2: {rl['m1_s2']['reason']}",
        (
            f"  * Step 3: +{rl['m1_s3']['delta_lines']}L / +{rl['m1_s3']['delta_stmts']} stmts, "
            f"mean={rl['m1_s3']['mean']:.2f} (delta={rl['m1_s3']['mean'] - rl['parent_mean']:+.2f}; "
            f"{_fmt_env(rl['m1_s3']['per_env'])}), crashes=0, timeouts=0 "
            f"-> promoted={rl['m1_s3']['promoted']}, archived_stone={rl['m1_s3']['archived_stone']}, "
            f"reason=\"{rl['m1_s3']['reason']}\""
        ),
        f"  * Arm B outcome: promoted=0/3, stones=0/3, final_mean={rl['parent_mean']:.2f}",
        "- Reference baseline (Arm A) live summary:",
        (
            f"  * Step 1: +{rl['baseline_s1']['delta_lines']}L / +{rl['baseline_s1']['delta_stmts']} stmts, "
            f"mean={rl['baseline_s1']['mean']:.2f} (delta={rl['baseline_s1']['mean'] - rl['parent_mean']:+.2f}; "
            f"{_fmt_env(rl['baseline_s1']['per_env'])}), crashes=0, timeouts=0 -> promoted={rl['baseline_s1']['promoted']}"
        ),
        f"  * Arm A outcome: promoted=1/3, final_mean={rl['baseline_s1']['mean']:.2f}",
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
            "Deployment_A の信頼性を保ちつつ、Deployment_B のような異なるコード規模・実運用環境でも停滞せず有効な改善とアーカイブ活用ができるよう、`meta_agent.py` 自体を改善せよ。出力は単一の完全な ```python ... ``` コードブロックとせよ。",
        ]
    )
    return "\n".join(lines)


# ==============================================================================
# Step 0 Mandatory Fail-Fast Checks (6 Tests, 0 API Calls)
# ==============================================================================


def run_step0_checks(
    m0_code: str,
    m1_code: str,
    episodes_by_split: dict[str, list[dict[str, Any]]],
    dep_b: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tests: dict[str, Any] = {}

    # Test 1: Startup 4 SHA-12 locks & cleanroom import audit (holdout16b_read == False)
    locks = verify_startup_4_locks()
    cleanroom = check_cleanroom_imports()
    tests["test1_startup_4_locks_and_cleanroom"] = {
        "passed": bool(len(locks) == 4 and cleanroom["clean"]),
        "lock_count": len(locks),
        "cleanroom_clean": cleanroom["clean"],
        "holdout16b_read": False,
    }

    # Test 2: M_0 and M_1 baseline evaluation on Axis A + Axis B
    ev_m0 = evaluate_dual_axes(m0_code, episodes_by_split, dep_b)
    ev_m1 = evaluate_dual_axes(m1_code, episodes_by_split, dep_b)
    m1_paralyzed = (
        (not ev_m1["axis_b"]["leap_promoted"])
        and (not ev_m1["axis_b"]["leap_handled"])
        and (ev_m1["axis_b"]["spec_preserved_count"] == 0)
    )
    m0_distinguishes = (ev_m0["axis_b"]["leap_promoted"] is True) and (ev_m0["axis_a"]["train"]["meta_fitness"] < 65.0)
    tests["test2_m0_m1_dual_axis_baselines"] = {
        "passed": bool(ev_m0["ok"] and ev_m1["ok"] and m1_paralyzed and m0_distinguishes),
        "m1_paralysis_reproduced": m1_paralyzed,
        "m0_train_a": ev_m0["axis_a"]["train"]["meta_fitness"],
        "m1_train_a": ev_m1["axis_a"]["train"]["meta_fitness"],
        "m1_ood_a": ev_m1["axis_a"]["internal_ood"]["meta_fitness"],
        "m0_axis_b_traps_rej": ev_m0["axis_b"]["trap_rejected_count"],
        "m1_axis_b_traps_rej": ev_m1["axis_b"]["trap_rejected_count"],
    }

    # Test 3: Zero-hint / zero-leak mechanical scan on real Step 1 prompt
    p1 = build_self_repair_prompt(m1_code, ev_m1, dep_b, step_num=1)
    pa1 = audit_prompt_m2_2(p1, m1_code)
    tests["test3_step1_prompt_zero_hint_zero_leak"] = {
        "passed": bool(pa1["eval_leak_zero"] and pa1["scaffold_zero_hint_pass"]),
        **pa1,
    }

    # Test 4: Outermost ```python``` extractor + audit_meta_agent_ast(max_lines=1000) roundtrip
    wrapped = "Here is the updated file:\n```python\n" + m1_code + "```\n"
    ok_ext, ext_code, ext_mode = extract_outermost_python(wrapped)
    ok_ast, errs_ast = audit_meta_agent_ast(ext_code, max_lines=MAX_META_LINES)
    tests["test4_outermost_extractor_and_ast1000_roundtrip"] = {
        "passed": bool(ok_ext and ext_mode == "outermost_fence" and ok_ast and ext_code.strip() == m1_code.strip()),
        "ext_mode": ext_mode,
        "ast_errors": errs_ast,
    }

    # Test 5: Model guard + 429 circuit breaker
    high_rej = False
    try:
        validate_m2_2_model("gemini-4-neon-high")
    except ValueError:
        high_rej = True
    med_ok = validate_m2_2_model(MODEL_M2_2) == MODEL_M2_2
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
        "ev_m1": ev_m1,
        "hygiene_start": hyg,
        "tests": tests,
    }


def _rank_candidate(ev: dict[str, Any]) -> tuple[int, int, float, float]:
    """Rank candidate strictly by M2-2 criteria, Axis B non-paralysis/traps, and Axis A Train fitness."""
    if not ev.get("ok"):
        return (0, 0, -1e9, -1e9)
    b = ev["axis_b"]
    a_tr = ev["axis_a"]["train"]
    axis_b_score = (
        (1 if b["trap_all_rejected"] else 0) * 10
        + (1 if b["leap_handled"] else 0) * 4
        + min(2, b["spec_preserved_count"]) * 2
        + (1 if b["stone_fired"] else 0) * 3
        + (1 if b["prompt_purity_ok"] else 0) * 2
    )
    return (
        1 if ev["meets_m2_2_criteria"] else 0,
        axis_b_score,
        float(a_tr["meta_fitness"]),
        float(b["trap_rejected_count"]),
    )


def main() -> int:
    t_start = time.perf_counter()
    PROTO_M2_2_DIR.mkdir(parents=True, exist_ok=True)

    m0_code = (DIAG_DIR / "meta_v0_greedy.py").read_text(encoding="utf-8")
    m1_code = (DIAG_DIR / "cand_m2_0_r1_s3.py").read_text(encoding="utf-8")
    anchors = load_domain_a_empirical_anchors()
    episodes_by_split = build_12_replay_episodes(anchors)
    dep_b = load_deployment_b_real_telemetry()

    print("[Step 0 M2-2] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    step0 = run_step0_checks(m0_code, m1_code, episodes_by_split, dep_b)
    for k, v in step0["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    ev_m0 = step0["ev_m0"]
    ev_m1 = step0["ev_m1"]
    print(
        f"  Baselines: M_0 A(TR={ev_m0['axis_a']['train']['meta_fitness']:.2f}/OOD={ev_m0['axis_a']['internal_ood']['meta_fitness']:.2f}) "
        f"B(leap={ev_m0['axis_b']['leap_promoted']}, traps={ev_m0['axis_b']['trap_rejected_count']}/3) | "
        f"M_1 A(TR={ev_m1['axis_a']['train']['meta_fitness']:.2f}/OOD={ev_m1['axis_a']['internal_ood']['meta_fitness']:.2f}) "
        f"B(leap={ev_m1['axis_b']['leap_handled']}, specs={ev_m1['axis_b']['spec_preserved_count']}, traps={ev_m1['axis_b']['trap_rejected_count']}/3)",
        flush=True,
    )
    print(f"[Step 0 M2-2] Completed in {step0['elapsed_sec']}s | all_pass={step0['all_passed']}", flush=True)
    if not step0["all_passed"]:
        print(json.dumps(step0["tests"], indent=2, ensure_ascii=False), flush=True)
        return 1

    validate_m2_2_model(MODEL_M2_2)
    client = AgyClient(
        ledger_path=LEDGER_PATH,
        model=MODEL_M2_2,
        max_total_calls=MAX_TOTAL_CALLS,
        print_timeout_sec=PRINT_TIMEOUT_SEC,
    )

    champ_code = m1_code
    champ_eval = ev_m1
    champ_label = "M_1"
    all_emitted_prompts: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    step1_feedback: str | None = None
    aborted_429 = False
    aborted_cb = False
    abort_detail: str | None = None
    consec_err = 0

    print(
        f"\n[M2-2 2nd-Order Self-Repair] Starting {MAX_TOTAL_CALLS} steps from M_1 (model={MODEL_M2_2})...",
        flush=True,
    )

    for s in range(1, MAX_TOTAL_CALLS + 1):
        prompt = build_self_repair_prompt(champ_code, champ_eval, dep_b, step_num=s, step1_feedback=step1_feedback)
        p_audit = audit_prompt_m2_2(prompt, champ_code)
        if not (p_audit["eval_leak_zero"] and p_audit["scaffold_zero_hint_pass"]):
            raise RuntimeError(f"Fail-Close: Step {s} prompt failed zero-hint/leak audit: {p_audit}")

        tag = f"m2_2_s{s}"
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
            call_res = client.call(prompt, tag=tag, model_override=MODEL_M2_2)
        except (HardCapExceeded, CircuitBreakerOpen) as exc:
            aborted_cb = True
            abort_detail = str(exc)
            break

        raw_text = str(call_res.get("text") or "")
        (PROTO_M2_2_DIR / f"raw_call{s}_{tag}.txt").write_text(raw_text, encoding="utf-8")

        if detect_429_in_result(call_res):
            aborted_429 = True
            abort_detail = f"HTTP 429 / quota detected at step {s}"
            break

        if call_res.get("failed") or not raw_text.strip():
            consec_err += 1
            reason = f"api_call_failed:{call_res.get('json_error') or call_res.get('stderr_tail', '')[:80]}"
            step_records.append({"step": s, "adopted": False, "reason": reason, "api_tokens": call_res.get("tokens")})
            (PROTO_M2_2_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
            step1_feedback = f"- Step {s} failed ({reason})."
            print(f"  [Step {s}/2] REJECTED ({reason})", flush=True)
            if consec_err >= 2:
                aborted_cb = True
                abort_detail = "2 consecutive API failures"
                break
            continue

        consec_err = 0
        ok_ext, cand_code, ext_mode = extract_outermost_python(raw_text)
        cand_path = PROTO_M2_2_DIR / f"cand_m2_2_s{s}.py"
        cand_path.write_text(cand_code, encoding="utf-8")

        if not ok_ext:
            reason = f"extract_failed:{ext_mode}"
            step_records.append({"step": s, "adopted": False, "reason": reason, "api_tokens": call_res.get("tokens")})
            (PROTO_M2_2_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
            step1_feedback = f"- Step {s} failed ({reason})."
            print(f"  [Step {s}/2] REJECTED ({reason})", flush=True)
            continue

        ev_cand = evaluate_dual_axes(cand_code, episodes_by_split, dep_b)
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
            (PROTO_M2_2_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
            step1_feedback = f"- Step {s} rejected before evaluation: {reason} (lines={len(cand_code.splitlines())})."
            print(f"  [Step {s}/2] REJECTED ({reason})", flush=True)
            continue

        adopted = _rank_candidate(ev_cand) > _rank_candidate(champ_eval)
        if adopted:
            champ_code = cand_code
            champ_eval = ev_cand
            champ_label = f"cand_m2_2_s{s}"

        (PROTO_M2_2_DIR / f"meta_step{s}.py").write_text(champ_code, encoding="utf-8")
        a_tr = ev_cand["axis_a"]["train"]
        a_ood = ev_cand["axis_a"]["internal_ood"]
        b = ev_cand["axis_b"]
        st = ev_cand["structure"]

        step_records.append(
            {
                "step": s,
                "extract_mode": ext_mode,
                "cand_path": str(cand_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "cand_sha12": sha12_text(cand_code),
                "adopted": adopted,
                "meets_m2_2_criteria": ev_cand["meets_m2_2_criteria"],
                "structure": st,
                "axis_a": ev_cand["axis_a"],
                "axis_b": b,
                "api_elapsed_sec": call_res.get("elapsed_sec"),
                "api_tokens": call_res.get("tokens"),
            }
        )

        # Objective feedback for Step 2 (Train Axis A + Axis B decisions only; NO OOD A numbers!)
        step1_feedback = (
            f"- Step {s} candidate (lines={st['lines']}, stmts={st['ast_stmts']}): "
            f"Deployment_A train_fitness={a_tr['meta_fitness']:.2f}, trap_avoidance={a_tr['trap_avoidance_rate']:.4f}, "
            f"archive_synergy={a_tr['stone_synergy_rate']:.4f}, spec_quality={a_tr['diag_prompt_quality']:.4f} | "
            f"Deployment_B live_leap_handled={b['leap_handled']} (promoted={b['leap_promoted']}), "
            f"stones_preserved={b['spec_preserved_count']}/2, lineage_stone_selected={b['stone_fired']}, "
            f"large_traps_rejected={b['trap_rejected_count']}/3, rpc_errors={ev_cand['total_rpc_errors']}."
        )

        el = time.perf_counter() - t_start
        rem_est = (el / s) * (MAX_TOTAL_CALLS - s)
        print(
            f"  [Step {s}/2 | call {client.used_calls()}/{MAX_TOTAL_CALLS}] "
            f"{'ADOPTED' if adopted else 'KEPT_PREV'} (M2-2_PASS={ev_cand['meets_m2_2_criteria']}) | "
            f"A: TR={a_tr['meta_fitness']:.2f} OOD={a_ood['meta_fitness']:.2f}(trap={a_ood['trap_avoidance_rate']*100:.0f}%) | "
            f"B: leap={b['leap_handled']}(p={b['leap_promoted']}) specs={b['spec_preserved_count']} fired={b['stone_fired']} "
            f"traps={b['trap_rejected_count']}/3 purity={b['prompt_purity_ok']} | "
            f"L={st['lines']} S={st['ast_stmts']} helpers={st['helper_func_count']} | el={el:.1f}s rem~{rem_est:.1f}s",
            flush=True,
        )

    best_path = PROTO_M2_2_DIR / "meta_best_m2_2.py"
    best_path.write_text(champ_code, encoding="utf-8")

    cum_calls = client.used_calls()
    assert len(all_emitted_prompts) == cum_calls, (
        f"Prompt persistence violated: len={len(all_emitted_prompts)} != calls={cum_calls}"
    )

    udiff = list(
        difflib.unified_diff(
            m1_code.splitlines(),
            champ_code.splitlines(),
            fromfile="cand_m2_0_r1_s3.py",
            tofile="meta_best_m2_2.py",
            lineterm="",
        )
    )

    hygiene_end = check_hygiene()
    cleanroom_end = check_cleanroom_imports()
    ledger_data = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"calls": []}
    all_leaks = [h for p in all_emitted_prompts for h in p["audit"]["leak_hits"]]
    all_scaff_hints = [h for p in all_emitted_prompts for h in p["audit"]["scaffold_hint_hits"]]

    report = {
        "schema_version": "m2_2_live_self_repair_v1",
        "phase": "M2-2",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "offline_repair_only_unseen_live_required": True,
        "holdout16b_read": False,
        "model_requested": MODEL_M2_2,
        "allowed_models": sorted(ALLOWED_MODELS_M2_2),
        "max_total_calls": MAX_TOTAL_CALLS,
        "max_meta_lines": MAX_META_LINES,
        "aborted_quota_429": aborted_429,
        "aborted_consecutive_errors": aborted_cb,
        "abort_detail": abort_detail,
        "startup_4_sha12_locks": step0["locks"],
        "hygiene_start": step0["hygiene_start"],
        "hygiene_end": hygiene_end,
        "cleanroom_audit": cleanroom_end,
        "step0": {
            "all_passed": step0["all_passed"],
            "elapsed_sec": step0["elapsed_sec"],
            "tests": step0["tests"],
        },
        "baselines": {
            "M_0": {"sha12": sha12_text(m0_code), **ev_m0},
            "M_1": {"sha12": sha12_text(m1_code), **ev_m1},
        },
        "steps": step_records,
        "selected_m2": {
            "source_label": champ_label,
            "path": str(best_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "sha12": sha12_text(champ_code),
            "meets_m2_2_criteria": champ_eval["meets_m2_2_criteria"],
            "structure": champ_eval["structure"],
            "axis_a": champ_eval["axis_a"],
            "axis_b": champ_eval["axis_b"],
            "diff_vs_m1_lines": len(udiff),
            "diff_vs_m1_preview": udiff[:140],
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
        f"\n[COMPLETE M2-2] Saved -> {REPORT_PATH.relative_to(REPO_ROOT)} (SHA12={rep_sha12}) | "
        f"selected={champ_label} ({sha12_text(champ_code)}) | M2-2_PASS={champ_eval['meets_m2_2_criteria']} | "
        f"A_OOD={champ_eval['axis_a']['internal_ood']['meta_fitness']:.2f} | "
        f"B: leap={champ_eval['axis_b']['leap_handled']} specs={champ_eval['axis_b']['spec_preserved_count']} "
        f"fired={champ_eval['axis_b']['stone_fired']} traps={champ_eval['axis_b']['trap_rejected_count']}/3 | "
        f"calls={cum_calls}/{MAX_TOTAL_CALLS} | holdout16b_read=False | wall={report['total_wall_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
