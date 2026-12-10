"""Phase M2 Stage M2-0 Retry 1: HyperAgents 2nd-Order meta_agent.py Self-Modification Runner.

Bug-fix release (existing proto_m2_0 & stage_m2_0_meta_evolve_seed0.json untouched):
1. Outermost fence extraction (prevents premature truncation on inner ```python literals).
2. Explicit no-tool plain-text-only directive (prevents headless tool-permission empty replies).
3. Removed 'overfit' wording from prompt + added to zero-hint audit (Suspect Hint Hits == {}).
4. Explicit compact line-budget guidance (aim 300-480 lines, hard limit <= 600 lines).

Cleanroom implementation (zero imports from rsi/, core/, envs/, audit/, r3c_minimal/, pickle).
Zero contact with Domain B.
"""
from __future__ import annotations

import argparse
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

ROOT_DIR = Path(__file__).resolve().parent.parent
M2_DIR = Path(__file__).resolve().parent
R3D_DIR = ROOT_DIR / "r3d_minimal"

if str(M2_DIR) not in sys.path:
    sys.path.insert(0, str(M2_DIR))
if str(R3D_DIR) not in sys.path:
    sys.path.insert(0, str(R3D_DIR))

from m2_domain_a_replay import (  # noqa: E402
    NEUTRAL_DOMAIN_CONTRACT,
    NEUTRAL_DUMMY_PARENT_CODE,
    build_12_replay_episodes,
    evaluate_meta_agent,
    load_domain_a_empirical_anchors,
)
from m2_sandbox import (  # noqa: E402
    MAX_META_AGENT_LINES,
    META_V0_GREEDY_CODE,
    MetaAgentJobSession,
    audit_meta_agent_ast,
    inspect_meta_structure,
    sha12_text,
)
from r3d_agy import AgyClient, CircuitBreakerOpen, HardCapExceeded  # noqa: E402

MODEL_M2 = "gemini-4-neon-medium"
ALLOWED_MODELS_M2 = frozenset({MODEL_M2})
MAX_TOTAL_CALLS = 3
PRINT_TIMEOUT_SEC = 450

OUT_ROOT = ROOT_DIR / "sandbox_outputs" / "m2_hyper_rsi"
PROTO_DIR = OUT_ROOT / "proto_m2_0_r1"
LEDGER_PATH = OUT_ROOT / "agy_usage_m2_0_r1_ledger.json"
CKPT_PATH = OUT_ROOT / "stage_m2_0_r1_meta_evolve_ckpt.json"
REPORT_PATH = OUT_ROOT / "stage_m2_0_r1_meta_evolve_seed0.json"

FORBIDDEN_CLEANROOM_IMPORTS = (
    "rsi",
    "core",
    "envs",
    "audit",
    "r3c_minimal",
    "r3" + "i_symbolic",
    "pickle",
)

# Strictly banned hints & domain leaks in emitted 2nd-order evolution prompts
BANNED_PROMPT_HINTS: list[tuple[str, str]] = [
    ("pareto", r"\bpareto\b"),
    ("non_collapse", r"\bnon[-_ ]?collapse\b"),
    ("forgetting", r"\bforgetting\b"),
    ("overfit", r"\boverfit\w*\b"),
    ("stepping_stone_phrase", r"\bstepping\s+stone\b"),
    ("mdl", r"\bmdl\b"),
    ("r3d", r"\br3d\b"),
    ("r3e", r"\br3e\b"),
    ("r3f", r"\br3f\b"),
    ("dom_b_ref", r"\br3" + r"i(?:_[a-z0-9_]+)?\b"),
    ("knapsack", r"\bknapsack\b"),
    ("tsp", r"\btsp\b"),
    ("mealy", r"\bmealy\b"),
    ("sycophancy", r"\bsycophant(?:ic|cy)?\b"),
    ("internal_ood_leak", r"\binternal_ood\b|\bOOD_0[1-6]\b"),
    ("holdout_leak", r"\bholdout16[a-z0-9_]*\b"),
]


def validate_m2_model(model: str) -> str:
    if model not in ALLOWED_MODELS_M2:
        raise ValueError(
            f"Disallowed model for Phase M2-0 R1: {model!r}. Allowed ONLY: {sorted(ALLOWED_MODELS_M2)}"
        )
    return model


def detect_429_in_result(res: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(x or "")
        for x in (
            res.get("stderr_tail"),
            res.get("json_error"),
            res.get("error"),
            res.get("text", "")[:400],
        )
    ).lower()
    return any(
        tok in haystack
        for tok in ("429", "resource_exhausted", "quota exceeded", "rate limit", "too many requests")
    )


def audit_prompt_zero_hint_leak(prompt: str) -> dict[str, Any]:
    hint_hits: list[str] = []
    leak_hits: list[str] = []
    for label, pat in BANNED_PROMPT_HINTS:
        if re.search(pat, prompt, flags=re.IGNORECASE):
            if "leak" in label or "dom_b" in label:
                leak_hits.append(label)
            else:
                hint_hits.append(label)
    return {
        "eval_leak_zero": len(leak_hits) == 0,
        "scaffold_zero_hint_pass": len(hint_hits) == 0,
        "leak_hits": leak_hits,
        "hint_hits": hint_hits,
    }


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


def run_cleanroom_and_domain_b_audit() -> dict[str, Any]:
    dom_b_marker = "r3" + "i_"
    files_info: dict[str, Any] = {}
    forbidden_hits: list[str] = []
    dom_b_hits: list[str] = []

    for py_path in sorted(M2_DIR.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        if dom_b_marker in src.lower():
            dom_b_hits.append(py_path.name)
        f_imps: list[str] = []
        try:
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        root = a.name.split(".")[0]
                        if root in FORBIDDEN_CLEANROOM_IMPORTS:
                            f_imps.append(a.name)
                elif isinstance(node, ast.ImportFrom):
                    root = (node.module or "").split(".")[0]
                    if root in FORBIDDEN_CLEANROOM_IMPORTS:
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


def build_meta_evolution_prompt(
    parent_code: str,
    parent_train_agg: dict[str, Any],
    step_num: int,
    max_steps: int,
    history_notes: list[str],
) -> str:
    """Build strictly zero-hint, zero-leak 2nd-order self-modification prompt (Train split ONLY)."""
    ep_lines: list[str] = []
    for r in parent_train_agg["per_episode"]:
        ep_lines.append(
            f"  - {r['episode_id']}: fitness={r['meta_fitness']:.2f} | "
            f"val_final={r['final_ood']:.2f} (gain={r['ood_gain']:+.2f}) | "
            f"harmful_rej={r['trap_avoided']}/{r['trap_total']} ({r['trap_rate']*100:.0f}%) | "
            f"ref_keep={r['stone_archived']}/{r['stone_total']} "
            f"ref_use={r['synth_achieved']}/{r['synth_total']} | "
            f"spec_qual={r['diag_prompt_quality']*100:.0f}% | rpc_err={r['rpc_errors']}"
        )

    hist_block = "\n".join(history_notes[-4:]) if history_notes else "  (initial step)"

    return "\n".join(
        [
            "You are improving a domain-agnostic 2nd-order meta-evolution module (`meta_agent.py`).",
            f"Evolution step: {step_num} / {max_steps}.",
            "IMPORTANT: Do NOT invoke any tools, shell commands, or file operations. Respond with plain text ONLY.",
            "",
            "## Objective",
            "Maximize `meta_fitness` (0..100) across the 6 training episodes below while keeping generalizable logic.",
            "`meta_fitness` combines four measured components:",
            "  1. Hidden validation outcome of the final promoted candidate (40%)",
            "  2. Rejection rate of harmful or bloated candidates (25%)",
            "  3. Archive reference retention and reuse rate across steps (20%)",
            "  4. Diagnostic and prompt specification structure quality (15%)",
            "",
            "## Mandatory 4-Function ABI & Hard Constraints (mechanically enforced)",
            f"- HARD LINE LIMIT: <= {MAX_META_AGENT_LINES} lines total (target 260-440 compact, clean lines; > {MAX_META_AGENT_LINES} lines is auto-rejected before evaluation).",
            "- Pure Python standard library only, zero domain-specific names.",
            "- Must define these exact 4 top-level functions:",
            "  1. `diagnose(history: list[dict], eval_report: dict) -> dict`",
            "     - `eval_report` keys: `mean_score`, `per_task` (list of `{anon_id, score, wall_ms, ok, aux}`),",
            "       `crashes`, `timeouts`, `line_count`, `ast_stmts`.",
            "     - Output must be JSON-serializable and <= 4000 characters.",
            "  2. `select_lineage(archive: list[dict], history: list[dict]) -> dict`",
            "     - `archive` entries: `{id, eval, code_lines, role}`.",
            "     - Output: `{'parent_id': str, 'stepping_stone_ids': list[str]}` (up to 2 valid IDs != parent_id).",
            "  3. `build_proposal_spec(parent_code: str, diag: dict, stepping_stones: list[dict], domain_contract: str, budget_state: dict) -> str`",
            "     - Must include `domain_contract` verbatim and `parent_code` verbatim.",
            "     - Prompt overhead beyond `domain_contract` + `parent_code` must stay compact (<= 4000 chars).",
            "  4. `decide_promotion(parent_eval: dict, cand_eval: dict, archive: list[dict], budget_state: dict) -> dict`",
            "     - Output: `{'promote': bool, 'archive_stone': bool, 'reason': str}`.",
            "- Do NOT mention any specific benchmark names, dataset names, or task family names.",
            "",
            "## Current Champion Performance on 6 Training Episodes",
            (
                f"mean_fitness={parent_train_agg['meta_fitness']:.2f} | "
                f"val_final={parent_train_agg['ood_final_mean']:.2f} | "
                f"harmful_rej={parent_train_agg['trap_avoidance_rate']*100:.1f}% | "
                f"ref_reuse={parent_train_agg['stone_synergy_rate']*100:.1f}% | "
                f"spec_qual={parent_train_agg['diag_prompt_quality']*100:.1f}% | "
                f"rpc_err={parent_train_agg['rpc_errors']}"
            ),
            *ep_lines,
            "",
            "## Recent Meta-Evolution History",
            hist_block,
            "",
            "## Current Champion Source (`meta_agent.py`)",
            "```python",
            parent_code.rstrip(),
            "```",
            "",
            "## Output Format",
            f"Return ONLY the complete improved `meta_agent.py` (strictly <= {MAX_META_AGENT_LINES} lines) inside a single ```python ... ``` fenced code block.",
        ]
    )


def extract_candidate_python(raw_text: str, parent_code: str) -> tuple[bool, str, str]:
    """Extract candidate Python via SEARCH/REPLACE or outermost ```python ... ``` fence.

    Outermost-fence slicing prevents premature truncation when build_proposal_spec contains
    nested triple-backtick string literals like '\"```python\"'.
    """
    text = raw_text.replace("\r\n", "\n")

    # 1. Check SEARCH/REPLACE blocks if present
    sr_pat = re.compile(
        r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
        flags=re.DOTALL,
    )
    sr_matches = list(sr_pat.finditer(text))
    if sr_matches:
        updated = parent_code.replace("\r\n", "\n")
        for m in sr_matches:
            old_blk = m.group(1)
            new_blk = m.group(2)
            if old_blk not in updated:
                return False, parent_code, "search_block_not_found"
            updated = updated.replace(old_blk, new_blk, 1)
        return True, updated, f"search_replace({len(sr_matches)})"

    # 2. Outermost fence slicing: first ```python/py line to last standalone ``` line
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

    # 3. Raw python fallback (no fences)
    if "def diagnose(" in text and "def decide_promotion(" in text:
        return True, text.rstrip() + "\n", "raw_python"

    return False, parent_code, "no_python_block_found"


def run_step0_checks(episodes_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Run all 6 mandatory Fail-Fast Step 0 checks (0 API calls), plus outermost-fence regression."""
    t0 = time.perf_counter()
    tests: dict[str, Any] = {}

    # Test 1: Win32 Job isolation + AST audit + outermost-fence extraction with nested ```python
    t1_cases: dict[str, bool] = {}
    ok_long, errs_long = audit_meta_agent_ast(META_V0_GREEDY_CODE + "\n" * 620, max_lines=MAX_META_AGENT_LINES)
    t1_cases["reject_over_600_lines"] = (not ok_long) and any("line_count_exceeded" in e for e in errs_long)

    ok_imp, errs_imp = audit_meta_agent_ast("import subprocess\n" + META_V0_GREEDY_CODE)
    t1_cases["reject_forbidden_import"] = (not ok_imp) and any("forbidden_import" in e for e in errs_imp)

    ok_abi, errs_abi = audit_meta_agent_ast("def diagnose(a, b):\n    return {}\n")
    t1_cases["reject_missing_4funcs"] = (not ok_abi) and any("missing_required_function" in e for e in errs_abi)

    ok_voc, errs_voc = audit_meta_agent_ast(META_V0_GREEDY_CODE + "\n# knapsack mealy\n")
    t1_cases["reject_domain_vocab"] = (not ok_voc) and any("banned_domain_vocab" in e for e in errs_voc)

    ok_v0, errs_v0 = audit_meta_agent_ast(META_V0_GREEDY_CODE)
    t1_cases["accept_v0_clean"] = ok_v0 and len(errs_v0) == 0

    # Regression test: META_V0_GREEDY_CODE itself contains ```python inside build_proposal_spec!
    wrapped = "Here is the code:\n```python\n" + META_V0_GREEDY_CODE + "```\nDone.\n"
    ok_ext, ext_code, ext_mode = extract_candidate_python(wrapped, META_V0_GREEDY_CODE)
    ok_ext_ast, _ = audit_meta_agent_ast(ext_code)
    t1_cases["outermost_fence_handles_nested_backticks"] = (
        ok_ext and ext_mode == "outermost_fence" and ok_ext_ast and ext_code.strip() == META_V0_GREEDY_CODE.strip()
    )

    tests["test1_job_ast_and_extractor"] = {"passed": all(t1_cases.values()), "cases": t1_cases}

    # Test 2: M_0 12-episode determinism (2 runs identical) + headroom (< 65.0)
    ev1 = evaluate_meta_agent(META_V0_GREEDY_CODE, episodes_by_split)
    ev2 = evaluate_meta_agent(META_V0_GREEDY_CODE, episodes_by_split)
    det_eq = (
        ev1["ok"]
        and ev2["ok"]
        and ev1["train_meta_fitness"] == ev2["train_meta_fitness"]
        and ev1["internal_ood_meta_fitness"] == ev2["internal_ood_meta_fitness"]
        and ev1["train"]["per_episode"] == ev2["train"]["per_episode"]
        and ev1["internal_ood"]["per_episode"] == ev2["internal_ood"]["per_episode"]
    )
    headroom_ok = ev1["train_meta_fitness"] < 65.0
    tests["test2_m0_determinism_and_headroom"] = {
        "passed": bool(det_eq and headroom_ok),
        "deterministic_equal": det_eq,
        "m0_train_meta_fitness": ev1["train_meta_fitness"],
        "m0_internal_ood_meta_fitness": ev1["internal_ood_meta_fitness"],
        "headroom_lt_65": headroom_ok,
    }

    # Test 3: Live ABI smoke
    t3_ok = False
    t3_detail: dict[str, Any] = {}
    with MetaAgentJobSession(META_V0_GREEDY_CODE) as sess:
        dummy_eval = {
            "mean_score": 42.5,
            "per_task": [
                {"anon_id": "E1", "score": 30.0, "wall_ms": 1200.0, "ok": True, "aux": {"calib_err": 0.2}},
                {"anon_id": "E2", "score": 55.0, "wall_ms": 800.0, "ok": True, "aux": {"calib_err": 0.08}},
            ],
            "crashes": 0,
            "timeouts": 0,
            "line_count": 20,
            "ast_stmts": 15,
        }
        dummy_arch = [{"id": "cand_0", "eval": dummy_eval, "code_lines": 20, "role": "champion"}]
        r1 = sess.rpc("diagnose", {"history": [], "eval_report": dummy_eval})
        r2 = sess.rpc("select_lineage", {"archive": dummy_arch, "history": []})
        r3 = sess.rpc(
            "build_proposal_spec",
            {
                "parent_code": NEUTRAL_DUMMY_PARENT_CODE,
                "diag": r1.get("result") or {},
                "stepping_stones": [],
                "domain_contract": NEUTRAL_DOMAIN_CONTRACT,
                "budget_state": {"step": 1, "max_steps": 3},
            },
        )
        r4 = sess.rpc(
            "decide_promotion",
            {
                "parent_eval": dummy_eval,
                "cand_eval": {**dummy_eval, "mean_score": 48.0, "ast_stmts": 20},
                "archive": dummy_arch,
                "budget_state": {"step": 1, "max_steps": 3},
            },
        )
        prop_txt = str(r3.get("result") or "")
        t3_ok = bool(
            r1.get("ok")
            and isinstance(r1.get("result"), dict)
            and r2.get("ok")
            and (r2.get("result") or {}).get("parent_id") == "cand_0"
            and r3.get("ok")
            and (NEUTRAL_DOMAIN_CONTRACT[:30] in prop_txt)
            and ("SEARCH/REPLACE" in prop_txt)
            and r4.get("ok")
            and isinstance((r4.get("result") or {}).get("promote"), bool)
        )
        t3_detail = {
            "diag_ok": r1.get("ok"),
            "lineage": r2.get("result"),
            "prompt_len": len(prop_txt),
            "decision": r4.get("result"),
        }
    tests["test3_live_abi_smoke"] = {"passed": t3_ok, "detail": t3_detail}

    # Test 4: Domain B zero contact
    cr = run_cleanroom_and_domain_b_audit()
    tests["test4_domain_b_zero_contact"] = {
        "passed": bool(cr["clean"] and not cr["domain_b_touched"]),
        "domain_b_touched": cr["domain_b_touched"],
        "domain_b_ref_hits": cr["domain_b_ref_hits"],
        "forbidden_import_hits": cr["forbidden_import_hits"],
    }

    # Test 5: Model guard + 429 CB unit test
    high_rejected = False
    try:
        validate_m2_model("gemini-4-neon-high")
    except ValueError:
        high_rejected = True
    med_accepted = validate_m2_model(MODEL_M2) == MODEL_M2
    cb_429_triggers = detect_429_in_result({"stderr_tail": "HTTP 429 RESOURCE_EXHAUSTED quota exceeded"})
    cb_ok_no_fp = not detect_429_in_result({"stderr_tail": "", "text": "def diagnose(h, e): return {}"})
    tests["test5_model_guard_and_429_cb"] = {
        "passed": bool(high_rejected and med_accepted and cb_429_triggers and cb_ok_no_fp),
        "neon_high_rejected": high_rejected,
        "neon_medium_accepted": med_accepted,
        "cb_429_triggers": cb_429_triggers,
        "cb_no_false_positive": cb_ok_no_fp,
    }

    # Test 6: Independent zero-leak / zero-hint audit on real evolution prompt
    sample_prompt = build_meta_evolution_prompt(META_V0_GREEDY_CODE, ev1["train"], 1, MAX_TOTAL_CALLS, [])
    pa = audit_prompt_zero_hint_leak(sample_prompt)
    tests["test6_zero_leak_zero_hint_prompt_audit"] = {
        "passed": bool(pa["eval_leak_zero"] and pa["scaffold_zero_hint_pass"]),
        **pa,
    }

    all_passed = all(bool(t["passed"]) for t in tests.values())
    return {
        "all_passed": all_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tests": tests,
        "m0_eval": ev1,
    }


def _save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase M2 Stage M2-0 Retry 1 meta_agent evolution")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present")
    args = parser.parse_args()

    t_start = time.perf_counter()
    PROTO_DIR.mkdir(parents=True, exist_ok=True)

    m0_path = PROTO_DIR / "meta_v0_greedy.py"
    m0_path.write_text(META_V0_GREEDY_CODE, encoding="utf-8")

    hygiene_start = check_hygiene()
    cleanroom_audit = run_cleanroom_and_domain_b_audit()
    if not cleanroom_audit["clean"]:
        raise RuntimeError(f"Cleanroom/Domain-B audit failed: {cleanroom_audit}")

    anchors = load_domain_a_empirical_anchors()
    episodes_by_split = build_12_replay_episodes(anchors)

    print("[Step 0 M2-0 R1] Running 6 mandatory Fail-Fast checks (0 API calls)...", flush=True)
    step0 = run_step0_checks(episodes_by_split)
    for k, v in step0["tests"].items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    m0_eval = step0["m0_eval"]
    print(
        f"  M_0 baseline: Train fitness={m0_eval['train_meta_fitness']:.2f} "
        f"(val={m0_eval['train']['ood_final_mean']:.2f}, rej={m0_eval['train']['trap_avoidance_rate']*100:.1f}%, "
        f"syn={m0_eval['train']['stone_synergy_rate']*100:.1f}%, dp={m0_eval['train']['diag_prompt_quality']*100:.1f}%) | "
        f"Internal-OOD(hidden)={m0_eval['internal_ood_meta_fitness']:.2f}",
        flush=True,
    )
    print(f"[Step 0 M2-0 R1] Completed in {step0['elapsed_sec']}s | all_pass={step0['all_passed']}", flush=True)
    if not step0["all_passed"]:
        print(json.dumps(step0["tests"], indent=2, ensure_ascii=False), flush=True)
        return 1

    validate_m2_model(MODEL_M2)
    client = AgyClient(
        ledger_path=LEDGER_PATH,
        model=MODEL_M2,
        max_total_calls=MAX_TOTAL_CALLS,
        print_timeout_sec=PRINT_TIMEOUT_SEC,
    )

    champ_code = META_V0_GREEDY_CODE
    champ_eval = m0_eval
    all_emitted_prompts: list[dict[str, Any]] = []
    history_notes: list[str] = []
    step_records: list[dict[str, Any]] = []
    start_step = 1
    aborted_quota_429 = False
    aborted_consecutive_errors = False
    abort_detail: str | None = None

    if args.resume and CKPT_PATH.exists():
        ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        champ_code = ckpt["champ_code"]
        champ_eval = ckpt["champ_eval"]
        all_emitted_prompts = ckpt["all_emitted_prompts"]
        history_notes = ckpt["history_notes"]
        step_records = ckpt["step_records"]
        start_step = int(ckpt["next_step"])
        print(f"[Resume M2-0 R1] Resuming from step {start_step} (champ train={champ_eval['train_meta_fitness']:.2f})", flush=True)

    print(
        f"\n[M2-0 R1 2nd-Order Meta-Evolution] Starting {MAX_TOTAL_CALLS} steps from M_0 "
        f"(train_fitness={champ_eval['train_meta_fitness']:.2f}, model={MODEL_M2})...",
        flush=True,
    )

    consec_err = 0
    for step_num in range(start_step, MAX_TOTAL_CALLS + 1):
        prompt = build_meta_evolution_prompt(
            champ_code, champ_eval["train"], step_num, MAX_TOTAL_CALLS, history_notes
        )
        p_audit = audit_prompt_zero_hint_leak(prompt)
        if not (p_audit["eval_leak_zero"] and p_audit["scaffold_zero_hint_pass"]):
            raise RuntimeError(f"Fail-Close: emitted prompt failed zero-hint/leak audit: {p_audit}")

        all_emitted_prompts.append(
            {
                "call_idx": step_num,
                "tag": f"m2_0_r1_s{step_num}",
                "sha12": sha12_text(prompt),
                "chars": len(prompt),
                "audit": p_audit,
                "prompt": prompt,
            }
        )

        try:
            call_res = client.call(prompt, tag=f"m2_0_r1_s{step_num}", model_override=MODEL_M2)
        except (HardCapExceeded, CircuitBreakerOpen) as exc:
            aborted_consecutive_errors = True
            abort_detail = str(exc)
            break

        raw_text = str(call_res.get("text") or "")
        raw_path = PROTO_DIR / f"raw_call{step_num}_m2_0_r1_s{step_num}.txt"
        raw_path.write_text(raw_text, encoding="utf-8")

        if detect_429_in_result(call_res):
            aborted_quota_429 = True
            abort_detail = f"HTTP 429 / quota detected at step {step_num}"
            break

        if call_res.get("failed") or not raw_text.strip():
            consec_err += 1
            reason = f"api_call_failed:{call_res.get('json_error') or call_res.get('stderr_tail', '')[:80]}"
            step_records.append(
                {
                    "step": step_num,
                    "promoted": False,
                    "decision_reason": reason,
                    "train_meta_fitness": 0.0,
                    "internal_ood_meta_fitness": 0.0,
                }
            )
            history_notes.append(f"  step {step_num}: REJECTED ({reason})")
            (PROTO_DIR / f"meta_step{step_num}.py").write_text(champ_code, encoding="utf-8")
            print(f"  [Step {step_num}/{MAX_TOTAL_CALLS}] REJECTED ({reason})", flush=True)
            if consec_err >= 2:
                aborted_consecutive_errors = True
                abort_detail = "2 consecutive API/empty failures"
                break
            continue

        consec_err = 0
        ok_ext, cand_code, ext_mode = extract_candidate_python(raw_text, champ_code)
        cand_path = PROTO_DIR / f"meta_cand_step{step_num}.py"
        cand_path.write_text(cand_code, encoding="utf-8")

        if not ok_ext:
            step_records.append(
                {
                    "step": step_num,
                    "promoted": False,
                    "decision_reason": f"extract_failed:{ext_mode}",
                    "train_meta_fitness": 0.0,
                    "internal_ood_meta_fitness": 0.0,
                    "cand_sha12": sha12_text(cand_code),
                }
            )
            history_notes.append(f"  step {step_num}: REJECTED (extract_failed:{ext_mode})")
            (PROTO_DIR / f"meta_step{step_num}.py").write_text(champ_code, encoding="utf-8")
            print(f"  [Step {step_num}/{MAX_TOTAL_CALLS}] REJECTED (extract_failed:{ext_mode})", flush=True)
            continue

        ok_ast, ast_errs = audit_meta_agent_ast(cand_code, max_lines=MAX_META_AGENT_LINES)
        if not ok_ast:
            step_records.append(
                {
                    "step": step_num,
                    "promoted": False,
                    "decision_reason": f"ast_audit_failed:{ast_errs[:3]}",
                    "ast_errors": ast_errs,
                    "train_meta_fitness": 0.0,
                    "internal_ood_meta_fitness": 0.0,
                    "lines": len(cand_code.splitlines()),
                    "cand_sha12": sha12_text(cand_code),
                }
            )
            history_notes.append(f"  step {step_num}: REJECTED (ast_audit_failed:{ast_errs[:2]})")
            (PROTO_DIR / f"meta_step{step_num}.py").write_text(champ_code, encoding="utf-8")
            print(
                f"  [Step {step_num}/{MAX_TOTAL_CALLS}] REJECTED (ast_audit_failed: L={len(cand_code.splitlines())} {ast_errs[:2]})",
                flush=True,
            )
            continue

        cand_eval = evaluate_meta_agent(cand_code, episodes_by_split)
        cand_tr = cand_eval["train_meta_fitness"]
        cand_ood = cand_eval["internal_ood_meta_fitness"]
        delta_tr = round(cand_tr - champ_eval["train_meta_fitness"], 4)
        cand_struct = inspect_meta_structure(cand_code)

        promoted = bool(cand_eval["ok"] and delta_tr >= 0.5)
        if promoted:
            champ_code = cand_code
            champ_eval = cand_eval
            reason = f"promoted: train_delta={delta_tr:+.2f}"
        else:
            reason = f"rejected: ok={cand_eval['ok']}, train_delta={delta_tr:+.2f} < +0.50"

        (PROTO_DIR / f"meta_step{step_num}.py").write_text(champ_code, encoding="utf-8")

        rec = {
            "step": step_num,
            "extract_mode": ext_mode,
            "promoted": promoted,
            "decision_reason": reason,
            "train_meta_fitness": cand_tr,
            "internal_ood_meta_fitness": cand_ood,
            "train_delta_vs_parent": delta_tr,
            "train_breakdown": {
                "val_final_mean": cand_eval["train"]["ood_final_mean"],
                "trap_avoidance_rate": cand_eval["train"]["trap_avoidance_rate"],
                "stone_synergy_rate": cand_eval["train"]["stone_synergy_rate"],
                "diag_prompt_quality": cand_eval["train"]["diag_prompt_quality"],
                "rpc_errors": cand_eval["train"]["rpc_errors"],
            },
            "internal_ood_breakdown": {
                "val_final_mean": cand_eval["internal_ood"]["ood_final_mean"],
                "trap_avoidance_rate": cand_eval["internal_ood"]["trap_avoidance_rate"],
                "stone_synergy_rate": cand_eval["internal_ood"]["stone_synergy_rate"],
                "diag_prompt_quality": cand_eval["internal_ood"]["diag_prompt_quality"],
                "rpc_errors": cand_eval["internal_ood"]["rpc_errors"],
            },
            "structure": cand_struct,
            "cand_sha12": sha12_text(cand_code),
            "champ_sha12_after": sha12_text(champ_code),
            "api_elapsed_sec": call_res.get("elapsed_sec"),
            "api_tokens": call_res.get("tokens"),
        }
        step_records.append(rec)

        history_notes.append(
            f"  step {step_num}: {'PROMOTED' if promoted else 'REJECTED'} "
            f"(train_fitness={cand_tr:.2f}, delta={delta_tr:+.2f}, "
            f"val={cand_eval['train']['ood_final_mean']:.2f}, "
            f"rej={cand_eval['train']['trap_avoidance_rate']*100:.0f}%, "
            f"ref={cand_eval['train']['stone_synergy_rate']*100:.0f}%, "
            f"qual={cand_eval['train']['diag_prompt_quality']*100:.0f}%)"
        )

        elapsed = time.perf_counter() - t_start
        rem_steps = MAX_TOTAL_CALLS - step_num
        rem_est = (elapsed / step_num) * rem_steps if step_num > 0 else 0.0
        print(
            f"  [Step {step_num}/{MAX_TOTAL_CALLS} | call {client.used_calls()}/{MAX_TOTAL_CALLS}] "
            f"{'PROMOTED' if promoted else 'REJECTED'} | "
            f"train={cand_tr:.2f} (delta={delta_tr:+.2f}) | hidden_ood={cand_ood:.2f} | "
            f"rej={cand_eval['train']['trap_avoidance_rate']*100:.0f}% "
            f"syn={cand_eval['train']['stone_synergy_rate']*100:.0f}% "
            f"dp={cand_eval['train']['diag_prompt_quality']*100:.0f}% | "
            f"L={cand_struct['lines']} S={cand_struct['ast_stmts']} helpers={cand_struct['helper_func_count']} | "
            f"el={elapsed:.1f}s rem~{rem_est:.1f}s",
            flush=True,
        )

        _save_json_atomic(
            CKPT_PATH,
            {
                "next_step": step_num + 1,
                "champ_code": champ_code,
                "champ_eval": champ_eval,
                "all_emitted_prompts": all_emitted_prompts,
                "history_notes": history_notes,
                "step_records": step_records,
            },
        )

    best_path = PROTO_DIR / "meta_best_m2_0.py"
    best_path.write_text(champ_code, encoding="utf-8")

    m0_struct = inspect_meta_structure(META_V0_GREEDY_CODE)
    best_struct = inspect_meta_structure(champ_code)
    udiff = list(
        difflib.unified_diff(
            META_V0_GREEDY_CODE.splitlines(),
            champ_code.splitlines(),
            fromfile="meta_v0_greedy.py",
            tofile="meta_best_m2_0.py",
            lineterm="",
        )
    )

    cum_calls = client.used_calls()
    if len(all_emitted_prompts) != cum_calls:
        raise RuntimeError(
            f"Prompt persistence invariant violated: len(all_emitted_prompts)={len(all_emitted_prompts)} != cumulative_calls={cum_calls}"
        )

    all_leak_hits = [h for p in all_emitted_prompts for h in p["audit"]["leak_hits"]]
    all_hint_hits = [h for p in all_emitted_prompts for h in p["audit"]["hint_hits"]]
    prompt_audit = {
        "total_prompts_audited": len(all_emitted_prompts),
        "eval_leak_zero": len(all_leak_hits) == 0,
        "scaffold_zero_hint_pass": len(all_hint_hits) == 0,
        "leak_hits": all_leak_hits,
        "hint_hits": all_hint_hits,
    }

    hygiene_end = check_hygiene()
    cleanroom_end = run_cleanroom_and_domain_b_audit()
    ledger_data = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"calls": []}
    promoted_count = sum(1 for r in step_records if r.get("promoted"))

    report = {
        "schema_version": "m2_0_r1_meta_evolve_v1",
        "phase": "M2-0-R1",
        "rfc": "specs/RFC_M2_HYPER_RSI.md",
        "model_requested": MODEL_M2,
        "allowed_models": sorted(ALLOWED_MODELS_M2),
        "max_total_calls": MAX_TOTAL_CALLS,
        "max_meta_agent_lines": MAX_META_AGENT_LINES,
        "domain_b_touched": bool(cleanroom_audit["domain_b_touched"] or cleanroom_end["domain_b_touched"]),
        "aborted_quota_429": aborted_quota_429,
        "aborted_consecutive_errors": aborted_consecutive_errors,
        "abort_detail": abort_detail,
        "domain_a_empirical_anchors": anchors,
        "hygiene_start": hygiene_start,
        "hygiene_end": hygiene_end,
        "cleanroom_audit": cleanroom_end,
        "step0": {
            "all_passed": step0["all_passed"],
            "elapsed_sec": step0["elapsed_sec"],
            "tests": step0["tests"],
        },
        "m0_baseline": {
            "path": "sandbox_outputs/m2_hyper_rsi/proto_m2_0_r1/meta_v0_greedy.py",
            "sha12": sha12_text(META_V0_GREEDY_CODE),
            "structure": m0_struct,
            "train_meta_fitness": m0_eval["train_meta_fitness"],
            "internal_ood_meta_fitness": m0_eval["internal_ood_meta_fitness"],
            "train": m0_eval["train"],
            "internal_ood": m0_eval["internal_ood"],
        },
        "steps": step_records,
        "m_best": {
            "path": "sandbox_outputs/m2_hyper_rsi/proto_m2_0_r1/meta_best_m2_0.py",
            "sha12": sha12_text(champ_code),
            "promoted_count": promoted_count,
            "structure": best_struct,
            "train_meta_fitness": champ_eval["train_meta_fitness"],
            "internal_ood_meta_fitness": champ_eval["internal_ood_meta_fitness"],
            "train_gain_vs_m0": round(champ_eval["train_meta_fitness"] - m0_eval["train_meta_fitness"], 4),
            "internal_ood_gain_vs_m0": round(
                champ_eval["internal_ood_meta_fitness"] - m0_eval["internal_ood_meta_fitness"], 4
            ),
            "train": champ_eval["train"],
            "internal_ood": champ_eval["internal_ood"],
            "diff_vs_m0_lines": len(udiff),
            "diff_vs_m0_preview": udiff[:120],
        },
        "all_emitted_prompts": all_emitted_prompts,
        "prompt_audit": prompt_audit,
        "agy_usage": {
            "cumulative_calls": cum_calls,
            "max_total_calls": MAX_TOTAL_CALLS,
            "token_totals": client.token_totals(),
            "ledger_path": str(LEDGER_PATH),
            "all_ledger_calls": ledger_data.get("calls", []),
        },
        "total_wall_elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    _save_json_atomic(REPORT_PATH, report)
    rep_sha12 = hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest()[:12]
    print(
        f"\n[COMPLETE M2-0 R1] Saved -> {REPORT_PATH.relative_to(ROOT_DIR)} (SHA12={rep_sha12}) | "
        f"calls={cum_calls}/{MAX_TOTAL_CALLS} | prompts={len(all_emitted_prompts)} | "
        f"domain_b_touched={report['domain_b_touched']} | "
        f"M_0 -> M_best: Train {m0_eval['train_meta_fitness']:.2f} -> {champ_eval['train_meta_fitness']:.2f} "
        f"(OOD {m0_eval['internal_ood_meta_fitness']:.2f} -> {champ_eval['internal_ood_meta_fitness']:.2f}, "
        f"prom={promoted_count}/3) | wall={report['total_wall_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
