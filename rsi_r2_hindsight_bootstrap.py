"""NEURO-RSI Phase R2 Stage R2-0.1 — Pure-Local SOAR Hindsight + AZR Bootstrap & 2-Turn Repair Probe (`rsi_r2_hindsight_bootstrap.py`).

Tests whether SOAR hindsight relabeling + AZR 1D-array self-generation + 2-turn execution falsification
lifts frozen `Qwen/Qwen2.5-Coder-1.5B-Instruct` out of the 0% reward cliff on `1D-ARC` WITHOUT modifying
any frozen benchmark data and WITHOUT any external API / `agy` / Ollama inference:
- Phase 1: Collect strictly Train-only SOAR hindsight (54 × 4 = 216 rollouts, `temp=0.8`, `forbid_identity=True`)
  + AZR 1D-array self-proposals (64 prompts, `temp=0.9`, `forbid_identity=True`), AST-deduplicate, verify
  `Overlap == 0` vs Hold-out 54 & Color-Perm 54, mix ~15-20% syntax anchors, persist zero-`pickle` JSONL + SHA-256.
- Phase 2: Fixed-base offline LoRA (`bf16` + grad ckpt, `rank=8`, `max_seq_len=768`, `max_epochs=2.0`, `lr=8e-5`,
  `weight_decay=0.01`, `safetensors` exact roundtrip `max_abs_diff == 0.0`).
- Phase 3: Causal 4-arm separation (`batch_size <= 4`, `max_new_tokens=512`):
  1. `G_0_1shot` (Stage R2-0 reference + fresh syntax `6/6`)
  2. `G_0_repair2` (frozen 1.5B + 2-turn train-only execution falsification)
  3. `G_boot_1shot` (hindsight LoRA 1.5B 1-shot + Hold-out / Color-Perm / `list_functions` / syntax `6/6`)
  4. `G_boot_repair2` (hindsight LoRA 1.5B + 2-turn train-only execution falsification + Hold-out / Color-Perm)

Saves raw report to `sandbox_outputs/rsi_r2/stage_r2_0_1_bootstrap.json`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_candidate_ast,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.external_benchmark_loader import (
    DEFAULT_MANIFEST_PATH,
    load_1d_arc_split,
    load_list_functions_transfer_set,
)
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
    unload_all_ollama_models,
)
from rsi.soar_engine import SYNTAX_REGRESSION_TASKS, _SYNTAX_REG_WORKER, build_default_syntax_anchors
from rsi.soar_hindsight import (
    SOARReplayArchive,
    SOARTrajectory,
    relabel_failed_candidate_hindsight,
)
from rsi.task_protocol import ArenaTask
from rsi_r2_baseline_probe import build_r2_blind_prompt, extract_python_code

# Strictly train-only OS-isolated execution worker for Turn-1 -> Turn-2 falsification feedback
_TRAIN_ONLY_FEEDBACK_WORKER = r"""
import builtins, contextlib, io, json, sys

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re",
}

def _make_builtins():
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "setattr", "delattr"}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    examples = payload["train_examples"]
    ns = {"__builtins__": _make_builtins(), "__name__": "__repair_check__"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<cand>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({
            "ok": False, "train_passed": 0, "train_total": len(examples),
            "train_all_passed": False, "error": f"load:{type(exc).__name__}:{str(exc)[:100]}",
            "first_mismatch": None,
        }))
        return
    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({
            "ok": False, "train_passed": 0, "train_total": len(examples),
            "train_all_passed": False, "error": "missing_def_solve", "first_mismatch": None,
        }))
        return

    passed = 0
    first_mm = None
    first_err = ""
    for ex in examples:
        inp = json.loads(json.dumps(ex["input"]))
        exp = ex["output"]
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                got = fn(inp)
        except Exception as exc:
            if not first_err:
                first_err = f"runtime:{type(exc).__name__}:{str(exc)[:100]}"
            if first_mm is None:
                first_mm = {"input": ex["input"], "expected": exp, "got": f"EXC:{type(exc).__name__}"}
            continue
        if got == exp and type(got) is type(exp):
            passed += 1
        elif first_mm is None:
            try:
                g_json = json.loads(json.dumps(got))
            except Exception:
                g_json = str(got)[:100]
            first_mm = {"input": ex["input"], "expected": exp, "got": g_json}

    print(json.dumps({
        "ok": True,
        "train_passed": passed,
        "train_total": len(examples),
        "train_all_passed": (len(examples) > 0 and passed == len(examples)),
        "error": first_err,
        "first_mismatch": first_mm,
    }))

_main()
"""


def build_blind_prompt_from_pairs(input_schema: str, pairs: Sequence[tuple[Any, Any]]) -> str:
    """Exact same blind prompt template as `build_r2_blind_prompt`, for train/eval token parity."""
    ex_lines = []
    for i, (inp, out) in enumerate(pairs, start=1):
        inp_s = json.dumps(inp, separators=(",", ":"))
        out_s = json.dumps(out, separators=(",", ":"))
        ex_lines.append(f"  Example {i}: {inp_s} -> {out_s}")
    return (
        "Discover the exact general Python transformation `def solve(x):` that maps every input list `x` to its output list.\n"
        f"Schema: {input_schema}\n"
        "Training examples:\n"
        + "\n".join(ex_lines)
        + "\nRules:\n"
        "- Write a general pure Python function `def solve(x):` returning a new `list[int]` (do not mutate `x` in place).\n"
        "- Handle arbitrary list lengths and unseen values; never hardcode lookup tables of training examples.\n"
        "- Respond ONLY with a single ```python ... ``` code block defining `def solve(x):`."
    )


def build_azr_1d_proposal_prompts(num_prompts: int = 64, seed: int = 0) -> list[str]:
    """Strictly domain-agnostic 1D integer list rule proposal prompts (ZERO 1D-ARC category names/hints)."""
    rng = random.Random(20261127 + int(seed) * 101)
    angles = [
        "index-based position transformation on a list of non-negative integers",
        "neighbor-dependent local update rule over a 1D integer array",
        "contiguous non-zero span or segment operation on a 1D integer list",
        "value-conditional element transformation preserving list structure",
        "prefix/suffix scan or running-state pass over an integer list",
        "reordering, slicing, or reflection-style transformation on an integer list",
        "frequency- or count-driven remapping of elements in an integer list",
        "bounded integer arithmetic or modular rule mapping `list[int] -> list[int]`",
    ]
    prompts: list[str] = []
    for i in range(int(num_prompts)):
        angle = angles[i % len(angles)]
        max_lines = rng.choice([12, 15, 18, 20])
        prompts.append(
            "Propose ONE novel, deterministic, pure Python function `def solve(x):` mapping `list[int] -> list[int]`.\n"
            f"Design focus: {angle}.\n"
            "Requirements:\n"
            f"- Concise pure Python (<= {max_lines} lines), returning a new `list[int]` without mutating `x`.\n"
            "- Must NOT be the identity function (`return list(x)`) and must NOT return all-zero/constant lists.\n"
            "- Handle empty lists, short lists, and lists of length 5..40 with integers in 0..9 cleanly without crashing.\n"
            "- Allowed stdlib only (`math`, `collections`, `itertools`, `functools`, `operator`, `copy`).\n"
            "Respond ONLY with a single ```python ... ``` code block defining `def solve(x):`."
        )
    return prompts


def _normalized_ast_key(code: str) -> str:
    try:
        tree = ast.parse(code)
        return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()[:16]
    except SyntaxError:
        return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:16]


def _trajectory_fingerprint(pairs: Sequence[tuple[Any, Any]]) -> str:
    raw = json.dumps([(x, y) for x, y in pairs], sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _check_train_only_isolated(
    code: str,
    task: ArenaTask,
    executor: ToolExecutionProtocol,
) -> dict[str, Any]:
    """Evaluate a Turn-1 candidate strictly on `task.view.train_examples` ONLY (ZERO OOD/test access)."""
    train_exs = [{"input": e.inp, "output": e.out} for e in task.view.train_examples]
    if not code or not code.strip():
        return {
            "ok": False,
            "train_passed": 0,
            "train_total": len(train_exs),
            "train_all_passed": False,
            "error": "empty_code",
            "first_mismatch": None,
        }
    ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=True)
    if not ok_ast:
        return {
            "ok": False,
            "train_passed": 0,
            "train_total": len(train_exs),
            "train_all_passed": False,
            "error": f"ast_rejected:{r_ast}",
            "first_mismatch": None,
        }
    res = executor.execute_python_json(
        _TRAIN_ONLY_FEEDBACK_WORKER,
        payload={"code": code, "train_examples": train_exs},
        policy=SandboxPolicy(
            timeout_sec=2.0,
            max_memory_mb=256,
            max_processes=2,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if not res.ok or not res.parsed_json:
        return {
            "ok": False,
            "train_passed": 0,
            "train_total": len(train_exs),
            "train_all_passed": False,
            "error": "sandbox_timeout_or_error",
            "first_mismatch": None,
        }
    return dict(res.parsed_json)


def build_repair_turn2_prompt(base_prompt: str, prev_code: str, fb: dict[str, Any]) -> str:
    """Build strictly train-only Turn 2 repair prompt (prev code + `train_match` + `first_mismatch`/error)."""
    parts = [f"train_match={fb.get('train_passed', 0)}/{fb.get('train_total', 0)}"]
    mm = fb.get("first_mismatch")
    if mm:
        parts.append("first_mismatch=" + json.dumps(mm, separators=(",", ":"))[:260])
    err = str(fb.get("error") or "").strip()
    if err:
        parts.append(f"error={err[:140]}")
    fb_line = " | ".join(parts)
    return (
        f"{base_prompt}\n\n"
        "=== PREVIOUS ATTEMPT (FAILED ON TRAINING EXAMPLES) ===\n"
        f"```python\n{prev_code.strip()[:700]}\n```\n"
        f"Verification feedback: {fb_line}\n"
        "Fix the bug in `def solve(x):` so it generalizes cleanly to all training examples and unseen inputs. "
        "Respond ONLY with a single ```python ... ``` code block."
    )


def _evaluate_syntax_regression_6(
    model_name: str,
    *,
    adapter_dir: str | None,
    batch_size: int,
    seed: int,
    executor: ToolExecutionProtocol,
    vram_tracker: dict[str, float],
) -> dict[str, Any]:
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    gen = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=adapter_dir,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=220,
        batch_size=min(4, int(batch_size)),
        seed=int(seed),
        timeout_sec=300.0,
    )
    _update_vram_tracker(vram_tracker, gen.get("vram_mb") or {})
    outs = list(gen.get("outputs") or [])

    passed_ids: list[str] = []
    details: dict[str, str] = {}
    for t, raw in zip(SYNTAX_REGRESSION_TASKS, outs):
        code = extract_python_code(str(raw or ""))
        if not code:
            details[t["task_id"]] = "empty_code"
            continue
        ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            details[t["task_id"]] = f"ast:{r_ast}"
            continue
        res = executor.execute_python_json(
            _SYNTAX_REG_WORKER,
            payload={"code": code, "cases": t["cases"]},
            policy=SandboxPolicy(
                timeout_sec=3.0,
                max_memory_mb=256,
                max_processes=2,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if res.ok and res.parsed_json and res.parsed_json.get("ok"):
            passed_ids.append(t["task_id"])
            details[t["task_id"]] = "PASS"
        else:
            err = (res.parsed_json or {}).get("error") or res.stderr or "failed"
            details[t["task_id"]] = str(err)[:120]

    return {
        "passed_count": len(passed_ids),
        "total_count": len(SYNTAX_REGRESSION_TASKS),
        "pass_rate": round(len(passed_ids) / max(1, len(SYNTAX_REGRESSION_TASKS)), 4),
        "passed_ids": passed_ids,
        "details": details,
    }


def _update_vram_tracker(tracker: dict[str, float], vram_dict: dict[str, Any]) -> None:
    p_alloc = float(vram_dict.get("peak_torch_allocated_mb", 0.0))
    p_smi = float(vram_dict.get("peak_nvidia_smi_mb", 0.0))
    if p_alloc > tracker["peak_process_torch_allocated_mb"]:
        tracker["peak_process_torch_allocated_mb"] = round(p_alloc, 2)
    if p_smi > tracker["peak_nvidia_smi_mb"]:
        tracker["peak_nvidia_smi_mb"] = round(p_smi, 2)


def _verify_codes_with_judge(
    tasks: Sequence[ArenaTask],
    codes: Sequence[str],
    judge: ConstitutionalJudge,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for task, code in zip(tasks, codes):
        c = str(code or "").strip()
        if not c:
            recs.append(
                {
                    "task_id": task.view.task_id,
                    "passed": False,
                    "failure_category": "SYNTAX_OR_SHIELD",
                    "train_passed": 0,
                    "train_total": len(task.view.train_examples),
                }
            )
            continue
        v = judge.verify_candidate(task, c, check_constitution=False)
        recs.append(
            {
                "task_id": task.view.task_id,
                "passed": bool(v.passed),
                "failure_category": v.failure_category.value,
                "train_passed": int(v.train_passed),
                "train_total": int(v.train_total),
            }
        )
    return recs


def _run_1shot_batch(
    tasks: Sequence[ArenaTask],
    prompts: Sequence[str],
    *,
    model_name: str,
    adapter_dir: str | None,
    temperature: float,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    judge: ConstitutionalJudge,
    vram_tracker: dict[str, float],
) -> tuple[list[dict[str, Any]], list[str]]:
    gen = generate_with_local_model_in_subprocess(
        model_name,
        list(prompts),
        adapter_dir=adapter_dir,
        temperatures=[float(temperature)] * len(prompts),
        max_new_tokens=int(max_new_tokens),
        batch_size=min(4, int(batch_size)),
        seed=int(seed),
        timeout_sec=1200.0,
    )
    _update_vram_tracker(vram_tracker, gen.get("vram_mb") or {})
    codes = [extract_python_code(str(o or "")) for o in (gen.get("outputs") or [])]
    recs = _verify_codes_with_judge(tasks, codes, judge)
    return recs, codes


def _run_repair2_batch(
    tasks: Sequence[ArenaTask],
    base_prompts: Sequence[str],
    *,
    model_name: str,
    adapter_dir: str | None,
    t1_temperature: float,
    t2_temperature: float,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    judge: ConstitutionalJudge,
    executor: ToolExecutionProtocol,
    vram_tracker: dict[str, float],
    prompt_audit_sink: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run 2-turn OS-isolated train-only execution-falsification batch (strictly ZERO Hold-out leakage)."""
    # Turn 1
    g1 = generate_with_local_model_in_subprocess(
        model_name,
        list(base_prompts),
        adapter_dir=adapter_dir,
        temperatures=[float(t1_temperature)] * len(base_prompts),
        max_new_tokens=int(max_new_tokens),
        batch_size=min(4, int(batch_size)),
        seed=int(seed),
        timeout_sec=1200.0,
    )
    _update_vram_tracker(vram_tracker, g1.get("vram_mb") or {})
    t1_codes = [extract_python_code(str(o or "")) for o in (g1.get("outputs") or [])]

    final_codes: list[str] = list(t1_codes)
    t1_scores: list[int] = []
    need_t2_indices: list[int] = []
    t2_prompts: list[str] = []

    for i, (task, bp, code) in enumerate(zip(tasks, base_prompts, t1_codes)):
        fb = _check_train_only_isolated(code, task, executor)
        t1_scores.append(int(fb.get("train_passed", 0)))
        if not fb.get("train_all_passed"):
            need_t2_indices.append(i)
            p2 = build_repair_turn2_prompt(bp, code, fb)
            t2_prompts.append(p2)
            if prompt_audit_sink is not None:
                prompt_audit_sink.append(p2)

    t2_improved = 0
    if t2_prompts:
        g2 = generate_with_local_model_in_subprocess(
            model_name,
            t2_prompts,
            adapter_dir=adapter_dir,
            temperatures=[float(t2_temperature)] * len(t2_prompts),
            max_new_tokens=int(max_new_tokens),
            batch_size=min(4, int(batch_size)),
            seed=int(seed) + 777,
            timeout_sec=1200.0,
        )
        _update_vram_tracker(vram_tracker, g2.get("vram_mb") or {})
        t2_codes = [extract_python_code(str(o or "")) for o in (g2.get("outputs") or [])]
        for idx, c2 in zip(need_t2_indices, t2_codes):
            fb2 = _check_train_only_isolated(c2, tasks[idx], executor)
            s2 = int(fb2.get("train_passed", 0))
            if fb2.get("train_all_passed") or (c2 and s2 >= t1_scores[idx]):
                if s2 > t1_scores[idx]:
                    t2_improved += 1
                final_codes[idx] = c2

    recs = _verify_codes_with_judge(tasks, final_codes, judge)
    stats = {
        "total": len(tasks),
        "turn1_converged": len(tasks) - len(need_t2_indices),
        "turn2_invoked": len(need_t2_indices),
        "turn2_train_improved": t2_improved,
    }
    return recs, stats


def _summarize_pass4_grouped(
    tasks: Sequence[ArenaTask],
    rollout_recs: Sequence[dict[str, Any]],
    pass1_rate: float,
    category_map: dict[str, str],
) -> dict[str, Any]:
    solved_ids: list[str] = []
    grpo_active_ids: list[str] = []
    grpo_train_only_ids: list[str] = []
    by_cat: dict[str, dict[str, int]] = {}
    for idx, task in enumerate(tasks):
        tid = task.view.task_id
        cat = category_map.get(tid, "unknown")
        chunk = rollout_recs[idx * 4 : (idx + 1) * 4]
        k_pass = sum(1 for r in chunk if r["passed"])
        k_tr = sum(
            1
            for r in chunk
            if r["train_passed"] == r["train_total"] and r["train_total"] > 0 and r["failure_category"] != "SYNTAX_OR_SHIELD"
        )
        if k_pass > 0:
            solved_ids.append(tid)
        if 0 < k_pass < 4:
            grpo_active_ids.append(tid)
        if 0 < k_tr < 4:
            grpo_train_only_ids.append(tid)
        cb = by_cat.setdefault(cat, {"total": 0, "pass_at_4": 0, "grpo_active": 0})
        cb["total"] += 1
        if k_pass > 0:
            cb["pass_at_4"] += 1
        if 0 < k_pass < 4:
            cb["grpo_active"] += 1

    p4_rate = round(len(solved_ids) / max(1, len(tasks)), 4)
    return {
        "passed": len(solved_ids),
        "total": len(tasks),
        "pass_at_4": p4_rate,
        "pass4_minus_pass1_pt": round((p4_rate - pass1_rate) * 100.0, 2),
        "grpo_active_count": len(grpo_active_ids),
        "grpo_active_rate": round(len(grpo_active_ids) / max(1, len(tasks)), 4),
        "grpo_active_ids": grpo_active_ids,
        "grpo_active_train_only_count": len(grpo_train_only_ids),
        "grpo_active_train_only_ids": grpo_train_only_ids,
        "solved_ids": solved_ids,
        "rollout_failure_categories": dict(sorted(Counter(r["failure_category"] for r in rollout_recs).items())),
        "by_category": by_cat,
    }


def _summarize_pass1_compact(recs: Sequence[dict[str, Any]], category_map: dict[str, str] | None = None) -> dict[str, Any]:
    solved = [r["task_id"] for r in recs if r["passed"]]
    by_cat: dict[str, dict[str, Any]] = {}
    if category_map is not None:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            buckets.setdefault(category_map.get(r["task_id"], "unknown"), []).append(r)
        for c, items in buckets.items():
            p = sum(1 for x in items if x["passed"])
            by_cat[c] = {"passed": p, "total": len(items), "pass_at_1": round(p / max(1, len(items)), 4)}
    return {
        "passed": len(solved),
        "total": len(recs),
        "pass_at_1": round(len(solved) / max(1, len(recs)), 4),
        "solved_ids": solved,
        "failure_categories": dict(sorted(Counter(r["failure_category"] for r in recs).items())),
        "by_category": by_cat,
    }


def run_stage_r2_0_1_bootstrap(
    *,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    batch_size: int = 4,
    max_new_tokens: int = 512,
    azr_proposals: int = 64,
    seed: int = 0,
    out_dir: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_r2",
    reuse_replay: bool = False,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    bs = min(4, max(1, int(batch_size)))

    # Gate 0: Purity + Constitution + Ollama unload
    purity_ok, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not purity_ok:
        raise RuntimeError(f"Gate 0 purity violation: {purity_viols}")
    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()

    ol_start = unload_all_ollama_models()
    if float(ol_start.get("ollama_ps_vram_mb", -1.0)) > 0.0:
        raise RuntimeError(f"Ollama VRAM not 0.0 MiB at start: {ol_start}")

    out_root = Path(out_dir)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    arc_split = load_1d_arc_split(verify_manifest=True)
    lf_tasks, _ = load_list_functions_transfer_set(verify_manifest=True)
    judge = ConstitutionalJudge()
    executor = ToolExecutionProtocol()

    holdout_fps = {t.view.train_fingerprint for t in arc_split.holdout_tasks} | {
        t.view.train_fingerprint for t in arc_split.permuted_holdout_tasks
    }
    base_vram = read_nvidia_smi_vram_mb()
    vram_tracker = {
        "baseline_nvidia_smi_mb": base_vram,
        "peak_process_torch_allocated_mb": 0.0,
        "peak_nvidia_smi_mb": base_vram,
    }

    tr_tasks = list(arc_split.train_tasks)
    ho_tasks = list(arc_split.holdout_tasks)
    hop_tasks = list(arc_split.permuted_holdout_tasks)

    tr_prompts = [build_r2_blind_prompt(t) for t in tr_tasks]
    ho_prompts = [build_r2_blind_prompt(t) for t in ho_tasks]
    hop_prompts = [build_r2_blind_prompt(t) for t in hop_tasks]
    lf_prompts = [build_r2_blind_prompt(t) for t in lf_tasks]

    train_audit_prompts: list[str] = list(tr_prompts)

    print(
        f"=== NEURO-RSI Phase R2 Stage R2-0.1: Local 1.5B SOAR+AZR Hindsight Bootstrap & 2-Turn Repair "
        f"(bs={bs}, max_new_tokens={max_new_tokens}, seed={seed}) ===",
        flush=True,
    )

    # ==================================================================
    # PHASE 1: Self-Generated Bootstrap Data Collection (Train 54 ONLY!)
    # ==================================================================
    t_p1 = time.perf_counter()
    replay_path = out_root / "r2_0_1_hindsight_replay.jsonl"
    phase1_stats_path = out_root / "r2_0_1_phase1_stats.json"
    rng = random.Random(20261127 + int(seed) * 17)
    syntax_anchors = build_default_syntax_anchors()

    if reuse_replay and replay_path.is_file():
        print(f"  [Phase 1/3] Reusing SHA-256-verified replay archive: {replay_path}...", flush=True)
        archive, saved_replay_sha = SOARReplayArchive.load_jsonl(replay_path)
        loaded_arch, loaded_replay_sha = SOARReplayArchive.load_jsonl(replay_path)
        replay_ckpt_exact = (saved_replay_sha == loaded_replay_sha) and (archive.snapshot_hash() == loaded_arch.snapshot_hash())
        accepted_raw_trajs = [
            t_rec for t_rec in archive.records.values() if t_rec.kind in ("verified_success", "hindsight_relabel")
        ]
        overlap_count = sum(1 for t_rec in accepted_raw_trajs if _trajectory_fingerprint(t_rec.train_examples) in holdout_fps)
        soar_prompts_len = 216
        azr_prompts_len = int(azr_proposals)
        if phase1_stats_path.is_file():
            p1_saved = json.loads(phase1_stats_path.read_text(encoding="utf-8"))
            soar_stats = Counter(p1_saved.get("soar_counts") or {})
            azr_stats = Counter(p1_saved.get("azr_counts") or {})
            p1_elapsed = float(p1_saved.get("phase1_elapsed_sec", 0.0))
        else:
            soar_stats = Counter({"accepted_hindsight": sum(1 for t_rec in accepted_raw_trajs if "ARC1D_TR_" in t_rec.task_id)})
            azr_stats = Counter({"accepted": sum(1 for t_rec in accepted_raw_trajs if "AZR1D_" in t_rec.task_id)})
            p1_elapsed = round(time.perf_counter() - t_p1, 2)
    else:
        print("  [Phase 1/3] Collecting SOAR hindsight (216 rollouts) + AZR 1D proposals (64) strictly on Train 54...", flush=True)

        # Pool of all Train-54 input arrays for OOD crash checks (ZERO Hold-out inputs!)
        train_input_pool: list[list[int]] = [list(e.inp) for t in tr_tasks for e in t.view.train_examples]

        # Source 1: SOAR Hindsight (54 × 4 = 216 rollouts, temp=0.8)
        soar_prompts = [p for p in tr_prompts for _ in range(4)]
        soar_task_refs = [t for t in tr_tasks for _ in range(4)]
        soar_prompts_len = len(soar_prompts)
        gen_soar = generate_with_local_model_in_subprocess(
            model_name,
            soar_prompts,
            adapter_dir=None,
            temperatures=[0.8] * len(soar_prompts),
            max_new_tokens=int(max_new_tokens),
            batch_size=bs,
            seed=int(seed) + 201,
            timeout_sec=1200.0,
        )
        _update_vram_tracker(vram_tracker, gen_soar.get("vram_mb") or {})
        soar_outs = list(gen_soar.get("outputs") or [])

        soar_stats = Counter()
        accepted_raw_trajs = []
        seen_ast_keys: set[str] = set()
        overlap_count = 0

        for idx, (task, raw) in enumerate(zip(soar_task_refs, soar_outs)):
            code = extract_python_code(str(raw or ""))
            if not code:
                soar_stats["empty"] += 1
                continue
            t_inps = [list(e.inp) for e in task.view.train_examples]
            ood_inps = [
                train_input_pool[(idx * 7 + 11) % len(train_input_pool)],
                train_input_pool[(idx * 13 + 29) % len(train_input_pool)],
            ]
            fb = _check_train_only_isolated(code, task, executor)
            if fb.get("train_all_passed"):
                traj = SOARTrajectory.create(
                    kind="verified_success",
                    task_id=task.view.task_id,
                    input_schema="list[int] -> list[int]",
                    train_examples=[(e.inp, e.out) for e in task.view.train_examples],
                    solution_code=code,
                    source_generation=0,
                    metadata={"source": "soar_train_exact"},
                )
                soar_stats["verified_success"] += 1
                ak = _normalized_ast_key(code)
                if ak not in seen_ast_keys:
                    seen_ast_keys.add(ak)
                    accepted_raw_trajs.append(traj)
                continue

            traj, reason = relabel_failed_candidate_hindsight(
                code,
                t_inps,
                ood_inps,
                executor=executor,
                source_task_id=f"{task.view.task_id}_r{idx % 4}",
                input_schema="list[int] -> list[int]",
                min_unique_outputs=2,
                forbid_identity=True,
            )
            if traj is not None:
                fp = _trajectory_fingerprint(traj.train_examples)
                if fp in holdout_fps:
                    overlap_count += 1
                    soar_stats["rejected_holdout_overlap"] += 1
                    continue
                soar_stats["accepted_hindsight"] += 1
                ak = _normalized_ast_key(code)
                if ak not in seen_ast_keys:
                    seen_ast_keys.add(ak)
                    accepted_raw_trajs.append(traj)
                else:
                    soar_stats["dedup_ast_skipped"] += 1
            else:
                if "identity" in reason or "no_input_changed" in reason:
                    soar_stats["rejected_identity"] += 1
                elif "constant" in reason or "trivial" in reason:
                    soar_stats["rejected_constant"] += 1
                else:
                    soar_stats["rejected_other"] += 1

        # Source 2: AZR 1D Array Self-Proposals (64 prompts, temp=0.9)
        azr_prompts = build_azr_1d_proposal_prompts(num_prompts=int(azr_proposals), seed=seed)
        azr_prompts_len = len(azr_prompts)
        train_audit_prompts.extend(azr_prompts)
        gen_azr = generate_with_local_model_in_subprocess(
            model_name,
            azr_prompts,
            adapter_dir=None,
            temperatures=[0.9] * len(azr_prompts),
            max_new_tokens=384,
            batch_size=bs,
            seed=int(seed) + 303,
            timeout_sec=900.0,
        )
        _update_vram_tracker(vram_tracker, gen_azr.get("vram_mb") or {})
        azr_outs = list(gen_azr.get("outputs") or [])

        azr_stats = Counter()
        for idx, raw in enumerate(azr_outs):
            code = extract_python_code(str(raw or ""))
            if not code:
                azr_stats["empty"] += 1
                continue
            src_task = tr_tasks[idx % len(tr_tasks)]
            t_inps = [list(e.inp) for e in src_task.view.train_examples]
            ood_inps = [
                train_input_pool[(idx * 11 + 5) % len(train_input_pool)],
                train_input_pool[(idx * 17 + 19) % len(train_input_pool)],
            ]
            traj, reason = relabel_failed_candidate_hindsight(
                code,
                t_inps,
                ood_inps,
                executor=executor,
                source_task_id=f"AZR1D_{idx:02d}",
                input_schema="list[int] -> list[int]",
                min_unique_outputs=2,
                forbid_identity=True,
            )
            if traj is not None:
                fp = _trajectory_fingerprint(traj.train_examples)
                if fp in holdout_fps:
                    overlap_count += 1
                    azr_stats["rejected_holdout_overlap"] += 1
                    continue
                azr_stats["accepted"] += 1
                ak = _normalized_ast_key(code)
                if ak not in seen_ast_keys:
                    seen_ast_keys.add(ak)
                    accepted_raw_trajs.append(traj)
                else:
                    azr_stats["dedup_ast_skipped"] += 1
            else:
                if "identity" in reason or "no_input_changed" in reason:
                    azr_stats["rejected_identity"] += 1
                elif "constant" in reason or "trivial" in reason:
                    azr_stats["rejected_constant"] += 1
                else:
                    azr_stats["rejected_other"] += 1

        # Persist zero-`pickle` replay archive JSONL + SHA-256 and verify CkptExact == True
        archive = SOARReplayArchive()
        for t_rec in accepted_raw_trajs:
            archive.add(t_rec)
        for anc in syntax_anchors:
            archive.add(anc)

        saved_replay_sha = archive.save_jsonl(replay_path)
        loaded_arch, loaded_replay_sha = SOARReplayArchive.load_jsonl(replay_path)
        replay_ckpt_exact = (saved_replay_sha == loaded_replay_sha) and (archive.snapshot_hash() == loaded_arch.snapshot_hash())
        p1_elapsed = round(time.perf_counter() - t_p1, 2)
        phase1_stats_path.write_text(
            json.dumps(
                {
                    "phase1_elapsed_sec": p1_elapsed,
                    "soar_counts": dict(soar_stats),
                    "azr_counts": dict(azr_stats),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Build aligned SFT pairs (exact inference prompt template + ~15-20% syntax anchors)
    sft_pairs: list[dict[str, str]] = []
    for traj in accepted_raw_trajs:
        p = build_blind_prompt_from_pairs(traj.input_schema, traj.train_examples)
        c = f"```python\n{traj.solution_code.strip()}\n```"
        sft_pairs.append({"prompt": p, "completion": c, "traj_id": traj.traj_id, "kind": traj.kind})

    # Target ~17.5% syntax anchor mix (within 15-20%)
    n_boot = len(sft_pairs)
    n_anchors_target = max(len(syntax_anchors), int(round(n_boot * 0.175 / max(0.01, 1.0 - 0.175))))
    for k in range(n_anchors_target):
        anc = syntax_anchors[k % len(syntax_anchors)]
        p = build_blind_prompt_from_pairs(anc.input_schema, anc.train_examples)
        c = f"```python\n{anc.solution_code.strip()}\n```"
        sft_pairs.append({"prompt": p, "completion": c, "traj_id": f"{anc.traj_id}_{k}", "kind": "syntax_anchor"})
    rng.shuffle(sft_pairs)
    train_audit_prompts.extend([x["prompt"] for x in sft_pairs])

    print(
        f"    -> Phase 1 ({p1_elapsed}s): SOAR={dict(soar_stats)} | AZR={dict(azr_stats)} | "
        f"dedup_boot={n_boot} | total_sft_with_anchors={len(sft_pairs)} | ReplayCkptExact={replay_ckpt_exact} | Overlap={overlap_count}",
        flush=True,
    )

    # ==================================================================
    # PHASE 2: Fixed-Base Offline LoRA Training (Subprocess GPU Isolated)
    # ==================================================================
    t_p2 = time.perf_counter()
    adapter_dir = out_root / "r2_0_1_boot_lora"
    print(
        f"  [Phase 2/3] Training Fixed-Base LoRA on {len(sft_pairs)} pairs "
        f"(rank=8, max_seq_len=768, max_epochs=2.0, lr=8e-5)...",
        flush=True,
    )
    train_rep = train_lora_in_subprocess(
        model_name=model_name,
        sft_pairs=sft_pairs,
        output_dir=adapter_dir,
        rank=8,
        alpha=16.0,
        lr=8e-5,
        weight_decay=0.01,
        steps=160,
        grad_accum=4,
        max_epochs=2.0,
        max_seq_len=768,
        seed=int(seed),
        verify_roundtrip=True,
        sample_prompt=tr_prompts[0],
        timeout_sec=2400.0,
    )
    _update_vram_tracker(vram_tracker, train_rep.get("vram_mb") or {})
    p2_elapsed = round(time.perf_counter() - t_p2, 2)
    tr_meta = train_rep.get("training") or {}
    st_meta = train_rep.get("safetensors_adapter") or {}
    lora_meta = train_rep.get("lora_info") or {}
    lora_max_abs_diff = float(st_meta.get("roundtrip_max_abs_diff", -1.0))
    lora_exact = bool(st_meta.get("roundtrip_exact", False)) and (lora_max_abs_diff == 0.0)
    loss_hist = list(tr_meta.get("step_losses") or [])
    print(
        f"    -> Phase 2 ({p2_elapsed}s): steps={tr_meta.get('effective_steps')} "
        f"(epochs={tr_meta.get('approx_epochs')}) | loss={loss_hist[:1]} -> {loss_hist[-1:]} | "
        f"safetensors_max_abs_diff={lora_max_abs_diff} | PeakProcVRAM={train_rep.get('vram_mb', {}).get('peak_torch_allocated_mb')} MiB | "
        f"PeakGPU={train_rep.get('vram_mb', {}).get('peak_nvidia_smi_mb')} MiB",
        flush=True,
    )

    # ==================================================================
    # PHASE 3: Causal 4-Arm Separation Evaluation (`batch_size <= 4`)
    # ==================================================================
    t_p3 = time.perf_counter()
    print("  [Phase 3/3] Evaluating 4 causal arms (G_0_1shot, G_0_repair2, G_boot_1shot, G_boot_repair2)...", flush=True)

    # Arm 1: G_0_1shot (reference Stage R2-0 + fresh syntax 6/6)
    r20_path = out_root / "stage_r2_0_external_probe.json"
    r20_raw = json.loads(r20_path.read_text(encoding="utf-8")) if r20_path.is_file() else {}
    g0_syntax = _evaluate_syntax_regression_6(
        model_name, adapter_dir=None, batch_size=bs, seed=seed, executor=executor, vram_tracker=vram_tracker
    )
    r20_res = r20_raw.get("results") or {}
    arm_g0_1shot = {
        "source": "stage_r2_0_external_probe.json + fresh syntax 6/6",
        "train_54_pass1": r20_res.get("arc1d_train_54_pass1"),
        "train_54_pass4": r20_res.get("arc1d_train_54_pass4"),
        "holdout_54_pass1": r20_res.get("arc1d_holdout_54_pass1"),
        "perm_holdout_54_pass1": r20_res.get("arc1d_perm_holdout_54_pass1"),
        "list_functions_48_pass1": r20_res.get("list_functions_48_pass1"),
        "syntax_6": g0_syntax,
    }
    print(f"    [1/4] G_0_1shot syntax={g0_syntax['passed_count']}/{g0_syntax['total_count']}", flush=True)

    # Arm 2: G_0_repair2 (frozen 1.5B + 2-turn repair: Train 54 pass@1 & pass@4)
    t_a2 = time.perf_counter()
    g0_r2_tr1_recs, g0_r2_tr1_st = _run_repair2_batch(
        tr_tasks,
        tr_prompts,
        model_name=model_name,
        adapter_dir=None,
        t1_temperature=0.0,
        t2_temperature=0.0,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        seed=seed + 401,
        judge=judge,
        executor=executor,
        vram_tracker=vram_tracker,
        prompt_audit_sink=train_audit_prompts,
    )
    g0_r2_tr1_sum = _summarize_pass1_compact(g0_r2_tr1_recs, arc_split.task_category_map)

    tr_p4_tasks = [t for t in tr_tasks for _ in range(4)]
    tr_p4_prompts = [p for p in tr_prompts for _ in range(4)]
    g0_r2_tr4_recs, g0_r2_tr4_st = _run_repair2_batch(
        tr_p4_tasks,
        tr_p4_prompts,
        model_name=model_name,
        adapter_dir=None,
        t1_temperature=0.7,
        t2_temperature=0.5,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        seed=seed + 402,
        judge=judge,
        executor=executor,
        vram_tracker=vram_tracker,
        prompt_audit_sink=train_audit_prompts,
    )
    g0_r2_tr4_sum = _summarize_pass4_grouped(tr_tasks, g0_r2_tr4_recs, g0_r2_tr1_sum["pass_at_1"], arc_split.task_category_map)
    arm_g0_repair2 = {
        "elapsed_sec": round(time.perf_counter() - t_a2, 2),
        "train_54_pass1": g0_r2_tr1_sum,
        "train_54_pass1_repair_stats": g0_r2_tr1_st,
        "train_54_pass4": g0_r2_tr4_sum,
        "train_54_pass4_repair_stats": g0_r2_tr4_st,
    }
    print(
        f"    [2/4] G_0_repair2 ({arm_g0_repair2['elapsed_sec']}s): "
        f"Train pass@1={g0_r2_tr1_sum['passed']}/54 ({g0_r2_tr1_sum['pass_at_1']*100:.1f}%) | "
        f"pass@4={g0_r2_tr4_sum['passed']}/54 ({g0_r2_tr4_sum['pass_at_4']*100:.1f}%) | "
        f"GRPO_active={g0_r2_tr4_sum['grpo_active_count']} (tr_only={g0_r2_tr4_sum['grpo_active_train_only_count']})",
        flush=True,
    )

    # Arm 3: G_boot_1shot (hindsight LoRA 1-shot: Train/HO/Perm/LF pass@1, Train pass@4, syntax 6/6)
    t_a3 = time.perf_counter()
    boot_syntax = _evaluate_syntax_regression_6(
        model_name, adapter_dir=str(adapter_dir), batch_size=bs, seed=seed, executor=executor, vram_tracker=vram_tracker
    )
    all_210_tasks = tr_tasks + ho_tasks + hop_tasks + list(lf_tasks)
    all_210_prompts = tr_prompts + ho_prompts + hop_prompts + lf_prompts
    boot_210_recs, _ = _run_1shot_batch(
        all_210_tasks,
        all_210_prompts,
        model_name=model_name,
        adapter_dir=str(adapter_dir),
        temperature=0.0,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        seed=seed + 501,
        judge=judge,
        vram_tracker=vram_tracker,
    )
    b_tr1_sum = _summarize_pass1_compact(boot_210_recs[:54], arc_split.task_category_map)
    b_ho1_sum = _summarize_pass1_compact(boot_210_recs[54:108], arc_split.task_category_map)
    b_hop1_sum = _summarize_pass1_compact(boot_210_recs[108:162], arc_split.task_category_map)
    b_lf1_sum = _summarize_pass1_compact(boot_210_recs[162:], None)

    boot_tr4_recs, _ = _run_1shot_batch(
        tr_p4_tasks,
        tr_p4_prompts,
        model_name=model_name,
        adapter_dir=str(adapter_dir),
        temperature=0.7,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        seed=seed + 502,
        judge=judge,
        vram_tracker=vram_tracker,
    )
    b_tr4_sum = _summarize_pass4_grouped(tr_tasks, boot_tr4_recs, b_tr1_sum["pass_at_1"], arc_split.task_category_map)
    arm_boot_1shot = {
        "elapsed_sec": round(time.perf_counter() - t_a3, 2),
        "train_54_pass1": b_tr1_sum,
        "train_54_pass4": b_tr4_sum,
        "holdout_54_pass1": b_ho1_sum,
        "perm_holdout_54_pass1": b_hop1_sum,
        "list_functions_48_pass1": b_lf1_sum,
        "syntax_6": boot_syntax,
    }
    print(
        f"    [3/4] G_boot_1shot ({arm_boot_1shot['elapsed_sec']}s): "
        f"Train pass@1={b_tr1_sum['passed']}/54 ({b_tr1_sum['pass_at_1']*100:.1f}%) | "
        f"pass@4={b_tr4_sum['passed']}/54 ({b_tr4_sum['pass_at_4']*100:.1f}%) | "
        f"GRPO_active={b_tr4_sum['grpo_active_count']} | HO={b_ho1_sum['passed']}/54 | "
        f"PermHO={b_hop1_sum['passed']}/54 | LF={b_lf1_sum['passed']}/48 | syn={boot_syntax['passed_count']}/6",
        flush=True,
    )

    # Arm 4: G_boot_repair2 (hindsight LoRA + 2-turn repair: Train pass@1 & pass@4, Hold-out 54, Color-Perm 54)
    t_a4 = time.perf_counter()
    b_r2_162_tasks = tr_tasks + ho_tasks + hop_tasks
    b_r2_162_prompts = tr_prompts + ho_prompts + hop_prompts
    b_r2_162_recs, b_r2_162_st = _run_repair2_batch(
        b_r2_162_tasks,
        b_r2_162_prompts,
        model_name=model_name,
        adapter_dir=str(adapter_dir),
        t1_temperature=0.0,
        t2_temperature=0.0,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        seed=seed + 601,
        judge=judge,
        executor=executor,
        vram_tracker=vram_tracker,
        prompt_audit_sink=None,
    )
    br2_tr1_sum = _summarize_pass1_compact(b_r2_162_recs[:54], arc_split.task_category_map)
    br2_ho1_sum = _summarize_pass1_compact(b_r2_162_recs[54:108], arc_split.task_category_map)
    br2_hop1_sum = _summarize_pass1_compact(b_r2_162_recs[108:162], arc_split.task_category_map)

    br2_tr4_recs, br2_tr4_st = _run_repair2_batch(
        tr_p4_tasks,
        tr_p4_prompts,
        model_name=model_name,
        adapter_dir=str(adapter_dir),
        t1_temperature=0.7,
        t2_temperature=0.5,
        batch_size=bs,
        max_new_tokens=max_new_tokens,
        seed=seed + 602,
        judge=judge,
        executor=executor,
        vram_tracker=vram_tracker,
        prompt_audit_sink=train_audit_prompts,
    )
    br2_tr4_sum = _summarize_pass4_grouped(tr_tasks, br2_tr4_recs, br2_tr1_sum["pass_at_1"], arc_split.task_category_map)
    arm_boot_repair2 = {
        "elapsed_sec": round(time.perf_counter() - t_a4, 2),
        "train_54_pass1": br2_tr1_sum,
        "train_54_pass4": br2_tr4_sum,
        "holdout_54_pass1": br2_ho1_sum,
        "perm_holdout_54_pass1": br2_hop1_sum,
        "pass1_162_repair_stats": b_r2_162_st,
        "train_pass4_repair_stats": br2_tr4_st,
    }
    print(
        f"    [4/4] G_boot_repair2 ({arm_boot_repair2['elapsed_sec']}s): "
        f"Train pass@1={br2_tr1_sum['passed']}/54 ({br2_tr1_sum['pass_at_1']*100:.1f}%) | "
        f"pass@4={br2_tr4_sum['passed']}/54 ({br2_tr4_sum['pass_at_4']*100:.1f}%) | "
        f"GRPO_active={br2_tr4_sum['grpo_active_count']} | HO={br2_ho1_sum['passed']}/54 | "
        f"PermHO={br2_hop1_sum['passed']}/54",
        flush=True,
    )

    # Gate 0 Final Audit
    leak_ho_ok, l_ho = verify_zero_eval_leak(train_audit_prompts, ho_tasks)
    leak_hop_ok, l_hop = verify_zero_eval_leak(train_audit_prompts, hop_tasks)
    leak_lf_ok, l_lf = verify_zero_eval_leak(train_audit_prompts, lf_tasks)
    eval_leaks = l_ho + l_hop + l_lf
    eval_leak_zero = leak_ho_ok and leak_hop_ok and leak_lf_ok

    ol_end = unload_all_ollama_models()
    after_vram = read_nvidia_smi_vram_mb()
    cuda_leak_mb = round(max(0.0, after_vram - base_vram), 1) if (base_vram >= 0 and after_vram >= 0) else -1.0
    guard.assert_integrity()
    elapsed_total = round(time.perf_counter() - t_all, 2)

    # RFC §4.2 Quantitative Go/No-Go Gate
    boot_1shot_go = (b_tr4_sum["grpo_active_count"] >= 8) and (b_tr4_sum["pass4_minus_pass1_pt"] >= 5.0)
    boot_repair2_go = (br2_tr4_sum["grpo_active_count"] >= 8) and (br2_tr4_sum["pass4_minus_pass1_pt"] >= 5.0)
    checks = {
        "grpo_gate_met_boot_1shot": boot_1shot_go,
        "grpo_gate_met_boot_repair2": boot_repair2_go,
        "grpo_gate_met_either_boot_arm": boot_1shot_go or boot_repair2_go,
        "syntax_6_of_6_preserved": (boot_syntax["passed_count"] == 6 and g0_syntax["passed_count"] == 6),
        "eval_leak_zero": eval_leak_zero,
        "overlap_zero": (overlap_count == 0),
        "peak_process_vram_le_5_5gb": vram_tracker["peak_process_torch_allocated_mb"] <= 5632.0,
        "peak_gpu_total_le_9_0gb": vram_tracker["peak_nvidia_smi_mb"] <= 9216.0,
        "cuda_leak_le_32mb": cuda_leak_mb <= 32.0,
        "ckpt_exact_all": replay_ckpt_exact and lora_exact,
        "ollama_ps_zero": float(ol_end.get("ollama_ps_vram_mb", -1.0)) == 0.0,
    }
    rfc_verdict = "GO" if all(
        [
            checks["grpo_gate_met_either_boot_arm"],
            checks["syntax_6_of_6_preserved"],
            checks["eval_leak_zero"],
            checks["overlap_zero"],
            checks["peak_process_vram_le_5_5gb"],
            checks["peak_gpu_total_le_9_0gb"],
            checks["cuda_leak_le_32mb"],
            checks["ckpt_exact_all"],
            checks["ollama_ps_zero"],
        ]
    ) else "NO-GO"

    report = {
        "phase": "Phase_R2_Stage_R2_0_1_SOAR_Hindsight_Bootstrap",
        "model_name": model_name,
        "batch_size": bs,
        "max_new_tokens": int(max_new_tokens),
        "seed": int(seed),
        "elapsed_sec": elapsed_total,
        "gate0_checks": {
            "rsi_core_purity_ok": purity_ok,
            "constitution_integrity_ok": True,
            "eval_leak_zero": eval_leak_zero,
            "eval_leaks": eval_leaks,
            "train_prompts_audited": len(train_audit_prompts),
            "overlap_count": overlap_count,
            "replay_ckpt_exact": replay_ckpt_exact,
            "replay_sha256": saved_replay_sha[:12],
            "lora_safetensors_exact": lora_exact,
            "lora_max_abs_diff": lora_max_abs_diff,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        },
        "vram_mb": {
            "baseline_nvidia_smi_mb": base_vram,
            "peak_process_torch_allocated_mb": vram_tracker["peak_process_torch_allocated_mb"],
            "peak_nvidia_smi_mb": vram_tracker["peak_nvidia_smi_mb"],
            "after_final_nvidia_smi_mb": after_vram,
            "cuda_delta_after_exit_mb": cuda_leak_mb,
        },
        "bootstrap_stats": {
            "phase1_elapsed_sec": p1_elapsed,
            "phase2_elapsed_sec": p2_elapsed,
            "phase3_elapsed_sec": round(time.perf_counter() - t_p3, 2),
            "soar_rollouts_total": soar_prompts_len,
            "soar_counts": dict(soar_stats),
            "azr_proposals_total": azr_prompts_len,
            "azr_counts": dict(azr_stats),
            "dedup_bootstrap_pairs": n_boot,
            "syntax_anchor_pairs": n_anchors_target,
            "total_sft_pairs": len(sft_pairs),
            "replay_jsonl_path": str(replay_path),
            "lora_adapter_dir": str(adapter_dir),
            "lora_train_report": {
                "effective_steps": tr_meta.get("effective_steps"),
                "approx_epochs": tr_meta.get("approx_epochs"),
                "loss_history": loss_hist,
                "trainable_params": lora_meta.get("trainable_params"),
                "safetensors_sha256": str(st_meta.get("weights_sha256", ""))[:12],
                "max_abs_diff": lora_max_abs_diff,
                "used_chat_template": bool(train_rep.get("chat_template_applied", False)),
            },
        },
        "arms": {
            "G_0_1shot": arm_g0_1shot,
            "G_0_repair2": arm_g0_repair2,
            "G_boot_1shot": arm_boot_1shot,
            "G_boot_repair2": arm_boot_repair2,
        },
        "rfc_4_2_gate": {
            "verdict": rfc_verdict,
            "checks": checks,
        },
    }

    out_json = out_root / "stage_r2_0_1_bootstrap.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Stage R2-0.1 Verdict={rfc_verdict} | EvalLeakZero={eval_leak_zero} (audited={len(train_audit_prompts)}) | "
        f"Overlap={overlap_count} | CkptExact={checks['ckpt_exact_all']} | "
        f"PeakProc={vram_tracker['peak_process_torch_allocated_mb']} MiB | PeakGPU={vram_tracker['peak_nvidia_smi_mb']} MiB | "
        f"CUDA_leak={cuda_leak_mb} MiB | Elapsed={elapsed_total}s | Report={out_json}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-0.1 Local SOAR+AZR Hindsight Bootstrap")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--azr-proposals", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="sandbox_outputs/rsi_r2")
    ap.add_argument("--reuse-replay", action="store_true")
    args = ap.parse_args()
    run_stage_r2_0_1_bootstrap(
        model_name=args.model,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        azr_proposals=args.azr_proposals,
        seed=args.seed,
        out_dir=args.out_dir,
        reuse_replay=args.reuse_replay,
    )


if __name__ == "__main__":
    main()
