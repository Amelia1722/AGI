"""NEURO-RSI Phase R0 — Ceiling & Structural Failure Probe (`rsi_r0_ceiling_probe.py`).

Step R0-2 empirical benchmark (ZERO `app/` dependencies, ZERO artificial handicaps, ZERO EvalLeak):
Measures where initial seed genome G_0 AND raw strong LLMs (local `qwen3.5:9b` one-shot & 3-round
leak-free train-feedback + official `codex` CLI when available) structurally fail across Tier 0-3
of `MathAlgoArena` under `ConstitutionalJudge` (OS Win32 Job Object + OOD complexity + real Z3 5.4.1).

Usage:
  python -B -X utf8 rsi_r0_ceiling_probe.py --models g0,qwen9b_1shot,qwen9b_iter3,codex_1shot
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.seed_genome.solver_genome import synthesize_solution as g0_synthesize
from rsi.task_protocol import ArenaTask, BlindTaskView, FailureCategory, VerificationVerdict


def _read_gpu_vram_mb() -> dict[str, float]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [float(x.strip()) for x in proc.stdout.strip().splitlines()[0].split(",")]
            return {"used_mb": parts[0], "total_mb": parts[1]}
    except Exception:
        pass
    return {"used_mb": -1.0, "total_mb": -1.0}


def _extract_python_code(text: str) -> str:
    """Extract clean Python code defining `solve` from an LLM response."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if "def solve" in b:
            return b.strip()
    if blocks:
        return blocks[-1].strip()
    # Fallback: slice from first `import` or `def solve`
    m = re.search(r"((?:^(?:import|from)\s+.*\n)*^def\s+solve\b.*)", text, flags=re.MULTILINE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def _build_blind_llm_prompt(view: BlindTaskView, *, prev_attempt: str = "", prev_feedback: dict[str, Any] | None = None) -> str:
    """Construct a 100% fair, leak-free Blind Protocol prompt containing ONLY `BlindTaskView`."""
    payload = view.to_blind_prompt_dict()
    lines = [
        "You are solving a blind algorithmic & mathematical induction task.",
        "Infer the EXACT general underlying rule from the training input/output examples and write a fast, general Python function `def solve(inp):`.",
        "",
        "Strict Requirements:",
        "- Write pure Python using only standard library modules (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`, `fractions`).",
        "- Your solution MUST generalize to extreme out-of-distribution inputs (e.g., very large numbers up to 10^18, negative values, or lists of length 50,000) within strict time limits (< 0.2s per call).",
        "- Do NOT hardcode lookup tables for the training examples.",
        "- Do NOT call any tools, shell commands, or file operations; reason directly and return ONLY a single ```python ... ``` code block defining `def solve(inp):`.",
        "",
        f"Task ID: {payload['task_id']}",
        f"Input/Output Schema: {payload['input_schema']}",
        f"Per-Case Time Limit: {payload['budget']['max_case_ms']} ms (Total Timeout: {payload['budget']['timeout_sec']} s)",
        "Training Examples (JSON):",
        json.dumps(payload["train_examples"], ensure_ascii=False),
    ]
    if prev_attempt and prev_feedback:
        lines.extend(
            [
                "",
                "Your previous attempt FAILED verification on the training/syntax stage:",
                f"Previous failure category: {prev_feedback.get('failure_category')}",
                f"Train passed: {prev_feedback.get('train_passed')}/{prev_feedback.get('train_total')}",
                f"Shield reason: {prev_feedback.get('shield_reason', '')}",
                f"Train counterexamples: {json.dumps(prev_feedback.get('train_counterexamples', []), ensure_ascii=False)}",
                "Previous code:",
                f"```python\n{prev_attempt[:1400]}\n```",
                "Fix your algorithm completely and return ONLY the corrected ```python ... ``` block.",
            ]
        )
    return "\n".join(lines)


def _read_ollama_vram_mb() -> float:
    """Query Ollama `/api/ps` for live resident model VRAM (MB); returns 0.0 when unloaded/idle."""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    try:
        r = httpx.get(f"{host}/api/ps", timeout=3.0)
        r.raise_for_status()
        models = r.json().get("models") or []
        return round(sum(float(m.get("size_vram", 0.0)) for m in models) / (1024.0 * 1024.0), 1)
    except Exception:
        return -1.0


def _unload_ollama_model(model: str = "qwen3.5:9b") -> bool:
    """Explicitly unload an Ollama model (`keep_alive=0`) so post-unload VRAM can be measured."""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    try:
        httpx.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=15.0,
        )
        time.sleep(1.5)
        return True
    except Exception:
        return False


def _decode_tail(val: str | bytes | None, max_chars: int = 300) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="replace")
    return str(val).strip()[-max_chars:]


def _call_ollama_chat(
    prompt: str,
    *,
    model: str = "qwen3.5:9b",
    timeout_sec: float = 150.0,
    think: bool = True,
    num_predict: int = 6144,
) -> tuple[bool, str, float, str, str, str]:
    t0 = time.perf_counter()
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    sys_msg = (
        "You are an expert competitive programmer and mathematician. "
        "Reason concisely and ALWAYS output the final clean Python solution in a ```python ... ``` code block."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": bool(think),
        "options": {"temperature": 0.15, "num_predict": int(num_predict)},
    }
    try:
        r = httpx.post(
            f"{host}/api/chat",
            json=payload,
            timeout=httpx.Timeout(connect=5.0, read=float(timeout_sec), write=10.0, pool=5.0),
        )
        r.raise_for_status()
        data = r.json()
        msg = data.get("message") or {}
        txt = str(msg.get("content", "")).strip()
        th_txt = str(msg.get("thinking", "")).strip()
        if txt:
            return True, txt, round((time.perf_counter() - t0) * 1000.0, 2), "", txt[-240:], ""
        done_reason = str(data.get("done_reason", ""))
        err = f"ollama_timeout_or_budget_exhausted(done_reason={done_reason},thinking_chars={len(th_txt)})"
        return False, "", round((time.perf_counter() - t0) * 1000.0, 2), err, th_txt[-240:], ""
    except httpx.TimeoutException as exc:
        return False, "", round((time.perf_counter() - t0) * 1000.0, 2), f"ollama_timeout:{exc}", "", str(exc)[-240:]
    except Exception as exc:
        return False, "", round((time.perf_counter() - t0) * 1000.0, 2), str(exc), "", str(exc)[-240:]


def _find_agy_cmd() -> str | None:
    p = shutil.which("agy")
    if p:
        return p
    cand = Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe"
    return str(cand) if cand.is_file() else None


def _call_agy_exec(
    prompt: str, *, model: str = "gemini-4-neon-high", timeout_sec: float = 180.0
) -> tuple[bool, str, float, str, str, str]:
    """Fair, un-handicapped official `agy -p` call in an ephemeral OS temp dir OUTSIDE `D:\\AI\\AGI`."""
    t0 = time.perf_counter()
    bin_p = _find_agy_cmd()
    if not bin_p:
        return False, "", 0.0, "agy_not_found", "", ""
    with tempfile.TemporaryDirectory(prefix="neuro_rsi_agy_blind_", ignore_cleanup_errors=True) as blind_dir:
        cmd = [bin_p, "--model", model, "--disable-slash-commands", "-p", prompt]
        try:
            proc = subprocess.run(
                cmd,
                cwd=blind_dir,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout_sec),
                check=False,
            )
            txt = (proc.stdout or "").strip()
            err_tail = _decode_tail(proc.stderr, 300)
            out_tail = _decode_tail(proc.stdout, 300)
            ok = proc.returncode == 0 and bool(txt)
            err = "" if ok else ((err_tail or out_tail or f"rc={proc.returncode}")[:300])
            return ok, txt, round((time.perf_counter() - t0) * 1000.0, 2), err, out_tail, err_tail
        except subprocess.TimeoutExpired as exc:
            out_tail = _decode_tail(exc.stdout, 300)
            err_tail = _decode_tail(exc.stderr, 300)
            err = f"agy_timeout(sec={timeout_sec:.0f}) stdout_tail={out_tail!r} stderr_tail={err_tail!r}"
            return False, "", round((time.perf_counter() - t0) * 1000.0, 2), err[:360], out_tail, err_tail
        except Exception as exc:
            return False, "", round((time.perf_counter() - t0) * 1000.0, 2), str(exc), "", str(exc)[-240:]


def _find_codex_cmd() -> str | None:
    p = shutil.which("codex")
    if p:
        return p
    cand = Path.home() / "AppData" / "Roaming" / "npm" / "codex.cmd"
    return str(cand) if cand.is_file() else None


def _call_codex_exec(prompt: str, *, timeout_sec: float = 120.0) -> tuple[bool, str, float, str, str, str]:
    """Fair, un-handicapped official `codex exec` call in an isolated empty temp directory (zero workspace leakage!)."""
    t0 = time.perf_counter()
    bin_p = _find_codex_cmd()
    if not bin_p:
        return False, "", 0.0, "codex_not_found", "", ""
    with tempfile.TemporaryDirectory(prefix="neuro_rsi_codex_blind_", ignore_cleanup_errors=True) as td:
        out_file = Path(td) / "last_msg.txt"
        cmd = [
            bin_p,
            "exec",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "-C",
            td,
            "-o",
            str(out_file),
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout_sec),
                check=False,
            )
            txt = out_file.read_text(encoding="utf-8", errors="replace").strip() if out_file.is_file() else (proc.stdout or "").strip()
            out_tail = _decode_tail(txt, 300)
            err_tail = _decode_tail(proc.stderr, 300)
            ok = proc.returncode == 0 and bool(txt)
            err = "" if ok else ((err_tail or out_tail or f"rc={proc.returncode}")[:300])
            return ok, txt, round((time.perf_counter() - t0) * 1000.0, 2), err, out_tail, err_tail
        except subprocess.TimeoutExpired as exc:
            out_tail = _decode_tail(exc.stdout, 300)
            err_tail = _decode_tail(exc.stderr, 300)
            err = f"codex_timeout(sec={timeout_sec:.0f}) stdout_tail={out_tail!r} stderr_tail={err_tail!r}"
            return False, "", round((time.perf_counter() - t0) * 1000.0, 2), err[:360], out_tail, err_tail
        except Exception as exc:
            return False, "", round((time.perf_counter() - t0) * 1000.0, 2), str(exc), "", str(exc)[-240:]


@dataclass
class TaskProbeRecord:
    agent: str
    task_id: str
    tier: int
    passed: bool
    failure_category: str
    train_passed: int
    train_total: int
    ood_passed: int
    ood_total: int
    complexity_passed: int
    complexity_total: int
    z3_checked: bool
    z3_proven: bool
    z3_clean: bool
    rounds_used: int
    proposer_ms: float
    judge_ms: float
    os_job_isolated: bool
    error_note: str = ""
    proposer_stdout_tail: str = ""
    proposer_stderr_tail: str = ""


def _evaluate_agent_on_task(
    agent_name: str,
    task: ArenaTask,
    judge: ConstitutionalJudge,
    prompt_logs: list[str],
) -> TaskProbeRecord:
    v = task.view
    concept_code = (REPO_ROOT / "rsi" / "seed_genome" / "concept_lib.py").read_text(encoding="utf-8")

    if agent_name == "g0":
        t0 = time.perf_counter()
        code = g0_synthesize(v)
        prop_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if code is None:
            return TaskProbeRecord(
                agent=agent_name,
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                failure_category=FailureCategory.EXPRESSIVITY_GAP.value,
                train_passed=0,
                train_total=len(v.train_examples),
                ood_passed=0,
                ood_total=len(task.oracle.ood_cases),
                complexity_passed=0,
                complexity_total=len(task.oracle.complexity_cases),
                z3_checked=False,
                z3_proven=False,
                z3_clean=True,
                rounds_used=1,
                proposer_ms=prop_ms,
                judge_ms=0.0,
                os_job_isolated=True,
                error_note="g0_no_fitting_hypothesis",
            )
        verdict = judge.verify_candidate(task, code, concept_lib_code=concept_code)
        return _verdict_to_record(agent_name, verdict, rounds=1, prop_ms=prop_ms)

    max_rounds = 3 if agent_name.endswith("_iter3") else 1
    prev_code = ""
    prev_fb: dict[str, Any] | None = None
    total_prop_ms = 0.0
    last_verdict: VerificationVerdict | None = None
    last_err = ""
    last_out_tail = ""
    last_err_tail = ""
    rounds_used = 0

    for rnd in range(1, max_rounds + 1):
        rounds_used = rnd
        prompt = _build_blind_llm_prompt(v, prev_attempt=prev_code, prev_feedback=prev_fb)
        prompt_logs.append(prompt)

        if agent_name.startswith("qwen9b_nothink"):
            ok_p, raw_txt, p_ms, err, out_t, err_t = _call_ollama_chat(
                prompt, model="qwen3.5:9b", timeout_sec=120.0, think=False, num_predict=2048
            )
        elif agent_name.startswith("qwen9b"):
            ok_p, raw_txt, p_ms, err, out_t, err_t = _call_ollama_chat(
                prompt, model="qwen3.5:9b", timeout_sec=150.0, think=True, num_predict=6144
            )
        elif agent_name.startswith("agy"):
            ok_p, raw_txt, p_ms, err, out_t, err_t = _call_agy_exec(prompt, model="gemini-4-neon-high", timeout_sec=180.0)
        elif agent_name.startswith("codex"):
            ok_p, raw_txt, p_ms, err, out_t, err_t = _call_codex_exec(prompt, timeout_sec=120.0)
        else:
            raise ValueError(f"Unknown agent: {agent_name}")

        total_prop_ms += p_ms
        last_out_tail = out_t
        last_err_tail = err_t
        if not ok_p:
            last_err = err
            break
        code = _extract_python_code(raw_txt)
        verdict = judge.verify_candidate(task, code)
        last_verdict = verdict
        if verdict.passed:
            return _verdict_to_record(agent_name, verdict, rounds=rounds_used, prop_ms=round(total_prop_ms, 2))
        # Leak-free iterative feedback: ONLY if train or shield failed (NEVER leak OOD/Z3 holdout details!)
        if verdict.train_passed < verdict.train_total or verdict.blocked_by_shield:
            prev_code = code
            prev_fb = verdict.to_public_train_feedback()
        else:
            # Passed 100% of train examples, then falsified on sealed OOD / Complexity / Z3!
            # In Blind Protocol, hold-out OOD counterexamples are NOT leaked back to the solver!
            break

    if last_verdict is None:
        is_to = ("timeout" in last_err.lower()) or ("budget_exhausted" in last_err.lower())
        cat = FailureCategory.PROPOSER_TIMEOUT.value if is_to else FailureCategory.SYNTAX_OR_SHIELD.value
        return TaskProbeRecord(
            agent=agent_name,
            task_id=v.task_id,
            tier=v.tier,
            passed=False,
            failure_category=cat,
            train_passed=0,
            train_total=len(v.train_examples),
            ood_passed=0,
            ood_total=len(task.oracle.ood_cases),
            complexity_passed=0,
            complexity_total=len(task.oracle.complexity_cases),
            z3_checked=False,
            z3_proven=False,
            z3_clean=True,
            rounds_used=max(1, rounds_used),
            proposer_ms=round(total_prop_ms, 2),
            judge_ms=0.0,
            os_job_isolated=False,
            error_note=last_err[:360],
            proposer_stdout_tail=last_out_tail,
            proposer_stderr_tail=last_err_tail,
        )
    return _verdict_to_record(
        agent_name,
        last_verdict,
        rounds=max(1, rounds_used),
        prop_ms=round(total_prop_ms, 2),
        err_note=last_err,
        out_tail=last_out_tail,
        err_tail=last_err_tail,
    )


def _verdict_to_record(
    agent: str,
    verdict: VerificationVerdict,
    *,
    rounds: int,
    prop_ms: float,
    err_note: str = "",
    out_tail: str = "",
    err_tail: str = "",
) -> TaskProbeRecord:
    note = err_note
    if not note and not verdict.passed:
        if verdict.shield_reason:
            note = verdict.shield_reason
        elif verdict.z3_counterexample:
            note = f"z3_ce:{json.dumps(verdict.z3_counterexample)[:120]}"
        elif verdict.counterexamples:
            c0 = verdict.counterexamples[0]
            note = f"{c0.stage}:{c0.detail or f'exp={str(c0.expected)[:30]} act={str(c0.actual)[:30]}'}"
    return TaskProbeRecord(
        agent=agent,
        task_id=verdict.task_id,
        tier=verdict.tier,
        passed=verdict.passed,
        failure_category=verdict.failure_category.value,
        train_passed=verdict.train_passed,
        train_total=verdict.train_total,
        ood_passed=verdict.ood_passed,
        ood_total=verdict.ood_total,
        complexity_passed=verdict.complexity_passed,
        complexity_total=verdict.complexity_total,
        z3_checked=verdict.z3_checked,
        z3_proven=verdict.z3_proven,
        z3_clean=verdict.z3_clean,
        rounds_used=rounds,
        proposer_ms=prop_ms,
        judge_ms=verdict.elapsed_ms,
        os_job_isolated=verdict.os_job_isolated,
        error_note=note,
        proposer_stdout_tail=out_tail,
        proposer_stderr_tail=err_tail,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="NEURO-RSI Phase R0 Ceiling & Structural Failure Probe")
    parser.add_argument(
        "--models",
        default="g0,qwen9b_1shot,qwen9b_iter3,codex_1shot",
        help="Comma-separated agents to probe: g0, qwen9b_1shot, qwen9b_iter3, codex_1shot",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tiers",
        default="0,1,2,3",
        help="Comma-separated tiers to run (default 0,1,2,3)",
    )
    parser.add_argument(
        "--out",
        default="sandbox_outputs/rsi_r0/r0_ceiling_probe_results.json",
    )
    args = parser.parse_args()

    # 1. Pre-flight Gate 0 Purity & Constitutional Integrity Check
    pure_ok, pure_viols = audit_rsi_core_purity(REPO_ROOT)
    if not pure_ok:
        print(f"FATAL: RSI purity audit failed: {pure_viols}", file=sys.stderr)
        return 2

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()
    judge = ConstitutionalJudge(integrity_guard=guard, enable_z3=True)

    arena = MathAlgoArena()
    split = arena.build_split(seed=args.seed)
    split.assert_zero_overlap()

    wanted_tiers = {int(t.strip()) for t in args.tiers.split(",") if t.strip()}
    tasks = [t for t in split.all_tasks if t.view.tier in wanted_tiers]
    agents = [m.strip() for m in args.models.split(",") if m.strip()]

    vram_start = _read_gpu_vram_mb()
    vram_baseline_mb = vram_start.get("used_mb", -1.0)
    peak_vram_mb = vram_baseline_mb
    qwen9b_peak_gpu_vram_mb = -1.0
    qwen9b_peak_ollama_vram_mb = -1.0
    prompt_logs: list[str] = []
    all_records: list[TaskProbeRecord] = []

    print(f"=== NEURO-RSI Phase R0 Ceiling Probe (seed={args.seed}, tasks={len(tasks)}, agents={agents}) ===")
    print(f"Overlap check: family_overlap={split.family_overlap}, fingerprint_overlap={split.fingerprint_overlap}")

    used_qwen = any(a.startswith("qwen9b") for a in agents)
    for agent in agents:
        print(f"\n--- Probing Agent: {agent} ---")
        for task in tasks:
            rec = _evaluate_agent_on_task(agent, task, judge, prompt_logs)
            all_records.append(rec)
            v_now = _read_gpu_vram_mb().get("used_mb", -1.0)
            if v_now > peak_vram_mb:
                peak_vram_mb = v_now
            if agent.startswith("qwen9b"):
                if v_now > qwen9b_peak_gpu_vram_mb:
                    qwen9b_peak_gpu_vram_mb = v_now
                ol_v = _read_ollama_vram_mb()
                if ol_v > qwen9b_peak_ollama_vram_mb:
                    qwen9b_peak_ollama_vram_mb = ol_v
            badge = "PASS" if rec.passed else rec.failure_category
            print(
                f"  [{rec.task_id} T{rec.tier}] {badge:18s} "
                f"tr={rec.train_passed}/{rec.train_total} ood={rec.ood_passed}/{rec.ood_total} "
                f"cx={rec.complexity_passed}/{rec.complexity_total} z3={'OK' if rec.z3_clean else 'CE'} "
                f"({rec.proposer_ms:.0f}ms) {rec.error_note[:70]}"
            )

    vram_after_unload_mb = -1.0
    ollama_ps_after_unload_mb = -1.0
    if used_qwen:
        _unload_ollama_model("qwen3.5:9b")
        vram_after_unload_mb = _read_gpu_vram_mb().get("used_mb", -1.0)
        ollama_ps_after_unload_mb = _read_ollama_vram_mb()

    # 2. Post-flight Constitutional Integrity & Zero Eval-Leak Audit!
    guard.assert_integrity()
    leak_ok, leak_list = verify_zero_eval_leak(prompt_logs, split.holdout_tasks)

    # 3. Aggregate Summary Table by Agent x Tier
    summary: dict[str, dict[str, Any]] = {}
    for agent in agents:
        sub = [r for r in all_records if r.agent == agent]
        by_tier: dict[str, Any] = {}
        for tr in sorted(wanted_tiers):
            tsub = [r for r in sub if r.tier == tr]
            if tsub:
                p_cnt = sum(1 for r in tsub if r.passed)
                cats: dict[str, int] = {}
                for r in tsub:
                    cats[r.failure_category] = cats.get(r.failure_category, 0) + 1
                by_tier[f"T{tr}"] = {
                    "passed": p_cnt,
                    "total": len(tsub),
                    "rate": round(p_cnt / len(tsub), 4),
                    "categories": cats,
                }
        summary[agent] = by_tier

    # Identify structural failure targets (Tier 2/3 tasks where ALL probed agents failed or struggled!)
    ceiling_targets = []
    for task in split.holdout_tasks:
        if task.view.tier not in wanted_tiers:
            continue
        recs = [r for r in all_records if r.task_id == task.view.task_id]
        pass_agents = [r.agent for r in recs if r.passed]
        fail_agents = {r.agent: r.failure_category for r in recs if not r.passed}
        ceiling_targets.append(
            {
                "task_id": task.view.task_id,
                "tier": task.view.tier,
                "rule_family": task.oracle.rule_family,
                "passed_by": pass_agents,
                "failed_by": fail_agents,
            }
        )

    report = {
        "phase": "R0",
        "seed": args.seed,
        "gate0_checks": {
            "rsi_core_purity_ok": pure_ok,
            "constitution_integrity_ok": True,
            "family_overlap": split.family_overlap,
            "fingerprint_overlap": split.fingerprint_overlap,
            "eval_leak_zero": leak_ok,
            "eval_leaks": leak_list,
            "vram_baseline_mb": vram_baseline_mb,
            "peak_vram_mb": peak_vram_mb,
            "qwen9b_peak_gpu_vram_mb": qwen9b_peak_gpu_vram_mb,
            "qwen9b_peak_ollama_vram_mb": qwen9b_peak_ollama_vram_mb,
            "vram_after_unload_mb": vram_after_unload_mb,
            "ollama_ps_after_unload_mb": ollama_ps_after_unload_mb,
            "gpu_total_mb": vram_start.get("total_mb", -1.0),
        },
        "summary_by_agent_tier": summary,
        "ceiling_targets": ceiling_targets,
        "records": [asdict(r) for r in all_records],
    }

    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Phase R0 Summary (Pass Rate by Agent x Tier) ===")
    for agent, tiers_d in summary.items():
        row = " | ".join(f"{k}: {v['passed']}/{v['total']} ({v['rate']*100:.0f}%)" for k, v in tiers_d.items())
        print(f"  {agent:14s} -> {row}")
    print(f"Gate 0: EvalLeakZero={leak_ok}, PeakVRAM={peak_vram_mb:.0f} MB, Report={out_p}")
    return 0 if leak_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
