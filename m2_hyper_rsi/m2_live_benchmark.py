"""Symmetric live duel runner and exact statistical gate (G-M2-3) for Phase M2.

Pure standard-library module enforcing:
- Constitutional 600-line AST audit on both baseline (M_0) and evolved (M_best) arms.
- Step 0 Sweet Spot pre-check (zero crash/timeout + non-trivial improvement headroom).
- Strictly symmetric execution budget (recommended >= 4 steps per arm so pivot +
  stepping-stone integration can complete) with zero artificial handicaps.
- Exact 2^N two-sided sign-flip permutation test (N <= 20) for G-M2-3 verification.
- Atomic JSON report persistence and optional gemini-4-neon-medium proposer factory.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from m2_hyper_rsi.domain_adapter import DomainAdapter, sanitize_snapshot
from m2_hyper_rsi.hyper_loop import HyperLoopConfig, ProposerFn, run_hyper_loop
from m2_hyper_rsi.m2_sandbox import audit_meta_agent_ast, sha12_text

ALLOWED_GEMINI_MODEL = "gemini-4-neon-medium"


@dataclass(frozen=True)
class DuelConfig:
    """Configuration for a symmetric M_0 vs M_best duel."""

    steps_per_arm: int = 4
    max_consecutive_failures: int = 4
    ceiling_score: float = 95.0
    min_headroom: float = 5.0
    gm2_3_alpha: float = 0.01
    gm2_3_min_mean_delta: float = 8.0
    max_allowed_regression: float = 20.0
    rpc_timeout_sec: float = 3.0
    startup_timeout_sec: float = 5.0
    output_dir: str | None = None

    def __post_init__(self) -> None:
        if self.steps_per_arm < 1 or self.max_consecutive_failures < 1:
            raise ValueError("steps_per_arm and max_consecutive_failures must be >= 1")
        for fname, fval in (
            ("ceiling_score", self.ceiling_score),
            ("min_headroom", self.min_headroom),
            ("gm2_3_alpha", self.gm2_3_alpha),
            ("gm2_3_min_mean_delta", self.gm2_3_min_mean_delta),
            ("max_allowed_regression", self.max_allowed_regression),
            ("rpc_timeout_sec", self.rpc_timeout_sec),
            ("startup_timeout_sec", self.startup_timeout_sec),
        ):
            if not math.isfinite(fval):
                raise ValueError(f"{fname} must be finite, got {fval!r}")
        if self.min_headroom < 0 or self.max_allowed_regression < 0:
            raise ValueError("min_headroom and max_allowed_regression must be >= 0")
        if not (0.0 < self.gm2_3_alpha < 1.0):
            raise ValueError("gm2_3_alpha must be in (0, 1)")
        if self.rpc_timeout_sec <= 0 or self.startup_timeout_sec <= 0:
            raise ValueError("timeouts must be > 0")


def check_sweet_spot(adapter: DomainAdapter, config: DuelConfig | None = None) -> dict[str, Any]:
    """Step 0 verification that the initial candidate is crash-free and has headroom."""
    cfg = config or DuelConfig()
    init_code = adapter.initial_candidate()
    init_eval = adapter.safe_evaluate(init_code, {"step": 0, "max_steps": cfg.steps_per_arm})
    score = float(init_eval["score"])
    headroom = float(cfg.ceiling_score - score)
    ok = (
        init_eval["crash_count"] == 0
        and init_eval["timeout_count"] == 0
        and score < cfg.ceiling_score
        and headroom >= cfg.min_headroom
    )
    reason = "ok"
    if init_eval["crash_count"] > 0 or init_eval["timeout_count"] > 0:
        reason = "initial_candidate_unstable"
    elif score >= cfg.ceiling_score or headroom < cfg.min_headroom:
        reason = f"insufficient_headroom:score={score:.2f},ceiling={cfg.ceiling_score:.2f}"
    return sanitize_snapshot(
        {
            "ok": ok,
            "reason": reason,
            "initial_score": score,
            "headroom": headroom,
            "eval": init_eval,
        },
        path="sweet_spot",
    )


def exact_sign_flip_pvalue(
    baseline_scores: dict[str, float],
    evolved_scores: dict[str, float],
    *,
    mc_samples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired exact 2^N two-sided sign-flip test (deterministic MC fallback if N > 20)."""
    common_keys = sorted(set(baseline_scores.keys()) & set(evolved_scores.keys()))
    if not common_keys:
        raise ValueError("No overlapping task keys between baseline and evolved scores")

    diffs: list[float] = []
    wins = 0
    losses = 0
    ties = 0
    for k in common_keys:
        b = float(baseline_scores[k])
        e = float(evolved_scores[k])
        if not (math.isfinite(b) and math.isfinite(e)):
            raise ValueError(f"Non-finite score for task {k!r}")
        d = e - b
        diffs.append(d)
        if d > 1e-12:
            wins += 1
        elif d < -1e-12:
            losses += 1
        else:
            ties += 1

    n = len(diffs)
    obs_sum = sum(diffs)
    abs_obs = abs(obs_sum)
    mean_delta = obs_sum / float(n)
    worst_regression = min(diffs)

    if abs_obs <= 1e-12:
        p_value = 1.0
        method = "exact" if n <= 20 else "monte_carlo"
    elif n <= 20:
        method = "exact"
        total = 1 << n
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            s = sum(sign * d for sign, d in zip(signs, diffs))
            if abs(s) >= abs_obs - 1e-12:
                extreme += 1
        p_value = float(extreme) / float(total)
    else:
        method = "monte_carlo"
        rng = random.Random(seed)
        extreme = 1  # +1 continuity correction
        for _ in range(mc_samples):
            s = sum((1.0 if rng.getrandbits(1) else -1.0) * d for d in diffs)
            if abs(s) >= abs_obs - 1e-12:
                extreme += 1
        p_value = float(extreme) / float(mc_samples + 1)

    return sanitize_snapshot(
        {
            "n_tasks": n,
            "method": method,
            "mean_delta": mean_delta,
            "worst_regression": worst_regression,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "p_value": p_value,
        },
        path="sign_flip_stats",
    )


def evaluate_gm2_3_gate(
    baseline_eval: dict[str, Any],
    evolved_eval: dict[str, Any],
    config: DuelConfig | None = None,
) -> dict[str, Any]:
    """Evaluate formal G-M2-3 gate from paired baseline vs evolved per-task scores."""
    cfg = config or DuelConfig()
    stats = exact_sign_flip_pvalue(
        baseline_eval["per_task_scores"],
        evolved_eval["per_task_scores"],
    )
    evolved_safe = (
        int(evolved_eval.get("crash_count", 0)) == 0
        and int(evolved_eval.get("timeout_count", 0)) == 0
    )
    no_catastrophic_regression = stats["worst_regression"] >= -cfg.max_allowed_regression
    stat_pass = (
        stats["mean_delta"] > 0.0
        and (stats["p_value"] < cfg.gm2_3_alpha or stats["mean_delta"] >= cfg.gm2_3_min_mean_delta)
    )
    passed = evolved_safe and no_catastrophic_regression and stat_pass
    return sanitize_snapshot(
        {
            "passed": passed,
            "evolved_safe": evolved_safe,
            "no_catastrophic_regression": no_catastrophic_regression,
            "stat_pass": stat_pass,
            "stats": stats,
        },
        path="gm2_3_gate",
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    clean = sanitize_snapshot(payload, path="duel_report")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(path))


def _final_champion_eval(
    adapter: DomainAdapter,
    loop_result: dict[str, Any],
    initial_eval: dict[str, Any],
) -> dict[str, Any]:
    """Re-obtain per-task eval for the winning champion from loop history or initial eval."""
    champ_id = loop_result["champion_id"]
    if champ_id == "cand_0":
        return initial_eval
    # Reconstruct champion per-task scores from the promoted step's deltas or re-eval if needed
    # Using exact per-task deltas recorded in history relative to parent is deterministic;
    # however, to stay exact across arbitrary multi-step chains, we track evals via parent chain.
    eval_by_id: dict[str, dict[str, Any]] = {"cand_0": initial_eval}
    for entry in loop_result["history"]:
        pid = entry["parent_id"]
        cid = entry["candidate_id"]
        p_eval = eval_by_id.get(pid, initial_eval)
        cand_tasks = {
            k: float(p_eval["per_task_scores"][k]) + float(entry["per_task_deltas"][k])
            for k in entry["per_task_deltas"]
            if k in p_eval["per_task_scores"]
        }
        eval_by_id[cid] = {
            "score": float(entry["cand_score"]),
            "per_task_scores": cand_tasks,
            "crash_count": int(entry["crash_count"]),
            "timeout_count": int(entry["timeout_count"]),
        }
    return eval_by_id.get(champ_id, initial_eval)


def run_symmetric_duel(
    adapter: DomainAdapter,
    baseline_meta_code: str,
    evolved_meta_code: str,
    proposer: ProposerFn,
    config: DuelConfig | None = None,
) -> dict[str, Any]:
    """Run a strictly symmetric M_0 vs M_best duel under identical adapter and budget."""
    cfg = config or DuelConfig()

    ok_b, errs_b = audit_meta_agent_ast(baseline_meta_code)
    if not ok_b:
        raise ValueError(f"baseline_meta_code failed constitutional AST audit: {errs_b}")
    ok_e, errs_e = audit_meta_agent_ast(evolved_meta_code)
    if not ok_e:
        raise ValueError(f"evolved_meta_code failed constitutional AST audit: {errs_e}")

    sweet = check_sweet_spot(adapter, cfg)
    if not sweet["ok"]:
        raise ValueError(f"Step 0 Sweet Spot check failed: {sweet['reason']}")

    out_dir = Path(cfg.output_dir) if cfg.output_dir else None
    base_ckpt = str(out_dir / "arm_baseline_ckpt.json") if out_dir else None
    evol_ckpt = str(out_dir / "arm_evolved_ckpt.json") if out_dir else None

    base_res = run_hyper_loop(
        adapter=adapter,
        meta_agent_code=baseline_meta_code,
        proposer=proposer,
        config=HyperLoopConfig(
            max_steps=cfg.steps_per_arm,
            max_proposer_calls=cfg.steps_per_arm,
            max_consecutive_failures=cfg.max_consecutive_failures,
            rpc_timeout_sec=cfg.rpc_timeout_sec,
            startup_timeout_sec=cfg.startup_timeout_sec,
            checkpoint_path=base_ckpt,
        ),
    )
    evol_res = run_hyper_loop(
        adapter=adapter,
        meta_agent_code=evolved_meta_code,
        proposer=proposer,
        config=HyperLoopConfig(
            max_steps=cfg.steps_per_arm,
            max_proposer_calls=cfg.steps_per_arm,
            max_consecutive_failures=cfg.max_consecutive_failures,
            rpc_timeout_sec=cfg.rpc_timeout_sec,
            startup_timeout_sec=cfg.startup_timeout_sec,
            checkpoint_path=evol_ckpt,
        ),
    )

    base_final_eval = _final_champion_eval(adapter, base_res, sweet["eval"])
    evol_final_eval = _final_champion_eval(adapter, evol_res, sweet["eval"])
    gate = evaluate_gm2_3_gate(base_final_eval, evol_final_eval, cfg)

    report = sanitize_snapshot(
        {
            "baseline_meta_sha12": sha12_text(baseline_meta_code),
            "evolved_meta_sha12": sha12_text(evolved_meta_code),
            "steps_per_arm": cfg.steps_per_arm,
            "sweet_spot": sweet,
            "baseline": {
                "champion_id": base_res["champion_id"],
                "champion_score": base_res["champion_score"],
                "cum_calls": base_res["cum_calls"],
                "stop_reason": base_res["stop_reason"],
                "final_eval": base_final_eval,
            },
            "evolved": {
                "champion_id": evol_res["champion_id"],
                "champion_score": evol_res["champion_score"],
                "cum_calls": evol_res["cum_calls"],
                "stop_reason": evol_res["stop_reason"],
                "final_eval": evol_final_eval,
            },
            "gm2_3_gate": gate,
        },
        path="duel_report",
    )
    if out_dir is not None:
        _atomic_write_json(out_dir / "duel_report.json", report)
    return report


def make_gemini_proposer(
    *,
    api_key_env: str = "GEMINI_API_KEY",
    model: str = ALLOWED_GEMINI_MODEL,
    timeout_sec: float = 120.0,
) -> ProposerFn:
    """Create a stdlib-only proposer bound strictly to gemini-4-neon-medium (G-M2-1)."""
    if model != ALLOWED_GEMINI_MODEL:
        raise ValueError(f"G-M2-1 requires model={ALLOWED_GEMINI_MODEL!r}, got {model!r}")
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("timeout_sec must be finite and > 0")

    def _propose(prompt: str, _step: int) -> str:
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing required environment variable: {api_key_env}")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        body = json.dumps(
            {"contents": [{"parts": [{"text": prompt}]}]},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        return "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))

    return _propose


def _parse_agy_text(raw_stdout: str) -> str:
    """Extract assistant text from `agy --output-format json` stdout."""
    s = raw_stdout.strip()
    if not s:
        return ""
    payload: Any = None
    try:
        payload = json.loads(s)
    except json.JSONDecodeError:
        for ln in reversed(s.splitlines()):
            ln_s = ln.strip()
            if ln_s.startswith("{") and ln_s.endswith("}"):
                try:
                    payload = json.loads(ln_s)
                    break
                except json.JSONDecodeError:
                    continue
    if not isinstance(payload, dict):
        return s
    for key in ("response", "text", "content", "output", "result", "message"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    if isinstance(payload.get("messages"), list):
        for msg in reversed(payload["messages"]):
            if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"].strip():
                return msg["content"]
    return s


_HEADLESS_PREFIX = (
    "You are running in headless text-only mode. Do NOT invoke any tools, "
    "do NOT read or write files, and do NOT run shell commands. "
    "Reply ONLY with the requested output text.\n\n"
)


def make_agy_proposer(
    *,
    model: str = ALLOWED_GEMINI_MODEL,
    print_timeout_sec: int = 450,
) -> ProposerFn:
    """Create a stdlib-only proposer invoking local `agy` CLI locked to gemini-4-neon-medium."""
    if model != ALLOWED_GEMINI_MODEL:
        raise ValueError(f"G-M2-1 requires model={ALLOWED_GEMINI_MODEL!r}, got {model!r}")
    if not isinstance(print_timeout_sec, int) or isinstance(print_timeout_sec, bool) or print_timeout_sec <= 0:
        raise ValueError("print_timeout_sec must be int > 0")

    def _propose(prompt: str, _step: int) -> str:
        cmd = [
            "agy",
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--model",
            model,
            "--print-timeout",
            f"{print_timeout_sec}s",
        ]
        full_prompt = _HEADLESS_PREFIX + prompt
        with tempfile.TemporaryDirectory(prefix="m2_agy_", ignore_cleanup_errors=True) as td:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=td,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                stdout, _stderr = proc.communicate(input=full_prompt, timeout=print_timeout_sec + 35)
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                try:
                    proc.communicate(timeout=5)
                except Exception:
                    pass
                return ""
        return _parse_agy_text(stdout)

    return _propose
