"""NEURO-RSI Policy C Step 0.1 — Fast 3-System 4-Turn REPL Sweet-Spot Probe (`rsi_repl_sweetspot_probe.py`).

Evaluates 3 fast backends sequentially under IDENTICAL 4-turn OS-isolated REPL conditions
(`concept_lib = G_0`, `seed = 0`, all 16 Tier 0-3 tasks) with strict exclusive GPU VRAM hygiene:
1. `ollama_qwen35_4b`: `ollama:qwen3.5:4b` (`think=False`, `num_predict=1024`, `timeout=60s`, explicit unload)
2. `ollama_gemma4_e4b`: `ollama:plana-research-gemma4:e4b-q4km` (`num_predict=1024`, `timeout=60s`,
   auto-fallback without `think` on HTTP 400 only, recorded in JSON, explicit unload)
3. `agy_gemini38_flash_low`: headless `agy` CLI (`gemini-3.8-flash-low`,
   `--output-format text --disable-slash-commands`, `timeout=45s`, tool-call-zero contract)

Excludes `qwen3.5:9b` and `Qwen2.5-Coder-1.5B-Instruct` per SPEC §5.16.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.causal_mutator import _invoke_agy_raw
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import (
    DEFAULT_SYSTEM_PROMPT,
    read_nvidia_smi_vram_mb,
    unload_all_ollama_models,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.rsi_engine import load_seed_genome_codes
from rsi.scientific_repl import run_scientific_repl_wave_batch

_AGY_TOOL_ZERO_CONTRACT = (
    "STRICT CONTRACT: Output ONLY plain text containing a single fenced Python code block. "
    "Do NOT call any tools, shell commands, or file operations. "
    "No prose and no long # comments.\n\n"
)


def _ollama_chat_one(
    prompt: str,
    *,
    model: str,
    temperature: float,
    timeout_sec: float,
    num_predict: int = 1024,
    use_think_false: bool = True,
    allow_think_fallback: bool = False,
    host: str | None = None,
) -> tuple[bool, str, str, bool, bool]:
    """Send 1 non-streaming Ollama `/api/chat` request.

    Returns `(ok, text, err, think_param_used, fallback_triggered)`.
    """
    base = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": float(temperature), "num_predict": int(num_predict)},
    }
    if use_think_false:
        payload["think"] = False  # SPEC §5.3 mandatory default when supported

    try:
        r = httpx.post(f"{base}/api/chat", json=payload, timeout=float(timeout_sec))
        if r.status_code == 400 and use_think_false and allow_think_fallback:
            payload_no_think = dict(payload)
            payload_no_think.pop("think", None)
            r2 = httpx.post(f"{base}/api/chat", json=payload_no_think, timeout=float(timeout_sec))
            if r2.status_code != 200:
                return False, "", f"http_{r2.status_code}", False, True
            msg2 = (r2.json().get("message") or {}).get("content", "")
            return True, str(msg2), "", False, True
        if r.status_code != 200:
            return False, "", f"http_{r.status_code}", use_think_false, False
        msg = (r.json().get("message") or {}).get("content", "")
        return True, str(msg), "", use_think_false, False
    except Exception as exc:
        return False, "", f"{type(exc).__name__}:{str(exc)[:100]}", use_think_false, False


def classify_sweetspot(train_rate: float, holdout_rate: float) -> str:
    """Classify a model's 4-turn REPL baseline into learning-viability regimes (SPEC §5.15/§5.16)."""
    if holdout_rate > 0.625:
        return "SATURATED"
    if 0.25 <= train_rate <= 0.875 and 0.125 <= holdout_rate <= 0.625:
        return "SWEET_SPOT"
    if holdout_rate >= 0.125:
        return "HOLDOUT_ACTIVE"
    if train_rate >= 0.25:
        return "TRAIN_WARM_HOLDOUT_ZERO"
    return "DEAD_ZERO"


def _summarize_model_results(
    model_key: str,
    model_id: str,
    records: list[dict[str, Any]],
    *,
    baseline_vram: float,
    peak_vram: float,
    after_vram: float,
    ollama_ps_after: float,
    elapsed_sec: float,
    backend_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_tier: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for r in records:
        by_tier.setdefault(int(r["tier"]), []).append(r)

    def _rate(rs: list[dict[str, Any]]) -> float:
        return round(sum(1 for x in rs if x["passed"]) / max(1, len(rs)), 4)

    t0_r = _rate(by_tier[0])
    t1_r = _rate(by_tier[1])
    t2_r = _rate(by_tier[2])
    t3_r = _rate(by_tier[3])
    train_rs = by_tier[0] + by_tier[1]
    ho_rs = by_tier[2] + by_tier[3]
    train_r = _rate(train_rs)
    ho_r = _rate(ho_rs)

    solved_ids = [r["task_id"] for r in records if r["passed"]]
    z3_ids = [r["task_id"] for r in records if r["passed"] and r["z3_proven"]]
    avg_turns = round(sum(int(r["turns_used"]) for r in records) / max(1, len(records)), 2)
    probe_total = sum(int(r["probe_turns"]) for r in records)
    valid_probes = sum(int(r["valid_probe_turns"]) for r in records)
    hyp_total = sum(int(r["hypothesis_turns"]) for r in records)
    empty_total = sum(int(r.get("empty_code_turns", 0)) for r in records)
    trunc_total = sum(int(r.get("truncated_turns", 0)) for r in records)
    proposer_errs = sum(int(r["proposer_errors"]) for r in records)

    # Select up to 2 representative transcripts (1 success + 1 near-miss)
    sample_transcripts: list[dict[str, Any]] = []
    multi_pass = sorted(
        [r for r in records if r["passed"] and r["turns_used"] >= 2],
        key=lambda x: (int(x["tier"]), int(x["valid_probe_turns"]), int(x["turns_used"])),
        reverse=True,
    )
    any_pass = sorted(
        [r for r in records if r["passed"]],
        key=lambda x: int(x["tier"]),
        reverse=True,
    )
    near_miss = sorted(
        [r for r in records if not r["passed"]],
        key=lambda x: (
            int(x["best_train_passed"]) / max(1, int(x["train_total"])),
            int(x["best_train_passed"]),
            int(x["valid_probe_turns"]),
            int(x["hypothesis_turns"]),
        ),
        reverse=True,
    )
    picks = (multi_pass[:1] or any_pass[:1]) + near_miss[:1]
    for r in picks:
        sample_transcripts.append(
            {
                "task_id": r["task_id"],
                "tier": r["tier"],
                "passed": r["passed"],
                "z3_proven": r["z3_proven"],
                "turns_used": r["turns_used"],
                "best_train_passed": r["best_train_passed"],
                "train_total": r["train_total"],
                "transcript": r["transcript"],
            }
        )

    per_task = [
        {
            "task_id": r["task_id"],
            "tier": r["tier"],
            "passed": r["passed"],
            "z3_proven": r["z3_proven"],
            "failure_category": r["failure_category"],
            "turns_used": r["turns_used"],
            "probe_turns": r["probe_turns"],
            "valid_probe_turns": r["valid_probe_turns"],
            "hypothesis_turns": r["hypothesis_turns"],
            "empty_code_turns": int(r.get("empty_code_turns", 0)),
            "truncated_turns": int(r.get("truncated_turns", 0)),
            "best_train_passed": r["best_train_passed"],
            "train_total": r["train_total"],
            "proposer_errors": r["proposer_errors"],
        }
        for r in records
    ]

    summary: dict[str, Any] = {
        "model_key": model_key,
        "model_id": model_id,
        "rates": {
            "T0": t0_r,
            "T1": t1_r,
            "T2": t2_r,
            "T3": t3_r,
            "Train": train_r,
            "Holdout": ho_r,
        },
        "solved_ids": solved_ids,
        "z3_proven_ids": z3_ids,
        "z3_proven_count": len(z3_ids),
        "sweetspot_verdict": classify_sweetspot(train_r, ho_r),
        "repl_stats": {
            "avg_turns_used": avg_turns,
            "probe_turns_total": probe_total,
            "valid_probe_turns_total": valid_probes,
            "valid_probe_rate": round(valid_probes / max(1, probe_total), 4) if probe_total > 0 else 0.0,
            "hypothesis_turns_total": hyp_total,
            "empty_code_turns_total": empty_total,
            "truncated_turns_total": trunc_total,
            "proposer_errors": proposer_errs,
        },
        "vram_mb": {
            "baseline_nvidia_smi_mb": baseline_vram,
            "peak_nvidia_smi_mb": peak_vram,
            "after_unload_nvidia_smi_mb": after_vram,
            "ollama_ps_after_unload_mb": ollama_ps_after,
        },
        "elapsed_sec": round(elapsed_sec, 2),
        "per_task": per_task,
        "sample_transcripts": sample_transcripts,
    }
    if backend_meta:
        summary["backend_meta"] = backend_meta
    return summary


def run_sweetspot_probe(
    *,
    seed: int = 0,
    max_turns: int = 4,
    out_path: str | Path = REPO_ROOT / "sandbox_outputs" / "rsi_repl" / "step0_1_sweetspot_probe.json",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    purity_ok, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not purity_ok:
        raise RuntimeError(f"Gate 0 purity violation: {purity_viols}")

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()

    arena = MathAlgoArena()
    split = arena.build_split(seed=seed)
    split.assert_zero_overlap()
    all_tasks = list(split.all_tasks)
    seed_concept_code, _ = load_seed_genome_codes(REPO_ROOT)
    judge = ConstitutionalJudge()

    print(
        f"=== NEURO-RSI Policy C Step 0.1: Fast 3-System 4-Turn REPL Sweet-Spot Probe "
        f"(seed={seed}, max_turns={max_turns}, tasks=16, concept_lib=G_0) ===",
        flush=True,
    )

    all_prompt_logs: list[str] = []
    model_summaries: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Systems 1 & 2: Ollama qwen3.5:4b and plana-research-gemma4:e4b-q4km
    # ------------------------------------------------------------------
    ollama_specs = [
        ("ollama_qwen35_4b", "qwen3.5:4b", 60.0, 1024, False),
        ("ollama_gemma4_e4b", "plana-research-gemma4:e4b-q4km", 60.0, 1024, True),
    ]
    for m_idx, (m_key, m_name, t_out, n_pred, allow_fb) in enumerate(ollama_specs, start=1):
        unload_all_ollama_models()
        base_vm = read_nvidia_smi_vram_mb()
        peak_vm = base_vm
        tm = time.perf_counter()
        think_state = {
            "use_think_false": True,
            "think_fallback_triggered": False,
            "calls_with_think_false": 0,
            "calls_without_think": 0,
        }
        print(
            f"  [{m_idx}/3] Probing {m_key} (ollama:{m_name}, num_predict={n_pred}, timeout={int(t_out)}s)...",
            flush=True,
        )

        def _ollama_wave_gen(
            prompts: list[str],
            turn_idx: int,
            _mn: str = m_name,
            _to: float = t_out,
            _np: int = n_pred,
            _fb: bool = allow_fb,
            _ts: dict[str, Any] = think_state,
        ) -> list[str]:
            nonlocal peak_vm
            temp = 0.0 if turn_idx >= int(max_turns) else 0.2
            outs: list[str] = []
            for p in prompts:
                ok, raw, _, used_think, fb_hit = _ollama_chat_one(
                    p,
                    model=_mn,
                    temperature=temp,
                    timeout_sec=_to,
                    num_predict=_np,
                    use_think_false=bool(_ts["use_think_false"]),
                    allow_think_fallback=_fb,
                )
                if fb_hit:
                    _ts["use_think_false"] = False
                    _ts["think_fallback_triggered"] = True
                if used_think:
                    _ts["calls_with_think_false"] += 1
                else:
                    _ts["calls_without_think"] += 1
                outs.append(raw if ok else "")
                cur = read_nvidia_smi_vram_mb()
                if cur > peak_vm:
                    peak_vm = cur
            return outs

        recs_m = run_scientific_repl_wave_batch(
            all_tasks,
            _ollama_wave_gen,
            judge=judge,
            concept_lib_code=seed_concept_code,
            evolved_concept_names=(),
            max_turns=max_turns,
            timeout_sec=3.0,
        )
        for r in recs_m:
            all_prompt_logs.extend(r["prompt_logs"])

        ol_after = unload_all_ollama_models()
        after_vm = read_nvidia_smi_vram_mb()
        model_summaries[m_key] = _summarize_model_results(
            m_key,
            f"ollama:{m_name}",
            recs_m,
            baseline_vram=base_vm,
            peak_vram=peak_vm,
            after_vram=after_vm,
            ollama_ps_after=float(ol_after.get("ollama_ps_vram_mb", -1.0)),
            elapsed_sec=time.perf_counter() - tm,
            backend_meta={
                "num_predict": int(n_pred),
                "timeout_sec": float(t_out),
                "think_param_used": bool(think_state["use_think_false"]),
                "think_fallback_triggered": bool(think_state["think_fallback_triggered"]),
                "calls_with_think_false": int(think_state["calls_with_think_false"]),
                "calls_without_think": int(think_state["calls_without_think"]),
            },
        )
        sm = model_summaries[m_key]
        rs = sm["repl_stats"]
        print(
            f"    -> Train={sm['rates']['Train']*100:5.1f}% (T0={sm['rates']['T0']*100:.0f}%, T1={sm['rates']['T1']*100:.0f}%) | "
            f"HO={sm['rates']['Holdout']*100:5.1f}% (T2={sm['rates']['T2']*100:.0f}%, T3={sm['rates']['T3']*100:.0f}%) | "
            f"Z3={sm['z3_proven_count']} | probes={rs['valid_probe_turns_total']}/{rs['probe_turns_total']} | "
            f"hyp={rs['hypothesis_turns_total']} | empty={rs['empty_code_turns_total']} | trunc={rs['truncated_turns_total']} | "
            f"errs={rs['proposer_errors']} | verdict={sm['sweetspot_verdict']} | {sm['elapsed_sec']}s",
            flush=True,
        )

    # ------------------------------------------------------------------
    # System 3: Headless agy CLI (gemini-3.8-flash-low, timeout=45s, tool-call-zero)
    # ------------------------------------------------------------------
    unload_all_ollama_models()
    base_v3 = read_nvidia_smi_vram_mb()
    peak_v3 = base_v3
    t3 = time.perf_counter()
    agy_model = "gemini-3.8-flash-low"
    agy_timeout = 45.0
    agy_err_samples: list[str] = []
    print(
        f"  [3/3] Probing agy_gemini38_flash_low (agy:{agy_model}, timeout={int(agy_timeout)}s, tool-call-zero)...",
        flush=True,
    )

    def _agy_wave_gen(prompts: list[str], turn_idx: int) -> list[str]:
        nonlocal peak_v3
        outs: list[str] = []
        for p in prompts:
            ok, raw, err = _invoke_agy_raw(
                _AGY_TOOL_ZERO_CONTRACT + p,
                model=agy_model,
                timeout_sec=agy_timeout,
            )
            if not ok and err and len(agy_err_samples) < 10:
                agy_err_samples.append(f"t{turn_idx}:{err}")
            outs.append(raw if ok else "")
            cur = read_nvidia_smi_vram_mb()
            if cur > peak_v3:
                peak_v3 = cur
        return outs

    recs_3 = run_scientific_repl_wave_batch(
        all_tasks,
        _agy_wave_gen,
        judge=judge,
        concept_lib_code=seed_concept_code,
        evolved_concept_names=(),
        max_turns=max_turns,
        timeout_sec=3.0,
    )
    for r in recs_3:
        all_prompt_logs.extend(r["prompt_logs"])

    ol_3 = unload_all_ollama_models()
    after_v3 = read_nvidia_smi_vram_mb()
    model_summaries["agy_gemini38_flash_low"] = _summarize_model_results(
        "agy_gemini38_flash_low",
        f"agy:{agy_model}",
        recs_3,
        baseline_vram=base_v3,
        peak_vram=peak_v3,
        after_vram=after_v3,
        ollama_ps_after=float(ol_3.get("ollama_ps_vram_mb", -1.0)),
        elapsed_sec=time.perf_counter() - t3,
        backend_meta={
            "cli": "agy --output-format text --disable-slash-commands",
            "model": agy_model,
            "timeout_sec": agy_timeout,
            "tool_call_zero_contract": True,
            "error_samples": agy_err_samples,
        },
    )
    s3 = model_summaries["agy_gemini38_flash_low"]
    rs3 = s3["repl_stats"]
    print(
        f"    -> Train={s3['rates']['Train']*100:5.1f}% (T0={s3['rates']['T0']*100:.0f}%, T1={s3['rates']['T1']*100:.0f}%) | "
        f"HO={s3['rates']['Holdout']*100:5.1f}% (T2={s3['rates']['T2']*100:.0f}%, T3={s3['rates']['T3']*100:.0f}%) | "
        f"Z3={s3['z3_proven_count']} | probes={rs3['valid_probe_turns_total']}/{rs3['probe_turns_total']} | "
        f"hyp={rs3['hypothesis_turns_total']} | empty={rs3['empty_code_turns_total']} | trunc={rs3['truncated_turns_total']} | "
        f"errs={rs3['proposer_errors']} | verdict={s3['sweetspot_verdict']} | {s3['elapsed_sec']}s",
        flush=True,
    )

    leak_ok, eval_leaks = verify_zero_eval_leak(all_prompt_logs, split.holdout_tasks)
    guard.assert_integrity()
    final_ol = unload_all_ollama_models()
    elapsed_total = round(time.perf_counter() - t_all, 2)

    report = {
        "phase": "R1_SOAR_PolicyC_Step0_1_SweetSpot_Probe",
        "seed": int(seed),
        "max_turns": int(max_turns),
        "concept_lib": "G_0_seed",
        "elapsed_sec": elapsed_total,
        "gate0_checks": {
            "rsi_core_purity_ok": purity_ok,
            "constitution_integrity_ok": True,
            "eval_leak_zero": leak_ok,
            "eval_leaks": eval_leaks,
            "total_prompt_logs_audited": len(all_prompt_logs),
            "ollama_ps_final_mb": float(final_ol.get("ollama_ps_vram_mb", -1.0)),
        },
        "models": model_summaries,
    }

    out_p = Path(out_path)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Gate 0: EvalLeakZero={leak_ok} (prompts={len(all_prompt_logs)}), "
        f"OllamaFinalMB={final_ol.get('ollama_ps_vram_mb')}, Elapsed={elapsed_total}s, Report={out_p}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Policy C Step 0.1 Fast 3-System Sweet-Spot Probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument(
        "--out",
        type=str,
        default="sandbox_outputs/rsi_repl/step0_1_sweetspot_probe.json",
    )
    args = ap.parse_args()
    run_sweetspot_probe(seed=args.seed, max_turns=args.max_turns, out_path=args.out)


if __name__ == "__main__":
    main()
