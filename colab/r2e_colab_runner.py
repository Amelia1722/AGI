"""NEURO-RSI Phase R2 Stage R2-E Step 0 — Colab A100 Scale Hybrid-Thinking × Multi-Turn REPL × Real-Z3 Runner.

Implements RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md §1–§3:
- Single 4-bit NF4 load (`bfloat16` compute, `StaticCache` compatible) of `Qwen/Qwen3-14B`
  (or optional `--model Qwen/Qwen3-32B` on A100 80 GB) with native hybrid thinking toggle:
  * `enable_thinking=False`: General syntax 6/6 regression (`max_new_tokens=512`) and Arm B Turn 1–2
    OS-isolated REPL probes (`max_new_tokens=512`, `temp=0.2/0.3`, `stdout <= 240` chars, self-correction).
  * `enable_thinking=True`: Arm A and Arm B Turn 3 natural long-horizon reasoning (`max_new_tokens=4096`,
    `N=4`, `temp=0.6`, ZERO `ThinkingBudgetLogitsProcessor` forced truncation).
- Reuses verified Phase A assets (`sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json`,
  SHA-256 `8dd24092c4d3`, real Z3 8/8 re-verification, LILO 3 concepts).
- Enforces physical Phase B air-gap (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `AirGapGuard` ON,
  `external_ai_calls_phase_b == 0`, `holdout_touched == False`, `EvalLeak == 0`).
- Writes output JSON + SHA-256 manifest (`*.sha256.json`) and optionally mirrors both to Google Drive.
- Strictly stops at Step 0 completion for independent local audit (NEVER proceeds to Step 1).

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_hf_cache_env() -> None:
    """Use pre-configured HF_HOME (e.g. Colab Drive/local SSD) or fallback to workspace `.sandbox_tmp/hf_cache`."""
    if not os.environ.get("HF_HOME"):
        local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
        (local_hf / "hub").mkdir(parents=True, exist_ok=True)
        (local_hf / "xet").mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(local_hf)
        os.environ.setdefault("HF_HUB_CACHE", str(local_hf / "hub"))
        os.environ.setdefault("HF_XET_CACHE", str(local_hf / "xet"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


_ensure_hf_cache_env()

from core.tool_execution_protocol import (
    SOLVER_VENV_PYTHON,
    SandboxPolicy,
    ToolExecutionProtocol,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_candidate_ast,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.local_lora_trainer import (
    HybridLocalModelSession,
    read_nvidia_smi_vram_mb,
    train_lora_in_subprocess,
    unload_all_ollama_models,
)
from rsi.math_algo_arena import MathAlgoArena
from rsi.r2b_bootstrap_engine import BudgetContract, load_and_verify_reused_phase_a
from rsi.r2d_repl_cegis_engine import (
    INSTRUCT_REPL_PROBE_SYSTEM_PROMPT,
    THINKING_SOLVER_SYSTEM_PROMPT,
    evaluate_r2e_step0_gate,
    extract_code_after_think,
    run_arm_a_no_repl,
    run_arm_b_with_repl,
)
from rsi.soar_engine import SYNTAX_REGRESSION_TASKS, _SYNTAX_REG_WORKER, build_default_syntax_anchors

DEFAULT_R2E_MODEL: str = "Qwen/Qwen3-14B"
NON_POLY_TRAIN_TASK_IDS: tuple[str, ...] = ("T0_03", "T0_04", "T1_01", "T1_02", "T1_03", "T1_04")
ARCHIVED_IMMUTABLE_OUTPUT_NAMES: tuple[str, ...] = (
    "stage_r2b_1_step1_profile_seed0.json",
    "stage_r2c_step1_profile_seed0.json",
    "stage_r2d_0_ab_smoke_seed0.json",
    "stage_r2d_0v2_micro_smoke_seed0.json",
    "stage_r2d_0i_instruct_repl_ab_seed0.json",
)

CONCISE_NON_THINKING_SYNTAX_SYSTEM_PROMPT: str = (
    "You are a precise Python engineer. "
    "Output exactly one compact ```python ... ``` block defining `def solve(x):` with no docstrings or extra prose."
)


def _sha256_file_full(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_z3_version(executor: ToolExecutionProtocol) -> str:
    """Query exact `z3` version from the configured solver Python without importing host z3."""
    probe = "import json, z3\nprint(json.dumps({'z3_version': z3.get_version_string()}))\n"
    res = executor.execute_python_json(
        probe,
        payload={},
        policy=SandboxPolicy(
            timeout_sec=5.0,
            max_memory_mb=512,
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=True,
    )
    if res.ok and isinstance(res.parsed_json, dict):
        return str(res.parsed_json.get("z3_version", "unknown"))
    return "unavailable"


def _detect_git_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "no_git_metadata"


def collect_runtime_env_meta(
    executor: ToolExecutionProtocol,
    *,
    phase_a_path: Path,
) -> dict[str, Any]:
    """Collect reproducible Colab / local hardware, library, Z3, git, and immutable-input SHA-256 metadata."""
    import torch

    gpu_name = "cpu"
    gpu_total_vram_mb = 0.0
    if torch.cuda.is_available():
        try:
            gpu_name = str(torch.cuda.get_device_name(0))
            gpu_total_vram_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1)
        except Exception:
            pass

    def _pkg_ver(mod_name: str) -> str:
        try:
            mod = __import__(mod_name)
            return str(getattr(mod, "__version__", "installed"))
        except Exception:
            return "not_installed"

    tracked_inputs = [
        ("phase_a_source", phase_a_path),
        ("constitution", REPO_ROOT / "rsi" / "constitution.py"),
        ("task_protocol", REPO_ROOT / "rsi" / "task_protocol.py"),
        ("math_algo_arena", REPO_ROOT / "rsi" / "math_algo_arena.py"),
        ("rfc_r2e", REPO_ROOT / "specs" / "RFC_R2E_COLAB_A100_SCALE_TIR_RLVR.md"),
    ]
    input_sha256: dict[str, str] = {}
    for key, p in tracked_inputs:
        input_sha256[key] = _sha256_file_full(p)[:12] if p.is_file() else "MISSING"

    return {
        "platform": sys.platform,
        "platform_release": platform.platform(),
        "python_version": platform.python_version(),
        "solver_python": str(SOLVER_VENV_PYTHON),
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": gpu_total_vram_mb,
        "torch_version": str(torch.__version__),
        "cuda_version": str(getattr(torch.version, "cuda", None) or "none"),
        "transformers_version": _pkg_ver("transformers"),
        "bitsandbytes_version": _pkg_ver("bitsandbytes"),
        "safetensors_version": _pkg_ver("safetensors"),
        "z3_version": _detect_z3_version(executor),
        "git_commit": _detect_git_commit(),
        "input_sha256": input_sha256,
    }


def _build_syntax_sft_pairs_non_thinking() -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    for a in build_default_syntax_anchors():
        ex_lines = [f"  f({json.dumps(inp)}) == {json.dumps(out)}" for inp, out in a.train_examples]
        pr = "\n".join(
            [
                f"Synthesize a pure Python function `def solve(x):` for input schema `{a.input_schema}`.",
                "Observed input/output examples:",
                *ex_lines,
                "Output one clean ```python ... ``` block defining `def solve(x):`.",
            ]
        )
        pairs.append({"prompt": pr, "completion": f"```python\n{a.solution_code.strip()}\n```"})
    return pairs


def _eval_syntax_6_non_thinking(
    *,
    session: Any,
    executor: ToolExecutionProtocol,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate 6 general Python syntax tasks with `enable_thinking=False`, `max_new_tokens=512`."""
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    gen_rep = session.generate(
        prompts,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=512,
        batch_size=int(batch_size),
        seed=int(seed),
        system_prompt=CONCISE_NON_THINKING_SYNTAX_SYSTEM_PROMPT,
        stop_on_closed_fence=True,
        require_after_think=False,
        stop_on_any_closed_fence=False,
        max_thinking_tokens=None,
        enable_thinking=False,
    )
    raws = list(gen_rep.get("outputs") or [""] * len(prompts))
    toks = list(gen_rep.get("output_token_counts") or [])

    passed_ids: list[str] = []
    details: dict[str, str] = {}
    for task_spec, raw in zip(SYNTAX_REGRESSION_TASKS, raws):
        tid = str(task_spec["task_id"])
        code = extract_code_after_think(raw, prefer_solve=True)
        if not code:
            details[tid] = "NO_CODE_EXTRACTED"
            continue
        ok_ast, reason_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            details[tid] = f"AST_SHIELD:{reason_ast}"
            continue
        res = executor.execute_python_json(
            _SYNTAX_REG_WORKER,
            payload={"code": code, "cases": task_spec["cases"]},
            policy=SandboxPolicy(
                timeout_sec=3.0,
                max_memory_mb=256,
                max_processes=2,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if res.ok and isinstance(res.parsed_json, dict) and bool(res.parsed_json.get("ok", False)):
            passed_ids.append(tid)
            details[tid] = "PASS"
        else:
            err = (
                (res.parsed_json or {}).get("error")
                if isinstance(res.parsed_json, dict)
                else (res.stderr or "exec_error")
            )
            details[tid] = f"FAIL:{err}"

    return {
        "passed_count": len(passed_ids),
        "total_count": len(SYNTAX_REGRESSION_TASKS),
        "pass_rate": round(len(passed_ids) / max(1, len(SYNTAX_REGRESSION_TASKS)), 4),
        "passed_ids": passed_ids,
        "details": details,
        "output_token_counts": toks,
        "tokens_per_sec": gen_rep.get("tokens_per_sec"),
        "elapsed_sec": gen_rep.get("elapsed_sec"),
        "vram_mb": gen_rep.get("vram_mb"),
    }


def _build_non_poly_breakdown(
    arm_a_res: dict[str, Any],
    arm_b_res: dict[str, Any],
    non_poly_ids: tuple[str, ...] = NON_POLY_TRAIN_TASK_IDS,
) -> list[dict[str, Any]]:
    a_map = {r["task_id"]: r for r in (arm_a_res.get("per_task") or [])}
    b_map = {r["task_id"]: r for r in (arm_b_res.get("per_task") or [])}
    repl_map = {r["task_id"]: r for r in (arm_b_res.get("per_task_repl") or [])}
    rows: list[dict[str, Any]] = []
    for tid in non_poly_ids:
        ra = a_map.get(tid)
        rb = b_map.get(tid)
        if ra is None and rb is None:
            continue
        rr = repl_map.get(tid) or {}
        rows.append(
            {
                "task_id": tid,
                "arm_a_passed": bool((ra or {}).get("passed", False)),
                "arm_a_pass_at_1": bool((ra or {}).get("pass_at_1", False)),
                "arm_a_think_closed_candidates": int((ra or {}).get("think_closed_candidates", 0)),
                "arm_a_z3_sat_candidates": int((ra or {}).get("z3_sat_candidates", 0)),
                "arm_a_failure_category": str((ra or {}).get("failure_category", "")),
                "arm_b_passed": bool((rb or {}).get("passed", False)),
                "arm_b_pass_at_1": bool((rb or {}).get("pass_at_1", False)),
                "arm_b_solved_at_turn": int((rb or {}).get("solved_at_turn", 0)),
                "arm_b_direct_answer_skip": bool((rb or {}).get("direct_answer_skip", False)),
                "arm_b_think_closed_candidates": int((rb or {}).get("think_closed_candidates", 0)),
                "arm_b_z3_sat_candidates": int((rb or {}).get("z3_sat_candidates", 0)),
                "arm_b_failure_category": str((rb or {}).get("failure_category", "")),
                "arm_b_effective_probe": bool(rr.get("effective_probe", False)),
                "arm_b_self_corrected": bool(rr.get("self_corrected", False)),
                "arm_b_turn1_mode": str((rr.get("turn1") or {}).get("mode", rr.get("mode", ""))),
                "arm_b_turn1_effective": bool((rr.get("turn1") or {}).get("effective_probe", False)),
                "arm_b_turn2_mode": str((rr.get("turn2") or {}).get("mode", "")),
                "arm_b_turn2_effective": bool((rr.get("turn2") or {}).get("effective_probe", False)),
            }
        )
    return rows


def write_sha256_manifest(
    output_json_path: Path,
    *,
    report: dict[str, Any],
    manifest_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write deterministic SHA-256 manifest sidecar for tamper-evident Drive -> Local retrieval."""
    full_sha = _sha256_file_full(output_json_path)
    m_path = manifest_path or output_json_path.with_suffix(".sha256.json")
    manifest = {
        "schema_version": "1.0",
        "phase": report.get("phase"),
        "model_name": report.get("model_name"),
        "output_filename": output_json_path.name,
        "output_sha256_12": full_sha[:12],
        "output_sha256_full": full_sha,
        "output_bytes": int(output_json_path.stat().st_size),
        "verdict": (report.get("step0_gate") or {}).get("verdict"),
        "winner_arm": (report.get("step0_gate") or {}).get("winner_arm"),
        "holdout_touched": bool(report.get("holdout_touched", False)),
        "eval_leak_zero": bool((report.get("eval_leak_audit") or {}).get("eval_leak_zero", False)),
        "external_ai_calls_phase_b": int(
            (report.get("airgap_audit") or {}).get("external_ai_calls_phase_b", -1)
        ),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    m_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return m_path, manifest


def run_r2e_step0(
    *,
    model_name: str = DEFAULT_R2E_MODEL,
    seed: int = 0,
    batch_size: int = 4,
    num_samples: int = 4,
    temperature: float = 0.6,
    turn1_temperature: float = 0.2,
    turn2_temperature: float = 0.3,
    probe_max_new_tokens: int = 512,
    solve_max_new_tokens: int = 4096,
    reuse_phase_a_from: str = "sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json",
    out_path: str = "sandbox_outputs/rsi_r2e/stage_r2e_0_a100_ab_seed0.json",
    drive_mirror_dir: str | None = None,
    step0_only: bool = True,
    qlora_smoke_fn: Callable[..., dict[str, Any]] | None = None,
    session_factory: Callable[..., Any] | None = None,
    tasks_override: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Execute RFC_R2E §3 Step 0 (Train 8 only, Hold-out untouched, AirGapGuard ON) and stop."""
    if not step0_only:
        raise RuntimeError("RFC_R2E_STOP_BOUNDARY: Step 1 is locked until Step 0 passes independent audit.")

    t_all = time.perf_counter()
    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in ARCHIVED_IMMUTABLE_OUTPUT_NAMES and p_out.exists():
        raise RuntimeError(f"IMMUTABLE_OUTPUT_GUARD: refusing to overwrite archived {p_out.name}")

    print(
        f"=== NEURO-RSI Phase R2 Stage R2-E STEP 0 (Colab A100 Scale Hybrid Thinking) | "
        f"model={model_name} | N={num_samples} | infer_bs={batch_size} | "
        f"probe=(think=False, max_new={probe_max_new_tokens}, t1={turn1_temperature}, t2={turn2_temperature}) | "
        f"solve=(think=True, natural max_new={solve_max_new_tokens}, temp={temperature}) | seed={seed} ===",
        flush=True,
    )

    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    executor = ToolExecutionProtocol()
    judge_z3 = ConstitutionalJudge(
        executor=executor,
        integrity_guard=ConstitutionalIntegrityGuard(),
        enable_z3=True,
    )
    arena = MathAlgoArena()
    math_split = arena.build_split(seed=int(seed))
    math_train_8 = list(math_split.train_tasks)
    eval_tasks = list(tasks_override) if tasks_override is not None else math_train_8

    phase_a_path = Path(reuse_phase_a_from)
    if not phase_a_path.is_absolute():
        phase_a_path = REPO_ROOT / phase_a_path

    env_meta = collect_runtime_env_meta(executor, phase_a_path=phase_a_path)
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()
    vram_records: list[dict[str, Any]] = []
    emitted_prompts: list[str] = []

    # ------------------------------------------------------------------
    # 0. Phase A Reuse & Real-Z3 8/8 Re-Verification
    # ------------------------------------------------------------------
    print(f"\n[Step 0 / Phase A Reuse] Verifying {phase_a_path} via real Z3 ({env_meta['z3_version']})...", flush=True)
    phase_a_res = load_and_verify_reused_phase_a(
        phase_a_path,
        train_tasks=math_train_8,
        judge=judge_z3,
        executor=executor,
    )
    concept_lib_code = str(phase_a_res["concept_lib_code"])
    c_aud = phase_a_res["concept_lib_audit"]
    z3_reverified_cnt = int(phase_a_res["reused_from"].get("z3_reverified_count", 0))
    print(
        f"    -> Phase A Reuse DONE ({round(time.perf_counter() - t_all, 1)}s | EstRem~10-15m) | "
        f"source_sha256={phase_a_res['reused_from']['source_sha256']} | "
        f"z3_reverified={z3_reverified_cnt}/8 | Concepts={c_aud['kept_concepts']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Lock Offline Air-Gap Environment BEFORE Phase B Training & Inference
    # ------------------------------------------------------------------
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    with AirGapGuard() as airgap_all:
        # ------------------------------------------------------------------
        # 1. Item (a-1): Qwen3-14B 4-bit QLoRA 4-step Smoke (Isolated Subprocess)
        # ------------------------------------------------------------------
        print(
            f"\n[Step 0 / Item (a-1)] 4-step QLoRA Smoke on {model_name} "
            f"(4-bit NF4, PagedAdamW8bit, enable_thinking=False, AirGapGuard ON)...",
            flush=True,
        )
        t_q = time.perf_counter()
        smoke_adapter_dir = p_out.parent / f"r2e_step0_seed{seed}_smoke_adapter"
        smoke_sft_pairs = _build_syntax_sft_pairs_non_thinking()
        qlora_fn = qlora_smoke_fn or train_lora_in_subprocess
        qlora_smoke_rep = qlora_fn(
            model_name,
            smoke_sft_pairs,
            smoke_adapter_dir,
            rank=8,
            alpha=16.0,
            lr=1e-4,
            weight_decay=0.01,
            steps=4,
            grad_accum=1,
            max_epochs=2.0,
            max_seq_len=512,
            seed=int(seed) + 11,
            verify_roundtrip=True,
            sample_prompt=None,
            system_prompt=CONCISE_NON_THINKING_SYNTAX_SYSTEM_PROMPT,
            quantize_4bit=True,
            use_paged_adamw_8bit=True,
            enable_thinking=False,
            timeout_sec=1800.0,
        )
        q_vram = qlora_smoke_rep.get("vram_mb") or {}
        vram_records.append(
            {
                "label": "step0_r2e_qlora_4step",
                "peak_torch_allocated_mb": float(q_vram.get("peak_torch_allocated_mb", 0.0)),
                "peak_nvidia_smi_mb": float(q_vram.get("peak_nvidia_smi_mb", base_vram_mb)),
                "elapsed_sec": float(qlora_smoke_rep.get("elapsed_sec", round(time.perf_counter() - t_q, 2))),
            }
        )
        tr_info = qlora_smoke_rep.get("training") or {}
        step_losses = list(tr_info.get("step_losses") or [])
        step_gns = list(tr_info.get("step_grad_norms") or [])
        qlora_finite = bool(step_losses) and all(math.isfinite(float(x)) for x in step_losses)
        qlora_nonzero_grad = bool(step_gns) and all(math.isfinite(float(g)) and float(g) > 0.0 for g in step_gns)
        st_info = qlora_smoke_rep.get("safetensors_adapter") or {}
        ls0_info = qlora_smoke_rep.get("lora_scale_zero_verification") or {}
        print(
            f"    -> 4-step QLoRA Smoke DONE ({round(time.perf_counter() - t_q, 1)}s | "
            f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~8-13m) | "
            f"opt={tr_info.get('optimizer_name')} losses={step_losses} | "
            f"scale0_diff={ls0_info.get('max_logit_diff')} ckpt_exact={st_info.get('roundtrip_exact')} | "
            f"PeakProc={q_vram.get('peak_torch_allocated_mb')} MiB",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 2. Single 4-bit NF4 Model Load for Syntax 6/6 + Arm A + Arm B (Hybrid Thinking)
        # ------------------------------------------------------------------
        sess_cls = session_factory or HybridLocalModelSession
        print(
            f"\n[Step 0 / Single-Load Session] Loading {model_name} once (4-bit NF4, bfloat16, StaticCache)...",
            flush=True,
        )
        with sess_cls(model_name, quantize_4bit=True) as session:
            # Item (a-2): General Syntax 6/6 (`enable_thinking=False`, `max_new_tokens=512`)
            print("\n[Step 0 / Item (a-2)] General Python Syntax 6/6 (enable_thinking=False, max_new=512)...", flush=True)
            syntax6_res = _eval_syntax_6_non_thinking(
                session=session,
                executor=executor,
                batch_size=int(batch_size),
                seed=int(seed) + 21,
            )
            s_vram = syntax6_res.get("vram_mb") or {}
            vram_records.append(
                {
                    "label": "step0_r2e_syntax6",
                    "peak_torch_allocated_mb": float(s_vram.get("peak_torch_allocated_mb", 0.0)),
                    "peak_nvidia_smi_mb": float(s_vram.get("peak_nvidia_smi_mb", base_vram_mb)),
                    "elapsed_sec": float(syntax6_res.get("elapsed_sec") or 0.0),
                }
            )
            print(
                f"    -> Syntax 6/6 DONE ({syntax6_res['elapsed_sec']}s | tok/s={syntax6_res['tokens_per_sec']} | "
                f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~7-12m) | "
                f"passed={syntax6_res['passed_count']}/{syntax6_res['total_count']}",
                flush=True,
            )

            def _make_hybrid_gen_fn(label_prefix: str):
                call_n = [0]

                def _gen(prompts: list[str], temps: list[float], call_seed: int, is_probe_turn: bool) -> dict[str, Any]:
                    call_n[0] += 1
                    if is_probe_turn:
                        # Turn 1–2: Fast non-thinking OS-isolated REPL probes (enable_thinking=False, 512 tok)
                        rep = session.generate(
                            prompts,
                            temperatures=temps,
                            max_new_tokens=int(probe_max_new_tokens),
                            batch_size=int(batch_size),
                            seed=int(call_seed),
                            system_prompt=INSTRUCT_REPL_PROBE_SYSTEM_PROMPT,
                            stop_on_closed_fence=False,
                            stop_on_any_closed_fence=True,
                            require_after_think=False,
                            max_thinking_tokens=None,
                            enable_thinking=False,
                        )
                    else:
                        # Arm A & Arm B Turn 3: Natural long-horizon thinking (enable_thinking=True, 4096 tok, NO forced budget cutoff)
                        rep = session.generate(
                            prompts,
                            temperatures=temps,
                            max_new_tokens=int(solve_max_new_tokens),
                            batch_size=int(batch_size),
                            seed=int(call_seed),
                            system_prompt=THINKING_SOLVER_SYSTEM_PROMPT,
                            stop_on_closed_fence=True,
                            stop_on_any_closed_fence=False,
                            require_after_think=True,
                            max_thinking_tokens=None,
                            enable_thinking=True,
                        )
                    rv = rep.get("vram_mb") or {}
                    vram_records.append(
                        {
                            "label": f"{label_prefix}_{call_n[0]}",
                            "enable_thinking": (not is_probe_turn),
                            "peak_torch_allocated_mb": float(rv.get("peak_torch_allocated_mb", 0.0)),
                            "peak_nvidia_smi_mb": float(rv.get("peak_nvidia_smi_mb", base_vram_mb)),
                            "elapsed_sec": float(rep.get("elapsed_sec") or 0.0),
                        }
                    )
                    return rep

                return _gen

            # Item (b) Arm A: No REPL (`enable_thinking=True`, natural `max_new_tokens=4096`, `N=4`, `temp=0.6`)
            budget_a = BudgetContract(
                max_turns=1,
                max_new_tokens=int(solve_max_new_tokens),
                sandbox_timeout_sec=3.0,
                sandbox_max_memory_mb=512,
                enable_z3=True,
            )
            print(
                f"\n[Step 0 / Arm A] Running Arm A (No REPL, enable_thinking=True, tasks={len(eval_tasks)}, "
                f"N={num_samples}, natural max_new={solve_max_new_tokens}, AirGapGuard ON)...",
                flush=True,
            )
            arm_a_res = run_arm_a_no_repl(
                eval_tasks,
                generate_fn=_make_hybrid_gen_fn("step0_r2e_arm_a"),
                judge=judge_z3,
                executor=executor,
                concept_lib_code=concept_lib_code,
                num_samples=int(num_samples),
                temperature=float(temperature),
                seed=int(seed) + 100,
                budget=budget_a,
                non_poly_task_ids=NON_POLY_TRAIN_TASK_IDS,
                emitted_prompts_sink=emitted_prompts,
                use_thinking_format=True,
            )
            print(
                f"    -> Arm A DONE ({arm_a_res['elapsed_sec']}s | tok/s={arm_a_res['tokens_per_sec']} | "
                f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s | EstRem~4-7m) | "
                f"pass@1={arm_a_res['pass_at_1_count']}/{len(eval_tasks)} | "
                f"pass@N={arm_a_res['pass_at_4_count']}/{len(eval_tasks)} ({arm_a_res['solved_ids']}) | "
                f"non_poly={arm_a_res['non_poly_solved_count']} ({arm_a_res['non_poly_solved_ids']}) | "
                f"think_closed={arm_a_res['think_closed_rate']} | z3_sat={arm_a_res['z3_sat_candidate_count']} | "
                f"concept={arm_a_res['concept_used_solved_count']}",
                flush=True,
            )

            # Item (b) Arm B: 3-turn REPL (Turn 1-2 `enable_thinking=False` -> Turn 3 `enable_thinking=True`, 4096 tok)
            budget_b = BudgetContract(
                max_turns=3,
                max_new_tokens=int(solve_max_new_tokens),
                sandbox_timeout_sec=3.0,
                sandbox_max_memory_mb=512,
                enable_z3=True,
            )
            print(
                f"\n[Step 0 / Arm B] Running Arm B (3-turn REPL: T1-2 think=False {probe_max_new_tokens} tok -> "
                f"T3 think=True natural {solve_max_new_tokens} tok, N={num_samples}, AirGapGuard ON)...",
                flush=True,
            )
            arm_b_res = run_arm_b_with_repl(
                eval_tasks,
                generate_fn=_make_hybrid_gen_fn("step0_r2e_arm_b"),
                judge=judge_z3,
                executor=executor,
                concept_lib_code=concept_lib_code,
                num_samples=int(num_samples),
                temperature=float(temperature),
                turn1_temperature=float(turn1_temperature),
                turn2_temperature=float(turn2_temperature),
                max_turns=3,
                seed=int(seed) + 200,
                budget=budget_b,
                repl_timeout_sec=2.0,
                repl_max_memory_mb=256,
                non_poly_task_ids=NON_POLY_TRAIN_TASK_IDS,
                emitted_prompts_sink=emitted_prompts,
                use_thinking_format=False,
                final_turn_use_thinking_format=True,
            )
            print(
                f"    -> Arm B DONE ({arm_b_res['elapsed_sec']}s | tok/s={arm_b_res['tokens_per_sec']} | "
                f"TotalElapsed={round(time.perf_counter() - t_all, 1)}s) | "
                f"pass@1={arm_b_res['pass_at_1_count']}/{len(eval_tasks)} | "
                f"pass@N={arm_b_res['pass_at_4_count']}/{len(eval_tasks)} ({arm_b_res['solved_ids']}) | "
                f"non_poly={arm_b_res['non_poly_solved_count']} ({arm_b_res['non_poly_solved_ids']}) | "
                f"t3_think_closed={arm_b_res.get('turn3_think_closed_rate')} | "
                f"t1_probe={arm_b_res['turn1_effective_probe_rate']} | "
                f"t2_probe={arm_b_res['turn2_effective_probe_rate']} | "
                f"overall_probe={arm_b_res['overall_effective_probe_rate']} | "
                f"self_corr={arm_b_res['self_correction_success_count']} | "
                f"z3_sat={arm_b_res['z3_sat_candidate_count']} | concept={arm_b_res['concept_used_solved_count']}",
                flush=True,
            )

        airgap_audit = airgap_all.to_audit_dict()

    # ------------------------------------------------------------------
    # 3. Zero-Leak Audit, Step 0 Quantitative Gate & SHA-256 Manifest
    # ------------------------------------------------------------------
    leak_ok, leaks = verify_zero_eval_leak(emitted_prompts, list(math_split.holdout_tasks))
    eval_leak_zero = bool(leak_ok and len(leaks) == 0)
    peak_proc_mb = max((float(x["peak_torch_allocated_mb"]) for x in vram_records), default=0.0)
    peak_gpu_mb = max((float(x["peak_nvidia_smi_mb"]) for x in vram_records), default=base_vram_mb)
    ol_end = unload_all_ollama_models()

    step0_gate = evaluate_r2e_step0_gate(
        qlora_finite_loss=qlora_finite,
        qlora_nonzero_grad=qlora_nonzero_grad,
        lora_scale0_diff=float(ls0_info.get("max_logit_diff", -1.0)),
        ckpt_exact=bool(st_info.get("roundtrip_exact", False)),
        peak_proc_mb=peak_proc_mb,
        syntax_passed=int(syntax6_res["passed_count"]),
        holdout_touched=False,
        eval_leak_zero=eval_leak_zero,
        external_ai_calls_phase_b=int(airgap_audit["external_ai_calls_phase_b"]),
        z3_reverified_count=z3_reverified_cnt,
        arm_a_solved=int(arm_a_res["pass_at_4_count"]),
        arm_a_non_poly=int(arm_a_res["non_poly_solved_count"]),
        arm_a_think_closed_rate=float(arm_a_res["think_closed_rate"]),
        arm_b_solved=int(arm_b_res["pass_at_4_count"]),
        arm_b_non_poly=int(arm_b_res["non_poly_solved_count"]),
        arm_b_turn3_think_closed_rate=float(arm_b_res.get("turn3_think_closed_rate", 1.0)),
    )

    non_poly_breakdown = _build_non_poly_breakdown(arm_a_res, arm_b_res, NON_POLY_TRAIN_TASK_IDS)
    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_E_Step0_Colab_A100_AB_Seed{seed}",
        "rfc_version": "R2E_v1.0",
        "model_name": model_name,
        "quantize_4bit": True,
        "single_load_hybrid_thinking": True,
        "infer_batch_size": int(batch_size),
        "train_batch_size": 1,
        "num_samples": int(num_samples),
        "arm_b_max_turns": 3,
        "temperature": float(temperature),
        "turn1_temperature": float(turn1_temperature),
        "turn2_temperature": float(turn2_temperature),
        "token_budget": {
            "probe_enable_thinking": False,
            "probe_max_new_tokens": int(probe_max_new_tokens),
            "solve_enable_thinking": True,
            "solve_max_new_tokens": int(solve_max_new_tokens),
            "thinking_budget_forcing_disabled": True,
        },
        "offline_env_lock": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        },
        "seed": int(seed),
        "holdout_touched": False,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "runtime_env": env_meta,
        "arm_b_strictly_beats_arm_a": bool(step0_gate["arm_b_strictly_beats_arm_a"]),
        "turn1_effective_probe_rate": float(arm_b_res["turn1_effective_probe_rate"]),
        "turn2_effective_probe_rate": float(arm_b_res["turn2_effective_probe_rate"]),
        "overall_effective_probe_rate": float(arm_b_res["overall_effective_probe_rate"]),
        "self_correction_success_count": int(arm_b_res["self_correction_success_count"]),
        "probe_error_self_correction_count": int(arm_b_res["probe_error_self_correction_count"]),
        "arm_a_think_closed_rate": float(arm_a_res["think_closed_rate"]),
        "arm_b_turn3_think_closed_rate": float(arm_b_res.get("turn3_think_closed_rate", 1.0)),
        "arm_a_z3_sat_candidate_count": int(arm_a_res["z3_sat_candidate_count"]),
        "arm_b_z3_sat_candidate_count": int(arm_b_res["z3_sat_candidate_count"]),
        "non_poly_breakdown": non_poly_breakdown,
        "phase_a_reuse": {
            "reused_from": phase_a_res["reused_from"],
            "train_solved_count": phase_a_res["train_solved_count"],
            "kept_concepts": c_aud["kept_concepts"],
            "duplicate_count": c_aud["duplicate_count"],
            "train_regression_count": c_aud["train_regression_count"],
        },
        "item_a_qlora_smoke_and_syntax": {
            "qlora_4step_smoke": qlora_smoke_rep,
            "syntax_6": syntax6_res,
        },
        "item_b_train8_ab_comparison": {
            "non_poly_task_ids": list(NON_POLY_TRAIN_TASK_IDS),
            "arm_a_no_repl": arm_a_res,
            "arm_b_with_repl": arm_b_res,
        },
        "airgap_audit": airgap_audit,
        "eval_leak_audit": {
            "holdout_touched": False,
            "eval_leak_zero": eval_leak_zero,
            "eval_leaks": leaks,
            "prompts_audited": len(emitted_prompts),
        },
        "vram_hygiene": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "peak_process_torch_allocated_mb": peak_proc_mb,
            "peak_nvidia_smi_mb": peak_gpu_mb,
            "ollama_reachable_start": bool(ol_start.get("ollama_reachable", False)),
            "ollama_reachable_end": bool(ol_end.get("ollama_reachable", False)),
            "per_stage": vram_records,
        },
        "step0_gate": step0_gate,
    }

    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_path, manifest = write_sha256_manifest(p_out, report=report)
    report["sha256_manifest"] = manifest

    if drive_mirror_dir:
        d_dir = Path(drive_mirror_dir)
        d_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p_out, d_dir / p_out.name)
        shutil.copy2(manifest_path, d_dir / manifest_path.name)
        print(f"[Drive Mirror] Copied {p_out.name} & {manifest_path.name} -> {d_dir}", flush=True)

    print(
        f"\n[Step 0 Gate R2-E] VERDICT={step0_gate['verdict']} | Winner={step0_gate['winner_arm']} | "
        f"ArmB>ArmA={step0_gate['arm_b_strictly_beats_arm_a']} | "
        f"ArmA={arm_a_res['pass_at_4_count']}/{len(eval_tasks)} (non_poly={arm_a_res['non_poly_solved_count']}, think_closed={arm_a_res['think_closed_rate']}, z3_sat={arm_a_res['z3_sat_candidate_count']}) | "
        f"ArmB={arm_b_res['pass_at_4_count']}/{len(eval_tasks)} (non_poly={arm_b_res['non_poly_solved_count']}, t3_think_closed={arm_b_res.get('turn3_think_closed_rate')}, overall_probe={arm_b_res['overall_effective_probe_rate']}, self_corr={arm_b_res['self_correction_success_count']}, z3_sat={arm_b_res['z3_sat_candidate_count']}) | "
        f"Syn={syntax6_res['passed_count']}/6 | PeakProc={peak_proc_mb} MiB | "
        f"SHA256={manifest['output_sha256_12']} | Elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    print(
        "STOPPING AT STEP 0 COMPLETION (holdout_touched=False). Retrieve JSON locally and submit to independent audit.",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="NEURO-RSI Phase R2 Stage R2-E Step 0 Colab A100 Runner")
    ap.add_argument("--step0-only", action="store_true", default=True, help="Enforce Step 0 stop boundary (RFC_R2E §3.3)")
    ap.add_argument("--model", type=str, default=DEFAULT_R2E_MODEL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--turn1-temperature", type=float, default=0.2)
    ap.add_argument("--turn2-temperature", type=float, default=0.3)
    ap.add_argument("--probe-max-new-tokens", type=int, default=512)
    ap.add_argument("--solve-max-new-tokens", type=int, default=4096)
    ap.add_argument(
        "--reuse-phase-a-from",
        type=str,
        default="sandbox_outputs/rsi_r2b/stage_r2b_1_step1_profile_seed0.json",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="sandbox_outputs/rsi_r2e/stage_r2e_0_a100_ab_seed0.json",
    )
    ap.add_argument("--drive-mirror-dir", type=str, default=None)
    args = ap.parse_args()

    run_r2e_step0(
        model_name=args.model,
        seed=args.seed,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        temperature=args.temperature,
        turn1_temperature=args.turn1_temperature,
        turn2_temperature=args.turn2_temperature,
        probe_max_new_tokens=args.probe_max_new_tokens,
        solve_max_new_tokens=args.solve_max_new_tokens,
        reuse_phase_a_from=args.reuse_phase_a_from,
        out_path=args.out,
        drive_mirror_dir=args.drive_mirror_dir,
        step0_only=bool(args.step0_only),
    )


if __name__ == "__main__":
    main()
