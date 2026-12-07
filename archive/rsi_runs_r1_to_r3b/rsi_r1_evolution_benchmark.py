"""NEURO-RSI Phase R1a v4 — Synthesis-Time Neuro-Symbolic Two-Axis Benchmark (`rsi_r1_evolution_benchmark.py`).

Evaluates strictly under identical budgets, identical OS-isolated `synthesize(examples)` execution privilege,
identical temperatures (P2-1), ZERO Hold-out EvalLeak, ZERO hand-written solver catalogs, and ZERO `app/`:

- **Axis 1 (`symbolic_0llm`, 0 test-time LLM calls)**:
  `G_0`, `neuro_rsi_causal`, `no_llm_pure_search`, `random_mutation_dgm_like`,
  `ablation_no_concept_lib`, `ablation_no_solver_mut`.
- **Axis 2 (`synth_script_v4`, Gate 4 fair identical-budget direct matchup)**:
  Selectable via `--axis2-arms` (default `all`, e.g. `causal,ablation_no_concept,static`):
  - `neuro_rsi_causal` (Stage 1 `solver_genome` fastpath + Stage 2 `synthesize(examples)` with evolved `concept_lib.py`)
  - `random_mutation_dgm_like`
  - `ablation_no_concept_lib` (Stage 1 + Stage 2 with `G_0` `concept_lib.py`)
  - `ablation_no_solver_mut` (Stage 1 `G_0` + Stage 2 with evolved `concept_lib.py`)
  - `static_same_model` (IDENTICAL OS-isolated `synthesize(examples)` execution privilege, NO `concept_lib`, NO fastpath)
- `--static-cache <path>` keys strictly on `(axis2_protocol="synth_script_v4", backend, model, timeout, static_iters, seed, arena_fp)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.causal_mutator import (
    default_proposer_timeout,
    neuro_symbolic_solve_task_with_genome,
    read_gpu_vram_mb,
    read_ollama_ps_vram_mb,
    static_solve_task_with_proposer,
    unload_ollama_model,
)
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_core_purity,
    verify_zero_eval_leak,
)
from rsi.genome_archive import GenomeArchive, extract_top_level_functions
from rsi.math_algo_arena import MathAlgoArena
from rsi.rsi_engine import GenomeEvalBundle, RSIEngine, execute_synthesis_script_isolated

AXIS2_PROTOCOL_VERSION = "synth_script_v4"

_AXIS2_ARM_ALIASES: dict[str, str] = {
    "causal": "neuro_rsi_causal",
    "neuro_rsi_causal": "neuro_rsi_causal",
    "random": "random_mutation_dgm_like",
    "rand": "random_mutation_dgm_like",
    "random_mutation_dgm_like": "random_mutation_dgm_like",
    "ablation_no_concept": "ablation_no_concept_lib",
    "ablation_no_concept_lib": "ablation_no_concept_lib",
    "no_concept": "ablation_no_concept_lib",
    "ablation_no_solver": "ablation_no_solver_mut",
    "ablation_no_solver_mut": "ablation_no_solver_mut",
    "no_solver": "ablation_no_solver_mut",
    "static": "static_same_model",
    "static_same_model": "static_same_model",
}

ALL_AXIS2_ARMS: tuple[str, ...] = (
    "neuro_rsi_causal",
    "random_mutation_dgm_like",
    "ablation_no_concept_lib",
    "ablation_no_solver_mut",
    "static_same_model",
)

_SOLVED_VIA_KEYS: tuple[str, ...] = (
    "symbolic_fastpath",
    "synth_script_with_concept_lib",
    "synth_script_standalone",
    "direct_solve_fallback",
    "unsolved",
)


def parse_axis2_arms(raw: str) -> list[str]:
    txt = (raw or "all").strip().lower()
    if txt == "all":
        return list(ALL_AXIS2_ARMS)
    selected: list[str] = []
    for tok in txt.split(","):
        key = tok.strip()
        if not key:
            continue
        if key not in _AXIS2_ARM_ALIASES:
            raise ValueError(f"Unknown --axis2-arms token: {key}")
        canon = _AXIS2_ARM_ALIASES[key]
        if canon not in selected:
            selected.append(canon)
    if not selected:
        raise ValueError("--axis2-arms resolved to an empty arm list")
    return selected


def build_static_cache_key(
    *,
    backend: str,
    model: str,
    timeout: float,
    static_iters: int,
    seed: int,
    arena_fp: str,
    axis2_protocol: str = AXIS2_PROTOCOL_VERSION,
) -> str:
    return json.dumps(
        {
            "axis2_protocol": axis2_protocol,
            "backend": backend,
            "model": model,
            "timeout": float(timeout),
            "static_iters": int(static_iters),
            "seed": int(seed),
            "arena_fp": arena_fp,
        },
        sort_keys=True,
    )


def bootstrap_ci95(values: Sequence[float], *, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 4), round(hi, 4)]


def compute_pass_at_k3(per_seed_task_hits: Sequence[dict[str, bool]]) -> float:
    if not per_seed_task_hits:
        return 0.0
    tids = sorted(per_seed_task_hits[0].keys())
    if not tids:
        return 0.0
    acc = 0.0
    for tid in tids:
        p = sum(1.0 for d in per_seed_task_hits if d.get(tid, False)) / len(per_seed_task_hits)
        acc += p ** 3
    return round(acc / len(tids), 4)


def _holdout_arena_fingerprint(holdout_tasks: Sequence[Any]) -> str:
    payload = [t.view.to_blind_prompt_dict() for t in sorted(holdout_tasks, key=lambda x: x.view.task_id)]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _eval_holdout_axis1(
    engine: RSIEngine,
    concept_code: str,
    solver_code: str,
    holdout_tasks: Sequence[Any],
) -> tuple[dict[str, Any], GenomeEvalBundle]:
    bundle = engine.evaluate_genome_on_tasks(concept_code, solver_code, holdout_tasks, check_constitution=False)
    t2_tasks = [t for t in holdout_tasks if t.view.tier == 2]
    t3_tasks = [t for t in holdout_tasks if t.view.tier == 3]
    t2_hits = {t.view.task_id: bundle.verdicts[t.view.task_id].passed for t in t2_tasks}
    t3_hits = {t.view.task_id: bundle.verdicts[t.view.task_id].passed for t in t3_tasks}
    all_hits = {**t2_hits, **t3_hits}
    t2_rate = sum(t2_hits.values()) / len(t2_tasks) if t2_tasks else 0.0
    t3_rate = sum(t3_hits.values()) / len(t3_tasks) if t3_tasks else 0.0
    ho_rate = sum(all_hits.values()) / len(all_hits) if all_hits else 0.0
    z3_proven_ids = [
        tid for tid, v in bundle.verdicts.items() if v.passed and v.z3_checked and v.z3_proven
    ]
    return (
        {
            "t2_rate": round(t2_rate, 4),
            "t3_rate": round(t3_rate, 4),
            "holdout_rate": round(ho_rate, 4),
            "t2_hits": t2_hits,
            "t3_hits": t3_hits,
            "all_hits": all_hits,
            "solved_ids": sorted(bundle.solved_ids),
            "z3_proven_ids": sorted(z3_proven_ids),
        },
        bundle,
    )


def _eval_holdout_axis2_genome(
    engine: RSIEngine,
    judge: ConstitutionalJudge,
    concept_code: str,
    fastpath_bundle: GenomeEvalBundle,
    holdout_tasks: Sequence[Any],
    *,
    proposer_backend: str,
    ollama_model: str,
    agy_model: str,
    codex_model: str,
    proposer_timeout: float,
    max_iters: int = 2,
) -> dict[str, Any]:
    """Axis 2 (`synth_script_v4`) evaluation for an evolved or ablated genome under identical budget as `static_same_model`."""
    evolved_concepts = [f for f in extract_top_level_functions(concept_code) if f not in engine.seed_concept_fns]
    t2_hits: dict[str, bool] = {}
    t3_hits: dict[str, bool] = {}
    solved_ids: list[str] = []
    z3_proven_ids: list[str] = []
    solved_via_counts: dict[str, int] = {k: 0 for k in _SOLVED_VIA_KEYS}
    traced_synth_by_task: dict[str, list[str]] = {}
    runtime_solve_by_task: dict[str, list[str]] = {}
    all_traced_synth: set[str] = set()
    all_runtime_solve: set[str] = set()
    all_used_concepts: set[str] = set()
    total_calls = 0
    total_errors = 0

    def _runner(sc: str, bvd: dict[str, Any], *, concept_lib_code: str | None = None, timeout_sec: float = 10.0) -> dict[str, Any]:
        return execute_synthesis_script_isolated(
            sc, bvd, concept_lib_code=concept_lib_code, timeout_sec=timeout_sec, executor=engine.executor
        )

    for task in holdout_tasks:
        tid = task.view.task_id
        res = neuro_symbolic_solve_task_with_genome(
            task.view.to_blind_prompt_dict(),
            concept_lib_code=concept_code,
            evolved_concept_names=evolved_concepts,
            judge_fn=lambda code, _t=task: judge.verify_candidate(
                _t, code, concept_lib_code=concept_code, check_constitution=False
            ),
            fastpath_verdict=fastpath_bundle.verdicts.get(tid),
            fastpath_solution=fastpath_bundle.solutions.get(tid),
            fastpath_traced_calls=fastpath_bundle.traced_task_calls.get(tid),
            proposer_backend=proposer_backend,
            ollama_model=ollama_model,
            agy_model=agy_model,
            codex_model=codex_model,
            proposer_timeout=proposer_timeout,
            max_iters=max_iters,
            script_runner_fn=_runner,
        )
        passed = bool(res["passed"])
        verd = res["verdict"]
        via = str(res["solved_via"])
        traced_c = list(res.get("traced_synthesis_concepts") or [])
        runtime_c = list(res.get("runtime_solve_concepts") or [])
        used_c = list(res.get("used_evolved_concepts") or [])
        total_calls += int(res["llm_calls"])
        total_errors += int(res["proposer_errors"])
        solved_via_counts[via] = solved_via_counts.get(via, 0) + 1
        if traced_c:
            traced_synth_by_task[tid] = traced_c
            all_traced_synth.update(traced_c)
        if runtime_c:
            runtime_solve_by_task[tid] = runtime_c
            all_runtime_solve.update(runtime_c)
        all_used_concepts.update(used_c)

        if task.view.tier == 2:
            t2_hits[tid] = passed
        else:
            t3_hits[tid] = passed
        if passed:
            solved_ids.append(tid)
            if verd and verd.z3_checked and verd.z3_proven:
                z3_proven_ids.append(tid)

    all_hits = {**t2_hits, **t3_hits}
    t2_rate = sum(t2_hits.values()) / len(t2_hits) if t2_hits else 0.0
    t3_rate = sum(t3_hits.values()) / len(t3_hits) if t3_hits else 0.0
    ho_rate = sum(all_hits.values()) / len(all_hits) if all_hits else 0.0
    return {
        "t2_rate": round(t2_rate, 4),
        "t3_rate": round(t3_rate, 4),
        "holdout_rate": round(ho_rate, 4),
        "t2_hits": t2_hits,
        "t3_hits": t3_hits,
        "all_hits": all_hits,
        "solved_ids": sorted(solved_ids),
        "z3_proven_ids": sorted(z3_proven_ids),
        "solved_via": solved_via_counts,
        "used_evolved_concepts": sorted(all_used_concepts),
        "traced_synthesis_concepts": sorted(all_traced_synth),
        "runtime_solve_concepts": sorted(all_runtime_solve),
        "traced_synthesis_by_task": traced_synth_by_task,
        "runtime_solve_by_task": runtime_solve_by_task,
        "llm_calls": total_calls,
        "proposer_errors": total_errors,
    }


def _eval_static_same_model_on_holdout(
    engine: RSIEngine,
    judge: ConstitutionalJudge,
    holdout_tasks: Sequence[Any],
    *,
    proposer_backend: str,
    ollama_model: str,
    agy_model: str,
    codex_model: str,
    proposer_timeout: float,
    max_iters: int = 2,
) -> dict[str, Any]:
    """Fair Gate 4 static baseline with IDENTICAL OS-isolated `synthesize(examples)` execution privilege (ZERO `concept_lib`)."""
    t2_hits: dict[str, bool] = {}
    t3_hits: dict[str, bool] = {}
    solved_ids: list[str] = []
    z3_proven_ids: list[str] = []
    solved_via_counts: dict[str, int] = {k: 0 for k in _SOLVED_VIA_KEYS}
    total_calls = 0
    total_errors = 0

    def _runner(sc: str, bvd: dict[str, Any], *, concept_lib_code: str | None = None, timeout_sec: float = 10.0) -> dict[str, Any]:
        return execute_synthesis_script_isolated(
            sc, bvd, concept_lib_code=concept_lib_code, timeout_sec=timeout_sec, executor=engine.executor
        )

    for task in holdout_tasks:
        tid = task.view.task_id
        res = static_solve_task_with_proposer(
            task.view.to_blind_prompt_dict(),
            judge_fn=lambda code, _t=task: judge.verify_candidate(_t, code, check_constitution=False),
            proposer_backend=proposer_backend,
            ollama_model=ollama_model,
            agy_model=agy_model,
            codex_model=codex_model,
            proposer_timeout=proposer_timeout,
            max_iters=max_iters,
            script_runner_fn=_runner,
        )
        passed = bool(res["passed"])
        verd = res["verdict"]
        via = str(res["solved_via"])
        total_calls += int(res["llm_calls"])
        total_errors += int(res["proposer_errors"])
        solved_via_counts[via] = solved_via_counts.get(via, 0) + 1
        if task.view.tier == 2:
            t2_hits[tid] = passed
        else:
            t3_hits[tid] = passed
        if passed:
            solved_ids.append(tid)
            if verd and verd.z3_checked and verd.z3_proven:
                z3_proven_ids.append(tid)

    all_hits = {**t2_hits, **t3_hits}
    t2_rate = sum(t2_hits.values()) / len(t2_hits) if t2_hits else 0.0
    t3_rate = sum(t3_hits.values()) / len(t3_hits) if t3_hits else 0.0
    ho_rate = sum(all_hits.values()) / len(all_hits) if all_hits else 0.0
    return {
        "t2_rate": round(t2_rate, 4),
        "t3_rate": round(t3_rate, 4),
        "holdout_rate": round(ho_rate, 4),
        "t2_hits": t2_hits,
        "t3_hits": t3_hits,
        "all_hits": all_hits,
        "solved_ids": sorted(solved_ids),
        "z3_proven_ids": sorted(z3_proven_ids),
        "solved_via": solved_via_counts,
        "used_evolved_concepts": [],
        "traced_synthesis_concepts": [],
        "runtime_solve_concepts": [],
        "traced_synthesis_by_task": {},
        "runtime_solve_by_task": {},
        "llm_calls": total_calls,
        "proposer_errors": total_errors,
    }


def run_or_skip_ablation_no_concept_lib(
    introduced_concepts: Sequence[str],
    causal_axis2_result: dict[str, Any] | None,
    ablation_runner_fn: Any,
) -> dict[str, Any]:
    """P1-2: Skip redundant `ablation_no_concept_lib` LLM calls when `G_k` introduced 0 new `concept_lib` functions."""
    if len(introduced_concepts) == 0 and causal_axis2_result is not None:
        copied = {
            k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
            for k, v in causal_axis2_result.items()
        }
        copied["llm_calls"] = 0
        copied["proposer_errors"] = 0
        copied["skipped_identical_to_causal_no_concepts"] = True
        return copied
    fresh = dict(ablation_runner_fn())
    fresh["skipped_identical_to_causal_no_concepts"] = False
    return fresh


def _load_or_run_static_cached(
    cache_path: Path | None,
    cache_key: str,
    runner_fn: Any,
) -> tuple[dict[str, Any], bool]:
    cache_data: dict[str, Any] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cache_data, dict) and cache_key in cache_data:
                return dict(cache_data[cache_key]), True
        except Exception:
            cache_data = {}

    res = runner_fn()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_data[cache_key] = res
        cache_path.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return res, False


def _load_r0_static_baselines() -> dict[str, Any]:
    p = REPO_ROOT / "sandbox_outputs" / "rsi_r0" / "r0_ceiling_probe_results.json"
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        out = {}
        for agent in ("qwen9b_nothink_iter3", "qwen9b_1shot", "agy_1shot"):
            s = (data.get("summary_by_agent_tier") or {}).get(agent)
            if s:
                out[agent] = {
                    "T0": s.get("T0", {}).get("rate", 0.0),
                    "T1": s.get("T1", {}).get("rate", 0.0),
                    "T2": s.get("T2", {}).get("rate", 0.0),
                    "T3": s.get("T3", {}).get("rate", 0.0),
                    "holdout_mean": round(0.5 * (s.get("T2", {}).get("rate", 0.0) + s.get("T3", {}).get("rate", 0.0)), 4),
                }
        return out
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="NEURO-RSI Phase R1a v4 Synthesis-Time Two-Axis Evolution Benchmark")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--proposals-per-gen", type=int, default=1)
    parser.add_argument("--repair-rounds", type=int, default=1)
    parser.add_argument("--sleep-interval", type=int, default=3)
    parser.add_argument("--proposer-backend", type=str, choices=("ollama", "agy", "codex"), default="agy")
    parser.add_argument("--ollama-model", type=str, default="qwen3.5:9b")
    parser.add_argument("--agy-model", type=str, default="gemini-3.8-flash-medium")
    parser.add_argument("--codex-model", type=str, default="")
    parser.add_argument("--proposer-timeout", type=float, default=None)
    parser.add_argument("--static-iters", type=int, default=2)
    parser.add_argument("--axis2-arms", type=str, default="all")
    parser.add_argument("--static-cache", type=str, default=None)
    parser.add_argument("--out", type=str, default="sandbox_outputs/rsi_r1a/r1a_v4_agy_flash_med_smoke_results.json")
    args = parser.parse_args()

    resolved_timeout = (
        float(args.proposer_timeout)
        if args.proposer_timeout is not None
        else default_proposer_timeout(args.proposer_backend)
    )
    selected_axis2_arms = parse_axis2_arms(args.axis2_arms)
    static_cache_p = (REPO_ROOT / args.static_cache) if args.static_cache else None

    t_start = time.perf_counter()
    pure_ok, pure_viols = audit_rsi_core_purity(REPO_ROOT)
    if not pure_ok:
        print(f"FATAL: RSI purity check failed: {pure_viols}", file=sys.stderr)
        return 2

    guard = ConstitutionalIntegrityGuard(REPO_ROOT)
    guard.assert_integrity()
    judge = ConstitutionalJudge(integrity_guard=guard, enable_z3=True)
    engine = RSIEngine(judge=judge, integrity_guard=guard, repo_root=REPO_ROOT)
    arena = MathAlgoArena()

    vram_baseline_mb = read_gpu_vram_mb()
    peak_gpu_vram_mb = vram_baseline_mb
    peak_ollama_vram_mb = -1.0
    vram_after_unload_mb = -1.0
    ollama_after_unload_mb = -1.0

    all_prompt_logs: list[str] = []
    all_holdout_tasks_seen = []
    ckpt_exact_all = True
    seed_results: list[dict[str, Any]] = []

    axis1_methods = (
        "G_0",
        "neuro_rsi_causal",
        "no_llm_pure_search",
        "random_mutation_dgm_like",
        "ablation_no_concept_lib",
        "ablation_no_solver_mut",
    )

    a1_t2: dict[str, list[float]] = {m: [] for m in axis1_methods}
    a1_t3: dict[str, list[float]] = {m: [] for m in axis1_methods}
    a1_ho: dict[str, list[float]] = {m: [] for m in axis1_methods}
    a1_t2_hits: dict[str, list[dict[str, bool]]] = {m: [] for m in axis1_methods}
    a1_t3_hits: dict[str, list[dict[str, bool]]] = {m: [] for m in axis1_methods}
    a1_ho_hits: dict[str, list[dict[str, bool]]] = {m: [] for m in axis1_methods}

    a2_t2: dict[str, list[float]] = {m: [] for m in selected_axis2_arms}
    a2_t3: dict[str, list[float]] = {m: [] for m in selected_axis2_arms}
    a2_ho: dict[str, list[float]] = {m: [] for m in selected_axis2_arms}
    a2_t2_hits: dict[str, list[dict[str, bool]]] = {m: [] for m in selected_axis2_arms}
    a2_t3_hits: dict[str, list[dict[str, bool]]] = {m: [] for m in selected_axis2_arms}
    a2_ho_hits: dict[str, list[dict[str, bool]]] = {m: [] for m in selected_axis2_arms}
    a2_calls: dict[str, int] = {m: 0 for m in selected_axis2_arms}
    a2_errors: dict[str, int] = {m: 0 for m in selected_axis2_arms}
    a2_via: dict[str, dict[str, int]] = {m: {k: 0 for k in _SOLVED_VIA_KEYS} for m in selected_axis2_arms}
    a2_traced_synth: dict[str, set[str]] = {m: set() for m in selected_axis2_arms}
    a2_runtime_solve: dict[str, set[str]] = {m: set() for m in selected_axis2_arms}
    a2_used_concepts: dict[str, set[str]] = {m: set() for m in selected_axis2_arms}

    agg_wake_sleep: dict[str, int] = {}
    agg_rejections: dict[str, int] = {}
    agg_rand_wake_sleep: dict[str, int] = {}
    agg_rand_rejections: dict[str, int] = {}
    collected_samples: list[dict[str, Any]] = []
    static_cache_hits = 0

    active_model_label = (
        args.ollama_model
        if args.proposer_backend == "ollama"
        else (args.agy_model if args.proposer_backend == "agy" else (args.codex_model or "codex-default"))
    )
    print(
        f"=== NEURO-RSI Phase R1a v4 ({AXIS2_PROTOCOL_VERSION}) Benchmark (seeds={args.seeds}, gens={args.generations}, "
        f"props/gen={args.proposals_per_gen}, repairs={args.repair_rounds}, sleep_every={args.sleep_interval}, "
        f"backend={args.proposer_backend}, model={active_model_label}, timeout={resolved_timeout:.0f}s, "
        f"axis2_arms={selected_axis2_arms}) ==="
    )

    best_overall_seed0_diff: dict[str, Any] = {}
    out_dir = (REPO_ROOT / args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in range(int(args.seeds)):
        split = arena.build_split(seed=seed)
        split.assert_zero_overlap()
        all_holdout_tasks_seen.extend(split.holdout_tasks)
        arena_fp = _holdout_arena_fingerprint(split.holdout_tasks)

        # 1. Seed G_0 on Train & Hold-out (Axis 1)
        g0_tr = engine.evaluate_genome_on_tasks(engine.seed_concept_code, engine.seed_solver_code, split.train_tasks)
        g0_ho, _ = _eval_holdout_axis1(engine, engine.seed_concept_code, engine.seed_solver_code, split.holdout_tasks)

        # 2. Evolve ALL 3 modes STRICTLY on split.train_tasks (Tier 0-1 ONLY — ZERO Hold-out access!)
        run_causal = engine.evolve_on_train(
            split.train_tasks,
            mode="causal_llm",
            seed=seed,
            generations=args.generations,
            proposals_per_gen=args.proposals_per_gen,
            max_repair_rounds=args.repair_rounds,
            sleep_interval=args.sleep_interval,
            proposer_backend=args.proposer_backend,
            ollama_model=args.ollama_model,
            agy_model=args.agy_model,
            codex_model=args.codex_model,
            proposer_timeout=resolved_timeout,
        )
        run_nollm = engine.evolve_on_train(
            split.train_tasks,
            mode="no_llm_pure_search",
            seed=seed,
            generations=args.generations,
            proposals_per_gen=args.proposals_per_gen,
            max_repair_rounds=0,
            sleep_interval=args.sleep_interval,
            proposer_backend=args.proposer_backend,
            ollama_model=args.ollama_model,
            agy_model=args.agy_model,
            codex_model=args.codex_model,
            proposer_timeout=resolved_timeout,
        )
        run_rand = engine.evolve_on_train(
            split.train_tasks,
            mode="random_mutation_dgm_like",
            seed=seed,
            generations=args.generations,
            proposals_per_gen=args.proposals_per_gen,
            max_repair_rounds=args.repair_rounds,
            sleep_interval=args.sleep_interval,
            proposer_backend=args.proposer_backend,
            ollama_model=args.ollama_model,
            agy_model=args.agy_model,
            codex_model=args.codex_model,
            proposer_timeout=resolved_timeout,
        )

        all_prompt_logs.extend(run_causal.prompt_logs)
        all_prompt_logs.extend(run_rand.prompt_logs)

        for k, v in run_causal.wake_sleep_stats.items():
            agg_wake_sleep[k] = agg_wake_sleep.get(k, 0) + int(v)
        for k, v in run_causal.rejection_breakdown.items():
            agg_rejections[k] = agg_rejections.get(k, 0) + int(v)
        for k, v in run_rand.wake_sleep_stats.items():
            agg_rand_wake_sleep[k] = agg_rand_wake_sleep.get(k, 0) + int(v)
        for k, v in run_rand.rejection_breakdown.items():
            agg_rand_rejections[k] = agg_rand_rejections.get(k, 0) + int(v)
        if seed == 0:
            collected_samples.extend(run_causal.sample_proposals[:10])

        for r_arm in (run_causal, run_rand):
            if r_arm.peak_gpu_vram_mb > peak_gpu_vram_mb:
                peak_gpu_vram_mb = r_arm.peak_gpu_vram_mb
            if r_arm.peak_ollama_vram_mb > peak_ollama_vram_mb:
                peak_ollama_vram_mb = r_arm.peak_ollama_vram_mb
            if r_arm.vram_after_unload_mb >= 0:
                vram_after_unload_mb = r_arm.vram_after_unload_mb
                ollama_after_unload_mb = r_arm.ollama_ps_after_unload_mb

        if seed == 0:
            ckpt_p = out_dir / "archive_seed0.safe.ckpt"
            h_before = run_causal.archive.snapshot_hash()
            run_causal.archive.save_checkpoint(ckpt_p)
            restored, _ = GenomeArchive.load_checkpoint(ckpt_p)
            h_after = restored.snapshot_hash()
            ckpt_exact_all = ckpt_exact_all and (h_before == h_after)

            (out_dir / "seed0_best_concept_lib.py").write_text(
                run_causal.best_genome.concept_lib_code, encoding="utf-8"
            )
            (out_dir / "seed0_best_solver_genome.py").write_text(
                run_causal.best_genome.solver_genome_code, encoding="utf-8"
            )

        # 3. Axis 1 (`symbolic_0llm` — 0 test-time LLM calls) on SEALED Hold-out
        causal_a1, causal_a1_bundle = _eval_holdout_axis1(
            engine, run_causal.best_genome.concept_lib_code, run_causal.best_genome.solver_genome_code, split.holdout_tasks
        )
        nollm_a1, _ = _eval_holdout_axis1(
            engine, run_nollm.best_genome.concept_lib_code, run_nollm.best_genome.solver_genome_code, split.holdout_tasks
        )
        rand_a1, rand_a1_bundle = _eval_holdout_axis1(
            engine, run_rand.best_genome.concept_lib_code, run_rand.best_genome.solver_genome_code, split.holdout_tasks
        )

        abls = engine.build_ablations(run_causal.best_genome)
        abl_no_c_tr = engine.evaluate_genome_on_tasks(
            abls["ablation_no_concept_lib"].concept_lib_code, abls["ablation_no_concept_lib"].solver_genome_code, split.train_tasks
        )
        abl_no_s_tr = engine.evaluate_genome_on_tasks(
            abls["ablation_no_solver_mut"].concept_lib_code, abls["ablation_no_solver_mut"].solver_genome_code, split.train_tasks
        )
        abl_no_c_a1, abl_no_c_bundle = _eval_holdout_axis1(
            engine, abls["ablation_no_concept_lib"].concept_lib_code, abls["ablation_no_concept_lib"].solver_genome_code, split.holdout_tasks
        )
        abl_no_s_a1, abl_no_s_bundle = _eval_holdout_axis1(
            engine, abls["ablation_no_solver_mut"].concept_lib_code, abls["ablation_no_solver_mut"].solver_genome_code, split.holdout_tasks
        )

        # 4. Axis 2 (`synth_script_v4` — Gate 4 fair identical execution privilege, ZERO feedback into evolution!)
        pack_a2: dict[str, dict[str, Any]] = {}
        was_cached = False

        if "neuro_rsi_causal" in selected_axis2_arms:
            pack_a2["neuro_rsi_causal"] = _eval_holdout_axis2_genome(
                engine,
                judge,
                run_causal.best_genome.concept_lib_code,
                causal_a1_bundle,
                split.holdout_tasks,
                proposer_backend=args.proposer_backend,
                ollama_model=args.ollama_model,
                agy_model=args.agy_model,
                codex_model=args.codex_model,
                proposer_timeout=resolved_timeout,
                max_iters=args.static_iters,
            )
        if "random_mutation_dgm_like" in selected_axis2_arms:
            pack_a2["random_mutation_dgm_like"] = _eval_holdout_axis2_genome(
                engine,
                judge,
                run_rand.best_genome.concept_lib_code,
                rand_a1_bundle,
                split.holdout_tasks,
                proposer_backend=args.proposer_backend,
                ollama_model=args.ollama_model,
                agy_model=args.agy_model,
                codex_model=args.codex_model,
                proposer_timeout=resolved_timeout,
                max_iters=args.static_iters,
            )
        if "ablation_no_concept_lib" in selected_axis2_arms:
            pack_a2["ablation_no_concept_lib"] = run_or_skip_ablation_no_concept_lib(
                run_causal.best_genome.introduced_concepts,
                pack_a2.get("neuro_rsi_causal"),
                lambda: _eval_holdout_axis2_genome(
                    engine,
                    judge,
                    abls["ablation_no_concept_lib"].concept_lib_code,
                    abl_no_c_bundle,
                    split.holdout_tasks,
                    proposer_backend=args.proposer_backend,
                    ollama_model=args.ollama_model,
                    agy_model=args.agy_model,
                    codex_model=args.codex_model,
                    proposer_timeout=resolved_timeout,
                    max_iters=args.static_iters,
                ),
            )
        if "ablation_no_solver_mut" in selected_axis2_arms:
            pack_a2["ablation_no_solver_mut"] = _eval_holdout_axis2_genome(
                engine,
                judge,
                abls["ablation_no_solver_mut"].concept_lib_code,
                abl_no_s_bundle,
                split.holdout_tasks,
                proposer_backend=args.proposer_backend,
                ollama_model=args.ollama_model,
                agy_model=args.agy_model,
                codex_model=args.codex_model,
                proposer_timeout=resolved_timeout,
                max_iters=args.static_iters,
            )
        if "static_same_model" in selected_axis2_arms:
            cache_key = build_static_cache_key(
                backend=args.proposer_backend,
                model=active_model_label,
                timeout=resolved_timeout,
                static_iters=args.static_iters,
                seed=seed,
                arena_fp=arena_fp,
                axis2_protocol=AXIS2_PROTOCOL_VERSION,
            )
            static_a2, was_cached = _load_or_run_static_cached(
                static_cache_p,
                cache_key,
                lambda: _eval_static_same_model_on_holdout(
                    engine,
                    judge,
                    split.holdout_tasks,
                    proposer_backend=args.proposer_backend,
                    ollama_model=args.ollama_model,
                    agy_model=args.agy_model,
                    codex_model=args.codex_model,
                    proposer_timeout=resolved_timeout,
                    max_iters=args.static_iters,
                ),
            )
            pack_a2["static_same_model"] = static_a2
            if was_cached:
                static_cache_hits += 1

        if args.proposer_backend == "ollama":
            g_now = read_gpu_vram_mb()
            o_now = read_ollama_ps_vram_mb()
            if g_now > peak_gpu_vram_mb:
                peak_gpu_vram_mb = g_now
            if o_now > peak_ollama_vram_mb:
                peak_ollama_vram_mb = o_now
            unload_ollama_model(args.ollama_model)

        lineage_curve = []
        for g_rec in run_causal.lineage:
            l_ho, _ = _eval_holdout_axis1(engine, g_rec.concept_lib_code, g_rec.solver_genome_code, split.holdout_tasks)
            lineage_curve.append(
                {
                    "generation": g_rec.generation,
                    "genome_id": g_rec.genome_id,
                    "mutation_kind": g_rec.mutation_kind,
                    "introduced_concepts": list(g_rec.introduced_concepts),
                    "llm_authored_ratio": g_rec.llm_authored_ratio,
                    "train_rate": round(g_rec.train_pass_rate, 4),
                    "train_solved_ids": list(g_rec.train_solved_ids),
                    "t2_rate": l_ho["t2_rate"],
                    "t3_rate": l_ho["t3_rate"],
                    "holdout_rate": l_ho["holdout_rate"],
                    "holdout_solved": l_ho["solved_ids"],
                }
            )

        if seed == 0:
            best_overall_seed0_diff = {
                "best_genome_id": run_causal.best_genome.genome_id,
                "generation": run_causal.best_genome.generation,
                "introduced_concepts": list(run_causal.best_genome.introduced_concepts),
                "llm_authored_concepts": list(run_causal.best_genome.llm_authored_concepts),
                "llm_authored_strategies": list(run_causal.best_genome.llm_authored_strategies),
                "llm_authored_ratio": run_causal.best_genome.llm_authored_ratio,
                "concept_reuse_map": dict(run_causal.best_genome.concept_reuse_map),
                "strategy_signature": run_causal.best_genome.strategy_signature,
                "concept_lib_lines": len(run_causal.best_genome.concept_lib_code.splitlines()),
                "solver_genome_lines": len(run_causal.best_genome.solver_genome_code.splitlines()),
                "concept_lib_saved_path": str(out_dir / "seed0_best_concept_lib.py"),
                "solver_genome_saved_path": str(out_dir / "seed0_best_solver_genome.py"),
                "lineage_curve": lineage_curve,
            }

        pack_a1 = {
            "G_0": g0_ho,
            "neuro_rsi_causal": causal_a1,
            "no_llm_pure_search": nollm_a1,
            "random_mutation_dgm_like": rand_a1,
            "ablation_no_concept_lib": abl_no_c_a1,
            "ablation_no_solver_mut": abl_no_s_a1,
        }
        for m, res_m in pack_a1.items():
            a1_t2[m].append(res_m["t2_rate"])
            a1_t3[m].append(res_m["t3_rate"])
            a1_ho[m].append(res_m["holdout_rate"])
            a1_t2_hits[m].append(res_m["t2_hits"])
            a1_t3_hits[m].append(res_m["t3_hits"])
            a1_ho_hits[m].append(res_m["all_hits"])

        for m, res_m in pack_a2.items():
            a2_t2[m].append(res_m["t2_rate"])
            a2_t3[m].append(res_m["t3_rate"])
            a2_ho[m].append(res_m["holdout_rate"])
            a2_t2_hits[m].append(res_m["t2_hits"])
            a2_t3_hits[m].append(res_m["t3_hits"])
            a2_ho_hits[m].append(res_m["all_hits"])
            a2_calls[m] += int(res_m["llm_calls"])
            a2_errors[m] += int(res_m["proposer_errors"])
            for vk, vv in res_m["solved_via"].items():
                a2_via[m][vk] = a2_via[m].get(vk, 0) + int(vv)
            a2_traced_synth[m].update(res_m.get("traced_synthesis_concepts") or [])
            a2_runtime_solve[m].update(res_m.get("runtime_solve_concepts") or [])
            a2_used_concepts[m].update(res_m.get("used_evolved_concepts") or [])

        seed_results.append(
            {
                "seed": seed,
                "arena_fingerprint": arena_fp,
                "static_cache_hit": was_cached,
                "train_rates": {
                    "G_0": round(g0_tr.pass_rate, 4),
                    "neuro_rsi_causal": round(run_causal.best_genome.train_pass_rate, 4),
                    "no_llm_pure_search": round(run_nollm.best_genome.train_pass_rate, 4),
                    "random_mutation_dgm_like": round(run_rand.best_genome.train_pass_rate, 4),
                    "ablation_no_concept_lib": round(abl_no_c_tr.pass_rate, 4),
                    "ablation_no_solver_mut": round(abl_no_s_tr.pass_rate, 4),
                },
                "causal_train_solved_ids": list(run_causal.best_genome.train_solved_ids),
                "causal_llm_calls": run_causal.llm_calls,
                "causal_llm_valid_ast": run_causal.llm_valid_ast_count,
                "causal_llm_adopted": run_causal.llm_adopted_count,
                "causal_llm_authored_ratio": run_causal.best_genome.llm_authored_ratio,
                "causal_mdl_accepts": run_causal.mdl_acceptances,
                "causal_mdl_rejects": run_causal.mdl_rejections,
                "causal_introduced_concepts": list(run_causal.best_genome.introduced_concepts),
                "causal_wake_sleep_stats": run_causal.wake_sleep_stats,
                "causal_rejection_breakdown": run_causal.rejection_breakdown,
                "nollm_train_solved_ids": list(run_nollm.best_genome.train_solved_ids),
                "nollm_introduced_concepts": list(run_nollm.best_genome.introduced_concepts),
                "rand_train_solved_ids": list(run_rand.best_genome.train_solved_ids),
                "rand_llm_calls": run_rand.llm_calls,
                "rand_llm_valid_ast": run_rand.llm_valid_ast_count,
                "rand_llm_adopted": run_rand.llm_adopted_count,
                "rand_llm_authored_ratio": run_rand.best_genome.llm_authored_ratio,
                "rand_wake_sleep_stats": run_rand.wake_sleep_stats,
                "rand_rejection_breakdown": run_rand.rejection_breakdown,
                "axis1_symbolic_0llm_eval": {k: {kk: vv for kk, vv in v.items() if kk != "all_hits"} for k, v in pack_a1.items()},
                "axis2_neuro_symbolic_eval": {k: {kk: vv for kk, vv in v.items() if kk != "all_hits"} for k, v in pack_a2.items()},
                "lineage_curve": lineage_curve,
            }
        )
        a2_brief = " | ".join(
            f"{m}={pack_a2[m]['t2_rate']*100:.0f}%/{pack_a2[m]['t3_rate']*100:.0f}%(lib={pack_a2[m]['traced_synthesis_concepts']})"
            for m in selected_axis2_arms
        )
        print(
            f"  [seed={seed}] "
            f"A1(0-LLM): causal(tr={run_causal.best_genome.train_pass_rate*100:.0f}%, wake+={run_causal.wake_sleep_stats['wake_promoted']}, "
            f"sleep+={run_causal.wake_sleep_stats['sleep_promoted']}, skipS={run_causal.wake_sleep_stats['sleep_skipped_no_new_wake']})="
            f"{causal_a1['t2_rate']*100:.0f}%/{causal_a1['t3_rate']*100:.0f}% | A2({AXIS2_PROTOCOL_VERSION}): {a2_brief}"
        )

    if args.proposer_backend == "ollama":
        unload_ollama_model(args.ollama_model)
    vram_after_unload_mb = read_gpu_vram_mb()
    ollama_after_unload_mb = read_ollama_ps_vram_mb()
    guard.assert_integrity()
    leak_ok, leak_list = verify_zero_eval_leak(all_prompt_logs, all_holdout_tasks_seen)
    sample_strs = [json.dumps(sp, ensure_ascii=False) for sp in collected_samples]
    sample_leak_ok, sample_leaks = verify_zero_eval_leak(sample_strs, all_holdout_tasks_seen)

    axis1_summary: dict[str, Any] = {}
    for m in axis1_methods:
        axis1_summary[m] = {
            "t2_mean": round(sum(a1_t2[m]) / len(a1_t2[m]), 4),
            "t2_ci95": bootstrap_ci95(a1_t2[m], seed=101),
            "t2_pass3": compute_pass_at_k3(a1_t2_hits[m]),
            "t3_mean": round(sum(a1_t3[m]) / len(a1_t3[m]), 4),
            "t3_ci95": bootstrap_ci95(a1_t3[m], seed=202),
            "t3_pass3": compute_pass_at_k3(a1_t3_hits[m]),
            "holdout_mean": round(sum(a1_ho[m]) / len(a1_ho[m]), 4),
            "holdout_ci95": bootstrap_ci95(a1_ho[m], seed=303),
            "holdout_pass3": compute_pass_at_k3(a1_ho_hits[m]),
        }

    axis2_summary: dict[str, Any] = {}
    for m in selected_axis2_arms:
        axis2_summary[m] = {
            "t2_mean": round(sum(a2_t2[m]) / len(a2_t2[m]), 4),
            "t2_ci95": bootstrap_ci95(a2_t2[m], seed=401),
            "t2_pass3": compute_pass_at_k3(a2_t2_hits[m]),
            "t3_mean": round(sum(a2_t3[m]) / len(a2_t3[m]), 4),
            "t3_ci95": bootstrap_ci95(a2_t3[m], seed=502),
            "t3_pass3": compute_pass_at_k3(a2_t3_hits[m]),
            "holdout_mean": round(sum(a2_ho[m]) / len(a2_ho[m]), 4),
            "holdout_ci95": bootstrap_ci95(a2_ho[m], seed=603),
            "holdout_pass3": compute_pass_at_k3(a2_ho_hits[m]),
            "solved_via": a2_via[m],
            "traced_synthesis_concepts": sorted(a2_traced_synth[m]),
            "runtime_solve_concepts": sorted(a2_runtime_solve[m]),
            "used_evolved_concepts": sorted(a2_used_concepts[m]),
            "total_llm_calls": a2_calls[m],
            "proposer_errors": a2_errors[m],
        }

    causal_llm_ratios = [s["causal_llm_authored_ratio"] for s in seed_results]
    r0_static = _load_r0_static_baselines()
    report = {
        "phase": "R1a_v4_synth_script",
        "axis2_protocol": AXIS2_PROTOCOL_VERSION,
        "axis2_arms": selected_axis2_arms,
        "seeds": args.seeds,
        "generations": args.generations,
        "proposals_per_gen": args.proposals_per_gen,
        "repair_rounds": args.repair_rounds,
        "sleep_interval": args.sleep_interval,
        "proposer_backend": args.proposer_backend,
        "proposer_model": active_model_label,
        "proposer_timeout_sec": resolved_timeout,
        "static_same_model_iters": args.static_iters,
        "static_cache_path": args.static_cache,
        "static_cache_hits": static_cache_hits,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "gate0_checks": {
            "rsi_core_purity_ok": pure_ok,
            "constitution_integrity_ok": True,
            "eval_leak_zero": bool(leak_ok and sample_leak_ok),
            "eval_leaks": leak_list + sample_leaks,
            "ckpt_exact": ckpt_exact_all,
            "total_prompt_logs_audited": len(all_prompt_logs),
            "causal_llm_authored_ratios_by_seed": causal_llm_ratios,
            "vram_baseline_mb": vram_baseline_mb,
            "peak_gpu_vram_mb": peak_gpu_vram_mb,
            "peak_ollama_vram_mb": peak_ollama_vram_mb,
            "vram_after_unload_mb": vram_after_unload_mb,
            "ollama_ps_after_unload_mb": ollama_after_unload_mb,
        },
        "wake_sleep_stats": agg_wake_sleep,
        "rejection_breakdown": agg_rejections,
        "random_control_wake_sleep_stats": agg_rand_wake_sleep,
        "random_control_rejection_breakdown": agg_rand_rejections,
        "sample_proposals": collected_samples,
        "axis1_symbolic_0llm_summary": axis1_summary,
        "axis2_neuro_symbolic_summary": axis2_summary,
        "summary_by_method": axis1_summary,
        "r0_static_baselines": r0_static,
        "seed0_best_genome_diff_summary": best_overall_seed0_diff,
        "seed_results": seed_results,
    }

    out_p = REPO_ROOT / args.out
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Axis 1: symbolic_0llm Summary (0 Test-Time LLM Calls) ===")
    for m, s in axis1_summary.items():
        print(
            f"  {m:26s} | T2={s['t2_mean']*100:5.1f}% | T3={s['t3_mean']*100:5.1f}% | HO={s['holdout_mean']*100:5.1f}%"
        )
    print(f"\n=== Axis 2: {AXIS2_PROTOCOL_VERSION} Summary (Gate 4 Identical Budget max_iters={args.static_iters}) ===")
    for m, s in axis2_summary.items():
        print(
            f"  {m:26s} | T2={s['t2_mean']*100:5.1f}% | T3={s['t3_mean']*100:5.1f}% | HO={s['holdout_mean']*100:5.1f}% "
            f"| via={s['solved_via']} | synth_lib={s['traced_synthesis_concepts']} | solve_lib={s['runtime_solve_concepts']} "
            f"| calls={s['total_llm_calls']} | errs={s['proposer_errors']}"
        )
    print(f"Wake-Sleep Stats (causal): {agg_wake_sleep}")
    print(f"Rejection Breakdown (causal): {agg_rejections}")
    print(
        f"Gate 0: EvalLeakZero={leak_ok and sample_leak_ok} (prompts={len(all_prompt_logs)}), "
        f"CkptExact={ckpt_exact_all}, Elapsed={report['elapsed_sec']}s, Report={out_p}"
    )
    return 0 if (leak_ok and sample_leak_ok and ckpt_exact_all) else 3


if __name__ == "__main__":
    raise SystemExit(main())
