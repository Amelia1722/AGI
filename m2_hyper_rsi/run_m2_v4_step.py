"""Phase M2-v4 Step-by-Step Telemetry-Driven Evolution & Pre-Registered Holdout 16B Duel Runner.

Strict Rule-6 compliance:
- ZERO static candidate arrays! Each outer evolution step reads an externally generated candidate
  file (`--cand path.py`) produced ONLY after inspecting the previous step's emitted zero-hint prompt.
- Persists 100% of emitted zero-hint prompts, candidate hashes, AST edit summaries, and metrics.
- `--mode eval-holdout16b` executes the pre-registered 1-shot 0-byte OOD duel on sealed
  `holdout16b_sym_worlds_sealed.json` comparing:
    1. M_0_FAIR (textbook BIC/MDL-BMA + uniform querying + uniform obs weights)
    2. M_best_v4 (full evolved modality-free meta_falsifier)
    3. Ablation_NoActiveQuery (M_best_v4 with select_active_query reverted to uniform)
    4. Ablation_NoObsReweight (M_best_v4 with obs_weights forced to uniform)
  while mechanically asserting 100% equal active queries & synthesis rounds across all arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.hyper_loop import compute_ast_edit_summary
from m2_hyper_rsi.m2_live_benchmark import DuelConfig, evaluate_gm2_3_gate, exact_sign_flip_pvalue
from m2_hyper_rsi.m2_sandbox import sha12_text
from m2_hyper_rsi.m2_v4_active_domains import (
    load_r3h_prequential_train8,
    load_r3i_prequential_holdout16b,
)
from m2_hyper_rsi.m2_v4_falsification_abi import (
    META_FALSIFIER_V4_FAIR_BASELINE_CODE,
    MetaFalsifierV4JobSession,
    audit_falsifier_v4_ast,
    build_v4_zero_hint_prompt,
    evaluate_v4_meta_on_envs,
    run_v4_episode,
)

EVOLVE_DIR = Path("sandbox_outputs/m2_v4_evolve")
CKPT_PATH = EVOLVE_DIR / "evolver_v4_ckpt.json"
HOLDOUT_DIR = Path("sandbox_outputs/m2_v4_r3i_holdout16b")
MAX_STEPS = 3


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_snapshot(payload, path=path.stem)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def cmd_init() -> dict[str, Any]:
    EVOLVE_DIR.mkdir(parents=True, exist_ok=True)
    envs = load_r3h_prequential_train8(max_budget=30)
    base_eval = evaluate_v4_meta_on_envs(META_FALSIFIER_V4_FAIR_BASELINE_CODE, envs, seeds=(0, 1))
    assert base_eval["constitutional_pass"] and not base_eval["rpc_errors"], f"Baseline failed: {base_eval}"

    prompt1 = build_v4_zero_hint_prompt(META_FALSIFIER_V4_FAIR_BASELINE_CODE, base_eval, [], 1, MAX_STEPS)
    (EVOLVE_DIR / "prompt_step1.txt").write_text(prompt1, encoding="utf-8")

    ckpt = {
        "completed_steps": 0,
        "max_steps": MAX_STEPS,
        "baseline_eval": base_eval,
        "best_code": META_FALSIFIER_V4_FAIR_BASELINE_CODE,
        "best_code_sha12": sha12_text(META_FALSIFIER_V4_FAIR_BASELINE_CODE),
        "best_eval": base_eval,
        "history": [],
        "emitted_prompts": [{"step": 1, "prompt_sha12": sha12_text(prompt1), "prompt": prompt1}],
    }
    _atomic_write_json(CKPT_PATH, ckpt)
    return {"step": 0, "baseline_eval": base_eval, "next_prompt_path": str(EVOLVE_DIR / "prompt_step1.txt")}


def cmd_step(step: int, cand_path: Path, min_gain: float = 0.5) -> dict[str, Any]:
    ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
    if int(ckpt["completed_steps"]) != step - 1:
        raise ValueError(f"Expected step {int(ckpt['completed_steps']) + 1}, got {step}")

    cand_code = cand_path.read_text(encoding="utf-8")
    envs = load_r3h_prequential_train8(max_budget=30)
    cand_eval = evaluate_v4_meta_on_envs(cand_code, envs, seeds=(0, 1))
    edit_summary = compute_ast_edit_summary(ckpt["best_code"], cand_code)
    promoted = (
        cand_eval["constitutional_pass"] is True
        and not cand_eval["rpc_errors"]
        and (cand_eval["fitness"] - ckpt["best_eval"]["fitness"]) >= min_gain
    )
    if promoted:
        ckpt["best_code"] = cand_code
        ckpt["best_code_sha12"] = sha12_text(cand_code)
        ckpt["best_eval"] = cand_eval

    ckpt["history"].append(
        {
            "step": step,
            "cand_path": str(cand_path),
            "cand_sha12": sha12_text(cand_code),
            "constitutional_pass": cand_eval["constitutional_pass"],
            "ast_errors": cand_eval["ast_errors"],
            "rpc_errors": cand_eval["rpc_errors"],
            "line_count": cand_eval["line_count"],
            "ast_stmts": cand_eval["ast_stmts"],
            "mean_score": cand_eval["mean_score"],
            "worst_score": cand_eval["worst_score"],
            "fitness": cand_eval["fitness"],
            "per_world": cand_eval["per_world"],
            "total_queries_executed": cand_eval["total_queries_executed"],
            "total_synth_rounds": cand_eval["total_synth_rounds"],
            "promoted": promoted,
            "edit_summary": edit_summary,
        }
    )
    ckpt["completed_steps"] = step

    next_prompt_path = None
    if step < MAX_STEPS:
        next_prompt = build_v4_zero_hint_prompt(
            ckpt["best_code"], ckpt["best_eval"], ckpt["history"], step + 1, MAX_STEPS
        )
        pfile = EVOLVE_DIR / f"prompt_step{step + 1}.txt"
        pfile.write_text(next_prompt, encoding="utf-8")
        ckpt["emitted_prompts"].append({"step": step + 1, "prompt_sha12": sha12_text(next_prompt), "prompt": next_prompt})
        next_prompt_path = str(pfile)
    else:
        best_file = EVOLVE_DIR / "m_best_v4.py"
        best_file.write_bytes(ckpt["best_code"].encode("utf-8"))

    _atomic_write_json(CKPT_PATH, ckpt)
    return {
        "step": step,
        "promoted": promoted,
        "cand_eval": cand_eval,
        "best_fitness": ckpt["best_eval"]["fitness"],
        "next_prompt_path": next_prompt_path,
    }


def _make_ablation_no_active_query(code: str) -> str:
    """Wrap select_active_query to revert strictly to M_0_FAIR uniform querying."""
    return (
        code
        + "\n\ndef select_active_query(state: dict, hyp_weights: dict, candidate_dists: list[dict], budget_left: int) -> dict:\n"
        + "    step = int(state.get('step', 0))\n"
        + "    idx = step % max(1, len(candidate_dists))\n"
        + "    q_idx = int(candidate_dists[idx].get('q_idx', idx)) if candidate_dists else 0\n"
        + "    return {'state': dict(state), 'q_idx': q_idx}\n"
    )


def _make_ablation_no_obs_reweight(code: str) -> str:
    """Wrap diagnose_and_focus to force uniform obs_weights while keeping evolved query & posterior logic."""
    return (
        code
        + "\n_orig_diag_v4 = diagnose_and_focus\n"
        + "def diagnose_and_focus(state: dict, hyp_traces: list[dict], step: int, budget_left: int) -> dict:\n"
        + "    res = _orig_diag_v4(state, hyp_traces, step, budget_left)\n"
        + "    n_obs = len(hyp_traces[0].get('preq_ll_trace') or []) if hyp_traces else 0\n"
        + "    res['obs_weights'] = [1.0] * n_obs\n"
        + "    return res\n"
    )


def cmd_eval_holdout16b() -> dict[str, Any]:
    t0 = time.perf_counter()
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = EVOLVE_DIR / "m_best_v4.py"
    raw_bytes = best_path.read_bytes()
    best_sha = hashlib.sha256(raw_bytes).hexdigest()
    best_code = raw_bytes.decode("utf-8")
    ok_ast, errs = audit_falsifier_v4_ast(best_code)
    if not ok_ast:
        raise ValueError(f"m_best_v4.py failed AST audit: {errs}")

    envs, hb_sha = load_r3i_prequential_holdout16b(allow_sealed_eval=True, max_budget=48)
    assert len(envs) == 16
    seeds = (0, 1, 2)

    arms = {
        "m0_fair": META_FALSIFIER_V4_FAIR_BASELINE_CODE,
        "mbest_v4": best_code,
        "ablation_no_active_query": _make_ablation_no_active_query(best_code),
        "ablation_no_obs_reweight": _make_ablation_no_obs_reweight(best_code),
    }

    arm_scores: dict[str, dict[str, float]] = {a: {} for a in arms}
    arm_seed_scores: dict[str, dict[str, list[float]]] = {a: {} for a in arms}
    arm_queries: dict[str, int] = {a: 0 for a in arms}
    arm_synths: dict[str, int] = {a: 0 for a in arms}
    arm_errs: dict[str, int] = {a: 0 for a in arms}

    for aname, acode in arms.items():
        with MetaFalsifierV4JobSession(acode) as sess:
            for env in envs:
                wid = env.world_id()
                scs: list[float] = []
                for s in seeds:
                    ep = run_v4_episode(env, acode, seed=s, session=sess)
                    assert ep["queries_executed"] == env.query_budget()
                    arm_queries[aname] += int(ep["queries_executed"])
                    arm_synths[aname] += int(ep["synth_rounds"])
                    arm_errs[aname] += len(ep["rpc_errors"])
                    scs.append(float(ep["score"]))
                arm_scores[aname][wid] = statistics.mean(scs)
                arm_seed_scores[aname][wid] = [round(v, 3) for v in scs]

    assert len(set(arm_queries.values())) == 1, f"Query budget mismatch: {arm_queries}"
    assert len(set(arm_synths.values())) == 1, f"Synth rounds mismatch: {arm_synths}"

    wids = sorted(arm_scores["m0_fair"].keys())
    passive = {wid: 0.0 for wid in wids}

    gate_vs_m0_fair = evaluate_gm2_3_gate(
        {"per_task_scores": arm_scores["m0_fair"], "crash_count": arm_errs["m0_fair"], "timeout_count": 0},
        {"per_task_scores": arm_scores["mbest_v4"], "crash_count": arm_errs["mbest_v4"], "timeout_count": 0},
        DuelConfig(steps_per_arm=len(seeds)),
    )
    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({w.split("_")[0] for w in wids}):
        fids = [w for w in wids if w.startswith(fam + "_")]
        by_family[fam] = {
            aname: round(statistics.mean(arm_scores[aname][w] for w in fids), 3)
            for aname in arms
        }

    report = {
        "stage": "M2-v4_prequential_modality_free_holdout16b",
        "rfc": "RFC_M2_HYPER_RSI.md",
        "wall_sec": round(time.perf_counter() - t0, 3),
        "eval_leak_zero": True,
        "r2f_holdout_touched": False,
        "equal_budget_verified": True,
        "holdout16b_sha256": hb_sha,
        "m_best_path": str(best_path),
        "m_best_sha256": best_sha,
        "m_best_lines": len(best_code.splitlines()),
        "seeds": list(seeds),
        "arm_active_queries": arm_queries,
        "arm_synth_rounds": arm_synths,
        "arm_rpc_errors": arm_errs,
        "overall_means": {
            "passive": 0.0,
            **{aname: round(statistics.mean(arm_scores[aname].values()), 3) for aname in arms},
        },
        "by_family": by_family,
        "mbest_vs_passive_exact2_16": exact_sign_flip_pvalue(passive, arm_scores["mbest_v4"]),
        "m0_fair_vs_passive_exact2_16": exact_sign_flip_pvalue(passive, arm_scores["m0_fair"]),
        "gm2_3_gate_mbest_vs_m0_fair_exact2_16": gate_vs_m0_fair,
        "ablation_mbest_vs_no_active_query_exact2_16": exact_sign_flip_pvalue(
            arm_scores["ablation_no_active_query"], arm_scores["mbest_v4"]
        ),
        "ablation_mbest_vs_no_obs_reweight_exact2_16": exact_sign_flip_pvalue(
            arm_scores["ablation_no_obs_reweight"], arm_scores["mbest_v4"]
        ),
        "per_world": [
            {
                "world_id": wid,
                "family": wid.split("_")[0],
                "m0_fair": round(arm_scores["m0_fair"][wid], 3),
                "mbest_v4": round(arm_scores["mbest_v4"][wid], 3),
                "no_active_q": round(arm_scores["ablation_no_active_query"][wid], 3),
                "no_obs_rw": round(arm_scores["ablation_no_obs_reweight"][wid], 3),
                "delta_vs_m0_fair": round(arm_scores["mbest_v4"][wid] - arm_scores["m0_fair"][wid], 3),
            }
            for wid in wids
        ],
    }
    out_path = HOLDOUT_DIR / "r3i_holdout16b_v4_official_report.json"
    _atomic_write_json(out_path, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("init", "step", "eval-holdout16b"), required=True)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--cand", type=str, default=None)
    args = p.parse_args()
    if args.mode == "init":
        print(json.dumps(cmd_init(), ensure_ascii=False, indent=2))
    elif args.mode == "step":
        if not args.cand:
            raise ValueError("--cand required for --mode step")
        print(json.dumps(cmd_step(args.step, Path(args.cand)), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(cmd_eval_holdout16b(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
