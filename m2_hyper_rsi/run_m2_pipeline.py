"""Unified CLI entrypoint for Phase M2 (600-line M_best evolution + symmetric OOD duel).

Pure standard-library CLI supporting:
- `--mode evolve`: evolve a <=600-line meta_agent (M_best) with AST-MDL & multiscale eval.
- `--mode duel`: run a strictly symmetric M_0 vs M_best duel on a read-only OOD task suite.
- `--mode all`: run evolve followed by duel end-to-end.
- `--dry-run`: offline zero-API deterministic proposer for smoke verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_live_benchmark import (
    ALLOWED_GEMINI_MODEL,
    DuelConfig,
    make_agy_proposer,
    make_gemini_proposer,
    run_symmetric_duel,
)
from m2_hyper_rsi.m2_sandbox import META_V0_GREEDY_CODE
from m2_hyper_rsi.m3_partner_adapter import load_meta_agent_zero_byte
from m2_hyper_rsi.meta_evolver import MetaEvolverConfig, evolve_meta_agent
from m2_hyper_rsi.ood_benchmark_adapter import ProgramSynthesisOODAdapter

_DRY_RUN_EVOLVED_META = r'''"""Deterministic dry-run evolved meta_agent (<= 100 lines)."""


def diagnose(history, eval_report):
    bad_funcs = []
    worst_tasks = []
    for rec in history[-3:]:
        if not rec.get("promoted", False):
            es = rec.get("edit_summary") or {}
            for fn in es.get("changed_funcs") or []:
                if fn not in bad_funcs:
                    bad_funcs.append(fn)
            for tid, d in (rec.get("per_task_deltas") or {}).items():
                if float(d) < -5.0 and tid not in worst_tasks:
                    worst_tasks.append(tid)
    return {
        "mean_score": float(eval_report.get("mean_score", eval_report.get("score", 0.0))),
        "avoid_funcs": bad_funcs,
        "regressed_tasks": worst_tasks,
    }


def select_lineage(archive, history):
    stones = [a for a in archive if a.get("is_stepping_stone")]
    best = max(archive, key=lambda x: float((x.get("eval") or {}).get("mean_score", -1e9)))
    stone_ids = [s["id"] for s in stones[-2:]]
    if len(history) >= 2 and all(not h.get("promoted", False) for h in history[-2:]) and stones:
        return {"parent_id": stones[-1]["id"], "stepping_stone_ids": stone_ids}
    return {"parent_id": str(best.get("id", "")), "stepping_stone_ids": stone_ids}


def build_proposal_spec(parent_code, diag, stepping_stones, domain_contract, budget_state):
    avoid = ", ".join(diag.get("avoid_funcs") or [])
    reg = ", ".join(diag.get("regressed_tasks") or [])
    lines = [
        "Improve candidate code.",
        f"Contract: {domain_contract}",
        f"Step: {budget_state.get('step')} / {budget_state.get('max_steps')}",
    ]
    if avoid or reg:
        lines.append(f"MANDATORY PIVOT: avoid [{avoid}] regressed [{reg}].")
    lines.append(parent_code)
    return "\n".join(lines)


def decide_promotion(parent_eval, cand_eval, archive, budget_state):
    p_mean = float(parent_eval.get("mean_score", parent_eval.get("score", -1e9)))
    c_mean = float(cand_eval.get("mean_score", cand_eval.get("score", -1e9)))
    p_stmts = max(1, int(parent_eval.get("ast_stmts", 1)))
    c_stmts = int(cand_eval.get("ast_stmts", p_stmts))
    rel_growth = float(c_stmts - p_stmts) / float(p_stmts)
    delta = c_mean - p_mean
    if rel_growth > 0.8 and delta < 5.0:
        return {"promote": False, "archive_stone": False, "reason": "relative_bloat"}
    if delta >= 1.0:
        return {"promote": True, "archive_stone": False, "reason": "mean_gain_ok"}
    p_tasks = parent_eval.get("per_task_scores") or {}
    c_tasks = cand_eval.get("per_task_scores") or {}
    max_gain = max((float(c_tasks[k]) - float(p_tasks[k]) for k in p_tasks if k in c_tasks), default=0.0)
    if max_gain >= 10.0 and delta >= -2.0:
        return {"promote": False, "archive_stone": True, "reason": "specialist_stone"}
    return {"promote": False, "archive_stone": False, "reason": "insufficient_gain"}
'''


def _dry_run_meta_proposer(_prompt: str, _step: int) -> str:
    return f"```python\n{_DRY_RUN_EVOLVED_META}\n```"


def _dry_run_duel_proposer(prompt: str, _step: int) -> str:
    if "MANDATORY PIVOT" in prompt:
        return "```python\ndef solve(inp):\n    return inp + 2\n```"
    return "```python\ndef solve(inp):\n    return inp + 0\n```"


def _default_dry_run_tasks() -> list[dict[str, Any]]:
    return [
        {"id": f"dry_t{i}", "pairs": [{"input": i, "output": i + 2}, {"input": i + 5, "output": i + 7}]}
        for i in range(1, 9)
    ]


def run_cli(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Phase M2 cleanroom pipeline (evolve / duel / all)")
    parser.add_argument("--mode", choices=("evolve", "duel", "all"), required=True)
    parser.add_argument("--out-dir", required=True, help="Directory for checkpoints, M_best, and JSON reports")
    parser.add_argument("--evolve-steps", type=int, default=3)
    parser.add_argument("--duel-steps", type=int, default=4)
    parser.add_argument("--tasks-json", type=str, default=None, help="Read-only OOD tasks JSON path")
    parser.add_argument("--allow-sealed-eval", action="store_true", help="Explicitly unlock sealed/holdout JSON")
    parser.add_argument("--meta-path", type=str, default=None, help="Existing M_best .py path for --mode duel")
    parser.add_argument("--backend", choices=("agy", "gemini_api"), default="agy", help="Live proposer backend")
    parser.add_argument("--dry-run", action="store_true", help="Zero-API deterministic offline run")
    args = parser.parse_args(argv)

    def _live_proposer() -> Any:
        if args.backend == "agy":
            return make_agy_proposer(model=ALLOWED_GEMINI_MODEL)
        return make_gemini_proposer(model=ALLOWED_GEMINI_MODEL)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"mode": args.mode, "dry_run": bool(args.dry_run)}

    m_best_path = Path(args.meta_path) if args.meta_path else (out_dir / "m_best_600.py")
    m_best_code: str | None = None

    if args.mode in ("evolve", "all"):
        meta_proposer = _dry_run_meta_proposer if args.dry_run else _live_proposer()
        ev_res = evolve_meta_agent(
            proposer=meta_proposer,
            seed_meta_code=META_V0_GREEDY_CODE,
            config=MetaEvolverConfig(
                max_steps=args.evolve_steps,
                max_proposer_calls=args.evolve_steps,
                checkpoint_path=str(out_dir / "meta_evolver_ckpt.json"),
            ),
        )
        m_best_code = ev_res["best_code"]
        m_best_bytes = m_best_code.encode("utf-8")
        m_best_path.write_bytes(m_best_bytes)
        m_best_sha256 = hashlib.sha256(m_best_bytes).hexdigest()
        summary["evolve"] = {
            "m_best_path": str(m_best_path),
            "m_best_sha256": m_best_sha256,
            "line_count": ev_res["best_eval"]["line_count"],
            "fitness": ev_res["best_eval"]["fitness"],
            "cum_calls": ev_res["cum_calls"],
        }

    if args.mode in ("duel", "all"):
        if m_best_code is None:
            m_best_code = load_meta_agent_zero_byte(m_best_path)
        if args.tasks_json:
            adapter = ProgramSynthesisOODAdapter.from_json_file(
                args.tasks_json,
                allow_sealed_eval=bool(args.allow_sealed_eval),
            )
        elif args.dry_run:
            adapter = ProgramSynthesisOODAdapter(_default_dry_run_tasks())
        else:
            raise ValueError("--tasks-json is required for live --mode duel/all")

        duel_proposer = _dry_run_duel_proposer if args.dry_run else _live_proposer()
        duel_res = run_symmetric_duel(
            adapter=adapter,
            baseline_meta_code=META_V0_GREEDY_CODE,
            evolved_meta_code=m_best_code,
            proposer=duel_proposer,
            config=DuelConfig(
                steps_per_arm=args.duel_steps,
                output_dir=str(out_dir / "duel"),
            ),
        )
        summary["duel"] = {
            "baseline_score": duel_res["baseline"]["champion_score"],
            "evolved_score": duel_res["evolved"]["champion_score"],
            "gm2_3_passed": duel_res["gm2_3_gate"]["passed"],
            "p_value": duel_res["gm2_3_gate"]["stats"]["p_value"],
            "mean_delta": duel_res["gm2_3_gate"]["stats"]["mean_delta"],
        }

    (out_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    res = run_cli(sys.argv[1:])
    print(json.dumps(res, ensure_ascii=False))
