"""Route B train prechecks. Only the two explicit LLM modes issue requests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, time_ns
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from m2_hyper_rsi.hyper_loop import HyperLoopConfig, run_hyper_loop
from m2_hyper_rsi.m2_live_benchmark import (
    META_V1_FAIR_BASELINE_CODE, _atomic_write_json, _replace_meta_function,
    check_sweet_spot, make_local_openai_proposer,
)
from m2_hyper_rsi.m2_sandbox import audit_meta_agent_ast
from scripts.m2_route_b_domains import R3ECodeDomainAdapter, R3HCodeDomainAdapter, _CodeAdapter

OUTPUT = ROOT / "sandbox_outputs/m2_route_b_precheck"
DOMAINS = ("r3h_naive", "r3h_classical", "r3e")

_LINEAGE = '''def select_lineage(archive: list[dict], history: list[dict]) -> dict:
    if not archive:
        return {"parent_id": "", "stepping_stone_ids": []}
    champion = next((a for a in reversed(archive) if not a.get("is_stepping_stone")), archive[0])
    diag = diagnose(history, champion["eval"])
    ranked = []
    for a in archive:
        if a["id"] == champion["id"]:
            continue
        scores = diagnose([], a["eval"])["per_task_scores"]
        gains = [scores.get(t["anon_id"], t["score"]) - t["score"] for t in diag["weakest"]]
        if gains and max(gains) > 0:
            ranked.append((max(gains), a["id"]))
    choices = [key for gain, key in sorted(ranked, reverse=True)]
    parent = champion["id"]
    stalled = diag["stagnation_steps"]
    if stalled >= 2 and choices:
        parent = choices.pop((stalled - 2) % len(choices))
    return {"parent_id": parent, "stepping_stone_ids": choices[:2]}
'''

_PROMOTION = '''def decide_promotion(parent_eval: dict, cand_eval: dict, archive: list[dict], budget_state: dict) -> dict:
    champion = next((a["eval"] for a in reversed(archive) if not a.get("is_stepping_stone")), parent_eval)
    base = diagnose([], champion)
    cand = diagnose([], cand_eval)
    scores = cand["per_task_scores"]
    safe = all(k in scores and scores[k] >= v - 15.0 for k, v in base["per_task_scores"].items())
    margin = 0.005 * max(0, cand_eval.get("ast_stmts", 0) - champion.get("ast_stmts", 0))
    promote = safe and cand["mean_score"] > base["mean_score"] + margin
    prior = [diagnose([], a["eval"])["per_task_scores"] for a in archive]
    record = any(all(v > old.get(k, float("-inf")) for old in prior) for k, v in scores.items())
    return {"promote": promote, "archive_stone": record and not promote, "reason": "guarded_gain"}
'''

E_PROTO_META_CODE = _replace_meta_function(
    _replace_meta_function(META_V1_FAIR_BASELINE_CODE, _LINEAGE), _PROMOTION,
)


def _adapter(domain: str) -> _CodeAdapter:
    if domain == "r3e":
        return R3ECodeDomainAdapter()
    return R3HCodeDomainAdapter(domain.removeprefix("r3h_"))


def _sweet(adapter: _CodeAdapter) -> dict[str, Any]:
    start = perf_counter()
    result = check_sweet_spot(adapter)
    result["wall_ms"] = round((perf_counter() - start) * 1000, 2)
    return result


def _run(adapter: _CodeAdapter, code: str, model: str, steps: int, seed: int) -> dict[str, Any]:
    start = perf_counter()
    result = run_hyper_loop(
        adapter, code, make_local_openai_proposer(model=model, seed=seed),
        HyperLoopConfig(max_steps=steps, max_proposer_calls=steps, max_consecutive_failures=steps),
    )
    history = result["history"]
    valid = [h["meta"]["edit_mode"] for h in history if not h["meta"].get("reject_reason")]
    calls = result["cum_calls"]
    return {
        "seed": seed, "cum_calls": calls, "stop_reason": result["stop_reason"],
        "final_score": result["champion_score"], "champion_eval": result["champion_eval"],
        "champion_code_sha12": result["champion_code_sha12"],
        "edit_success_rate": len(valid) / calls if calls else 0.0,
        "promoted_count": sum(h["promoted"] for h in history),
        "stone_count": sum(bool(h["meta"].get("archived_stone")) for h in history),
        "score_trace": [h["cand_score"] for h in history],
        "search_replace": valid.count("search_replace"), "full_code": valid.count("full_code"),
        "search_replace_mismatch": sum(h["meta"]["edit_mode"] == "search_replace_mismatch" for h in history),
        "syntax_failures": sum(bool(h["meta"].get("reject_reason")) and
                               h["meta"]["edit_mode"] != "search_replace_mismatch" for h in history),
        "wall_ms": round((perf_counter() - start) * 1000, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sweet-spot", "smoke-llm", "eproto-check"), required=True)
    parser.add_argument("--domain", choices=DOMAINS, default="r3h_naive")
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", default="0,1")
    args = parser.parse_args()
    if args.mode == "sweet-spot":
        print(json.dumps({d: _sweet(_adapter(d)) for d in DOMAINS}, indent=2, allow_nan=False))
        return

    smoke = args.mode == "smoke-llm"
    steps = args.steps if args.steps is not None else (4 if smoke else 8)
    seeds = [args.seed] if smoke else [int(s) for s in args.seeds.split(",")]
    if steps < 1 or len(set(seeds)) != len(seeds):
        parser.error("Expected positive steps and distinct seeds")
    codes = {"m0_fair": META_V1_FAIR_BASELINE_CODE}
    if not smoke:
        codes["e_proto"] = E_PROTO_META_CODE
    for code in codes.values():
        ok, errors = audit_meta_agent_ast(code)
        if not ok:
            raise ValueError(errors)
    adapter = _adapter(args.domain)
    initial = _sweet(adapter)
    if not initial["ok"]:
        raise ValueError(initial["reason"])
    arms = {name: [_run(adapter, code, args.model, steps, s) for s in seeds]
            for name, code in codes.items()}
    calls = {name: [run["cum_calls"] for run in runs] for name, runs in arms.items()}
    report = {"mode": args.mode, "domain": args.domain, "model": args.model, "steps": steps,
              "initial_score": initial["initial_score"], "arms": arms, "per_seed_calls": calls}
    path = OUTPUT / f"{args.mode}_{args.domain}_{time_ns()}.json"
    _atomic_write_json(path, report)
    if not smoke and any(count != steps for counts in calls.values() for count in counts):
        raise AssertionError(f"Incomplete budget: {calls}, saved to {path}")
    summary = {name: [{k: v for k, v in run.items() if k != "champion_eval"} for run in runs]
               for name, runs in arms.items()}
    print(json.dumps({**report, "arms": summary, "path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
