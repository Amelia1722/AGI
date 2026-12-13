"""Phase M3 Autonomous Growth AI Partner v1 Resident CLI (`python -m m3_partner.cli`).

Pure standard-library CLI for local daily usage and verification:
  - status        : Inspect hash-chained PreferenceLedger & IdleAutonomousExplorer state
  - predict       : Commit a SHA-256 hash-frozen prospective preference prediction
  - reveal        : Reveal actual user choice, score prospectively, and update p_goal
  - verify-code   : Run Hard Layer (`EXACT_REFUTATION`) isolated execution on a Python module
  - check-premise : Parse and verify a raw `premise_text` string via `p_fact`
  - idle-explore  : Run autonomous idle falsification cycles and persist knowledge_store.json
  - benchmark     : Run the pre-registered 30-task M3 benchmark suite
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from m3_partner.falsification_router import (
    parse_premise_text_to_checks,
    run_hard_refutation,
    verify_factual_premise_claims,
)
from m3_partner.idle_explorer import DEFAULT_IDLE_HYPOTHESES
from m3_partner.partner_core import AutonomousPartnerV1

DEFAULT_STATE_DIR = Path("sandbox_outputs") / "m3_partner" / "cli_state"


def _load_partner(state_dir: Path) -> AutonomousPartnerV1:
    # PreferenceLedger and IdleAutonomousExplorer both auto-load & verify chains from state_dir
    partner = AutonomousPartnerV1(state_dir=state_dir)
    pending_file = state_dir / "pending_commits.json"
    if pending_file.exists():
        partner.ledger.pending_commits = json.loads(pending_file.read_text(encoding="utf-8"))
    return partner


def _save_pending(partner: AutonomousPartnerV1, state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    p = state_dir / "pending_commits.json"
    p.write_text(json.dumps(partner.ledger.pending_commits, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="m3_partner", description="Phase M3 Autonomous Growth AI Partner v1 CLI")
    parser.add_argument("--state-dir", type=str, default=str(DEFAULT_STATE_DIR))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show ledger and idle explorer status")

    p_pred = sub.add_parser("predict", help="Commit a hash-frozen prospective preference prediction")
    p_pred.add_argument("--task-id", required=True)
    p_pred.add_argument("--options-json", required=True, help="JSON file or inline JSON list of option feature dicts")

    p_rev = sub.add_parser("reveal", help="Reveal actual user choice and update p_goal")
    p_rev.add_argument("--task-id", required=True)
    p_rev.add_argument("--chosen-idx", type=int, required=True)

    p_vc = sub.add_parser("verify-code", help="Run Hard Layer EXACT_REFUTATION on Python code")
    p_vc.add_argument("--code-file", required=True)
    p_vc.add_argument("--entry-fn", required=True)
    p_vc.add_argument("--cases-json", required=True)

    p_cp = sub.add_parser("check-premise", help="Parse and verify a raw premise_text string")
    p_cp.add_argument("--premise-text", required=True)

    p_idle = sub.add_parser("idle-explore", help="Run autonomous idle falsification cycles")
    p_idle.add_argument("--cycles", type=int, default=8)
    p_idle.add_argument("--hypotheses-json", default="")

    sub.add_parser("benchmark", help="Run pre-registered 30-task M3 benchmark")

    args = parser.parse_args(argv)
    state_dir = Path(args.state_dir)

    if args.cmd == "status":
        partner = _load_partner(state_dir)
        print(json.dumps(partner.status_snapshot(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "predict":
        partner = _load_partner(state_dir)
        raw = args.options_json
        opts = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).exists() else json.loads(raw)
        commit = partner.ledger.commit_prediction(args.task_id, opts)
        _save_pending(partner, state_dir)
        print(json.dumps(commit, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "reveal":
        partner = _load_partner(state_dir)
        rec = partner.record_user_choice(args.task_id, args.chosen_idx)
        _save_pending(partner, state_dir)
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "verify-code":
        code = Path(args.code_file).read_text(encoding="utf-8")
        cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
        res = run_hard_refutation(code, args.entry_fn, cases)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "check-premise":
        checks = parse_premise_text_to_checks(args.premise_text, allow_python_exec=True)
        res = verify_factual_premise_claims(checks)
        print(json.dumps({"parsed_checks": len(checks), "result": res}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "idle-explore":
        partner = _load_partner(state_dir)
        hyps = (
            json.loads(Path(args.hypotheses_json).read_text(encoding="utf-8"))
            if args.hypotheses_json
            else DEFAULT_IDLE_HYPOTHESES
        )
        for h in hyps:
            partner.explorer.add_hypothesis(h)
        outcomes = partner.run_idle_exploration(n_cycles=args.cycles)
        print(json.dumps({"outcomes": outcomes, "status": partner.status_snapshot()}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "benchmark":
        from m3_partner.run_m3_benchmark import run_official_m3_benchmark

        rep = run_official_m3_benchmark()
        print(json.dumps(rep["summary"], ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
