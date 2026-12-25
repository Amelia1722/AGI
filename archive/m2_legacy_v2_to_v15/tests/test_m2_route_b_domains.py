from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from m2_hyper_rsi.hyper_loop import HyperLoopConfig, run_hyper_loop
from m2_hyper_rsi.m2_live_benchmark import (
    META_V1_FAIR_BASELINE_CODE as FAIR, check_sweet_spot, make_ablation_no_lineage_stones,
    make_local_openai_proposer, run_multiseed_ablation_duel, DuelConfig,
)
from m2_hyper_rsi.m2_sandbox import MetaAgentJobSession, audit_meta_agent_ast
from scripts import run_m2_route_b_precheck as cli
from scripts.m2_route_b_domains import R3ECodeDomainAdapter, R3HCodeDomainAdapter, r3d_sandbox


def test_prototype() -> None:
    assert audit_meta_agent_ast(cli.E_PROTO_META_CODE) == (True, [])
    base = {"score": 50, "per_task_scores": {"T01": 20, "T02": 80}}
    base["anon_diagnostics"] = {"T01": {"metric": 1}}
    expert = {"score": 40, "per_task_scores": {"T01": 60, "T02": 20}}
    archive = [{"id": "a", "eval": base}, {"id": "b", "eval": expert, "is_stepping_stone": True}]
    with MetaAgentJobSession(cli.E_PROTO_META_CODE) as session:
        history = [{"promoted": False}] * 2
        diag = session.rpc("diagnose", {"history": history, "eval_report": base})["result"]
        assert diag["stagnation_steps"] == 2
        assert diag["weakest_diagnostics"] == base["anon_diagnostics"]
        assert len(diag["recent_outcomes"]) == 2
        for past, parent, stones in [([], "a", ["b"]), (history, "b", [])]:
            result = session.rpc("select_lineage", {"archive": archive, "history": past})["result"]
            assert result == {"parent_id": parent, "stepping_stone_ids": stones}
        cand = {"score": 60, "per_task_scores": {"T01": 80, "T02": 40}}
        decision = session.rpc("decide_promotion", {
            "parent_eval": expert, "cand_eval": cand, "archive": archive, "budget_state": {},
        })["result"]
        assert decision["archive_stone"] and not decision["promote"]
        args = {"diag": diag, "stepping_stones": [], "parent_code": "x = 1",
                "budget_state": {}, "domain_contract": "contract"}
        prompt = session.rpc("build_proposal_spec", args)["result"]
    with MetaAgentJobSession(FAIR) as fair:
        assert prompt == fair.rpc("build_proposal_spec", args)["result"]


@pytest.mark.parametrize("domain", cli.DOMAINS)
def test_train(domain: str) -> None:
    adapter = cli._adapter(domain)
    result = check_sweet_spot(adapter)
    assert result["ok"], result
    report = result["eval"]
    contract = adapter.safe_domain_contract()
    if domain == "r3e":
        from r3d_arena import strip_for_solver
        assert contract["problem"].keys() == strip_for_solver(adapter.tasks[0]).keys()
        fields = {"feasible", "error_type", "wall_ms"}
    else:
        fields = {"error_type", "mean_abs_z", "overconf_rate", "budget_used_ratio"}
    assert all(set(row) == fields for row in report["anon_diagnostics"].values())
    payload = json.dumps([contract, report]).lower()
    assert not any(word in payload for word in ("world_id", "family", "scm", "ground_truth"))
    keys = {f"T{i:02d}" for i in range(1, 5 if domain == "r3e" else 9)}
    assert report["per_task_scores"].keys() == report["anon_diagnostics"].keys() == keys
    for code in ("def bad(:", "import os\n" + adapter.initial_candidate().replace(
            "from __future__ import annotations", "")):
        failure = adapter.safe_evaluate(code, {})
        assert failure["crash_count"] > 0 and failure["timeout_count"] == 0
        assert failure["per_task_scores"] == dict.fromkeys(keys, 0.0 if domain == "r3e" else -100.0)


@pytest.mark.parametrize("domain", ["r3h_naive", "r3e"])
def test_empty_stones_reach_prompt(domain: str) -> None:
    adapter = cli._adapter(domain)
    code = adapter.initial_candidate()

    def propose(prompt: str, step: int) -> str:
        assert "stepping_stones\n[]\nbudget_state" in prompt
        return code

    with patch.object(adapter, "safe_stepping_stones", wraps=adapter.safe_stepping_stones) as build:
        result = run_hyper_loop(adapter, make_ablation_no_lineage_stones(FAIR), propose,
                                HyperLoopConfig(max_steps=1))
        build.assert_called_once_with([])
    assert result["cum_calls"] == 1 and result["history"][0]["meta"]["hard_safe"]
    assert result["stop_reason"] == "max_steps_reached"


def test_sealed_paths_rejected_before_io() -> None:
    with pytest.raises(PermissionError):
        R3HCodeDomainAdapter(worlds=Path("unused_SEALED.json"))
    with pytest.raises(PermissionError):
        R3ECodeDomainAdapter(instances="unused_sealed.json")


def test_failures_and_excerpt() -> None:
    adapter = R3ECodeDomainAdapter(instances=[{}], eval_seeds=(0, 1))
    results = [{"ok": False, "error_type": error, "judge": {"score": 0, "feasible": False},
                "wall_ms": 20} for error in ("TimeoutError", "RuntimeError")]
    with patch.object(r3d_sandbox, "evaluate_genome_instance", side_effect=results):
        report = adapter.safe_evaluate(adapter.initial_candidate(), {})
    assert report["crash_count"] == report["timeout_count"] == 1
    stone = adapter.safe_stepping_stones([{"id": "a", "code": ("a" * 50 + "\n") * 100,
                                          "eval": report}])[0]
    assert set(stone) == {"id", "score", "top_tasks", "code_excerpt"}
    assert len(stone["code_excerpt"]) <= 2200 and len(stone["code_excerpt"].splitlines()) <= 60


def test_thinking_and_tokens() -> None:
    body = {"choices": [{"message": {"content": "<think>one\ntwo</think> code<think>three</think>"}}]}
    with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(body).encode())) as send:
        assert make_local_openai_proposer()("test", 1) == "code"
        assert json.loads(send.call_args.args[0].data)["max_tokens"] == 4096


def test_seed_breakdown() -> None:
    adapter = R3ECodeDomainAdapter(instances=[{}])
    report = {"score": 1, "per_task_scores": {"T01": 1}, "crash_count": 0, "timeout_count": 0}
    with patch.object(adapter, "evaluate", return_value=report):
        result = run_multiseed_ablation_duel(adapter, FAIR, lambda seed: lambda p, s: "bad(",
                                            [5, 6], DuelConfig(steps_per_arm=1))
    assert len(result["per_seed_calls"]) == 4
    assert all(v == [1, 1] for v in result["per_seed_calls"].values())
    assert all(v == ["max_steps_reached"] * 2 for v in result["per_seed_stop_reasons"].values())


@pytest.mark.parametrize("mode", ["smoke-llm", "eproto-check"])
def test_mock_cli(mode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "OUTPUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["cli", "--mode", mode, "--domain", "r3e", "--steps", "1"])
    with patch.object(cli, "make_local_openai_proposer", return_value=lambda p, s: "bad("):
        cli.main()
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["arms"]["m0_fair"][0]["syntax_failures"] == 1
    for runs in report["arms"].values():
        for run in runs:
            assert run["promoted_count"] == run["stone_count"] == 0
            assert run["score_trace"] == [report["initial_score"]]
    if mode == "eproto-check":
        assert report["per_seed_calls"] == {"m0_fair": [1, 1], "e_proto": [1, 1]}
