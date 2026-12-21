import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from m2_hyper_rsi.domain_adapter import DomainAdapter
from m2_hyper_rsi.hyper_loop import HyperLoopConfig, ProposerFn, apply_candidate_edit, run_hyper_loop
from m2_hyper_rsi.m2_live_benchmark import (
    META_V1_FAIR_BASELINE_CODE as FAIR,
    DuelConfig,
    _final_champion_eval,
    evaluate_gm2_3_gate,
    make_ablation_fixed_prompt,
    make_ablation_no_lineage_stones,
    make_local_openai_proposer,
    run_multiseed_ablation_duel,
)
from m2_hyper_rsi.m2_sandbox import MetaAgentJobSession, audit_meta_agent_ast, sha12_text


def report(a: float, b: float) -> dict[str, Any]:
    return {"score": (a + b) / 2, "per_task_scores": {"a": a, "b": b},
            "crash_count": 0, "timeout_count": 0}


class MockAdapter(DomainAdapter):
    def __init__(self) -> None:
        self.seen: list[list[dict[str, Any]]] = []

    def domain_contract(self) -> dict[str, Any]:
        return {"objective": "maximize"}

    def initial_candidate(self) -> str:
        return "x = 0\n"

    def evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        return [report(0, 60), report(5, 30), report(10, 20), report(40, 60)][int(candidate_code[-2])]

    def build_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.seen.append(archive)
        return archive


CUSTOM = FAIR.replace("Improve the overall mean score.", "CUSTOM")


@pytest.mark.parametrize("code", [FAIR, make_ablation_fixed_prompt(CUSTOM),
                                  make_ablation_no_lineage_stones(CUSTOM)])
def test_meta_rpc(code: str) -> None:
    assert audit_meta_agent_ast(code) == (True, [])
    parent = report(0, 60)
    archive = [{"id": "p", "eval": parent},
               {"id": "s", "eval": report(40, 40), "is_stepping_stone": True}]
    with MetaAgentJobSession(code) as session:
        diag = session.rpc("diagnose", {"history": [{"score_delta": -1}], "eval_report": {
            **parent, "per_task": [{"anon_id": "c", "score": 5}, None],
        }})["result"]
        assert diag["per_task_scores"] == {"a": 0, "b": 60, "c": 5}
        assert diag["weakest"][0] == {"anon_id": "a", "score": 0}
        assert diag["stagnation_steps"] == 1 and diag["recent_deltas"] == [-1]
        lineage = session.rpc("select_lineage", {"archive": archive, "history": []})["result"]
        prompt = session.rpc("build_proposal_spec", {
            "parent_code": "x = 0", "diag": diag, "domain_contract": "maximize",
            "stepping_stones": [], "budget_state": {},
        })["result"]
        if code == FAIR:
            assert lineage == {"parent_id": "s", "stepping_stone_ids": ["s"]}
            assert "CUSTOM" not in prompt
        else:
            assert lineage == {"parent_id": "p", "stepping_stone_ids": []}
            assert "CUSTOM" in prompt
        decision = session.rpc("decide_promotion", {
            "parent_eval": parent, "cand_eval": report(60, 40), "archive": archive, "budget_state": {},
        })["result"]
        assert not decision["promote"] and decision["archive_stone"]


def edit(old: str, new: str) -> str:
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


def test_edits() -> None:
    assert apply_candidate_edit("", "```python\nx = 1\n```") == ("x = 1\n", "full_code")
    edits = edit("a", "c") + "\n" + edit("b", "d")
    assert apply_candidate_edit("a\nb", edits) == ("c\nd", "search_replace")
    for parent in ("a", "aab", "bbb"):
        assert apply_candidate_edit(parent, edits) == ("", "search_replace_mismatch")
    assert apply_candidate_edit("aaa", edit("aa", "b")) == ("", "search_replace_mismatch")


def test_loop() -> None:
    adapter = MockAdapter()

    def propose(prompt: str, step: int) -> str:
        return edit("0", str(step)) if step < 4 else edit("missing", "4")

    result = run_hyper_loop(adapter, FAIR, propose, HyperLoopConfig(max_steps=4, max_proposer_calls=4))
    assert [a["id"] for a in adapter.seen[2]] == ["cand_s2", "cand_s1"]
    for item in adapter.seen[2]:
        assert item["code_sha12"] == sha12_text(item["code"])
    meta = result["history"][2]["meta"]
    assert meta["selected_stepping_stone_ids"] == ["cand_s2", "cand_s1"]
    assert meta["edit_mode"] == "search_replace"
    assert result["history"][3]["meta"]["edit_mode"] == "search_replace_mismatch"
    assert result["champion_code_sha12"] == sha12_text("x = 3\n")
    assert result["champion_eval"]["per_task_scores"] == {"a": 40, "b": 60}
    assert _final_champion_eval(adapter, {"champion_eval": result["champion_eval"]}, {}) == result["champion_eval"]


def test_strict_gate() -> None:
    pair = report(0, 0), report(8, 8)
    assert evaluate_gm2_3_gate(*pair)["passed"]
    gate = evaluate_gm2_3_gate(*pair, DuelConfig(require_strict_pvalue=True))
    assert gate["stats"]["p_value"] >= 0.01 and not gate["passed"]


def factory(seed: int) -> ProposerFn:
    return lambda prompt, step: "x = 3" if "CUSTOM" in prompt else "x = 0"


def test_duel(tmp_path: Path) -> None:
    cfg = DuelConfig(steps_per_arm=1, output_dir=str(tmp_path))
    result = run_multiseed_ablation_duel(MockAdapter(), CUSTOM, factory, [1, 2], cfg)
    assert result["cum_calls"] == dict.fromkeys(
        ["m0_fair", "m_best", "ablation_fixed_prompt", "ablation_no_lineage_stones"], 2)
    assert result["stats"]["mean_delta"] == 20 and not result["gm2_3_gate"]["passed"]
    assert result == json.loads((tmp_path / "ablation_duel_report.json").read_text(encoding="utf-8"))


def test_unequal_calls() -> None:
    cfg = DuelConfig(steps_per_arm=2, max_consecutive_failures=1)
    with pytest.raises(AssertionError, match="cum_calls"):
        run_multiseed_ablation_duel(MockAdapter(), CUSTOM, factory, [1, 2], cfg)


def test_fair_diagnostics() -> None:
    history = [{"step": i, "score_delta": i - 2, "promoted": i > 2, "crash_count": int(i == 2)}
               for i in range(1, 5)]
    evaluation = report(5, 20)
    evaluation["anon_diagnostics"] = {"a": {"metric": 3}, "b": {"metric": 1}}
    with MetaAgentJobSession(FAIR) as session:
        diag = session.rpc("diagnose", {"history": history, "eval_report": evaluation})["result"]
    assert diag["weakest_diagnostics"] == evaluation["anon_diagnostics"]
    assert diag["recent_outcomes"] == history[-3:]


def test_local_proposer() -> None:
    steps = (1, 2, 1)
    responses = [io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}') for _ in steps]
    with patch("urllib.request.urlopen", side_effect=responses) as send:
        propose = make_local_openai_proposer(seed=7)
        for step in steps:
            assert propose("hello", step) == "ok"
        request = send.call_args.args[0]
        assert request.method == "POST" and request.full_url.endswith("/v1/chat/completions")
        payloads = [json.loads(call.args[0].data) for call in send.call_args_list]
        assert [p["seed"] for p in payloads] == [7 * 1009 + step * 31 for step in steps]
        assert all(p["temperature"] == 0.5 for p in payloads)
