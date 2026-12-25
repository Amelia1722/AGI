from __future__ import annotations

import argparse
import hashlib
import json
import sys
from unittest.mock import patch
from pathlib import Path

import pytest

from m2_hyper_rsi import run_m2_v13_pure as runner
from tools import agy_check


def test_resume_isolation_and_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = dict(model="test", num_gpu=99, num_ctx=4096, num_predict=768,
               vram_cap_mib=9950, budget_llm=8, budget_eval=24, max_steps=6)
    args = argparse.Namespace(mode="dev_gate", **cfg)
    best = tmp_path / "m_best_v13.py"
    code = runner.M_0_FAIR_CODE
    best.write_text(code, encoding="utf-8")
    metrics = dict(meta_code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                   host_sha256=runner.get_host_sha256(), n_tasks=24)
    history = []
    for i in range(1, 7):
        cid = f"session{i}"
        transcript = tmp_path / cid / "transcript_full.jsonl"
        transcript.parent.mkdir()
        prompt = tmp_path / f"outer_prompt_step_{i}.txt"
        prompt.write_text(f"prompt{i}", encoding="utf-8")
        candidate = tmp_path / f"cand_step_{i}.py"
        records = [dict(type="USER_INPUT", source="USER", content=f"prompt{i}")]
        if i < 6:
            candidate.write_bytes(best.read_bytes())
            records.append(dict(type="PLANNER_RESPONSE", source="MODEL", content=code))
        transcript.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        report = runner.verify_proposer_transcript(transcript, prompt)
        assert report["ok"] == (i < 6), report["errors"]
        history.append(dict(step=i, conversation_id=cid, isolation_report=report,
                            isolation_verified=report["ok"], promoted=i == 5,
                            fitness=1 if i < 6 else None))
    ckpt = dict(schema="M2_V13_PURE_STAGE1_CKPT_V1", host_sha256_locked=runner.get_host_sha256(),
                best_code_path=str(best), best_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
                next_step=7, history=history, best_metrics=metrics, m0_metrics=metrics, **cfg)
    path = tmp_path / "evolver_v13_ckpt.json"
    path.write_text(json.dumps(ckpt), encoding="utf-8")
    assert runner.check_resume(tmp_path, args) == [6]
    monkeypatch.setattr(sys, "argv", ["runner", "--mode", "sealed_eval", "--allow-sealed-eval",
                                      "--out-dir", str(tmp_path), "--model", "test"])
    monkeypatch.setattr(runner, "PureOllamaClient", lambda **kw: pytest.fail("client started"))
    with pytest.raises(PermissionError, match="G-M2-1"):
        runner.main()
    args.num_ctx = 512
    with pytest.raises(ValueError, match="num_ctx"):
        runner.check_resume(tmp_path, args)
    args.num_ctx = 4096
    best.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        runner.check_resume(tmp_path, args)


def test_paired_populations() -> None:
    row = {"task_id": "a", "eval_exact_solve": True}
    arm = {"per_task": [row]}
    assert runner.compute_paired_comparison(arm, arm)["ties"] == 1
    for rows in ([], [row, row], [dict(row, task_id="b")]):
        with pytest.raises(ValueError, match="unique"):
            runner.compute_paired_comparison(arm, {"per_task": rows})


@pytest.mark.parametrize(("free", "models", "expected"), [
    (1900, "NAME", 3), (9100, "NAME\nother-model", 3), (9100, "NAME", 0),
])
def test_dev_resume_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                         free: int, models: str, expected: int) -> None:
    monkeypatch.setattr(agy_check, "RUN", tmp_path)
    (tmp_path / "evolver_v13_ckpt.json").write_text('{"peak_vram_mib": 8749}', encoding="utf-8")
    with patch.object(agy_check.subprocess, "check_output", side_effect=[str(free), models]), \
            patch.object(agy_check.subprocess, "run") as run:
        run.return_value.returncode = 0
        assert agy_check.resume_dev() == expected
        assert [c.args[0][-1] for c in run.call_args_list] == (
            ["preflight", "dev_gate"] if expected == 0 else ["preflight"]
        )
        assert not (tmp_path / "dev_gate.running").exists()
        (tmp_path / "stage1_dev_gate_report.json").write_text("{}", encoding="utf-8")
        run.reset_mock()
        assert agy_check.resume_dev() == 0
        run.assert_not_called()
