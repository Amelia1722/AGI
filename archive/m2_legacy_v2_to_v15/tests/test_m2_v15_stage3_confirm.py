"""Unit & integration tests for M2-v15 Stage 3 Confirmatory Runner (`0000` vs `0010`)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from m2_hyper_rsi import run_m2_v15_stage3_confirm as s3


def _make_dummy_tasks(n: int = 4) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for i in range(n):
        tasks.append(
            {
                "task_id": f"stage3_dummy_{i}",
                "entry_point": "Solution",
                "method_name": "solve",
                "starter_code": "class Solution:\n    def solve(self, x: int) -> int:\n",
                "spec_prompt": f"Return x for dummy task {i}.",
                "prelude": "",
                "test_imports": [],
                "public_asserts": [f"assert Solution().solve({i}) == {i}"],
                "hidden_test_code": f"assert Solution().solve({i}) == {i}\n",
            }
        )
    return tasks


def _write_dummy_dataset(tmp_path: Path, n: int = 4, name: str = "dummy_train.json") -> Path:
    ds_path = tmp_path / name
    ds_path.write_text(json.dumps(_make_dummy_tasks(n), indent=2), encoding="utf-8")
    return ds_path


def _make_valid_task_records(
    n: int = 4,
    *,
    arms: tuple[str, ...] = ("0000", "0010"),
    budget_llm: int = s3.DEFAULT_BUDGET_LLM,
    seed_base: int = s3.DEFAULT_SEED_BASE,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for i in range(n):
        tseed = seed_base + i
        order = list(s3._cyclic_arm_order(arms, i))
        arm_map: dict[str, dict[str, Any]] = {}
        for arm in arms:
            arm_map[arm] = {
                "task_idx": i,
                "task_id": f"t_{i}",
                "arm": arm,
                "task_seed": tseed,
                "step_seeds": [tseed, tseed + s3.CRN_STEP_STRIDE],
                "ep_state_fresh": True,
                "init_episode_called": True,
                "budget_cap": budget_llm,
                "llm_calls_used": 2,
                "public_evals_used": 2,
                "rpc_calls": 3 if arm == "0010" else 2,
                "rpc_errors": 0,
                "http_errors": 0,
                "truncation_errors": 0,
                "truncated_input_errors": 0,
                "truncated_output_errors": 0,
                "max_prompt_eval_count": 512,
                "max_eval_count": 256,
                "max_thinking_chars": 0,
                "thinking_leak_calls": 0,
                "passed_public": True,
                "passed_hidden": True,
                "hidden_error": "",
                "hidden_timeout": False,
                "module_not_found_error": False,
                "selected_idx": 1,
                "selected_code_sha12": "abc123def456",
            }
        records.append(
            {
                "task_idx": i,
                "task_id": f"t_{i}",
                "prereg_sha256": "0" * 64,
                "task_seed": tseed,
                "execution_order": order,
                "arms": arm_map,
                "peak_vram_mib_so_far": 3200,
            }
        )
    return records


def test_stage3_defaults_and_stop_tokens() -> None:
    assert s3.DEFAULT_STAGE3_V2_ARMS == ("0000", "bon_s55", "mi_refl_s55", "0010")
    assert s3.ARMS == ("0000", "bon_s55", "mi_refl_s55", "0010")
    assert s3.DEFAULT_MODEL == "qwen3.5:4b"
    assert s3.DEFAULT_NUM_CTX == 6144
    assert s3.DEFAULT_NUM_PREDICT == 3072
    assert s3.DEFAULT_NUM_GPU == 99
    assert s3.DEFAULT_VRAM_CAP_MIB == 5632
    assert s3.DEFAULT_BUDGET_LLM == 6
    assert s3.DEFAULT_TIMEOUT_SEC == 120.0
    assert s3.DEFAULT_N_TASKS == 250
    assert s3.DEFAULT_ALPHA == 0.01
    assert s3.DEFAULT_REPEAT_PENALTY is None
    assert s3.DEFAULT_REPEAT_LAST_N is None
    assert s3.DEFAULT_PRESENCE_PENALTY is None
    assert s3.DEFAULT_TOP_P is None
    assert s3.DEFAULT_TOP_K is None
    assert s3.DEFAULT_SYSTEM_PROMPT == (
        "Output ONLY concise, executable Python code inside a single ```python``` block "
        "(target <= 60 lines). "
        "Strictly forbid comments (#), docstrings, explanations, example hand-tracing, "
        "alternative restarts/rewrites inside the code, and repeated code blocks. "
        "Start directly with ```python and close ``` immediately after the solution."
    )
    assert s3.DEFAULT_PROMPT_SUFFIX == (
        "\n\nStrict output constraint: write ONE concise Python solution (<= 60 lines) "
        "with ZERO `#` comments, ZERO example traces, and ZERO alternative rewrites. "
        "Close the ``` block immediately after the code."
    )
    assert s3.MAX_PARENT_CODE_CHARS == 2400
    assert s3.DEFAULT_STOP == (
        "\n```\n",
        "\n```\r\n",
        "\n``` ",
        "\n```\t",
        "<|im_end|>",
        "<|endoftext|>",
    )
    assert len(s3.DEFAULT_STOP) == 6


def test_compute_exact_mcnemar_exact_values() -> None:
    # (b=0, c=0)
    r0 = s3.compute_exact_mcnemar([(True, True), (False, False)], alpha=0.01)
    assert r0["b_0010_only"] == 0
    assert r0["c_0000_only"] == 0
    assert r0["n_discordant"] == 0
    assert r0["exact_p"] == 1.0
    assert r0["exact_p_fraction"] == "1/1"
    assert r0["direction_b_gt_c"] is False
    assert r0["significant"] is False

    # (b=8, c=1) -> 2 * (1 + 9) / 512 = 20 / 512 = 5 / 128 = 0.0390625 >= 0.01
    pairs_8_1 = [(False, True)] * 8 + [(True, False)] * 1 + [(True, True)] * 5
    r1 = s3.compute_exact_mcnemar(pairs_8_1, alpha=0.01)
    assert r1["b_0010_only"] == 8
    assert r1["c_0000_only"] == 1
    assert r1["exact_p_fraction"] == "5/128"
    assert r1["exact_p"] == pytest.approx(20 / 512)
    assert r1["direction_b_gt_c"] is True
    assert r1["significant"] is False

    # (b=10, c=0) -> 2 / 1024 = 1 / 512 < 0.01 and b > c
    pairs_10_0 = [(False, True)] * 10
    r2 = s3.compute_exact_mcnemar(pairs_10_0, alpha=0.01)
    assert r2["exact_p_fraction"] == "1/512"
    assert r2["exact_p"] == pytest.approx(2 / 1024)
    assert r2["direction_b_gt_c"] is True
    assert r2["significant"] is True

    # (b=0, c=10) -> p < 0.01, but b > c is False -> NOT significant
    pairs_0_10 = [(True, False)] * 10
    r3 = s3.compute_exact_mcnemar(pairs_0_10, alpha=0.01)
    assert r3["exact_p_fraction"] == "1/512"
    assert r3["direction_b_gt_c"] is False
    assert r3["significant"] is False

    # (b=25, c=5) exact combinatorial check
    pairs_25_5 = [(False, True)] * 25 + [(True, False)] * 5
    r4 = s3.compute_exact_mcnemar(pairs_25_5, alpha=0.01)
    num = 2 * sum(math.comb(30, k) for k in range(0, 6))
    den = 1 << 30
    g = math.gcd(num, den)
    assert r4["exact_p_fraction"] == f"{num // g}/{den // g}"
    assert r4["exact_p"] == pytest.approx(num / den)
    assert r4["direction_b_gt_c"] is True
    assert r4["significant"] is True


def test_evaluate_stage3_gates_pass_and_failure_modes() -> None:
    two_arms = ("0000", "0010")
    base_records = _make_valid_task_records(4, arms=two_arms)
    sig_mcnemar = s3.compute_exact_mcnemar([(False, True)] * 10, alpha=0.01)

    ok_gates = s3.evaluate_stage3_gates(
        task_records=base_records,
        mcnemar=sig_mcnemar,
        expected_n_tasks=4,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=4200,
        stop=s3.DEFAULT_STOP,
        alpha=0.01,
        arms=two_arms,
    )
    assert ok_gates["operational_gates_passed"] is True
    assert ok_gates["mcnemar_passed"] is True
    assert ok_gates["all_gates_passed"] is True
    assert ok_gates["gate_runtime_integrity_and_vram"]["vram_cap_mib"] == 5632
    assert ok_gates["gate_runtime_integrity_and_vram"]["peak_vram_mib"] == 4200
    assert ok_gates["gate_runtime_integrity_and_vram"]["spec_vram_compliant"] is True

    # 1. truncation_errors > 0
    recs = copy.deepcopy(base_records)
    recs[0]["arms"]["0000"]["truncation_errors"] = 1
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_runtime_integrity_and_vram"]["passed"] is False
    assert g["operational_gates_passed"] is False

    # 2. http_errors > 0
    recs = copy.deepcopy(base_records)
    recs[1]["arms"]["0010"]["http_errors"] = 1
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_runtime_integrity_and_vram"]["passed"] is False

    # 3. rpc_errors > 0
    recs = copy.deepcopy(base_records)
    recs[2]["arms"]["0010"]["rpc_errors"] = 1
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_runtime_integrity_and_vram"]["passed"] is False

    # 4. module_not_found_errors > 0
    recs = copy.deepcopy(base_records)
    recs[0]["arms"]["0010"]["module_not_found_error"] = True
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_hidden_isolation_no_module_not_found"]["passed"] is False
    assert g["operational_gates_passed"] is False

    # 5. peak_vram_mib > vram_cap_mib
    g = s3.evaluate_stage3_gates(
        task_records=base_records, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5000, peak_vram_mib=5001, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_runtime_integrity_and_vram"]["passed"] is False
    assert g["gate_runtime_integrity_and_vram"]["vram_cap_mib"] == 5000

    # 6. budget cap exceeded / asymmetric
    recs = copy.deepcopy(base_records)
    recs[0]["arms"]["0010"]["llm_calls_used"] = 7
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_protocol_symmetry"]["passed"] is False

    # 7. alternating order violation
    recs = copy.deepcopy(base_records)
    recs[1]["execution_order"] = ["0000", "0010"]
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_protocol_symmetry"]["passed"] is False

    # 8. CRN seed mismatch
    recs = copy.deepcopy(base_records)
    recs[2]["arms"]["0010"]["step_seeds"] = [recs[2]["task_seed"] + 1, recs[2]["task_seed"] + s3.CRN_STEP_STRIDE]
    g = s3.evaluate_stage3_gates(
        task_records=recs, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_protocol_symmetry"]["passed"] is False

    # 9. b <= c fails McNemar confirm gate while operational gates remain True
    rev_mcnemar = s3.compute_exact_mcnemar([(True, False)] * 10, alpha=0.01)
    g = s3.evaluate_stage3_gates(
        task_records=base_records, mcnemar=rev_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200, stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["operational_gates_passed"] is True
    assert g["gate_mcnemar_confirm"]["passed"] is False
    assert g["mcnemar_passed"] is False
    assert g["all_gates_passed"] is False

    # 10. missing stop token
    g = s3.evaluate_stage3_gates(
        task_records=base_records, mcnemar=sig_mcnemar, expected_n_tasks=4, budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE, vram_cap_mib=5632, peak_vram_mib=4200,
        stop=("\n```\n", "\n```\r\n", "<|im_end|>"),
        arms=two_arms,
    )
    assert g["gate_stop_tokens"]["passed"] is False


def test_dry_run_integration_symmetry_crn_and_alternating_order(tmp_path: Path) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=4)
    out_dir = tmp_path / "out_dry4"
    summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=out_dir,
        n_tasks=4,
        arms=("0000", "0010"),
        budget_llm=4,
        seed_base=400000,
        vram_cap_mib=5632,
        dry_run=True,
    )

    assert summary["run_mode"] == "dry_run"
    assert summary["n_tasks"] == 4
    assert summary["vram_cap_mib"] == 5632
    assert summary["gate_evaluation"]["gate_runtime_integrity_and_vram"]["vram_cap_mib"] == 5632
    assert summary["gate_evaluation"]["operational_gates_passed"] is True

    ckpt_lines = (out_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ckpt_lines) == 4
    expected_orders = [["0000", "0010"], ["0010", "0000"], ["0000", "0010"], ["0010", "0000"]]
    for i, line in enumerate(ckpt_lines):
        rec = json.loads(line)
        assert rec["task_idx"] == i
        assert rec["execution_order"] == expected_orders[i]
        assert rec["task_seed"] == 400000 + i
        r0 = rec["arms"]["0000"]
        r1 = rec["arms"]["0010"]
        assert r0["ep_state_fresh"] is True and r0["init_episode_called"] is True
        assert r1["ep_state_fresh"] is True and r1["init_episode_called"] is True
        assert r0["task_seed"] == r1["task_seed"] == 400000 + i
        assert r0["budget_cap"] == r1["budget_cap"] == 4
        assert r0["step_seeds"][0] == r1["step_seeds"][0] == 400000 + i


def test_checkpoint_resume_equivalence_and_manifest_fail_closed(tmp_path: Path) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=4)

    # Baseline full 4-task run
    full_dir = tmp_path / "full"
    full_summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=full_dir,
        n_tasks=4,
        budget_llm=4,
        seed_base=400000,
        vram_cap_mib=5632,
        dry_run=True,
    )

    # Simulate partial checkpoint with first 2 tasks completed
    res_dir = tmp_path / "resumed"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "prereg_manifest.json").write_text(
        (full_dir / "prereg_manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    full_lines = (full_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    (res_dir / "checkpoint.jsonl").write_text("\n".join(full_lines[:2]) + "\n", encoding="utf-8")

    # Manifest mismatch (vram_cap_mib changed) must fail closed on --resume
    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=res_dir,
            n_tasks=4,
            budget_llm=4,
            seed_base=400000,
            vram_cap_mib=4096,
            dry_run=True,
            resume=True,
        )

    # Matching manifest resumes cleanly from task_idx=2
    resumed_summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=res_dir,
        n_tasks=4,
        budget_llm=4,
        seed_base=400000,
        vram_cap_mib=5632,
        dry_run=True,
        resume=True,
    )
    assert resumed_summary["resumed"] is True
    assert resumed_summary["resumed_from_task_idx"] == 2
    assert resumed_summary["comparison"] == full_summary["comparison"]
    assert resumed_summary["mcnemar"] == full_summary["mcnemar"]
    assert resumed_summary["gate_evaluation"] == full_summary["gate_evaluation"]
    assert resumed_summary["arms"] == full_summary["arms"]

    res_lines = (res_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(res_lines) == 4
    assert [json.loads(ln)["task_idx"] for ln in res_lines] == [0, 1, 2, 3]

    # Non-dry-run without --resume / --overwrite must fail closed when checkpoint exists
    with pytest.raises(FileExistsError):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=res_dir,
            n_tasks=4,
            budget_llm=4,
            seed_base=400000,
            vram_cap_mib=5632,
            dry_run=False,
            canary=True,
            resume=False,
            overwrite=False,
        )


def test_prereg_manifest_pinning_and_tamper_detection(tmp_path: Path) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=2)
    out_dir = tmp_path / "prereg_out"
    s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=out_dir,
        n_tasks=2,
        budget_llm=3,
        dry_run=True,
    )
    manifest_path = out_dir / "prereg_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in (
        "task_ids_sha256",
        "dataset_sha256",
        "meta_graph_sha256",
        "runner_sha256",
        "hidden_eval_helper_sha256",
        "prereg_sha256",
    ):
        assert isinstance(manifest[key], str) and len(manifest[key]) == 64

    # Valid verification passes
    verified = s3.verify_prereg_manifest(manifest_path, manifest)
    assert verified["prereg_sha256"] == manifest["prereg_sha256"]

    # Tampered protocol field is detected
    tampered_path = tmp_path / "tampered_manifest.json"
    tampered = copy.deepcopy(manifest)
    tampered["protocol"]["alpha"] = 0.05
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="internal hash mismatch"):
        s3.verify_prereg_manifest(tampered_path, manifest)


def test_canary_non_sealed_guard_and_default_two_tasks(tmp_path: Path) -> None:
    for bad_name in (
        "leetcode_test_mh_sealed.json",
        "leetcode_test_mh.json",
        "evalplus_mbppplus_sealed.json",
        "my_mbppplus_subset.json",
    ):
        with pytest.raises(PermissionError):
            s3._guard_non_sealed_for_canary(tmp_path / bad_name)

    # CLI `--canary --dry-run` defaults to 2 tasks on non-sealed leetcode_train_mh.json
    out_dir = tmp_path / "canary_out"
    rc = s3.main(["--canary", "--dry-run", "--output-dir", str(out_dir)])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["canary"] is True
    assert summary["dry_run"] is True
    assert summary["n_tasks"] == 2
    assert summary["gate_evaluation"]["operational_gates_passed"] is True


def test_stage1_hidden_eval_isolation_and_module_not_found_counter(tmp_path: Path) -> None:
    class _FixedReturnProposer:
        def __init__(self) -> None:
            self.peak_vram_mib = 1234
            self.total_calls = 0
            self.http_errors = 0
            self.truncation_errors = 0

        def generate(
            self,
            prompt: str,
            step_idx: int,
            seed: int,
            *,
            temperature_override: float | None = None,
        ) -> tuple[str, dict[str, Any]]:
            _ = (prompt, step_idx, seed, temperature_override)
            self.total_calls += 1
            code = "class Solution:\n    def solve(self, x):\n        return x\n"
            return f"```python\n{code}```\n", {
                "http_error": "",
                "truncated_input": False,
                "truncated_output": False,
                "eval_count": 16,
                "prompt_eval_count": 32,
                "done_reason": "stop",
            }

    meta_code, _ = s3._load_meta_graph_code(s3.DEFAULT_META_GRAPH_PATH)

    # Case 1: passing hidden test via real Stage 1 `eval_v14_hidden_with_user_site` (`-I` isolated)
    ok_task = {
        "task_id": "hid_ok",
        "entry_point": "Solution",
        "method_name": "solve",
        "starter_code": "class Solution:\n    def solve(self, x: int) -> int:\n",
        "spec_prompt": "Return x.",
        "prelude": "",
        "test_imports": [],
        "public_asserts": ["assert Solution().solve(7) == 7"],
        "hidden_test_code": "import sys\nassert sys.flags.isolated == 1\nassert Solution().solve(7) == 7\n",
    }
    res_ok = s3._run_single_task_arm(
        task=ok_task,
        task_idx=0,
        arm="0000",
        meta_code=meta_code,
        proposer=_FixedReturnProposer(),
        budget_llm=2,
        seed_base=400000,
        explore_temperature=0.55,
        rpc_timeout_sec=4.0,
        public_timeout_sec=2.0,
        hidden_timeout_sec=4.0,
        dry_run=False,
    )
    assert res_ok["passed_public"] is True
    assert res_ok["passed_hidden"] is True
    assert res_ok["module_not_found_error"] is False

    # Case 2: ModuleNotFoundError in hidden_test_code increments module_not_found_error flag
    mnf_task = copy.deepcopy(ok_task)
    mnf_task["task_id"] = "hid_mnf"
    mnf_task["hidden_test_code"] = "import nonexistent_stage3_test_pkg_xyz123\n"
    res_mnf = s3._run_single_task_arm(
        task=mnf_task,
        task_idx=1,
        arm="0010",
        meta_code=meta_code,
        proposer=_FixedReturnProposer(),
        budget_llm=2,
        seed_base=400000,
        explore_temperature=0.55,
        rpc_timeout_sec=4.0,
        public_timeout_sec=2.0,
        hidden_timeout_sec=4.0,
        dry_run=False,
    )
    assert res_mnf["passed_hidden"] is False
    assert "ModuleNotFoundError" in res_mnf["hidden_error"]
    assert res_mnf["module_not_found_error"] is True


def test_four_arm_cyclic_latin_square_crn_budget_and_resume_equivalence(tmp_path: Path) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=4)
    full_dir = tmp_path / "four_arm_full"
    full_summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=full_dir,
        n_tasks=4,
        arms=s3.DEFAULT_STAGE3_V2_ARMS,
        budget_llm=4,
        seed_base=400000,
        vram_cap_mib=5632,
        dry_run=True,
    )

    assert full_summary["arms_list"] == ["0000", "bon_s55", "mi_refl_s55", "0010"]
    assert full_summary["gate_evaluation"]["operational_gates_passed"] is True
    assert set(full_summary["pairwise_mcnemar"]["control_arms"]) == {"0000", "bon_s55", "mi_refl_s55"}

    manifest = json.loads((full_dir / "prereg_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "m2_v15_stage3_prereg_v2"
    assert manifest["protocol"]["arms"] == ["0000", "bon_s55", "mi_refl_s55", "0010"]
    assert manifest["protocol"]["multiple_testing_method"] == "holm_bonferroni"
    assert manifest["protocol"]["order_policy"] == "cyclic_latin_square:0000,bon_s55,mi_refl_s55,0010"

    ckpt_lines = (full_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ckpt_lines) == 4
    expected_orders = [
        ["0000", "bon_s55", "mi_refl_s55", "0010"],
        ["bon_s55", "mi_refl_s55", "0010", "0000"],
        ["mi_refl_s55", "0010", "0000", "bon_s55"],
        ["0010", "0000", "bon_s55", "mi_refl_s55"],
    ]
    for i, ln in enumerate(ckpt_lines):
        rec = json.loads(ln)
        assert rec["execution_order"] == expected_orders[i]
        seeds_by_arm = [rec["arms"][a]["step_seeds"] for a in s3.DEFAULT_STAGE3_V2_ARMS]
        min_len = min(len(s) for s in seeds_by_arm)
        for s in seeds_by_arm[1:]:
            assert s[:min_len] == seeds_by_arm[0][:min_len]
        for a in s3.DEFAULT_STAGE3_V2_ARMS:
            assert rec["arms"][a]["budget_cap"] == 4
            assert rec["arms"][a]["llm_calls_used"] <= 4
            assert rec["arms"][a]["ep_state_fresh"] is True

    # Resume equivalence from task_idx=2
    res_dir = tmp_path / "four_arm_resumed"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "prereg_manifest.json").write_text(
        (full_dir / "prereg_manifest.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (res_dir / "checkpoint.jsonl").write_text("\n".join(ckpt_lines[:2]) + "\n", encoding="utf-8")

    # Dropping a control arm on --resume must fail closed
    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=res_dir,
            n_tasks=4,
            arms=("0000", "0010"),
            budget_llm=4,
            seed_base=400000,
            vram_cap_mib=5632,
            dry_run=True,
            resume=True,
        )

    resumed_summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=res_dir,
        n_tasks=4,
        arms=s3.DEFAULT_STAGE3_V2_ARMS,
        budget_llm=4,
        seed_base=400000,
        vram_cap_mib=5632,
        dry_run=True,
        resume=True,
    )
    assert resumed_summary["resumed"] is True
    assert resumed_summary["resumed_from_task_idx"] == 2
    assert resumed_summary["pairwise_mcnemar"] == full_summary["pairwise_mcnemar"]
    assert resumed_summary["gate_evaluation"] == full_summary["gate_evaluation"]


def test_compute_pairwise_mcnemar_holm_exact_and_tiers() -> None:
    def _build_records(outcomes_by_arm: dict[str, list[bool]]) -> list[dict[str, Any]]:
        n = len(outcomes_by_arm["0010"])
        return [
            {
                "task_idx": i,
                "arms": {a: {"passed_hidden": bool(vals[i])} for a, vals in outcomes_by_arm.items()},
            }
            for i in range(n)
        ]

    # Case 1: All 3 controls beaten strongly by 0010 (b=12, c=0 -> p = 2/4096 = 1/2048 < 0.01/3)
    recs_all = _build_records(
        {
            "0000": [False] * 12,
            "bon_s55": [False] * 12,
            "mi_refl_s55": [False] * 12,
            "0010": [True] * 12,
        }
    )
    res_all = s3.compute_pairwise_mcnemar_holm(
        recs_all,
        target_arm="0010",
        control_arms=("0000", "bon_s55", "mi_refl_s55"),
        alpha=0.01,
    )
    assert res_all["tier1_vs_0000_passed"] is True
    assert res_all["tier2_all_controls_holm_passed"] is True
    for ctrl in ("0000", "bon_s55", "mi_refl_s55"):
        c_res = res_all["comparisons"][ctrl]
        assert c_res["exact_p_fraction"] == "1/2048"
        assert c_res["holm_significant"] is True

    # Case 2: Holm-Bonferroni boundary:
    # 0000: b=12, c=0 -> p = 1/2048 = 0.000488 < 0.01/3 = 0.00333 (rank 1 PASS)
    # bon_s55: b=9, c=0 -> p = 2/512 = 1/256 = 0.00390625 < 0.01/2 = 0.005 (rank 2 PASS)
    # mi_refl_s55: b=7, c=0 -> p = 2/128 = 1/64 = 0.015625 >= 0.01/1 = 0.01 (rank 3 FAIL)
    recs_partial = _build_records(
        {
            "0000": [False] * 12,
            "bon_s55": [True] * 3 + [False] * 9,
            "mi_refl_s55": [True] * 5 + [False] * 7,
            "0010": [True] * 12,
        }
    )
    res_partial = s3.compute_pairwise_mcnemar_holm(
        recs_partial,
        target_arm="0010",
        control_arms=("0000", "bon_s55", "mi_refl_s55"),
        alpha=0.01,
    )
    assert res_partial["tier1_vs_0000_passed"] is True
    assert res_partial["tier2_all_controls_holm_passed"] is False
    assert res_partial["comparisons"]["0000"]["holm_significant"] is True
    assert res_partial["comparisons"]["bon_s55"]["holm_significant"] is True
    assert res_partial["comparisons"]["mi_refl_s55"]["holm_significant"] is False
    assert res_partial["comparisons"]["bon_s55"]["holm_alpha"] == pytest.approx(0.01 / 2)


def test_vram_cap_override_fail_closed_and_manifest_stamp(tmp_path: Path) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=2)

    # Exceeding 5632 MiB without --allow-vram-cap-override fails closed
    with pytest.raises(PermissionError, match="exceeds DEFAULT_VRAM_CAP_MIB"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            output_dir=tmp_path / "vram_fail_1",
            n_tasks=2,
            vram_cap_mib=6656,
            dry_run=True,
        )

    # Flag without non-empty reason also fails closed
    with pytest.raises(PermissionError, match="non-empty --vram-override-reason"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            output_dir=tmp_path / "vram_fail_2",
            n_tasks=2,
            vram_cap_mib=6656,
            allow_vram_cap_override=True,
            vram_override_reason="   ",
            dry_run=True,
        )

    # Explicit override with reason succeeds and stamps prereg_manifest.json
    out_ok = tmp_path / "vram_ok"
    summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        output_dir=out_ok,
        n_tasks=2,
        vram_cap_mib=6656,
        allow_vram_cap_override=True,
        vram_override_reason="AUD-20261221-03 approved num_ctx=6144 headroom",
        dry_run=True,
    )
    assert summary["vram_cap_override"] is True
    mf = json.loads((out_ok / "prereg_manifest.json").read_text(encoding="utf-8"))
    assert mf["protocol"]["vram_cap_override"] is True
    assert mf["protocol"]["vram_override_reason"] == "AUD-20261221-03 approved num_ctx=6144 headroom"
    assert summary["gate_evaluation"]["gate_runtime_integrity_and_vram"]["vram_cap_override"] is True


def test_sanitize_parent_for_prompt_caps_lengths_without_mutating_archive() -> None:
    huge_code = "x = 1\n" * 2000
    huge_assert = "assert solve('" + ("A" * 5000) + "') == 'B'"
    huge_err = "ValueError: " + ("E" * 1000)
    parent = {
        "code": huge_code,
        "public_pass_rate": 25.0,
        "error": huge_err,
        "traces": [
            {"ok": False, "assert_src": huge_assert, "error_type": "AssertionError", "error_msg": huge_err},
        ],
    }
    sanitized = s3._sanitize_parent_for_prompt(parent)
    assert sanitized is not None
    assert len(sanitized["code"]) <= s3.MAX_PARENT_CODE_CHARS
    assert len(sanitized["error"]) <= s3.MAX_TRACE_ERROR_CHARS
    assert len(sanitized["traces"][0]["assert_src"]) <= s3.MAX_TRACE_ASSERT_CHARS
    assert len(sanitized["traces"][0]["error_msg"]) <= s3.MAX_TRACE_ERROR_CHARS
    # Original archive entry is untouched
    assert len(parent["code"]) == len(huge_code)
    assert len(parent["traces"][0]["assert_src"]) == len(huge_assert)
    assert s3._sanitize_parent_for_prompt(None) is None


def test_verify_dataset_manifest_hygiene_rejects_v1_contaminated_manifest(tmp_path: Path) -> None:
    ds_path = tmp_path / "lcb_stage3_sealed.json"
    ds_bytes = json.dumps({"tasks": _make_dummy_tasks(2)}, indent=2).encode("utf-8")
    ds_path.write_bytes(ds_bytes)
    ds_sha = s3._sha256_bytes(ds_bytes)

    # 1. Missing manifest fails closed
    with pytest.raises(FileNotFoundError, match="No manifest_"):
        s3._verify_dataset_manifest_hygiene(ds_path)

    # 2. v1-style contaminated manifest (missing_exclude_files non-empty) fails closed
    mf_path = tmp_path / "manifest_m2_v15_stage3_lcb.json"
    v1_bad_mf = {
        "dataset_file": "lcb_stage3_sealed.json",
        "dataset_sha256": ds_sha,
        "exclude_sources_checked": [],
        "missing_exclude_files": ["data/external_benchmarks/leetcode_test_mh_sealed.json"],
        "zero_overlap_verified": False,
    }
    mf_path.write_text(json.dumps(v1_bad_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="missing_exclude_files"):
        s3._verify_dataset_manifest_hygiene(ds_path)

    # 3. Also blocks confirm-mode run_stage3_confirm before any LLM call
    with pytest.raises(ValueError, match="missing_exclude_files"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            output_dir=tmp_path / "confirm_blocked",
            n_tasks=2,
            dry_run=False,
            canary=False,
        )

    # 4. Fewer than 7 exclude_sources_checked fails closed
    mf_few = {
        "dataset_file": "lcb_stage3_sealed.json",
        "dataset_sha256": ds_sha,
        "exclude_sources_checked": [f"src_{i}.json" for i in range(6)],
        "missing_exclude_files": [],
        "zero_overlap_verified": True,
    }
    mf_path.write_text(json.dumps(mf_few), encoding="utf-8")
    with pytest.raises(ValueError, match="exclude_sources_checked"):
        s3._verify_dataset_manifest_hygiene(ds_path)

    # 5. Valid v2 manifest passes hygiene check and --prereg-only succeeds without Ollama
    mf_good = {
        "dataset_file": "lcb_stage3_sealed.json",
        "dataset_sha256": ds_sha,
        "exclude_sources_checked": [f"src_{i}.json" for i in range(7)],
        "missing_exclude_files": [],
        "zero_overlap_verified": True,
    }
    mf_path.write_text(json.dumps(mf_good), encoding="utf-8")
    loaded = s3._verify_dataset_manifest_hygiene(ds_path)
    assert loaded["zero_overlap_verified"] is True

    prereg_dir = tmp_path / "prereg_only_out"
    rc = s3.main([
        "--dataset", str(ds_path),
        "--output-dir", str(prereg_dir),
        "--n-tasks", "2",
        "--prereg-only",
    ])
    assert rc == 0
    assert (prereg_dir / "prereg_manifest.json").exists()
    assert not (prereg_dir / "checkpoint.jsonl").exists()


def test_ollama_client_payload_options_stop_completion_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = [
        # 1. Normal stop after "\n``` " with trailing spaces -> rstrip() + "\n```"
        {
            "response": "```python\nclass Solution:\n    def solve(self, x):\n        return x   \n   ",
            "thinking": "",
            "done_reason": "stop",
            "eval_count": 24,
            "prompt_eval_count": 120,
        },
        # 2. Thinking leak in both `thinking` field and `<think>` tag + length truncation
        {
            "response": "<think>hidden</think>\n```python\ndef f(x):\n    return x\n```",
            "thinking": "internal_chain_of_thought",
            "done_reason": "length",
            "eval_count": 3072,
            "prompt_eval_count": 200,
        },
        # 3. Explicit penalty override & empty system_prompt
        {
            "response": "```python\ndef g(x):\n    return x\n```\n",
            "thinking": "",
            "done_reason": "stop",
            "eval_count": 16,
            "prompt_eval_count": 100,
        },
    ]

    class _FakeResp:
        def __init__(self, payload_obj: dict[str, Any]) -> None:
            self._raw = json.dumps(payload_obj).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        _ = timeout
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(responses.pop(0))

    monkeypatch.setattr(s3, "query_gpu_vram_mib", lambda: 2048)
    monkeypatch.setattr(s3.urllib.request, "urlopen", _fake_urlopen)

    client = s3.Stage3OllamaClient()

    # Call 1: verify system prompt sent, None sampling/penalty options omitted, think=False, stop completion
    text1, meta1 = client.generate("Solve task", step_idx=0, seed=400000)
    assert len(captured_payloads) == 1
    sent1 = captured_payloads[0]
    assert sent1["think"] is False
    assert sent1["system"] == s3.DEFAULT_SYSTEM_PROMPT
    opts1 = sent1["options"]
    for omitted_key in ("repeat_penalty", "repeat_last_n", "presence_penalty", "top_p", "top_k"):
        assert omitted_key not in opts1
    assert opts1["stop"] == [
        "\n```\n",
        "\n```\r\n",
        "\n``` ",
        "\n```\t",
        "<|im_end|>",
        "<|endoftext|>",
    ]
    assert text1.endswith("return x\n```")
    extracted = s3._extract_v10_code(text1)
    assert "def solve(self, x):" in extracted
    assert meta1["thinking_chars"] == 0
    assert meta1["response_chars"] == len(text1)
    assert meta1["has_think_tag"] is False
    assert meta1["truncated_output"] is False

    # Call 2: verify thinking_chars, has_think_tag, and truncated_output_errors tracking
    text2, meta2 = client.generate("Solve task 2", step_idx=1, seed=500003)
    assert meta2["thinking_chars"] == len("internal_chain_of_thought")
    assert meta2["response_chars"] == len(text2)
    assert meta2["has_think_tag"] is True
    assert meta2["truncated_output"] is True
    assert client.truncated_output_errors == 1
    assert client.truncation_errors == 1

    # Call 3: explicit non-None options are included; empty system_prompt omits "system"
    explicit_client = s3.Stage3OllamaClient(
        repeat_penalty=1.1,
        top_k=20,
        system_prompt="",
    )
    _, _ = explicit_client.generate("Solve task 3", step_idx=0, seed=400000)
    sent3 = captured_payloads[2]
    assert "system" not in sent3
    opts3 = sent3["options"]
    assert opts3["repeat_penalty"] == 1.1
    assert opts3["top_k"] == 20
    for omitted_key in ("repeat_last_n", "presence_penalty", "top_p"):
        assert omitted_key not in opts3


def test_prereg_manifest_pins_sampling_params_and_detects_tamper(tmp_path: Path) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=2)
    out_dir = tmp_path / "prereg_sampling"
    s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=out_dir,
        n_tasks=2,
        budget_llm=2,
        dry_run=True,
    )
    manifest_path = out_dir / "prereg_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    proto = manifest["protocol"]
    assert proto["think"] is False
    assert proto["repeat_penalty"] is None
    assert proto["repeat_last_n"] is None
    assert proto["presence_penalty"] is None
    assert proto["top_p"] is None
    assert proto["top_k"] is None
    assert proto["system_prompt"] == s3.DEFAULT_SYSTEM_PROMPT
    assert proto["stop"] == list(s3.DEFAULT_STOP)

    # Changing repeat_penalty on --resume must fail closed
    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=out_dir,
            n_tasks=2,
            budget_llm=2,
            repeat_penalty=1.2,
            dry_run=True,
            resume=True,
        )

    # Changing top_k on --resume must fail closed
    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=out_dir,
            n_tasks=2,
            budget_llm=2,
            top_k=40,
            dry_run=True,
            resume=True,
        )

    # Changing system_prompt on --resume must fail closed
    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=out_dir,
            n_tasks=2,
            budget_llm=2,
            system_prompt="modified system prompt",
            dry_run=True,
            resume=True,
        )


def test_thinking_leak_and_truncated_output_aggregation(tmp_path: Path) -> None:
    class _TelemetryProposer:
        def __init__(self) -> None:
            self.peak_vram_mib = 1500
            self.total_calls = 0
            self.http_errors = 0
            self.truncation_errors = 0

        def generate(
            self,
            prompt: str,
            step_idx: int,
            seed: int,
            *,
            temperature_override: float | None = None,
        ) -> tuple[str, dict[str, Any]]:
            _ = (prompt, seed, temperature_override)
            self.total_calls += 1
            if step_idx == 0:
                resp = "<think>leak</think>\n```python\nclass Solution:\n    def solve(self, x):\n        return x + 1\n```\n"
                return resp, {
                    "http_error": "",
                    "truncated_input": False,
                    "truncated_output": True,
                    "eval_count": 3072,
                    "prompt_eval_count": 100,
                    "done_reason": "length",
                    "thinking_chars": 42,
                    "response_chars": len(resp),
                    "has_think_tag": True,
                }
            resp = "```python\nclass Solution:\n    def solve(self, x):\n        return x\n```\n"
            return resp, {
                "http_error": "",
                "truncated_input": False,
                "truncated_output": False,
                "eval_count": 20,
                "prompt_eval_count": 120,
                "done_reason": "stop",
                "thinking_chars": 0,
                "response_chars": len(resp),
                "has_think_tag": False,
            }

    meta_code, _ = s3._load_meta_graph_code(s3.DEFAULT_META_GRAPH_PATH)
    task = _make_dummy_tasks(1)[0]
    row = s3._run_single_task_arm(
        task=task,
        task_idx=0,
        arm="0000",
        meta_code=meta_code,
        proposer=_TelemetryProposer(),
        budget_llm=2,
        seed_base=400000,
        explore_temperature=0.55,
        rpc_timeout_sec=4.0,
        public_timeout_sec=2.0,
        hidden_timeout_sec=4.0,
        dry_run=True,
    )
    assert row["max_thinking_chars"] == 42
    assert row["thinking_leak_calls"] == 1
    assert row["truncated_output_errors"] == 1
    assert row["truncation_errors"] == 1

    # Summary aggregation in dry_run exposes max_thinking_chars & thinking_leak_calls
    ds_path = _write_dummy_dataset(tmp_path, n=2)
    out_dir = tmp_path / "telemetry_summary"
    summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=out_dir,
        n_tasks=2,
        budget_llm=2,
        dry_run=True,
    )
    assert summary["max_thinking_chars"] == 0
    assert summary["thinking_leak_calls"] == 0
    for arm in s3.DEFAULT_STAGE3_V2_ARMS:
        assert summary["arms"][arm]["max_thinking_chars"] == 0
        assert summary["arms"][arm]["thinking_leak_calls"] == 0

    # Gate runtime integrity fails closed on truncated_output_errors > 0
    two_arms = ("0000", "0010")
    recs = _make_valid_task_records(2, arms=two_arms)
    recs[0]["arms"]["0000"]["truncated_output_errors"] = 1
    sig_mc = s3.compute_exact_mcnemar([(False, True)] * 10, alpha=0.01)
    g = s3.evaluate_stage3_gates(
        task_records=recs,
        mcnemar=sig_mc,
        expected_n_tasks=2,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g["gate_runtime_integrity_and_vram"]["truncated_output_errors"] == 1
    assert g["gate_runtime_integrity_and_vram"]["passed"] is False


def test_truncated_output_diagnostic_samples_recorded_only_on_truncation(tmp_path: Path) -> None:
    head_marker = "HEAD_" + ("A" * 210)
    tail_marker = ("Z" * 210) + "_TAIL"
    long_trunc_resp = "\n".join(
        [
            "```python",
            f"# {head_marker}",
            "    # repeated comment",
            "    # repeated comment",
            "class Solution:",
            "    def solve(self, x):",
            "        return x",
            f"# {tail_marker}",
        ]
    )

    class _ToggleTruncProposer:
        def __init__(self, *, truncate_step0: bool) -> None:
            self.truncate_step0 = truncate_step0
            self.peak_vram_mib = 1200
            self.total_calls = 0
            self.http_errors = 0
            self.truncation_errors = 0

        def generate(
            self,
            prompt: str,
            step_idx: int,
            seed: int,
            *,
            temperature_override: float | None = None,
        ) -> tuple[str, dict[str, Any]]:
            _ = (prompt, seed, temperature_override)
            self.total_calls += 1
            if self.truncate_step0 and step_idx == 0:
                return long_trunc_resp, {
                    "http_error": "",
                    "truncated_input": False,
                    "truncated_output": True,
                    "eval_count": 3072,
                    "prompt_eval_count": 450,
                    "done_reason": "length",
                    "thinking_chars": 0,
                    "response_chars": len(long_trunc_resp),
                    "has_think_tag": False,
                }
            ok_resp = "```python\nclass Solution:\n    def solve(self, x):\n        return x\n```\n"
            return ok_resp, {
                "http_error": "",
                "truncated_input": False,
                "truncated_output": False,
                "eval_count": 24,
                "prompt_eval_count": 120,
                "done_reason": "stop",
                "thinking_chars": 0,
                "response_chars": len(ok_resp),
                "has_think_tag": False,
            }

    meta_code, _ = s3._load_meta_graph_code(s3.DEFAULT_META_GRAPH_PATH)
    task = _make_dummy_tasks(1)[0]

    # Case 1: Normal non-truncated run does not store truncated_samples
    row_ok = s3._run_single_task_arm(
        task=task,
        task_idx=0,
        arm="0000",
        meta_code=meta_code,
        proposer=_ToggleTruncProposer(truncate_step0=False),
        budget_llm=2,
        seed_base=400000,
        explore_temperature=0.55,
        rpc_timeout_sec=4.0,
        public_timeout_sec=2.0,
        hidden_timeout_sec=4.0,
        dry_run=True,
    )
    assert "truncated_samples" not in row_ok

    # Case 2: Truncated step records diagnostic metadata with all required fields
    row_trunc = s3._run_single_task_arm(
        task=task,
        task_idx=0,
        arm="0010",
        meta_code=meta_code,
        proposer=_ToggleTruncProposer(truncate_step0=True),
        budget_llm=2,
        seed_base=400000,
        explore_temperature=0.55,
        rpc_timeout_sec=4.0,
        public_timeout_sec=2.0,
        hidden_timeout_sec=4.0,
        dry_run=True,
    )
    samples = row_trunc.get("truncated_samples")
    assert isinstance(samples, list) and len(samples) == 1
    sample = samples[0]
    assert sample["task_id"] == task["task_id"]
    assert sample["arm"] == "0010"
    assert sample["eval_count"] == 3072
    assert sample["prompt_eval_count"] == 450
    assert sample["done_reason"] == "length"
    assert sample["total_lines"] == 8
    assert sample["comment_lines"] == 4
    assert sample["dup_ratio"] == pytest.approx(round(1.0 - 7 / 8, 4))
    assert len(sample["head_excerpt"]) == 200
    assert sample["head_excerpt"] == long_trunc_resp[:200]
    assert len(sample["tail_excerpt"]) == 200
    assert sample["tail_excerpt"] == long_trunc_resp[-200:]

    # Case 3: Dry-run summary has empty truncated_samples list when no truncation occurs
    ds_path = _write_dummy_dataset(tmp_path, n=1)
    summary = s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=tmp_path / "no_trunc_summary",
        n_tasks=1,
        budget_llm=2,
        dry_run=True,
    )
    assert summary["truncated_samples"] == []


def test_strip_python_comments_and_sanitize_parent_preserves_strings_and_fallback() -> None:
    assert s3._strip_python_comments("") == ""

    sample_code = (
        "# standalone header comment\n"
        "class Solution:\n"
        "    # indented comment\n"
        "    def solve(self, x):  # inline comment\n"
        '        msg = "keep # hash in string"  # trailing comment\n'
        "\n\n\n\n"
        "        return msg\n"
    )
    stripped = s3._strip_python_comments(sample_code)
    assert "# standalone header comment" not in stripped
    assert "# indented comment" not in stripped
    assert "# inline comment" not in stripped
    assert "# trailing comment" not in stripped
    assert 'msg = "keep # hash in string"' in stripped
    assert "    def solve(self, x):" in stripped
    assert "\n\n\n" not in stripped

    # Fallback on truncated / syntactically broken code (TokenError)
    broken_code = (
        "# top comment\n"
        "def f(x):\n"
        "    # inner comment\n"
        '    s = "unterminated string # still kept\n'
    )
    stripped_broken = s3._strip_python_comments(broken_code)
    assert "# top comment" not in stripped_broken
    assert "# inner comment" not in stripped_broken
    assert '    s = "unterminated string # still kept' in stripped_broken

    # _sanitize_parent_for_prompt strips comments without mutating original parent dict
    parent = {"code": sample_code, "public_pass_rate": 50.0}
    sanitized = s3._sanitize_parent_for_prompt(parent)
    assert sanitized is not None
    assert "# inline comment" not in sanitized["code"]
    assert 'msg = "keep # hash in string"' in sanitized["code"]
    assert parent["code"] == sample_code


def test_evaluate_stage3_gates_truncated_output_rate_and_thinking_leak() -> None:
    two_arms = ("0000", "0010")
    sig_mc = s3.compute_exact_mcnemar([(False, True)] * 10, alpha=0.01)

    # 10 tasks x 2 arms x 2 calls = 40 total_llm_calls (20 per arm)
    base_records = _make_valid_task_records(10, arms=two_arms)

    # 1. truncated_output_errors=2 (1 per arm): total rate = 2/40 = 0.05 <= 0.05, per-arm = 1/20 = 0.05 <= 0.10 -> PASS
    recs_ok = copy.deepcopy(base_records)
    recs_ok[0]["arms"]["0000"]["truncation_errors"] = 1
    recs_ok[0]["arms"]["0000"]["truncated_output_errors"] = 1
    recs_ok[1]["arms"]["0010"]["truncation_errors"] = 1
    recs_ok[1]["arms"]["0010"]["truncated_output_errors"] = 1
    g_ok = s3.evaluate_stage3_gates(
        task_records=recs_ok,
        mcnemar=sig_mc,
        expected_n_tasks=10,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    g3_ok = g_ok["gate_runtime_integrity_and_vram"]
    assert g3_ok["passed"] is True
    assert g3_ok["total_llm_calls"] == 40
    assert g3_ok["unclassified_truncation_errors"] == 0
    assert g3_ok["truncated_output_rate"] == pytest.approx(0.05)
    assert g3_ok["max_truncated_output_rate"] == pytest.approx(0.05)
    assert g3_ok["max_arm_truncated_output_rate"] == pytest.approx(0.05)
    assert g3_ok["max_arm_truncated_output_rate_cap"] == pytest.approx(0.10)
    assert g3_ok["per_arm_truncated_output_rate"] == {"0000": 0.05, "0010": 0.05}
    assert g3_ok["thinking_leak_calls"] == 0

    # 2. Overall rate > 0.05 (3/40 = 0.075) -> FAIL
    recs_high_total = copy.deepcopy(recs_ok)
    recs_high_total[2]["arms"]["0000"]["truncation_errors"] = 1
    recs_high_total[2]["arms"]["0000"]["truncated_output_errors"] = 1
    g_high_total = s3.evaluate_stage3_gates(
        task_records=recs_high_total,
        mcnemar=sig_mc,
        expected_n_tasks=10,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g_high_total["gate_runtime_integrity_and_vram"]["passed"] is False

    # 3. Overall <= 0.05, but single arm > 0.10:
    # 4 arms x 10 tasks x 2 calls = 80 total_llm_calls (20 per arm);
    # 3 truncated_output_errors all in arm "0000" -> overall = 3/80 = 0.0375 <= 0.05, arm "0000" = 3/20 = 0.15 > 0.10 -> FAIL
    four_arms = s3.DEFAULT_STAGE3_V2_ARMS
    recs_skew = _make_valid_task_records(10, arms=four_arms)
    for t_i in range(3):
        recs_skew[t_i]["arms"]["0000"]["truncation_errors"] = 1
        recs_skew[t_i]["arms"]["0000"]["truncated_output_errors"] = 1
    g_skew = s3.evaluate_stage3_gates(
        task_records=recs_skew,
        mcnemar=sig_mc,
        expected_n_tasks=10,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        arms=four_arms,
    )
    g3_skew = g_skew["gate_runtime_integrity_and_vram"]
    assert g3_skew["truncated_output_rate"] == pytest.approx(3 / 80)
    assert g3_skew["max_arm_truncated_output_rate"] == pytest.approx(0.15)
    assert g3_skew["passed"] is False

    # 4. truncated_input_errors > 0 -> FAIL
    recs_in = copy.deepcopy(base_records)
    recs_in[0]["arms"]["0000"]["truncation_errors"] = 1
    recs_in[0]["arms"]["0000"]["truncated_input_errors"] = 1
    g_in = s3.evaluate_stage3_gates(
        task_records=recs_in,
        mcnemar=sig_mc,
        expected_n_tasks=10,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g_in["gate_runtime_integrity_and_vram"]["passed"] is False

    # 5. thinking_leak_calls > 0 -> FAIL
    recs_think = copy.deepcopy(base_records)
    recs_think[0]["arms"]["0010"]["thinking_leak_calls"] = 1
    g_think = s3.evaluate_stage3_gates(
        task_records=recs_think,
        mcnemar=sig_mc,
        expected_n_tasks=10,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        arms=two_arms,
    )
    assert g_think["gate_runtime_integrity_and_vram"]["thinking_leak_calls"] == 1
    assert g_think["gate_runtime_integrity_and_vram"]["passed"] is False

    # 6. max_truncated_output_rate=0.0 fails immediately on truncated_output_errors=1
    recs_one = copy.deepcopy(base_records)
    recs_one[0]["arms"]["0000"]["truncation_errors"] = 1
    recs_one[0]["arms"]["0000"]["truncated_output_errors"] = 1
    g_zero_tol = s3.evaluate_stage3_gates(
        task_records=recs_one,
        mcnemar=sig_mc,
        expected_n_tasks=10,
        budget_llm=6,
        seed_base=s3.DEFAULT_SEED_BASE,
        vram_cap_mib=5632,
        peak_vram_mib=3200,
        stop=s3.DEFAULT_STOP,
        max_truncated_output_rate=0.0,
        arms=two_arms,
    )
    assert g_zero_tol["gate_runtime_integrity_and_vram"]["passed"] is False


def test_prereg_manifest_pins_max_truncated_output_rate_and_rejects_resume_change(
    tmp_path: Path,
) -> None:
    ds_path = _write_dummy_dataset(tmp_path, n=2)
    out_dir = tmp_path / "prereg_trunc_rate"
    s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=out_dir,
        n_tasks=2,
        budget_llm=2,
        dry_run=True,
    )
    manifest = json.loads((out_dir / "prereg_manifest.json").read_text(encoding="utf-8"))
    assert manifest["protocol"]["max_truncated_output_rate"] == pytest.approx(
        s3.DEFAULT_MAX_TRUNCATED_OUTPUT_RATE
    )

    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=out_dir,
            n_tasks=2,
            budget_llm=2,
            max_truncated_output_rate=0.02,
            dry_run=True,
            resume=True,
        )


def test_prompt_suffix_symmetry_across_all_four_arms_and_manifest_resume_pinning(
    tmp_path: Path,
) -> None:
    captured_by_arm: dict[str, list[str]] = {}

    class _CaptureProposer:
        def __init__(self, arm: str) -> None:
            self._arm = arm
            self.peak_vram_mib = 1200
            self.total_calls = 0
            self.http_errors = 0
            self.truncation_errors = 0

        def generate(
            self,
            prompt: str,
            step_idx: int,
            seed: int,
            *,
            temperature_override: float | None = None,
        ) -> tuple[str, dict[str, Any]]:
            _ = (step_idx, seed, temperature_override)
            captured_by_arm.setdefault(self._arm, []).append(prompt)
            self.total_calls += 1
            resp = "```python\nclass Solution:\n    def solve(self, x):\n        return x\n```\n"
            return resp, {
                "http_error": "",
                "truncated_input": False,
                "truncated_output": False,
                "eval_count": 20,
                "prompt_eval_count": 100,
                "done_reason": "stop",
                "thinking_chars": 0,
                "response_chars": len(resp),
                "has_think_tag": False,
            }

    meta_code, _ = s3._load_meta_graph_code(s3.DEFAULT_META_GRAPH_PATH)
    task = _make_dummy_tasks(1)[0]
    for arm in s3.DEFAULT_STAGE3_V2_ARMS:
        s3._run_single_task_arm(
            task=task,
            task_idx=0,
            arm=arm,
            meta_code=meta_code,
            proposer=_CaptureProposer(arm),
            budget_llm=2,
            seed_base=400000,
            explore_temperature=0.55,
            rpc_timeout_sec=4.0,
            public_timeout_sec=2.0,
            hidden_timeout_sec=4.0,
            dry_run=True,
        )

    assert set(captured_by_arm.keys()) == set(s3.DEFAULT_STAGE3_V2_ARMS)
    first_prompts = [captured_by_arm[a][0] for a in s3.DEFAULT_STAGE3_V2_ARMS]
    for p in first_prompts:
        assert p.endswith(s3.DEFAULT_PROMPT_SUFFIX)
    assert len(set(first_prompts)) == 1

    # prereg_manifest.json pins prompt_suffix and max_parent_code_chars and fails closed on --resume change
    ds_path = _write_dummy_dataset(tmp_path, n=2)
    out_dir = tmp_path / "prereg_prompt_suffix"
    s3.run_stage3_confirm(
        dataset_path=ds_path,
        meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
        output_dir=out_dir,
        n_tasks=2,
        budget_llm=2,
        dry_run=True,
    )
    manifest = json.loads((out_dir / "prereg_manifest.json").read_text(encoding="utf-8"))
    assert manifest["protocol"]["prompt_suffix"] == s3.DEFAULT_PROMPT_SUFFIX
    assert manifest["protocol"]["max_parent_code_chars"] == 2400

    with pytest.raises(ValueError, match="Preregistration manifest mismatch"):
        s3.run_stage3_confirm(
            dataset_path=ds_path,
            meta_graph_path=s3.DEFAULT_META_GRAPH_PATH,
            output_dir=out_dir,
            n_tasks=2,
            budget_llm=2,
            prompt_suffix="\n\nTampered suffix",
            dry_run=True,
            resume=True,
        )





