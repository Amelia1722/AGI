"""Unit tests for M2-v15 Stage 3 sealed dataset builder (v2 fail-closed deduplication & length caps)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.tools import build_m2_v15_stage3_lcb_sealed as builder


def _make_lcb_rec(
    *,
    qid: str = "9001",
    title: str = "Unique Graph Partition",
    content: str = "Given an undirected weighted graph with n vertices, compute the minimum partition cost.",
    platform: str = "leetcode",
    pub_cases: list[dict[str, Any]] | None = None,
    priv_cases: list[dict[str, Any]] | None = None,
    starter_code: str = "class Solution:\n    def minPartition(self, nums: List[int]) -> int:\n",
    func_name: str = "minPartition",
) -> dict[str, Any]:
    if pub_cases is None:
        pub_cases = [{"input": "[1, 2, 3]", "output": "3", "testtype": "functional"}]
    if priv_cases is None:
        priv_cases = [{"input": "[4, 5, 6]", "output": "9", "testtype": "functional"}]
    return {
        "question_id": qid,
        "question_title": title,
        "question_content": content,
        "platform": platform,
        "difficulty": "medium",
        "contest_date": "2025-03-01",
        "starter_code": starter_code,
        "public_test_cases": json.dumps(pub_cases),
        "private_test_cases": json.dumps(priv_cases),
        "metadata": json.dumps({"func_name": func_name}),
    }


def test_default_output_dir_and_seven_exclude_paths() -> None:
    assert builder.DEFAULT_OUTPUT_DIR == Path("data/external_benchmarks/m2_v15_stage3_lcb_v2")
    assert len(builder.DEFAULT_EXCLUDE_PATHS) == 7
    assert "data/external_benchmarks/m2_v10_algo/leetcode_test_mh_sealed.json" in builder.DEFAULT_EXCLUDE_PATHS
    assert "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json" in builder.DEFAULT_EXCLUDE_PATHS
    assert "data/external_benchmarks/m2_v15_stage3_lcb/lcb_stage3_sealed.json" in builder.DEFAULT_EXCLUDE_PATHS
    assert builder.MAX_PUBLIC_ASSERT_CHARS == 1_200
    assert builder.MAX_HIDDEN_ASSERT_CHARS == 50_000
    assert builder.MAX_SPEC_PROMPT_CHARS == 6_000


def test_load_exclusion_sets_fail_closed_on_missing_or_empty(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError, match="Missing required exclusion source"):
        builder.load_exclusion_sets([missing])

    with pytest.raises(ValueError, match="must not be empty"):
        builder.load_exclusion_sets([])

    empty_file = tmp_path / "empty.json"
    empty_file.write_text(json.dumps({"tasks": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be non-empty"):
        builder.load_exclusion_sets([empty_file])


def test_lc_slug_deduplication_without_title_key_and_boilerplate_prompt(tmp_path: Path) -> None:
    # Mimics m2_v10_benchmarks.py output: only `task_id: "lc_<slug>"`, no `title`/`slug` keys,
    # and fixed boilerplate first line in `spec_prompt`.
    excl_file = tmp_path / "leetcode_train_mh.json"
    excl_payload = [
        {
            "task_id": "lc_maximum-subarray-sum",
            "spec_prompt": (
                "Solve the following algorithmic Python problem:\n\n"
                "Find the contiguous subarray with the largest sum in an integer array nums."
            ),
        },
        {
            "task_id": "lcb_stage3_leetcode_3100",
            "title": "Water Bottles II",
            "spec_prompt": (
                "Problem: Water Bottles II\n\n"
                "You are given two integers numBottles and numExchange representing water bottles."
            ),
        },
    ]
    excl_file.write_text(json.dumps(excl_payload, indent=2), encoding="utf-8")

    excl = builder.load_exclusion_sets([excl_file])
    assert "maximum-subarray-sum" in excl["excluded_ids"]
    assert "maximum subarray sum" in excl["excluded_titles"]
    assert str(excl_file) in excl["exclude_sources_sha256"]
    assert len(excl["exclude_sources_sha256"][str(excl_file)]) == 64

    rec_dup_slug = _make_lcb_rec(
        qid="53",
        title="Maximum Subarray Sum",
        content="Different wording but same title/slug as lc_maximum-subarray-sum.",
    )
    rec_dup_desc = _make_lcb_rec(
        qid="9999",
        title="Totally Renamed Problem",
        content="You are given two integers numBottles and numExchange representing water bottles.",
    )
    rec_clean = _make_lcb_rec(
        qid="9002",
        title="Fresh Disjoint Problem",
        content="Compute the minimum number of operations to make all array elements strictly increasing.",
    )

    ds, mf, _ = builder.build_sealed_dataset(
        [rec_dup_slug, rec_dup_desc, rec_clean],
        excluded_ids=excl["excluded_ids"],
        excluded_titles=excl["excluded_titles"],
        excluded_desc_hashes=excl["excluded_desc_hashes"],
        n_tasks=1,
        seed=42,
        source="unit_test",
        exclude_sources_checked=excl["loaded_files"],
        exclude_sources_sha256=excl["exclude_sources_sha256"],
        missing_exclude_files=excl["missing_files"],
    )
    assert len(ds["tasks"]) == 1
    assert ds["tasks"][0]["task_id"] == "lcb_stage3_leetcode_9002"
    assert mf["excluded_counts"]["duplicate_task_id"] == 1
    assert mf["excluded_counts"]["duplicate_desc_hash"] == 1


def test_length_caps_and_public_hidden_separation() -> None:
    # 1. Oversized public assert (> MAX_PUBLIC_ASSERT_CHARS) is excluded at candidate stage
    big_pub_list = list(range(400))
    rec_big_pub = _make_lcb_rec(
        qid="7001",
        title="Big Public Assert",
        pub_cases=[{"input": json.dumps(big_pub_list), "output": "1", "testtype": "functional"}],
    )
    assert builder.convert_lcb_record(rec_big_pub) is None

    # 2. Oversized spec_prompt (> MAX_SPEC_PROMPT_CHARS) is excluded at candidate stage
    rec_big_spec = _make_lcb_rec(
        qid="7002",
        title="Big Spec Prompt",
        content="A" * (builder.MAX_SPEC_PROMPT_CHARS + 50),
    )
    assert builder.convert_lcb_record(rec_big_spec) is None

    # 3. Large hidden assert (> MAX_PUBLIC_ASSERT_CHARS but <= MAX_HIDDEN_ASSERT_CHARS) is allowed,
    #    and duplicate public case inside private_test_cases is stripped from hidden_test_code.
    rec_ok = _make_lcb_rec(
        qid="7003",
        title="Valid With Large Hidden",
        pub_cases=[{"input": "[1, 2]", "output": "3", "testtype": "functional"}],
        priv_cases=[
            {"input": "[1, 2]", "output": "3", "testtype": "functional"},  # duplicate of public
            {"input": json.dumps(list(range(350))), "output": "99", "testtype": "functional"},
        ],
    )
    task = builder.convert_lcb_record(rec_ok)
    assert task is not None
    builder.validate_task_schema(task)
    assert task["n_public_tests"] == 1
    assert task["n_hidden_tests"] == 1
    assert len(task["public_asserts"][0]) <= builder.MAX_PUBLIC_ASSERT_CHARS
    assert len(task["hidden_test_code"]) > builder.MAX_PUBLIC_ASSERT_CHARS


def test_verify_zero_overlap_pass_and_fail_closed(tmp_path: Path) -> None:
    excl_file = tmp_path / "excl.json"
    excl_file.write_text(
        json.dumps([{"task_id": "lc_two-sum", "spec_prompt": "Solve the following:\nReturn two indices."}]),
        encoding="utf-8",
    )

    clean_task = builder.convert_lcb_record(
        _make_lcb_rec(qid="8001", title="Disjoint Tree Diameter")
    )
    assert clean_task is not None
    report = builder.verify_zero_overlap([clean_task], [excl_file])
    assert report["zero_overlap_verified"] is True
    assert report["overlaps_found"] == 0

    leaked_task = builder.convert_lcb_record(
        _make_lcb_rec(qid="1", title="Two Sum")
    )
    assert leaked_task is not None
    with pytest.raises(AssertionError, match="Zero-overlap verification failed"):
        builder.verify_zero_overlap([clean_task, leaked_task], [excl_file])


def test_builder_dry_run_passes() -> None:
    assert builder.run_dry_run(seed=20261221) == 0
