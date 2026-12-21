"""Unit tests for M2-v14 Stage 1 post-candidate user-site hidden-test evaluator."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from m2_hyper_rsi.eval_v14_hidden_fix import eval_v14_hidden_with_user_site
from m2_hyper_rsi.m2_v10_factorial_abi import _extract_v10_code
from m2_hyper_rsi.run_m2_v14_stage1_domain_c_reeval import extract_verified_arm_inputs


def _make_numpy_task() -> dict:
    return {
        "entry_point": "add_one",
        "method_name": "add_one",
        "prelude": "",
        "test_imports": [],
        "hidden_test_code": (
            "import numpy as np\n"
            "assert np.allclose(add_one(4), 5.0)\n"
            "assert np.allclose(add_one(-1), 0.0)\n"
        ),
    }


def test_candidate_external_import_still_ast_rejected() -> None:
    task = _make_numpy_task()
    bad_code = "import numpy as np\ndef add_one(x):\n    return int(np.add(x, 1))\n"
    res = eval_v14_hidden_with_user_site(bad_code, task, timeout_sec=4.0)
    assert res["passed_all"] is False
    assert res["timeout"] is False
    assert "forbidden_import" in res["error"]


def test_candidate_site_import_still_ast_rejected() -> None:
    task = _make_numpy_task()
    bad_code = "import site\ndef add_one(x):\n    return x + 1\n"
    res = eval_v14_hidden_with_user_site(bad_code, task, timeout_sec=4.0)
    assert res["passed_all"] is False
    assert res["timeout"] is False
    assert "forbidden_import" in res["error"]


def test_hidden_test_numpy_succeeds_in_isolated_subprocess() -> None:
    task = _make_numpy_task()
    good_code = "import math\ndef add_one(x):\n    return int(math.floor(x)) + 1\n"
    res = eval_v14_hidden_with_user_site(good_code, task, timeout_sec=4.0)
    assert res == {"passed_all": True, "error": "", "timeout": False}


def test_hidden_test_numpy_detects_wrong_candidate() -> None:
    task = _make_numpy_task()
    wrong_code = "def add_one(x):\n    return x + 2\n"
    res = eval_v14_hidden_with_user_site(wrong_code, task, timeout_sec=4.0)
    assert res["passed_all"] is False
    assert res["timeout"] is False
    assert "AssertionError" in res["error"]


def test_hidden_test_with_injected_helper_and_numpy() -> None:
    task = _make_numpy_task()
    helper_code = "def _inc(v):\n    return v + 1\n"
    cand_code = "def add_one(x):\n    return _inc(x)\n"
    res = eval_v14_hidden_with_user_site(cand_code, task, helpers_code=helper_code, timeout_sec=4.0)
    assert res == {"passed_all": True, "error": "", "timeout": False}


def test_extract_verified_arm_inputs_rejects_hash_mismatch(tmp_path: Path) -> None:
    wal_dir = tmp_path / "wal"
    wal_dir.mkdir()
    code_text = "def add_one(x):\n    return x + 1\n"
    wal_rec = {
        "op": "LLM_COMPLETE",
        "payload": {
            "entry": {
                "cache_key": "ck_0",
                "response_text": f"```python\n{code_text}```",
            }
        },
    }
    (wal_dir / "block_00_wal.jsonl").write_text(json.dumps(wal_rec) + "\n", encoding="utf-8")

    empty_sha = hashlib.sha256(b"").hexdigest()
    extracted_code = _extract_v10_code(wal_rec["payload"]["entry"]["response_text"])
    code_sha = hashlib.sha256(extracted_code.encode("utf-8")).hexdigest()

    def _build_report(eval_code_sha: str, eval_helpers_sha: str) -> dict:
        row = {
            "task_id": "T0",
            "block_id": 0,
            "difficulty": "easy",
            "selected_attempt_idx": 0,
            "injected_helpers_sha256": empty_sha,
            "attempts": [
                {
                    "cache_key": "ck_0",
                    "code_sha256": code_sha,
                    "injected_helpers_sha256": empty_sha,
                    "passed_all_public": True,
                }
            ],
            "hidden_eval": {
                "evaluated_code_sha256": eval_code_sha,
                "injected_helpers_sha256": eval_helpers_sha,
                "timeout_sec": 4.0,
                "passed_all": False,
                "error": "ModuleNotFoundError:No module named 'numpy'",
                "timeout": False,
            },
        }
        return {"arms": {arm: {"per_task": [row]} for arm in ("0000", "0110", "0010", "0100")}}

    with pytest.raises(ValueError, match="CODE_SHA256_MISMATCH"):
        extract_verified_arm_inputs(_build_report("0" * 64, empty_sha), wal_dir)

    with pytest.raises(ValueError, match="HELPERS_SHA256_MISMATCH"):
        extract_verified_arm_inputs(_build_report(code_sha, "f" * 64), wal_dir)
