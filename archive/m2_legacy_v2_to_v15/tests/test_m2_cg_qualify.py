"""Unit tests for Stage 1 model qualification runner (`run_m2_cg_qualify.py`)."""

from __future__ import annotations

import builtins
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import types
from typing import Any

import pytest

from m2_hyper_rsi.m2_cg.adapters.code_adapter import CodeDomainAdapter
from m2_hyper_rsi.m2_cg.contracts import BudgetExceededError, BudgetLedger
from m2_hyper_rsi.m2_cg.run_m2_cg_eval import compute_file_sha256
from m2_hyper_rsi.m2_cg.run_m2_cg_qualify import (
    QualifyConfig,
    _normalize_eos_token_ids,
    create_hf_4bit_generator,
    load_public_tasks_from_json,
    main,
    measure_qualification,
)


def _mock_generate_half_pass(prompt: str, max_new_tokens: int) -> tuple[str, bool]:
    """Pass `solve(a, b)` (with markdown fence) and fail `is_palindrome(s)`."""
    if "solve(" in prompt:
        return "```python\ndef solve(a, b):\n    return a + b\n```", False
    return "def is_palindrome(s):\n    return False\n", False


def _mock_generate_all_pass(prompt: str, max_new_tokens: int) -> tuple[str, bool]:
    if "solve(" in prompt:
        return "def solve(a, b):\n    return a + b\n", False
    return "def is_palindrome(s):\n    return s == s[::-1]\n", False


def _mock_generate_all_fail(prompt: str, max_new_tokens: int) -> tuple[str, bool]:
    if "solve(" in prompt:
        return "def solve(a, b):\n    return -999\n", False
    return "def is_palindrome(s):\n    return False\n", False


def test_measure_qualification_pass() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    res = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_mib_fn=lambda: 4200.0,
    )

    assert res["model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert res["quantization"] == "nf4"
    assert res["num_tasks"] == 2
    assert res["passed_tasks"] == 1
    assert res["truncated_calls"] == 0
    assert res["vram_mib"] == pytest.approx(4200.0)
    assert res["peak_process_allocated_mib"] == pytest.approx(4200.0)
    assert res["peak_process_reserved_mib"] == pytest.approx(4200.0)
    assert res["peak_gpu_total_mib"] == pytest.approx(4200.0)
    assert res["truncation_rate"] == pytest.approx(0.0)
    assert res["base_pass_rate"] == pytest.approx(0.5)
    assert res["eval_leak_count"] == 0
    assert res["budget_violations"] == 0
    assert res["qualification_passed"] is True
    assert res["reasons"] == []
    assert res["prereg_verified"] is None
    assert res["prereg_manifest_sha256"] is None
    assert adapter.eval_leak_count == 0


def test_measure_qualification_fail_vram_exceeded() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    res = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_mib_fn=lambda: 7000.0,
    )

    assert res["qualification_passed"] is False
    assert any("vram_gate_failed" in r for r in res["reasons"])


def test_measure_qualification_dual_vram_gate_pass_and_fail() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    res_pass = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_metrics_fn=lambda: {
            "peak_process_allocated_mib": 6344.67,
            "peak_process_reserved_mib": 6692.00,
            "peak_gpu_total_mib": 8192.86,
        },
    )
    assert res_pass["qualification_passed"] is True
    assert res_pass["vram_mib"] == pytest.approx(6344.67)
    assert res_pass["peak_process_allocated_mib"] == pytest.approx(6344.67)
    assert res_pass["peak_process_reserved_mib"] == pytest.approx(6692.00)
    assert res_pass["peak_gpu_total_mib"] == pytest.approx(8192.86)
    assert res_pass["reasons"] == []

    res_gpu_total_fail = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_metrics_fn=lambda: {
            "peak_process_allocated_mib": 6344.67,
            "peak_process_reserved_mib": 6692.00,
            "peak_gpu_total_mib": 9300.0,
        },
    )
    assert res_gpu_total_fail["qualification_passed"] is False
    assert any("gpu_total_vram_gate_failed" in r for r in res_gpu_total_fail["reasons"])

    res_alloc_fail = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_metrics_fn=lambda: {
            "peak_process_allocated_mib": 6950.0,
            "peak_process_reserved_mib": 7100.0,
            "peak_gpu_total_mib": 8500.0,
        },
    )
    assert res_alloc_fail["qualification_passed"] is False
    assert any("vram_gate_failed" in r for r in res_alloc_fail["reasons"])


def test_measure_qualification_fail_vram_unmeasured_default_zero() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    res = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_mib_fn=None,
    )

    assert res["vram_mib"] == pytest.approx(0.0)
    assert res["qualification_passed"] is False
    assert any("vram_gate_failed" in r for r in res["reasons"])


def test_measure_qualification_fail_truncation_exceeded() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    def _gen_with_trunc(prompt: str, max_new_tokens: int) -> tuple[str, bool]:
        text, _ = _mock_generate_half_pass(prompt, max_new_tokens)
        return text, ("solve(" in prompt)

    res = measure_qualification(
        tasks,
        _gen_with_trunc,
        adapter=adapter,
        config=cfg,
        peak_vram_mib_fn=lambda: 4100.0,
    )

    assert res["truncated_calls"] == 1
    assert res["truncation_rate"] == pytest.approx(0.5)
    assert res["qualification_passed"] is False
    assert any("trunc_gate_failed" in r for r in res["reasons"])


def test_measure_qualification_fail_base_pass_too_low() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    res = measure_qualification(
        tasks,
        _mock_generate_all_fail,
        adapter=adapter,
        config=cfg,
        peak_vram_mib_fn=lambda: 4100.0,
    )

    assert res["base_pass_rate"] == pytest.approx(0.0)
    assert res["qualification_passed"] is False
    assert any("base_pass_gate_failed" in r for r in res["reasons"])


def test_measure_qualification_fail_base_pass_too_high() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    cfg = QualifyConfig()

    res = measure_qualification(
        tasks,
        _mock_generate_all_pass,
        adapter=adapter,
        config=cfg,
        peak_vram_mib_fn=lambda: 4100.0,
    )

    assert res["base_pass_rate"] == pytest.approx(1.0)
    assert res["qualification_passed"] is False
    assert any("base_pass_gate_failed" in r for r in res["reasons"])


def _write_prereg_manifest(tmp_path: Path, *, tamper: bool = False) -> Path:
    data_file = tmp_path / "tasks_spec.txt"
    data_file.write_text("frozen-stage1-spec\n", encoding="utf-8")
    digest = compute_file_sha256(data_file)
    if tamper:
        digest = "0" * 64
    manifest_path = tmp_path / "prereg_manifest.json"
    manifest_path.write_text(
        json.dumps({"files": {"tasks_spec.txt": digest}}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def test_measure_qualification_prereg_valid_and_invalid(tmp_path: Path) -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")

    valid_dir = tmp_path / "ok_case"
    valid_dir.mkdir()
    valid_manifest = _write_prereg_manifest(valid_dir, tamper=False)
    valid_sha = compute_file_sha256(valid_manifest)

    res_ok = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=QualifyConfig(
            prereg_manifest_path=valid_manifest,
            expected_manifest_sha256=valid_sha,
        ),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res_ok["prereg_verified"] is True
    assert res_ok["prereg_manifest_sha256"] == valid_sha
    assert res_ok["qualification_passed"] is True
    assert res_ok["reasons"] == []

    res_sha_mismatch = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=QualifyConfig(
            prereg_manifest_path=valid_manifest,
            expected_manifest_sha256="f" * 64,
        ),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res_sha_mismatch["prereg_verified"] is False
    assert res_sha_mismatch["prereg_manifest_sha256"] == valid_sha
    assert res_sha_mismatch["qualification_passed"] is False
    assert any("manifest_sha256_mismatch" in r for r in res_sha_mismatch["reasons"])

    res_sha_without_manifest = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=QualifyConfig(expected_manifest_sha256=valid_sha),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res_sha_without_manifest["prereg_verified"] is False
    assert res_sha_without_manifest["qualification_passed"] is False

    bad_dir = tmp_path / "bad_case"
    bad_dir.mkdir()
    bad_manifest = _write_prereg_manifest(bad_dir, tamper=True)

    res_bad = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=QualifyConfig(prereg_manifest_path=bad_manifest),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res_bad["prereg_verified"] is False
    assert res_bad["qualification_passed"] is False
    assert any(r.startswith("prereg_failed:") for r in res_bad["reasons"])


def test_cli_dry_run_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_dir = tmp_path / "prereg_ok"
    manifest_dir.mkdir()
    manifest_path = _write_prereg_manifest(manifest_dir, tamper=False)
    manifest_sha = compute_file_sha256(manifest_path)
    out_path = tmp_path / "nested" / "dir" / "qualify_dry.json"

    exit_code = main(
        [
            "--model-id",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "--max-new-tokens",
            "256",
            "--prereg-manifest",
            str(manifest_path),
            "--expected-manifest-sha256",
            manifest_sha,
            "--output",
            str(out_path),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert out_path.is_file()

    written = json.loads(out_path.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert written == printed
    assert written["mode"] == "dry_run"
    assert written["num_tasks"] == 2
    assert written["max_new_tokens"] == 256
    assert written["eval_leak_count"] == 0
    assert written["budget_violations"] == 0
    assert written["prereg_verified"] is True
    assert written["prereg_manifest_sha256"] == manifest_sha
    assert written["prereg_errors"] == []


def test_cli_dry_run_invalid_prereg_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_manifest = tmp_path / "does_not_exist.json"
    exit_code = main(
        [
            "--prereg-manifest",
            str(missing_manifest),
            "--dry-run",
        ]
    )

    assert exit_code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["mode"] == "dry_run"
    assert printed["prereg_verified"] is False
    assert printed["prereg_manifest_sha256"] is None
    assert len(printed["prereg_errors"]) >= 1


def test_cli_dry_run_expected_sha256_mismatch_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_dir = tmp_path / "prereg_mismatch"
    manifest_dir.mkdir()
    manifest_path = _write_prereg_manifest(manifest_dir, tamper=False)

    exit_code = main(
        [
            "--prereg-manifest",
            str(manifest_path),
            "--expected-manifest-sha256",
            "a" * 64,
            "--dry-run",
        ]
    )

    assert exit_code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["prereg_verified"] is False
    assert any("manifest_sha256_mismatch" in e for e in printed["prereg_errors"])


def test_measure_qualification_fail_closed_zero_tasks() -> None:
    adapter = CodeDomainAdapter()
    res = measure_qualification(
        [],
        _mock_generate_half_pass,
        adapter=adapter,
        config=QualifyConfig(min_base_pass_rate=0.0),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res["num_tasks"] == 0
    assert res["qualification_passed"] is False
    assert any("no_tasks_evaluated" in r for r in res["reasons"])


def test_measure_qualification_fail_closed_eval_leak() -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    adapter._eval_leak_count = 1  # simulate runtime leak detection

    res = measure_qualification(
        tasks,
        _mock_generate_half_pass,
        adapter=adapter,
        config=QualifyConfig(),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res["eval_leak_count"] == 1
    assert res["qualification_passed"] is False
    assert any("eval_leak_detected" in r for r in res["reasons"])


def test_measure_qualification_catches_budget_exceeded_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks("dev")
    orig_eval = adapter.evaluate_candidate

    def _raising_eval(
        task: dict[str, Any], candidate_code: str, ledger: BudgetLedger
    ) -> dict[str, Any]:
        if task.get("task_id") == tasks[0].get("task_id"):
            raise BudgetExceededError("max_sandbox_evals", 33, 32)
        return orig_eval(task, candidate_code, ledger)

    monkeypatch.setattr(adapter, "evaluate_candidate", _raising_eval)

    res = measure_qualification(
        tasks,
        _mock_generate_all_pass,
        adapter=adapter,
        config=QualifyConfig(),
        peak_vram_mib_fn=lambda: 4000.0,
    )
    assert res["budget_violations"] == 1
    assert res["passed_tasks"] == 1
    assert res["qualification_passed"] is False
    assert any("budget_violation_detected" in r for r in res["reasons"])


def test_tasks_json_load_and_cli_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks_file = tmp_path / "public_tasks.json"
    tasks_file.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "pub_add",
                        "split": "dev",
                        "prompt": "Write add(a, b).",
                        "entry_point": "add",
                        "public_tests": [{"args": [1, 2], "expected": 3}],
                    },
                    {
                        "task_id": "pub_mul",
                        "split": "dev",
                        "prompt": "Write mul(a, b).",
                        "entry_point": "mul",
                        "public_tests": [{"args": [2, 3], "expected": 6}],
                    },
                    {
                        "task_id": "pub_sub",
                        "split": "dev",
                        "prompt": "Write sub(a, b).",
                        "entry_point": "sub",
                        "public_tests": [{"args": [5, 2], "expected": 3}],
                    },
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    loaded = load_public_tasks_from_json(tasks_file)
    assert len(loaded) == 3
    assert all(t.hidden_tests == () for t in loaded)

    exit_code = main(["--tasks-json", str(tasks_file), "--dry-run"])
    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["num_tasks"] == 3


@pytest.mark.parametrize("bad_split", ["test", "eval_main", "hidden", "private_test", "heldout"])
def test_tasks_json_rejects_forbidden_split(tmp_path: Path, bad_split: str) -> None:
    tasks_file = tmp_path / f"bad_{bad_split}.json"
    tasks_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "leak_task",
                    "split": bad_split,
                    "prompt": "Write f(x).",
                    "entry_point": "f",
                    "public_tests": [{"args": [1], "expected": 1}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Forbidden evaluation split"):
        load_public_tasks_from_json(tasks_file)


def test_tasks_json_rejects_hidden_tests_field(tmp_path: Path) -> None:
    tasks_file = tmp_path / "hidden_payload.json"
    tasks_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "hidden_leak",
                    "split": "dev",
                    "prompt": "Write f(x).",
                    "entry_point": "f",
                    "public_tests": [{"args": [1], "expected": 1}],
                    "hidden_tests": [{"args": [2], "expected": 2}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Forbidden hidden test field"):
        load_public_tasks_from_json(tasks_file)


def test_cli_rejects_forbidden_split() -> None:
    with pytest.raises(ValueError, match="Forbidden evaluation split"):
        main(["--split", "test", "--dry-run"])


def test_normalize_eos_token_ids() -> None:
    assert _normalize_eos_token_ids(2, [2, 151645, 151643]) == {2, 151645, 151643}
    assert _normalize_eos_token_ids(None, (10, True, "bad", 20)) == {10, 20}
    assert _normalize_eos_token_ids(None, None) == set()


def test_create_hf_4bit_generator_missing_bitsandbytes_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "bitsandbytes" or name.startswith("bitsandbytes."):
            raise ImportError("mocked missing bitsandbytes")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        create_hf_4bit_generator("Qwen/Qwen2.5-Coder-7B-Instruct")


def _install_fake_hf_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hf_device_map: dict[str, Any],
    mem_used_mib_seq: list[float],
    reserved_mib_seq: list[float],
    allocated_mib_seq: list[float] | None = None,
    tokenizer_eos: Any = 2,
    gen_config_eos: Any = None,
    generated_tokens: list[int] | None = None,
) -> dict[str, Any]:
    """Install lightweight fake torch/transformers/bitsandbytes modules for CPU unit tests."""
    mib = 1024 * 1024
    total_bytes = 10 * 1024 * mib
    alloc_seq = allocated_mib_seq if allocated_mib_seq is not None else reserved_mib_seq
    state: dict[str, Any] = {
        "from_pretrained_kwargs": None,
        "tokenizer_kwargs": None,
        "reset_peak_called": False,
        "empty_cache_calls": 0,
        "mem_idx": 0,
        "alloc_idx": 0,
        "res_idx": 0,
    }

    class _FakeScalar:
        def __init__(self, val: int) -> None:
            self._val = val

        def item(self) -> int:
            return self._val

    class _FakeTensor1D:
        def __init__(self, vals: list[int]) -> None:
            self._vals = list(vals)
            self.shape = (len(self._vals),)

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, slice):
                return _FakeTensor1D(self._vals[key])
            return _FakeScalar(self._vals[key])

    class _FakeTensor2D:
        def __init__(self, row: list[int]) -> None:
            self._row = list(row)
            self.shape = (1, len(self._row))

        def __getitem__(self, idx: int) -> _FakeTensor1D:
            assert idx == 0
            return _FakeTensor1D(self._row)

    class _FakeBatch(dict[str, Any]):
        def to(self, device: Any) -> _FakeBatch:
            return self

    def _mem_get_info() -> tuple[int, int]:
        idx = min(state["mem_idx"], len(mem_used_mib_seq) - 1)
        state["mem_idx"] += 1
        used_bytes = int(mem_used_mib_seq[idx] * mib)
        return total_bytes - used_bytes, total_bytes

    def _max_memory_allocated() -> int:
        idx = min(state["alloc_idx"], len(alloc_seq) - 1)
        state["alloc_idx"] += 1
        return int(alloc_seq[idx] * mib)

    def _max_memory_reserved() -> int:
        idx = min(state["res_idx"], len(reserved_mib_seq) - 1)
        state["res_idx"] += 1
        return int(reserved_mib_seq[idx] * mib)

    def _reset_peak_memory_stats() -> None:
        state["reset_peak_called"] = True

    def _empty_cache() -> None:
        state["empty_cache_calls"] += 1

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=_mem_get_info,
        max_memory_allocated=_max_memory_allocated,
        max_memory_reserved=_max_memory_reserved,
        reset_peak_memory_stats=_reset_peak_memory_stats,
        empty_cache=_empty_cache,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.no_grad = nullcontext  # type: ignore[attr-defined]

    class _FakeTokenizer:
        eos_token_id = tokenizer_eos
        pad_token_id = None

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeTokenizer:
            state["tokenizer_kwargs"] = kwargs
            return cls()

        def __call__(self, prompt: str, return_tensors: str = "pt") -> _FakeBatch:
            return _FakeBatch({"input_ids": _FakeTensor2D([101, 102])})

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "def solve(a, b):\n    return a + b\n"

    gen_toks = generated_tokens if generated_tokens is not None else [50, 51, 151645]

    class _FakeModel:
        device = "cuda:0"

        def __init__(self) -> None:
            self.hf_device_map = dict(hf_device_map)
            self.generation_config = types.SimpleNamespace(eos_token_id=gen_config_eos)

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeModel:
            state["from_pretrained_kwargs"] = kwargs
            return cls()

        def eval(self) -> _FakeModel:
            return self

        def generate(self, **kwargs: Any) -> _FakeTensor2D:
            return _FakeTensor2D([101, 102, *gen_toks])

    class _FakeBnBConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = _FakeModel  # type: ignore[attr-defined]
    fake_transformers.AutoTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    fake_transformers.BitsAndBytesConfig = _FakeBnBConfig  # type: ignore[attr-defined]

    fake_bnb = types.ModuleType("bitsandbytes")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)
    return state


def test_create_hf_4bit_generator_single_gpu_vram_eos_list_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_hf_stack(
        monkeypatch,
        hf_device_map={"model.embed_tokens": 0, "lm_head": "cuda:0"},
        mem_used_mib_seq=[400.0, 8192.0, 7900.0, 8050.0, 7800.0, 7700.0],
        reserved_mib_seq=[0.0, 6500.0, 6600.0, 6692.0, 6692.0, 6692.0],
        allocated_mib_seq=[0.0, 6200.0, 6250.0, 6344.5, 6344.5, 6344.5],
        tokenizer_eos=151643,
        gen_config_eos=[151643, 151645],
        generated_tokens=[10, 20, 151645],
    )

    with create_hf_4bit_generator("fake/model", max_new_tokens=3) as gen:
        assert state["from_pretrained_kwargs"]["device_map"] == {"": 0}
        assert state["from_pretrained_kwargs"]["dtype"] == "float16"
        assert state["from_pretrained_kwargs"]["low_cpu_mem_usage"] is True
        assert state["from_pretrained_kwargs"]["trust_remote_code"] is False
        assert state["tokenizer_kwargs"]["trust_remote_code"] is False
        assert state["reset_peak_called"] is False
        text, truncated = gen("prompt", 3)
        assert "def solve" in text
        # Generated 3 tokens == limit 3, ended with 151645 from generation_config.eos_token_id list
        assert truncated is False
        metrics = gen.peak_vram_metrics()
        assert metrics["peak_process_allocated_mib"] == pytest.approx(6344.5)
        assert metrics["peak_process_reserved_mib"] == pytest.approx(6692.0)
        assert metrics["peak_gpu_total_mib"] == pytest.approx(8192.0)
        assert gen.peak_vram_mib() == pytest.approx(6344.5)

    assert state["empty_cache_calls"] == 1


def test_create_hf_4bit_generator_rejects_cpu_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_hf_stack(
        monkeypatch,
        hf_device_map={"model.embed_tokens": 0, "model.layers.27": "cpu"},
        mem_used_mib_seq=[400.0, 4200.0],
        reserved_mib_seq=[0.0, 4100.0],
    )

    with pytest.raises(RuntimeError, match="Single-GPU placement violation"):
        create_hf_4bit_generator("fake/model")
    assert state["empty_cache_calls"] == 1


def test_create_hf_4bit_generator_missing_dependency_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers" or name.startswith("transformers."):
            raise ImportError("mocked missing transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    with pytest.raises(RuntimeError, match="transformers"):
        create_hf_4bit_generator("Qwen/Qwen2.5-Coder-7B-Instruct")
