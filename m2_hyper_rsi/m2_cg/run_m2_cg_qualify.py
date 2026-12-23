"""Stage 1 real-model qualification gate measurement runner for M2-CG.

Measures a candidate local model against RFC Stage 1 qualification thresholds
(frozen 4-bit NF4 inference-only dual VRAM gate):
- Peak Process Allocated VRAM: `0 < peak_process_allocated_mib <= 6912.0` MiB
- Peak GPU Total VRAM: `0 < peak_gpu_total_mib <= 9216.0` MiB
- Truncation rate: `0.0 <= truncation_rate <= 0.02` (<= 2.0%)
- Base pass rate: `0.15 <= base_pass_rate <= 0.65` (15% .. 65%)
- Optional pre-registration manifest SHA-256 verification.

GPU / Hugging Face dependencies (`torch`, `transformers`, `bitsandbytes`) are
strictly lazy-imported inside `create_hf_4bit_generator` and CUDA helpers so
unit tests and `--dry-run` execute on CPU without GPU access.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Optional, Sequence

from m2_hyper_rsi.m2_cg.adapters.code_adapter import (
    CodeDomainAdapter,
    CodeTask,
    MAX_BASE_PASS_RATE,
    MAX_GPU_TOTAL_VRAM_MIB,
    MAX_TRUNCATION_RATE,
    MAX_VRAM_MIB,
    MIN_BASE_PASS_RATE,
    evaluate_model_qualification,
)
from m2_hyper_rsi.m2_cg.contracts import BudgetExceededError, BudgetLedger
from m2_hyper_rsi.m2_cg.run_m2_cg_eval import (
    PreregManifestVerification,
    load_and_verify_prereg_manifest,
)

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FORBIDDEN_QUALIFY_SPLITS: frozenset[str] = frozenset(
    {
        "test",
        "eval",
        "eval_main",
        "eval_hard",
        "eval_ood",
        "hidden",
        "hidden_test",
        "private",
        "private_test",
        "heldout",
        "held_out",
        "holdout",
        "final",
        "benchmark",
    }
)
_FORBIDDEN_SPLIT_PREFIXES: tuple[str, ...] = (
    "test",
    "eval",
    "hidden",
    "private",
    "heldout",
    "held_out",
    "holdout",
)
_FORBIDDEN_HIDDEN_KEYS: frozenset[str] = frozenset(
    {"hidden_tests", "hidden", "private_tests"}
)
_ALLOWED_GPU0_DEVICES: frozenset[str] = frozenset({"0", "cuda", "cuda:0"})


@dataclass(frozen=True)
class QualifyConfig:
    """Configuration for Stage 1 model qualification measurement."""

    model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    quantization: str = "nf4"
    max_new_tokens: int = 512
    max_vram_mib: float = MAX_VRAM_MIB
    max_gpu_total_vram_mib: float = MAX_GPU_TOTAL_VRAM_MIB
    max_truncation_rate: float = MAX_TRUNCATION_RATE
    min_base_pass_rate: float = MIN_BASE_PASS_RATE
    max_base_pass_rate: float = MAX_BASE_PASS_RATE
    idle_vram_limit_mib: float = 1500.0
    output_path: Optional[str | Path] = None
    prereg_manifest_path: Optional[str | Path] = None
    expected_manifest_sha256: Optional[str] = None


def _extract_python_code(text: str) -> str:
    """Extract fenced Python code block if present; otherwise return raw text."""
    match = _CODE_FENCE_RE.search(text)
    if match is not None:
        return match.group(1)
    return text


def _validate_public_split(split: str) -> str:
    """Reject forbidden evaluation/hidden split names for Stage 1 qualification."""
    cleaned = str(split).strip()
    if not cleaned:
        raise ValueError("Task split must be a non-empty string")
    norm = cleaned.lower()
    if norm in _FORBIDDEN_QUALIFY_SPLITS or norm.startswith(_FORBIDDEN_SPLIT_PREFIXES):
        raise ValueError(
            f"Forbidden evaluation split in Stage 1 qualification: {cleaned!r}"
        )
    return cleaned


def load_public_tasks_from_json(tasks_json_path: str | Path) -> list[CodeTask]:
    """Load public Stage 1 qualification tasks from a JSON file into `CodeTask` objects.

    Rejects any task belonging to a forbidden evaluation/hidden split or containing
    non-empty hidden test payloads.
    """
    path = Path(tasks_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Tasks JSON file not found: {path}")

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw_data, Mapping) and "tasks" in raw_data:
        raw_tasks = raw_data["tasks"]
    else:
        raw_tasks = raw_data

    if not isinstance(raw_tasks, list):
        raise ValueError(
            "Tasks JSON must be a JSON list of task objects or an object with a 'tasks' list"
        )

    tasks: list[CodeTask] = []
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, Mapping):
            raise ValueError(f"Task entry at index {idx} must be a JSON object")

        for hidden_key in _FORBIDDEN_HIDDEN_KEYS:
            if hidden_key in item and item[hidden_key]:
                raise ValueError(
                    f"Forbidden hidden test field {hidden_key!r} present in public "
                    f"qualification task index {idx}"
                )

        task_id = str(item.get("task_id", "")).strip()
        if not task_id:
            raise ValueError(f"Task entry at index {idx} missing non-empty 'task_id'")

        split = _validate_public_split(str(item.get("split", "dev")))

        prompt = item.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"Task '{task_id}' missing string 'prompt'")

        raw_public_tests = item.get("public_tests")
        if not isinstance(raw_public_tests, list) or not all(
            isinstance(tc, Mapping) for tc in raw_public_tests
        ):
            raise ValueError(
                f"Task '{task_id}' must provide 'public_tests' as a list of objects"
            )

        entry_point_raw = item.get("entry_point")
        entry_point = str(entry_point_raw) if entry_point_raw is not None else None

        metadata_raw = item.get("metadata", {})
        if not isinstance(metadata_raw, Mapping):
            raise ValueError(f"Task '{task_id}' 'metadata' must be a JSON object")

        tasks.append(
            CodeTask(
                task_id=task_id,
                split=split,
                prompt=prompt,
                entry_point=entry_point,
                public_tests=tuple(dict(tc) for tc in raw_public_tests),
                hidden_tests=(),
                seed_solution=str(item.get("seed_solution", "")),
                allow_safe_sys=bool(item.get("allow_safe_sys", False)),
                timeout_sec=float(item.get("timeout_sec", 2.0)),
                metadata=dict(metadata_raw),
            )
        )

    return tasks


def _verify_prereg(
    manifest_path: Optional[str | Path],
    expected_sha256: Optional[str] = None,
) -> tuple[Optional[bool], tuple[str, ...], Optional[str]]:
    """Verify optional pre-registration manifest via SHA-256."""
    if manifest_path is None:
        if expected_sha256 is not None:
            return (
                False,
                ("expected_manifest_sha256_provided_without_prereg_manifest",),
                None,
            )
        return None, (), None
    verification: PreregManifestVerification = load_and_verify_prereg_manifest(
        manifest_path,
        expected_sha256=expected_sha256,
    )
    sha_value = verification.file_sha256 if verification.file_sha256 else None
    return verification.ok, verification.errors, sha_value


def _normalize_eos_token_ids(*candidates: Any) -> set[int]:
    """Normalize scalar or iterable EOS token IDs into a deduplicated `set[int]`."""
    eos_ids: set[int] = set()
    for cand in candidates:
        if cand is None or isinstance(cand, bool):
            continue
        if isinstance(cand, int):
            eos_ids.add(cand)
        elif isinstance(cand, (list, tuple, set, frozenset)):
            for item in cand:
                if isinstance(item, int) and not isinstance(item, bool):
                    eos_ids.add(item)
    return eos_ids


def measure_qualification(
    tasks: Sequence[Mapping[str, Any]],
    generate_fn: Callable[[str, int], tuple[str, bool]],
    *,
    adapter: CodeDomainAdapter,
    config: QualifyConfig,
    peak_vram_mib_fn: Optional[Callable[[], float]] = None,
    peak_vram_metrics_fn: Optional[Callable[[], Mapping[str, float]]] = None,
) -> dict[str, Any]:
    """Measure Stage 1 model qualification metrics over public tasks.

    Args:
        tasks: Public task mappings loaded from `adapter.load_tasks(...)`.
        generate_fn: Callable `(prompt, max_new_tokens) -> (text, truncated)`.
        adapter: Track B `CodeDomainAdapter` for public-test evaluation.
        config: Qualification thresholds and metadata.
        peak_vram_mib_fn: Optional zero-arg callable returning peak process
            allocated VRAM in MiB. Used when `peak_vram_metrics_fn` is omitted.
        peak_vram_metrics_fn: Optional zero-arg callable returning a mapping with
            `peak_process_allocated_mib`, `peak_process_reserved_mib`, and
            `peak_gpu_total_mib` in MiB.

    Returns:
        JSON-serializable qualification summary dictionary.
    """
    num_tasks = len(tasks)
    passed_tasks = 0
    truncated_calls = 0
    budget_violations = 0

    for task in tasks:
        prompt = str(task.get("prompt", ""))
        ledger = BudgetLedger()
        before_violations = ledger.budget_violations
        try:
            text, truncated = generate_fn(prompt, config.max_new_tokens)
            if truncated:
                truncated_calls += 1
            candidate_code = _extract_python_code(str(text))
            eval_res = adapter.evaluate_candidate(task, candidate_code, ledger)
        except BudgetExceededError:
            delta = max(1, ledger.budget_violations - before_violations)
            budget_violations += delta
        else:
            budget_violations += max(0, ledger.budget_violations - before_violations)
            if bool(eval_res.get("passed", False)):
                passed_tasks += 1

    truncation_rate = (truncated_calls / num_tasks) if num_tasks > 0 else 0.0
    base_pass_rate = (passed_tasks / num_tasks) if num_tasks > 0 else 0.0
    if peak_vram_metrics_fn is not None:
        vram_metrics = peak_vram_metrics_fn()
        peak_process_allocated_mib = float(
            vram_metrics.get("peak_process_allocated_mib", 0.0)
        )
        peak_process_reserved_mib = float(
            vram_metrics.get("peak_process_reserved_mib", 0.0)
        )
        peak_gpu_total_mib = float(vram_metrics.get("peak_gpu_total_mib", 0.0))
    elif peak_vram_mib_fn is not None:
        peak_process_allocated_mib = float(peak_vram_mib_fn())
        peak_process_reserved_mib = peak_process_allocated_mib
        peak_gpu_total_mib = peak_process_allocated_mib
    else:
        peak_process_allocated_mib = 0.0
        peak_process_reserved_mib = 0.0
        peak_gpu_total_mib = 0.0

    vram_mib = peak_process_allocated_mib
    eval_leak_count = int(adapter.eval_leak_count)

    qual = evaluate_model_qualification(
        vram_mib=vram_mib,
        truncation_rate=truncation_rate,
        base_pass_rate=base_pass_rate,
        model_name=config.model_id,
        max_vram_mib=config.max_vram_mib,
        peak_gpu_total_mib=peak_gpu_total_mib,
        max_gpu_total_vram_mib=config.max_gpu_total_vram_mib,
        max_truncation_rate=config.max_truncation_rate,
        min_base_pass_rate=config.min_base_pass_rate,
        max_base_pass_rate=config.max_base_pass_rate,
    )

    prereg_verified, prereg_errors, prereg_manifest_sha256 = _verify_prereg(
        config.prereg_manifest_path,
        expected_sha256=config.expected_manifest_sha256,
    )
    reasons = list(qual.reasons)
    if num_tasks <= 0:
        reasons.append("no_tasks_evaluated:num_tasks=0")
    if eval_leak_count != 0:
        reasons.append(f"eval_leak_detected:eval_leak_count={eval_leak_count}")
    if budget_violations != 0:
        reasons.append(f"budget_violation_detected:budget_violations={budget_violations}")
    if prereg_verified is False:
        for err in prereg_errors:
            reasons.append(f"prereg_failed:{err}")

    qualification_passed = (
        bool(qual.qualified)
        and (prereg_verified is not False)
        and (num_tasks > 0)
        and (eval_leak_count == 0)
        and (budget_violations == 0)
    )

    return {
        "model_id": config.model_id,
        "quantization": config.quantization,
        "num_tasks": num_tasks,
        "passed_tasks": passed_tasks,
        "truncated_calls": truncated_calls,
        "vram_mib": vram_mib,
        "peak_process_allocated_mib": peak_process_allocated_mib,
        "peak_process_reserved_mib": peak_process_reserved_mib,
        "peak_gpu_total_mib": peak_gpu_total_mib,
        "truncation_rate": truncation_rate,
        "base_pass_rate": base_pass_rate,
        "eval_leak_count": eval_leak_count,
        "budget_violations": budget_violations,
        "qualification_passed": qualification_passed,
        "reasons": reasons,
        "prereg_verified": prereg_verified,
        "prereg_manifest_sha256": prereg_manifest_sha256,
    }


def _sample_cuda_vram_metrics(torch_module: Any) -> dict[str, float]:
    """Sample separated CUDA VRAM metrics in MiB."""
    if not torch_module.cuda.is_available():
        return {
            "peak_process_allocated_mib": 0.0,
            "peak_process_reserved_mib": 0.0,
            "peak_gpu_total_mib": 0.0,
        }
    mib = 1024.0 * 1024.0
    free_bytes, total_bytes = torch_module.cuda.mem_get_info()
    total_used_bytes = max(0, int(total_bytes) - int(free_bytes))
    allocated_bytes = int(torch_module.cuda.max_memory_allocated())
    reserved_bytes = int(torch_module.cuda.max_memory_reserved())
    return {
        "peak_process_allocated_mib": allocated_bytes / mib,
        "peak_process_reserved_mib": reserved_bytes / mib,
        "peak_gpu_total_mib": total_used_bytes / mib,
    }


def _sample_cuda_vram_mib(torch_module: Any) -> float:
    """Return process allocated peak VRAM (`max_memory_allocated`) in MiB."""
    return _sample_cuda_vram_metrics(torch_module)["peak_process_allocated_mib"]


def _get_cuda_peak_vram_metrics() -> dict[str, float]:
    """Return separated peak CUDA VRAM metrics in MiB via lazy torch import."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"PyTorch is required to measure CUDA VRAM: {exc}") from exc
    return _sample_cuda_vram_metrics(torch)


def _get_cuda_peak_vram_mib() -> float:
    """Return peak process allocated CUDA VRAM in MiB via lazy torch import."""
    return _get_cuda_peak_vram_metrics()["peak_process_allocated_mib"]


def _check_idle_vram(idle_limit_mib: float) -> None:
    """Abort before model load if GPU idle VRAM already exceeds the safety limit."""
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used_mib = (total_bytes - free_bytes) / (1024.0 * 1024.0)
    if used_mib > idle_limit_mib:
        raise RuntimeError(
            f"Idle GPU VRAM {used_mib:.1f} MiB exceeds limit {idle_limit_mib:.1f} MiB"
        )


def _validate_single_gpu_device_map(model: Any) -> None:
    """Verify `hf_device_map` (if present) places all modules on GPU 0 without CPU/disk offload."""
    hf_device_map = getattr(model, "hf_device_map", None)
    if not isinstance(hf_device_map, Mapping):
        return
    bad_entries: list[str] = []
    for module_name, dev in hf_device_map.items():
        dev_str = str(dev).strip().lower()
        if dev_str not in _ALLOWED_GPU0_DEVICES:
            bad_entries.append(f"{module_name}={dev!r}")
    if bad_entries:
        raise RuntimeError(
            "Single-GPU placement violation (CPU/disk/non-GPU0 offload detected in "
            f"hf_device_map): {', '.join(bad_entries)}"
        )


class HF4BitGenerator:
    """Callable 4-bit NF4 generator with cumulative peak VRAM tracking and explicit cleanup."""

    def __init__(
        self,
        *,
        torch_module: Any,
        tokenizer: Any,
        model: Any,
        max_new_tokens: int,
        initial_peak_vram_mib: float = 0.0,
        initial_vram_metrics: Optional[Mapping[str, float]] = None,
    ) -> None:
        self._torch = torch_module
        self._tokenizer = tokenizer
        self._model = model
        self._max_new_tokens = int(max_new_tokens)
        metrics = initial_vram_metrics or {}
        self._peak_process_allocated_mib = float(
            metrics.get("peak_process_allocated_mib", initial_peak_vram_mib)
        )
        self._peak_process_reserved_mib = float(
            metrics.get("peak_process_reserved_mib", 0.0)
        )
        self._peak_gpu_total_mib = float(metrics.get("peak_gpu_total_mib", 0.0))
        gen_cfg = getattr(model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        self._eos_ids: set[int] = _normalize_eos_token_ids(
            getattr(tokenizer, "eos_token_id", None),
            gen_eos,
        )
        tok_pad = getattr(tokenizer, "pad_token_id", None)
        if isinstance(tok_pad, int) and not isinstance(tok_pad, bool):
            self._pad_token_id: Optional[int] = tok_pad
        elif self._eos_ids:
            self._pad_token_id = min(self._eos_ids)
        else:
            self._pad_token_id = None
        self._closed = False

    def _update_peak_vram(self) -> dict[str, float]:
        sampled = _sample_cuda_vram_metrics(self._torch)
        if sampled["peak_process_allocated_mib"] > self._peak_process_allocated_mib:
            self._peak_process_allocated_mib = sampled["peak_process_allocated_mib"]
        if sampled["peak_process_reserved_mib"] > self._peak_process_reserved_mib:
            self._peak_process_reserved_mib = sampled["peak_process_reserved_mib"]
        if sampled["peak_gpu_total_mib"] > self._peak_gpu_total_mib:
            self._peak_gpu_total_mib = sampled["peak_gpu_total_mib"]
        return {
            "peak_process_allocated_mib": self._peak_process_allocated_mib,
            "peak_process_reserved_mib": self._peak_process_reserved_mib,
            "peak_gpu_total_mib": self._peak_gpu_total_mib,
        }

    def peak_vram_metrics(self) -> dict[str, float]:
        """Return separated cumulative peak VRAM metrics (MiB)."""
        if not self._closed:
            return self._update_peak_vram()
        return {
            "peak_process_allocated_mib": self._peak_process_allocated_mib,
            "peak_process_reserved_mib": self._peak_process_reserved_mib,
            "peak_gpu_total_mib": self._peak_gpu_total_mib,
        }

    def peak_vram_mib(self) -> float:
        """Return cumulative peak process allocated VRAM (MiB)."""
        return self.peak_vram_metrics()["peak_process_allocated_mib"]

    def __call__(self, prompt: str, max_tokens: Optional[int] = None) -> tuple[str, bool]:
        if self._closed or self._model is None or self._tokenizer is None:
            raise RuntimeError("HF4BitGenerator has already been closed.")
        limit = (
            int(max_tokens)
            if (max_tokens is not None and int(max_tokens) > 0)
            else self._max_new_tokens
        )
        self._update_peak_vram()
        inputs: Any = None
        output_ids: Any = None
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            input_len = int(inputs["input_ids"].shape[-1])
            with self._torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=limit,
                    do_sample=False,
                    pad_token_id=self._pad_token_id,
                )
            self._update_peak_vram()
            generated_ids = output_ids[0][input_len:]
            gen_len = int(generated_ids.shape[-1])
            text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            ended_with_eos = (
                bool(self._eos_ids)
                and gen_len > 0
                and int(generated_ids[-1].item()) in self._eos_ids
            )
            truncated = gen_len >= limit and not ended_with_eos
            return text, truncated
        finally:
            self._update_peak_vram()
            del inputs, output_ids

    def close(self) -> None:
        """Release model/tokenizer references and empty CUDA cache."""
        if self._closed:
            return
        try:
            self._update_peak_vram()
        finally:
            self._model = None
            self._tokenizer = None
            self._closed = True
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()

    def __enter__(self) -> HF4BitGenerator:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def create_hf_4bit_generator(
    model_id: str,
    *,
    max_new_tokens: int = 512,
) -> HF4BitGenerator:
    """Create a 4-bit NF4 Hugging Face generator using lazy imports.

    Enforces single-GPU placement (`device_map={"": 0}`), validates `hf_device_map`
    has no CPU/disk offload, and tracks cumulative peak VRAM from pre-load onward.

    Raises:
        RuntimeError: If `torch`, `transformers`, or `bitsandbytes` are not installed,
            if CUDA is unavailable, or if non-GPU0 offload is detected.
    """
    try:
        import bitsandbytes  # noqa: F401
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "create_hf_4bit_generator requires 'torch', 'transformers', and "
            f"'bitsandbytes': {exc}"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit NF4 model qualification.")

    peak_vram_metrics = _sample_cuda_vram_metrics(torch)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        device_map={"": 0},
    )
    try:
        _validate_single_gpu_device_map(model)
        model.eval()
        post_load_metrics = _sample_cuda_vram_metrics(torch)
        peak_vram_metrics = {
            k: max(peak_vram_metrics[k], post_load_metrics[k])
            for k in peak_vram_metrics
        }
    except Exception:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    return HF4BitGenerator(
        torch_module=torch,
        tokenizer=tokenizer,
        model=model,
        max_new_tokens=max_new_tokens,
        initial_vram_metrics=peak_vram_metrics,
    )


def _write_json_output(output_path: str | Path, payload: Mapping[str, Any]) -> None:
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 model qualification gate measurement runner (M2-CG)."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=QualifyConfig.model_id,
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=QualifyConfig.max_new_tokens,
        help="Maximum generated tokens per task.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        help="Public task split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--tasks-json",
        type=str,
        default=None,
        help="Optional path to public qualification tasks JSON (defaults to built-in tasks).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON qualification report.",
    )
    parser.add_argument(
        "--prereg-manifest",
        type=str,
        default=None,
        help="Optional path to pre-registration manifest JSON for SHA-256 verification.",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest of the pre-registration manifest JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip GPU model loading; output task count and pre-registration check only.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for Stage 1 model qualification."""
    args = _build_arg_parser().parse_args(argv)
    split = _validate_public_split(args.split)
    config = QualifyConfig(
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
        output_path=args.output,
        prereg_manifest_path=args.prereg_manifest,
        expected_manifest_sha256=args.expected_manifest_sha256,
    )

    if args.tasks_json is not None:
        loaded_tasks = load_public_tasks_from_json(args.tasks_json)
        adapter = CodeDomainAdapter(tasks=loaded_tasks)
    else:
        adapter = CodeDomainAdapter()
    tasks = adapter.load_tasks(split)

    if args.dry_run:
        prereg_verified, prereg_errors, prereg_manifest_sha256 = _verify_prereg(
            config.prereg_manifest_path,
            expected_sha256=config.expected_manifest_sha256,
        )
        dry_report: dict[str, Any] = {
            "mode": "dry_run",
            "model_id": config.model_id,
            "quantization": config.quantization,
            "split": split,
            "num_tasks": len(tasks),
            "max_new_tokens": config.max_new_tokens,
            "eval_leak_count": int(adapter.eval_leak_count),
            "budget_violations": 0,
            "prereg_verified": prereg_verified,
            "prereg_manifest_sha256": prereg_manifest_sha256,
            "prereg_errors": list(prereg_errors),
        }
        if config.output_path is not None:
            _write_json_output(config.output_path, dry_report)
        print(json.dumps(dry_report, indent=2, ensure_ascii=False))
        return 1 if prereg_verified is False else 0

    _check_idle_vram(config.idle_vram_limit_mib)
    generate_fn = create_hf_4bit_generator(
        config.model_id,
        max_new_tokens=config.max_new_tokens,
    )
    peak_vram_metrics_fn = getattr(
        generate_fn, "peak_vram_metrics", _get_cuda_peak_vram_metrics
    )
    try:
        report = measure_qualification(
            tasks,
            generate_fn,
            adapter=adapter,
            config=config,
            peak_vram_metrics_fn=peak_vram_metrics_fn,
        )
    finally:
        close_fn = getattr(generate_fn, "close", None)
        if callable(close_fn):
            close_fn()
    if config.output_path is not None:
        _write_json_output(config.output_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["qualification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
