"""Track B (pure-function Python code synthesis) DomainAdapter and Stage 1 qualification gate.

Structurally enforces public/hidden test separation (`EvalLeak == 0`):
- `load_tasks` and `build_initial_blackboard` NEVER expose `hidden_tests`.
- `evaluate_candidate` ONLY executes `public_tests` via `check_task_ast` + `run_in_sandbox`.
- `evaluate_hidden` executes isolated `hidden_tests` and returns aggregate metrics only,
  never exposing hidden test inputs, expected outputs, or raw tracebacks.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import secrets
import time
from typing import Any, Mapping, Optional, Sequence

from m2_hyper_rsi.m2_cg.contracts import (
    Blackboard,
    BudgetLedger,
)
from m2_hyper_rsi.m2_cg.sandbox import (
    ASTCheckResult,
    check_task_ast,
    run_in_sandbox,
)


# Stage 1 Model Qualification Gate thresholds (RFC_M2_CG_UNIFIED_GRAPH §4)
# Scoped exception for frozen 4-bit NF4 inference-only (`torch.no_grad()`, `batch_size=1`):
# Peak Process Allocated <= 6,912 MiB AND Peak GPU Total <= 9,216 MiB.
MAX_VRAM_MIB: float = 6912.0
MAX_GPU_TOTAL_VRAM_MIB: float = 9216.0
MAX_TRUNCATION_RATE: float = 0.02
MIN_BASE_PASS_RATE: float = 0.15
MAX_BASE_PASS_RATE: float = 0.65

_RESULT_MARKER = "M2_CG_EVAL_RESULT:"
_HIDDEN_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {"hidden_tests", "hidden", "private_tests"}
)
_HIDDEN_RESULT_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {"hidden_tests", "hidden", "private_tests", "failures", "ast_violations"}
)


@dataclass(frozen=True)
class ModelQualificationResult:
    """Outcome of the Stage 1 model qualification gate."""

    qualified: bool
    vram_ok: bool
    trunc_ok: bool
    base_pass_ok: bool
    vram_mib: float
    truncation_rate: float
    base_pass_rate: float
    reasons: tuple[str, ...] = ()
    model_name: str = ""
    gpu_total_vram_ok: bool = True
    peak_gpu_total_mib: Optional[float] = None


def evaluate_model_qualification(
    *,
    vram_mib: float,
    truncation_rate: float,
    base_pass_rate: float,
    model_name: str = "",
    max_vram_mib: float = MAX_VRAM_MIB,
    peak_gpu_total_mib: Optional[float] = None,
    max_gpu_total_vram_mib: float = MAX_GPU_TOTAL_VRAM_MIB,
    max_truncation_rate: float = MAX_TRUNCATION_RATE,
    min_base_pass_rate: float = MIN_BASE_PASS_RATE,
    max_base_pass_rate: float = MAX_BASE_PASS_RATE,
) -> ModelQualificationResult:
    """Evaluate Stage 1 model qualification gate.

    Criteria (RFC §4, frozen 4-bit NF4 inference-only dual VRAM gate):
    - `0 < vram_mib <= 6912.0` MiB (Peak Process Allocated)
    - `0 < peak_gpu_total_mib <= 9216.0` MiB (Peak GPU Total, when provided)
    - `0.0 <= truncation_rate <= 0.02` (<= 2.0%)
    - `0.15 <= base_pass_rate <= 0.65` (15% .. 65%)
    """
    reasons: list[str] = []

    vram_val = float(vram_mib)
    trunc_val = float(truncation_rate)
    pass_val = float(base_pass_rate)

    vram_ok = math.isfinite(vram_val) and 0.0 < vram_val <= max_vram_mib
    if not vram_ok:
        reasons.append(f"vram_gate_failed:{vram_val} not in (0, {max_vram_mib}]")

    gpu_total_val: Optional[float] = None
    gpu_total_vram_ok = True
    if peak_gpu_total_mib is not None:
        gpu_total_val = float(peak_gpu_total_mib)
        gpu_total_vram_ok = (
            math.isfinite(gpu_total_val)
            and 0.0 < gpu_total_val <= max_gpu_total_vram_mib
        )
        if not gpu_total_vram_ok:
            reasons.append(
                f"gpu_total_vram_gate_failed:{gpu_total_val} not in (0, {max_gpu_total_vram_mib}]"
            )

    trunc_ok = math.isfinite(trunc_val) and 0.0 <= trunc_val <= max_truncation_rate
    if not trunc_ok:
        reasons.append(
            f"trunc_gate_failed:{trunc_val} not in [0.0, {max_truncation_rate}]"
        )

    base_pass_ok = (
        math.isfinite(pass_val)
        and min_base_pass_rate <= pass_val <= max_base_pass_rate
    )
    if not base_pass_ok:
        reasons.append(
            f"base_pass_gate_failed:{pass_val} not in "
            f"[{min_base_pass_rate}, {max_base_pass_rate}]"
        )

    return ModelQualificationResult(
        qualified=vram_ok and gpu_total_vram_ok and trunc_ok and base_pass_ok,
        vram_ok=vram_ok,
        trunc_ok=trunc_ok,
        base_pass_ok=base_pass_ok,
        vram_mib=vram_val,
        truncation_rate=trunc_val,
        base_pass_rate=pass_val,
        reasons=tuple(reasons),
        model_name=model_name,
        gpu_total_vram_ok=gpu_total_vram_ok,
        peak_gpu_total_mib=gpu_total_val,
    )


@dataclass(frozen=True)
class CodeTask:
    """Pure-function or safe-stdin Python synthesis task with isolated hidden tests."""

    task_id: str
    split: str
    prompt: str
    entry_point: Optional[str]
    public_tests: tuple[Mapping[str, Any], ...]
    hidden_tests: tuple[Mapping[str, Any], ...]
    seed_solution: str = ""
    allow_safe_sys: bool = False
    timeout_sec: float = 2.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        """Return ONLY public fields; hidden_tests are structurally omitted."""
        return {
            "task_id": self.task_id,
            "split": self.split,
            "prompt": self.prompt,
            "entry_point": self.entry_point,
            "public_tests": [deepcopy(dict(t)) for t in self.public_tests],
            "seed_solution": self.seed_solution,
            "allow_safe_sys": self.allow_safe_sys,
            "timeout_sec": self.timeout_sec,
            "metadata": dict(self.metadata),
        }


def default_code_tasks() -> list[CodeTask]:
    """Return lightweight deterministic pure-function tasks for Track B tests."""
    return [
        CodeTask(
            task_id="code_dev_add_0",
            split="dev",
            prompt="Implement `solve(a: int, b: int) -> int` returning `a + b`.",
            entry_point="solve",
            public_tests=(
                {"args": [1, 2], "expected": 3},
                {"args": [0, 5], "expected": 5},
            ),
            hidden_tests=(
                {"args": [-4, 10], "expected": 6},
                {"args": [100, 23], "expected": 123},
            ),
            seed_solution="def solve(a, b):\n    return 0\n",
        ),
        CodeTask(
            task_id="code_dev_is_palindrome_1",
            split="dev",
            prompt="Implement `is_palindrome(s: str) -> bool` checking exact palindrome.",
            entry_point="is_palindrome",
            public_tests=(
                {"args": ["aba"], "expected": True},
                {"args": ["abc"], "expected": False},
            ),
            hidden_tests=(
                {"args": [""], "expected": True},
                {"args": ["racecar"], "expected": True},
                {"args": ["ab"], "expected": False},
            ),
            seed_solution="def is_palindrome(s):\n    return False\n",
        ),
        CodeTask(
            task_id="code_val_stdin_0",
            split="val",
            prompt="Read an integer from stdin and print its double to stdout.",
            entry_point=None,
            public_tests=({"stdin": "21\n", "expected_stdout": "42"},),
            hidden_tests=(
                {"stdin": "0\n", "expected_stdout": "0"},
                {"stdin": "-7\n", "expected_stdout": "-14"},
            ),
            seed_solution="",
            allow_safe_sys=True,
        ),
    ]


def _build_function_harness(
    candidate_code: str,
    entry_point: str,
    test_cases: Sequence[Mapping[str, Any]],
    *,
    result_marker: Optional[str] = None,
) -> str:
    """Build an isolated-namespace runner script with nonce-guarded result marker.

    Defense-in-depth (`AUD-20261223-02`): test expectations are NEVER serialized
    into the subprocess script. The subprocess only executes the candidate on
    `args`/`kwargs` inside a dedicated `types.ModuleType` namespace and returns
    JSON-serialized outputs to the parent process for verification.
    """
    marker = result_marker if result_marker is not None else _RESULT_MARKER
    cases_json = json.dumps(
        [
            {
                "args": list(tc.get("args", [])),
                "kwargs": dict(tc.get("kwargs", {})),
            }
            for tc in test_cases
        ]
    )
    lines = [
        "def _m2_cg_run_isolated_harness():",
        "    import copy as _copy",
        "    import json as _json",
        "    import sys as _sys",
        "    import types as _types",
        "    _real_stdout = _sys.stdout",
        f"    _marker = {marker!r}",
        f"    _candidate_src = {candidate_code!r}",
        f"    _entry_point = {entry_point!r}",
        f"    _cases = _json.loads({cases_json!r})",
        "    _mod = _types.ModuleType('m2_cg_candidate')",
        "    _ns = _mod.__dict__",
        "    try:",
        "        _code_obj = compile(_candidate_src, '<m2_cg_candidate>', 'exec')",
        "        exec(_code_obj, _ns)",
        "    except BaseException as _exc:",
        "        _payload = _json.dumps({'total_count': len(_cases), 'load_error': f'load_error:{type(_exc).__name__}:{_exc}', 'outputs': []})",
        "        _real_stdout.write('\\n' + _marker + _payload + '\\n')",
        "        _real_stdout.flush()",
        "        return",
        "    _entry_fn = _ns.get(_entry_point)",
        "    if not callable(_entry_fn):",
        "        _payload = _json.dumps({'total_count': len(_cases), 'load_error': f'missing_entry_point:{_entry_point}', 'outputs': []})",
        "        _real_stdout.write('\\n' + _marker + _payload + '\\n')",
        "        _real_stdout.flush()",
        "        return",
        "    _outputs = []",
        "    for _idx, _case in enumerate(_cases):",
        "        try:",
        "            _args = _copy.deepcopy(_case['args'])",
        "            _kwargs = _copy.deepcopy(_case['kwargs'])",
        "            _out = _entry_fn(*_args, **_kwargs)",
        "            try:",
        "                _json.dumps(_out)",
        "                _outputs.append({'index': _idx, 'ok': True, 'value': _out})",
        "            except (TypeError, ValueError) as _ser_exc:",
        "                _outputs.append({'index': _idx, 'ok': False, 'error': f'non_serializable_output:{type(_ser_exc).__name__}:{_ser_exc}'})",
        "        except BaseException as _exc:",
        "            _outputs.append({'index': _idx, 'ok': False, 'error': str(_exc)})",
        "    _payload = _json.dumps({'total_count': len(_cases), 'outputs': _outputs})",
        "    _real_stdout.write('\\n' + _marker + _payload + '\\n')",
        "    _real_stdout.flush()",
        "",
        "_m2_cg_run_isolated_harness()",
    ]
    return "\n".join(lines) + "\n"


def _parse_harness_output(
    stdout: str, *, marker: str = _RESULT_MARKER
) -> Optional[dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(marker):
            payload = line[len(marker) :]
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def _contains_forbidden_keys(obj: Any, forbidden: frozenset[str]) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in forbidden:
                return True
            if _contains_forbidden_keys(v, forbidden):
                return True
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if _contains_forbidden_keys(item, forbidden):
                return True
    return False


class CodeDomainAdapter:
    """Track B DomainAdapter with structural public/hidden separation (`EvalLeak == 0`)."""

    domain_id: str = "track_b_code"

    def __init__(self, tasks: Optional[Sequence[CodeTask]] = None) -> None:
        task_list = list(tasks) if tasks is not None else default_code_tasks()
        self._tasks_by_id: dict[str, CodeTask] = {}
        self._hidden_tests_by_id: dict[str, tuple[Mapping[str, Any], ...]] = {}
        self._splits: dict[str, list[CodeTask]] = {}
        self._eval_leak_count: int = 0
        self._hidden_eval_count: int = 0

        for item in task_list:
            if item.task_id in self._tasks_by_id:
                raise ValueError(f"Duplicate CodeTask task_id: '{item.task_id}'")
            self._tasks_by_id[item.task_id] = item
            self._hidden_tests_by_id[item.task_id] = tuple(
                deepcopy(dict(t)) for t in item.hidden_tests
            )
            self._splits.setdefault(item.split, []).append(item)

    @property
    def eval_leak_count(self) -> int:
        """Runtime-verified hidden-test leak counter across all public boundaries (must remain 0)."""
        return self._eval_leak_count

    @property
    def hidden_eval_count(self) -> int:
        """Post-hoc hidden evaluation counter, isolated from search BudgetLedger."""
        return self._hidden_eval_count

    def _verify_no_leak(
        self, payload: Any, *, is_hidden_result: bool = False
    ) -> None:
        """Actively inspect outgoing payloads for forbidden hidden-test key leakage."""
        forbidden = (
            _HIDDEN_RESULT_FORBIDDEN_KEYS
            if is_hidden_result
            else _HIDDEN_FORBIDDEN_KEYS
        )
        if _contains_forbidden_keys(payload, forbidden):
            self._eval_leak_count += 1

    def load_tasks(
        self, split: str, limit: Optional[int] = None
    ) -> Sequence[Mapping[str, Any]]:
        """Load public task dicts only (`hidden_tests` are never included)."""
        items = self._splits.get(split, [])
        if limit is not None:
            items = items[: max(0, limit)]
        public_tasks = [item.to_public_dict() for item in items]
        self._verify_no_leak(public_tasks)
        return public_tasks

    def build_initial_blackboard(self, task: Mapping[str, Any]) -> Blackboard:
        """Build initial Blackboard, stripping any forbidden hidden test keys."""
        sanitized_task = {
            k: deepcopy(v)
            for k, v in task.items()
            if k not in _HIDDEN_FORBIDDEN_KEYS
        }
        bb = Blackboard(
            state={
                "domain_id": self.domain_id,
                "task": sanitized_task,
                "seed_solution": str(sanitized_task.get("seed_solution", "")),
                "archive": [],
                "prior_errors": [],
            }
        )
        self._verify_no_leak(bb.state)
        return bb

    def _extract_code(self, candidate: Any) -> str:
        if isinstance(candidate, str):
            return candidate
        if isinstance(candidate, Mapping):
            if "code" in candidate and isinstance(candidate["code"], str):
                return candidate["code"]
            if "solution" in candidate and isinstance(candidate["solution"], str):
                return candidate["solution"]
        return ""

    def _run_test_suite(
        self,
        code_task: CodeTask,
        candidate_code: str,
        tests: Sequence[Mapping[str, Any]],
        ledger: Optional[BudgetLedger],
        *,
        is_hidden: bool,
    ) -> dict[str, Any]:
        if ledger is not None:
            ledger.record_sandbox_eval(1)
        start_ns = time.perf_counter_ns()

        ast_check: ASTCheckResult = check_task_ast(
            candidate_code, allow_safe_sys=code_task.allow_safe_sys
        )
        if not ast_check.ok:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            if ledger is not None:
                ledger.record_wall_ms(elapsed_ms)
            violations = [f"{v.rule}:{v.message}" for v in ast_check.violations]
            res: dict[str, Any] = {
                "task_id": code_task.task_id,
                "split_evaluated": "hidden" if is_hidden else "public",
                "passed": False,
                "score": 0.0,
                "passed_count": 0,
                "total_count": len(tests),
                "ast_ok": False,
                "timed_out": False,
                "elapsed_ms": round(elapsed_ms, 4),
                "error": "ast_boundary_violation",
                "eval_leak_count": self._eval_leak_count,
            }
            if not is_hidden:
                res["ast_violations"] = violations
                res["failures"] = []
            self._verify_no_leak(res, is_hidden_result=is_hidden)
            res["eval_leak_count"] = self._eval_leak_count
            return res

        if not tests:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            if ledger is not None:
                ledger.record_wall_ms(elapsed_ms)
            res_empty: dict[str, Any] = {
                "task_id": code_task.task_id,
                "split_evaluated": "hidden" if is_hidden else "public",
                "passed": False,
                "score": 0.0,
                "passed_count": 0,
                "total_count": 0,
                "ast_ok": True,
                "timed_out": False,
                "elapsed_ms": round(elapsed_ms, 4),
                "error": "no_tests_configured",
                "eval_leak_count": self._eval_leak_count,
            }
            if not is_hidden:
                res_empty["ast_violations"] = []
                res_empty["failures"] = []
            self._verify_no_leak(res_empty, is_hidden_result=is_hidden)
            res_empty["eval_leak_count"] = self._eval_leak_count
            return res_empty

        passed_count = 0
        total_count = len(tests)
        timed_out = False
        error: Optional[str] = None
        failures: list[dict[str, Any]] = []

        if code_task.entry_point:
            run_marker = f"{_RESULT_MARKER}{secrets.token_hex(16)}:"
            harness = _build_function_harness(
                candidate_code,
                code_task.entry_point,
                tests,
                result_marker=run_marker,
            )
            # Candidate code has already passed `check_task_ast` above; the
            # trusted harness executes it inside an isolated `types.ModuleType`.
            run_res = run_in_sandbox(
                harness,
                timeout_sec=code_task.timeout_sec,
                allow_safe_sys=code_task.allow_safe_sys,
                check_layer="none",
            )
            timed_out = run_res.timed_out
            if run_res.ok:
                parsed = _parse_harness_output(run_res.stdout, marker=run_marker)
                if parsed is not None:
                    raw_total = int(parsed.get("total_count", -1))
                    load_error = parsed.get("load_error")
                    if raw_total != len(tests):
                        error = "invalid_harness_result"
                        passed_count = 0
                    elif load_error:
                        passed_count = 0
                        if not is_hidden:
                            failures.append({"index": -1, "reason": str(load_error)})
                    else:
                        raw_outputs = parsed.get("outputs")
                        if not isinstance(raw_outputs, list) or len(raw_outputs) != len(tests):
                            error = "invalid_harness_result"
                            passed_count = 0
                        else:
                            for idx, (tc, item) in enumerate(zip(tests, raw_outputs)):
                                if not isinstance(item, Mapping) or item.get("index") != idx:
                                    error = "invalid_harness_result"
                                    passed_count = 0
                                    if not is_hidden:
                                        failures = []
                                    break
                                if not item.get("ok", False):
                                    if not is_hidden:
                                        failures.append(
                                            {
                                                "index": idx,
                                                "reason": str(item.get("error", "runtime_error")),
                                            }
                                        )
                                else:
                                    actual = item.get("value")
                                    expected = tc.get("expected")
                                    if actual == expected:
                                        passed_count += 1
                                    elif not is_hidden:
                                        failures.append({"index": idx, "reason": "mismatch"})
                else:
                    error = "missing_harness_result"
            else:
                error = (
                    "timeout"
                    if run_res.timed_out
                    else ("runtime_error" if is_hidden else (run_res.stderr.strip() or "runtime_error"))
                )
        else:
            for idx, tc in enumerate(tests):
                stdin_data = str(tc.get("stdin", ""))
                expected_out = str(tc.get("expected_stdout", "")).strip()
                run_res = run_in_sandbox(
                    candidate_code,
                    stdin_data=stdin_data,
                    timeout_sec=code_task.timeout_sec,
                    allow_safe_sys=code_task.allow_safe_sys,
                    check_layer="task",
                )
                if run_res.timed_out:
                    timed_out = True
                    error = "timeout"
                    if not is_hidden:
                        failures.append({"index": idx, "reason": "timeout"})
                    break
                if not run_res.ok:
                    error = "runtime_error" if is_hidden else (run_res.stderr.strip() or "runtime_error")
                    if not is_hidden:
                        failures.append({"index": idx, "reason": "runtime_error"})
                    continue
                if run_res.stdout.strip() == expected_out:
                    passed_count += 1
                elif not is_hidden:
                    failures.append({"index": idx, "reason": "stdout_mismatch"})

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if ledger is not None:
            ledger.record_wall_ms(elapsed_ms)

        score = (passed_count / total_count) if total_count > 0 else 0.0
        passed = total_count > 0 and passed_count == total_count and not timed_out and error is None

        result: dict[str, Any] = {
            "task_id": code_task.task_id,
            "split_evaluated": "hidden" if is_hidden else "public",
            "passed": passed,
            "score": float(score),
            "passed_count": passed_count,
            "total_count": total_count,
            "ast_ok": True,
            "timed_out": timed_out,
            "elapsed_ms": round(elapsed_ms, 4),
            "error": error,
            "eval_leak_count": self._eval_leak_count,
        }
        if not is_hidden:
            result["ast_violations"] = []
            result["failures"] = failures
        self._verify_no_leak(result, is_hidden_result=is_hidden)
        result["eval_leak_count"] = self._eval_leak_count
        return result

    def evaluate_candidate(
        self,
        task: Mapping[str, Any],
        candidate: Any,
        ledger: BudgetLedger,
    ) -> Mapping[str, Any]:
        """Evaluate candidate strictly against `public_tests` (never touches hidden tests)."""
        task_id = str(task.get("task_id", ""))
        code_task = self._tasks_by_id.get(task_id)
        if code_task is None:
            raise KeyError(f"Unknown Track B task_id: '{task_id}'")
        candidate_code = self._extract_code(candidate)
        return self._run_test_suite(
            code_task,
            candidate_code,
            code_task.public_tests,
            ledger,
            is_hidden=False,
        )

    def evaluate_hidden(
        self,
        task: Mapping[str, Any],
        candidate: Any,
        ledger: Optional[BudgetLedger] = None,
        *,
        hidden_ledger: Optional[BudgetLedger] = None,
    ) -> Mapping[str, Any]:
        """Evaluate candidate against isolated `hidden_tests` (aggregate metrics only).

        Structurally isolated from the search `ledger`: never consumes or mutates
        `ledger`. Pass `hidden_ledger` to account post-hoc hidden evaluation separately,
        or omit it to track via `hidden_eval_count` only.
        """
        task_id = str(task.get("task_id", ""))
        code_task = self._tasks_by_id.get(task_id)
        if code_task is None:
            raise KeyError(f"Unknown Track B task_id: '{task_id}'")
        hidden_tests = self._hidden_tests_by_id[task_id]
        candidate_code = self._extract_code(candidate)
        self._hidden_eval_count += 1
        return self._run_test_suite(
            code_task,
            candidate_code,
            hidden_tests,
            hidden_ledger,
            is_hidden=True,
        )

    def format_feedback(self, eval_result: Mapping[str, Any]) -> Mapping[str, Any]:
        """Format public diagnostic feedback while ensuring zero hidden-test leakage."""
        passed = bool(eval_result.get("passed", False))
        score = float(eval_result.get("score", 0.0))
        is_hidden = eval_result.get("split_evaluated") == "hidden"
        if is_hidden:
            fb_hidden = {
                "passed": passed,
                "score": score,
                "summary": "hidden_passed" if passed else "hidden_failed",
            }
            self._verify_no_leak(fb_hidden, is_hidden_result=True)
            return fb_hidden
        fb_public = {
            "passed": passed,
            "score": score,
            "ast_ok": bool(eval_result.get("ast_ok", True)),
            "timed_out": bool(eval_result.get("timed_out", False)),
            "error": eval_result.get("error"),
            "failures": list(eval_result.get("failures", [])),
            "summary": (
                "public_passed"
                if passed
                else f"public_failed:{eval_result.get('error') or 'test_mismatch'}"
            ),
        }
        self._verify_no_leak(fb_public)
        return fb_public
