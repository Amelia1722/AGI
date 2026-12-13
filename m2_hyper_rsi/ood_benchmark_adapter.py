"""Read-only OOD Program Synthesis DomainAdapter with sealed-file leak guard.

Pure standard-library adapter for evaluating candidate `solve(inp)` programs on
JSON input/output task suites (compatible with unopened OOD benchmarks without
modifying any frozen benchmark asset or leaking sealed hold-outs during tests).
"""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from m2_hyper_rsi.domain_adapter import (
    DomainAdapter,
    sanitize_snapshot,
    validate_eval_report,
)

_SEALED_TOKENS = ("sealed", "holdout")

_EVAL_RUNNER_SCRIPT = r'''
import json
import sys
from pathlib import Path

cand_path = Path(sys.argv[1])
tasks_path = Path(sys.argv[2])

code = cand_path.read_text(encoding="utf-8")
ns = {}
try:
    exec(compile(code, str(cand_path), "exec"), ns)
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"exec_error:{type(exc).__name__}:{exc}"}))
    sys.exit(0)

solve_fn = ns.get("solve")
if not callable(solve_fn):
    print(json.dumps({"ok": False, "error": "missing_solve_callable"}))
    sys.exit(0)

tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
per_task = {}
crashes = 0
for task in tasks:
    tid = str(task["id"])
    pairs = task.get("pairs") or []
    if not pairs:
        per_task[tid] = 0.0
        continue
    hits = 0
    for pair in pairs:
        try:
            pred = solve_fn(pair["input"])
            if pred == pair["output"]:
                hits += 1
        except Exception:
            crashes += 1
    per_task[tid] = 100.0 * float(hits) / float(len(pairs))

score = sum(per_task.values()) / float(max(1, len(per_task)))
print(json.dumps({
    "ok": True,
    "score": score,
    "per_task_scores": per_task,
    "crash_count": crashes,
    "timeout_count": 0,
}))
'''


def _validate_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(tasks):
        if not isinstance(item, dict):
            raise ValueError(f"task[{idx}] must be dict")
        tid = str(item.get("id", f"task_{idx}"))
        if not tid or tid in seen_ids:
            raise ValueError(f"Duplicate or empty task id: {tid!r}")
        seen_ids.add(tid)
        raw_pairs = item.get("pairs")
        if raw_pairs is None:
            raw_pairs = item.get("test") or item.get("examples")
        if not isinstance(raw_pairs, list) or not raw_pairs:
            raise ValueError(f"task {tid!r} must provide non-empty pairs/test/examples")
        clean_pairs: list[dict[str, Any]] = []
        for p_idx, pair in enumerate(raw_pairs):
            if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
                raise ValueError(f"task {tid!r} pair[{p_idx}] must have input and output")
            clean_pairs.append({"input": pair["input"], "output": pair["output"]})
        normalized.append({"id": tid, "pairs": clean_pairs})
    return sanitize_snapshot(normalized, path="ood_tasks")


class ProgramSynthesisOODAdapter(DomainAdapter):
    """Subprocess-isolated read-only DomainAdapter for input/output program synthesis."""

    def __init__(
        self,
        tasks: list[dict[str, Any]],
        *,
        initial_code: str = "def solve(inp):\n    return inp\n",
        eval_timeout_sec: float = 3.0,
        max_stones: int = 3,
    ) -> None:
        if not isinstance(initial_code, str) or not initial_code.strip():
            raise ValueError("initial_code must be a non-empty str")
        if not math.isfinite(eval_timeout_sec) or eval_timeout_sec <= 0:
            raise ValueError("eval_timeout_sec must be finite and > 0")
        if not isinstance(max_stones, int) or isinstance(max_stones, bool) or max_stones < 0:
            raise ValueError("max_stones must be int >= 0")

        self._tasks = _validate_tasks(tasks)
        self._initial_code = initial_code
        self._eval_timeout_sec = eval_timeout_sec
        self._max_stones = max_stones

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        allow_sealed_eval: bool = False,
        initial_code: str = "def solve(inp):\n    return inp\n",
        eval_timeout_sec: float = 3.0,
    ) -> "ProgramSynthesisOODAdapter":
        """Load tasks read-only from JSON, blocking sealed/holdout paths unless explicitly allowed."""
        file_path = Path(path)
        lowered = str(file_path).lower()
        if not allow_sealed_eval and any(tok in lowered for tok in _SEALED_TOKENS):
            raise PermissionError(
                f"Refusing to open sealed/holdout path without allow_sealed_eval=True: {file_path}"
            )
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            tasks = raw.get("tasks") or raw.get("items") or []
        elif isinstance(raw, list):
            tasks = raw
        else:
            raise ValueError("Task JSON must be a list or dict containing 'tasks'")
        return cls(tasks, initial_code=initial_code, eval_timeout_sec=eval_timeout_sec)

    def domain_contract(self) -> dict[str, Any]:
        return {
            "interface": "def solve(inp): -> output",
            "n_tasks": len(self._tasks),
            "objective": "maximize mean exact-match task accuracy (0..100) with zero crashes/timeouts",
        }

    def initial_candidate(self) -> str:
        return self._initial_code

    def evaluate(self, candidate_code: str, budget_state: dict[str, Any]) -> dict[str, Any]:
        zero_tasks = {t["id"]: 0.0 for t in self._tasks}
        try:
            ast.parse(candidate_code)
        except SyntaxError:
            return validate_eval_report(
                {
                    "score": 0.0,
                    "mean_score": 0.0,
                    "per_task_scores": zero_tasks,
                    "crash_count": 1,
                    "timeout_count": 0,
                }
            )

        with tempfile.TemporaryDirectory(prefix="m2_ood_eval_") as tdir:
            root = Path(tdir)
            runner_path = root / "_eval_runner.py"
            cand_path = root / "candidate.py"
            tasks_path = root / "tasks.json"
            runner_path.write_text(_EVAL_RUNNER_SCRIPT, encoding="utf-8")
            cand_path.write_text(candidate_code, encoding="utf-8")
            tasks_path.write_text(json.dumps(self._tasks, ensure_ascii=False), encoding="utf-8")

            try:
                proc = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", "-I", str(runner_path), str(cand_path), str(tasks_path)],
                    capture_output=True,
                    text=True,
                    timeout=self._eval_timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return validate_eval_report(
                    {
                        "score": 0.0,
                        "mean_score": 0.0,
                        "per_task_scores": zero_tasks,
                        "crash_count": 0,
                        "timeout_count": 1,
                    }
                )

        stdout = (proc.stdout or "").strip()
        if proc.returncode != 0 or not stdout:
            return validate_eval_report(
                {
                    "score": 0.0,
                    "mean_score": 0.0,
                    "per_task_scores": zero_tasks,
                    "crash_count": 1,
                    "timeout_count": 0,
                }
            )
        try:
            res = json.loads(stdout.splitlines()[-1])
        except Exception:
            return validate_eval_report(
                {
                    "score": 0.0,
                    "mean_score": 0.0,
                    "per_task_scores": zero_tasks,
                    "crash_count": 1,
                    "timeout_count": 0,
                }
            )

        if not res.get("ok"):
            return validate_eval_report(
                {
                    "score": 0.0,
                    "mean_score": 0.0,
                    "per_task_scores": zero_tasks,
                    "crash_count": 1,
                    "timeout_count": 0,
                }
            )
        return validate_eval_report(
            {
                "score": float(res["score"]),
                "mean_score": float(res["score"]),
                "per_task_scores": res["per_task_scores"],
                "crash_count": int(res["crash_count"]),
                "timeout_count": int(res["timeout_count"]),
            }
        )

    def build_stepping_stones(self, archive: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._max_stones == 0:
            return []
        stones = [
            item
            for item in archive
            if isinstance(item, dict)
            and item.get("is_stepping_stone") is True
            and (item.get("eval") or {}).get("crash_count", 0) == 0
        ]
        return sanitize_snapshot(stones[-self._max_stones :], path="stepping_stones")
