"""Read-only List-Functions OOD DomainAdapter (manifest_r2_lf.json structural split).

Pure standard-library adapter for Phase M2 Gate G-M2-3 evaluation:
- Verifies immutable SHA-256 entries against data/external_benchmarks/manifest_r2_lf.json.
- Enforces strict structural split:
    - split="train": first 64 tasks (sorted JSONs[:64]) for evolution search.
    - split="holdout": last 64 tasks (sorted JSONs[64:]) blocked unless allow_sealed_eval=True.
- Evaluates candidate `solve(train_examples, test_input) -> list[int]` inside an
  isolated `python -B -X utf8 -I` subprocess with hard timeout.
"""
from __future__ import annotations

import ast
import hashlib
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

DEFAULT_MANIFEST_PATH = Path("data/external_benchmarks/manifest_r2_lf.json")

INITIAL_LIST_SOLVER_CODE = r'''"""Minimal baseline list-function inducer (4 basic hypotheses)."""
from __future__ import annotations


def _try_constant(train_examples):
    outs = [out for _, out in train_examples]
    if outs and all(o == outs[0] for o in outs):
        val = list(outs[0])
        return lambda _x: list(val)
    return None


def _try_basic_ops(train_examples):
    candidates = [
        lambda x: list(x),
        lambda x: list(reversed(x)),
        lambda x: sorted(x),
        lambda x: sorted(x, reverse=True),
    ]
    for fn in candidates:
        ok = True
        for inp, out in train_examples:
            try:
                if fn(list(inp)) != out:
                    ok = False
                    break
            except Exception:
                ok = False
                break
        if ok:
            return fn
    return None


def solve(train_examples: list[tuple[list[int], list[int]]], test_input: list[int]) -> list[int]:
    fn = _try_constant(train_examples)
    if fn is not None:
        return fn(test_input)
    fn = _try_basic_ops(train_examples)
    if fn is not None:
        return fn(test_input)
    return list(test_input)
'''

_SUBPROCESS_EVAL_SCRIPT = r'''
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
    print(json.dumps({"ok": False, "error": "missing_solve"}))
    sys.exit(0)

tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
per_task = {}
crashes = 0
for task in tasks:
    tid = task["id"]
    train_pairs = [(list(p[0]), list(p[1])) for p in task["train"]]
    eval_pairs = [(list(p[0]), list(p[1])) for p in task["eval"]]
    hits = 0
    for inp, target in eval_pairs:
        try:
            pred = solve_fn([(list(a), list(b)) for a, b in train_pairs], list(inp))
            if pred == target:
                hits += 1
        except Exception:
            crashes += 1
    per_task[tid] = 100.0 * float(hits) / float(max(1, len(eval_pairs)))

score = sum(per_task.values()) / float(max(1, len(per_task)))
print(json.dumps({
    "ok": True,
    "score": score,
    "per_task_scores": per_task,
    "crash_count": crashes,
    "timeout_count": 0,
}))
'''


def _parse_int_list(text: str) -> list[int]:
    val = ast.literal_eval(text)
    if not isinstance(val, list):
        raise ValueError(f"Expected list literal, got {type(val).__name__}")
    return [int(x) for x in val]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ListFunctionsOODAdapter(DomainAdapter):
    """Read-only DomainAdapter for data/external_benchmarks/list_functions_r2."""

    def __init__(
        self,
        *,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        split: str = "train",
        allow_sealed_eval: bool = False,
        n_train_examples: int = 8,
        n_eval_examples: int = 8,
        eval_timeout_sec: float = 15.0,
        verify_sha256: bool = True,
        max_stones: int = 3,
    ) -> None:
        if split not in ("train", "holdout"):
            raise ValueError(f"split must be 'train' or 'holdout', got {split!r}")
        if split == "holdout" and not allow_sealed_eval:
            raise PermissionError(
                "Refusing to open list_functions_r2 holdout split without allow_sealed_eval=True"
            )
        if not math.isfinite(eval_timeout_sec) or eval_timeout_sec <= 0:
            raise ValueError("eval_timeout_sec must be finite and > 0")

        mpath = Path(manifest_path)
        base_dir = mpath.parent
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        files_map: dict[str, str] = manifest["files"]
        all_jsons = sorted(k for k in files_map if k.endswith(".json"))
        if len(all_jsons) != 128:
            raise ValueError(f"Expected 128 JSON tasks in manifest, found {len(all_jsons)}")

        selected = all_jsons[:64] if split == "train" else all_jsons[64:]
        tasks: list[dict[str, Any]] = []
        for idx, rel_path in enumerate(selected, start=1):
            fpath = base_dir / rel_path
            if verify_sha256:
                actual = _sha256_file(fpath)
                expected = files_map[rel_path]
                if actual != expected:
                    raise ValueError(f"SHA-256 mismatch for {rel_path}: {actual} != {expected}")
            raw = json.loads(fpath.read_text(encoding="utf-8"))
            exs = raw.get("examples") or []
            if len(exs) < n_train_examples + n_eval_examples:
                raise ValueError(f"Task {rel_path} has insufficient examples: {len(exs)}")
            train_pairs = [
                [_parse_int_list(e["input"]), _parse_int_list(e["target"])]
                for e in exs[:n_train_examples]
            ]
            eval_pairs = [
                [_parse_int_list(e["input"]), _parse_int_list(e["target"])]
                for e in exs[n_train_examples : n_train_examples + n_eval_examples]
            ]
            anon_id = f"{'TR' if split == 'train' else 'HO'}{idx:02d}"
            tasks.append({"id": anon_id, "train": train_pairs, "eval": eval_pairs})

        self._split = split
        self._tasks = sanitize_snapshot(tasks, path="lf_tasks")
        self._eval_timeout_sec = eval_timeout_sec
        self._max_stones = max_stones
        self._manifest_sha256 = _sha256_file(mpath)

    @property
    def manifest_sha256(self) -> str:
        return self._manifest_sha256

    def domain_contract(self) -> dict[str, Any]:
        return {
            "interface": "def solve(train_examples: list[tuple[list[int], list[int]]], test_input: list[int]) -> list[int]",
            "n_tasks": len(self._tasks),
            "examples_per_task": {"train": 8, "eval": 8},
            "constraints": "Pure Python stdlib only, deterministic, fast (<15s total across 64 tasks x 8 evals), zero crashes.",
            "objective": "Induce general input-list -> output-list transformation rules from train_examples and apply to test_input to maximize mean exact-match accuracy (0..100).",
        }

    def initial_candidate(self) -> str:
        return INITIAL_LIST_SOLVER_CODE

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

        with tempfile.TemporaryDirectory(prefix="m2_lf_eval_") as tdir:
            root = Path(tdir)
            runner_path = root / "_eval_lf.py"
            cand_path = root / "candidate.py"
            tasks_path = root / "tasks.json"
            runner_path.write_text(_SUBPROCESS_EVAL_SCRIPT, encoding="utf-8")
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
