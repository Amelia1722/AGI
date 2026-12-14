"""Frozen General Python Benchmark Loaders for Phase M2-v9 (MBPP Sanitized, HumanEval, list_functions, 1D-ARC).

Unifies arbitrary general Python programming benchmarks (strings, math, dicts, tuples, lists,
recursion, data structures, algorithms) under a single universal unit-test task schema:
  {
      "task_id": str,
      "domain": str,                 # "mbpp" | "humaneval" | "list_functions" | "1d_arc"
      "split": str,                  # "train" | "holdout"
      "entry_point": str,            # target Python function name
      "spec_prompt": str,            # natural language spec / signature / examples
      "test_imports": list[str],     # optional stdlib imports needed by assertions
      "public_asserts": list[str],   # public unit-test assertions exposed during solving
      "hidden_test_code": str,       # strictly sealed evaluation code (NEVER exposed during solving)
  }

External standard datasets are fetched once via HTTPS from Hugging Face datasets-server,
persisted under `data/external_benchmarks/m2_v9_general/`, and locked with a SHA-256 manifest.
All sealed holdout loaders raise `PermissionError` unless `allow_sealed_eval=True`.
"""
from __future__ import annotations

import ast
import doctest
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_v5_domains import load_1d_arc_tasks, load_list_functions_tasks

V9_BENCH_DIR = Path("data") / "external_benchmarks" / "m2_v9_general"
V9_MANIFEST_PATH = V9_BENCH_DIR / "manifest_m2_v9_general.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _fetch_hf_split(dataset: str, config: str, split: str, *, page_size: int = 100) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": page_size}
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        with urllib.request.urlopen(url, timeout=30.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows") or []
        if not batch:
            break
        for item in batch:
            rows.append(dict(item["row"]))
        total = int(payload.get("num_rows_total") or 0)
        offset += len(batch)
        if offset >= total:
            break
    return rows


def _extract_entry_point_from_assert(assert_stmt: str, fallback_code: str = "") -> str:
    try:
        tree = ast.parse(assert_stmt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                name = node.func.id
                if name not in ("set", "list", "tuple", "dict", "int", "float", "str", "bool", "abs", "round", "len", "sorted", "math", "all", "any"):
                    return name
    except SyntaxError:
        pass
    if fallback_code:
        try:
            tree = ast.parse(fallback_code)
            funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
            if funcs:
                return funcs[-1]
        except SyntaxError:
            pass
    return "solve"


def _extract_doctest_asserts(prompt: str, entry_point: str) -> list[str]:
    """Parse official doctest examples from a HumanEval docstring into executable `assert` lines."""
    asserts: list[str] = []
    try:
        examples = doctest.DocTestParser().get_examples(prompt)
    except Exception:
        examples = []
    for ex in examples:
        src = (ex.source or "").strip()
        want = (ex.want or "").strip()
        if not src or not want or "\n" in src or "\n" in want:
            continue
        if entry_point not in src:
            continue
        # Only keep clean single-expression equality checks whose LHS and RHS parse validly
        cand = f"assert ({src}) == ({want})"
        try:
            ast.parse(cand)
        except SyntaxError:
            continue
        if cand not in asserts:
            asserts.append(cand)
    return asserts[:4]


def _normalize_mbpp_row(row: dict[str, Any], split_name: str) -> dict[str, Any] | None:
    test_list = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()]
    if len(test_list) < 2:
        return None
    public_asserts = test_list[:1]
    hidden_asserts = test_list[1:]
    entry_point = _extract_entry_point_from_assert(public_asserts[0], str(row.get("code", "")))
    test_imports = [str(im).strip() for im in (row.get("test_imports") or []) if str(im).strip()]
    # Build clean specification prompt with signature hint from public assert (zero solution leakage)
    spec_text = str(row.get("prompt", "")).strip()
    spec_prompt = (
        f"{spec_text}\n\n"
        f"Define a Python function named `{entry_point}` that satisfies the specification.\n"
        f"Example test:\n{public_asserts[0]}"
    )
    return {
        "task_id": f"mbpp_{row.get('task_id')}",
        "domain": "mbpp",
        "split": split_name,
        "entry_point": entry_point,
        "spec_prompt": spec_prompt,
        "test_imports": test_imports,
        "public_asserts": public_asserts,
        "hidden_test_code": "\n".join(hidden_asserts) + "\n",
    }


def _normalize_humaneval_row(row: dict[str, Any]) -> dict[str, Any] | None:
    prompt = str(row.get("prompt", ""))
    entry_point = str(row.get("entry_point", "")).strip()
    test_code = str(row.get("test", ""))
    if not prompt.strip() or not entry_point or not test_code.strip():
        return None
    public_asserts = _extract_doctest_asserts(prompt, entry_point)
    # Require at least 1 parseable public doctest assert so public-test execution works cleanly
    hidden_test_code = test_code.rstrip() + f"\ncheck({entry_point})\n"
    spec_prompt = (
        f"Complete the following Python function `{entry_point}` so it passes all requirements and edge cases:\n\n"
        f"```python\n{prompt.rstrip()}\n```"
    )
    return {
        "task_id": str(row.get("task_id", "")).replace("/", "_"),
        "domain": "humaneval",
        "split": "holdout",
        "entry_point": entry_point,
        "spec_prompt": spec_prompt,
        "test_imports": [],
        "public_asserts": public_asserts,
        "hidden_test_code": hidden_test_code,
    }


def ensure_frozen_v9_benchmarks(bench_dir: Path = V9_BENCH_DIR) -> dict[str, Any]:
    """Download once (if absent) and verify SHA-256 integrity of frozen MBPP + HumanEval datasets."""
    manifest_path = bench_dir / "manifest_m2_v9_general.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, exp_sha in (manifest.get("files") or {}).items():
            fpath = bench_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing frozen benchmark file: {fpath}")
            got_sha = _sha256_file(fpath)
            if got_sha != exp_sha:
                raise RuntimeError(f"Frozen benchmark hash mismatch on {fname}: got={got_sha[:12]} exp={exp_sha[:12]}")
        return manifest

    bench_dir.mkdir(parents=True, exist_ok=True)
    mbpp_train_raw = _fetch_hf_split("google-research-datasets/mbpp", "sanitized", "train")
    mbpp_test_raw = _fetch_hf_split("google-research-datasets/mbpp", "sanitized", "test")
    he_raw = _fetch_hf_split("openai/openai_humaneval", "openai_humaneval", "test")

    mbpp_train = [t for r in mbpp_train_raw if (t := _normalize_mbpp_row(r, "train")) is not None]
    mbpp_test = [t for r in mbpp_test_raw if (t := _normalize_mbpp_row(r, "holdout")) is not None]
    humaneval_all = [t for r in he_raw if (t := _normalize_humaneval_row(r)) is not None]
    # Keep HumanEval tasks with >=1 parseable doctest assert in primary list (and record count transparently)
    humaneval_pub = [t for t in humaneval_all if len(t["public_asserts"]) >= 1]

    files_data = {
        "mbpp_sanitized_train.json": mbpp_train,
        "mbpp_sanitized_test_sealed.json": mbpp_test,
        "humaneval_sealed.json": humaneval_pub,
    }
    file_hashes: dict[str, str] = {}
    for fname, obj in files_data.items():
        fpath = bench_dir / fname
        raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        fpath.write_bytes(raw)
        file_hashes[fname] = _sha256_bytes(raw)

    manifest = {
        "schema": "M2_V9_GENERAL_PYTHON_BENCHMARKS_V1",
        "sources": {
            "mbpp": "google-research-datasets/mbpp (config=sanitized, official train & test splits)",
            "humaneval": "openai/openai_humaneval (config=openai_humaneval, split=test, tasks with >=1 doctest)",
        },
        "counts": {
            "mbpp_sanitized_train": len(mbpp_train),
            "mbpp_sanitized_test_sealed": len(mbpp_test),
            "humaneval_sealed_with_doctest": len(humaneval_pub),
            "humaneval_raw_total": len(humaneval_all),
        },
        "files": file_hashes,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_mbpp_tasks(
    split: str = "train",
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
    bench_dir: Path = V9_BENCH_DIR,
) -> list[dict[str, Any]]:
    if split not in ("train", "holdout"):
        raise ValueError(f"Unsupported split: {split!r}")
    if split == "holdout" and not allow_sealed_eval:
        raise PermissionError("Sealed MBPP holdout blocked unless allow_sealed_eval=True")
    ensure_frozen_v9_benchmarks(bench_dir)
    fname = "mbpp_sanitized_train.json" if split == "train" else "mbpp_sanitized_test_sealed.json"
    tasks = json.loads((bench_dir / fname).read_text(encoding="utf-8"))
    return tasks[: int(limit)] if limit is not None else tasks


def load_humaneval_tasks(
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
    bench_dir: Path = V9_BENCH_DIR,
) -> list[dict[str, Any]]:
    if not allow_sealed_eval:
        raise PermissionError("Sealed HumanEval holdout blocked unless allow_sealed_eval=True")
    ensure_frozen_v9_benchmarks(bench_dir)
    tasks = json.loads((bench_dir / "humaneval_sealed.json").read_text(encoding="utf-8"))
    return tasks[: int(limit)] if limit is not None else tasks


def _wrap_io_pairs_task(t: dict[str, Any]) -> dict[str, Any]:
    pub = [f"assert transform({list(a)!r}) == {list(b)!r}" for a, b in t["train_pairs"]]
    hid = "\n".join(f"assert transform({list(a)!r}) == {list(b)!r}" for a, b in t["eval_pairs"]) + "\n"
    ex_lines = "\n".join(f"Example {i + 1}: input={list(a)} -> output={list(b)}" for i, (a, b) in enumerate(t["train_pairs"]))
    spec = (
        "Write a clean, general Python function `def transform(x: list[int]) -> list[int]:` "
        "that maps every input list of integers to its target output list.\n"
        f"Training examples:\n{ex_lines}"
    )
    return {
        "task_id": str(t["task_id"]),
        "domain": str(t["domain"]),
        "split": str(t["split"]),
        "entry_point": "transform",
        "spec_prompt": spec,
        "test_imports": [],
        "public_asserts": pub,
        "hidden_test_code": hid,
    }


def load_v9_list_functions_tasks(
    split: str = "train",
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
) -> list[dict[str, Any]]:
    raw = load_list_functions_tasks(split=split, limit=limit, allow_sealed_eval=allow_sealed_eval)
    return [_wrap_io_pairs_task(t) for t in raw]


def load_v9_1d_arc_tasks(
    split: str = "holdout",
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
) -> list[dict[str, Any]]:
    raw = load_1d_arc_tasks(split=split, limit=limit, allow_sealed_eval=allow_sealed_eval)
    return [_wrap_io_pairs_task(t) for t in raw]
