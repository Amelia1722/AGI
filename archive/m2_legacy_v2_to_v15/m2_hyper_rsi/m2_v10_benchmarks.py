"""Frozen Non-Saturated General Algorithmic Python Benchmark Loaders for Phase M2-v10.

Provides pure-JSON, zero-pickle, pure-Python-stdlib frozen external benchmarks with temporal OOD
and high algorithmic headroom (avoiding HumanEval/MBPP 91%+ saturation):
  1. `newfacade/LeetCodeDataset` (official temporal OOD split):
     - Train: historical LeetCode Medium & Hard algorithmic tasks (DP, graphs, greedy, binary search,
       sliding window, trees, math, strings, hash tables, stacks).
     - Sealed Holdout: official post-cutoff `test` split (228 temporal OOD tasks: 101 Medium, 79 Hard, 48 Easy).
  2. `evalplus/mbppplus`: 378 general Python tasks with 80x-stronger hidden edge-case test suites.

All datasets are fetched once via HTTPS, saved as pure JSON under
`data/external_benchmarks/m2_v10_algo/`, and locked with a SHA-256 manifest.
Sealed holdout loaders raise `PermissionError` unless `allow_sealed_eval=True`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

V10_BENCH_DIR = Path("data") / "external_benchmarks" / "m2_v10_algo"
V10_MANIFEST_PATH = V10_BENCH_DIR / "manifest_m2_v10_algo.json"

LEETCODE_STDLIB_PRELUDE = '''from typing import *
from functools import *
from collections import *
from itertools import *
from heapq import *
from bisect import *
from string import *
from operator import *
from math import *
import math
import heapq
import bisect
import collections
import itertools
import functools
import operator
import random
import re
import string

inf = float('inf')

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

def list_node(values: list):
    if not values:
        return None
    head = ListNode(values[0])
    p = head
    for val in values[1:]:
        node = ListNode(val)
        p.next = node
        p = node
    return head

def is_same_list(p1, p2):
    if p1 is None and p2 is None:
        return True
    if not p1 or not p2:
        return False
    return p1.val == p2.val and is_same_list(p1.next, p2.next)

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def tree_node(values: list):
    if not values:
        return None
    root = TreeNode(values[0])
    q = deque([root])
    i = 1
    while q and i < len(values):
        node = q.popleft()
        if i < len(values) and values[i] is not None:
            node.left = TreeNode(values[i])
            q.append(node.left)
        i += 1
        if i < len(values) and values[i] is not None:
            node.right = TreeNode(values[i])
            q.append(node.right)
        i += 1
    return root

def is_same_tree(p, q):
    if not p and not q:
        return True
    if not p or not q:
        return False
    return p.val == q.val and is_same_tree(p.left, q.left) and is_same_tree(p.right, q.right)
'''


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    start_offset: int = 0,
    max_rows: int | None = None,
    page_size: int = 100,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = int(start_offset)
    while True:
        want = page_size if max_rows is None else min(page_size, max_rows - len(rows))
        if want <= 0:
            break
        qs = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": want}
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
        if offset >= total or (max_rows is not None and len(rows) >= max_rows):
            break
    return rows


def _extract_method_name(entry_point: str) -> str:
    ep = str(entry_point or "").strip()
    if "." in ep:
        return ep.split(".")[-1].strip()
    return ep


def _split_check_asserts(test_code: str, ep: str, n_public: int = 2) -> tuple[list[str], str] | None:
    """Split `def check(candidate):` assertions cleanly via AST into disjoint public vs hidden tests."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return None
    check_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            check_fn = node
            break
    if check_fn is None:
        return None
    assert_nodes = [n for n in check_fn.body if isinstance(n, ast.Assert)]
    if len(assert_nodes) < n_public + 3:
        return None
    # Keep all non-assert setup lines inside check() if any (rare)
    if len(assert_nodes) != len(check_fn.body):
        return None

    pub_asserts: list[str] = []
    for an in assert_nodes[:n_public]:
        src = ast.unparse(an)
        src_ep = re.sub(r"\bcandidate\s*\(", f"{ep}(", src)
        try:
            ast.parse(src_ep)
        except SyntaxError:
            return None
        pub_asserts.append(src_ep)

    hid_lines = ["def check(candidate):"]
    for an in assert_nodes[n_public:]:
        hid_lines.append("    " + ast.unparse(an))
    hid_lines.append(f"check({ep})")
    hidden_code = "\n".join(hid_lines) + "\n"
    try:
        ast.parse(hidden_code)
    except SyntaxError:
        return None
    return pub_asserts, hidden_code


def _normalize_leetcode_row(row: dict[str, Any], split_name: str) -> dict[str, Any] | None:
    ep = str(row.get("entry_point") or "").strip()
    starter = str(row.get("starter_code") or "").strip()
    desc = str(row.get("problem_description") or "").strip()
    test_code = str(row.get("test") or "").strip()
    if not ep or not starter or not desc or not test_code:
        return None
    if "ListNode" in starter or "TreeNode" in starter or "is_same_list" in test_code or "is_same_tree" in test_code:
        return None
    if "class Solution" not in starter or "SortedList" in test_code:
        return None

    split_res = _split_check_asserts(test_code, ep, n_public=2)
    if split_res is None:
        return None
    public_asserts, hidden_test_code = split_res

    desc_clean = desc[:2600]
    spec_prompt = (
        f"Solve the following algorithmic Python problem:\n\n{desc_clean}\n\n"
        f"Starter code:\n```python\n{starter}\n```\n\n"
        "Public example tests:\n" + "\n".join(public_asserts)
    )
    return {
        "task_id": f"lc_{row.get('task_id')}",
        "domain": "leetcode_algo",
        "split": split_name,
        "difficulty": str(row.get("difficulty") or "Medium"),
        "estimated_date": str(row.get("estimated_date") or "")[:10],
        "entry_point": ep,
        "method_name": _extract_method_name(ep),
        "starter_code": starter,
        "spec_prompt": spec_prompt,
        "prelude": LEETCODE_STDLIB_PRELUDE,
        "test_imports": [],
        "public_asserts": public_asserts,
        "hidden_test_code": hidden_test_code,
    }


def _normalize_mbppplus_row(row: dict[str, Any]) -> dict[str, Any] | None:
    test_list = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()]
    test_code = str(row.get("test") or "").strip()
    prompt = str(row.get("prompt") or "").strip()
    if len(test_list) < 2 or not test_code or not prompt:
        return None
    pub = test_list[:2]
    ep = "solve"
    try:
        tree = ast.parse(pub[0])
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                if n.func.id not in ("set", "list", "tuple", "dict", "int", "float", "str", "bool", "abs", "round", "len", "sorted", "all", "any"):
                    ep = n.func.id
                    break
    except SyntaxError:
        return None
    if ep == "solve":
        return None
    test_imports = [str(im).strip() for im in (row.get("test_imports") or []) if str(im).strip()]
    # EvalPlus mbppplus `test` defines full hidden assertions or `check(candidate)`
    hidden = test_code.rstrip() + "\n"
    if "def check(" in hidden and f"check({ep})" not in hidden:
        hidden += f"check({ep})\n"
    try:
        ast.parse(hidden)
    except SyntaxError:
        return None
    spec_prompt = (
        f"{prompt}\n\nDefine a Python function named `{ep}` that handles all edge cases.\n"
        "Public example tests:\n" + "\n".join(pub)
    )
    return {
        "task_id": f"mbppplus_{row.get('task_id')}",
        "domain": "mbpp_plus",
        "split": "holdout",
        "difficulty": "Standard",
        "estimated_date": "",
        "entry_point": ep,
        "method_name": ep,
        "starter_code": f"def {ep}(...):",
        "spec_prompt": spec_prompt,
        "prelude": "",
        "test_imports": test_imports,
        "public_asserts": pub,
        "hidden_test_code": hidden,
    }


def ensure_frozen_v10_benchmarks(bench_dir: Path = V10_BENCH_DIR) -> dict[str, Any]:
    """Download once (if absent) and SHA-256 verify frozen LeetCode temporal OOD + EvalPlus MBPP+ datasets."""
    manifest_path = bench_dir / "manifest_m2_v10_algo.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, exp_sha in (manifest.get("files") or {}).items():
            fpath = bench_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing frozen benchmark file: {fpath}")
            got = _sha256_file(fpath)
            if got != exp_sha:
                raise RuntimeError(f"Frozen benchmark hash mismatch on {fname}: got={got[:12]} exp={exp_sha[:12]}")
        return manifest

    bench_dir.mkdir(parents=True, exist_ok=True)
    # Fetch recent historical train rows (offset=2200..2640, 2023-2024 contests, avoiding memorized 2015 classics)
    # and ALL 228 post-cutoff temporal OOD test rows.
    lc_train_raw = _fetch_hf_rows("newfacade/LeetCodeDataset", "default", "train", start_offset=2200, max_rows=441)
    lc_test_raw = _fetch_hf_rows("newfacade/LeetCodeDataset", "default", "test", start_offset=0, max_rows=300)
    mbppplus_raw = _fetch_hf_rows("evalplus/mbppplus", "default", "test", start_offset=0, max_rows=200)

    lc_train_all = [t for r in lc_train_raw if (t := _normalize_leetcode_row(r, "train")) is not None]
    # Order Hard + recent Medium cleanly (stratified alternating Hard/Medium)
    tr_hard = [t for t in lc_train_all if t["difficulty"] == "Hard"]
    tr_med = [t for t in lc_train_all if t["difficulty"] == "Medium"]
    lc_train_mh = [x for pair in zip(tr_hard, tr_med) for x in pair] + tr_hard[len(tr_med):] + tr_med[len(tr_hard):]

    lc_test_all = [t for r in lc_test_raw if (t := _normalize_leetcode_row(r, "holdout")) is not None]
    te_hard = [t for t in lc_test_all if t["difficulty"] == "Hard"]
    te_med = [t for t in lc_test_all if t["difficulty"] == "Medium"]
    lc_test_mh = [x for pair in zip(te_hard, te_med) for x in pair] + te_hard[len(te_med):] + te_med[len(te_hard):]

    mbppplus_tasks = [t for r in mbppplus_raw if (t := _normalize_mbppplus_row(r)) is not None]

    files_data = {
        "leetcode_train_mh.json": lc_train_mh,
        "leetcode_test_mh_sealed.json": lc_test_mh,
        "evalplus_mbppplus_sealed.json": mbppplus_tasks,
    }
    file_hashes: dict[str, str] = {}
    for fname, obj in files_data.items():
        fpath = bench_dir / fname
        raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        fpath.write_bytes(raw)
        file_hashes[fname] = _sha256_bytes(raw)

    manifest = {
        "schema": "M2_V10_ALGO_BENCHMARKS_V1",
        "sources": {
            "leetcode_algo": "newfacade/LeetCodeDataset (pure-stdlib Medium+Hard, official temporal train vs post-cutoff test split)",
            "mbpp_plus": "evalplus/mbppplus (80x-rigor hidden test suite, pure stdlib)",
        },
        "counts": {
            "leetcode_train_mh": len(lc_train_mh),
            "leetcode_test_mh_sealed": len(lc_test_mh),
            "evalplus_mbppplus_sealed": len(mbppplus_tasks),
        },
        "files": file_hashes,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_v10_leetcode_tasks(
    split: str = "train",
    *,
    limit: int | None = None,
    difficulty: str = "all",
    allow_sealed_eval: bool = False,
    bench_dir: Path = V10_BENCH_DIR,
) -> list[dict[str, Any]]:
    if split not in ("train", "holdout"):
        raise ValueError(f"Unsupported split: {split!r}")
    if split == "holdout" and not allow_sealed_eval:
        raise PermissionError("Sealed LeetCode temporal holdout blocked unless allow_sealed_eval=True")
    ensure_frozen_v10_benchmarks(bench_dir)
    fname = "leetcode_train_mh.json" if split == "train" else "leetcode_test_mh_sealed.json"
    tasks = json.loads((bench_dir / fname).read_text(encoding="utf-8"))
    diff_low = str(difficulty or "all").strip().lower()
    if diff_low != "all":
        allowed = {d.strip().lower() for d in diff_low.split(",") if d.strip()}
        tasks = [t for t in tasks if str(t.get("difficulty", "")).strip().lower() in allowed]
    return tasks[: int(limit)] if limit is not None else tasks


def load_v10_mbppplus_tasks(
    *,
    limit: int | None = None,
    allow_sealed_eval: bool = False,
    bench_dir: Path = V10_BENCH_DIR,
) -> list[dict[str, Any]]:
    if not allow_sealed_eval:
        raise PermissionError("Sealed EvalPlus MBPP+ holdout blocked unless allow_sealed_eval=True")
    ensure_frozen_v10_benchmarks(bench_dir)
    tasks = json.loads((bench_dir / "evalplus_mbppplus_sealed.json").read_text(encoding="utf-8"))
    return tasks[: int(limit)] if limit is not None else tasks
