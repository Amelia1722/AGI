"""Stage 3 sealed dataset builder for M2-v15 (LiveCodeBench code_generation_lite, N=250).

Fetches `livecodebench/code_generation_lite` (via `datasets` or HTTP/JSONL fallback),
converts records into the M2-v11 / eval_v14 compatible task schema, deduplicates against
existing sealed benchmark datasets/manifests by `task_id` and normalized problem title,
strictly separates `public_test_cases` and `private_test_cases`, and atomically writes:
  - `lcb_stage3_sealed.json` (`{"tasks": [...]}`)
  - `manifest_m2_v15_stage3_lcb.json` (`dataset_sha256`, `task_ids_sha256`, ...)
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import pickle
import random
import re
import sys
import tempfile
import urllib.error
import urllib.request
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "livecodebench/code_generation_lite"
DEFAULT_VERSION_TAG = "release_v5"
DEFAULT_N_TASKS = 250
DEFAULT_SEED = 20261221
DEFAULT_OUTPUT_DIR = Path("data/external_benchmarks/m2_v15_stage3_lcb_v2")
DEFAULT_EXCLUDE_PATHS = (
    "data/external_benchmarks/m2_v10_algo/leetcode_test_mh_sealed.json",
    "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json",
    "data/external_benchmarks/m2_v10_algo/evalplus_mbppplus_sealed.json",
    "data/external_benchmarks/m2_v9_general/mbpp_sanitized_train.json",
    "data/external_benchmarks/m2_v9_general/mbpp_sanitized_test_sealed.json",
    "data/external_benchmarks/m2_v9_general/humaneval_sealed.json",
    "data/external_benchmarks/m2_v15_stage3_lcb/lcb_stage3_sealed.json",
)
KNOWN_ID_PREFIXES = (
    "lcb_stage3_leetcode_",
    "lcb_stage3_atcoder_",
    "lcb_stage3_codeforces_",
    "lcb_stage3_",
    "leetcode_",
    "lc_",
    "mbppplus_",
    "mbpp_",
    "humaneval_",
)
LCB_JSONL_SHARDS = (
    "test.jsonl",
    "test2.jsonl",
    "test3.jsonl",
    "test4.jsonl",
    "test5.jsonl",
    "test6.jsonl",
)

REQUIRED_TASK_KEYS = (
    "task_id",
    "entry_point",
    "method_name",
    "spec_prompt",
    "prompt",
    "prelude",
    "test_imports",
    "public_asserts",
    "hidden_test_code",
    "domain",
    "difficulty",
)

STDIN_PRELUDE = (
    "def _lcb_norm(s):\n"
    '    return "\\n".join(line.rstrip() for line in str(s).replace("\\r\\n", "\\n").strip().splitlines())\n'
)

FUNCTIONAL_TEST_IMPORTS = [
    "from typing import Any, Dict, List, Optional, Set, Tuple",
]

MAX_PUBLIC_ASSERT_CHARS = 1_200
MAX_HIDDEN_ASSERT_CHARS = 50_000
MAX_ASSERT_CHARS = MAX_HIDDEN_ASSERT_CHARS
MAX_SPEC_PROMPT_CHARS = 6_000
DESC_PREFIX_CHARS = 160
MIN_DESC_PREFIX_CHARS = 40


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to `path` via same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def normalize_title(text: str) -> str:
    """Normalize a problem title for cross-dataset duplicate detection."""
    s = str(text or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^(?:lc|leetcode|lcb|mbpp|evalplus)(?:[_\-\s.:]+\d*[_\-\s.:]*|\d+[_\-\s.:]*)", "", s)
    s = re.sub(r"^\d+\s*[.\-:\)]\s*", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def _strip_known_id_prefix(raw_id: str) -> str:
    """Strip known dataset prefixes (e.g. `lc_`, `lcb_stage3_leetcode_`) from a task_id/slug."""
    s = str(raw_id or "").strip()
    low = s.lower()
    for pref in KNOWN_ID_PREFIXES:
        if low.startswith(pref):
            return s[len(pref):].strip()
    return s


def _title_to_slug(title: str) -> str:
    """Convert a problem title into a lowercase hyphenated slug."""
    s = str(title or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"^\d+\s*[.\-:\)]\s*", "", s)
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def _extract_title_from_prompt(prompt: str) -> str:
    for line in str(prompt or "").splitlines():
        s = line.strip().lstrip("#").strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("solve the following"):
            continue
        if low.startswith(("problem:", "title:")):
            s = s.split(":", 1)[1].strip()
            if not s:
                continue
        if len(s) <= 140:
            return s
        break
    return ""


def _extract_desc_prefix_hash(text: str, *, prefix_chars: int = DESC_PREFIX_CHARS) -> str:
    """Hash the first `prefix_chars` alphanumeric chars of problem body after boilerplate headers."""
    body_lines: list[str] = []
    started = False
    for raw_line in str(text or "").splitlines():
        s = raw_line.strip()
        if not started:
            if not s:
                continue
            low = s.lower()
            if low.startswith(("solve the following", "problem:", "title:", "specification:")):
                continue
            started = True
        if started:
            low = s.lower()
            if low.startswith(("starter code:", "implement `", "write an efficient")):
                break
            body_lines.append(s)
    alnum = re.sub(r"[^a-z0-9]+", "", " ".join(body_lines).lower())
    if len(alnum) < MIN_DESC_PREFIX_CHARS:
        return ""
    return sha256_bytes(alnum[: int(prefix_chars)].encode("utf-8"))


def load_exclusion_sets(
    exclude_paths: list[Path],
    *,
    fail_on_missing: bool = True,
    fail_on_empty: bool = True,
) -> dict[str, Any]:
    """Load excluded task_ids, normalized titles, and description prefix hashes (fail-closed)."""
    if fail_on_empty and not exclude_paths:
        raise ValueError("exclude_paths must not be empty (fail-closed deduplication required).")

    excluded_ids: set[str] = set()
    excluded_titles: set[str] = set()
    excluded_desc_hashes: set[str] = set()
    loaded_files: list[str] = []
    missing_files: list[str] = []
    exclude_sources_sha256: dict[str, str] = {}

    def _register_id(val: Any) -> None:
        if val is None:
            return
        s = str(val).strip()
        if not s:
            return
        excluded_ids.add(s)
        excluded_ids.add(s.lower())
        stripped = _strip_known_id_prefix(s)
        if stripped:
            excluded_ids.add(stripped)
            excluded_ids.add(stripped.lower())
            if any(ch.isalpha() for ch in stripped):
                norm_slug = normalize_title(stripped)
                if norm_slug:
                    excluded_titles.add(norm_slug)

    def _register_title(val: Any) -> None:
        if val is None:
            return
        norm = normalize_title(str(val))
        if norm:
            excluded_titles.add(norm)

    def _register_desc(val: Any) -> None:
        if val is None:
            return
        h = _extract_desc_prefix_hash(str(val))
        if h:
            excluded_desc_hashes.add(h)

    def _ingest_item(item: Any) -> None:
        if isinstance(item, str):
            _register_id(item)
            return
        if not isinstance(item, dict):
            return
        for k in ("task_id", "question_id", "source_question_id", "id", "slug", "question_slug"):
            if k in item:
                _register_id(item.get(k))
        for k in ("title", "question_title", "problem_title", "name", "slug", "question_slug"):
            if k in item:
                _register_title(item.get(k))
        prompt_txt = item.get("spec_prompt") or item.get("prompt") or item.get("question_content") or ""
        if prompt_txt:
            _register_desc(prompt_txt)
            if not any(item.get(k) for k in ("title", "question_title", "problem_title")):
                extracted = _extract_title_from_prompt(str(prompt_txt))
                if extracted:
                    _register_title(extracted)

    for p in exclude_paths:
        if not p.exists():
            missing_files.append(str(p))
            continue
        raw_bytes = p.read_bytes()
        exclude_sources_sha256[str(p)] = sha256_bytes(raw_bytes)
        loaded_files.append(str(p))
        raw = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(raw, list):
            for it in raw:
                _ingest_item(it)
        elif isinstance(raw, dict):
            for list_key in ("tasks", "task_ids", "items", "problems", "records"):
                seq = raw.get(list_key)
                if isinstance(seq, list):
                    for it in seq:
                        _ingest_item(it)
            for title_key in ("titles", "normalized_titles"):
                seq = raw.get(title_key)
                if isinstance(seq, list):
                    for t in seq:
                        _register_title(t)

    if fail_on_missing and missing_files:
        raise FileNotFoundError(
            f"Missing required exclusion source file(s): {missing_files}"
        )
    if fail_on_empty and (len(excluded_ids) == 0 or len(excluded_titles) == 0):
        raise ValueError(
            f"Exclusion sets must be non-empty (excluded_ids={len(excluded_ids)}, "
            f"excluded_titles={len(excluded_titles)})"
        )

    return {
        "excluded_ids": excluded_ids,
        "excluded_titles": excluded_titles,
        "excluded_desc_hashes": excluded_desc_hashes,
        "loaded_files": loaded_files,
        "missing_files": missing_files,
        "exclude_sources_sha256": exclude_sources_sha256,
    }


def decode_test_cases(raw: Any) -> list[dict[str, Any]]:
    """Decode LCB public/private test cases (list, JSON string, or base64+zlib+pickle JSON)."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if not isinstance(raw, str):
        return []
    s = raw.strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass
    try:
        raw_bytes = base64.b64decode(s.encode("utf-8"))
        decompressed = zlib.decompress(raw_bytes)
        obj = pickle.loads(decompressed)
        if isinstance(obj, (bytes, bytearray)):
            obj = obj.decode("utf-8")
        if isinstance(obj, str):
            obj = json.loads(obj)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
    except Exception:
        return []
    return []


def parse_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def extract_entry_point_and_method(
    starter_code: str, metadata: dict[str, Any], test_type: str
) -> tuple[str, str] | None:
    """Determine `(entry_point, method_name)` compatible with `audit_v10_first_order_ast`."""
    if test_type == "stdin":
        return "solve", "solve"

    meta_func = str(metadata.get("func_name") or "").strip()
    if meta_func == "__init__":
        meta_func = ""
    code = str(starter_code or "").strip()

    tree: ast.Module | None = None
    if code:
        for suffix in ("", "\n        pass\n", "\n    pass\n"):
            try:
                tree = ast.parse(code + suffix)
                break
            except SyntaxError:
                continue

    if tree is not None:
        has_non_solution_class = False
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if node.name == "Solution":
                    methods = [
                        item.name
                        for item in node.body
                        if isinstance(item, ast.FunctionDef) and item.name != "__init__"
                    ]
                    if meta_func and meta_func in methods:
                        return f"Solution().{meta_func}", meta_func
                    if methods:
                        return f"Solution().{methods[0]}", methods[0]
                else:
                    has_non_solution_class = True
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name != "__init__":
                return node.name, node.name
        if has_non_solution_class:
            return None

    if code:
        has_sol = "class Solution" in code
        if not has_sol and re.search(
            r"^\s*class\s+(?!Solution\b)[A-Za-z_][A-Za-z0-9_]*", code, re.MULTILINE
        ):
            return None
        for m in re.finditer(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code):
            if m.group(1) == "__init__":
                continue
            fname = meta_func or m.group(1)
            return (f"Solution().{fname}", fname) if has_sol else (fname, fname)

    if meta_func:
        return f"Solution().{meta_func}", meta_func
    return "solve", "solve"


def _parse_json_or_literal(text: str) -> tuple[bool, Any]:
    s = str(text).strip()
    try:
        return True, json.loads(s)
    except Exception:
        pass
    try:
        return True, ast.literal_eval(s)
    except Exception:
        return False, None


def _build_functional_assert(
    entry_point: str,
    tc: dict[str, Any],
    *,
    max_chars: int = MAX_HIDDEN_ASSERT_CHARS,
) -> str | None:
    inp = str(tc.get("input", ""))
    out = str(tc.get("output", ""))
    arg_lines = [ln for ln in inp.splitlines() if ln.strip() != ""]
    args: list[Any] = []
    for ln in arg_lines:
        ok, val = _parse_json_or_literal(ln)
        if not ok:
            return None
        args.append(val)
    ok_out, expected = _parse_json_or_literal(out)
    if not ok_out:
        return None
    args_src = ", ".join(repr(a) for a in args)
    stmt = f"assert {entry_point}({args_src}) == {repr(expected)}"
    if len(stmt) > int(max_chars):
        return None
    try:
        ast.parse(stmt)
    except SyntaxError:
        return None
    return stmt


def _build_stdin_assert(
    tc: dict[str, Any],
    *,
    max_chars: int = MAX_HIDDEN_ASSERT_CHARS,
) -> str | None:
    inp = str(tc.get("input", ""))
    out = str(tc.get("output", ""))
    stmt = f"assert _lcb_norm(solve({inp!r})) == _lcb_norm({out!r})"
    if len(stmt) > int(max_chars):
        return None
    try:
        ast.parse(stmt)
    except SyntaxError:
        return None
    return stmt


def _case_signature(tc: dict[str, Any]) -> tuple[str, str]:
    return (str(tc.get("input", "")).strip(), str(tc.get("output", "")).strip())


def convert_lcb_record(
    rec: dict[str, Any],
    *,
    max_public_tests: int = 8,
    max_hidden_tests: int = 32,
    max_public_assert_chars: int = MAX_PUBLIC_ASSERT_CHARS,
    max_hidden_assert_chars: int = MAX_HIDDEN_ASSERT_CHARS,
    max_spec_prompt_chars: int = MAX_SPEC_PROMPT_CHARS,
    functional_only: bool = False,
) -> dict[str, Any] | None:
    """Convert one LiveCodeBench record into the M2-v11 / eval_v14 compatible task dict."""
    platform = str(rec.get("platform") or "lcb").strip().lower()
    qid = str(rec.get("question_id") or rec.get("task_id") or "").strip()
    title = str(rec.get("question_title") or rec.get("title") or "").strip()
    content = str(rec.get("question_content") or rec.get("prompt") or "").strip()
    starter_code = str(rec.get("starter_code") or "").strip()
    difficulty = str(rec.get("difficulty") or "unknown").strip().lower()
    contest_date = str(rec.get("contest_date") or "").strip()
    metadata = parse_metadata(rec.get("metadata"))

    if not qid or not content:
        return None

    pub_cases = decode_test_cases(rec.get("public_test_cases"))
    priv_cases = decode_test_cases(rec.get("private_test_cases"))
    if not pub_cases or not priv_cases:
        return None

    first_type = str(pub_cases[0].get("testtype") or "").strip().lower()
    if first_type in ("functional", "stdin"):
        test_type = first_type
    else:
        test_type = "functional" if (starter_code or metadata.get("func_name")) else "stdin"

    if functional_only and test_type != "functional":
        return None

    ep_info = extract_entry_point_and_method(starter_code, metadata, test_type)
    if ep_info is None:
        return None
    entry_point, method_name = ep_info

    # Build spec_prompt first and enforce MAX_SPEC_PROMPT_CHARS before accepting candidate.
    if test_type == "functional":
        starter_block = f"\n\nStarter code:\n```python\n{starter_code}\n```" if starter_code else ""
        spec_prompt = (
            f"Problem: {title}\n\n{content}{starter_block}\n\n"
            f"Implement `{entry_point}` in Python."
        ).strip()
        prelude = ""
        test_imports = list(FUNCTIONAL_TEST_IMPORTS)
    else:
        spec_prompt = (
            f"Problem: {title}\n\n{content}\n\n"
            "Implement `def solve(inp: str) -> str:` in Python. "
            "`inp` contains the full standard input as a string; return the full standard output as a string."
        ).strip()
        prelude = STDIN_PRELUDE
        test_imports = []

    if len(spec_prompt) > int(max_spec_prompt_chars):
        return None

    # Build public asserts and reject candidate if any public assert exceeds MAX_PUBLIC_ASSERT_CHARS.
    public_asserts: list[str] = []
    public_sigs: set[tuple[str, str]] = set()
    public_stmts: set[str] = set()
    for tc in pub_cases:
        sig = _case_signature(tc)
        public_sigs.add(sig)
        stmt_raw = (
            _build_functional_assert(entry_point, tc, max_chars=max_hidden_assert_chars)
            if test_type == "functional"
            else _build_stdin_assert(tc, max_chars=max_hidden_assert_chars)
        )
        if stmt_raw is None:
            # Check if oversized beyond hidden cap too
            if len(str(tc.get("input", ""))) + len(str(tc.get("output", ""))) > int(max_public_assert_chars):
                return None
            continue
        if len(stmt_raw) > int(max_public_assert_chars):
            return None
        if stmt_raw in public_stmts:
            continue
        public_stmts.add(stmt_raw)
        if len(public_asserts) < max_public_tests:
            public_asserts.append(stmt_raw)

    hidden_asserts: list[str] = []
    hidden_sigs: set[tuple[str, str]] = set()
    hidden_stmts: set[str] = set()
    for tc in priv_cases:
        sig = _case_signature(tc)
        if sig in public_sigs or sig in hidden_sigs:
            continue
        stmt = (
            _build_functional_assert(entry_point, tc, max_chars=max_hidden_assert_chars)
            if test_type == "functional"
            else _build_stdin_assert(tc, max_chars=max_hidden_assert_chars)
        )
        if stmt is None or stmt in public_stmts or stmt in hidden_stmts:
            continue
        hidden_sigs.add(sig)
        hidden_stmts.add(stmt)
        hidden_asserts.append(stmt)
        if len(hidden_asserts) >= max_hidden_tests:
            break

    if not public_asserts or not hidden_asserts:
        return None

    task_id = f"lcb_stage3_{platform}_{qid}"
    return {
        "task_id": task_id,
        "source_question_id": qid,
        "title": title,
        "normalized_title": normalize_title(title),
        "platform": platform,
        "domain": "livecodebench",
        "difficulty": difficulty,
        "contest_date": contest_date,
        "test_type": test_type,
        "entry_point": entry_point,
        "method_name": method_name,
        "spec_prompt": spec_prompt,
        "prompt": spec_prompt,
        "prelude": prelude,
        "test_imports": test_imports,
        "public_asserts": public_asserts,
        "hidden_test_code": "\n".join(hidden_asserts) + "\n",
        "n_public_tests": len(public_asserts),
        "n_hidden_tests": len(hidden_asserts),
    }


def fetch_lcb_records(
    hf_repo: str,
    version_tag: str,
    local_jsonl: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch LiveCodeBench records from local file, HF `datasets`, or HTTP/JSONL fallback."""
    if local_jsonl is not None:
        text = local_jsonl.read_text(encoding="utf-8")
        if local_jsonl.suffix.lower() == ".json":
            obj = json.loads(text)
            rows = obj.get("tasks", obj) if isinstance(obj, dict) else obj
            return [r for r in rows if isinstance(r, dict)], f"local:{local_jsonl}"
        rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        return [r for r in rows if isinstance(r, dict)], f"local:{local_jsonl}"

    # 1. Try Hugging Face `datasets` library
    try:
        from datasets import load_dataset  # type: ignore

        ds = None
        for kwargs in (
            {"split": "test", "version_tag": version_tag},
            {"split": "test"},
        ):
            try:
                ds = load_dataset(hf_repo, **kwargs)
                break
            except Exception:
                ds = None
        if ds is not None:
            rows = [dict(row) for row in ds]
            if rows:
                return rows, f"hf_datasets:{hf_repo}@{version_tag}"
    except ImportError:
        pass

    # 2. HTTP / JSONL fallback (pure stdlib)
    headers = {"User-Agent": "neuro-rsi-stage3-builder/1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    rows: list[dict[str, Any]] = []
    fetched_shards: list[str] = []
    for shard in LCB_JSONL_SHARDS:
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{shard}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise
        shard_count = 0
        for ln in body.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
                shard_count += 1
        if shard_count > 0:
            fetched_shards.append(shard)

    if not rows:
        raise RuntimeError(f"Failed to fetch any records from {hf_repo} via datasets or HTTP/JSONL.")
    return rows, f"hf_http_jsonl:{hf_repo}({','.join(fetched_shards)})"


def build_sealed_dataset(
    raw_records: list[dict[str, Any]],
    *,
    excluded_ids: set[str],
    excluded_titles: set[str],
    excluded_desc_hashes: set[str] | None = None,
    n_tasks: int,
    seed: int,
    source: str,
    max_public_tests: int = 8,
    max_hidden_tests: int = 32,
    max_public_assert_chars: int = MAX_PUBLIC_ASSERT_CHARS,
    max_hidden_assert_chars: int = MAX_HIDDEN_ASSERT_CHARS,
    max_spec_prompt_chars: int = MAX_SPEC_PROMPT_CHARS,
    functional_only: bool = False,
    allow_fewer: bool = False,
    exclude_sources_checked: list[str] | None = None,
    exclude_sources_sha256: dict[str, str] | None = None,
    missing_exclude_files: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    """Filter, deduplicate, convert, sample, and compute SHA-256 manifest."""
    excluded_desc_set = set(excluded_desc_hashes or set())
    excluded_counts: dict[str, int] = {
        "duplicate_task_id": 0,
        "duplicate_title": 0,
        "duplicate_desc_hash": 0,
        "internal_duplicate": 0,
        "invalid_or_unconvertible": 0,
    }

    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for rec in raw_records:
        platform = str(rec.get("platform") or "lcb").strip().lower()
        qid = str(rec.get("question_id") or rec.get("task_id") or "").strip()
        slug = str(rec.get("question_slug") or "").strip()
        title = str(rec.get("question_title") or rec.get("title") or "").strip()
        content = str(rec.get("question_content") or rec.get("prompt") or "").strip()
        norm_title = normalize_title(title)
        title_slug = _title_to_slug(title)

        id_probes = {
            qid,
            qid.lower(),
            f"{platform}_{qid}",
            f"{platform}_{qid}".lower(),
            f"lcb_stage3_{platform}_{qid}",
            f"lcb_stage3_{platform}_{qid}".lower(),
        }
        if platform == "leetcode" and qid:
            id_probes.add(f"lc_{qid}")
            id_probes.add(f"lc_{qid}".lower())
        if slug:
            id_probes.add(slug)
            id_probes.add(slug.lower())
            id_probes.add(f"lc_{slug}".lower())
        if title_slug:
            id_probes.add(title_slug)
            id_probes.add(f"lc_{title_slug}")
            id_probes.add(f"leetcode_{title_slug}")
            us_slug = title_slug.replace("-", "_")
            id_probes.add(us_slug)
            id_probes.add(f"lc_{us_slug}")
        id_probes.discard("")

        if any(p in excluded_ids for p in id_probes):
            excluded_counts["duplicate_task_id"] += 1
            continue
        if norm_title and norm_title in excluded_titles:
            excluded_counts["duplicate_title"] += 1
            continue
        desc_hash = _extract_desc_prefix_hash(content)
        if desc_hash and desc_hash in excluded_desc_set:
            excluded_counts["duplicate_desc_hash"] += 1
            continue

        internal_key = f"{platform}:{qid}".lower()
        if internal_key in seen_ids or (norm_title and norm_title in seen_titles):
            excluded_counts["internal_duplicate"] += 1
            continue

        task = convert_lcb_record(
            rec,
            max_public_tests=max_public_tests,
            max_hidden_tests=max_hidden_tests,
            max_public_assert_chars=max_public_assert_chars,
            max_hidden_assert_chars=max_hidden_assert_chars,
            max_spec_prompt_chars=max_spec_prompt_chars,
            functional_only=functional_only,
        )
        if task is None:
            excluded_counts["invalid_or_unconvertible"] += 1
            continue

        seen_ids.add(internal_key)
        if norm_title:
            seen_titles.add(norm_title)
        candidates.append(task)

    candidates.sort(key=lambda t: t["task_id"])
    if len(candidates) < n_tasks and not allow_fewer:
        raise RuntimeError(
            f"Only {len(candidates)} valid deduplicated tasks available, fewer than requested --n-tasks {n_tasks}."
        )

    rng = random.Random(int(seed))
    rng.shuffle(candidates)
    selected = candidates[: min(int(n_tasks), len(candidates))]
    selected.sort(key=lambda t: t["task_id"])

    dataset_obj = {"tasks": selected}
    dataset_bytes = (json.dumps(dataset_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    dataset_sha256 = sha256_bytes(dataset_bytes)
    task_ids = [t["task_id"] for t in selected]
    task_ids_sha256 = sha256_bytes("\n".join(task_ids).encode("utf-8"))

    manifest_obj = {
        "dataset_file": "lcb_stage3_sealed.json",
        "dataset_sha256": dataset_sha256,
        "task_ids_sha256": task_ids_sha256,
        "n_tasks": len(selected),
        "seed": int(seed),
        "source": source,
        "excluded_counts": excluded_counts,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_raw_records": len(raw_records),
        "total_valid_candidates": len(candidates),
        "platform_counts": dict(sorted(Counter(t["platform"] for t in selected).items())),
        "difficulty_counts": dict(sorted(Counter(t["difficulty"] for t in selected).items())),
        "test_type_counts": dict(sorted(Counter(t["test_type"] for t in selected).items())),
        "exclude_sources_checked": list(exclude_sources_checked or []),
        "exclude_sources_sha256": dict(exclude_sources_sha256 or {}),
        "missing_exclude_files": list(missing_exclude_files or []),
        "zero_overlap_verified": False,
        "max_public_assert_chars": int(max_public_assert_chars),
        "max_hidden_assert_chars": int(max_hidden_assert_chars),
        "max_spec_prompt_chars": int(max_spec_prompt_chars),
    }
    return dataset_obj, manifest_obj, dataset_bytes


def verify_zero_overlap(
    tasks: list[dict[str, Any]],
    exclude_paths: list[Path],
) -> dict[str, Any]:
    """Independently re-verify zero overlap against all exclusion sources (fail-closed)."""
    excl = load_exclusion_sets(exclude_paths, fail_on_missing=True, fail_on_empty=True)
    excluded_ids: set[str] = excl["excluded_ids"]
    excluded_titles: set[str] = excl["excluded_titles"]
    excluded_desc_hashes: set[str] = excl["excluded_desc_hashes"]

    overlaps: list[dict[str, str]] = []
    for task in tasks:
        tid = str(task.get("task_id") or "").strip()
        qid = str(task.get("source_question_id") or "").strip()
        platform = str(task.get("platform") or "").strip().lower()
        title = str(task.get("title") or "").strip()
        norm_title = normalize_title(title) or str(task.get("normalized_title") or "").strip()
        title_slug = _title_to_slug(title)

        probes = {
            tid,
            tid.lower(),
            _strip_known_id_prefix(tid),
            _strip_known_id_prefix(tid).lower(),
            qid,
            qid.lower(),
            f"{platform}_{qid}".lower() if (platform and qid) else "",
        }
        if platform == "leetcode" and qid:
            probes.add(f"lc_{qid}".lower())
        if title_slug:
            probes.add(title_slug)
            probes.add(f"lc_{title_slug}")
            probes.add(f"leetcode_{title_slug}")
            us_slug = title_slug.replace("-", "_")
            probes.add(us_slug)
            probes.add(f"lc_{us_slug}")
        probes.discard("")

        matched_ids = sorted(p for p in probes if p in excluded_ids)
        if matched_ids:
            overlaps.append({"task_id": tid, "reason": "id_or_slug", "match": matched_ids[0]})
            continue

        if norm_title and norm_title in excluded_titles:
            overlaps.append({"task_id": tid, "reason": "normalized_title", "match": norm_title})
            continue

        desc_hash = _extract_desc_prefix_hash(str(task.get("spec_prompt") or task.get("prompt") or ""))
        if desc_hash and desc_hash in excluded_desc_hashes:
            overlaps.append({"task_id": tid, "reason": "desc_prefix_hash", "match": desc_hash})
            continue

    if overlaps:
        raise AssertionError(
            f"Zero-overlap verification failed with {len(overlaps)} overlap(s): {overlaps[:5]}"
        )

    return {
        "zero_overlap_verified": True,
        "n_tasks_checked": len(tasks),
        "n_exclude_sources_checked": len(excl["loaded_files"]),
        "exclude_sources_checked": list(excl["loaded_files"]),
        "exclude_sources_sha256": dict(excl["exclude_sources_sha256"]),
        "overlaps_found": 0,
    }


def validate_task_schema(task: dict[str, Any]) -> None:
    """Assert strict compatibility with M2-v11 and eval_v14_hidden_fix task consumers."""
    for key in REQUIRED_TASK_KEYS:
        if key not in task:
            raise AssertionError(f"Missing required task key: {key}")
    if not isinstance(task["public_asserts"], list) or not task["public_asserts"]:
        raise AssertionError(f"Task {task['task_id']} has empty public_asserts")
    if not isinstance(task["hidden_test_code"], str) or not task["hidden_test_code"].strip():
        raise AssertionError(f"Task {task['task_id']} has empty hidden_test_code")
    pub_set = {ln.strip() for ln in task["public_asserts"]}
    hid_set = {ln.strip() for ln in task["hidden_test_code"].splitlines() if ln.strip()}
    if pub_set & hid_set:
        raise AssertionError(f"Task {task['task_id']} leaked public asserts into hidden_test_code")
    ast.parse(task["hidden_test_code"])
    for pa in task["public_asserts"]:
        ast.parse(pa)


def _make_dry_run_fixtures() -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Create 3 offline synthetic LCB records (1 functional, 1 stdin, 1 duplicate)."""
    priv_func_payload = json.dumps(
        [
            {"input": "[1, 2, 3]\n5", "output": "[1, 2]", "testtype": "functional"},
            {"input": "[3, 3]\n6", "output": "[0, 1]", "testtype": "functional"},
        ]
    )
    encoded_priv_func = base64.b64encode(
        zlib.compress(pickle.dumps(priv_func_payload))
    ).decode("ascii")

    rec_functional = {
        "question_id": "9001",
        "question_title": "Pair Target Indices",
        "question_content": "Given an integer array nums and integer target, return indices of the two numbers.",
        "platform": "leetcode",
        "difficulty": "easy",
        "contest_date": "2025-01-15",
        "starter_code": "class Solution:\n    def pairTarget(self, nums: List[int], target: int) -> List[int]:\n",
        "public_test_cases": json.dumps(
            [
                {"input": "[2, 7, 11, 15]\n9", "output": "[0, 1]", "testtype": "functional"},
            ]
        ),
        "private_test_cases": encoded_priv_func,
        "metadata": json.dumps({"func_name": "pairTarget"}),
    }

    rec_stdin = {
        "question_id": "abc999_a",
        "question_title": "Sum Two Integers",
        "question_content": "Read two space-separated integers and print their sum.",
        "platform": "atcoder",
        "difficulty": "easy",
        "contest_date": "2025-02-01",
        "starter_code": "",
        "public_test_cases": json.dumps(
            [
                {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
            ]
        ),
        "private_test_cases": json.dumps(
            [
                {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                {"input": "10 25\n", "output": "35\n", "testtype": "stdin"},
            ]
        ),
        "metadata": "{}",
    }

    rec_duplicate = {
        "question_id": "1",
        "question_title": "Two Sum",
        "question_content": "Duplicate problem that must be excluded.",
        "platform": "leetcode",
        "difficulty": "easy",
        "contest_date": "2024-01-01",
        "starter_code": "class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n",
        "public_test_cases": json.dumps(
            [{"input": "[2, 7]\n9", "output": "[0, 1]", "testtype": "functional"}]
        ),
        "private_test_cases": json.dumps(
            [{"input": "[3, 3]\n6", "output": "[0, 1]", "testtype": "functional"}]
        ),
        "metadata": json.dumps({"func_name": "twoSum"}),
    }

    excluded_ids = {"leetcode_1"}
    excluded_titles = {normalize_title("1. Two Sum")}
    return [rec_functional, rec_stdin, rec_duplicate], excluded_ids, excluded_titles


def run_dry_run(seed: int) -> int:
    """Offline self-test verifying conversion, schema, deduplication, atomic write, and SHA-256."""
    raw_records, excluded_ids, excluded_titles = _make_dry_run_fixtures()
    dataset_obj, manifest_obj, dataset_bytes = build_sealed_dataset(
        raw_records,
        excluded_ids=excluded_ids,
        excluded_titles=excluded_titles,
        n_tasks=2,
        seed=seed,
        source="dry_run_synthetic",
        allow_fewer=False,
        exclude_sources_checked=["dry_run_synthetic_exclusions"],
    )

    tasks = dataset_obj["tasks"]
    assert len(tasks) == 2, f"Expected 2 tasks after deduplication, got {len(tasks)}"
    assert manifest_obj["excluded_counts"]["duplicate_task_id"] == 1
    for t in tasks:
        validate_task_schema(t)

    # Verify atomic write + SHA-256 integrity inside an isolated temporary directory
    with tempfile.TemporaryDirectory(prefix="lcb_stage3_dryrun_") as td:
        out_dir = Path(td)
        ds_path = out_dir / "lcb_stage3_sealed.json"
        mf_path = out_dir / "manifest_m2_v15_stage3_lcb.json"
        manifest_bytes = (json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        atomic_write_bytes(ds_path, dataset_bytes)
        atomic_write_bytes(mf_path, manifest_bytes)

        actual_ds_sha = sha256_bytes(ds_path.read_bytes())
        assert actual_ds_sha == manifest_obj["dataset_sha256"]
        loaded_mf = json.loads(mf_path.read_text(encoding="utf-8"))
        assert loaded_mf["n_tasks"] == 2
        assert loaded_mf["task_ids_sha256"] == sha256_bytes(
            "\n".join(t["task_id"] for t in tasks).encode("utf-8")
        )

    print(
        json.dumps(
            {
                "dry_run": "PASS",
                "n_tasks": manifest_obj["n_tasks"],
                "task_ids": [t["task_id"] for t in tasks],
                "excluded_counts": manifest_obj["excluded_counts"],
                "dataset_sha256": manifest_obj["dataset_sha256"],
                "task_ids_sha256": manifest_obj["task_ids_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage 3 sealed LiveCodeBench dataset (N=250) with SHA-256 manifest."
    )
    parser.add_argument("--n-tasks", type=int, default=DEFAULT_N_TASKS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    parser.add_argument("--version-tag", type=str, default=DEFAULT_VERSION_TAG)
    parser.add_argument("--local-jsonl", type=Path, default=None)
    parser.add_argument(
        "--exclude-manifests",
        type=Path,
        nargs="*",
        default=[Path(p) for p in DEFAULT_EXCLUDE_PATHS],
    )
    parser.add_argument("--max-public-tests", type=int, default=8)
    parser.add_argument("--max-hidden-tests", type=int, default=32)
    parser.add_argument("--functional-only", action="store_true")
    parser.add_argument("--allow-fewer", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return run_dry_run(seed=int(args.seed))

    excl = load_exclusion_sets(
        list(args.exclude_manifests or []),
        fail_on_missing=True,
        fail_on_empty=True,
    )
    raw_records, source = fetch_lcb_records(
        hf_repo=str(args.hf_repo),
        version_tag=str(args.version_tag),
        local_jsonl=args.local_jsonl,
    )
    dataset_obj, manifest_obj, dataset_bytes = build_sealed_dataset(
        raw_records,
        excluded_ids=excl["excluded_ids"],
        excluded_titles=excl["excluded_titles"],
        excluded_desc_hashes=excl["excluded_desc_hashes"],
        n_tasks=int(args.n_tasks),
        seed=int(args.seed),
        source=source,
        max_public_tests=int(args.max_public_tests),
        max_hidden_tests=int(args.max_hidden_tests),
        functional_only=bool(args.functional_only),
        allow_fewer=bool(args.allow_fewer),
        exclude_sources_checked=excl["loaded_files"],
        exclude_sources_sha256=excl["exclude_sources_sha256"],
        missing_exclude_files=excl["missing_files"],
    )
    for task in dataset_obj["tasks"]:
        validate_task_schema(task)

    overlap_report = verify_zero_overlap(
        dataset_obj["tasks"],
        list(args.exclude_manifests or []),
    )
    manifest_obj["zero_overlap_verified"] = bool(overlap_report["zero_overlap_verified"])
    manifest_obj["exclude_sources_sha256"] = dict(overlap_report["exclude_sources_sha256"])

    out_dir: Path = args.output_dir
    ds_path = out_dir / "lcb_stage3_sealed.json"
    mf_path = out_dir / "manifest_m2_v15_stage3_lcb.json"
    manifest_bytes = (json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    atomic_write_bytes(ds_path, dataset_bytes)
    atomic_write_bytes(mf_path, manifest_bytes)

    print(
        json.dumps(
            {
                "status": "OK",
                "dataset_path": str(ds_path),
                "manifest_path": str(mf_path),
                "n_tasks": manifest_obj["n_tasks"],
                "dataset_sha256": manifest_obj["dataset_sha256"],
                "task_ids_sha256": manifest_obj["task_ids_sha256"],
                "zero_overlap_verified": manifest_obj["zero_overlap_verified"],
                "excluded_counts": manifest_obj["excluded_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
