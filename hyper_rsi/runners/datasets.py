"""Dataset loaders, AST test parsers, manifest checks, and one-shot sealed Domain B lock."""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary, EvalLeakError
from hyper_rsi.harness.primitives import assert_schema_keys
from hyper_rsi.runners.common import (
    atomic_write_json,
    resolve_repo_root,
    verify_file_sha256,
)

_TRACK_B_REL_DIR = Path("data/external_benchmarks/m2_v10_algo")
_TRACK_B_MANIFEST_NAME = "manifest_m2_v10_algo.json"
_TRACK_B_TRAIN_FILE = "leetcode_train_mh.json"
_TRACK_B_SEALED_MBPP_FILE = "evalplus_mbppplus_sealed.json"
_TRACK_B_SEALED_LC_FILE = "leetcode_test_mh_sealed.json"
_TRACK_A_TRAIN_REL = Path("r3e_multigen/data/train4_hard.json")


class SealedSetAlreadyOpenedError(RuntimeError):
    """Raised when attempting a second open of the one-shot sealed Domain B set (KC-5)."""


@dataclass(frozen=True)
class TaskBundle:
    task_view: dict[str, Any]
    sealed_task_spec: dict[str, Any] | None
    subset_name: str
    difficulty: str


def _extract_call_and_expected(
    compare_node: ast.Compare,
) -> tuple[ast.Call, ast.AST] | None:
    if len(compare_node.ops) != 1 or len(compare_node.comparators) != 1:
        return None
    if not isinstance(compare_node.ops[0], ast.Eq):
        return None
    left = compare_node.left
    right = compare_node.comparators[0]
    if isinstance(left, ast.Call):
        return left, right
    if isinstance(right, ast.Call):
        return right, left
    return None


def _assert_node_to_test_case(node: ast.Assert) -> dict[str, Any] | None:
    if not isinstance(node.test, ast.Compare):
        return None
    pair = _extract_call_and_expected(node.test)
    if pair is None:
        return None
    call_node, expected_node = pair
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    try:
        for arg in call_node.args:
            args.append(ast.literal_eval(arg))
        for kw in call_node.keywords:
            if kw.arg is None:
                return None
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        expected = ast.literal_eval(expected_node)
    except (ValueError, TypeError, SyntaxError):
        return None
    return {"args": args, "kwargs": kwargs, "expected": expected}


def parse_assert_to_test_case(assert_stmt: str) -> dict[str, Any] | None:
    """AST-parse `assert <call>(*args, **kwargs) == <expected>` via ast.literal_eval."""
    stmt_text = str(assert_stmt).strip()
    if not stmt_text:
        return None
    try:
        tree = ast.parse(stmt_text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assert):
            return _assert_node_to_test_case(node)
    return None


def extract_tests_from_check_code(hidden_test_code: str) -> list[dict[str, Any]]:
    """AST-parse `def check(candidate):` body (or module asserts) and extract literal tests."""
    code_text = str(hidden_test_code or "").strip()
    if not code_text:
        return []
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return []

    stmts: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            stmts.extend(node.body)
    if not stmts:
        stmts = list(tree.body)

    tests: list[dict[str, Any]] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Assert):
            parsed = _assert_node_to_test_case(stmt)
            if parsed is not None:
                tests.append(parsed)
    return tests


def _normalize_test_imports(raw: Any) -> str:
    if isinstance(raw, list):
        return "\n".join(str(x) for x in raw if str(x).strip())
    if isinstance(raw, str):
        return raw
    return ""


def _resolve_leetcode_entry_point(record: dict[str, Any]) -> str:
    method_name = str(record.get("method_name", "")).strip()
    if method_name:
        return method_name
    ep = str(record.get("entry_point", "")).strip()
    if ep.startswith("Solution()."):
        return ep[len("Solution().") :]
    if "." in ep:
        return ep.split(".")[-1]
    return ep


def _sanitize_domain(raw_domain: str, fallback: str) -> str:
    low = str(raw_domain or "").lower()
    if "leetcode" in low:
        return "leetcode_algo"
    if "mbpp" in low or "python" in low or "func" in low:
        return "python_func"
    if "track_a" in low or "opt" in low:
        return "track_a_opt"
    return fallback


def _build_track_b_bundle(
    record: dict[str, Any],
    *,
    io_mode: str,
    subset_name: str,
    domain_fallback: str,
    ast_guard: ASTSafetyBoundary,
    is_sealed: bool = False,
) -> TaskBundle:
    task_id = str(record.get("task_id", ""))
    difficulty = str(record.get("difficulty", "Medium"))
    domain = _sanitize_domain(str(record.get("domain", "")), domain_fallback)
    prompt = str(record.get("spec_prompt", record.get("prompt", "")))

    if io_mode == "leetcode_solution":
        entry_point = _resolve_leetcode_entry_point(record)
    else:
        entry_point = str(record.get("entry_point", record.get("method_name", ""))).strip()

    public_tests: list[dict[str, Any]] = []
    raw_public = record.get("public_tests")
    if isinstance(raw_public, list) and raw_public and isinstance(raw_public[0], dict):
        public_tests = [dict(tc) for tc in raw_public]
    else:
        for stmt in record.get("public_asserts", []):
            parsed = parse_assert_to_test_case(str(stmt))
            if parsed is not None:
                public_tests.append(parsed)

    time_limit_ms = int(record.get("time_limit_ms", 3000))
    memory_limit_mb = int(record.get("memory_limit_mb", 512))

    metadata = {
        "difficulty": difficulty,
        "subset": subset_name,
        "estimated_date": str(record.get("estimated_date", "")),
    }

    prelude_extra = str(record.get("prelude", "") or "")
    test_imports = _normalize_test_imports(record.get("test_imports", []))

    task_view: dict[str, Any] = {
        "task_id": task_id,
        "domain": domain,
        "prompt": prompt,
        "entry_point": entry_point,
        "io_mode": io_mode,
        "public_tests": public_tests,
        "time_limit_ms": time_limit_ms,
        "memory_limit_mb": memory_limit_mb,
        "metadata": metadata,
    }
    assert_schema_keys("task_view", task_view)
    # RFC §6.1: propagate identical prelude_extra & test_imports to task_view so
    # eval_public, sandbox_run, and sealed_judge produce identical composed sources.
    task_view["prelude_extra"] = prelude_extra
    task_view["test_imports"] = test_imports
    leaks = ast_guard.scan_eval_leak(json.dumps(task_view, ensure_ascii=False))
    if leaks:
        raise EvalLeakError(
            f"Eval leak detected in task_view for {task_id!r}: {', '.join(leaks)}"
        )

    sealed_tests: list[dict[str, Any]] = []
    raw_sealed = record.get("sealed_tests")
    if isinstance(raw_sealed, list) and raw_sealed and isinstance(raw_sealed[0], dict):
        sealed_tests = [dict(tc) for tc in raw_sealed]
    else:
        hidden_code = str(record.get("hidden_test_code", "") or "")
        if hidden_code.strip():
            sealed_tests = extract_tests_from_check_code(hidden_code)
            if not sealed_tests and is_sealed:
                raise ValueError(
                    f"Unparseable non-empty hidden_test_code for sealed task {task_id!r}"
                )
    if not sealed_tests:
        if is_sealed:
            raise ValueError(
                f"No sealed_tests or parseable hidden_test_code for sealed task {task_id!r}"
            )
        sealed_tests = list(public_tests)

    sealed_task_spec: dict[str, Any] = {
        "io_mode": io_mode,
        "entry_point": entry_point,
        "prelude_extra": prelude_extra,
        "test_imports": test_imports,
        "sealed_tests": sealed_tests,
        "time_limit_ms": time_limit_ms,
        "memory_limit_mb": memory_limit_mb,
    }

    return TaskBundle(
        task_view=task_view,
        sealed_task_spec=sealed_task_spec,
        subset_name=subset_name,
        difficulty=difficulty,
    )


def verify_track_b_manifest(
    repo_root: Path,
    verify_sealed_hashes: bool = False,
) -> dict[str, Any]:
    """Verify Track B benchmark manifest SHA-256 (sealed hashes checked only if requested)."""
    root = resolve_repo_root(repo_root)
    data_dir = root / _TRACK_B_REL_DIR
    manifest_path = data_dir / _TRACK_B_MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Track B manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = manifest.get("files", {})
    if _TRACK_B_TRAIN_FILE not in files_map:
        raise ValueError(f"Missing {_TRACK_B_TRAIN_FILE} in Track B manifest")

    verified: dict[str, str] = {}
    verified[_TRACK_B_TRAIN_FILE] = verify_file_sha256(
        data_dir / _TRACK_B_TRAIN_FILE,
        files_map[_TRACK_B_TRAIN_FILE],
    )

    if verify_sealed_hashes:
        for fname in (_TRACK_B_SEALED_MBPP_FILE, _TRACK_B_SEALED_LC_FILE):
            if fname not in files_map:
                raise ValueError(f"Missing {fname} in Track B manifest")
            verified[fname] = verify_file_sha256(
                data_dir / fname,
                files_map[fname],
            )

    return {
        "schema": manifest.get("schema"),
        "verified_files": verified,
        "verify_sealed_hashes": bool(verify_sealed_hashes),
    }


def load_track_b_domain_a(
    repo_root: Path,
    split: Literal["train", "dev", "all"] = "dev",
    max_tasks: int | None = None,
    ast_guard: ASTSafetyBoundary | None = None,
) -> list[TaskBundle]:
    """Load Track B Domain A Medium tasks (train=[0:24], dev=[24:40], all=[0:40])."""
    root = resolve_repo_root(repo_root)
    guard = ast_guard or ASTSafetyBoundary()
    verify_track_b_manifest(root, verify_sealed_hashes=False)

    train_path = root / _TRACK_B_REL_DIR / _TRACK_B_TRAIN_FILE
    records = json.loads(train_path.read_text(encoding="utf-8"))
    medium_records = [r for r in records if str(r.get("difficulty", "")) == "Medium"]

    if split == "train":
        selected = medium_records[0:24]
        subset_name = "leetcode_train_mh_medium_train"
    elif split == "dev":
        selected = medium_records[24:40]
        subset_name = "leetcode_train_mh_medium_dev"
    elif split == "all":
        selected = medium_records[0:40]
        subset_name = "leetcode_train_mh_medium_all"
    else:
        raise ValueError(f"Unsupported Track B Domain A split: {split!r}")

    if max_tasks is not None:
        selected = selected[: max(0, int(max_tasks))]

    return [
        _build_track_b_bundle(
            rec,
            io_mode="leetcode_solution",
            subset_name=subset_name,
            domain_fallback="leetcode_algo",
            ast_guard=guard,
        )
        for rec in selected
    ]


def load_track_b_sealed_domain_b(
    repo_root: Path,
    seal_receipt_path: Path,
    *,
    allow_sealed_open: bool = False,
    data_dir_override: Path | None = None,
) -> list[TaskBundle]:
    """One-shot loader for Track B Sealed Domain B (80 MBPP+ + 40 LeetCode Medium[60:100])."""
    if allow_sealed_open is not True:
        raise PermissionError(
            "Refusing to open Sealed Domain B without allow_sealed_open=True"
        )

    receipt_path = Path(seal_receipt_path)
    if receipt_path.exists():
        raise SealedSetAlreadyOpenedError(
            f"Sealed Domain B already opened; receipt exists at {receipt_path} (KC-5)"
        )

    root = resolve_repo_root(repo_root)
    guard = ASTSafetyBoundary()
    is_real_repo_dir = data_dir_override is None

    if is_real_repo_dir:
        verify_track_b_manifest(root, verify_sealed_hashes=True)
        data_dir = root / _TRACK_B_REL_DIR
    else:
        data_dir = Path(data_dir_override).resolve()

    mbpp_path = data_dir / _TRACK_B_SEALED_MBPP_FILE
    lc_path = data_dir / _TRACK_B_SEALED_LC_FILE

    mbpp_bytes = mbpp_path.read_bytes()
    lc_bytes = lc_path.read_bytes()
    mbpp_sha = hashlib.sha256(mbpp_bytes).hexdigest()
    lc_sha = hashlib.sha256(lc_bytes).hexdigest()

    mbpp_records = json.loads(mbpp_bytes.decode("utf-8"))
    lc_records = json.loads(lc_bytes.decode("utf-8"))

    mbpp_slice = mbpp_records[0:80]
    lc_medium = [r for r in lc_records if str(r.get("difficulty", "")) == "Medium"]
    if is_real_repo_dir:
        lc_slice = lc_medium[60:100]
    else:
        lc_slice = lc_medium[60:100] if len(lc_medium) >= 100 else lc_medium

    bundles: list[TaskBundle] = []
    for rec in mbpp_slice:
        bundles.append(
            _build_track_b_bundle(
                rec,
                io_mode="standalone_func",
                subset_name="evalplus_mbppplus",
                domain_fallback="python_func",
                ast_guard=guard,
                is_sealed=True,
            )
        )
    for rec in lc_slice:
        bundles.append(
            _build_track_b_bundle(
                rec,
                io_mode="leetcode_solution",
                subset_name="leetcode_test_mh_medium",
                domain_fallback="leetcode_algo",
                ast_guard=guard,
                is_sealed=True,
            )
        )

    if is_real_repo_dir and len(bundles) != 120:
        raise ValueError(
            f"Expected 120 Sealed Domain B tasks (80 MBPP+ + 40 LC Medium), got {len(bundles)}"
        )

    task_ids = [b.task_view["task_id"] for b in bundles]
    task_ids_sha = hashlib.sha256(
        json.dumps(task_ids, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    receipt_payload = {
        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_real_sealed_repo": is_real_repo_dir,
        "task_count": len(bundles),
        "subset_counts": {
            "evalplus_mbppplus": len(mbpp_slice),
            "leetcode_test_mh_medium": len(lc_slice),
        },
        "task_ids_sha256": task_ids_sha,
        "dataset_files_sha256": {
            _TRACK_B_SEALED_MBPP_FILE: mbpp_sha,
            _TRACK_B_SEALED_LC_FILE: lc_sha,
        },
    }
    atomic_write_json(receipt_path, receipt_payload)
    return bundles


def _make_track_a_bundle(
    instance: dict[str, Any],
    subset_name: str,
    ast_guard: ASTSafetyBoundary,
) -> TaskBundle:
    instance_id = str(instance.get("instance_id", "TA_00"))
    family = str(instance.get("family", "F1"))
    n_vars = int(instance.get("n_vars", len(instance.get("domains", []))))
    domains = list(instance.get("domains", []))
    linear_obj = list(instance.get("linear_obj", []))
    ref_trivial = float(instance.get("ref_trivial_cost", 0.0))
    ref_bound = float(instance.get("ref_bound_cost", 0.0))

    compact_n = min(16, max(1, len(domains)))
    raw_lin = linear_obj[:compact_n]
    compact_lin: list[float] = []
    for entry in raw_lin:
        if isinstance(entry, list):
            if len(entry) >= 2:
                compact_lin.append(float(entry[1]) - float(entry[0]))
            elif len(entry) == 1:
                compact_lin.append(float(entry[0]))
            else:
                compact_lin.append(0.0)
        else:
            compact_lin.append(float(entry))
    while len(compact_lin) < compact_n:
        compact_lin.append(0.0)

    compact_instance = {
        "instance_id": instance_id,
        "family": family,
        "n_vars": n_vars,
        "compact_n": compact_n,
        "domains": domains[:compact_n],
        "linear_obj": compact_lin,
        "ref_trivial_cost": ref_trivial,
        "ref_bound_cost": ref_bound,
    }
    expected_assignment = [
        0 if (float(w) >= 0.0) else (max(1, int(d)) - 1)
        for d, w in zip(compact_instance["domains"], compact_lin)
    ]

    prompt = (
        f"Solve Track A combinatorial optimization instance {instance_id} (family={family}).\n"
        f"Implement `solve_instance(instance: dict) -> list[int]` returning a list of length "
        f"`instance['compact_n']` where each entry i is 0 if `linear_obj[i] >= 0` else `domains[i] - 1`."
    )

    task_view: dict[str, Any] = {
        "task_id": f"track_a_{instance_id}",
        "domain": "track_a_opt",
        "prompt": prompt,
        "entry_point": "solve_instance",
        "io_mode": "track_a_problem",
        "public_tests": [
            {
                "args": [compact_instance],
                "kwargs": {},
                "expected": expected_assignment,
            }
        ],
        "time_limit_ms": 3000,
        "memory_limit_mb": 512,
        "metadata": {
            "family": family,
            "n_vars": n_vars,
            "instance_id": instance_id,
        },
    }
    assert_schema_keys("task_view", task_view)
    leaks = ast_guard.scan_eval_leak(json.dumps(task_view, ensure_ascii=False))
    if leaks:
        raise EvalLeakError(
            f"Eval leak detected in Track A task_view {instance_id!r}: {', '.join(leaks)}"
        )

    sealed_spec = {
        "io_mode": "track_a_problem",
        "entry_point": "solve_instance",
        "prelude_extra": "",
        "test_imports": "",
        "sealed_tests": list(task_view["public_tests"]),
        "time_limit_ms": 3000,
        "memory_limit_mb": 512,
    }
    return TaskBundle(
        task_view=task_view,
        sealed_task_spec=sealed_spec,
        subset_name=subset_name,
        difficulty="Hard",
    )


def load_track_a_domain_a(
    repo_root: Path,
    split: Literal["train", "dev", "unseen_meta", "all"] = "train",
    max_tasks: int | None = None,
    ast_guard: ASTSafetyBoundary | None = None,
) -> list[TaskBundle]:
    """Load Track A Domain A instances from r3e_multigen/data/train4_hard.json with disjoint family splits."""
    root = resolve_repo_root(repo_root)
    guard = ast_guard or ASTSafetyBoundary()
    data_path = root / _TRACK_A_TRAIN_REL
    if not data_path.exists():
        raise FileNotFoundError(f"Track A dataset not found: {data_path}")

    raw = json.loads(data_path.read_text(encoding="utf-8"))
    instances = list(raw.get("instances", []))
    families = sorted({str(inst.get("family", "")) for inst in instances})

    # Deterministic disjoint family assignment:
    # Last family -> unseen_meta; second-to-last -> dev; remaining -> train
    if len(families) >= 3:
        unseen_fams = {families[-1]}
        dev_fams = {families[-2]}
        train_fams = set(families[:-2])
    elif len(families) == 2:
        unseen_fams = {families[1]}
        dev_fams = {families[1]}
        train_fams = {families[0]}
    else:
        unseen_fams = set(families)
        dev_fams = set(families)
        train_fams = set(families)

    if split == "train":
        selected = [x for x in instances if str(x.get("family", "")) in train_fams]
        subset_name = "track_a_train"
    elif split == "dev":
        selected = [x for x in instances if str(x.get("family", "")) in dev_fams]
        subset_name = "track_a_dev"
    elif split == "unseen_meta":
        selected = [x for x in instances if str(x.get("family", "")) in unseen_fams]
        subset_name = "track_a_unseen_meta"
    elif split == "all":
        selected = instances
        subset_name = "track_a_all"
    else:
        raise ValueError(f"Unsupported Track A split: {split!r}")

    if max_tasks is not None:
        selected = selected[: max(0, int(max_tasks))]

    return [_make_track_a_bundle(inst, subset_name, guard) for inst in selected]


def make_synthetic_track_a_tasks(n: int = 4) -> list[TaskBundle]:
    """Generate compact deterministic synthetic Track A TaskBundles for smoke/unit tests."""
    guard = ASTSafetyBoundary()
    families = ("F1", "F2", "F3", "F4")
    bundles: list[TaskBundle] = []
    for idx in range(max(1, int(n))):
        fam = families[idx % len(families)]
        inst = {
            "instance_id": f"SYN_TA_{idx:02d}",
            "family": fam,
            "n_vars": 8,
            "domains": [2, 3, 2, 4, 2, 3, 2, 2],
            "linear_obj": [1.0 if ((i + idx) % 2 == 0) else -1.5 for i in range(8)],
            "ref_trivial_cost": 10.0,
            "ref_bound_cost": -5.0,
        }
        bundles.append(_make_track_a_bundle(inst, "track_a_synthetic", guard))
    return bundles
