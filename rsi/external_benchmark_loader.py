"""NEURO-RSI Phase R2 — Verified Offline External Benchmark Loader (`rsi/external_benchmark_loader.py`).

Loads SHA-256-frozen official external benchmarks strictly offline after initial acquisition:
1. `khalil-research/1D-ARC` (MIT License):
   - Pre-registered strict 9/9 category block split (first 6 numerically sorted tasks per category):
     * Train (54 tasks): 9 disjoint transformation categories
     * Sealed OOD Hold-out (54 tasks): 9 unseen transformation categories
     * Color-Permuted Hold-out (54 tasks): deterministic bijective derangement pi on {1..9} with pi(0)=0
2. `google/BIG-bench` `list_functions` (Apache-2.0):
   - 48 deterministically evenly spaced tasks from c001..c250 (first 8 pairs train, next 8 pairs sealed test).

IRON AUDIT GUARANTEES (SPEC §6.2-§6.3):
- ZERO network access during offline load/verification/evaluation.
- ZERO category names, filenames, or natural-language descriptions inside `BlindTaskView` (100% blind induction).
- ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/` imports.
- Strictly compatible with immutable `ArenaTask`, `BlindTaskView`, `HiddenOracleSpec`, and `ConstitutionalJudge`.
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rsi.task_protocol import (
    ArenaTask,
    BlindTaskView,
    ExamplePair,
    HiddenOracleSpec,
    TaskBudget,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "external_benchmarks"
DEFAULT_MANIFEST_PATH = DEFAULT_DATA_ROOT / "manifest_r2.json"
DEFAULT_LF_MANIFEST_PATH = DEFAULT_DATA_ROOT / "manifest_r2_lf.json"
DEFAULT_LF_PRIMARY_DIR = DEFAULT_DATA_ROOT / "list_functions_r2"
BIGBENCH_PINNED_COMMIT_SHA = "092b196c1f8f14a54bbc62f24759d43bde46dd3b"

# Pre-registered strict 9/9 category block split (SPEC §6.2 — immutable after freeze)
ARC1D_TRAIN_CATEGORIES: tuple[str, ...] = (
    "1d_move_1p",
    "1d_move_2p",
    "1d_fill",
    "1d_hollow",
    "1d_flip",
    "1d_denoising_1c",
    "1d_pcopy_1c",
    "1d_recolor_oe",
    "1d_recolor_cnt",
)

ARC1D_HOLDOUT_CATEGORIES: tuple[str, ...] = (
    "1d_move_3p",
    "1d_move_dp",
    "1d_move_2p_dp",
    "1d_padded_fill",
    "1d_mirror",
    "1d_denoising_mc",
    "1d_pcopy_mc",
    "1d_recolor_cmp",
    "1d_scale_dp",
)

ARC1D_TASKS_PER_CATEGORY: int = 6
LIST_FUNCTIONS_TOTAL_UPSTREAM: int = 250
LIST_FUNCTIONS_SAMPLE_COUNT: int = 48
COLOR_PERM_DEFAULT_SEED: int = 20261127


@dataclass(frozen=True)
class External1DArcSplit:
    """Strictly disjoint 1D-ARC category-block split with Color-Permuted OOD isomorphism set."""

    train_tasks: tuple[ArenaTask, ...]
    holdout_tasks: tuple[ArenaTask, ...]
    permuted_holdout_tasks: tuple[ArenaTask, ...]
    train_categories: tuple[str, ...]
    holdout_categories: tuple[str, ...]
    category_overlap: int
    fingerprint_overlap: int
    perm_fingerprint_overlap: int
    task_category_map: dict[str, str]
    permutation_maps: dict[str, dict[int, int]]
    manifest_sha256: str

    def assert_strict_disjointness(self) -> None:
        if self.category_overlap != 0:
            raise AssertionError(f"1D-ARC category block leak: category_overlap={self.category_overlap}")
        if self.fingerprint_overlap != 0:
            raise AssertionError(f"1D-ARC fingerprint overlap (Train vs Hold-out): {self.fingerprint_overlap}")
        if self.perm_fingerprint_overlap != 0:
            raise AssertionError(
                f"1D-ARC fingerprint overlap (Train vs Permuted Hold-out): {self.perm_fingerprint_overlap}"
            )
        if len(self.train_tasks) != 54 or len(self.holdout_tasks) != 54 or len(self.permuted_holdout_tasks) != 54:
            raise AssertionError(
                f"Unexpected 1D-ARC split sizes: train={len(self.train_tasks)}, "
                f"holdout={len(self.holdout_tasks)}, perm={len(self.permuted_holdout_tasks)}"
            )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _numeric_task_sort_key(path: Path) -> tuple[int, str]:
    m = re.search(r"_(\d+)\.json$", path.name)
    return (int(m.group(1)) if m else 10**9, path.name)


def _unwrap_1d_grid(grid: Any) -> list[int]:
    if isinstance(grid, list) and len(grid) == 1 and isinstance(grid[0], list):
        return [int(v) for v in grid[0]]
    if isinstance(grid, list) and all(isinstance(v, int) for v in grid):
        return [int(v) for v in grid]
    raise ValueError(f"Unexpected 1D-ARC grid shape: {type(grid).__name__}")


def _make_color_derangement(seed: int, task_idx: int) -> dict[int, int]:
    """Deterministic bijection pi on {0..9} with pi(0)=0 and pi(c)!=c for all c in {1..9}."""
    rng = random.Random(int(seed) * 1009 + int(task_idx) * 97 + 13)
    src = list(range(1, 10))
    dst = list(src)
    while True:
        rng.shuffle(dst)
        if all(a != b for a, b in zip(src, dst)):
            break
    perm = {0: 0}
    for a, b in zip(src, dst):
        perm[a] = b
    return perm


def _apply_color_perm(seq: Sequence[int], perm: dict[int, int]) -> list[int]:
    return [int(perm[int(v)]) for v in seq]


def select_evenly_spaced_list_function_names(
    total: int = LIST_FUNCTIONS_TOTAL_UPSTREAM,
    count: int = LIST_FUNCTIONS_SAMPLE_COUNT,
) -> list[str]:
    """Deterministic evenly spaced selection of 48 task IDs across c001..c250."""
    if count <= 1:
        return ["c001"]
    indices = [round(i * (total - 1) / (count - 1)) for i in range(count)]
    if len(set(indices)) != count:
        raise AssertionError(f"Non-unique evenly spaced indices: {len(set(indices))} != {count}")
    return [f"c{idx + 1:03d}" for idx in indices]


def verify_manifest_sha256(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, Any]:
    """Verify every frozen file listed in `manifest_r2.json` matches its recorded SHA-256 strictly offline."""
    mp = Path(manifest_path)
    root = Path(data_root)
    if not mp.is_file():
        raise FileNotFoundError(f"Missing frozen external benchmark manifest: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    if not files:
        raise ValueError("Manifest contains zero file checksums")
    mismatches: list[str] = []
    for rel, expected_sha in files.items():
        fp = root / rel
        if not fp.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        actual_sha = _sha256_file(fp)
        if actual_sha != expected_sha:
            mismatches.append(f"sha_mismatch:{rel}:{actual_sha[:12]}!={expected_sha[:12]}")
    if mismatches:
        raise AssertionError(f"Frozen benchmark manifest SHA-256 verification failed: {mismatches[:5]}")
    return manifest


def load_1d_arc_split(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    perm_seed: int = COLOR_PERM_DEFAULT_SEED,
    verify_manifest: bool = True,
) -> External1DArcSplit:
    """Load the SHA-256-verified 1D-ARC Train (54) / Hold-out (54) / Color-Permuted Hold-out (54) split offline."""
    root = Path(data_root)
    mp = Path(manifest_path)
    manifest = verify_manifest_sha256(mp, data_root=root) if verify_manifest else json.loads(mp.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(mp)

    arc_meta = manifest["benchmarks"]["1d_arc"]
    budget = TaskBudget(timeout_sec=2.0, max_memory_mb=256, max_case_ms=300.0, max_eval_calls=200)

    train_tasks: list[ArenaTask] = []
    holdout_tasks: list[ArenaTask] = []
    perm_tasks: list[ArenaTask] = []
    task_cat_map: dict[str, str] = {}
    perm_maps: dict[str, dict[int, int]] = {}

    def _build_arc_task(
        *,
        task_id: str,
        tier: int,
        rule_family: str,
        train_pairs: list[tuple[list[int], list[int]]],
        test_pairs: list[tuple[list[int], list[int]]],
    ) -> ArenaTask:
        view = BlindTaskView(
            task_id=task_id,
            tier=tier,
            input_schema="list[int] -> list[int]",
            train_examples=tuple(ExamplePair(inp, out) for inp, out in train_pairs),
            budget=budget,
            entrypoint="solve",
        )
        oracle = HiddenOracleSpec(
            task_id=task_id,
            tier=tier,
            rule_family=rule_family,
            ood_cases=tuple(ExamplePair(inp, out) for inp, out in test_pairs),
            complexity_cases=(),
            edge_cases=(),
            z3_verifier_spec=None,
        )
        return ArenaTask(view=view, oracle=oracle)

    # 1. Train 54 (9 categories × 6 tasks)
    tr_idx = 0
    for item in arc_meta["train_items"]:
        cat = str(item["category"])
        raw = json.loads((root / item["rel_path"]).read_text(encoding="utf-8"))
        tr_pairs = [(_unwrap_1d_grid(e["input"]), _unwrap_1d_grid(e["output"])) for e in raw["train"]]
        te_pairs = [(_unwrap_1d_grid(e["input"]), _unwrap_1d_grid(e["output"])) for e in raw["test"]]
        tid = f"ARC1D_TR_{tr_idx:02d}"
        train_tasks.append(
            _build_arc_task(
                task_id=tid,
                tier=1,
                rule_family=f"ext_1d_arc_train:{cat}",
                train_pairs=tr_pairs,
                test_pairs=te_pairs,
            )
        )
        task_cat_map[tid] = cat
        tr_idx += 1

    # 2. Sealed Hold-out 54 + Color-Permuted Hold-out 54 (9 unseen categories × 6 tasks)
    ho_idx = 0
    for item in arc_meta["holdout_items"]:
        cat = str(item["category"])
        raw = json.loads((root / item["rel_path"]).read_text(encoding="utf-8"))
        tr_pairs = [(_unwrap_1d_grid(e["input"]), _unwrap_1d_grid(e["output"])) for e in raw["train"]]
        te_pairs = [(_unwrap_1d_grid(e["input"]), _unwrap_1d_grid(e["output"])) for e in raw["test"]]

        tid_ho = f"ARC1D_HO_{ho_idx:02d}"
        holdout_tasks.append(
            _build_arc_task(
                task_id=tid_ho,
                tier=2,
                rule_family=f"ext_1d_arc_holdout:{cat}",
                train_pairs=tr_pairs,
                test_pairs=te_pairs,
            )
        )
        task_cat_map[tid_ho] = cat

        perm = _make_color_derangement(perm_seed, ho_idx)
        tid_hop = f"ARC1D_HOP_{ho_idx:02d}"
        p_tr_pairs = [(_apply_color_perm(x, perm), _apply_color_perm(y, perm)) for x, y in tr_pairs]
        p_te_pairs = [(_apply_color_perm(x, perm), _apply_color_perm(y, perm)) for x, y in te_pairs]
        perm_tasks.append(
            _build_arc_task(
                task_id=tid_hop,
                tier=2,
                rule_family=f"ext_1d_arc_perm_holdout:{cat}",
                train_pairs=p_tr_pairs,
                test_pairs=p_te_pairs,
            )
        )
        task_cat_map[tid_hop] = cat
        perm_maps[tid_hop] = perm
        ho_idx += 1

    tr_cats = set(ARC1D_TRAIN_CATEGORIES)
    ho_cats = set(ARC1D_HOLDOUT_CATEGORIES)
    tr_fps = {t.view.train_fingerprint for t in train_tasks}
    ho_fps = {t.view.train_fingerprint for t in holdout_tasks}
    hop_fps = {t.view.train_fingerprint for t in perm_tasks}

    split = External1DArcSplit(
        train_tasks=tuple(train_tasks),
        holdout_tasks=tuple(holdout_tasks),
        permuted_holdout_tasks=tuple(perm_tasks),
        train_categories=ARC1D_TRAIN_CATEGORIES,
        holdout_categories=ARC1D_HOLDOUT_CATEGORIES,
        category_overlap=len(tr_cats & ho_cats),
        fingerprint_overlap=len(tr_fps & ho_fps),
        perm_fingerprint_overlap=len(tr_fps & hop_fps),
        task_category_map=task_cat_map,
        permutation_maps=perm_maps,
        manifest_sha256=manifest_sha,
    )
    split.assert_strict_disjointness()
    return split


def load_list_functions_transfer_set(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    verify_manifest: bool = True,
) -> tuple[tuple[ArenaTask, ...], dict[str, str]]:
    """Load the SHA-256-verified 48-task `BIG-bench list_functions` zero-shot transfer set offline.

    Returns `(tasks, task_id_to_upstream_name)`. Strictly blind (`description` is NEVER exposed).
    """
    root = Path(data_root)
    mp = Path(manifest_path)
    manifest = verify_manifest_sha256(mp, data_root=root) if verify_manifest else json.loads(mp.read_text(encoding="utf-8"))

    lf_meta = manifest["benchmarks"]["list_functions"]
    budget = TaskBudget(timeout_sec=2.0, max_memory_mb=256, max_case_ms=300.0, max_eval_calls=200)
    tasks: list[ArenaTask] = []
    name_map: dict[str, str] = {}

    for idx, item in enumerate(lf_meta["items"]):
        up_name = str(item["upstream_name"])
        raw = json.loads((root / item["rel_path"]).read_text(encoding="utf-8"))
        exs = raw["examples"]
        if len(exs) < 16:
            raise ValueError(f"list_functions {up_name} has < 16 examples: {len(exs)}")
        parsed = [(json.loads(e["input"]), json.loads(e["target"])) for e in exs[:16]]
        tr_pairs = [ExamplePair(x, y) for x, y in parsed[:8]]
        te_pairs = [ExamplePair(x, y) for x, y in parsed[8:16]]

        tid = f"LF_ZS_{idx:02d}"
        view = BlindTaskView(
            task_id=tid,
            tier=3,
            input_schema="list[int] -> list[int]",
            train_examples=tuple(tr_pairs),
            budget=budget,
            entrypoint="solve",
        )
        oracle = HiddenOracleSpec(
            task_id=tid,
            tier=3,
            rule_family=f"ext_list_functions:{up_name}",
            ood_cases=tuple(te_pairs),
            complexity_cases=(),
            edge_cases=(),
            z3_verifier_spec=None,
        )
        tasks.append(ArenaTask(view=view, oracle=oracle))
        name_map[tid] = up_name

    if len(tasks) != LIST_FUNCTIONS_SAMPLE_COUNT:
        raise AssertionError(f"Expected {LIST_FUNCTIONS_SAMPLE_COUNT} list_functions tasks, got {len(tasks)}")
    return tuple(tasks), name_map


def freeze_external_benchmarks_once(
    *,
    arc_staging_dir: str | Path,
    arc_commit_sha: str,
    bigbench_commit_sha: str,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, Any]:
    """One-time acquisition & SHA-256 manifest freezer for `1D-ARC` (local clone) + `list_functions` (pinned SHA)."""
    import httpx

    root = Path(data_root)
    arc_src = Path(arc_staging_dir)
    arc_dst = root / "1d_arc"
    lf_dst = root / "list_functions"
    arc_dst.mkdir(parents=True, exist_ok=True)
    lf_dst.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}

    # 1. Copy 1D-ARC LICENSE.md and selected 18 × 6 = 108 task JSONs
    shutil.copy2(arc_src / "LICENSE.md", arc_dst / "LICENSE.md")
    file_hashes["1d_arc/LICENSE.md"] = _sha256_file(arc_dst / "LICENSE.md")

    train_items: list[dict[str, Any]] = []
    holdout_items: list[dict[str, Any]] = []

    for split_name, cats, bucket in (
        ("train", ARC1D_TRAIN_CATEGORIES, train_items),
        ("holdout", ARC1D_HOLDOUT_CATEGORIES, holdout_items),
    ):
        for cat in cats:
            src_cat_dir = arc_src / "dataset" / cat
            if not src_cat_dir.is_dir():
                raise FileNotFoundError(f"Missing 1D-ARC category dir: {src_cat_dir}")
            files = sorted(src_cat_dir.glob("*.json"), key=_numeric_task_sort_key)[:ARC1D_TASKS_PER_CATEGORY]
            if len(files) != ARC1D_TASKS_PER_CATEGORY:
                raise ValueError(f"Expected {ARC1D_TASKS_PER_CATEGORY} files in {cat}, got {len(files)}")
            dst_cat_dir = arc_dst / cat
            dst_cat_dir.mkdir(parents=True, exist_ok=True)
            for fp in files:
                dst_fp = dst_cat_dir / fp.name
                shutil.copy2(fp, dst_fp)
                rel = f"1d_arc/{cat}/{fp.name}"
                sha = _sha256_file(dst_fp)
                file_hashes[rel] = sha
                bucket.append({"split": split_name, "category": cat, "file": fp.name, "rel_path": rel, "sha256": sha})

    # 2. Fetch BIG-bench LICENSE and 48 evenly spaced list_functions task.json at pinned commit SHA
    bb_base = f"https://raw.githubusercontent.com/google/BIG-bench/{bigbench_commit_sha}"
    with httpx.Client(timeout=30.0) as client:
        lic_r = client.get(f"{bb_base}/LICENSE")
        lic_r.raise_for_status()
        (lf_dst / "LICENSE").write_bytes(lic_r.content)
        file_hashes["list_functions/LICENSE"] = _sha256_file(lf_dst / "LICENSE")

        lf_names = select_evenly_spaced_list_function_names()
        lf_items: list[dict[str, Any]] = []
        for name in lf_names:
            url = f"{bb_base}/bigbench/benchmark_tasks/list_functions/{name}/task.json"
            r = client.get(url)
            r.raise_for_status()
            dst_fp = lf_dst / f"{name}.json"
            dst_fp.write_bytes(r.content)
            rel = f"list_functions/{name}.json"
            sha = _sha256_file(dst_fp)
            file_hashes[rel] = sha
            lf_items.append({"upstream_name": name, "rel_path": rel, "sha256": sha})

    manifest = {
        "schema_version": "neuro_rsi_r2_external_manifest_v1",
        "frozen_policy": "SPEC_NEURO_RSI.md §6.2 pre-registered block split (immutable)",
        "benchmarks": {
            "1d_arc": {
                "repo": "https://github.com/khalil-research/1D-ARC",
                "commit_sha": arc_commit_sha,
                "license": "MIT",
                "license_rel_path": "1d_arc/LICENSE.md",
                "tasks_per_category": ARC1D_TASKS_PER_CATEGORY,
                "train_categories": list(ARC1D_TRAIN_CATEGORIES),
                "holdout_categories": list(ARC1D_HOLDOUT_CATEGORIES),
                "color_perm_seed": COLOR_PERM_DEFAULT_SEED,
                "train_count": len(train_items),
                "holdout_count": len(holdout_items),
                "train_items": train_items,
                "holdout_items": holdout_items,
            },
            "list_functions": {
                "repo": "https://github.com/google/BIG-bench",
                "subpath": "bigbench/benchmark_tasks/list_functions",
                "commit_sha": bigbench_commit_sha,
                "license": "Apache-2.0",
                "license_rel_path": "list_functions/LICENSE",
                "upstream_total": LIST_FUNCTIONS_TOTAL_UPSTREAM,
                "sampled_count": len(lf_items),
                "train_examples_per_task": 8,
                "test_examples_per_task": 8,
                "items": lf_items,
            },
        },
        "total_files": len(file_hashes),
        "files": dict(sorted(file_hashes.items())),
    }

    mp = root / "manifest_r2.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# ==============================================================================
# Stage R2-0B: BIG-bench `list_functions` Primary Block Split (Train 64 / Hold-out 64)
# ==============================================================================


@dataclass(frozen=True)
class ExternalListFunctionsSplit:
    """Strictly disjoint BIG-bench `list_functions` primary block split (c001..c125 vs c126..c250)."""

    train_tasks: tuple[ArenaTask, ...]
    holdout_tasks: tuple[ArenaTask, ...]
    train_names: tuple[str, ...]
    holdout_names: tuple[str, ...]
    block_overlap: int
    fingerprint_overlap: int
    task_name_map: dict[str, str]
    manifest_sha256: str

    def assert_strict_disjointness(self) -> None:
        if self.block_overlap != 0:
            raise AssertionError(f"list_functions block overlap violation: {self.block_overlap}")
        if self.fingerprint_overlap != 0:
            raise AssertionError(f"list_functions fingerprint overlap violation: {self.fingerprint_overlap}")
        if len(self.train_tasks) != 64 or len(self.holdout_tasks) != 64:
            raise AssertionError(
                f"Unexpected list_functions primary split sizes: train={len(self.train_tasks)}, holdout={len(self.holdout_tasks)}"
            )
        tr_nums = [int(nm[1:]) for nm in self.train_names]
        ho_nums = [int(nm[1:]) for nm in self.holdout_names]
        if max(tr_nums) >= min(ho_nums):
            raise AssertionError(
                f"Block boundary violation: max(train)={max(tr_nums)} >= min(holdout)={min(ho_nums)}"
            )


def parse_int_list_str(raw: Any) -> list[int]:
    """Strict non-eval parser for BIG-bench `list_functions` integer list strings (RFC §1.2 / §5.1)."""
    if isinstance(raw, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in raw):
        return [int(v) for v in raw]
    if not isinstance(raw, str):
        raise ValueError(f"Expected str or list[int], got {type(raw).__name__}")
    val = ast.literal_eval(raw.strip())
    if not isinstance(val, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in val):
        raise ValueError(f"Parsed value is not list[int]: {raw[:80]}")
    return [int(v) for v in val]


def select_list_functions_block_split() -> tuple[list[str], list[str]]:
    """Deterministic structural block split of BIG-bench `list_functions` (RFC §5.1):
    - Train 64: `[round(i * 124 / 63) for i in range(64)]` -> c001..c125
    - Hold-out 64: `[125 + round(i * 124 / 63) for i in range(64)]` -> c126..c250
    """
    train_indices = [round(i * 124 / 63) for i in range(64)]
    holdout_indices = [125 + round(i * 124 / 63) for i in range(64)]
    if len(set(train_indices)) != 64 or len(set(holdout_indices)) != 64:
        raise AssertionError("Non-unique block split indices")
    if max(train_indices) >= min(holdout_indices):
        raise AssertionError("Train/Hold-out block indices overlap")
    train_names = [f"c{idx + 1:03d}" for idx in train_indices]
    holdout_names = [f"c{idx + 1:03d}" for idx in holdout_indices]
    return train_names, holdout_names


def freeze_list_functions_primary_once(
    *,
    bigbench_commit_sha: str = BIGBENCH_PINNED_COMMIT_SHA,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, Any]:
    """One-time additive freeze of 128 `list_functions` tasks + LICENSE into `list_functions_r2/` & `manifest_r2_lf.json`.

    NEVER modifies `manifest_r2.json` or existing `data/external_benchmarks/list_functions/`.
    """
    import httpx

    root = Path(data_root)
    dst_dir = root / "list_functions_r2"
    dst_dir.mkdir(parents=True, exist_ok=True)
    existing_lf_dir = root / "list_functions"

    train_names, holdout_names = select_list_functions_block_split()
    all_names = list(train_names) + list(holdout_names)
    bb_base = f"https://raw.githubusercontent.com/google/BIG-bench/{bigbench_commit_sha}"

    file_hashes: dict[str, str] = {}

    # 1. LICENSE (copy from already-frozen identical commit if present, else fetch from pinned SHA)
    dst_lic = dst_dir / "LICENSE"
    if (existing_lf_dir / "LICENSE").is_file():
        shutil.copy2(existing_lf_dir / "LICENSE", dst_lic)
    else:
        r_lic = httpx.get(f"{bb_base}/LICENSE", timeout=30.0)
        r_lic.raise_for_status()
        dst_lic.write_bytes(r_lic.content)
    file_hashes["list_functions_r2/LICENSE"] = _sha256_file(dst_lic)

    # 2. Fetch 128 task JSONs (reuse byte-identical file from `list_functions/` if present at same commit, else fetch)
    to_fetch: list[str] = []
    for name in all_names:
        dst_fp = dst_dir / f"{name}.json"
        if (existing_lf_dir / f"{name}.json").is_file():
            shutil.copy2(existing_lf_dir / f"{name}.json", dst_fp)
        elif not dst_fp.is_file():
            to_fetch.append(name)

    if to_fetch:
        def _download_one(nm: str) -> tuple[str, bytes]:
            url = f"{bb_base}/bigbench/benchmark_tasks/list_functions/{nm}/task.json"
            r = httpx.get(url, timeout=30.0)
            r.raise_for_status()
            return nm, r.content

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for nm, content in pool.map(_download_one, to_fetch):
                (dst_dir / f"{nm}.json").write_bytes(content)

    # Validate & hash all 128 JSONs
    train_items: list[dict[str, Any]] = []
    holdout_items: list[dict[str, Any]] = []
    for split_name, names_list, bucket in (
        ("train", train_names, train_items),
        ("holdout", holdout_names, holdout_items),
    ):
        for nm in names_list:
            fp = dst_dir / f"{nm}.json"
            raw = json.loads(fp.read_text(encoding="utf-8"))
            exs = raw.get("examples") or []
            if len(exs) < 16:
                raise ValueError(f"{nm} has fewer than 16 examples: {len(exs)}")
            for e in exs[:16]:
                parse_int_list_str(e["input"])
                parse_int_list_str(e["target"])
            rel = f"list_functions_r2/{nm}.json"
            sha = _sha256_file(fp)
            file_hashes[rel] = sha
            bucket.append({"split": split_name, "upstream_name": nm, "rel_path": rel, "sha256": sha})

    manifest = {
        "schema_version": "neuro_rsi_r2_lf_primary_manifest_v1",
        "frozen_policy": "RFC_R2_0_EXTERNAL_BASELINE.md §5.1 structural block split (immutable)",
        "benchmark": {
            "name": "list_functions",
            "repo": "https://github.com/google/BIG-bench",
            "subpath": "bigbench/benchmark_tasks/list_functions",
            "commit_sha": bigbench_commit_sha,
            "license": "Apache-2.0",
            "license_rel_path": "list_functions_r2/LICENSE",
            "upstream_total": LIST_FUNCTIONS_TOTAL_UPSTREAM,
            "train_block_range": "c001..c125",
            "holdout_block_range": "c126..c250",
            "train_count": len(train_items),
            "holdout_count": len(holdout_items),
            "train_examples_per_task": 8,
            "test_examples_per_task": 8,
            "train_names": train_names,
            "holdout_names": holdout_names,
            "train_items": train_items,
            "holdout_items": holdout_items,
        },
        "total_files": len(file_hashes),
        "files": dict(sorted(file_hashes.items())),
    }

    mp = root / "manifest_r2_lf.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_list_functions_primary_split(
    *,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    manifest_path: str | Path = DEFAULT_LF_MANIFEST_PATH,
    verify_manifest: bool = True,
) -> ExternalListFunctionsSplit:
    """Load SHA-256-verified `list_functions` primary block split (Train 64 / Hold-out 64) strictly offline."""
    root = Path(data_root)
    mp = Path(manifest_path)
    manifest = verify_manifest_sha256(mp, data_root=root) if verify_manifest else json.loads(mp.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(mp)

    bm = manifest["benchmark"]
    budget = TaskBudget(timeout_sec=2.0, max_memory_mb=256, max_case_ms=300.0, max_eval_calls=200)

    train_tasks: list[ArenaTask] = []
    holdout_tasks: list[ArenaTask] = []
    train_names: list[str] = []
    holdout_names: list[str] = []
    task_name_map: dict[str, str] = {}

    for split_key, prefix, tier, target_tasks, target_names in (
        ("train_items", "LF_TR", 1, train_tasks, train_names),
        ("holdout_items", "LF_HO", 2, holdout_tasks, holdout_names),
    ):
        for idx, item in enumerate(bm[split_key]):
            up_name = str(item["upstream_name"])
            raw = json.loads((root / item["rel_path"]).read_text(encoding="utf-8"))
            exs = raw.get("examples") or []
            if len(exs) < 16:
                raise ValueError(f"list_functions {up_name} has < 16 examples: {len(exs)}")
            parsed = [(parse_int_list_str(e["input"]), parse_int_list_str(e["target"])) for e in exs[:16]]
            tr_pairs = tuple(ExamplePair(x, y) for x, y in parsed[:8])
            te_pairs = tuple(ExamplePair(x, y) for x, y in parsed[8:16])

            tid = f"{prefix}_{idx:02d}"
            view = BlindTaskView(
                task_id=tid,
                tier=tier,
                input_schema="list[int] -> list[int]",
                train_examples=tr_pairs,
                budget=budget,
                entrypoint="solve",
            )
            oracle = HiddenOracleSpec(
                task_id=tid,
                tier=tier,
                rule_family=f"ext_lf_{prefix.lower()}:{up_name}",
                ood_cases=te_pairs,
                complexity_cases=(),
                edge_cases=(),
                z3_verifier_spec=None,
            )
            target_tasks.append(ArenaTask(view=view, oracle=oracle))
            target_names.append(up_name)
            task_name_map[tid] = up_name

    tr_fps = {t.view.train_fingerprint for t in train_tasks}
    ho_fps = {t.view.train_fingerprint for t in holdout_tasks}
    split = ExternalListFunctionsSplit(
        train_tasks=tuple(train_tasks),
        holdout_tasks=tuple(holdout_tasks),
        train_names=tuple(train_names),
        holdout_names=tuple(holdout_names),
        block_overlap=len(set(train_names) & set(holdout_names)),
        fingerprint_overlap=len(tr_fps & ho_fps),
        task_name_map=task_name_map,
        manifest_sha256=manifest_sha,
    )
    split.assert_strict_disjointness()
    return split
