"""M2-v14 Option X, frozen Step 0 v8."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import re
import stat
import struct
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m2_hyper_rsi.m2_v5_local_llm import VRAMCapExceededError, query_gpu_vram_mib
from m2_hyper_rsi.m2_v10_factorial_abi import (
    _extract_v10_code,
    audit_helper_snippet_ast,
    eval_v10_hidden,
    eval_v10_public,
)
from m2_hyper_rsi.m2_v11_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    MetaGraphV11JobSession,
    _greedy_best_idx_v11,
    build_fixed_v11_solve_prompt,
    canon_ast_code,
)

ROOT = Path(__file__).resolve().parents[1]
J = dict[str, Any]
ASSETS: dict[str, str] = {
    "SPEC_NEURO_RSI.md": "fd9f031ee76143b9d2214d15198e571509925ca6e33847c427afc8c97fe3a116",
    ".agents/agents/auditor.md": "192efb6c614f86c9e9c6a351f1152f70ebcfa63ecc26c343308ec8c83d0e2e58",
    "data/external_benchmarks/m2_v10_algo/manifest_m2_v10_algo.json": "bd9249e51fc4f454692730f2669ea365d28c0f641562efd7fb6782486b5c4da1",
    "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json": "9e3087a328a36bb8aa09290c5d528ba01975861bd251d1dcdcad5f4f60fc6317",
    "data/external_benchmarks/m2_v10_algo/leetcode_test_mh_sealed.json": "17a6d7f12b2d7f2262a14fc8bf79b435550b75fe606b84098f1c8e9f12f804ed",
    "data/external_benchmarks/m2_v10_algo/evalplus_mbppplus_sealed.json": "d748752f7467b015c03989e1ded1bfa7d7d55f6b77fd17f8a81953deb855306a",
    "sandbox_outputs/m2_v12_evolve/m_best_v12.py": "8ba1e2476a2e56861ccb5b0a60ed3f5c09be8e0e88be3e33da2d0cae17711a17",
    "sandbox_outputs/m2_v12_evolve/evolver_v12_ckpt.json": "c1434d2a398c5500285b1bf64a0d82610183757881d31520a6c7889d481a1f08",
    "sandbox_outputs/m2_v12_evolve/experiment_prereg.json": "09e21682ca6c6a1b6b083f00ae609b7b334a095bdb42aba084e665e687bf5858",
    "sandbox_outputs/m2_v12_factorial16/m2_v12_factorial16_official_report.json": "9ac3b9fc0f3312e1ac238e9f730c5944d61ca6127c8a30877c8fddcedd422e70",
    "m2_hyper_rsi/domain_adapter.py": "03062cfede35e4104c616786195bd9570573c650a5392ae23143532532e6e359",
    "m2_hyper_rsi/hyper_loop.py": "bf849cc803bdfe1bd1e80ca678d63a943e55d4b9ed2bd569f9b636df64b31e54",
    "m2_hyper_rsi/m2_sandbox.py": "72a3f1d83efdf6a32e13167cb2fd2a28447b90c300d04f48515f6d080af66ddf",
    "m2_hyper_rsi/m2_v5_local_llm.py": "89ee73885640d60a6aec645acf8dc6b1fc6a947458b1a201b150f71f75f82163",
    "m2_hyper_rsi/m2_v5_synth_abi.py": "471a461320ca8a4593cc07e34ab4ee55e2a401dcda4969881ac6b882d62d41ed",
    "m2_hyper_rsi/m2_v9_general_abi.py": "e81107cbbe16c709700fa3d27261fd4f13b3aca6d28cc6902394b8b99365b361",
    "m2_hyper_rsi/m2_v10_benchmarks.py": "ea620133a7706fcb14f1ed009aad004e399dc0544e92d663de622c443b2cab6f",
    "m2_hyper_rsi/m2_v10_factorial_abi.py": "55cca29ca03c8f982b2033c5774c4ac73463d2f243980b50aa42da21263dbde5",
    "m2_hyper_rsi/m2_v11_factorial_abi.py": "fed8e053398231e4dbb24c10a4d517ffc1d5ab4ce6c544261085ad3562f9c428",
    "m2_hyper_rsi/m2_v12_factorial_abi.py": "572735eefe159284972075218aceed56f8832c0f000a940ad6c7ad0a017499c4",
    "m2_hyper_rsi/run_m2_v11_step.py": "f90c7950ae99d4501f4aea625a748fd5910c932d7c4ea00e5471f63cba78d3a1",
    "m2_hyper_rsi/run_m2_v12_step.py": "c682340e5cb024ddfb8984a4a3aa4a4a2d9eb3d381d12533d247f60649a39fc4",
}
BEST = "sandbox_outputs/m2_v12_evolve/m_best_v12.py"
DIRTY = (
    ".agents/agents/auditor.md",
    "m2_hyper_rsi/hyper_loop.py",
    "m2_hyper_rsi/m2_live_benchmark.py",
)
OPENED = "75190d837fc7fb4c2ccdb826d8a1280e0c6f6b14c87bfa6dbc04614cbf22386a"
REMAIN = "1162d5a89f63c7472c830691d45042d98c0ca4b500bacbb899d30053fc6c586f"
ARMS = ("0000", "0110", "0010", "0100")
SIZES = {"domain_b": 3, "domain_c": 4}
GGUF = Path(
    r"D:\AI\Ollama\models\blobs\sha256-02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"
)
MODEL = "qwen3.5:9b"
STOP = ["\n```\n", "\n```\r\n", "<|im_end|>"]
DUMMY = (
    "Hello",
    "return 0\n",
    "x = 1   ",
    "```python\nif x <= y: pass\n```",
    "π ≤ ３ → 日本語",
    "x += 1\n" * 120,
)
REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
POLICY = {
    "model": MODEL,
    "num_ctx": 32768,
    "num_predict": 768,
    "raw": True,
    "think": False,
    "num_gpu": 99,
    "temperature": 0.0,
    "explore_temperature": 0.55,
    "stop": STOP,
    "vram_cap_mib": 9950,
    "vram_cap_exception_note": "User approved 9B full GPU exception to 5632/9216 MiB",
    "budget_llm": 8,
    "budget_candidates": 8,
    "budget_public_evals": 8,
    "arm_order": list(ARMS),
    "block_sizes": SIZES,
    "seed_offsets": {"domain_b": 100000, "domain_c": 200000},
    "public_timeout_sec": 2.0,
    "hidden_timeout_sec": 4.0,
    "alpha": 0.01,
    "collapse_pt": -10,
    "transfer_pt": -2,
    "tle_limit": 0.1,
    "budget_regime": "EQUAL_PRIMITIVE_CAP_WITH_SYMMETRIC_EARLY_STOPPING",
    "physical_isolation": "Fresh session and empty helper registry per arm/block, block-local WAL/cache, arm-independent CRN. No guarantee of exchangeability.",
    "statistical_assumptions": "Independent block differences and sign symmetry under H0 assumed despite shared GPU, server and task ordering.",
    "past_inference_non_exposure_status": "UNVERIFIED_DUE_TO_HASH_ONLY_LEGACY_CACHE",
    "official_m2_spec_0_5_achieved": False,
    "official_m2_status": "OFFICIAL_M2_NOT_MET",
}
COST = (
    "llm_queries_used",
    "synthesized_candidates_used",
    "public_eval_invocations",
    "reserved_assert_units",
)
TOTAL = (
    "llm_queries",
    "synthesized_candidates",
    "public_eval_invocations",
    "reserved_assert_units",
)
MEAS = (
    "ast_rejected_evals",
    "subproc_executed_evals",
    "unknown_assert_eval_runs",
    "partial_assert_eval_runs",
    "measured_assert_evals",
    "rpc_calls",
    "rpc_errors",
)
WAL_ANOMALY_KINDS = frozenset(
    {
        "http_errors",
        "actual_input_truncations",
        "input_token_count_mismatches",
        "context_total_exceeded",
    }
)
ERRORS = (
    "http_errors",
    "retries",
    "generation_reserve_exceeded",
    "actual_input_truncations",
    "input_token_count_mismatches",
    "context_total_exceeded",
)
SUMMARY = "m2_v14_official_summary.json"
PREREG = "m2_v14_prereg.json"
REPORT = {
    "domain_b": "m2_v14_domain_b_leetcode117_report.json",
    "domain_c": "m2_v14_domain_c_mbppplus100_report.json",
}
ZERO = "0" * 64


def check(value: object, msg: str = "contract violation") -> None:
    if not value:
        raise ValueError(msg)


def wire(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    ).encode()


def sha(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def digest(obj: Any) -> str:
    return sha(wire(obj))


def safe(path: Path) -> Path:
    check(".." not in path.parts, "parent traversal")
    p = path.absolute()
    for f in (*reversed(p.parents), p):
        try:
            info = f.lstat()
        except FileNotFoundError:
            continue
        check(
            not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & 1024,
            f"reparse: {f}",
        )
    return p


def unique(items: list[tuple[str, Any]]) -> J:
    d = dict(items)
    check(len(d) == len(items), "duplicate JSON key")
    return d


def parse(raw: bytes) -> Any:
    obj = json.loads(raw, object_pairs_hook=unique)
    wire(obj)
    return obj


def read(p: Path) -> J:
    return parse(safe(p).read_bytes())


def filehash(p: Path) -> str:
    with safe(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(p: Path, h: str) -> J:
    raw = safe(p).read_bytes()
    check(sha(raw) == h, str(p))
    return parse(raw)


def chat(s: str) -> str:
    return f"<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


GGUF_SHA256 = "02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"
GGUF_SIZE = 5629109120


def blob_hash(path: Path, *, mock: bool = False) -> str:
    hasher = hashlib.sha256()
    with safe(path).open("rb") as stream:
        if not mock and (
            path.name != "sha256-" + GGUF_SHA256
            or os.fstat(stream.fileno()).st_size != GGUF_SIZE
        ):
            raise ValueError("GGUF_SIZE_OR_NAME_MISMATCH")
        while chunk := stream.read(8 * 1024 * 1024):
            hasher.update(chunk)
    actual = hasher.hexdigest()
    if not mock and actual != GGUF_SHA256:
        raise ValueError("GGUF_BLOB_MISMATCH")
    return actual


def tokenizer(path: Path) -> tuple[Callable[[str], int], J]:
    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
    )

    with safe(path).open("rb") as f:

        def number(fmt: str) -> Any:
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def item(t: int) -> Any:
            if t == 8:
                return f.read(number("Q")).decode()
            if t == 9:
                subtype = number("I")
                return [item(subtype) for _ in range(number("Q"))]
            return number("BbHhIif?XXQqd"[t])

        check(f.read(4) == b"GGUF" and number("I") in (2, 3))
        number("Q")
        meta = {}
        for _ in range(number("Q")):
            key = item(8)
            value = item(number("I"))
            if key.startswith("tokenizer.ggml."):
                meta[key[15:]] = value
    for k, v in {
        "model": "gpt2",
        "pre": "qwen35",
        "add_bos_token": False,
        "eos_token_id": 248046,
        "padding_token_id": 248044,
    }.items():
        check(meta[k] == v, k)
    vocab = meta["tokens"]
    check(
        len(vocab) == len(meta["token_type"]) == 248320
        and len(meta["merges"]) == 247587
    )
    tok = Tokenizer(
        models.BPE(
            {s: i for i, s in enumerate(vocab)},
            [tuple(m.split(" ", 1)) for m in meta["merges"]],
            byte_fallback=False,
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, trim_offsets=False, use_regex=False
            ),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(
        [
            AddedToken(s, special=True, normalized=False)
            for s, t in zip(vocab, meta["token_type"])
            if t in (3, 4)
        ]
    )
    cfg = {
        "serialized_sha256": sha(tok.to_str()),
        "add_special_tokens": False,
        "chat": chat("{raw_prompt}"),
        "dummy": list(DUMMY),
    }
    return lambda s: len(tok.encode(s, add_special_tokens=False).ids), {
        "gguf_tokenizer_meta_sha256": digest(meta),
        "tokenizer_config": cfg,
        "tokenizer_config_sha256": digest(cfg),
    }


PATCHES = (
    "45863c07c1183ca4e5baa0c55a08b4c8e83944a3ebaf48adeee22c76b86dca19",
    "ac812763741c408d6b18a0495efbb5732d20c5034076daf21b7c5de4e419b39c",
    "25abeb8b6b9453bd85f61a29cb09297f8cea98b1f6f9d944b0063c0172f31b2d",
)
RPC_NAMES = {"init_episode", "select_helpers", "select_next_action", "on_task_finished"}
EVENT_TOTALS = ("rpc_calls", "rpc_errors", *ERRORS)
REALIZED = (*TOTAL, "live_calls", "subproc_executed_evals", "measured_assert_evals")


def dirty_snapshot(git: Callable[..., bytes]) -> J:
    result = {}
    for p, patch in zip(DIRTY, PATCHES, strict=True):
        work = ASSETS.get(
            p, "03a94775ba11121f24255f74316ec625406984a6ea2a5774abde075a56fd5ba6"
        )
        actual = filehash(ROOT / p), sha(git("diff", "HEAD", "--", p))
        if actual != (work, patch):
            raise ValueError(f"DIRTY_HASH_MISMATCH {p} actual={actual}")
        result[p] = {"worktree_sha256": work, "git_diff_head_sha256": patch}
    return result


PREEXISTING_UNTRACKED_PY_FILES: frozenset[str] = frozenset(
    {
        "scripts/m2_b1/__init__.py",
        "scripts/m2_b1/host_r3h.py",
        "scripts/m2_b1/ir_spec.py",
        "scripts/m2_b1/references.py",
        "scripts/m2_b1/run_b1a_gate.py",
        "scripts/m2_b1/run_b1b_experiment.py",
        "scripts/m2_b1/search_arms.py",
        "scripts/m2_b1/wiring_audit.py",
        "scripts/m2_b1_gym/__init__.py",
        "scripts/m2_b1_gym/adapter.py",
        "scripts/m2_b1_gym/isolation.py",
        "scripts/m2_b1_gym/run_b1_v11_experiment.py",
        "scripts/m2_b1_gym/run_b1_v12_experiment.py",
        "scripts/m2_b1_sym/__init__.py",
        "scripts/m2_b1_sym/adapters.py",
        "scripts/m2_b1_sym/isolation.py",
        "scripts/m2_b1_sym/run_b1_sym_experiment.py",
        "scripts/m2_b2/__init__.py",
        "scripts/m2_b2/b2_selection.py",
        "scripts/m2_b2/isolation.py",
        "scripts/m2_b2/macro_search.py",
        "scripts/m2_b2/run_b2_v3_experiment.py",
        "scripts/m2_core/__init__.py",
        "scripts/m2_core/ir_spec.py",
        "scripts/m2_core/meta_policy.py",
        "scripts/m2_core/runtime.py",
        "scripts/m2_core/selection.py",
        "scripts/m2_core/wiring_audit.py",
        "scripts/m2_route_b_domains.py",
        "scripts/run_m2_route_b_precheck.py",
        "scripts/tools/audit_packet.py",
        "tests/test_audit_packet.py",
        "tests/test_m2_b1_experiment.py",
        "tests/test_m2_b1_foundation.py",
        "tests/test_m2_b1_sym.py",
        "tests/test_m2_b1_v11.py",
        "tests/test_m2_b1_v12.py",
        "tests/test_m2_b2_v3.py",
        "tests/test_m2_route_b_domains.py",
        "tests/test_m2_route_b_infra.py",
    }
)
V14_SOURCES = frozenset(
    {
        "m2_hyper_rsi/run_m2_v14_sealed_confirm.py",
        "scripts/tools/audit_m2_v14_packet.py",
        "tests/test_m2_v14_sealed_confirm.py",
    }
)


def verify_sources(git: Callable[..., bytes]) -> list[str]:
    current = set(
        git("ls-files", "--others", "--exclude-standard", "--", "*.py")
        .decode()
        .splitlines()
    )
    new_py = current - PREEXISTING_UNTRACKED_PY_FILES
    missing = PREEXISTING_UNTRACKED_PY_FILES - current
    if new_py != V14_SOURCES or missing:
        raise ValueError(
            f"UNTRACKED_PY_MISMATCH new={sorted(new_py)} missing={sorted(missing)}"
        )
    return sorted(PREEXISTING_UNTRACKED_PY_FILES)


def provenance() -> J:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)

    check(
        set(git("diff", "--name-only", "HEAD").decode().splitlines()) == set(DIRTY),
        "tracked diff",
    )
    check(all(filehash(ROOT / p) == v for p, v in ASSETS.items()), "immutable assets")
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(ROOT / ".agents/skills/neuro-rsi-audit/scripts/verify_invariants.py"),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    )
    return {
        "preexisting_untracked_py_files": verify_sources(git),
        "assets": ASSETS,
        "head": git("rev-parse", "HEAD").decode().strip(),
        "verify_invariants": True,
        "preexisting_dirty_tracked_files": dirty_snapshot(git),
        "sources": {
            p: filehash(ROOT / p)
            for p in [
                "m2_hyper_rsi/run_m2_v14_sealed_confirm.py",
                "scripts/tools/audit_m2_v14_packet.py",
                "tests/test_m2_v14_sealed_confirm.py",
            ]
        },
    }


def ids(tasks: list[J]) -> list[str]:
    return [t["task_id"] for t in tasks]


def history(root: Path, targets: set[str]) -> J:
    past = root / "sandbox_outputs"
    dirs = sorted(p for p in past.glob("m2_v1[0-3]_*") if safe(p).is_dir())
    files = [
        p
        for d in dirs
        for p in sorted(d.rglob("*"))
        if safe(p).is_file() and p.suffix in (".txt", ".py", ".jsonl", ".json")
    ]
    check(len(dirs) == 8 and len(files) == 55, "historical coverage")
    train = set(
        ids(read(root / "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json"))
    )

    def validate_train(ckpt: J, n: int) -> None:
        for key in ("m0_metrics", "best_metrics"):
            observed = ids(ckpt[key]["per_task"])
            check(
                len(observed) == len(set(observed)) == n
                and set(observed) <= train
                and targets.isdisjoint(observed),
                "training IDs",
            )

    ledgers = []
    for version in (10, 11, 12):
        d = f"m2_v{version}_factorial16"
        path = past / d / f"{d}_official_report.json"
        r = read(path)
        check(
            r["sealed_benchmark"] == "leetcode_mh"
            and r["n_sealed_tasks"] == 60
            and set(r["arms"]) == {format(i, "04b") for i in range(16)}
        )
        for arm in r["arms"].values():
            old = ids(arm["per_task"])
            check(
                len(old) == len(set(old)) == 60
                and sha(json.dumps(sorted(old))) == OPENED
                and targets.isdisjoint(old),
                "old IDs",
            )
        ledgers.append(path)
        for name in ("experiment_prereg.json", f"evolver_v{version}_ckpt.json"):
            p = past / f"m2_v{version}_evolve" / name
            x = read(p)
            check(
                x["difficulty"] == "medium"
                and (
                    "LeetCodeDataset" in x["benchmark"]
                    if name.startswith("experiment")
                    else x["n_train_tasks"] == 20
                )
            )
            if name.startswith("evolver"):
                validate_train(x, 20)
            ledgers.append(p)
    p = past / "m2_v13_pure/evolver_v13_ckpt.json"
    validate_train(read(p), 24)
    check("cache_stage1_v13" in read(p)["cache_stage1_path"])
    ledgers.append(p)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(targets))) + r")(?!\w)"
    )
    for f in files:
        check(not pattern.search(f.read_text(encoding="utf8")), f"past hit {f}")
    return {
        "files": {f.relative_to(root).as_posix(): filehash(f) for f in files},
        "ledgers": [f.relative_to(root).as_posix() for f in ledgers],
        "hits": 0,
        "opened_sha256": OPENED,
        "file_read": "LeetCode full JSON loaded historically, MBPP+ manifest/count",
        "content_view": "Non-viewing declared, not verifiable",
        "graded": "No overlap in recorded ledger",
        "past_inference_non_exposure_status": POLICY[
            "past_inference_non_exposure_status"
        ],
    }


def datasets() -> tuple[dict[str, list[J]], J]:
    base = ROOT / "data/external_benchmarks/m2_v10_algo"
    old = set(
        ids(
            read(
                ROOT
                / "sandbox_outputs/m2_v12_factorial16/m2_v12_factorial16_official_report.json"
            )["arms"]["0001"]["per_task"]
        )
    )
    all_b = read(base / "leetcode_test_mh_sealed.json")
    all_c = read(base / "evalplus_mbppplus_sealed.json")
    b = [t for t in all_b if t["task_id"] not in old]
    check(
        len(all_b) == 177
        and len(all_c) == 200
        and len(set(ids(b))) == 117
        and sha(json.dumps(ids(b))) == REMAIN
        and Counter(t["difficulty"] for t in b) == {"Medium": 40, "Hard": 77}
    )
    targets = set(ids(b) + ids(all_c))
    check(len(targets) == 317 and not old & targets)
    return {"domain_b": b, "domain_c": all_c[:100]}, history(ROOT, targets)


def layout(data: dict[str, list[J]]) -> J:
    return {
        d: [
            {
                "task_id": t["task_id"],
                "difficulty": t["difficulty"],
                "n_public": len(t["public_asserts"]),
            }
            for t in tasks
        ]
        for d, tasks in data.items()
    }


def unit_order(tasks: list[J], k: int) -> list[list[Any]]:
    check(len(tasks) > 0 and len(tasks) % k == 0)
    return [list(pair) for pair in product(range(len(tasks) // k), ARMS)]


def publish(p: Path, obj: J, replace: bool = False) -> None:
    safe(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("xb") as stream:
        stream.write(wire(obj))
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(tmp, p)
    elif os.name == "nt":
        os.rename(tmp, p)
    else:
        os.link(tmp, p)
        tmp.unlink()


def classify_token_anomalies(
    pre_truncation_input_tokens: int,
    prompt_eval_count: int | None,
    eval_count: int | None,
    num_ctx: int,
    num_predict: int,
) -> dict[str, bool]:
    n = pre_truncation_input_tokens
    m = prompt_eval_count
    cut = n > num_ctx and m is not None and m < n
    return {
        "generation_reserve_exceeded": n + num_predict > num_ctx,
        "actual_input_truncated": cut,
        "input_token_count_mismatch": m is not None and m != n and not cut,
        "context_total_exceeded": m is not None
        and eval_count is not None
        and m + eval_count > num_ctx,
    }


def post(path: str, payload: J) -> J:
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        conn.request(
            "POST", "/api/" + path, wire(payload), {"Content-Type": "application/json"}
        )
        r = conn.getresponse()
        check(r.status == 200, f"HTTP {r.status}")
        data = parse(r.read())
        check("error" not in data, "Ollama error")
        return data
    finally:
        conn.close()


def payload(prompt: str, seed: int, temp: float, predict: int) -> J:
    return {
        "model": MODEL,
        "raw": True,
        "think": False,
        "stream": False,
        "prompt": prompt,
        "options": {
            "num_gpu": 99,
            "num_ctx": 32768,
            "num_predict": predict,
            "temperature": temp,
            "seed": seed,
            "stop": STOP,
        },
    }


def parity(count: Callable[[str], int], send: Callable[[J], J]) -> list[J]:
    rows = []
    for s in DUMMY:
        p = chat(s)
        actual = send(payload(p, 1, 0.0, 1)).get("prompt_eval_count")
        n = count(p)
        check(type(actual) is int and actual == n > 0, "TOKENIZER_PARITY_GATE_FAILED")
        rows.append(
            {
                "rendered_prompt_sha256": sha(p),
                "pre_truncation_input_tokens": n,
                "prompt_eval_count": actual,
            }
        )
    return rows


def identity(kind: str, p: J) -> tuple[Any, ...]:
    if kind == "LLM":
        return (kind, p["cache_key"])
    return (
        kind,
        p["arm"],
        p["task_id"],
        p["attempt_idx"] if kind == "PUBLIC_EVAL" else None,
    )


REQUEST_KEYS = {
    "LLM": set(
        "arm task_id llm_step cache_key rendered_prompt_sha256 pre_truncation_input_tokens seed temperature".split()
    ),
    "PUBLIC_EVAL": set(
        "arm task_id attempt_idx llm_step cache_key code_sha256 injected_helpers_sha256 timeout_sec".split()
    ),
    "HIDDEN": set(
        "arm task_id evaluated_code_sha256 injected_helpers_sha256 timeout_sec".split()
    ),
}


def validate_completion(op: str, request: J, result: J) -> None:
    fields = {
        "LLM": {"entry"},
        "PUBLIC_EVAL": {"attempt_record", "raw_ev_snapshot"},
        "HIDDEN": {"hidden_eval"},
    }
    check(set(result) == REQUEST_KEYS[op] | fields[op], "COMPLETE_INPUT_MISMATCH")
    nested = result[
        {"LLM": "entry", "PUBLIC_EVAL": "attempt_record", "HIDDEN": "hidden_eval"}[op]
    ]
    for name, v in request.items():
        check(
            name in result and wire(result[name]) == wire(v), "COMPLETE_INPUT_MISMATCH"
        )
        if op != "HIDDEN" or name not in ("arm", "task_id"):
            check(
                name in nested and wire(nested[name]) == wire(v),
                "COMPLETE_INPUT_MISMATCH",
            )


def empty_head(d: str, h: str) -> J:
    return dict(schema="M2_V14_WAL_HEAD_V1", domain=d, prereg_hash=h, blocks={})


def verify_heads(
    root: Path, d: str, h: str, refs: J, recover_block: int | None = None
) -> J:
    """Authenticate the published boundary. Never adopt extra bytes here."""
    try:
        encoded = safe(root / "wal_head.json").read_bytes()
        head = parse(encoded)
        check(wire(head) == encoded)
        blocks = head["blocks"]
        check(
            isinstance(blocks, dict)
            and wire(head) == wire(dict(empty_head(d, h), blocks=blocks))
        )
        names = {safe(f).name for f in root.iterdir()}
        for s, ref in blocks.items():
            name = f"block_{int(s):02d}_wal.jsonl"
            check(s == str(int(s)) and int(s) >= 0)
            if name not in names:
                raise ValueError("WAL_TRUNCATED_OR_MISSING")
            raw = safe(root / name).read_bytes()
            if len(raw) < ref["byte_len"] or not raw:
                raise ValueError("WAL_TRUNCATED_OR_MISSING")
            cut = ref["byte_len"]
            check(type(cut) is int and cut > 0 and raw[cut - 1] == 10)
            check(raw.endswith(b"\n") and b"\r" not in raw)
            check(len(raw) == cut or int(s) == recover_block)
            prefix = raw[:cut]
            lines = prefix[:-1].split(b"\n")
            check(
                wire(ref)
                == wire(
                    dict(
                        file=name,
                        seq=len(lines),
                        byte_len=cut,
                        prefix_sha256=sha(prefix),
                        tail_record_sha256=parse(lines[-1])["record_sha256"],
                    )
                )
            )
            if s in refs:
                check(
                    refs[s]["committed_seq"] <= len(lines)
                    and refs[s]["committed_byte_len"] <= cut
                )
        check(refs.keys() <= blocks.keys())
        expected = {"wal_head.json", *(v["file"] for v in blocks.values())}
        if recover_block is not None and str(recover_block) not in blocks:
            first = f"block_{recover_block:02d}_wal.jsonl"
            if first in names:
                raw = safe(root / first).read_bytes()
                check(raw.endswith(b"\n") and b"\r" not in raw)
                expected.add(first)
        check(names == expected)
        return head
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        if str(exc) == "WAL_TRUNCATED_OR_MISSING":
            raise
        raise ValueError("WAL_HEAD_MISMATCH") from exc


class _ReplayBoundary(Exception):
    """The next operation has no persisted result in this partial arm."""


class Journal:
    def __init__(
        self, path: Path, d: str, b: int, h: str, prefix: J | None, arm: str | None
    ):
        self.path = safe(path)
        self.meta = {"prereg_hash": h, "domain": d, "block_id": b}
        self.done: dict[tuple[Any, ...], J] = {}
        self.used: set[tuple[Any, ...]] = set()
        self.seq = 0
        self.tail = ZERO
        self.read_only = False
        self.probing = False
        buf = path.read_bytes() if path.exists() else b""
        self.hasher = hashlib.sha256(buf)
        self.length = len(buf)
        self.head_path = safe(path.parent / "wal_head.json")
        self.anomalies: list[J] = []
        cut = 0
        if prefix is not None:
            cut = prefix["committed_byte_len"]
            check(
                prefix["file"] == path.name
                and len(buf) >= cut > 0
                and sha(buf[:cut]) == prefix["committed_prefix_sha256"],
                "WAL prefix",
            )
            check(
                prefix["block_fully_committed"] is (arm is None)
                and (arm is not None or len(buf) == cut),
                "closed WAL",
            )
        for n, part in enumerate((buf[:cut], buf[cut:])):
            pending = None
            check(not part or part.endswith(b"\n"), "CORRUPT_WAL_RECORD")
            for line in part.splitlines():
                rec = parse(line)
                check(
                    wire(rec) == line
                    and set(rec)
                    == self.meta.keys()
                    | {"seq", "prev_record_sha256", "op", "payload", "record_sha256"}
                    and all(wire(rec[k]) == wire(v) for k, v in self.meta.items()),
                    "WAL_METADATA",
                )
                rh = rec.pop("record_sha256")
                check(
                    type(rec["seq"]) is int
                    and rec["seq"] == self.seq + 1
                    and rec["prev_record_sha256"] == self.tail
                    and digest(rec) == rh,
                    "WAL chain",
                )
                self.seq += 1
                self.tail = rh
                p = rec["payload"]
                if rec["op"].endswith("_INTENT"):
                    check(set(p) == REQUEST_KEYS.get(rec["op"][:-7]), "INTENT_FIELDS")
                check(not n or p["arm"] == arm, "unexpected WAL arm")
                if rec["op"] == "ANOMALY_EVENT":
                    check(
                        p.get("kind") in WAL_ANOMALY_KINDS,
                        "DISALLOWED_ANOMALY_EVENT_KIND",
                    )
                    check(
                        set(p) == {"arm", "task_id", "llm_step", "kind", "detail"}
                        and type(p["llm_step"]) is int
                        and 0 <= p["llm_step"] < 8
                        and isinstance(p["detail"], str),
                        "ANOMALY_EVENT_INVALID",
                    )
                    if pending:
                        check(
                            pending[0] == "LLM"
                            and all(
                                wire(p[f]) == wire(pending[1][f])
                                for f in ("arm", "task_id", "llm_step")
                            ),
                            "ANOMALY_ORDER",
                        )
                        # A response failure is terminal. Never allow a completion or retry.
                        raise ValueError("AMBIGUOUS_IN_FLIGHT_LLM_CALL")
                    raise ValueError("ANOMALY_ORDER")
                if rec["op"] == "RPC_EVENT":
                    check(
                        pending is None and p["rpc_name"] in RPC_NAMES,
                        "UNKNOWN_RPC_NAME",
                    )
                    check(
                        set(p)
                        == {
                            "arm",
                            "task_id",
                            "rpc_idx",
                            "rpc_name",
                            "rpc_input",
                            "input_sha256",
                            "ok",
                            "result",
                            "error",
                        },
                        "RPC_EVENT_INVALID",
                    )
                    key = ("RPC", p["arm"], p["task_id"], p["rpc_idx"], p["rpc_name"])
                    check(key not in self.done, "duplicate RPC")
                    self.done[key] = dict(p, wal_seq=self.seq)
                    if not n:
                        self.used.add(key)
                    continue
                op, phase = rec["op"].rsplit("_", 1)
                check(op in ("LLM", "HIDDEN", "PUBLIC_EVAL"))
                if phase == "INTENT":
                    key = identity(op, p)
                    check(pending is None and key not in self.done, "duplicate intent")
                    pending = (op, p)
                else:
                    check(
                        phase == "COMPLETE"
                        and pending is not None
                        and pending[0] == op,
                        "orphan completion",
                    )
                    validate_completion(op, pending[1], p)
                    key = identity(op, pending[1])
                    if op == "HIDDEN":
                        validate_hidden(p["hidden_eval"])
                    self.done[key] = dict(p, wal_seq=self.seq)
                    if not n:
                        self.used.add(key)
                    pending = None
            if pending:
                raise ValueError(
                    "AMBIGUOUS_IN_FLIGHT_"
                    + {
                        "LLM": "LLM_CALL",
                        "PUBLIC_EVAL": "PUBLIC_EVAL",
                        "HIDDEN": "HIDDEN_EVAL",
                    }[pending[0]]
                )
            if not n and prefix:
                check(
                    self.seq == prefix["committed_seq"]
                    and self.tail == prefix["committed_tail_record_sha256"]
                )
        self.replay = [k for k in self.done if k not in self.used]

    def append(self, op: str, p: J) -> None:
        check(not self.read_only, "COMMITTED_WAL_MISSING")
        record = dict(
            self.meta, seq=self.seq + 1, prev_record_sha256=self.tail, op=op, payload=p
        )
        record["record_sha256"] = digest(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        head = read(self.head_path)
        block = str(self.meta["block_id"])
        prev = head["blocks"].get(block)
        check(
            prev == self.head_ref() if self.seq else prev is None, "WAL_HEAD_MISMATCH"
        )
        line = wire(record) + b"\n"
        with safe(self.path).open("ab" if self.seq else "xb") as f:
            check(f.tell() == self.length, "WAL_HEAD_MISMATCH")
            check(f.write(line) == len(line))
            f.flush()
            os.fsync(f.fileno())
        self.seq += 1
        self.tail = record["record_sha256"]
        self.length += len(line)
        self.hasher.update(line)
        head["blocks"][block] = self.head_ref()
        publish(self.head_path, head, replace=True)

    def head_ref(self) -> J:
        return dict(
            file=self.path.name,
            seq=self.seq,
            byte_len=self.length,
            prefix_sha256=self.hasher.hexdigest(),
            tail_record_sha256=self.tail,
        )

    def rpc_event(self, req: J, call: Callable[[], J]) -> J:
        key = ("RPC", req["arm"], req["task_id"], req["rpc_idx"], req["rpc_name"])
        check(key not in self.used)
        if self.replay:
            check(self.replay[0][0] != "ANOMALY", "ANOMALY_ORDER")
            check(self.replay.pop(0) == key, "RPC replay diverged")
        else:
            if self.probing:
                raise _ReplayBoundary
            check(not self.read_only, "COMMITTED_RPC_MISSING")
            event = dict(req, **call())
            self.append("RPC_EVENT", event)
            self.done[key] = dict(event, wal_seq=self.seq)
        self.used.add(key)
        event = self.done[key]
        check(
            all(wire(event[k]) == wire(v) for k, v in req.items()), "RPC_INPUT_MISMATCH"
        )
        check(
            type(event["ok"]) is bool
            and isinstance(event["result"], dict)
            and isinstance(event["error"], str)
            and event["ok"] == (not event["error"]),
            "RPC_EVENT_INVALID",
        )
        return event

    def execute(self, kind: str, req: J, call: Callable[[], J]) -> J:
        key = identity(kind, req)
        if key not in self.used:
            if self.replay:
                check(self.replay[0][0] != "ANOMALY", "ANOMALY_ORDER")
                check(self.replay.pop(0) == key, "replay diverged")
            else:
                if self.probing:
                    raise _ReplayBoundary
                self.append(kind + "_INTENT", req)
                result = dict(req, **call())
                if kind == "HIDDEN":
                    validate_hidden(result["hidden_eval"])
                self.append(kind + "_COMPLETE", result)
                self.done[key] = dict(result, wal_seq=self.seq)
            self.used.add(key)
        row = self.done[key]
        check(
            all(
                wire(row[k]) == wire(v)
                for k, v in req.items()
                if kind != "LLM" or k != "arm"
            ),
            "WAL input mismatch",
        )
        return row

    def prefix(self, full: bool) -> J:
        check(not self.replay, "unconsumed records")
        return {
            "file": self.path.name,
            "committed_seq": self.seq,
            "committed_byte_len": self.path.stat().st_size,
            "committed_prefix_sha256": filehash(self.path),
            "committed_tail_record_sha256": self.tail,
            "block_fully_committed": full,
        }

    def entries(self) -> J:
        return {k[1]: v["entry"] for k, v in self.done.items() if k[0] == "LLM"}


class StrictV14OllamaProposer:
    def __init__(self, count: Callable[[str], int], send: Callable[[J], J]):
        self.count, self.send = count, send
        self.errors: Counter[str] = Counter()

    def ask(
        self,
        j: Journal,
        arm: str,
        task: str,
        s: int,
        prompt: str,
        seed: int,
        temp: float,
    ) -> tuple[str, J]:
        rendered = chat(prompt)
        n = self.count(rendered)

        def anomaly(kind: str, detail: str) -> None:
            check(kind in WAL_ANOMALY_KINDS, "DISALLOWED_ANOMALY_EVENT_KIND")
            event = dict(arm=arm, task_id=task, llm_step=s, kind=kind, detail=detail)
            j.append("ANOMALY_EVENT", event)
            j.anomalies.append(event)
            self.errors[kind] += 1

        if classify_token_anomalies(n, None, None, 32768, 768)[
            "generation_reserve_exceeded"
        ]:
            self.errors["generation_reserve_exceeded"] += 1
            raise ValueError("generation_reserve_exceeded")
        data = payload(rendered, seed, temp, 768)
        key = digest([j.meta, task, data])
        req = {
            "arm": arm,
            "task_id": task,
            "llm_step": s,
            "cache_key": key,
            "rendered_prompt_sha256": sha(rendered),
            "pre_truncation_input_tokens": n,
            "seed": seed,
            "temperature": temp,
        }

        def generate() -> J:
            try:
                r = self.send(data)
                a, e = r["prompt_eval_count"], r["eval_count"]
                check(type(e) is int and 0 <= e <= 768, "EVAL_COUNT_OUT_OF_RANGE")
                check(
                    type(a) is int
                    and a > 0
                    and r["done"] is True
                    and isinstance(r["response"], str)
                    and r["done_reason"]
                )
            except Exception as exc:
                anomaly("http_errors", str(exc))
                raise
            flags = classify_token_anomalies(n, a, e, 32768, 768)
            for flag, bad in flags.items():
                if bad:
                    anomaly(
                        {
                            "actual_input_truncated": "actual_input_truncations",
                            "input_token_count_mismatch": "input_token_count_mismatches",
                        }.get(flag, flag),
                        f"pre={n} prompt={a} eval={e}",
                    )
            if any(flags.values()):
                raise ValueError(next(k for k, v in flags.items() if v))
            return {
                "entry": dict(
                    j.meta,
                    **req,
                    key=key,
                    num_ctx=32768,
                    num_predict=768,
                    raw_prompt_sha256=sha(prompt),
                    rendered_prompt=rendered,
                    prompt_eval_count=a,
                    eval_count=e,
                    done_reason=r["done_reason"],
                    response_text=r["response"],
                    response_sha256=sha(r["response"]),
                    **flags,
                )
            }

        rec = j.execute("LLM", req, generate)
        v = rec["entry"].get("eval_count")
        check(type(v) is int and 0 <= v <= 768, "EVAL_COUNT_OUT_OF_RANGE")
        try:
            entry = rec["entry"]
            a, v = entry["prompt_eval_count"], entry["eval_count"]
            check(type(a) is int and a > 0)
            check(
                isinstance(entry["response_text"], str)
                and isinstance(entry["done_reason"], str)
                and entry["done_reason"]
            )
            actual = self.count(entry["rendered_prompt"])
            flags = classify_token_anomalies(actual, a, v, 32768, 768)
            check(actual == n and not any(flags.values()))
            expected = dict(
                j.meta,
                **dict(req, arm=rec["arm"]),
                key=digest([j.meta, task, data]),
                num_ctx=32768,
                num_predict=768,
                raw_prompt_sha256=sha(prompt),
                rendered_prompt=rendered,
                prompt_eval_count=a,
                eval_count=v,
                response_text=entry["response_text"],
                response_sha256=sha(entry["response_text"]),
                done_reason=entry["done_reason"],
                **flags,
            )
            check(wire(entry) == wire(expected))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError("INVALID_CACHED_LLM_ENTRY") from exc
        ledger = {
            k: v
            for k, v in entry.items()
            if k not in ("rendered_prompt", "response_text")
        }
        ledger.update(arm=arm, cache_hit=rec["arm"] != arm, wal_seq=rec["wal_seq"])
        return entry["response_text"], ledger


def public_record(req: J, ev: J, asserts: list[str]) -> J:
    n = len(asserts)
    check(type(ev["total"]) is int and ev["total"] == n, "PUBLIC_TOTAL")
    check(
        type(ev["passed"]) is int
        and type(ev["ast_ok"]) is bool
        and type(ev["timeout"]) is bool
        and isinstance(ev["traces"], list),
        "PUBLIC_TYPES",
    )
    err = ev["error"]
    length = len(ev["traces"])
    check(0 <= ev["passed"] <= length <= n)
    check(
        all(type(t["ok"]) is bool for t in ev["traces"])
        and sum(t["ok"] for t in ev["traces"]) == ev["passed"],
        "PUBLIC_PASSED_TRACES_MISMATCH",
    )
    status = (
        "AST_REJECTED"
        if not ev["ast_ok"]
        else "TIMEOUT"
        if ev["timeout"]
        else "SUBPROC_ERROR"
        if err.startswith("subproc_rc=")
        else "JSON_ERROR"
        if err.startswith("json_error:")
        else "OK_COMPLETE"
        if length == n
        else "OK_PARTIAL"
    )
    if status.startswith("OK_"):
        check(
            all(
                tr.get("assert_src") == asserts[i] for i, tr in enumerate(ev["traces"])
            ),
            "PUBLIC_ASSERT_SRC",
        )
    else:
        check(not length and ev["passed"] == 0, "PUBLIC_FAILURE_TRACES")
    rate = ev.get("pass_rate")
    expected = round(100.0 * sum(tr["ok"] for tr in ev["traces"]) / n, 4) if n else 0.0
    check(type(rate) in (int, float) and rate == expected, "PUBLIC_PASS_RATE")
    return dict(
        req,
        source=f"llm_step_{req['attempt_idx']}",
        ast_ok=ev["ast_ok"],
        term_status=status,
        traces_len=length,
        public_passed=ev["passed"],
        public_total=n,
        public_timeout=ev["timeout"],
        passed_all_public=status == "OK_COMPLETE" and n > 0 and ev["passed"] == n,
    )


def validate_hidden(h: J) -> None:
    check(
        type(h.get("passed_all")) is bool and type(h.get("timeout")) is bool,
        "HIDDEN_BOOL_INVALID",
    )
    check(isinstance(h.get("error"), str), "HIDDEN_ERROR_INVALID")
    check(not (h["passed_all"] and h["timeout"]), "HIDDEN_PASS_TIMEOUT")
    check(not h["passed_all"] or h["error"] == "", "HIDDEN_PASS_WITH_ERROR")


def task_metrics(at: list[J], idx: int, h: J) -> J:
    validate_hidden(h)
    n = len(at)
    check(
        1 <= n <= 8
        and 0 <= idx < n
        and not any(a["passed_all_public"] for a in at[:-1])
    )
    passed = at[-1]["passed_all_public"]
    check(passed or n == 8)
    check(
        h["evaluated_code_sha256"] == at[idx]["code_sha256"]
        and h["injected_helpers_sha256"] == at[idx]["injected_helpers_sha256"]
    )
    terms = Counter(a["term_status"] for a in at)
    return {
        "llm_queries_used": n,
        "synthesized_candidates_used": n,
        "public_eval_invocations": n,
        "reserved_assert_units": n * at[0]["public_total"],
        "ast_rejected_evals": terms["AST_REJECTED"],
        "subproc_executed_evals": n - terms["AST_REJECTED"],
        "unknown_assert_eval_runs": sum(
            terms[k] for k in ("TIMEOUT", "JSON_ERROR", "SUBPROC_ERROR")
        ),
        "partial_assert_eval_runs": terms["OK_PARTIAL"],
        "measured_assert_evals": sum(
            a["traces_len"] for a in at if a["term_status"].startswith("OK_")
        ),
        "early_stopped": passed,
        "first_public_pass_step": n if passed else 9,
        "selected_public_timeout": at[idx]["public_timeout"],
        "any_attempt_public_timeout": bool(terms["TIMEOUT"]),
        "hidden_timeout": h["timeout"],
        "eval_exact_solve": h["passed_all"],
        "eval_pass_rate": 100.0 if h["passed_all"] else 0.0,
    }


def run_unit(
    tasks: list[J],
    arm: str,
    j: Journal,
    proposer: StrictV14OllamaProposer,
    best: str,
    session: Callable[..., Any] = MetaGraphV11JobSession,
    public: Callable[..., J] = eval_v10_public,
    hidden: Callable[..., J] = eval_v10_hidden,
) -> list[J]:
    b = j.meta["block_id"]
    d = j.meta["domain"]
    lib, tree = arm[1] == "1", arm[2] == "1"
    cfg = {
        "budget_llm": 8,
        "budget_eval": 8,
        "n_tasks": len(tasks),
        "factor_a": False,
        "factor_b": lib,
        "factor_c": tree,
        "factor_d": False,
    }
    sess = (
        None
        if j.read_only
        else session(META_GRAPH_V11_FAIR_BASELINE_CODE if arm == "0000" else best)
    )
    registry: J = {}
    rows: list[J] = []
    state: J = {}

    def rpc(method: str, **kw: Any) -> J:
        nonlocal state
        check(method in RPC_NAMES, "UNKNOWN_RPC_NAME")

        def invoke() -> J:
            try:
                res = sess.rpc(method, parse(wire(kw)), timeout_sec=4.0)
                check(
                    res.get("ok") is True and isinstance(res.get("result"), dict),
                    str(res.get("error")),
                )
                result = parse(wire(res["result"]))
                check(method == "init_episode" or isinstance(result["state"], dict))
                return dict(ok=True, result=result, error="")
            except Exception as exc:
                return dict(ok=False, result={}, error=str(exc) or type(exc).__name__)

        event = j.rpc_event(
            dict(
                arm=arm,
                task_id=tid,
                rpc_idx=row["rpc_calls"],
                rpc_name=method,
                rpc_input=parse(wire(kw)),
                input_sha256=digest(kw),
            ),
            invoke,
        )
        row["rpc_calls"] += 1
        row["rpc_methods"].append(method)
        row["rpc_trace"].append(
            {k: event[k] for k in ("rpc_idx", "rpc_name", "ok", "error", "wal_seq")}
        )
        if event["ok"] is False:
            row["rpc_errors"] += 1
            row["rpc_error_events"].append({"method": method, "error": event["error"]})
            if method == "init_episode":
                state = {}
            return {}
        check(event["ok"] is True)
        result = event["result"]
        state = result if method == "init_episode" else result["state"]
        check(isinstance(state, dict), "RPC_STATE")
        return result

    try:
        if not j.read_only:
            sess.start()
        for pos, t in enumerate(tasks):
            tid = t["task_id"]
            row = {
                "task_id": tid,
                "block_id": b,
                "difficulty": t["difficulty"],
                "rpc_calls": 0,
                "rpc_errors": 0,
                "helper_registry_size_before": len(registry),
                "rpc_trace": [],
                "rpc_methods": [],
                "rpc_error_events": [],
                "attempts": [],
                "llm_call_ledger": [],
            }
            rows.append(row)
            if not pos or not lib:
                rpc("init_episode", meta_cfg=cfg)
            view = {
                "entry_point": t["entry_point"],
                "method_name": t.get("method_name") or t["entry_point"],
                "public_asserts": t["public_asserts"],
                "n_public": len(t["public_asserts"]),
                "available_helpers": [
                    {
                        "id": i,
                        "name": h["name"],
                        "signature": h["signature"],
                        "hits": h["hits"],
                    }
                    for i, h in registry.items()
                ],
            }
            chosen = []
            if registry:
                chosen = [
                    registry[x]
                    for x in rpc(
                        "select_helpers", state=state, task_view=view, max_helpers=3
                    ).get("helper_ids", [])
                    if x in registry
                ][:3]
            helpers = "\n\n".join(x["code"] for x in chosen) + ("\n" if chosen else "")
            row["injected_helpers_sha256"] = sha(helpers)
            archive: list[J] = []
            for s in range(8):
                act = {}
                if s and tree:
                    act = rpc(
                        "select_next_action",
                        state=state,
                        task_view=view,
                        archive=archive,
                        gen_tests=[],
                        llm_step=s,
                        budget_llm=8,
                    )
                    check(act.get("action", "solve") == "solve")
                parent = act.get(
                    "parent_idx", _greedy_best_idx_v11(archive) if s else None
                )
                check(
                    parent is None or (type(parent) is int and 0 <= parent < s),
                    "RPC_PARENT",
                )
                prompt = build_fixed_v11_solve_prompt(
                    t,
                    archive[parent] if parent is not None else None,
                    [x["signature"] for x in chosen],
                )
                seed = (
                    POLICY["seed_offsets"][d] + (b * len(tasks) + pos) * 1009 + s * 97
                )
                raw, log = proposer.ask(
                    j,
                    arm,
                    tid,
                    s,
                    prompt,
                    seed,
                    0.55 if act.get("explore") or (s and parent is None) else 0.0,
                )
                row["llm_call_ledger"].append(log)
                code = _extract_v10_code(raw)
                req = {
                    "arm": arm,
                    "task_id": tid,
                    "attempt_idx": s,
                    "llm_step": s,
                    "cache_key": log["cache_key"],
                    "code_sha256": sha(code),
                    "injected_helpers_sha256": sha(helpers),
                    "timeout_sec": 2.0,
                }

                def evaluate(
                    code: str = code,
                    t: J = t,
                    helpers: str = helpers,
                    req: J = req,
                ) -> J:
                    ev = public(code, t, helpers, timeout_sec=2.0)
                    return {
                        "raw_ev_snapshot": ev,
                        "attempt_record": public_record(req, ev, t["public_asserts"]),
                    }

                result = j.execute("PUBLIC_EVAL", req, evaluate)
                ev = result["raw_ev_snapshot"]
                a = public_record(req, ev, t["public_asserts"])
                check(
                    wire(a) == wire(result["attempt_record"]), "PUBLIC_RECORD_MISMATCH"
                )
                row["attempts"].append(a)
                canon = canon_ast_code(code) if ev["ast_ok"] else ""
                archive.append(
                    {
                        "attempt_idx": s,
                        "source": a["source"],
                        "code": code,
                        "code_sha12": sha(code)[:12],
                        "canon_sha12": sha(canon)[:12] if canon else "",
                        "ast_ok": ev["ast_ok"],
                        "ast_stats": ev["ast_stats"],
                        "public_passed": ev["passed"],
                        "public_total": ev["total"],
                        "public_pass_rate": ev["pass_rate"],
                        "crashes": ev["crashes"],
                        "timeout": ev["timeout"],
                        "error": ev["error"],
                        "traces": ev["traces"],
                        "gen_test_results": None,
                    }
                )
                if a["passed_all_public"]:
                    break
            fin = rpc(
                "on_task_finished",
                state=state,
                task_view=view,
                archive=archive,
                diff_matrix=None,
            )
            idx = fin.get("selected_idx")
            if type(idx) is not int or not 0 <= idx < len(archive):
                idx = _greedy_best_idx_v11(archive)
            if lib and row["attempts"][idx]["passed_all_public"]:
                for helper in fin.get("extracted_helpers", [])[:2]:
                    name, sig, src = (
                        str(helper.get(k, "")).strip()
                        for k in ("name", "signature", "code")
                    )
                    if name and sig and audit_helper_snippet_ast(src, name):
                        hid = "h_" + sha(src)[:6]
                        if hid in registry:
                            registry[hid]["hits"] += 1
                        elif len(registry) < 16:
                            registry[hid] = {
                                "name": name,
                                "signature": sig,
                                "code": src,
                                "hits": 1,
                            }
            solution = archive[idx]["code"]
            target = {
                "evaluated_code_sha256": sha(solution),
                "injected_helpers_sha256": sha(helpers),
                "timeout_sec": 4.0,
            }
            h = j.execute(
                "HIDDEN",
                dict(arm=arm, task_id=tid, **target),
                lambda target=target, solution=solution, t=t, helpers=helpers: {
                    "hidden_eval": dict(
                        target, **hidden(solution, t, helpers, timeout_sec=4.0)
                    )
                },
            )["hidden_eval"]
            row.update(
                helper_registry_size_after=len(registry),
                anomaly_events=[
                    x for x in j.anomalies if x["arm"] == arm and x["task_id"] == tid
                ],
                selected_attempt_idx=idx,
                hidden_eval=h,
                **task_metrics(row["attempts"], idx, h),
            )
        return rows
    finally:
        if sess is not None:
            sess.close()


def verify_units(
    j: Journal,
    units: list[J],
    tasks: list[J],
    proposer: StrictV14OllamaProposer,
    best: str,
) -> None:
    """Replay the committed prefix without starting a job, writing or invoking evaluators."""
    j.read_only = True
    j.replay = [key for key in j.done if key in j.used]
    j.used.clear()
    committed = [u for u in units if u["block_id"] == j.meta["block_id"]]
    for u in committed:
        rows = run_unit(tasks, u["arm"], j, proposer, best)
        check(wire(rows) == wire(u["rows"]), "COMMITTED_UNIT_MISMATCH")
    check(not any(key[0] == "ANOMALY" for key in j.replay), "ANOMALY_ORDER")
    check(not j.replay, "COMMITTED_WAL_EXTRA")
    check(
        [x for u in committed for row in u["rows"] for x in row["anomaly_events"]]
        == [x for x in j.anomalies if x["arm"] in {u["arm"] for u in committed}],
        "COMMITTED_ANOMALY_MISMATCH",
    )


def domain_metrics(d: str, h: str, best_hash: str, state: J, units: list[J]) -> J:
    arms = {
        a: arm_summary([r for u in units if u["arm"] == a for r in u["rows"]])
        for a in ARMS
    }
    return dict(
        domain=d,
        prereg_hash=h,
        m_best_v12_sha256=best_hash,
        arms=arms,
        committed_artifacts=state,
        **analysis(arms, SIZES[d]),
    )


def verify_generations(
    out: Path, d: str, h: str, state: J, units: list[J], order: list[list[Any]]
) -> None:
    """Rebuild every canonical snapshot from the replayed units and physical WAL."""
    chain = state.get("committed_gen_chain")
    check(
        isinstance(chain, list)
        and len(chain) == len(units) + 1
        and all(type(g) is int for g in chain)
        and chain[0] == 0
        and chain[-1] == state["committed_gen"]
        and all(a < b for a, b in zip(chain, chain[1:])),
        "GEN_CHAIN",
    )
    present = {
        p.name
        for p in out.glob(f"{d}.partial.gen*.json")
        if re.fullmatch(rf"{d}\.partial\.gen\d+\.json", p.name)
        and int(p.stem.split("gen")[-1]) <= chain[-1]
    }
    check(
        present == {f"{d}.partial.gen{g:04d}.json" for g in chain},
        "GEN_MISSING_OR_EXTRA",
    )
    caches: J = {}
    refs: J = {}
    head = empty_head(d, h)
    parent = ZERO
    encoded: list[bytes] = []
    entries: J = {}
    lines: list[bytes] = []
    start = 0
    for i, g in enumerate(chain):
        if i:
            b, arm = order[i - 1]
            key = str(b)
            name = f"block_{b:02d}_wal.jsonl"
            if arm == ARMS[0]:
                lines = (
                    safe(out / "wal" / d / name).read_bytes().splitlines(keepends=True)
                )
                entries = {}
                start = 0
            unit = units[i - 1]
            encoded.append(wire(unit))
            # Each arm ends with the final on_task_finished RPC and one hidden pair.
            stop = unit["rows"][-1]["rpc_trace"][-1]["wal_seq"] + 2
            check(start < stop <= len(lines), "GEN_WAL_BOUNDARY")
            for line in lines[start:stop]:
                rec = parse(line)
                check(rec["payload"]["arm"] == arm, "GEN_WAL_ARM")
                if rec["op"] == "LLM_COMPLETE":
                    item = rec["payload"]
                    entries[item["cache_key"]] = item["entry"]
            start = stop
            prefix = b"".join(lines[:stop])
            tail = parse(lines[stop - 1])
            check(tail["op"] == "HIDDEN_COMPLETE", "GEN_WAL_BOUNDARY")
            rh = tail["record_sha256"]
            head["blocks"][key] = dict(
                file=name,
                seq=stop,
                byte_len=len(prefix),
                prefix_sha256=sha(prefix),
                tail_record_sha256=rh,
            )
            refs[key] = dict(
                file=name,
                committed_seq=stop,
                committed_byte_len=len(prefix),
                committed_prefix_sha256=sha(prefix),
                committed_tail_record_sha256=rh,
                block_fully_committed=arm == ARMS[-1],
            )
            filename = f"block_{b:02d}_cache.gen{g:04d}.json"
            cp = safe(out / "caches" / d / filename)
            expected = digest(
                dict(domain=d, block_id=b, prereg_hash=h, entries=entries)
            )
            check(cp.is_file() and filehash(cp) == expected, "GEN_CACHE_MISMATCH")
            caches[key] = dict(file=filename, sha256=expected)
        info = dict(
            domain=d,
            prereg_hash=h,
            committed_gen=g,
            committed_gen_chain=chain[: i + 1],
            parent_sha256=parent,
            completed_units=order[:i],
            block_cache_files=caches,
            block_wal_files=refs,
            wal_head_file=f"wal/{d}/wal_head.json",
            wal_head_sha256=digest(head),
        )
        # Encode each unit once. Exact canonical bytes also reject extra fields and duplicate keys.
        left, sep, right = wire(dict(info, units=[])).partition(b'"units":[]')
        check(bool(sep), "GEN_ENCODING")
        expected_bytes = left + b'"units":[' + b",".join(encoded) + b"]" + right
        path = safe(out / f"{d}.partial.gen{g:04d}.json")
        check(path.read_bytes() == expected_bytes, f"GEN_SNAPSHOT_MISMATCH gen={g}")
        parent = sha(expected_bytes)
    check(parent == state["partial_sha256"], "GEN_TIP_MISMATCH")


def recover_wal_head(
    j: Journal,
    head: J,
    tasks: list[J],
    arm: str,
    proposer: StrictV14OllamaProposer,
    best: str,
) -> None:
    """Replay the entire pending arm without any live operation before publication."""
    block = str(j.meta["block_id"])
    old = head["blocks"].get(block)
    if not j.length or old == j.head_ref():
        return
    check(j.length > (old["byte_len"] if old else 0), "WAL_HEAD_MISMATCH")
    j.read_only = j.probing = True
    try:
        run_unit(tasks, arm, j, proposer, best)
    except _ReplayBoundary:
        pass
    check(not j.replay and j.used == j.done.keys(), "WAL_UNCONSUMED_SUFFIX")
    check(
        filehash(j.path) == j.hasher.hexdigest()
        and filehash(j.head_path) == digest(head),
        "WAL_HEAD_MISMATCH",
    )
    head["blocks"][block] = j.head_ref()
    publish(j.head_path, head, replace=True)


def run_domain(
    out: Path,
    d: str,
    tasks: list[J],
    pre: J,
    proposer: StrictV14OllamaProposer,
    best: str,
    resume: bool = False,
    hook: Callable[[str, int], None] = lambda *_: None,
    validate_only: bool = False,
    **deps: Any,
) -> J:
    h = pre["prereg_hash"]
    check(sha(best) == pre["m_best_v12_sha256"], "graph bytes")
    check(pre["layout"][d] == layout({d: tasks})[d], "task order")
    k = SIZES[d]
    order = unit_order(tasks, k)
    pointer = out / f"{d}.commit.json"
    cache = out / "caches" / d
    wal = out / "wal" / d
    for path in (pointer, cache, wal, out / REPORT[d]):
        safe(path)
    check(
        (resume and validate_only) or not (out / REPORT[d]).exists(), "existing report"
    )

    def commit(g: int, units: list[J], c: J, w: J, previous: J | None = None) -> J:
        name = f"{d}.partial.gen{g:04d}.json"
        info = {
            "wal_head_file": f"wal/{d}/wal_head.json",
            "wal_head_sha256": filehash(wal / "wal_head.json"),
            "domain": d,
            "prereg_hash": h,
            "committed_gen": g,
            "committed_gen_chain": [0]
            if previous is None
            else [*previous["committed_gen_chain"], g],
            "parent_sha256": ZERO if previous is None else previous["partial_sha256"],
            "completed_units": order[: len(units)],
            "block_cache_files": c,
            "block_wal_files": w,
        }
        publish(out / name, dict(info, units=units))
        hook("partial", g)
        state = dict(
            info,
            schema="M2_V14_COMMIT_POINTER_V1",
            partial_file=name,
            partial_sha256=filehash(out / name),
        )
        publish(pointer, state, replace=g > 0)
        hook("commit", g)
        return state

    if not resume:
        check(
            not pointer.exists()
            and not cache.exists()
            and not wal.exists()
            and not list(out.glob(f"{d}.partial.gen*.json")),
            "existing run",
        )
        publish(wal / "wal_head.json", empty_head(d, h), replace=True)
        commit(0, [], {}, {})
    state = read(pointer)
    g = state["committed_gen"]
    check(
        state["schema"] == "M2_V14_COMMIT_POINTER_V1"
        and state["domain"] == d
        and state["prereg_hash"] == h
        and state["partial_file"] == f"{d}.partial.gen{g:04d}.json",
        "COMMIT_IDENTITY_MISMATCH",
    )
    part = checked(out / state["partial_file"], state["partial_sha256"])
    units = part.pop("units")
    check(
        type(g) is int
        and g >= len(units)
        and all(wire(state[key]) == wire(v) for key, v in part.items())
        and len(units) <= len(order)
        and state["completed_units"]
        == order[: len(units)]
        == [[u["block_id"], u["arm"]] for u in units]
    )
    c, w = part["block_cache_files"], part["block_wal_files"]
    check(set(c) == set(w) == {str(b) for b, _ in state["completed_units"]})
    next_b, next_a = (
        order[len(units)] if len(units) < len(order) else (len(tasks) // k, None)
    )
    allowed = {
        f"block_{b:02d}_wal.jsonl" for b in range(min(next_b + 1, len(tasks) // k))
    }
    recovering = resume and not validate_only
    if recovering:
        for tmp in wal.glob("wal_head*.tmp"):
            check(safe(tmp).is_file(), "WAL_HEAD_MISMATCH")
            dest = safe(
                out / "uncommitted_orphans" / d / (uuid.uuid4().hex + "_" + tmp.name)
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp.rename(dest)
    live_head = verify_heads(
        wal, d, h, w, next_b if recovering and next_a is not None else None
    )
    check(state["wal_head_file"] == f"wal/{d}/wal_head.json")
    # The live head may already include an interrupted arm. Bind the older
    # snapshot to exactly the committed prefixes before replaying that suffix.
    committed_head = empty_head(d, h)
    for block, ref in w.items():
        committed_head["blocks"][block] = dict(
            file=ref["file"],
            seq=ref["committed_seq"],
            byte_len=ref["committed_byte_len"],
            prefix_sha256=ref["committed_prefix_sha256"],
            tail_record_sha256=ref["committed_tail_record_sha256"],
        )
    check(state["wal_head_sha256"] == digest(committed_head), "WAL_HEAD_MISMATCH")
    check(
        all(safe(f).name in allowed | {"wal_head.json"} for f in wal.glob("*")),
        "future WAL",
    )

    def journal(b: int, arm: str | None) -> Journal:
        return Journal(wal / f"block_{b:02d}_wal.jsonl", d, b, h, w.get(str(b)), arm)

    for s, ref in c.items():
        b = int(s)
        j = journal(b, None if b < next_b else next_a)
        check(re.fullmatch(rf"block_{b:02d}_cache\.gen\d+\.json", ref["file"]))
        saved = checked(cache / ref["file"], ref["sha256"])
        check(
            wire(saved)
            == wire(
                dict(
                    j.meta,
                    entries={
                        key[1]: j.done[key]["entry"]
                        for key in j.used
                        if key[0] == "LLM"
                    },
                )
            ),
            "cache mismatch",
        )
        verify_units(j, units, tasks[b * k : (b + 1) * k], proposer, best)
    verify_generations(out, d, h, state, units, order)
    if validate_only:
        check(next_a is None, "INCOMPLETE_DOMAIN")
        check(
            filehash(wal / "wal_head.json") == state["wal_head_sha256"],
            "WAL_HEAD_MISMATCH",
        )
        return domain_metrics(d, h, sha(best), state, units)
    if next_a is not None:
        pending = journal(next_b, next_a)
        if recovering:
            recover_wal_head(
                pending,
                live_head,
                tasks[next_b * k : (next_b + 1) * k],
                next_a,
                proposer,
                best,
            )
    max_gen = g
    # Never recycle a generation already moved aside by an earlier recovery.
    for orphan in safe(out / "uncommitted_orphans" / d).glob("*"):
        if "_wal_head" in orphan.name:
            continue
        match = re.search(r"\.gen(\d+)\.json", orphan.name)
        if match:
            max_gen = max(max_gen, int(match[1]))
    for f in [*out.glob(f"{d}.*"), *cache.glob("*")]:
        m = re.search(r"\.gen(\d+)\.json", f.name)
        num = int(m[1]) if m else 0
        if num > g or f.suffix == ".tmp":
            max_gen = max(num, max_gen)
            dest = safe(
                out / "uncommitted_orphans" / d / (uuid.uuid4().hex + "_" + f.name)
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            safe(f).rename(dest)
    for b, arm in order[len(units) :]:
        max_gen += 1
        j = journal(b, arm)
        rows = run_unit(tasks[b * k : (b + 1) * k], arm, j, proposer, best, **deps)
        units.append({"block_id": b, "arm": arm, "rows": rows})
        local = [r for u in units if u["block_id"] == b for r in u["rows"]]
        logs = [log for r in local for log in r["llm_call_ledger"]]
        check(
            Counter(k0[0] for k0 in j.done if k0[0] != "ANOMALY")
            == Counter(
                RPC=sum(r["rpc_calls"] for r in local),
                LLM=sum(not log["cache_hit"] for log in logs),
                PUBLIC_EVAL=len(logs),
                HIDDEN=len(local),
            )
        )
        check(
            [ev for r in local for ev in r["anomaly_events"]] == j.anomalies,
            "unmatched anomalies",
        )
        check(set(j.entries()) == {log["cache_key"] for log in logs})
        name = f"block_{b:02d}_cache.gen{max_gen:04d}.json"
        publish(cache / name, dict(j.meta, entries=j.entries()))
        hook("cache", max_gen)
        c[str(b)] = {"file": name, "sha256": filehash(cache / name)}
        w[str(b)] = j.prefix(arm == ARMS[-1])
        state = commit(max_gen, units, c, w, state)
    return domain_metrics(d, h, sha(best), state, units)


def exact_paired_signflip_int_p(diffs: list[int]) -> J:
    counts = Counter({0: 1})
    den = 1
    for v in diffs:
        if not v:
            continue
        nxt: Counter[int] = Counter()
        for x, c in counts.items():
            nxt[x + v] += c
            nxt[x - v] += c
        counts = nxt
        den *= 2
    threshold = abs(sum(diffs))
    num = sum(c for x, c in counts.items() if abs(x) >= threshold)
    return {"exact_p_numerator": num, "exact_p_denominator": den, "exact_p": num / den}


def arm_summary(rows: list[J]) -> J:
    costs = {
        f"total_{name}": sum(t[key] for t in rows)
        for name, key in zip(TOTAL + MEAS, COST + MEAS)
    }
    logs = [x for t in rows for x in t["llm_call_ledger"]]
    return dict(
        per_task=rows,
        llm_call_ledger=logs,
        mean_eval_acc=sum(t["eval_pass_rate"] for t in rows) / len(rows),
        total_live_calls=sum(not x["cache_hit"] for x in logs),
        **costs,
        **{
            "total_" + s + "s": sum(t[s] for t in rows)
            for s in (
                "selected_public_timeout",
                "any_attempt_public_timeout",
                "hidden_timeout",
            )
        },
        **{
            "total_" + s: sum(
                ev["kind"] == s for t in rows for ev in t["anomaly_events"]
            )
            for s in ERRORS
        },
    )


def analysis(arms: J, k: int) -> J:
    diffs = {}
    main = arms["0110"]["per_task"]
    totals = {a: [arm["total_" + s] for s in TOTAL] for a, arm in arms.items()}
    for a in ("0000", "0010", "0100"):
        vs = arms[a]["per_task"]
        delta = [
            int(t["eval_exact_solve"]) - int(c["eval_exact_solve"])
            for t, c in zip(main, vs, strict=True)
        ]
        blocks = [sum(delta[i : i + k]) for i in range(0, len(main), k)]
        strata = {}
        for name in sorted({r["difficulty"] for r in main}):
            group = [x for x, r in zip(delta, main) if r["difficulty"] == name]
            strata[name] = 100 * sum(group) / len(group)
        diffs[a] = dict(
            delta_eval_acc_pt=100 * sum(delta) / len(main),
            task_wins=delta.count(1),
            task_losses=delta.count(-1),
            task_regressions=delta.count(-1),
            task_ties=delta.count(0),
            strata=strata,
            blocks=blocks,
            **exact_paired_signflip_int_p(blocks),
        )
    ok = all(
        arm["total_rpc_errors"] == 0
        and all(arm["total_" + s] == 0 for s in ERRORS)
        and len(arm["per_task"]) == len(main)
        for arm in arms.values()
    )
    for arm in arms.values():
        for t in arm["per_task"]:
            n = len(t["attempts"])
            ok &= (
                1 <= n <= 8
                and all(t[s] == n for s in COST[:3])
                and t[COST[3]] == n * t["attempts"][0]["public_total"]
                and (n == t["first_public_pass_step"] if t["early_stopped"] else n == 8)
            )
    ok &= all(x <= y for x, y in zip(totals["0110"], totals["0000"])) and 10 * arms[
        "0110"
    ]["total_hidden_timeouts"] < len(main)
    return {
        "comparisons": diffs,
        **{
            "total_" + s: sum(a["total_" + s] for a in arms.values())
            for s in EVENT_TOTALS
        },
        "exact_equal_realized_consumption_across_arms": set(arms) == set(ARMS)
        and all(
            a["total_unknown_assert_eval_runs"] == 0
            and all(a["total_" + s] == arms["0000"]["total_" + s] for s in REALIZED)
            for a in arms.values()
        ),
        "healthy": ok,
    }


def verify_domain(
    out: Path, pre: J, d: str, tasks: list[J], count: Callable[[str], int]
) -> J:
    report = read(out / REPORT[d])
    best = "dummy" if pre["test_only"] else safe(ROOT / BEST).read_bytes().decode()
    check(
        sha(best) == pre["m_best_v12_sha256"] == report["m_best_v12_sha256"],
        "GRAPH_HASH_MISMATCH",
    )
    if not pre["test_only"]:
        check(
            sha(best) == ASSETS[BEST]
            and len(tasks) == {"domain_b": 117, "domain_c": 100}[d],
            "DOMAIN_IDENTITY",
        )

    def forbidden(_: J) -> J:
        raise ValueError("LIVE_CALL_DURING_VALIDATION")

    rebuilt = run_domain(
        out,
        d,
        tasks,
        pre,
        StrictV14OllamaProposer(count, forbidden),
        best,
        resume=True,
        validate_only=True,
    )
    expected = dict(
        POLICY, **rebuilt, tokenizer_parity_pregate=pre["tokenizer_parity_pregate"]
    )
    for name, value in expected.items():
        check(wire(report[name]) == wire(value), f"REPORT_MISMATCH {name}")
    for key, value in session_health(out, d).items():
        check(wire(report[key]) == wire(value), f"VRAM_REPORT_MISMATCH {key}")
    return report


def transfer_gate(pre: J, c: J) -> bool:
    registered = pre["layout"]["domain_c"]
    return (
        c["healthy"] is True
        and c["m_best_v12_sha256"] == pre["m_best_v12_sha256"]
        and (
            pre["test_only"]
            or (len(registered) == 100 and pre["m_best_v12_sha256"] == ASSETS[BEST])
        )
        and set(c["arms"]) == set(ARMS)
        and all(ids(a["per_task"]) == ids(registered) for a in c["arms"].values())
        and c["comparisons"]["0000"]["delta_eval_acc_pt"] >= -2
    )


def summarize(
    out: Path, pre: J, data: dict[str, list[J]], count: Callable[[str], int]
) -> J:
    check(
        wire(read(out / PREREG)) == wire(pre)
        and digest({k: v for k, v in pre.items() if k != "prereg_hash"})
        == pre["prereg_hash"],
        "prereg drift",
    )
    mock = pre["test_only"]
    check(
        blob_hash(out / "mock.gguf" if mock else GGUF, mock=mock)
        == pre["gguf_blob_sha256"],
        "GGUF_BLOB_MISMATCH",
    )
    reports = {d: verify_domain(out, pre, d, data[d], count) for d in SIZES}
    b, c = reports["domain_b"], reports["domain_c"]
    x = b["comparisons"]["0000"]
    gates = {
        "G-V14-1": all(
            r["peak_vram_mib"] <= 9950
            and all(sample["python_gpu"] == 0 for sample in r["vram_sessions"])
            and r["python_gpu_before"] == r["python_gpu_after"] == 0
            and r["ollama_released"]
            and r["tokenizer_parity_pregate"] == pre["tokenizer_parity_pregate"]
            and r["prereg_hash"] == pre["prereg_hash"]
            for r in reports.values()
        ),
        "G-V14-2": b["healthy"] and c["healthy"],
        "G-V14-3": x["delta_eval_acc_pt"] > 0
        and 100 * x["exact_p_numerator"] < x["exact_p_denominator"]
        and min(x["strata"].values()) >= -10
        and b["comparisons"]["0100"]["delta_eval_acc_pt"] > 0,
        "G-V14-4": transfer_gate(pre, c),
    }
    passed = all(gates.values())
    return dict(
        POLICY,
        prereg_hash=pre["prereg_hash"],
        m_best_v12_sha256=pre["m_best_v12_sha256"],
        reports={d: digest(r) for d, r in reports.items()},
        gates=gates,
        m2_v14_confirmation_pass=passed,
        v14_status="V14_CONFIRMATION_PASS" if passed else "V14_NOT_MET",
    )


def python_gpu_count() -> int:
    names = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"],
        text=True,
    )
    return sum("python.exe" in line.lower() for line in names.splitlines())


SESSION_STATUS = {
    "start": "OPEN",
    "sample": "OPEN",
    "end": "CLOSED",
    "recover": "RECOVERED_AFTER_CRASH",
}


def vram_head(d: str, h: str, seq: int, size: int, prefix: str, tail: str) -> J:
    return dict(
        domain=d,
        prereg_hash=h,
        seq=seq,
        byte_len=size,
        prefix_sha256=prefix,
        tail_record_sha256=tail,
    )


def session_rows(out: Path, d: str, *, resume: bool = False) -> tuple[list[J], str]:
    h = read(out / PREREG)["prereg_hash"]
    path = safe(out / "vram_sessions" / (d + ".jsonl"))
    raw = path.read_bytes()
    hp = path.with_suffix(".head.json")
    head = read(hp)
    cut = head["byte_len"]
    check(
        type(cut) is int and 0 <= cut <= len(raw) and (not cut or raw[cut - 1] == 10),
        "VRAM_HEAD",
    )
    prefix = raw[:cut]
    tail = sha(prefix[:-1].rsplit(b"\n", 1)[-1]) if cut else ZERO
    check(
        wire(head)
        == wire(vram_head(d, h, prefix.count(b"\n"), cut, sha(prefix), tail)),
        "VRAM_HEAD",
    )
    check(raw.endswith(b"\n") and b"\r" not in raw, "VRAM_TRUNCATED")
    history = []
    prev = ZERO
    active = sampled = False
    for seq, line in enumerate(raw.splitlines(), 1):
        row = parse(line)
        check(
            wire(row) == line
            and row["domain"] == d
            and row["prereg_hash"] == h
            and row["prev"] == prev
            and type(row["seq"]) is int
            and row["seq"] == seq,
            "VRAM_CHAIN",
        )
        check(
            all(
                type(row[k]) is int and row[k] >= 0 for k in ("vram_mib", "python_gpu")
            ),
            "VRAM_MEASUREMENT",
        )
        phase = row["phase"]
        check(
            phase in (("sample", "end", "recover") if active else ("start",)),
            "VRAM_SEQUENCE",
        )
        check(row.get("status") == SESSION_STATUS[phase], "VRAM_STATUS")
        check(row.get("released") is (phase == "end"), "VRAM_RELEASE")
        if phase == "start":
            sampled = False
        elif phase == "sample":
            sampled = True
        elif phase == "end":
            check(sampled, "VRAM_NO_SAMPLE")
        active = phase in ("start", "sample")
        prev = sha(line)
        history.append(row)
    check(history and (resume or history[-1]["status"] == "CLOSED"), "VRAM_INCOMPLETE")
    if resume:
        check(all(x["vram_mib"] <= 9950 for x in history), "VRAM_CAP")
        check(all(x["python_gpu"] == 0 for x in history), "GPU_PROCESS")
    if cut != len(raw):
        check(resume, "VRAM_HEAD")
        publish(
            hp, vram_head(d, h, len(history), len(raw), sha(raw), prev), replace=True
        )
    return history, sha(raw)


def session_health(out: Path, d: str) -> J:
    history, checksum = session_rows(out, d)
    return dict(
        vram_sessions=history,
        vram_sessions_sha256=checksum,
        python_gpu_before=max(
            x["python_gpu"] for x in history if x["phase"] == "start"
        ),
        python_gpu_after=max(x["python_gpu"] for x in history if x["phase"] == "end"),
        ollama_released=True,
        peak_vram_mib=max(x["vram_mib"] for x in history),
    )


class SessionLog:
    def __init__(self, out: Path, d: str, *, resume: bool = False) -> None:
        self.d = d
        self.h = read(out / PREREG)["prereg_hash"]
        self.hasher = hashlib.sha256()
        self.size = 0
        self.path = safe(out / "vram_sessions" / (d + ".jsonl"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seq = 0
        self.prev = ZERO
        self.needs_recovery = False
        if self.path.exists():
            rows, _ = session_rows(out, d, resume=resume)
            raw = self.path.read_bytes()
            self.hasher.update(raw)
            self.size = len(raw)
            self.needs_recovery = rows[-1]["status"] == "OPEN"
            self.seq = len(rows)
            self.prev = digest(rows[-1])
        else:
            hp = self.path.with_suffix(".head.json")
            check(not safe(out / f"{d}.commit.json").exists(), "VRAM_HISTORY_MISSING")
            initial = vram_head(d, self.h, 0, 0, sha(b""), ZERO)
            if safe(hp).exists():
                check(
                    resume and wire(read(hp)) == wire(initial), "VRAM_HISTORY_MISSING"
                )
            else:
                publish(hp, initial)

    def record(
        self, phase: str, mem: int | None, gpu: int, released: bool = False
    ) -> None:
        if self.needs_recovery:
            check(
                phase == "start" and type(mem) is int and 0 <= mem <= 9950 and gpu == 0,
                "VRAM_RECOVERY_UNSAFE",
            )
            self.needs_recovery = False
            self.record("recover", mem, gpu)
        row = dict(
            status=SESSION_STATUS[phase],
            prereg_hash=self.h,
            domain=self.d,
            seq=self.seq + 1,
            prev=self.prev,
            phase=phase,
            vram_mib=mem,
            python_gpu=gpu,
            released=released,
        )
        line = wire(row)
        with safe(self.path).open("ab" if self.seq else "xb") as f:
            check(f.tell() == self.size, "VRAM_HEAD")
            check(f.write(line + b"\n") == len(line) + 1)
            f.flush()
            os.fsync(f.fileno())
        self.seq += 1
        self.prev = sha(line)
        self.hasher.update(line + b"\n")
        self.size += len(line) + 1
        publish(
            self.path.with_suffix(".head.json"),
            vram_head(
                self.d, self.h, self.seq, self.size, self.hasher.hexdigest(), self.prev
            ),
            replace=True,
        )


class Device:
    def __init__(self, out: Path, domains: list[str], *, resume: bool = False) -> None:
        self.logs = [SessionLog(out, d, resume=resume) for d in domains]
        self.preflight_samples: list[tuple[str, int | None, int, bool]] = []

    def bind(self, out: Path, domains: list[str]) -> None:
        # Initial parity measurements precede the prereg hash. Persist them before gen=0.
        self.logs = [SessionLog(out, d) for d in domains]
        for args in self.preflight_samples:
            for log in self.logs:
                log.record(*args)
        self.preflight_samples.clear()

    def sample(self, phase: str = "sample", released: bool = False) -> None:
        value = query_gpu_vram_mib()
        gpu = python_gpu_count()
        if phase == "start":
            check(
                type(value) is int and 0 <= value <= 9950 and gpu == 0,
                "VRAM_START_UNSAFE",
            )
        if not self.logs:
            self.preflight_samples.append((phase, value, gpu, released))
        for log in self.logs:
            log.record(phase, value, gpu, released)
        if type(value) is not int or not 0 <= value <= 9950:
            raise VRAMCapExceededError(str(value))
        check(gpu == 0, "Python GPU process")

    def send(self, body: J) -> J:
        self.sample()
        try:
            return post("generate", body)
        finally:
            self.sample()

    def close(self) -> None:
        released = False
        try:
            self.release()
            released = True
        finally:
            self.sample("end", released=released)

    def release(self) -> None:
        post("generate", {"model": MODEL, "keep_alive": 0, "stream": False})
        for _ in range(20):
            if (
                not subprocess.check_output(["ollama", "ps"], text=True)
                .strip()
                .splitlines()[1:]
            ):
                break
            time.sleep(0.5)
        else:
            raise ValueError("Ollama not released")


@contextlib.contextmanager
def lock(out: Path) -> Any:
    import msvcrt

    with safe(out / "run.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def verify_existing(
    out: Path, pre: J, data: dict[str, list[J]], count: Callable[[str], int]
) -> set[str]:
    complete = set()
    for d in SIZES:
        if safe(out / REPORT[d]).exists():
            verify_domain(out, pre, d, data[d], count)
            complete.add(d)
    return complete


def live_preflight(
    dev: Device, count: Callable[[str], int], info: J, blob: str, frozen: J, show: J
) -> tuple[J, dict[str, list[J]]]:
    table = parity(count, dev.send)
    data, hist = datasets()
    pre = dict(
        POLICY,
        **info,
        gguf_blob_sha256=blob,
        provenance=frozen,
        modelfile_sha256=sha(show["modelfile"]),
        details=show["details"],
        parameters=show["parameters"],
        tokenizer_parity_pregate=table,
        past_ledger_audit=hist,
        layout=layout(data),
        m_best_v12_sha256=ASSETS[BEST],
        test_only=False,
    )
    pre["prereg_hash"] = digest(pre)
    return pre, data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=["prereg", "run-domain", "summarize", "run-all"],
    )
    ap.add_argument("--domain", choices=list(SIZES))
    ap.add_argument(
        "--out-dir", type=Path, default=ROOT / "sandbox_outputs/m2_v14_sealed_confirm"
    )
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "run-domain" and not args.domain:
        ap.error("--domain required")
    out = safe(args.out_dir)
    check(out != ROOT and not any((ROOT / p).is_relative_to(out) for p in ASSETS))
    protected = ROOT / "sandbox_outputs"
    if out.is_relative_to(protected):
        check(
            out.relative_to(protected).parts[0].startswith("m2_v14_"),
            "protected output",
        )
    out.mkdir(parents=True, exist_ok=True)
    with lock(out):
        prereg = out / PREREG
        check(not (out / SUMMARY).exists())
        frozen = provenance()
        if args.mode == "summarize":
            pre = read(prereg)
            check(
                pre["test_only"] is False
                and pre["provenance"] == frozen
                and digest({k: v for k, v in pre.items() if k != "prereg_hash"})
                == pre["prereg_hash"]
            )
            check(blob_hash(GGUF) == pre["gguf_blob_sha256"], "GGUF_BLOB_MISMATCH")
            count, info = tokenizer(GGUF)
            data, hist = datasets()
            check(
                all(
                    wire(pre[k]) == wire(v)
                    for k, v in dict(
                        POLICY, **info, past_ledger_audit=hist, layout=layout(data)
                    ).items()
                ),
                "prereg contract",
            )
            check(
                pre["tokenizer_parity_pregate"]
                == [
                    dict(
                        rendered_prompt_sha256=sha(chat(s)),
                        pre_truncation_input_tokens=count(chat(s)),
                        prompt_eval_count=count(chat(s)),
                    )
                    for s in DUMMY
                ],
                "parity",
            )
        else:
            creating = args.mode == "prereg" or (
                args.mode == "run-all" and not prereg.exists() and not args.resume
            )
            check(creating != prereg.exists(), "prereg mode")
            blob = blob_hash(GGUF)
            if not creating:
                check(read(prereg)["gguf_blob_sha256"] == blob, "GGUF_BLOB_MISMATCH")
            count, info = tokenizer(GGUF)
            show = post("show", {"model": MODEL})
            check(GGUF.name[7:] in show["modelfile"])
            targets = (
                [args.domain]
                if args.mode == "run-domain"
                else list(SIZES)
                if args.mode == "run-all"
                else []
            )
            active = [d for d in targets if not safe(out / REPORT[d]).exists()]
            dev = Device(out, [] if creating else active, resume=args.resume)
            reports = {}
            dev.sample("start")
            try:
                pre, data = live_preflight(dev, count, info, blob, frozen, show)
                table = pre["tokenizer_parity_pregate"]
                if creating:
                    publish(prereg, pre)
                    dev.bind(out, active)
                else:
                    check(wire(read(prereg)) == wire(pre), "prereg drift")
                if args.mode == "prereg":
                    return 0
                completed = (
                    verify_existing(out, pre, data, count)
                    if args.resume and args.mode == "run-all"
                    else set()
                )
                for d in [args.domain] if args.mode == "run-domain" else list(SIZES):
                    if d in completed:
                        continue
                    check(filehash(ROOT / BEST) == ASSETS[BEST])
                    prop = StrictV14OllamaProposer(count, dev.send)
                    resume = args.resume and (
                        args.mode == "run-domain" or (out / f"{d}.commit.json").exists()
                    )
                    try:
                        reports[d] = run_domain(
                            out,
                            d,
                            data[d],
                            pre,
                            prop,
                            (ROOT / BEST).read_bytes().decode(),
                            resume,
                        )
                    except Exception as exc:
                        publish(
                            out / f"{d}.{uuid.uuid4().hex}.failure.json",
                            {"error": str(exc), "errors": dict(prop.errors)},
                        )
                        raise
            finally:
                dev.close()
            check(provenance() == frozen)
            for d, r in reports.items():
                r.update(
                    POLICY, **session_health(out, d), tokenizer_parity_pregate=table
                )
                publish(out / REPORT[d], r)
            if args.mode == "run-domain":
                body = reports[args.domain]
                return int(
                    not (
                        body["healthy"]
                        and all(
                            sample["python_gpu"] == 0
                            for sample in body["vram_sessions"]
                        )
                        and body["peak_vram_mib"] <= 9950
                        and body["python_gpu_before"] == body["python_gpu_after"] == 0
                    )
                )
        result = summarize(out, pre, data, count)
        publish(out / SUMMARY, result)
        print(result["v14_status"], result["official_m2_status"], digest(result))
        return int(not result["m2_v14_confirmation_pass"])


if __name__ == "__main__":
    raise SystemExit(main())
