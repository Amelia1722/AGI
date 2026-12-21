"""M2-v14 Option X, frozen Step 0 v8."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import struct
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import product
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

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


def wire(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    ).encode()


def sha(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def digest(obj: Any) -> str:
    return sha(wire(obj))


def safe(path: Path) -> Path:
    if ".." in path.parts:
        raise ValueError(f"path.parent_traversal path={path}")
    p = path.absolute()
    for f in (*reversed(p.parents), p):
        try:
            info = f.lstat()
        except FileNotFoundError:
            continue
        if not (
            not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & 1024
        ):
            raise ValueError(f"path.reparse_point path={f}")
    return p


def unique(items: list[tuple[str, Any]]) -> J:
    d = dict(items)
    if len(d) != len(items):
        raise ValueError(f"duplicate JSON key: distinct={len(d)} entries={len(items)}")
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
    actual = sha(raw)
    if actual != h:
        raise ValueError(f"file.sha256 path={p} expected={h} actual={actual}")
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

        if not (f.read(4) == b"GGUF" and number("I") in (2, 3)):
            raise ValueError(f"GGUF.magic_or_version path={path} expected=GGUF/v2-v3")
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
        if meta[k] != v:
            raise ValueError(f"GGUF.{k} expected={v!r} actual={meta[k]!r}")
    vocab = meta["tokens"]
    if not (
        len(vocab) == len(meta["token_type"]) == 248320
        and len(meta["merges"]) == 247587
    ):
        raise ValueError(
            f"GGUF.sizes tokens/types/merges expected=248320/248320/247587 actual={len(vocab)}/{len(meta['token_type'])}/{len(meta['merges'])}"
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

    changed = set(git("diff", "--name-only", "HEAD").decode().splitlines())
    if changed != set(DIRTY):
        raise ValueError(f"git.tracked_diff expected={DIRTY} actual={sorted(changed)}")
    for p, v in ASSETS.items():
        actual = filehash(ROOT / p)
        if actual != v:
            raise ValueError(f"immutable assets: path={p} expected={v} actual={actual}")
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
    if not (len(dirs) == 8 and len(files) == 55):
        raise ValueError(
            f"historical coverage expected=8/55 actual={len(dirs)}/{len(files)}"
        )
    train = set(
        ids(read(root / "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json"))
    )

    def validate_train(ckpt: J, n: int) -> None:
        for key in ("m0_metrics", "best_metrics"):
            observed = ids(ckpt[key]["per_task"])
            if not (
                len(observed) == len(set(observed)) == n
                and set(observed) <= train
                and targets.isdisjoint(observed)
            ):
                raise ValueError(
                    f"training IDs: {key} expected={n} unique={len(set(observed))} outside_train={len(set(observed) - train)} overlaps={len(targets.intersection(observed))}"
                )

    ledgers = []
    for version in (10, 11, 12):
        d = f"m2_v{version}_factorial16"
        path = past / d / f"{d}_official_report.json"
        r = read(path)
        if not (
            r["sealed_benchmark"] == "leetcode_mh"
            and r["n_sealed_tasks"] == 60
            and set(r["arms"]) == {format(i, "04b") for i in range(16)}
        ):
            raise ValueError(
                f"history.report path={path} benchmark={r['sealed_benchmark']} tasks={r['n_sealed_tasks']} arms={sorted(r['arms'])}"
            )
        for arm in r["arms"].values():
            old = ids(arm["per_task"])
            if not (
                len(old) == len(set(old)) == 60
                and sha(json.dumps(sorted(old))) == OPENED
                and targets.isdisjoint(old)
            ):
                raise ValueError(
                    f"old IDs: path={path} tasks={len(old)} distinct={len(set(old))} overlaps={len(targets.intersection(old))} actual={sha(json.dumps(sorted(old)))}"
                )
        ledgers.append(path)
        for name in ("experiment_prereg.json", f"evolver_v{version}_ckpt.json"):
            p = past / f"m2_v{version}_evolve" / name
            x = read(p)
            if not (
                x["difficulty"] == "medium"
                and (
                    "LeetCodeDataset" in x["benchmark"]
                    if name.startswith("experiment")
                    else x["n_train_tasks"] == 20
                )
            ):
                raise ValueError(
                    f"history.train_config path={p} difficulty={x['difficulty']} n_train_tasks={x.get('n_train_tasks')} benchmark={x.get('benchmark')}"
                )
            if name.startswith("evolver"):
                validate_train(x, 20)
            ledgers.append(p)
    p = past / "m2_v13_pure/evolver_v13_ckpt.json"
    validate_train(read(p), 24)
    if "cache_stage1_v13" not in read(p)["cache_stage1_path"]:
        raise ValueError(
            f"history.v13.cache_stage1_path expected=cache_stage1_v13 source={p}"
        )
    ledgers.append(p)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(targets))) + r")(?!\w)"
    )
    for f in files:
        if pattern.search(f.read_text(encoding="utf8")):
            raise ValueError(f"past hit {f}")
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
    if not (
        len(all_b) == 177
        and len(all_c) == 200
        and len(set(ids(b))) == 117
        and sha(json.dumps(ids(b))) == REMAIN
        and Counter(t["difficulty"] for t in b) == {"Medium": 40, "Hard": 77}
    ):
        raise ValueError(
            f"split.domain_b expected=177/200/117 actual={len(all_b)}/{len(all_c)}/{len(set(ids(b)))} remaining_sha256={sha(json.dumps(ids(b)))} difficulty={Counter(t['difficulty'] for t in b)}"
        )
    targets = set(ids(b) + ids(all_c))
    if not (len(targets) == 317 and not old & targets):
        raise ValueError(
            f"split.targets expected=317 overlaps=0 actual={len(targets)} overlaps={len(old & targets)}"
        )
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
    if not (len(tasks) > 0 and len(tasks) % k == 0):
        raise ValueError(f"block.layout count={len(tasks)} block_size={k}")
    return [list(pair) for pair in product(range(len(tasks) // k), ARMS)]


def same(x: Any, y: Any, label: str) -> None:
    """Report the first differing field without dumping prompts or model output."""
    if wire(x) == wire(y):
        return
    if isinstance(x, dict) and isinstance(y, dict):
        if x.keys() != y.keys():
            raise ValueError(
                f"{label} missing={sorted(y.keys() - x.keys())} extra={sorted(x.keys() - y.keys())}"
            )
        for k in y:
            same(x[k], y[k], f"{label}.{k}")
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            raise ValueError(f"{label}.length expected={len(y)} actual={len(x)}")
        for i, (actual, expected) in enumerate(zip(x, y)):
            same(actual, expected, f"{label}[{i}]")

    def describe(value: Any) -> str:
        if isinstance(value, (list, dict)) or (
            isinstance(value, str)
            and (
                len(value) > 96
                or label.endswith(("prompt", "response_text", "error", "assert_src"))
            )
        ):
            return (
                f"{type(value).__name__}(length={len(value)}, sha256={digest(value)})"
            )
        return repr(value)

    raise ValueError(f"{label} expected={describe(y)} actual={describe(x)}")


def subset(obj: J, fields: J) -> None:
    for key, value in fields.items():
        if key not in obj:
            raise ValueError(f"{key} missing required field")
        same(obj[key], value, key)


def signflip(values: list[int]) -> J:
    # Count subset sums, with T = total absolute weight - 2 * subset.
    weights = list(map(abs, filter(bool, values)))
    size = sum(weights)
    bins = [1] + [0] * size
    for a in weights:
        for t in range(size, a - 1, -1):
            bins[t] += bins[t - a]
    top = sum(
        freq for i, freq in enumerate(bins) if abs(size - 2 * i) >= abs(sum(values))
    )
    bottom = 2 ** len(weights)
    return {
        "exact_p_numerator": top,
        "exact_p_denominator": bottom,
        "exact_p": top / bottom,
    }


INPUTS = {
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


def check_pair(kind: str, intent: J, p: J) -> None:
    if set(intent) != INPUTS[kind]:
        raise ValueError(f"INTENT_FIELDS {kind}")
    nested = p[
        {"LLM": "entry", "PUBLIC_EVAL": "attempt_record", "HIDDEN": "hidden_eval"}[kind]
    ]
    for key, value in intent.items():
        if wire(p.get(key)) != wire(value) or (
            not (kind == "HIDDEN" and key in ("arm", "task_id"))
            and wire(nested.get(key)) != wire(value)
        ):
            raise ValueError(f"COMPLETE_INPUT_MISMATCH {kind}.{key}")


def wal_pairs(path: Path, meta: J, ref: J) -> dict[str, dict[Any, J]]:
    raw = safe(path).read_bytes()
    if not (raw.endswith(b"\n") and b"\r" not in raw):
        raise ValueError(f"WAL ending: {path} bytes={len(raw)} CR={13 in raw}")
    lines = raw[:-1].split(b"\n")
    prev = ZERO
    pairs: dict[str, dict[Any, J]] = {
        k: {} for k in (*INPUTS, "RPC_EVENT", "ANOMALY_EVENT")
    }
    intent: J = {}
    pairs["order"] = {}
    kind = ""
    last = -1
    for seq, line in enumerate(lines, 1):
        r = parse(line)
        same(wire(r).decode(), line.decode(), "WAL normalization")
        subset(r, dict(meta, seq=seq, prev_record_sha256=prev))
        prev = r.pop("record_sha256")
        if digest(r) != prev:
            raise ValueError(
                f"WAL hash: {path} seq={seq} stored={prev} calculated={digest(r)}"
            )
        p = r["payload"]
        a = ARMS.index(p["arm"])
        if not (a >= last):
            raise ValueError(f"WAL.arm_order seq={seq} arm_index={a} previous={last}")
        last = a
        if not r["op"].endswith("_COMPLETE"):
            pairs["order"][seq] = (
                p["arm"],
                p["task_id"],
                r["op"],
                p.get("rpc_name"),
                p.get("llm_step"),
            )
        if r["op"] == "ANOMALY_EVENT":
            if p.get("kind") not in WAL_ANOMALY_KINDS:
                raise ValueError("DISALLOWED_ANOMALY_EVENT_KIND")
            if kind != "LLM" or any(
                p.get(k) != intent[k] for k in ("arm", "task_id", "llm_step")
            ):
                raise ValueError("ANOMALY_ORDER")
            raise ValueError("AMBIGUOUS_IN_FLIGHT_LLM_CALL")
        if r["op"] == "RPC_EVENT":
            if kind:
                raise ValueError("WAL.incomplete_pair")
            task_key = (p["arm"], p["task_id"])
            if p["rpc_name"] not in RPC_NAMES:
                raise ValueError("UNKNOWN_RPC_NAME")
            if set(p) != set(
                "arm task_id rpc_idx rpc_name rpc_input input_sha256 ok result error".split()
            ) or not (
                type(p["ok"]) is bool
                and isinstance(p["result"], dict)
                and isinstance(p["error"], str)
                and p["ok"] == (not p["error"])
                and re.fullmatch("[0-9a-f]{64}", p["input_sha256"])
            ):
                raise ValueError("RPC_EVENT_INVALID")
            if (
                not isinstance(p["rpc_input"], dict)
                or digest(p["rpc_input"]) != p["input_sha256"]
            ):
                raise ValueError("RPC_INPUT_MISMATCH")
            pairs["RPC_EVENT"].setdefault(task_key, []).append(dict(p, wal_seq=seq))
        elif not kind:
            kind, phase = r["op"].rsplit("_", 1)
            if phase != "INTENT" or kind not in INPUTS:
                raise ValueError(f"WAL.intent seq={seq}")
            intent = p
            if set(intent) != INPUTS[kind]:
                raise ValueError(f"INTENT_FIELDS {kind}")
        else:
            if r["op"] != kind + "_COMPLETE":
                raise ValueError("WAL.complete")
            check_pair(kind, intent, p)
            key = (
                p["cache_key"]
                if kind == "LLM"
                else (p["arm"], p["task_id"], p["attempt_idx"])
                if kind == "PUBLIC_EVAL"
                else (p["arm"], p["task_id"])
            )
            if key in pairs[kind]:
                raise ValueError(f"duplicate {kind} key={key} seq={seq}")
            pairs[kind][key] = dict(p, wal_seq=seq)
            kind = ""
    if kind:
        raise ValueError("WAL.incomplete_pair")
    same(
        ref,
        {
            "file": path.name,
            "committed_seq": len(lines),
            "committed_byte_len": len(raw),
            "committed_prefix_sha256": sha(raw),
            "committed_tail_record_sha256": prev,
            "block_fully_committed": True,
        },
        "WAL binding",
    )
    return pairs


def inspect_entry(key: str, e: J, meta: J, count: Callable[[str], int]) -> None:
    prompt = e["rendered_prompt"]
    start, end = chat("{}").split("{}")
    if not (prompt.startswith(start) and prompt.endswith(end)):
        raise ValueError(f"cache.chatml key={key} prompt_length={len(prompt)}")
    n = count(prompt)
    a, v = e["prompt_eval_count"], e["eval_count"]
    if type(v) is not int or not 0 <= v <= 768:
        raise ValueError("EVAL_COUNT_OUT_OF_RANGE")
    if not (type(a) is int and 0 < a == n and n + 768 <= 32768 and a + v <= 32768):
        raise ValueError(
            f"tokens: key={key} prompt_eval_count={a!r} recomputed={n} eval_count={v!r} num_ctx=32768 num_predict=768"
        )
    if not (e["temperature"] in (0.0, 0.55) and e["done_reason"]):
        raise ValueError(
            f"cache.options key={key} temperature={e['temperature']} done_reason={e['done_reason']!r}"
        )
    request = expected_request(prompt, e["seed"], e["temperature"])
    if digest([meta, e["task_id"], request]) != key:
        raise ValueError(
            f"cache key: stored={key} calculated={digest([meta, e['task_id'], request])}"
        )
    subset(
        e,
        dict(
            meta,
            key=key,
            cache_key=key,
            num_ctx=32768,
            num_predict=768,
            raw_prompt_sha256=sha(prompt[len(start) : -len(end)]),
            rendered_prompt_sha256=sha(prompt),
            response_sha256=sha(e["response_text"]),
            pre_truncation_input_tokens=n,
            generation_reserve_exceeded=n + 768 > 32768,
            actual_input_truncated=n > 32768 and a < n,
            input_token_count_mismatch=n != a,
            context_total_exceeded=a + v > 32768,
        ),
    )


def expected_request(prompt: str, seed: int, temp: float) -> J:
    return {
        "model": MODEL,
        "raw": True,
        "think": False,
        "stream": False,
        "prompt": prompt,
        "options": {
            "num_gpu": 99,
            "num_ctx": 32768,
            "num_predict": 768,
            "temperature": temp,
            "seed": seed,
            "stop": STOP,
        },
    }


def inspect_row(
    row: J,
    arm: str,
    task: J,
    meta: J,
    index: int,
    pairs: dict[str, dict[Any, J]],
    entries: J,
    seen: set[str],
    previous_size: int,
    rpc_state: J,
    source: J,
    registry: J,
) -> None:
    at = row["attempts"]
    from m2_hyper_rsi.m2_v10_factorial_abi import (
        _extract_v10_code,
        audit_helper_snippet_ast,
    )
    from m2_hyper_rsi.m2_v11_factorial_abi import (
        _greedy_best_idx_v11,
        build_fixed_v11_solve_prompt,
        canon_ast_code,
    )

    logs = row["llm_call_ledger"]
    q = len(at)
    tid = task["task_id"]
    helpers = row["injected_helpers_sha256"]
    if not (re.fullmatch("[0-9a-f]{64}", helpers)):
        raise ValueError(
            f"injected_helpers_sha256 malformed arm={arm} task={tid} value={helpers!r}"
        )
    if arm[1] == "0" or index % SIZES[meta["domain"]] == 0:
        if helpers != sha(""):
            raise ValueError(
                f"unexpected helpers arm={arm} task={tid} sha256={helpers}"
            )
    if not (
        1 <= q <= 8
        and len(logs) == q
        and type(row["selected_attempt_idx"]) is int
        and 0 <= row["selected_attempt_idx"] < q
    ):
        raise ValueError(
            f"attempts.selection arm={arm} task={tid} attempts={q} ledger={len(logs)} selected={row['selected_attempt_idx']!r}"
        )
    before, after = (
        row["helper_registry_size_before"],
        row["helper_registry_size_after"],
    )
    if not (
        type(before) is type(after) is int
        and before == previous_size == len(registry)
        and 0 <= before <= after <= min(16, before + 2)
        and (arm[1] == "1" or after == 0)
    ):
        raise ValueError("REGISTRY_TRANSITION")
    methods = []
    if arm[1] == "0" or index % SIZES[meta["domain"]] == 0:
        methods.append("init_episode")
    if before:
        methods.append("select_helpers")
    if arm[2] == "1":
        methods.extend(["select_next_action"] * (q - 1))
    methods.append("on_task_finished")
    events = pairs["RPC_EVENT"].pop((arm, tid), [])
    if (arm, tid) not in pairs["HIDDEN"]:
        raise ValueError("MISSING_HIDDEN")
    if any((arm, tid, s) not in pairs["PUBLIC_EVAL"] for s in range(q)):
        raise ValueError("MISSING_PUBLIC_EVAL")
    if [x["rpc_name"] for x in events] != methods or row["rpc_methods"] != methods:
        raise ValueError(f"RPC_SEQUENCE {arm} {tid} expected={methods}")
    # Consume the actual WAL in order, including task transitions and cache hits.
    order = pairs["order"]

    def consume(op: str, method: str | None = None, step: int | None = None) -> None:
        seq = next(iter(order), None)
        if seq is None or order.pop(seq) != (arm, tid, op, method, step):
            raise ValueError(f"WAL_CAUSAL_ORDER {arm} {tid} {op} {step}")

    for method in methods:
        if method in ("init_episode", "select_helpers"):
            consume("RPC_EVENT", method)
    for s, log in enumerate(logs):
        if s and arm[2] == "1":
            consume("RPC_EVENT", "select_next_action")
        if log["cache_key"] not in entries:
            raise ValueError("BLOCK_CACHE_MISS")
        if entries[log["cache_key"]]["arm"] == arm:
            consume("LLM_INTENT", step=s)
        consume("PUBLIC_EVAL_INTENT", step=s)
    consume("RPC_EVENT", "on_task_finished")
    consume("HIDDEN_INTENT")
    trace = [
        dict(
            rpc_idx=i,
            rpc_name=x["rpc_name"],
            ok=x["ok"],
            error=x["error"],
            wal_seq=x["wal_seq"],
        )
        for i, x in enumerate(events)
    ]
    same([x["rpc_idx"] for x in events], list(range(len(events))), "RPC_INDEX")
    same(row["rpc_trace"], trace, "RPC_TRACE")
    errors = [
        dict(method=x["rpc_name"], error=x["error"]) for x in events if not x["ok"]
    ]
    same(row["rpc_error_events"], errors, "RPC_ERRORS")
    same(
        row["anomaly_events"],
        pairs["ANOMALY_EVENT"].pop((arm, tid), []),
        "ANOMALY_TRACE",
    )
    n = task["n_public"]
    if type(n) is not int or n != len(source["public_asserts"]):
        raise ValueError(f"task.n_public task={tid} actual={n}")
    view = dict(
        entry_point=source["entry_point"],
        method_name=source.get("method_name") or source["entry_point"],
        public_asserts=source["public_asserts"],
        n_public=len(source["public_asserts"]),
        available_helpers=[
            dict(id=hid, name=h["name"], signature=h["signature"], hits=h["hits"])
            for hid, h in registry.items()
        ],
    )
    for event in events:
        if event["rpc_name"] != "init_episode":
            same(event["rpc_input"].get("task_view"), view, "RPC_TASK_VIEW")
    chosen = []
    actions = []
    for event in events:
        outcome = event["result"] if event["ok"] else {}
        if event["rpc_name"] == "select_helpers":
            chosen = [
                registry[key]
                for key in outcome.get("helper_ids", [])
                if key in registry
            ][:3]
        elif event["rpc_name"] == "select_next_action":
            actions.append(outcome)
    helper_text = "\n\n".join(x["code"] for x in chosen) + ("\n" if chosen else "")
    same(helpers, sha(helper_text), "INJECTED_HELPERS")
    archive: list[J] = []
    sub = partial = unknown = measured = 0
    for s, (a, ledger_row) in enumerate(zip(at, logs)):
        key = ledger_row["cache_key"]
        if key not in entries:
            raise ValueError("BLOCK_CACHE_MISS")
        e = entries[key]
        action = actions[s - 1] if s and arm[2] == "1" else {}
        if action.get("action", "solve") != "solve":
            raise ValueError("RPC_ACTION")
        parent = action.get("parent_idx", _greedy_best_idx_v11(archive) if s else None)
        if parent is not None and (type(parent) is not int or not 0 <= parent < s):
            raise ValueError("RPC_PARENT")
        prompt = chat(
            build_fixed_v11_solve_prompt(
                source,
                archive[parent] if parent is not None else None,
                [h["signature"] for h in chosen],
            )
        )
        temp = (
            POLICY["explore_temperature"]
            if action.get("explore") or (s and parent is None)
            else POLICY["temperature"]
        )
        seed = POLICY["seed_offsets"][meta["domain"]] + index * 1009 + s * 97
        same(e["rendered_prompt_sha256"], sha(prompt), "EXPECTED_PROMPT")
        same(e["temperature"], temp, "EXPECTED_TEMPERATURE")
        same(e["seed"], seed, "EXPECTED_SEED")
        same(
            key,
            digest([meta, tid, expected_request(prompt, seed, temp)]),
            "EXPECTED_CACHE_KEY",
        )
        origin = pairs["LLM"][key]
        subset(
            origin,
            {
                "arm": e["arm"],
                "task_id": tid,
                "llm_step": s,
                "entry": e,
                "cache_key": key,
                "seed": e["seed"],
                "temperature": e["temperature"],
                "rendered_prompt_sha256": e["rendered_prompt_sha256"],
                "pre_truncation_input_tokens": e["pre_truncation_input_tokens"],
            },
        )
        if not (
            e["task_id"] == tid
            and e["llm_step"] == s
            and e["seed"]
            == POLICY["seed_offsets"][meta["domain"]] + 1009 * index + 97 * s
        ):
            raise ValueError(
                f"cache.task_step_seed expected={tid}/{s}/{POLICY['seed_offsets'][meta['domain']] + 1009 * index + 97 * s} actual={e['task_id']}/{e['llm_step']}/{e['seed']}"
            )
        if (key in seen) != (arm != e["arm"]):
            raise ValueError(
                f"cache origin: key={key} seen={key in seen} arm={arm} origin={e['arm']}"
            )
        subset(
            ledger_row,
            dict(
                {
                    k: v
                    for k, v in e.items()
                    if k not in ("rendered_prompt", "response_text")
                },
                arm=arm,
                wal_seq=origin["wal_seq"],
                cache_hit=key in seen,
            ),
        )
        seen.add(key)
        rec = pairs["PUBLIC_EVAL"].pop((arm, tid, s))
        req = {
            "arm": arm,
            "task_id": tid,
            "attempt_idx": s,
            "llm_step": s,
            "cache_key": key,
            "code_sha256": sha(_extract_v10_code(e["response_text"])),
            "injected_helpers_sha256": helpers,
            "timeout_sec": 2.0,
        }
        subset(rec, dict(req, attempt_record=a))
        ev = rec["raw_ev_snapshot"]
        traces = ev["traces"]
        if not isinstance(traces, list) or not all(
            isinstance(t, dict) and type(t.get("ok")) is bool for t in traces
        ):
            raise ValueError("PUBLIC_TRACE_INVALID")
        length = len(traces)
        successes = sum(t["ok"] for t in traces)
        if (
            type(ev["passed"]) is not int
            or ev["passed"] != successes
            or a["public_passed"] != successes
            or a["traces_len"] != length
        ):
            raise ValueError("PUBLIC_PASSED_TRACES_MISMATCH")
        if not (
            type(ev["total"]) is int
            and ev["total"] == n == len(source["public_asserts"])
            and 0 <= ev["passed"] <= length <= n
            and type(ev["ast_ok"]) is bool
            and type(ev["timeout"]) is bool
        ):
            raise ValueError(
                f"public.raw task={tid} attempt={s} n_public={n} total={ev['total']} passed={ev['passed']} traces={length} ast_ok={ev['ast_ok']!r} timeout={ev['timeout']!r}"
            )
        if not ev["ast_ok"]:
            status = "AST_REJECTED"
        elif ev["timeout"]:
            status = "TIMEOUT"
        elif ev["error"].startswith("json_error:"):
            status = "JSON_ERROR"
        elif ev["error"].startswith("subproc_rc="):
            status = "SUBPROC_ERROR"
        else:
            status = "OK_COMPLETE" if length == n else "OK_PARTIAL"
        if not status.startswith("OK"):
            if length != 0:
                raise ValueError(
                    f"public.traces task={tid} attempt={s} status={status} expected=0 actual={length}"
                )
        if (
            status.startswith("OK_")
            and [tr.get("assert_src") for tr in traces]
            != source["public_asserts"][:length]
        ):
            raise ValueError("PUBLIC_ASSERT_SRC")
        expected_rate = round(100.0 * successes / n, 4) if n else 0.0
        if (
            type(ev.get("pass_rate")) not in (int, float)
            or ev["pass_rate"] != expected_rate
        ):
            raise ValueError("PUBLIC_PASS_RATE")
        sub += int(ev["ast_ok"])
        partial += status == "OK_PARTIAL"
        unknown += status in ("TIMEOUT", "JSON_ERROR", "SUBPROC_ERROR")
        measured += length
        passed = status == "OK_COMPLETE" and n > 0 and successes == n
        if a["passed_all_public"] is not passed:
            raise ValueError("PUBLIC_PASSED_TRACES_MISMATCH")
        if passed and s + 1 != q:
            raise ValueError(f"late stop: task={tid} pass_step={s + 1} attempts={q}")
        same(
            a,
            dict(
                req,
                source=f"llm_step_{s}",
                ast_ok=ev["ast_ok"],
                term_status=status,
                traces_len=length,
                public_passed=ev["passed"],
                public_total=n,
                public_timeout=status == "TIMEOUT",
                passed_all_public=passed,
            ),
            "public",
        )

        code = _extract_v10_code(e["response_text"])
        canonical = canon_ast_code(code) if ev["ast_ok"] else ""
        archive.append(
            dict(
                attempt_idx=s,
                source=f"llm_step_{s}",
                code=code,
                code_sha12=sha(code)[:12],
                canon_sha12=sha(canonical)[:12] if canonical else "",
                ast_ok=ev["ast_ok"],
                ast_stats=ev["ast_stats"],
                public_passed=successes,
                public_total=n,
                public_pass_rate=ev["pass_rate"],
                crashes=ev["crashes"],
                timeout=ev["timeout"],
                error=ev["error"],
                traces=traces,
                gen_test_results=None,
            )
        )
    if not (passed or q == 8):
        raise ValueError(f"early stop: task={tid} passed={passed} attempts={q}")

    finish = events[-1]
    idx = finish["result"].get("selected_idx") if finish["ok"] else None
    if type(idx) is not int or not 0 <= idx < q:
        idx = _greedy_best_idx_v11(archive)
    same(row["selected_attempt_idx"], idx, "RPC_SELECTION_MISMATCH")
    if arm[1] == "1" and at[idx]["passed_all_public"] and finish["ok"]:
        for item in finish["result"].get("extracted_helpers", [])[:2]:
            name, signature, code = (
                str(item.get(k, "")).strip() for k in ("name", "signature", "code")
            )
            if not name or not signature or not audit_helper_snippet_ast(code, name):
                continue
            hid = "h_" + sha(code)[:6]
            if hid in registry:
                registry[hid]["hits"] += 1
            elif len(registry) < 16:
                registry[hid] = dict(name=name, signature=signature, code=code, hits=1)
    same(after, len(registry), "REGISTRY_AFTER")
    step = 1
    for event in events:
        name = event["rpc_name"]
        args = event["rpc_input"]
        if name == "init_episode":
            expected = dict(
                meta_cfg=dict(
                    budget_llm=8,
                    budget_eval=8,
                    n_tasks=SIZES[meta["domain"]],
                    factor_a=False,
                    factor_b=arm[1] == "1",
                    factor_c=arm[2] == "1",
                    factor_d=False,
                )
            )
        else:
            expected = dict(task_view=view, state=rpc_state.copy())
            if name == "select_helpers":
                expected.update(max_helpers=3)
            elif name == "select_next_action":
                expected.update(
                    llm_step=step, budget_llm=8, archive=archive[:step], gen_tests=[]
                )
                step += 1
            else:
                expected.update(archive=archive, diff_matrix=None)
        same(args, expected, "RPC_INPUT_CONTENT")
        same(event["input_sha256"], digest(expected), "RPC_INPUT_MISMATCH")
        if event["ok"] or name == "init_episode":
            rpc_state.clear()
            updated = (
                event["result"] if name == "init_episode" else event["result"]["state"]
            )
            if not isinstance(updated, dict):
                raise ValueError("RPC_STATE")
            rpc_state.update(updated)
    sel = at[row["selected_attempt_idx"]]
    hidden = row["hidden_eval"]
    target = {
        "evaluated_code_sha256": sel["code_sha256"],
        "injected_helpers_sha256": helpers,
        "timeout_sec": 4.0,
    }
    if (
        type(hidden.get("passed_all")) is not bool
        or type(hidden.get("timeout")) is not bool
    ):
        raise ValueError("HIDDEN_BOOL_INVALID")
    subset(hidden, target)
    subset(pairs["HIDDEN"].pop((arm, tid)), dict(target, hidden_eval=hidden))
    ok, to = hidden["passed_all"], hidden["timeout"]
    if not isinstance(hidden.get("error"), str):
        raise ValueError("HIDDEN_ERROR_INVALID")
    if ok and to:
        raise ValueError(f"HIDDEN_PASS_TIMEOUT hidden_eval task={tid}")
    if ok and hidden["error"] != "":
        raise ValueError(f"HIDDEN_PASS_WITH_ERROR hidden_eval task={tid}")
    subset(
        row,
        {
            "task_id": tid,
            "block_id": meta["block_id"],
            "difficulty": task["difficulty"],
            "rpc_calls": len(methods),
            "rpc_errors": len(errors),
            "llm_queries_used": q,
            "synthesized_candidates_used": q,
            "public_eval_invocations": q,
            "reserved_assert_units": q * n,
            "ast_rejected_evals": q - sub,
            "subproc_executed_evals": sub,
            "unknown_assert_eval_runs": unknown,
            "partial_assert_eval_runs": partial,
            "measured_assert_evals": measured,
            "early_stopped": passed,
            "first_public_pass_step": q if passed else 9,
            "selected_public_timeout": sel["public_timeout"],
            "any_attempt_public_timeout": any(t["public_timeout"] for t in at),
            "hidden_timeout": to,
            "eval_exact_solve": ok and not to,
            "eval_pass_rate": 100.0 if ok else 0.0,
        },
    )


def inspect_device(out: Path, d: str, report: J) -> None:
    raw = safe(out / "vram_sessions" / (d + ".jsonl")).read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("VRAM_TRUNCATED")
    history = []
    prior = ZERO
    opened = sampled = False
    peak = 0
    h = read(out / PREREG)["prereg_hash"]
    if b"\r" in raw:
        raise ValueError("VRAM_ENCODING")
    for i, line in enumerate(raw[:-1].split(b"\n"), 1):
        row = parse(line)
        same(wire(row).decode(), line.decode(), "VRAM_ENCODING")
        subset(row, dict(domain=d, prereg_hash=h, seq=i, prev=prior))
        prior = sha(line)
        phase = row["phase"]
        if phase not in (("sample", "end", "recover") if opened else ("start",)):
            raise ValueError("VRAM_SEQUENCE")
        opened = phase in ("start", "sample")
        expected_status = (
            "OPEN"
            if opened
            else "CLOSED"
            if phase == "end"
            else "RECOVERED_AFTER_CRASH"
        )
        same(row.get("status"), expected_status, "VRAM_STATUS")
        if phase == "start":
            sampled = False
        elif phase == "sample":
            sampled = True
        elif phase == "end" and not sampled:
            raise ValueError("VRAM_NO_SAMPLE")
        if row["released"] is not (phase == "end"):
            raise ValueError("VRAM_RELEASE")
        if type(row["vram_mib"]) is not int or not 0 <= row["vram_mib"] <= 9950:
            raise ValueError("VRAM_CAP")
        if type(row["python_gpu"]) is not int or row["python_gpu"] != 0:
            raise ValueError("GPU_PROCESS")
        peak = max(peak, row["vram_mib"])
        history.append(row)
    if opened or not history or history[-1]["status"] != "CLOSED":
        raise ValueError("VRAM_INCOMPLETE")
    same(
        read(out / "vram_sessions" / (d + ".head.json")),
        dict(
            domain=d,
            prereg_hash=h,
            seq=len(history),
            byte_len=len(raw),
            prefix_sha256=sha(raw),
            tail_record_sha256=prior,
        ),
        "VRAM_HEAD",
    )
    subset(
        report,
        dict(vram_sessions=history, vram_sessions_sha256=sha(raw), peak_vram_mib=peak),
    )


def inspect_generations(
    out: Path, d: str, h: str, ptr: J, final: J, order: list[list[Any]]
) -> None:
    """Walk parent hashes backwards. Check each snapshot against its child and the WAL."""
    chain = ptr.get("committed_gen_chain")
    if (
        not isinstance(chain, list)
        or len(chain) != len(order) + 1
        or any(type(g) is not int for g in chain)
        or chain != sorted(set(chain))
        or chain[0] != 0
        or chain[-1] != ptr["committed_gen"]
    ):
        raise ValueError("GEN_CHAIN")
    files = {f"{d}.partial.gen{g:04d}.json" for g in chain}
    if {p.name for p in out.glob(f"{d}.partial.gen*.json")} != files:
        raise ValueError("GEN_MISSING_OR_EXTRA")
    expected_hash = ptr["partial_sha256"]
    cache_refs = final["block_cache_files"].copy()
    wal_refs = final["block_wal_files"].copy()
    for i in reversed(range(len(chain))):
        g = chain[i]
        raw = safe(out / f"{d}.partial.gen{g:04d}.json").read_bytes()
        if sha(raw) != expected_hash:
            raise ValueError(f"GEN_SNAPSHOT_MISMATCH gen={g}")
        snapshot = parse(raw)
        if wire(snapshot) != raw:
            raise ValueError("GEN_ENCODING")
        expected_hash = snapshot["parent_sha256"]
        if i == len(order):
            same(expected_hash, ptr["parent_sha256"], "GEN_PARENT")
        if i:
            b, arm = order[i - 1]
            key = str(b)
            filename = f"block_{b:02d}_wal.jsonl"
            if arm == ARMS[-1]:
                lines = (
                    safe(out / "wal" / d / filename)
                    .read_bytes()
                    .splitlines(keepends=True)
                )
                origins = [ARMS.index(parse(line)["payload"]["arm"]) for line in lines]
                all_entries = read(out / "caches" / d / cache_refs[key]["file"])[
                    "entries"
                ]
            stop = sum(idx <= ARMS.index(arm) for idx in origins)
            prefix = b"".join(lines[:stop])
            wal_refs[key] = dict(
                file=filename,
                committed_byte_len=len(prefix),
                committed_seq=stop,
                committed_prefix_sha256=sha(prefix),
                committed_tail_record_sha256=parse(lines[stop - 1])["record_sha256"],
                block_fully_committed=arm == ARMS[-1],
            )
            keys = {
                log["cache_key"]
                for unit in final["units"][:i]
                if unit["block_id"] == b
                for row in unit["rows"]
                for log in row["llm_call_ledger"]
            }
            cache_name = f"block_{b:02d}_cache.gen{g:04d}.json"
            cp = safe(out / "caches" / d / cache_name)
            if not cp.is_file():
                raise ValueError("GEN_CACHE_MISMATCH")
            blob = cp.read_bytes()
            if blob != wire(
                dict(
                    domain=d,
                    prereg_hash=h,
                    block_id=b,
                    entries={k: all_entries[k] for k in keys},
                )
            ):
                raise ValueError("GEN_CACHE_MISMATCH")
            cache_refs[key] = dict(file=cache_name, sha256=sha(blob))
        blocks = {
            s: dict(
                file=v["file"],
                seq=v["committed_seq"],
                byte_len=v["committed_byte_len"],
                prefix_sha256=v["committed_prefix_sha256"],
                tail_record_sha256=v["committed_tail_record_sha256"],
            )
            for s, v in wal_refs.items()
        }
        head = dict(schema="M2_V14_WAL_HEAD_V1", domain=d, prereg_hash=h, blocks=blocks)
        same(
            snapshot,
            dict(
                domain=d,
                prereg_hash=h,
                committed_gen=g,
                committed_gen_chain=chain[: i + 1],
                parent_sha256=expected_hash,
                completed_units=order[:i],
                units=final["units"][:i],
                block_cache_files=cache_refs,
                block_wal_files=wal_refs,
                wal_head_file=f"wal/{d}/wal_head.json",
                wal_head_sha256=digest(head),
            ),
            "GEN_SNAPSHOT_MISMATCH",
        )
        if i and arm == ARMS[0]:
            del cache_refs[key], wal_refs[key]
    same(expected_hash, ZERO, "GEN_ROOT")


def inspect_domain(
    out: Path, d: str, pre: J, report: J, count: Callable[[str], int], sources: list[J]
) -> tuple[bool, bool, bool]:
    tasks = pre["layout"][d]
    k = SIZES[d]
    size = len(tasks)
    order = unit_order(tasks, k)
    h = pre["prereg_hash"]
    subset(
        report,
        dict(
            POLICY,
            domain=d,
            prereg_hash=h,
            m_best_v12_sha256=pre["m_best_v12_sha256"],
            python_gpu_before=0,
            python_gpu_after=0,
            ollama_released=True,
            tokenizer_parity_pregate=pre["tokenizer_parity_pregate"],
        ),
    )
    inspect_device(out, d, report)
    ptr = read(out / f"{d}.commit.json")
    same(ptr, report["committed_artifacts"], "commit")
    subset(
        ptr,
        {
            "schema": "M2_V14_COMMIT_POINTER_V1",
            "prereg_hash": h,
            "domain": d,
            "completed_units": order,
        },
    )
    if not (
        ptr["committed_gen"] >= len(order)
        and ptr["partial_file"] == f"{d}.partial.gen{ptr['committed_gen']:04d}.json"
    ):
        raise ValueError(
            f"commit.generation domain={d} gen={ptr['committed_gen']} required_units={len(order)} file={ptr['partial_file']}"
        )
    part = checked(out / ptr["partial_file"], ptr["partial_sha256"])
    subset(
        part,
        {
            key: ptr[key]
            for key in (
                "domain",
                "prereg_hash",
                "completed_units",
                "committed_gen",
                "block_cache_files",
                "block_wal_files",
                "wal_head_file",
                "wal_head_sha256",
            )
        },
    )
    arms = report["arms"]
    if not (set(arms) == set(ARMS) and len(part["units"]) == len(order)):
        raise ValueError(
            f"domain.arms domain={d} arms={sorted(arms)} units={len(part['units'])} expected={len(order)}"
        )
    blocks = range(size // k)
    if not (
        set(ptr["block_cache_files"])
        == set(ptr["block_wal_files"])
        == set(map(str, blocks))
    ):
        raise ValueError(
            f"commit.blocks domain={d} expected={len(blocks)} cache={sorted(ptr['block_cache_files'])} wal={sorted(ptr['block_wal_files'])}"
        )
    root = safe(out / "wal" / d)
    head_path = root / "wal_head.json"
    try:
        head = read(head_path)
        if ptr["wal_head_file"] != f"wal/{d}/wal_head.json" or ptr[
            "wal_head_sha256"
        ] != filehash(head_path):
            raise ValueError("WAL_HEAD_MISMATCH")
        if {safe(f).name for f in root.iterdir()} != {
            "wal_head.json",
            *(f"block_{b:02d}_wal.jsonl" for b in blocks),
        }:
            raise ValueError("WAL_TRUNCATED_OR_MISSING")
        expected_blocks = {}
        for b in blocks:
            name = f"block_{b:02d}_wal.jsonl"
            raw = safe(root / name).read_bytes()
            expected_blocks[str(b)] = dict(
                file=name,
                seq=raw.count(b"\n"),
                byte_len=len(raw),
                prefix_sha256=sha(raw),
                tail_record_sha256=parse(raw.splitlines()[-1])["record_sha256"],
            )
        same(
            head,
            dict(
                schema="M2_V14_WAL_HEAD_V1",
                prereg_hash=h,
                domain=d,
                blocks=expected_blocks,
            ),
            "WAL_HEAD_MISMATCH",
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"WAL_HEAD_MISMATCH {exc}") from exc
    for b in blocks:
        meta = {"domain": d, "block_id": b, "prereg_hash": h}
        pairs = wal_pairs(
            root / f"block_{b:02d}_wal.jsonl", meta, ptr["block_wal_files"][str(b)]
        )
        ref = ptr["block_cache_files"][str(b)]
        if not (re.fullmatch(rf"block_{b:02d}_cache\.gen\d+\.json", ref["file"])):
            raise ValueError(
                f"cache.filename domain={d} block={b} actual={ref['file']}"
            )
        cache = checked(out / "caches" / d / ref["file"], ref["sha256"])
        subset(cache, meta)
        entries = cache["entries"]
        if entries.keys() != pairs["LLM"].keys():
            raise ValueError(
                f"cache.WAL domain={d} block={b} unmatched_keys={len(entries.keys() ^ pairs['LLM'].keys())}"
            )
        for key, e in entries.items():
            inspect_entry(key, e, meta, count)
        seen: set[str] = set()
        for ai, arm in enumerate(ARMS):
            rows = arms[arm]["per_task"][b * k : b * k + k]
            same(
                {"arm": arm, "block_id": b, "rows": rows},
                part["units"][4 * b + ai],
                f"{d}.block[{b}].{arm}.snapshot",
            )
            registry: J = {}
            rpc_state: J = {}
            for i in range(k):
                inspect_row(
                    rows[i],
                    arm,
                    tasks[b * k + i],
                    meta,
                    b * k + i,
                    pairs,
                    entries,
                    seen,
                    rows[i - 1]["helper_registry_size_after"] if i else 0,
                    rpc_state,
                    sources[b * k + i],
                    registry,
                )
        if not (
            all(
                not pairs[kind]
                for kind in (
                    "PUBLIC_EVAL",
                    "HIDDEN",
                    "RPC_EVENT",
                    "ANOMALY_EVENT",
                    "order",
                )
            )
            and seen == entries.keys()
        ):
            raise ValueError(
                f"unused WAL: domain={d} block={b} public={len(pairs['PUBLIC_EVAL'])} hidden={len(pairs['HIDDEN'])} unmatched={len(seen ^ entries.keys())}"
            )
    totals = {}
    outcomes = {}
    for a, body in arms.items():
        rows = body["per_task"]
        if len(rows) != size:
            raise ValueError(
                f"per_task domain={d} arm={a} expected={size} actual={len(rows)}"
            )
        outcomes[a] = [int(r["hidden_eval"]["passed_all"]) for r in rows]
        logs = [rec for r in rows for rec in r["llm_call_ledger"]]
        fields = {
            "total_" + name: sum(t[source] for t in rows)
            for name, source in zip(TOTAL + MEAS, COST + MEAS)
        }
        totals[a] = [fields["total_" + s] for s in TOTAL]
        errors = Counter(x["kind"] for t in rows for x in t["anomaly_events"])
        fields.update({"total_" + s: errors[s] for s in ERRORS})
        for name in (
            "selected_public_timeout",
            "any_attempt_public_timeout",
            "hidden_timeout",
        ):
            fields["total_" + name + "s"] = sum(t[name] for t in rows)
        subset(
            body,
            dict(
                fields,
                mean_eval_acc=100 * sum(outcomes[a]) / size,
                total_live_calls=sum(x["cache_hit"] is False for x in logs),
                llm_call_ledger=logs,
            ),
        )
    budget_and_tle_ok = (
        all(x <= y for x, y in zip(totals["0110"], totals["0000"]))
        and arms["0110"]["total_hidden_timeouts"] * 10 < size
    )
    counts = {
        "total_" + s: sum(body["total_" + s] for body in arms.values())
        for s in EVENT_TOTALS
    }
    healthy = budget_and_tle_ok and not any(
        counts["total_" + s] for s in ("rpc_errors", *ERRORS)
    )
    subset(report, dict(counts, healthy=healthy))
    equal = (
        not any(a["total_unknown_assert_eval_runs"] for a in arms.values())
        and len({tuple(a["total_" + s] for s in REALIZED) for a in arms.values()}) == 1
    )
    same(
        report["exact_equal_realized_consumption_across_arms"],
        equal,
        "REALIZED_CONSUMPTION_MISMATCH",
    )
    comparisons = {}
    for a in set(ARMS) - {"0110"}:
        values = [p - q for p, q in zip(outcomes["0110"], outcomes[a])]
        blocksums = [sum(values[i : i + k]) for i in range(0, size, k)]
        groups = {}
        for task, x in zip(tasks, values):
            groups.setdefault(task["difficulty"], []).append(x)
        comparisons[a] = dict(
            blocks=blocksums,
            task_wins=values.count(1),
            task_ties=values.count(0),
            task_losses=values.count(-1),
            task_regressions=values.count(-1),
            delta_eval_acc_pt=sum(values) * 100 / size,
            strata={g: sum(v) * 100 / len(v) for g, v in groups.items()},
            **signflip(blocksums),
        )
    same(report["comparisons"], comparisons, "statistics")
    inspect_generations(out, d, h, ptr, part, order)
    x = comparisons["0000"]
    return (
        sum(x["blocks"]) > 0
        and x["exact_p_numerator"] * 100 < x["exact_p_denominator"]
        and all(y >= -10 for y in x["strata"].values())
        and sum(comparisons["0100"]["blocks"]) > 0,
        healthy
        and (pre["test_only"] or size == 100)
        and all(len(arms[a]["per_task"]) == size for a in ARMS)
        and report["m_best_v12_sha256"] == pre["m_best_v12_sha256"]
        and x["delta_eval_acc_pt"] >= -2,
        healthy,
    )


def audit(
    summary: Path,
    prereg: Path,
    expected: str,
    mock: bool,
    mock_tasks: Path | None = None,
) -> None:
    out = safe(summary).parent
    if not (safe(prereg) == out / PREREG and summary.name == SUMMARY):
        raise ValueError(f"packet.paths prereg={prereg} summary={summary}")
    result = checked(summary, expected)
    pre = read(prereg)
    subset(pre, dict(POLICY, test_only=mock))
    h = pre["prereg_hash"]
    calculated = digest({k: v for k, v in pre.items() if k != "prereg_hash"})
    if calculated != h:
        raise ValueError(f"prereg_hash stored={h} actual={calculated}")
    if mock:
        if out.is_relative_to(ROOT / "sandbox_outputs"):
            raise ValueError(
                f"mock.output_path actual={out} forbidden_root={ROOT / 'sandbox_outputs'}"
            )
        if blob_hash(out / "mock.gguf", mock=True) != pre["gguf_blob_sha256"]:
            raise ValueError("GGUF_BLOB_MISMATCH")
        if mock_tasks is None or safe(mock_tasks) != out / "mock_tasks.json":
            raise ValueError("MOCK_TASKS_REQUIRED")
        data = checked(mock_tasks, pre["mock_tasks_sha256"])
        same(layout(data), pre["layout"], "MOCK_TASK_LAYOUT")
        count = len
        if not (
            pre["past_ledger_audit"] == {"hits": 0}
            and pre["m_best_v12_sha256"] == sha("dummy")
        ):
            raise ValueError(
                f"mock.fixture past_ledger_audit.hits={pre['past_ledger_audit'].get('hits')} m_best_v12_sha256={pre['m_best_v12_sha256']}"
            )
    else:
        subset(pre, {"provenance": provenance(), "m_best_v12_sha256": ASSETS[BEST]})
        if blob_hash(GGUF) != pre["gguf_blob_sha256"]:
            raise ValueError("GGUF_BLOB_MISMATCH")
        count, info = tokenizer(GGUF)
        subset(pre, info)
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=20)
        try:
            conn.request(
                "POST",
                "/api/show",
                wire({"model": MODEL}),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"ollama.show expected=200 actual={response.status}")
            show = parse(response.read())
            if GGUF.name[7:] not in show["modelfile"]:
                raise ValueError(
                    f"ollama.modelfile expected_blob={GGUF.name} actual_modelfile_sha256={sha(show['modelfile'])}"
                )
            subset(
                pre,
                {
                    "modelfile_sha256": sha(show["modelfile"]),
                    "details": show["details"],
                    "parameters": show["parameters"],
                },
            )
        finally:
            conn.close()
        data, hist = datasets()
        subset(pre, {"layout": layout(data), "past_ledger_audit": hist})
    parity = []
    for raw in DUMMY:
        s = chat(raw)
        n = count(s)
        parity.append(
            {
                "rendered_prompt_sha256": sha(s),
                "pre_truncation_input_tokens": n,
                "prompt_eval_count": n,
            }
        )
    same(pre["tokenizer_parity_pregate"], parity, "parity")
    if set(result["reports"]) != set(SIZES):
        raise ValueError(
            f"summary.reports expected={sorted(SIZES)} actual={sorted(result['reports'])}"
        )
    tests = {
        d: inspect_domain(
            out, d, pre, checked(out / REPORT[d], result["reports"][d]), count, data[d]
        )
        for d in SIZES
    }
    g3, g4 = tests["domain_b"][0], tests["domain_c"][1]
    g2 = all(t[2] for t in tests.values())
    gates = {"G-V14-1": True, "G-V14-2": g2, "G-V14-3": g3, "G-V14-4": g4}
    subset(
        result,
        dict(
            POLICY,
            prereg_hash=h,
            m_best_v12_sha256=pre["m_best_v12_sha256"],
            gates=gates,
            m2_v14_confirmation_pass=g2 and g3 and g4,
            v14_status="V14_CONFIRMATION_PASS" if g2 and g3 and g4 else "V14_NOT_MET",
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--expected-summary-sha256", required=True)
    parser.add_argument("--skip-git-check", action="store_true")
    parser.add_argument("--mock-tokenizer-mode", action="store_true")
    parser.add_argument("--mock-tasks", type=Path)
    args = parser.parse_args(argv)
    if args.mock_tasks is not None and not args.mock_tokenizer_mode:
        print("REJECTED: mock tasks in production", file=sys.stderr)
        return 1
    try:
        if args.skip_git_check != args.mock_tokenizer_mode:
            raise ValueError(
                f"test flags must be paired: skip_git_check={args.skip_git_check} mock_tokenizer_mode={args.mock_tokenizer_mode}"
            )
        audit(
            args.summary,
            args.prereg,
            args.expected_summary_sha256,
            args.mock_tokenizer_mode,
            args.mock_tasks,
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ArithmeticError,
        OSError,
        subprocess.SubprocessError,
        ImportError,
        RuntimeError,
    ) as exc:
        tb = exc.__traceback__
        while tb and tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        location = f"{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}" if tb else "audit"
        print(f"REJECTED: {type(exc).__name__} {exc} [{location}]", file=sys.stderr)
        return 1
    print("MOCK_PACKET_ONLY" if args.mock_tokenizer_mode else "PACKET_INTEGRITY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
