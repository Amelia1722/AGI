"""Phase M2-v15 Stage 3 Confirmatory Runner (Multi-Arm Paired v2: `0000`, `bon_s55`, `mi_refl_s55`, `0010`).

Implements the preregistered Stage 3 v2 confirmatory protocol comparing:
- `0000`: Factor C OFF (greedy Reflexion, temp=0.0, no tree-search RPC)
- `bon_s55`: Stochastic Best-of-N control (independent restarts, temp=0.55)
- `mi_refl_s55`: Standard Multi-Island Reflexion control (2-island alternation, temp=0.55)
- `0010`: Factor C ON  (`m_best_v12.py` tree-search `select_next_action` RPC)

Protocol guarantees:
- Per-task fresh & arm-symmetric `ep_state` (dedicated `MetaGraphV11JobSession` per `(task_idx, arm)`).
- Common Random Numbers (CRN): `task_seed = seed_base + task_idx`,
  `step_seed = task_seed + llm_step * 100003` shared identically across all arms.
- Cyclic Latin square execution order: `arms[task_idx % K:] + arms[:task_idx % K]`.
- Symmetric LLM/public-eval budget cap (`budget_llm`), prompt sanitization, and identical early-stop rule.
- Stage 1 isolated hidden evaluator (`eval_v14_hidden_with_user_site`, `-I` + post-candidate user-site).
- SHA-256 preregistration manifest pinning (`prereg_manifest.json`, v2) & resumable `checkpoint.jsonl`.
- Exact two-sided McNemar test (`math.comb` / `math.gcd`) with Holm-Bonferroni correction & `b > c`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import tokenize
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from m2_hyper_rsi.domain_adapter import sanitize_snapshot
from m2_hyper_rsi.eval_v14_hidden_fix import eval_v14_hidden_with_user_site
from m2_hyper_rsi.m2_sandbox import MetaSandboxError
from m2_hyper_rsi.m2_v5_local_llm import VRAMCapExceededError, query_gpu_vram_mib
from m2_hyper_rsi.m2_v10_factorial_abi import (
    _extract_v10_code,
    audit_v10_first_order_ast,
    eval_v10_public,
)
from m2_hyper_rsi.m2_v11_factorial_abi import (
    META_GRAPH_V11_FAIR_BASELINE_CODE,
    MetaGraphV11JobSession,
    _greedy_best_idx_v11,
    audit_graph_v11_ast,
    build_fixed_v11_solve_prompt,
    canon_ast_code,
)

ROOT = Path(__file__).resolve().parents[1]
HIDDEN_EVAL_HELPER_PATH = ROOT / "m2_hyper_rsi/eval_v14_hidden_fix.py"

DEFAULT_STAGE3_V2_ARMS: tuple[str, ...] = ("0000", "bon_s55", "mi_refl_s55", "0010")
SUPPORTED_ARMS: tuple[str, ...] = ("0000", "bon_s55", "mi_refl_s55", "0010")
ARMS: tuple[str, ...] = DEFAULT_STAGE3_V2_ARMS
DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_NUM_CTX = 6144
DEFAULT_NUM_PREDICT = 3072
DEFAULT_NUM_GPU = 99
DEFAULT_VRAM_CAP_MIB = 5632
DEFAULT_BUDGET_LLM = 6
DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_N_TASKS = 250
DEFAULT_CANARY_N_TASKS = 2
DEFAULT_ALPHA = 0.01
DEFAULT_MAX_TRUNCATED_OUTPUT_RATE = 0.05
DEFAULT_SEED_BASE = 400000
DEFAULT_EXPLORE_TEMPERATURE = 0.55
DEFAULT_REPEAT_PENALTY: float | None = None
DEFAULT_REPEAT_LAST_N: int | None = None
DEFAULT_PRESENCE_PENALTY: float | None = None
DEFAULT_TOP_P: float | None = None
DEFAULT_TOP_K: int | None = None
DEFAULT_SYSTEM_PROMPT = (
    "Output ONLY concise, executable Python code inside a single ```python``` block "
    "(target <= 60 lines). "
    "Strictly forbid comments (#), docstrings, explanations, example hand-tracing, "
    "alternative restarts/rewrites inside the code, and repeated code blocks. "
    "Start directly with ```python and close ``` immediately after the solution."
)
DEFAULT_PROMPT_SUFFIX = (
    "\n\nStrict output constraint: write ONE concise Python solution (<= 60 lines) "
    "with ZERO `#` comments, ZERO example traces, and ZERO alternative rewrites. "
    "Close the ``` block immediately after the code."
)
DEFAULT_PUBLIC_TIMEOUT_SEC = 2.0
DEFAULT_HIDDEN_TIMEOUT_SEC = 4.0
DEFAULT_RPC_TIMEOUT_SEC = 4.0
DEFAULT_MAX_PROMPT_CHARS = 16000
MAX_PARENT_CODE_CHARS = 2400
MAX_TRACE_ASSERT_CHARS = 240
MAX_TRACE_ERROR_CHARS = 200
MIN_EXCLUDE_SOURCES_HYGIENE = 7
DEFAULT_STOP: tuple[str, ...] = (
    "\n```\n",
    "\n```\r\n",
    "\n``` ",
    "\n```\t",
    "<|im_end|>",
    "<|endoftext|>",
)
DEFAULT_CANARY_DATASET_PATH = ROOT / "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json"
DEFAULT_META_GRAPH_PATH = ROOT / "sandbox_outputs/m2_v12_evolve/m_best_v12.py"
DEFAULT_OUTPUT_DIR = ROOT / "sandbox_outputs/m2_v15_stage3_confirm"

PREREG_SCHEMA_VERSION = "m2_v15_stage3_prereg_v2"
ALTERNATING_ORDER_POLICY = "even:0000->0010,odd:0010->0000"
EP_STATE_ISOLATION_POLICY = "per_task_fresh_arm_symmetric"
HIDDEN_EVAL_MODE_POLICY = "stage1_dash_I_post_candidate_usersite"
CRN_STEP_STRIDE = 100003


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _append_checkpoint_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _parse_arms(arms: tuple[str, ...] | list[str] | str | None) -> tuple[str, ...]:
    """Parse and validate registered Stage 3 arms (2..4 arms, must include `0010`)."""
    if arms is None:
        return DEFAULT_STAGE3_V2_ARMS
    if isinstance(arms, str):
        items = [seg.strip() for seg in arms.split(",") if seg.strip()]
    else:
        items = [str(seg).strip() for seg in arms if str(seg).strip()]
    if len(items) < 2 or len(items) > 4:
        raise ValueError(f"Expected 2 to 4 arms, got {len(items)}: {items}")
    if len(set(items)) != len(items):
        raise ValueError(f"Duplicate arms are not allowed: {items}")
    unsupported = [a for a in items if a not in SUPPORTED_ARMS]
    if unsupported:
        raise ValueError(f"Unsupported arm(s): {unsupported}; supported={SUPPORTED_ARMS}")
    if "0010" not in items:
        raise ValueError(f"Target arm '0010' is required in arms: {items}")
    return tuple(items)


def _cyclic_arm_order(arms: tuple[str, ...], task_idx: int) -> tuple[str, ...]:
    """K-arm cyclic Latin square execution order (reduces to alternating order for K=2)."""
    k = len(arms)
    shift = int(task_idx) % k
    return tuple(arms[shift:]) + tuple(arms[:shift])


def _order_policy_label(arms: tuple[str, ...]) -> str:
    if tuple(arms) == ("0000", "0010"):
        return ALTERNATING_ORDER_POLICY
    return f"cyclic_latin_square:{','.join(arms)}"


def _verify_dataset_manifest_hygiene(
    dataset_path: Path,
    *,
    min_exclude_sources: int = MIN_EXCLUDE_SOURCES_HYGIENE,
) -> dict[str, Any]:
    """Fail-closed verification of sealed dataset manifest hygiene before confirm launch."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    candidates = sorted(dataset_path.parent.glob("manifest_*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No manifest_*.json found alongside sealed dataset: {dataset_path.parent}"
        )
    manifest_path = candidates[0]
    for cand in candidates:
        try:
            obj = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("dataset_file") == dataset_path.name:
                manifest_path = cand
                break
        except Exception:
            continue

    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Dataset manifest is not a JSON object: {manifest_path}")

    actual_sha = _sha256_file(dataset_path)
    recorded_sha = str(loaded.get("dataset_sha256") or "")
    if not recorded_sha or recorded_sha != actual_sha:
        raise ValueError(
            f"Dataset SHA-256 mismatch against {manifest_path}: "
            f"actual={actual_sha} manifest={recorded_sha}"
        )

    missing_excludes = loaded.get("missing_exclude_files")
    if not isinstance(missing_excludes, list) or len(missing_excludes) > 0:
        raise ValueError(
            f"Dataset manifest failed hygiene check ({manifest_path}): "
            f"missing_exclude_files={missing_excludes!r}"
        )

    checked_excludes = loaded.get("exclude_sources_checked")
    if not isinstance(checked_excludes, list) or len(checked_excludes) < int(min_exclude_sources):
        raise ValueError(
            f"Dataset manifest failed hygiene check ({manifest_path}): "
            f"exclude_sources_checked count={len(checked_excludes) if isinstance(checked_excludes, list) else 0} "
            f"< required {min_exclude_sources}"
        )

    if loaded.get("zero_overlap_verified") is not True:
        raise ValueError(
            f"Dataset manifest failed hygiene check ({manifest_path}): "
            f"zero_overlap_verified={loaded.get('zero_overlap_verified')!r} (must be True)"
        )

    return loaded


def _truncate_text(text: str, limit: int) -> str:
    s = str(text or "")
    if len(s) <= int(limit):
        return s
    marker = "...[truncated]"
    if int(limit) <= len(marker):
        return s[: int(limit)]
    return s[: int(limit) - len(marker)] + marker


def _extract_truncated_sample(
    *,
    task_id: str,
    arm: str,
    raw_resp: str,
    call_meta: dict[str, Any],
) -> dict[str, Any]:
    """Extract lightweight diagnostic metadata for a truncated LLM output."""
    text = str(raw_resp or "")
    lines = text.splitlines()
    total_lines = len(lines)
    comment_lines = sum(1 for ln in lines if ln.lstrip().startswith("#"))
    if total_lines > 0:
        stripped = [ln.strip() for ln in lines]
        dup_ratio = round(1.0 - (len(set(stripped)) / float(total_lines)), 4)
    else:
        dup_ratio = 0.0
    return {
        "task_id": str(task_id),
        "arm": str(arm),
        "eval_count": int(call_meta.get("eval_count") or 0),
        "prompt_eval_count": int(call_meta.get("prompt_eval_count") or 0),
        "done_reason": str(call_meta.get("done_reason") or ""),
        "total_lines": int(total_lines),
        "comment_lines": int(comment_lines),
        "dup_ratio": float(dup_ratio),
        "head_excerpt": text[:200],
        "tail_excerpt": text[-200:],
    }


def _strip_python_comments(code: str) -> str:
    """Deterministically strip Python `#` comments while preserving string literals."""
    text = str(code or "")
    if not text:
        return ""
    lines = text.splitlines()
    try:
        comment_spans: dict[int, list[tuple[int, int]]] = {}
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                srow, scol = tok.start
                erow, ecol = tok.end
                if srow == erow:
                    comment_spans.setdefault(srow, []).append((scol, ecol))
        cleaned_lines: list[str] = []
        for row_idx, line in enumerate(lines, start=1):
            spans = comment_spans.get(row_idx)
            if not spans:
                cleaned_lines.append(line)
                continue
            updated = line
            for scol, ecol in sorted(spans, key=lambda pair: pair[0], reverse=True):
                updated = updated[:scol] + updated[ecol:]
            if updated.strip() == "":
                continue
            cleaned_lines.append(updated.rstrip())
    except (tokenize.TokenError, IndentationError):
        cleaned_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]

    compressed: list[str] = []
    blank_buf: list[str] = []
    for ln in cleaned_lines:
        if ln.strip() == "":
            blank_buf.append("")
        else:
            if len(blank_buf) >= 3:
                compressed.append("")
            else:
                compressed.extend(blank_buf)
            blank_buf.clear()
            compressed.append(ln)
    if blank_buf:
        if len(blank_buf) >= 3:
            compressed.append("")
        else:
            compressed.extend(blank_buf)
    return "\n".join(compressed)


def _sanitize_parent_for_prompt(parent: dict[str, Any] | None) -> dict[str, Any] | None:
    """Arm-symmetric, immutable sanitization of parent code/traces right before prompt rendering."""
    if parent is None:
        return None
    sanitized = dict(parent)
    if "code" in sanitized:
        stripped_code = _strip_python_comments(str(sanitized.get("code") or ""))
        sanitized["code"] = _truncate_text(stripped_code, MAX_PARENT_CODE_CHARS)
    if "error" in sanitized and sanitized["error"]:
        sanitized["error"] = _truncate_text(str(sanitized.get("error") or ""), MAX_TRACE_ERROR_CHARS)
    raw_traces = parent.get("traces")
    if isinstance(raw_traces, list):
        clean_traces: list[dict[str, Any]] = []
        for tr in raw_traces:
            if not isinstance(tr, dict):
                continue
            tr_copy = dict(tr)
            if "assert_src" in tr_copy:
                tr_copy["assert_src"] = _truncate_text(
                    str(tr_copy.get("assert_src") or ""), MAX_TRACE_ASSERT_CHARS
                )
            if "error_msg" in tr_copy:
                tr_copy["error_msg"] = _truncate_text(
                    str(tr_copy.get("error_msg") or ""), MAX_TRACE_ERROR_CHARS
                )
            clean_traces.append(tr_copy)
        sanitized["traces"] = clean_traces
    return sanitized


def _select_control_action(
    arm: str,
    archive: list[dict[str, Any]],
    llm_step: int,
    budget_llm: int,
) -> tuple[int | None, bool]:
    """Deterministic control-arm action selector for `llm_step > 0` (non-`0010` arms)."""
    _ = budget_llm
    if arm == "0000":
        return _greedy_best_idx_v11(archive), False
    if arm == "bon_s55":
        return None, True
    if arm == "mi_refl_s55":
        if int(llm_step) <= 1 or len(archive) < 2:
            return None, True
        island = int(llm_step) % 2
        island_indices = [i for i in range(len(archive)) if (i % 2) == island]
        if not island_indices:
            return _greedy_best_idx_v11(archive), True
        best_i = max(
            island_indices,
            key=lambda i: (
                float(archive[i].get("public_pass_rate", 0.0)),
                -int(archive[i].get("crashes", 0)),
                -int(archive[i].get("attempt_idx", i)),
            ),
        )
        return best_i, True
    raise ValueError(f"Unsupported control arm for _select_control_action: {arm}")


def _guard_non_sealed_for_canary(path: Path) -> None:
    low = str(path).lower()
    if "sealed" in low or "leetcode_test_mh" in low or "mbppplus" in low:
        raise PermissionError(
            f"Canary mode is strictly restricted to non-sealed datasets; refused: {path}"
        )


def _load_meta_graph_code(meta_graph_path: Path) -> tuple[str, str]:
    if meta_graph_path.exists():
        code = meta_graph_path.read_text(encoding="utf-8")
        ok, errs = audit_graph_v11_ast(code)
        if not ok:
            raise ValueError(f"meta_graph AST audit failed ({meta_graph_path}): {errs}")
        return code, _sha256_file(meta_graph_path)
    return META_GRAPH_V11_FAIR_BASELINE_CODE, _sha256_text(META_GRAPH_V11_FAIR_BASELINE_CODE)


def _load_dataset_tasks(dataset_path: Path, n_tasks: int) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if int(n_tasks) <= 0:
        raise ValueError("n_tasks must be > 0")
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        all_tasks = raw
    elif isinstance(raw, dict) and isinstance(raw.get("tasks"), list):
        all_tasks = raw["tasks"]
    else:
        raise ValueError(f"Unsupported dataset JSON structure in {dataset_path}")
    if len(all_tasks) < int(n_tasks):
        raise ValueError(
            f"Requested n_tasks={n_tasks} exceeds dataset size={len(all_tasks)} ({dataset_path})"
        )
    return list(all_tasks[: int(n_tasks)])


def build_prereg_manifest(
    *,
    task_ids: list[str],
    dataset_path: Path,
    dataset_sha256: str,
    meta_graph_path: Path,
    meta_graph_sha256: str,
    run_mode: str,
    n_tasks: int,
    arms: tuple[str, ...] | list[str] = DEFAULT_STAGE3_V2_ARMS,
    alpha: float = DEFAULT_ALPHA,
    max_truncated_output_rate: float = DEFAULT_MAX_TRUNCATED_OUTPUT_RATE,
    model: str = DEFAULT_MODEL,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    num_gpu: int | None = DEFAULT_NUM_GPU,
    vram_cap_mib: int = DEFAULT_VRAM_CAP_MIB,
    vram_cap_override: bool = False,
    vram_override_reason: str = "",
    budget_llm: int = DEFAULT_BUDGET_LLM,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    stop: tuple[str, ...] | list[str] = DEFAULT_STOP,
    think: bool = False,
    repeat_penalty: float | None = DEFAULT_REPEAT_PENALTY,
    repeat_last_n: int | None = DEFAULT_REPEAT_LAST_N,
    presence_penalty: float | None = DEFAULT_PRESENCE_PENALTY,
    top_p: float | None = DEFAULT_TOP_P,
    top_k: int | None = DEFAULT_TOP_K,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
    seed_base: int = DEFAULT_SEED_BASE,
    runner_path: Path | None = None,
    hidden_eval_helper_path: Path | None = None,
) -> dict[str, Any]:
    """Build SHA-256 pinned preregistration manifest for Stage 3 v2."""
    if run_mode not in ("confirm", "canary", "dry_run"):
        raise ValueError(f"Invalid run_mode: {run_mode}")
    max_trunc_out_rate = float(max_truncated_output_rate)
    if not math.isfinite(max_trunc_out_rate) or not (0.0 <= max_trunc_out_rate <= 1.0):
        raise ValueError(
            f"max_truncated_output_rate must be finite and in [0.0, 1.0], got {max_truncated_output_rate!r}"
        )
    parsed_arms = _parse_arms(arms)
    primary_controls = [a for a in parsed_arms if a != "0010"]
    order_policy = _order_policy_label(parsed_arms)
    r_path = runner_path if runner_path is not None else Path(__file__).resolve()
    h_path = hidden_eval_helper_path if hidden_eval_helper_path is not None else HIDDEN_EVAL_HELPER_PATH

    task_ids_list = [str(tid) for tid in task_ids]
    core: dict[str, Any] = {
        "schema_version": PREREG_SCHEMA_VERSION,
        "run_mode": str(run_mode),
        "dataset_path": str(dataset_path),
        "dataset_sha256": str(dataset_sha256),
        "task_ids_sha256": _sha256_text(_canonical_json(task_ids_list)),
        "meta_graph_path": str(meta_graph_path),
        "meta_graph_sha256": str(meta_graph_sha256),
        "runner_sha256": _sha256_file(r_path),
        "hidden_eval_helper_sha256": _sha256_file(h_path),
        "protocol": {
            "arms": list(parsed_arms),
            "primary_controls": primary_controls,
            "secondary_controls": [],
            "multiple_testing_method": "holm_bonferroni",
            "order_policy": order_policy,
            "n_tasks": int(n_tasks),
            "alpha": float(alpha),
            "max_truncated_output_rate": max_trunc_out_rate,
            "direction": "b > c",
            "model": str(model),
            "num_ctx": int(num_ctx),
            "num_predict": int(num_predict),
            "num_gpu": int(num_gpu) if num_gpu is not None else None,
            "vram_cap_mib": int(vram_cap_mib),
            "vram_cap_override": bool(vram_cap_override),
            "vram_override_reason": str(vram_override_reason or "").strip(),
            "budget_llm": int(budget_llm),
            "timeout_sec": float(timeout_sec),
            "stop": list(stop),
            "think": bool(think),
            "repeat_penalty": float(repeat_penalty) if repeat_penalty is not None else None,
            "repeat_last_n": int(repeat_last_n) if repeat_last_n is not None else None,
            "presence_penalty": float(presence_penalty) if presence_penalty is not None else None,
            "top_p": float(top_p) if top_p is not None else None,
            "top_k": int(top_k) if top_k is not None else None,
            "system_prompt": str(system_prompt or ""),
            "prompt_suffix": str(prompt_suffix or ""),
            "max_parent_code_chars": int(MAX_PARENT_CODE_CHARS),
            "seed_base": int(seed_base),
            "alternating_order": order_policy,
            "ep_state_isolation": EP_STATE_ISOLATION_POLICY,
            "hidden_eval_mode": HIDDEN_EVAL_MODE_POLICY,
        },
    }
    prereg_sha256 = _sha256_text(_canonical_json(core))
    manifest = dict(core)
    manifest["prereg_sha256"] = prereg_sha256
    return manifest


def verify_prereg_manifest(manifest_path: Path, expected_manifest: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed verification of a saved preregistration manifest against expected manifest."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Preregistration manifest not found: {manifest_path}")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Preregistration manifest is not a JSON object: {manifest_path}")

    saved_hash = str(loaded.get("prereg_sha256") or "")
    loaded_core = {k: v for k, v in loaded.items() if k != "prereg_sha256"}
    recomputed_loaded = _sha256_text(_canonical_json(loaded_core))
    if not saved_hash or saved_hash != recomputed_loaded:
        raise ValueError(
            f"Preregistration manifest internal hash mismatch ({manifest_path}): "
            f"saved={saved_hash} recomputed={recomputed_loaded}"
        )

    expected_hash = str(expected_manifest.get("prereg_sha256") or "")
    if saved_hash != expected_hash:
        diffs: list[str] = []
        for key in (
            "run_mode",
            "dataset_sha256",
            "task_ids_sha256",
            "meta_graph_sha256",
            "runner_sha256",
            "hidden_eval_helper_sha256",
        ):
            if loaded.get(key) != expected_manifest.get(key):
                diffs.append(f"{key}: saved={loaded.get(key)!r} expected={expected_manifest.get(key)!r}")
        lp = loaded.get("protocol") if isinstance(loaded.get("protocol"), dict) else {}
        ep = expected_manifest.get("protocol") if isinstance(expected_manifest.get("protocol"), dict) else {}
        for pkey in sorted(set(lp.keys()) | set(ep.keys())):
            if lp.get(pkey) != ep.get(pkey):
                diffs.append(f"protocol.{pkey}: saved={lp.get(pkey)!r} expected={ep.get(pkey)!r}")
        detail = "; ".join(diffs) if diffs else f"saved={saved_hash} expected={expected_hash}"
        raise ValueError(f"Preregistration manifest mismatch ({manifest_path}): {detail}")
    return loaded


class Stage3OllamaClient:
    """VRAM-guarded Ollama HTTP client for Stage 3 with strict HTTP & truncation tracking."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        temperature: float = 0.0,
        num_predict: int = DEFAULT_NUM_PREDICT,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_gpu: int | None = DEFAULT_NUM_GPU,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        vram_cap_mib: int = DEFAULT_VRAM_CAP_MIB,
        think: bool = False,
        keep_alive: str = "15m",
        stop: tuple[str, ...] | list[str] = DEFAULT_STOP,
        repeat_penalty: float | None = DEFAULT_REPEAT_PENALTY,
        repeat_last_n: int | None = DEFAULT_REPEAT_LAST_N,
        presence_penalty: float | None = DEFAULT_PRESENCE_PENALTY,
        top_p: float | None = DEFAULT_TOP_P,
        top_k: int | None = DEFAULT_TOP_K,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    ) -> None:
        self.model = str(model)
        self.endpoint = str(endpoint)
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.num_gpu = int(num_gpu) if num_gpu is not None else None
        self.timeout_sec = float(timeout_sec)
        self.vram_cap_mib = int(vram_cap_mib)
        self.think = bool(think)
        self.keep_alive = str(keep_alive)
        self.stop = list(stop)
        self.repeat_penalty = float(repeat_penalty) if repeat_penalty is not None else None
        self.repeat_last_n = int(repeat_last_n) if repeat_last_n is not None else None
        self.presence_penalty = float(presence_penalty) if presence_penalty is not None else None
        self.top_p = float(top_p) if top_p is not None else None
        self.top_k = int(top_k) if top_k is not None else None
        self.system_prompt = str(system_prompt or "")
        self.max_prompt_chars = int(max_prompt_chars)
        self.peak_vram_mib = 0
        self.total_calls = 0
        self.http_errors = 0
        self.truncation_errors = 0
        self.truncated_input_errors = 0
        self.truncated_output_errors = 0
        self.max_prompt_eval_count = 0
        self.max_eval_count = 0

    def _check_vram(self, phase: str) -> None:
        used = query_gpu_vram_mib()
        if used is not None:
            if used > self.peak_vram_mib:
                self.peak_vram_mib = used
            if used > self.vram_cap_mib:
                raise VRAMCapExceededError(
                    f"GPU VRAM cap exceeded ({phase}): {used} MiB > {self.vram_cap_mib} MiB"
                )

    def preflight_check(self) -> dict[str, Any]:
        """Run a minimal warmup inference (num_predict=8) and enforce VRAM cap before main loop."""
        self._check_vram("preflight_pre")
        options: dict[str, Any] = {
            "temperature": 0.0,
            "num_predict": 8,
            "num_ctx": self.num_ctx,
            "seed": 1,
        }
        if self.num_gpu is not None:
            options["num_gpu"] = int(self.num_gpu)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": "def f():\n    return 1\n",
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                if not isinstance(parsed, dict) or parsed.get("error"):
                    raise RuntimeError(f"Ollama preflight error: {parsed}")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama preflight failed: {type(exc).__name__}:{exc}") from exc
        self._check_vram("preflight_post")
        return {
            "ok": True,
            "peak_vram_mib": int(self.peak_vram_mib),
            "vram_cap_mib": int(self.vram_cap_mib),
        }

    def generate(
        self,
        prompt: str,
        step_idx: int,
        seed: int,
        *,
        temperature_override: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        _ = step_idx
        self._check_vram("pre_call")
        clean_prompt = str(prompt).encode("utf-8", errors="ignore").decode("utf-8")
        truncated_input = len(clean_prompt) > self.max_prompt_chars
        if truncated_input:
            clean_prompt = clean_prompt[: self.max_prompt_chars]

        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        options: dict[str, Any] = {
            "temperature": eff_temp,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "seed": int(seed),
            "stop": list(self.stop),
        }
        if self.repeat_penalty is not None:
            options["repeat_penalty"] = self.repeat_penalty
        if self.repeat_last_n is not None:
            options["repeat_last_n"] = self.repeat_last_n
        if self.presence_penalty is not None:
            options["presence_penalty"] = self.presence_penalty
        if self.top_p is not None:
            options["top_p"] = self.top_p
        if self.top_k is not None:
            options["top_k"] = self.top_k
        if self.num_gpu is not None:
            options["num_gpu"] = int(self.num_gpu)

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": clean_prompt,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        if self.system_prompt:
            payload["system"] = self.system_prompt
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        http_err = ""
        body: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                if isinstance(parsed, dict):
                    body = parsed
                else:
                    self.http_errors += 1
                    http_err = "InvalidJSONBody:non_dict"
                    body = {"response": f"# http_error:{http_err}"}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            self.http_errors += 1
            http_err = f"{type(exc).__name__}:{str(exc)[:140]}"
            body = {"response": f"# http_error:{http_err}"}

        if not http_err and "error" in body and body.get("error"):
            self.http_errors += 1
            http_err = f"OllamaError:{str(body.get('error'))[:140]}"

        self.total_calls += 1
        self._check_vram("post_call")

        prompt_eval_count = body.get("prompt_eval_count")
        eval_count_val = int(body.get("eval_count") or 0)
        prompt_eval_val = int(prompt_eval_count) if isinstance(prompt_eval_count, int) else 0
        if prompt_eval_val > self.max_prompt_eval_count:
            self.max_prompt_eval_count = prompt_eval_val
        if eval_count_val > self.max_eval_count:
            self.max_eval_count = eval_count_val
        if isinstance(prompt_eval_count, int) and prompt_eval_count >= self.num_ctx:
            truncated_input = True
        done_reason = str(body.get("done_reason") or "")
        truncated_output = done_reason == "length"
        if truncated_input:
            self.truncated_input_errors += 1
        if truncated_output:
            self.truncated_output_errors += 1
        if truncated_input or truncated_output:
            self.truncation_errors += 1

        text = str(body.get("response") or "")
        if done_reason == "stop" and text.count("```") == 1:
            text = text.rstrip() + "\n```"
        thinking_chars = len(str(body.get("thinking") or ""))
        meta = {
            "http_error": http_err,
            "truncated_input": truncated_input,
            "truncated_output": truncated_output,
            "eval_count": eval_count_val,
            "prompt_eval_count": prompt_eval_val,
            "done_reason": done_reason,
            "thinking_chars": thinking_chars,
            "response_chars": len(text),
            "has_think_tag": "<think>" in text,
        }
        return text, meta


class DryRunMockProposer:
    """Deterministic offline mock proposer for `--dry-run` Stage 3 verification."""

    def __init__(self, *, vram_cap_mib: int = DEFAULT_VRAM_CAP_MIB) -> None:
        self.vram_cap_mib = int(vram_cap_mib)
        self.peak_vram_mib = 0
        self.total_calls = 0
        self.http_errors = 0
        self.truncation_errors = 0
        self.truncated_input_errors = 0
        self.truncated_output_errors = 0
        self.max_prompt_eval_count = 0
        self.max_eval_count = 0

    def preflight_check(self) -> dict[str, Any]:
        return {
            "ok": True,
            "peak_vram_mib": int(self.peak_vram_mib),
            "vram_cap_mib": int(self.vram_cap_mib),
        }

    @staticmethod
    def _parse_entry_signature(prompt: str) -> tuple[bool, str, list[str]]:
        m_cls = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(self(?:,\s*([^)]*))?\)", prompt)
        if m_cls:
            method = m_cls.group(1)
            raw = m_cls.group(2) or ""
            params = [
                seg.split(":")[0].split("=")[0].strip().lstrip("*")
                for seg in raw.split(",")
                if seg.strip()
            ]
            params = [p for p in params if p and p != "self"]
            return True, method, (params or ["nums"])
        m_fn = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", prompt)
        if m_fn:
            fname = m_fn.group(1)
            raw = m_fn.group(2) or ""
            params = [
                seg.split(":")[0].split("=")[0].strip().lstrip("*")
                for seg in raw.split(",")
                if seg.strip()
            ]
            return False, fname, (params or ["x"])
        return True, "solve", ["nums"]

    def generate(
        self,
        prompt: str,
        step_idx: int,
        seed: int,
        *,
        temperature_override: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        self.total_calls += 1
        is_class, name, params = self._parse_entry_signature(prompt)
        sig = ", ".join(params)
        p0 = params[0]
        explore_flag = 1 if (temperature_override is not None and temperature_override > 0.0) else 0
        val_expr = f"{p0} if isinstance({p0}, int) else {step_idx + explore_flag + (seed % 3)}"
        if is_class:
            code = (
                "class Solution:\n"
                f"    def {name}(self, {sig}):\n"
                f"        ans = {val_expr}\n"
                "        return ans\n"
            )
        else:
            code = (
                f"def {name}({sig}):\n"
                f"    ans = {val_expr}\n"
                "    return ans\n"
            )
        resp_text = f"```python\n{code}```\n"
        return resp_text, {
            "http_error": "",
            "truncated_input": False,
            "truncated_output": False,
            "eval_count": 32,
            "prompt_eval_count": 64,
            "done_reason": "stop",
            "thinking_chars": 0,
            "response_chars": len(resp_text),
            "has_think_tag": False,
        }


def _dry_run_eval_public(code: str, task: dict[str, Any], step_idx: int) -> dict[str, Any]:
    ep = str(task["entry_point"])
    method = str(task.get("method_name") or ep)
    ok_ast, ast_err, ast_stats = audit_v10_first_order_ast(code, ep, method)
    n_pub = max(1, len(list(task.get("public_asserts") or [])))
    if not ok_ast:
        return {
            "ast_ok": False,
            "ast_stats": ast_stats,
            "passed": 0,
            "total": n_pub,
            "pass_rate": 0.0,
            "crashes": 1,
            "timeout": False,
            "error": str(ast_err),
            "traces": [{"ok": False, "assert_src": "", "error_type": "ASTReject", "error_msg": str(ast_err)}],
        }
    try:
        ns: dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        return {
            "ast_ok": True,
            "ast_stats": ast_stats,
            "passed": 0,
            "total": n_pub,
            "pass_rate": 0.0,
            "crashes": 1,
            "timeout": False,
            "error": f"exec:{type(exc).__name__}:{exc}",
            "traces": [{"ok": False, "assert_src": "", "error_type": type(exc).__name__, "error_msg": str(exc)}],
        }

    passed_all = step_idx >= 1
    passed = n_pub if passed_all else 0
    traces = [
        {
            "ok": passed_all,
            "assert_src": a,
            "error_type": "" if passed_all else "AssertionError",
            "error_msg": "" if passed_all else "dry_run_step0_fail",
        }
        for a in list(task.get("public_asserts") or [])
    ]
    return {
        "ast_ok": True,
        "ast_stats": ast_stats,
        "passed": passed,
        "total": n_pub,
        "pass_rate": 100.0 if passed_all else 0.0,
        "crashes": 0,
        "timeout": False,
        "error": "",
        "traces": traces,
    }


def _dry_run_eval_hidden(passed_public: bool) -> dict[str, Any]:
    return {
        "passed_all": bool(passed_public),
        "error": "" if passed_public else "dry_run_hidden_fail",
        "timeout": False,
    }


def _run_single_task_arm(
    *,
    task: dict[str, Any],
    task_idx: int,
    arm: str,
    meta_code: str,
    proposer: Stage3OllamaClient | DryRunMockProposer,
    budget_llm: int,
    seed_base: int,
    explore_temperature: float,
    rpc_timeout_sec: float,
    public_timeout_sec: float,
    hidden_timeout_sec: float,
    dry_run: bool,
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
) -> dict[str, Any]:
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm: {arm}")
    factor_c = arm == "0010"
    task_seed = int(seed_base) + int(task_idx)
    tid = str(task["task_id"])
    ep = str(task["entry_point"])
    method_name = str(task.get("method_name") or ep)
    pub_asserts = list(task.get("public_asserts") or [])
    task_view = {
        "entry_point": ep,
        "method_name": method_name,
        "public_asserts": pub_asserts,
        "n_public": len(pub_asserts),
        "available_helpers": [],
    }
    meta_cfg = {
        "budget_llm": int(budget_llm),
        "budget_eval": int(budget_llm),
        "n_tasks": 1,
        "factor_a": False,
        "factor_b": False,
        "factor_c": bool(factor_c),
        "factor_d": False,
    }

    rpc_calls = 0
    rpc_errors = 0
    http_errors_task = 0
    trunc_errors_task = 0
    trunc_input_errors_task = 0
    trunc_output_errors_task = 0
    max_prompt_eval_task = 0
    max_eval_task = 0
    max_thinking_chars_task = 0
    thinking_leak_calls_task = 0
    truncated_samples: list[dict[str, Any]] = []
    step_seeds: list[int] = []
    archive: list[dict[str, Any]] = []
    init_episode_called = False

    sess = MetaGraphV11JobSession(meta_code)
    try:
        sess.start()
        rpc_calls += 1
        r_init = sess.rpc("init_episode", {"meta_cfg": meta_cfg}, timeout_sec=rpc_timeout_sec)
        if not r_init.get("ok") or not isinstance(r_init.get("result"), dict):
            raise MetaSandboxError(f"init_episode failed for task_idx={task_idx} arm={arm}: {r_init}")
        init_episode_called = True
        ep_state = sanitize_snapshot(r_init["result"], path="ep_state")

        for llm_step in range(int(budget_llm)):
            parent_idx: int | None = None
            explore = False
            if llm_step > 0:
                if factor_c:
                    rpc_calls += 1
                    r_act = sess.rpc(
                        "select_next_action",
                        {
                            "state": ep_state,
                            "task_view": task_view,
                            "archive": archive,
                            "gen_tests": [],
                            "llm_step": llm_step,
                            "budget_llm": int(budget_llm),
                        },
                        timeout_sec=rpc_timeout_sec,
                    )
                    if r_act.get("ok") and isinstance(r_act.get("result"), dict):
                        if isinstance(r_act["result"].get("state"), dict):
                            ep_state = sanitize_snapshot(r_act["result"]["state"], path="ep_state")
                        if str(r_act["result"].get("action", "solve")) == "stop":
                            break
                        p_raw = r_act["result"].get("parent_idx")
                        parent_idx = (
                            p_raw if (isinstance(p_raw, int) and 0 <= p_raw < len(archive)) else None
                        )
                        explore = bool(r_act["result"].get("explore", False))
                    else:
                        rpc_errors += 1
                        parent_idx = _greedy_best_idx_v11(archive)
                        explore = False
                else:
                    parent_idx, explore = _select_control_action(
                        arm, archive, llm_step, int(budget_llm)
                    )

            parent = archive[parent_idx] if parent_idx is not None else None
            sanitized_parent = _sanitize_parent_for_prompt(parent)
            prompt = build_fixed_v11_solve_prompt(task, sanitized_parent, [])
            if prompt_suffix:
                prompt = f"{prompt}{prompt_suffix}"
            step_seed = task_seed + llm_step * CRN_STEP_STRIDE
            step_seeds.append(step_seed)
            temp_override = explore_temperature if (explore or (llm_step > 0 and parent is None)) else None

            raw_resp, call_meta = proposer.generate(
                prompt,
                llm_step,
                step_seed,
                temperature_override=temp_override,
            )
            if call_meta.get("http_error"):
                http_errors_task += 1
            t_in = bool(call_meta.get("truncated_input"))
            t_out = bool(call_meta.get("truncated_output"))
            if t_in:
                trunc_input_errors_task += 1
            if t_out:
                trunc_output_errors_task += 1
                truncated_samples.append(
                    _extract_truncated_sample(
                        task_id=tid,
                        arm=arm,
                        raw_resp=raw_resp,
                        call_meta=call_meta,
                    )
                )
            if t_in or t_out:
                trunc_errors_task += 1
            max_prompt_eval_task = max(max_prompt_eval_task, int(call_meta.get("prompt_eval_count") or 0))
            max_eval_task = max(max_eval_task, int(call_meta.get("eval_count") or 0))
            thinking_chars = int(call_meta.get("thinking_chars") or 0)
            has_think_tag = bool(call_meta.get("has_think_tag"))
            if thinking_chars > max_thinking_chars_task:
                max_thinking_chars_task = thinking_chars
            if thinking_chars > 0 or has_think_tag:
                thinking_leak_calls_task += 1

            cand_code = _extract_v10_code(raw_resp)
            if dry_run:
                ev = _dry_run_eval_public(cand_code, task, llm_step)
            else:
                ev = eval_v10_public(cand_code, task, "", timeout_sec=public_timeout_sec)

            c_ast = canon_ast_code(cand_code) if ev["ast_ok"] else ""
            archive.append(
                {
                    "attempt_idx": llm_step,
                    "source": f"llm_step_{llm_step}",
                    "code": cand_code,
                    "code_sha12": _sha256_text(cand_code)[:12],
                    "canon_sha12": _sha256_text(c_ast)[:12] if c_ast else "",
                    "ast_ok": bool(ev["ast_ok"]),
                    "ast_stats": dict(ev["ast_stats"]),
                    "public_passed": int(ev["passed"]),
                    "public_total": int(ev["total"]),
                    "public_pass_rate": float(ev["pass_rate"]),
                    "crashes": int(ev["crashes"]),
                    "timeout": bool(ev["timeout"]),
                    "error": str(ev["error"]),
                    "traces": list(ev["traces"]),
                    "gen_test_results": None,
                }
            )
            if ev["ast_ok"] and ev["total"] > 0 and ev["passed"] == ev["total"]:
                break

        rpc_calls += 1
        r_fin = sess.rpc(
            "on_task_finished",
            {"state": ep_state, "task_view": task_view, "archive": archive, "diff_matrix": None},
            timeout_sec=rpc_timeout_sec,
        )
        sel_idx = _greedy_best_idx_v11(archive) if archive else 0
        if r_fin.get("ok") and isinstance(r_fin.get("result"), dict):
            if isinstance(r_fin["result"].get("state"), dict):
                ep_state = sanitize_snapshot(r_fin["result"]["state"], path="ep_state")
            si = r_fin["result"].get("selected_idx")
            if isinstance(si, int) and 0 <= si < len(archive):
                sel_idx = si
        else:
            rpc_errors += 1
    finally:
        sess.close()

    chosen_entry = archive[sel_idx] if archive else None
    passed_public = bool(
        chosen_entry is not None
        and chosen_entry.get("ast_ok")
        and chosen_entry.get("public_total", 0) > 0
        and chosen_entry.get("public_passed") == chosen_entry.get("public_total")
    )
    selected_code = str(chosen_entry["code"]) if chosen_entry is not None else ""

    if dry_run:
        hid = _dry_run_eval_hidden(passed_public)
    else:
        hid = eval_v14_hidden_with_user_site(
            selected_code,
            task,
            "",
            timeout_sec=hidden_timeout_sec,
        )

    hidden_error = str(hid.get("error") or "")
    module_not_found_error = "ModuleNotFoundError" in hidden_error

    row: dict[str, Any] = {
        "task_idx": int(task_idx),
        "task_id": tid,
        "arm": arm,
        "task_seed": task_seed,
        "step_seeds": step_seeds,
        "ep_state_fresh": True,
        "init_episode_called": bool(init_episode_called),
        "budget_cap": int(budget_llm),
        "llm_calls_used": len(step_seeds),
        "public_evals_used": len(archive),
        "rpc_calls": int(rpc_calls),
        "rpc_errors": int(rpc_errors),
        "http_errors": int(http_errors_task),
        "truncation_errors": int(trunc_errors_task),
        "truncated_input_errors": int(trunc_input_errors_task),
        "truncated_output_errors": int(trunc_output_errors_task),
        "max_prompt_eval_count": int(max_prompt_eval_task),
        "max_eval_count": int(max_eval_task),
        "max_thinking_chars": int(max_thinking_chars_task),
        "thinking_leak_calls": int(thinking_leak_calls_task),
        "passed_public": bool(passed_public),
        "passed_hidden": bool(hid.get("passed_all")),
        "hidden_error": hidden_error,
        "hidden_timeout": bool(hid.get("timeout")),
        "module_not_found_error": bool(module_not_found_error),
        "selected_idx": int(sel_idx),
        "selected_code_sha12": _sha256_text(selected_code)[:12] if selected_code else "",
    }
    if truncated_samples:
        row["truncated_samples"] = truncated_samples
    return row


def compute_exact_mcnemar(
    paired_outcomes: list[tuple[bool, bool]],
    *,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar test using integer combinatorics (math.comb / math.gcd)."""
    a = 0
    b = 0
    c = 0
    d = 0
    for p0, p1 in paired_outcomes:
        b0 = bool(p0)
        b1 = bool(p1)
        if b0 and b1:
            a += 1
        elif (not b0) and b1:
            b += 1
        elif b0 and (not b1):
            c += 1
        else:
            d += 1

    n_disc = b + c
    if n_disc == 0:
        exact_p = 1.0
        exact_p_fraction = "1/1"
    else:
        k_max = min(b, c)
        tail_num = 2 * sum(math.comb(n_disc, k) for k in range(0, k_max + 1))
        denom = 1 << n_disc
        if tail_num >= denom:
            num, den = 1, 1
        else:
            g = math.gcd(tail_num, denom)
            num, den = tail_num // g, denom // g
        exact_p = num / den
        exact_p_fraction = f"{num}/{den}"

    direction_b_gt_c = b > c
    significant = bool(exact_p < float(alpha) and direction_b_gt_c)
    return {
        "n_pairs": len(paired_outcomes),
        "a_both_pass": a,
        "b_0010_only": b,
        "c_0000_only": c,
        "d_both_fail": d,
        "n_discordant": n_disc,
        "exact_p": float(exact_p),
        "exact_p_fraction": exact_p_fraction,
        "alpha": float(alpha),
        "direction_b_gt_c": direction_b_gt_c,
        "significant": significant,
    }


def compute_pairwise_mcnemar_holm(
    completed_records: list[dict[str, Any]],
    *,
    target_arm: str = "0010",
    control_arms: tuple[str, ...] | list[str] | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar per control arm with Holm-Bonferroni step-down correction."""
    if control_arms is None:
        inferred: list[str] = []
        if completed_records:
            first_arms = completed_records[0].get("arms") or {}
            inferred = [a for a in first_arms.keys() if a != target_arm]
        controls = tuple(inferred)
    else:
        controls = tuple(str(a) for a in control_arms if str(a) != target_arm)

    if not controls:
        raise ValueError("At least one control arm is required for pairwise McNemar.")

    raw_results: dict[str, dict[str, Any]] = {}
    for ctrl in controls:
        pairs = [
            (
                bool(r["arms"][ctrl]["passed_hidden"]),
                bool(r["arms"][target_arm]["passed_hidden"]),
            )
            for r in completed_records
        ]
        mc = compute_exact_mcnemar(pairs, alpha=alpha)
        raw_results[ctrl] = {
            "control_arm": ctrl,
            "target_arm": target_arm,
            "n_pairs": mc["n_pairs"],
            "a_both_pass": mc["a_both_pass"],
            "b_target_only": mc["b_0010_only"],
            "c_control_only": mc["c_0000_only"],
            "d_both_fail": mc["d_both_fail"],
            "n_discordant": mc["n_discordant"],
            "exact_p": mc["exact_p"],
            "exact_p_fraction": mc["exact_p_fraction"],
            "direction_target_gt_control": mc["direction_b_gt_c"],
            "raw_significant": mc["significant"],
        }

    # Holm-Bonferroni step-down procedure across all m control comparisons.
    m = len(controls)
    ordered = sorted(controls, key=lambda c: (raw_results[c]["exact_p"], c))
    prev_adj_p = 0.0
    chain_active = True
    for rank_idx, ctrl in enumerate(ordered):
        mult = m - rank_idx
        raw_p = float(raw_results[ctrl]["exact_p"])
        holm_alpha = float(alpha) / float(mult)
        adj_p = min(1.0, max(prev_adj_p, raw_p * float(mult)))
        prev_adj_p = adj_p
        p_rejects = chain_active and (raw_p < holm_alpha)
        if not p_rejects:
            chain_active = False
        holm_sig = bool(p_rejects and raw_results[ctrl]["direction_target_gt_control"])
        raw_results[ctrl]["holm_rank"] = rank_idx + 1
        raw_results[ctrl]["holm_multiplier"] = mult
        raw_results[ctrl]["holm_alpha"] = holm_alpha
        raw_results[ctrl]["holm_adjusted_p"] = adj_p
        raw_results[ctrl]["holm_significant"] = holm_sig

    tier1_ok = bool(raw_results["0000"]["raw_significant"]) if "0000" in raw_results else False
    tier2_ok = all(bool(raw_results[c]["holm_significant"]) for c in controls)

    return {
        "method": "holm_bonferroni",
        "target_arm": target_arm,
        "control_arms": list(controls),
        "alpha": float(alpha),
        "n_comparisons": m,
        "comparisons": raw_results,
        "tier1_vs_0000_passed": tier1_ok,
        "tier2_all_controls_holm_passed": tier2_ok,
        "all_significant": tier2_ok,
    }


def evaluate_stage3_gates(
    *,
    task_records: list[dict[str, Any]],
    mcnemar: dict[str, Any],
    expected_n_tasks: int,
    budget_llm: int,
    seed_base: int,
    vram_cap_mib: int,
    peak_vram_mib: int,
    stop: tuple[str, ...] | list[str],
    alpha: float = DEFAULT_ALPHA,
    max_truncated_output_rate: float = DEFAULT_MAX_TRUNCATED_OUTPUT_RATE,
    arms: tuple[str, ...] | list[str] = DEFAULT_STAGE3_V2_ARMS,
    pairwise_mcnemar: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate independent Stage 3 operational and confirmatory gates (2..4 arms)."""
    max_trunc_out_rate = float(max_truncated_output_rate)
    if not math.isfinite(max_trunc_out_rate) or not (0.0 <= max_trunc_out_rate <= 1.0):
        raise ValueError(
            f"max_truncated_output_rate must be finite and in [0.0, 1.0], got {max_truncated_output_rate!r}"
        )
    parsed_arms = _parse_arms(arms)
    order_policy = _order_policy_label(parsed_arms)
    symmetry_violations: list[str] = []
    if len(task_records) != int(expected_n_tasks) or int(expected_n_tasks) <= 0:
        symmetry_violations.append(
            f"task_count_mismatch: actual={len(task_records)} expected={expected_n_tasks}"
        )

    total_rpc_errors = 0
    total_http_errors = 0
    total_trunc_errors = 0
    total_trunc_input_errors = 0
    total_trunc_output_errors = 0
    total_llm_calls = 0
    total_thinking_leak_calls = 0
    arm_llm_calls: dict[str, int] = {a: 0 for a in parsed_arms}
    arm_trunc_output_errors: dict[str, int] = {a: 0 for a in parsed_arms}
    total_mnf_errors = 0
    max_prompt_eval_count = 0
    max_eval_count = 0

    for idx, rec in enumerate(task_records):
        t_idx = rec.get("task_idx")
        if t_idx != idx:
            symmetry_violations.append(f"task_idx_order: pos={idx} got={t_idx}")
        expected_order = list(_cyclic_arm_order(parsed_arms, idx))
        if list(rec.get("execution_order") or []) != expected_order:
            symmetry_violations.append(
                f"task={idx}: execution_order={rec.get('execution_order')} expected={expected_order}"
            )
        expected_task_seed = int(seed_base) + idx
        if rec.get("task_seed") != expected_task_seed:
            symmetry_violations.append(
                f"task={idx}: task_seed={rec.get('task_seed')} expected={expected_task_seed}"
            )

        arms_map = rec.get("arms") if isinstance(rec.get("arms"), dict) else {}
        missing_arms = [a for a in parsed_arms if not isinstance(arms_map.get(a), dict)]
        if missing_arms:
            symmetry_violations.append(f"task={idx}: missing arm payload(s): {missing_arms}")
            continue

        arm_step_seeds: list[list[int]] = []
        for arm_name in parsed_arms:
            row = arms_map[arm_name]
            if not bool(row.get("ep_state_fresh")) or not bool(row.get("init_episode_called")):
                symmetry_violations.append(f"task={idx} arm={arm_name}: ep_state not fresh")
            if row.get("task_seed") != expected_task_seed:
                symmetry_violations.append(
                    f"task={idx} arm={arm_name}: task_seed={row.get('task_seed')} expected={expected_task_seed}"
                )
            if int(row.get("budget_cap", -1)) != int(budget_llm):
                symmetry_violations.append(
                    f"task={idx} arm={arm_name}: budget_cap={row.get('budget_cap')} expected={budget_llm}"
                )
            llm_used = int(row.get("llm_calls_used", -1))
            pub_used = int(row.get("public_evals_used", -1))
            if llm_used < 0 or llm_used > int(budget_llm):
                symmetry_violations.append(
                    f"task={idx} arm={arm_name}: llm_calls_used={llm_used} > budget_llm={budget_llm}"
                )
            if pub_used < 0 or pub_used > int(budget_llm):
                symmetry_violations.append(
                    f"task={idx} arm={arm_name}: public_evals_used={pub_used} > budget_llm={budget_llm}"
                )
            step_seeds = list(row.get("step_seeds") or [])
            for s_i, s_val in enumerate(step_seeds):
                if s_val != expected_task_seed + s_i * CRN_STEP_STRIDE:
                    symmetry_violations.append(
                        f"task={idx} arm={arm_name} step={s_i}: step_seed={s_val} mismatch"
                    )
                    break
            arm_step_seeds.append(step_seeds)

            total_rpc_errors += int(row.get("rpc_errors", 0))
            total_http_errors += int(row.get("http_errors", 0))
            total_trunc_errors += int(row.get("truncation_errors", 0))
            total_trunc_input_errors += int(row.get("truncated_input_errors", 0))
            trunc_out_row = int(row.get("truncated_output_errors", 0))
            total_trunc_output_errors += trunc_out_row
            llm_calls_nonneg = max(0, llm_used)
            total_llm_calls += llm_calls_nonneg
            arm_llm_calls[arm_name] += llm_calls_nonneg
            arm_trunc_output_errors[arm_name] += trunc_out_row
            total_thinking_leak_calls += int(row.get("thinking_leak_calls", 0))
            max_prompt_eval_count = max(max_prompt_eval_count, int(row.get("max_prompt_eval_count", 0)))
            max_eval_count = max(max_eval_count, int(row.get("max_eval_count", 0)))
            if bool(row.get("module_not_found_error")):
                total_mnf_errors += 1

        if arm_step_seeds:
            ref_seeds = arm_step_seeds[0]
            for other_seeds in arm_step_seeds[1:]:
                common_steps = min(len(ref_seeds), len(other_seeds))
                if ref_seeds[:common_steps] != other_seeds[:common_steps]:
                    symmetry_violations.append(f"task={idx}: CRN step_seeds diverged between arms")
                    break

    g1_ok = len(symmetry_violations) == 0
    g2_ok = total_mnf_errors == 0
    unclassified_trunc_errors = max(
        0, total_trunc_errors - total_trunc_input_errors - total_trunc_output_errors
    )
    truncated_output_rate = (
        (total_trunc_output_errors / float(total_llm_calls))
        if total_llm_calls > 0
        else (0.0 if total_trunc_output_errors == 0 else 1.0)
    )
    per_arm_truncated_output_rate = {
        a: round(
            (arm_trunc_output_errors[a] / float(arm_llm_calls[a]))
            if arm_llm_calls[a] > 0
            else (0.0 if arm_trunc_output_errors[a] == 0 else 1.0),
            6,
        )
        for a in parsed_arms
    }
    max_arm_truncated_output_rate = max(per_arm_truncated_output_rate.values(), default=0.0)
    max_arm_cap = min(1.0, max_trunc_out_rate * 2.0)
    g3_ok = (
        total_trunc_input_errors == 0
        and unclassified_trunc_errors == 0
        and total_http_errors == 0
        and total_rpc_errors == 0
        and total_thinking_leak_calls == 0
        and truncated_output_rate <= max_trunc_out_rate
        and max_arm_truncated_output_rate <= max_arm_cap
        and int(peak_vram_mib) <= int(vram_cap_mib)
    )
    eff_stop = list(stop)
    missing_stops = [tok for tok in DEFAULT_STOP if tok not in eff_stop]
    g4_ok = len(missing_stops) == 0

    exact_p = float(mcnemar.get("exact_p", 1.0))
    b_val = int(mcnemar.get("b_0010_only", 0))
    c_val = int(mcnemar.get("c_0000_only", 0))
    g5_ok = bool(exact_p < float(alpha) and b_val > c_val)

    tier2_ok = (
        bool(pairwise_mcnemar.get("tier2_all_controls_holm_passed"))
        if pairwise_mcnemar is not None
        else g5_ok
    )
    mcnemar_passed = bool(g5_ok and tier2_ok)
    operational_gates_passed = bool(g1_ok and g2_ok and g3_ok and g4_ok)
    all_gates_passed = bool(operational_gates_passed and mcnemar_passed)

    result: dict[str, Any] = {
        "gate_protocol_symmetry": {
            "passed": g1_ok,
            "violations": symmetry_violations[:20],
            "violation_count": len(symmetry_violations),
            "arms": list(parsed_arms),
            "budget_llm": int(budget_llm),
            "seed_base": int(seed_base),
            "order_policy": order_policy,
            "alternating_order": order_policy,
            "ep_state_isolation": EP_STATE_ISOLATION_POLICY,
        },
        "gate_hidden_isolation_no_module_not_found": {
            "passed": g2_ok,
            "module_not_found_errors": int(total_mnf_errors),
            "hidden_eval_mode": HIDDEN_EVAL_MODE_POLICY,
        },
        "gate_runtime_integrity_and_vram": {
            "passed": g3_ok,
            "truncation_errors": int(total_trunc_errors),
            "truncated_input_errors": int(total_trunc_input_errors),
            "truncated_output_errors": int(total_trunc_output_errors),
            "unclassified_truncation_errors": int(unclassified_trunc_errors),
            "total_llm_calls": int(total_llm_calls),
            "truncated_output_rate": round(float(truncated_output_rate), 6),
            "max_truncated_output_rate": float(max_trunc_out_rate),
            "per_arm_truncated_output_rate": per_arm_truncated_output_rate,
            "max_arm_truncated_output_rate": round(float(max_arm_truncated_output_rate), 6),
            "max_arm_truncated_output_rate_cap": float(max_arm_cap),
            "thinking_leak_calls": int(total_thinking_leak_calls),
            "max_prompt_eval_count": int(max_prompt_eval_count),
            "max_eval_count": int(max_eval_count),
            "http_errors": int(total_http_errors),
            "rpc_errors": int(total_rpc_errors),
            "peak_vram_mib": int(peak_vram_mib),
            "vram_cap_mib": int(vram_cap_mib),
            "spec_vram_compliant": bool(int(peak_vram_mib) <= DEFAULT_VRAM_CAP_MIB),
            "vram_cap_override": bool(int(vram_cap_mib) > DEFAULT_VRAM_CAP_MIB),
        },
        "gate_stop_tokens": {
            "passed": g4_ok,
            "required_stop": list(DEFAULT_STOP),
            "effective_stop": eff_stop,
            "missing_stop": missing_stops,
        },
        "gate_mcnemar_confirm": {
            "passed": g5_ok,
            "exact_p": exact_p,
            "exact_p_fraction": str(mcnemar.get("exact_p_fraction", "1/1")),
            "alpha": float(alpha),
            "b_0010_only": b_val,
            "c_0000_only": c_val,
            "direction_b_gt_c": bool(b_val > c_val),
        },
        "gate_mcnemar_holm_tier2": {
            "passed": tier2_ok,
            "method": "holm_bonferroni",
            "alpha": float(alpha),
            "control_arms": (
                list(pairwise_mcnemar.get("control_arms") or [])
                if pairwise_mcnemar is not None
                else [a for a in parsed_arms if a != "0010"]
            ),
            "tier1_vs_0000_passed": g5_ok,
            "tier2_all_controls_holm_passed": tier2_ok,
        },
        "operational_gates_passed": operational_gates_passed,
        "mcnemar_passed": mcnemar_passed,
        "all_gates_passed": all_gates_passed,
    }
    return result


def _load_resume_checkpoints(
    checkpoint_path: Path,
    *,
    expected_prereg_sha256: str,
    tasks: list[dict[str, Any]],
    arms: tuple[str, ...] = DEFAULT_STAGE3_V2_ARMS,
) -> tuple[list[dict[str, Any]], int]:
    """Load and validate sequential completed task records from checkpoint.jsonl."""
    if not checkpoint_path.exists():
        return [], 0
    parsed_arms = _parse_arms(arms)
    records: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    peak_vram = 0
    for line_no, raw_line in enumerate(checkpoint_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt JSON in {checkpoint_path} line {line_no}: {exc}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid checkpoint record at line {line_no}: expected object")
        if str(rec.get("prereg_sha256") or "") != expected_prereg_sha256:
            raise ValueError(
                f"Checkpoint prereg_sha256 mismatch at line {line_no}: "
                f"got={rec.get('prereg_sha256')} expected={expected_prereg_sha256}"
            )
        t_idx = rec.get("task_idx")
        expected_idx = len(records)
        if not isinstance(t_idx, int) or t_idx != expected_idx or t_idx in seen_indices:
            raise ValueError(
                f"Checkpoint task_idx must be sequential without duplicates: "
                f"line={line_no} got={t_idx} expected={expected_idx}"
            )
        if t_idx >= len(tasks):
            raise ValueError(
                f"Checkpoint task_idx={t_idx} out of range for n_tasks={len(tasks)}"
            )
        expected_tid = str(tasks[t_idx]["task_id"])
        if str(rec.get("task_id") or "") != expected_tid:
            raise ValueError(
                f"Checkpoint task_id mismatch at task_idx={t_idx}: "
                f"got={rec.get('task_id')} expected={expected_tid}"
            )
        arms_map = rec.get("arms")
        if not isinstance(arms_map, dict) or any(a not in arms_map for a in parsed_arms):
            raise ValueError(f"Checkpoint arms incomplete at task_idx={t_idx}; expected={parsed_arms}")
        seen_indices.add(t_idx)
        records.append(rec)
        peak_vram = max(peak_vram, int(rec.get("peak_vram_mib_so_far") or 0))
    return records, peak_vram


def run_stage3_confirm(
    *,
    dataset_path: Path,
    meta_graph_path: Path = DEFAULT_META_GRAPH_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_tasks: int = DEFAULT_N_TASKS,
    arms: tuple[str, ...] | list[str] | str = DEFAULT_STAGE3_V2_ARMS,
    budget_llm: int = DEFAULT_BUDGET_LLM,
    seed_base: int = DEFAULT_SEED_BASE,
    explore_temperature: float = DEFAULT_EXPLORE_TEMPERATURE,
    model: str = DEFAULT_MODEL,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    num_gpu: int | None = DEFAULT_NUM_GPU,
    vram_cap_mib: int = DEFAULT_VRAM_CAP_MIB,
    allow_vram_cap_override: bool = False,
    vram_override_reason: str = "",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    public_timeout_sec: float = DEFAULT_PUBLIC_TIMEOUT_SEC,
    hidden_timeout_sec: float = DEFAULT_HIDDEN_TIMEOUT_SEC,
    rpc_timeout_sec: float = DEFAULT_RPC_TIMEOUT_SEC,
    alpha: float = DEFAULT_ALPHA,
    max_truncated_output_rate: float = DEFAULT_MAX_TRUNCATED_OUTPUT_RATE,
    stop: tuple[str, ...] | list[str] = DEFAULT_STOP,
    repeat_penalty: float | None = DEFAULT_REPEAT_PENALTY,
    repeat_last_n: int | None = DEFAULT_REPEAT_LAST_N,
    presence_penalty: float | None = DEFAULT_PRESENCE_PENALTY,
    top_p: float | None = DEFAULT_TOP_P,
    top_k: int | None = DEFAULT_TOP_K,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
    dry_run: bool = False,
    canary: bool = False,
    resume: bool = False,
    overwrite: bool = False,
    prereg_only: bool = False,
    verify_prereg_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 3 multi-arm paired confirmation (or canary/dry-run/prereg-only)."""
    parsed_arms = _parse_arms(arms)
    vram_override_flag = int(vram_cap_mib) > DEFAULT_VRAM_CAP_MIB
    vram_reason_clean = str(vram_override_reason or "").strip()
    if vram_override_flag:
        if not allow_vram_cap_override or not vram_reason_clean:
            raise PermissionError(
                f"vram_cap_mib={vram_cap_mib} exceeds DEFAULT_VRAM_CAP_MIB={DEFAULT_VRAM_CAP_MIB}; "
                "pass --allow-vram-cap-override with a non-empty --vram-override-reason."
            )

    if canary:
        _guard_non_sealed_for_canary(dataset_path)

    if dry_run:
        run_mode = "dry_run"
    elif canary:
        run_mode = "canary"
    else:
        run_mode = "confirm"

    if run_mode == "confirm":
        _verify_dataset_manifest_hygiene(dataset_path)

    tasks = _load_dataset_tasks(dataset_path, n_tasks)
    dataset_sha256 = _sha256_file(dataset_path)
    meta_code, meta_sha256 = _load_meta_graph_code(meta_graph_path)

    manifest = build_prereg_manifest(
        task_ids=[str(t["task_id"]) for t in tasks],
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        meta_graph_path=meta_graph_path,
        meta_graph_sha256=meta_sha256,
        run_mode=run_mode,
        n_tasks=len(tasks),
        arms=parsed_arms,
        alpha=alpha,
        max_truncated_output_rate=max_truncated_output_rate,
        model=model,
        num_ctx=num_ctx,
        num_predict=num_predict,
        num_gpu=num_gpu,
        vram_cap_mib=vram_cap_mib,
        vram_cap_override=vram_override_flag,
        vram_override_reason=vram_reason_clean,
        budget_llm=budget_llm,
        timeout_sec=timeout_sec,
        stop=stop,
        think=False,
        repeat_penalty=repeat_penalty,
        repeat_last_n=repeat_last_n,
        presence_penalty=presence_penalty,
        top_p=top_p,
        top_k=top_k,
        system_prompt=system_prompt,
        prompt_suffix=prompt_suffix,
        seed_base=seed_base,
    )

    if verify_prereg_path is not None:
        verify_prereg_manifest(verify_prereg_path, manifest)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "prereg_manifest.json"
    checkpoint_path = output_dir / "checkpoint.jsonl"

    if prereg_only:
        if manifest_path.exists() and not overwrite and verify_prereg_path is None:
            verify_prereg_manifest(manifest_path, manifest)
        else:
            _atomic_write_json(manifest_path, manifest)
        return {
            "stage_scope": "m2_v15_stage3_confirm",
            "run_mode": run_mode,
            "prereg_only": True,
            "prereg_sha256": manifest["prereg_sha256"],
            "prereg_manifest_path": str(manifest_path),
            "arms": list(parsed_arms),
            "n_tasks": len(tasks),
            "vram_cap_mib": int(vram_cap_mib),
            "vram_cap_override": bool(vram_override_flag),
        }

    completed_records: list[dict[str, Any]] = []
    restored_peak_vram = 0

    if resume:
        verify_prereg_manifest(manifest_path, manifest)
        completed_records, restored_peak_vram = _load_resume_checkpoints(
            checkpoint_path,
            expected_prereg_sha256=manifest["prereg_sha256"],
            tasks=tasks,
            arms=parsed_arms,
        )
    else:
        if checkpoint_path.exists():
            if overwrite or dry_run:
                checkpoint_path.unlink()
            else:
                raise FileExistsError(
                    f"Existing checkpoint found at {checkpoint_path}; "
                    "pass --resume to continue or --overwrite to start fresh."
                )
        _atomic_write_json(manifest_path, manifest)

    proposer: Stage3OllamaClient | DryRunMockProposer
    if dry_run:
        proposer = DryRunMockProposer(vram_cap_mib=vram_cap_mib)
    else:
        proposer = Stage3OllamaClient(
            model=model,
            temperature=0.0,
            num_predict=num_predict,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            timeout_sec=timeout_sec,
            vram_cap_mib=vram_cap_mib,
            think=False,
            stop=stop,
            repeat_penalty=repeat_penalty,
            repeat_last_n=repeat_last_n,
            presence_penalty=presence_penalty,
            top_p=top_p,
            top_k=top_k,
            system_prompt=system_prompt,
        )
        proposer.preflight_check()
    proposer.peak_vram_mib = max(int(proposer.peak_vram_mib), int(restored_peak_vram))

    start_idx = len(completed_records)
    for task_idx in range(start_idx, len(tasks)):
        task = tasks[task_idx]
        arm_order = _cyclic_arm_order(parsed_arms, task_idx)
        arm_results: dict[str, dict[str, Any]] = {}
        for arm in arm_order:
            arm_results[arm] = _run_single_task_arm(
                task=task,
                task_idx=task_idx,
                arm=arm,
                meta_code=meta_code,
                proposer=proposer,
                budget_llm=budget_llm,
                seed_base=seed_base,
                explore_temperature=explore_temperature,
                rpc_timeout_sec=rpc_timeout_sec,
                public_timeout_sec=public_timeout_sec,
                hidden_timeout_sec=hidden_timeout_sec,
                dry_run=dry_run,
                prompt_suffix=prompt_suffix,
            )

        rec = {
            "task_idx": int(task_idx),
            "task_id": str(task["task_id"]),
            "prereg_sha256": manifest["prereg_sha256"],
            "task_seed": int(seed_base) + int(task_idx),
            "execution_order": list(arm_order),
            "arms": {a: arm_results[a] for a in parsed_arms},
            "peak_vram_mib_so_far": int(proposer.peak_vram_mib),
        }
        _append_checkpoint_record(checkpoint_path, rec)
        completed_records.append(rec)

    peak_vram_mib = max(
        int(proposer.peak_vram_mib),
        max((int(r.get("peak_vram_mib_so_far") or 0) for r in completed_records), default=0),
    )

    control_arms = tuple(a for a in parsed_arms if a != "0010")
    primary_ctrl = "0000" if "0000" in control_arms else control_arms[0]
    paired_outcomes: list[tuple[bool, bool]] = [
        (bool(r["arms"][primary_ctrl]["passed_hidden"]), bool(r["arms"]["0010"]["passed_hidden"]))
        for r in completed_records
    ]
    mcnemar = compute_exact_mcnemar(paired_outcomes, alpha=alpha)
    pairwise_mcnemar = compute_pairwise_mcnemar_holm(
        completed_records,
        target_arm="0010",
        control_arms=control_arms,
        alpha=alpha,
    )

    arms_summary: dict[str, Any] = {}
    for arm in parsed_arms:
        rows = [r["arms"][arm] for r in completed_records]
        n = max(1, len(rows))
        n_pub = sum(1 for row in rows if row["passed_public"])
        n_hid = sum(1 for row in rows if row["passed_hidden"])
        arms_summary[arm] = {
            "arm": arm,
            "factors": {"A": False, "B": False, "C": (arm == "0010"), "D": False},
            "n_tasks": len(rows),
            "n_passed_public": n_pub,
            "n_passed_hidden": n_hid,
            "hidden_pass_rate": round(100.0 * n_hid / float(n), 4),
            "total_llm_calls": sum(int(row["llm_calls_used"]) for row in rows),
            "total_public_evals": sum(int(row["public_evals_used"]) for row in rows),
            "total_rpc_calls": sum(int(row["rpc_calls"]) for row in rows),
            "total_rpc_errors": sum(int(row["rpc_errors"]) for row in rows),
            "total_http_errors": sum(int(row["http_errors"]) for row in rows),
            "total_truncation_errors": sum(int(row["truncation_errors"]) for row in rows),
            "total_truncated_input_errors": sum(int(row.get("truncated_input_errors", 0)) for row in rows),
            "total_truncated_output_errors": sum(int(row.get("truncated_output_errors", 0)) for row in rows),
            "max_prompt_eval_count": max((int(row.get("max_prompt_eval_count", 0)) for row in rows), default=0),
            "max_eval_count": max((int(row.get("max_eval_count", 0)) for row in rows), default=0),
            "max_thinking_chars": max((int(row.get("max_thinking_chars", 0)) for row in rows), default=0),
            "thinking_leak_calls": sum(int(row.get("thinking_leak_calls", 0)) for row in rows),
            "module_not_found_errors": sum(1 for row in rows if row["module_not_found_error"]),
            "per_task": rows,
        }

    gate_eval = evaluate_stage3_gates(
        task_records=completed_records,
        mcnemar=mcnemar,
        expected_n_tasks=len(tasks),
        budget_llm=budget_llm,
        seed_base=seed_base,
        vram_cap_mib=vram_cap_mib,
        peak_vram_mib=peak_vram_mib,
        stop=stop,
        alpha=alpha,
        max_truncated_output_rate=max_truncated_output_rate,
        arms=parsed_arms,
        pairwise_mcnemar=pairwise_mcnemar,
    )

    truncated_samples_all: list[dict[str, Any]] = [
        sample
        for rec in completed_records
        for arm in parsed_arms
        for sample in (rec["arms"][arm].get("truncated_samples") or [])
    ]

    s_ctrl = arms_summary[primary_ctrl]
    s0010 = arms_summary["0010"]
    summary: dict[str, Any] = {
        "stage_scope": "m2_v15_stage3_confirm",
        "run_mode": run_mode,
        "dry_run": bool(dry_run),
        "canary": bool(canary),
        "resumed": bool(resume),
        "resumed_from_task_idx": int(start_idx),
        "prereg_sha256": manifest["prereg_sha256"],
        "prereg_manifest_path": str(manifest_path),
        "checkpoint_path": str(checkpoint_path),
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "meta_graph_path": str(meta_graph_path),
        "meta_graph_sha256": meta_sha256,
        "model": "dry_run_mock" if dry_run else str(model),
        "arms_list": list(parsed_arms),
        "n_tasks": len(tasks),
        "budget_llm": int(budget_llm),
        "seed_base": int(seed_base),
        "alpha": float(alpha),
        "vram_cap_mib": int(vram_cap_mib),
        "vram_cap_override": bool(vram_override_flag),
        "vram_override_reason": vram_reason_clean,
        "peak_vram_mib": int(peak_vram_mib),
        "max_thinking_chars": max(
            (int(arms_summary[a]["max_thinking_chars"]) for a in parsed_arms),
            default=0,
        ),
        "thinking_leak_calls": sum(
            int(arms_summary[a]["thinking_leak_calls"]) for a in parsed_arms
        ),
        "truncated_samples": truncated_samples_all,
        "stop": list(stop),
        "arms": arms_summary,
        "comparison": {
            "primary_control_arm": primary_ctrl,
            "hidden_pass_0000": int(s_ctrl["n_passed_hidden"]),
            "hidden_pass_0010": int(s0010["n_passed_hidden"]),
            "hidden_pass_rate_0000": float(s_ctrl["hidden_pass_rate"]),
            "hidden_pass_rate_0010": float(s0010["hidden_pass_rate"]),
            "delta_hidden_pass": int(s0010["n_passed_hidden"]) - int(s_ctrl["n_passed_hidden"]),
            "delta_hidden_pass_rate_pt": round(
                float(s0010["hidden_pass_rate"]) - float(s_ctrl["hidden_pass_rate"]), 4
            ),
        },
        "mcnemar": mcnemar,
        "pairwise_mcnemar": pairwise_mcnemar,
        "gate_evaluation": gate_eval,
    }

    _atomic_write_json(output_dir / "summary.json", summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="M2-v15 Stage 3 Confirmatory Multi-Arm Runner (v2)"
    )
    p.add_argument("--dataset", type=Path, default=None)
    p.add_argument("--meta-graph", type=Path, default=DEFAULT_META_GRAPH_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--n-tasks", type=int, default=None)
    p.add_argument(
        "--arms",
        type=str,
        default=",".join(DEFAULT_STAGE3_V2_ARMS),
        help="Comma-separated arms (2..4 from 0000,bon_s55,mi_refl_s55,0010; 0010 required)",
    )
    p.add_argument("--budget-llm", type=int, default=DEFAULT_BUDGET_LLM)
    p.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX)
    p.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT)
    p.add_argument("--num-gpu", type=int, default=DEFAULT_NUM_GPU)
    p.add_argument("--repeat-penalty", type=float, default=DEFAULT_REPEAT_PENALTY)
    p.add_argument("--repeat-last-n", type=int, default=DEFAULT_REPEAT_LAST_N)
    p.add_argument("--presence-penalty", type=float, default=DEFAULT_PRESENCE_PENALTY)
    p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--prompt-suffix", type=str, default=DEFAULT_PROMPT_SUFFIX)
    p.add_argument("--vram-cap-mib", type=int, default=DEFAULT_VRAM_CAP_MIB)
    p.add_argument("--allow-vram-cap-override", action="store_true")
    p.add_argument("--vram-override-reason", type=str, default="")
    p.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    p.add_argument("--public-timeout-sec", type=float, default=DEFAULT_PUBLIC_TIMEOUT_SEC)
    p.add_argument("--hidden-timeout-sec", type=float, default=DEFAULT_HIDDEN_TIMEOUT_SEC)
    p.add_argument("--rpc-timeout-sec", type=float, default=DEFAULT_RPC_TIMEOUT_SEC)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument(
        "--max-truncated-output-rate",
        type=float,
        default=DEFAULT_MAX_TRUNCATED_OUTPUT_RATE,
    )
    p.add_argument("--dry-run", action="store_true", help="Run with offline mock proposer (no Ollama)")
    p.add_argument("--canary", action="store_true", help="Non-sealed canary mode (default n_tasks=2)")
    p.add_argument("--resume", action="store_true", help="Resume from existing checkpoint.jsonl")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing checkpoint.jsonl")
    p.add_argument("--prereg-only", action="store_true", help="Write/verify prereg_manifest.json only and exit")
    p.add_argument("--verify-prereg", type=Path, default=None, help="Verify against existing prereg_manifest.json")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dataset_path = args.dataset
    if dataset_path is None:
        if args.canary:
            dataset_path = DEFAULT_CANARY_DATASET_PATH
        else:
            parser.error("--dataset is required unless --canary is specified")

    n_tasks = args.n_tasks
    if n_tasks is None:
        n_tasks = DEFAULT_CANARY_N_TASKS if args.canary else DEFAULT_N_TASKS

    summary = run_stage3_confirm(
        dataset_path=dataset_path,
        meta_graph_path=args.meta_graph,
        output_dir=args.output_dir,
        n_tasks=n_tasks,
        arms=args.arms,
        budget_llm=args.budget_llm,
        seed_base=args.seed_base,
        model=args.model,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        num_gpu=args.num_gpu,
        repeat_penalty=args.repeat_penalty,
        repeat_last_n=args.repeat_last_n,
        presence_penalty=args.presence_penalty,
        top_p=args.top_p,
        top_k=args.top_k,
        system_prompt=args.system_prompt,
        prompt_suffix=args.prompt_suffix,
        vram_cap_mib=args.vram_cap_mib,
        allow_vram_cap_override=args.allow_vram_cap_override,
        vram_override_reason=args.vram_override_reason,
        timeout_sec=args.timeout_sec,
        public_timeout_sec=args.public_timeout_sec,
        hidden_timeout_sec=args.hidden_timeout_sec,
        rpc_timeout_sec=args.rpc_timeout_sec,
        alpha=args.alpha,
        max_truncated_output_rate=args.max_truncated_output_rate,
        dry_run=args.dry_run,
        canary=args.canary,
        resume=args.resume,
        overwrite=args.overwrite,
        prereg_only=args.prereg_only,
        verify_prereg_path=args.verify_prereg,
    )
    if args.prereg_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    print(
        json.dumps(
            {
                "stage_scope": summary["stage_scope"],
                "run_mode": summary["run_mode"],
                "arms": summary["arms_list"],
                "n_tasks": summary["n_tasks"],
                "vram_cap_mib": summary["vram_cap_mib"],
                "peak_vram_mib": summary["peak_vram_mib"],
                "comparison": summary["comparison"],
                "mcnemar": summary["mcnemar"],
                "pairwise_mcnemar": summary["pairwise_mcnemar"],
                "gate_evaluation": summary["gate_evaluation"],
                "output": str(args.output_dir / "summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
