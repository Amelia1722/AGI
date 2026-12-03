"""NEURO-RSI Phase R2 Stage R2-F — Lightweight Prototype: Full-Contract ConceptLib + AlphaEvolve Evolutionary Repair.

Process-reversal fast prototype validating core intelligence levers (Causes 1–6, 11, 16, 17):
- Target tasks: ONLY the 5 unsolved Train Tier-1 tasks (`R2F_T1_01`, `R2F_T1_02`, `R2F_T1_03`, `R2F_T1_05`, `R2F_T1_08`).
  Sealed Hold-out 24 is NEVER evaluated or touched (`holdout_touched == False`, `EvalLeak == 0`, `external_ai_calls == 0`).
- Full-contract `concept_lib` (NO 80-char truncation):
  * Extracts strictly Tier-0 verified functions (`helper_r2f_t0_01..08`) from audited Step 1
    `stage_r2f_1_step1_profile_seed0.json` (`94583a7e7931`) — ZERO reference solutions or hand-written templates.
  * Mechanically generates complete contract docs (full input keys/types, return schema, edge cases, verified 1-line call
    example) strictly from `BlindSpecView` + AST inspection.
- Staged Decomposition + AlphaEvolve Evolutionary Repair:
  * Frozen base `Qwen/Qwen3-4B-Instruct-2507` (4-bit NF4 + `StaticCache`, NO LoRA, single-load GPU worker subprocess
    for zero wasted reload overhead & 100% OS CUDA reclamation on exit).
  * `max_new_tokens = 1280`, up to 4 generations (`Gen 0..3`), population `N = 4` (`batch_size = 4`).
  * Dense OS-isolated visible-only execution trace (4 visible examples ONLY, ZERO hidden test access): per-case pass/fail,
    exact exception type/line/source, structured diff (input/got/expected/key-diff), performance warning (`<= 480 chars`).
  * Gen 1..3: top-2 deduplicated elite retention + failure-driven repair mutations (2) + alternative-strategy re-decomposition
    mutations (2), with early exit as soon as a candidate passes 4/4 visible examples within latency margin.
  * Only the final adopted candidate per task is graded via unforgeable `verify_full` (4 visible + 12 hidden + real Z3).
- Full human-readable anatomy report saved to `sandbox_outputs/rsi_r2f/stage_r2f_proto_evolve_seed0.json`.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO Ollama, ZERO external AI.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent


def _ensure_local_hf_cache_env() -> None:
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    (local_hf / "hub").mkdir(parents=True, exist_ok=True)
    (local_hf / "xet").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(local_hf))
    os.environ.setdefault("HF_HUB_CACHE", str(local_hf / "hub"))
    os.environ.setdefault("HF_XET_CACHE", str(local_hf / "xet"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


_ensure_local_hf_cache_env()

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from envs.compositional_spec_arena import (
    CompositionalSpecJudge,
    SpecTask,
    load_compositional_spec_arena,
    verify_zero_spec_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_candidate_ast, audit_rsi_core_purity
from rsi.local_lora_trainer import (
    generate_with_local_model_in_subprocess,
    read_nvidia_smi_vram_mb,
    unload_all_ollama_models,
)
from rsi.r2b_bootstrap_engine import normalize_concept_lib_import
from rsi.r2d_repl_cegis_engine import extract_code_after_think
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

DEFAULT_LOCAL_MODEL: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_STEP1_PATH: str = "sandbox_outputs/rsi_r2f/stage_r2f_1_step1_profile_seed0.json"
EXPECTED_STEP1_SHA12: str = "94583a7e7931"

TARGET_UNSOLVED_TIER1_IDS: tuple[str, ...] = (
    "R2F_T1_01",
    "R2F_T1_02",
    "R2F_T1_03",
    "R2F_T1_05",
    "R2F_T1_08",
)
TIER0_HELPER_NAMES: tuple[str, ...] = tuple(f"helper_r2f_t0_0{i}" for i in range(1, 9))

MAX_DENSE_TRACE_CHARS: int = 480
EARLY_EXIT_MAX_CASE_MS: float = 300.0
DEFAULT_TOP_K_HELPERS: int = 3
DEFAULT_MAX_INPUT_TOKENS: int = 2400
DEFAULT_V3_OUT_PATH: str = "sandbox_outputs/rsi_r2f/stage_r2f_proto_evolve_v3_7bcoder_seed0.json"
IMMUTABLE_OUTPUT_NAMES: frozenset[str] = frozenset(
    {
        "stage_r2f_proto_evolve_seed0.json",
        "stage_r2f_proto_evolve_v2_seed0.json",
    }
)

DIFF_ORACLE_SYSTEM_PROMPT: str = (
    "You are an expert formal verification & differential-testing engineer.\n"
    "Output AT MOST 2 short bullet points, then ONE complete, comment-free ```python ... ``` block defining:\n"
    "1. `def ref_solve(x):` — a simple, obviously-correct direct-definition or brute-force reference oracle for small inputs "
    "(100% faithful to every rule in the specification; speed does not matter on small inputs).\n"
    "2. `TEST_CASES = [...]` — a Python list of 10 to 15 diverse small-scale inputs covering EVERY operation, command, "
    "edge case (empty, zero, all-zero, negative, single-element, boundary ties, invalid items, different lengths), and small multi-step combinations.\n"
    "Constraints: Use ONLY Python builtins, safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`), "
    "and optionally `import concept_lib`. NEVER import `random` or call `type(...)`. Keep all TEST_CASES small so `ref_solve` runs in <50ms each."
)

PROTO_EVOLVE_SYSTEM_PROMPT: str = (
    "You are an expert Python algorithm engineer solving rigorous multi-stage specification problems.\n"
    "Follow this exact concise two-part output format:\n"
    "1. Write AT MOST 3 short bullet points (each <= 15 words) covering: edge cases, algorithm/helper choice, and exact return schema.\n"
    "2. Immediately output ONE complete, self-contained ```python ... ``` block defining `def solve(x):`.\n"
    "STRICT BREVITY RULES:\n"
    "- NO comments (`# ...`) and NO docstrings (`\"\"\"...\"\"\"`) inside the Python code.\n"
    "- NO long prose, NO self-debating text, NO dead code or unused helper calls.\n"
    "- Use only Python builtins, safe stdlib (`math`, `collections`, `itertools`, `functools`, `bisect`, `heapq`), "
    "and `import concept_lib`.\n"
    "- NEVER call `type(...)` (use `isinstance(...)`). NEVER hardcode lookup tables. "
    "NEVER expand huge counts or use O(N^2) loops when large N / large counts are possible."
)

# ==============================================================================
# 1. Full-Contract Tier-0 `concept_lib` Extraction + Mechanical kwargs Wrapper + Top-K Retrieval
# ==============================================================================

_RETRIEVAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "not", "all",
        "into", "each", "must", "return", "input", "list", "dict", "int", "str",
        "bool", "none", "true", "false", "given", "where", "when", "if", "is",
        "in", "of", "to", "or", "be", "as", "by", "on", "at", "an", "any",
        "only", "can", "may", "will", "should", "have", "has", "no", "output",
        "value", "values", "result", "compute", "time", "run", "using", "then",
        "otherwise", "note", "also", "its", "their", "them", "same", "first",
    }
)


def _sha256_file_12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _wrap_dict_helper_ast(fn_node: ast.FunctionDef, in_keys: Sequence[str]) -> tuple[ast.FunctionDef, bool]:
    """Mechanically wrap a single-arg dict-consuming helper so both `fn(d)` and `fn(**kwargs)` work."""
    if not in_keys or len(fn_node.args.args) != 1 or fn_node.args.kwarg is not None:
        return fn_node, False
    arg_name = fn_node.args.args[0].arg
    wrapper_src = (
        f"def _dummy({arg_name}=None, **kwargs):\n"
        f"    if {arg_name} is None and kwargs:\n"
        f"        {arg_name} = kwargs\n"
        f"    elif isinstance({arg_name}, dict) and kwargs:\n"
        f"        {arg_name} = {{**{arg_name}, **kwargs}}\n"
    )
    wrapper_fn = ast.parse(wrapper_src).body[0]
    assert isinstance(wrapper_fn, ast.FunctionDef)
    new_fn = ast.FunctionDef(
        name=fn_node.name,
        args=wrapper_fn.args,
        body=list(wrapper_fn.body) + list(fn_node.body),
        decorator_list=list(fn_node.decorator_list),
        returns=fn_node.returns,
        type_comment=fn_node.type_comment,
    )
    ast.fix_missing_locations(new_fn)
    return new_fn, True


def extract_tier0_concept_lib_from_step1(step1_json_path: Path) -> tuple[str, list[str], list[str]]:
    """Extract strictly Tier-0 verified functions (`helper_r2f_t0_01..08`) with mechanical dict/**kwargs wrappers."""
    actual_sha = _sha256_file_12(step1_json_path)
    if actual_sha != EXPECTED_STEP1_SHA12:
        raise ValueError(f"STEP1_SHA_MISMATCH: expected={EXPECTED_STEP1_SHA12} actual={actual_sha}")

    data = json.loads(step1_json_path.read_text(encoding="utf-8"))
    full_code = str(data["gen2_evaluation"]["gen2_compound_promotion"]["final_concept_lib_code"])
    tree = ast.parse(full_code)

    keep_imports: list[str] = []
    seen_imports: set[str] = set()
    kept_fns: dict[str, str] = {}
    wrapped_names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            line = ast.unparse(node)
            if "concept_lib" not in line and line not in seen_imports:
                seen_imports.add(line)
                keep_imports.append(line)
        elif isinstance(node, ast.FunctionDef) and node.name in TIER0_HELPER_NAMES:
            in_keys, _ = _inspect_helper_ast_keys(node)
            wrapped_node, did_wrap = _wrap_dict_helper_ast(node, in_keys)
            if did_wrap:
                wrapped_names.append(node.name)
            kept_fns[node.name] = ast.unparse(wrapped_node)

    ordered_names = [nm for nm in TIER0_HELPER_NAMES if nm in kept_fns]
    if len(ordered_names) != 8:
        raise RuntimeError(f"Expected all 8 Tier-0 helpers in Step 1 concept_lib, found {ordered_names}")

    lib_src = ("\n".join(keep_imports) + "\n\n" + "\n\n".join(kept_fns[nm] for nm in ordered_names)).strip()
    ok_ast, r_ast = audit_rsi_candidate_ast(lib_src, allow_concept_lib=False, forbid_memorization=False)
    if not ok_ast:
        raise RuntimeError(f"Tier-0 concept_lib failed AST audit: {r_ast}")
    return lib_src, ordered_names, sorted(wrapped_names)


def _inspect_helper_ast_keys(fn_node: ast.FunctionDef) -> tuple[list[str], list[str]]:
    """Mechanically extract input dict subscript keys (`x['k']`) and returned dict literal keys from AST."""
    arg_name = fn_node.args.args[0].arg if fn_node.args.args else "x"
    in_keys: list[str] = []
    ret_keys: list[str] = []
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == arg_name:
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                k = node.slice.value
                if k not in in_keys:
                    in_keys.append(k)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == arg_name
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            k = node.args[0].value
            if k not in in_keys:
                in_keys.append(k)
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            for kd in node.value.keys:
                if isinstance(kd, ast.Constant) and isinstance(kd.value, str) and kd.value not in ret_keys:
                    ret_keys.append(kd.value)
    return in_keys, ret_keys


def build_full_contract_entries(
    tier0_concept_lib_code: str,
    train_tasks: Sequence[SpecTask],
) -> list[dict[str, Any]]:
    """Mechanically synthesize per-helper FULL-CONTRACT entries (ZERO 80-char truncation) from BlindSpecView + AST."""
    task_by_helper: dict[str, SpecTask] = {}
    for t in train_tasks:
        safe_suffix = "".join(ch if ch.isalnum() else "_" for ch in t.view.task_id).lower()
        task_by_helper[f"helper_{safe_suffix}"] = t

    tree = ast.parse(tier0_concept_lib_code)
    entries: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        fn_name = node.name
        task = task_by_helper.get(fn_name)
        in_keys, ret_keys = _inspect_helper_ast_keys(node)
        if task is None:
            continue
        v = task.view
        spec_lines = [ln.strip() for ln in v.spec_text.strip().splitlines() if ln.strip()]
        spec_compact = " ".join(spec_lines)
        ex0 = v.visible_examples[0]
        inp_s = json.dumps(ex0.inp, ensure_ascii=False, separators=(",", ":"))
        out_s = json.dumps(ex0.out, ensure_ascii=False, separators=(",", ":"))
        if len(inp_s) > 120:
            inp_s = inp_s[:117] + "..."
        if len(out_s) > 120:
            out_s = out_s[:117] + "..."

        key_info = []
        if in_keys:
            key_info.append(f"in_keys={in_keys}")
        if ret_keys:
            key_info.append(f"ret_keys={ret_keys}")
        ast_line = (" | AST: " + ", ".join(key_info)) if key_info else ""
        sig_hint = f"concept_lib.{fn_name}(x_dict_or_kwargs)" if in_keys else f"concept_lib.{fn_name}(x)"

        doc_block = (
            f"- `{sig_hint}` | Schema: `{v.input_schema}`{ast_line}\n"
            f"  Contract: {spec_compact}\n"
            f"  Call example: `concept_lib.{fn_name}({inp_s}) == {out_s}`"
        )
        index_text = " ".join([v.input_schema, spec_compact, " ".join(in_keys), " ".join(ret_keys)])
        entries.append(
            {
                "helper_name": fn_name,
                "in_keys": in_keys,
                "ret_keys": ret_keys,
                "doc_block": doc_block,
                "index_text": index_text,
            }
        )
    return entries


def build_full_contract_concept_doc(
    tier0_concept_lib_code: str,
    train_tasks: Sequence[SpecTask],
) -> str:
    entries = build_full_contract_entries(tier0_concept_lib_code, train_tasks)
    return "\n".join(e["doc_block"] for e in entries)


def _tokenize_lexical(text: str) -> list[str]:
    """Domain-agnostic lexical tokenizer (identifiers + lowercased words + adjacent bigrams)."""
    raw = re.findall(r"[a-z]{2,}", text.lower())
    unigrams = [w for w in raw if w not in _RETRIEVAL_STOPWORDS]
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def select_top_k_concept_docs(
    task: SpecTask,
    helper_entries: Sequence[dict[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K_HELPERS,
) -> tuple[str, list[dict[str, Any]]]:
    """Select Top-K helpers strictly by domain-agnostic TF-IDF cosine overlap against BlindSpecView."""
    if not helper_entries:
        return "", []
    query_text = f"{task.view.input_schema} {task.view.spec_text}"
    q_toks = _tokenize_lexical(query_text)
    doc_toks_list = [_tokenize_lexical(str(e["index_text"])) for e in helper_entries]

    n_docs = len(doc_toks_list) + 1
    df: dict[str, int] = {}
    for toks in [q_toks, *doc_toks_list]:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1

    def _tfidf_vec(toks: Sequence[str]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        vec: dict[str, float] = {}
        for t, cnt in tf.items():
            idf = math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
            w = 0.5 if "_" in t else 1.0
            vec[t] = (1.0 + math.log(float(cnt))) * idf * w
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    q_vec = _tfidf_vec(q_toks)
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for entry, d_toks in zip(helper_entries, doc_toks_list):
        d_vec = _tfidf_vec(d_toks)
        score = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
        scored.append((float(score), str(entry["helper_name"]), entry))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = scored[: max(1, min(int(top_k), len(scored)))]
    selected_doc = "\n".join(item[2]["doc_block"] for item in chosen)
    selected_meta = [
        {"helper_name": item[1], "tfidf_cosine": round(item[0], 4)}
        for item in chosen
    ]
    return selected_doc, selected_meta


# ==============================================================================
# 2. Dense OS-Isolated Visible-Only Execution Tracer (<= 480 chars, ZERO hidden leak)
# ==============================================================================

_DENSE_VISIBLE_TRACE_WORKER = r"""
import builtins, contextlib, copy, io, json, sys, time, traceback, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "type", "object", "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    entrypoint = str(payload.get("entrypoint", "solve"))
    inputs = list(payload.get("inputs") or [])
    code_lines = code.splitlines()

    non_none_calls = {}
    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    if callable(v):
                        def _wrap(fn, fn_name):
                            def _wrapped(*args, **kwargs):
                                out = fn(*args, **kwargs)
                                if out is not None:
                                    non_none_calls[fn_name] = non_none_calls.get(fn_name, 0) + 1
                                return out
                            return _wrapped
                        setattr(concept_mod, k, _wrap(v, k))
                    else:
                        setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"concept_lib_exec:{type(exc).__name__}:{exc}"}))
            return

    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__candidate__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        tb = traceback.extract_tb(exc.__traceback__)
        ln = tb[-1].lineno if tb else 0
        src_ln = code_lines[ln - 1].strip() if (1 <= ln <= len(code_lines)) else ""
        print(json.dumps({
            "ok": False,
            "error": f"compile_exec:{type(exc).__name__}:{exc}",
            "lineno": ln,
            "src_line": src_ln[:100],
        }))
        return

    fn = ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"missing_entrypoint:{entrypoint}"}))
        return

    outputs = []
    for idx, inp in enumerate(inputs):
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                res = fn(copy.deepcopy(inp))
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            json.dumps(res)
            outputs.append({"idx": idx, "ok_exec": True, "actual": res, "ms": ms, "err": "", "lineno": 0, "src_line": ""})
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tb = traceback.extract_tb(exc.__traceback__)
            cand_frames = [f for f in tb if f.filename == "<candidate>"]
            f_hit = cand_frames[-1] if cand_frames else (tb[-1] if tb else None)
            ln = int(f_hit.lineno) if (f_hit and f_hit.lineno) else 0
            src_ln = code_lines[ln - 1].strip() if (f_hit and f_hit.filename == "<candidate>" and 1 <= ln <= len(code_lines)) else ""
            where = f_hit.filename if f_hit else ""
            outputs.append({
                "idx": idx,
                "ok_exec": False,
                "actual": None,
                "ms": ms,
                "err": f"{type(exc).__name__}: {exc}",
                "lineno": ln,
                "src_line": src_ln[:90],
                "where": where,
            })

    print(json.dumps({"ok": True, "outputs": outputs, "concept_non_none_calls": non_none_calls}, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


def _compact_json(obj: Any, limit: int = 90) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + "..."


def _structured_diff(actual: Any, expected: Any) -> str:
    if isinstance(actual, dict) and isinstance(expected, dict):
        diffs: list[str] = []
        for k in expected:
            if k not in actual:
                diffs.append(f"missing_key '{k}'(exp={_compact_json(expected[k], 45)})")
            elif actual[k] != expected[k]:
                diffs.append(f"key '{k}': got={_compact_json(actual[k], 55)} exp={_compact_json(expected[k], 55)}")
        extra = [k for k in actual if k not in expected]
        if extra:
            diffs.append(f"extra_keys={extra}")
        if diffs:
            return "; ".join(diffs[:2])
    return f"got={_compact_json(actual, 75)} exp={_compact_json(expected, 75)}"


def evaluate_visible_dense_trace(
    task: SpecTask,
    candidate_code: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    timeout_sec: float = 3.0,
    max_memory_mb: int = 512,
) -> dict[str, Any]:
    """Evaluate strictly on the 4 visible examples and return a rich <=480-char diagnostic trace (ZERO hidden access)."""
    v = task.view
    n_vis = len(v.visible_examples)
    if not candidate_code or "def solve" not in candidate_code:
        return {
            "passed_visible": False,
            "ast_ok": False,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": "NO_CODE: No valid ```python``` block defining `def solve(x):` was extracted.",
            "case_statuses": ["NO_CODE"] * n_vis,
        }

    ok_ast, r_ast = audit_rsi_candidate_ast(
        candidate_code,
        allow_concept_lib=bool(concept_lib_code.strip()),
        forbid_memorization=True,
    )
    if not ok_ast:
        return {
            "passed_visible": False,
            "ast_ok": False,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": f"AST_SHIELD_REJECT: {r_ast}"[:MAX_DENSE_TRACE_CHARS],
            "case_statuses": ["AST_REJECT"] * n_vis,
        }

    res = executor.execute_python_json(
        _DENSE_VISIBLE_TRACE_WORKER,
        payload={
            "code": candidate_code,
            "concept_lib_code": concept_lib_code,
            "entrypoint": v.entrypoint,
            "inputs": [ex.inp for ex in v.visible_examples],
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=int(max_memory_mb),
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if res.timed_out:
        return {
            "passed_visible": False,
            "ast_ok": True,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": True,
            "max_case_ms": float(timeout_sec) * 1000.0,
            "total_ms": float(timeout_sec) * 1000.0,
            "called_concepts_non_none": [],
            "trace_text": "TIMEOUT(>3.0s) on visible examples! PERF_WARN: likely O(N^2), infinite loop, or expanding large counts/ranges; switch to O(N log N)/O(N) or run-level processing.",
            "case_statuses": ["TIMEOUT"] * n_vis,
        }
    if not res.ok or not isinstance(res.parsed_json, dict):
        err_s = (res.stderr or "sandbox_exec_error").strip()[:260]
        return {
            "passed_visible": False,
            "ast_ok": True,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": f"EXEC_CRASH: {err_s}"[:MAX_DENSE_TRACE_CHARS],
            "case_statuses": ["CRASH"] * n_vis,
        }

    pj = res.parsed_json
    if not bool(pj.get("ok", False)):
        ln = int(pj.get("lineno") or 0)
        src_ln = str(pj.get("src_line") or "")
        msg = f"LOAD_ERR: {pj.get('error', 'unknown')}"
        if ln > 0:
            msg += f" @L{ln} `{src_ln}`"
        return {
            "passed_visible": False,
            "ast_ok": True,
            "visible_passed": 0,
            "visible_total": n_vis,
            "timed_out": False,
            "max_case_ms": 0.0,
            "total_ms": 0.0,
            "called_concepts_non_none": [],
            "trace_text": msg[:MAX_DENSE_TRACE_CHARS],
            "case_statuses": ["LOAD_ERR"] * n_vis,
        }

    outs = list(pj.get("outputs") or [])
    calls = {str(k): int(val) for k, val in (pj.get("concept_non_none_calls") or {}).items() if int(val) > 0}
    vis_ok = 0
    max_ms = 0.0
    total_ms = 0.0
    case_statuses: list[str] = []
    fail_notes: list[str] = []

    for ex, row in zip(v.visible_examples, outs):
        idx = int(row.get("idx", 0))
        ms = float(row.get("ms", 0.0))
        max_ms = max(max_ms, ms)
        total_ms += ms
        if not bool(row.get("ok_exec", False)):
            case_statuses.append(f"c{idx}:ERR")
            ln = int(row.get("lineno") or 0)
            src_ln = str(row.get("src_line") or "")
            where = str(row.get("where") or "")
            loc = f"@{where}:L{ln} `{src_ln}`" if ln > 0 else ""
            fail_notes.append(f"c{idx}:ERR({row.get('err', '')} {loc}) inp={_compact_json(ex.inp, 70)}")
        else:
            act = row.get("actual")
            if act == ex.out and type(act) is type(ex.out):
                vis_ok += 1
                case_statuses.append(f"c{idx}:PASS({ms:.1f}ms)")
            else:
                case_statuses.append(f"c{idx}:DIFF")
                diff_s = _structured_diff(act, ex.out)
                fail_notes.append(f"c{idx}:DIFF inp={_compact_json(ex.inp, 65)} -> {diff_s}")

    header = f"Visible {vis_ok}/{n_vis} [{', '.join(case_statuses)}]."
    perf_warn = " PERF_WARN: slow visible case (>300ms); optimize complexity." if max_ms > 300.0 else ""
    details = " | ".join(fail_notes[:2])
    trace_text = f"{header}{perf_warn} {details}".strip()
    if len(trace_text) > MAX_DENSE_TRACE_CHARS:
        trace_text = trace_text[: MAX_DENSE_TRACE_CHARS - 3].rstrip() + "..."

    return {
        "passed_visible": (vis_ok == n_vis),
        "ast_ok": True,
        "visible_passed": vis_ok,
        "visible_total": n_vis,
        "timed_out": False,
        "max_case_ms": round(max_ms, 2),
        "total_ms": round(total_ms, 2),
        "called_concepts_non_none": sorted(calls.keys()),
        "trace_text": trace_text,
        "case_statuses": case_statuses,
    }


# ==============================================================================
# 3. Staged Decomposition & AlphaEvolve Evolutionary Mutation Prompt Builders
# ==============================================================================

_GEN0_ANGLES: tuple[str, ...] = (
    "Angle: Clean step-by-step decomposition of every rule and edge case.",
    "Angle: Check whether any `concept_lib` helper matches a subproblem (strictly matching its documented schema) and adapt inputs/outputs cleanly.",
    "Angle: Pay extra attention to ordering, invalid inputs, tie-breaks, empty/boundary cases, and exact return types.",
    "Angle: Prioritize optimal time complexity (O(N log N) or O(N) / run-level processing without expanding huge counts).",
)


def _format_task_spec_block(task: SpecTask, full_contract_doc: str) -> str:
    v = task.view
    ex_lines = [
        f"  Example {i + 1}: solve({json.dumps(e.inp, ensure_ascii=False, separators=(',', ':'))}) == "
        f"{json.dumps(e.out, ensure_ascii=False, separators=(',', ':'))}"
        for i, e in enumerate(v.visible_examples)
    ]
    parts = [
        f"Task: Implement `def {v.entrypoint}(x):` with schema `{v.input_schema}`.",
        "",
        "Full Specification:",
        v.spec_text.strip(),
        "",
        "Visible Examples:",
        *ex_lines,
    ]
    if getattr(v, "z3_property_hint", ""):
        parts.extend(["", f"Formal invariant: {v.z3_property_hint.strip()}"])
    if full_contract_doc.strip():
        parts.extend(
            [
                "",
                "Available `concept_lib` helpers (`import concept_lib`, FULL contracts — only call if schema matches or after exact input adaptation):",
                full_contract_doc.strip(),
            ]
        )
    return "\n".join(parts)


def _strip_comments_if_long(code: str, max_chars: int = 1600) -> str:
    s = str(code or "").strip()
    if len(s) <= max_chars:
        return s
    lines = [ln for ln in s.splitlines() if not ln.strip().startswith("#")]
    s2 = "\n".join(lines).strip()
    if len(s2) <= max_chars:
        return s2
    return s2[: max_chars - 3].rstrip() + "..."


def build_gen0_prompts(task: SpecTask, selected_contract_doc: str) -> list[str]:
    base = _format_task_spec_block(task, selected_contract_doc)
    out: list[str] = []
    for angle in _GEN0_ANGLES:
        out.append(
            f"{base}\n\n{angle}\n"
            "Write <= 3 short bullet points (no prose), then ONE concise comment-free ```python ... ``` block defining `def solve(x):`."
        )
    return out


def build_evolve_generation_prompts(
    task: SpecTask,
    selected_contract_doc: str,
    elites: Sequence[dict[str, Any]],
    *,
    stagnated: bool,
) -> list[str]:
    """Build N=4 evolutionary prompts: 2 failure-driven repair mutations + 2 alternative re-decompositions."""
    base = _format_task_spec_block(task, selected_contract_doc)
    e0 = elites[0]
    e1 = elites[1] if len(elites) >= 2 else elites[0]

    prompts: list[str] = []
    # Mutation 0: Targeted bug-fix repair on Elite 0
    prompts.append(
        f"{base}\n\n"
        f"Best previous attempt (passed {e0['visible_passed']}/{e0['visible_total']} visible):\n"
        f"```python\n{_strip_comments_if_long(e0['code'])}\n```\n"
        f"Execution trace: {e0['trace_text']}\n"
        "Repair mutation: Diagnose the exact defect in <= 3 short bullets, then output ONE corrected, concise, comment-free ```python ... ``` block defining `def solve(x):`."
    )
    # Mutation 1: Targeted repair on Elite 1 (or edge-case + complexity hardening on Elite 0)
    prompts.append(
        f"{base}\n\n"
        f"Alternative elite attempt (passed {e1['visible_passed']}/{e1['visible_total']} visible):\n"
        f"```python\n{_strip_comments_if_long(e1['code'])}\n```\n"
        f"Execution trace: {e1['trace_text']}\n"
        "Repair + hardening mutation: Fix every failing case and check edge cases & O(N log N)/O(N) complexity. "
        "Write <= 3 short bullets, then ONE concise comment-free ```python ... ``` block defining `def solve(x):`."
    )
    # Mutation 2: Fresh re-decomposition avoiding Elite 0's mistake (complexity / algorithmic pivot)
    stag_note = "Previous attempts stagnated; discard flawed assumptions and redesign cleanly from first principles." if stagnated else (
        "Try a cleaner algorithmic redesign from scratch that avoids the failure mode below."
    )
    prompts.append(
        f"{base}\n\n"
        f"Known pitfall from earlier attempt: {e0['trace_text']}\n"
        f"{stag_note}\n"
        "Re-decompose cleanly (exact data structure / DP / binary search / run-level processing). "
        "Write <= 3 short bullets, then ONE concise comment-free ```python ... ``` block defining `def solve(x):`."
    )
    # Mutation 3: Fresh re-decomposition emphasizing exact contract verification & schema checks
    prompts.append(
        f"{base}\n\n"
        f"Known pitfalls from earlier attempts:\n- Attempt A: {e0['trace_text']}\n- Attempt B: {e1['trace_text']}\n"
        "Redesign from scratch: verify every key name, operand order, invalid-input rule, and return type. "
        "Write <= 3 short bullets, then ONE concise comment-free ```python ... ``` block defining `def solve(x):`."
    )
    return prompts


# ==============================================================================
# 3B. 3-Lock Execution-Based Differential Testing & Property Self-Test (100% Domain-Agnostic)
# ==============================================================================

_DIFF_ORACLE_VERIFY_WORKER = r"""
import builtins, contextlib, copy, io, json, sys, time, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "type", "object", "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    oracle_code = str(payload.get("oracle_code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    vis_inputs = list(payload.get("visible_inputs") or [])
    vis_expected = list(payload.get("visible_expected") or [])
    max_cases = int(payload.get("max_cases", 18))

    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception as exc:
            print(json.dumps({"oracle_valid": False, "visible_passed": 0, "error": f"concept_lib:{exc}"}))
            return

    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__oracle__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(oracle_code, "<oracle>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"oracle_valid": False, "visible_passed": 0, "error": f"oracle_exec:{type(exc).__name__}:{exc}"}))
        return

    ref_fn = ns.get("ref_solve")
    if not callable(ref_fn):
        print(json.dumps({"oracle_valid": False, "visible_passed": 0, "error": "missing_ref_solve"}))
        return

    vis_passed = 0
    vis_errors = []
    vis_seen = set()
    for idx, (inp, exp) in enumerate(zip(vis_inputs, vis_expected)):
        try:
            vis_seen.add(json.dumps(inp, sort_keys=True, separators=(",", ":")))
        except Exception:
            pass
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                act = ref_fn(copy.deepcopy(inp))
            json.dumps(act)
            if act == exp and type(act) is type(exp):
                vis_passed += 1
            else:
                vis_errors.append(f"c{idx}:diff")
        except Exception as exc:
            vis_errors.append(f"c{idx}:{type(exc).__name__}:{exc}")

    # LOCK 2 HARD GATE: Reject any oracle that fails even 1 visible example
    if vis_passed != len(vis_inputs):
        print(json.dumps({
            "oracle_valid": False,
            "visible_passed": vis_passed,
            "visible_total": len(vis_inputs),
            "error": "; ".join(vis_errors[:2]),
            "valid_test_pairs": [],
        }, ensure_ascii=False))
        return

    raw_cases = ns.get("TEST_CASES")
    if not isinstance(raw_cases, (list, tuple)):
        raw_cases = []

    valid_pairs = []
    seen = set(vis_seen)
    for tc in raw_cases:
        if len(valid_pairs) >= max_cases:
            break
        try:
            key = json.dumps(tc, sort_keys=True, separators=(",", ":"))
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                ref_out = ref_fn(copy.deepcopy(tc))
            if (time.perf_counter() - t0) > 0.5:
                continue
            json.dumps(ref_out)
            valid_pairs.append({"inp": tc, "expected": ref_out})
        except Exception:
            continue

    print(json.dumps({
        "oracle_valid": True,
        "visible_passed": vis_passed,
        "visible_total": len(vis_inputs),
        "raw_test_case_count": len(raw_cases),
        "valid_test_pairs": valid_pairs,
        "error": "",
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""

_DIFF_COMPARE_WORKER = r"""
import builtins, contextlib, copy, io, json, sys, time, traceback, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_safe_builtins(concept_mod):
    safe = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "type", "object", "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if root == "concept_lib":
            if concept_mod is not None:
                return concept_mod
            raise ImportError("concept_lib_not_provided")
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)
    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    entrypoint = str(payload.get("entrypoint", "solve"))
    pairs = list(payload.get("pairs") or [])

    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
            for k, v in c_ns.items():
                if not k.startswith("__"):
                    setattr(concept_mod, k, v)
            sys.modules["concept_lib"] = concept_mod
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"concept_lib:{exc}"}))
            return

    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__candidate__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"compile:{type(exc).__name__}:{exc}"}))
        return

    fn = ns.get(entrypoint)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"missing:{entrypoint}"}))
        return

    code_lines = code.splitlines()
    matched = 0
    counterexamples = []
    for idx, pair in enumerate(pairs):
        inp = pair["inp"]
        exp = pair["expected"]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                act = fn(copy.deepcopy(inp))
            json.dumps(act)
            if act == exp and type(act) is type(exp):
                matched += 1
            else:
                counterexamples.append({"idx": idx, "inp": inp, "got": act, "expected_by_ref": exp, "err": ""})
        except Exception as exc:
            tb = traceback.extract_tb(exc.__traceback__)
            cand_frames = [f for f in tb if f.filename == "<candidate>"]
            f_hit = cand_frames[-1] if cand_frames else (tb[-1] if tb else None)
            ln = int(f_hit.lineno) if (f_hit and f_hit.lineno) else 0
            src_ln = code_lines[ln - 1].strip() if (f_hit and f_hit.filename == "<candidate>" and 1 <= ln <= len(code_lines)) else ""
            counterexamples.append({
                "idx": idx,
                "inp": inp,
                "got": None,
                "expected_by_ref": exp,
                "err": f"{type(exc).__name__}: {exc} @L{ln} `{src_ln[:80]}`",
            })

    print(json.dumps({
        "ok": True,
        "matched": matched,
        "total": len(pairs),
        "counterexamples": counterexamples,
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


def _extract_oracle_code(raw_text: str) -> str:
    """Extract the Python fenced block defining `def ref_solve` (and `TEST_CASES`)."""
    text = str(raw_text or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(blocks):
        if "def ref_solve" in blk:
            return blk.strip()
    if blocks:
        return blocks[-1].strip()
    return extract_code_after_think(raw_text, prefer_solve=False)


def build_diff_oracle_prompts(task: SpecTask, selected_contract_doc: str) -> list[str]:
    """Lock 1: Build N=2 independent prompts to generate brute-force `ref_solve(x)` + coverage `TEST_CASES`."""
    base = _format_task_spec_block(task, selected_contract_doc)
    p0 = (
        f"{base}\n\n"
        "Differential Testing Oracle (Angle A — Spec Coverage & Brute-Force Oracle):\n"
        "Write ONE concise comment-free ```python ... ``` block containing:\n"
        "1. `def ref_solve(x):` implementing the specification directly/simply for small inputs (clarity and 100% accuracy over speed).\n"
        "2. `TEST_CASES = [...]` with 12-15 small inputs covering EVERY operator/command in the spec, empty/zero/all-zero/negative/invalid inputs, "
        "single-element cases, different lengths, boundary ties, and multi-step combinations."
    )
    p1 = (
        f"{base}\n\n"
        "Differential Testing Oracle (Angle B — Adversarial Corner-Case Oracle):\n"
        "Write ONE concise comment-free ```python ... ``` block containing:\n"
        "1. `def ref_solve(x):` as an independent straightforward reference oracle from first principles for small inputs.\n"
        "2. `TEST_CASES = [...]` with 12-15 tricky small inputs designed to expose off-by-one errors, missing DP skip branches, "
        "canonicalization/modulo ordering bugs, unused operations from the spec, and duplicate/adjacent boundary cases."
    )
    return [p0, p1]


def verify_diff_oracle_and_extract_cases(
    task: SpecTask,
    oracle_code: str,
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    timeout_sec: float = 4.0,
    max_memory_mb: int = 512,
) -> dict[str, Any]:
    """Lock 2: Hard-gate oracle on 4/4 visible examples in OS sandbox; extract valid `(inp, ref_out)` pairs only if 4/4."""
    v = task.view
    if not oracle_code or "def ref_solve" not in oracle_code:
        return {"oracle_valid": False, "visible_passed": 0, "visible_total": len(v.visible_examples), "error": "no_ref_solve", "valid_test_pairs": []}

    ok_ast, r_ast = audit_rsi_candidate_ast(
        oracle_code,
        allow_concept_lib=bool(concept_lib_code.strip()),
        forbid_memorization=False,
    )
    if not ok_ast:
        return {"oracle_valid": False, "visible_passed": 0, "visible_total": len(v.visible_examples), "error": f"ast_reject:{r_ast}", "valid_test_pairs": []}

    res = executor.execute_python_json(
        _DIFF_ORACLE_VERIFY_WORKER,
        payload={
            "oracle_code": oracle_code,
            "concept_lib_code": concept_lib_code,
            "visible_inputs": [ex.inp for ex in v.visible_examples],
            "visible_expected": [ex.out for ex in v.visible_examples],
            "max_cases": 18,
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=int(max_memory_mb),
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if res.timed_out:
        return {"oracle_valid": False, "visible_passed": 0, "visible_total": len(v.visible_examples), "error": "oracle_timeout", "valid_test_pairs": []}
    if not res.ok or not isinstance(res.parsed_json, dict):
        return {"oracle_valid": False, "visible_passed": 0, "visible_total": len(v.visible_examples), "error": f"oracle_crash:{(res.stderr or '')[:160]}", "valid_test_pairs": []}
    return res.parsed_json


def evaluate_candidate_on_diff_cases(
    task: SpecTask,
    candidate_code: str,
    valid_pairs: Sequence[dict[str, Any]],
    *,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
    timeout_sec: float = 3.0,
    max_memory_mb: int = 512,
) -> dict[str, Any]:
    """Lock 3: Execute candidate `solve(x)` on verified oracle test pairs in OS sandbox and collect concrete counterexamples."""
    total = len(valid_pairs)
    if total == 0:
        return {"ok": True, "matched": 0, "total": 0, "counterexamples": []}
    if not candidate_code or "def solve" not in candidate_code:
        return {"ok": False, "matched": 0, "total": total, "counterexamples": [], "error": "no_code"}

    ok_ast, r_ast = audit_rsi_candidate_ast(
        candidate_code,
        allow_concept_lib=bool(concept_lib_code.strip()),
        forbid_memorization=True,
    )
    if not ok_ast:
        return {"ok": False, "matched": 0, "total": total, "counterexamples": [], "error": f"ast_reject:{r_ast}"}

    res = executor.execute_python_json(
        _DIFF_COMPARE_WORKER,
        payload={
            "code": candidate_code,
            "concept_lib_code": concept_lib_code,
            "entrypoint": task.view.entrypoint,
            "pairs": list(valid_pairs),
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=int(max_memory_mb),
            max_processes=2,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if res.timed_out:
        return {"ok": False, "matched": 0, "total": total, "counterexamples": [], "error": "diff_timeout"}
    if not res.ok or not isinstance(res.parsed_json, dict):
        return {"ok": False, "matched": 0, "total": total, "counterexamples": [], "error": f"diff_crash:{(res.stderr or '')[:160]}"}
    return res.parsed_json


def build_diff_repair_prompts(
    task: SpecTask,
    selected_contract_doc: str,
    orig_code: str,
    counterexamples: Sequence[dict[str, Any]],
) -> list[str]:
    """Lock 3 Repair: Build N=4 targeted repair prompts given concrete differential counterexamples."""
    base = _format_task_spec_block(task, selected_contract_doc)
    clean_code = _strip_comments_if_long(orig_code, max_chars=2200)
    ce_lines: list[str] = []
    for i, ce in enumerate(counterexamples[:3], 1):
        inp_s = _compact_json(ce.get("inp"), 130)
        exp_s = _compact_json(ce.get("expected_by_ref"), 110)
        if ce.get("err"):
            ce_lines.append(f"  Counterexample {i}: inp={inp_s} -> EXCEPTION `{ce['err']}` | expected_by_oracle={exp_s}")
        else:
            got_s = _compact_json(ce.get("got"), 110)
            ce_lines.append(f"  Counterexample {i}: inp={inp_s} -> got={got_s} | expected_by_oracle={exp_s}")
    ce_block = "\n".join(ce_lines)

    angles = (
        "Fix the exact bug causing the counterexample(s) above with minimal surgical changes while keeping all 4 visible examples passing.",
        "Fix the counterexample(s) AND double-check all related operations, boundary conditions, and canonicalization order.",
        "Fix the counterexample(s) AND ensure O(N log N)/O(N) worst-case complexity with no redundant loops.",
        "Carefully trace each counterexample step-by-step against the specification, fix the root cause, and verify exact return types.",
    )
    prompts: list[str] = []
    for angle in angles:
        prompts.append(
            f"{base}\n\n"
            "Current candidate (passed all 4 visible examples, but FAILED verified differential tests):\n"
            f"```python\n{clean_code}\n```\n"
            f"Concrete counterexamples from 4/4-verified reference oracle:\n{ce_block}\n"
            f"{angle}\n"
            "Write <= 3 short bullets, then ONE concise comment-free ```python ... ``` block defining `def solve(x):`."
        )
    return prompts


def _candidate_rank_key(cand: dict[str, Any]) -> tuple[int, int, int, int, int, int, float]:
    return (
        1 if cand["passed_visible"] else 0,
        int(cand["visible_passed"]),
        1 if cand["ast_ok"] else 0,
        0 if cand["timed_out"] else 1,
        1 if float(cand["max_case_ms"]) <= EARLY_EXIT_MAX_CASE_MS else 0,
        1 if bool(cand.get("called_concepts_non_none")) else 0,
        -float(cand["total_ms"]),
    )


# ==============================================================================
# 4. Per-Task Isolated GPU Worker (Zero Cross-Task CUDA Fragmentation, 100% OS Reclamation)
# ==============================================================================


def _generate_with_transient_cuda_retry(*args: Any, max_retries: int = 1, **kwargs: Any) -> dict[str, Any]:
    """Retry once with `batch_size=1` after 5s cooldown on transient Windows WDDM CUDA errors or bs>1 StaticCache deadlock."""
    attempt = 0
    call_kwargs = dict(kwargs)
    if int(call_kwargs.get("batch_size", 1)) > 1:
        call_kwargs["timeout_sec"] = min(float(call_kwargs.get("timeout_sec", 900.0)), 270.0)
    while True:
        try:
            return generate_with_local_model_in_subprocess(*args, **call_kwargs)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            msg = str(exc)
            is_recoverable = (
                isinstance(exc, subprocess.TimeoutExpired)
                or ("CUDA error" in msg)
                or ("cudaError" in msg)
                or ("AcceleratorError" in msg)
            )
            if is_recoverable and attempt < max_retries:
                attempt += 1
                prev_bs = int(call_kwargs.get("batch_size", 1))
                call_kwargs["batch_size"] = 1
                call_kwargs["timeout_sec"] = max(float(kwargs.get("timeout_sec", 600.0)), 480.0)
                print(
                    f"    [WARN] Recoverable GPU failure ({type(exc).__name__}: {msg[:110]}); "
                    f"cooling down 5s and retrying with batch_size=1 (was {prev_bs}) ({attempt}/{max_retries})...",
                    flush=True,
                )
                time.sleep(5.0)
                continue
            raise


def _run_proto_single_task_worker(payload: dict[str, Any]) -> dict[str, Any]:
    t_task = time.perf_counter()
    model_name = str(payload["model_name"])
    step1_path = Path(payload["step1_path"])
    tid = str(payload["task_id"])
    t_idx = int(payload["task_index"])
    n_tasks = int(payload["total_tasks"])
    seed = int(payload["seed"])
    max_generations = int(payload["max_generations"])
    pop_size = int(payload["pop_size"])
    infer_batch_size = int(payload.get("infer_batch_size", 2))
    max_new_tokens = int(payload["max_new_tokens"])
    top_k_helpers = int(payload.get("top_k_helpers", DEFAULT_TOP_K_HELPERS))
    max_input_tokens = int(payload.get("max_input_tokens", DEFAULT_MAX_INPUT_TOKENS))

    split = load_compositional_spec_arena()
    train_16 = list(split.train_tasks)
    holdout_24 = list(split.holdout_tasks)
    train_by_id = {t.view.task_id: t for t in train_16}
    task = train_by_id[tid]

    tier0_concept_lib, tier0_names, wrapped_kwargs_names = extract_tier0_concept_lib_from_step1(step1_path)
    helper_entries = build_full_contract_entries(tier0_concept_lib, train_16)
    selected_contract_doc, selected_meta = select_top_k_concept_docs(task, helper_entries, top_k=top_k_helpers)

    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)

    emitted_prompts: list[str] = []
    peak_proc_mb = 0.0
    peak_gpu_mb = read_nvidia_smi_vram_mb()
    total_gen_tokens = 0
    total_gen_sec = 0.0
    max_prompt_chars_seen = 0
    max_prompt_tokens_approx = 0
    trunc_count_evo = 0
    total_cands_evo = 0
    type_err_count_evo = 0
    trunc_count_diff = 0
    total_cands_diff = 0
    type_err_count_diff = 0

    with AirGapGuard() as airgap:
        sel_names = [m["helper_name"] for m in selected_meta]
        print(
            f"\n[Task {t_idx + 1}/{n_tasks}: {tid}] Starting v3 synthesis ({model_name} | "
            f"N={pop_size}, bs={infer_batch_size}, max_new={max_new_tokens}, top{top_k_helpers}={sel_names}, "
            f"doc_chars={len(selected_contract_doc)})...",
            flush=True,
        )

        archive: list[dict[str, Any]] = []
        seen_code_hashes: set[str] = set()
        gen_logs: list[dict[str, Any]] = []
        gen_vis_progression: list[int] = []
        adopted_cand: dict[str, Any] | None = None
        orig_pre_diff_cand: dict[str, Any] | None = None
        early_exit_gen: int | None = None
        diff_testing_log: dict[str, Any] = {
            "triggered": False,
            "lock2_valid_oracle_count": 0,
            "oracles": [],
            "valid_test_case_count": 0,
            "orig_diff_matched": 0,
            "counterexample_count": 0,
            "counterexamples": [],
            "repair_triggered": False,
            "repair_adopted": False,
            "adopted_diff_matched": 0,
            "repair_candidates": [],
        }

        for gen in range(max_generations):
            if gen == 0:
                prompts = build_gen0_prompts(task, selected_contract_doc)
                temps = [0.6] * pop_size
            else:
                elites = sorted(archive, key=_candidate_rank_key, reverse=True)[:2]
                stagnated = (len(gen_vis_progression) >= 2 and gen_vis_progression[-1] <= gen_vis_progression[-2])
                prompts = build_evolve_generation_prompts(task, selected_contract_doc, elites, stagnated=stagnated)
                temps = [0.4, 0.4, 0.7, 0.7]

            for pr in prompts:
                if len(pr) > max_prompt_chars_seen:
                    max_prompt_chars_seen = len(pr)
                approx_toks = max(1, len(pr) // 3)
                if approx_toks > max_prompt_tokens_approx:
                    max_prompt_tokens_approx = approx_toks
            emitted_prompts.extend(prompts)

            gen_rep = _generate_with_transient_cuda_retry(
                model_name,
                prompts,
                adapter_dir=None,
                temperatures=temps,
                max_new_tokens=max_new_tokens,
                batch_size=infer_batch_size,
                seed=seed + t_idx * 100 + gen * 17,
                system_prompt=PROTO_EVOLVE_SYSTEM_PROMPT,
                quantize_4bit=True,
                stop_on_closed_fence=True,
                require_after_think=False,
                max_thinking_tokens=None,
                max_input_tokens=max_input_tokens,
                timeout_sec=900.0,
            )

            vm = gen_rep.get("vram_mb") or {}
            peak_proc_mb = max(peak_proc_mb, float(vm.get("peak_torch_allocated_mb", 0.0)))
            peak_gpu_mb = max(peak_gpu_mb, float(vm.get("peak_nvidia_smi_mb", 0.0)))
            total_gen_tokens += int(gen_rep.get("total_generated_tokens", 0))
            total_gen_sec += float(gen_rep.get("generation_elapsed_sec", 0.0))

            raws = list(gen_rep.get("outputs") or [""] * pop_size)
            tok_cnts = list(gen_rep.get("output_token_counts") or [0] * pop_size)

            gen_cands: list[dict[str, Any]] = []
            for c_i, (raw, ntok) in enumerate(zip(raws, tok_cnts)):
                code = extract_code_after_think(str(raw or ""), prefer_solve=True)
                code = normalize_concept_lib_import(code, tier0_concept_lib) if code else ""
                tr = evaluate_visible_dense_trace(
                    task,
                    code,
                    concept_lib_code=tier0_concept_lib,
                    executor=executor,
                    timeout_sec=3.0,
                    max_memory_mb=512,
                )
                total_cands_evo += 1
                if int(ntok) >= max_new_tokens:
                    trunc_count_evo += 1
                if "TypeError:" in str(tr["trace_text"]):
                    type_err_count_evo += 1

                cand = {
                    "gen": gen,
                    "idx": c_i,
                    "tokens": int(ntok),
                    "code": code,
                    "passed_visible": bool(tr["passed_visible"]),
                    "ast_ok": bool(tr["ast_ok"]),
                    "visible_passed": int(tr["visible_passed"]),
                    "visible_total": int(tr["visible_total"]),
                    "timed_out": bool(tr["timed_out"]),
                    "max_case_ms": float(tr["max_case_ms"]),
                    "total_ms": float(tr["total_ms"]),
                    "called_concepts_non_none": list(tr["called_concepts_non_none"]),
                    "trace_text": str(tr["trace_text"]),
                }
                gen_cands.append(cand)
                ch = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:16] if code.strip() else f"empty_{gen}_{c_i}"
                if ch not in seen_code_hashes:
                    seen_code_hashes.add(ch)
                    archive.append(cand)

            best_gen_vis = max(c["visible_passed"] for c in gen_cands)
            gen_vis_progression.append(int(best_gen_vis))
            gen_logs.append(
                {
                    "gen": gen,
                    "best_visible_passed": best_gen_vis,
                    "tokens_per_sec": gen_rep.get("tokens_per_sec"),
                    "elapsed_sec": gen_rep.get("elapsed_sec"),
                    "candidates": [
                        {
                            "idx": c["idx"],
                            "tokens": c["tokens"],
                            "visible_passed": c["visible_passed"],
                            "max_case_ms": c["max_case_ms"],
                            "called_concepts_non_none": c["called_concepts_non_none"],
                            "trace_text": c["trace_text"],
                        }
                        for c in gen_cands
                    ],
                }
            )
            print(
                f"    Gen {gen}: vis={[c['visible_passed'] for c in gen_cands]} | "
                f"max_ms={[c['max_case_ms'] for c in gen_cands]} | "
                f"toks={[c['tokens'] for c in gen_cands]} | "
                f"clib={[c['called_concepts_non_none'] for c in gen_cands]} | "
                f"tok/s={gen_rep.get('tokens_per_sec')} | gpu_peak={peak_gpu_mb} MiB",
                flush=True,
            )

            # Tightened early-exit gate: 4/4 visible AND max_case_ms <= 300ms (matches PERF_WARN)
            passing_vis = [
                c for c in gen_cands
                if c["passed_visible"] and float(c["max_case_ms"]) <= EARLY_EXIT_MAX_CASE_MS
            ]
            if passing_vis:
                orig_cand = sorted(passing_vis, key=_candidate_rank_key, reverse=True)[0]
                orig_pre_diff_cand = orig_cand
                early_exit_gen = gen

                # ==================================================================
                # LOCK 1: Independent Brute-Force Oracle + Coverage TEST_CASES (N=2)
                # ==================================================================
                oracle_prompts = build_diff_oracle_prompts(task, selected_contract_doc)
                for pr in oracle_prompts:
                    if len(pr) > max_prompt_chars_seen:
                        max_prompt_chars_seen = len(pr)
                    approx_toks = max(1, len(pr) // 3)
                    if approx_toks > max_prompt_tokens_approx:
                        max_prompt_tokens_approx = approx_toks
                emitted_prompts.extend(oracle_prompts)

                oracle_rep = _generate_with_transient_cuda_retry(
                    model_name,
                    oracle_prompts,
                    adapter_dir=None,
                    temperatures=[0.3, 0.3],
                    max_new_tokens=max_new_tokens,
                    batch_size=min(2, infer_batch_size),
                    seed=seed + t_idx * 100 + 83,
                    system_prompt=DIFF_ORACLE_SYSTEM_PROMPT,
                    quantize_4bit=True,
                    stop_on_closed_fence=True,
                    require_after_think=False,
                    max_thinking_tokens=None,
                    max_input_tokens=max_input_tokens,
                    timeout_sec=600.0,
                )
                ovm = oracle_rep.get("vram_mb") or {}
                peak_proc_mb = max(peak_proc_mb, float(ovm.get("peak_torch_allocated_mb", 0.0)))
                peak_gpu_mb = max(peak_gpu_mb, float(ovm.get("peak_nvidia_smi_mb", 0.0)))
                total_gen_tokens += int(oracle_rep.get("total_generated_tokens", 0))
                total_gen_sec += float(oracle_rep.get("generation_elapsed_sec", 0.0))

                o_raws = list(oracle_rep.get("outputs") or ["", ""])
                o_toks = list(oracle_rep.get("output_token_counts") or [0, 0])

                # ==================================================================
                # LOCK 2: False-Counterexample Shield (HARD 4/4 Visible Gate on ref_solve)
                # ==================================================================
                oracle_summaries: list[dict[str, Any]] = []
                valid_oracles: list[dict[str, Any]] = []
                for o_i, (oraw, ontok) in enumerate(zip(o_raws, o_toks)):
                    total_cands_diff += 1
                    if int(ontok) >= max_new_tokens:
                        trunc_count_diff += 1
                    ocode = _extract_oracle_code(str(oraw or ""))
                    ocode = normalize_concept_lib_import(ocode, tier0_concept_lib) if ocode else ""
                    vr = verify_diff_oracle_and_extract_cases(
                        task,
                        ocode,
                        concept_lib_code=tier0_concept_lib,
                        executor=executor,
                        timeout_sec=4.0,
                        max_memory_mb=512,
                    )
                    o_valid = bool(vr.get("oracle_valid", False))
                    v_pairs = list(vr.get("valid_test_pairs") or [])
                    oracle_summaries.append(
                        {
                            "idx": o_i,
                            "tokens": int(ontok),
                            "oracle_valid": o_valid,
                            "visible_passed": int(vr.get("visible_passed", 0)),
                            "valid_test_case_count": len(v_pairs),
                            "error": str(vr.get("error", "")),
                        }
                    )
                    if o_valid and v_pairs:
                        valid_oracles.append({"idx": o_i, "code": ocode, "pairs": v_pairs})

                # Select verified test pairs: if 2 valid oracles exist, cross-check agreement on union (zero false counterexamples)
                verified_pairs: list[dict[str, Any]] = []
                if len(valid_oracles) == 1:
                    verified_pairs = list(valid_oracles[0]["pairs"])[:18]
                elif len(valid_oracles) >= 2:
                    # Pool unique cases from both valid oracles; cross-verify via oracle 0 & oracle 1 consensus
                    pooled_inps: list[Any] = []
                    seen_keys: set[str] = set()
                    for vo in valid_oracles:
                        for pair in vo["pairs"]:
                            k = json.dumps(pair["inp"], sort_keys=True, separators=(",", ":"))
                            if k not in seen_keys:
                                seen_keys.add(k)
                                pooled_inps.append(pair["inp"])
                    pooled_inps = pooled_inps[:24]
                    # Evaluate both valid oracles on pooled_inps and keep consensus cases
                    def _eval_oracle_on_inputs(o_code: str, inps: list[Any]) -> dict[int, tuple[bool, Any]]:
                        r_ev = executor.execute_python_json(
                            _DENSE_VISIBLE_TRACE_WORKER,
                            payload={
                                "code": o_code,
                                "concept_lib_code": tier0_concept_lib,
                                "entrypoint": "ref_solve",
                                "inputs": inps,
                            },
                            policy=SandboxPolicy(timeout_sec=4.0, max_memory_mb=512, max_processes=2, allow_network=False, trusted_solver_worker=True),
                            use_solver_venv=False,
                        )
                        out_map: dict[int, tuple[bool, Any]] = {}
                        if r_ev.ok and isinstance(r_ev.parsed_json, dict) and r_ev.parsed_json.get("ok"):
                            for row in r_ev.parsed_json.get("outputs") or []:
                                out_map[int(row["idx"])] = (bool(row.get("ok_exec", False)), row.get("actual"))
                        return out_map

                    m0 = _eval_oracle_on_inputs(valid_oracles[0]["code"], pooled_inps)
                    m1 = _eval_oracle_on_inputs(valid_oracles[1]["code"], pooled_inps)
                    for idx_p, inp_p in enumerate(pooled_inps):
                        ok0, v0 = m0.get(idx_p, (False, None))
                        ok1, v1 = m1.get(idx_p, (False, None))
                        if ok0 and ok1 and v0 == v1 and type(v0) is type(v1):
                            verified_pairs.append({"inp": inp_p, "expected": v0})
                        if len(verified_pairs) >= 18:
                            break
                    if not verified_pairs:
                        # Fallback to the single oracle with more valid cases if cross-eval timed out
                        best_vo = max(valid_oracles, key=lambda x: len(x["pairs"]))
                        verified_pairs = list(best_vo["pairs"])[:18]

                # ==================================================================
                # LOCK 3: Real-Execution Differential Falsification & Targeted Repair
                # ==================================================================
                diff_res = evaluate_candidate_on_diff_cases(
                    task,
                    orig_cand["code"],
                    verified_pairs,
                    concept_lib_code=tier0_concept_lib,
                    executor=executor,
                    timeout_sec=3.0,
                    max_memory_mb=512,
                )
                orig_matched = int(diff_res.get("matched", 0))
                total_diff_cases = int(diff_res.get("total", len(verified_pairs)))
                counterexamples = list(diff_res.get("counterexamples") or [])

                repair_triggered = False
                repair_adopted = False
                adopted_matched = orig_matched
                repair_cand_summaries: list[dict[str, Any]] = []
                adopted_cand = orig_cand

                print(
                    f"    DiffTest(Gen {gen}): valid_oracles={len(valid_oracles)}/2 | "
                    f"cases={total_diff_cases} | orig_match={orig_matched}/{total_diff_cases} | "
                    f"counterexamples={len(counterexamples)} | tok/s={oracle_rep.get('tokens_per_sec')} | gpu_peak={peak_gpu_mb} MiB",
                    flush=True,
                )

                if total_diff_cases > 0 and counterexamples:
                    repair_triggered = True
                    rep_prompts = build_diff_repair_prompts(task, selected_contract_doc, orig_cand["code"], counterexamples)
                    for pr in rep_prompts:
                        if len(pr) > max_prompt_chars_seen:
                            max_prompt_chars_seen = len(pr)
                        approx_toks = max(1, len(pr) // 3)
                        if approx_toks > max_prompt_tokens_approx:
                            max_prompt_tokens_approx = approx_toks
                    emitted_prompts.extend(rep_prompts)

                    diff_rep = _generate_with_transient_cuda_retry(
                        model_name,
                        rep_prompts,
                        adapter_dir=None,
                        temperatures=[0.4, 0.4, 0.4, 0.4],
                        max_new_tokens=max_new_tokens,
                        batch_size=infer_batch_size,
                        seed=seed + t_idx * 100 + 97,
                        system_prompt=PROTO_EVOLVE_SYSTEM_PROMPT,
                        quantize_4bit=True,
                        stop_on_closed_fence=True,
                        require_after_think=False,
                        max_thinking_tokens=None,
                        max_input_tokens=max_input_tokens,
                        timeout_sec=900.0,
                    )
                    rvm = diff_rep.get("vram_mb") or {}
                    peak_proc_mb = max(peak_proc_mb, float(rvm.get("peak_torch_allocated_mb", 0.0)))
                    peak_gpu_mb = max(peak_gpu_mb, float(rvm.get("peak_nvidia_smi_mb", 0.0)))
                    total_gen_tokens += int(diff_rep.get("total_generated_tokens", 0))
                    total_gen_sec += float(diff_rep.get("generation_elapsed_sec", 0.0))

                    r_raws = list(diff_rep.get("outputs") or [""] * 4)
                    r_toks = list(diff_rep.get("output_token_counts") or [0] * 4)
                    strictly_better_cands: list[dict[str, Any]] = []
                    for r_i, (rraw, rntok) in enumerate(zip(r_raws, r_toks)):
                        total_cands_diff += 1
                        if int(rntok) >= max_new_tokens:
                            trunc_count_diff += 1
                        rcode = extract_code_after_think(str(rraw or ""), prefer_solve=True)
                        rcode = normalize_concept_lib_import(rcode, tier0_concept_lib) if rcode else ""
                        rtr = evaluate_visible_dense_trace(
                            task,
                            rcode,
                            concept_lib_code=tier0_concept_lib,
                            executor=executor,
                            timeout_sec=3.0,
                            max_memory_mb=512,
                        )
                        if "TypeError:" in str(rtr["trace_text"]):
                            type_err_count_diff += 1
                        if bool(rtr["passed_visible"]) and bool(rtr["ast_ok"]) and (not bool(rtr["timed_out"])) and float(rtr["max_case_ms"]) <= EARLY_EXIT_MAX_CASE_MS:
                            rdiff = evaluate_candidate_on_diff_cases(
                                task,
                                rcode,
                                verified_pairs,
                                concept_lib_code=tier0_concept_lib,
                                executor=executor,
                                timeout_sec=3.0,
                                max_memory_mb=512,
                            )
                            r_matched = int(rdiff.get("matched", 0))
                        else:
                            r_matched = -1

                        rcand = {
                            "gen": gen,
                            "idx": r_i,
                            "tokens": int(rntok),
                            "code": rcode,
                            "passed_visible": bool(rtr["passed_visible"]),
                            "ast_ok": bool(rtr["ast_ok"]),
                            "visible_passed": int(rtr["visible_passed"]),
                            "visible_total": int(rtr["visible_total"]),
                            "timed_out": bool(rtr["timed_out"]),
                            "max_case_ms": float(rtr["max_case_ms"]),
                            "total_ms": float(rtr["total_ms"]),
                            "called_concepts_non_none": list(rtr["called_concepts_non_none"]),
                            "trace_text": str(rtr["trace_text"]),
                            "diff_matched": r_matched,
                        }
                        repair_cand_summaries.append(
                            {
                                "idx": r_i,
                                "tokens": int(rntok),
                                "visible_passed": rcand["visible_passed"],
                                "max_case_ms": rcand["max_case_ms"],
                                "diff_matched": r_matched,
                                "called_concepts_non_none": rcand["called_concepts_non_none"],
                                "trace_text": rcand["trace_text"],
                            }
                        )
                        if r_matched > orig_matched:
                            strictly_better_cands.append(rcand)

                    if strictly_better_cands:
                        adopted_cand = sorted(
                            strictly_better_cands,
                            key=lambda c: (int(c["diff_matched"]), _candidate_rank_key(c)),
                            reverse=True,
                        )[0]
                        repair_adopted = True
                        adopted_matched = int(adopted_cand["diff_matched"])

                    print(
                        f"    DiffRepair(Gen {gen}): vis={[c['visible_passed'] for c in repair_cand_summaries]} | "
                        f"diff_match={[c['diff_matched'] for c in repair_cand_summaries]}/{total_diff_cases} (orig={orig_matched}) | "
                        f"toks={[c['tokens'] for c in repair_cand_summaries]} | adopted={repair_adopted} | "
                        f"tok/s={diff_rep.get('tokens_per_sec')} | gpu_peak={peak_gpu_mb} MiB",
                        flush=True,
                    )

                diff_testing_log = {
                    "triggered": True,
                    "original_gen": int(orig_cand["gen"]),
                    "original_tokens": int(orig_cand["tokens"]),
                    "original_code": orig_cand["code"],
                    "lock2_valid_oracle_count": len(valid_oracles),
                    "oracles": oracle_summaries,
                    "valid_test_case_count": total_diff_cases,
                    "orig_diff_matched": orig_matched,
                    "counterexample_count": len(counterexamples),
                    "counterexamples": [
                        {
                            "idx": ce.get("idx"),
                            "inp": _compact_json(ce.get("inp"), 160),
                            "got": _compact_json(ce.get("got"), 120),
                            "expected_by_ref": _compact_json(ce.get("expected_by_ref"), 120),
                            "err": ce.get("err", ""),
                        }
                        for ce in counterexamples[:5]
                    ],
                    "repair_triggered": repair_triggered,
                    "repair_adopted": repair_adopted,
                    "adopted_diff_matched": adopted_matched,
                    "repair_candidates": repair_cand_summaries,
                }
                break

        if adopted_cand is None:
            adopted_cand = sorted(archive, key=_candidate_rank_key, reverse=True)[0]

        # Post-hoc unforgeable grading strictly AFTER final adoption decision (ZERO feedback to generation)
        full_v = judge.verify_full(
            task,
            adopted_cand["code"] if (adopted_cand["code"] and "def solve" in adopted_cand["code"]) else "def solve(x):\n    return None\n",
            concept_lib_code=tier0_concept_lib,
            timeout_sec=3.0,
            max_memory_mb=512,
        )
        pre_repair_full_v_dict: dict[str, Any] | None = None
        if diff_testing_log.get("repair_adopted") and orig_pre_diff_cand is not None:
            pre_v = judge.verify_full(
                task,
                orig_pre_diff_cand["code"],
                concept_lib_code=tier0_concept_lib,
                timeout_sec=3.0,
                max_memory_mb=512,
            )
            pre_repair_full_v_dict = pre_v.to_dict()
            diff_testing_log["pre_repair_verify_full"] = pre_repair_full_v_dict
            diff_testing_log["post_repair_verify_full"] = full_v.to_dict()

        elapsed_task = round(time.perf_counter() - t_task, 2)
        if diff_testing_log["triggered"]:
            diff_tag = (
                f"oracle={diff_testing_log['lock2_valid_oracle_count']}/2,"
                f"ce={diff_testing_log['counterexample_count']},"
                f"diff_rep={diff_testing_log['repair_adopted']}"
            )
        else:
            diff_tag = "diff=skipped"
        if full_v.passed:
            anatomy = (
                f"SOLVED at Gen {adopted_cand['gen']} (early_exit={early_exit_gen}, {diff_tag}) | "
                f"vis={full_v.visible_passed}/4 hid={full_v.hidden_passed}/12 | "
                f"z3=({full_v.z3_checked},{full_v.z3_prop_ok}) | "
                f"concept_lib={full_v.called_concepts_non_none} | {full_v.elapsed_ms:.1f}ms"
            )
        else:
            anatomy = (
                f"UNSOLVED ({full_v.failure_category}, {diff_tag}) | best_gen={adopted_cand['gen']} | "
                f"vis={full_v.visible_passed}/4 hid={full_v.hidden_passed}/12 | "
                f"concept_lib={full_v.called_concepts_non_none} | "
                f"full_err={full_v.failure_summary} | vis_trace={adopted_cand['trace_text']}"
            )
        airgap_audit = airgap.to_audit_dict()

    leak_ok, leaks = verify_zero_spec_eval_leak(emitted_prompts, holdout_24)
    return {
        "task_report": {
            "task_id": tid,
            "tier": int(task.view.tier),
            "solved": bool(full_v.passed),
            "selected_top_helpers": selected_meta,
            "selected_contract_doc_chars": len(selected_contract_doc),
            "generations_used": len(gen_logs),
            "early_exit_gen": early_exit_gen,
            "gen_visible_progression": gen_vis_progression,
            "adopted_gen": int(adopted_cand["gen"]),
            "adopted_tokens": int(adopted_cand["tokens"]),
            "adopted_visible_trace": adopted_cand["trace_text"],
            "diff_testing": diff_testing_log,
            "final_adopted_code": adopted_cand["code"],
            "verify_full": full_v.to_dict(),
            "anatomy_summary": anatomy,
            "generations": gen_logs,
            "elapsed_sec": elapsed_task,
        },
        "peak_proc_mb": round(peak_proc_mb, 2),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "total_gen_tokens": int(total_gen_tokens),
        "total_gen_sec": round(total_gen_sec, 2),
        "max_prompt_chars_seen": int(max_prompt_chars_seen),
        "max_prompt_tokens_approx": int(max_prompt_tokens_approx),
        "prompts_audited": len(emitted_prompts),
        "eval_leak_zero": bool(leak_ok and len(leaks) == 0),
        "eval_leaks": leaks,
        "airgap_audit": airgap_audit,
        "tier0_names": tier0_names,
        "wrapped_kwargs_names": wrapped_kwargs_names,
        "trunc_count_evo": int(trunc_count_evo),
        "total_cands_evo": int(total_cands_evo),
        "type_err_count_evo": int(type_err_count_evo),
        "trunc_count_diff": int(trunc_count_diff),
        "total_cands_diff": int(total_cands_diff),
        "type_err_count_diff": int(type_err_count_diff),
    }


def run_proto_evolve_smoke(
    *,
    model_name: str = DEFAULT_LOCAL_MODEL,
    step1_path: str = DEFAULT_STEP1_PATH,
    seed: int = 0,
    max_generations: int = 4,
    pop_size: int = 4,
    infer_batch_size: int = 2,
    max_new_tokens: int = 1280,
    top_k_helpers: int = DEFAULT_TOP_K_HELPERS,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    out_path: str = DEFAULT_V3_OUT_PATH,
) -> dict[str, Any]:
    """Run each target task in an isolated GPU subprocess so OS reclaims 100% CUDA VRAM between tasks."""
    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in IMMUTABLE_OUTPUT_NAMES:
        raise ValueError(f"Refusing to overwrite immutable historical output: {p_out.name}")

    t_all = time.perf_counter()
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    p_step1 = Path(step1_path)
    if not p_step1.is_absolute():
        p_step1 = REPO_ROOT / p_step1
    split = load_compositional_spec_arena()
    tier0_concept_lib, tier0_names, wrapped_kwargs_names = extract_tier0_concept_lib_from_step1(p_step1)
    full_contract_doc = build_full_contract_concept_doc(tier0_concept_lib, list(split.train_tasks))

    print(
        f"=== Stage R2-F Lightweight Prototype v3 ({model_name} | Top-{top_k_helpers} Retrieval + "
        f"dict/**kwargs Wrapper + Comment-Free Concise Code + 3-Lock Differential Testing | Gen0..{max_generations - 1}, "
        f"N={pop_size}, bs={infer_batch_size}, max_new={max_new_tokens}, early_exit<={EARLY_EXIT_MAX_CASE_MS}ms) ===",
        flush=True,
    )
    print(
        f"    Tier-0 concept_lib: {len(tier0_names)} fns | kwargs-wrapped ({len(wrapped_kwargs_names)}): {wrapped_kwargs_names} | "
        f"Full-8 doc chars={len(full_contract_doc)}",
        flush=True,
    )

    sandbox_base = REPO_ROOT / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    per_task_reports: list[dict[str, Any]] = []
    peak_proc = 0.0
    peak_gpu = base_vram_mb
    total_gen_tokens = 0
    total_gen_sec = 0.0
    max_prompt_chars_seen = 0
    max_prompt_tokens_approx = 0
    total_prompts_audited = 0
    all_leaks: list[str] = []
    total_ext_calls = 0
    trunc_evo = 0
    cands_evo = 0
    type_err_evo = 0
    trunc_diff = 0
    cands_diff = 0
    type_err_diff = 0

    ckpt_dir = sandbox_base / f"r2f_proto_ckpt_{p_out.stem}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sig = {
        "model_name": model_name,
        "seed": int(seed),
        "max_generations": int(max_generations),
        "pop_size": int(pop_size),
        "infer_batch_size": int(infer_batch_size),
        "max_new_tokens": int(max_new_tokens),
        "top_k_helpers": int(top_k_helpers),
        "early_exit_max_case_ms": float(EARLY_EXIT_MAX_CASE_MS),
    }

    for t_idx, tid in enumerate(TARGET_UNSOLVED_TIER1_IDS):
        ckpt_file = ckpt_dir / f"{tid}.json"
        wres: dict[str, Any] | None = None
        if ckpt_file.is_file():
            try:
                loaded_ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if loaded_ckpt.get("_ckpt_sig") == ckpt_sig and isinstance(loaded_ckpt.get("task_report"), dict):
                    wres = loaded_ckpt
                    print(f"\n[Task {t_idx + 1}/{len(TARGET_UNSOLVED_TIER1_IDS)}: {tid}] Resumed from checkpoint {ckpt_file.name}.", flush=True)
            except Exception:
                wres = None

        if wres is None:
            with tempfile.TemporaryDirectory(dir=sandbox_base, prefix=f"r2f_proto_v3_{tid}_") as td:
                td_p = Path(td)
                payload_p = td_p / "proto_payload.json"
                result_p = td_p / "proto_result.json"
                payload = {
                    "model_name": model_name,
                    "step1_path": str(p_step1.resolve()),
                    "task_id": tid,
                    "task_index": t_idx,
                    "total_tasks": len(TARGET_UNSOLVED_TIER1_IDS),
                    "seed": int(seed),
                    "max_generations": int(max_generations),
                    "pop_size": int(pop_size),
                    "infer_batch_size": int(infer_batch_size),
                    "max_new_tokens": int(max_new_tokens),
                    "top_k_helpers": int(top_k_helpers),
                    "max_input_tokens": int(max_input_tokens),
                }
                payload_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

                sub_env = dict(os.environ)
                sub_env["HF_HUB_OFFLINE"] = "1"
                sub_env["TRANSFORMERS_OFFLINE"] = "1"
                sub_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
                run_kwargs: dict[str, Any] = {
                    "cwd": str(REPO_ROOT),
                    "env": sub_env,
                    "stdout": None,
                    "stderr": None,
                    "timeout": 1800.0,
                }
                if sys.platform == "win32":
                    run_kwargs["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-X",
                        "utf8",
                        str(Path(__file__).resolve()),
                        "--worker-payload",
                        str(payload_p),
                        "--worker-out",
                        str(result_p),
                    ],
                    **run_kwargs,
                )
                if proc.returncode != 0 or not result_p.is_file():
                    raise RuntimeError(f"Proto-evolve v3 GPU worker failed on {tid} (rc={proc.returncode})")
                wres = json.loads(result_p.read_text(encoding="utf-8"))
                wres["_ckpt_sig"] = ckpt_sig
                ckpt_file.write_text(json.dumps(wres, ensure_ascii=False), encoding="utf-8")

        tr = wres["task_report"]
        per_task_reports.append(tr)
        peak_proc = max(peak_proc, float(wres.get("peak_proc_mb", 0.0)))
        peak_gpu = max(peak_gpu, float(wres.get("peak_gpu_mb", 0.0)))
        total_gen_tokens += int(wres.get("total_gen_tokens", 0))
        total_gen_sec += float(wres.get("total_gen_sec", 0.0))
        max_prompt_chars_seen = max(max_prompt_chars_seen, int(wres.get("max_prompt_chars_seen", 0)))
        max_prompt_tokens_approx = max(max_prompt_tokens_approx, int(wres.get("max_prompt_tokens_approx", 0)))
        total_prompts_audited += int(wres.get("prompts_audited", 0))
        all_leaks.extend(list(wres.get("eval_leaks") or []))
        total_ext_calls += int((wres.get("airgap_audit") or {}).get("external_ai_calls_phase_b", 0))
        trunc_evo += int(wres.get("trunc_count_evo", 0))
        cands_evo += int(wres.get("total_cands_evo", 0))
        type_err_evo += int(wres.get("type_err_count_evo", 0))
        trunc_diff += int(wres.get("trunc_count_diff", 0))
        cands_diff += int(wres.get("total_cands_diff", 0))
        type_err_diff += int(wres.get("type_err_count_diff", 0))

        elapsed_so_far = round(time.perf_counter() - t_all, 1)
        avg_per_task = elapsed_so_far / float(t_idx + 1)
        est_rem_min = round((avg_per_task * (len(TARGET_UNSOLVED_TIER1_IDS) - t_idx - 1)) / 60.0, 1)
        print(
            f"    -> [{tid} DONE in {tr['elapsed_sec']}s | TotalElapsed={elapsed_so_far}s | EstRem~{est_rem_min}m] "
            f"{tr['anatomy_summary']}",
            flush=True,
        )
        time.sleep(0.5)

    ol_end = unload_all_ollama_models()
    py_gpu_cnt, py_gpu_lines = count_python_gpu_compute_apps()
    after_vram_mb = read_nvidia_smi_vram_mb()

    solved_ids = [r["task_id"] for r in per_task_reports if r["solved"]]
    concept_solved_ids = [
        r["task_id"] for r in per_task_reports if r["solved"] and bool((r["verify_full"] or {}).get("concept_lib_used", False))
    ]
    total_cands_all = cands_evo + cands_diff
    total_trunc_all = trunc_evo + trunc_diff
    total_type_err_all = type_err_evo + type_err_diff
    diff_triggered = sum(1 for r in per_task_reports if (r.get("diff_testing") or {}).get("triggered"))
    diff_valid_oracle_tasks = sum(1 for r in per_task_reports if int((r.get("diff_testing") or {}).get("lock2_valid_oracle_count", 0)) > 0)
    diff_ce_tasks = sum(1 for r in per_task_reports if int((r.get("diff_testing") or {}).get("counterexample_count", 0)) > 0)
    diff_repaired = sum(1 for r in per_task_reports if (r.get("diff_testing") or {}).get("repair_adopted"))

    report: dict[str, Any] = {
        "phase": f"Phase_R2_Stage_R2_F_Proto_Evolve_v3_7BCoder_Seed{seed}",
        "model_name": model_name,
        "quantize_4bit": True,
        "lora_enabled": False,
        "max_generations": int(max_generations),
        "population_size": int(pop_size),
        "infer_batch_size": int(infer_batch_size),
        "max_new_tokens": int(max_new_tokens),
        "max_input_tokens": int(max_input_tokens),
        "early_exit_max_case_ms": float(EARLY_EXIT_MAX_CASE_MS),
        "top_k_helpers": int(top_k_helpers),
        "seed": int(seed),
        "holdout_touched": False,
        "target_task_ids": list(TARGET_UNSOLVED_TIER1_IDS),
        "solved_count": len(solved_ids),
        "total_count": len(TARGET_UNSOLVED_TIER1_IDS),
        "solved_ids": solved_ids,
        "concept_used_solved_count": len(concept_solved_ids),
        "concept_used_solved_ids": concept_solved_ids,
        "target_met_ge_3_of_5": len(solved_ids) >= 3,
        "v3_diagnostics": {
            "truncation_count_evo": trunc_evo,
            "total_candidates_evo": cands_evo,
            "truncation_rate_evo": round(trunc_evo / max(1, cands_evo), 4),
            "truncation_count_all": total_trunc_all,
            "total_candidates_all": total_cands_all,
            "truncation_rate_all": round(total_trunc_all / max(1, total_cands_all), 4),
            "type_error_count_evo": type_err_evo,
            "type_error_count_all": total_type_err_all,
            "diff_testing_triggered_count": diff_triggered,
            "diff_testing_valid_oracle_tasks": diff_valid_oracle_tasks,
            "diff_testing_counterexample_tasks": diff_ce_tasks,
            "diff_testing_repair_adopted_count": diff_repaired,
            "max_prompt_chars_seen": int(max_prompt_chars_seen),
            "max_prompt_tokens_approx": int(max_prompt_tokens_approx),
        },
        "tier0_concept_lib": {
            "source_step1_path": str(p_step1),
            "source_step1_sha256_12": EXPECTED_STEP1_SHA12,
            "helper_names": tier0_names,
            "wrapped_kwargs_helper_names": wrapped_kwargs_names,
            "full_8_contract_doc_chars": len(full_contract_doc),
        },
        "throughput": {
            "total_generated_tokens": int(total_gen_tokens),
            "total_generation_sec": round(total_gen_sec, 2),
            "mean_tokens_per_sec": round(total_gen_tokens / max(1e-4, total_gen_sec), 2),
        },
        "airgap_audit": {
            "airgap_active": True,
            "external_ai_calls_phase_b": int(total_ext_calls),
        },
        "eval_leak_audit": {
            "holdout_touched": False,
            "eval_leak_zero": len(all_leaks) == 0,
            "eval_leaks": all_leaks,
            "prompts_audited": int(total_prompts_audited),
        },
        "vram_hygiene": {
            "baseline_nvidia_smi_mb": base_vram_mb,
            "peak_process_torch_allocated_mb": round(peak_proc, 2),
            "peak_nvidia_smi_mb": round(peak_gpu, 2),
            "after_exit_nvidia_smi_mb": after_vram_mb,
            "within_5_5gb_process_budget": peak_proc <= 5632.0,
            "within_9_0gb_total_budget": peak_gpu <= 9216.0,
            "python_gpu_procs_after_exit": py_gpu_cnt,
            "python_gpu_proc_lines": py_gpu_lines,
            "ollama_ps_start_mb": float(ol_start.get("ollama_ps_vram_mb", -1.0)),
            "ollama_ps_final_mb": float(ol_end.get("ollama_ps_vram_mb", -1.0)),
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "per_task": per_task_reports,
    }

    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ PROTO EVOLVE v3 (7B-CODER + DIFF TEST) SUMMARY ================", flush=True)
    print(
        f"Model: {model_name} | Solved: {report['solved_count']}/{report['total_count']} ({report['solved_ids']}) | "
        f"ConceptUsedSolved: {report['concept_used_solved_count']} ({report['concept_used_solved_ids']}) | "
        f"Target>=3/5: {report['target_met_ge_3_of_5']} | "
        f"DiffTest(trig={diff_triggered}, valid_oracle={diff_valid_oracle_tasks}, ce={diff_ce_tasks}, repaired={diff_repaired}) | "
        f"Trunc(all): {total_trunc_all}/{total_cands_all} ({round(100.0 * total_trunc_all / max(1, total_cands_all), 1)}%) | "
        f"TypeErr: {total_type_err_all} | MeanTok/s: {report['throughput']['mean_tokens_per_sec']} | "
        f"PeakProc={round(peak_proc, 2)} MiB | PeakGPU={round(peak_gpu, 2)} MiB | PyGPUProcs={py_gpu_cnt} | "
        f"OllamaPS={ol_end.get('ollama_ps_vram_mb')} MiB | Elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    for r in report["per_task"]:
        print(
            f"  - {r['task_id']}: solved={r['solved']} | vis_prog={r['gen_visible_progression']} | "
            f"{r['anatomy_summary']}",
            flush=True,
        )
    print("================================================================================", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage R2-F Lightweight Prototype v3: Qwen2.5-Coder-7B + 3-Lock Differential Testing")
    ap.add_argument("--model", type=str, default=DEFAULT_LOCAL_MODEL)
    ap.add_argument("--step1-path", type=str, default=DEFAULT_STEP1_PATH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-generations", type=int, default=4)
    ap.add_argument("--pop-size", type=int, default=4)
    ap.add_argument("--infer-batch-size", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--top-k-helpers", type=int, default=DEFAULT_TOP_K_HELPERS)
    ap.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    ap.add_argument("--out", type=str, default=DEFAULT_V3_OUT_PATH)
    ap.add_argument("--worker-payload", type=str, default="")
    ap.add_argument("--worker-out", type=str, default="")
    args = ap.parse_args()

    if args.worker_payload and args.worker_out:
        p = json.loads(Path(args.worker_payload).read_text(encoding="utf-8"))
        res = _run_proto_single_task_worker(p)
        Path(args.worker_out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        return

    run_proto_evolve_smoke(
        model_name=args.model,
        step1_path=args.step1_path,
        seed=args.seed,
        max_generations=args.max_generations,
        pop_size=args.pop_size,
        infer_batch_size=args.infer_batch_size,
        max_new_tokens=args.max_new_tokens,
        top_k_helpers=args.top_k_helpers,
        max_input_tokens=args.max_input_tokens,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
