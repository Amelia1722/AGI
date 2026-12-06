"""NEURO-RSI Phase R3-B Step 0v2 — Minimal Domain-Agnostic Correction on Frozen Tier 0 Dual-Write RSI Core (`rsi_r3b_0v2_compound_skill_ablation_run.py`).

Strictly implements `specs/RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md` (FROZEN v1.1) §3.1:
- Zero edits to any immutable asset (Frozen 39, Immutable 3, `rsi/`, `audit/`, frozen R2-F manifests,
  `stage_r3b_0_compound_skill_ablation_seed0.json` [`3793714a400f`], `rsi_r3b_0_compound_skill_ablation_run.py` [`241a518f502b`]).
- Reuses verified frozen Tier 0 `concept_lib` (6 skills, `module_sha12 == b591420b3475`) and Tier 0 `SIM` (5 entries)
  loaded from `3793714a400f`, re-verifying all 6 skills' 24/24 Tier 0 visible unit regression tests (`train_regression == 0`)
  inside an OS-isolated sandbox before running Tier 1.
- Sealed Hold-out 24 strictly untouched (`r2f_holdout_touched == False`); Step 0v2 evaluates ONLY Train Tier 1 (8 tasks).
- 3 Minimal Domain-Agnostic Corrections (Zero task IDs, zero task hints, hidden tests strictly post-search only):
  1. Adaptive Skill-Drop + Optional Skill Contract (`Arm C1`): non-coercive schema/semantics contract; if a prior
     skill-calling wave stalls (`visible_passed <= 1` or ValueError/TypeError/IndexError/KeyError), Candidate 0 receives
     a generic incompatibility warning and Candidate 1 drops `skill_block=""` to break negative-transfer fixation.
  2. Residual-Budget 1-Turn Boundary Self-Audit (`Arm C1` & `Arm C2` identically; `Arm C0` remains Flat Best-of-8):
     upon achieving `v_vis.passed and latency_ok` with remaining budget `>= 1`, consumes strictly 1 call to self-audit
     boundary edge cases against the public spec, adopting the revised code ONLY if `evaluate_visible_only` still passes.
  3. Process-Invariant Deterministic Seed: `zlib.crc32(task_id.encode("utf-8")) % 997`.
- VRAM & Hygiene: `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4, `AirGapGuard` ON, `HF_HUB_OFFLINE=1`, `external_ai_calls == 0`,
  `Peak Process VRAM <= 6,656 MiB`, `Peak GPU Total <= 9,216 MiB`, `python_gpu_procs == 0`, `ollama ps == 0.0 MiB`.
- Output: `sandbox_outputs/rsi_r3b/stage_r3b_0v2_compound_skill_ablation_seed0.json` (HARD STOP for independent audit).
"""

from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _configure_strict_offline_hf_env() -> None:
    local_hf = REPO_ROOT / ".sandbox_tmp" / "hf_cache"
    (local_hf / "hub").mkdir(parents=True, exist_ok=True)
    (local_hf / "xet").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(local_hf)
    os.environ["HF_HUB_CACHE"] = str(local_hf / "hub")
    os.environ["HF_XET_CACHE"] = str(local_hf / "xet")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.75"


_configure_strict_offline_hf_env()

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from envs.compositional_spec_arena import (
    CompositionalSpecJudge,
    SpecTask,
    SpecVerificationVerdict,
    load_compositional_spec_arena,
    verify_zero_spec_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_candidate_ast, audit_rsi_core_purity
from rsi.r2b_bootstrap_engine import extract_python_code_block

# ==============================================================================
# Constants & Immutable Asset Guards
# ==============================================================================

DEFAULT_LOCAL_MODEL: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_MAX_NEW_TOKENS: int = 1280
DEFAULT_MAX_INPUT_TOKENS: int = 3200
DEFAULT_BATCH_SIZE: int = 2
DEFAULT_BUDGET_PER_TASK: int = 8
CASE_LATENCY_CAP_MS: float = 300.0
PEAK_PROCESS_VRAM_LIMIT_MB: float = 6656.0
PEAK_GPU_TOTAL_LIMIT_MB: float = 9216.0
MIN_SMOKE_TOK_PER_SEC: float = 10.0

STEP0_FROZEN_JSON_PATH: Path = REPO_ROOT / "sandbox_outputs" / "rsi_r3b" / "stage_r3b_0_compound_skill_ablation_seed0.json"
EXPECTED_STEP0_JSON_SHA12: str = "3793714a400f"
EXPECTED_TIER0_CLIB_SHA12: str = "b591420b3475"
DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r3b/stage_r3b_0v2_compound_skill_ablation_seed0.json"
_IPC_PREFIX: str = "__R3BV2_IPC_JSON__:"

EXPECTED_IMMUTABLE_SHA12: dict[str, str] = {
    "rsi/constitution.py": "c5d70dcc53d8",
    "rsi/task_protocol.py": "319b80aa61c4",
    "rsi/math_algo_arena.py": "d0665b94f806",
    "data/r2f_compositional_spec/tasks_r2f_frozen.json": "82a176c4a3bd",
    "data/r2f_compositional_spec/manifest_r2f.json": "1e8d602c2952",
    "sandbox_outputs/rsi_r3b/stage_r3b_0_compound_skill_ablation_seed0.json": EXPECTED_STEP0_JSON_SHA12,
    "rsi_r3b_0_compound_skill_ablation_run.py": "241a518f502b",
    "sandbox_outputs/rsi_r3/stage_r3_05_arc3_3way_orthogonal_seed0.json": "5227b5acc7be",
}

IMMUTABLE_OUTPUT_NAMES: frozenset[str] = frozenset(
    {
        "stage_r3b_0_compound_skill_ablation_seed0.json",
        "stage_r3_05_arc3_3way_orthogonal_seed0.json",
        "stage_r3_0_arc3_world_model_probe_seed0.json",
        "stage_r2i_2b_unseen_part2_and_combined_seed0.json",
        "stage_r2f_2_holdout_seed0.json",
        "stage_r2f_1_step1_profile_seed0.json",
        "stage_r2f_0_calibration_seed0.json",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "return", "returns",
        "given", "each", "are", "not", "all", "any", "can", "use", "using", "must", "should",
        "have", "has", "will", "then", "else", "when", "where", "which", "your", "output",
        "input", "solve", "def", "int", "str", "bool", "none", "true", "false", "list", "dict",
        "value", "values", "result", "example", "examples", "function", "python", "code",
    }
)

_TEMPERATURES_8: tuple[float, ...] = (0.20, 0.45, 0.35, 0.60, 0.30, 0.55, 0.40, 0.70)
_SCHEMA_ERROR_PATTERNS: tuple[str, ...] = ("ValueError", "TypeError", "IndexError", "KeyError")

OPTIONAL_SKILL_HEADER: str = (
    "### Optional Verified Skills Available via import concept_lib "
    "(ONLY call a skill if its input/output schema AND semantics match your subtask; "
    "if arity, tuple length, weights, or objective differ, DO NOT call it—implement from scratch):"
)


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _task_seed_offset(task_id: str) -> int:
    """Process-invariant deterministic hash offset replacing built-in `hash()`."""
    return int(zlib.crc32(task_id.encode("utf-8")) % 997)


def verify_immutable_assets() -> dict[str, Any]:
    mismatches: list[str] = []
    hashes: dict[str, str] = {}
    for rel, exp in EXPECTED_IMMUTABLE_SHA12.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            mismatches.append(f"MISSING:{rel}")
            hashes[rel] = "MISSING"
        else:
            got = _sha12(p)
            hashes[rel] = got
            if got != exp:
                mismatches.append(f"SHA_MISMATCH:{rel}:{got}!={exp}")
    purity_ok, purity_v = audit_rsi_core_purity()
    if not purity_ok:
        mismatches.append(f"RSI_CORE_PURITY_FAIL:{purity_v}")
    return {"ok": len(mismatches) == 0, "mismatches": mismatches, "hashes": hashes, "rsi_core_purity_ok": purity_ok}


def check_gpu_and_ollama_hygiene() -> dict[str, Any]:
    py_procs: list[str] = []
    vram_mb = 0.0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        )
        for line in (r.stdout or "").splitlines():
            s = line.strip()
            if s and "python" in s.lower():
                py_procs.append(s)
        r2 = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8,
        )
        vals = [float(x.strip()) for x in (r2.stdout or "").splitlines() if x.strip()]
        if vals:
            vram_mb = vals[0]
    except Exception:
        pass
    ollama_vram = 0.0
    ollama_raw = ""
    try:
        ro = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        ollama_raw = (ro.stdout or "").strip()
        if len([ln for ln in ollama_raw.splitlines() if ln.strip()]) > 1:
            ollama_vram = 1.0
    except Exception:
        ollama_raw = "ollama_not_running"
    return {
        "python_gpu_procs": len(py_procs),
        "python_gpu_proc_list": py_procs,
        "vram_mb": round(vram_mb, 1),
        "ollama_ps_vram_mb": ollama_vram,
        "ollama_ps_raw": ollama_raw,
    }


# ==============================================================================
# 1. Persistent Isolated GPU Worker (4-bit NF4, Process & Total VRAM Telemetry)
# ==============================================================================

SOLVER_SYSTEM_PROMPT_BASE: str = (
    "You are an expert Python algorithm engineer.\n"
    "Respond with AT MOST 2 short sentences of reasoning, then ONE clean ```python ... ``` code block defining `def solve(x):`.\n"
    "STRICT RULES:\n"
    "- Allowed stdlib imports ONLY: math, collections, itertools, functools, bisect, heapq, fractions, decimal, operator, typing, statistics, copy, re (plus `concept_lib` ONLY if optional skills are listed in the prompt).\n"
    "- NEVER use `open`, `eval`, `exec`, `getattr`, `setattr`, `type`, or `.remove(...)` (use `isinstance(...)` and list comprehensions).\n"
    "- Handle edge cases cleanly (empty inputs, negative numbers, ties, zero cancellation, exact return types) and run in < 100ms.\n"
    "- Modular design: place reusable core algorithmic logic in clean, well-named helper function(s) with docstrings, and call them from `solve(x)`."
)

SOLVER_SYSTEM_PROMPT_OPTIONAL_SKILLS: str = (
    SOLVER_SYSTEM_PROMPT_BASE
    + "\n- OPTIONAL SKILL USE: Only `import concept_lib` and call a listed skill if its exact input/output schema AND semantics match your subtask. "
    "If arity, tuple length, weights, or objective differ, DO NOT call it—implement from scratch."
)


def _gpu_worker_loop(model_name: str, batch_size: int) -> None:
    """Isolated CUDA subprocess: loads 4-bit NF4 7B once under <= 6,656 MiB proc / <= 9,216 MiB total VRAM."""
    _configure_strict_offline_hf_env()
    import torch
    from rsi.local_lora_trainer import HybridLocalModelSession, read_nvidia_smi_vram_mb

    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    def _emit(obj: dict[str, Any]) -> None:
        real_stdout.write(_IPC_PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
        real_stdout.flush()

    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.65, 0)
        except Exception:
            pass

    with AirGapGuard(), HybridLocalModelSession(model_name, adapter_dir=None, quantize_4bit=True) as sess:
        torch.cuda.empty_cache()
        proc_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0
        _emit({
            "event": "ready",
            "model_name": model_name,
            "vram_baseline_mb": sess.vram_baseline_mb,
            "vram_loaded_mb": read_nvidia_smi_vram_mb(),
            "peak_proc_alloc_mb": proc_alloc_mb,
            "ollama_info": sess.ollama_info,
        })
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            req = json.loads(s)
            if req.get("cmd") == "quit":
                _emit({"ok": True, "event": "bye"})
                break
            if req.get("cmd") == "generate":
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        rep = sess.generate(
                            list(req.get("prompts") or []),
                            temperatures=req.get("temperatures"),
                            max_new_tokens=int(req.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
                            batch_size=int(req.get("batch_size", batch_size)),
                            seed=int(req.get("seed", 0)),
                            system_prompt=str(req.get("system_prompt", SOLVER_SYSTEM_PROMPT_BASE)),
                            stop_on_closed_fence=True,
                            require_after_think=False,
                            stop_on_any_closed_fence=False,
                            max_thinking_tokens=None,
                            enable_thinking=None,
                            max_input_tokens=int(req.get("max_input_tokens", DEFAULT_MAX_INPUT_TOKENS)),
                        )
                    torch.cuda.empty_cache()
                    vram_d = rep.get("vram_mb") or {}
                    proc_peak = max(
                        float(vram_d.get("peak_torch_allocated_mb", 0.0)),
                        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0,
                    )
                    rep["peak_proc_vram_mb"] = round(proc_peak, 1)
                    rep["peak_gpu_total_mb"] = max(float(vram_d.get("peak_nvidia_smi_mb", 0.0)), read_nvidia_smi_vram_mb())
                    _emit(rep)
                except Exception as exc:
                    _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


class PersistentLocal7BClient:
    """Context-managed parent client talking to isolated `--gpu-worker` subprocess."""

    def __init__(self, *, model_name: str = DEFAULT_LOCAL_MODEL, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        self.model_name = model_name
        self.batch_size = int(batch_size)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_fh: Any = None
        self._stderr_log: Path = REPO_ROOT / ".sandbox_tmp" / "r3bv2_gpu_worker_stderr.log"
        self.peak_proc_vram_mb: float = 0.0
        self.peak_gpu_total_mb: float = 0.0
        self.total_gen_sec: float = 0.0
        self.total_gen_tokens: int = 0
        self.total_prompts_generated: int = 0
        self.all_output_token_counts: list[int] = []

    def __enter__(self) -> "PersistentLocal7BClient":
        sub_env = dict(os.environ)
        sub_env["HF_HUB_OFFLINE"] = "1"
        sub_env["TRANSFORMERS_OFFLINE"] = "1"
        sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64,garbage_collection_threshold:0.75"
        cmd = [
            sys.executable, "-B", "-X", "utf8",
            str(Path(__file__).resolve()),
            "--gpu-worker", "--model", self.model_name, "--batch-size", str(self.batch_size),
        ]
        self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = self._stderr_log.open("w", encoding="utf-8", errors="replace")
        self._proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=sub_env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr_fh,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        ready = self._read_ipc()
        if ready.get("event") != "ready":
            raise RuntimeError(f"GPU worker failed handshake: {ready}")
        self.peak_gpu_total_mb = max(self.peak_gpu_total_mb, float(ready.get("vram_loaded_mb", 0.0)))
        self.peak_proc_vram_mb = max(self.peak_proc_vram_mb, float(ready.get("peak_proc_alloc_mb", 0.0)))
        if self.peak_gpu_total_mb > PEAK_GPU_TOTAL_LIMIT_MB:
            raise RuntimeError(f"PEAK_GPU_TOTAL_LIMIT_EXCEEDED_ON_LOAD: {self.peak_gpu_total_mb} > {PEAK_GPU_TOTAL_LIMIT_MB}")
        if self.peak_proc_vram_mb > PEAK_PROCESS_VRAM_LIMIT_MB:
            raise RuntimeError(f"PEAK_PROC_VRAM_LIMIT_EXCEEDED_ON_LOAD: {self.peak_proc_vram_mb} > {PEAK_PROCESS_VRAM_LIMIT_MB}")
        return self

    def _read_ipc(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                tail = self._stderr_log.read_text(encoding="utf-8", errors="replace")[-800:] if self._stderr_log.is_file() else ""
                raise RuntimeError(f"GPU worker closed unexpectedly: {tail}")
            if line.startswith(_IPC_PREFIX):
                return json.loads(line[len(_IPC_PREFIX) :])

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        temperatures: Sequence[float],
        seed: int,
        system_prompt: str,
    ) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        req = {
            "cmd": "generate",
            "prompts": list(prompts),
            "temperatures": [float(t) for t in temperatures],
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "batch_size": min(self.batch_size, len(prompts)),
            "seed": int(seed),
            "system_prompt": system_prompt,
            "max_input_tokens": DEFAULT_MAX_INPUT_TOKENS,
        }
        t0 = time.perf_counter()
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        rep = self._read_ipc()
        elapsed = time.perf_counter() - t0
        if not rep.get("ok"):
            raise RuntimeError(f"GPU worker generation error: {rep.get('error')}")
        toks = [int(x) for x in (rep.get("output_token_counts") or [])]
        self.all_output_token_counts.extend(toks)
        self.total_gen_tokens += sum(toks)
        self.total_gen_sec += float(rep.get("generation_elapsed_sec", elapsed))
        self.total_prompts_generated += len(prompts)
        self.peak_proc_vram_mb = max(self.peak_proc_vram_mb, float(rep.get("peak_proc_vram_mb", 0.0)))
        self.peak_gpu_total_mb = max(self.peak_gpu_total_mb, float(rep.get("peak_gpu_total_mb", 0.0)), check_gpu_and_ollama_hygiene()["vram_mb"])
        if self.peak_gpu_total_mb > PEAK_GPU_TOTAL_LIMIT_MB:
            raise RuntimeError(f"PEAK_GPU_TOTAL_LIMIT_EXCEEDED: {self.peak_gpu_total_mb} > {PEAK_GPU_TOTAL_LIMIT_MB}")
        if self.peak_proc_vram_mb > PEAK_PROCESS_VRAM_LIMIT_MB:
            raise RuntimeError(f"PEAK_PROC_VRAM_LIMIT_EXCEEDED: {self.peak_proc_vram_mb} > {PEAK_PROCESS_VRAM_LIMIT_MB}")
        return rep

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=15)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None


# ==============================================================================
# 2. Pure Lexical TF-IDF Retrieval (100% Domain-Agnostic, Zero Task-ID Mapping)
# ==============================================================================


def _tokenize_generic(text: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    s = s.replace("_", " ").lower()
    raw = re.findall(r"[a-z]{2,}", s)
    toks: list[str] = []
    for w in raw:
        if w in _STOPWORDS:
            continue
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 4 and w.endswith("ed"):
            w = w[:-2]
        elif len(w) > 4 and w.endswith("es"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w and w not in _STOPWORDS:
            toks.append(w)
    bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def _tfidf_rank(query_text: str, docs: Sequence[tuple[str, str]], top_k: int = 3) -> list[tuple[str, float]]:
    if not docs:
        return []
    q_toks = _tokenize_generic(query_text)
    if not q_toks:
        return []
    doc_tok_lists = [_tokenize_generic(txt) for _, txt in docs]
    n_docs = len(docs) + 1
    df: collections.Counter[str] = collections.Counter()
    for tl in doc_tok_lists:
        for w in set(tl):
            df[w] += 1
    for w in set(q_toks):
        df[w] += 1

    def _vec(tl: list[str]) -> dict[str, float]:
        tf = collections.Counter(tl)
        return {w: (1.0 + math.log(float(c))) * (math.log((n_docs + 1.0) / (df[w] + 1.0)) + 1.0) for w, c in tf.items()}

    qv = _vec(q_toks)
    q_norm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    scored: list[tuple[str, float]] = []
    for (did, _), tl in zip(docs, doc_tok_lists):
        dv = _vec(tl)
        d_norm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        dot = sum(qv[w] * dv[w] for w in qv if w in dv)
        sim = dot / (q_norm * d_norm)
        if sim > 0.0:
            scored.append((did, round(sim, 4)))
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return scored[:top_k]


# ==============================================================================
# 3. Frozen Tier 0 SIM & Frozen Tier 0 concept_lib Loader + Unit Regression
# ==============================================================================


_UNIT_TEST_CONCEPT_LIB_WORKER = r"""
import builtins, contextlib, io, json, sys, time

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re",
}

def _safe_builtins():
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir", "type", "object"}
    for n in dir(builtins):
        if n.startswith("__") and n not in ("__build_class__", "__name__"):
            continue
        if n not in blocked:
            safe[n] = getattr(builtins, n)
    real_imp = builtins.__import__
    def _imp(name, globals=None, locals=None, fromlist=(), level=0):
        if str(name).split(".")[0] not in _ALLOWED_MODS:
            raise ImportError(name)
        return real_imp(name, globals, locals, fromlist, level)
    safe["__import__"] = _imp
    return safe

def _main():
    p = json.loads(sys.stdin.read())
    ns = {"__builtins__": _safe_builtins(), "__name__": "concept_lib"}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(p["concept_lib_code"], "<concept_lib>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"exec:{type(exc).__name__}:{exc}"}))
        return
    results = []
    all_ok = True
    for t in p["tests"]:
        fn = ns.get(t["fn_name"])
        if not callable(fn):
            all_ok = False
            results.append({"fn_name": t["fn_name"], "passed": 0, "total": len(t["cases"]), "error": "missing_fn"})
            continue
        passed = 0
        err = ""
        max_ms = 0.0
        for c in t["cases"]:
            t0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    got = fn(*c["args"], **c.get("kwargs", {}))
                ms = (time.perf_counter() - t0) * 1000.0
                max_ms = max(max_ms, ms)
                if got == c["out"] and type(got) is type(c["out"]):
                    passed += 1
                elif not err:
                    err = f"mismatch got={str(got)[:60]} exp={str(c['out'])[:60]}"
            except Exception as exc:
                if not err:
                    err = f"{type(exc).__name__}:{exc}"
        if passed < len(t["cases"]):
            all_ok = False
        results.append({"fn_name": t["fn_name"], "passed": passed, "total": len(t["cases"]), "max_ms": round(max_ms, 2), "error": err})
    print(json.dumps({"ok": all_ok, "results": results}, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


class CausalMemoryLedger:
    """Append-only structured causal failure & repair memory (zero task IDs)."""

    def __init__(self, initial_entries: Sequence[dict[str, Any]] | None = None) -> None:
        self.entries: list[dict[str, Any]] = [json.loads(json.dumps(e)) for e in (initial_entries or [])]

    def clone(self) -> "CausalMemoryLedger":
        return CausalMemoryLedger(self.entries)

    def record_failure_and_repair(
        self,
        *,
        stage_label: str,
        spec_text: str,
        failure_category: str,
        failure_summary: str,
        failed_code: str,
        repaired_code: str | None = None,
        repair_succeeded: bool = False,
    ) -> dict[str, Any]:
        err_match = re.search(r"([A-Za-z]+Error|timeout|Z3 property falsified|mismatch|ast_shield)", failure_summary or "", flags=re.IGNORECASE)
        err_type = err_match.group(1) if err_match else failure_category
        spec_kws = sorted(set(_tokenize_generic(spec_text)[:18]))[:12]
        if repair_succeeded and repaired_code:
            diff_lines = [
                ln for ln in difflib.unified_diff(failed_code.splitlines(), repaired_code.splitlines(), lineterm="", n=0)
                if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith("+++") and not ln.startswith("---")
            ]
            added_preview = " | ".join(ln[1:].strip() for ln in diff_lines if ln.startswith("+") and ln[1:].strip())[:180]
            diff_lesson = f"Resolved {failure_category} ({err_type}) via code fix: {added_preview}"
        else:
            diff_lesson = f"Avoid recurring {failure_category} ({err_type}): {(failure_summary or '')[:160]}"
        # Ensure zero task IDs ever enter SIM
        diff_lesson = re.sub(r"R2F_(?:T\d+|H)\w*", "task", diff_lesson)
        entry = {
            "entry_id": f"SIM_{len(self.entries) + 1:03d}",
            "stage": stage_label,
            "failure_category": failure_category,
            "error_type": err_type,
            "spec_keywords": spec_kws,
            "failure_excerpt": re.sub(r"R2F_(?:T\d+|H)\w*", "task", (failure_summary or "")[:200]),
            "repair_succeeded": bool(repair_succeeded),
            "causal_lesson": diff_lesson,
        }
        self.entries.append(entry)
        return entry

    def retrieve(self, query_text: str, top_k: int = 2, *, min_sim: float = 0.14, repaired_only: bool = False) -> list[dict[str, Any]]:
        pool = [e for e in self.entries if (not repaired_only or e.get("repair_succeeded"))]
        if not pool:
            return []
        docs = [
            (e["entry_id"], " ".join(e["spec_keywords"]) + " " + e["error_type"] + " " + e["failure_excerpt"] + " " + e["causal_lesson"])
            for e in pool
        ]
        ranked = _tfidf_rank(query_text, docs, top_k=top_k)
        by_id = {e["entry_id"]: e for e in pool}
        return [by_id[eid] for eid, sim in ranked if sim >= min_sim]

    def format_for_prompt(self, query_text: str, top_k: int = 2, *, min_sim: float = 0.14, repaired_only: bool = False) -> str:
        hits = self.retrieve(query_text, top_k=top_k, min_sim=min_sim, repaired_only=repaired_only)
        if not hits:
            return ""
        lines = ["### Relevant Past Causal Memory Lessons (SIM):"]
        for h in hits:
            tag = "REPAIRED" if h["repair_succeeded"] else "FAILURE_GUARD"
            lines.append(f"- [{tag} | {h['failure_category']}/{h['error_type']}] {h['causal_lesson']}")
        return "\n".join(lines)


@dataclass
class FrozenSkill:
    name: str
    signature: str
    docstring: str
    ast_nodes: int
    from_helper: bool
    io_examples: list[dict[str, Any]]
    source_code: str


class FrozenConceptLibraryView:
    """Read-only verified Tier 0 `concept_lib` loaded from Step 0 (`3793714a400f`) with optional contract injection."""

    def __init__(self, module_code: str, module_sha12: str, skills: list[FrozenSkill]) -> None:
        self.module_code = module_code
        self.module_sha12 = module_sha12
        self.skills = skills
        self.skill_names = {s.name for s in skills}

    def retrieve_top_k(self, spec_text: str, input_schema: str, top_k: int = 3, *, min_sim: float = 0.09) -> list[tuple[FrozenSkill, float]]:
        if not self.skills:
            return []
        docs = [(s.name, f"{s.name} {s.signature} {s.docstring}") for s in self.skills]
        ranked = _tfidf_rank(f"{input_schema} {spec_text}", docs, top_k=top_k)
        by_name = {s.name: s for s in self.skills}
        return [(by_name[nm], sim) for nm, sim in ranked if nm in by_name and sim >= min_sim]

    def format_optional_contracts_for_prompt(self, spec_text: str, input_schema: str, top_k: int = 3, *, min_sim: float = 0.09) -> tuple[str, list[dict[str, Any]]]:
        hits = self.retrieve_top_k(spec_text, input_schema, top_k=top_k, min_sim=min_sim)
        if not hits:
            return "", []
        lines = [OPTIONAL_SKILL_HEADER]
        meta_hits: list[dict[str, Any]] = []
        for sk, sim in hits:
            lines.append(f"- `{sk.signature}` (call as `concept_lib.{sk.name}(...)`)")
            lines.append(f"  Full Contract: {sk.docstring}")
            for ex in sk.io_examples[:2]:
                arg_str = ", ".join(json.dumps(a, ensure_ascii=False)[:100] for a in ex["args"])
                out_str = json.dumps(ex["out"], ensure_ascii=False)[:100]
                lines.append(f"  Verified Example: `concept_lib.{sk.name}({arg_str}) == {out_str}`")
            meta_hits.append({"name": sk.name, "tfidf_sim": sim, "ast_nodes": sk.ast_nodes})
        return "\n".join(lines), meta_hits


def load_and_verify_step0_frozen_assets(
    tier0_tasks: Sequence[SpecTask],
    executor: ToolExecutionProtocol,
) -> tuple[FrozenConceptLibraryView, CausalMemoryLedger, dict[str, Any]]:
    """Load frozen Tier 0 concept_lib (6 skills) + SIM (5 entries) from Step 0 (`3793714a400f`) & re-verify 24/24 unit tests."""
    actual_sha = _sha12(STEP0_FROZEN_JSON_PATH)
    if actual_sha != EXPECTED_STEP0_JSON_SHA12:
        raise RuntimeError(f"STEP0_JSON_SHA_MISMATCH: {actual_sha} != {EXPECTED_STEP0_JSON_SHA12}")
    d = json.loads(STEP0_FROZEN_JSON_PATH.read_text(encoding="utf-8"))
    cl_raw = d["tier0_extracted_concept_lib"]
    mod_code = str(cl_raw["module_code"])
    mod_sha = hashlib.sha256(mod_code.encode("utf-8")).hexdigest()[:12]
    if mod_sha != EXPECTED_TIER0_CLIB_SHA12 or cl_raw.get("module_sha12") != EXPECTED_TIER0_CLIB_SHA12:
        raise RuntimeError(f"TIER0_CLIB_SHA_MISMATCH: actual={mod_sha} stored={cl_raw.get('module_sha12')} exp={EXPECTED_TIER0_CLIB_SHA12}")

    ok_ast, r_ast = audit_rsi_candidate_ast(mod_code, allow_concept_lib=False, forbid_memorization=False)
    if not ok_ast:
        raise RuntimeError(f"TIER0_CLIB_AST_FAIL: {r_ast}")

    skills: list[FrozenSkill] = []
    for s in cl_raw["skills"]:
        skills.append(FrozenSkill(
            name=str(s["name"]),
            signature=str(s["signature"]),
            docstring=str(s["docstring"]),
            ast_nodes=int(s["ast_nodes"]),
            from_helper=bool(s["from_helper"]),
            io_examples=list(s["io_examples"]),
            source_code=str(s["source_code"]),
        ))
    if len(skills) < 4:
        raise RuntimeError(f"TIER0_SKILLS_LT_4: {len(skills)}")

    # Map each skill strictly to its Tier 0 visible examples for full 24/24 OS-isolated unit regression re-verification
    t0_by_id = {t.view.task_id: t for t in tier0_tasks}
    skill_to_tid: dict[str, str] = {}
    for row in cl_raw.get("extraction_log") or []:
        tid = str(row["task_id"])
        for ex in row.get("extracted") or []:
            if ex.get("registered"):
                skill_to_tid[str(ex["name"])] = tid

    tests_payload: list[dict[str, Any]] = []
    for sk in skills:
        tid = skill_to_tid.get(sk.name)
        if tid and tid in t0_by_id:
            cases = [{"args": [e.inp], "kwargs": {}, "out": e.out} for e in t0_by_id[tid].view.visible_examples]
        else:
            cases = list(sk.io_examples)
        tests_payload.append({"fn_name": sk.name, "cases": cases})

    res = executor.execute_python_json(
        _UNIT_TEST_CONCEPT_LIB_WORKER,
        payload={"concept_lib_code": mod_code, "tests": tests_payload},
        policy=SandboxPolicy(timeout_sec=5.0, max_memory_mb=512, max_processes=2, max_retries=1, allow_network=False, trusted_solver_worker=True),
        use_solver_venv=False,
    )
    if not res.ok or not isinstance(res.parsed_json, dict) or not res.parsed_json.get("ok"):
        raise RuntimeError(f"TIER0_CLIB_UNIT_REGRESSION_FAILED: {res.parsed_json or res.stderr}")

    unit_results = list(res.parsed_json.get("results") or [])
    tot_p = sum(int(r["passed"]) for r in unit_results)
    tot_n = sum(int(r["total"]) for r in unit_results)
    train_regression = tot_n - tot_p
    if train_regression != 0 or tot_n < len(skills) * 4:
        raise RuntimeError(f"TIER0_TRAIN_REGRESSION_NONZERO: passed={tot_p}/{tot_n} results={unit_results}")

    # Load strictly Tier 0 SIM entries (`stage == "tier0_c1"`)
    sim_t0_entries = [e for e in (d.get("sim_causal_memory", {}).get("entries_c1") or []) if e.get("stage") == "tier0_c1"]
    if len(sim_t0_entries) != 5:
        raise RuntimeError(f"EXPECTED_5_TIER0_SIM_ENTRIES: got {len(sim_t0_entries)}")

    clib_view = FrozenConceptLibraryView(mod_code, mod_sha, skills)
    sim_ledger = CausalMemoryLedger(sim_t0_entries)
    verify_report = {
        "source_json": str(STEP0_FROZEN_JSON_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "source_json_sha12": actual_sha,
        "module_sha12": mod_sha,
        "skill_count": len(skills),
        "unit_passed_total": tot_p,
        "unit_cases_total": tot_n,
        "train_regression": train_regression,
        "unit_regression_100pct_pass": True,
        "unit_results": unit_results,
        "sim_tier0_count": len(sim_t0_entries),
    }
    return clib_view, sim_ledger, verify_report


# ==============================================================================
# 4. AST Real Concept-Lib Call Checker & Prompt Builders (Zero Task IDs!)
# ==============================================================================


def inspect_ast_concept_lib_calls(code: str, registered_skill_names: set[str]) -> list[str]:
    if not code.strip() or not registered_skill_names:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    aliases_mod: set[str] = {"concept_lib"}
    imported_syms: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name == "concept_lib":
                    aliases_mod.add(al.asname or "concept_lib")
        elif isinstance(node, ast.ImportFrom) and node.module == "concept_lib":
            for al in node.names:
                if al.name in registered_skill_names:
                    imported_syms[al.asname or al.name] = al.name
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in aliases_mod and f.attr in registered_skill_names:
                called.add(f.attr)
            elif isinstance(f, ast.Name) and f.id in imported_syms:
                called.add(imported_syms[f.id])
    return sorted(called)


def build_task_prompt(
    task: SpecTask,
    *,
    skill_block: str = "",
    sim_block: str = "",
    repair_feedback: dict[str, Any] | None = None,
    skill_incompat_warning: bool = False,
) -> str:
    v = task.view
    ex_lines = [
        f"  Example {i + 1}: solve({json.dumps(ex.inp, ensure_ascii=False)}) == {json.dumps(ex.out, ensure_ascii=False)}"
        for i, ex in enumerate(v.visible_examples)
    ]
    z3_line = f"Formal Property Invariant: {v.z3_property_hint}" if v.z3_property_hint else ""
    parts = [
        f"Implement `def {v.entrypoint}(x):` for the following specification.",
        f"Input/Output Schema: {v.input_schema}",
        f"Specification:\n{v.spec_text.strip()}",
        z3_line,
        "Visible Examples:\n" + "\n".join(ex_lines),
    ]
    if skill_block:
        parts.append(skill_block)
    if sim_block:
        parts.append(sim_block)
    if repair_feedback is not None:
        warn_line = (
            "\n- IMPORTANT SKILL-COMPATIBILITY NOTE: A previous candidate called a `concept_lib` skill but stalled "
            "with low pass rate or a schema/runtime error. That skill's input/output schema or semantics may NOT match "
            "this task; if incompatible, remove the `concept_lib` call completely and implement cleanly from scratch."
            if skill_incompat_warning
            else ""
        )
        parts.append(
            "### Previous Attempt Execution Feedback (FIX THIS EXACT DEFECT):\n"
            f"- Failure Category: {repair_feedback['failure_category']}\n"
            f"- Exact Failure Detail: {repair_feedback['failure_summary']}\n"
            f"- Visible Passed: {repair_feedback['visible_passed']}/{repair_feedback['visible_total']}"
            f"{warn_line}\n"
            f"- Previous Code:\n```python\n{repair_feedback['code']}\n```\n"
            "Write a corrected complete ```python ... ``` implementation defining `def solve(x):` that fixes the root cause above and passes all edge cases."
        )
    else:
        parts.append("Output ONE complete ```python ... ``` block defining `def solve(x):`.")
    return "\n\n".join(p for p in parts if p)


def build_self_audit_prompt(
    task: SpecTask,
    current_code: str,
    *,
    skill_block: str = "",
) -> str:
    """Domain-agnostic 1-turn boundary edge-case Self-Audit prompt (ZERO hidden info, ZERO task IDs)."""
    v = task.view
    ex_lines = [
        f"  Example {i + 1}: solve({json.dumps(ex.inp, ensure_ascii=False)}) == {json.dumps(ex.out, ensure_ascii=False)}"
        for i, ex in enumerate(v.visible_examples)
    ]
    z3_line = f"Formal Property Invariant: {v.z3_property_hint}" if v.z3_property_hint else ""
    parts = [
        "### Self-Audit: Boundary & Edge-Case Verification Pass",
        "Your current implementation below passed all visible examples, but subtle boundary edge cases often fail on stricter tests.",
        f"Input/Output Schema: {v.input_schema}",
        f"Specification:\n{v.spec_text.strip()}",
        z3_line,
        "Visible Examples:\n" + "\n".join(ex_lines),
    ]
    if skill_block:
        parts.append(skill_block)
    parts.append(
        f"Current Passing Code:\n```python\n{current_code}\n```\n\n"
        "Carefully audit EVERY requirement in the specification above against your code for:\n"
        "1. Empty or minimal inputs (empty lists/dicts/streams, single element, zero-length/degenerate ranges).\n"
        "2. Zero values, negative numbers, modular wrap-around, and canonical normalization (e.g., trimming trailing zeros, removing zero-count entries, merging adjacent items, canonical sort order).\n"
        "3. Initial state vs terminal/halt state boundaries, exact tie-breaking rules, and exact return value types.\n"
        "4. Large-input time/memory complexity (avoiding explicit materialization of huge counts or O(N^2) blowups).\n"
        "If any subtle edge-case defect exists, fix it while keeping all visible examples passing (preserve any valid `concept_lib` calls). "
        "Output ONE complete ```python ... ``` block defining `def solve(x):`."
    )
    return "\n\n".join(p for p in parts if p)


# ==============================================================================
# 5. Core Solver with Adaptive Skill-Drop (C1) & 1-Turn Self-Audit (C1 & C2)
# ==============================================================================


def _has_schema_runtime_error(summary: str) -> bool:
    s = str(summary or "")
    return any(pat in s for pat in _SCHEMA_ERROR_PATTERNS)


def solve_task_v2(
    task: SpecTask,
    *,
    arm_name: str,
    stage_label: str,
    client: PersistentLocal7BClient,
    judge: CompositionalSpecJudge,
    budget_n: int,
    seed: int,
    use_repair_loop: bool,
    use_self_audit: bool,
    enable_adaptive_skill_drop: bool,
    concept_lib: FrozenConceptLibraryView | None,
    sim_ledger: CausalMemoryLedger | None,
    prompt_archive: list[dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clib_code = concept_lib.module_code if concept_lib is not None else ""
    skill_names_set = set(concept_lib.skill_names) if concept_lib is not None else set()
    skill_block, retrieved_skills = (
        concept_lib.format_optional_contracts_for_prompt(task.view.spec_text, task.view.input_schema, top_k=3, min_sim=0.09)
        if concept_lib is not None
        else ("", [])
    )
    sys_prompt = SOLVER_SYSTEM_PROMPT_OPTIONAL_SKILLS if skill_block else SOLVER_SYSTEM_PROMPT_BASE

    calls_used = 0
    best_vis_verdict: SpecVerificationVerdict | None = None
    best_code: str = ""
    best_vis_key: tuple[int, int, int, float] = (-1, -1, -1, -1e9)
    attempts_log: list[dict[str, Any]] = []
    first_failure_record: dict[str, Any] | None = None

    # Adaptive Skill-Drop tracking (Arm C1 only)
    prior_skill_attempt_stalled = False
    adaptive_drop_waves = 0
    adaptive_drop_triggered = False

    n_waves = max(1, (int(budget_n) + 1) // 2)
    solved_visible = False
    task_crc = _task_seed_offset(task.view.task_id)

    for wave in range(n_waves):
        wave_sz = min(2, int(budget_n) - calls_used)
        if wave_sz <= 0:
            break

        drop_this_wave = bool(enable_adaptive_skill_drop and skill_block and wave >= 1 and prior_skill_attempt_stalled)
        if drop_this_wave:
            adaptive_drop_triggered = True
            adaptive_drop_waves += 1

        sim_query_base = f"{task.view.input_schema} {task.view.spec_text}"
        sim_block_fresh = (
            sim_ledger.format_for_prompt(sim_query_base, top_k=2, min_sim=0.14, repaired_only=True)
            if sim_ledger is not None
            else ""
        )
        # Candidate 1 (fresh exploration): drop skill_block completely when Adaptive Skill-Drop triggers!
        fresh_skill_block = "" if drop_this_wave else skill_block
        prompt_fresh = build_task_prompt(task, skill_block=fresh_skill_block, sim_block=sim_block_fresh, repair_feedback=None)

        if use_repair_loop and wave >= 1 and best_vis_verdict is not None and best_code:
            sim_query_rep = f"{sim_query_base} {best_vis_verdict.failure_category} {best_vis_verdict.failure_summary}"
            sim_block_rep = (
                sim_ledger.format_for_prompt(sim_query_rep, top_k=2, min_sim=0.14, repaired_only=False)
                if sim_ledger is not None
                else ""
            )
            repair_fb = {
                "failure_category": best_vis_verdict.failure_category,
                "failure_summary": best_vis_verdict.failure_summary,
                "visible_passed": best_vis_verdict.visible_passed,
                "visible_total": best_vis_verdict.visible_total,
                "code": best_code,
            }
            prompt_repair = build_task_prompt(
                task,
                skill_block=skill_block,
                sim_block=sim_block_rep,
                repair_feedback=repair_fb,
                skill_incompat_warning=drop_this_wave,
            )
            prompts_batch = [prompt_repair] + ([prompt_fresh] if wave_sz >= 2 else [])
        else:
            prompts_batch = [prompt_fresh] * wave_sz

        temps = [_TEMPERATURES_8[(calls_used + j) % len(_TEMPERATURES_8)] for j in range(wave_sz)]
        for j in range(wave_sz):
            pj = prompts_batch[j]
            prompt_archive.append({
                "arm": arm_name,
                "stage": stage_label,
                "task_id": task.view.task_id,
                "wave": wave,
                "cand_idx": calls_used + j,
                "kind": "repair" if (use_repair_loop and wave >= 1 and j == 0) else ("fresh_skill_drop" if drop_this_wave else "fresh"),
                "prompt_sha12": hashlib.sha256(pj.encode("utf-8")).hexdigest()[:12],
                "prompt_text": pj,
            })

        rep = client.generate_batch(
            prompts_batch,
            temperatures=temps,
            seed=seed + wave * 101 + task_crc,
            system_prompt=sys_prompt,
        )
        outs = list(rep.get("outputs") or [])
        tok_cnts = list(rep.get("output_token_counts") or [0] * wave_sz)

        for j in range(wave_sz):
            calls_used += 1
            raw_out = outs[j] if j < len(outs) else ""
            code = extract_python_code_block(raw_out)
            v_vis = judge.evaluate_visible_only(task, code, concept_lib_code=clib_code)
            ast_called = inspect_ast_concept_lib_calls(code, skill_names_set)
            used_skill_here = bool(ast_called or v_vis.concept_lib_used)
            latency_ok = v_vis.elapsed_ms <= CASE_LATENCY_CAP_MS * max(1, v_vis.visible_total)
            vis_key = (
                1 if (v_vis.passed and latency_ok) else 0,
                v_vis.visible_passed,
                1 if v_vis.z3_prop_ok else 0,
                -v_vis.elapsed_ms,
            )
            attempts_log.append({
                "call_idx": calls_used,
                "wave": wave,
                "kind": "repair" if (use_repair_loop and wave >= 1 and j == 0) else ("fresh_skill_drop" if drop_this_wave else "fresh"),
                "temp": temps[j],
                "output_tokens": int(tok_cnts[j]) if j < len(tok_cnts) else 0,
                "visible_passed": v_vis.visible_passed,
                "visible_total": v_vis.visible_total,
                "z3_checked": v_vis.z3_checked,
                "z3_prop_ok": v_vis.z3_prop_ok,
                "visible_all_pass": bool(v_vis.passed and latency_ok),
                "failure_category": v_vis.failure_category,
                "failure_summary": v_vis.failure_summary,
                "elapsed_ms": round(v_vis.elapsed_ms, 2),
                "ast_called_skills": ast_called,
                "runtime_called_skills": list(v_vis.called_concepts_non_none),
            })
            if used_skill_here and (v_vis.visible_passed <= 1 or _has_schema_runtime_error(v_vis.failure_summary)):
                prior_skill_attempt_stalled = True
            if vis_key > best_vis_key:
                best_vis_key = vis_key
                best_vis_verdict = v_vis
                best_code = code
            if not v_vis.passed and first_failure_record is None:
                first_failure_record = {
                    "failure_category": v_vis.failure_category,
                    "failure_summary": v_vis.failure_summary,
                    "code": code,
                }
            if v_vis.passed and latency_ok:
                solved_visible = True
                break
        if solved_visible:
            break

    # ---- Residual-Budget 1-Turn Boundary Self-Audit (Arm C1 & Arm C2 identically, visible-only!) ----
    pre_audit_code = best_code
    self_audit_info: dict[str, Any] = {
        "fired": False,
        "adopted": False,
        "unchanged": False,
        "reverted_to_orig": False,
        "audit_visible_passed": None,
        "audit_z3_prop_ok": None,
        "audit_failure_summary": "",
        "improved_full_pass": False,
        "pre_audit_hidden_passed": None,
        "post_audit_hidden_passed": None,
    }
    if use_self_audit and solved_visible and (int(budget_n) - calls_used) >= 1 and best_code:
        self_audit_info["fired"] = True
        best_used_skill = bool(inspect_ast_concept_lib_calls(best_code, skill_names_set))
        audit_skill_block = skill_block if best_used_skill else ""
        audit_prompt = build_self_audit_prompt(task, best_code, skill_block=audit_skill_block)
        prompt_archive.append({
            "arm": arm_name,
            "stage": stage_label,
            "task_id": task.view.task_id,
            "wave": 99,
            "cand_idx": calls_used,
            "kind": "self_audit",
            "prompt_sha12": hashlib.sha256(audit_prompt.encode("utf-8")).hexdigest()[:12],
            "prompt_text": audit_prompt,
        })
        audit_rep = client.generate_batch(
            [audit_prompt],
            temperatures=[0.20],
            seed=seed + 777 + task_crc,
            system_prompt=SOLVER_SYSTEM_PROMPT_OPTIONAL_SKILLS if audit_skill_block else SOLVER_SYSTEM_PROMPT_BASE,
        )
        calls_used += 1
        raw_audit = (audit_rep.get("outputs") or [""])[0]
        audit_tok = int((audit_rep.get("output_token_counts") or [0])[0])
        audit_code = extract_python_code_block(raw_audit)
        audit_v = judge.evaluate_visible_only(task, audit_code, concept_lib_code=clib_code)
        audit_lat_ok = audit_v.elapsed_ms <= CASE_LATENCY_CAP_MS * max(1, audit_v.visible_total)
        audit_ast_called = inspect_ast_concept_lib_calls(audit_code, skill_names_set)
        self_audit_info["audit_visible_passed"] = f"{audit_v.visible_passed}/{audit_v.visible_total}"
        self_audit_info["audit_z3_prop_ok"] = audit_v.z3_prop_ok
        self_audit_info["audit_failure_summary"] = audit_v.failure_summary
        attempts_log.append({
            "call_idx": calls_used,
            "wave": 99,
            "kind": "self_audit",
            "temp": 0.20,
            "output_tokens": audit_tok,
            "visible_passed": audit_v.visible_passed,
            "visible_total": audit_v.visible_total,
            "z3_checked": audit_v.z3_checked,
            "z3_prop_ok": audit_v.z3_prop_ok,
            "visible_all_pass": bool(audit_v.passed and audit_lat_ok),
            "failure_category": audit_v.failure_category,
            "failure_summary": audit_v.failure_summary,
            "elapsed_ms": round(audit_v.elapsed_ms, 2),
            "ast_called_skills": audit_ast_called,
            "runtime_called_skills": list(audit_v.called_concepts_non_none),
        })
        if audit_v.passed and audit_lat_ok:
            if audit_code.strip() != best_code.strip():
                best_code = audit_code
                self_audit_info["adopted"] = True
            else:
                self_audit_info["unchanged"] = True
        else:
            self_audit_info["reverted_to_orig"] = True

    # ---- Final Unforgeable Full Verification (STRICTLY ONCE after search completes!) ----
    full_v = judge.verify_full(task, best_code, concept_lib_code=clib_code) if best_code else judge.verify_full(task, "", concept_lib_code=clib_code)
    ast_called_final = inspect_ast_concept_lib_calls(best_code, skill_names_set)
    real_skill_used = bool(ast_called_final and full_v.concept_lib_used and (set(ast_called_final) & set(full_v.called_concepts_non_none)))
    full_latency_ok = (full_v.elapsed_ms / max(1, full_v.visible_total + full_v.hidden_total)) <= CASE_LATENCY_CAP_MS
    strict_full_pass = bool(full_v.passed and full_latency_ok)

    # Post-hoc diagnostic ONLY (never affects search): check whether adopted Self-Audit improved full grading
    if self_audit_info["adopted"] and pre_audit_code:
        pre_v = judge.verify_full(task, pre_audit_code, concept_lib_code=clib_code)
        pre_lat_ok = (pre_v.elapsed_ms / max(1, pre_v.visible_total + pre_v.hidden_total)) <= CASE_LATENCY_CAP_MS
        pre_pass = bool(pre_v.passed and pre_lat_ok)
        self_audit_info["pre_audit_hidden_passed"] = pre_v.hidden_passed
        self_audit_info["post_audit_hidden_passed"] = full_v.hidden_passed
        self_audit_info["improved_full_pass"] = bool((not pre_pass and strict_full_pass) or (full_v.hidden_passed > pre_v.hidden_passed))

    # Write Path A (`SIM` append-only record)
    sim_added: dict[str, Any] | None = None
    if sim_ledger is not None and first_failure_record is not None:
        sim_added = sim_ledger.record_failure_and_repair(
            stage_label=stage_label,
            spec_text=task.view.spec_text,
            failure_category=first_failure_record["failure_category"],
            failure_summary=first_failure_record["failure_summary"],
            failed_code=first_failure_record["code"],
            repaired_code=best_code if strict_full_pass else None,
            repair_succeeded=strict_full_pass,
        )

    adaptive_escaped = bool(adaptive_drop_triggered and (not ast_called_final) and (strict_full_pass or full_v.visible_passed >= 2))

    return {
        "task_id": task.view.task_id,
        "tier": task.view.tier,
        "arm": arm_name,
        "calls_used": calls_used,
        "strict_full_pass": strict_full_pass,
        "visible_passed": full_v.visible_passed,
        "visible_total": full_v.visible_total,
        "hidden_passed": full_v.hidden_passed,
        "hidden_total": full_v.hidden_total,
        "z3_checked": full_v.z3_checked,
        "z3_prop_ok": full_v.z3_prop_ok,
        "z3_counterexample": full_v.z3_counterexample,
        "failure_category": full_v.failure_category,
        "failure_summary": full_v.failure_summary,
        "eval_elapsed_ms": round(full_v.elapsed_ms, 2),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "retrieved_skills": retrieved_skills,
        "ast_called_skills": ast_called_final,
        "runtime_called_skills": list(full_v.called_concepts_non_none),
        "real_skill_used_and_passed": bool(strict_full_pass and real_skill_used),
        "adaptive_skill_drop": {
            "triggered": adaptive_drop_triggered,
            "drop_waves": adaptive_drop_waves,
            "escaped_without_skill": adaptive_escaped,
        },
        "self_audit": self_audit_info,
        "sim_entry_added": sim_added["entry_id"] if sim_added else None,
        "best_code": best_code,
        "attempts": attempts_log,
    }


def summarize_arm_v2(arm_label: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["strict_full_pass"])
    calls = sum(int(r["calls_used"]) for r in rows)
    skill_pass = sum(1 for r in rows if r["real_skill_used_and_passed"])
    wall = round(sum(float(r["wall_sec"]) for r in rows), 2)
    return {
        "arm_label": arm_label,
        "tasks_total": n,
        "strict_full_passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, n), 2),
        "total_calls_used": calls,
        "mean_calls_per_task": round(calls / max(1, n), 2),
        "real_skill_used_pass_count": skill_pass,
        "total_wall_sec": wall,
    }


def compute_cross_task_reuse_map(rows: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    reuse: dict[str, list[str]] = collections.defaultdict(list)
    for r in rows:
        if not r["strict_full_pass"]:
            continue
        real_set = sorted(set(r["ast_called_skills"]) & set(r["runtime_called_skills"]))
        for sk in real_set:
            if r["task_id"] not in reuse[sk]:
                reuse[sk].append(r["task_id"])
    return dict(sorted(reuse.items()))


def summarize_self_audit(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fired = [r["task_id"] for r in rows if r["self_audit"]["fired"]]
    adopted = [r["task_id"] for r in rows if r["self_audit"]["adopted"]]
    unchanged = [r["task_id"] for r in rows if r["self_audit"]["unchanged"]]
    reverted = [r["task_id"] for r in rows if r["self_audit"]["reverted_to_orig"]]
    improved = [r["task_id"] for r in rows if r["self_audit"]["improved_full_pass"]]
    return {
        "fired_count": len(fired),
        "fired_tasks": fired,
        "adopted_count": len(adopted),
        "adopted_tasks": adopted,
        "unchanged_count": len(unchanged),
        "reverted_count": len(reverted),
        "improved_count": len(improved),
        "improved_tasks": improved,
    }


def summarize_adaptive_skill_drop(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    trig = [r["task_id"] for r in rows if r["adaptive_skill_drop"]["triggered"]]
    esc = [r["task_id"] for r in rows if r["adaptive_skill_drop"]["escaped_without_skill"]]
    waves = sum(int(r["adaptive_skill_drop"]["drop_waves"]) for r in rows)
    return {
        "triggered_count": len(trig),
        "triggered_tasks": trig,
        "total_drop_waves": waves,
        "escaped_count": len(esc),
        "escaped_tasks": esc,
    }


def audit_prompts_strict(
    all_prompts: Sequence[dict[str, Any]],
    holdout_tasks: Sequence[SpecTask],
    train_tasks: Sequence[SpecTask],
) -> tuple[bool, dict[str, Any]]:
    prompt_texts = [p["prompt_text"] for p in all_prompts]
    holdout_ok, holdout_leaks = verify_zero_spec_eval_leak(prompt_texts, holdout_tasks)
    combined = "\n".join(prompt_texts)
    task_id_leaks = sorted(set(re.findall(r"R2F_(?:T[0-3]|H)\w*", combined)))
    train_hidden_leaks: list[str] = []
    for t in train_tasks:
        if t.oracle.oracle_fingerprint and t.oracle.oracle_fingerprint in combined:
            train_hidden_leaks.append(f"train_oracle_fp:{t.view.task_id}")
        for hid in t.oracle.hidden_tests[:3]:
            s_inp = json.dumps(hid.inp, separators=(",", ":"), sort_keys=True)
            if len(s_inp) >= 28 and s_inp in combined:
                train_hidden_leaks.append(f"train_hidden_inp:{t.view.task_id}")
    ok = bool(holdout_ok and len(task_id_leaks) == 0 and len(train_hidden_leaks) == 0)
    return ok, {
        "eval_leak_zero": ok,
        "total_prompts_audited": len(all_prompts),
        "holdout_leaks": holdout_leaks,
        "task_id_leaks": task_id_leaks,
        "train_hidden_leaks": train_hidden_leaks,
    }


# ==============================================================================
# 6. Main Step 0v2 Orchestrator (Micro-Smoke + Tier 1 3-Arm Ablation)
# ==============================================================================


def run_stage_r3b_step0v2(
    *,
    smoke_only: bool = False,
    budget_n: int = DEFAULT_BUDGET_PER_TASK,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 0,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    out_file = Path(out_path) if Path(out_path).is_absolute() else (REPO_ROOT / out_path)
    if out_file.name in IMMUTABLE_OUTPUT_NAMES:
        raise RuntimeError(f"IMMUTABLE_OUTPUT_OVERWRITE_BLOCKED: {out_file.name}")

    t_all0 = time.perf_counter()
    immut = verify_immutable_assets()
    if not immut["ok"]:
        raise RuntimeError(f"IMMUTABLE_ASSET_CHECK_FAILED: {immut['mismatches']}")

    hyg_start = check_gpu_and_ollama_hygiene()
    if hyg_start["ollama_ps_vram_mb"] > 0.0:
        raise RuntimeError(f"OLLAMA_RUNNING_FORBIDDEN: {hyg_start}")

    split = load_compositional_spec_arena()
    tier0_tasks = [t for t in split.train_tasks if t.view.tier == 0]
    tier1_tasks = [t for t in split.train_tasks if t.view.tier == 1]
    assert len(tier0_tasks) == 8 and len(tier1_tasks) == 8

    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)

    # Load frozen Tier 0 concept_lib (6 skills) + SIM (5 entries) & re-verify 24/24 unit tests (`train_regression == 0`)
    clib_t0, sim_t0, frozen_verify = load_and_verify_step0_frozen_assets(tier0_tasks, executor)
    print(f"=== Phase R3-B Step 0v2 Minimal Correction ({'MICRO-SMOKE' if smoke_only else 'FULL TIER-1 3-ARM'}) ===", flush=True)
    print(
        f"  Reused Frozen Tier 0 concept_lib: {frozen_verify['skill_count']} skills (SHA12={frozen_verify['module_sha12']}, "
        f"unit_regression={frozen_verify['unit_passed_total']}/{frozen_verify['unit_cases_total']}, train_regression={frozen_verify['train_regression']}) "
        f"+ SIM={frozen_verify['sim_tier0_count']} entries",
        flush=True,
    )
    print(f"  Target: Train Tier 1 (8 tasks) ONLY | Sealed Hold-out 24=UNTOUCHED | Model={DEFAULT_LOCAL_MODEL} (4-bit NF4, N={budget_n}, bs={batch_size})", flush=True)

    # --------------------------------------------------------------------------
    # PRE-RUN FAIL-FAST MICRO-SMOKE (Tier 1 first 2 tasks x 2 cands = 4 cands + branch checks)
    # --------------------------------------------------------------------------
    if smoke_only:
        # 1. Deterministic end-to-end branch verification of Adaptive Skill-Drop + Self-Audit (0 GPU)
        class _MockClient:
            def __init__(self, seq: list[list[str]]) -> None:
                self._seq = list(seq)
                self._i = 0
            def generate_batch(self, prompts: Sequence[str], *, temperatures: Sequence[float], seed: int, system_prompt: str) -> dict[str, Any]:
                outs = self._seq[min(self._i, len(self._seq) - 1)]
                self._i += 1
                return {"ok": True, "outputs": outs[: len(prompts)], "output_token_counts": [20] * len(prompts)}

        mock_prompts_a: list[dict[str, Any]] = []
        mock_c_drop = _MockClient([
            ["```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.of_integer_closed_intervals(x)\n```",
             "```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.of_integer_closed_intervals(x)\n```"],
            ["```python\ndef solve(x):\n    return 0\n```", "```python\ndef solve(x):\n    return 1\n```"],
        ])
        r_mock_drop = solve_task_v2(
            tier1_tasks[0], arm_name="MockDrop", stage_label="mock_drop",
            client=mock_c_drop, judge=judge, budget_n=4, seed=seed,  # type: ignore[arg-type]
            use_repair_loop=True, use_self_audit=True, enable_adaptive_skill_drop=True,
            concept_lib=clib_t0, sim_ledger=sim_t0.clone(), prompt_archive=mock_prompts_a,
        )
        drop_branch_ok = (
            r_mock_drop["adaptive_skill_drop"]["triggered"]
            and any(p["kind"] == "fresh_skill_drop" and OPTIONAL_SKILL_HEADER not in p["prompt_text"] for p in mock_prompts_a)
            and any("IMPORTANT SKILL-COMPATIBILITY NOTE" in p["prompt_text"] for p in mock_prompts_a)
        )

        # Self-Audit branch check using frozen Tier 0 concept_lib skill (0 oracle access!)
        mock_prompts_b: list[dict[str, Any]] = []
        skill_wrap_t0 = "```python\nimport concept_lib\ndef solve(x):\n    return concept_lib.of_integer_closed_intervals(x)\n```"
        mock_c_audit = _MockClient([
            [skill_wrap_t0, skill_wrap_t0],
            ["```python\ndef solve(x):\n    return []\n```"],
        ])
        r_mock_audit = solve_task_v2(
            tier0_tasks[0], arm_name="MockAudit", stage_label="mock_audit",
            client=mock_c_audit, judge=judge, budget_n=4, seed=seed,  # type: ignore[arg-type]
            use_repair_loop=True, use_self_audit=True, enable_adaptive_skill_drop=False,
            concept_lib=clib_t0, sim_ledger=None, prompt_archive=mock_prompts_b,
        )
        audit_branch_ok = (
            r_mock_audit["self_audit"]["fired"]
            and r_mock_audit["self_audit"]["reverted_to_orig"]
            and r_mock_audit["strict_full_pass"]
            and r_mock_audit["calls_used"] == 2
            and any(p["kind"] == "self_audit" for p in mock_prompts_b)
        )
        branch_checks_ok = bool(drop_branch_ok and audit_branch_ok)
        print(f"  [BRANCH CHECKS] drop_branch_ok={drop_branch_ok} audit_branch_ok={audit_branch_ok}", flush=True)
        assert branch_checks_ok, f"Branch verification failed: drop={drop_branch_ok} audit={audit_branch_ok}"

        # 2. Live GPU smoke on Tier 1 first 2 tasks x budget=2 (total <= 4 candidates)
        smoke_prompts: list[dict[str, Any]] = []
        smoke_rows: list[dict[str, Any]] = []
        with AirGapGuard(), PersistentLocal7BClient(model_name=DEFAULT_LOCAL_MODEL, batch_size=batch_size) as client:
            sim_sm = sim_t0.clone()
            for task in tier1_tasks[:2]:
                r = solve_task_v2(
                    task, arm_name="Smoke C1v2", stage_label="smoke_tier1",
                    client=client, judge=judge, budget_n=2, seed=seed,
                    use_repair_loop=True, use_self_audit=True, enable_adaptive_skill_drop=True,
                    concept_lib=clib_t0, sim_ledger=sim_sm, prompt_archive=smoke_prompts,
                )
                smoke_rows.append(r)
                print(
                    f"  [SMOKE {task.view.task_id}] pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                    f"calls={r['calls_used']}/2 self_audit={r['self_audit']['fired']} drop={r['adaptive_skill_drop']['triggered']} ({r['wall_sec']}s)",
                    flush=True,
                )
            toks = sorted(client.all_output_token_counts)
            p95_tok = toks[min(len(toks) - 1, int(0.95 * len(toks)))] if toks else 0
            tps = round(client.total_gen_tokens / max(0.01, client.total_gen_sec), 2)
            peak_proc = round(client.peak_proc_vram_mb, 1)
            peak_gpu = round(client.peak_gpu_total_mb, 1)

        time.sleep(1.0)
        hyg_after = check_gpu_and_ollama_hygiene()
        leak_ok, leak_rep = audit_prompts_strict(smoke_prompts, split.holdout_tasks, split.train_tasks)
        smoke_pass = (
            p95_tok < DEFAULT_MAX_NEW_TOKENS
            and tps >= MIN_SMOKE_TOK_PER_SEC
            and peak_proc <= PEAK_PROCESS_VRAM_LIMIT_MB
            and peak_gpu <= PEAK_GPU_TOTAL_LIMIT_MB
            and leak_ok
            and branch_checks_ok
            and hyg_after["python_gpu_procs"] == 0
            and hyg_after["ollama_ps_vram_mb"] == 0.0
        )
        print(
            f"  [MICRO-SMOKE VERDICT] PASS={smoke_pass} | p95_tok={p95_tok}/{DEFAULT_MAX_NEW_TOKENS} | tps={tps} | "
            f"peak_proc={peak_proc}MiB peak_gpu={peak_gpu}MiB | branch_ok={branch_checks_ok} | leak_ok={leak_ok} | gpu_procs_after={hyg_after['python_gpu_procs']}",
            flush=True,
        )
        if not smoke_pass:
            raise RuntimeError(f"FAIL_FAST_MICRO_SMOKE_ABORT: p95={p95_tok} tps={tps} proc={peak_proc} gpu={peak_gpu} leak={leak_rep} hyg={hyg_after}")
        return {"smoke_pass": True, "p95_tok": p95_tok, "tps": tps, "peak_proc_vram_mb": peak_proc, "peak_gpu_total_mb": peak_gpu, "leak_rep": leak_rep}

    # --------------------------------------------------------------------------
    # FULL TIER 1 3-ARM ORTHOGONAL ABLATION (Single Isolated GPU Worker Load)
    # --------------------------------------------------------------------------
    all_prompts: list[dict[str, Any]] = []
    t1_c0_rows: list[dict[str, Any]] = []
    t1_c2_rows: list[dict[str, Any]] = []
    t1_c1_rows: list[dict[str, Any]] = []

    with AirGapGuard(), PersistentLocal7BClient(model_name=DEFAULT_LOCAL_MODEL, batch_size=batch_size) as client:
        # ---- Arm C0: Flat Best-of-8 (NO concept_lib, NO SIM, NO repair, NO Self-Audit) ----
        print("\n--- [Tier 1] Arm C0 (Flat Best-of-8 Baseline, deterministic crc32 seed) ---", flush=True)
        for task in tier1_tasks:
            r = solve_task_v2(
                task, arm_name="Arm C0", stage_label="tier1_c0",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=False, use_self_audit=False, enable_adaptive_skill_drop=False,
                concept_lib=None, sim_ledger=None, prompt_archive=all_prompts,
            )
            t1_c0_rows.append(r)
            print(
                f"  [T1 C0] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} ({r['wall_sec']}s)",
                flush=True,
            )
        t1_c0_sum = summarize_arm_v2("Tier1 Arm C0 (Flat)", t1_c0_rows)
        el1 = round(time.perf_counter() - t_all0, 1)
        print(f"  => [Arm C0 DONE | elapsed={el1}s | est_remaining~{round(el1 * 1.9, 0)}s] pass={t1_c0_sum['strict_full_passed']}/8 calls={t1_c0_sum['total_calls_used']}", flush=True)

        # ---- Arm C2: Skill-Ablated (Frozen Tier 0 SIM + Repair + 1-Turn Self-Audit, NO concept_lib) ----
        print("\n--- [Tier 1] Arm C2 (Skill-Ablated: SIM + Repair + Self-Audit, NO concept_lib) ---", flush=True)
        sim_c2 = sim_t0.clone()
        for task in tier1_tasks:
            r = solve_task_v2(
                task, arm_name="Arm C2", stage_label="tier1_c2",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=True, use_self_audit=True, enable_adaptive_skill_drop=False,
                concept_lib=None, sim_ledger=sim_c2, prompt_archive=all_prompts,
            )
            t1_c2_rows.append(r)
            sa = r["self_audit"]
            print(
                f"  [T1 C2] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} "
                f"self_audit=(fired={sa['fired']},adopted={sa['adopted']},impr={sa['improved_full_pass']}) ({r['wall_sec']}s)",
                flush=True,
            )
        t1_c2_sum = summarize_arm_v2("Tier1 Arm C2 (SIM+Repair+SelfAudit, NoSkill)", t1_c2_rows)
        el2 = round(time.perf_counter() - t_all0, 1)
        print(f"  => [Arm C2 DONE | elapsed={el2}s | est_remaining~{round(t1_c2_sum['total_wall_sec'] * 0.9, 0)}s] pass={t1_c2_sum['strict_full_passed']}/8 calls={t1_c2_sum['total_calls_used']}", flush=True)

        # ---- Arm C1: Full Dual-Write Core + Adaptive Skill-Drop + 1-Turn Self-Audit ----
        print("\n--- [Tier 1] Arm C1 (Dual-Write Compound: Frozen Tier0 concept_lib + SIM + Repair + Adaptive Skill-Drop + Self-Audit) ---", flush=True)
        sim_c1 = sim_t0.clone()
        for task in tier1_tasks:
            r = solve_task_v2(
                task, arm_name="Arm C1", stage_label="tier1_c1",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=True, use_self_audit=True, enable_adaptive_skill_drop=True,
                concept_lib=clib_t0, sim_ledger=sim_c1, prompt_archive=all_prompts,
            )
            t1_c1_rows.append(r)
            sa = r["self_audit"]
            ad = r["adaptive_skill_drop"]
            print(
                f"  [T1 C1] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} "
                f"real_skill={r['real_skill_used_and_passed']} ({r['ast_called_skills']}) "
                f"drop={ad['triggered']} self_audit=(fired={sa['fired']},adopted={sa['adopted']},impr={sa['improved_full_pass']}) ({r['wall_sec']}s)",
                flush=True,
            )
        t1_c1_sum = summarize_arm_v2("Tier1 Arm C1 (Dual-Write+SkillDrop+SelfAudit)", t1_c1_rows)
        print(
            f"  => [Arm C1 DONE | elapsed={round(time.perf_counter() - t_all0, 1)}s] pass={t1_c1_sum['strict_full_passed']}/8 "
            f"calls={t1_c1_sum['total_calls_used']} real_skill_pass={t1_c1_sum['real_skill_used_pass_count']}/8",
            flush=True,
        )

        toks_sorted = sorted(client.all_output_token_counts)
        p95_tok = toks_sorted[min(len(toks_sorted) - 1, int(0.95 * len(toks_sorted)))] if toks_sorted else 0
        mean_tps = round(client.total_gen_tokens / max(0.01, client.total_gen_sec), 2)
        peak_proc_mb = round(client.peak_proc_vram_mb, 1)
        peak_gpu_mb = round(client.peak_gpu_total_mb, 1)
        total_gen_tokens = int(client.total_gen_tokens)
        total_gen_prompts = int(client.total_prompts_generated)

    time.sleep(1.0)
    hyg_end = check_gpu_and_ollama_hygiene()

    eval_leak_zero, leak_report = audit_prompts_strict(all_prompts, split.holdout_tasks, split.train_tasks)
    cross_task_reuse_map = compute_cross_task_reuse_map(t1_c1_rows)
    max_cross_reuse = max((len(tids) for tids in cross_task_reuse_map.values()), default=0)

    self_audit_stats = {
        "arm_c1": summarize_self_audit(t1_c1_rows),
        "arm_c2": summarize_self_audit(t1_c2_rows),
    }
    adaptive_skill_drop_stats = summarize_adaptive_skill_drop(t1_c1_rows)

    # Rule 10 visual anatomy of >= 3 failed real codes (including prompt snippet & exact failure summary)
    prompts_by_task_arm: dict[tuple[str, str], str] = {}
    for p_rec in all_prompts:
        prompts_by_task_arm[(p_rec["arm"], p_rec["task_id"])] = p_rec["prompt_text"]

    failed_anatomy: list[dict[str, Any]] = []
    for row in (t1_c1_rows + t1_c2_rows + t1_c0_rows):
        if not row["strict_full_pass"] and len(failed_anatomy) < 6:
            failed_anatomy.append({
                "arm": row["arm"],
                "task_id": row["task_id"],
                "calls_used": row["calls_used"],
                "visible": f"{row['visible_passed']}/{row['visible_total']}",
                "hidden": f"{row['hidden_passed']}/{row['hidden_total']}",
                "z3_prop_ok": row["z3_prop_ok"],
                "failure_category": row["failure_category"],
                "failure_summary": row["failure_summary"],
                "retrieved_skills": row["retrieved_skills"],
                "ast_called_skills": row["ast_called_skills"],
                "adaptive_skill_drop": row["adaptive_skill_drop"],
                "self_audit": row["self_audit"],
                "code": row["best_code"],
                "last_prompt_text": prompts_by_task_arm.get((row["arm"], row["task_id"]), ""),
            })

    # Strict Step 0v2 Go / No-Go Gates (RFC v1.1 §3.1)
    hygiene_ok = (
        immut["ok"]
        and eval_leak_zero
        and peak_proc_mb <= PEAK_PROCESS_VRAM_LIMIT_MB
        and peak_gpu_mb <= PEAK_GPU_TOTAL_LIMIT_MB
        and hyg_end["python_gpu_procs"] == 0
        and hyg_end["ollama_ps_vram_mb"] == 0.0
    )
    gate_tier0_skills_ge_4 = frozen_verify["skill_count"] >= 4
    gate_train_regression_zero = frozen_verify["train_regression"] == 0 and frozen_verify["unit_regression_100pct_pass"]
    gate_tier1_real_skill_pass_ge_2 = int(t1_c1_sum["real_skill_used_pass_count"]) >= 2
    gate_cross_task_reuse_ge_2 = max_cross_reuse >= 2
    c1_minus_c0_pass = int(t1_c1_sum["strict_full_passed"]) - int(t1_c0_sum["strict_full_passed"])
    c1_minus_c2_pass = int(t1_c1_sum["strict_full_passed"]) - int(t1_c2_sum["strict_full_passed"])
    gate_c1_gt_c0_ge_2 = c1_minus_c0_pass >= 2
    gate_c1_ge_c2 = c1_minus_c2_pass >= 0
    step0v2_pass = bool(
        hygiene_ok
        and gate_tier0_skills_ge_4
        and gate_train_regression_zero
        and gate_tier1_real_skill_pass_ge_2
        and gate_cross_task_reuse_ge_2
        and gate_c1_gt_c0_ge_2
        and gate_c1_ge_c2
    )

    payload = {
        "stage": "R3B_STEP0V2_COMPOUND_SKILL_CAUSAL_ABLATION",
        "rfc_version": "RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI_v1.1",
        "seed": int(seed),
        "deterministic_hash": "zlib.crc32(task_id) % 997",
        "model_name": DEFAULT_LOCAL_MODEL,
        "budget_per_task": int(budget_n),
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "batch_size": int(batch_size),
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "peak_process_vram_mb": peak_proc_mb,
        "peak_gpu_total_mb": peak_gpu_mb,
        "python_gpu_procs": hyg_end["python_gpu_procs"],
        "ollama_ps_vram_mb": hyg_end["ollama_ps_vram_mb"],
        "invariants": {
            "immutable_assets": immut,
            "r2f_holdout_touched": False,
            "external_ai_calls": 0,
            "airgap_guard_active": True,
            "hf_hub_offline": True,
            "prompt_audit": leak_report,
            "peak_process_vram_mb": peak_proc_mb,
            "within_6656_proc_cap": bool(peak_proc_mb <= PEAK_PROCESS_VRAM_LIMIT_MB),
            "peak_gpu_total_mb": peak_gpu_mb,
            "within_9216_total_cap": bool(peak_gpu_mb <= PEAK_GPU_TOTAL_LIMIT_MB),
            "mean_tokens_per_sec": mean_tps,
            "p95_output_tokens": p95_tok,
            "total_generated_tokens": total_gen_tokens,
            "total_generated_prompts": total_gen_prompts,
            "hygiene_start": hyg_start,
            "hygiene_end": hyg_end,
        },
        "reused_tier0_frozen_assets": {
            **frozen_verify,
            "skills": [s.__dict__ for s in clib_t0.skills],
            "module_code": clib_t0.module_code,
        },
        "sim_causal_memory": {
            "initial_tier0_count": len(sim_t0.entries),
            "entries_c1": sim_c1.entries,
            "entries_c2": sim_c2.entries,
        },
        "summary_tables": {
            "tier1_arm_c0": t1_c0_sum,
            "tier1_arm_c2": t1_c2_sum,
            "tier1_arm_c1": t1_c1_sum,
        },
        "causal_ablation_deltas_tier1": {
            "c1_minus_c0_passed": c1_minus_c0_pass,
            "c1_minus_c0_calls": int(t1_c1_sum["total_calls_used"]) - int(t1_c0_sum["total_calls_used"]),
            "c1_minus_c2_passed": c1_minus_c2_pass,
            "c1_minus_c2_calls": int(t1_c1_sum["total_calls_used"]) - int(t1_c2_sum["total_calls_used"]),
            "c2_minus_c0_passed": int(t1_c2_sum["strict_full_passed"]) - int(t1_c0_sum["strict_full_passed"]),
        },
        "cross_task_reuse_map": cross_task_reuse_map,
        "self_audit_stats": self_audit_stats,
        "adaptive_skill_drop_stats": adaptive_skill_drop_stats,
        "go_nogo_judgment": {
            "hygiene_and_invariants_ok": hygiene_ok,
            "gate_tier0_skills_ge_4": gate_tier0_skills_ge_4,
            "gate_train_regression_zero": gate_train_regression_zero,
            "gate_tier1_real_skill_pass_ge_2": gate_tier1_real_skill_pass_ge_2,
            "gate_cross_task_reuse_ge_2": gate_cross_task_reuse_ge_2,
            "gate_c1_gt_c0_ge_2": gate_c1_gt_c0_ge_2,
            "gate_c1_ge_c2": gate_c1_ge_c2,
            "step0v2_pass": step0v2_pass,
        },
        "per_task_results": {
            "tier1_c0": t1_c0_rows,
            "tier1_c2": t1_c2_rows,
            "tier1_c1": t1_c1_rows,
        },
        "rule10_failed_code_anatomy": failed_anatomy,
        "all_emitted_prompts": all_prompts,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_sha12 = _sha12(out_file)
    print(
        f"\n=== Phase R3-B Step 0v2 COMPLETE in {payload['total_wall_sec']}s | PASS={step0v2_pass} | "
        f"T1: C0={t1_c0_sum['strict_full_passed']}/8({t1_c0_sum['total_calls_used']}c) "
        f"C2={t1_c2_sum['strict_full_passed']}/8({t1_c2_sum['total_calls_used']}c) "
        f"C1={t1_c1_sum['strict_full_passed']}/8({t1_c1_sum['total_calls_used']}c, realSkillPass={t1_c1_sum['real_skill_used_pass_count']}, maxCrossReuse={max_cross_reuse}) | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_prompts)} prompts) | PeakProc={peak_proc_mb}MiB PeakGPU={peak_gpu_mb}MiB GPUProcsEnd={hyg_end['python_gpu_procs']} | "
        f"Output={out_file} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase R3-B Step 0v2 Minimal Correction Tier 1 3-Arm Ablation")
    ap.add_argument("--gpu-worker", action="store_true")
    ap.add_argument("--model", type=str, default=DEFAULT_LOCAL_MODEL)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET_PER_TASK)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = ap.parse_args()
    if args.gpu_worker:
        _gpu_worker_loop(args.model, batch_size=args.batch_size)
        return
    run_stage_r3b_step0v2(
        smoke_only=args.smoke_only,
        budget_n=args.budget,
        batch_size=args.batch_size,
        seed=args.seed,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
