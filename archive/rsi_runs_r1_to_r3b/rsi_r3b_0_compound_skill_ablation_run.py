"""NEURO-RSI Phase R3-B Step 0 — Domain-Agnostic Dual-Write Compound Skill (`concept_lib`) × Causal Memory (`SIM`) Ablation (`rsi_r3b_0_compound_skill_ablation_run.py`).

Strictly implements `specs/RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI.md` (FROZEN v1.0, SHA-256: 43dec3618e3c) §3.1:
- 100% Offline & Zero External AI: `AirGapGuard` ON, `HF_HUB_OFFLINE=1`, `external_ai_calls == 0`,
  local RTX 3080 `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4 (`max_new_tokens=1280`, `Peak GPU <= 9,216 MiB`,
  isolated `--gpu-worker` subprocess -> `python_gpu_procs == 0`, `ollama ps == 0.0 MiB`).
- Immutable assets untouched (0 bytes modified): Frozen 39, Immutable 3, `rsi/` core, `envs/compositional_spec_arena.py`,
  `data/r2f_compositional_spec/tasks_r2f_frozen.json` (`82a176c4a3bd`), `manifest_r2f.json` (`1e8d602c2952`), all past JSONs.
- Sealed Hold-out 24 strictly untouched (`r2f_holdout_touched == False`): Step 0 runs ONLY on Train 16
  (Stage A: Tier 0 [8 tasks] -> Stage B: Tier 1 [8 tasks]).
- Dual-Write RSI Core (100% domain-agnostic, ZERO task-ID mappings, ZERO 80-char docstring truncation):
  * Write Path A (`SIM`): Append-only causal failure/repair ledger retrieved via pure TF-IDF lexical similarity.
  * Write Path B (`concept_lib`): Automatic AST extraction of non-trivial Python skills (`ast_nodes >= 15`,
    no builtin aliases, leading `_` stripped, safe imports only, FULL signature + FULL docstring + captured I/O
    examples + 100% passing unit regression suite) executable via `import concept_lib`.
- Strict 3-Arm Orthogonal Ablation (`<= 8` calls/task, identical model & early-stop on visible+Z3 pass, `seed=0`):
  * Stage A (Tier 0): `Arm C0` (Flat Best-of-8) vs `Arm C1` (Dual-Write Core -> extracts frozen Tier 0 `concept_lib` & `SIM`).
  * Stage B (Tier 1): `Arm C0` (Flat Best-of-8) vs `Arm C2` (`SIM` + verify-repair WITHOUT `concept_lib`)
    vs `Arm C1` (`concept_lib` + `SIM` + verify-repair), with AST + runtime non-`None` skill call verification.
- Output: `sandbox_outputs/rsi_r3b/stage_r3b_0_compound_skill_ablation_seed0.json` (HARD STOP for independent audit).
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
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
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
DEFAULT_MAX_INPUT_TOKENS: int = 3072
DEFAULT_BATCH_SIZE: int = 2
DEFAULT_BUDGET_PER_TASK: int = 8
SKILL_MIN_AST_NODES: int = 15
CASE_LATENCY_CAP_MS: float = 300.0
PEAK_GPU_LIMIT_MB: float = 9216.0
MIN_SMOKE_TOK_PER_SEC: float = 10.0

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r3b/stage_r3b_0_compound_skill_ablation_seed0.json"
_IPC_PREFIX: str = "__R3B_IPC_JSON__:"

EXPECTED_IMMUTABLE_SHA12: dict[str, str] = {
    "rsi/constitution.py": "c5d70dcc53d8",
    "rsi/task_protocol.py": "319b80aa61c4",
    "rsi/math_algo_arena.py": "d0665b94f806",
    "data/r2f_compositional_spec/tasks_r2f_frozen.json": "82a176c4a3bd",
    "data/r2f_compositional_spec/manifest_r2f.json": "1e8d602c2952",
    "sandbox_outputs/rsi_r3/stage_r3_05_arc3_3way_orthogonal_seed0.json": "5227b5acc7be",
}

IMMUTABLE_OUTPUT_NAMES: frozenset[str] = frozenset(
    {
        "stage_r3_05_arc3_3way_orthogonal_seed0.json",
        "stage_r3_0_arc3_world_model_probe_seed0.json",
        "stage_r2i_2b_unseen_part2_and_combined_seed0.json",
        "stage_r2f_2_holdout_seed0.json",
        "stage_r2f_1_step1_profile_seed0.json",
        "stage_r2f_0_calibration_seed0.json",
    }
)

SAFE_SKILL_IMPORTS: frozenset[str] = frozenset(
    {
        "math", "collections", "itertools", "functools", "bisect", "heapq",
        "fractions", "decimal", "operator", "typing", "statistics", "copy", "re",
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


def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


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
# 1. Persistent Isolated GPU Worker (Qwen2.5-Coder-7B-Instruct 4-bit NF4)
# ==============================================================================

SOLVER_SYSTEM_PROMPT_BASE: str = (
    "You are an expert Python algorithm engineer.\n"
    "Respond with AT MOST 2 short sentences of reasoning, then ONE clean ```python ... ``` code block defining `def solve(x):`.\n"
    "STRICT RULES:\n"
    "- Allowed stdlib imports ONLY: math, collections, itertools, functools, bisect, heapq, fractions, decimal, operator, typing, statistics, copy, re (plus `concept_lib` ONLY if skills are listed in the prompt).\n"
    "- NEVER use `open`, `eval`, `exec`, `getattr`, `setattr`, `type`, or `.remove(...)` (use `isinstance(...)` and list comprehensions).\n"
    "- Handle edge cases cleanly (empty inputs, negative numbers, ties, zero cancellation, exact return types) and run in < 100ms.\n"
    "- Modular design: place reusable core algorithmic logic in clean, well-named helper function(s) with full docstrings, and call them from `solve(x)`."
)

SOLVER_SYSTEM_PROMPT_WITH_SKILLS: str = (
    SOLVER_SYSTEM_PROMPT_BASE
    + "\n- REUSE VERIFIED SKILLS: Whenever a listed `concept_lib.<fn>(...)` skill matches a subproblem of the specification, "
    "you SHOULD `import concept_lib` and call `concept_lib.<fn>(...)` directly instead of re-implementing that subproblem from scratch."
)


def _gpu_worker_loop(model_name: str, batch_size: int) -> None:
    """Isolated CUDA subprocess: loads 4-bit NF4 7B once under <= 9,216 MiB cap with AirGapGuard ON."""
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
            torch.cuda.set_per_process_memory_fraction(0.72, 0)
        except Exception:
            pass

    with AirGapGuard(), HybridLocalModelSession(model_name, adapter_dir=None, quantize_4bit=True) as sess:
        torch.cuda.empty_cache()
        _emit({
            "event": "ready",
            "model_name": model_name,
            "vram_baseline_mb": sess.vram_baseline_mb,
            "vram_loaded_mb": read_nvidia_smi_vram_mb(),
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
                    rep["peak_vram_mb"] = max(float(vram_d.get("peak_nvidia_smi_mb", 0.0)), read_nvidia_smi_vram_mb())
                    _emit(rep)
                except Exception as exc:
                    _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


class PersistentLocal7BClient:
    """Context-managed parent client communicating with isolated `--gpu-worker` subprocess."""

    def __init__(self, *, model_name: str = DEFAULT_LOCAL_MODEL, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        self.model_name = model_name
        self.batch_size = int(batch_size)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_fh: Any = None
        self._stderr_log: Path = REPO_ROOT / ".sandbox_tmp" / "r3b_gpu_worker_stderr.log"
        self.peak_gpu_mb: float = 0.0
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
        self.peak_gpu_mb = max(self.peak_gpu_mb, float(ready.get("vram_loaded_mb", 0.0)))
        if self.peak_gpu_mb > PEAK_GPU_LIMIT_MB:
            raise RuntimeError(f"PEAK_GPU_LIMIT_EXCEEDED_ON_LOAD: {self.peak_gpu_mb} > {PEAK_GPU_LIMIT_MB}")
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
        vram_now = max(float(rep.get("peak_vram_mb", 0.0)), check_gpu_and_ollama_hygiene()["vram_mb"])
        self.peak_gpu_mb = max(self.peak_gpu_mb, vram_now)
        if self.peak_gpu_mb > PEAK_GPU_LIMIT_MB:
            raise RuntimeError(f"PEAK_GPU_LIMIT_EXCEEDED: {self.peak_gpu_mb} > {PEAK_GPU_LIMIT_MB}")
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
# 2. Pure Lexical TF-IDF Utility (100% Domain-Agnostic, Zero Task-ID Mapping)
# ==============================================================================


def _tokenize_generic(text: str) -> list[str]:
    """Extract normalized alphanumeric content tokens + bigrams (zero domain dictionaries)."""
    # Split camelCase / snake_case cleanly
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    s = s.replace("_", " ").lower()
    raw = re.findall(r"[a-z]{2,}", s)
    toks: list[str] = []
    for w in raw:
        if w in _STOPWORDS:
            continue
        # Light generic suffix stem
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
    """Rank `(doc_id, doc_text)` pairs against `query_text` via pure TF-IDF cosine similarity."""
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
        out: dict[str, float] = {}
        for w, c in tf.items():
            idf = math.log((n_docs + 1.0) / (df[w] + 1.0)) + 1.0
            out[w] = (1.0 + math.log(float(c))) * idf
        return out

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
# 3. Write Path A: Append-Only Causal Memory Ledger (`SIM`)
# ==============================================================================


class CausalMemoryLedger:
    """Append-only structured causal failure & repair memory (100% domain-agnostic, zero task IDs)."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []

    def clone(self) -> "CausalMemoryLedger":
        c = CausalMemoryLedger()
        c.entries = [json.loads(json.dumps(e)) for e in self.entries]
        return c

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
        # Extract generic error class & concise keywords (NEVER store task_id!)
        err_match = re.search(r"([A-Za-z]+Error|timeout|Z3 property falsified|mismatch|ast_shield)", failure_summary or "", flags=re.IGNORECASE)
        err_type = err_match.group(1) if err_match else failure_category
        spec_kws = sorted(set(_tokenize_generic(spec_text)[:18]))[:12]

        diff_lesson = ""
        if repair_succeeded and repaired_code:
            diff_lines = [
                ln for ln in difflib.unified_diff(
                    failed_code.splitlines(), repaired_code.splitlines(), lineterm="", n=0
                )
                if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith("+++") and not ln.startswith("---")
            ]
            added_preview = " | ".join(ln[1:].strip() for ln in diff_lines if ln.startswith("+") and ln[1:].strip())[:180]
            diff_lesson = f"Resolved {failure_category} ({err_type}) via code fix: {added_preview}"
        else:
            diff_lesson = f"Avoid recurring {failure_category} ({err_type}): {(failure_summary or '')[:160]}"

        entry = {
            "entry_id": f"SIM_{len(self.entries) + 1:03d}",
            "stage": stage_label,
            "failure_category": failure_category,
            "error_type": err_type,
            "spec_keywords": spec_kws,
            "failure_excerpt": (failure_summary or "")[:200],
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


# ==============================================================================
# 4. Write Path B: Verified Executable Skill Library (`concept_lib`)
# ==============================================================================


_TRACE_HELPER_WORKER = r"""
import builtins, contextlib, io, json, sys, types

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

def _jsonable(v):
    try:
        json.dumps(v)
        return True
    except Exception:
        return False

def _main():
    p = json.loads(sys.stdin.read())
    code = p["code"]
    target_fns = list(p["target_fns"])
    inputs = list(p["inputs"])
    ns = {"__builtins__": _safe_builtins(), "__name__": "__trace__"}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(code, "<trace>", "exec"), ns)
    traces = {fn: [] for fn in target_fns}
    for fn_name in target_fns:
        orig = ns.get(fn_name)
        if not callable(orig):
            continue
        def _mk(f, nm):
            def _wrapped(*args, **kwargs):
                res = f(*args, **kwargs)
                if len(traces[nm]) < 4 and _jsonable(list(args)) and _jsonable(kwargs) and _jsonable(res):
                    traces[nm].append({"args": list(args), "kwargs": dict(kwargs), "out": res})
                return res
            return _wrapped
        ns[fn_name] = _mk(orig, fn_name)
    solve_fn = ns.get("solve")
    for inp in inputs:
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                solve_fn(inp)
        except Exception:
            pass
    print(json.dumps({"ok": True, "traces": traces}, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""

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


def _count_ast_nodes(node: ast.AST) -> int:
    return sum(1 for _ in ast.walk(node))


def _is_trivial_builtin_alias(fn_node: ast.FunctionDef) -> bool:
    """Reject trivial 1-line builtin wrappers (e.g. `return sorted(x)` or `return len(x)`)."""
    body = [s for s in fn_node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, ast.Return) and isinstance(stmt.value, (ast.Call, ast.Name, ast.Constant, ast.Subscript)):
        return _count_ast_nodes(stmt) < 12
    return False


def _derive_generic_skill_name(spec_text: str, existing: set[str]) -> str:
    """Automatically derive a clean descriptive snake_case function name strictly from `spec_text` (ZERO task IDs)."""
    first_line = (spec_text.strip().splitlines() or ["compute_spec"])[0]
    words = [w for w in re.findall(r"[a-zA-Z]{2,}", first_line.lower()) if w not in _STOPWORDS][:4]
    base = "_".join(words) if words else "transform_data"
    base = re.sub(r"[^a-z0-9_]", "", base).lstrip("_0123456789") or "transform_data"
    name = base[:36]
    idx = 2
    while name in existing:
        name = f"{base[:32]}_{idx}"
        idx += 1
    return name


def _extract_safe_imports_from_tree(tree: ast.Module) -> list[str]:
    imps: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for al in node.names:
                root_m = al.name.split(".")[0]
                if root_m in SAFE_SKILL_IMPORTS:
                    imps.append(f"import {al.name}" + (f" as {al.asname}" if al.asname else ""))
        elif isinstance(node, ast.ImportFrom):
            root_m = (node.module or "").split(".")[0]
            if root_m in SAFE_SKILL_IMPORTS:
                names = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in node.names)
                imps.append(f"from {node.module} import {names}")
    return imps


def _collect_local_callees(fn_node: ast.FunctionDef, all_fn_names: set[str]) -> set[str]:
    called: set[str] = set()
    for n in ast.walk(fn_node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in all_fn_names and n.func.id != fn_node.name:
            called.add(n.func.id)
    return called


@dataclass
class VerifiedSkill:
    name: str
    signature: str
    docstring: str
    source_code: str
    imports: list[str]
    ast_nodes: int
    io_examples: list[dict[str, Any]]
    unit_tests: list[dict[str, Any]]
    unit_passed: int
    unit_total: int
    from_helper: bool


class VerifiedConceptLibrary:
    """Executable verified skill library (`concept_lib`) with full signatures, full docstrings & 100% unit regression."""

    def __init__(self, executor: ToolExecutionProtocol) -> None:
        self.executor = executor
        self.skills: list[VerifiedSkill] = []
        self.imports_pool: list[str] = []

    def clone(self) -> "VerifiedConceptLibrary":
        c = VerifiedConceptLibrary(self.executor)
        c.skills = [VerifiedSkill(**json.loads(json.dumps(s.__dict__))) for s in self.skills]
        c.imports_pool = list(self.imports_pool)
        return c

    def build_module_code(self, extra_skill: VerifiedSkill | None = None) -> str:
        skills_all = list(self.skills) + ([extra_skill] if extra_skill is not None else [])
        if not skills_all:
            return ""
        seen_imp: set[str] = set()
        imp_lines: list[str] = []
        for s in skills_all:
            for im in s.imports:
                if im not in seen_imp:
                    seen_imp.add(im)
                    imp_lines.append(im)
        parts = ['"""Auto-extracted verified reusable skills (`concept_lib`)."""']
        if imp_lines:
            parts.append("\n".join(sorted(imp_lines)))
        for s in skills_all:
            parts.append(s.source_code.strip())
        return "\n\n\n".join(parts) + "\n"

    def run_unit_regression(self, module_code: str, skills_list: Sequence[VerifiedSkill]) -> tuple[bool, list[dict[str, Any]], str]:
        if not module_code.strip():
            return True, [], ""
        ok_ast, r_ast = audit_rsi_candidate_ast(module_code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            return False, [], f"concept_lib_ast_fail:{r_ast}"
        tests = [{"fn_name": s.name, "cases": s.unit_tests} for s in skills_list]
        res = self.executor.execute_python_json(
            _UNIT_TEST_CONCEPT_LIB_WORKER,
            payload={"concept_lib_code": module_code, "tests": tests},
            policy=SandboxPolicy(timeout_sec=4.0, max_memory_mb=512, max_processes=2, max_retries=1, allow_network=False, trusted_solver_worker=True),
            use_solver_venv=False,
        )
        if not res.ok or not isinstance(res.parsed_json, dict):
            return False, [], f"unit_worker_err:{res.stderr or res.shield_reason}"
        pj = res.parsed_json
        return bool(pj.get("ok")), list(pj.get("results") or []), str(pj.get("error") or "")

    def try_extract_and_register(self, task: SpecTask, verified_code: str) -> list[dict[str, Any]]:
        """Extract non-trivial reusable skills (`ast_nodes >= 15`), trace real I/O unit tests, & verify 100% PASS."""
        try:
            tree = ast.parse(verified_code)
        except SyntaxError:
            return []

        imports = _extract_safe_imports_from_tree(tree)
        top_fns: dict[str, ast.FunctionDef] = {
            n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
        }
        if not top_fns:
            return []

        existing_names = {s.name for s in self.skills}
        all_top_names = set(top_fns.keys())

        def _transitive_callees(root_nm: str) -> list[str]:
            seen_c: set[str] = set()
            order: list[str] = []
            stack = list(_collect_local_callees(top_fns[root_nm], all_top_names))
            while stack:
                cn = stack.pop()
                if cn in seen_c or cn == root_nm or cn not in top_fns:
                    continue
                seen_c.add(cn)
                order.append(cn)
                for nxt in _collect_local_callees(top_fns[cn], all_top_names):
                    if nxt not in seen_c:
                        stack.append(nxt)
            return order

        non_solve_helpers = [
            fn for nm, fn in top_fns.items()
            if nm != "solve"
            and _count_ast_nodes(fn) >= SKILL_MIN_AST_NODES
            and not _is_trivial_builtin_alias(fn)
        ]

        candidates_to_test: list[tuple[str, str, ast.FunctionDef, bool, list[dict[str, Any]]]] = []
        # 1. Prefer named helper functions traced on the 4 visible examples
        if non_solve_helpers:
            helper_names = [fn.name for fn in non_solve_helpers]
            tr_res = self.executor.execute_python_json(
                _TRACE_HELPER_WORKER,
                payload={"code": verified_code, "target_fns": helper_names, "inputs": [e.inp for e in task.view.visible_examples]},
                policy=SandboxPolicy(timeout_sec=3.0, max_memory_mb=512, max_processes=2, max_retries=1, allow_network=False, trusted_solver_worker=True),
                use_solver_venv=False,
            )
            traces_map = (tr_res.parsed_json or {}).get("traces", {}) if (tr_res.ok and isinstance(tr_res.parsed_json, dict)) else {}
            for fn in non_solve_helpers:
                cases = list(traces_map.get(fn.name) or [])
                if not cases:
                    continue
                clean_name = fn.name.lstrip("_") or _derive_generic_skill_name(task.view.spec_text, existing_names)
                if clean_name in existing_names:
                    clean_name = f"{clean_name}_v2"
                if clean_name in existing_names:
                    continue
                candidates_to_test.append((fn.name, clean_name, fn, True, cases))

        # 2. Fallback: if no helper passed tracing, extract the verified `solve` logic with descriptive name & FULL spec docstring
        if not candidates_to_test and "solve" in top_fns:
            s_fn = top_fns["solve"]
            if _count_ast_nodes(s_fn) >= SKILL_MIN_AST_NODES and not _is_trivial_builtin_alias(s_fn):
                clean_name = _derive_generic_skill_name(task.view.spec_text, existing_names)
                cases = [{"args": [e.inp], "kwargs": {}, "out": e.out} for e in task.view.visible_examples]
                candidates_to_test.append(("solve", clean_name, s_fn, False, cases))

        registered_reports: list[dict[str, Any]] = []
        for orig_name, clean_name, fn_node, from_helper, cases in candidates_to_test:
            # Rename function cleanly (strip leading `_`, never expose `solve` name) & bundle any local callees inside body
            fn_copy = ast.parse(ast.unparse(fn_node)).body[0]
            assert isinstance(fn_copy, ast.FunctionDef)
            fn_copy.name = clean_name
            if orig_name != clean_name:
                for sub in ast.walk(fn_copy):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == orig_name:
                        sub.func.id = clean_name

            deps = _transitive_callees(orig_name)
            dep_nodes = [ast.parse(ast.unparse(top_fns[dn])).body[0] for dn in deps]

            orig_doc = ast.get_docstring(fn_copy) or ""
            spec_clean = " ".join(task.view.spec_text.strip().split())
            if from_helper and len(orig_doc) >= 24:
                full_doc = f"{orig_doc} (Context schema: {task.view.input_schema})"
            else:
                full_doc = f"Schema: {task.view.input_schema}. Specification: {spec_clean}"
            full_doc = re.sub(r"R2F_T\d+_\d+", "task", full_doc)

            if fn_copy.body and isinstance(fn_copy.body[0], ast.Expr) and isinstance(fn_copy.body[0].value, ast.Constant) and isinstance(fn_copy.body[0].value.value, str):
                fn_copy.body[0] = ast.Expr(value=ast.Constant(value=full_doc))
            else:
                fn_copy.body.insert(0, ast.Expr(value=ast.Constant(value=full_doc)))
            if dep_nodes:
                fn_copy.body = [fn_copy.body[0]] + dep_nodes + fn_copy.body[1:]

            fn_src = ast.unparse(fn_copy)
            sig_args = ast.unparse(fn_copy.args)
            sig_str = f"def {clean_name}({sig_args})"
            nodes_cnt = _count_ast_nodes(fn_copy)

            cand_skill = VerifiedSkill(
                name=clean_name,
                signature=sig_str,
                docstring=full_doc,
                source_code=fn_src,
                imports=imports,
                ast_nodes=nodes_cnt,
                io_examples=cases[:2],
                unit_tests=cases[:4],
                unit_passed=0,
                unit_total=len(cases[:4]),
                from_helper=from_helper,
            )
            trial_code = self.build_module_code(extra_skill=cand_skill)
            ok_reg, res_list, reg_err = self.run_unit_regression(trial_code, list(self.skills) + [cand_skill])
            if ok_reg:
                last_r = res_list[-1] if res_list else {"passed": len(cand_skill.unit_tests), "total": len(cand_skill.unit_tests)}
                cand_skill.unit_passed = int(last_r["passed"])
                cand_skill.unit_total = int(last_r["total"])
                self.skills.append(cand_skill)
                existing_names.add(clean_name)
                registered_reports.append({
                    "name": clean_name, "signature": sig_str, "ast_nodes": nodes_cnt,
                    "from_helper": from_helper, "unit_passed": cand_skill.unit_passed,
                    "unit_total": cand_skill.unit_total, "registered": True, "error": "",
                })
            else:
                registered_reports.append({
                    "name": clean_name, "signature": sig_str, "ast_nodes": nodes_cnt,
                    "from_helper": from_helper, "registered": False, "error": reg_err or str(res_list[-1:] if res_list else ""),
                })
        return registered_reports

    def retrieve_top_k(self, spec_text: str, input_schema: str, top_k: int = 3, *, min_sim: float = 0.09) -> list[tuple[VerifiedSkill, float]]:
        if not self.skills:
            return []
        docs = [(s.name, f"{s.name} {s.signature} {s.docstring}") for s in self.skills]
        ranked = _tfidf_rank(f"{input_schema} {spec_text}", docs, top_k=top_k)
        by_name = {s.name: s for s in self.skills}
        return [(by_name[nm], sim) for nm, sim in ranked if nm in by_name and sim >= min_sim]

    def format_contracts_for_prompt(self, spec_text: str, input_schema: str, top_k: int = 3, *, min_sim: float = 0.09) -> tuple[str, list[dict[str, Any]]]:
        hits = self.retrieve_top_k(spec_text, input_schema, top_k=top_k, min_sim=min_sim)
        if not hits:
            return "", []
        lines = [
            "### Verified Executable Skills Available via `import concept_lib` (DO NOT redefine these; call `concept_lib.<fn>(...)` directly when applicable):"
        ]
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

    def export_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "signature": s.signature,
                "docstring": s.docstring,
                "ast_nodes": s.ast_nodes,
                "from_helper": s.from_helper,
                "unit_passed": s.unit_passed,
                "unit_total": s.unit_total,
                "io_examples": s.io_examples,
                "source_code": s.source_code,
            }
            for s in self.skills
        ]


# ==============================================================================
# 5. AST Real Concept-Lib Call Checker (Eliminates Dummy `import concept_lib`)
# ==============================================================================


def inspect_ast_concept_lib_calls(code: str, registered_skill_names: set[str]) -> list[str]:
    """Return sorted list of `concept_lib` skill names genuinely CALLED (not just imported) in AST."""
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


# ==============================================================================
# 6. Prompt Builders (100% Zero-Hint, Zero-Task-ID, Full Contract Injection)
# ==============================================================================


def build_task_prompt(
    task: SpecTask,
    *,
    skill_block: str = "",
    sim_block: str = "",
    repair_feedback: dict[str, Any] | None = None,
) -> str:
    v = task.view
    ex_lines = [
        f"  Example {i + 1}: solve({json.dumps(ex.inp, ensure_ascii=False)}) == {json.dumps(ex.out, ensure_ascii=False)}"
        for i, ex in enumerate(v.visible_examples)
    ]
    z3_line = f"\nFormal Property Invariant: {v.z3_property_hint}\n" if v.z3_property_hint else ""
    parts = [
        f"Implement `def {v.entrypoint}(x):` for the following specification.",
        f"Input/Output Schema: {v.input_schema}",
        f"Specification:\n{v.spec_text.strip()}",
        z3_line.strip(),
        "Visible Examples:\n" + "\n".join(ex_lines),
    ]
    if skill_block:
        parts.append(skill_block)
    if sim_block:
        parts.append(sim_block)
    if repair_feedback is not None:
        parts.append(
            "### Previous Attempt Execution Feedback (FIX THIS EXACT DEFECT):\n"
            f"- Failure Category: {repair_feedback['failure_category']}\n"
            f"- Exact Failure Detail: {repair_feedback['failure_summary']}\n"
            f"- Visible Passed: {repair_feedback['visible_passed']}/{repair_feedback['visible_total']}\n"
            f"- Previous Code:\n```python\n{repair_feedback['code']}\n```\n"
            "Write a corrected complete ```python ... ``` implementation defining `def solve(x):` that fixes the root cause above and passes all edge cases."
        )
    else:
        parts.append("Output ONE complete ```python ... ``` block defining `def solve(x):`.")
    return "\n\n".join(p for p in parts if p)


# ==============================================================================
# 7. Core Task Solver (Shared by Arm C0, Arm C1, Arm C2 under Exact Same Budget)
# ==============================================================================


def solve_task_with_arm(
    task: SpecTask,
    *,
    arm_name: str,
    stage_label: str,
    client: PersistentLocal7BClient,
    judge: CompositionalSpecJudge,
    budget_n: int,
    seed: int,
    use_repair_loop: bool,
    concept_lib: VerifiedConceptLibrary | None,
    sim_ledger: CausalMemoryLedger | None,
    prompt_archive: list[dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clib_code = concept_lib.build_module_code() if concept_lib is not None else ""
    skill_names_set = {s.name for s in concept_lib.skills} if concept_lib is not None else set()
    skill_block, retrieved_skills = (
        concept_lib.format_contracts_for_prompt(task.view.spec_text, task.view.input_schema, top_k=3)
        if concept_lib is not None
        else ("", [])
    )
    sys_prompt = SOLVER_SYSTEM_PROMPT_WITH_SKILLS if skill_block else SOLVER_SYSTEM_PROMPT_BASE

    calls_used = 0
    best_vis_verdict: SpecVerificationVerdict | None = None
    best_code: str = ""
    best_vis_key: tuple[int, int, int, float] = (-1, -1, -1, -1e9)
    attempts_log: list[dict[str, Any]] = []
    first_failure_record: dict[str, Any] | None = None

    n_waves = max(1, (int(budget_n) + 1) // 2)
    solved_visible = False

    for wave in range(n_waves):
        wave_sz = min(2, int(budget_n) - calls_used)
        if wave_sz <= 0:
            break

        sim_query_base = f"{task.view.input_schema} {task.view.spec_text}"
        sim_block_fresh = (
            sim_ledger.format_for_prompt(sim_query_base, top_k=2, min_sim=0.14, repaired_only=True)
            if sim_ledger is not None
            else ""
        )
        prompt_fresh = build_task_prompt(task, skill_block=skill_block, sim_block=sim_block_fresh, repair_feedback=None)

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
            prompt_repair = build_task_prompt(task, skill_block=skill_block, sim_block=sim_block_rep, repair_feedback=repair_fb)
            # Hybrid wave: Candidate 0 = targeted execution-driven repair; Candidate 1 = clean fresh exploration (anti-fixation!)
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
                "prompt_sha12": hashlib.sha256(pj.encode("utf-8")).hexdigest()[:12],
                "prompt_text": pj,
            })

        rep = client.generate_batch(
            prompts_batch,
            temperatures=temps,
            seed=seed + wave * 101 + abs(hash(task.view.task_id)) % 997,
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

    # Final unforgeable full verification (4 visible + 12 hidden OOD + real Z3 + runtime concept_lib trace)
    full_v = judge.verify_full(task, best_code, concept_lib_code=clib_code) if best_code else judge.verify_full(task, "", concept_lib_code=clib_code)
    ast_called_final = inspect_ast_concept_lib_calls(best_code, skill_names_set)
    real_skill_used = bool(ast_called_final and full_v.concept_lib_used and set(ast_called_final) & set(full_v.called_concepts_non_none))
    # Per-case latency check: total across 16 cases <= 16 * 300ms (and mean <= 300ms)
    full_latency_ok = (full_v.elapsed_ms / max(1, full_v.visible_total + full_v.hidden_total)) <= CASE_LATENCY_CAP_MS
    strict_full_pass = bool(full_v.passed and full_latency_ok)

    # Record causal failure/repair lesson to SIM if enabled (Write Path A)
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
        "sim_entry_added": sim_added["entry_id"] if sim_added else None,
        "best_code": best_code,
        "attempts": attempts_log,
    }


def summarize_tier_arm(arm_label: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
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


# ==============================================================================
# 8. Main Step 0 Orchestrator (Micro-Smoke + Stage A Tier 0 + Stage B Tier 1)
# ==============================================================================


def run_stage_r3b_step0(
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
    # STRICT HOLD-OUT 24 ISOLATION: Step 0 NEVER exposes or evaluates split.holdout_tasks!
    tier0_tasks = [t for t in split.train_tasks if t.view.tier == 0]
    tier1_tasks = [t for t in split.train_tasks if t.view.tier == 1]
    assert len(tier0_tasks) == 8 and len(tier1_tasks) == 8, f"Expected 8+8 train tasks, got {len(tier0_tasks)}+{len(tier1_tasks)}"

    executor = ToolExecutionProtocol()
    judge = CompositionalSpecJudge(executor=executor, enable_z3=True, timeout_sec=3.0, max_memory_mb=512)

    print(f"=== Phase R3-B Step 0 Compound Skill & Causal Memory Ablation ({'MICRO-SMOKE' if smoke_only else 'FULL TRAIN-16'}) ===", flush=True)
    print(f"  Train 16 ONLY: Tier 0={len(tier0_tasks)} + Tier 1={len(tier1_tasks)} | Sealed Hold-out 24=UNTOUCHED", flush=True)
    print(f"  Model={DEFAULT_LOCAL_MODEL} (4-bit NF4, AirGapGuard ON, HF_HUB_OFFLINE=1, batch_size={batch_size}, max_new_tokens={DEFAULT_MAX_NEW_TOKENS})", flush=True)

    # --------------------------------------------------------------------------
    # PRE-RUN FAIL-FAST MICRO-SMOKE (Rules 5 & 11: Tier 0 first 2 tasks x 2 cands = 4)
    # --------------------------------------------------------------------------
    if smoke_only:
        smoke_prompts: list[dict[str, Any]] = []
        smoke_clib = VerifiedConceptLibrary(executor)
        smoke_sim = CausalMemoryLedger()
        smoke_rows: list[dict[str, Any]] = []
        extracted_smoke: list[dict[str, Any]] = []
        with AirGapGuard(), PersistentLocal7BClient(model_name=DEFAULT_LOCAL_MODEL, batch_size=batch_size) as client:
            for task in tier0_tasks[:2]:
                r = solve_task_with_arm(
                    task, arm_name="Smoke C1", stage_label="smoke_tier0",
                    client=client, judge=judge, budget_n=2, seed=seed,
                    use_repair_loop=False, concept_lib=smoke_clib, sim_ledger=smoke_sim,
                    prompt_archive=smoke_prompts,
                )
                smoke_rows.append(r)
                if r["strict_full_pass"]:
                    ext = smoke_clib.try_extract_and_register(task, r["best_code"])
                    extracted_smoke.extend(ext)
                print(
                    f"  [SMOKE {task.view.task_id}] full_pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                    f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']} ({r['wall_sec']}s)",
                    flush=True,
                )
            toks = sorted(client.all_output_token_counts)
            p95_tok = toks[min(len(toks) - 1, int(0.95 * len(toks)))] if toks else 0
            tps = round(client.total_gen_tokens / max(0.01, client.total_gen_sec), 2)
            peak_gpu = round(client.peak_gpu_mb, 1)

        time.sleep(1.0)
        hyg_after = check_gpu_and_ollama_hygiene()
        unit_ok, unit_res, unit_err = smoke_clib.run_unit_regression(smoke_clib.build_module_code(), smoke_clib.skills)
        leak_ok, leak_v = verify_zero_spec_eval_leak([p["prompt_text"] for p in smoke_prompts], split.holdout_tasks)

        smoke_pass = (
            p95_tok < DEFAULT_MAX_NEW_TOKENS
            and tps >= MIN_SMOKE_TOK_PER_SEC
            and peak_gpu <= PEAK_GPU_LIMIT_MB
            and hyg_after["python_gpu_procs"] == 0
            and hyg_after["ollama_ps_vram_mb"] == 0.0
            and len(smoke_clib.skills) >= 1
            and unit_ok
            and leak_ok
        )
        print(
            f"  [MICRO-SMOKE VERDICT] PASS={smoke_pass} | p95_tok={p95_tok}/{DEFAULT_MAX_NEW_TOKENS} | tps={tps} | "
            f"peak_gpu={peak_gpu}MiB | extracted_skills={len(smoke_clib.skills)} (unit_ok={unit_ok}) | "
            f"gpu_procs_after={hyg_after['python_gpu_procs']} | leak_ok={leak_ok}",
            flush=True,
        )
        if not smoke_pass:
            raise RuntimeError(
                f"FAIL_FAST_MICRO_SMOKE_ABORT: p95={p95_tok} tps={tps} peak={peak_gpu} skills={len(smoke_clib.skills)} "
                f"unit_ok={unit_ok} unit_err={unit_err} leak_ok={leak_ok} hyg={hyg_after} extracted={extracted_smoke}"
            )
        return {"smoke_pass": True, "p95_tok": p95_tok, "tps": tps, "peak_gpu_mb": peak_gpu, "extracted": extracted_smoke}

    # --------------------------------------------------------------------------
    # FULL STEP 0 EXECUTION (Single GPU Worker Load for All 3 Arms = Fast & Clean)
    # --------------------------------------------------------------------------
    all_prompts: list[dict[str, Any]] = []
    t0_c0_rows: list[dict[str, Any]] = []
    t0_c1_rows: list[dict[str, Any]] = []
    t1_c0_rows: list[dict[str, Any]] = []
    t1_c2_rows: list[dict[str, Any]] = []
    t1_c1_rows: list[dict[str, Any]] = []

    clib_c1 = VerifiedConceptLibrary(executor)
    sim_c1 = CausalMemoryLedger()
    tier0_extraction_log: list[dict[str, Any]] = []

    with AirGapGuard(), PersistentLocal7BClient(model_name=DEFAULT_LOCAL_MODEL, batch_size=batch_size) as client:
        # ---- Stage A: Tier 0 (8 tasks) Arm C0 (Flat Best-of-8) ----
        print("\n--- [Stage A / Tier 0] Arm C0 (Flat Best-of-8, NO concept_lib, NO SIM, NO repair) ---", flush=True)
        for task in tier0_tasks:
            r = solve_task_with_arm(
                task, arm_name="Arm C0", stage_label="tier0_c0",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=False, concept_lib=None, sim_ledger=None,
                prompt_archive=all_prompts,
            )
            t0_c0_rows.append(r)
            print(
                f"  [T0 C0] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} ({r['wall_sec']}s)",
                flush=True,
            )
        t0_c0_sum = summarize_tier_arm("Tier0 Arm C0 (Flat)", t0_c0_rows)
        print(f"  => [Stage A C0 DONE in {round(time.perf_counter() - t_all0, 1)}s] pass={t0_c0_sum['strict_full_passed']}/8 calls={t0_c0_sum['total_calls_used']}", flush=True)

        # ---- Stage A: Tier 0 (8 tasks) Arm C1 (Dual-Write Core -> Accumulate concept_lib & SIM) ----
        print("\n--- [Stage A / Tier 0] Arm C1 (Dual-Write Core: Verify-Repair + SIM + concept_lib Extraction) ---", flush=True)
        for task in tier0_tasks:
            r = solve_task_with_arm(
                task, arm_name="Arm C1", stage_label="tier0_c1",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=True, concept_lib=clib_c1, sim_ledger=sim_c1,
                prompt_archive=all_prompts,
            )
            t0_c1_rows.append(r)
            ext_rep: list[dict[str, Any]] = []
            if r["strict_full_pass"]:
                ext_rep = clib_c1.try_extract_and_register(task, r["best_code"])
                tier0_extraction_log.append({"task_id": task.view.task_id, "extracted": ext_rep})
            print(
                f"  [T0 C1] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} "
                f"extracted={sum(1 for e in ext_rep if e.get('registered'))} ({r['wall_sec']}s)",
                flush=True,
            )
        t0_c1_sum = summarize_tier_arm("Tier0 Arm C1 (Dual-Write)", t0_c1_rows)
        tier0_clib_code = clib_c1.build_module_code()
        tier0_clib_sha12 = hashlib.sha256(tier0_clib_code.encode("utf-8")).hexdigest()[:12]
        t0_unit_ok, t0_unit_res, t0_unit_err = clib_c1.run_unit_regression(tier0_clib_code, clib_c1.skills)
        tier0_skills_snapshot = clib_c1.export_summary()
        sim_after_tier0 = sim_c1.clone()
        print(
            f"  => [Stage A C1 DONE in {round(time.perf_counter() - t_all0, 1)}s] pass={t0_c1_sum['strict_full_passed']}/8 calls={t0_c1_sum['total_calls_used']} "
            f"| Extracted Skills={len(clib_c1.skills)} (unit_regression_100pct={t0_unit_ok}, SHA12={tier0_clib_sha12}) | SIM={len(sim_c1.entries)}",
            flush=True,
        )

        # ---- Stage B: Tier 1 (8 tasks) Arm C0 (Flat Best-of-8) ----
        print("\n--- [Stage B / Tier 1] Arm C0 (Flat Best-of-8 Baseline) ---", flush=True)
        for task in tier1_tasks:
            r = solve_task_with_arm(
                task, arm_name="Arm C0", stage_label="tier1_c0",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=False, concept_lib=None, sim_ledger=None,
                prompt_archive=all_prompts,
            )
            t1_c0_rows.append(r)
            print(
                f"  [T1 C0] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} ({r['wall_sec']}s)",
                flush=True,
            )
        t1_c0_sum = summarize_tier_arm("Tier1 Arm C0 (Flat)", t1_c0_rows)
        print(f"  => [Stage B C0 DONE in {round(time.perf_counter() - t_all0, 1)}s] pass={t1_c0_sum['strict_full_passed']}/8 calls={t1_c0_sum['total_calls_used']}", flush=True)

        # ---- Stage B: Tier 1 (8 tasks) Arm C2 (Ablation: SIM + Verify-Repair WITHOUT concept_lib) ----
        print("\n--- [Stage B / Tier 1] Arm C2 (Skill-Ablated: SIM + Verify-Repair, NO concept_lib) ---", flush=True)
        sim_c2 = sim_after_tier0.clone()
        for task in tier1_tasks:
            r = solve_task_with_arm(
                task, arm_name="Arm C2", stage_label="tier1_c2",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=True, concept_lib=None, sim_ledger=sim_c2,
                prompt_archive=all_prompts,
            )
            t1_c2_rows.append(r)
            print(
                f"  [T1 C2] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} ({r['wall_sec']}s)",
                flush=True,
            )
        t1_c2_sum = summarize_tier_arm("Tier1 Arm C2 (SIM+Repair, NoSkill)", t1_c2_rows)
        print(f"  => [Stage B C2 DONE in {round(time.perf_counter() - t_all0, 1)}s] pass={t1_c2_sum['strict_full_passed']}/8 calls={t1_c2_sum['total_calls_used']}", flush=True)

        # ---- Stage B: Tier 1 (8 tasks) Arm C1 (Full Dual-Write Core: Frozen Tier 0 concept_lib + SIM + Repair) ----
        print("\n--- [Stage B / Tier 1] Arm C1 (Dual-Write Core: Executable Tier0 concept_lib + SIM + Repair) ---", flush=True)
        sim_c1_t1 = sim_after_tier0.clone()
        for task in tier1_tasks:
            r = solve_task_with_arm(
                task, arm_name="Arm C1", stage_label="tier1_c1",
                client=client, judge=judge, budget_n=budget_n, seed=seed,
                use_repair_loop=True, concept_lib=clib_c1, sim_ledger=sim_c1_t1,
                prompt_archive=all_prompts,
            )
            t1_c1_rows.append(r)
            print(
                f"  [T1 C1] {task.view.task_id}: pass={r['strict_full_pass']} vis={r['visible_passed']}/{r['visible_total']} "
                f"hid={r['hidden_passed']}/{r['hidden_total']} z3={r['z3_prop_ok']} calls={r['calls_used']}/{budget_n} "
                f"real_skill_used={r['real_skill_used_and_passed']} ({r['ast_called_skills']}) ({r['wall_sec']}s)",
                flush=True,
            )
        t1_c1_sum = summarize_tier_arm("Tier1 Arm C1 (Dual-Write Compound)", t1_c1_rows)
        print(
            f"  => [Stage B C1 DONE in {round(time.perf_counter() - t_all0, 1)}s] pass={t1_c1_sum['strict_full_passed']}/8 "
            f"calls={t1_c1_sum['total_calls_used']} real_skill_pass={t1_c1_sum['real_skill_used_pass_count']}/8",
            flush=True,
        )

        # Capture GPU & generation telemetry before closing worker
        toks_sorted = sorted(client.all_output_token_counts)
        p95_tok = toks_sorted[min(len(toks_sorted) - 1, int(0.95 * len(toks_sorted)))] if toks_sorted else 0
        mean_tps = round(client.total_gen_tokens / max(0.01, client.total_gen_sec), 2)
        peak_gpu_mb = round(client.peak_gpu_mb, 1)
        total_gen_tokens = int(client.total_gen_tokens)
        total_gen_prompts = int(client.total_prompts_generated)

    time.sleep(1.0)
    hyg_end = check_gpu_and_ollama_hygiene()

    # Mechanical EvalLeakZero audit across 100% of emitted prompts (vs Sealed Hold-out 24 + Train hidden tests!)
    prompt_texts = [p["prompt_text"] for p in all_prompts]
    holdout_leak_ok, holdout_leaks = verify_zero_spec_eval_leak(prompt_texts, split.holdout_tasks)
    # Also verify ZERO train hidden test inputs or reference code leaked into prompts
    train_hidden_leaks: list[str] = []
    combined_p = "\n".join(prompt_texts)
    for t in split.train_tasks:
        if t.oracle.oracle_fingerprint and t.oracle.oracle_fingerprint in combined_p:
            train_hidden_leaks.append(f"train_oracle_fp:{t.view.task_id}")
        for hid in t.oracle.hidden_tests[:3]:
            s_inp = json.dumps(hid.inp, separators=(",", ":"), sort_keys=True)
            if len(s_inp) >= 28 and s_inp in combined_p:
                train_hidden_leaks.append(f"train_hidden_inp:{t.view.task_id}")
    eval_leak_zero = bool(holdout_leak_ok and len(train_hidden_leaks) == 0)

    # Collect >= 3 failed real code samples for Rule 10 visual anatomy
    failed_anatomy: list[dict[str, Any]] = []
    for row in (t1_c1_rows + t1_c2_rows + t1_c0_rows + t0_c1_rows):
        if not row["strict_full_pass"] and len(failed_anatomy) < 6:
            failed_anatomy.append({
                "arm": row["arm"],
                "task_id": row["task_id"],
                "tier": row["tier"],
                "calls_used": row["calls_used"],
                "visible": f"{row['visible_passed']}/{row['visible_total']}",
                "hidden": f"{row['hidden_passed']}/{row['hidden_total']}",
                "z3_prop_ok": row["z3_prop_ok"],
                "failure_category": row["failure_category"],
                "failure_summary": row["failure_summary"],
                "retrieved_skills": row["retrieved_skills"],
                "ast_called_skills": row["ast_called_skills"],
                "code": row["best_code"],
            })

    # Step 0 Quantitative Go / No-Go Gate (RFC §3.1)
    hygiene_ok = (
        immut["ok"]
        and eval_leak_zero
        and peak_gpu_mb <= PEAK_GPU_LIMIT_MB
        and hyg_end["python_gpu_procs"] == 0
        and hyg_end["ollama_ps_vram_mb"] == 0.0
        and t0_unit_ok
    )
    gate_skills_ge_4 = len(tier0_skills_snapshot) >= 4
    gate_t1_real_skill_ge_2 = int(t1_c1_sum["real_skill_used_pass_count"]) >= 2
    c1_minus_c0_pass = int(t1_c1_sum["strict_full_passed"]) - int(t1_c0_sum["strict_full_passed"])
    c1_minus_c2_pass = int(t1_c1_sum["strict_full_passed"]) - int(t1_c2_sum["strict_full_passed"])
    c1_minus_c2_calls = int(t1_c1_sum["total_calls_used"]) - int(t1_c2_sum["total_calls_used"])
    gate_c1_gt_c0_ge_2 = c1_minus_c0_pass >= 2
    gate_c1_ge_c2 = c1_minus_c2_pass >= 0
    step0_pass = bool(hygiene_ok and gate_skills_ge_4 and gate_t1_real_skill_ge_2 and gate_c1_gt_c0_ge_2 and gate_c1_ge_c2)

    payload = {
        "stage": "R3B_STEP0_COMPOUND_SKILL_CAUSAL_ABLATION",
        "rfc_version": "RFC_R3B_COMPOUND_SKILL_CAUSAL_RSI_v1.0",
        "seed": int(seed),
        "model_name": DEFAULT_LOCAL_MODEL,
        "budget_per_task": int(budget_n),
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "batch_size": int(batch_size),
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "invariants": {
            "immutable_assets": immut,
            "r2f_holdout_touched": False,
            "external_ai_calls": 0,
            "airgap_guard_active": True,
            "hf_hub_offline": True,
            "eval_leak_zero": eval_leak_zero,
            "holdout_leaks": holdout_leaks,
            "train_hidden_leaks": train_hidden_leaks,
            "total_prompts_persisted_and_audited": len(all_prompts),
            "peak_gpu_total_mb": peak_gpu_mb,
            "within_9216_mb_cap": bool(peak_gpu_mb <= PEAK_GPU_LIMIT_MB),
            "mean_tokens_per_sec": mean_tps,
            "p95_output_tokens": p95_tok,
            "total_generated_tokens": total_gen_tokens,
            "total_generated_prompts": total_gen_prompts,
            "hygiene_start": hyg_start,
            "hygiene_end": hyg_end,
        },
        "tier0_extracted_concept_lib": {
            "skill_count": len(tier0_skills_snapshot),
            "module_sha12": tier0_clib_sha12,
            "unit_regression_100pct_pass": t0_unit_ok,
            "unit_regression_results": t0_unit_res,
            "unit_regression_error": t0_unit_err,
            "extraction_log": tier0_extraction_log,
            "skills": tier0_skills_snapshot,
            "module_code": tier0_clib_code,
        },
        "sim_causal_memory": {
            "after_tier0_count": len(sim_after_tier0.entries),
            "after_tier1_c1_count": len(sim_c1_t1.entries),
            "entries_c1": sim_c1_t1.entries,
            "entries_c2": sim_c2.entries,
        },
        "summary_tables": {
            "tier0_arm_c0": t0_c0_sum,
            "tier0_arm_c1": t0_c1_sum,
            "tier1_arm_c0": t1_c0_sum,
            "tier1_arm_c2": t1_c2_sum,
            "tier1_arm_c1": t1_c1_sum,
        },
        "causal_ablation_deltas_tier1": {
            "c1_minus_c0_passed": c1_minus_c0_pass,
            "c1_minus_c0_calls": int(t1_c1_sum["total_calls_used"]) - int(t1_c0_sum["total_calls_used"]),
            "c1_minus_c2_passed": c1_minus_c2_pass,
            "c1_minus_c2_calls": c1_minus_c2_calls,
            "c2_minus_c0_passed": int(t1_c2_sum["strict_full_passed"]) - int(t1_c0_sum["strict_full_passed"]),
        },
        "go_nogo_judgment": {
            "step0_pass": step0_pass,
            "hygiene_and_invariants_ok": hygiene_ok,
            "gate_tier0_skills_ge_4": gate_skills_ge_4,
            "gate_tier1_real_skill_pass_ge_2": gate_t1_real_skill_ge_2,
            "gate_c1_gt_c0_ge_2": gate_c1_gt_c0_ge_2,
            "gate_c1_ge_c2": gate_c1_ge_c2,
        },
        "per_task_results": {
            "tier0_c0": t0_c0_rows,
            "tier0_c1": t0_c1_rows,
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
        f"\n=== Phase R3-B Step 0 COMPLETE in {payload['total_wall_sec']}s | PASS={step0_pass} | "
        f"T0: C0={t0_c0_sum['strict_full_passed']}/8 C1={t0_c1_sum['strict_full_passed']}/8 (Skills={len(tier0_skills_snapshot)}) | "
        f"T1: C0={t1_c0_sum['strict_full_passed']}/8({t1_c0_sum['total_calls_used']}c) "
        f"C2={t1_c2_sum['strict_full_passed']}/8({t1_c2_sum['total_calls_used']}c) "
        f"C1={t1_c1_sum['strict_full_passed']}/8({t1_c1_sum['total_calls_used']}c, realSkillPass={t1_c1_sum['real_skill_used_pass_count']}) | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_prompts)} prompts) | PeakGPU={peak_gpu_mb}MiB GPUProcsEnd={hyg_end['python_gpu_procs']} | "
        f"Output={out_file} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase R3-B Step 0 Compound Skill & Causal Memory Ablation")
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
    run_stage_r3b_step0(
        smoke_only=args.smoke_only,
        budget_n=args.budget,
        batch_size=args.batch_size,
        seed=args.seed,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
