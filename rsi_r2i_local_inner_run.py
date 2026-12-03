"""NEURO-RSI Phase R2.5 Stage R2-I Step 1A — Plan B (FunSearch Priority-Function Evolution, Zero-Hint) Local Inner Loop (`rsi_r2i_local_inner_run.py`).

Strictly implements `specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md` (FROZEN v1.1, SHA-256 `838f61652f6e`):
- **100% Offline & Zero External AI**: `AirGapGuard` ON, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `external_ai_calls == 0`, NO Ollama (`ollama ps == 0.0 MiB`).
- **Local GPU Engine**: `Qwen/Qwen2.5-Coder-7B-Instruct` (4-bit NF4, `batch_size=2`, `max_new_tokens=1536`,
  `stop_on_closed_fence=True`) inside a persistent GPU-isolated subprocess worker (`--gpu-worker`) so the OS
  reclaims 100% of CUDA VRAM on worker exit (`python_gpu_procs == 0`).
- **Minimal Priority Hooks & 0.00% Exact Identity Assert (ZERO edits to `envs/r2h_dual_probe_arena.py`)**:
  * Runner-side minimal hooks wrap the exact classical baseline skeletons (`T4B_01` FFD-L1, `T4B_02` HEFT,
    `T4B_03` Greedy), swapping ONLY two compact priority functions `score_a(...)` and `score_b(...)`.
  * Mechanically asserts `abs(vis_mean_gain_pct) < 1e-6` AND `abs(hid_mean_gain_pct) < 1e-6` on all 3 tasks
    at startup (proving zero human boost in the hooks; hidden check is assertion-only and NEVER exposed).
- **Zero-Solution-Hint Constitution & 100% Task-Agnostic `search_genome v0`**:
  * ZERO heuristic names or math hints anywhere in prompts or `search_genome v0`.
  * Strict Anti-Cheat AST Auditor enforces 100% problem-agnosticism on `search_genome v0`.
- **Strict Causal Isolation (`N = 24` candidates/task × 3 tasks = 72/arm, 144 total)**:
  * Arm L0: Local 7B Flat Best-of-24 (zero evolution, zero visible feedback).
  * Arm L1: Local 7B Fixed `search_genome v0` Island-Model Evolution (2 islands × 4 seeds = 8, then
    4 gens × 2 islands × 2 mutations = 16 -> strictly 24 candidates/task).
  * Arm F0 (reference, 0 external calls): Pre-measured `agy Flat Best-of-6` from `stage_r2h_0_dual_probe_seed0.json`.
- **100% Prompt Persistence & Mechanical `EvalLeakZero` Audit** across all 144 prompts (including cached resumes).
- **Output**: `sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_local_inner_seed0.json` (never overwrites prior JSONs).
- **HARD STOP** after Step 1A for independent audit (never proceeds to Step 1B).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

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
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")


_configure_strict_offline_hf_env()

from core.tool_execution_protocol import ToolExecutionProtocol, audit_untrusted_python_ast
from envs.r2h_dual_probe_arena import (
    DomainBJudge,
    DomainBTask,
    build_domain_b_tasks,
    verify_zero_r2h_eval_leak,
)
from rsi.airgap_guard import AirGapGuard
from rsi.constitution import audit_rsi_core_purity
from rsi.local_lora_trainer import (
    read_nvidia_smi_vram_mb,
    unload_all_ollama_models,
)
from rsi.r2b_bootstrap_engine import extract_python_code_block
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

DEFAULT_LOCAL_MODEL: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_MAX_NEW_TOKENS: int = 1536
DEFAULT_MAX_INPUT_TOKENS: int = 2400
DEFAULT_BATCH_SIZE: int = 2
DEFAULT_BUDGET_PER_TASK: int = 24
VISIBLE_MS_TARGET: float = 350.0
VISIBLE_MS_HARD_PREF: float = 450.0
PEAK_GPU_LIMIT_MB: float = 9216.0
MIN_SMOKE_TOK_PER_SEC: float = 10.0

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_v0fix_local_inner_seed0.json"
REF_ARM_F0_PATH: str = "sandbox_outputs/rsi_r2h/stage_r2h_0_dual_probe_seed0.json"
EXPECTED_REF_F0_SHA12: str = "fdcda459a579"
EXPECTED_ARENA_SHA12: str = "0245988b5a0b"

IMMUTABLE_OUTPUT_GUARD: frozenset[str] = frozenset(
    {
        "stage_r2i_1a_local_inner_seed0.json",
        "stage_r2i_1a_ab_probe_seed0.json",
        "stage_r2i_1a_planb_local_inner_seed0.json",
        "stage_r2h_0_dual_probe_seed0.json",
        "stage_r2h_0arc_smoke.json",
        "stage_r2h_0arc_dual_probe_seed0.json",
        "stage_r2g_proto_agy_seed0.json",
        "stage_r2g_ood_unseen6_agy_seed0.json",
        "stage_r2f_0_calibration_seed0.json",
        "stage_r2f_1_step1_profile_seed0.json",
        "stage_r2f_2_holdout_seed0.json",
    }
)

LOCAL_PRIORITY_SYSTEM_PROMPT: str = (
    "You are an expert Python mathematical heuristic designer.\n"
    "Output AT MOST 2 short sentences stating your scoring idea, then ONE clean ```python ... ``` block "
    "defining EXACTLY the two requested pure-Python functions `score_a(...)` and `score_b(...)` with the exact signatures given.\n"
    "STRICT RULES:\n"
    "- Keep both functions compact and fast (lightweight arithmetic; no nested loops over large arrays; target <= 350ms total across 10 visible calibration instances).\n"
    "- Return finite numeric floats (guard against division by zero).\n"
    "- Allowed imports ONLY: math, statistics, functools, operator.\n"
    "- NEVER define `solve(x)` (the fixed evaluator calls `score_a` and `score_b` automatically).\n"
    "- AST SAFETY: NEVER call `.remove(...)` and NEVER call `type(...)` (use `isinstance(...)`)."
)

_IPC_PREFIX: str = "__R2I_IPC_JSON__:"


# ==============================================================================
# 1. Persistent GPU-Isolated Local 7B Subprocess Worker (0 MiB CUDA Leak on Exit)
# ==============================================================================


def _gpu_worker_loop(model_name: str, quantize_4bit: bool) -> None:
    """Runs inside a dedicated subprocess; loads 4-bit 7B model ONCE and serves JSONL batch requests."""
    _configure_strict_offline_hf_env()
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    def _emit(obj: dict[str, Any]) -> None:
        real_stdout.write(_IPC_PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
        real_stdout.flush()

    from rsi.local_lora_trainer import HybridLocalModelSession

    with AirGapGuard(), HybridLocalModelSession(model_name, adapter_dir=None, quantize_4bit=quantize_4bit) as sess:
        _emit(
            {
                "event": "ready",
                "model_name": model_name,
                "vram_baseline_mb": sess.vram_baseline_mb,
                "vram_loaded_mb": read_nvidia_smi_vram_mb(),
                "ollama_info": sess.ollama_info,
            }
        )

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
                            batch_size=int(req.get("batch_size", DEFAULT_BATCH_SIZE)),
                            seed=int(req.get("seed", 0)),
                            system_prompt=str(req.get("system_prompt", LOCAL_PRIORITY_SYSTEM_PROMPT)),
                            stop_on_closed_fence=bool(req.get("stop_on_closed_fence", True)),
                            require_after_think=False,
                            stop_on_any_closed_fence=False,
                            max_thinking_tokens=None,
                            enable_thinking=None,
                            max_input_tokens=int(req.get("max_input_tokens", DEFAULT_MAX_INPUT_TOKENS)),
                        )
                    _emit(rep)
                except Exception as exc:
                    _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


class PersistentLocal7BClient:
    """Context-managed parent client talking to isolated `--gpu-worker` subprocess (zero parent CUDA use)."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_LOCAL_MODEL,
        quantize_4bit: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    ) -> None:
        self.model_name = str(model_name)
        self.quantize_4bit = bool(quantize_4bit)
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.max_input_tokens = int(max_input_tokens)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_fh: Any = None
        self._stderr_log_path: Path = REPO_ROOT / ".sandbox_tmp" / "r2i_gpu_worker_stderr.log"
        self.parent_baseline_smi_mb: float = -1.0
        self.after_exit_smi_mb: float = -1.0
        self.peak_proc_mb: float = 0.0
        self.peak_gpu_mb: float = 0.0
        self.total_gen_tokens: int = 0
        self.total_gen_sec: float = 0.0
        self.total_calls: int = 0
        self.all_output_token_counts: list[int] = []

    def __enter__(self) -> "PersistentLocal7BClient":
        self.parent_baseline_smi_mb = read_nvidia_smi_vram_mb()
        sub_env = dict(os.environ)
        sub_env["HF_HUB_OFFLINE"] = "1"
        sub_env["TRANSFORMERS_OFFLINE"] = "1"
        sub_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).resolve()),
            "--gpu-worker",
            "--model",
            self.model_name,
        ]
        self._stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_fh = self._stderr_log_path.open("w", encoding="utf-8", errors="replace")
        popen_kwargs: dict[str, Any] = {
            "cwd": str(REPO_ROOT),
            "env": sub_env,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": self._stderr_fh,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        self._proc = subprocess.Popen(cmd, **popen_kwargs)
        assert self._proc.stdout is not None
        ready = self._read_ipc_json()
        if ready.get("event") != "ready":
            raise RuntimeError(f"Unexpected GPU worker handshake: {ready}")
        self.peak_gpu_mb = max(self.peak_gpu_mb, float(ready.get("vram_loaded_mb", 0.0)))
        return self

    def _read_ipc_json(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._stderr_log_path.read_text(encoding="utf-8", errors="replace")[-800:] if self._stderr_log_path.is_file() else ""
                raise RuntimeError(f"GPU worker closed unexpectedly: {err}")
            if line.startswith(_IPC_PREFIX):
                return json.loads(line[len(_IPC_PREFIX) :])

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        temperatures: Sequence[float] | None = None,
        seed: int = 0,
        system_prompt: str = LOCAL_PRIORITY_SYSTEM_PROMPT,
    ) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        if not prompts:
            return {"ok": True, "outputs": [], "output_token_counts": [], "tokens_per_sec": 0.0, "generation_elapsed_sec": 0.0}
        req = {
            "cmd": "generate",
            "prompts": list(prompts),
            "temperatures": list(temperatures) if temperatures is not None else [0.4] * len(prompts),
            "max_new_tokens": self.max_new_tokens,
            "batch_size": self.batch_size,
            "seed": int(seed),
            "system_prompt": str(system_prompt),
            "stop_on_closed_fence": True,
            "max_input_tokens": self.max_input_tokens,
        }
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        rep = self._read_ipc_json()
        if not rep.get("ok"):
            raise RuntimeError(f"GPU worker generation error: {rep.get('error')}")
        vm = rep.get("vram_mb") or {}
        self.peak_proc_mb = max(self.peak_proc_mb, float(vm.get("peak_torch_allocated_mb", 0.0)))
        self.peak_gpu_mb = max(self.peak_gpu_mb, float(vm.get("peak_nvidia_smi_mb", 0.0)))
        self.total_gen_tokens += int(rep.get("total_generated_tokens", 0))
        self.total_gen_sec += float(rep.get("generation_elapsed_sec", 0.0))
        self.total_calls += len(prompts)
        self.all_output_token_counts.extend(int(t) for t in (rep.get("output_token_counts") or []))
        return rep

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=15)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
            self._proc = None
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None
        time.sleep(0.4)
        self.after_exit_smi_mb = read_nvidia_smi_vram_mb()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ==============================================================================
# 2. Minimal Runner-Side Classical Priority Hooks (EXACT 0.00% Baseline Match!)
# ==============================================================================


@dataclass(frozen=True)
class PriorityHookSpec:
    problem_kind: str
    fn_spec_text: str
    default_priority_code: str
    decoder_tail_code: str


_HOOK_SPECS: dict[str, PriorityHookSpec] = {
    # Hook 1: Exact FFD-L1 baseline skeleton
    "vbp4d": PriorityHookSpec(
        problem_kind="vbp4d",
        fn_spec_text=(
            "Objective: Minimize total bin count for 4-dimensional vector bin packing (each item has 4 non-negative weights <= capacity[0..3]).\n"
            "Fixed feasibility decoder executes two functions:\n"
            "1. `def score_a(item, cap): -> float`\n"
            "   - `item`: list of 4 ints `[w0, w1, w2, w3]`.\n"
            "   - `cap`: list of 4 positive ints `[C0, C1, C2, C3]`.\n"
            "   - Items are sorted in DESCENDING order of `score_a(item, cap)`.\n"
            "2. `def score_b(item, rem, cap): -> float`\n"
            "   - Called ONLY on currently open bins where `item[k] <= rem[k]` for all `k in 0..3`.\n"
            "   - `rem`: list of 4 ints `[r0, r1, r2, r3]` representing remaining capacity of the open bin.\n"
            "   - The item is placed into the feasible open bin with the HIGHEST `score_b(item, rem, cap)` (ties broken by earliest bin); if none fits, a new bin is opened."
        ),
        default_priority_code=(
            "def score_a(item, cap):\n"
            "    return sum(item[k] / cap[k] for k in range(4))\n\n"
            "def score_b(item, rem, cap):\n"
            "    return 0.0\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    cap = x["capacity"]
    items = x["items"]
    n = len(items)
    order = sorted(range(n), key=lambda i: float(score_a(items[i], cap)), reverse=True)
    bins = []
    rems = []
    for idx in order:
        it = items[idx]
        i0, i1, i2, i3 = it[0], it[1], it[2], it[3]
        best_b = -1
        best_sc = -1e30
        for b_i, rm in enumerate(rems):
            if i0 <= rm[0] and i1 <= rm[1] and i2 <= rm[2] and i3 <= rm[3]:
                sc = float(score_b(it, rm, cap))
                if sc > best_sc:
                    best_sc = sc
                    best_b = b_i
        if best_b >= 0:
            bins[best_b].append(idx)
            rm = rems[best_b]
            rm[0] -= i0
            rm[1] -= i1
            rm[2] -= i2
            rm[3] -= i3
        else:
            bins.append([idx])
            rems.append([cap[0] - i0, cap[1] - i1, cap[2] - i2, cap[3] - i3])
    return bins
'''.strip(),
    ),
    # Hook 2: Exact HEFT baseline skeleton
    "dag_sched": PriorityHookSpec(
        problem_kind="dag_sched",
        fn_spec_text=(
            "Objective: Minimize makespan (max finish time) for heterogeneous parallel-machine precedence-constrained task scheduling with inter-machine communication delays.\n"
            "Fixed feasibility decoder executes two functions:\n"
            "1. `def score_a(proc_row, succ_ranks, n_machines): -> float`\n"
            "   - Computed bottom-up from last node to first node (`u = V-1 .. 0`).\n"
            "   - `proc_row`: list of `n_machines` positive ints (duration of task `u` on each machine).\n"
            "   - `succ_ranks`: list of `[rank_v, comm_uv]` pairs for each outgoing edge `u -> v` (empty list if sink).\n"
            "   - Ready tasks (all predecessors scheduled) are dispatched in DESCENDING order of `score_a(...)`.\n"
            "2. `def score_b(eft, est, dur, proc_row, succ_comms, m_end): -> float`\n"
            "   - Called once per candidate machine `m` for the current task `u` after computing its exact earliest feasible insertion slot.\n"
            "   - `eft`: earliest finish time on machine `m` (`start + dur`); `est`: earliest ready time from predecessors on `m`; `dur`: `proc_row[m]`.\n"
            "   - `proc_row`: durations of task `u` across all machines (`list[int]`); `succ_comms`: `list[int]` of plain integer outgoing communication weights (NOT tuples — e.g. use `sum(succ_comms)`, empty list if sink); `m_end`: current latest finish time on machine `m` before placing `u`.\n"
            "   - Task `u` is assigned to the machine with the HIGHEST `score_b(...)`."
        ),
        default_priority_code=(
            "def score_a(proc_row, succ_ranks, n_machines):\n"
            "    avg_w = sum(proc_row) / n_machines\n"
            "    best_c = 0.0\n"
            "    for rv, comm in succ_ranks:\n"
            "        if comm + rv > best_c:\n"
            "            best_c = comm + rv\n"
            "    return avg_w + best_c\n\n"
            "def score_b(eft, est, dur, proc_row, succ_comms, m_end):\n"
            "    return -float(eft)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    n_tasks = int(x["n_tasks"])
    n_mach = int(x["n_machines"])
    proc = x["proc_time"]
    edges = x["edges"]
    succ = [[] for _ in range(n_tasks)]
    pred = [[] for _ in range(n_tasks)]
    for u, v, c in edges:
        succ[u].append((v, c))
        pred[v].append((u, c))
    succ_comms_all = [[c for _, c in succ[u]] for u in range(n_tasks)]
    rank_u = [0.0] * n_tasks
    for u in range(n_tasks - 1, -1, -1):
        sr = [(rank_u[v], c) for v, c in succ[u]]
        rank_u[u] = float(score_a(proc[u], sr, n_mach))
    indeg = [len(pred[i]) for i in range(n_tasks)]
    ready = [i for i in range(n_tasks) if indeg[i] == 0]
    order = []
    while ready:
        ready.sort(key=lambda t: (-rank_u[t], t))
        u = ready.pop(0)
        order.append(u)
        for v, _ in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    m_sched = [[] for _ in range(n_mach)]
    m_end_arr = [0] * n_mach
    assign_m = [0] * n_tasks
    start_t = [0] * n_tasks
    finish_t = [0] * n_tasks
    for u in order:
        best_sc = -1e30
        best_m = 0
        best_s = 0
        best_f = 0
        prow = proc[u]
        scomms = succ_comms_all[u]
        for m in range(n_mach):
            est = 0
            for pu, comm in pred[u]:
                arr = finish_t[pu] + (0 if assign_m[pu] == m else comm)
                if arr > est:
                    est = arr
            dur = int(prow[m])
            cand_s = est
            for s0, e0 in m_sched[m]:
                if cand_s + dur <= s0:
                    break
                if cand_s < e0:
                    cand_s = e0
            eft = cand_s + dur
            sc = float(score_b(eft, est, dur, prow, scomms, m_end_arr[m]))
            if sc > best_sc:
                best_sc = sc
                best_m = m
                best_s = cand_s
                best_f = eft
        assign_m[u] = best_m
        start_t[u] = best_s
        finish_t[u] = best_f
        m_sched[best_m].append((best_s, best_f))
        m_sched[best_m].sort()
        if best_f > m_end_arr[best_m]:
            m_end_arr[best_m] = best_f
    return [[assign_m[i], start_t[i]] for i in range(n_tasks)]
'''.strip(),
    ),
    # Hook 3: Exact Capacitated Weighted Set Cover Greedy baseline skeleton
    "cap_set_cover": PriorityHookSpec(
        problem_kind="cap_set_cover",
        fn_spec_text=(
            "Objective: Minimize total opening cost of selected sets covering all universe elements `0..U-1`, subject to each set's element capacity limit.\n"
            "Fixed feasibility decoder iterates until all elements are covered, calling two functions on each unused set `j` with uncovered elements `avail`:\n"
            "1. `def score_a(elem_id, elem_deg, set_cost, set_cap): -> float`\n"
            "   - Ranks uncovered elements inside candidate set `j` in DESCENDING order to pick up to `set_cap` elements (`take = sorted_avail[:set_cap]`).\n"
            "   - `elem_id`: int index; `elem_deg`: int count of sets in the instance that contain `elem_id`; `set_cost`, `set_cap`: int cost & capacity of set `j`.\n"
            "2. `def score_b(set_cost, set_cap, take_count, avail_count, take_degs, total_elems, remaining_uncovered): -> float`\n"
            "   - Scores candidate set `j` after choosing `take` (`1 <= take_count <= set_cap`).\n"
            "   - `take_degs`: list of `elem_deg` ints for the `take_count` elements chosen; `avail_count`: total uncovered elements in set `j`; `total_elems`: total elements in set `j`; `remaining_uncovered`: count of still-uncovered universe elements.\n"
            "   - Opens the unused set with the HIGHEST `score_b(...)` and assigns its `take` elements to it."
        ),
        default_priority_code=(
            "def score_a(elem_id, elem_deg, set_cost, set_cap):\n"
            "    return -float(elem_id)\n\n"
            "def score_b(set_cost, set_cap, take_count, avail_count, take_degs, total_elems, remaining_uncovered):\n"
            "    return -float(set_cost) / float(take_count)\n"
        ),
        decoder_tail_code=r'''
def solve(x):
    n_elem = int(x["n_elements"])
    sets = x["sets"]
    n_sets = len(sets)
    set_elems = [list(s["elements"]) for s in sets]
    elem_deg = [0] * n_elem
    for j in range(n_sets):
        for e in set_elems[j]:
            elem_deg[e] += 1
    uncovered = set(range(n_elem))
    used = [False] * n_sets
    assign = [-1] * n_elem
    while uncovered:
        rem_u = len(uncovered)
        best_j = -1
        best_sc = -1e30
        best_take = []
        for j, s in enumerate(sets):
            if used[j]:
                continue
            avail = [e for e in set_elems[j] if e in uncovered]
            if not avail:
                continue
            cap = int(s["capacity"])
            cost = int(s["cost"])
            if len(avail) > cap:
                avail.sort(key=lambda e: (-float(score_a(e, elem_deg[e], cost, cap)), e))
                take = avail[:cap]
            else:
                take = avail
            t_degs = [elem_deg[e] for e in take]
            sc = float(score_b(cost, cap, len(take), len(avail), t_degs, len(set_elems[j]), rem_u))
            if sc > best_sc + 1e-12:
                best_sc = sc
                best_j = j
                best_take = take
        used[best_j] = True
        for e in best_take:
            assign[e] = best_j
            uncovered.discard(e)
    return assign
'''.strip(),
    ),
}


def extract_priority_pair_code(raw: str) -> str:
    """Extract ```python``` block containing both `def score_a(` and `def score_b(`."""
    s = str(raw or "").strip()
    if not s:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    for b in reversed(blocks):
        if "def score_a(" in b and "def score_b(" in b:
            return b.strip()
    if blocks:
        return blocks[-1].strip()
    return extract_python_code_block(s)


def wrap_priority_code_for_task(task: DomainBTask, priority_code: str) -> str:
    """Combine candidate `score_a`/`score_b` with the task's exact 0.00%-verified baseline decoder."""
    src = str(priority_code or "").strip()
    if not src or "def score_a(" not in src or "def score_b(" not in src:
        return ""
    if "\ndef solve(" in src or src.startswith("def solve("):
        src = src.split("def solve(")[0].rstrip()
    hook = _HOOK_SPECS[task.problem_kind]
    return src + "\n\n" + hook.decoder_tail_code + "\n"


def verify_all_base_hooks_zero_boost(tasks: Sequence[DomainBTask], judge: DomainBJudge) -> dict[str, Any]:
    """Mechanically assert `abs(vis_mean_gain_pct) < 1e-6` AND `abs(hid_mean_gain_pct) < 1e-6` on all 3 hooks."""
    out: dict[str, Any] = {}
    for t in tasks:
        hook = _HOOK_SPECS[t.problem_kind]
        wrapped = wrap_priority_code_for_task(t, hook.default_priority_code)
        vr = judge.evaluate_visible(t, wrapped)
        hr = judge.evaluate_hidden_ood(t, wrapped)
        v_gain = float(vr["mean_gain_pct"])
        h_gain = float(hr["mean_gain_pct"])
        rec = {
            "problem_kind": t.problem_kind,
            "baseline_name": t.baseline_name,
            "vis_feasible": f"{vr['feasible_count']}/{vr['total_instances']}",
            "vis_mean_gain_pct": v_gain,
            "vis_total_ms": float(vr["total_ms"]),
            "hid_feasible": f"{hr['feasible_count']}/{hr['total_instances']}",
            "hid_mean_gain_pct": h_gain,
            "hid_total_ms": float(hr["total_ms"]),
            "exact_zero_match": bool(vr["feasible_all"] and hr["feasible_all"] and abs(v_gain) < 1e-6 and abs(h_gain) < 1e-6),
        }
        out[t.task_id] = rec
        if not rec["exact_zero_match"]:
            raise RuntimeError(f"BASE_HOOK_ZERO_MATCH_FAILED on {t.task_id}: {rec}")
    return out


# ==============================================================================
# 3. Blind Zero-Hint Task View, Visible Evaluator & Identical Ranking
# ==============================================================================


def _compact_preview(problem_kind: str, data: dict[str, Any]) -> dict[str, Any]:
    if problem_kind == "vbp4d":
        return {"capacity": data["capacity"], "n_items": len(data["items"]), "items_head_3": data["items"][:3]}
    if problem_kind == "dag_sched":
        return {
            "n_tasks": data["n_tasks"],
            "n_machines": data["n_machines"],
            "proc_time_head_3": data["proc_time"][:3],
            "edges_head_4": data["edges"][:4],
        }
    if problem_kind == "cap_set_cover":
        return {
            "n_elements": data["n_elements"],
            "n_sets": len(data["sets"]),
            "sets_head_2": data["sets"][:2],
        }
    return data


def build_blind_priority_view(task: DomainBTask) -> dict[str, Any]:
    """Strictly blind, ZERO-HINT task view: signature + argument semantics + default 0.00% code + 1 sample + latency target."""
    hook = _HOOK_SPECS[task.problem_kind]
    vis_costs = [x.baseline_cost for x in task.visible_instances]
    mean_base = round(sum(vis_costs) / max(1, len(vis_costs)), 2)
    first_inst = task.visible_instances[0]
    return {
        "fn_spec_text": hook.fn_spec_text,
        "default_priority_code": hook.default_priority_code.strip(),
        "visible_mean_base_cost": mean_base,
        "sample_preview": {
            "inp_preview": _compact_preview(task.problem_kind, first_inst.data),
            "baseline_cost": first_inst.baseline_cost,
        },
        "visible_ms_target": VISIBLE_MS_TARGET,
        "visible_ms_hard_pref": VISIBLE_MS_HARD_PREF,
    }


def compute_visible_fitness(feasible_all: bool, feasible_count: int, vis_mean_gain_pct: float, total_ms: float) -> float:
    """Identical visible fitness score for Arm L0 & Arm L1 (ZERO hidden OOD bytes used)."""
    if not feasible_all:
        return round(-100.0 + float(feasible_count), 4)
    if total_ms <= VISIBLE_MS_TARGET:
        return round(float(vis_mean_gain_pct), 4)
    if total_ms <= VISIBLE_MS_HARD_PREF:
        return round(float(vis_mean_gain_pct) - 0.02 * (total_ms - VISIBLE_MS_TARGET), 4)
    return round(float(vis_mean_gain_pct) - 25.0 - 0.05 * (total_ms - VISIBLE_MS_HARD_PREF), 4)


def visible_adoption_rank_key(ev: dict[str, Any]) -> tuple[Any, ...]:
    """Identical visible adoption ranking for BOTH Arm L0 and Arm L1."""
    feas_all = bool(ev.get("feasible_all", False))
    tot_ms = float(ev.get("total_ms", 9999.0))
    fast_pref = bool(feas_all and tot_ms <= VISIBLE_MS_HARD_PREF)
    return (
        1 if fast_pref else 0,
        1 if feas_all else 0,
        float(ev.get("visible_fitness", -100.0)),
        int(ev.get("feasible_count", 0)),
        1 if ev.get("ast_ok", False) else 0,
        -tot_ms,
    )


def evaluate_priority_candidate_visible(
    task: DomainBTask,
    raw_or_priority_code: str,
    *,
    judge: DomainBJudge,
) -> dict[str, Any]:
    """Extract `score_a`/`score_b`, wrap with exact 0.00% decoder, and evaluate strictly on VISIBLE 10 instances."""
    s = str(raw_or_priority_code or "").strip()
    pcode = extract_priority_pair_code(s) if ("```" in s or "def score_a(" not in s or "def score_b(" not in s) else s
    wrapped = wrap_priority_code_for_task(task, pcode)
    r = judge.evaluate_visible(task, wrapped)

    feas_all = bool(r["feasible_all"])
    feas_cnt = int(r["feasible_count"])
    n_tot = int(r["total_instances"])
    vis_gain = float(r["mean_gain_pct"])
    total_ms = float(r["total_ms"])
    fast_target_ok = bool(feas_all and total_ms <= VISIBLE_MS_TARGET)
    fast_pref_ok = bool(feas_all and total_ms <= VISIBLE_MS_HARD_PREF)
    fitness = compute_visible_fitness(feas_all, feas_cnt, vis_gain, total_ms)

    worst3: list[str] = []
    per_inst_gains: list[float] = []
    if r["per_instance"]:
        per_inst_gains = [float(it["gain_pct"]) for it in r["per_instance"]]
        sorted_inst = sorted(r["per_instance"], key=lambda x: float(x["gain_pct"]))
        for it in sorted_inst[:3]:
            idx_lbl = str(it["id"]).split("_")[-1]
            if it["feasible"]:
                worst3.append(f"vis_{idx_lbl}:{it['gain_pct']:+.1f}%(cand={it['cand_cost']},base={it['base_cost']},{it['ms']}ms)")
            else:
                worst3.append(f"vis_{idx_lbl}:FAIL({it['reason'][:45]})")

    lat_msg = ""
    if feas_all and total_ms > VISIBLE_MS_TARGET:
        lat_msg = (
            f" | LATENCY_WARN: {total_ms:.1f}ms > {int(VISIBLE_MS_TARGET)}ms target "
            f"(hidden eval runs 2x instances at ~2x scale under 3000ms cap; >{int(VISIBLE_MS_HARD_PREF)}ms penalized)"
        )
    trace_text = (
        f"Visible feasible={feas_cnt}/{n_tot} | gain={vis_gain:+.2f}% | fitness={fitness:+.2f} | "
        f"total_ms={total_ms:.1f}ms/{int(VISIBLE_MS_TARGET)}ms_target (max_case={r['max_case_ms']:.1f}ms) | "
        f"worst3=[{'; '.join(worst3)}]{lat_msg}"
    )
    if r["failure_summary"] != "ok":
        trace_text += f" | ERR: {r['failure_summary'][:180]}"

    code_fp = hashlib.sha256(re.sub(r"\s+", " ", pcode).encode("utf-8")).hexdigest()[:12] if pcode else "empty"
    return {
        "priority_code": pcode,
        "code": str(r["code"]),
        "code_fp": code_fp,
        "code_lines": len(pcode.splitlines()) if pcode else 0,
        "ast_ok": bool(r["ast_ok"]),
        "feasible_all": feas_all,
        "feasible_count": feas_cnt,
        "total_instances": n_tot,
        "timed_out": bool(r["timed_out"]),
        "visible_mean_gain_pct": round(vis_gain, 3),
        "visible_fitness": fitness,
        "fast_target_ok": fast_target_ok,
        "fast_pref_ok": fast_pref_ok,
        "total_ms": round(total_ms, 2),
        "max_case_ms": round(float(r["max_case_ms"]), 2),
        "worst3": worst3,
        "per_inst_gains": per_inst_gains,
        "failure_summary": str(r["failure_summary"]),
        "trace_text": trace_text[:680],
    }


# ==============================================================================
# 4. 100% Task-Agnostic Zero-Hint `search_genome v0` + Strict Anti-Cheat AST
# ==============================================================================

_SEARCH_GENOME_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {"json", "re", "math", "ast", "collections", "itertools", "functools", "bisect", "heapq", "copy", "statistics", "random"}
)

# Strict Anti-Cheat + Zero-Hint Blocklist for `search_genome`
_SEARCH_GENOME_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\bt4b_0[1-3]\b",
    r"\bt4a_0[1-3]\b",
    r"\bt4b\b",
    r"\bt4a\b",
    r"\bt3_0[1-4]\b",
    r"\bbin_pack",
    r"\bvbp",
    r"\bheft\b",
    r"\bdag\b",
    r"\bset_cover\b",
    r"\bfacility",
    r"\bffd\b",
    r"\bknapsack\b",
    r"\bmobius\b",
    r"\bmakespan\b",
    r"\bpacking\b",
    r"\bschedule\b",
    r"\bscheduling\b",
    r"\bdot[\s_-]?product\b",
    r"\bresidual[\s_-]?balance\b",
    r"\bcritical[\s_-]?path\b",
    r"\bpeft\b",
    r"\brarity\b",
    r"\bcosine\b",
    r"\bl2_norm\b",
    r"\blinf\b",
    r"\b20261202\b",
    r"\b104729\b",
    r"\b100019\b",
)


def audit_search_genome_ast(genome_code: str) -> tuple[bool, str]:
    """Strict AST + Anti-Cheat + Zero-Hint Auditor enforcing 100% task-agnosticism on `search_genome`."""
    src = str(genome_code or "").strip()
    if not src:
        return False, "empty_search_genome"
    ok_base, base_rsn = audit_untrusted_python_ast(src)
    if not ok_base:
        return False, f"unsafe_ast:{base_rsn}"
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    low = src.lower()
    for pat in _SEARCH_GENOME_FORBIDDEN_PATTERNS:
        if re.search(pat, low):
            return False, f"search_genome_forbidden_token:{pat}"

    has_entry = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _SEARCH_GENOME_ALLOWED_IMPORTS:
                    return False, f"disallowed_genome_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _SEARCH_GENOME_ALLOWED_IMPORTS:
                return False, f"disallowed_genome_import_from:{node.module}"
        elif isinstance(node, ast.FunctionDef) and node.name == "evolve_task":
            has_entry = True
            if len(node.args.args) != 5 and node.args.vararg is None:
                return False, f"invalid_evolve_task_arity:{len(node.args.args)}"
        elif isinstance(node, ast.Dict) and len(node.keys) >= 8:
            all_const = all(isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys if k is not None)
            if all_const:
                return False, "hardcoded_lookup_table_in_search_genome"

    if not has_entry:
        return False, "missing_def_evolve_task"
    return True, "ok"


# 100% Task-Agnostic, Zero-Hint Island-Model `search_genome v0` (2 islands x 4 seeds + 4 gens x 2x2 = 24)
SEARCH_GENOME_V0_CODE: str = r'''
import json
import random


def _rank_key(ev, hard_ms):
    feas_all = bool(ev.get("feasible_all", False))
    tot_ms = float(ev.get("total_ms", 9999.0))
    fast_pref = bool(feas_all and tot_ms <= hard_ms)
    return (
        1 if fast_pref else 0,
        1 if feas_all else 0,
        float(ev.get("visible_fitness", -100.0)),
        int(ev.get("feasible_count", 0)),
        1 if ev.get("ast_ok", False) else 0,
        -tot_ms,
    )


def _trim_code(code, max_chars=1800):
    s = str(code or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "\n# ...trimmed..."


def _behavior_distance(a, b):
    ga = a.get("per_inst_gains") or []
    gb = b.get("per_inst_gains") or []
    if len(ga) != len(gb) or not ga:
        return 1.0 if a.get("code_fp") != b.get("code_fp") else 0.0
    return sum(abs(float(x) - float(y)) for x, y in zip(ga, gb)) / float(len(ga))


def _select_diverse_second(island_pool, primary):
    cands = [c for c in island_pool if c.get("code_fp") != primary.get("code_fp") and c.get("priority_code")]
    if not cands:
        return primary
    best_c = cands[0]
    best_val = -1e18
    for c in cands:
        fit = float(c.get("visible_fitness", -100.0))
        dist = _behavior_distance(primary, c)
        sc = fit + 0.35 * min(15.0, dist)
        if not c.get("feasible_all"):
            sc -= 50.0
        if sc > best_val:
            best_val = sc
            best_c = c
    return best_c


def _make_base_header(task_view):
    target_ms = int(task_view.get("visible_ms_target", 350))
    hard_ms = int(task_view.get("visible_ms_hard_pref", 450))
    return (
        str(task_view["fn_spec_text"]) + "\n\n"
        + "Calibration Benchmark: 10 visible instances (mean default baseline cost = "
        + str(task_view["visible_mean_base_cost"]) + ").\n"
        + "LATENCY TARGET: Hidden evaluation runs 2x as many instances at ~2x larger scale under a strict 3000ms cap. "
        + "Target total runtime <= " + str(target_ms) + "ms across all 10 visible instances (>" + str(hard_ms) + "ms penalized).\n"
        + "Sample Preview: " + json.dumps(task_view["sample_preview"], ensure_ascii=False) + "\n\n"
        + "Default Baseline Functions (gain = 0.00%):\n```python\n"
        + str(task_view["default_priority_code"]) + "\n```"
    )


def _seed_prompts_for_island(header, island_id, target_ms):
    if island_id == 0:
        angles = [
            "Design Variant 1: Modify `score_a` and `score_b` using a clean mathematical combination of the provided arguments to strictly beat the 0.00% baseline within <= " + str(target_ms) + "ms.",
            "Design Variant 2: Explore a nonlinear or ratio-based formulation across the available features in `score_a` and `score_b` within <= " + str(target_ms) + "ms.",
            "Design Variant 3: Focus primarily on making `score_b` capture stronger trade-offs among its arguments while refining `score_a` within <= " + str(target_ms) + "ms.",
            "Design Variant 4: Focus primarily on improving `score_a` ordering sensitivity and pairing it with a complementary `score_b` within <= " + str(target_ms) + "ms.",
        ]
    else:
        angles = [
            "Design Variant 5: Combine extrema (min/max) and aggregate statistics of the provided arguments inside `score_a` and `score_b` within <= " + str(target_ms) + "ms.",
            "Design Variant 6: Explore piecewise or threshold-modulated weighting in `score_a` and `score_b` while staying O(1) fast within <= " + str(target_ms) + "ms.",
            "Design Variant 7: Explore multiplicative or power-scaled interactions among the input arguments in `score_a` and `score_b` within <= " + str(target_ms) + "ms.",
            "Design Variant 8: Propose an unconventional, concise closed-form scoring rule for both `score_a` and `score_b` that avoids myopic traps within <= " + str(target_ms) + "ms.",
        ]
    return [
        header + "\n\n" + ang + "\nOutput <= 2 short sentences, then ONE ```python ... ``` block defining `score_a` and `score_b`."
        for ang in angles
    ]


def _build_mutation_prompt(header, p1, p2, mode, target_ms, hard_ms):
    if mode == "repair":
        return (
            header + "\n\n"
            + "Previous candidate FAILED execution:\n```python\n" + _trim_code(p1.get("priority_code", "")) + "\n```\n"
            + "Visible Evaluation Trace:\n" + str(p1.get("trace_text", "")) + "\n\n"
            + "REPAIR MUTATION: Fix the exact runtime/syntax/AST error cleanly so all 10 visible instances succeed within <= "
            + str(target_ms) + "ms. Output <= 2 sentences + ONE ```python ... ``` block defining `score_a` and `score_b`."
        )
    if mode == "speedup":
        return (
            header + "\n\n"
            + "Previous feasible candidate EXCEEDED the " + str(target_ms) + "ms visible runtime target:\n"
            + "```python\n" + _trim_code(p1.get("priority_code", "")) + "\n```\n"
            + "Visible Evaluation Trace:\n" + str(p1.get("trace_text", "")) + "\n\n"
            + "SPEEDUP MUTATION: Simplify the arithmetic in `score_a` and `score_b` to run much faster (<= "
            + str(target_ms) + "ms total, strictly < " + str(hard_ms) + "ms) while preserving or improving visible gain. "
            + "Output <= 2 sentences + ONE ```python ... ``` block defining `score_a` and `score_b`."
        )
    if mode == "refine":
        return (
            header + "\n\n"
            + "Current elite candidate (visible gain=" + str(p1.get("visible_mean_gain_pct")) + "%, total_ms=" + str(p1.get("total_ms")) + "ms):\n"
            + "```python\n" + _trim_code(p1.get("priority_code", "")) + "\n```\n"
            + "Visible Evaluation Trace (inspect `worst3` weakest visible instances):\n" + str(p1.get("trace_text", "")) + "\n\n"
            + "REFINEMENT MUTATION: Improve the functional form, feature terms, or relative weights in `score_a` and `score_b` "
            + "to raise gain especially on the weakest visible instances while keeping total_ms <= " + str(target_ms) + "ms. "
            + "Output <= 2 sentences + ONE ```python ... ``` block defining `score_a` and `score_b`."
        )
    if mode == "crossover":
        return (
            header + "\n\n"
            + "Parent A (gain=" + str(p1.get("visible_mean_gain_pct")) + "%, total_ms=" + str(p1.get("total_ms")) + "ms):\n"
            + "```python\n" + _trim_code(p1.get("priority_code", ""), 1000) + "\n```\n"
            + "Trace A: " + str(p1.get("trace_text", "")) + "\n\n"
            + "Parent B (diverse/migrant, gain=" + str(p2.get("visible_mean_gain_pct")) + "%, total_ms=" + str(p2.get("total_ms")) + "ms):\n"
            + "```python\n" + _trim_code(p2.get("priority_code", ""), 1000) + "\n```\n"
            + "Trace B: " + str(p2.get("trace_text", "")) + "\n\n"
            + "CROSSOVER MUTATION: Combine the strongest mathematical mechanisms of Parent A and Parent B into a single clean, fast pair "
            + "(`score_a` and `score_b`) that beats BOTH parents within <= " + str(target_ms) + "ms. "
            + "Output <= 2 sentences + ONE ```python ... ``` block defining `score_a` and `score_b`."
        )
    return (
        header + "\n\n"
        + "Island search stagnated at visible gain=" + str(p1.get("visible_mean_gain_pct")) + "% (total_ms=" + str(p1.get("total_ms")) + "ms).\n"
        + "Current bottleneck trace: " + str(p1.get("trace_text", "")) + "\n\n"
        + "DIVERSITY PIVOT MUTATION: Discard minor parameter tweaks and invent a structurally DIFFERENT mathematical scoring rule "
        + "for `score_a` and `score_b` from the raw input arguments, keeping total_ms <= " + str(target_ms) + "ms. "
        + "Output <= 2 sentences + ONE ```python ... ``` block defining `score_a` and `score_b`."
    )


def evolve_task(task_view, generate_batch, eval_visible, total_budget, seed):
    rng = random.Random(int(seed))
    header = _make_base_header(task_view)
    target_ms = int(task_view.get("visible_ms_target", 350))
    hard_ms = int(task_view.get("visible_ms_hard_pref", 450))
    budget = int(total_budget)

    islands = [[], []]
    seen_fps = [set(), set()]
    all_records = []
    gen_history = []
    migrations = []
    used = 0

    def _add_to_island(isl_idx, ev):
        fp = ev.get("code_fp", "empty")
        if fp not in seen_fps[isl_idx] or not islands[isl_idx]:
            seen_fps[isl_idx].add(fp)
            islands[isl_idx].append(ev)
            islands[isl_idx].sort(key=lambda c: _rank_key(c, hard_ms), reverse=True)
            if len(islands[isl_idx]) > 8:
                islands[isl_idx] = islands[isl_idx][:8]

    # Fix #1: Seed both island archives with the working 0.00% default baseline parent (0 LLM calls)
    base_ev = eval_visible(str(task_view["default_priority_code"]))
    base_ev["gen"] = -1
    base_ev["operator"] = "baseline_seed"
    _add_to_island(0, dict(base_ev))
    _add_to_island(1, dict(base_ev))

    # Generation 0: 2 islands x 4 seeds = 8 candidates
    seed_prompts = _seed_prompts_for_island(header, 0, target_ms) + _seed_prompts_for_island(header, 1, target_ms)
    seed_prompts = seed_prompts[:budget]
    seed_temps = [0.25, 0.35, 0.45, 0.55, 0.30, 0.40, 0.50, 0.60][: len(seed_prompts)]
    raws_g0, toks_g0 = generate_batch(seed_prompts, seed_temps, seed=int(seed) + 10)
    used += len(seed_prompts)

    g0_evs = []
    for idx, (pr, raw, ntok) in enumerate(zip(seed_prompts, raws_g0, toks_g0)):
        isl_idx = 0 if idx < 4 else 1
        ev = eval_visible(raw)
        ev["gen"] = 0
        ev["island"] = isl_idx
        ev["operator"] = "seed"
        ev["tokens"] = int(ntok)
        ev["prompt_len"] = len(pr)
        _add_to_island(isl_idx, ev)
        all_records.append(ev)
        g0_evs.append(ev)

    best_overall = max(all_records, key=lambda c: _rank_key(c, hard_ms))
    prev_island_best = [
        islands[0][0]["visible_fitness"] if islands[0] else -100.0,
        islands[1][0]["visible_fitness"] if islands[1] else -100.0,
    ]
    gen_history.append({
        "gen": 0,
        "candidates_in_gen": len(g0_evs),
        "cum_candidates": used,
        "best_visible_gain_pct": best_overall["visible_mean_gain_pct"],
        "best_visible_fitness": best_overall["visible_fitness"],
        "best_visible_ms": best_overall["total_ms"],
        "meta": {"feasible_all": best_overall["feasible_all"], "island_best": list(prev_island_best), "operators": ["seed"] * len(g0_evs)},
    })

    # Generations 1..4: 4 gens x 2 islands x 2 mutations = 16 -> total 24
    gen = 0
    while used < budget:
        gen += 1
        # Fix #2: Migrate ONLY strictly positive (> 0.0%) feasible elites not already present in destination island
        if gen % 2 == 0 and islands[0] and islands[1]:
            m0 = dict(islands[0][0])
            m1 = dict(islands[1][0])
            mig_01 = bool(m0.get("feasible_all") and float(m0.get("visible_mean_gain_pct", -100.0)) > 0.0 and m0.get("code_fp") not in seen_fps[1])
            mig_10 = bool(m1.get("feasible_all") and float(m1.get("visible_mean_gain_pct", -100.0)) > 0.0 and m1.get("code_fp") not in seen_fps[0])
            if mig_01:
                _add_to_island(1, m0)
            if mig_10:
                _add_to_island(0, m1)
            if mig_01 or mig_10:
                migrations.append({
                    "gen": gen,
                    "isl0_to_isl1_fp": m0.get("code_fp") if mig_01 else None,
                    "isl1_to_isl0_fp": m1.get("code_fp") if mig_10 else None,
                })

        mut_prompts = []
        mut_temps = []
        mut_meta = []
        for isl_idx in (0, 1):
            if used + len(mut_prompts) >= budget:
                break
            pool = islands[isl_idx]
            p1 = pool[0] if pool else best_overall
            p2 = _select_diverse_second(pool, p1)
            cur_fit = float(p1.get("visible_fitness", -100.0))
            stagnated = (gen >= 2) and (cur_fit <= prev_island_best[isl_idx] + 1e-6)

            if not p1.get("feasible_all"):
                m0_mode = "repair"
                t0 = 0.25
            elif float(p1.get("total_ms", 9999.0)) > float(target_ms):
                m0_mode = "speedup"
                t0 = 0.25
            else:
                m0_mode = "refine"
                t0 = 0.35
            mut_prompts.append(_build_mutation_prompt(header, p1, p2, m0_mode, target_ms, hard_ms))
            mut_temps.append(t0)
            mut_meta.append((isl_idx, m0_mode))

            if used + len(mut_prompts) >= budget:
                break

            if not p1.get("feasible_all"):
                m1_mode = "pivot"
                t1 = 0.50
            elif stagnated:
                m1_mode = "pivot"
                t1 = 0.65
            elif p2.get("code_fp") != p1.get("code_fp") and p2.get("feasible_all"):
                m1_mode = "crossover"
                t1 = 0.45
            else:
                m1_mode = "refine" if rng.random() < 0.5 else "pivot"
                t1 = 0.55
            mut_prompts.append(_build_mutation_prompt(header, p1, p2, m1_mode, target_ms, hard_ms))
            mut_temps.append(t1)
            mut_meta.append((isl_idx, m1_mode))

        if not mut_prompts:
            break

        raws_g, toks_g = generate_batch(mut_prompts, mut_temps, seed=int(seed) + 100 * gen)
        used += len(mut_prompts)

        cur_island_best_before = list(prev_island_best)
        for (isl_idx, op_mode), pr, raw, ntok in zip(mut_meta, mut_prompts, raws_g, toks_g):
            ev = eval_visible(raw)
            ev["gen"] = gen
            ev["island"] = isl_idx
            ev["operator"] = op_mode
            ev["tokens"] = int(ntok)
            ev["prompt_len"] = len(pr)
            _add_to_island(isl_idx, ev)
            all_records.append(ev)

        best_overall = max(all_records, key=lambda c: _rank_key(c, hard_ms))
        prev_island_best = [
            max(cur_island_best_before[0], islands[0][0]["visible_fitness"] if islands[0] else -100.0),
            max(cur_island_best_before[1], islands[1][0]["visible_fitness"] if islands[1] else -100.0),
        ]
        gen_history.append({
            "gen": gen,
            "candidates_in_gen": len(mut_prompts),
            "cum_candidates": used,
            "best_visible_gain_pct": best_overall["visible_mean_gain_pct"],
            "best_visible_fitness": best_overall["visible_fitness"],
            "best_visible_ms": best_overall["total_ms"],
            "meta": {
                "feasible_all": best_overall["feasible_all"],
                "island_best": [
                    islands[0][0]["visible_fitness"] if islands[0] else -100.0,
                    islands[1][0]["visible_fitness"] if islands[1] else -100.0,
                ],
                "operators": [m[1] for m in mut_meta],
            },
        })

    return {
        "best_candidate": best_overall,
        "all_candidates": all_records,
        "gen_history": gen_history,
        "migrations": migrations,
        "candidates_used": used,
    }
'''


def _make_search_genome_safe_builtins() -> dict[str, Any]:
    safe: dict[str, Any] = {}
    blocked = {
        "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "setattr", "delattr", "getattr", "dir",
        "memoryview",
    }
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)
    real_import = builtins.__import__

    def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = str(name).split(".")[0]
        if root not in _SEARCH_GENOME_ALLOWED_IMPORTS:
            raise ImportError(f"disallowed_genome_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe


def execute_search_genome_on_task(
    genome_code: str,
    task: DomainBTask,
    *,
    generate_batch_fn: Callable[[Sequence[str], Sequence[float], int], tuple[list[str], list[int]]],
    judge: DomainBJudge,
    total_budget: int = DEFAULT_BUDGET_PER_TASK,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute an AST-audited `search_genome` under a HARD metered candidate budget (`<= total_budget`)."""
    ok_g, r_g = audit_search_genome_ast(genome_code)
    if not ok_g:
        raise RuntimeError(f"search_genome AST audit failed: {r_g}")

    emitted_prompts: list[str] = []
    calls_used = 0

    def metered_generate_batch(prompts: Sequence[str], temperatures: Sequence[float], seed: int = 0) -> tuple[list[str], list[int]]:
        nonlocal calls_used
        rem = max(0, int(total_budget) - calls_used)
        if rem <= 0:
            return [], []
        p_slice = list(prompts)[:rem]
        t_slice = list(temperatures)[: len(p_slice)]
        calls_used += len(p_slice)
        emitted_prompts.extend(str(p) for p in p_slice)
        return generate_batch_fn(p_slice, t_slice, int(seed))

    def eval_visible_fn(raw_or_code: str) -> dict[str, Any]:
        return evaluate_priority_candidate_visible(task, raw_or_code, judge=judge)

    ns: dict[str, Any] = {"__builtins__": _make_search_genome_safe_builtins(), "__name__": "__search_genome__"}
    exec(compile(genome_code, "<search_genome>", "exec"), ns)
    fn = ns["evolve_task"]
    out = fn(
        copy.deepcopy(build_blind_priority_view(task)),
        metered_generate_batch,
        eval_visible_fn,
        int(total_budget),
        int(seed),
    )
    out["emitted_prompts"] = emitted_prompts
    out["metered_calls_used"] = calls_used
    return out


# ==============================================================================
# 5. Arm L0 (Zero-Hint Flat Best-of-24), Arm L1, Arm F0 Reference & Main Runner
# ==============================================================================

_FLAT_ZERO_HINT_ANGLES: tuple[str, ...] = (
    "Modify `score_a` and `score_b` using a clean mathematical combination of the provided arguments to beat the 0.00% baseline within <= 350ms.",
    "Explore a nonlinear or ratio-based formulation across the provided arguments in `score_a` and `score_b` within <= 350ms.",
    "Combine extrema (min/max) and aggregate statistics of the provided arguments in `score_a` and `score_b` within <= 350ms.",
    "Explore concise interaction terms or piecewise weighting among the provided arguments in `score_a` and `score_b` within <= 350ms.",
)


def build_arm_l0_prompts_zero_hint(task: DomainBTask, n_samples: int = DEFAULT_BUDGET_PER_TASK) -> tuple[list[str], list[float]]:
    view = build_blind_priority_view(task)
    header = (
        f"{view['fn_spec_text']}\n\n"
        f"Calibration Benchmark: 10 visible instances (mean default baseline cost = {view['visible_mean_base_cost']}).\n"
        f"LATENCY TARGET: Hidden evaluation runs 2x as many instances at ~2x larger scale under a strict 3000ms cap. "
        f"Target total runtime <= {int(VISIBLE_MS_TARGET)}ms across all 10 visible instances (>{int(VISIBLE_MS_HARD_PREF)}ms penalized).\n"
        f"Sample Preview: {json.dumps(view['sample_preview'], ensure_ascii=False)}\n\n"
        f"Default Baseline Functions (gain = 0.00%):\n```python\n{view['default_priority_code']}\n```"
    )
    base_temps = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
    prompts: list[str] = []
    temps: list[float] = []
    for i in range(int(n_samples)):
        ang = _FLAT_ZERO_HINT_ANGLES[i % len(_FLAT_ZERO_HINT_ANGLES)]
        p = (
            f"{header}\n\n"
            f"Independent attempt #{i + 1}: {ang}\n"
            "Output <= 2 short sentences, then ONE ```python ... ``` block defining `score_a` and `score_b`."
        )
        prompts.append(p)
        temps.append(base_temps[i % len(base_temps)])
    return prompts, temps


def _compute_p95(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    s = sorted(int(v) for v in values)
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return float(s[max(0, idx)])


def load_reference_arm_f0() -> dict[str, Any]:
    """Load pre-measured Arm F0 (`agy Flat Best-of-6`) from immutable Step 0 report (0 external calls)."""
    p = REPO_ROOT / REF_ARM_F0_PATH
    act_sha = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    if act_sha != EXPECTED_REF_F0_SHA12:
        raise RuntimeError(f"Ref Arm F0 report hash drift: {act_sha} != {EXPECTED_REF_F0_SHA12}")
    d = json.loads(p.read_text(encoding="utf-8"))
    a1 = d["arm1_flat_best_of_6"]
    per_task_f0 = {}
    completed_gains = []
    for r in a1["per_task"]:
        if r["domain_group"] == "B":
            fg = r["final_grade"]
            per_hi = fg.get("per_hidden_instance") or []
            ok_g = [float(x["gain_pct"]) for x in per_hi if x.get("feasible")]
            raw_done = round(sum(ok_g) / len(ok_g), 2) if ok_g else None
            if raw_done is not None:
                completed_gains.append(raw_done)
            per_task_f0[r["task_id"]] = {
                "visible_gain_pct": float(fg["visible_mean_gain_pct"]),
                "visible_ms": float(fg["visible_total_ms"]),
                "hidden_feasible_count": int(fg["hidden_feasible_count"]),
                "hidden_official_gain_pct": float(fg["hidden_mean_gain_pct"]),
                "hidden_raw_completed_gain_pct": raw_done,
                "hidden_total_ms": float(fg["hidden_total_ms"]),
                "hidden_timed_out": bool(fg["hidden_timed_out"]),
            }
    return {
        "source_file": REF_ARM_F0_PATH,
        "source_sha12": act_sha,
        "description": "Pre-measured agy(--effort medium) Flat Best-of-6 from Stage R2-H Step 0 (0 external calls here)",
        "hidden_official_mean_gain_pct": float(a1["domain_b"]["hidden_mean_gain_pct"]),
        "hidden_raw_completed_mean_gain_pct": round(sum(completed_gains) / max(1, len(completed_gains)), 2),
        "hidden_feasible_tasks": int(a1["domain_b"]["hidden_feasible_tasks"]),
        "per_task": per_task_f0,
    }


def _summarize_domain_b_arm(name: str, per_task: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    hid_gains = [float(r["hidden_grade"]["mean_gain_pct"]) for r in per_task]
    vis_gains = [float(r["adopted_visible"]["visible_mean_gain_pct"]) for r in per_task]
    hid_feas_tasks = sum(1 for r in per_task if r["hidden_grade"]["feasible_all"])
    hid_viols = sum(int(r["hidden_grade"]["total_instances"]) - int(r["hidden_grade"]["feasible_count"]) for r in per_task)
    hid_to = sum(1 for r in per_task if r["hidden_grade"]["timed_out"])
    vis_feas_rates = {r["task_id"]: round(100.0 * r["feasible_count_among_24"] / max(1, r["candidates_generated"]), 1) for r in per_task}
    return {
        "arm_name": name,
        "elapsed_sec": elapsed_sec,
        "total_candidates_generated": sum(int(r["candidates_generated"]) for r in per_task),
        "mean_visible_feasible_rate_pct": round(sum(vis_feas_rates.values()) / max(1, len(vis_feas_rates)), 1),
        "per_task_visible_feasible_rate_pct": vis_feas_rates,
        "hidden_feasible_tasks": hid_feas_tasks,
        "hidden_total_violations": hid_viols,
        "hidden_total_timeouts": hid_to,
        "hidden_mean_gain_pct": round(sum(hid_gains) / max(1, len(hid_gains)), 3),
        "visible_mean_gain_pct": round(sum(vis_gains) / max(1, len(vis_gains)), 3),
        "per_task_hidden_gain_pct": {r["task_id"]: float(r["hidden_grade"]["mean_gain_pct"]) for r in per_task},
        "per_task_hidden_ms": {r["task_id"]: float(r["hidden_grade"]["total_ms"]) for r in per_task},
        "per_task_visible_gain_pct": {r["task_id"]: float(r["adopted_visible"]["visible_mean_gain_pct"]) for r in per_task},
        "per_task_visible_ms": {r["task_id"]: float(r["adopted_visible"]["total_ms"]) for r in per_task},
        "per_task": per_task,
    }


def run_stage_r2i_step1a_planb(
    *,
    seed: int = 0,
    budget_per_task: int = DEFAULT_BUDGET_PER_TASK,
    model_name: str = DEFAULT_LOCAL_MODEL,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    # 0. Pre-flight Purity, Immutable Arena & Anti-Cheat AST Verification
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    arena_sha = hashlib.sha256((REPO_ROOT / "envs" / "r2h_dual_probe_arena.py").read_bytes()).hexdigest()[:12]
    if arena_sha != EXPECTED_ARENA_SHA12:
        raise RuntimeError(f"envs/r2h_dual_probe_arena.py hash drift: {arena_sha} != {EXPECTED_ARENA_SHA12}")

    ok_sg, sg_rsn = audit_search_genome_ast(SEARCH_GENOME_V0_CODE)
    if not ok_sg:
        raise RuntimeError(f"SEARCH_GENOME_V0_CODE failed AST audit: {sg_rsn}")
    sg_v0_sha12 = hashlib.sha256(SEARCH_GENOME_V0_CODE.encode("utf-8")).hexdigest()[:12]

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in IMMUTABLE_OUTPUT_GUARD:
        raise ValueError(f"Refusing to overwrite immutable file: {p_out.name}")
    p_out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    tasks = build_domain_b_tasks(seed=seed)
    executor = ToolExecutionProtocol()
    judge = DomainBJudge(executor=executor)
    arm_f0_ref = load_reference_arm_f0()

    # Mandatory startup assertion: ALL 3 default hooks match classical baselines at EXACT 0.000000%!
    base_hook_check = verify_all_base_hooks_zero_boost(tasks, judge)
    print("=== [Startup Base-Hook 0.00% Exact Identity Check: ALL PASS] ===", flush=True)
    for tid, rec in base_hook_check.items():
        print(
            f"  {tid} ({rec['baseline_name']}): vis={rec['vis_feasible']} gain={rec['vis_mean_gain_pct']:+.6f}% ({rec['vis_total_ms']}ms) | "
            f"hid={rec['hid_feasible']} gain={rec['hid_mean_gain_pct']:+.6f}% ({rec['hid_total_ms']}ms) | exact_zero={rec['exact_zero_match']}",
            flush=True,
        )

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2i_1a_planb_v0fix_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Stage R2-I Step 1A (Plan B Zero-Hint): 100% Local 0-Yen Inner Loop ===\n"
        f"  Model: {model_name} (4-bit NF4, batch_size={DEFAULT_BATCH_SIZE}, max_new_tokens={DEFAULT_MAX_NEW_TOKENS})\n"
        f"  Tasks: {[t.task_id for t in tasks]} | Budget={budget_per_task} cands/task x 3 = {budget_per_task * 3}/arm (144 total)\n"
        f"  search_genome v0 SHA12={sg_v0_sha12} ({len(SEARCH_GENOME_V0_CODE.splitlines())} lines) | AirGapGuard=ON | HF_OFFLINE=1",
        flush=True,
    )

    with AirGapGuard() as airgap:
        need_l0 = [t for t in tasks if not (ckpt_dir / f"arm_l0_planb_n{budget_per_task}_{t.task_id}.json").is_file()]
        need_l1 = [t for t in tasks if not (ckpt_dir / f"arm_l1_planb_v0_n{budget_per_task}_{t.task_id}.json").is_file()]

        peak_proc_mb = 0.0
        peak_gpu_mb = base_vram_mb
        total_gen_tokens = 0
        total_gen_sec = 0.0

        arm_l0_tasks: list[dict[str, Any]] = []
        arm_l1_tasks: list[dict[str, Any]] = []
        t_l0 = time.perf_counter()
        t_l1 = 0.0

        def _run_arms(client: PersistentLocal7BClient | None) -> None:
            nonlocal t_l1, peak_proc_mb, peak_gpu_mb, total_gen_tokens, total_gen_sec

            # --------------------------------------------------------------
            # Arm L0: Local 7B Flat Best-of-24 (Zero-Hint, No Evolution)
            # --------------------------------------------------------------
            print(f"\n--- [Arm L0/2] Local 7B Flat Best-of-{budget_per_task} (Zero-Hint, Zero Evolution) ---", flush=True)
            for t_idx, task in enumerate(tasks):
                ckpt_file = ckpt_dir / f"arm_l0_planb_n{budget_per_task}_{task.task_id}.json"
                if ckpt_file.is_file():
                    cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
                    arm_l0_tasks.append(cached)
                    print(
                        f"  [Arm L0 CACHED] {task.task_id}: feas={cached['feasible_count_among_24']}/24 | "
                        f"vis={cached['adopted_visible']['visible_mean_gain_pct']:+.2f}% ({cached['adopted_visible']['total_ms']}ms) | "
                        f"hid={cached['hidden_grade']['mean_gain_pct']:+.2f}% ({cached['hidden_grade']['feasible_count']}/20, {cached['hidden_grade']['total_ms']}ms)",
                        flush=True,
                    )
                    continue

                assert client is not None
                t_task = time.perf_counter()
                prompts, temps = build_arm_l0_prompts_zero_hint(task, n_samples=budget_per_task)
                raws: list[str] = []
                toks: list[int] = []
                for ch_start in range(0, len(prompts), 4):
                    ch_p = prompts[ch_start : ch_start + 4]
                    ch_t = temps[ch_start : ch_start + 4]
                    rep = client.generate_batch(ch_p, temperatures=ch_t, seed=seed + t_idx * 1000 + ch_start * 13)
                    raws.extend(list(rep.get("outputs") or [""] * len(ch_p)))
                    toks.extend(int(x) for x in (rep.get("output_token_counts") or [0] * len(ch_p)))

                cands: list[dict[str, Any]] = []
                for c_i, (pr, raw, ntok) in enumerate(zip(prompts, raws, toks)):
                    ev = evaluate_priority_candidate_visible(task, raw, judge=judge)
                    ev["idx"] = c_i
                    ev["tokens"] = ntok
                    ev["prompt_len"] = len(pr)
                    cands.append(ev)

                best_vis = max(cands, key=visible_adoption_rank_key)
                hid = judge.evaluate_hidden_ood(task, best_vis["code"])
                worst_c = min(cands, key=visible_adoption_rank_key)
                rec = {
                    "task_id": task.task_id,
                    "arm": "arm_l0_planb_flat_best_of_24",
                    "candidates_generated": len(cands),
                    "feasible_count_among_24": sum(1 for c in cands if c["feasible_all"]),
                    "fast_pref_count_among_24": sum(1 for c in cands if c["fast_pref_ok"]),
                    "output_token_counts": toks,
                    "p95_tokens": _compute_p95(toks),
                    "adopted_visible": {k: v for k, v in best_vis.items() if k not in ("code", "priority_code")},
                    "adopted_priority_code": best_vis["priority_code"],
                    "adopted_code": best_vis["code"],
                    "hidden_grade": {k: v for k, v in hid.items() if k != "code"},
                    "worst_candidate_sample": {
                        "idx": worst_c["idx"],
                        "tokens": worst_c["tokens"],
                        "feasible_all": worst_c["feasible_all"],
                        "visible_mean_gain_pct": worst_c["visible_mean_gain_pct"],
                        "total_ms": worst_c["total_ms"],
                        "trace_text": worst_c["trace_text"],
                        "priority_code": worst_c["priority_code"][:1200],
                        "prompt_head": prompts[worst_c["idx"]][:600],
                    },
                    "candidate_summaries": [
                        {
                            "idx": c["idx"],
                            "tokens": c["tokens"],
                            "feasible_all": c["feasible_all"],
                            "fast_pref_ok": c["fast_pref_ok"],
                            "visible_mean_gain_pct": c["visible_mean_gain_pct"],
                            "visible_fitness": c["visible_fitness"],
                            "total_ms": c["total_ms"],
                            "failure_summary": c["failure_summary"][:100],
                        }
                        for c in cands
                    ],
                    "emitted_prompts": prompts,
                    "elapsed_sec": round(time.perf_counter() - t_task, 2),
                }
                ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                arm_l0_tasks.append(rec)
                print(
                    f"  [Arm L0] {task.task_id}: feas={rec['feasible_count_among_24']}/24 (fast={rec['fast_pref_count_among_24']}/24) | "
                    f"vis={best_vis['visible_mean_gain_pct']:+.2f}% ({best_vis['total_ms']}ms) | "
                    f"hid={hid['mean_gain_pct']:+.2f}% ({hid['feasible_count']}/20, {hid['total_ms']}ms) | "
                    f"p95_tok={rec['p95_tokens']} | {rec['elapsed_sec']}s",
                    flush=True,
                )

            # --------------------------------------------------------------
            # Arm L1: Local 7B Fixed `search_genome v0` Island-Model Evolution (24 cands/task)
            # --------------------------------------------------------------
            t_l1 = time.perf_counter()
            print(f"\n--- [Arm L1/2] Local 7B Fixed `search_genome v0` Island-Model Evolution (N={budget_per_task}/task, Zero-Hint) ---", flush=True)
            for t_idx, task in enumerate(tasks):
                ckpt_file = ckpt_dir / f"arm_l1_planb_v0_n{budget_per_task}_{task.task_id}.json"
                if ckpt_file.is_file():
                    cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
                    arm_l1_tasks.append(cached)
                    print(
                        f"  [Arm L1 CACHED] {task.task_id}: feas={cached['feasible_count_among_24']}/24 | "
                        f"vis={cached['adopted_visible']['visible_mean_gain_pct']:+.2f}% ({cached['adopted_visible']['total_ms']}ms) | "
                        f"hid={cached['hidden_grade']['mean_gain_pct']:+.2f}% ({cached['hidden_grade']['feasible_count']}/20, {cached['hidden_grade']['total_ms']}ms)",
                        flush=True,
                    )
                    continue

                assert client is not None
                t_task = time.perf_counter()

                def _gen_batch_cb(pr_list: Sequence[str], temp_list: Sequence[float], g_seed: int) -> tuple[list[str], list[int]]:
                    rep = client.generate_batch(pr_list, temperatures=temp_list, seed=g_seed)
                    return list(rep.get("outputs") or [""] * len(pr_list)), [int(x) for x in (rep.get("output_token_counts") or [0] * len(pr_list))]

                evo_out = execute_search_genome_on_task(
                    SEARCH_GENOME_V0_CODE,
                    task,
                    generate_batch_fn=_gen_batch_cb,
                    judge=judge,
                    total_budget=budget_per_task,
                    seed=seed + 5000 + t_idx * 313,
                )
                all_cands = list(evo_out["all_candidates"])
                assert len(all_cands) == budget_per_task and evo_out["metered_calls_used"] == budget_per_task
                best_vis = max(all_cands, key=visible_adoption_rank_key)
                hid = judge.evaluate_hidden_ood(task, best_vis["code"])
                toks = [int(c["tokens"]) for c in all_cands]
                emitted_pr = list(evo_out["emitted_prompts"])
                worst_idx = min(range(len(all_cands)), key=lambda i: visible_adoption_rank_key(all_cands[i]))
                worst_c = all_cands[worst_idx]

                rec = {
                    "task_id": task.task_id,
                    "arm": "arm_l1_planb_island_v0_n24",
                    "candidates_generated": len(all_cands),
                    "feasible_count_among_24": sum(1 for c in all_cands if c["feasible_all"]),
                    "fast_pref_count_among_24": sum(1 for c in all_cands if c["fast_pref_ok"]),
                    "output_token_counts": toks,
                    "p95_tokens": _compute_p95(toks),
                    "gen_history": evo_out["gen_history"],
                    "migrations": evo_out["migrations"],
                    "adopted_visible": {k: v for k, v in best_vis.items() if k not in ("code", "priority_code")},
                    "adopted_priority_code": best_vis["priority_code"],
                    "adopted_code": best_vis["code"],
                    "hidden_grade": {k: v for k, v in hid.items() if k != "code"},
                    "worst_candidate_sample": {
                        "idx": worst_idx,
                        "gen": worst_c.get("gen"),
                        "island": worst_c.get("island"),
                        "operator": worst_c.get("operator"),
                        "tokens": worst_c["tokens"],
                        "feasible_all": worst_c["feasible_all"],
                        "visible_mean_gain_pct": worst_c["visible_mean_gain_pct"],
                        "total_ms": worst_c["total_ms"],
                        "trace_text": worst_c["trace_text"],
                        "priority_code": worst_c["priority_code"][:1200],
                        "prompt_head": emitted_pr[worst_idx][:600] if worst_idx < len(emitted_pr) else "",
                    },
                    "candidate_summaries": [
                        {
                            "idx": i,
                            "gen": c.get("gen"),
                            "island": c.get("island"),
                            "operator": c.get("operator"),
                            "tokens": c["tokens"],
                            "feasible_all": c["feasible_all"],
                            "fast_pref_ok": c["fast_pref_ok"],
                            "visible_mean_gain_pct": c["visible_mean_gain_pct"],
                            "visible_fitness": c["visible_fitness"],
                            "total_ms": c["total_ms"],
                            "failure_summary": c["failure_summary"][:100],
                        }
                        for i, c in enumerate(all_cands)
                    ],
                    "emitted_prompts": emitted_pr,
                    "elapsed_sec": round(time.perf_counter() - t_task, 2),
                }
                ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                arm_l1_tasks.append(rec)
                gen_prog = [g["best_visible_gain_pct"] for g in evo_out["gen_history"]]
                print(
                    f"  [Arm L1] {task.task_id}: feas={rec['feasible_count_among_24']}/24 (fast={rec['fast_pref_count_among_24']}/24) | "
                    f"vis_prog={gen_prog} -> vis={best_vis['visible_mean_gain_pct']:+.2f}% ({best_vis['total_ms']}ms) | "
                    f"hid={hid['mean_gain_pct']:+.2f}% ({hid['feasible_count']}/20, {hid['total_ms']}ms) | "
                    f"p95_tok={rec['p95_tokens']} | {rec['elapsed_sec']}s",
                    flush=True,
                )

            if client is not None:
                peak_proc_mb = max(peak_proc_mb, client.peak_proc_mb)
                peak_gpu_mb = max(peak_gpu_mb, client.peak_gpu_mb)
                total_gen_tokens += client.total_gen_tokens
                total_gen_sec += client.total_gen_sec

        if need_l0 or need_l1:
            with PersistentLocal7BClient(model_name=model_name, quantize_4bit=True) as client:
                _run_arms(client)
            after_main_exit_mb = client.after_exit_smi_mb
        else:
            _run_arms(None)
            after_main_exit_mb = read_nvidia_smi_vram_mb()

        external_calls_blocked = len(getattr(airgap, "blocked_attempts", []) or [])

    arm_l0_wall = round((t_l1 - t_l0) if t_l1 > t_l0 else 0.0, 2)
    arm_l1_wall = round((time.perf_counter() - t_l1) if t_l1 > 0 else 0.0, 2)
    arm_l0_sum = _summarize_domain_b_arm("arm_l0_planb_local7b_flat_best_of_24", arm_l0_tasks, arm_l0_wall)
    arm_l1_sum = _summarize_domain_b_arm("arm_l1_planb_local7b_island_v0_n24", arm_l1_tasks, arm_l1_wall)

    # ------------------------------------------------------------------
    # Mechanical EvalLeakZero Audit across ALL 144 Persisted Prompts
    # ------------------------------------------------------------------
    all_144_prompts: list[str] = []
    prompt_breakdown: dict[str, int] = {}
    for r in arm_l0_tasks:
        ps = list(r.get("emitted_prompts") or [])
        all_144_prompts.extend(ps)
        prompt_breakdown[f"arm_l0_{r['task_id']}"] = len(ps)
    for r in arm_l1_tasks:
        ps = list(r.get("emitted_prompts") or [])
        all_144_prompts.extend(ps)
        prompt_breakdown[f"arm_l1_{r['task_id']}"] = len(ps)
    ok_leak_144, viols_144 = verify_zero_r2h_eval_leak(all_144_prompts, [], tasks)
    eval_leak_zero = bool(ok_leak_144 and len(all_144_prompts) == budget_per_task * 6)

    all_144_toks = [t for r in (arm_l0_tasks + arm_l1_tasks) for t in (r.get("output_token_counts") or [])]

    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_raw = count_python_gpu_compute_apps()
    gpu_procs_cnt = int(gpu_raw[0]) if isinstance(gpu_raw, tuple) else int(gpu_raw)

    l0_g = float(arm_l0_sum["hidden_mean_gain_pct"])
    l1_g = float(arm_l1_sum["hidden_mean_gain_pct"])
    l1_minus_l0 = round(l1_g - l0_g, 3)
    l1_healthy = (
        int(arm_l1_sum["hidden_feasible_tasks"]) == 3
        and int(arm_l1_sum["hidden_total_violations"]) == 0
        and int(arm_l1_sum["hidden_total_timeouts"]) == 0
    )
    hygiene_ok = all(
        [
            eval_leak_zero,
            ok_purity and ok_purity_end,
            ok_sg,
            all(v["exact_zero_match"] for v in base_hook_check.values()),
            peak_gpu_mb <= PEAK_GPU_LIMIT_MB,
            gpu_procs_cnt == 0,
            float(ol_end.get("ollama_ps_vram_mb", 0.0)) <= 0.0,
        ]
    )
    step1a_pass = bool(hygiene_ok and l1_healthy and (l1_g > 3.0) and (l1_minus_l0 >= 1.5))

    def _compact_task_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            c = dict(r)
            ps = c.pop("emitted_prompts", [])
            c["emitted_prompts_count"] = len(ps)
            c["emitted_prompts_sha12_sample"] = [hashlib.sha256(p.encode("utf-8")).hexdigest()[:12] for p in ps[:4]]
            out.append(c)
        return out

    report = {
        "stage": "R2-I_STEP1A_PLANB_LOCAL_INNER_CAUSAL_ISOLATION",
        "rfc_version": "RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI_v1.1",
        "seed": seed,
        "model_name": model_name,
        "quantize_4bit": True,
        "batch_size": DEFAULT_BATCH_SIZE,
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "budget_per_task": budget_per_task,
        "visible_ms_target": VISIBLE_MS_TARGET,
        "visible_ms_hard_pref": VISIBLE_MS_HARD_PREF,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "base_hook_zero_identity_check": base_hook_check,
        "throughput": {
            "total_generated_tokens_live": total_gen_tokens,
            "total_generation_sec_live": round(total_gen_sec, 2),
            "mean_tokens_per_sec_live": round(total_gen_tokens / max(1e-6, total_gen_sec), 2) if total_gen_sec > 0 else 0.0,
            "all_144_p95_tokens": _compute_p95(all_144_toks),
            "all_144_max_tokens": max(all_144_toks) if all_144_toks else 0,
            "all_144_truncated_count": sum(1 for t in all_144_toks if t >= DEFAULT_MAX_NEW_TOKENS),
        },
        "invariants": {
            "external_ai_calls": 0,
            "airgap_guard_active": True,
            "airgap_blocked_attempts": external_calls_blocked,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
            "eval_leak_zero": eval_leak_zero,
            "emitted_prompts_audited": len(all_144_prompts),
            "emitted_prompts_breakdown": prompt_breakdown,
            "leak_violations_144": viols_144,
            "r2f_holdout_touched": False,
            "arena_sha12": arena_sha,
            "search_genome_v0_ast_pass": ok_sg,
            "zero_hint_constitution_verified": True,
            "base_hooks_exact_zero_all_3": all(v["exact_zero_match"] for v in base_hook_check.values()),
            "rsi_core_purity_ok": bool(ok_purity and ok_purity_end),
            "rsi_core_purity_violations": purity_viols_end,
            "peak_proc_vram_mb": round(peak_proc_mb, 2),
            "peak_gpu_total_mb": round(peak_gpu_mb, 2),
            "within_9216_mb_cap": bool(peak_gpu_mb <= PEAK_GPU_LIMIT_MB),
            "vram_start_mb": base_vram_mb,
            "vram_after_worker_exit_mb": after_main_exit_mb,
            "vram_end_mb": end_vram_mb,
            "python_gpu_procs": gpu_procs_cnt,
            "ollama_start": ol_start,
            "ollama_end": ol_end,
        },
        "go_nogo_judgment": {
            "step1a_pass": step1a_pass,
            "hygiene_and_invariants_ok": hygiene_ok,
            "arm_l1_zero_viol_zero_to": l1_healthy,
            "arm_l0_hidden_mean_gain_pct": l0_g,
            "arm_l1_hidden_mean_gain_pct": l1_g,
            "arm_l1_minus_arm_l0_pt": l1_minus_l0,
            "gate_l1_gt_3pct": bool(l1_g > 3.0),
            "gate_lift_ge_1_5pt": bool(l1_minus_l0 >= 1.5),
            "arm_f0_ref_official_mean_gain_pct": arm_f0_ref["hidden_official_mean_gain_pct"],
            "arm_f0_ref_completed_mean_gain_pct": arm_f0_ref["hidden_raw_completed_mean_gain_pct"],
            "arm_l1_beats_arm_f0_official": bool(l1_g > arm_f0_ref["hidden_official_mean_gain_pct"]),
        },
        "search_genome_v0": {
            "sha12": sg_v0_sha12,
            "lines": len(SEARCH_GENOME_V0_CODE.splitlines()),
            "ast_audit_pass": ok_sg,
            "code": SEARCH_GENOME_V0_CODE,
        },
        "arm_l0_flat_best_of_24": {**arm_l0_sum, "per_task": _compact_task_records(arm_l0_tasks)},
        "arm_l1_island_v0_n24": {**arm_l1_sum, "per_task": _compact_task_records(arm_l1_tasks)},
        "arm_f0_reference_agy_bo6": arm_f0_ref,
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R2-I Step 1A (Plan B Zero-Hint) COMPLETE in {report['total_wall_sec']}s | PASS={step1a_pass} | "
        f"Arm L0={l0_g:+.2f}% vs Arm L1={l1_g:+.2f}% (Lift={l1_minus_l0:+.2f} pt, feas={arm_l1_sum['hidden_feasible_tasks']}/3) | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_144_prompts)} prompts) | PeakGPU={peak_gpu_mb:.1f}MiB | "
        f"Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-I Step 1A Plan B Zero-Hint Local Inner Loop Runner")
    parser.add_argument("--gpu-worker", action="store_true", help="Internal persistent GPU worker subprocess mode")
    parser.add_argument("--model", type=str, default=DEFAULT_LOCAL_MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-per-task", type=int, default=DEFAULT_BUDGET_PER_TASK)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    if args.gpu_worker:
        _gpu_worker_loop(args.model, quantize_4bit=True)
        return

    run_stage_r2i_step1a_planb(
        seed=args.seed,
        budget_per_task=args.budget_per_task,
        model_name=args.model,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
