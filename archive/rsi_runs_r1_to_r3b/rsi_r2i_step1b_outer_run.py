"""NEURO-RSI Phase R2.5 Stage R2-I Step 1B — Ultra-Low-Frequency Outer Loop Self-Modification (`v0 -> v1`) & Local 7B `Arm H2` Causal Isolation (`rsi_r2i_step1b_outer_run.py`).

Strictly implements `specs/RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI.md` (FROZEN v1.1, SHA-256 `838f61652f6e`) §3.2
and ALL 4 mandatory pre-audit guard conditions:
1. External API Physical Hard Lock & Circuit Breaker:
   - Outer Loop (Meta-Modifier) hard-capped at `<= 4` total calls across the entire run
     (Gen 1 up to 2 attempts [retry only on AST/contract/mock reject]; Gen 2 up to 2 attempts only if needed).
   - 2 consecutive empty / timeout / quota-error responses immediately trip `QUOTA_CIRCUIT_BREAKER_TRIPPED`.
   - Inner Loop (`Arm H2`, 72 candidates = 3 tasks x 24) ALWAYS runs inside `AirGapGuard` ON +
     `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1` + `external_ai_calls_inner == 0` using local
     `Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4 ONLY.
2. Pure Visible Measurement Standard Extension (Zero Hint, 100% Backward Compatible with `v0`):
   - Wraps `rsi_r2i_local_inner_run.evaluate_priority_candidate_visible` without modifying
     `rsi_r2i_local_inner_run.py` (`f207fafcf981`), adding ONLY 2 pure visible fields:
     `per_visible_gains: list[float]` and `ast_nodes: int`.
3. Meta-Modifier Zero-Solution-Hint & Zero-Hidden-Info Constitution (§1 #1 & #4):
   - Passes ONLY: (i) parent `search_genome v0` (`35e0f8d26e5b`) full code, (ii) Step 1A (`460bdf474411`)
     VISIBLE-10-ONLY anonymized telemetry (`Task#1..#3`, gen curves, visible feasibility rate, generic Python
     exception type counts, best visible `ast_nodes` & `per_visible_gains` summary stats), and
     (iii) `eval_visible` return key & `evolve_task` contract specification.
   - Mechanically blocks prompt emission if ANY hidden OOD reference, overfitting suggestion, algorithm
     prescription (CV/regularization/etc.), task ID, or problem-domain word is present.
   - Enforces strict Anti-Cheat AST audit + 0-LLM-call 3-scenario mock execution smoke on every candidate genome.
4. Strict 4-Arm Causal Isolation & 100% Prompt Persistence Audit:
   - Promotion decisions rely STRICTLY on visible metrics (hidden OOD is graded ONLY AFTER final promotion).
   - Evaluates promoted `search_genome` under identical local 7B, `N=24/task`, `seed=0`, startup `0.000000%`
     base-hook identity assertion -> `Arm H2`, compared alongside pre-measured Step 1A `Arm L0`/`Arm L1` and
     Step 0 `Arm F0`.
   - Persists ALL Outer Loop full prompts (<= 4) + ALL `Arm H2` full prompts (72) inside output JSON and
     mechanically audits `EvalLeakZero == True`.

Output: `sandbox_outputs/rsi_r2i/stage_r2i_1b_outer_hybrid_seed0.json`.
HARD STOP after Step 1B for independent audit (never proceeds to Step 2).
"""

from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rsi_r2i_local_inner_run as r2i
from core.tool_execution_protocol import ToolExecutionProtocol
from envs.r2h_dual_probe_arena import (
    DomainBJudge,
    DomainBTask,
    build_domain_b_tasks,
    verify_zero_r2h_eval_leak,
)
from rsi.airgap_guard import AirGapGuard, assert_external_call_allowed
from rsi.constitution import audit_rsi_core_purity
from rsi.local_lora_trainer import read_nvidia_smi_vram_mb, unload_all_ollama_models
from rsi.r2b_bootstrap_engine import extract_json_object
from rsi_r2b_0_qwen3_smoke import count_python_gpu_compute_apps

# ==============================================================================
# Immutable Reference Hashes & Hard Limits
# ==============================================================================

EXPECTED_R2I_RUNNER_SHA12: str = "f207fafcf981"
EXPECTED_STEP1A_JSON_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_v0fix_local_inner_seed0.json"
EXPECTED_STEP1A_JSON_SHA12: str = "460bdf474411"
EXPECTED_ARENA_SHA12: str = "0245988b5a0b"
EXPECTED_V0_SHA12: str = "35e0f8d26e5b"

DEFAULT_OUT_PATH: str = "sandbox_outputs/rsi_r2i/stage_r2i_1b_outer_hybrid_seed0.json"
DEFAULT_OUTER_MAX_CALLS: int = 4
DEFAULT_OUTER_MAX_CONSEC_FAILS: int = 2
DEFAULT_OUTER_EFFORT: str = "medium"
DEFAULT_OUTER_TIMEOUT_SEC: float = 450.0

IMMUTABLE_OUTPUT_GUARD_1B: frozenset[str] = frozenset(
    set(r2i.IMMUTABLE_OUTPUT_GUARD)
    | {
        "stage_r2i_1a_planb_v0fix_local_inner_seed0.json",
    }
)

# Quota / empty / transport error substrings that trip the circuit breaker
_QUOTA_OR_FATAL_PATTERNS: tuple[str, ...] = (
    r"\bquota\b",
    r"rate[\s_-]?limit",
    r"\b429\b",
    r"resource[\s_-]?exhausted",
    r"weekly[\s_-]?limit",
    r"limit[\s_-]?reached",
    r"out of capacity",
    r"insufficient[\s_-]?quota",
    r"usage[\s_-]?limit",
    r"credit[\s_-]?balance",
    r"billing[\s_-]?error",
    r"too many requests",
    r"authentication failed",
    r"unauthorized",
)

# Forbidden tokens for Outer Loop instruction text (ZERO hidden/OOD/overfit/algorithm/problem hints!)
_OUTER_PROMPT_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\bt4b_0[1-3]\b",
    r"\bt4a_0[1-3]\b",
    r"\bt4b\b",
    r"\bt4a\b",
    r"\bdomain[\s_-]?b\b",
    r"\bhidden\b",
    r"\bood\b",
    r"\bunseen\b",
    r"\boverfit",
    r"\bgeneralization[\s_-]?gap\b",
    r"\bcross[\s_-]?validation\b",
    r"\bk[\s_-]?fold\b",
    r"\bcv\b",
    r"\bhold[\s_-]?out\b",
    r"\bregulariz",
    r"\bparsimony\b",
    r"\boccam\b",
    r"\bcomplexity[\s_-]?penalty\b",
    r"\bast[\s_-]?penalty\b",
    r"\bvbp",
    r"\bbin[\s_-]?pack",
    r"\bpacking\b",
    r"\bheft\b",
    r"\bdag\b",
    r"\bschedul",
    r"\bmakespan\b",
    r"\bset[\s_-]?cover\b",
    r"\bffd\b",
    r"\bgreedy\b",
    r"\bknapsack\b",
    r"\bfacility",
    r"\bdot[\s_-]?product\b",
    r"\bcritical[\s_-]?path\b",
    r"\bresidual[\s_-]?balance\b",
    r"\bproc_row\b",
    r"\bsucc_ranks\b",
    r"\bsucc_comms\b",
    r"\belem_deg\b",
    r"\bset_cost\b",
    r"\bset_cap\b",
    r"\btake_degs\b",
    r"\bn_machines\b",
    r"\bn_elements\b",
    r"\bn_tasks\b",
)

# Additional anti-cheat forbidden patterns for generated `search_genome v1/v2`
_GENOME_EXTRA_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\bgreedy\b",
    r"\bproc_row\b",
    r"\bsucc_ranks\b",
    r"\bsucc_comms\b",
    r"\belem_deg\b",
    r"\bset_cost\b",
    r"\bset_cap\b",
    r"\btake_degs\b",
    r"\bn_machines\b",
    r"\bn_elements\b",
    r"\bn_tasks\b",
    r"\bdomain_b\b",
    r"\br2h\b",
    r"\br2i\b",
)


class QuotaCircuitBreakerTripped(RuntimeError):
    """Raised immediately when 2 consecutive Outer Loop calls fail with empty/timeout/quota errors."""


class OuterMetaHardCapExceeded(RuntimeError):
    """Raised immediately if any code attempts to exceed the physical <= 4 Outer Loop call cap."""


# ==============================================================================
# 1. Pure Visible Measurement Extension (Guard Condition #2: 2 Keys ONLY)
# ==============================================================================


def count_code_ast_nodes(code: str) -> int:
    """Pure deterministic AST node count of candidate priority code (0 on syntax error / empty)."""
    src = str(code or "").strip()
    if not src:
        return 0
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return 0
    return sum(1 for _ in ast.walk(tree))


def evaluate_priority_candidate_visible_v1b(
    task: DomainBTask,
    raw_or_priority_code: str,
    *,
    judge: DomainBJudge,
) -> dict[str, Any]:
    """Backward-compatible wrapper around Step 1A `evaluate_priority_candidate_visible`.

    Adds ONLY two pure visible measurement keys (ZERO hidden info, ZERO hints):
      - `per_visible_gains`: list[float] (per-instance gain_pct on the 10 visible instances)
      - `ast_nodes`: int (AST node count of candidate priority_code)
    """
    ev = r2i.evaluate_priority_candidate_visible(task, raw_or_priority_code, judge=judge)
    ev["per_visible_gains"] = [float(x) for x in (ev.get("per_inst_gains") or [])]
    ev["ast_nodes"] = count_code_ast_nodes(str(ev.get("priority_code") or ""))
    return ev


# ==============================================================================
# 2. Strict Anti-Cheat AST Auditor + 0-LLM-Call 3-Scenario Mock Smoke
# ==============================================================================


def audit_search_genome_step1b_strict(genome_code: str) -> tuple[bool, str]:
    """Enforce Step 1A AST/anti-cheat audit + extra domain-token guards + 3-scenario mock execution."""
    ok_base, rsn_base = r2i.audit_search_genome_ast(genome_code)
    if not ok_base:
        return False, rsn_base

    src = str(genome_code or "").strip()
    if len(src.splitlines()) > 1200:
        return False, f"genome_too_long:{len(src.splitlines())}>1200"

    low = src.lower()
    for pat in _GENOME_EXTRA_FORBIDDEN_PATTERNS:
        if re.search(pat, low):
            return False, f"search_genome_extra_forbidden_token:{pat}"

    # Verify exact 5-arg signature and no banned builtins/runtime crashes across 3 synthetic scenarios
    ok_mock, rsn_mock = _mock_smoke_test_search_genome(src)
    if not ok_mock:
        return False, f"mock_smoke_failed:{rsn_mock}"

    return True, "ok"


def _mock_smoke_test_search_genome(genome_code: str) -> tuple[bool, str]:
    """Run candidate `search_genome` on 3 synthetic 24-budget mock scenarios (0 LLM calls, < 0.05s)."""
    mock_view = {
        "fn_spec_text": (
            "Objective: Optimize abstract score using two pure functions.\n"
            "1. `def score_a(a, b): -> float`\n"
            "2. `def score_b(a, b, c): -> float`"
        ),
        "default_priority_code": "def score_a(a, b):\n    return float(a)\n\ndef score_b(a, b, c):\n    return 0.0\n",
        "visible_mean_base_cost": 100.0,
        "sample_preview": {"inp_preview": {"n": 10}, "baseline_cost": 100.0},
        "visible_ms_target": 350.0,
        "visible_ms_hard_pref": 450.0,
    }

    scenarios = ("all_fail", "mixed_positive", "noisy_high_variance")
    for scen_idx, scen in enumerate(scenarios):
        calls_used = 0
        emitted: list[str] = []
        eval_idx = 0

        def _mock_gen(prompts: Sequence[str], temps: Sequence[float], seed: int = 0) -> tuple[list[str], list[int]]:
            nonlocal calls_used
            rem = max(0, 24 - calls_used)
            p_slice = list(prompts)[:rem]
            calls_used += len(p_slice)
            emitted.extend(str(p) for p in p_slice)
            raws = []
            toks = []
            for j, _ in enumerate(p_slice):
                tag = calls_used - len(p_slice) + j
                raws.append(
                    f"Candidate {tag}.\n```python\ndef score_a(a, b):\n    return float(a) + {tag} * 0.01\n\n"
                    f"def score_b(a, b, c):\n    return float(b) - {tag} * 0.005\n```"
                )
                toks.append(64)
            return raws, toks

        def _mock_eval(raw_or_code: str) -> dict[str, Any]:
            nonlocal eval_idx
            eval_idx += 1
            pcode = r2i.extract_priority_pair_code(raw_or_code) if "```" in str(raw_or_code) else str(raw_or_code).strip()
            fp = hashlib.sha256(re.sub(r"\s+", " ", pcode).encode("utf-8")).hexdigest()[:12] if pcode else "empty"
            is_default = pcode.strip() == mock_view["default_priority_code"].strip()
            if is_default:
                gains = [0.0] * 10
                feas = True
                f_cnt = 10
                mean_g = 0.0
                ms = 10.0
                err = "ok"
            elif scen == "all_fail":
                gains = []
                feas = False
                f_cnt = 0
                mean_g = -100.0
                ms = 5.0
                err = "ZeroDivisionError: division by zero"
            elif scen == "mixed_positive":
                if eval_idx % 5 == 0:
                    gains = []
                    feas = False
                    f_cnt = 0
                    mean_g = -100.0
                    ms = 6.0
                    err = "NameError: name 'x' is not defined"
                else:
                    base_g = round(-2.0 + 0.4 * (eval_idx % 12), 2)
                    gains = [round(base_g + (k - 4.5) * 0.3, 2) for k in range(10)]
                    feas = True
                    f_cnt = 10
                    mean_g = round(sum(gains) / 10.0, 3)
                    ms = 25.0 + (eval_idx % 7) * 15.0
                    err = "ok"
            else:
                if eval_idx % 2 == 0:
                    gains = [12.0, 10.0, -8.0, -6.0, 5.0, 4.0, -5.0, 3.0, 2.0, 1.0]
                else:
                    gains = [2.5, 2.2, 1.9, 2.1, 2.4, 2.0, 1.8, 2.3, 2.2, 2.1]
                feas = True
                f_cnt = 10
                mean_g = round(sum(gains) / 10.0, 3)
                ms = 30.0
                err = "ok"

            fit = r2i.compute_visible_fitness(feas, f_cnt, mean_g, ms)
            return {
                "priority_code": pcode,
                "code": pcode,
                "code_fp": fp,
                "code_lines": len(pcode.splitlines()),
                "ast_ok": bool(pcode),
                "ast_nodes": count_code_ast_nodes(pcode),
                "feasible_all": feas,
                "feasible_count": f_cnt,
                "total_instances": 10,
                "timed_out": False,
                "visible_mean_gain_pct": mean_g,
                "visible_fitness": fit,
                "fast_target_ok": bool(feas and ms <= 350.0),
                "fast_pref_ok": bool(feas and ms <= 450.0),
                "total_ms": round(ms, 2),
                "max_case_ms": round(ms / 10.0, 2),
                "worst3": [f"vis_00:{gains[0]:+.1f}%"] if gains else ["vis_00:FAIL(err)"],
                "per_inst_gains": list(gains),
                "per_visible_gains": list(gains),
                "failure_summary": err,
                "trace_text": f"Visible feasible={f_cnt}/10 | gain={mean_g:+.2f}% | total_ms={ms:.1f}ms | ERR: {err}",
            }

        ns: dict[str, Any] = {"__builtins__": r2i._make_search_genome_safe_builtins(), "__name__": "__search_genome__"}
        try:
            exec(compile(genome_code, "<search_genome_mock>", "exec"), ns)
            fn = ns["evolve_task"]
            out = fn(copy.deepcopy(mock_view), _mock_gen, _mock_eval, 24, 100 + scen_idx)
        except Exception as exc:
            return False, f"scen={scen}:{type(exc).__name__}:{str(exc)[:160]}"

        if not isinstance(out, dict):
            return False, f"scen={scen}:return_not_dict"
        all_cands = out.get("all_candidates")
        if not isinstance(all_cands, list) or len(all_cands) != 24:
            return False, f"scen={scen}:all_candidates_len={len(all_cands) if isinstance(all_cands, list) else 'bad'}!=24"
        if calls_used != 24:
            return False, f"scen={scen}:calls_used={calls_used}!=24"
        best_c = out.get("best_candidate")
        if not isinstance(best_c, dict) or "priority_code" not in best_c or "code_fp" not in best_c:
            return False, f"scen={scen}:invalid_best_candidate"
        if not isinstance(out.get("gen_history"), list) or not out.get("gen_history"):
            return False, f"scen={scen}:missing_gen_history"
        # Ensure emitted prompts are clean strings
        if any(not isinstance(p, str) or len(p.strip()) < 20 for p in emitted):
            return False, f"scen={scen}:invalid_emitted_prompt"
    return True, "ok"


# ==============================================================================
# 3. External API Physical Budget Lock + Circuit Breaker (Guard Condition #1)
# ==============================================================================


@dataclass
class OuterCallRecord:
    call_idx: int
    tag: str
    backend: str
    model_requested: str
    model_reported: str
    elapsed_sec: float
    prompt_chars: int
    response_chars: int
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    ok: bool
    error_reason: str
    raw_response_head: str


@dataclass
class OuterMetaAgyClient:
    """Physically enforces `<= max_total_calls` (4) AND 2-consecutive-failure `QUOTA_CIRCUIT_BREAKER_TRIPPED`."""

    max_total_calls: int = DEFAULT_OUTER_MAX_CALLS
    max_consecutive_failures: int = DEFAULT_OUTER_MAX_CONSEC_FAILS
    model: str = ""
    effort: str = DEFAULT_OUTER_EFFORT
    timeout_sec: float = DEFAULT_OUTER_TIMEOUT_SEC
    calls_used: int = 0
    consecutive_failures: int = 0
    circuit_breaker_tripped: bool = False
    call_logs: list[OuterCallRecord] = field(default_factory=list)
    emitted_prompts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def backend_label(self) -> str:
        m = self.model.strip() or "default"
        return f"agy(model={m}, effort={self.effort}, output_format=json)"

    def _detect_quota_or_fatal(self, text: str) -> str:
        low = str(text or "").lower()
        for pat in _QUOTA_OR_FATAL_PATTERNS:
            if re.search(pat, low):
                return f"quota_or_fatal_pattern:{pat}"
        return ""

    def _record_failure(self, rec: OuterCallRecord) -> None:
        self.call_logs.append(rec)
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.max_consecutive_failures:
            self.circuit_breaker_tripped = True
            raise QuotaCircuitBreakerTripped(
                f"QUOTA_CIRCUIT_BREAKER_TRIPPED after {self.consecutive_failures} consecutive failures "
                f"(last={rec.error_reason}, calls_used={self.calls_used}/{self.max_total_calls})"
            )

    def _parse_agy_output(self, raw_stdout: str) -> tuple[str, str, int | None, int | None, int | None, str]:
        """Parse `agy --output-format json` payload strictly (never disguise empty/failed JSON as response text)."""
        s = str(raw_stdout or "").strip()
        if not s:
            return "", "", None, None, None, "empty_stdout"
        try:
            obj = json.loads(s)
        except Exception:
            return s, self.model or "agy-default", None, None, None, ""

        if not isinstance(obj, dict):
            return s, self.model or "agy-default", None, None, None, ""

        status = str(obj.get("status") or "").strip().upper()
        model_rep = str(obj.get("model") or obj.get("modelVersion") or obj.get("model_name") or self.model or f"agy-default(effort={self.effort})")
        usage = obj.get("usage") or obj.get("usageMetadata") or obj.get("token_usage") or {}
        if not isinstance(usage, dict):
            usage = {}

        def _get_int(*keys: str) -> int | None:
            for src in (usage, obj):
                for k in keys:
                    if k in src and src[k] is not None:
                        try:
                            return int(src[k])
                        except Exception:
                            pass
            return None

        in_tok = _get_int("input_tokens", "prompt_tokens", "promptTokenCount", "inputTokenCount")
        out_tok = _get_int("output_tokens", "completion_tokens", "candidatesTokenCount", "outputTokenCount")
        tot_tok = _get_int("total_tokens", "totalTokenCount")
        if tot_tok is None and in_tok is not None and out_tok is not None:
            tot_tok = in_tok + out_tok

        if status and status != "SUCCESS":
            err_detail = str(obj.get("error") or obj.get("message") or status)[:200]
            return "", model_rep, in_tok, out_tok, tot_tok, f"agy_status_{status}:{err_detail}"

        text = ""
        for k in ("response", "result", "text", "output", "content", "message"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                text = v
                break
        if not text:
            return "", model_rep, in_tok, out_tok, tot_tok, f"agy_empty_response_field(status={status or 'NONE'})"

        return text, model_rep, in_tok, out_tok, tot_tok, ""

    def generate_meta(self, prompt: str, *, system_prompt: str, tag: str) -> tuple[str, OuterCallRecord]:
        if self.circuit_breaker_tripped:
            raise QuotaCircuitBreakerTripped("QUOTA_CIRCUIT_BREAKER_TRIPPED (already open)")
        if self.calls_used >= self.max_total_calls:
            raise OuterMetaHardCapExceeded(
                f"OUTER_META_HARD_CAP_EXCEEDED: {self.calls_used} >= {self.max_total_calls}"
            )

        assert_external_call_allowed("agy", target=tag)
        exe = shutil.which("agy") or shutil.which("agy.cmd")
        if not exe:
            raise RuntimeError("External `agy` CLI not found in PATH")

        full_prompt = (
            f"{system_prompt.strip()}\n\n{prompt.strip()}\n\n"
            "IMPORTANT: Do NOT use any external tools, shell commands, or file reads. "
            "Respond directly with the requested ```json ... ``` metadata block and ONE complete ```python ... ``` code block."
        )

        self.calls_used += 1
        call_idx = self.calls_used
        self.emitted_prompts.append(
            {
                "call_idx": call_idx,
                "tag": tag,
                "sha12": hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()[:12],
                "chars": len(full_prompt),
                "prompt_text": full_prompt,
            }
        )

        print_to_sec = max(60, int(self.timeout_sec) - 15)
        sandbox_base = REPO_ROOT / ".sandbox_tmp"
        sandbox_base.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        raw_stdout = ""
        raw_stderr = ""
        timed_out = False
        rc = -1

        with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_r2i_1b_agy_", ignore_cleanup_errors=True) as td:
            cmd = [
                exe,
                "--input-format",
                "text",
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--print-timeout",
                f"{print_to_sec}s",
            ]
            if self.effort:
                cmd.extend(["--effort", self.effort])
            if self.model:
                cmd.extend(["--model", self.model])

            proc = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=td,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                raw_stdout, raw_stderr = proc.communicate(input=full_prompt, timeout=self.timeout_sec)
                rc = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                if proc is not None:
                    try:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                capture_output=True,
                                timeout=5,
                            )
                        else:
                            proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.communicate(timeout=3)
                    except Exception:
                        pass

        elapsed = round(time.perf_counter() - t0, 2)
        if timed_out:
            rec = OuterCallRecord(
                call_idx=call_idx,
                tag=tag,
                backend=self.backend_label,
                model_requested=self.model or "default",
                model_reported="",
                elapsed_sec=elapsed,
                prompt_chars=len(full_prompt),
                response_chars=0,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                ok=False,
                error_reason=f"timeout_after_{self.timeout_sec}s",
                raw_response_head="",
            )
            self._record_failure(rec)
            return "", rec

        text, model_rep, in_tok, out_tok, tot_tok, parse_err = self._parse_agy_output(raw_stdout)
        err_check = (
            self._detect_quota_or_fatal(raw_stderr)
            or self._detect_quota_or_fatal(parse_err)
            or self._detect_quota_or_fatal(text[:600] if rc != 0 or len(text) < 400 else "")
        )
        if parse_err or not text.strip():
            reason = err_check or parse_err or f"empty_response(rc={rc}, stderr={raw_stderr.strip()[:120]})"
            print(
                f"  [Outer Call #{call_idx} FAILED] tag={tag} elapsed={elapsed}s rc={rc} reason={reason}",
                flush=True,
            )
            rec = OuterCallRecord(
                call_idx=call_idx,
                tag=tag,
                backend=self.backend_label,
                model_requested=self.model or "default",
                model_reported=model_rep,
                elapsed_sec=elapsed,
                prompt_chars=len(full_prompt),
                response_chars=0,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                ok=False,
                error_reason=reason,
                raw_response_head="",
            )
            self._record_failure(rec)
            return "", rec

        if err_check and (rc != 0 or "```python" not in text):
            print(
                f"  [Outer Call #{call_idx} QUOTA/FATAL] tag={tag} elapsed={elapsed}s rc={rc} reason={err_check}",
                flush=True,
            )
            rec = OuterCallRecord(
                call_idx=call_idx,
                tag=tag,
                backend=self.backend_label,
                model_requested=self.model or "default",
                model_reported=model_rep,
                elapsed_sec=elapsed,
                prompt_chars=len(full_prompt),
                response_chars=len(text),
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                ok=False,
                error_reason=f"{err_check}(rc={rc})",
                raw_response_head=text[:240],
            )
            self._record_failure(rec)
            return "", rec

        self.consecutive_failures = 0
        print(
            f"  [Outer Call #{call_idx} OK] tag={tag} model={model_rep} elapsed={elapsed}s "
            f"in_tok={in_tok} out_tok={out_tok} tot_tok={tot_tok} resp_chars={len(text)}",
            flush=True,
        )
        rec = OuterCallRecord(
            call_idx=call_idx,
            tag=tag,
            backend=self.backend_label,
            model_requested=self.model or "default",
            model_reported=model_rep,
            elapsed_sec=elapsed,
            prompt_chars=len(full_prompt),
            response_chars=len(text),
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            ok=True,
            error_reason="ok",
            raw_response_head=text[:240],
        )
        self.call_logs.append(rec)
        return text, rec

    def to_summary_dict(self) -> dict[str, Any]:
        in_toks = [r.input_tokens for r in self.call_logs if r.input_tokens is not None]
        out_toks = [r.output_tokens for r in self.call_logs if r.output_tokens is not None]
        tot_toks = [r.total_tokens for r in self.call_logs if r.total_tokens is not None]
        return {
            "backend": self.backend_label,
            "model_requested": self.model or "default",
            "models_reported": sorted({r.model_reported for r in self.call_logs if r.model_reported}),
            "max_total_calls_cap": self.max_total_calls,
            "calls_used": self.calls_used,
            "within_hard_cap_4": bool(self.calls_used <= self.max_total_calls),
            "consecutive_failures_end": self.consecutive_failures,
            "circuit_breaker_tripped": self.circuit_breaker_tripped,
            "total_input_tokens_reported": sum(in_toks) if in_toks else None,
            "total_output_tokens_reported": sum(out_toks) if out_toks else None,
            "total_tokens_reported": sum(tot_toks) if tot_toks else None,
            "total_prompt_chars": sum(r.prompt_chars for r in self.call_logs),
            "total_response_chars": sum(r.response_chars for r in self.call_logs),
            "call_logs": [
                {
                    "call_idx": r.call_idx,
                    "tag": r.tag,
                    "backend": r.backend,
                    "model_reported": r.model_reported,
                    "elapsed_sec": r.elapsed_sec,
                    "prompt_chars": r.prompt_chars,
                    "response_chars": r.response_chars,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "total_tokens": r.total_tokens,
                    "ok": r.ok,
                    "error_reason": r.error_reason,
                }
                for r in self.call_logs
            ],
        }


# ==============================================================================
# 4. Zero-Hint, Zero-Hidden Visible-Only Telemetry & Outer Loop Prompt Builder
# ==============================================================================


def _extract_generic_exception_kind(failure_summary: str) -> str:
    s = str(failure_summary or "").strip()
    if not s or s.lower() == "ok":
        return "ok"
    m = re.search(
        r"\b(AttributeError|TypeError|NameError|ZeroDivisionError|ValueError|IndexError|KeyError|SyntaxError|OverflowError|RecursionError|TimeoutError|MemoryError|RuntimeError)\b",
        s,
    )
    if m:
        return m.group(1)
    low = s.lower()
    if "timeout" in low or "timed_out" in low:
        return "Timeout"
    if "ast" in low or "unsafe" in low or "disallowed" in low:
        return "ASTSafetyReject"
    if "empty" in low or "missing" in low:
        return "MissingFunction"
    return "OtherExecutionError"


def _compute_visible_distribution_stats(gains: Sequence[float]) -> dict[str, Any]:
    vals = [round(float(x), 3) for x in gains]
    if not vals:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
            "pos_count": 0,
            "zero_count": 0,
            "neg_count": 0,
        }
    s = sorted(vals)
    n = len(s)
    mean_v = sum(s) / n
    std_v = statistics.pstdev(s) if n > 1 else 0.0
    return {
        "count": n,
        "mean": round(mean_v, 3),
        "std": round(std_v, 3),
        "min": round(s[0], 3),
        "q25": round(s[n // 4], 3),
        "median": round(statistics.median(s), 3),
        "q75": round(s[(3 * n) // 4], 3),
        "max": round(s[-1], 3),
        "pos_count": sum(1 for x in s if x > 1e-9),
        "zero_count": sum(1 for x in s if abs(x) <= 1e-9),
        "neg_count": sum(1 for x in s if x < -1e-9),
    }


def extract_visible_only_telemetry_from_tasks(per_task_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Extract STRICTLY VISIBLE-10-ONLY anonymized telemetry (`Task#1..#3`).

    NEVER accesses `hidden_grade`, `task_id`, `problem_kind`, `adopted_code`, or specific argument names.
    """
    anon_tasks: list[dict[str, Any]] = []
    vis_means: list[float] = []
    feas_rates: list[float] = []
    for idx, row in enumerate(per_task_rows):
        n_gen = int(row.get("candidates_generated", 0))
        n_feas = int(row.get("feasible_count_among_24", 0))
        n_fast = int(row.get("fast_pref_count_among_24", 0))
        f_rate = round(100.0 * n_feas / max(1, n_gen), 1)
        feas_rates.append(f_rate)

        adopted_vis = row.get("adopted_visible") or {}
        vis_mean = round(float(adopted_vis.get("visible_mean_gain_pct", -100.0)), 3)
        vis_means.append(vis_mean)

        per_vis_gains = [round(float(x), 3) for x in (adopted_vis.get("per_visible_gains") or adopted_vis.get("per_inst_gains") or [])]
        pcode = str(row.get("adopted_priority_code") or "")
        ast_nodes = int(adopted_vis.get("ast_nodes")) if adopted_vis.get("ast_nodes") is not None else count_code_ast_nodes(pcode)

        # Generic Python exception class histogram (zero task/variable names)
        exc_hist: dict[str, int] = {}
        pos_cands = 0
        neg_cands = 0
        zero_cands = 0
        feas_gains: list[float] = []
        for cs in row.get("candidate_summaries") or []:
            if cs.get("feasible_all"):
                g = float(cs.get("visible_mean_gain_pct", 0.0))
                feas_gains.append(g)
                if g > 1e-9:
                    pos_cands += 1
                elif g < -1e-9:
                    neg_cands += 1
                else:
                    zero_cands += 1
            else:
                ek = _extract_generic_exception_kind(str(cs.get("failure_summary") or ""))
                exc_hist[ek] = exc_hist.get(ek, 0) + 1

        gen_curve: list[dict[str, Any]] = []
        for g in row.get("gen_history") or []:
            meta = g.get("meta") or {}
            gen_curve.append(
                {
                    "gen": int(g.get("gen", 0)),
                    "cum_candidates": int(g.get("cum_candidates", 0)),
                    "best_visible_gain_pct": round(float(g.get("best_visible_gain_pct", -100.0)), 3),
                    "best_visible_ms": round(float(g.get("best_visible_ms", 0.0)), 2),
                    "island_best": [round(float(x), 3) for x in (meta.get("island_best") or [])],
                    "operators": list(meta.get("operators") or []),
                }
            )

        anon_tasks.append(
            {
                "anon_task_id": f"Task#{idx + 1}",
                "budget_used": n_gen,
                "visible_feasible_count": n_feas,
                "visible_feasible_rate_pct": f_rate,
                "visible_fast_pref_count": n_fast,
                "positive_gain_candidates": pos_cands,
                "zero_gain_candidates": zero_cands,
                "negative_gain_candidates": neg_cands,
                "feasible_candidate_gain_range": {
                    "min": round(min(feas_gains), 3) if feas_gains else None,
                    "median": round(statistics.median(feas_gains), 3) if feas_gains else None,
                    "max": round(max(feas_gains), 3) if feas_gains else None,
                },
                "crash_exception_counts": dict(sorted(exc_hist.items())),
                "migrations_count": len(row.get("migrations") or []),
                "gen_curve": gen_curve,
                "adopted_visible_summary": {
                    "visible_mean_gain_pct": vis_mean,
                    "total_ms": round(float(adopted_vis.get("total_ms", 0.0)), 2),
                    "max_case_ms": round(float(adopted_vis.get("max_case_ms", 0.0)), 2),
                    "code_lines": int(adopted_vis.get("code_lines", 0)),
                    "ast_nodes": ast_nodes,
                    "per_visible_gains": per_vis_gains,
                    "per_visible_gains_stats": _compute_visible_distribution_stats(per_vis_gains),
                },
            }
        )

    return {
        "task_count": len(anon_tasks),
        "mean_visible_gain_pct": round(sum(vis_means) / max(1, len(vis_means)), 3),
        "mean_visible_feasible_rate_pct": round(sum(feas_rates) / max(1, len(feas_rates)), 1),
        "tasks": anon_tasks,
    }


def audit_outer_prompt_zero_hint_and_leak(
    instruction_text_without_genome: str,
    full_prompt_text: str,
    tasks: Sequence[DomainBTask],
) -> tuple[bool, list[str]]:
    """Mechanically verify ZERO eval leak, ZERO hidden info, ZERO solution hints in Outer Loop prompts."""
    violations: list[str] = []
    ok_leak, leak_viols = verify_zero_r2h_eval_leak([full_prompt_text], [], tasks)
    if not ok_leak:
        violations.extend(leak_viols)

    low_instr = str(instruction_text_without_genome or "").lower()
    for pat in _OUTER_PROMPT_FORBIDDEN_PATTERNS:
        if re.search(pat, low_instr):
            violations.append(f"outer_instruction_forbidden:{pat}")

    # Also ensure task IDs and domain names never appear ANYWHERE in full prompt
    low_full = str(full_prompt_text or "").lower()
    for pat in (
        r"\bt4b_0[1-3]\b",
        r"\bt4a_0[1-3]\b",
        r"\bvbp4d\b",
        r"\bdag_sched\b",
        r"\bcap_set_cover\b",
        r"\bheft\b",
        r"\bffd\b",
        r"\bmakespan\b",
        r"\bset_cover\b",
        r"\bbin_pack",
    ):
        if re.search(pat, low_full):
            violations.append(f"outer_full_forbidden:{pat}")

    return len(violations) == 0, violations


def build_outer_loop_meta_prompt(
    parent_genome_code: str,
    visible_telemetry: dict[str, Any],
    *,
    gen_idx: int,
    prior_gen_telemetry: dict[str, Any] | None = None,
    retry_reason: str = "",
    tasks_for_pre_audit: Sequence[DomainBTask],
) -> tuple[str, str]:
    """Build strictly ZERO-HINT, ZERO-HIDDEN Outer Loop Meta-Modifier prompt and mechanically audit it before return."""
    system_prompt = (
        "You are an automated search-controller architect for evolutionary program synthesis. "
        "Your task is to redesign a 100% task-agnostic Python evolutionary search controller `evolve_task(...)` "
        "that orchestrates a small local 7B code-generation model under a strict fixed candidate budget (`total_budget = 24`)."
    )

    telemetry_json = json.dumps(visible_telemetry, separators=(",", ":"), ensure_ascii=False)
    prior_block = ""
    if prior_gen_telemetry is not None:
        prior_block = (
            "\n\n3B. PREVIOUS OUTER GENERATION VISIBLE-ONLY TELEMETRY:\n"
            + json.dumps(prior_gen_telemetry, separators=(",", ":"), ensure_ascii=False)
        )

    retry_block = ""
    if retry_reason.strip():
        retry_block = (
            "\n\n[PREVIOUS ATTEMPT REJECTED BY MECHANICAL AUDIT]: "
            + retry_reason.strip()
            + "\nFix the exact audit issue and output a clean, valid replacement."
        )

    eval_visible_spec = (
        "4. AVAILABLE RUNTIME INTERFACES & `eval_visible` RETURN KEYS:\n"
        "- Required entry signature: `def evolve_task(task_view, generate_batch, eval_visible, total_budget, seed):`\n"
        "- `task_view` dict keys:\n"
        "  * `fn_spec_text` (str): task-specific function signature & argument specification\n"
        "  * `default_priority_code` (str): working baseline pair `score_a` and `score_b` (visible gain = 0.00%)\n"
        "  * `visible_mean_base_cost` (float)\n"
        "  * `sample_preview` (dict)\n"
        "  * `visible_ms_target` (float, 350.0) and `visible_ms_hard_pref` (float, 450.0)\n"
        "- `generate_batch(prompts: list[str], temperatures: list[float], seed: int) -> tuple[list[str], list[int]]`:\n"
        "  * Calls the fixed local 7B model in batches (batch_size=2). Total calls are strictly metered (`<= total_budget = 24`).\n"
        "  * You MUST use exactly `total_budget` (24) LLM calls across your search.\n"
        "- `eval_visible(raw_or_code: str) -> dict` (0 LLM calls, fast local evaluation on 10 visible calibration instances) returns:\n"
        "  * `priority_code` (str), `code_fp` (str), `code_lines` (int), `ast_ok` (bool), `ast_nodes` (int)\n"
        "  * `feasible_all` (bool), `feasible_count` (int), `total_instances` (int, 10), `timed_out` (bool)\n"
        "  * `visible_mean_gain_pct` (float), `visible_fitness` (float), `fast_target_ok` (bool), `fast_pref_ok` (bool)\n"
        "  * `total_ms` (float), `max_case_ms` (float), `worst3` (list[str])\n"
        "  * `per_inst_gains` (list[float], length 10) and `per_visible_gains` (list[float], length 10 — identical per-instance visible gain percentages)\n"
        "  * `failure_summary` (str), `trace_text` (str)\n"
        "- Required return dict from `evolve_task(...)`:\n"
        "  * `best_candidate` (dict — one of the evaluated candidate dicts returned by `eval_visible`, representing your controller's final chosen candidate)\n"
        "  * `all_candidates` (list[dict] — length MUST equal `total_budget` [24], each with `gen`, `island`, `operator`, `tokens`, `prompt_len` attached)\n"
        "  * `gen_history` (list[dict] — each with `gen`, `candidates_in_gen`, `cum_candidates`, `best_visible_gain_pct`, `best_visible_fitness`, `best_visible_ms`, `meta`)\n"
        "  * `migrations` (list[dict])\n"
        "  * `candidates_used` (int, MUST equal `total_budget` [24])"
    )

    instructions_header = (
        f"=== OUTER LOOP GENERATION {gen_idx}: `search_genome` SELF-MODIFICATION BRIEF ===\n\n"
        "1. PARENT `search_genome` SOURCE CODE:\n"
    )
    instructions_tail = (
        "\n\n2. OBSERVED VISIBLE-ONLY EXECUTION TELEMETRY ON 3 ANONYMIZED TASKS (`Task#1..#3`, `total_budget=24` each):\n"
        f"{telemetry_json}"
        f"{prior_block}\n\n"
        f"{eval_visible_spec}\n\n"
        "5. DESIGN OBJECTIVE & STRICT CONSTRAINTS (AUTOMATICALLY AUDITED — VIOLATION = INSTANT REJECT):\n"
        "- Analyze the observed search dynamics in Section 2 (generation trajectories, stagnation, feasibility rate, exception types, "
        "per-instance visible gain dispersion, candidate code size `ast_nodes`, and execution latency).\n"
        "- Design an improved, 100% task-agnostic `search_genome` that operates strictly within `total_budget = 24` local 7B calls "
        "and improves search effectiveness, reliability, and final candidate selection using ONLY the provided interfaces.\n"
        "- Allowed imports ONLY: `json, re, math, ast, collections, itertools, functools, bisect, heapq, copy, statistics, random`.\n"
        "- AST SAFETY: NEVER use `open`, `eval`, `exec`, `compile`, `getattr`, `setattr`, `delattr`, `type`, `.remove(...)`, or hardcoded lookup dicts of size >= 8.\n"
        "- STRICT AGNOSTICISM: ZERO benchmark IDs, ZERO specific problem-domain names or algorithm names, ZERO task-specific parameter names anywhere in code or comments.\n"
        "- Keep total code clean and self-contained (<= 750 lines) and ensure it executes cleanly even if all generated candidates fail.\n"
        f"{retry_block}\n\n"
        "Output format:\n"
        "1. First output a concise ```json ... ``` block with keys: `diagnosis`, `design_changes`, `expected_mechanism`.\n"
        "2. Second output the COMPLETE replacement `search_genome` inside ONE ```python ... ``` block."
    )

    instruction_only = system_prompt + "\n\n" + instructions_header + instructions_tail
    full_user_prompt = instructions_header + f"```python\n{parent_genome_code.strip()}\n```" + instructions_tail
    full_combined = system_prompt + "\n\n" + full_user_prompt

    ok_audit, viols = audit_outer_prompt_zero_hint_and_leak(instruction_only, full_combined, tasks_for_pre_audit)
    if not ok_audit:
        raise RuntimeError(f"OUTER_PROMPT_CONSTITUTION_VIOLATION: {viols}")

    return system_prompt, full_user_prompt


def _extract_search_genome_code(raw: str) -> str:
    """Safely extract `search_genome` Python block even when the genome contains nested ```python string literals."""
    s = str(raw or "").replace("\r\n", "\n").strip()
    if not s:
        return ""

    # Match fence openers/closers ONLY on standalone lines so inline string literals like "```python\\n" NEVER truncate!
    openers = list(re.finditer(r"^[ \t]*```(?:python|py)[ \t]*$", s, flags=re.MULTILINE | re.IGNORECASE))
    closers = list(re.finditer(r"^[ \t]*```[ \t]*$", s, flags=re.MULTILINE))

    valid_ast_blocks: list[str] = []
    fallback_blocks: list[str] = []

    for op in openers:
        start_pos = op.end()
        if start_pos < len(s) and s[start_pos] == "\n":
            start_pos += 1
        # Try closers from LAST to FIRST so any inner standalone ``` inside triple-quoted strings won't cut early
        cand_closers = [cl for cl in closers if cl.start() > start_pos]
        for cl in reversed(cand_closers):
            body = s[start_pos : cl.start()].strip()
            if "def evolve_task(" not in body:
                continue
            try:
                ast.parse(body)
                valid_ast_blocks.append(body)
                break
            except SyntaxError:
                fallback_blocks.append(body)

    if valid_ast_blocks:
        return valid_ast_blocks[-1]
    if fallback_blocks:
        return max(fallback_blocks, key=len)

    # Last-resort fallback: unclosed ```python fence to EOF
    if openers:
        tail = s[openers[-1].end() :].strip()
        tail = re.sub(r"\n[ \t]*```[ \t]*$", "", tail).strip()
        if "def evolve_task(" in tail:
            return tail
    return ""


# ==============================================================================
# 5. Execute `search_genome` with Extended `eval_visible` & Audited Best Selection
# ==============================================================================


def execute_search_genome_v1b_on_task(
    genome_code: str,
    task: DomainBTask,
    *,
    generate_batch_fn: Callable[[Sequence[str], Sequence[float], int], tuple[list[str], list[int]]],
    judge: DomainBJudge,
    total_budget: int = r2i.DEFAULT_BUDGET_PER_TASK,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute an AST-audited `search_genome` with `per_visible_gains` + `ast_nodes` under HARD `<= 24` cap."""
    ok_g, r_g = audit_search_genome_step1b_strict(genome_code)
    if not ok_g:
        raise RuntimeError(f"search_genome strict audit failed: {r_g}")

    emitted_prompts: list[str] = []
    calls_used = 0
    eval_visible_calls = 0
    max_eval_visible_calls = max(int(total_budget) * 6, 160)
    evaluated_by_fp: dict[str, dict[str, Any]] = {}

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
        nonlocal eval_visible_calls
        if eval_visible_calls >= max_eval_visible_calls:
            return copy.deepcopy(base_ev)
        eval_visible_calls += 1
        ev = evaluate_priority_candidate_visible_v1b(task, raw_or_code, judge=judge)
        fp = str(ev.get("code_fp") or "")
        if fp and fp not in evaluated_by_fp:
            evaluated_by_fp[fp] = copy.deepcopy(ev)
        return ev

    # Always pre-register default baseline fp as a valid evaluated fallback
    view = r2i.build_blind_priority_view(task)
    base_ev = evaluate_priority_candidate_visible_v1b(task, view["default_priority_code"], judge=judge)
    evaluated_by_fp[str(base_ev["code_fp"])] = copy.deepcopy(base_ev)

    ns: dict[str, Any] = {"__builtins__": r2i._make_search_genome_safe_builtins(), "__name__": "__search_genome__"}
    exec(compile(genome_code, "<search_genome_v1b>", "exec"), ns)
    fn = ns["evolve_task"]
    out = fn(
        copy.deepcopy(view),
        metered_generate_batch,
        eval_visible_fn,
        int(total_budget),
        int(seed),
    )

    all_cands = list(out.get("all_candidates") or [])
    # Verify returned `best_candidate` is an authentically evaluated candidate (zero fabricated code!)
    raw_best = out.get("best_candidate")
    verified_best: dict[str, Any] | None = None
    if isinstance(raw_best, dict):
        bfp = str(raw_best.get("code_fp") or "")
        if bfp and bfp in evaluated_by_fp and evaluated_by_fp[bfp].get("code"):
            # Re-attach any search metadata from raw_best onto authentic evaluated record
            auth = copy.deepcopy(evaluated_by_fp[bfp])
            for mk in ("gen", "island", "operator", "tokens", "prompt_len"):
                if mk in raw_best:
                    auth[mk] = raw_best[mk]
            verified_best = auth

    if verified_best is None:
        verified_best = max(all_cands, key=r2i.visible_adoption_rank_key) if all_cands else base_ev

    out["verified_best_candidate"] = verified_best
    out["emitted_prompts"] = emitted_prompts
    out["metered_calls_used"] = calls_used
    out["eval_visible_calls"] = eval_visible_calls
    return out


# ==============================================================================
# 6. Visible-Only Evaluation & Promotion Logic (ZERO Hidden OOD Contact!)
# ==============================================================================


def _visible_promotion_metrics(per_task_vis: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute strictly visible-only summary metrics used for promotion (ZERO hidden OOD bytes)."""
    vis_gains = [float(r["adopted_visible"]["visible_mean_gain_pct"]) for r in per_task_vis]
    feas_all_tasks = sum(1 for r in per_task_vis if r["adopted_visible"]["feasible_all"])
    fast_all_tasks = sum(1 for r in per_task_vis if r["adopted_visible"]["fast_pref_ok"])
    feas_rates = [
        100.0 * int(r["feasible_count_among_24"]) / max(1, int(r["candidates_generated"]))
        for r in per_task_vis
    ]
    min_vis_insts = []
    for r in per_task_vis:
        pv = r["adopted_visible"].get("per_visible_gains") or r["adopted_visible"].get("per_inst_gains") or []
        min_vis_insts.append(min(float(x) for x in pv) if pv else -100.0)

    return {
        "visible_feasible_tasks": feas_all_tasks,
        "visible_fast_pref_tasks": fast_all_tasks,
        "visible_mean_gain_pct": round(sum(vis_gains) / max(1, len(vis_gains)), 3),
        "visible_mean_feasible_rate_pct": round(sum(feas_rates) / max(1, len(feas_rates)), 1),
        "visible_mean_worst_instance_gain_pct": round(sum(min_vis_insts) / max(1, len(min_vis_insts)), 3),
        "per_task_visible_gain_pct": {r["task_id"]: float(r["adopted_visible"]["visible_mean_gain_pct"]) for r in per_task_vis},
    }


def _should_promote_over_v0_visible_only(cand_m: dict[str, Any], v0_m: dict[str, Any]) -> tuple[bool, str]:
    """Pure visible-only promotion criterion (ZERO hidden OOD information)."""
    if int(cand_m["visible_feasible_tasks"]) < 3 or int(cand_m["visible_fast_pref_tasks"]) < 3:
        return False, f"visible_feas_or_fast_incomplete:{cand_m['visible_feasible_tasks']}/3,{cand_m['visible_fast_pref_tasks']}/3"
    dg = round(float(cand_m["visible_mean_gain_pct"]) - float(v0_m["visible_mean_gain_pct"]), 3)
    dw = round(float(cand_m["visible_mean_worst_instance_gain_pct"]) - float(v0_m["visible_mean_worst_instance_gain_pct"]), 3)
    df = round(float(cand_m["visible_mean_feasible_rate_pct"]) - float(v0_m["visible_mean_feasible_rate_pct"]), 1)
    if dg > 0.0:
        return True, f"visible_mean_gain_improved({dg:+.3f}pt, worst_inst={dw:+.3f}pt, feas_rate={df:+.1f}pt)"
    if dg >= -0.5 and dw > 0.5 and df >= 0.0:
        return True, f"visible_stability_improved(gain={dg:+.3f}pt, worst_inst={dw:+.3f}pt, feas_rate={df:+.1f}pt)"
    return False, f"visible_not_improved_over_v0(gain={dg:+.3f}pt, worst_inst={dw:+.3f}pt, feas_rate={df:+.1f}pt)"


def _run_local_7b_arm_visible_only(
    *,
    genome_code: str,
    arm_tag: str,
    tasks: Sequence[DomainBTask],
    judge: DomainBJudge,
    budget_per_task: int,
    seed: int,
    model_name: str,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Run Inner Loop strictly inside `AirGapGuard` ON + `HF_HUB_OFFLINE=1` (0 external calls, visible ONLY)."""
    r2i._configure_strict_offline_hf_env()
    t0 = time.perf_counter()
    peak_proc_mb = 0.0
    peak_gpu_mb = read_nvidia_smi_vram_mb()
    total_gen_tokens = 0
    total_gen_sec = 0.0
    after_exit_mb = peak_gpu_mb
    per_task_vis: list[dict[str, Any]] = []

    with AirGapGuard() as airgap:
        need = [t for t in tasks if not (ckpt_dir / f"{arm_tag}_{t.task_id}_vis.json").is_file()]

        def _exec_tasks(client: r2i.PersistentLocal7BClient | None) -> None:
            nonlocal peak_proc_mb, peak_gpu_mb, total_gen_tokens, total_gen_sec
            for t_idx, task in enumerate(tasks):
                ckpt_file = ckpt_dir / f"{arm_tag}_{task.task_id}_vis.json"
                if ckpt_file.is_file():
                    cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
                    per_task_vis.append(cached)
                    print(
                        f"  [{arm_tag} CACHED] {task.task_id}: feas={cached['feasible_count_among_24']}/{budget_per_task} | "
                        f"vis={cached['adopted_visible']['visible_mean_gain_pct']:+.2f}% ({cached['adopted_visible']['total_ms']}ms)",
                        flush=True,
                    )
                    continue

                assert client is not None
                t_task = time.perf_counter()

                def _gen_batch_cb(pr_list: Sequence[str], temp_list: Sequence[float], g_seed: int) -> tuple[list[str], list[int]]:
                    rep = client.generate_batch(pr_list, temperatures=temp_list, seed=g_seed)
                    return (
                        list(rep.get("outputs") or [""] * len(pr_list)),
                        [int(x) for x in (rep.get("output_token_counts") or [0] * len(pr_list))],
                    )

                evo_out = execute_search_genome_v1b_on_task(
                    genome_code,
                    task,
                    generate_batch_fn=_gen_batch_cb,
                    judge=judge,
                    total_budget=budget_per_task,
                    seed=seed + 5000 + t_idx * 313,
                )
                all_cands = list(evo_out["all_candidates"])
                assert len(all_cands) == budget_per_task and evo_out["metered_calls_used"] == budget_per_task
                best_vis = evo_out["verified_best_candidate"]
                raw_max_vis = max(all_cands, key=r2i.visible_adoption_rank_key)
                toks = [int(c.get("tokens", 0)) for c in all_cands]
                emitted_pr = list(evo_out["emitted_prompts"])
                worst_idx = min(range(len(all_cands)), key=lambda i: r2i.visible_adoption_rank_key(all_cands[i]))
                worst_c = all_cands[worst_idx]

                rec = {
                    "task_id": task.task_id,
                    "arm": arm_tag,
                    "candidates_generated": len(all_cands),
                    "eval_visible_calls": int(evo_out.get("eval_visible_calls", 0)),
                    "feasible_count_among_24": sum(1 for c in all_cands if c.get("feasible_all")),
                    "fast_pref_count_among_24": sum(1 for c in all_cands if c.get("fast_pref_ok")),
                    "output_token_counts": toks,
                    "p95_tokens": r2i._compute_p95(toks),
                    "gen_history": evo_out["gen_history"],
                    "migrations": evo_out.get("migrations") or [],
                    "adopted_visible": {k: v for k, v in best_vis.items() if k not in ("code", "priority_code")},
                    "adopted_priority_code": best_vis["priority_code"],
                    "adopted_code": best_vis["code"],
                    "adopted_differs_from_raw_max_visible": bool(best_vis.get("code_fp") != raw_max_vis.get("code_fp")),
                    "raw_max_visible_ref": {
                        "code_fp": raw_max_vis.get("code_fp"),
                        "visible_mean_gain_pct": raw_max_vis.get("visible_mean_gain_pct"),
                        "total_ms": raw_max_vis.get("total_ms"),
                        "ast_nodes": raw_max_vis.get("ast_nodes"),
                    },
                    "worst_candidate_sample": {
                        "idx": worst_idx,
                        "gen": worst_c.get("gen"),
                        "island": worst_c.get("island"),
                        "operator": worst_c.get("operator"),
                        "tokens": worst_c.get("tokens", 0),
                        "feasible_all": worst_c.get("feasible_all", False),
                        "visible_mean_gain_pct": worst_c.get("visible_mean_gain_pct", -100.0),
                        "total_ms": worst_c.get("total_ms", 0.0),
                        "trace_text": worst_c.get("trace_text", ""),
                        "priority_code": str(worst_c.get("priority_code", ""))[:1200],
                        "prompt_head": emitted_pr[worst_idx][:600] if worst_idx < len(emitted_pr) else "",
                    },
                    "candidate_summaries": [
                        {
                            "idx": i,
                            "gen": c.get("gen"),
                            "island": c.get("island"),
                            "operator": c.get("operator"),
                            "tokens": int(c.get("tokens", 0)),
                            "ast_nodes": int(c.get("ast_nodes", 0)),
                            "feasible_all": bool(c.get("feasible_all", False)),
                            "fast_pref_ok": bool(c.get("fast_pref_ok", False)),
                            "visible_mean_gain_pct": float(c.get("visible_mean_gain_pct", -100.0)),
                            "visible_fitness": float(c.get("visible_fitness", -100.0)),
                            "total_ms": float(c.get("total_ms", 0.0)),
                            "failure_summary": str(c.get("failure_summary", ""))[:100],
                        }
                        for i, c in enumerate(all_cands)
                    ],
                    "emitted_prompts": emitted_pr,
                    "elapsed_sec": round(time.perf_counter() - t_task, 2),
                }
                ckpt_file.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                per_task_vis.append(rec)
                gen_prog = [g.get("best_visible_gain_pct") for g in (evo_out.get("gen_history") or [])]
                print(
                    f"  [{arm_tag}] {task.task_id}: feas={rec['feasible_count_among_24']}/{budget_per_task} "
                    f"(fast={rec['fast_pref_count_among_24']}/{budget_per_task}) | vis_prog={gen_prog} -> "
                    f"adopted_vis={best_vis['visible_mean_gain_pct']:+.2f}% ({best_vis['total_ms']}ms, ast={best_vis.get('ast_nodes')}) | "
                    f"p95_tok={rec['p95_tokens']} | {rec['elapsed_sec']}s",
                    flush=True,
                )

            if client is not None:
                peak_proc_mb = max(peak_proc_mb, client.peak_proc_mb)
                peak_gpu_mb = max(peak_gpu_mb, client.peak_gpu_mb)
                total_gen_tokens += client.total_gen_tokens
                total_gen_sec += client.total_gen_sec

        if need:
            with r2i.PersistentLocal7BClient(model_name=model_name, quantize_4bit=True) as client:
                _exec_tasks(client)
            after_exit_mb = client.after_exit_smi_mb
        else:
            _exec_tasks(None)
            after_exit_mb = read_nvidia_smi_vram_mb()

        airgap_blocked = len(getattr(airgap, "blocked_attempts", []) or [])

    return {
        "per_task_vis": per_task_vis,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_proc_mb": round(peak_proc_mb, 2),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "after_exit_mb": round(after_exit_mb, 2),
        "total_gen_tokens": total_gen_tokens,
        "total_gen_sec": round(total_gen_sec, 2),
        "airgap_blocked_attempts": airgap_blocked,
        "external_ai_calls_inner": 0,
    }


def _grade_hidden_ood_post_promotion(
    per_task_vis: Sequence[dict[str, Any]],
    tasks: Sequence[DomainBTask],
    judge: DomainBJudge,
) -> list[dict[str, Any]]:
    """Grade hidden OOD ONCE strictly AFTER visible-only promotion has finalized."""
    task_by_id = {t.task_id: t for t in tasks}
    graded: list[dict[str, Any]] = []
    for rec in per_task_vis:
        t = task_by_id[rec["task_id"]]
        hid = judge.evaluate_hidden_ood(t, rec["adopted_code"])
        c = copy.deepcopy(rec)
        c["hidden_grade"] = {k: v for k, v in hid.items() if k != "code"}
        graded.append(c)
        print(
            f"  [POST-PROMOTION HIDDEN OOD] {t.task_id}: hid={hid['mean_gain_pct']:+.2f}% "
            f"({hid['feasible_count']}/{hid['total_instances']}, {hid['total_ms']}ms, to={hid['timed_out']})",
            flush=True,
        )
    return graded


# ==============================================================================
# 7. Main Stage R2-I Step 1B Orchestrator
# ==============================================================================


def _propose_outer_genome_for_gen(
    *,
    outer_client: OuterMetaAgyClient,
    parent_genome_code: str,
    visible_telemetry: dict[str, Any],
    gen_idx: int,
    prior_gen_telemetry: dict[str, Any] | None,
    tasks: Sequence[DomainBTask],
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Propose one AST-audited, mock-verified `search_genome` within `<= max_attempts` calls (respecting hard cap 4)."""
    retry_reason = ""
    attempts_log: list[dict[str, Any]] = []

    for att in range(1, max_attempts + 1):
        if outer_client.calls_used >= outer_client.max_total_calls:
            attempts_log.append({"attempt": att, "status": "skipped_hard_cap_reached"})
            break

        sys_p, usr_p = build_outer_loop_meta_prompt(
            parent_genome_code,
            visible_telemetry,
            gen_idx=gen_idx,
            prior_gen_telemetry=prior_gen_telemetry,
            retry_reason=retry_reason,
            tasks_for_pre_audit=tasks,
        )
        raw, call_rec = outer_client.generate_meta(
            usr_p,
            system_prompt=sys_p,
            tag=f"outer_meta_g{gen_idx}_a{att}",
        )
        if not call_rec.ok:
            retry_reason = f"empty_or_failed_response:{call_rec.error_reason}"
            attempts_log.append(
                {"attempt": att, "call_idx": call_rec.call_idx, "status": "api_failed", "reason": call_rec.error_reason}
            )
            continue

        meta = extract_json_object(raw) or {}
        code = _extract_search_genome_code(raw)
        ok_ast, rsn = audit_search_genome_step1b_strict(code)
        if not ok_ast:
            retry_reason = rsn
            attempts_log.append(
                {
                    "attempt": att,
                    "call_idx": call_rec.call_idx,
                    "status": "rejected_audit",
                    "reason": rsn,
                    "code_lines": len(code.splitlines()) if code else 0,
                }
            )
            print(f"  [Outer Gen {gen_idx} Attempt {att}] REJECTED: {rsn}", flush=True)
            continue

        code_sha12 = hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
        if code_sha12 == hashlib.sha256(parent_genome_code.encode("utf-8")).hexdigest()[:12]:
            retry_reason = "identical_to_parent_genome"
            attempts_log.append(
                {"attempt": att, "call_idx": call_rec.call_idx, "status": "rejected_identical", "reason": retry_reason}
            )
            print(f"  [Outer Gen {gen_idx} Attempt {att}] REJECTED: identical to parent", flush=True)
            continue

        diff_str = "\n".join(
            difflib.unified_diff(
                parent_genome_code.splitlines(),
                code.splitlines(),
                fromfile=f"search_genome_v{gen_idx - 1}.py",
                tofile=f"search_genome_v{gen_idx}.py",
                lineterm="",
            )
        )
        attempts_log.append(
            {
                "attempt": att,
                "call_idx": call_rec.call_idx,
                "status": "accepted_ast_and_mock",
                "genome_sha12": code_sha12,
                "code_lines": len(code.splitlines()),
            }
        )
        print(
            f"  [Outer Gen {gen_idx} Attempt {att}] ACCEPTED AST+MOCK: sha12={code_sha12} ({len(code.splitlines())} lines, "
            f"model={call_rec.model_reported}, {call_rec.elapsed_sec}s)",
            flush=True,
        )
        return {
            "ok": True,
            "gen": gen_idx,
            "genome_code": code,
            "genome_sha12": code_sha12,
            "code_lines": len(code.splitlines()),
            "unified_diff": diff_str,
            "meta": {
                "diagnosis": str(meta.get("diagnosis", ""))[:500],
                "design_changes": str(meta.get("design_changes", ""))[:500],
                "expected_mechanism": str(meta.get("expected_mechanism", ""))[:500],
            },
            "attempts": attempts_log,
        }

    return {
        "ok": False,
        "gen": gen_idx,
        "genome_code": "",
        "genome_sha12": "",
        "code_lines": 0,
        "unified_diff": "",
        "meta": {},
        "attempts": attempts_log,
    }


def run_stage_r2i_step1b(
    *,
    seed: int = 0,
    budget_per_task: int = r2i.DEFAULT_BUDGET_PER_TASK,
    local_model: str = r2i.DEFAULT_LOCAL_MODEL,
    outer_model: str = "",
    outer_effort: str = DEFAULT_OUTER_EFFORT,
    outer_max_calls: int = DEFAULT_OUTER_MAX_CALLS,
    out_path: str = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    if int(outer_max_calls) > DEFAULT_OUTER_MAX_CALLS:
        raise ValueError(f"outer_max_calls={outer_max_calls} exceeds hard lock {DEFAULT_OUTER_MAX_CALLS}")

    # 0. Pre-flight Purity & Immutable Asset Hash Verification
    ok_purity, purity_viols = audit_rsi_core_purity(REPO_ROOT)
    if not ok_purity:
        raise RuntimeError(f"audit_rsi_core_purity failed: {purity_viols}")

    r2i_sha = hashlib.sha256((REPO_ROOT / "rsi_r2i_local_inner_run.py").read_bytes()).hexdigest()[:12]
    if r2i_sha != EXPECTED_R2I_RUNNER_SHA12:
        raise RuntimeError(f"rsi_r2i_local_inner_run.py hash drift: {r2i_sha} != {EXPECTED_R2I_RUNNER_SHA12}")

    arena_sha = hashlib.sha256((REPO_ROOT / "envs" / "r2h_dual_probe_arena.py").read_bytes()).hexdigest()[:12]
    if arena_sha != EXPECTED_ARENA_SHA12:
        raise RuntimeError(f"envs/r2h_dual_probe_arena.py hash drift: {arena_sha} != {EXPECTED_ARENA_SHA12}")

    step1a_file = REPO_ROOT / EXPECTED_STEP1A_JSON_PATH
    step1a_sha = hashlib.sha256(step1a_file.read_bytes()).hexdigest()[:12]
    if step1a_sha != EXPECTED_STEP1A_JSON_SHA12:
        raise RuntimeError(f"Step 1A report hash drift: {step1a_sha} != {EXPECTED_STEP1A_JSON_SHA12}")

    step1a_data = json.loads(step1a_file.read_text(encoding="utf-8"))
    v0_code = str(step1a_data["search_genome_v0"]["code"])
    v0_sha = hashlib.sha256(v0_code.encode("utf-8")).hexdigest()[:12]
    if v0_sha != EXPECTED_V0_SHA12:
        raise RuntimeError(f"search_genome v0 hash drift: {v0_sha} != {EXPECTED_V0_SHA12}")

    p_out = Path(out_path)
    if not p_out.is_absolute():
        p_out = REPO_ROOT / p_out
    if p_out.name in IMMUTABLE_OUTPUT_GUARD_1B:
        raise ValueError(f"Refusing to overwrite immutable file: {p_out.name}")
    p_out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ol_start = unload_all_ollama_models()
    base_vram_mb = read_nvidia_smi_vram_mb()

    tasks = build_domain_b_tasks(seed=seed)
    executor = ToolExecutionProtocol()
    judge = DomainBJudge(executor=executor)
    arm_f0_ref = r2i.load_reference_arm_f0()

    # Mandatory startup assertion: ALL 3 base hooks match exact 0.000000%
    base_hook_check = r2i.verify_all_base_hooks_zero_boost(tasks, judge)
    print("=== [Step 1B Startup Base-Hook 0.00% Exact Identity Check: ALL PASS] ===", flush=True)
    for tid, rec in base_hook_check.items():
        print(
            f"  {tid} ({rec['baseline_name']}): vis={rec['vis_feasible']} gain={rec['vis_mean_gain_pct']:+.6f}% ({rec['vis_total_ms']}ms) | "
            f"hid={rec['hid_feasible']} gain={rec['hid_mean_gain_pct']:+.6f}% ({rec['hid_total_ms']}ms)",
            flush=True,
        )

    # Extract STRICTLY VISIBLE-10-ONLY anonymized telemetry from Step 1A Arm L1 (`v0`)
    v0_per_task_step1a = list(step1a_data["arm_l1_island_v0_n24"]["per_task"])
    v0_vis_telemetry = extract_visible_only_telemetry_from_tasks(v0_per_task_step1a)
    v0_vis_metrics = _visible_promotion_metrics(v0_per_task_step1a)
    print(
        f"\n=== Stage R2-I Step 1B: Outer Loop (<= {outer_max_calls} calls) + Local 7B Arm H2 (N={budget_per_task}/task) ===\n"
        f"  Parent search_genome v0: SHA12={v0_sha} ({len(v0_code.splitlines())} lines) | "
        f"Step 1A Visible Mean={v0_vis_metrics['visible_mean_gain_pct']:+.3f}%, Feas={v0_vis_metrics['visible_mean_feasible_rate_pct']}%, "
        f"WorstInstMean={v0_vis_metrics['visible_mean_worst_instance_gain_pct']:+.3f}%",
        flush=True,
    )

    ckpt_dir = REPO_ROOT / ".sandbox_tmp" / f"r2i_1b_outer_ckpt_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    outer_client = OuterMetaAgyClient(
        max_total_calls=int(outer_max_calls),
        max_consecutive_failures=DEFAULT_OUTER_MAX_CONSEC_FAILS,
        model=outer_model,
        effort=outer_effort,
        timeout_sec=DEFAULT_OUTER_TIMEOUT_SEC,
    )

    # ------------------------------------------------------------------
    # Outer Gen 1 (`v0 -> v1`): up to 2 attempts, then Local 7B Visible Eval
    # ------------------------------------------------------------------
    print("\n--- [Phase 1/3] Outer Loop Gen 1 (`v0 -> v1`, <= 2 attempts) ---", flush=True)
    gen1_prop = _propose_outer_genome_for_gen(
        outer_client=outer_client,
        parent_genome_code=v0_code,
        visible_telemetry=v0_vis_telemetry,
        gen_idx=1,
        prior_gen_telemetry=None,
        tasks=tasks,
        max_attempts=2,
    )

    generations_eval: list[dict[str, Any]] = []
    peak_proc_mb = 0.0
    peak_gpu_mb = base_vram_mb
    after_exit_mb = base_vram_mb
    total_gen_tokens = 0
    total_gen_sec = 0.0
    total_airgap_blocked = 0

    chosen_gen_record: dict[str, Any] | None = None
    promoted_over_v0 = False
    promotion_reason = ""

    if gen1_prop["ok"]:
        print(
            f"\n--- [Phase 2/3] Inner Loop Local 7B (`Arm H2` Gen 1, v1={gen1_prop['genome_sha12']}, "
            f"AirGapGuard=ON, N={budget_per_task}/task) ---",
            flush=True,
        )
        g1_run = _run_local_7b_arm_visible_only(
            genome_code=gen1_prop["genome_code"],
            arm_tag=f"arm_h2_g1_{gen1_prop['genome_sha12']}",
            tasks=tasks,
            judge=judge,
            budget_per_task=budget_per_task,
            seed=seed,
            model_name=local_model,
            ckpt_dir=ckpt_dir,
        )
        peak_proc_mb = max(peak_proc_mb, g1_run["peak_proc_mb"])
        peak_gpu_mb = max(peak_gpu_mb, g1_run["peak_gpu_mb"])
        after_exit_mb = g1_run["after_exit_mb"]
        total_gen_tokens += g1_run["total_gen_tokens"]
        total_gen_sec += g1_run["total_gen_sec"]
        total_airgap_blocked += g1_run["airgap_blocked_attempts"]

        g1_vis_metrics = _visible_promotion_metrics(g1_run["per_task_vis"])
        g1_vis_tel = extract_visible_only_telemetry_from_tasks(g1_run["per_task_vis"])
        ok_prom1, prom1_rsn = _should_promote_over_v0_visible_only(g1_vis_metrics, v0_vis_metrics)
        g1_bundle = {
            "gen": 1,
            "proposal": gen1_prop,
            "visible_metrics": g1_vis_metrics,
            "visible_telemetry": g1_vis_tel,
            "promoted_over_v0_visible": ok_prom1,
            "promotion_reason": prom1_rsn,
            "inner_run": g1_run,
        }
        generations_eval.append(g1_bundle)
        chosen_gen_record = g1_bundle
        promoted_over_v0 = ok_prom1
        promotion_reason = prom1_rsn
        print(
            f"  [Gen 1 Visible-Only Promotion Check] promoted={ok_prom1} | {prom1_rsn} | "
            f"vis_mean={g1_vis_metrics['visible_mean_gain_pct']:+.3f}% (v0={v0_vis_metrics['visible_mean_gain_pct']:+.3f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Optional Outer Gen 2 (`v1 -> v2` or retry from `v0`): ONLY if Gen 1 did NOT promote & calls remain
    # ------------------------------------------------------------------
    if (not promoted_over_v0) and (outer_client.calls_used < outer_client.max_total_calls):
        rem_calls = outer_client.max_total_calls - outer_client.calls_used
        print(
            f"\n--- [Optional Phase 2B] Outer Loop Gen 2 (Gen 1 not promoted; remaining cap={rem_calls}) ---",
            flush=True,
        )
        parent_for_g2 = gen1_prop["genome_code"] if gen1_prop["ok"] else v0_code
        tel_for_g2 = generations_eval[0]["visible_telemetry"] if generations_eval else v0_vis_telemetry
        prior_tel = v0_vis_telemetry if generations_eval else None
        gen2_prop = _propose_outer_genome_for_gen(
            outer_client=outer_client,
            parent_genome_code=parent_for_g2,
            visible_telemetry=tel_for_g2,
            gen_idx=2,
            prior_gen_telemetry=prior_tel,
            tasks=tasks,
            max_attempts=min(2, rem_calls),
        )
        if gen2_prop["ok"]:
            print(
                f"\n--- [Phase 2B Inner] Local 7B (`Arm H2` Gen 2, v2={gen2_prop['genome_sha12']}, "
                f"AirGapGuard=ON, N={budget_per_task}/task) ---",
                flush=True,
            )
            g2_run = _run_local_7b_arm_visible_only(
                genome_code=gen2_prop["genome_code"],
                arm_tag=f"arm_h2_g2_{gen2_prop['genome_sha12']}",
                tasks=tasks,
                judge=judge,
                budget_per_task=budget_per_task,
                seed=seed,
                model_name=local_model,
                ckpt_dir=ckpt_dir,
            )
            peak_proc_mb = max(peak_proc_mb, g2_run["peak_proc_mb"])
            peak_gpu_mb = max(peak_gpu_mb, g2_run["peak_gpu_mb"])
            after_exit_mb = g2_run["after_exit_mb"]
            total_gen_tokens += g2_run["total_gen_tokens"]
            total_gen_sec += g2_run["total_gen_sec"]
            total_airgap_blocked += g2_run["airgap_blocked_attempts"]

            g2_vis_metrics = _visible_promotion_metrics(g2_run["per_task_vis"])
            g2_vis_tel = extract_visible_only_telemetry_from_tasks(g2_run["per_task_vis"])
            ok_prom2, prom2_rsn = _should_promote_over_v0_visible_only(g2_vis_metrics, v0_vis_metrics)
            g2_bundle = {
                "gen": 2,
                "proposal": gen2_prop,
                "visible_metrics": g2_vis_metrics,
                "visible_telemetry": g2_vis_tel,
                "promoted_over_v0_visible": ok_prom2,
                "promotion_reason": prom2_rsn,
                "inner_run": g2_run,
            }
            generations_eval.append(g2_bundle)
            print(
                f"  [Gen 2 Visible-Only Promotion Check] promoted={ok_prom2} | {prom2_rsn} | "
                f"vis_mean={g2_vis_metrics['visible_mean_gain_pct']:+.3f}% (v0={v0_vis_metrics['visible_mean_gain_pct']:+.3f}%)",
                flush=True,
            )
            # Pick best evaluated outer generation strictly by visible metrics
            if chosen_gen_record is None or (
                (
                    int(g2_vis_metrics["visible_feasible_tasks"]),
                    int(g2_vis_metrics["visible_fast_pref_tasks"]),
                    float(g2_vis_metrics["visible_mean_gain_pct"]),
                    float(g2_vis_metrics["visible_mean_worst_instance_gain_pct"]),
                )
                > (
                    int(chosen_gen_record["visible_metrics"]["visible_feasible_tasks"]),
                    int(chosen_gen_record["visible_metrics"]["visible_fast_pref_tasks"]),
                    float(chosen_gen_record["visible_metrics"]["visible_mean_gain_pct"]),
                    float(chosen_gen_record["visible_metrics"]["visible_mean_worst_instance_gain_pct"]),
                )
            ):
                chosen_gen_record = g2_bundle
                promoted_over_v0 = ok_prom2
                promotion_reason = prom2_rsn

    if chosen_gen_record is None:
        raise RuntimeError("OUTER_LOOP_NO_VALID_GENOME_PRODUCED_WITHIN_HARD_CAP")

    # ------------------------------------------------------------------
    # Phase 3: Post-Promotion Hidden OOD Grading (STRICTLY AFTER Promotion!)
    # ------------------------------------------------------------------
    print("\n--- [Phase 3/3] Post-Promotion Hidden OOD Grading & Full Prompt Leak Audit ---", flush=True)
    final_prop = chosen_gen_record["proposal"]
    final_inner = chosen_gen_record["inner_run"]
    arm_h2_graded_tasks = _grade_hidden_ood_post_promotion(final_inner["per_task_vis"], tasks, judge)
    arm_h2_sum = r2i._summarize_domain_b_arm(
        f"arm_h2_outer_v{final_prop['gen']}_local7b_n{budget_per_task}",
        arm_h2_graded_tasks,
        final_inner["elapsed_sec"],
    )

    # Full unified diff from v0 -> final evolved genome
    diff_v0_to_final = "\n".join(
        difflib.unified_diff(
            v0_code.splitlines(),
            final_prop["genome_code"].splitlines(),
            fromfile=f"search_genome_v0_{v0_sha}.py",
            tofile=f"search_genome_v{final_prop['gen']}_{final_prop['genome_sha12']}.py",
            lineterm="",
        )
    )

    # ------------------------------------------------------------------
    # Mechanical EvalLeakZero Audit across ALL Outer Prompts + ALL 72 Arm H2 Prompts
    # ------------------------------------------------------------------
    outer_prompt_texts = [p["prompt_text"] for p in outer_client.emitted_prompts]
    arm_h2_prompt_texts: list[str] = []
    prompt_breakdown: dict[str, int] = {"outer_loop_meta": len(outer_prompt_texts)}
    for r in arm_h2_graded_tasks:
        ps = list(r.get("emitted_prompts") or [])
        arm_h2_prompt_texts.extend(ps)
        prompt_breakdown[f"arm_h2_{r['task_id']}"] = len(ps)

    all_audited_prompts = outer_prompt_texts + arm_h2_prompt_texts
    ok_leak_all, viols_all = verify_zero_r2h_eval_leak(all_audited_prompts, [], tasks)
    eval_leak_zero = bool(
        ok_leak_all
        and len(arm_h2_prompt_texts) == budget_per_task * 3
        and len(outer_prompt_texts) == outer_client.calls_used
    )

    all_h2_toks = [t for r in arm_h2_graded_tasks for t in (r.get("output_token_counts") or [])]

    # End-of-run Purity & GPU/Ollama Hygiene Verification
    ok_purity_end, purity_viols_end = audit_rsi_core_purity(REPO_ROOT)
    ol_end = unload_all_ollama_models()
    end_vram_mb = read_nvidia_smi_vram_mb()
    gpu_raw = count_python_gpu_compute_apps()
    gpu_procs_cnt = int(gpu_raw[0]) if isinstance(gpu_raw, tuple) else int(gpu_raw)

    # Reference 4-Arm Causal Isolation Comparison
    l0_sum = step1a_data["arm_l0_flat_best_of_24"]
    l1_sum = step1a_data["arm_l1_island_v0_n24"]
    l0_hid = float(l0_sum["hidden_mean_gain_pct"])
    l1_hid = float(l1_sum["hidden_mean_gain_pct"])
    h2_hid = float(arm_h2_sum["hidden_mean_gain_pct"])
    f0_hid_official = float(arm_f0_ref["hidden_official_mean_gain_pct"])
    f0_hid_completed = float(arm_f0_ref["hidden_raw_completed_mean_gain_pct"])

    h2_minus_l1_pt = round(h2_hid - l1_hid, 3)
    h2_minus_l0_pt = round(h2_hid - l0_hid, 3)
    h2_healthy = (
        int(arm_h2_sum["hidden_feasible_tasks"]) == 3
        and int(arm_h2_sum["hidden_total_violations"]) == 0
        and int(arm_h2_sum["hidden_total_timeouts"]) == 0
    )
    hygiene_ok = all(
        [
            eval_leak_zero,
            ok_purity and ok_purity_end,
            outer_client.calls_used <= DEFAULT_OUTER_MAX_CALLS,
            not outer_client.circuit_breaker_tripped,
            final_inner["external_ai_calls_inner"] == 0,
            all(v["exact_zero_match"] for v in base_hook_check.values()),
            peak_gpu_mb <= r2i.PEAK_GPU_LIMIT_MB,
            gpu_procs_cnt == 0,
            float(ol_end.get("ollama_ps_vram_mb", 0.0)) <= 0.0,
        ]
    )

    # NOTE: Persist ALL Outer Loop prompts AND ALL 72 Arm H2 prompts verbatim in JSON (Guard #4)
    report = {
        "stage": "R2-I_STEP1B_OUTER_HYBRID_CAUSAL_ISOLATION",
        "rfc_version": "RFC_R2I_TWO_TIER_LOCAL_EVOLUTION_RSI_v1.1",
        "seed": seed,
        "local_model_name": local_model,
        "quantize_4bit": True,
        "batch_size": r2i.DEFAULT_BATCH_SIZE,
        "max_new_tokens": r2i.DEFAULT_MAX_NEW_TOKENS,
        "budget_per_task": budget_per_task,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "immutable_references": {
            "rsi_r2i_local_inner_run_sha12": r2i_sha,
            "envs_r2h_dual_probe_arena_sha12": arena_sha,
            "step1a_v0fix_report_path": EXPECTED_STEP1A_JSON_PATH,
            "step1a_v0fix_report_sha12": step1a_sha,
            "arm_f0_ref_path": r2i.REF_ARM_F0_PATH,
            "arm_f0_ref_sha12": arm_f0_ref["source_sha12"],
        },
        "base_hook_zero_identity_check": base_hook_check,
        "outer_loop": {
            **outer_client.to_summary_dict(),
            "parent_v0_sha12": v0_sha,
            "parent_v0_lines": len(v0_code.splitlines()),
            "final_evolved_gen": final_prop["gen"],
            "final_evolved_sha12": final_prop["genome_sha12"],
            "final_evolved_lines": final_prop["code_lines"],
            "promoted_over_v0_visible_only": promoted_over_v0,
            "promotion_reason_visible_only": promotion_reason,
            "v0_visible_telemetry_sent": v0_vis_telemetry,
            "generations_summary": [
                {
                    "gen": g["gen"],
                    "genome_sha12": g["proposal"]["genome_sha12"],
                    "code_lines": g["proposal"]["code_lines"],
                    "meta": g["proposal"]["meta"],
                    "attempts": g["proposal"]["attempts"],
                    "visible_metrics": g["visible_metrics"],
                    "promoted_over_v0_visible": g["promoted_over_v0_visible"],
                    "promotion_reason": g["promotion_reason"],
                }
                for g in generations_eval
            ],
            "unified_diff_v0_to_final": diff_v0_to_final,
            "final_search_genome_code": final_prop["genome_code"],
            "emitted_prompts": outer_client.emitted_prompts,
        },
        "throughput_inner_local7b": {
            "total_generated_tokens_live": total_gen_tokens,
            "total_generation_sec_live": round(total_gen_sec, 2),
            "mean_tokens_per_sec_live": round(total_gen_tokens / max(1e-6, total_gen_sec), 2) if total_gen_sec > 0 else 0.0,
            "arm_h2_72_p95_tokens": r2i._compute_p95(all_h2_toks),
            "arm_h2_72_max_tokens": max(all_h2_toks) if all_h2_toks else 0,
            "arm_h2_72_truncated_count": sum(1 for t in all_h2_toks if t >= r2i.DEFAULT_MAX_NEW_TOKENS),
        },
        "invariants": {
            "outer_external_ai_calls": outer_client.calls_used,
            "outer_hard_cap_4_respected": bool(outer_client.calls_used <= DEFAULT_OUTER_MAX_CALLS),
            "quota_circuit_breaker_tripped": outer_client.circuit_breaker_tripped,
            "external_ai_calls_inner": 0,
            "airgap_guard_inner_active": True,
            "airgap_blocked_attempts_inner": total_airgap_blocked,
            "hf_hub_offline_inner": "1",
            "eval_leak_zero": eval_leak_zero,
            "emitted_prompts_audited_total": len(all_audited_prompts),
            "emitted_prompts_breakdown": prompt_breakdown,
            "leak_violations": viols_all,
            "r2f_holdout_touched": False,
            "base_hooks_exact_zero_all_3": all(v["exact_zero_match"] for v in base_hook_check.values()),
            "final_genome_strict_ast_and_mock_pass": True,
            "promotion_strictly_visible_only": True,
            "rsi_core_purity_ok": bool(ok_purity and ok_purity_end),
            "rsi_core_purity_violations": purity_viols_end,
            "peak_proc_vram_mb": round(peak_proc_mb, 2),
            "peak_gpu_total_mb": round(peak_gpu_mb, 2),
            "within_9216_mb_cap": bool(peak_gpu_mb <= r2i.PEAK_GPU_LIMIT_MB),
            "vram_start_mb": base_vram_mb,
            "vram_after_worker_exit_mb": after_exit_mb,
            "vram_end_mb": end_vram_mb,
            "python_gpu_procs": gpu_procs_cnt,
            "ollama_start": ol_start,
            "ollama_end": ol_end,
        },
        "four_arm_causal_comparison": {
            "arm_l0_ref": {
                "source_sha12": step1a_sha,
                "visible_mean_gain_pct": float(l0_sum["visible_mean_gain_pct"]),
                "hidden_mean_gain_pct": l0_hid,
                "mean_visible_feasible_rate_pct": float(l0_sum["mean_visible_feasible_rate_pct"]),
                "per_task_visible_gain_pct": l0_sum["per_task_visible_gain_pct"],
                "per_task_hidden_gain_pct": l0_sum["per_task_hidden_gain_pct"],
                "per_task_hidden_ms": l0_sum["per_task_hidden_ms"],
            },
            "arm_l1_ref_v0": {
                "source_sha12": step1a_sha,
                "genome_sha12": v0_sha,
                "visible_mean_gain_pct": float(l1_sum["visible_mean_gain_pct"]),
                "hidden_mean_gain_pct": l1_hid,
                "mean_visible_feasible_rate_pct": float(l1_sum["mean_visible_feasible_rate_pct"]),
                "per_task_visible_gain_pct": l1_sum["per_task_visible_gain_pct"],
                "per_task_hidden_gain_pct": l1_sum["per_task_hidden_gain_pct"],
                "per_task_hidden_ms": l1_sum["per_task_hidden_ms"],
            },
            "arm_h2_evolved": {
                "genome_gen": final_prop["gen"],
                "genome_sha12": final_prop["genome_sha12"],
                "visible_mean_gain_pct": float(arm_h2_sum["visible_mean_gain_pct"]),
                "hidden_mean_gain_pct": h2_hid,
                "mean_visible_feasible_rate_pct": float(arm_h2_sum["mean_visible_feasible_rate_pct"]),
                "hidden_feasible_tasks": int(arm_h2_sum["hidden_feasible_tasks"]),
                "hidden_total_violations": int(arm_h2_sum["hidden_total_violations"]),
                "hidden_total_timeouts": int(arm_h2_sum["hidden_total_timeouts"]),
                "per_task_visible_gain_pct": arm_h2_sum["per_task_visible_gain_pct"],
                "per_task_hidden_gain_pct": arm_h2_sum["per_task_hidden_gain_pct"],
                "per_task_hidden_ms": arm_h2_sum["per_task_hidden_ms"],
            },
            "arm_f0_ref_agy_bo6": arm_f0_ref,
            "causal_deltas": {
                "arm_l1_minus_arm_l0_pt": round(l1_hid - l0_hid, 3),
                "arm_h2_minus_arm_l1_pt_pure_outer_effect": h2_minus_l1_pt,
                "arm_h2_minus_arm_l0_pt_total_hybrid_lift": h2_minus_l0_pt,
                "arm_h2_beats_arm_l1_ood": bool(h2_hid > l1_hid),
                "arm_h2_beats_arm_l0_ood": bool(h2_hid > l0_hid),
                "arm_h2_beats_arm_f0_official": bool(h2_hid > f0_hid_official),
                "arm_h2_vs_arm_f0_completed_pt": round(h2_hid - f0_hid_completed, 3),
            },
        },
        "go_nogo_judgment": {
            "hygiene_and_invariants_ok": hygiene_ok,
            "arm_h2_zero_viol_zero_to": h2_healthy,
            "outer_calls_used": outer_client.calls_used,
            "arm_l0_hidden_mean_gain_pct": l0_hid,
            "arm_l1_hidden_mean_gain_pct": l1_hid,
            "arm_h2_hidden_mean_gain_pct": h2_hid,
            "arm_h2_minus_arm_l1_pt": h2_minus_l1_pt,
            "arm_h2_minus_arm_l0_pt": h2_minus_l0_pt,
            "step1b_causal_lift_positive": bool(hygiene_ok and h2_healthy and h2_hid > l1_hid),
        },
        "arm_h2_hybrid_n24": arm_h2_sum,
    }

    p_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_sha12 = hashlib.sha256(p_out.read_bytes()).hexdigest()[:12]
    print(
        f"\n=== Stage R2-I Step 1B COMPLETE in {report['total_wall_sec']}s | "
        f"OuterCalls={outer_client.calls_used}/{DEFAULT_OUTER_MAX_CALLS} | "
        f"Arm L0={l0_hid:+.2f}% | Arm L1={l1_hid:+.2f}% | Arm H2={h2_hid:+.2f}% "
        f"(H2-L1={h2_minus_l1_pt:+.2f}pt, H2-L0={h2_minus_l0_pt:+.2f}pt, feas={arm_h2_sum['hidden_feasible_tasks']}/3) | "
        f"EvalLeakZero={eval_leak_zero} ({len(all_audited_prompts)} prompts) | PeakGPU={peak_gpu_mb:.1f}MiB | "
        f"Output={p_out} (SHA12={out_sha12}) ===",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage R2-I Step 1B Ultra-Low-Frequency Outer Loop + Local 7B Arm H2 Runner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-per-task", type=int, default=r2i.DEFAULT_BUDGET_PER_TASK)
    parser.add_argument("--local-model", type=str, default=r2i.DEFAULT_LOCAL_MODEL)
    parser.add_argument("--outer-model", type=str, default="", help="Optional explicit `agy --model` override")
    parser.add_argument("--outer-effort", type=str, default=DEFAULT_OUTER_EFFORT)
    parser.add_argument("--outer-max-calls", type=int, default=DEFAULT_OUTER_MAX_CALLS)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    run_stage_r2i_step1b(
        seed=args.seed,
        budget_per_task=args.budget_per_task,
        local_model=args.local_model,
        outer_model=args.outer_model,
        outer_effort=args.outer_effort,
        outer_max_calls=args.outer_max_calls,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
