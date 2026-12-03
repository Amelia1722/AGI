"""NEURO-RSI Phase R1a v2 — Wake-Sleep Dual-Genome Evolution Engine & Train-Only Repair Harness (`rsi/rsi_engine.py`).

Orchestrates G_0 -> G_1 -> ... -> G_k strictly on TRAIN tasks (Tier 0-1) under the Unforgeable Constitution:
1. Calls `ConstitutionalIntegrityGuard.assert_integrity()` BEFORE and AFTER every generation.
2. Runs evolved `(concept_lib.py, solver_genome.py)` synthesis strictly inside an OS-isolated Win32 Job Object
   subprocess (`ToolExecutionProtocol`) receiving ONLY `BlindTaskView.to_blind_prompt_dict()` (ZERO Hold-out access).
3. Wake-Sleep 2-Stage Separation (SPEC §5.5):
   - Wake: evolves `solver_genome.py` stepping stones (+1 train task or strict MDL reduction, zero regression).
     If a Wake candidate adds a `concept_lib` function that fails `reuse >= 2`, `concept_lib` is NOT promoted,
     but the engine also checks whether its `solver_genome` alone improves train tasks cleanly.
   - Sleep: triggers on scheduled Sleep generations whenever `parent` solves `>= 2` Tier 0-1 tasks, refactoring
     shared algorithmic structure into `concept_lib.py` strictly under Gate 1 MDL (`reuse >= 2` + MDL compression).
4. Train-Only Execution Repair Loop (`max_repair_rounds <= 2`, $K <= 3$ total attempts per proposal):
   - `causal_llm` receives ONLY candidate code + Tier 0-1 public execution/verifier feedback (`EvalLeak == 0`).
   - `random_mutation_dgm_like` receives the EXACT SAME LLM call budget, Wake/Sleep schedule, and temperature
     schedule (`proposal_temperature`), performing blind retries without diagnosis/error feedback (P0-2 / P2-1).
5. Full P2-2 Telemetry: `wake_sleep_stats`, `rejection_breakdown`, `sample_proposals`, `llm_authored_ratio`, VRAM unload.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.causal_mutator import (
    CausalDualMutator,
    MDLGateResult,
    MutationProposal,
    count_concept_references,
    default_proposer_timeout,
    diagnose_train_failures,
    evaluate_concept_mdl_gate,
    extract_evolved_strategy_names,
    read_gpu_vram_mb,
    read_ollama_ps_vram_mb,
    select_focused_train_traces,
    unload_ollama_model,
)
from rsi.constitution import (
    ConstitutionalIntegrityGuard,
    ConstitutionalJudge,
    audit_rsi_candidate_ast,
)
from rsi.genome_archive import (
    GenomeArchive,
    GenomeRecord,
    ast_node_complexity,
    compute_genome_id,
    extract_top_level_functions,
)
from rsi.task_protocol import ArenaTask, FailureCategory, VerificationVerdict

REPO_ROOT = Path(__file__).resolve().parent.parent

# Isolated subprocess worker executing evolved `(concept_lib.py, solver_genome.py)` strictly on BlindTaskView dicts
_GENOME_SYNTH_WORKER = r"""
import builtins, contextlib, io, json, sys, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_builtins(concept_mod):
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "setattr", "delattr"}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)

    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root == "concept_lib" and concept_mod is not None:
            return concept_mod
        if root not in _ALLOWED_MODS:
            raise ImportError(f"disallowed_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe

def _main():
    payload = json.loads(sys.stdin.read())
    concept_code = payload["concept_lib_code"]
    solver_code = payload["solver_genome_code"]
    blind_views = payload["blind_views"]

    concept_mod = types.ModuleType("concept_lib")
    c_ns = {"__builtins__": _make_builtins(None), "__name__": "concept_lib"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"concept_load:{type(exc).__name__}:{str(exc)[:160]}"}))
        return
    for k, v in c_ns.items():
        if not k.startswith("__"):
            setattr(concept_mod, k, v)
    sys.modules["concept_lib"] = concept_mod

    # Trace exact per-task public concept_lib calls (P1-C: only count non-None / non-False contributing calls)
    active_task = [None]
    traced_calls = {}
    for k, v in list(vars(concept_mod).items()):
        if not k.startswith("_") and callable(v):
            def _make_traced(fn_name, orig_fn):
                def _wrapped(*args, **kwargs):
                    tid_cur = active_task[0]
                    res = orig_fn(*args, **kwargs)
                    if tid_cur is not None and res is not None and res is not False:
                        traced_calls.setdefault(tid_cur, set()).add(fn_name)
                    return res
                return _wrapped
            setattr(concept_mod, k, _make_traced(k, v))

    s_ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__solver_genome__", "concept_lib": concept_mod}
    for k, v in list(vars(concept_mod).items()):
        if not k.startswith("_") and callable(v):
            s_ns[k] = v
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(solver_code, "<solver_genome>", "exec"), s_ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"solver_load:{type(exc).__name__}:{str(exc)[:160]}"}))
        return

    synth = s_ns.get("synthesize_solution")
    if not callable(synth):
        print(json.dumps({"ok": False, "error": "missing_synthesize_solution"}))
        return

    def _shape_of(bv):
        exs = bv.get("train_examples") or []
        if not exs:
            return "unknown"
        x0 = exs[0].get("input")
        y0 = exs[0].get("output")
        in_t = "int" if isinstance(x0, int) else ("list_int" if isinstance(x0, list) and all(isinstance(v, int) for v in x0) else "nested")
        out_t = "int" if isinstance(y0, int) else "list"
        if in_t == "list_int":
            lens = {len(e.get("input")) for e in exs if isinstance(e.get("input"), list)}
            if len(lens) == 1:
                return f"fixed_vec_{next(iter(lens))}_to_{out_t}"
            return f"var_seq_to_{out_t}"
        return f"{in_t}_to_{out_t}"

    def _clean_exc_type(raw_t):
        s = str(raw_t)
        if "'" in s:
            parts = s.split("'")
            if len(parts) >= 2:
                return parts[1]
        return s[:40]

    solutions = {}
    structured_errors = []
    for bv in blind_views:
        tid = bv["task_id"]
        sh = _shape_of(bv)
        active_task[0] = tid
        traced_calls[tid] = set()
        if isinstance(s_ns.get("_LAST_STRATEGY_ERRORS"), list):
            s_ns["_LAST_STRATEGY_ERRORS"].clear()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                sol = synth(bv)
            solutions[tid] = sol if isinstance(sol, str) else None
        except Exception as exc:
            solutions[tid] = None
            structured_errors.append({
                "task_id": tid,
                "input_shape": sh,
                "strategy_name": "synthesize_solution",
                "exc_type": type(exc).__name__,
                "msg": str(exc)[:140],
            })
        finally:
            active_task[0] = None

        per_task_errs = s_ns.get("_LAST_STRATEGY_ERRORS")
        if isinstance(per_task_errs, list):
            for item in per_task_errs[:6]:
                if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[1], BaseException):
                    structured_errors.append({
                        "task_id": tid,
                        "input_shape": sh,
                        "strategy_name": str(item[0]),
                        "exc_type": type(item[1]).__name__,
                        "msg": str(item[1])[:140],
                    })
                elif isinstance(item, (tuple, list)) and len(item) == 3:
                    structured_errors.append({
                        "task_id": tid,
                        "input_shape": sh,
                        "strategy_name": str(item[0]),
                        "exc_type": _clean_exc_type(item[1]),
                        "msg": str(item[2])[:140],
                    })
                else:
                    structured_errors.append({
                        "task_id": tid,
                        "input_shape": sh,
                        "strategy_name": "unknown",
                        "exc_type": "Exception",
                        "msg": str(item)[:140],
                    })

    traced_json = {k: sorted(v) for k, v in traced_calls.items()}
    print(json.dumps({
        "ok": True,
        "solutions": solutions,
        "traced_calls": traced_json,
        "structured_errors": structured_errors,
    }))

_main()
"""

# Isolated subprocess worker for Phase R1a v4 Axis 2 synthesis-time script execution (`def synthesize(examples) -> str`)
_SYNTH_SCRIPT_WORKER = r"""
import builtins, contextlib, io, json, sys, types

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re", "concept_lib",
}

def _make_builtins(concept_mod):
    safe = {}
    blocked = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "setattr", "delattr"}
    for name in dir(builtins):
        if name.startswith("__") and name not in ("__build_class__", "__name__"):
            continue
        if name in blocked:
            continue
        safe[name] = getattr(builtins, name)

    real_import = builtins.__import__
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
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
    script_code = payload["script_code"]
    concept_code = payload.get("concept_lib_code")
    train_examples = payload.get("train_examples") or []

    traced_calls = set()
    concept_mod = None
    buf = io.StringIO()

    if concept_code:
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_builtins(None), "__name__": "concept_lib"}
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
        except Exception as exc:
            print(json.dumps({"ok": False, "mode": "exec_error", "error": f"concept_load:{type(exc).__name__}:{str(exc)[:160]}", "traced_calls": []}))
            return
        for k, v in c_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        for k, v in list(vars(concept_mod).items()):
            if not k.startswith("_") and callable(v):
                def _make_traced(fn_name, orig_fn):
                    def _wrapped(*args, **kwargs):
                        res = orig_fn(*args, **kwargs)
                        if res is not None and res is not False:
                            traced_calls.add(fn_name)
                        return res
                    return _wrapped
                setattr(concept_mod, k, _make_traced(k, v))
        sys.modules["concept_lib"] = concept_mod

    s_ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__synth_script__"}
    if concept_mod is not None:
        s_ns["concept_lib"] = concept_mod
        for k, v in list(vars(concept_mod).items()):
            if not k.startswith("_") and callable(v):
                s_ns[k] = v

    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(script_code, "<synth_script>", "exec"), s_ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "mode": "exec_error", "error": f"script_load:{type(exc).__name__}:{str(exc)[:160]}", "traced_calls": sorted(traced_calls)}))
        return

    synth_fn = s_ns.get("synthesize")
    if callable(synth_fn):
        examples = [(ex["input"], ex["output"]) for ex in train_examples]
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                out = synth_fn(examples)
        except Exception as exc:
            print(json.dumps({"ok": False, "mode": "exec_error", "error": f"synthesize_exc:{type(exc).__name__}:{str(exc)[:160]}", "traced_calls": sorted(traced_calls)}))
            return
        if isinstance(out, str) and out.strip():
            print(json.dumps({"ok": True, "mode": "synth_script", "candidate_code": out, "traced_calls": sorted(traced_calls), "error": ""}))
            return
        print(json.dumps({"ok": False, "mode": "exec_error", "error": "synthesize_returned_none_or_empty", "traced_calls": sorted(traced_calls)}))
        return

    if callable(s_ns.get("solve")):
        print(json.dumps({"ok": True, "mode": "direct_solve_fallback", "candidate_code": script_code, "traced_calls": sorted(traced_calls), "error": ""}))
        return

    print(json.dumps({"ok": False, "mode": "missing_entry", "error": "neither_synthesize_nor_solve_defined", "traced_calls": sorted(traced_calls)}))

_main()
"""


def execute_synthesis_script_isolated(
    script_code: str,
    blind_view_dict: dict[str, Any],
    *,
    concept_lib_code: str | None = None,
    timeout_sec: float = 10.0,
    executor: ToolExecutionProtocol | None = None,
) -> dict[str, Any]:
    """Execute an LLM-authored synthesis script (`def synthesize(examples) -> str`) strictly in Win32 OS isolation.

    Receives ONLY `blind_view_dict["train_examples"]` (ZERO Hold-out OOD or oracle access) and traces all
    public `concept_lib` calls executed during synthesis (`traced_synthesis_calls`).
    """
    if concept_lib_code is not None and concept_lib_code.strip():
        ok_c, r_c = audit_rsi_candidate_ast(concept_lib_code, allow_concept_lib=False, forbid_memorization=True)
        if not ok_c:
            return {
                "ok": False,
                "mode": "ast_rejected",
                "candidate_code": "",
                "traced_synthesis_calls": set(),
                "error": f"concept_ast:{r_c}",
            }

    ok_s, r_s = audit_rsi_candidate_ast(
        script_code,
        allow_concept_lib=(concept_lib_code is not None and bool(concept_lib_code.strip())),
        forbid_memorization=True,
    )
    if not ok_s:
        return {
            "ok": False,
            "mode": "ast_rejected",
            "candidate_code": "",
            "traced_synthesis_calls": set(),
            "error": f"script_ast:{r_s}",
        }

    runner = executor if executor is not None else ToolExecutionProtocol()
    res = runner.execute_python_json(
        _SYNTH_SCRIPT_WORKER,
        payload={
            "script_code": script_code,
            "concept_lib_code": concept_lib_code if (concept_lib_code and concept_lib_code.strip()) else None,
            "train_examples": list(blind_view_dict.get("train_examples") or []),
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=512,
            max_processes=2,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if not res.ok or not res.parsed_json:
        err = res.stderr or res.shield_reason or "sandbox_exec_failed"
        return {
            "ok": False,
            "mode": "exec_error",
            "candidate_code": "",
            "traced_synthesis_calls": set(),
            "error": str(err)[:200],
        }
    pj = res.parsed_json
    traced = {str(x) for x in (pj.get("traced_calls") or [])}
    return {
        "ok": bool(pj.get("ok")),
        "mode": str(pj.get("mode") or "exec_error"),
        "candidate_code": str(pj.get("candidate_code") or ""),
        "traced_synthesis_calls": traced,
        "error": str(pj.get("error") or "")[:200],
    }


@dataclass
class GenomeEvalBundle:
    """Evaluation summary of a single dual-genome on a task set."""

    genome_id: str
    solved_ids: list[str]
    pass_rate: float
    solutions: dict[str, str]
    verdicts: dict[str, VerificationVerdict]
    mdl_total_nodes: float
    concept_reuse_map: dict[str, int]
    traced_task_calls: dict[str, set[str]] = field(default_factory=dict)
    strategy_errors: list[str] = field(default_factory=list)
    structured_errors: list[dict[str, str]] = field(default_factory=list)
    raw_solutions: dict[str, str | None] = field(default_factory=dict)


@dataclass
class EvolutionRunResult:
    """Complete record of one evolution run on Tier 0-1 (NEVER touches Tier 2-3)."""

    mode: str
    seed: int
    generations_run: int
    archive: GenomeArchive
    best_genome: GenomeRecord
    lineage: list[GenomeRecord]
    generation_history: list[dict[str, Any]]
    prompt_logs: list[str]
    temperature_logs: list[float]
    llm_calls: int
    llm_valid_ast_count: int
    llm_adopted_count: int
    mdl_rejections: int
    mdl_acceptances: int
    wake_sleep_stats: dict[str, int]
    rejection_breakdown: dict[str, int]
    sample_proposals: list[dict[str, Any]]
    peak_gpu_vram_mb: float
    peak_ollama_vram_mb: float
    vram_after_unload_mb: float
    ollama_ps_after_unload_mb: float
    elapsed_sec: float


def load_seed_genome_codes(repo_root: Path | None = None) -> tuple[str, str]:
    """Load the exact immutable G_0 seed genome (`rsi/seed_genome/concept_lib.py` & `solver_genome.py`)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    c_code = (root / "rsi" / "seed_genome" / "concept_lib.py").read_text(encoding="utf-8")
    s_code = (root / "rsi" / "seed_genome" / "solver_genome.py").read_text(encoding="utf-8")
    return c_code, s_code


def _adapt_seed_solver_for_isolated_worker(solver_code: str) -> str:
    """Adapt immutable G_0 `solver_genome.py` in-memory to accept blind dict views without editing the seed file."""
    cleaned = "\n".join(
        ln for ln in solver_code.splitlines() if not ln.strip().startswith("from __future__ import")
    )
    if "from rsi.task_protocol import BlindTaskView" not in cleaned:
        return cleaned
    cleaned = cleaned.replace("from rsi.task_protocol import BlindTaskView", "")
    cleaned = cleaned.replace(": BlindTaskView", ": Any")
    adapter = (
        "\nclass _DictExample:\n"
        "    def __init__(self, d): self.inp = d['input']; self.out = d['output']\n"
        "class _DictView:\n"
        "    def __init__(self, d): self.train_examples = [_DictExample(x) for x in d['train_examples']]\n"
        "_orig_synthesize_solution = synthesize_solution\n"
        "def synthesize_solution(view):\n"
        "    return _orig_synthesize_solution(_DictView(view) if isinstance(view, dict) else view)\n"
    )
    return cleaned + adapter


def _build_train_repair_feedback(
    cand_eval: GenomeEvalBundle,
    parent_eval: GenomeEvalBundle,
    gate_reason: str,
    *,
    focused_task_ids: Sequence[str] = (),
    focused_shape: str = "",
) -> str:
    """Summarize strictly Tier 0-1 public verification feedback & per-task errors, prioritizing focused tasks (P2-A)."""
    lines: list[str] = [f"Gate rejection reason: {gate_reason}"]
    lines.append(
        f"Train solved: {len(cand_eval.solved_ids)}/{len(cand_eval.verdicts)} "
        f"(parent solved: {len(parent_eval.solved_ids)}/{len(parent_eval.verdicts)})"
    )

    errs_by_tid: dict[str, list[dict[str, str]]] = {}
    for err in cand_eval.structured_errors:
        errs_by_tid.setdefault(str(err.get("task_id", "")), []).append(err)

    focused_list = [tid for tid in focused_task_ids if tid in cand_eval.verdicts]
    if focused_list:
        lines.append(f"=== FOCUSED TARGET TASKS (shape={focused_shape or 'target'}) ===")
        for tid in focused_list:
            v = cand_eval.verdicts[tid]
            t_errs = errs_by_tid.get(tid, [])
            raw_sol = cand_eval.raw_solutions.get(tid)
            if v.passed:
                lines.append(f"- Focused task {tid}: PASSED")
            elif t_errs:
                e0 = t_errs[0]
                lines.append(
                    f"- Focused task {tid} ({e0.get('input_shape')}): EXCEPTION in {e0.get('strategy_name')} -> "
                    f"{e0.get('exc_type')}: {e0.get('msg')}"
                )
            elif not raw_sol:
                lines.append(
                    f"- Focused task {tid}: Synthesizer returned None (no candidate emitted on this focused task; "
                    f"inspect the input pattern and ensure your strategy returns a valid general rule)."
                )
            else:
                pub = v.to_public_train_feedback()
                lines.append(
                    f"- Focused task {tid}: Candidate FAILED verification -> {json.dumps(pub, ensure_ascii=False)[:320]}"
                )
                lines.append(f"  Emitted code head: {raw_sol.strip()[:260]}")

    # Secondary summary of other failed Tier 0-1 tasks (excluding already-shown focused tasks)
    focused_set = set(focused_list)
    other_lines: list[str] = []
    for tid, v in cand_eval.verdicts.items():
        if v.passed or tid in focused_set:
            continue
        pub = v.to_public_train_feedback()
        other_lines.append(f"- Other train task {tid}: {json.dumps(pub, ensure_ascii=False)[:220]}")
        if len(other_lines) >= 2:
            break
    if other_lines:
        lines.append("=== OTHER UNSOLVED TRAIN TASKS (for context) ===")
        lines.extend(other_lines)

    return "\n".join(lines)


def _is_sleep_generation(gen: int, total_generations: int, sleep_interval: int) -> bool:
    """Deterministic Wake/Sleep generation schedule (IDENTICAL across `causal_llm` & `random_mutation_dgm_like`)."""
    if sleep_interval <= 0:
        return False
    return (gen % sleep_interval == 0) or (gen == total_generations and total_generations >= 3)


class RSIEngine:
    """Phase R1a v2 Wake-Sleep Zero-Base Dual-Genome Evolution Engine (`G_0 -> G_1 -> ... -> G_k`)."""

    def __init__(
        self,
        *,
        judge: ConstitutionalJudge | None = None,
        integrity_guard: ConstitutionalIntegrityGuard | None = None,
        executor: ToolExecutionProtocol | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self.integrity_guard = integrity_guard if integrity_guard is not None else ConstitutionalIntegrityGuard(self.repo_root)
        self.executor = executor if executor is not None else ToolExecutionProtocol()
        self.judge = judge if judge is not None else ConstitutionalJudge(
            executor=self.executor, integrity_guard=self.integrity_guard, enable_z3=True
        )
        self.seed_concept_code, self.seed_solver_code = load_seed_genome_codes(self.repo_root)
        self.seed_concept_fns = set(extract_top_level_functions(self.seed_concept_code))

    def synthesize_with_genome_isolated(
        self,
        concept_lib_code: str,
        solver_genome_code: str,
        tasks: Sequence[ArenaTask],
        *,
        timeout_sec: float = 15.0,
    ) -> tuple[bool, dict[str, str | None], dict[str, set[str]], list[dict[str, str]], str]:
        """Run a dual-genome's `synthesize_solution` strictly inside an OS-isolated Win32 Job Object sandbox."""
        ok_c, r_c = audit_rsi_candidate_ast(concept_lib_code, allow_concept_lib=False, forbid_memorization=True)
        if not ok_c:
            return False, {}, {}, [], f"concept_ast:{r_c}"

        adapted_solver = _adapt_seed_solver_for_isolated_worker(solver_genome_code)
        ok_s, r_s = audit_rsi_candidate_ast(adapted_solver, allow_concept_lib=True, forbid_memorization=True)
        if not ok_s:
            return False, {}, {}, [], f"solver_ast:{r_s}"

        blind_views = [t.view.to_blind_prompt_dict() for t in tasks]
        res = self.executor.execute_python_json(
            _GENOME_SYNTH_WORKER,
            payload={
                "concept_lib_code": concept_lib_code,
                "solver_genome_code": adapted_solver,
                "blind_views": blind_views,
            },
            policy=SandboxPolicy(
                timeout_sec=float(timeout_sec),
                max_memory_mb=512,
                max_processes=2,
                max_retries=1,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if not res.ok or not res.parsed_json or not res.parsed_json.get("ok"):
            err = (res.parsed_json or {}).get("error") if res.parsed_json else (res.stderr or res.shield_reason or "synth_fail")
            return False, {}, {}, [], str(err)[:200]
        raw_traced = res.parsed_json.get("traced_calls") or {}
        traced = {str(k): set(str(x) for x in v) for k, v in raw_traced.items()}
        structured_errs = [
            {
                "task_id": str(e.get("task_id", "")),
                "input_shape": str(e.get("input_shape", "unknown")),
                "strategy_name": str(e.get("strategy_name", "unknown")),
                "exc_type": str(e.get("exc_type", "Exception")),
                "msg": str(e.get("msg", ""))[:140],
            }
            for e in (res.parsed_json.get("structured_errors") or [])
            if isinstance(e, dict)
        ]
        err_summary = "; ".join(
            f"{e['task_id']}({e['input_shape']})/{e['strategy_name']}={e['exc_type']}:{e['msg'][:60]}"
            for e in structured_errs[:3]
        )
        return True, dict(res.parsed_json.get("solutions") or {}), traced, structured_errs, err_summary

    def evaluate_genome_on_tasks(
        self,
        concept_lib_code: str,
        solver_genome_code: str,
        tasks: Sequence[ArenaTask],
        *,
        check_constitution: bool = False,
    ) -> GenomeEvalBundle:
        """Synthesize solutions in isolation and grade them via `ConstitutionalJudge`."""
        gid = compute_genome_id(concept_lib_code, solver_genome_code)
        ok_syn, sol_map, traced_calls, structured_errs, syn_err = self.synthesize_with_genome_isolated(
            concept_lib_code, solver_genome_code, tasks
        )

        verdicts: dict[str, VerificationVerdict] = {}
        solved_ids: list[str] = []
        valid_solutions: dict[str, str] = {}

        for task in tasks:
            tid = task.view.task_id
            cand = sol_map.get(tid) if ok_syn else None
            if not cand:
                verdicts[tid] = VerificationVerdict(
                    task_id=tid,
                    tier=task.view.tier,
                    passed=False,
                    failure_category=FailureCategory.EXPRESSIVITY_GAP if ok_syn else FailureCategory.SYNTAX_OR_SHIELD,
                    train_passed=0,
                    train_total=len(task.view.train_examples),
                    ood_passed=0,
                    ood_total=len(task.oracle.ood_cases),
                    complexity_passed=0,
                    complexity_total=len(task.oracle.complexity_cases),
                    edge_passed=0,
                    edge_total=len(task.oracle.edge_cases),
                    os_job_isolated=True,
                    shield_reason="" if ok_syn else syn_err,
                )
                continue
            v = self.judge.verify_candidate(
                task,
                cand,
                concept_lib_code=concept_lib_code,
                check_constitution=check_constitution,
            )
            verdicts[tid] = v
            if v.passed:
                solved_ids.append(tid)
                valid_solutions[tid] = cand

        new_fns = [f for f in extract_top_level_functions(concept_lib_code) if f not in self.seed_concept_fns]
        per_fn_tasks: dict[str, set[str]] = {f: set() for f in new_fns}
        for tid, sol_src in valid_solutions.items():
            for f in count_concept_references(sol_src, new_fns):
                per_fn_tasks[f].add(tid)
            for f in traced_calls.get(tid, ()):
                if f in per_fn_tasks:
                    per_fn_tasks[f].add(tid)
        reuse_map = {f: len(tids) for f, tids in per_fn_tasks.items()}

        unsolved_pen = 220.0
        mdl_total = (
            float(ast_node_complexity(concept_lib_code))
            + float(ast_node_complexity(_adapt_seed_solver_for_isolated_worker(solver_genome_code)))
            + sum(
                float(ast_node_complexity(valid_solutions[t.view.task_id]))
                if t.view.task_id in valid_solutions
                else unsolved_pen
                for t in tasks
            )
        )
        rate = len(solved_ids) / len(tasks) if tasks else 0.0
        return GenomeEvalBundle(
            genome_id=gid,
            solved_ids=solved_ids,
            pass_rate=rate,
            solutions=valid_solutions,
            verdicts=verdicts,
            mdl_total_nodes=mdl_total,
            concept_reuse_map=reuse_map,
            traced_task_calls=traced_calls,
            strategy_errors=[syn_err] if syn_err else [],
            structured_errors=structured_errs,
            raw_solutions=sol_map if ok_syn else {},
        )

    def build_ablations(self, evolved: GenomeRecord) -> dict[str, GenomeRecord]:
        """Gate 3 Stepping-Stone Ablations: strip ONLY concept_lib OR ONLY solver_genome mutations from G_k."""
        no_concept_id = compute_genome_id(self.seed_concept_code, evolved.solver_genome_code)
        no_solver_id = compute_genome_id(evolved.concept_lib_code, self.seed_solver_code)
        return {
            "ablation_no_concept_lib": GenomeRecord(
                genome_id=no_concept_id,
                generation=evolved.generation,
                parent_id=evolved.genome_id,
                concept_lib_code=self.seed_concept_code,
                solver_genome_code=evolved.solver_genome_code,
                introduced_concepts=(),
                mutation_kind="ablation_no_concept_lib",
                failure_target="ABLATION",
                train_solved_ids=(),
                train_total=evolved.train_total,
                train_pass_rate=0.0,
                mdl_total_nodes=float(ast_node_complexity(self.seed_concept_code)),
                strategy_signature=evolved.strategy_signature,
                proposer_source="ablation",
            ),
            "ablation_no_solver_mut": GenomeRecord(
                genome_id=no_solver_id,
                generation=evolved.generation,
                parent_id=evolved.genome_id,
                concept_lib_code=evolved.concept_lib_code,
                solver_genome_code=self.seed_solver_code,
                introduced_concepts=evolved.introduced_concepts,
                mutation_kind="ablation_no_solver_mut",
                failure_target="ABLATION",
                train_solved_ids=(),
                train_total=evolved.train_total,
                train_pass_rate=0.0,
                mdl_total_nodes=float(ast_node_complexity(evolved.concept_lib_code)),
                strategy_signature="seed",
                proposer_source="ablation",
            ),
        }

    def _make_child_record(
        self,
        *,
        parent: GenomeRecord,
        prop: MutationProposal,
        concept_code: str,
        solver_code: str,
        cand_eval: GenomeEvalBundle,
        gen: int,
        train_total: int,
        authored_concepts_override: tuple[str, ...] | None = None,
    ) -> GenomeRecord:
        introduced = tuple(
            f for f in extract_top_level_functions(concept_code) if f not in self.seed_concept_fns
        )
        all_strats = tuple(extract_evolved_strategy_names(solver_code))
        add_c = prop.authored_concepts if authored_concepts_override is None else authored_concepts_override
        llm_c = tuple(
            sorted(set(parent.llm_authored_concepts) | (set(add_c) if prop.is_llm_authored else set()))
        )
        llm_s = tuple(
            sorted(set(parent.llm_authored_strategies) | (set(prop.authored_strategies) if prop.is_llm_authored else set()))
        )
        total_evolved_units = len(introduced) + len(all_strats)
        llm_units = len([x for x in introduced if x in llm_c]) + len([x for x in all_strats if x in llm_s])
        llm_ratio = round(llm_units / total_evolved_units, 4) if total_evolved_units > 0 else 0.0

        return GenomeRecord(
            genome_id=cand_eval.genome_id,
            generation=gen,
            parent_id=parent.genome_id,
            concept_lib_code=concept_code,
            solver_genome_code=solver_code,
            introduced_concepts=introduced,
            mutation_kind=prop.mutation_kind,
            failure_target=prop.failure_target,
            train_solved_ids=tuple(cand_eval.solved_ids),
            train_total=train_total,
            train_pass_rate=cand_eval.pass_rate,
            mdl_total_nodes=cand_eval.mdl_total_nodes,
            concept_reuse_map=cand_eval.concept_reuse_map,
            strategy_signature=prop.strategy_signature,
            proposer_source=prop.proposer_source,
            llm_authored_concepts=llm_c,
            llm_authored_strategies=llm_s,
            llm_authored_ratio=llm_ratio,
            notes=prop.notes,
        )

    def _evaluate_and_gate_candidate(
        self,
        *,
        parent: GenomeRecord,
        parent_eval: GenomeEvalBundle,
        prop: MutationProposal,
        train_tasks: Sequence[ArenaTask],
        phase: str,
        focused_task_ids: Sequence[str] = (),
    ) -> tuple[bool, str, str, GenomeEvalBundle | None, str, str, tuple[str, ...] | None]:
        """Evaluate a candidate strictly on Tier 0-1 and apply Wake-Sleep + Gate 1 MDL gating.

        P2-A: Classifies `runtime_exception` ONLY when an exception actually occurred on a focused/relevant
        unsolved task (NEVER misclassifying harmless cross-shape skips on already-solved or non-focused tasks).
        """
        if not prop.ast_ok:
            return False, "ast_invalid", f"ast_invalid:{prop.ast_error}", None, prop.concept_lib_code, prop.solver_genome_code, None

        cand_eval = self.evaluate_genome_on_tasks(prop.concept_lib_code, prop.solver_genome_code, train_tasks)
        parent_solved_set = set(parent_eval.solved_ids)
        cand_solved_set = set(cand_eval.solved_ids)
        focused_set = set(focused_task_ids)

        def _has_relevant_runtime_exception() -> bool:
            if focused_set:
                return any(e.get("task_id") in focused_set for e in cand_eval.structured_errors)
            unsolved_tids = set(cand_eval.verdicts.keys()) - cand_solved_set
            # If no focused tasks (e.g., blind random control), count exception ONLY if EVERY unsolved task errored
            # (not merely cross-shape skips when other unsolved tasks cleanly returned None or a candidate).
            errored_unsolved = {e.get("task_id") for e in cand_eval.structured_errors if e.get("task_id") in unsolved_tids}
            return bool(unsolved_tids) and len(errored_unsolved) == len(unsolved_tids)

        old_fns = set(extract_top_level_functions(parent.concept_lib_code))
        new_fns = [f for f in extract_top_level_functions(prop.concept_lib_code) if f not in old_fns]

        # 1. Zero-regression guard on already solved train tasks
        if not parent_solved_set.issubset(cand_solved_set):
            lost = sorted(parent_solved_set - cand_solved_set)
            lost_errored = any(e.get("task_id") in lost for e in cand_eval.structured_errors)
            bucket = "runtime_exception" if lost_errored else "train_regression"
            return (
                False,
                bucket,
                f"train_regression:lost={lost}",
                cand_eval,
                prop.concept_lib_code,
                prop.solver_genome_code,
                None,
            )

        solved_gain = len(cand_solved_set) - len(parent_solved_set)
        mdl_gain = round(parent_eval.mdl_total_nodes - cand_eval.mdl_total_nodes, 2)

        # 2. If new `concept_lib.py` functions were proposed, ALWAYS enforce strict Gate 1 MDL (`reuse >= 2`)!
        if new_fns:
            mdl_res: MDLGateResult = evaluate_concept_mdl_gate(
                parent.concept_lib_code,
                prop.concept_lib_code,
                task_solutions_before=parent_eval.solutions,
                task_solutions_after=cand_eval.solutions,
                traced_task_calls=cand_eval.traced_task_calls,
                solver_code_before=_adapt_seed_solver_for_isolated_worker(parent.solver_genome_code),
                solver_code_after=_adapt_seed_solver_for_isolated_worker(prop.solver_genome_code),
                min_reuse_tasks=2,
            )
            if mdl_res.accepted:
                return True, "", mdl_res.reason, cand_eval, prop.concept_lib_code, prop.solver_genome_code, None

            min_reuse = min(mdl_res.reused_counts.values()) if mdl_res.reused_counts else 0
            if "adhoc_single_task_abstraction_rejected" in mdl_res.reason:
                rej_bucket = "mdl_reuse_0" if min_reuse == 0 else "mdl_reuse_1"
            else:
                rej_bucket = "mdl_no_compression"

            if phase == "wake" and prop.solver_genome_code != parent.solver_genome_code:
                solo_eval = self.evaluate_genome_on_tasks(parent.concept_lib_code, prop.solver_genome_code, train_tasks)
                solo_set = set(solo_eval.solved_ids)
                if parent_solved_set.issubset(solo_set) and (
                    len(solo_set) > len(parent_solved_set) or solo_eval.mdl_total_nodes < parent_eval.mdl_total_nodes
                ):
                    return (
                        True,
                        "wake_fallback_solver_only",
                        f"wake_solver_only_promoted(concept_held_for_sleep:{mdl_res.reason})",
                        solo_eval,
                        parent.concept_lib_code,
                        prop.solver_genome_code,
                        (),
                    )

            return (
                False,
                rej_bucket,
                mdl_res.reason,
                cand_eval,
                prop.concept_lib_code,
                prop.solver_genome_code,
                None,
            )

        # 3. Sleep phase MUST introduce at least one new reusable `concept_lib.py` abstraction
        if phase == "sleep":
            return (
                False,
                "mdl_reuse_0",
                "sleep_no_new_concept_defined",
                cand_eval,
                prop.concept_lib_code,
                prop.solver_genome_code,
                None,
            )

        # 4. Wake phase with unchanged `concept_lib.py`: promote on +1 train task gain OR strict MDL compression!
        if solved_gain > 0 or mdl_gain > 0.0:
            return (
                True,
                "",
                f"wake_promoted:solved_gain={solved_gain},mdl_gain={mdl_gain}",
                cand_eval,
                prop.concept_lib_code,
                prop.solver_genome_code,
                None,
            )

        bucket = "runtime_exception" if _has_relevant_runtime_exception() else "no_train_gain"
        return (
            False,
            bucket,
            f"no_train_gain:solved={len(cand_solved_set)},mdl_gain={mdl_gain}",
            cand_eval,
            prop.concept_lib_code,
            prop.solver_genome_code,
            None,
        )

    def evolve_on_train(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        mode: str = "causal_llm",
        seed: int = 0,
        generations: int = 8,
        proposals_per_gen: int = 1,
        max_repair_rounds: int = 2,
        sleep_interval: int = 3,
        proposer_backend: str = "ollama",
        ollama_model: str = "qwen3.5:9b",
        agy_model: str = "gemini-3.8-flash-medium",
        codex_model: str = "",
        proposer_timeout: float | None = None,
        mutator: CausalDualMutator | None = None,
    ) -> EvolutionRunResult:
        """Run Wake-Sleep G_0 -> ... -> G_k strictly on TRAIN tasks (Tier 0-1 ONLY; ZERO Hold-out access)."""
        t0 = time.perf_counter()
        self.integrity_guard.assert_integrity()
        rng = random.Random(20261125 + int(seed) * 1009 + sum(ord(c) for c in mode))

        archive = GenomeArchive(max_elites=24)
        resolved_timeout = (
            float(proposer_timeout) if proposer_timeout is not None else default_proposer_timeout(proposer_backend)
        )
        active_mutator = (
            mutator
            if mutator is not None
            else CausalDualMutator(
                mode=mode,
                proposer_backend=proposer_backend,
                ollama_model=ollama_model,
                agy_model=agy_model,
                codex_model=codex_model,
                proposals_per_gen=proposals_per_gen,
                proposer_timeout=resolved_timeout,
            )
        )

        g0_eval = self.evaluate_genome_on_tasks(self.seed_concept_code, self.seed_solver_code, train_tasks)
        g0_rec = GenomeRecord(
            genome_id=g0_eval.genome_id,
            generation=0,
            parent_id=None,
            concept_lib_code=self.seed_concept_code,
            solver_genome_code=self.seed_solver_code,
            introduced_concepts=(),
            mutation_kind="seed",
            failure_target="NONE",
            train_solved_ids=tuple(g0_eval.solved_ids),
            train_total=len(train_tasks),
            train_pass_rate=g0_eval.pass_rate,
            mdl_total_nodes=g0_eval.mdl_total_nodes,
            concept_reuse_map={},
            strategy_signature="seed",
            proposer_source="seed",
            llm_authored_concepts=(),
            llm_authored_strategies=(),
            llm_authored_ratio=0.0,
            notes="initial_seed_g0",
        )
        archive.add(g0_rec)

        eval_cache: dict[str, GenomeEvalBundle] = {g0_rec.genome_id: g0_eval}
        gen_history: list[dict[str, Any]] = [
            {
                "generation": 0,
                "phase": "seed",
                "best_genome_id": g0_rec.genome_id,
                "best_train_pass_rate": g0_rec.train_pass_rate,
                "best_train_solved": len(g0_rec.train_solved_ids),
                "introduced_concepts": [],
                "llm_authored_ratio": 0.0,
                "archive_size": len(archive.records),
            }
        ]

        wake_sleep_stats: dict[str, int] = {
            "wake_proposals": 0,
            "sleep_proposals": 0,
            "sleep_skipped_no_new_wake": 0,
            "repair_triggered": 0,
            "repair_succeeded": 0,
            "wake_promoted": 0,
            "sleep_promoted": 0,
            "wake_fallback_solver_only_promoted": 0,
        }
        rejection_breakdown: dict[str, int] = {
            "proposer_error": 0,
            "parse_empty": 0,
            "merge_syntax_error": 0,
            "no_effective_diff": 0,
            "ast_invalid": 0,
            "runtime_exception": 0,
            "no_train_gain": 0,
            "train_regression": 0,
            "mdl_reuse_0": 0,
            "mdl_reuse_1": 0,
            "mdl_no_compression": 0,
        }
        sample_proposals: list[dict[str, Any]] = []

        mdl_rejections = 0
        mdl_acceptances = 0
        llm_adopted_count = 0
        last_rejection_hint = ""
        has_slept_once = False
        wake_promoted_since_last_sleep = 0
        train_views = [t.view for t in train_tasks]
        n_repairs = max(0, int(max_repair_rounds))

        def _record_sample(entry: dict[str, Any]) -> None:
            if len(sample_proposals) < 12:
                sample_proposals.append(entry)

        for gen in range(1, int(generations) + 1):
            self.integrity_guard.assert_integrity()

            # Determine phase deterministically (IDENTICAL rhythm, redundant-Sleep skip, and final-gen Sleep guarantee for both LLM modes!)
            best_so_far = archive.best_genome()
            scheduled_sleep = _is_sleep_generation(gen, int(generations), int(sleep_interval))
            force_final_sleep = gen == int(generations) and (
                (len(best_so_far.train_solved_ids) >= 2 and len(best_so_far.introduced_concepts) == 0)
                or (len(best_so_far.train_solved_ids) >= 4 and len(best_so_far.introduced_concepts) < 2)
            )
            if mode == "no_llm_pure_search":
                phase = "pure_oe"
                parent = archive.select_parent(rng, strategy="dgm_balanced")
            else:
                if (scheduled_sleep or force_final_sleep) and len(best_so_far.train_solved_ids) >= 2:
                    if (not force_final_sleep) and has_slept_once and wake_promoted_since_last_sleep == 0:
                        # Phase R1a v3: skip redundant Sleep when no new Wake strategy promoted since last Sleep
                        wake_sleep_stats["sleep_skipped_no_new_wake"] += 1
                        phase = "wake"
                        sel_strat = "uniform" if mode == "random_mutation_dgm_like" else "dgm_balanced"
                        parent = archive.select_parent(rng, strategy=sel_strat)
                    else:
                        phase = "sleep"
                        if mode == "causal_llm":
                            parent = best_so_far
                        else:
                            elig = [r for r in archive.elite_records() if len(r.train_solved_ids) >= 2]
                            parent = rng.choice(elig) if elig else best_so_far
                else:
                    phase = "wake"
                    sel_strat = "uniform" if mode == "random_mutation_dgm_like" else "dgm_balanced"
                    parent = archive.select_parent(rng, strategy=sel_strat)

            parent_eval = eval_cache[parent.genome_id]
            diagnosis = (
                diagnose_train_failures(train_views, list(parent_eval.verdicts.values()))
                if mode == "causal_llm"
                else None
            )
            focused_shape = ""
            focused_task_ids: list[str] = []
            if diagnosis is not None and phase == "wake":
                focused_shape, focused_traces = select_focused_train_traces(diagnosis, step_idx=gen, max_tasks=2)
                focused_task_ids = [str(tr["task_id"]) for tr in focused_traces if tr.get("task_id")]

            if mode == "no_llm_pure_search":
                props = active_mutator.propose(
                    parent, diagnosis, rng, step_idx=gen, parent_solutions=parent_eval.solutions, phase="pure_oe"
                )
                for prop in props:
                    wake_sleep_stats["wake_proposals"] += 1
                    acc, rej_b, reason, cand_eval, fc, fs, ac_ovr = self._evaluate_and_gate_candidate(
                        parent=parent,
                        parent_eval=parent_eval,
                        prop=prop,
                        train_tasks=train_tasks,
                        phase="wake",
                    )
                    if acc and cand_eval is not None:
                        if rej_b == "wake_fallback_solver_only":
                            wake_sleep_stats["wake_fallback_solver_only_promoted"] += 1
                        wake_sleep_stats["wake_promoted"] += 1
                        if fc != parent.concept_lib_code:
                            mdl_acceptances += 1
                        child = self._make_child_record(
                            parent=parent,
                            prop=prop,
                            concept_code=fc,
                            solver_code=fs,
                            cand_eval=cand_eval,
                            gen=gen,
                            train_total=len(train_tasks),
                            authored_concepts_override=ac_ovr,
                        )
                        eval_cache[child.genome_id] = cand_eval
                        archive.add(child)
                    else:
                        if rej_b in rejection_breakdown:
                            rejection_breakdown[rej_b] += 1
                        if rej_b.startswith("mdl_"):
                            mdl_rejections += 1
            else:
                # LLM modes (`causal_llm` and fair control `random_mutation_dgm_like`) with identical K <= 1+n_repairs budget
                for k in range(active_mutator.proposals_per_gen):
                    if phase == "sleep":
                        wake_sleep_stats["sleep_proposals"] += 1
                        has_slept_once = True
                        wake_promoted_since_last_sleep = 0
                    else:
                        wake_sleep_stats["wake_proposals"] += 1

                    prev_prop: MutationProposal | None = None
                    repair_feedback = ""
                    round0_solved = len(parent_eval.solved_ids)

                    for r_idx in range(0, n_repairs + 1):
                        if r_idx > 0:
                            wake_sleep_stats["repair_triggered"] += 1

                        prop = active_mutator.propose_one_llm(
                            parent,
                            phase=phase,
                            diagnosis=diagnosis,
                            parent_solutions=parent_eval.solutions,
                            step_idx=gen,
                            attempt_idx=k,
                            repair_round=r_idx,
                            prev_proposal=prev_prop,
                            train_error_feedback=repair_feedback,
                            last_rejection_hint=last_rejection_hint,
                        )
                        if prop is None:
                            if active_mutator.last_call_error:
                                rej_b = "proposer_error"
                                parse_detail = active_mutator.last_call_error[:180]
                                reason_txt = f"proposer_error:{parse_detail}"
                            elif active_mutator.last_parse_bucket in ("merge_syntax_error", "no_effective_diff", "parse_empty"):
                                rej_b = active_mutator.last_parse_bucket
                                parse_detail = active_mutator.last_parse_detail[:180] or rej_b
                                reason_txt = f"{rej_b}:{parse_detail}"
                            else:
                                rej_b = "parse_empty"
                                parse_detail = "empty_or_unparsed"
                                reason_txt = "parse_empty"
                            rejection_breakdown[rej_b] = rejection_breakdown.get(rej_b, 0) + 1
                            # Preserve raw blocks for repair rounds when syntax/diff failed so repair prompt can fix exact error!
                            if active_mutator.last_raw_concept_addition or active_mutator.last_raw_solver_addition:
                                prev_prop = MutationProposal(
                                    concept_lib_code=parent.concept_lib_code,
                                    solver_genome_code=parent.solver_genome_code,
                                    mutation_kind="repair_seed",
                                    failure_target="PARSE_OR_MERGE",
                                    strategy_signature=parent.strategy_signature,
                                    proposer_source=mode,
                                    phase=phase,
                                    raw_concept_addition=active_mutator.last_raw_concept_addition,
                                    raw_solver_addition=active_mutator.last_raw_solver_addition,
                                    is_llm_authored=True,
                                    ast_ok=False,
                                    ast_error=reason_txt,
                                )
                            repair_feedback = (
                                f"Previous output failed at {rej_b} ({parse_detail}). "
                                "Output ONLY valid Python in the two requested fenced blocks (`python:concept_lib_addition` and `python:solver_strategy_addition`)."
                            )
                            last_rejection_hint = reason_txt
                            _record_sample(
                                {
                                    "generation": gen,
                                    "phase": phase,
                                    "repair_round": r_idx,
                                    "status": "rejected",
                                    "bucket": rej_b,
                                    "parse_detail": parse_detail,
                                    "raw_response_excerpt": active_mutator.last_raw_response[:400],
                                    "train_before": len(parent_eval.solved_ids),
                                    "train_after": len(parent_eval.solved_ids),
                                    "reason": reason_txt,
                                }
                            )
                            continue

                        prev_prop = prop
                        acc, rej_b, reason, cand_eval, fc, fs, ac_ovr = self._evaluate_and_gate_candidate(
                            parent=parent,
                            parent_eval=parent_eval,
                            prop=prop,
                            train_tasks=train_tasks,
                            phase=phase,
                            focused_task_ids=focused_task_ids,
                        )
                        if r_idx == 0 and cand_eval is not None:
                            round0_solved = len(cand_eval.solved_ids)

                        if acc and cand_eval is not None:
                            if r_idx > 0:
                                wake_sleep_stats["repair_succeeded"] += 1
                            if phase == "sleep":
                                wake_sleep_stats["sleep_promoted"] += 1
                                mdl_acceptances += 1
                            else:
                                wake_sleep_stats["wake_promoted"] += 1
                                wake_promoted_since_last_sleep += 1
                                if rej_b == "wake_fallback_solver_only":
                                    wake_sleep_stats["wake_fallback_solver_only_promoted"] += 1
                                elif fc != parent.concept_lib_code:
                                    mdl_acceptances += 1

                            child = self._make_child_record(
                                parent=parent,
                                prop=prop,
                                concept_code=fc,
                                solver_code=fs,
                                cand_eval=cand_eval,
                                gen=gen,
                                train_total=len(train_tasks),
                                authored_concepts_override=ac_ovr,
                            )
                            eval_cache[child.genome_id] = cand_eval
                            if archive.add(child) and prop.is_llm_authored:
                                llm_adopted_count += 1
                                last_rejection_hint = ""
                            _record_sample(
                                {
                                    "generation": gen,
                                    "phase": phase,
                                    "repair_round": r_idx,
                                    "status": "accepted",
                                    "bucket": rej_b or "accepted",
                                    "train_before": len(parent_eval.solved_ids),
                                    "train_round0": round0_solved,
                                    "train_after": len(cand_eval.solved_ids),
                                    "reason": reason[:200],
                                    "concept_excerpt": prop.raw_concept_addition[:280],
                                    "solver_excerpt": prop.raw_solver_addition[:400],
                                }
                            )
                            break

                        # Rejected on round `r_idx`: record telemetry & prepare Tier 0-1 focused repair feedback (P2-A)
                        if rej_b in rejection_breakdown:
                            rejection_breakdown[rej_b] += 1
                        if rej_b.startswith("mdl_"):
                            mdl_rejections += 1

                        if cand_eval is None:
                            repair_feedback = f"AST audit failed: {reason}"
                        else:
                            repair_feedback = _build_train_repair_feedback(
                                cand_eval,
                                parent_eval,
                                reason,
                                focused_task_ids=focused_task_ids,
                                focused_shape=focused_shape,
                            )
                        last_rejection_hint = f"{rej_b}: {reason[:180]}"

                        if r_idx == n_repairs or r_idx == 0:
                            focused_errs = [
                                e for e in (cand_eval.structured_errors if cand_eval else [])
                                if (not focused_task_ids) or (e.get("task_id") in focused_task_ids)
                            ]
                            _record_sample(
                                {
                                    "generation": gen,
                                    "phase": phase,
                                    "repair_round": r_idx,
                                    "status": "rejected",
                                    "bucket": rej_b,
                                    "focused_shape": focused_shape,
                                    "focused_task_ids": focused_task_ids,
                                    "train_before": len(parent_eval.solved_ids),
                                    "train_after": len(cand_eval.solved_ids) if cand_eval is not None else 0,
                                    "reason": reason[:200],
                                    "focused_errors": focused_errs[:2],
                                    "concept_excerpt": prop.raw_concept_addition[:240],
                                    "solver_excerpt": prop.raw_solver_addition[:360],
                                }
                            )

            self.integrity_guard.assert_integrity()

            best_now = archive.best_genome()
            gen_history.append(
                {
                    "generation": gen,
                    "phase": phase,
                    "best_genome_id": best_now.genome_id,
                    "best_train_pass_rate": best_now.train_pass_rate,
                    "best_train_solved": len(best_now.train_solved_ids),
                    "introduced_concepts": list(best_now.introduced_concepts),
                    "llm_authored_ratio": best_now.llm_authored_ratio,
                    "archive_size": len(archive.records),
                    "dominant_diagnosis": diagnosis.dominant_category.value if diagnosis is not None else "NONE_BLIND_RANDOM",
                }
            )

        # Explicit Ollama unload at run end (SPEC §5.3 VRAM discipline for BOTH causal_llm & random control!)
        vram_after_unload = -1.0
        ollama_after_unload = -1.0
        if active_mutator.proposer_backend == "ollama" and active_mutator.llm_calls > 0 and active_mutator.mock_llm_fn is None:
            unload_ollama_model(active_mutator.ollama_model)
            vram_after_unload = read_gpu_vram_mb()
            ollama_after_unload = read_ollama_ps_vram_mb()

        best_final = archive.best_genome()
        lineage = archive.lineage_chain(best_final.genome_id)
        return EvolutionRunResult(
            mode=mode,
            seed=seed,
            generations_run=int(generations),
            archive=archive,
            best_genome=best_final,
            lineage=lineage,
            generation_history=gen_history,
            prompt_logs=list(active_mutator.prompt_logs),
            temperature_logs=list(active_mutator.temperature_logs),
            llm_calls=active_mutator.llm_calls,
            llm_valid_ast_count=active_mutator.llm_valid_ast_count,
            llm_adopted_count=llm_adopted_count,
            mdl_rejections=mdl_rejections,
            mdl_acceptances=mdl_acceptances,
            wake_sleep_stats=wake_sleep_stats,
            rejection_breakdown=rejection_breakdown,
            sample_proposals=sample_proposals,
            peak_gpu_vram_mb=active_mutator.peak_gpu_vram_mb,
            peak_ollama_vram_mb=active_mutator.peak_ollama_vram_mb,
            vram_after_unload_mb=vram_after_unload,
            ollama_ps_after_unload_mb=ollama_after_unload,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
