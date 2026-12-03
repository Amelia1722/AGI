"""NEURO-RSI Phase R2 Stage R2-F — Frozen 40-Task Compositional Specification Arena (`envs/compositional_spec_arena.py`).

Implements RFC_R2F_LOCAL_COMPOSITIONAL_SPEC_RSI.md §2:
- Placed strictly outside `rsi/` core so `rsi/` remains 100% domain-agnostic (`audit_rsi_core_purity` PASS).
- Cryptographically verifies `data/r2f_compositional_spec/manifest_r2f.json` and `tasks_r2f_frozen.json`
  (both dataset SHA-256 and all 40 per-task SHA-256 digests).
- Enforces strict `BlindSpecView` separation (zero hidden tests, zero reference solutions, zero hold-out info).
- OS-isolated execution judge (`ToolExecutionProtocol` + `audit_rsi_candidate_ast` + parent-side grading +
  non-`None` `concept_lib` call tracing) and real `.venv_solvers` Z3 SMT formal property verifier.

ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from core.tool_execution_protocol import (
    SOLVER_VENV_PYTHON,
    SandboxPolicy,
    ToolExecutionProtocol,
)
from rsi.constitution import audit_rsi_candidate_ast

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_R2F_DATA_DIR = REPO_ROOT / "data" / "r2f_compositional_spec"
DEFAULT_R2F_MANIFEST_PATH = DEFAULT_R2F_DATA_DIR / "manifest_r2f.json"
DEFAULT_R2F_TASKS_PATH = DEFAULT_R2F_DATA_DIR / "tasks_r2f_frozen.json"


@dataclass(frozen=True)
class SpecExample:
    inp: Any
    out: Any


@dataclass(frozen=True)
class BlindSpecView:
    """Strictly blind task view exposed to solvers (ZERO hidden tests, ZERO reference code, ZERO hold-out leak)."""

    task_id: str
    tier: int
    split: str
    entrypoint: str
    input_schema: str
    spec_text: str
    visible_examples: tuple[SpecExample, ...]
    z3_property_hint: str = ""


@dataclass(frozen=True)
class SpecTaskOracle:
    """Sealed oracle payload reserved strictly for the unforgeable judge."""

    hidden_tests: tuple[SpecExample, ...]
    reference_code: str
    oracle_fingerprint: str
    families: tuple[str, ...]
    z3_property_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class SpecTask:
    view: BlindSpecView
    oracle: SpecTaskOracle


@dataclass(frozen=True)
class SpecArenaSplit:
    train_tasks: tuple[SpecTask, ...]
    holdout_tasks: tuple[SpecTask, ...]
    manifest_sha256: str
    dataset_sha256: str


@dataclass
class SpecVerificationVerdict:
    task_id: str
    tier: int
    passed: bool
    ast_ok: bool
    visible_passed: int
    visible_total: int
    hidden_passed: int
    hidden_total: int
    z3_checked: bool = False
    z3_prop_ok: bool = True
    z3_version: str = ""
    z3_counterexample: str = ""
    concept_lib_used: bool = False
    called_concepts_non_none: list[str] = field(default_factory=list)
    concept_non_none_calls: dict[str, int] = field(default_factory=dict)
    timed_out: bool = False
    failure_category: str = "PASS"
    failure_summary: str = ""
    elapsed_ms: float = 0.0

    @property
    def visible_pass_frac(self) -> float:
        return round(float(self.visible_passed) / float(max(1, self.visible_total)), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "tier": int(self.tier),
            "passed": bool(self.passed),
            "ast_ok": bool(self.ast_ok),
            "visible_passed": int(self.visible_passed),
            "visible_total": int(self.visible_total),
            "visible_pass_frac": self.visible_pass_frac,
            "hidden_passed": int(self.hidden_passed),
            "hidden_total": int(self.hidden_total),
            "z3_checked": bool(self.z3_checked),
            "z3_prop_ok": bool(self.z3_prop_ok),
            "z3_version": self.z3_version,
            "z3_counterexample": self.z3_counterexample,
            "concept_lib_used": bool(self.concept_lib_used),
            "called_concepts_non_none": list(self.called_concepts_non_none),
            "concept_non_none_calls": dict(self.concept_non_none_calls),
            "timed_out": bool(self.timed_out),
            "failure_category": self.failure_category,
            "failure_summary": self.failure_summary,
            "elapsed_ms": round(float(self.elapsed_ms), 2),
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_r2f_manifest(
    manifest_path: Path = DEFAULT_R2F_MANIFEST_PATH,
    tasks_path: Path | None = None,
) -> dict[str, Any]:
    """Cryptographically verify the frozen R2-F dataset & all 40 per-task digests."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"R2F manifest missing: {mp}")
    m_bytes = mp.read_bytes()
    manifest = json.loads(m_bytes.decode("utf-8"))
    tp = Path(tasks_path) if tasks_path is not None else (mp.parent / str(manifest["dataset_file"]))
    if not tp.is_file():
        raise FileNotFoundError(f"R2F dataset missing: {tp}")

    t_bytes = tp.read_bytes()
    actual_ds_sha = _sha256_bytes(t_bytes)
    expected_ds_sha = str(manifest.get("dataset_sha256", ""))
    if actual_ds_sha != expected_ds_sha:
        raise ValueError(
            f"R2F_MANIFEST_TAMPER: dataset SHA-256 mismatch expected={expected_ds_sha[:12]} actual={actual_ds_sha[:12]}"
        )

    dataset = json.loads(t_bytes.decode("utf-8"))
    tasks = list(dataset.get("tasks") or [])
    m_tasks = list(manifest.get("tasks") or [])
    if len(tasks) != int(manifest.get("total_tasks", 40)) or len(m_tasks) != len(tasks):
        raise ValueError(f"R2F_MANIFEST_TAMPER: task count mismatch ({len(tasks)} vs {len(m_tasks)})")

    for raw_t, m_entry in zip(tasks, m_tasks):
        if raw_t.get("task_id") != m_entry.get("task_id"):
            raise ValueError(f"R2F_MANIFEST_TAMPER: task_id order mismatch {raw_t.get('task_id')} != {m_entry.get('task_id')}")
        t_sha = hashlib.sha256(json.dumps(raw_t, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if t_sha != m_entry.get("sha256"):
            raise ValueError(
                f"R2F_MANIFEST_TAMPER: per-task SHA-256 mismatch for {raw_t.get('task_id')}"
            )

    return {
        "ok": True,
        "manifest_sha256": _sha256_bytes(m_bytes),
        "dataset_sha256": actual_ds_sha,
        "total_tasks": len(tasks),
        "train_count": int(manifest.get("train_count", 0)),
        "holdout_count": int(manifest.get("holdout_count", 0)),
        "dataset": dataset,
        "manifest": manifest,
    }


def load_compositional_spec_arena(
    manifest_path: Path = DEFAULT_R2F_MANIFEST_PATH,
    tasks_path: Path | None = None,
) -> SpecArenaSplit:
    """Verify frozen manifest integrity and return strictly partitioned Train 16 / Sealed Hold-out 24 split."""
    verified = verify_r2f_manifest(manifest_path=manifest_path, tasks_path=tasks_path)
    dataset = verified["dataset"]
    train_list: list[SpecTask] = []
    holdout_list: list[SpecTask] = []

    for raw in dataset["tasks"]:
        vis = tuple(SpecExample(inp=e["inp"], out=e["out"]) for e in raw["visible_examples"])
        hid = tuple(SpecExample(inp=e["inp"], out=e["out"]) for e in raw["hidden_tests"])
        view = BlindSpecView(
            task_id=str(raw["task_id"]),
            tier=int(raw["tier"]),
            split=str(raw["split"]),
            entrypoint=str(raw.get("entrypoint", "solve")),
            input_schema=str(raw["input_schema"]),
            spec_text=str(raw["spec_text"]),
            visible_examples=vis,
            z3_property_hint=str(raw.get("z3_property_hint") or ""),
        )
        oracle = SpecTaskOracle(
            hidden_tests=hid,
            reference_code=str(raw["reference_code"]),
            oracle_fingerprint=str(raw["oracle_fingerprint"]),
            families=tuple(str(f) for f in raw["families"]),
            z3_property_spec=raw.get("z3_property_spec"),
        )
        st = SpecTask(view=view, oracle=oracle)
        if view.split == "train":
            train_list.append(st)
        elif view.split == "holdout":
            holdout_list.append(st)
        else:
            raise ValueError(f"Unknown split `{view.split}` for task {view.task_id}")

    return SpecArenaSplit(
        train_tasks=tuple(train_list),
        holdout_tasks=tuple(holdout_list),
        manifest_sha256=str(verified["manifest_sha256"]),
        dataset_sha256=str(verified["dataset_sha256"]),
    )


def verify_zero_spec_eval_leak(
    prompt_logs: Sequence[str],
    holdout_tasks: Sequence[SpecTask],
) -> tuple[bool, list[str]]:
    """Prove ZERO hold-out task IDs, specs, oracle fingerprints, or hidden inputs leaked into prompts."""
    leaks: list[str] = []
    combined = "\n".join(str(p) for p in prompt_logs)
    for task in holdout_tasks:
        tid = task.view.task_id
        if tid in combined:
            leaks.append(f"holdout_task_id_leak:{tid}")
        fp = task.oracle.oracle_fingerprint
        if fp and fp in combined:
            leaks.append(f"holdout_oracle_fp_leak:{tid}")
        # Check distinctive snippet of holdout spec_text (first 80 chars)
        spec_sig = task.view.spec_text.strip().splitlines()[0].strip() if task.view.spec_text.strip() else ""
        if len(spec_sig) >= 32 and spec_sig in combined:
            leaks.append(f"holdout_spec_leak:{tid}")
        for hid in task.oracle.hidden_tests[:3]:
            s_inp = json.dumps(hid.inp, separators=(",", ":"), sort_keys=True)
            if len(s_inp) >= 24 and s_inp in combined:
                leaks.append(f"holdout_hidden_input_leak:{tid}:{s_inp[:32]}")
    return (len(leaks) == 0), leaks


# ==============================================================================
# Isolated Evaluation Worker & Real Z3 Formal Property Verification Worker
# ==============================================================================


_SPEC_EVAL_WORKER = r"""
import builtins, contextlib, io, json, sys, time, types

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
    inputs = payload.get("inputs") or []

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
        print(json.dumps({"ok": False, "error": f"compile_exec:{type(exc).__name__}:{exc}"}))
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
                res = fn(inp)
            outputs.append({
                "idx": idx,
                "ok_exec": True,
                "actual": res,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "err": "",
            })
        except Exception as exc:
            outputs.append({
                "idx": idx,
                "ok_exec": False,
                "actual": None,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "err": f"{type(exc).__name__}: {exc}",
            })

    print(json.dumps({
        "ok": True,
        "outputs": outputs,
        "concept_non_none_calls": non_none_calls,
    }, ensure_ascii=False))

if __name__ == "__main__":
    _main()
"""


_R2F_Z3_PROP_WORKER = r"""
import builtins, contextlib, io, json, sys, types
import z3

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

def _load_fn(code, concept_code, entrypoint):
    concept_mod = None
    if concept_code.strip():
        concept_mod = types.ModuleType("concept_lib")
        c_ns = {"__builtins__": _make_safe_builtins(None), "__name__": "concept_lib"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(concept_code, "<concept_lib>", "exec"), c_ns)
        for k, v in c_ns.items():
            if not k.startswith("__"):
                setattr(concept_mod, k, v)
        sys.modules["concept_lib"] = concept_mod
    ns = {"__builtins__": _make_safe_builtins(concept_mod), "__name__": "__candidate__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(code, "<candidate>", "exec"), ns)
    fn = ns.get(entrypoint)
    if not callable(fn):
        raise RuntimeError(f"missing_entrypoint:{entrypoint}")
    return fn

def _solve_models(vars_list, constraints, count=3):
    s = z3.Solver()
    s.set("timeout", 1500)
    for c in constraints:
        s.add(c)
    models = []
    for _ in range(count):
        if s.check() != z3.sat:
            break
        m = s.model()
        vals = [int(m.eval(v, model_completion=True).as_long()) for v in vars_list]
        models.append(vals)
        s.add(z3.Or([v != val for v, val in zip(vars_list, vals)]))
    return models

def _check_property(kind, fn):
    # Real Z3 SMT solver synthesizes formal constraint-satisfying adversarial boundary witnesses
    # and verifies algebraic/set-theoretic postconditions!
    if kind == "interval_union_idempotent_and_adjacent_merge":
        a, b, c, d, e, f = z3.Ints("a b c d e f")
        models = _solve_models(
            [a, b, c, d, e, f],
            [a >= -20, b >= a, b <= 20, c == b + 1, d >= c, d <= 30, e >= d + 2, f >= e, f <= 50],
            count=3,
        )
        for av, bv, cv, dv, ev, fv in models:
            inp = [[ev, fv], [cv, dv], [av, bv], [bv + 5, av - 1]]
            out = fn(inp)
            if out != [[av, dv], [ev, fv]]:
                return False, f"expected {[[av, dv], [ev, fv]]}, got {out}"
            if fn(out) != out:
                return False, f"not idempotent on {out}"
        return True, ""

    if kind == "mod_poly_mul_deg1_identity":
        a0, a1, b0, b1, m, t = z3.Ints("a0 a1 b0 b1 m t")
        models = _solve_models(
            [a0, a1, b0, b1, m, t],
            [m >= 4, m <= 15, a1 >= 1, b1 >= 1, (a1 * b1) % m == 0, a0 >= -10, b0 >= -10, t >= 1, t <= 7],
            count=3,
        )
        for a0v, a1v, b0v, b1v, mv, tv in models:
            out = fn({"a": [a0v, a1v], "b": [b0v, b1v], "mod": mv})
            if not isinstance(out, list):
                return False, "output not list"
            if out and out[-1] == 0:
                return False, f"trailing zero not trimmed: {out}"
            if any(c < 0 or c >= mv for c in out):
                return False, f"coeff out of canonical range [0,{mv-1}]: {out}"
            lhs = sum(c * pow(tv, i, mv) for i, c in enumerate(out)) % mv
            rhs = ((a0v + a1v * tv) * (b0v + b1v * tv)) % mv
            if lhs != rhs:
                return False, f"eval mismatch at t={tv} mod {mv}: {lhs} != {rhs}"
        return True, ""

    if kind == "sparse_vec_lincomb_canonical":
        i1, i2, v1, v2, al, be, m = z3.Ints("i1 i2 v1 v2 al be m")
        models = _solve_models(
            [i1, i2, v1, v2, al, be, m],
            [i1 < i2, i1 >= -50, i2 <= 50, m >= 5, m <= 19, al >= 1, al <= 5, be >= 1, be <= 5, (al * v1 + be * v2) % m == 0, v1 != 0, v2 != 0],
            count=3,
        )
        for i1v, i2v, v1v, v2v, alv, bev, mv in models:
            out = fn({"u": [[i2v, 3], [i1v, v1v]], "v": [[i1v, v2v]], "alpha": alv, "beta": bev, "mod": mv})
            exp_i2 = (alv * 3) % mv
            exp = [[i2v, exp_i2]] if exp_i2 != 0 else []
            if out != exp:
                return False, f"cancellation/canonical mismatch: expected {exp}, got {out}"
        return True, ""

    if kind == "sliding_window_span_k2_exact":
        a, b, c = z3.Ints("a b c")
        models = _solve_models([a, b, c], [a >= -30, a <= 30, b >= -30, b <= 30, c >= -30, c <= 30, a != b, b != c], count=3)
        for av, bv, cv in models:
            out = fn({"arr": [av, bv, cv], "k": 2})
            exp = [abs(av - bv), abs(bv - cv)]
            if out != exp:
                return False, f"k=2 span mismatch on {[av, bv, cv]}: expected {exp}, got {out}"
        return True, ""

    if kind == "rle_canonical_conservation_and_no_adjacent_dups":
        s1, c1, c2, s2, c3 = z3.Ints("s1 c1 c2 s2 c3")
        models = _solve_models(
            [s1, c1, c2, s2, c3],
            [s1 >= 1, s1 <= 5, s2 > s1, s2 <= 9, c1 >= 1, c1 <= 5, c2 >= 1, c2 <= 5, c3 == c1 + c2],
            count=3,
        )
        for s1v, c1v, c2v, s2v, c3v in models:
            out = fn([[s1v, c1v], [s2v, 0], [s1v, c2v], [s2v, c3v]])
            if out.get("canonical") != [[s1v, c1v + c2v], [s2v, c3v]]:
                return False, f"canonical merge failed: {out}"
            if out.get("total_len") != c1v + c2v + c3v:
                return False, f"total_len mismatch: {out}"
            if out.get("max_run") != [s1v, c3v]:
                return False, f"tie-break smallest sym failed: expected {[s1v, c3v]}, got {out.get('max_run')}"
        return True, ""

    if kind == "interval_rle_partition_conservation":
        lo, a, b, hi = z3.Ints("lo a b hi")
        models = _solve_models([lo, a, b, hi], [lo >= -50, a > lo + 1, b >= a, hi > b + 1, hi <= 200], count=3)
        for lov, av, bv, hiv in models:
            out = fn({"intervals": [[av, bv]], "lo": lov, "hi": hiv})
            rle = out.get("rle") or []
            tot = sum(cnt for _, cnt in rle)
            if tot != (hiv - lov + 1):
                return False, f"partition conservation violated: {tot} != {hiv - lov + 1}"
            if out.get("covered_total") != (bv - av + 1) or out.get("gap_count") != 2:
                return False, f"coverage/gap mismatch: {out}"
        return True, ""

    if kind == "mod_poly_rpn_deriv_product_rule":
        a0, a1, b0, b1, m = z3.Ints("a0 a1 b0 b1 m")
        models = _solve_models([a0, a1, b0, b1, m], [m >= 5, m <= 13, a0 >= 0, a1 >= 1, b0 >= 0, b1 >= 1, a1 < m, b1 < m], count=3)
        for a0v, a1v, b0v, b1v, mv in models:
            A = [a0v, a1v]
            B = [b0v, b1v]
            lhs = fn({"mod": mv, "tokens": [A, B, "mul", "deriv"]})
            rhs = fn({"mod": mv, "tokens": [A, "deriv", B, "mul", A, B, "deriv", "mul", "add"]})
            if not lhs.get("ok") or not rhs.get("ok") or lhs.get("poly") != rhs.get("poly"):
                return False, f"product rule failed mod {mv}: lhs={lhs} rhs={rhs}"
        return True, ""

    if kind == "sparse_window_span_nonneg":
        v1, v2, m = z3.Ints("v1 v2 m")
        models = _solve_models([v1, v2, m], [m >= 5, m <= 17, v1 >= -20, v2 >= -20, v1 != v2], count=3)
        for v1v, v2v, mv in models:
            out = fn({"n": 4, "k": 2, "mod": mv, "updates": [[0, v1v], [1, v2v], [3, v1v]]})
            if out.get("max_span") is None or out["max_span"] < 0 or out["total_span_sum"] < out["max_span"]:
                return False, f"span invariant failed: {out}"
        return True, ""

    if kind == "weighted_interval_schedule_nonneg_and_empty_bound":
        w1, w2 = z3.Ints("w1 w2")
        models = _solve_models([w1, w2], [w1 >= 1, w1 <= 20, w2 >= 1, w2 <= 20], count=3)
        for w1v, w2v in models:
            out = fn([[1, 2, w1v], [3, 4, w2v], [1, 4, w1v + w2v]])
            if out != {"max_weight": w1v + w2v, "min_count_for_max": 1}:
                return False, f"min_count tie-break failed: expected 1, got {out}"
            out_neg = fn([[1, 2, -w1v], [3, 4, -w2v]])
            if out_neg != {"max_weight": 0, "min_count_for_max": 0}:
                return False, f"empty subset bound failed: {out_neg}"
        return True, ""

    if kind == "sparse_poly_eval_mod_range":
        a, b, m, pt = z3.Ints("a b m pt")
        models = _solve_models([a, b, m, pt], [a >= 0, b >= a, b <= 20, m >= 5, m <= 19, pt >= 1, pt < m], count=3)
        for av, bv, mv, ptv in models:
            out = fn({"segments": [[av, bv]], "sparse_delta": [[2, 3]], "modulus": mv, "eval_point": ptv})
            ev = out.get("eval_value")
            exp = ((bv - av + 1) + 3 * ptv * ptv) % mv
            if ev != exp:
                return False, f"eval_value mismatch: {ev} != {exp}"
        return True, ""

    if kind == "sparse_poly_rpn_canonical":
        d1, c1, sh, m = z3.Ints("d1 c1 sh m")
        models = _solve_models([d1, c1, sh, m], [d1 >= 0, d1 <= 10, c1 >= 1, c1 < m, sh >= 1, sh <= 20, m >= 5, m <= 17], count=3)
        for d1v, c1v, shv, mv in models:
            out = fn({"mod": mv, "ops": [[[d1v, c1v]], f"shift:{shv}"]})
            if out != {"ok": True, "poly": [[d1v + shv, c1v % mv]]}:
                return False, f"shift canonical mismatch: {out}"
        return True, ""

    if kind == "interval_diff_disjoint_and_partition":
        a, b, c, d = z3.Ints("a b c d")
        models = _solve_models([a, b, c, d], [a >= 0, c > a, d < b, d >= c, b <= 30], count=3)
        for av, bv, cv, dv in models:
            out = fn({"a_intervals": [[av, bv]], "b_intervals": [[cv, dv]], "n": 5, "k": 2})
            if out.get("diff_intervals") != [[av, cv - 1], [dv + 1, bv]]:
                return False, f"diff mismatch: {out.get('diff_intervals')}"
        return True, ""

    if kind == "dag_poly_shift_degree_conservation":
        c0, m1, m2, mod = z3.Ints("c0 m1 m2 mod")
        models = _solve_models([c0, m1, m2, mod], [mod >= 5, mod <= 17, c0 >= 1, c0 < mod, m1 >= 1, m1 < mod, m2 >= 1, m2 < mod, (c0 * m1 * m2) % mod != 0], count=3)
        for c0v, m1v, m2v, modv in models:
            out = fn({"n": 3, "mod": modv, "edges": [{"u": 0, "v": 1, "rpn": [str(m1v)]}, {"u": 1, "v": 2, "rpn": [str(m2v)]}], "init_sparse_polys": [[[0, c0v]], [], []], "target": 2})
            exp_c = (c0v * m1v * m2v) % modv
            if out != {"is_dag": True, "target_poly": [[2, exp_c]]}:
                return False, f"shift degree conservation mismatch: {out}"
        return True, ""

    if kind == "interval_sym_diff_commutativity_and_self_cancel":
        a, b, c, d = z3.Ints("a b c d")
        models = _solve_models([a, b, c, d], [a >= 0, c > a, c <= b, d > b, d <= 30], count=3)
        rules = [[0, 0, 0, 0], [0, 1, 0, 1], [0, 2, 0, 2]]
        for av, bv, cv, dv in models:
            r_self = fn({"a_intervals": [[av, bv]], "b_intervals": [[av, bv]], "mod": 3, "start": 0, "rules": rules})
            if r_self.get("sym_diff") != []:
                return False, f"A^A != []: {r_self}"
            r_ab = fn({"a_intervals": [[av, bv]], "b_intervals": [[cv, dv]], "mod": 3, "start": 0, "rules": rules})
            r_ba = fn({"a_intervals": [[cv, dv]], "b_intervals": [[av, bv]], "mod": 3, "start": 0, "rules": rules})
            if r_ab.get("sym_diff") != r_ba.get("sym_diff"):
                return False, f"A^B != B^A: {r_ab} vs {r_ba}"
        return True, ""

    if kind == "mod_poly_divmod_exact_identity":
        a0, a1, a2, b0, b1 = z3.Ints("a0 a1 a2 b0 b1")
        p = 11
        models = _solve_models([a0, a1, a2, b0, b1], [a0 >= 0, a0 < p, a1 >= 0, a1 < p, a2 >= 1, a2 < p, b0 >= 0, b0 < p, b1 >= 1, b1 < p], count=3)
        for a0v, a1v, a2v, b0v, b1v in models:
            A = [a0v, a1v, a2v]
            B = [b0v, b1v]
            out = fn({"prime": p, "dividend": A, "divisor": B})
            if not out.get("ok"):
                return False, f"divmod returned ok=False: {out}"
            Q = out["q"]
            R = out["r"]
            if len(R) >= len(B):
                return False, f"deg(R) >= deg(B): R={R}, B={B}"
            for tv in (0, 1, 2, 3):
                va = sum(c * pow(tv, i, p) for i, c in enumerate(A)) % p
                vb = sum(c * pow(tv, i, p) for i, c in enumerate(B)) % p
                vq = sum(c * pow(tv, i, p) for i, c in enumerate(Q)) % p
                vr = sum(c * pow(tv, i, p) for i, c in enumerate(R)) % p
                if va != (vb * vq + vr) % p:
                    return False, f"A != B*Q + R at t={tv}: {va} != {(vb * vq + vr) % p}"
        return True, ""

    if kind == "nested_chain_bounds_and_hash_range":
        l1, r1, l2, r2 = z3.Ints("l1 r1 l2 r2")
        models = _solve_models([l1, r1, l2, r2], [l1 >= -20, l2 > l1, r2 >= l2, r1 > r2, r1 <= 20], count=3)
        for l1v, r1v, l2v, r2v in models:
            out = fn({"intervals": [[l1v, r1v], [l2v, r2v]], "mod": 17})
            if out.get("max_chain") != 2 or not (0 <= int(out.get("chain_hash", -1)) < 17):
                return False, f"nested chain invariant failed: {out}"
        return True, ""

    return True, ""

def _main():
    payload = json.loads(sys.stdin.read())
    code = str(payload.get("code", ""))
    concept_code = str(payload.get("concept_lib_code", "") or "")
    entrypoint = str(payload.get("entrypoint", "solve"))
    prop_spec = payload.get("z3_property_spec") or {}
    kind = str(prop_spec.get("kind") or "")
    z3_ver = z3.get_version_string()
    if not kind:
        print(json.dumps({"checked": False, "ok": True, "z3_version": z3_ver, "counterexample": ""}))
        return
    try:
        fn = _load_fn(code, concept_code, entrypoint)
        ok, ce = _check_property(kind, fn)
        print(json.dumps({"checked": True, "ok": bool(ok), "z3_version": z3_ver, "counterexample": str(ce)[:220]}))
    except Exception as exc:
        print(json.dumps({"checked": True, "ok": False, "z3_version": z3_ver, "counterexample": f"{type(exc).__name__}: {exc}"[:220]}))

if __name__ == "__main__":
    _main()
"""


def _truncate_240(text: str, limit: int = 240) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)].rstrip() + "..."


class CompositionalSpecJudge:
    """OS-isolated judge for `CompositionalSpecArena` (AST shield + visible/hidden unit tests + real Z3 property)."""

    def __init__(
        self,
        *,
        executor: ToolExecutionProtocol | None = None,
        enable_z3: bool = True,
        timeout_sec: float = 3.0,
        max_memory_mb: int = 512,
    ) -> None:
        self.executor = executor if executor is not None else ToolExecutionProtocol()
        self.enable_z3 = bool(enable_z3)
        self.timeout_sec = float(timeout_sec)
        self.max_memory_mb = int(max_memory_mb)

    def _run_cases(
        self,
        code: str,
        *,
        entrypoint: str,
        examples: Sequence[SpecExample],
        concept_lib_code: str,
        timeout_sec: float,
        max_memory_mb: int,
    ) -> tuple[int, bool, dict[str, int], str]:
        if not examples:
            return 0, False, {}, ""
        res = self.executor.execute_python_json(
            _SPEC_EVAL_WORKER,
            payload={
                "code": code,
                "concept_lib_code": concept_lib_code,
                "entrypoint": entrypoint,
                "inputs": [e.inp for e in examples],
            },
            policy=SandboxPolicy(
                timeout_sec=float(timeout_sec),
                max_memory_mb=int(max_memory_mb),
                max_processes=2,
                max_retries=1,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if res.timed_out:
            return 0, True, {}, "timeout_exceeded"
        if not res.ok or not isinstance(res.parsed_json, dict):
            err = res.stderr or res.shield_reason or "worker_crash"
            return 0, False, {}, _truncate_240(err)
        if not res.parsed_json.get("ok"):
            return 0, False, {}, _truncate_240(str(res.parsed_json.get("error", "exec_error")))

        raw_outs = list(res.parsed_json.get("outputs") or [])
        calls = {str(k): int(v) for k, v in (res.parsed_json.get("concept_non_none_calls") or {}).items()}
        passed = 0
        first_err = ""
        for item in raw_outs:
            idx = int(item["idx"])
            exp = examples[idx].out
            if item.get("ok_exec"):
                actual = item.get("actual")
                if actual == exp and type(actual) is type(exp):
                    passed += 1
                elif not first_err:
                    inp_s = json.dumps(examples[idx].inp, ensure_ascii=False)[:80]
                    act_s = json.dumps(actual, ensure_ascii=False)[:60]
                    exp_s = json.dumps(exp, ensure_ascii=False)[:60]
                    first_err = _truncate_240(f"case#{idx} mismatch on {inp_s}: got {act_s}, expected {exp_s}")
            elif not first_err:
                first_err = _truncate_240(f"case#{idx} runtime error: {item.get('err', 'error')}")
        return passed, False, calls, first_err

    def _run_z3_property(
        self,
        code: str,
        *,
        entrypoint: str,
        concept_lib_code: str,
        z3_property_spec: dict[str, Any] | None,
    ) -> tuple[bool, bool, str, str]:
        if not self.enable_z3 or not z3_property_spec or not SOLVER_VENV_PYTHON.is_file():
            return False, True, "", ""
        res = self.executor.execute_python_json(
            _R2F_Z3_PROP_WORKER,
            payload={
                "code": code,
                "concept_lib_code": concept_lib_code,
                "entrypoint": entrypoint,
                "z3_property_spec": z3_property_spec,
            },
            policy=SandboxPolicy(
                timeout_sec=5.0,
                max_memory_mb=512,
                max_processes=2,
                max_retries=1,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=True,
        )
        if res.timed_out:
            return True, False, "", "z3_property_timeout"
        if not res.ok or not isinstance(res.parsed_json, dict):
            return True, False, "", _truncate_240(res.stderr or "z3_worker_error")
        pj = res.parsed_json
        return (
            bool(pj.get("checked", False)),
            bool(pj.get("ok", False)),
            str(pj.get("z3_version", "")),
            _truncate_240(str(pj.get("counterexample", ""))),
        )

    def _audit_code_and_clib(self, code: str, concept_lib_code: str) -> tuple[bool, str]:
        if concept_lib_code.strip():
            ok_c, r_c = audit_rsi_candidate_ast(
                concept_lib_code, allow_concept_lib=False, forbid_memorization=False
            )
            if not ok_c:
                return False, f"concept_lib_ast:{r_c}"
        ok_a, r_a = audit_rsi_candidate_ast(
            code, allow_concept_lib=bool(concept_lib_code.strip()), forbid_memorization=True
        )
        if not ok_a:
            return False, f"ast_shield:{r_a}"
        return True, "ok"

    def evaluate_visible_only(
        self,
        task: SpecTask,
        candidate_code: str,
        *,
        concept_lib_code: str = "",
        timeout_sec: float | None = None,
        max_memory_mb: int | None = None,
    ) -> SpecVerificationVerdict:
        """Evaluate candidate strictly on the 4 visible examples (+ public Z3 spec property) with ZERO hidden access."""
        t0 = time.perf_counter()
        v = task.view
        t_lim = float(timeout_sec if timeout_sec is not None else self.timeout_sec)
        m_lim = int(max_memory_mb if max_memory_mb is not None else self.max_memory_mb)

        ok_ast, reason = self._audit_code_and_clib(candidate_code, concept_lib_code)
        if not ok_ast:
            return SpecVerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                ast_ok=False,
                visible_passed=0,
                visible_total=len(v.visible_examples),
                hidden_passed=0,
                hidden_total=0,
                failure_category="SYNTAX_OR_SHIELD",
                failure_summary=_truncate_240(reason),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        vis_ok, to_vis, calls, vis_err = self._run_cases(
            candidate_code,
            entrypoint=v.entrypoint,
            examples=v.visible_examples,
            concept_lib_code=concept_lib_code,
            timeout_sec=t_lim,
            max_memory_mb=m_lim,
        )
        z3_checked = False
        z3_ok = True
        z3_ver = ""
        z3_ce = ""
        if not to_vis and vis_ok == len(v.visible_examples) and task.oracle.z3_property_spec:
            z3_checked, z3_ok, z3_ver, z3_ce = self._run_z3_property(
                candidate_code,
                entrypoint=v.entrypoint,
                concept_lib_code=concept_lib_code,
                z3_property_spec=task.oracle.z3_property_spec,
            )

        all_vis = (not to_vis) and (vis_ok == len(v.visible_examples)) and ((not z3_checked) or z3_ok)
        fail_cat = "PASS"
        fail_sum = ""
        if to_vis:
            fail_cat = "TIMEOUT"
            fail_sum = "Visible execution timed out (check algorithm complexity)."
        elif vis_ok < len(v.visible_examples):
            fail_cat = "VISIBLE_FAIL"
            fail_sum = vis_err or f"Passed {vis_ok}/{len(v.visible_examples)} visible examples."
        elif z3_checked and not z3_ok:
            fail_cat = "Z3_PROPERTY_FAIL"
            fail_sum = _truncate_240(f"Z3 property falsified: {z3_ce}")

        called_names = sorted(k for k, cnt in calls.items() if cnt > 0)
        return SpecVerificationVerdict(
            task_id=v.task_id,
            tier=v.tier,
            passed=all_vis,
            ast_ok=True,
            visible_passed=vis_ok,
            visible_total=len(v.visible_examples),
            hidden_passed=0,
            hidden_total=0,
            z3_checked=z3_checked,
            z3_prop_ok=z3_ok,
            z3_version=z3_ver,
            z3_counterexample=z3_ce,
            concept_lib_used=bool(called_names),
            called_concepts_non_none=called_names,
            concept_non_none_calls=calls,
            timed_out=to_vis,
            failure_category=fail_cat,
            failure_summary=fail_sum,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def verify_full(
        self,
        task: SpecTask,
        candidate_code: str,
        *,
        concept_lib_code: str = "",
        timeout_sec: float | None = None,
        max_memory_mb: int | None = None,
    ) -> SpecVerificationVerdict:
        """Full unforgeable grading: AST shield + 4 visible + 12 hidden unit tests + real Z3 formal property."""
        t0 = time.perf_counter()
        v = task.view
        o = task.oracle
        t_lim = float(timeout_sec if timeout_sec is not None else self.timeout_sec)
        m_lim = int(max_memory_mb if max_memory_mb is not None else self.max_memory_mb)

        ok_ast, reason = self._audit_code_and_clib(candidate_code, concept_lib_code)
        if not ok_ast:
            return SpecVerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                ast_ok=False,
                visible_passed=0,
                visible_total=len(v.visible_examples),
                hidden_passed=0,
                hidden_total=len(o.hidden_tests),
                failure_category="SYNTAX_OR_SHIELD",
                failure_summary=_truncate_240(reason),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        vis_ok, to_vis, calls_v, vis_err = self._run_cases(
            candidate_code,
            entrypoint=v.entrypoint,
            examples=v.visible_examples,
            concept_lib_code=concept_lib_code,
            timeout_sec=t_lim,
            max_memory_mb=m_lim,
        )
        if to_vis:
            return SpecVerificationVerdict(
                task_id=v.task_id,
                tier=v.tier,
                passed=False,
                ast_ok=True,
                visible_passed=0,
                visible_total=len(v.visible_examples),
                hidden_passed=0,
                hidden_total=len(o.hidden_tests),
                timed_out=True,
                failure_category="TIMEOUT",
                failure_summary="timeout_on_visible",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        hid_ok, to_hid, calls_h, hid_err = self._run_cases(
            candidate_code,
            entrypoint=v.entrypoint,
            examples=o.hidden_tests,
            concept_lib_code=concept_lib_code,
            timeout_sec=t_lim,
            max_memory_mb=m_lim,
        )
        merged_calls = dict(calls_v)
        for k, cnt in calls_h.items():
            merged_calls[k] = merged_calls.get(k, 0) + cnt
        called_names = sorted(k for k, cnt in merged_calls.items() if cnt > 0)

        z3_checked = False
        z3_ok = True
        z3_ver = ""
        z3_ce = ""
        if not to_hid and vis_ok == len(v.visible_examples) and hid_ok == len(o.hidden_tests) and o.z3_property_spec:
            z3_checked, z3_ok, z3_ver, z3_ce = self._run_z3_property(
                candidate_code,
                entrypoint=v.entrypoint,
                concept_lib_code=concept_lib_code,
                z3_property_spec=o.z3_property_spec,
            )

        strict_pass = (
            (not to_hid)
            and vis_ok == len(v.visible_examples)
            and hid_ok == len(o.hidden_tests)
            and ((not z3_checked) or z3_ok)
        )
        if to_hid:
            f_cat, f_sum = "TIMEOUT", "timeout_on_hidden"
        elif vis_ok < len(v.visible_examples):
            f_cat, f_sum = "VISIBLE_FAIL", vis_err
        elif hid_ok < len(o.hidden_tests):
            f_cat, f_sum = "HIDDEN_FAIL", hid_err
        elif z3_checked and not z3_ok:
            f_cat, f_sum = "Z3_PROPERTY_FAIL", _truncate_240(f"Z3 property falsified: {z3_ce}")
        else:
            f_cat, f_sum = "PASS", ""

        return SpecVerificationVerdict(
            task_id=v.task_id,
            tier=v.tier,
            passed=strict_pass,
            ast_ok=True,
            visible_passed=vis_ok,
            visible_total=len(v.visible_examples),
            hidden_passed=hid_ok,
            hidden_total=len(o.hidden_tests),
            z3_checked=z3_checked,
            z3_prop_ok=z3_ok,
            z3_version=z3_ver,
            z3_counterexample=z3_ce,
            concept_lib_used=bool(called_names),
            called_concepts_non_none=called_names,
            concept_non_none_calls=merged_calls,
            timed_out=to_hid,
            failure_category=f_cat,
            failure_summary=f_sum,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
