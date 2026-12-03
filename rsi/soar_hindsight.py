"""NEURO-RSI Phase R1-SOAR Layer 3 — SOAR Hindsight Relabeling & Replay Archive (`rsi/soar_hindsight.py`).

Turns failed candidate programs into 100% OS-verified training trajectories via Hindsight Relabeling:
- Executes any AST-valid failed candidate `solve(x)` inside Win32 OS isolation (`ToolExecutionProtocol`)
  on `train_inputs` (twice for determinism) and `ood_inputs` (crash-free, bounded JSON-safe outputs).
- If the candidate computes a deterministic, fast, non-trivial mapping (`>= min_unique_outputs`),
  relabels it as the verified hindsight pair `(X, Y') -> candidate_code` where `Y' = [cand(x) for x in X]`.
- Persists mixed replay archives (`verified_success`, `hindsight_relabel`, `syntax_anchor`) strictly
  with ZERO `pickle` (canonical JSONL + SHA-256 integrity manifest proving `CkptExact == True`).

ZERO `app/` imports, ZERO `pickle`, ZERO Hold-out leakage (`EvalLeak == 0`).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.constitution import audit_rsi_candidate_ast

# Isolated subprocess worker for deterministic SOAR hindsight execution & concept_lib call tracing
_HINDSIGHT_WORKER = r"""
import builtins, contextlib, io, json, sys, time, types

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

def _canon_bounded(v, max_abs=10**18, max_len=256):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        if abs(v) > max_abs:
            return None
        return int(v)
    if isinstance(v, (list, tuple)):
        if len(v) > max_len:
            return None
        out = []
        for x in v:
            cx = _canon_bounded(x, max_abs=max_abs, max_len=max_len)
            if cx is None:
                return None
            out.append(cx)
        return out
    return None

def _main():
    payload = json.loads(sys.stdin.read())
    cand_code = payload["candidate_code"]
    concept_code = payload.get("concept_lib_code")
    train_inputs = payload["train_inputs"]
    ood_inputs = payload["ood_inputs"]
    max_case_ms = float(payload.get("max_case_ms", 200.0))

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
            print(json.dumps({"ok": False, "error": f"concept_load:{type(exc).__name__}:{str(exc)[:140]}"}))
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

    ns = {"__builtins__": _make_builtins(concept_mod), "__name__": "__hindsight_cand__"}
    if concept_mod is not None:
        ns["concept_lib"] = concept_mod
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(cand_code, "<hindsight_cand>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"cand_load:{type(exc).__name__}:{str(exc)[:140]}"}))
        return

    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "error": "missing_solve_entrypoint"}))
        return

    def _run_suite(inputs):
        outs = []
        for x in inputs:
            arg = json.loads(json.dumps(x))
            t0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    y = fn(arg)
            except Exception as exc:
                return None, f"runtime_error:{type(exc).__name__}:{str(exc)[:120]}"
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if dt_ms > max_case_ms:
                return None, f"slow_case:{dt_ms:.1f}ms>{max_case_ms:.1f}ms"
            cy = _canon_bounded(y)
            if cy is None:
                return None, "invalid_or_unbounded_output"
            outs.append(cy)
        return outs, ""

    tr1, e1 = _run_suite(train_inputs)
    if tr1 is None:
        print(json.dumps({"ok": False, "error": f"train1:{e1}"}))
        return
    tr2, _ = _run_suite(train_inputs)
    if tr2 is None or tr1 != tr2:
        print(json.dumps({"ok": False, "error": "nondeterministic_candidate"}))
        return
    ood_outs, e_ood = _run_suite(ood_inputs)
    if ood_outs is None:
        print(json.dumps({"ok": False, "error": f"ood:{e_ood}"}))
        return

    print(json.dumps({
        "ok": True,
        "train_outputs": tr1,
        "ood_outputs": ood_outs,
        "traced_calls": sorted(traced_calls),
    }))

_main()
"""


def _compute_traj_id(kind: str, train_examples: Sequence[tuple[Any, Any]], solution_code: str) -> str:
    payload = json.dumps(
        {
            "kind": kind,
            "examples": [[x, y] for x, y in train_examples],
            "code": solution_code.strip(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass(frozen=True)
class SOARTrajectory:
    """Single immutable, strictly verified training trajectory for offline LoRA replay distillation."""

    traj_id: str
    kind: str  # "verified_success" | "hindsight_relabel" | "syntax_anchor"
    task_id: str
    input_schema: str
    train_examples: tuple[tuple[Any, Any], ...]
    solution_code: str
    used_concepts: tuple[str, ...] = ()
    source_generation: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        kind: str,
        task_id: str,
        input_schema: str,
        train_examples: Sequence[tuple[Any, Any]],
        solution_code: str,
        used_concepts: Sequence[str] = (),
        source_generation: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> SOARTrajectory:
        if kind not in ("verified_success", "hindsight_relabel", "syntax_anchor"):
            raise ValueError(f"Unknown SOARTrajectory kind: {kind}")
        ex_tuple = tuple((x, y) for x, y in train_examples)
        tid = _compute_traj_id(kind, ex_tuple, solution_code)
        return cls(
            traj_id=tid,
            kind=kind,
            task_id=str(task_id),
            input_schema=str(input_schema),
            train_examples=ex_tuple,
            solution_code=solution_code.strip(),
            used_concepts=tuple(sorted({str(c) for c in used_concepts if str(c)})),
            source_generation=int(source_generation),
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "traj_id": self.traj_id,
            "kind": self.kind,
            "task_id": self.task_id,
            "input_schema": self.input_schema,
            "train_examples": [[x, y] for x, y in self.train_examples],
            "solution_code": self.solution_code,
            "used_concepts": list(self.used_concepts),
            "source_generation": self.source_generation,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SOARTrajectory:
        return cls(
            traj_id=str(d["traj_id"]),
            kind=str(d["kind"]),
            task_id=str(d["task_id"]),
            input_schema=str(d["input_schema"]),
            train_examples=tuple((pair[0], pair[1]) for pair in d.get("train_examples", [])),
            solution_code=str(d["solution_code"]),
            used_concepts=tuple(str(c) for c in d.get("used_concepts", [])),
            source_generation=int(d.get("source_generation", 0)),
            metadata=dict(d.get("metadata") or {}),
        )


def _collect_scalar_leaves(obj: Any, out: set[Any]) -> None:
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_scalar_leaves(item, out)
    else:
        out.add(obj)


def relabel_failed_candidate_hindsight(
    candidate_code: str,
    train_inputs: Sequence[Any],
    ood_inputs: Sequence[Any],
    executor: ToolExecutionProtocol | None = None,
    *,
    concept_lib_code: str | None = None,
    source_task_id: str = "hindsight_src",
    input_schema: str = "auto",
    timeout_sec: float = 2.0,
    max_case_ms: float = 200.0,
    min_unique_outputs: int = 3,
    source_generation: int = 0,
    forbid_identity: bool = False,
) -> tuple[SOARTrajectory | None, str]:
    """Invert a failed AST-valid candidate `solve(x)` into an OS-verified hindsight pair `(X, Y') -> code`."""
    if not candidate_code or not candidate_code.strip():
        return None, "empty_candidate_code"
    if not train_inputs or not ood_inputs:
        return None, "empty_inputs"

    has_clib = bool(concept_lib_code and concept_lib_code.strip())
    if has_clib:
        ok_c, rc = audit_rsi_candidate_ast(concept_lib_code or "", allow_concept_lib=False, forbid_memorization=True)
        if not ok_c:
            return None, f"concept_ast_rejected:{rc}"

    ok_s, rs = audit_rsi_candidate_ast(candidate_code, allow_concept_lib=has_clib, forbid_memorization=True)
    if not ok_s:
        return None, f"candidate_ast_rejected:{rs}"

    runner = executor if executor is not None else ToolExecutionProtocol()
    res = runner.execute_python_json(
        _HINDSIGHT_WORKER,
        payload={
            "candidate_code": candidate_code,
            "concept_lib_code": concept_lib_code if has_clib else None,
            "train_inputs": list(train_inputs),
            "ood_inputs": list(ood_inputs),
            "max_case_ms": float(max_case_ms),
        },
        policy=SandboxPolicy(
            timeout_sec=float(timeout_sec),
            max_memory_mb=256,
            max_processes=2,
            max_retries=1,
            allow_network=False,
            trusted_solver_worker=True,
        ),
        use_solver_venv=False,
    )
    if not res.ok or not res.parsed_json:
        err = res.stderr or res.shield_reason or "sandbox_exec_failed"
        return None, f"sandbox_failed:{str(err)[:160]}"

    pj = res.parsed_json
    if not pj.get("ok"):
        return None, str(pj.get("error") or "hindsight_exec_failed")

    tr_outs = pj.get("train_outputs") or []
    if len(tr_outs) != len(train_inputs):
        return None, "output_length_mismatch"

    unique_sigs = {json.dumps(y, separators=(",", ":")) for y in tr_outs}
    if len(unique_sigs) < int(min_unique_outputs):
        return None, f"trivial_or_constant_outputs:unique={len(unique_sigs)}<{min_unique_outputs}"

    if forbid_identity:
        canon_inputs = [json.loads(json.dumps(x)) for x in train_inputs]
        if tr_outs == canon_inputs:
            return None, "identity_mapping_rejected"
        if not any(y != x for x, y in zip(canon_inputs, tr_outs)):
            return None, "no_input_changed_rejected"
        leaf_vals: set[Any] = set()
        for y in tr_outs:
            _collect_scalar_leaves(y, leaf_vals)
        if len(leaf_vals) <= 1:
            return None, f"constant_elements_output_rejected:unique_elems={len(leaf_vals)}"

    traced = tuple(str(c) for c in (pj.get("traced_calls") or []))
    pairs = tuple((x, y) for x, y in zip(train_inputs, tr_outs))
    traj = SOARTrajectory.create(
        kind="hindsight_relabel",
        task_id=f"HS_{source_task_id}",
        input_schema=input_schema,
        train_examples=pairs,
        solution_code=candidate_code,
        used_concepts=traced,
        source_generation=source_generation,
        metadata={"unique_outputs": len(unique_sigs), "ood_verified_count": len(ood_inputs)},
    )
    return traj, "ok"


class SOARReplayArchive:
    """Zero-`pickle` JSONL + SHA-256 verified replay archive mixing success, hindsight, and syntax anchors."""

    def __init__(self) -> None:
        self.records: dict[str, SOARTrajectory] = {}
        self.insertion_order: list[str] = []

    def add(self, traj: SOARTrajectory) -> bool:
        if traj.traj_id in self.records:
            return False
        self.records[traj.traj_id] = traj
        self.insertion_order.append(traj.traj_id)
        return True

    def __len__(self) -> int:
        return len(self.records)

    def by_kind(self, kind: str) -> list[SOARTrajectory]:
        return [self.records[tid] for tid in self.insertion_order if self.records[tid].kind == kind]

    def sample_mixed_batch(
        self,
        rng: random.Random,
        batch_size: int,
        *,
        success_ratio: float = 0.50,
        hindsight_ratio: float = 0.35,
        anchor_ratio: float = 0.15,
        prioritize_concept_lib: bool = True,
    ) -> list[SOARTrajectory]:
        """Sample a balanced replay batch across verified success, hindsight, and syntax anchor buckets."""
        n = max(0, int(batch_size))
        if n == 0 or not self.records:
            return []

        succ_pool = self.by_kind("verified_success")
        hs_pool = self.by_kind("hindsight_relabel")
        anc_pool = self.by_kind("syntax_anchor")

        n_succ = int(round(n * success_ratio))
        n_hs = int(round(n * hindsight_ratio))
        n_anc = max(0, n - n_succ - n_hs)

        def _pick(pool: list[SOARTrajectory], k: int, prefer_concepts: bool = False) -> list[SOARTrajectory]:
            if k <= 0 or not pool:
                return []
            if prefer_concepts:
                with_c = [t for t in pool if len(t.used_concepts) > 0]
                without_c = [t for t in pool if len(t.used_concepts) == 0]
                rng.shuffle(with_c)
                rng.shuffle(without_c)
                ordered = with_c + without_c
            else:
                ordered = list(pool)
                rng.shuffle(ordered)
            return ordered[: min(k, len(ordered))]

        chosen: list[SOARTrajectory] = []
        chosen.extend(_pick(succ_pool, n_succ, prefer_concepts=prioritize_concept_lib))
        chosen.extend(_pick(hs_pool, n_hs, prefer_concepts=prioritize_concept_lib))
        chosen.extend(_pick(anc_pool, n_anc, prefer_concepts=False))

        # Backfill up to `n` from any remaining trajectories without duplication
        if len(chosen) < n:
            chosen_ids = {t.traj_id for t in chosen}
            rem = [self.records[tid] for tid in self.insertion_order if tid not in chosen_ids]
            rng.shuffle(rem)
            chosen.extend(rem[: n - len(chosen)])

        return chosen[:n]

    @staticmethod
    def format_sft_examples(trajs: Sequence[SOARTrajectory]) -> list[dict[str, str]]:
        """Format strictly blind `(X, Y) -> solution_code` SFT prompt-completion pairs (`EvalLeak == 0`)."""
        out: list[dict[str, str]] = []
        for t in trajs:
            ex_json = json.dumps([{"input": x, "output": y} for x, y in t.train_examples], separators=(",", ":"))
            concept_note = (
                f"Available concept_lib helpers: {', '.join(t.used_concepts)}\n"
                if t.used_concepts
                else ""
            )
            prompt = (
                "Synthesize a general pure Python function `solve(x)` matching all blind input/output examples.\n"
                f"Schema: {t.input_schema}\n"
                f"{concept_note}"
                f"Examples: {ex_json}\n"
                "```python\n"
            )
            completion = t.solution_code.strip() + "\n```\n"
            out.append({"prompt": prompt, "completion": completion, "traj_id": t.traj_id, "kind": t.kind})
        return out

    def _canonical_lines(self) -> list[str]:
        return [
            json.dumps(self.records[tid].to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            for tid in self.insertion_order
        ]

    def snapshot_hash(self) -> str:
        payload = ("\n".join(self._canonical_lines()) + ("\n" if self.insertion_order else "")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save_jsonl(self, path: str | Path) -> str:
        """Persist replay archive to JSONL + SHA-256 manifest (ZERO `pickle`)."""
        fp = Path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        lines = self._canonical_lines()
        raw = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        fp.write_bytes(raw)

        manifest_path = fp.with_suffix(fp.suffix + ".sha256.json")
        manifest = {
            "format": "soar_replay_jsonl_v1",
            "zero_pickle": True,
            "count": len(lines),
            "sha256": digest,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return digest

    @classmethod
    def load_jsonl(cls, path: str | Path) -> tuple[SOARReplayArchive, str]:
        """Restore replay archive from JSONL and strictly verify its SHA-256 manifest."""
        fp = Path(path)
        raw = fp.read_bytes()
        actual_digest = hashlib.sha256(raw).hexdigest()

        manifest_path = fp.with_suffix(fp.suffix + ".sha256.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = str(manifest.get("sha256", ""))
            if expected and expected != actual_digest:
                raise ValueError(f"SOARReplayArchive SHA-256 mismatch: expected={expected[:16]} actual={actual_digest[:16]}")

        arch = cls()
        text = raw.decode("utf-8")
        for ln in text.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            arch.add(SOARTrajectory.from_dict(json.loads(ln)))
        return arch, actual_digest
