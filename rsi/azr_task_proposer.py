"""NEURO-RSI Phase R1-SOAR Layer 2 — AZR Self-Generated Verified Task Proposer (`rsi/azr_task_proposer.py`).

Autonomously constructs and strictly verifies novel inductive tasks WITHOUT ever reading human
benchmark Hold-out tasks (`EvalLeak == 0`, `Overlap == 0`):
- Validates every candidate pure Python `def rule(x): ...` (or `def solve(x): ...`) via:
  1. `audit_rsi_candidate_ast` (blocks unsafe imports, dunders, memorization tables, syntax errors).
  2. Win32 OS-isolated execution (`ToolExecutionProtocol`) testing determinism (2 identical runs),
     fast execution within `max_case_ms`, non-triviality (`>= min_unique_outputs` distinct outputs),
     bounded JSON-safe values, and crash-free execution on extreme OOD inputs.
- Generates diverse verified `ArenaTask` instances (scalar int, variable sequence, multi-dim vectors,
  state transitions) from seed/model-proposed programs and domain-agnostic AST structural perturbations.

ZERO `app/` imports, ZERO `pickle`, ZERO Hold-out inspection, ZERO hardcoded Tier 2/3 oracles.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import random
from typing import Any, Sequence

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.constitution import audit_rsi_candidate_ast
from rsi.task_protocol import (
    ArenaTask,
    BlindTaskView,
    ExamplePair,
    HiddenOracleSpec,
    TaskBudget,
)

# Isolated subprocess worker for deterministic AZR rule verification
_AZR_RULE_WORKER = r"""
import builtins, contextlib, io, json, sys, time

_ALLOWED_MODS = {
    "math", "collections", "itertools", "functools", "bisect", "heapq",
    "fractions", "decimal", "operator", "typing", "dataclasses", "statistics",
    "copy", "re",
}

def _make_builtins():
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
    code = payload["rule_code"]
    train_inputs = payload["train_inputs"]
    ood_inputs = payload["ood_inputs"]
    max_case_ms = float(payload.get("max_case_ms", 200.0))

    ns = {"__builtins__": _make_builtins(), "__name__": "__azr_rule__"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<azr_rule>", "exec"), ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"load_error:{type(exc).__name__}:{str(exc)[:140]}"}))
        return

    fn = ns.get("rule") or ns.get("solve")
    if not callable(fn):
        print(json.dumps({"ok": False, "error": "missing_rule_entrypoint"}))
        return

    def _run_suite(inputs):
        outs = []
        worst_ms = 0.0
        for x in inputs:
            arg = json.loads(json.dumps(x))
            t0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    y = fn(arg)
            except Exception as exc:
                return None, f"runtime_error:{type(exc).__name__}:{str(exc)[:120]}", worst_ms
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if dt_ms > worst_ms:
                worst_ms = dt_ms
            if dt_ms > max_case_ms:
                return None, f"slow_case:{dt_ms:.1f}ms>{max_case_ms:.1f}ms", worst_ms
            cy = _canon_bounded(y)
            if cy is None:
                return None, "invalid_or_unbounded_output", worst_ms
            outs.append(cy)
        return outs, "", worst_ms

    tr1, err1, ms1 = _run_suite(train_inputs)
    if tr1 is None:
        print(json.dumps({"ok": False, "error": f"train1:{err1}"}))
        return
    tr2, err2, _ = _run_suite(train_inputs)
    if tr2 is None or tr1 != tr2:
        print(json.dumps({"ok": False, "error": "nondeterministic_rule"}))
        return
    ood_outs, err_ood, ms_ood = _run_suite(ood_inputs)
    if ood_outs is None:
        print(json.dumps({"ok": False, "error": f"ood:{err_ood}"}))
        return

    print(json.dumps({
        "ok": True,
        "train_outputs": tr1,
        "ood_outputs": ood_outs,
        "max_case_ms": round(max(ms1, ms_ood), 3),
    }))

_main()
"""


def _infer_schema(sample_in: Any, sample_out: Any) -> str:
    def _tname(v: Any) -> str:
        if isinstance(v, int) and not isinstance(v, bool):
            return "int"
        if isinstance(v, list):
            if v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                return "list[int]"
            if len(v) == 2 and isinstance(v[0], list) and isinstance(v[1], int) and not isinstance(v[1], bool):
                return "pair[list[int], int]"
            if v and all(isinstance(x, list) for x in v):
                return "list[list[int]]"
            return "list[int]"
        return "any"

    return f"{_tname(sample_in)} -> {_tname(sample_out)}"


def default_input_suites(rng: random.Random | None = None) -> list[tuple[str, list[Any], list[Any]]]:
    """Domain-agnostic input suites covering scalar, variable sequence, 2D/3D/4D vectors, and state transitions."""
    r = rng if rng is not None else random.Random(20261126)
    scalar_tr = [-4, -2, -1, 0, 1, 2, 3, 5, 7]
    scalar_ood = [-5000, -127, 0, 313, 10000]

    seq_tr = [
        [1],
        [2, 3],
        [-1, 4, 0],
        [3, -2, 5, 1],
        [0, 1, 2, 3, 4],
        [5, 2, 7, 1, 4],
        [-3, -1, -2, 6],
        [4, 4, 1, 9, 2, 3],
    ]
    seq_ood = [
        [],
        [0],
        [r.randint(-30, 30) for _ in range(24)],
        [r.randint(-50, 50) for _ in range(64)],
    ]

    vec2_tr = [
        [2, 5],
        [3, 7],
        [4, 9],
        [6, 11],
        [8, 13],
        [5, 17],
        [9, 19],
        [12, 23],
    ]
    vec2_ood = [[1, 1], [17, 29], [100, 37], [250, 97]]

    vec3_tr = [
        [1, 2, 3],
        [-2, 1, 4],
        [0, 3, -1],
        [2, -1, 5],
        [4, 0, 2],
        [-1, -2, 3],
        [3, 4, -2],
        [5, 1, 1],
    ]
    vec3_ood = [[0, 0, 0], [-20, 15, 7], [40, -11, 23], [100, 50, -30]]

    vec4_tr = [
        [1, 2, -1, 3],
        [-2, 0, 4, 1],
        [3, -1, 2, 0],
        [0, 5, -3, 2],
        [2, 2, 1, -4],
        [-1, 3, 0, 5],
        [4, -2, 3, 1],
        [1, -3, -2, 4],
    ]
    vec4_ood = [
        [0, 0, 0, 0],
        [-25, 12, 30, -7],
        [45, -18, 9, 33],
        [120, -60, 40, -15],
    ]

    state_steps_tr = [
        [[1, 2, 0], 1],
        [[1, 2, 0], 2],
        [[2, 0, 3], 3],
        [[3, 1, 4, 2], 1],
        [[3, 1, 4, 2], 2],
        [[0, 2, 1, 3], 4],
        [[4, 1, 2, 0, 3], 2],
        [[1, 3, 2, 4, 0], 3],
    ]
    state_steps_ood = [
        [[0, 0, 0], 5],
        [[2, 1, 3, 4], 10],
        [[5, 2, 0, 3, 1], 18],
        [[1, 4, 2, 3], 32],
    ]

    return [
        ("int", scalar_tr, scalar_ood),
        ("list_var", seq_tr, seq_ood),
        ("vec2", vec2_tr, vec2_ood),
        ("vec3", vec3_tr, vec3_ood),
        ("vec4", vec4_tr, vec4_ood),
        ("state_steps", state_steps_tr, state_steps_ood),
    ]


def validate_azr_candidate_rule(
    rule_code: str,
    train_inputs: Sequence[Any],
    ood_inputs: Sequence[Any],
    executor: ToolExecutionProtocol | None = None,
    *,
    task_id: str | None = None,
    input_schema: str | None = None,
    timeout_sec: float = 2.0,
    max_case_ms: float = 200.0,
    min_unique_outputs: int = 3,
    holdout_fingerprints: set[str] | frozenset[str] | None = None,
) -> tuple[ArenaTask | None, str]:
    """Strictly verify a candidate rule in OS isolation and construct a verified `ArenaTask` (`tier=1`)."""
    if not rule_code or not rule_code.strip():
        return None, "empty_rule_code"
    if not train_inputs or not ood_inputs:
        return None, "empty_inputs"

    ok_ast, reason_ast = audit_rsi_candidate_ast(rule_code, allow_concept_lib=False, forbid_memorization=True)
    if not ok_ast:
        return None, f"ast_rejected:{reason_ast}"

    runner = executor if executor is not None else ToolExecutionProtocol()
    res = runner.execute_python_json(
        _AZR_RULE_WORKER,
        payload={
            "rule_code": rule_code,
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
        return None, str(pj.get("error") or "rule_rejected")

    tr_outs = pj.get("train_outputs") or []
    ood_outs = pj.get("ood_outputs") or []
    if len(tr_outs) != len(train_inputs) or len(ood_outs) != len(ood_inputs):
        return None, "output_length_mismatch"

    unique_sigs = {json.dumps(y, separators=(",", ":")) for y in tr_outs}
    if len(unique_sigs) < int(min_unique_outputs):
        return None, f"trivial_or_constant_outputs:unique={len(unique_sigs)}<{min_unique_outputs}"

    rule_hash = hashlib.sha256(rule_code.strip().encode("utf-8")).hexdigest()[:12]
    tid = task_id or f"AZR_{rule_hash[:8]}"
    schema = input_schema or _infer_schema(train_inputs[0], tr_outs[0])

    tr_pairs = tuple(ExamplePair(x, y) for x, y in zip(train_inputs, tr_outs))
    ood_pairs = tuple(ExamplePair(x, y) for x, y in zip(ood_inputs, ood_outs))
    view = BlindTaskView(
        task_id=tid,
        tier=1,
        input_schema=schema,
        train_examples=tr_pairs,
        budget=TaskBudget(timeout_sec=float(timeout_sec), max_memory_mb=256, max_case_ms=float(max_case_ms)),
    )

    if holdout_fingerprints is not None and view.train_fingerprint in holdout_fingerprints:
        return None, "holdout_fingerprint_overlap"

    oracle = HiddenOracleSpec(
        task_id=tid,
        tier=1,
        rule_family=f"azr_gen_{rule_hash}",
        ood_cases=ood_pairs,
        edge_cases=ood_pairs[:2],
    )
    return ArenaTask(view=view, oracle=oracle), "ok"


def _normalize_to_rule_entrypoint(code: str) -> str | None:
    """Normalize a verified `def solve(x)` or `def rule(x)` snippet to `def rule(x)` via AST."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    found = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("rule", "solve"):
            node.name = "rule"
            found = True
            break
    if not found:
        return None
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _ast_mutate_constants_and_ops(rule_code: str, rng: random.Random) -> list[str]:
    """Generate domain-agnostic AST structural variants (constant jitter / binary op swap) from a seed rule."""
    try:
        base_tree = ast.parse(rule_code)
    except SyntaxError:
        return []

    variants: list[str] = []
    # 1. Perturb one small integer constant inside the rule body
    const_positions: list[int] = []
    for idx, node in enumerate(ast.walk(base_tree)):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            if abs(node.value) <= 20:
                const_positions.append(idx)

    for _ in range(2):
        if not const_positions:
            break
        target_idx = rng.choice(const_positions)
        delta = rng.choice([-3, -2, -1, 1, 2, 3])
        clone = copy.deepcopy(base_tree)
        for idx, node in enumerate(ast.walk(clone)):
            if idx == target_idx and isinstance(node, ast.Constant) and isinstance(node.value, int):
                new_val = node.value + delta
                if new_val == 0:
                    new_val += 1
                node.value = new_val
                break
        ast.fix_missing_locations(clone)
        src = ast.unparse(clone) + "\n"
        if src != rule_code:
            variants.append(src)

    # 2. Swap one Add <-> Sub or Mult -> Add binary operator
    op_positions: list[int] = []
    for idx, node in enumerate(ast.walk(base_tree)):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            op_positions.append(idx)
    if op_positions:
        target_idx = rng.choice(op_positions)
        clone = copy.deepcopy(base_tree)
        for idx, node in enumerate(ast.walk(clone)):
            if idx == target_idx and isinstance(node, ast.BinOp):
                node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
                break
        ast.fix_missing_locations(clone)
        src = ast.unparse(clone) + "\n"
        if src != rule_code:
            variants.append(src)

    return variants


def propose_azr_tasks_from_programs(
    seed_programs: Sequence[str],
    executor: ToolExecutionProtocol | None = None,
    rng: random.Random | None = None,
    *,
    max_tasks: int = 16,
    holdout_fingerprints: set[str] | frozenset[str] | None = None,
    include_ast_mutations: bool = True,
    timeout_sec: float = 2.0,
) -> list[ArenaTask]:
    """Generate & OS-verify diverse AZR tasks from seed/model programs with zero Hold-out overlap."""
    r = rng if rng is not None else random.Random(20261126)
    runner = executor if executor is not None else ToolExecutionProtocol()
    suites = default_input_suites(r)

    candidate_codes: list[str] = []
    seen_code_hashes: set[str] = set()

    def _enqueue(code: str) -> None:
        norm = _normalize_to_rule_entrypoint(code)
        if not norm:
            return
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if h not in seen_code_hashes:
            seen_code_hashes.add(h)
            candidate_codes.append(norm)

    for prog in seed_programs:
        _enqueue(prog)
        if include_ast_mutations:
            norm = _normalize_to_rule_entrypoint(prog)
            if norm:
                for mut in _ast_mutate_constants_and_ops(norm, r):
                    _enqueue(mut)

    verified_tasks: list[ArenaTask] = []
    seen_fps: set[str] = set()

    for idx, code in enumerate(candidate_codes):
        if len(verified_tasks) >= int(max_tasks):
            break
        for suite_tag, tr_in, ood_in in suites:
            if len(verified_tasks) >= int(max_tasks):
                break
            tid = f"AZR_{suite_tag}_{idx:03d}_{len(verified_tasks):02d}"
            task, reason = validate_azr_candidate_rule(
                code,
                tr_in,
                ood_in,
                executor=runner,
                task_id=tid,
                timeout_sec=timeout_sec,
                holdout_fingerprints=holdout_fingerprints,
            )
            if task is not None and task.view.train_fingerprint not in seen_fps:
                seen_fps.add(task.view.train_fingerprint)
                verified_tasks.append(task)
                break  # One verified shape per distinct rule keeps task set diverse

    return verified_tasks


def filter_azr_frontier_tasks(
    tasks: Sequence[ArenaTask],
    engine: Any,
    *,
    concept_lib_code: str | None = None,
    solver_genome_code: str | None = None,
) -> tuple[list[ArenaTask], list[str]]:
    """Drop AZR tasks that the baseline `G_0` genome already solves trivially, keeping the learning frontier."""
    if not tasks:
        return [], []
    c_code = concept_lib_code if concept_lib_code is not None else engine.seed_concept_code
    s_code = solver_genome_code if solver_genome_code is not None else engine.seed_solver_code
    ev = engine.evaluate_genome_on_tasks(c_code, s_code, list(tasks))
    solved_set = set(ev.solved_ids)
    frontier = [t for t in tasks if t.view.task_id not in solved_set]
    dropped = [t.view.task_id for t in tasks if t.view.task_id in solved_set]
    return frontier, dropped


def build_azr_rule_proposal_prompts(
    seed_programs: Sequence[str],
    rng: random.Random,
    *,
    num_prompts: int = 6,
) -> list[str]:
    """Build strictly domain-agnostic prompts asking a local model to invent novel deterministic pure Python rules."""
    shape_specs = [
        ("scalar integer `x: int -> int`", "def rule(x):\n    ..."),
        ("variable-length integer list `x: list[int] -> int` (handle empty list safely)", "def rule(x):\n    ..."),
        ("4-element integer vector `x: list[int] -> int` (len(x) == 4)", "def rule(x):\n    ..."),
        ("state-step pair `x = [state_list, steps]` returning next `list[int]` or `int`", "def rule(x):\n    state, steps = x[0], x[1]\n    ..."),
        ("2-element integer pair `x = [a, b] -> int`", "def rule(x):\n    a, b = x[0], x[1]\n    ..."),
        ("3-element integer vector `x = [a, b, c] -> int`", "def rule(x):\n    a, b, c = x[0], x[1], x[2]\n    ..."),
    ]
    sample_hint = ""
    if seed_programs:
        chosen = rng.choice(list(seed_programs))
        sample_hint = f"Example style (invent a DIFFERENT non-trivial rule):\n```python\n{chosen.strip()[:220]}\n```\n"

    prompts: list[str] = []
    for i in range(max(1, int(num_prompts))):
        desc, _ = shape_specs[i % len(shape_specs)]
        prompts.append(
            "Propose ONE novel, deterministic, fast pure Python function named `rule(x)` for inductive program synthesis.\n"
            f"Target input/output signature: {desc}\n"
            "Requirements: pure integer arithmetic or sequence/state transformation, non-constant (>= 3 distinct outputs), "
            "no crashes on zero/negative/large inputs, allowed stdlib only (math/itertools/collections/fractions), <= 20 lines.\n"
            f"{sample_hint}"
            "Respond with ONLY a single fenced Python code block defining `def rule(x):`."
        )
    return prompts


def extract_azr_rule_code(raw_text: str) -> str:
    """Extract a pure Python `rule(x)` / `solve(x)` function block from model output."""
    import re

    if not raw_text or not raw_text.strip():
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    cand = blocks[-1].strip() if blocks else raw_text.strip()
    norm = _normalize_to_rule_entrypoint(cand)
    return norm or ""
