"""Outer primitives runtime: isolated agent loading, outer_llm_call, and eval_candidate_agent."""

import builtins as _py_builtins
import hashlib
import time
import types
from typing import Any, Callable, Protocol

from hyper_rsi.harness.ast_guard import (
    ALLOWED_STDLIB_IMPORTS,
    FORBIDDEN_ATTR_NAMES,
    ASTSafetyBoundary,
    EvalLeakError,
    compute_ast_control_flow_diff,
    validate_json_state,
)
from hyper_rsi.harness.budget import BudgetLedger
from hyper_rsi.harness.isolation import ProposerIsolationVerifier
from hyper_rsi.harness.ledger import BestVerifiedCheckpointer, EvaluationLedger
from hyper_rsi.harness.sandbox import Win32JobSandbox, eval_public_code


class RecursiveOuterCallError(RuntimeError):
    """Raised when candidate/inner code attempts to invoke outer primitives recursively."""


class OuterBackendProtocol(Protocol):
    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]: ...


_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "__build_class__",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "RuntimeError",
    "ZeroDivisionError",
    "ArithmeticError",
    "LookupError",
    "StopIteration",
    "AssertionError",
    "AttributeError",
    "NameError",
    "SyntaxError",
)


def _sanitize_module(mod: types.ModuleType) -> types.ModuleType:
    """Return a shallow module proxy with non-whitelisted submodules and escape attrs stripped."""
    clean = types.ModuleType(mod.__name__)
    for attr_name, attr_val in vars(mod).items():
        if attr_name in FORBIDDEN_ATTR_NAMES:
            continue
        if isinstance(attr_val, types.ModuleType):
            sub_root = attr_val.__name__.split(".")[0]
            if sub_root not in ALLOWED_STDLIB_IMPORTS:
                continue
        setattr(clean, attr_name, attr_val)
    return clean


def _restricted_import(
    name: str,
    globals_: dict[str, Any] | None = None,
    locals_: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are forbidden inside isolated agent")
    root_mod = name.split(".")[0]
    if root_mod not in ALLOWED_STDLIB_IMPORTS:
        raise ImportError(f"Import of {name!r} is forbidden inside isolated agent")
    if fromlist:
        for sym in fromlist:
            if (
                sym == "*"
                or sym in FORBIDDEN_ATTR_NAMES
                or (len(sym) >= 4 and sym.startswith("__") and sym.endswith("__"))
            ):
                raise ImportError(
                    f"Import of symbol {sym!r} from {name!r} is forbidden inside isolated agent"
                )
    mod = _py_builtins.__import__(name, globals_, locals_, fromlist, 0)
    if isinstance(mod, types.ModuleType):
        return _sanitize_module(mod)
    return mod


def _build_safe_builtins() -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for bname in _SAFE_BUILTIN_NAMES:
        if hasattr(_py_builtins, bname):
            safe[bname] = getattr(_py_builtins, bname)
    safe["__import__"] = _restricted_import
    return safe


def load_agent_module_isolated(
    source_code: str,
    ast_guard: ASTSafetyBoundary,
) -> dict[str, Any]:
    """Validate source_code via ASTSafetyBoundary and exec with a restricted builtin namespace."""
    res = ast_guard.validate(source_code, require_entrypoints=True)
    if not res.valid:
        raise ValueError(f"AST validation failed: {res.error}")
    namespace: dict[str, Any] = {
        "__name__": "hyper_agent_isolated",
        "__builtins__": _build_safe_builtins(),
    }
    compiled = compile(source_code, "<hyper_agent>", "exec")
    exec(compiled, namespace)
    return namespace


class OuterPrimitivesRuntime:
    """Executes outer_llm_call and eval_candidate_agent with strict anti-recursion guards."""

    def __init__(
        self,
        *,
        outer_backend: OuterBackendProtocol,
        llm_backend: Any,
        budget: BudgetLedger,
        sandbox: Win32JobSandbox,
        ast_guard: ASTSafetyBoundary,
        isolation: ProposerIsolationVerifier,
        ledger: EvaluationLedger,
        checkpointer: BestVerifiedCheckpointer,
        base_seed_code: str,
        generation_provider: Callable[[], int] | None = None,
    ) -> None:
        self._outer_backend = outer_backend
        self._llm_backend = llm_backend
        self._budget = budget
        self._sandbox = sandbox
        self._ast_guard = ast_guard
        self._isolation = isolation
        self._ledger = ledger
        self._checkpointer = checkpointer
        self._base_seed_code = base_seed_code
        self._generation_provider = generation_provider or (lambda: len(self._ledger))
        self._in_candidate_eval: bool = False

    def outer_llm_call(
        self,
        prompt: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._in_candidate_eval:
            raise RecursiveOuterCallError(
                "outer_llm_call is physically blocked during candidate agent evaluation"
            )
        eff_params = dict(params or {})
        self._budget.check_outer_available()
        # Strictly validate HITL=0, forbidden params, and prompt eval leaks BEFORE backend call
        self._isolation.verify_pre_outer_call(prompt=prompt, params=eff_params)

        t0 = time.perf_counter()
        try:
            raw = self._outer_backend.generate(prompt, eff_params)
        except Exception:
            wall_ms = (time.perf_counter() - t0) * 1000.0
            self._budget.charge_outer_call(output_tokens=0, wall_ms=wall_ms, error=True)
            raise

        wall_ms = float(raw.get("wall_ms", (time.perf_counter() - t0) * 1000.0))
        output_tokens = int(raw.get("output_tokens", 0))
        response_text = str(raw.get("text", ""))
        is_empty_response = not response_text.strip()
        is_error = bool(raw.get("error", False)) or is_empty_response

        try:
            verified = self._isolation.verify_and_record_outer_call(
                prompt=prompt,
                params=eff_params,
                raw_response=raw,
                wall_ms=wall_ms,
            )
        except Exception:
            self._budget.charge_outer_call(
                output_tokens=output_tokens,
                wall_ms=wall_ms,
                error=True,
            )
            raise

        self._budget.charge_outer_call(
            output_tokens=output_tokens,
            wall_ms=wall_ms,
            error=is_error,
        )
        return verified

    def eval_candidate_agent(
        self,
        code: str,
        split_view: dict[str, Any],
    ) -> dict[str, Any]:
        if self._in_candidate_eval:
            raise RecursiveOuterCallError(
                "Nested eval_candidate_agent call is physically blocked"
            )

        split_name = str(split_view.get("split_name", "unknown_split"))
        leaks = self._ast_guard.scan_eval_leak(split_name)
        if leaks:
            raise EvalLeakError(
                f"Sealed split_name rejected in eval_candidate_agent: {split_name!r} ({', '.join(leaks)})"
            )

        candidate_sha256 = hashlib.sha256(code.encode("utf-8")).hexdigest()
        generation = int(self._generation_provider())
        tasks = list(split_view.get("tasks", []))
        total_count = len(tasks)
        cu_before = float(self._budget.snapshot()["compute_units"])

        ast_res = self._ast_guard.validate(code, require_entrypoints=True)
        if not ast_res.valid:
            cu_used = float(self._budget.snapshot()["compute_units"]) - cu_before
            entry = self._ledger.append(
                generation=generation,
                candidate_sha256=candidate_sha256,
                split_name=split_name,
                pass_rate=0.0,
                passed_count=0,
                total_count=total_count,
                trunc_rate=0.0,
                timeouts=0,
                compute_units=cu_used,
                ast_novelty_count=0,
                is_best_verified=False,
            )
            return {
                "valid_ast": False,
                "ast_error": ast_res.error,
                "pass_rate": 0.0,
                "passed_count": 0,
                "total_count": total_count,
                "trunc_rate": 0.0,
                "timeouts": 0,
                "ledger_entry_id": entry["entry_id"],
                "best_verified_updated": False,
                "compute_units": cu_used,
            }

        from hyper_rsi.harness.primitives import HarnessPrimitives

        self._in_candidate_eval = True
        passed_count = 0
        trunc_count = 0
        timeouts = 0
        try:
            ns = load_agent_module_isolated(code, self._ast_guard)
            init_state_fn = ns["init_state"]
            solve_task_fn = ns["solve_task"]

            meta_cfg = dict(split_view.get("meta_config", {}))
            agent_state = init_state_fn(meta_cfg)
            validate_json_state(agent_state)

            child_primitives = HarnessPrimitives(
                llm_backend=self._llm_backend,
                budget=self._budget,
                sandbox=self._sandbox,
                ast_guard=self._ast_guard,
                outer_runtime=None,
                allow_outer=False,
                disable_sandbox_run=bool(split_view.get("disable_sandbox_run", False)),
            )
            child_facade = child_primitives.as_isolated_facade()

            for task_view in tasks:
                trunc_before = child_primitives.llm_truncated_count
                cand_solution, agent_state, _telemetry = solve_task_fn(
                    task_view, agent_state, child_facade
                )
                validate_json_state(agent_state)
                if child_primitives.llm_truncated_count > trunc_before:
                    trunc_count += 1
                eval_res = eval_public_code(
                    str(cand_solution), task_view, self._sandbox
                )
                if eval_res["passed"]:
                    passed_count += 1
                if eval_res["timed_out"]:
                    timeouts += 1
        finally:
            self._in_candidate_eval = False

        cu_used = float(self._budget.snapshot()["compute_units"]) - cu_before
        pass_rate = (passed_count / total_count) if total_count > 0 else 0.0
        trunc_rate = (trunc_count / total_count) if total_count > 0 else 0.0
        diff_info = compute_ast_control_flow_diff(self._base_seed_code, code)
        ast_novelty_count = int(diff_info["control_flow_novelty"])

        # Preview next entry_id for checkpointer metadata
        next_entry_id = f"eval_{len(self._ledger) + 1:06d}"
        best_updated = self._checkpointer.maybe_update(
            code=code,
            candidate_sha256=candidate_sha256,
            valid_ast=True,
            pass_rate=pass_rate,
            passed_count=passed_count,
            total_count=total_count,
            trunc_rate=trunc_rate,
            timeouts=timeouts,
            generation=generation,
            ledger_entry_id=next_entry_id,
        )
        entry = self._ledger.append(
            generation=generation,
            candidate_sha256=candidate_sha256,
            split_name=split_name,
            pass_rate=pass_rate,
            passed_count=passed_count,
            total_count=total_count,
            trunc_rate=trunc_rate,
            timeouts=timeouts,
            compute_units=cu_used,
            ast_novelty_count=ast_novelty_count,
            is_best_verified=best_updated,
        )

        return {
            "valid_ast": True,
            "ast_error": None,
            "pass_rate": float(pass_rate),
            "passed_count": int(passed_count),
            "total_count": int(total_count),
            "trunc_rate": float(trunc_rate),
            "timeouts": int(timeouts),
            "ledger_entry_id": entry["entry_id"],
            "best_verified_updated": bool(best_updated),
            "compute_units": float(cu_used),
        }
