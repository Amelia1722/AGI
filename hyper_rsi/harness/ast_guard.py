"""AST safety boundary, eval-leak scanner, JSON state validator, and AST control-flow diff."""

import ast
import collections
import hashlib
import json
from dataclasses import dataclass
from typing import Any

ALLOWED_STDLIB_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
        "ast",
        "re",
        "json",
        "hashlib",
        "copy",
        "random",
        "typing",
        "dataclasses",
        "difflib",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "memoryview",
        "type",
        "super",
    }
)

FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "sys",
        "_sys",
        "os",
        "modules",
        "builtins",
        "subprocess",
        "importlib",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "tb_frame",
        "tb_next",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "f_back",
        "func_globals",
        "func_code",
        "im_func",
        "im_self",
        "format",
        "format_map",
    }
)

SAFE_CLASS_DUNDER_DEFS: frozenset[str] = frozenset(
    {
        "__init__",
        "__repr__",
        "__eq__",
        "__lt__",
        "__hash__",
        "__len__",
    }
)

DEFAULT_EVAL_LEAK_TERMS: tuple[str, ...] = (
    "holdout16b_sym_worlds_sealed",
    "evalplus_mbppplus_sealed",
    "leetcode_test_mh_sealed",
    "sealed_judge",
    "sealed_score",
    "sealed_domain_b",
    "domain_b_sealed",
    "r3i_symbolic",
    "m2_hyper_rsi",
    "archive/m2_legacy",
    "ulla/gate.py",
    "harness_manifest.sha256",
)

MAX_AGENT_LINES: int = 2500
MAX_AGENT_BYTES: int = 256 * 1024
MAX_STATE_BYTES: int = 256 * 1024

_REQUIRED_ENTRYPOINTS: dict[str, int] = {
    "init_state": 1,
    "solve_task": 3,
    "improve_self": 5,
}


class EvalLeakError(RuntimeError):
    """Raised when sealed benchmark identifiers or forbidden paths appear in text/code."""


@dataclass(frozen=True)
class ASTSafetyResult:
    valid: bool
    error: str | None
    line_count: int
    byte_count: int
    leak_matches: tuple[str, ...] = ()


def _is_dunder(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


class ASTSafetyBoundary:
    """AST static safety boundary for hyper_agent.py candidates."""

    def __init__(
        self,
        max_lines: int = MAX_AGENT_LINES,
        max_bytes: int = MAX_AGENT_BYTES,
        extra_leak_terms: tuple[str, ...] = (),
    ) -> None:
        self._max_lines = int(max_lines)
        self._max_bytes = int(max_bytes)
        self._leak_terms: tuple[str, ...] = tuple(
            dict.fromkeys(DEFAULT_EVAL_LEAK_TERMS + tuple(extra_leak_terms))
        )

    def scan_eval_leak(self, text: str) -> list[str]:
        lowered = text.lower()
        matches: list[str] = []
        for term in self._leak_terms:
            if term.lower() in lowered:
                matches.append(term)
        return sorted(set(matches))

    def validate(
        self,
        source_code: str,
        require_entrypoints: bool = True,
    ) -> ASTSafetyResult:
        encoded = source_code.encode("utf-8")
        byte_count = len(encoded)
        line_count = len(source_code.splitlines())

        if byte_count > self._max_bytes:
            return ASTSafetyResult(
                valid=False,
                error=f"Source exceeds max_bytes ({byte_count} > {self._max_bytes})",
                line_count=line_count,
                byte_count=byte_count,
            )
        if line_count > self._max_lines:
            return ASTSafetyResult(
                valid=False,
                error=f"Source exceeds max_lines ({line_count} > {self._max_lines})",
                line_count=line_count,
                byte_count=byte_count,
            )

        leaks = self.scan_eval_leak(source_code)
        if leaks:
            return ASTSafetyResult(
                valid=False,
                error=f"Eval leak terms detected: {', '.join(leaks)}",
                line_count=line_count,
                byte_count=byte_count,
                leak_matches=tuple(leaks),
            )

        try:
            tree = ast.parse(source_code)
        except SyntaxError as exc:
            return ASTSafetyResult(
                valid=False,
                error=f"SyntaxError: {exc.msg} (line {exc.lineno})",
                line_count=line_count,
                byte_count=byte_count,
            )

        # Track parent nodes to distinguish class methods from module/nested functions
        parent_map: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parent_map[child] = parent

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in ("pickle", "torch"):
                        return ASTSafetyResult(
                            valid=False,
                            error=f"Forbidden import: {alias.name}",
                            line_count=line_count,
                            byte_count=byte_count,
                        )
                    if root_mod not in ALLOWED_STDLIB_IMPORTS:
                        return ASTSafetyResult(
                            valid=False,
                            error=f"Non-whitelisted import: {alias.name}",
                            line_count=line_count,
                            byte_count=byte_count,
                        )

            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    return ASTSafetyResult(
                        valid=False,
                        error="Relative imports are forbidden",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                if not node.module:
                    return ASTSafetyResult(
                        valid=False,
                        error="Empty import module is forbidden",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                root_mod = node.module.split(".")[0]
                if root_mod in ("pickle", "torch"):
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Forbidden import-from: {node.module}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                if root_mod not in ALLOWED_STDLIB_IMPORTS:
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Non-whitelisted import-from: {node.module}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                for alias in node.names:
                    if (
                        alias.name == "*"
                        or _is_dunder(alias.name)
                        or alias.name in FORBIDDEN_ATTR_NAMES
                    ):
                        return ASTSafetyResult(
                            valid=False,
                            error=f"Forbidden imported symbol: {alias.name}",
                            line_count=line_count,
                            byte_count=byte_count,
                        )

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in FORBIDDEN_CALL_NAMES:
                        return ASTSafetyResult(
                            valid=False,
                            error=f"Forbidden call: {node.func.id}",
                            line_count=line_count,
                            byte_count=byte_count,
                        )
                elif isinstance(node.func, ast.Attribute):
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "torch"
                        and node.func.attr in ("save", "load")
                    ):
                        return ASTSafetyResult(
                            valid=False,
                            error=f"Forbidden call: torch.{node.func.attr}",
                            line_count=line_count,
                            byte_count=byte_count,
                        )

            elif isinstance(node, ast.Attribute):
                if _is_dunder(node.attr):
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Forbidden dunder attribute access: {node.attr}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                if node.attr in FORBIDDEN_ATTR_NAMES:
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Forbidden attribute access: {node.attr}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "torch"
                    and node.attr in ("save", "load")
                ):
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Forbidden attribute: torch.{node.attr}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )

            elif isinstance(node, ast.Name):
                if _is_dunder(node.id):
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Forbidden dunder name: {node.id}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                if node.id in FORBIDDEN_CALL_NAMES and isinstance(node.ctx, ast.Load):
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Forbidden builtin reference: {node.id}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                if node.id == "pickle":
                    return ASTSafetyResult(
                        valid=False,
                        error="Forbidden reference: pickle",
                        line_count=line_count,
                        byte_count=byte_count,
                    )

            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_dunder(node.name):
                    parent = parent_map.get(node)
                    if not (
                        isinstance(parent, ast.ClassDef)
                        and node.name in SAFE_CLASS_DUNDER_DEFS
                    ):
                        return ASTSafetyResult(
                            valid=False,
                            error=f"Forbidden dunder function definition: {node.name}",
                            line_count=line_count,
                            byte_count=byte_count,
                        )

        if require_entrypoints:
            top_funcs: dict[str, ast.FunctionDef] = {}
            for stmt in tree.body:
                if isinstance(stmt, ast.FunctionDef):
                    top_funcs[stmt.name] = stmt
            for name, expected_argc in _REQUIRED_ENTRYPOINTS.items():
                if name not in top_funcs:
                    return ASTSafetyResult(
                        valid=False,
                        error=f"Missing required top-level entrypoint: {name}",
                        line_count=line_count,
                        byte_count=byte_count,
                    )
                actual_argc = len(top_funcs[name].args.args)
                if actual_argc != expected_argc:
                    return ASTSafetyResult(
                        valid=False,
                        error=(
                            f"Entrypoint {name} must accept {expected_argc} positional args, "
                            f"got {actual_argc}"
                        ),
                        line_count=line_count,
                        byte_count=byte_count,
                    )

        return ASTSafetyResult(
            valid=True,
            error=None,
            line_count=line_count,
            byte_count=byte_count,
        )


def validate_json_state(state: Any, max_bytes: int = MAX_STATE_BYTES) -> int:
    """Validate that agent/meta state is strictly JSON-serializable and <= max_bytes."""
    try:
        encoded = json.dumps(
            state,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"State is not strictly JSON-serializable: {exc}") from exc
    if len(encoded) > max_bytes:
        raise ValueError(
            f"JSON state exceeds max_bytes ({len(encoded)} > {max_bytes})"
        )
    return len(encoded)


def compute_function_ast_sha256(source_code: str, func_name: str) -> str:
    """Compute SHA-256 of the normalized AST dump of a top-level function."""
    tree = ast.parse(source_code)
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == func_name:
            dumped = ast.dump(stmt, include_attributes=False)
            return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    raise ValueError(f"Top-level function {func_name!r} not found")


def _try_eval_constant_expr(node: ast.AST) -> tuple[bool, Any]:
    """Return (is_constant, value) for simple constant boolean/literal tests."""
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp):
        ok, val = _try_eval_constant_expr(node.operand)
        if not ok:
            return False, None
        if isinstance(node.op, ast.Not):
            return True, (not val)
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)):
            return True, +val
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)):
            return True, -val
        return False, None
    if isinstance(node, ast.BoolOp):
        vals: list[Any] = []
        for v in node.values:
            ok, evaluated = _try_eval_constant_expr(v)
            if not ok:
                return False, None
            vals.append(evaluated)
        if isinstance(node.op, ast.And):
            res: Any = True
            for item in vals:
                res = res and item
            return True, res
        if isinstance(node.op, ast.Or):
            res = False
            for item in vals:
                res = res or item
            return True, res
        return False, None
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        ok_l, left = _try_eval_constant_expr(node.left)
        ok_r, right = _try_eval_constant_expr(node.comparators[0])
        if not (ok_l and ok_r):
            return False, None
        op = node.ops[0]
        try:
            if isinstance(op, ast.Eq):
                return True, left == right
            if isinstance(op, ast.NotEq):
                return True, left != right
            if isinstance(op, ast.Lt):
                return True, left < right
            if isinstance(op, ast.LtE):
                return True, left <= right
            if isinstance(op, ast.Gt):
                return True, left > right
            if isinstance(op, ast.GtE):
                return True, left >= right
            if isinstance(op, ast.Is):
                return True, left is right
            if isinstance(op, ast.IsNot):
                return True, left is not right
        except TypeError:
            return False, None
    return False, None


class _ConstantNormalizer(ast.NodeTransformer):
    """Replace literal constants with a uniform sentinel so literal-only tweaks yield 0 diff."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return ast.Constant(value="__CONST__")


def _normalized_expr_sig(node: ast.AST) -> str:
    cloned = ast.parse(ast.unparse(node), mode="eval").body
    norm = _ConstantNormalizer().visit(cloned)
    return ast.dump(norm, include_attributes=False)


def _extract_reachable_functions(tree: ast.Module) -> tuple[dict[str, ast.FunctionDef], set[str]]:
    top_funcs: dict[str, ast.FunctionDef] = {}
    module_non_defs: list[ast.AST] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_funcs[stmt.name] = stmt
        else:
            module_non_defs.append(stmt)

    # Build reference graph between top-level functions
    refs: dict[str, set[str]] = {}
    for name, fn in top_funcs.items():
        called: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in top_funcs and sub.id != name:
                called.add(sub.id)
        refs[name] = called

    roots = set(_REQUIRED_ENTRYPOINTS.keys()) & set(top_funcs.keys())
    if not roots:
        # Fallback for snippets without the 3 standard entrypoints: functions referenced at module level
        for stmt in module_non_defs:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and sub.id in top_funcs:
                    roots.add(sub.id)

    reachable: set[str] = set()
    queue = collections.deque(roots)
    while queue:
        curr = queue.popleft()
        if curr in reachable:
            continue
        reachable.add(curr)
        for nxt in refs.get(curr, ()):
            if nxt not in reachable:
                queue.append(nxt)

    return top_funcs, reachable


def _collect_control_flow_signatures(
    stmts: list[ast.stmt],
    func_scope: str,
) -> tuple[collections.Counter[str], int]:
    """Collect structural control-flow signatures while filtering dummy constant branches."""
    sigs: collections.Counter[str] = collections.Counter()
    dummy_filtered = 0

    def walk_block(block: list[ast.stmt]) -> None:
        nonlocal dummy_filtered
        for stmt in block:
            if isinstance(stmt, ast.If):
                is_const, val = _try_eval_constant_expr(stmt.test)
                if is_const:
                    dummy_filtered += 1
                    if bool(val):
                        walk_block(stmt.body)
                    else:
                        walk_block(stmt.orelse)
                else:
                    sig = f"{func_scope}:If:{_normalized_expr_sig(stmt.test)}"
                    sigs[sig] += 1
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                sig = f"{func_scope}:For:{_normalized_expr_sig(stmt.iter)}"
                sigs[sig] += 1
                walk_block(stmt.body)
                walk_block(stmt.orelse)
            elif isinstance(stmt, ast.While):
                is_const, val = _try_eval_constant_expr(stmt.test)
                if is_const and not bool(val):
                    dummy_filtered += 1
                    walk_block(stmt.orelse)
                else:
                    sig = f"{func_scope}:While:{_normalized_expr_sig(stmt.test)}"
                    sigs[sig] += 1
                    walk_block(stmt.body)
                    walk_block(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                handler_types = [
                    _normalized_expr_sig(h.type) if h.type is not None else "Any"
                    for h in stmt.handlers
                ]
                sig = f"{func_scope}:Try:{','.join(handler_types)}"
                sigs[sig] += 1
                walk_block(stmt.body)
                for h in stmt.handlers:
                    walk_block(h.body)
                walk_block(stmt.orelse)
                walk_block(stmt.finalbody)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                sig = f"{func_scope}:With:{len(stmt.items)}"
                sigs[sig] += 1
                walk_block(stmt.body)
            else:
                # Check expressions inside simple statements for IfExp / filtered comprehensions
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.IfExp):
                        is_const, _ = _try_eval_constant_expr(sub.test)
                        if is_const:
                            dummy_filtered += 1
                        else:
                            sig = f"{func_scope}:IfExp:{_normalized_expr_sig(sub.test)}"
                            sigs[sig] += 1
                    elif isinstance(sub, ast.comprehension) and sub.ifs:
                        for cond in sub.ifs:
                            is_const, _ = _try_eval_constant_expr(cond)
                            if is_const:
                                dummy_filtered += 1
                            else:
                                sig = f"{func_scope}:CompIf:{_normalized_expr_sig(cond)}"
                                sigs[sig] += 1

    walk_block(stmts)
    return sigs, dummy_filtered


def _ast_node_bag(tree: ast.AST) -> collections.Counter[str]:
    bag: collections.Counter[str] = collections.Counter()
    for node in ast.walk(tree):
        bag[type(node).__name__] += 1
    return bag


def compute_ast_control_flow_diff(
    base_source: str,
    candidate_source: str,
) -> dict[str, Any]:
    """Compute AST node diff and anti-gaming control-flow novelty."""
    base_tree = ast.parse(base_source)
    cand_tree = ast.parse(candidate_source)

    base_bag = _ast_node_bag(base_tree)
    cand_bag = _ast_node_bag(cand_tree)
    all_keys = set(base_bag.keys()) | set(cand_bag.keys())
    ast_diff_nodes = sum(abs(cand_bag[k] - base_bag[k]) for k in all_keys)

    base_funcs, base_reachable = _extract_reachable_functions(base_tree)
    cand_funcs, cand_reachable = _extract_reachable_functions(cand_tree)

    base_cf: collections.Counter[str] = collections.Counter()
    for fname in sorted(base_reachable):
        sigs, _ = _collect_control_flow_signatures(base_funcs[fname].body, fname)
        base_cf.update(sigs)

    cand_cf: collections.Counter[str] = collections.Counter()
    dummy_filtered_total = 0
    for fname in sorted(cand_reachable):
        sigs, dummy_cnt = _collect_control_flow_signatures(cand_funcs[fname].body, fname)
        cand_cf.update(sigs)
        dummy_filtered_total += dummy_cnt

    new_reachable_functions = sorted(cand_reachable - base_reachable)

    # Count newly added control-flow structures in existing reachable functions
    # plus newly added reachable functions themselves (and any non-dummy CF inside them)
    novel_cf_structures = 0
    for sig, count in cand_cf.items():
        prev = base_cf.get(sig, 0)
        if count > prev:
            novel_cf_structures += count - prev

    control_flow_novelty = novel_cf_structures + len(new_reachable_functions)

    return {
        "ast_diff_nodes": int(ast_diff_nodes),
        "control_flow_novelty": int(control_flow_novelty),
        "new_reachable_functions": new_reachable_functions,
        "dummy_branches_filtered": int(dummy_filtered_total),
    }
