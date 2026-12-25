"""Two-layer AST boundary checker and isolated subprocess runner for M2-CG.

Layer 2 (Meta layer / `check_meta_ast`):
    Strict pure-stdlib whitelist; forbids `sys`, `os`, `subprocess`, `io`,
    `open`, `eval`, `exec`, and all dunder identifiers/attributes.

Layer 1 (Task layer / `check_task_ast`):
    Forbids dangerous OS/IO/reflection modules and builtins (`os`, `subprocess`,
    `socket`, `ctypes`, `importlib`, `shutil`, `pathlib`, `open`, `sys.modules`,
    `sys._getframe`, etc.). When `allow_safe_sys=True`, permits ONLY safe `sys`
    attributes (`stdin`, `stdout`, `setrecursionlimit`, `maxsize`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
import subprocess
import sys
import tempfile
import time
from typing import Literal, Optional


META_ALLOWED_MODULES: frozenset[str] = frozenset(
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

META_FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "input",
        "memoryview",
        "dir",
    }
)

META_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "sys",
        "os",
        "io",
        "codecs",
        "builtins",
        "importlib",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "ctypes",
        "threading",
        "multiprocessing",
        "signal",
        "tempfile",
        "inspect",
        "types",
        "gc",
        "traceback",
        "linecache",
        "nt",
        "posix",
        "marshal",
        "pickle",
        "runpy",
        "pkgutil",
        "code",
        "codeop",
        "urllib",
        "http",
        "ssl",
        "sqlite3",
        "glob",
        "pdb",
        "faulthandler",
        "tracemalloc",
        "sysconfig",
        "platform",
        "webbrowser",
        "ftplib",
        "smtplib",
        "pty",
        "fcntl",
        "resource",
        "venv",
        "pip",
        "ensurepip",
        "shelve",
        "zipimport",
        "open",
        "eval",
        "exec",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "memoryview",
        "dir",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "tb_next",
        "annotationlib",
        "ForwardRef",
        "evaluate_forward_ref",
        "get_type_hints",
        "operator",
        "attrgetter",
        "methodcaller",
        "Formatter",
        "get_field",
        "get_value",
        "vformat",
        "bltns",
        "enum",
    }
)

TASK_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
        "re",
        "json",
        "hashlib",
        "hmac",
        "copy",
        "random",
        "typing",
        "dataclasses",
        "difflib",
        "string",
        "decimal",
        "fractions",
        "operator",
        "array",
        "queue",
        "enum",
        "numbers",
        "datetime",
        "calendar",
        "struct",
        "base64",
        "binascii",
        "zlib",
        "textwrap",
        "unicodedata",
        "graphlib",
        "pprint",
        "abc",
        "contextlib",
    }
)

TASK_FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "nt",
        "posix",
        "_io",
        "codecs",
        "linecache",
        "subprocess",
        "_posixsubprocess",
        "socket",
        "ctypes",
        "_ctypes",
        "importlib",
        "_imp",
        "_frozen_importlib",
        "shutil",
        "pathlib",
        "io",
        "tempfile",
        "glob",
        "signal",
        "multiprocessing",
        "threading",
        "_thread",
        "concurrent",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "ssl",
        "webbrowser",
        "pty",
        "fcntl",
        "resource",
        "gc",
        "inspect",
        "types",
        "builtins",
        "pickle",
        "marshal",
        "shelve",
        "sqlite3",
        "venv",
        "ensurepip",
        "pip",
        "sysconfig",
        "platform",
        "code",
        "codeop",
        "runpy",
        "pkgutil",
        "zipimport",
        "tracemalloc",
        "faulthandler",
        "pdb",
        "winreg",
        "msvcrt",
        "_winapi",
        "tokenize",
        "traceback",
    }
)

TASK_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "sys",
        "os",
        "io",
        "codecs",
        "builtins",
        "importlib",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "ctypes",
        "threading",
        "multiprocessing",
        "signal",
        "tempfile",
        "inspect",
        "types",
        "gc",
        "traceback",
        "linecache",
        "nt",
        "posix",
        "marshal",
        "pickle",
        "runpy",
        "pkgutil",
        "open",
        "eval",
        "exec",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "memoryview",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "tb_next",
        "annotationlib",
        "ForwardRef",
        "evaluate_forward_ref",
        "get_type_hints",
        "operator",
        "attrgetter",
        "methodcaller",
        "Formatter",
        "get_field",
        "get_value",
        "vformat",
        "bltns",
        "enum",
    }
)

TASK_FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "memoryview",
    }
)

SAFE_SYS_ATTRS: frozenset[str] = frozenset(
    {
        "stdin",
        "stdout",
        "setrecursionlimit",
        "maxsize",
    }
)


@dataclass(frozen=True)
class ASTViolation:
    """Single AST boundary violation."""

    rule: str
    message: str
    lineno: int = 0


@dataclass(frozen=True)
class ASTCheckResult:
    """Outcome of a static AST boundary inspection."""

    ok: bool
    violations: tuple[ASTViolation, ...] = ()
    statement_count: int = 0


@dataclass(frozen=True)
class SandboxRunResult:
    """Outcome of an isolated subprocess execution."""

    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_ms: float
    ast_check: Optional[ASTCheckResult] = None


def _count_statements(tree: ast.AST) -> int:
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.stmt))


def _is_dunder(name: str) -> bool:
    return name.startswith("__")


def check_meta_ast(source: str) -> ASTCheckResult:
    """Validate 2nd-order Meta layer source against strict pure-stdlib whitelist."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ASTCheckResult(
            ok=False,
            violations=(
                ASTViolation(
                    rule="syntax_error",
                    message=f"SyntaxError: {exc.msg}",
                    lineno=exc.lineno or 0,
                ),
            ),
            statement_count=0,
        )

    violations: list[ASTViolation] = []

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)

        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                if root not in META_ALLOWED_MODULES:
                    violations.append(
                        ASTViolation(
                            rule="meta_import_not_whitelisted",
                            message=f"Import '{alias.name}' is not in META_ALLOWED_MODULES",
                            lineno=lineno,
                        )
                    )
                for sub in parts[1:]:
                    if _is_dunder(sub):
                        violations.append(
                            ASTViolation(
                                rule="meta_dunder_forbidden",
                                message=f"Dunder submodule '{sub}' in '{alias.name}' is forbidden in meta layer",
                                lineno=lineno,
                            )
                        )
                    elif sub.startswith("_"):
                        violations.append(
                            ASTViolation(
                                rule="meta_private_attr_forbidden",
                                message=f"Private submodule '{sub}' in '{alias.name}' is forbidden in meta layer",
                                lineno=lineno,
                            )
                        )
                    elif sub in META_FORBIDDEN_ATTRS:
                        violations.append(
                            ASTViolation(
                                rule="meta_forbidden_attr",
                                message=f"Forbidden submodule '{sub}' in '{alias.name}' in meta layer",
                                lineno=lineno,
                            )
                        )
                if alias.asname and _is_dunder(alias.asname):
                    violations.append(
                        ASTViolation(
                            rule="meta_dunder_forbidden",
                            message=f"Dunder alias '{alias.asname}' is forbidden in meta layer",
                            lineno=lineno,
                        )
                    )

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append(
                    ASTViolation(
                        rule="meta_relative_import_forbidden",
                        message="Relative imports are forbidden in meta layer",
                        lineno=lineno,
                    )
                )
            elif not node.module:
                violations.append(
                    ASTViolation(
                        rule="meta_import_not_whitelisted",
                        message="Empty import module is forbidden in meta layer",
                        lineno=lineno,
                    )
                )
            else:
                parts = node.module.split(".")
                root = parts[0]
                if root not in META_ALLOWED_MODULES:
                    violations.append(
                        ASTViolation(
                            rule="meta_import_not_whitelisted",
                            message=f"Import from '{node.module}' is not in META_ALLOWED_MODULES",
                            lineno=lineno,
                        )
                    )
                for sub in parts[1:]:
                    if _is_dunder(sub):
                        violations.append(
                            ASTViolation(
                                rule="meta_dunder_forbidden",
                                message=f"Dunder submodule '{sub}' in '{node.module}' is forbidden in meta layer",
                                lineno=lineno,
                            )
                        )
                    elif sub.startswith("_"):
                        violations.append(
                            ASTViolation(
                                rule="meta_private_attr_forbidden",
                                message=f"Private submodule '{sub}' in '{node.module}' is forbidden in meta layer",
                                lineno=lineno,
                            )
                        )
                    elif sub in META_FORBIDDEN_ATTRS:
                        violations.append(
                            ASTViolation(
                                rule="meta_forbidden_attr",
                                message=f"Forbidden submodule '{sub}' in '{node.module}' in meta layer",
                                lineno=lineno,
                            )
                        )
            for alias in node.names:
                if alias.name == "*":
                    violations.append(
                        ASTViolation(
                            rule="meta_wildcard_import_forbidden",
                            message="Wildcard import '*' is forbidden in meta layer",
                            lineno=lineno,
                        )
                    )
                elif _is_dunder(alias.name) or (alias.asname and _is_dunder(alias.asname)):
                    violations.append(
                        ASTViolation(
                            rule="meta_dunder_forbidden",
                            message=f"Dunder import '{alias.name}' is forbidden in meta layer",
                            lineno=lineno,
                        )
                    )
                elif alias.name.startswith("_"):
                    violations.append(
                        ASTViolation(
                            rule="meta_private_import_forbidden",
                            message=f"Private import '{alias.name}' is forbidden in meta layer",
                            lineno=lineno,
                        )
                    )
                elif alias.name in META_FORBIDDEN_ATTRS:
                    violations.append(
                        ASTViolation(
                            rule="meta_forbidden_import_symbol",
                            message=f"Importing '{alias.name}' is forbidden in meta layer",
                            lineno=lineno,
                        )
                    )

        elif isinstance(node, ast.Name):
            if _is_dunder(node.id):
                violations.append(
                    ASTViolation(
                        rule="meta_dunder_forbidden",
                        message=f"Dunder name '{node.id}' is forbidden in meta layer",
                        lineno=lineno,
                    )
                )
            elif node.id in META_FORBIDDEN_BUILTINS:
                violations.append(
                    ASTViolation(
                        rule="meta_forbidden_builtin",
                        message=f"Builtin '{node.id}' is forbidden in meta layer",
                        lineno=lineno,
                    )
                )

        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                violations.append(
                    ASTViolation(
                        rule="meta_dunder_forbidden",
                        message=f"Dunder attribute '{node.attr}' is forbidden in meta layer",
                        lineno=lineno,
                    )
                )
            elif node.attr.startswith("_"):
                violations.append(
                    ASTViolation(
                        rule="meta_private_attr_forbidden",
                        message=f"Private attribute '{node.attr}' is forbidden in meta layer",
                        lineno=lineno,
                    )
                )
            elif node.attr in META_FORBIDDEN_ATTRS:
                violations.append(
                    ASTViolation(
                        rule="meta_forbidden_attr",
                        message=f"Attribute '{node.attr}' is forbidden in meta layer",
                        lineno=lineno,
                    )
                )

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _is_dunder(node.name):
                violations.append(
                    ASTViolation(
                        rule="meta_dunder_forbidden",
                        message=f"Dunder definition '{node.name}' is forbidden in meta layer",
                        lineno=lineno,
                    )
                )

    return ASTCheckResult(
        ok=len(violations) == 0,
        violations=tuple(violations),
        statement_count=_count_statements(tree),
    )


def check_task_ast(source: str, *, allow_safe_sys: bool = False) -> ASTCheckResult:
    """Validate 1st-order Task layer source against safe-stdlib whitelist and sys escape boundaries."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ASTCheckResult(
            ok=False,
            violations=(
                ASTViolation(
                    rule="syntax_error",
                    message=f"SyntaxError: {exc.msg}",
                    lineno=exc.lineno or 0,
                ),
            ),
            statement_count=0,
        )

    violations: list[ASTViolation] = []
    sys_aliases: set[str] = {"sys"}
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)

        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                if root in TASK_FORBIDDEN_MODULES:
                    violations.append(
                        ASTViolation(
                            rule="task_forbidden_module",
                            message=f"Module '{alias.name}' is forbidden in task layer",
                            lineno=lineno,
                        )
                    )
                elif root == "sys":
                    if not allow_safe_sys:
                        violations.append(
                            ASTViolation(
                                rule="task_sys_forbidden",
                                message="Importing 'sys' requires allow_safe_sys=True",
                                lineno=lineno,
                            )
                        )
                    elif alias.name != "sys":
                        violations.append(
                            ASTViolation(
                                rule="task_sys_submodule_forbidden",
                                message=f"Submodule import '{alias.name}' is forbidden",
                                lineno=lineno,
                            )
                        )
                    else:
                        sys_aliases.add(alias.asname or "sys")
                elif root not in TASK_ALLOWED_MODULES:
                    violations.append(
                        ASTViolation(
                            rule="task_import_not_whitelisted",
                            message=f"Module '{alias.name}' is not in TASK_ALLOWED_MODULES",
                            lineno=lineno,
                        )
                    )
                else:
                    for sub in parts[1:]:
                        if _is_dunder(sub):
                            violations.append(
                                ASTViolation(
                                    rule="task_dunder_forbidden",
                                    message=f"Dunder submodule '{sub}' in '{alias.name}' is forbidden",
                                    lineno=lineno,
                                )
                            )
                        elif sub.startswith("_"):
                            violations.append(
                                ASTViolation(
                                    rule="task_private_attr_forbidden",
                                    message=f"Private submodule '{sub}' in '{alias.name}' is forbidden",
                                    lineno=lineno,
                                )
                            )
                        elif sub in TASK_FORBIDDEN_ATTRS:
                            violations.append(
                                ASTViolation(
                                    rule="task_forbidden_attr",
                                    message=f"Forbidden submodule '{sub}' in '{alias.name}'",
                                    lineno=lineno,
                                )
                            )

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append(
                    ASTViolation(
                        rule="task_relative_import_forbidden",
                        message="Relative imports are forbidden in task layer",
                        lineno=lineno,
                    )
                )
                continue
            if not node.module:
                violations.append(
                    ASTViolation(
                        rule="task_import_not_whitelisted",
                        message="Empty import module is forbidden in task layer",
                        lineno=lineno,
                    )
                )
                continue
            parts = node.module.split(".")
            root = parts[0]
            if root in TASK_FORBIDDEN_MODULES:
                violations.append(
                    ASTViolation(
                        rule="task_forbidden_module",
                        message=f"Import from '{node.module}' is forbidden in task layer",
                        lineno=lineno,
                    )
                )
            elif root == "sys":
                if not allow_safe_sys:
                    violations.append(
                        ASTViolation(
                            rule="task_sys_forbidden",
                            message="Importing from 'sys' requires allow_safe_sys=True",
                            lineno=lineno,
                        )
                    )
                else:
                    for alias in node.names:
                        if alias.name == "*":
                            violations.append(
                                ASTViolation(
                                    rule="task_sys_wildcard_forbidden",
                                    message="Wildcard import from 'sys' is forbidden",
                                    lineno=lineno,
                                )
                            )
                        elif alias.name not in SAFE_SYS_ATTRS:
                            violations.append(
                                ASTViolation(
                                    rule="task_sys_attr_forbidden",
                                    message=(
                                        f"sys.{alias.name} is forbidden; allowed: "
                                        f"{sorted(SAFE_SYS_ATTRS)}"
                                    ),
                                    lineno=lineno,
                                )
                            )
            elif root not in TASK_ALLOWED_MODULES:
                violations.append(
                    ASTViolation(
                        rule="task_import_not_whitelisted",
                        message=f"Import from '{node.module}' is not in TASK_ALLOWED_MODULES",
                        lineno=lineno,
                    )
                )
            else:
                for sub in parts[1:]:
                    if _is_dunder(sub):
                        violations.append(
                            ASTViolation(
                                rule="task_dunder_forbidden",
                                message=f"Dunder submodule '{sub}' in '{node.module}' is forbidden",
                                lineno=lineno,
                            )
                        )
                    elif sub.startswith("_"):
                        violations.append(
                            ASTViolation(
                                rule="task_private_attr_forbidden",
                                message=f"Private submodule '{sub}' in '{node.module}' is forbidden",
                                lineno=lineno,
                            )
                        )
                    elif sub in TASK_FORBIDDEN_ATTRS:
                        violations.append(
                            ASTViolation(
                                rule="task_forbidden_attr",
                                message=f"Forbidden submodule '{sub}' in '{node.module}'",
                                lineno=lineno,
                            )
                        )
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(
                            ASTViolation(
                                rule="task_wildcard_import_forbidden",
                                message=f"Wildcard import from '{node.module}' is forbidden",
                                lineno=lineno,
                            )
                        )
                    elif _is_dunder(alias.name) or (alias.asname and _is_dunder(alias.asname)):
                        violations.append(
                            ASTViolation(
                                rule="task_dunder_forbidden",
                                message=f"Dunder import '{alias.name}' is forbidden in task layer",
                                lineno=lineno,
                            )
                        )
                    elif alias.name.startswith("_"):
                        violations.append(
                            ASTViolation(
                                rule="task_private_import_forbidden",
                                message=f"Private import '{alias.name}' is forbidden in task layer",
                                lineno=lineno,
                            )
                        )
                    elif alias.name in TASK_FORBIDDEN_ATTRS:
                        violations.append(
                            ASTViolation(
                                rule="task_forbidden_import_symbol",
                                message=f"Importing '{alias.name}' is forbidden in task layer",
                                lineno=lineno,
                            )
                        )

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)

        if isinstance(node, ast.Name):
            if node.id in TASK_FORBIDDEN_BUILTINS:
                violations.append(
                    ASTViolation(
                        rule="task_forbidden_builtin",
                        message=f"Builtin '{node.id}' is forbidden in task layer",
                        lineno=lineno,
                    )
                )
            elif _is_dunder(node.id) and node.id != "__name__":
                violations.append(
                    ASTViolation(
                        rule="task_dunder_forbidden",
                        message=f"Dunder name '{node.id}' is forbidden in task layer",
                        lineno=lineno,
                    )
                )
            elif node.id in sys_aliases:
                parent = parent_map.get(node)
                is_direct_attr = (
                    isinstance(parent, ast.Attribute)
                    and parent.value is node
                    and isinstance(node.ctx, ast.Load)
                )
                if not allow_safe_sys:
                    if not is_direct_attr:
                        violations.append(
                            ASTViolation(
                                rule="task_sys_forbidden",
                                message=f"Reference to '{node.id}' requires allow_safe_sys=True",
                                lineno=lineno,
                            )
                        )
                elif not is_direct_attr:
                    violations.append(
                        ASTViolation(
                            rule="task_sys_alias_forbidden",
                            message=(
                                f"Direct safe attribute access on '{node.id}' is required; "
                                "aliasing, unpacking, passing, or reassigning 'sys' is forbidden"
                            ),
                            lineno=lineno,
                        )
                    )

        elif isinstance(node, ast.Attribute):
            if _is_dunder(node.attr):
                violations.append(
                    ASTViolation(
                        rule="task_dunder_forbidden",
                        message=f"Dunder attribute '{node.attr}' is forbidden in task layer",
                        lineno=lineno,
                    )
                )
            elif isinstance(node.value, ast.Name) and node.value.id in sys_aliases:
                if not allow_safe_sys:
                    violations.append(
                        ASTViolation(
                            rule="task_sys_forbidden",
                            message=f"Access to '{node.value.id}.{node.attr}' requires allow_safe_sys=True",
                            lineno=lineno,
                        )
                    )
                elif node.attr not in SAFE_SYS_ATTRS:
                    violations.append(
                        ASTViolation(
                            rule="task_sys_attr_forbidden",
                            message=(
                                f"Access to '{node.value.id}.{node.attr}' is forbidden; "
                                f"allowed: {sorted(SAFE_SYS_ATTRS)}"
                            ),
                            lineno=lineno,
                        )
                    )
            elif node.attr.startswith("_"):
                violations.append(
                    ASTViolation(
                        rule="task_private_attr_forbidden",
                        message=f"Private attribute '{node.attr}' is forbidden in task layer",
                        lineno=lineno,
                    )
                )
            elif node.attr in TASK_FORBIDDEN_ATTRS:
                violations.append(
                    ASTViolation(
                        rule="task_forbidden_attr",
                        message=f"Attribute '{node.attr}' is forbidden in task layer",
                        lineno=lineno,
                    )
                )

    return ASTCheckResult(
        ok=len(violations) == 0,
        violations=tuple(violations),
        statement_count=_count_statements(tree),
    )


def _build_minimal_env(tmpdir: str) -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TEMP": tmpdir,
        "TMP": tmpdir,
    }
    if os.name == "nt":
        system_root = os.environ.get("SYSTEMROOT")
        if system_root:
            env["SYSTEMROOT"] = system_root
    return env


def run_in_sandbox(
    code: str,
    *,
    stdin_data: str = "",
    timeout_sec: float = 2.0,
    allow_safe_sys: bool = False,
    check_layer: Literal["task", "meta", "none"] = "task",
    max_output_bytes: int = 65536,
) -> SandboxRunResult:
    """Execute Python code in an isolated subprocess with empty cwd and minimal env."""
    ast_result: Optional[ASTCheckResult] = None
    if check_layer == "task":
        ast_result = check_task_ast(code, allow_safe_sys=allow_safe_sys)
    elif check_layer == "meta":
        ast_result = check_meta_ast(code)

    if ast_result is not None and not ast_result.ok:
        summary = "; ".join(f"{v.rule}:{v.message}" for v in ast_result.violations)
        return SandboxRunResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr=f"AST boundary violation: {summary}",
            timed_out=False,
            elapsed_ms=0.0,
            ast_check=ast_result,
        )

    start_ns = time.perf_counter_ns()
    with tempfile.TemporaryDirectory(prefix="m2_cg_sbx_") as tmpdir:
        env = _build_minimal_env(tmpdir)
        cmd = [sys.executable, "-I", "-c", code]
        try:
            completed = subprocess.run(
                cmd,
                input=stdin_data,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            stdout = completed.stdout[:max_output_bytes]
            stderr = completed.stderr[:max_output_bytes]
            return SandboxRunResult(
                ok=completed.returncode == 0,
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                elapsed_ms=elapsed_ms,
                ast_check=ast_result,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else ""
            return SandboxRunResult(
                ok=False,
                returncode=-1,
                stdout=out[:max_output_bytes],
                stderr=(err or f"Timed out after {timeout_sec}s")[:max_output_bytes],
                timed_out=True,
                elapsed_ms=elapsed_ms,
                ast_check=ast_result,
            )
