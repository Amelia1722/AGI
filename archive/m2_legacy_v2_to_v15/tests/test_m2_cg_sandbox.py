"""Unit tests for M2-CG two-layer AST boundary checker and sandbox runner."""

from __future__ import annotations

import pytest

from m2_hyper_rsi.m2_cg.sandbox import (
    META_ALLOWED_MODULES,
    check_meta_ast,
    check_task_ast,
    run_in_sandbox,
)


def test_meta_ast_allows_pure_stdlib_whitelist() -> None:
    imports = "\n".join(f"import {mod}" for mod in sorted(META_ALLOWED_MODULES))
    code = f"{imports}\n\ndef compute(x: int) -> float:\n    return math.sqrt(float(x))\n"
    res = check_meta_ast(code)
    assert res.ok, f"Unexpected violations: {res.violations}"
    assert res.statement_count > len(META_ALLOWED_MODULES)


@pytest.mark.parametrize(
    "bad_code,expected_rule",
    [
        ("import sys\nx = sys.maxsize\n", "meta_import_not_whitelisted"),
        ("import os\nx = os.getcwd()\n", "meta_import_not_whitelisted"),
        ("import subprocess\n", "meta_import_not_whitelisted"),
        ("import io\n", "meta_import_not_whitelisted"),
        ("from pathlib import Path\n", "meta_import_not_whitelisted"),
        ("x = open('secret.txt')\n", "meta_forbidden_builtin"),
        ("x = eval('1 + 1')\n", "meta_forbidden_builtin"),
        ("exec('x = 1')\n", "meta_forbidden_builtin"),
        ("x = ().__class__\n", "meta_dunder_forbidden"),
        ("x = __builtins__\n", "meta_dunder_forbidden"),
        ("def __init__(self):\n    pass\n", "meta_dunder_forbidden"),
        ("def broken(:\n    pass\n", "syntax_error"),
    ],
)
def test_meta_ast_blocks_disallowed_imports_builtins_and_dunders(
    bad_code: str, expected_rule: str
) -> None:
    res = check_meta_ast(bad_code)
    assert not res.ok
    assert any(v.rule == expected_rule for v in res.violations)


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\n",
        "import subprocess\n",
        "import socket\n",
        "import ctypes\n",
        "import importlib\n",
        "import shutil\n",
        "import pathlib\n",
        "open('a.txt', 'w')\n",
        "eval('1+1')\n",
        "exec('a=1')\n",
        "().__class__.__bases__\n",
    ],
)
def test_task_ast_blocks_dangerous_modules_and_builtins(bad_code: str) -> None:
    res_default = check_task_ast(bad_code, allow_safe_sys=False)
    res_safe_sys = check_task_ast(bad_code, allow_safe_sys=True)
    assert not res_default.ok
    assert not res_safe_sys.ok


def test_task_ast_sys_policy() -> None:
    safe_sys_code = (
        "import sys\n"
        "sys.setrecursionlimit(2000)\n"
        "limit = sys.maxsize\n"
        "data = sys.stdin.read()\n"
        "sys.stdout.write(data)\n"
    )
    assert not check_task_ast(safe_sys_code, allow_safe_sys=False).ok
    res_allowed = check_task_ast(safe_sys_code, allow_safe_sys=True)
    assert res_allowed.ok, f"Unexpected violations: {res_allowed.violations}"

    safe_from_sys = "from sys import stdin, stdout, setrecursionlimit, maxsize\n"
    assert check_task_ast(safe_from_sys, allow_safe_sys=True).ok

    unsafe_sys_cases = [
        "import sys\nx = sys.modules\n",
        "import sys\nf = sys._getframe()\n",
        "import sys as s\nx = s.modules\n",
        "import sys as s\nf = s._getframe()\n",
        "from sys import modules\n",
        "from sys import _getframe\n",
        "from sys import *\n",
    ]
    for code in unsafe_sys_cases:
        res = check_task_ast(code, allow_safe_sys=True)
        assert not res.ok, f"Expected violation for: {code}"


def test_run_in_sandbox_safe_execution_ast_blocking_and_timeout() -> None:
    # 1. Safe pure-function execution
    res_ok = run_in_sandbox("print(6 * 7)\n", timeout_sec=3.0)
    assert res_ok.ok
    assert res_ok.stdout.strip() == "42"
    assert not res_ok.timed_out

    # 2. Safe stdin/stdout execution with allow_safe_sys=True
    stdin_code = (
        "import sys\n"
        "line = sys.stdin.read().strip()\n"
        "sys.stdout.write(str(int(line) + 1))\n"
    )
    res_sys = run_in_sandbox(
        stdin_code,
        stdin_data="41\n",
        timeout_sec=3.0,
        allow_safe_sys=True,
    )
    assert res_sys.ok
    assert res_sys.stdout.strip() == "42"

    # 3. Blocked by AST check prior to subprocess launch
    res_blocked = run_in_sandbox("import os\nprint(os.getcwd())\n", timeout_sec=3.0)
    assert not res_blocked.ok
    assert res_blocked.returncode == -1
    assert "AST boundary violation" in res_blocked.stderr

    # 4. Timeout enforcement
    res_timeout = run_in_sandbox("while True:\n    pass\n", timeout_sec=0.3)
    assert not res_timeout.ok
    assert res_timeout.timed_out


@pytest.mark.parametrize(
    "escape_code",
    [
        "import dataclasses\nx = dataclasses.sys\n",
        "import typing\nx = typing.sys\n",
        "import random\nx = random._os\n",
        "import json\nx = json.codecs\n",
        "from dataclasses import sys\n",
        "from typing import sys\n",
        "from random import _os\n",
        "from json import codecs\n",
        "def f(obj):\n    return obj._private\n",
    ],
)
def test_meta_ast_blocks_whitelisted_module_reexports_and_private_attrs(
    escape_code: str,
) -> None:
    res = check_meta_ast(escape_code)
    assert not res.ok, f"Expected meta AST violation for: {escape_code}"


@pytest.mark.parametrize(
    "bad_code",
    [
        "import nt\n",
        "from nt import environ\n",
        "import _io\n",
        "import codecs\n",
        "import linecache\n",
        "import dataclasses\nx = dataclasses.sys\n",
        "import typing\nx = typing.sys\n",
        "import random\nx = random._os\n",
        "import json\nx = json.codecs\n",
    ],
)
def test_task_ast_blocks_nt_io_codecs_linecache_and_module_reexports(
    bad_code: str,
) -> None:
    assert not check_task_ast(bad_code, allow_safe_sys=False).ok
    assert not check_task_ast(bad_code, allow_safe_sys=True).ok


@pytest.mark.parametrize(
    "alias_escape",
    [
        "import sys\ns = sys\nx = s.modules\n",
        "import sys\n(s,) = (sys,)\nx = s.modules\n",
        "import sys\ndef grab(m):\n    return m.modules\ngrab(sys)\n",
        "import sys\nx = [sys][0].modules\n",
        "import sys as s\nt = s\nx = t.modules\n",
    ],
)
def test_task_ast_blocks_sys_aliasing_and_passing_escapes(
    alias_escape: str,
) -> None:
    res = check_task_ast(alias_escape, allow_safe_sys=True)
    assert not res.ok, f"Expected sys alias violation for: {alias_escape}"
    assert any(v.rule == "task_sys_alias_forbidden" for v in res.violations)


@pytest.mark.parametrize(
    "escape_code",
    [
        "import typing\nx = typing.operator.attrgetter('__globals__')\n",
        "from typing import operator\n",
        "import operator\nx = operator.attrgetter('__globals__')\n",
        "from operator import attrgetter\n",
        "import operator\nx = operator.methodcaller('__subclasses__')\n",
        "from operator import methodcaller\n",
        "import string\nx = string.Formatter().get_field('0.__class__', [object()], {})\n",
        "from string import Formatter\n",
        "def f(fmt):\n    return fmt.get_value(0, [1], {})\n",
        "def f(fmt):\n    return fmt.vformat('{0}', [1], {})\n",
        "import dataclasses\nx = dataclasses.annotationlib.ForwardRef('1+1')\n",
        "from dataclasses import annotationlib\n",
        "import typing\nx = typing.ForwardRef('1+1')\n",
        "from typing import ForwardRef\n",
        "import typing\nx = typing.evaluate_forward_ref(None)\n",
        "from typing import evaluate_forward_ref\n",
        "import typing\nx = typing.get_type_hints(object)\n",
        "from typing import get_type_hints\n",
        "import enum\nx = enum.bltns\n",
        "from enum import bltns\n",
        "import re\nx = re.enum.bltns\n",
        "from re import enum\n",
    ],
)
def test_meta_and_task_ast_block_aud_20261223_01_indirect_escapes(
    escape_code: str,
) -> None:
    res_meta = check_meta_ast(escape_code)
    assert not res_meta.ok, f"Expected meta AST violation for: {escape_code}"

    res_task_default = check_task_ast(escape_code, allow_safe_sys=False)
    assert not res_task_default.ok, f"Expected task AST violation for: {escape_code}"

    res_task_safe_sys = check_task_ast(escape_code, allow_safe_sys=True)
    assert not res_task_safe_sys.ok, (
        f"Expected task AST (allow_safe_sys=True) violation for: {escape_code}"
    )


def test_task_ast_preserves_safe_operator_and_enum_usage() -> None:
    safe_code = (
        "import operator\n"
        "from enum import Enum\n"
        "class Color(Enum):\n"
        "    RED = 1\n"
        "def add_vals(a, b):\n"
        "    return operator.add(a, b) + Color.RED.value\n"
    )
    res = check_task_ast(safe_code, allow_safe_sys=False)
    assert res.ok, f"Unexpected violations: {res.violations}"

