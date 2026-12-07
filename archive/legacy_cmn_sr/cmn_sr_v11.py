from __future__ import annotations

import argparse
import ast
import builtins
import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypedDict, cast

PROCESS_STARTED = time.perf_counter()
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

import numpy as np  # noqa: E402 - include numpy startup in the wall-clock budget.
import numpy.typing as npt  # noqa: E402

Grid = npt.NDArray[np.int64]
Example = tuple[Grid, Grid]
MODEL = "qwen3.5:9b"
TEMPERATURE = 0.7
CANDIDATES_PER_TASK = 10
MAX_CORRECTIONS = 5
PROGRAM_TIMEOUT = 5.0


def as_grid(value: npt.ArrayLike) -> Grid:
    result = np.asarray(value)
    if result.ndim != 2 or not 1 <= min(result.shape) <= max(result.shape) <= 30:
        raise ValueError("Expected a rectangular 1..30 by 1..30 grid")
    if result.dtype.kind not in "iu" or bool(((result < 0) | (result > 9)).any()):
        raise ValueError("Grid cells must be integers 0..9")
    return result.astype(np.int64, copy=True)


def components(
    grid: Grid, background: int = 0, diagonal: bool = False, monochrome: bool = True
) -> list[list[tuple[int, int]]]:
    seen: set[tuple[int, int]] = set()
    result: list[list[tuple[int, int]]] = []
    offsets = [
        (dr, dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr or dc) and (diagonal or abs(dr) + abs(dc) == 1)
    ]
    for row, col in zip(*np.nonzero(grid != background)):
        start = int(row), int(col)
        if start in seen:
            continue
        todo, cells = [start], []
        seen.add(start)
        while todo:
            r, c = todo.pop()
            cells.append((r, c))
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if (
                    not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1])
                    or (nr, nc) in seen
                ):
                    continue
                if grid[nr, nc] == background or (
                    monochrome and grid[nr, nc] != grid[r, c]
                ):
                    continue
                seen.add((nr, nc))
                todo.append((nr, nc))
        result.append(cells)
    return result


def bbox(cells: Sequence[tuple[int, int]]) -> tuple[int, int, int, int]:
    rows, cols = zip(*cells)
    return min(rows), min(cols), max(rows) + 1, max(cols) + 1


def tile_transform(grid: Grid, fy: int, fx: int, pattern: Sequence[int]) -> Grid:
    if not 1 <= fy <= 10 or not 1 <= fx <= 10 or len(pattern) != fy * fx:
        raise ValueError("Invalid tile program")
    bg = int(np.bincount(grid.ravel(), minlength=10).argmax())
    variants = [
        grid,
        *(np.rot90(grid, k) for k in (1, 2, 3)),
        grid[:, ::-1],
        grid[::-1],
        grid.T,
        grid.T[::-1, ::-1],
        np.full_like(grid, bg),
    ]
    return as_grid(
        np.concatenate(
            [
                np.concatenate(
                    [variants[pattern[r * fx + c]] for c in range(fx)], axis=1
                )
                for r in range(fy)
            ],
            axis=0,
        )
    )


def classify_regions(grid: Grid, tree: object) -> Grid:
    """Execute a bounded feature tree fitted only to the current demonstrations."""
    out = grid.copy()
    bg = int(np.bincount(grid.ravel(), minlength=10).argmax())
    for color in np.unique(grid):
        mask = np.pad(
            (grid == color).astype(np.int64), max(grid.shape), constant_values=0
        )
        padding = max(grid.shape)
        for padded_cells in components(mask):
            cells = [(r - padding, c - padding) for r, c in padded_cells]
            top, left, bottom, right = bbox(cells)
            h, w = bottom - top, right - left
            neighbors: set[int] = set()
            for r, c in cells:
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if (
                        0 <= nr < grid.shape[0]
                        and 0 <= nc < grid.shape[1]
                        and grid[nr, nc] != color
                    ):
                        neighbors.add(int(grid[nr, nc]))
            features = (
                float(color),
                float(color == bg),
                float(len(cells)),
                float(w),
                float(h),
                float(
                    top == 0
                    or left == 0
                    or bottom == grid.shape[0]
                    or right == grid.shape[1]
                ),
                len(cells) / (w * h),
                float(len(neighbors)),
                float(w == h),
            )
            leaf = tree
            for _ in range(5):
                if type(leaf) is int:
                    break
                if not isinstance(leaf, dict):
                    raise ValueError("Invalid classifier tree")
                feature, threshold = int(leaf["feature"]), float(leaf["threshold"])
                if not 0 <= feature < 9 or not math.isfinite(threshold):
                    raise ValueError("Invalid classifier split")
                leaf = leaf["left"] if features[feature] <= threshold else leaf["right"]
            if type(leaf) is not int or not 0 <= leaf <= 10:
                raise ValueError("Classifier depth or color exceeds limits")
            if leaf:
                for r, c in cells:
                    out[r, c] = leaf - 1
    return out


NUMPY_FUNCTIONS = frozenset(
    {
        "array",
        "asarray",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "empty",
        "empty_like",
        "copy",
        "arange",
        "indices",
        "meshgrid",
        "where",
        "argwhere",
        "nonzero",
        "unique",
        "bincount",
        "count_nonzero",
        "isin",
        "in1d",
        "sort",
        "argsort",
        "argmax",
        "argmin",
        "min",
        "max",
        "amin",
        "amax",
        "sum",
        "mean",
        "all",
        "any",
        "allclose",
        "array_equal",
        "rot90",
        "flip",
        "fliplr",
        "flipud",
        "transpose",
        "reshape",
        "ravel",
        "pad",
        "tile",
        "repeat",
        "kron",
        "concatenate",
        "stack",
        "hstack",
        "vstack",
        "split",
        "array_split",
        "hsplit",
        "vsplit",
        "delete",
        "insert",
        "take",
        "roll",
        "clip",
        "maximum",
        "minimum",
        "abs",
        "sign",
        "diff",
        "cumsum",
        "logical_and",
        "logical_or",
        "logical_xor",
        "logical_not",
        "logical_and",
        "eye",
        "diag",
        "diagonal",
        "fill_diagonal",
        "triu",
        "tril",
        "outer",
        "ix_",
        "unravel_index",
        "ravel_multi_index",
        "int64",
        "int32",
        "int16",
        "int8",
        "uint8",
        "bool_",
        "ndarray",
    }
)
NUMPY_FUNCTIONS = NUMPY_FUNCTIONS | frozenset(
    {
        "prod",
        "ptp",
        "squeeze",
        "expand_dims",
        "broadcast_to",
        "moveaxis",
        "swapaxes",
        "block",
        "select",
        "floor",
        "ceil",
        "round",
        "rint",
        "ndindex",
        "copyto",
        "int_",
        "float32",
        "float64",
    }
)
ARRAY_METHODS = frozenset(
    {
        "shape",
        "size",
        "ndim",
        "dtype",
        "T",
        "copy",
        "astype",
        "tolist",
        "reshape",
        "ravel",
        "flatten",
        "transpose",
        "sum",
        "mean",
        "min",
        "max",
        "all",
        "any",
        "argmax",
        "argmin",
        "argsort",
        "sort",
        "nonzero",
        "fill",
        "repeat",
        "diagonal",
        "item",
        "squeeze",
        "append",
        "extend",
        "pop",
        "popleft",
        "appendleft",
        "remove",
        "clear",
        "reverse",
        "index",
        "count",
        "add",
        "discard",
        "update",
        "get",
        "items",
        "keys",
        "values",
        "intersection",
        "union",
        "difference",
        "issubset",
        "most_common",
        "setdefault",
    }
)
ARRAY_METHODS = ARRAY_METHODS | frozenset(
    {"prod", "ptp", "reduce", "swapaxes", "symmetric_difference"}
)
SAFE_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "int",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "range",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "isinstance",
        "ValueError",
        "IndexError",
    }
)
SAFE_BUILTINS = SAFE_BUILTINS | frozenset({"iter"})
HELPER_NAMES = frozenset(
    {
        "components",
        "bbox",
        "tile_transform",
        "classify_regions",
        "deque",
        "Counter",
        "defaultdict",
    }
)
FORBIDDEN_NODES = (
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.With,
    ast.AsyncWith,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
)


def validate_source(source: str) -> ast.Module:
    if not 1 <= len(source) <= 24_000:
        raise ValueError("Program size must be 1..24000 characters")
    tree = ast.parse(source)
    if sum(1 for _ in ast.walk(tree)) > 5000:
        raise ValueError("Program AST exceeds resource limit")
    functions = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    transform = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "transform"
    ]
    if (
        len(transform) != 1
        or len(transform[0].args.args) != 1
        or transform[0].args.args[0].arg != "grid"
    ):
        raise ValueError(
            "Required signature: def transform(grid: np.ndarray) -> np.ndarray"
        )
    if (
        transform[0].args.defaults
        or transform[0].args.vararg
        or transform[0].args.kwarg
        or transform[0].args.kwonlyargs
    ):
        raise ValueError("transform must take exactly one grid argument")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"Unsupported Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and (
            (node.id.startswith("_") and node.id != "_")
            or node.id
            in {
                "open",
                "eval",
                "exec",
                "compile",
                "globals",
                "locals",
                "getattr",
                "setattr",
                "vars",
                "type",
                "input",
                "help",
                "breakpoint",
            }
        ):
            raise ValueError(f"Forbidden name: {node.id}")
        if isinstance(node, ast.Attribute):
            if (
                node.attr.startswith("_")
                or node.attr not in ARRAY_METHODS | NUMPY_FUNCTIONS
            ):
                raise ValueError(f"Forbidden attribute: {node.attr}")
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "np"
                and node.attr not in NUMPY_FUNCTIONS
            ):
                raise ValueError(f"Unsupported numpy capability: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in SAFE_BUILTINS | HELPER_NAMES | functions:
                    raise ValueError(f"Unsupported call: {node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in {"ndarray", "dtype", "shape", "size", "ndim", "T"}:
                    raise ValueError("Attribute is not an exposed callable")
            else:
                raise ValueError("Indirect calls are forbidden")
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list or node.name.startswith("_"):
                raise ValueError("Decorators and private functions are forbidden")
            node.returns = None
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                arg.annotation = None
        if isinstance(node, ast.Import):
            if any(
                alias.name != "numpy" or alias.asname != "np" for alias in node.names
            ):
                raise ValueError("Only import numpy as np is exposed")
        if isinstance(node, ast.ImportFrom):
            if (
                node.module != "collections"
                or node.level
                or any(
                    alias.name not in {"deque", "Counter", "defaultdict"}
                    or alias.asname
                    for alias in node.names
                )
            ):
                raise ValueError("Only approved collections helpers are exposed")
    # Imports are interpreted as access to already-provided capabilities.
    tree.body = [
        node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if not isinstance(node, ast.FunctionDef):
            raise ValueError(
                "Only functions and a module docstring are allowed at top level"
            )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports inside a function are forbidden")
    return ast.fix_missing_locations(tree)


class WorkerItem(TypedDict):
    output: list[list[int]] | None
    error: str | None


def _numpy_import(
    name: str,
    globals: dict[str, object] | None = None,
    locals: dict[str, object] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> ModuleType:
    # NumPy's C API consults the caller's __import__ even for scalar reductions.
    # Generated ASTs still cannot call __import__ or perform arbitrary imports.
    if level != 0 or not (name == "numpy" or name.startswith("numpy.")):
        raise ImportError(f"Internal import capability denied: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _worker_main() -> None:
    payload = json.loads(sys.stdin.buffer.read(2_000_000))
    source, inputs = payload["source"], payload["inputs"]
    tree = validate_source(source)
    compiled = compile(tree, "<generated-arc-program>", "exec", dont_inherit=True)
    exposed = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    exposed["__import__"] = _numpy_import
    outputs: list[WorkerItem] = []
    for value in inputs:
        try:
            namespace: dict[str, object] = {
                "__builtins__": exposed.copy(),
                "np": np,
                "components": components,
                "bbox": bbox,
                "tile_transform": tile_transform,
                "classify_regions": classify_regions,
                "deque": deque,
                "Counter": Counter,
                "defaultdict": defaultdict,
            }
            exec(compiled, namespace, namespace)
            transform = cast(Callable[[Grid], npt.ArrayLike], namespace["transform"])
            output = as_grid(transform(as_grid(value)))
            outputs.append({"output": output.tolist(), "error": None})
        except Exception as error:
            outputs.append(
                {
                    "output": None,
                    "error": f"{type(error).__name__}: {str(error)[:1500]}",
                }
            )
    sys.stdout.write(json.dumps({"items": outputs}, separators=(",", ":")))


class WindowsJob:
    """Resource containment; this is not an OS security-token sandbox."""

    def __init__(self, memory_mb: int | None = None) -> None:
        self.handle: int | None = None
        if os.name != "nt":
            return
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("process_time", ctypes.c_int64),
                ("job_time", ctypes.c_int64),
                ("flags", wintypes.DWORD),
                ("min_working", ctypes.c_size_t),
                ("max_working", ctypes.c_size_t),
                ("active", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD),
            ]

        class IOCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_uint64)
                for name in (
                    "read_ops",
                    "write_ops",
                    "other_ops",
                    "read_bytes",
                    "write_bytes",
                    "other_bytes",
                )
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("basic", BasicLimits),
                ("io", IOCounters),
                ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t),
                ("peak_job", ctypes.c_size_t),
            ]

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        api.CreateJobObjectW.restype = wintypes.HANDLE
        api.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        api.SetInformationJobObject.restype = wintypes.BOOL
        api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        api.AssignProcessToJobObject.restype = wintypes.BOOL
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        self.api = api
        handle = api.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        self.handle = int(handle)
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # KILL_ON_JOB_CLOSE
        if memory_mb is not None:
            limits.basic.flags |= 0x100  # PROCESS_MEMORY
            limits.process_memory = memory_mb * 1024 * 1024
        if not api.SetInformationJobObject(
            handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            self.close()
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")

    def assign(self, process: subprocess.Popen[bytes]) -> None:
        if self.handle is not None and not self.api.AssignProcessToJobObject(
            self.handle, int(getattr(process, "_handle"))
        ):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def close(self) -> None:
        if self.handle is not None:
            self.api.CloseHandle(self.handle)
            self.handle = None


@dataclass(frozen=True)
class SandboxResult:
    items: tuple[WorkerItem, ...]
    error: str | None
    seconds: float
    timed_out: bool = False


class ProgramExecutor:
    """AST capability filter + restricted exec in a disposable resource-limited process.

    Suitable for constrained generated ARC functions; not a general hostile-code
    security boundary. No expected outputs or evaluation data enter the child.
    """

    def __init__(
        self, timeout: float = PROGRAM_TIMEOUT, worker_memory_mb: int = 512
    ) -> None:
        if not 0 < timeout <= 5 or not 128 <= worker_memory_mb <= 1024:
            raise ValueError("Invalid sandbox limits")
        self.timeout, self.worker_memory_mb = timeout, worker_memory_mb

    def execute(
        self, source: str, inputs: Sequence[Grid], deadline: float = math.inf
    ) -> SandboxResult:
        started = time.perf_counter()
        try:
            validate_source(source)
        except (ValueError, SyntaxError, RecursionError) as error:
            return SandboxResult(
                (), f"{type(error).__name__}: {error}", time.perf_counter() - started
            )
        timeout = min(self.timeout, deadline - time.perf_counter())
        if timeout <= 0.1:
            return SandboxResult((), "Evaluation deadline exhausted", 0.0, True)
        data = json.dumps(
            {"source": source, "inputs": [as_grid(a).tolist() for a in inputs]}
        ).encode()
        environment = os.environ.copy()
        environment.update(
            OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
        )
        job = WindowsJob(self.worker_memory_mb)
        process: subprocess.Popen[bytes] | None = None
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).resolve()),
                    "--program-worker",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            job.assign(process)
            stdout, stderr = process.communicate(
                data, timeout=max(0.01, timeout - (time.perf_counter() - started))
            )
            if process.returncode:
                return SandboxResult(
                    (),
                    f"Worker exit {process.returncode}: {stderr.decode(errors='replace')[-1500:]}",
                    time.perf_counter() - started,
                )
            response = json.loads(stdout)
            items = response.get("items")
            if not isinstance(items, list) or len(items) != len(inputs):
                raise ValueError("Malformed worker response")
            return SandboxResult(
                tuple(cast(WorkerItem, item) for item in items),
                None,
                time.perf_counter() - started,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                (),
                "Program exceeded 5 seconds or remaining evaluation budget",
                time.perf_counter() - started,
                True,
            )
        except (OSError, ValueError) as error:
            return SandboxResult(
                (), f"{type(error).__name__}: {error}", time.perf_counter() - started
            )
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.communicate()
            job.close()


@dataclass(frozen=True)
class Verification:
    score: int
    max_score: int
    actual: tuple[WorkerItem, ...]
    test_predictions: tuple[Grid | None, ...]
    error: str | None
    seconds: float

    @property
    def successful(self) -> bool:
        return self.max_score > 0 and self.score == self.max_score


def verify_program(
    executor: ProgramExecutor,
    source: str,
    examples: Sequence[Example],
    test_inputs: Sequence[Grid],
    deadline: float,
) -> Verification:
    executed = executor.execute(
        source, [a for a, _ in examples] + list(test_inputs), deadline
    )
    score = 0
    for item, (_, expected) in zip(executed.items, examples):
        if item["output"] is not None and np.array_equal(
            np.asarray(item["output"]), expected
        ):
            score += 1
    predictions: list[Grid | None] = []
    for index in range(len(examples), len(examples) + len(test_inputs)):
        prediction_item = executed.items[index] if index < len(executed.items) else None
        predictions.append(
            None
            if prediction_item is None or prediction_item["output"] is None
            else as_grid(prediction_item["output"])
        )
    return Verification(
        score,
        len(examples),
        executed.items[: len(examples)],
        tuple(predictions),
        executed.error,
        executed.seconds,
    )


def extract_programs(content: str) -> list[str]:
    """Recover only complete JSON candidate objects, including a truncated stream."""
    match = re.search(r'"programs"\s*:\s*\[', content)
    if match is None:
        return []
    decoder = json.JSONDecoder()
    position = match.end()
    programs: list[str] = []
    while position < len(content):
        while position < len(content) and content[position] in " \t\r\n,":
            position += 1
        if position >= len(content) or content[position] == "]":
            break
        try:
            value, position = decoder.raw_decode(content, position)
        except json.JSONDecodeError:
            break
        code = value.get("code") if isinstance(value, dict) else None
        if isinstance(code, str):
            clean = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip()).strip()
            programs.append(clean)
    return programs


class Generator(Protocol):
    def generate(
        self, prompt: str, count: int, deadline: float, seed: int
    ) -> list[str]: ...


class LLMProgramGenerator:
    def __init__(
        self,
        model: str = MODEL,
        base_url: str = "http://localhost:11434",
        context: int = 8192,
    ) -> None:
        if not 4096 <= context <= 32768:
            raise ValueError("Invalid LLM context budget")
        self.model, self.base_url, self.context = model, base_url.rstrip("/"), context
        self.calls, self.seconds = 0, 0.0
        self.errors: list[str] = []
        self.response_log: list[dict[str, object]] = []
        self.owned_load = False
        self.model_details: dict[str, object] = {}

    def prepare(self) -> None:
        with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as response:
            tags = json.load(response)
        matches = [
            item
            for item in tags.get("models", [])
            if item.get("name") == self.model or item.get("model") == self.model
        ]
        if not matches:
            raise RuntimeError(
                f"Required model is not installed: {self.model}. No substitute was selected."
            )
        self.model_details = {
            key: matches[0].get(key) for key in ("name", "digest", "size", "details")
        }
        with urllib.request.urlopen(f"{self.base_url}/api/ps", timeout=5) as response:
            running = json.load(response)
        self.owned_load = not any(
            item.get("name") == self.model or item.get("model") == self.model
            for item in running.get("models", [])
        )

    def generate(
        self, prompt: str, count: int, deadline: float, seed: int
    ) -> list[str]:
        if not 1 <= count <= 10 or len(prompt) > 100_000:
            raise ValueError("Invalid generation request")
        remaining = deadline - time.perf_counter()
        if remaining <= 0.2:
            return []
        schema = {
            "type": "object",
            "required": ["programs"],
            "properties": {
                "programs": {
                    "type": "array",
                    "minItems": count,
                    "maxItems": count,
                    "items": {
                        "type": "object",
                        "required": ["code"],
                        "properties": {"code": {"type": "string"}},
                    },
                }
            },
        }
        payload = {
            "model": self.model,
            "system": "You are an ARC program synthesizer. Return executable Python functions as JSON. No explanations.",
            "prompt": prompt,
            "stream": True,
            "think": False,
            "format": schema,
            "keep_alive": "10m",
            "options": {
                "temperature": TEMPERATURE,
                "seed": seed,
                "num_ctx": self.context,
                "num_predict": min(4500, count * 450 + 550),
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        started, content = time.perf_counter(), ""
        self.calls += 1
        try:
            with urllib.request.urlopen(
                request, timeout=max(0.1, min(remaining, 45))
            ) as response:
                while time.perf_counter() < deadline:
                    line = response.readline()
                    if not line:
                        break
                    envelope = json.loads(line)
                    if "error" in envelope:
                        raise ValueError(str(envelope["error"]))
                    content += str(envelope.get("response", ""))
                    if len(extract_programs(content)) >= count or envelope.get("done"):
                        break
        except (OSError, ValueError) as error:
            self.errors.append(f"{type(error).__name__}: {error}")
        finally:
            elapsed = time.perf_counter() - started
            self.seconds += elapsed
            recovered = extract_programs(content)[:count]
            self.response_log.append(
                {
                    "requested": count,
                    "completed": len(recovered),
                    "seconds": elapsed,
                    "response_characters": len(content),
                    "deadline_reached": time.perf_counter() >= deadline,
                    "empty_response_preview": content[:160] if not recovered else None,
                }
            )
        return extract_programs(content)[:count]

    def unload_owned(self, deadline: float) -> None:
        remaining = deadline - time.perf_counter()
        if not self.owned_load or self.calls == 0 or remaining <= 0.2:
            return
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            json.dumps({"model": self.model, "keep_alive": 0}).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=min(2, remaining)) as response:
                response.read()
        except OSError as error:
            self.errors.append(f"Owned model unload: {error}")


def grid_embedding(a: Grid) -> tuple[float, ...]:
    histogram = np.bincount(a.ravel(), minlength=10) / a.size
    bg = int(histogram.argmax())
    locations = np.argwhere(a != bg)
    h, w = a.shape
    box_height, box_width = (
        (0, 0)
        if not len(locations)
        else tuple(locations.max(axis=0) - locations.min(axis=0) + 1)
    )
    features = [
        h / 30,
        w / 30,
        h / max(h, w),
        w / max(h, w),
        len(np.unique(a)) / 10,
        float((a != bg).mean()),
        float(np.array_equal(a, np.flip(a, 0))),
        float(np.array_equal(a, np.flip(a, 1))),
        float(box_height) / 30,
        float(box_width) / 30,
        min(len(components(a, bg)), 30) / 30,
        float(np.std(np.mean(a != bg, axis=0))),
        float(np.std(np.mean(a != bg, axis=1))),
    ]
    return tuple(float(x) for x in np.concatenate((features, histogram)))


def task_embedding(examples: Sequence[Example]) -> tuple[float, ...]:
    return tuple(
        float(x)
        for x in np.mean(
            [grid_embedding(a) + grid_embedding(b) for a, b in examples], axis=0
        )
    )


@dataclass(frozen=True)
class LibraryEntry:
    task_id: str
    embedding: tuple[float, ...]
    code: str
    examples: tuple[tuple[list[list[int]], list[list[int]]], ...]
    source: str


class ProgramLibrary:
    def __init__(self, capacity: int = 128) -> None:
        if capacity < 1:
            raise ValueError("Library capacity must be positive")
        self.capacity = capacity
        self.entries: list[LibraryEntry] = []

    def retrieve(
        self, examples: Sequence[Example], task_id: str, top_k: int = 5
    ) -> list[LibraryEntry]:
        target = np.asarray(task_embedding(examples))
        return sorted(
            (item for item in self.entries if item.task_id != task_id),
            key=lambda item: float(np.linalg.norm(target - np.asarray(item.embedding))),
        )[:top_k]

    def store(
        self,
        task_id: str,
        examples: Sequence[Example],
        code: str,
        verified: Verification,
        source: str,
    ) -> bool:
        if not verified.successful:
            return False
        validate_source(code)
        if any(
            entry.task_id == task_id and entry.code == code for entry in self.entries
        ):
            return False
        self.entries.append(
            LibraryEntry(
                task_id,
                task_embedding(examples),
                code,
                tuple((a.tolist(), b.tolist()) for a, b in examples[:3]),
                source,
            )
        )
        self.entries = self.entries[-self.capacity :]
        return True

    def save(self, path: Path) -> None:
        atomic_json(
            path,
            {
                "schema": 11,
                "success_criterion": "all training examples, never held-out test success",
                "entries": [
                    {
                        "task_id": e.task_id,
                        "embedding": list(e.embedding),
                        "code": e.code,
                        "examples": list(e.examples),
                        "source": e.source,
                    }
                    for e in self.entries
                ],
            },
        )


class WorldModelImagination:
    """GPU ridge world model of output-grid features, adapted to demonstrations.

    Confidence is an uncalibrated consistency estimate, not a correctness proof.
    Actual candidate test grids are obtained by isolated program execution.
    """

    def __init__(self, examples: Sequence[Example], device: str = "cuda") -> None:
        import torch

        self.torch = torch
        self.device = torch.device(
            device if device != "cuda" or torch.cuda.is_available() else "cpu"
        )
        x = torch.tensor(
            [grid_embedding(a) + (1.0,) for a, _ in examples],
            dtype=torch.float32,
            device=self.device,
        )
        y = torch.tensor(
            [grid_embedding(b) for _, b in examples],
            dtype=torch.float32,
            device=self.device,
        )
        ridge = torch.eye(x.shape[1], device=self.device) * 0.05
        self.weights = torch.linalg.solve(x.T @ x + ridge, x.T @ y)
        self.training_mse = float((x @ self.weights - y).square().mean().item())

    def confidence(
        self, inputs: Sequence[Grid], predictions: Sequence[Grid | None]
    ) -> float:
        if not inputs or any(item is None for item in predictions):
            return 0.0
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor(
                [grid_embedding(a) + (1.0,) for a in inputs],
                dtype=torch.float32,
                device=self.device,
            )
            actual = torch.tensor(
                [grid_embedding(cast(Grid, a)) for a in predictions],
                dtype=torch.float32,
                device=self.device,
            )
            mse = (x @ self.weights - actual).square().mean()
            return float(torch.exp(-10 * mse).item())


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


REFERENCE_EXAMPLES = (
    {
        "label": "authored illustration: unrelated horizontal-flip task",
        "input": [[1, 2, 3], [4, 5, 6]],
        "output": [[3, 2, 1], [6, 5, 4]],
        "code": "def transform(grid: np.ndarray) -> np.ndarray:\n    return np.fliplr(grid).copy()",
    },
    {
        "label": "authored illustration: unrelated recoloring task",
        "input": [[0, 1], [1, 0]],
        "output": [[0, 2], [2, 0]],
        "code": "def transform(grid: np.ndarray) -> np.ndarray:\n    return np.where(grid == 1, 2, grid)",
    },
)


def prompt_grid(value: npt.ArrayLike) -> list[str]:
    return [
        "".join(str(int(cell)) for cell in row) for row in np.asarray(value).tolist()
    ]


def make_prompt(
    examples: Sequence[Example],
    retrieved: Sequence[LibraryEntry],
    count: int,
    correction: tuple[str, Verification] | None = None,
) -> tuple[str, dict[str, int]]:
    current = [
        {"input": prompt_grid(a), "output": prompt_grid(b)} for a, b in examples[:5]
    ]
    references: list[dict[str, object]] = []
    for entry in retrieved[:5]:
        record: dict[str, object] = {
            "label": "previous different task; do not apply without verification",
            "code": entry.code,
        }
        if (
            len(current) + sum("input" in item for item in references) < 5
            and entry.examples
        ):
            record.update(
                input=prompt_grid(entry.examples[0][0]),
                output=prompt_grid(entry.examples[0][1]),
            )
        references.append(record)
    authored = 0
    while len(current) + sum("input" in item for item in references) < 3:
        references.append(dict(REFERENCE_EXAMPLES[authored]))
        authored += 1
    prompt = f"""Generate {count} DIFFERENT Python algorithms for the CURRENT ARC task.
Return JSON {{"programs":[{{"code":"def transform(grid: np.ndarray) -> np.ndarray:\\n    ..."}}]}}.
Infer a rule consistent with ALL current demonstrations. Return integer numpy arrays with colors 0..9, shape 1..30.
Use concise functions (prefer 2-20 lines). Do not describe rules in prose. Do not hardcode input/output grids.
Current grids use digit-string rows: "012" means [0,1,2]. transform receives a numpy INTEGER MATRIX, not strings.
Available: np (numpy), normal safe builtins, deque, Counter, defaultdict.
Optional pure helpers: components(grid, background=0, diagonal=False, monochrome=True) returns connected lists of (row,col);
bbox(cells) returns (top,left,bottom_exclusive,right_exclusive). Analyze sizes, holes, boundaries, repetitions, symmetry, objects.
No filesystem, networking, imports other than 'import numpy as np' or approved collections helpers, no introspection.
Use numpy operations and explicit loops. No scipy, cv2, pandas, np.random, np.load/save, getattr, globals, eval or exec.
Each function runs with fresh globals on each input. Calls and recursion must finish within five seconds.
Reference programs below solve DIFFERENT tasks; they are programming examples, not extra current-task demonstrations.
References: {json.dumps(references, separators=(",", ":"))}
CURRENT TASK demonstrations: {json.dumps(current, separators=(",", ":"))}
"""
    if correction is not None:
        code, result = correction
        feedback: dict[str, object] = {
            "previous_code": code,
            "score": result.score,
            "max_score": result.max_score,
            "execution_error": result.error,
        }
        for index, (a, expected) in enumerate(examples):
            actual = (
                result.actual[index]
                if index < len(result.actual)
                else {"output": None, "error": result.error}
            )
            if actual["output"] is None or not np.array_equal(
                actual["output"], expected
            ):
                feedback.update(
                    input=prompt_grid(a),
                    expected_output=prompt_grid(expected),
                    actual_output=None
                    if actual["output"] is None
                    else prompt_grid(actual["output"]),
                    error=actual["error"],
                )
                break
        prompt += (
            "\nNeSTR execution feedback (training only). Correct the function, preserving correct examples:\n"
            + json.dumps(feedback, separators=(",", ":"))
        )
    return prompt, {
        "current_demonstrations": len(current),
        "reference_programs": len(retrieved[:5]),
        "authored_reference_examples": authored,
        "few_shot_pairs_total": len(current)
        + sum("input" in item for item in references),
    }


@dataclass(frozen=True)
class Candidate:
    code: str
    verification: Verification
    confidence: float
    source: str
    slot: int
    iteration: int

    @property
    def rank(self) -> tuple[float, ...]:
        valid_test = all(
            value is not None for value in self.verification.test_predictions
        )
        return (
            float(self.verification.score),
            float(valid_test),
            self.confidence,
            -float(len(self.code)),
        )


def v10_seed_programs(examples: Sequence[Example]) -> list[str]:
    # Preserve the existing two generic learned structures, not task-ID solutions.
    import cmn_sr_v10 as v10

    programs = []
    for op in v10.learned_structures(examples):
        if op.op == "tile_transforms":
            fy, fx, pattern = op.args
            programs.append(
                "def transform(grid: np.ndarray) -> np.ndarray:\n    return tile_transform(grid, "
                + repr(fy)
                + ", "
                + repr(fx)
                + ", "
                + repr(json.loads(str(pattern)))
                + ")"
            )
        elif op.op == "region_classifier":
            tree = json.loads(str(op.args[0]))
            programs.append(
                "def transform(grid: np.ndarray) -> np.ndarray:\n    return classify_regions(grid, "
                + repr(tree)
                + ")"
            )
    return programs


class NeSTRSolver:
    def __init__(
        self,
        generator: Generator,
        library: ProgramLibrary | None = None,
        executor: ProgramExecutor | None = None,
        device: str = "cuda",
    ) -> None:
        self.generator = generator
        self.library = library if library is not None else ProgramLibrary()
        self.executor = executor if executor is not None else ProgramExecutor()
        self.device = device

    def solve(
        self,
        task_id: str,
        examples: Sequence[Example],
        test_inputs: Sequence[Grid],
        deadline: float,
        seeds: Sequence[str] = (),
        progress: Callable[[dict[str, object]], None] | None = None,
    ) -> tuple[Candidate, dict[str, object]]:
        started = time.perf_counter()
        world = WorldModelImagination(examples, self.device)
        retrieved = self.library.retrieve(examples, task_id, 5)
        all_candidates: list[Candidate] = []
        cache: dict[str, Verification] = {}
        correction_counts: list[int] = []

        def consider(code: str, source: str, slot: int, iteration: int) -> Candidate:
            key = hashlib.sha256(code.encode()).hexdigest()
            checked = cache.get(key)
            if checked is None:
                checked = verify_program(
                    self.executor, code, examples, test_inputs, deadline
                )
                cache[key] = checked
            confidence = world.confidence(test_inputs, checked.test_predictions)
            candidate = Candidate(code, checked, confidence, source, slot, iteration)
            all_candidates.append(candidate)
            return candidate

        best = consider(
            "def transform(grid: np.ndarray) -> np.ndarray:\n    return grid.copy()",
            "identity_fallback",
            -1,
            0,
        )
        for source in seeds:
            if deadline - time.perf_counter() < 1:
                break
            candidate = consider(source, "v10_generic_seed", -1, 0)
            best = max(best, candidate, key=lambda item: item.rank)
        for entry in retrieved:
            if deadline - time.perf_counter() < 1:
                break
            candidate = consider(entry.code, "library_transfer", -1, 0)
            best = max(best, candidate, key=lambda item: item.rank)
        prompt, prompt_stats = make_prompt(examples, retrieved, CANDIDATES_PER_TASK)
        remaining = max(0.0, deadline - time.perf_counter())
        generation_deadline = deadline - min(10.0, remaining * 0.2)
        if progress is not None:
            progress(
                {
                    "phase": "generating",
                    "task_id": task_id,
                    "requested": CANDIDATES_PER_TASK,
                    "seconds_remaining": remaining,
                }
            )
        codes: list[str] = []
        requested_batches: list[int] = []
        last_completed = 0
        while len(codes) < CANDIDATES_PER_TASK and len(requested_batches) < 10:
            if generation_deadline - time.perf_counter() <= 0.5:
                break
            missing = CANDIDATES_PER_TASK - len(codes)
            batch = (
                missing
                if not requested_batches
                else min(missing, 1 if last_completed == 0 else 3)
            )
            batch_prompt = (
                prompt
                if not requested_batches
                else make_prompt(examples, retrieved, batch)[0]
            )
            generated = self.generator.generate(
                batch_prompt,
                batch,
                generation_deadline,
                1000 + len(self.library.entries) + len(requested_batches) * 97,
            )
            requested_batches.append(batch)
            last_completed = len(generated)
            codes.extend(generated[:missing])
        initial: list[Candidate] = []
        for slot, source in enumerate(codes):
            candidate = consider(source, "llm", slot, 0)
            initial.append(candidate)
            correction_counts.append(0)
            best = max(best, candidate, key=lambda item: item.rank)
        # Round robin over failed candidates; retain the best version of every slot.
        for iteration in range(1, MAX_CORRECTIONS + 1):
            if deadline - time.perf_counter() < 2:
                break
            failed = sorted(
                (
                    candidate
                    for candidate in initial
                    if not candidate.verification.successful
                ),
                key=lambda item: item.rank,
                reverse=True,
            )
            if not failed:
                break
            for previous in failed:
                if deadline - time.perf_counter() < 2:
                    break
                prompt, _ = make_prompt(
                    examples, retrieved, 1, (previous.code, previous.verification)
                )
                corrected = self.generator.generate(
                    prompt, 1, deadline - 0.8, 2000 + previous.slot * 10 + iteration
                )
                correction_counts[previous.slot] += 1
                for source in corrected:
                    candidate = consider(
                        source, "llm_correction", previous.slot, iteration
                    )
                    initial[previous.slot] = max(
                        previous, candidate, key=lambda item: item.rank
                    )
                    best = max(best, candidate, key=lambda item: item.rank)
                if progress is not None:
                    progress(
                        {
                            "phase": "correcting",
                            "task_id": task_id,
                            "slot": previous.slot,
                            "iteration": iteration,
                            "best_score": best.verification.score,
                            "max_score": len(examples),
                        }
                    )
        # Store before held-out answers are scored, including only training-verified programs.
        successful = sorted(
            (c for c in all_candidates if c.verification.successful),
            key=lambda c: c.rank,
            reverse=True,
        )
        stored = 0
        for candidate in successful:
            if stored >= 3:
                break
            stored += int(
                self.library.store(
                    task_id,
                    examples,
                    candidate.code,
                    candidate.verification,
                    candidate.source,
                )
            )
        details: dict[str, object] = {
            "seconds": time.perf_counter() - started,
            "candidate_target": CANDIDATES_PER_TASK,
            "generated_candidates": len(codes),
            "generation_request_batches": requested_batches,
            "verification_attempts_initial": len(initial),
            "executed_initial_candidates": sum(
                bool(c.verification.actual) for c in initial
            ),
            "unique_initial_candidates": len(set(codes)),
            "generation_target_met": len(codes) == CANDIDATES_PER_TASK,
            "correction_limit": MAX_CORRECTIONS,
            "corrections_per_candidate": correction_counts,
            "budget_exhausted": time.perf_counter() >= deadline - 1,
            "prompt": prompt_stats,
            "retrieved_task_ids": [item.task_id for item in retrieved],
            "library_entries_added_before_test_scoring": stored,
            "best_program": best.code,
            "score": best.verification.score,
            "max_score": len(examples),
            "source": best.source,
            "world_confidence_estimate": best.confidence,
            "world_model_device": str(world.device),
            "world_model_training_mse": world.training_mse,
            "world_confidence_calibrated": False,
            "program_history": [
                {
                    "slot": c.slot,
                    "iteration": c.iteration,
                    "source": c.source,
                    "code": c.code,
                    "score": c.verification.score,
                    "max_score": c.verification.max_score,
                    "error": c.verification.error,
                    "world_confidence_estimate": c.confidence,
                    "actual_training_outputs": list(c.verification.actual),
                }
                for c in all_candidates
            ],
        }
        return best, details


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CMN-SR v11: Python program synthesis under a 600-second wall budget"
    )
    parser.add_argument("--budget", type=float, default=600.0)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", type=Path, default=Path.cwd() / ".arc_agi_cache")
    parser.add_argument(
        "--report", type=Path, default=Path.cwd() / "cmn_sr_v11_results.json"
    )
    parser.add_argument(
        "--library", type=Path, default=Path.cwd() / "cmn_sr_v11_library.json"
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path.cwd() / "cmn_sr_v10_results.json"
    )
    parser.add_argument(
        "--internal-evaluate", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--absolute-deadline", type=float, default=math.inf, help=argparse.SUPPRESS
    )
    parser.add_argument("--run-id", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 2 <= args.budget <= 600:
        parser.error("Budget must be 2..600 seconds total, not per task")
    return args


def _evaluate(args: argparse.Namespace) -> None:
    context = Path(__file__).resolve().parent
    if (context / "codex_task").is_dir():
        context = context / "codex_task"
    if str(context) not in sys.path:
        sys.path.insert(0, str(context))
    import torch
    import cmn_sr_v9 as v9

    deadline = args.absolute_deadline
    if os.environ.get("CMN_LLM_BACKEND", "ollama").strip().lower() == "gemini":
        import gemini_llm

        generator: LLMProgramGenerator | gemini_llm.GeminiProgramGenerator = (
            gemini_llm.GeminiProgramGenerator(
                model=os.environ.get("CMN_GEMINI_MODEL"),
                context=args.context,
            )
        )
    else:
        generator = LLMProgramGenerator(args.model, args.base_url, args.context)
    generator.prepare()  # Exact requested model; never silently fall back to a variant.
    tasks = v9.load_arc_tasks(args.cache, 10, "evaluation")
    task_ids = [task.get("id", "") for task in tasks]
    comparable = False
    if args.baseline.exists():
        prior = json.loads(args.baseline.read_text(encoding="utf-8"))
        prior_ids = [task["task_id"] for task in prior["evaluation"]["tasks"]]
        if task_ids != prior_ids:
            raise ValueError("Selected tasks do not match the v10 evaluation cohort")
        comparable = True
    library = ProgramLibrary()
    solver = NeSTRSolver(generator, library, device=args.device)
    records: list[dict[str, object]] = []
    report: dict[str, object] = {
        "version": 11,
        "run_id": args.run_id,
        "python": sys.version,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arc_revision": v9.ARC_REVISION,
        "arc_split": "evaluation",
        "task_ids": task_ids,
        "same_tasks_as_v10": comparable,
        "requested_model": args.model,
        "actual_model": generator.model_details,
        "temperature": TEMPERATURE,
        "context_length": args.context,
        "cuda_launch_blocking": os.environ["CUDA_LAUNCH_BLOCKING"],
        "model_owned_load": generator.owned_load,
        "candidate_target_per_task": CANDIDATES_PER_TASK,
        "correction_limit_per_candidate": MAX_CORRECTIONS,
        "program_timeout_seconds": PROGRAM_TIMEOUT,
        "budget_seconds": args.budget,
        "confidence_note": "GPU world-model confidence is estimated, not calibrated; training exact-match count ranks first.",
        "library_note": "Starts empty. Stores all-training-verified code before test scoring; no held-out outputs or correctness labels are stored.",
        "sandbox_note": "AST capability filtering and restricted exec in disposable processes with 512 MiB Windows Job memory limits; not a general hostile-code OS sandbox.",
        "setup_note": "Model installation is a prerequisite. Runtime budget covers process startup, data load, model inference, execution, correction and JSON output.",
        "tasks": records,
        "total": len(tasks),
        "correct": 0,
        "accuracy": 0.0,
        "target_accuracy": 0.6,
        "target_met": False,
        "status": "running",
    }
    atomic_json(args.report, report)
    try:
        for index, task in enumerate(tasks):
            task_id = task_ids[index]
            remaining = deadline - time.perf_counter()
            if remaining < 1:
                records.append(
                    {
                        "task_id": task_id,
                        "success": False,
                        "status": "not_attempted_budget",
                        "generated_candidates": 0,
                        "candidate_target": 10,
                        "score": 0,
                        "max_score": len(task["train"]),
                        "best_program": None,
                    }
                )
                continue
            task_deadline = min(
                deadline - 0.3, time.perf_counter() + remaining / (len(tasks) - index)
            )
            print(
                json.dumps(
                    {
                        "phase": "task_start",
                        "task_id": task_id,
                        "index": index + 1,
                        "remaining_seconds": remaining,
                        "task_budget_seconds": task_deadline - time.perf_counter(),
                    }
                ),
                flush=True,
            )
            examples = [
                (as_grid(pair["input"]), as_grid(pair["output"]))
                for pair in task["train"]
            ]
            test_inputs = [as_grid(pair["input"]) for pair in task["test"]]
            seeds = v10_seed_programs(examples)
            best, details = solver.solve(
                task_id,
                examples,
                test_inputs,
                task_deadline,
                seeds,
                lambda event: print(json.dumps(event), flush=True),
            )
            # Only now read the held-out expected grids. Nothing upstream accepts them.
            expected = [as_grid(pair["output"]) for pair in task["test"]]
            outcomes = [
                prediction is not None and bool(np.array_equal(prediction, target))
                for prediction, target in zip(
                    best.verification.test_predictions, expected
                )
            ]
            success = len(outcomes) == len(expected) and all(outcomes)
            details.update(
                task_id=task_id,
                success=success,
                status="scored",
                test_correct=outcomes,
                predictions=[
                    None if p is None else p.tolist()
                    for p in best.verification.test_predictions
                ],
                library_size_after_task=len(library.entries),
            )
            records.append(details)
            report.update(
                correct=sum(bool(r["success"]) for r in records),
                accuracy=sum(bool(r["success"]) for r in records) / len(tasks),
                llm_calls=generator.calls,
                llm_seconds=generator.seconds,
                llm_errors=generator.errors,
                llm_responses=generator.response_log,
            )
            atomic_json(args.report, report)
            library.save(args.library)
            print(
                json.dumps(
                    {
                        "phase": "task_scored",
                        "task_id": task_id,
                        "success": success,
                        "score": best.verification.score,
                        "max_score": len(examples),
                        "generated_candidates": details["generated_candidates"],
                        "source": best.source,
                        "seconds": details["seconds"],
                    }
                ),
                flush=True,
            )
    finally:
        generator.unload_owned(deadline)
        report.update(
            correct=sum(bool(r["success"]) for r in records),
            accuracy=sum(bool(r["success"]) for r in records) / len(tasks),
            target_met=sum(bool(r["success"]) for r in records) / len(tasks) >= 0.6,
            status="completed" if len(records) == len(tasks) else "interrupted",
            llm_calls=generator.calls,
            llm_seconds=generator.seconds,
            llm_errors=generator.errors,
            llm_responses=generator.response_log,
            library_size=len(library.entries),
            all_candidate_targets_met=len(records) == len(tasks)
            and all(r.get("generated_candidates") == 10 for r in records),
            evaluator_seconds=time.perf_counter() - PROCESS_STARTED,
        )
        atomic_json(args.report, report)
        library.save(args.library)


def run_demo() -> dict[str, object]:
    args = _arguments()
    if args.internal_evaluate:
        _evaluate(args)
        return {}
    # The supervisor enforces the aggregate deadline even if HTTP/native code stalls.
    deadline = PROCESS_STARTED + args.budget - 2.0
    run_id = f"{time.time_ns():x}"
    atomic_json(
        args.report,
        {
            "version": 11,
            "run_id": run_id,
            "status": "starting",
            "tasks": [],
            "total": 10,
            "correct": 0,
            "accuracy": 0.0,
            "target_met": False,
        },
    )
    child_args = sys.argv[1:] + [
        "--internal-evaluate",
        "--absolute-deadline",
        repr(deadline - 0.5),
        "--run-id",
        run_id,
    ]
    job = WindowsJob()
    process: subprocess.Popen[bytes] | None = None
    timed_out = False
    failure: str | None = None
    child_output: deque[str] = deque(maxlen=60)
    reader: threading.Thread | None = None
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), *child_args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        job.assign(process)

        def relay_output() -> None:
            assert process is not None and process.stdout is not None
            for line in iter(process.stdout.readline, b""):
                decoded = line.decode("utf-8", errors="replace").rstrip()
                child_output.append(decoded)
                print(decoded, flush=True)

        reader = threading.Thread(target=relay_output, daemon=True)
        reader.start()
        process.wait(timeout=max(0.1, deadline - time.perf_counter()))
        if process.returncode:
            reader.join(timeout=0.2)
            failure = (
                f"Evaluator exited with code {process.returncode}: "
                + "\n".join(child_output)[-6000:]
            )
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as error:
        failure = f"Supervisor: {type(error).__name__}: {error}"
    finally:
        if process is not None and process.poll() is None:
            process.kill()
        job.close()  # Terminate any still-running generated-program descendants.
        if process is not None:
            process.wait(timeout=0.5)
        if reader is not None:
            reader.join(timeout=0.2)
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = {
            "version": 11,
            "tasks": [],
            "total": 10,
            "correct": 0,
            "accuracy": 0.0,
            "target_met": False,
        }
    report.update(
        wall_seconds=time.perf_counter() - PROCESS_STARTED,
        budget_seconds=args.budget,
        supervisor_timed_out=timed_out,
        evaluator_error=failure,
        within_runtime_budget=time.perf_counter() - PROCESS_STARTED <= args.budget,
    )
    if timed_out:
        report["status"] = "budget_exhausted"
        report["all_candidate_targets_met"] = False
        existing = {item["task_id"] for item in report.get("tasks", [])}
        for task_id in report.get("task_ids", []):
            if task_id not in existing:
                report["tasks"].append(
                    {
                        "task_id": task_id,
                        "success": False,
                        "status": "not_completed_budget",
                        "generated_candidates": 0,
                        "score": 0,
                        "best_program": None,
                    }
                )
    elif failure is not None:
        report["status"] = "failed"
    atomic_json(args.report, report)
    print(
        json.dumps(
            {
                key: report.get(key)
                for key in (
                    "status",
                    "correct",
                    "total",
                    "accuracy",
                    "target_met",
                    "wall_seconds",
                    "within_runtime_budget",
                    "all_candidate_targets_met",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    return cast(dict[str, object], report)


if __name__ == "__main__":
    if "--program-worker" in sys.argv:
        _worker_main()
    else:
        run_demo()
