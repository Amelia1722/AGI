from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import ast
import sys
import re
import time
from typing import Any
import json

ROOT = Path("D:/AI/AGI")
sys.path.insert(0, str(ROOT / "m2_hyper_rsi/induced_train"))
from experiment_train import gpu  # noqa: E402
from induce import validate  # noqa: E402
from arena import Arena, load, save, digest  # noqa: E402

Row = dict[str, Any]
LIMIT = 140000


@dataclass(frozen=True)
class Site:
    line: int
    start: int
    end: int
    owner: str
    parts: tuple[str, ...]


def discover(code: str) -> list[Site]:
    tree = ast.parse(code)
    up = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    out = []
    for t in ast.walk(tree):
        if (
            not isinstance(t, ast.Tuple)
            or not isinstance(t.ctx, ast.Load)
            or not 2 <= len(t.elts) <= 4
        ):
            continue
        p: ast.AST = t
        while isinstance(up[p], ast.IfExp):
            p = up[p]
        holder = up[p]
        if (
            isinstance(holder, ast.Assign)
            and len(holder.targets) == 1
            and isinstance(holder.targets[0], ast.Name)
        ):
            name = holder.targets[0].id
            if not any(
                isinstance(n, ast.Compare)
                and isinstance(n.left, ast.Name)
                and n.left.id == name
                and any(isinstance(a, (ast.Lt, ast.Gt)) for a in n.ops)
                for n in ast.walk(tree)
            ):
                continue
        elif not isinstance(holder, ast.Lambda):
            continue
        if not all(
            isinstance(v, (ast.Subscript, ast.Call, ast.IfExp, ast.BinOp, ast.Name))
            for v in t.elts
        ):
            continue
        while not isinstance(p, ast.FunctionDef):
            p = up[p]
        if t.lineno != t.end_lineno or t.end_col_offset is None:
            raise ValueError("span")
        out.append(
            Site(
                t.lineno,
                t.col_offset,
                t.end_col_offset,
                p.name,
                tuple(map(ast.unparse, t.elts)),
            )
        )
    return sorted(out, key=lambda s: (s.line, s.start))


def rewrite(
    base: str, sites: list[Site], edits: dict[int, str], probe: bool = False
) -> str:
    lines = base.splitlines(True)
    for i, s in reversed(list(enumerate(sites))):
        line = lines[s.line - 1]
        new = edits.get(i, line[s.start : s.end])
        if probe:
            new = f"observe({i},{new})"
        lines[s.line - 1] = line[: s.start] + new + line[s.end :]
    return "".join(lines)


def instrument(code: str, limit: int, counts: int = 0) -> str:
    lines = []
    for line in code.splitlines():
        if not line.strip():
            continue
        if line.startswith("    t_end = "):
            if limit:
                line = f"    t_end = {limit}"
            lines.append("    work = [0]")
            if counts:
                lines.extend(
                    [
                        f"    hits = [0] * {counts}",
                        "    def observe(i, v): hits[i] += 1; return v",
                    ]
                )
        elif limit:
            line = line.replace("time.perf_counter()", "work[0]")
        if counts and line == "    return best_x":
            line = '    raise ValueError("TRACE=" + str([work[0]] + hits))'
        lines.append(line)
        if (
            line.startswith("    def eval_var(")
            or line.startswith("    while ")
            or line.strip().startswith("while (step &")
        ):
            lines.append(" " * (len(line) - len(line.lstrip()) + 4) + "work[0] += 1")
    result = "\n".join(lines) + "\n"
    if len(lines) > 550 or (limit and "time.perf_counter()" in result):
        raise ValueError("instrumentation")
    ast.parse(result)
    return result


def execute(task: int, seed: int, code: str, trace: bool = False) -> Row:
    a = Arena(ROOT, "azr")
    from r3e_evolve_retry1 import _eval_r3e_instance

    start = time.monotonic()
    r = _eval_r3e_instance(
        code, a.tasks[task], time_budget_sec=5.0, seed=seed, hard_timeout_sec=9.5
    )
    data: Row = dict(
        task=task,
        seed=seed,
        hash=digest(code.encode()),
        elapsed=time.monotonic() - start,
        wall_ms=r["wall_ms"],
    )
    if trace:
        hits = re.findall(r"TRACE=(\[[0-9, ]+\])", str(r.get("error_detail")))
        if r["ok"] or not hits:
            raise ValueError(str(r)[:450])
        data["counts"] = json.loads(hits[-1])
    else:
        if not r["ok"]:
            raise ValueError(str(r)[:450])
        data["evidence"] = asdict(validate(r["judge"]))
    return data


def batch(
    ex: ProcessPoolExecutor, seed: int, code: str, trace: bool = False
) -> list[Row]:
    futures = [ex.submit(execute, t, seed, code, trace) for t in range(4)]
    return [f.result() for f in futures]


def persist(path: Path, data: object) -> None:
    for n in range(6):
        try:
            save(path, data)
            return
        except PermissionError:
            if n == 5:
                raise
            time.sleep(0.25 * (n + 1))


def profile(out: Path) -> None:
    base = Arena(ROOT, "azr").pool[-1]
    sites = discover(base)
    print(sites, flush=True)
    path = out / "profile.json"
    rows: list[Row] = load(path) if path.exists() else []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for mode, limit in [("work", LIMIT), ("wall", 0)]:
            for group in ("trace", "serial", "parallel"):
                if any(r["mode"] == mode and r["group"] == group for r in rows):
                    continue
                diag = group == "trace"
                code = (
                    instrument(rewrite(base, sites, {}, True), limit, len(sites))
                    if diag
                    else instrument(base, limit)
                    if limit
                    else base
                )
                mb = gpu()
                results = (
                    batch(ex, 2069, code, diag)
                    if group != "serial"
                    else [execute(t, 2069, code) for t in range(4)]
                )
                rows.extend(dict(mode=mode, group=group, gpu=mb, **r) for r in results)
                persist(path, rows)
                print(
                    mode,
                    group,
                    [
                        (
                            round(r["elapsed"], 2),
                            r.get("counts") or r["evidence"]["score"],
                        )
                        for r in results
                    ],
                    flush=True,
                )
    for t in range(4):
        pair = [
            r["evidence"]
            for r in rows
            if r["mode"] == "work" and r["task"] == t and "evidence" in r
        ]
        if len(pair) != 2 or pair[0] != pair[1]:
            raise ValueError("determinism")


if __name__ == "__main__":
    profile(Path(sys.argv[1]))
