"""Paired Train prototype. A candidate is an executable editor module, not a solver patch."""

from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from dataclasses import asdict
from typing import Any
import sys
import time
import importlib
import ast
from interface import Input, Trial, Part, Editor

ROOT = Path("D:/AI/AGI")
sys.path.insert(0, str(ROOT / "m2_hyper_rsi/path_search"))
from probe import batch, persist  # noqa: E402
from trial_m1 import render, Edit, freeze  # noqa: E402
from experiment_train import gpu  # noqa: E402
from induce import sites  # noqa: E402
from arena import Arena, load, digest, checked  # noqa: E402

Row = dict[str, Any]
HERE = Path(__file__).parent
FROZEN = ("g0", "f1", "f2", "f3")
N = 4


def sha(p: Path) -> str:
    return str(digest(p.read_bytes()))


def hashed(name: str) -> str:
    return sha(HERE / (name + ".py"))


def extract(code: str) -> Part:
    r, t = sites(code)
    return Part(
        str(ast.get_source_segment(code, r)), str(ast.get_source_segment(code, t))
    )


def data(out: Path, alt: bool) -> Input:
    base = Arena(ROOT, "azr").pool[-1]
    archive = out / "archive.json"
    if not sha(archive).startswith("abb0d8770e540fa6"):
        raise ValueError("archive")
    records = load(archive)
    parent = {
        (r["task"], r["seed"]): r["score"] for r in records if r["arm"] == "parent"
    }
    library: dict[Part, list[float]] = {}
    for row in records:
        g = Edit(**row["edit"])
        if g.sample or g == Edit():
            continue
        code = render(base, g)
        if digest(code.encode()) != row["code"]:
            raise ValueError("genome")
        library.setdefault(extract(code), []).append(
            row["score"] - parent[row["task"], row["seed"]]
        )
    bank = tuple(
        sorted(
            ((p, mean(v)) for p, v in library.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    start = (
        checked(ROOT / "sandbox_outputs/r3e_multigen/retry1/step2.py", "2bc3d286e809")
        .decode()
        .replace("\r\n", "\n")
        if alt
        else base
    )
    return Input(start, extract(start), bank, ())


def screen(r: Row, b: Row) -> bool:
    return bool(
        r["auc"] > b["auc"] + 0.25
        and r["valid"] > b["valid"] + 0.5
        and min(x - y for x, y in zip(r["per_task"], b["per_task"], strict=True)) >= -2
        and r["feasible"] >= b["feasible"]
    )


def prepare(out: Path) -> None:
    ctx = data(out, False)
    plan = dict(
        locked={k: hashed(k) for k in (*FROZEN, "interface", "runner")},
        archive=sha(out / "archive.json"),
        parent=digest(ctx.base.encode()),
        alt=digest(data(out, True).base.encode()),
        protocol="Train 4. Same initial code and archive. G0 plus independent F1..3, F1 shared first proposal. Sequential children handwritten by Codex after evidence, from last promoted editor. Four solver calls per task per seed per editor, two fit seeds (in-loop), two validation seeds for chosen solver. Equal cap 5s, timeout 9.5. No promotion beyond Train. Stop same design after 3.",
        rule="Promote editor only if visible incumbent AUC > parent+.25, mean validation > parent+.5, worst per-task change >= -2, feasible count no lower. Flat picked by validation mean among F1..3. Replay G0/flat/final editors from step2 on fresh fit and 5 fresh check seeds. Require AUC, validation > both +1 and no per-task mean drop >1 or feasibility loss. Same family, not OOD. Roll back G0.",
        fit=[[3001, 3011], [3203, 3209]],
        valid=[[3037, 3041], [3221, 3229, 3251, 3253, 3257]],
        arms=FROZEN,
    )
    freeze(out, "plan", plan)


def run(out: Path, name: str, alt: bool) -> None:
    plan = load(out / "plan.json")
    for f, h in plan["locked"].items():
        if h != hashed(f):
            raise ValueError(f)
    if name not in (*FROZEN, "h2", "h3"):
        raise ValueError("editor")
    if alt and name not in load(out / "selection.json")["names"]:
        raise ValueError("frozen")
    propose: Editor = importlib.import_module(name).propose
    ctx = data(out, alt)
    if digest(ctx.base.encode()) != plan["alt" if alt else "parent"]:
        raise ValueError("parent")
    prefix = "transfer_" if alt else "train_"
    folder = out / (prefix + name)
    folder.mkdir(exist_ok=True)
    parent = "g0"
    if name.startswith("h"):
        parent = load(out / ("round" + str(int(name[1]) - 1) + ".json"))["next"]
    freeze(
        folder,
        "editor",
        dict(
            name=name,
            hash=hashed(name),
            parent=parent,
            parent_hash=hashed(parent),
            plan=sha(out / "plan.json"),
        ),
    )
    if alt and hashed(name) != load(out / "selection.json")["hashes"][name]:
        raise ValueError("bytes")
    a = Arena(ROOT, "azr")
    from r3e_evolve_retry1 import audit_genome_ast

    path = folder / "runs.json"
    rows: list[Row] = load(path) if path.exists() else []
    start = time.monotonic()

    def measure(idx: int, code: str, seeds: list[int]) -> list[Row]:
        if not audit_genome_ast(code, max_lines=550)[0]:
            raise ValueError("AST")
        h = digest(code.encode())
        result = []
        for s in seeds:
            rs = [r for r in rows if r["idx"] == idx and r["seed"] == s]
            if not rs:
                mb = gpu()
                rs = [dict(idx=idx, gpu=mb, **r) for r in batch(ex, s, code)]
                rows.extend(rs)
                persist(path, rows)
            if [r["task"] for r in rs] != list(range(len(a.tasks))) or any(
                r["hash"] != h for r in rs
            ):
                raise ValueError("resume")
            result.extend(rs)
        return result

    fit = plan["fit"][int(alt)]
    test = plan["valid"][int(alt)]
    candidates = [ctx.base]
    curve = []
    best = 0
    peak = 0.0
    decisions = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        ref = measure(0, ctx.base, fit)
        for k in range(1, N + 1):
            p = propose(ctx)
            if p.code in candidates:
                raise ValueError("duplicate")
            candidates.append(p.code)
            trial = measure(k, p.code, fit)

            def values(key: str) -> tuple[float, ...]:
                return tuple(float(r["evidence"][key]) for r in trial)

            scores = values("score")
            gains = tuple(
                v - float(r["evidence"]["score"])
                for v, r in zip(scores, ref, strict=True)
            )
            t = Trial(p, gains, values("violations"), values("violation_mag"))
            ctx = Input(ctx.base, ctx.original, ctx.library, ctx.history + (t,))
            if t.score > peak:
                best, peak = k, t.score
            curve.append(peak)
            decisions.append(dict(proposal=asdict(t), best=best))
            persist(folder / "trajectory.json", decisions)
            print(
                prefix,
                name,
                k,
                p.note,
                round(t.score, 3),
                best,
                round(time.monotonic() - start, 1),
                flush=True,
            )
        freeze(
            folder,
            "choice",
            dict(
                index=best,
                hash=digest(candidates[best].encode()),
                trajectory=sha(folder / "trajectory.json"),
            ),
        )
        valid = measure(5, candidates[best], test)
    result = dict(
        name=name,
        alt=alt,
        curve=curve,
        auc=mean(curve),
        selected=best,
        valid=mean(r["evidence"]["score"] for r in valid),
        per_task=[
            mean(r["evidence"]["score"] for r in valid if r["task"] == i)
            for i in range(4)
        ],
        feasible=sum(r["evidence"]["feasible"] for r in valid),
        total=sum(r["elapsed"] for r in rows),
        runs=sha(path),
        parent=parent,
        lines=len(candidates[best].splitlines()),
        nodes=sum(
            isinstance(n, ast.stmt) for n in ast.walk(ast.parse(candidates[best]))
        ),
    )
    freeze(folder, "result", result)
    print(result, flush=True)
    if not alt and name in ("f1", "h2", "h3"):
        accepted = screen(result, load(out / ("train_" + parent) / "result.json"))
        freeze(
            out,
            "round" + name[1],
            dict(
                candidate=name,
                parent=parent,
                passed=accepted,
                next=name if accepted else parent,
            ),
        )
        print("adopt", accepted, flush=True)


def select(out: Path) -> None:
    flat = max(
        FROZEN[1:], key=lambda n: load(out / ("train_" + n) / "result.json")["valid"]
    )
    final = load(out / "round3.json")["next"]
    names = ["g0", flat, final]
    freeze(out, "selection", dict(names=names, hashes={n: hashed(n) for n in names}))
    print(names)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    for stage in sys.argv[2:]:
        if stage == "prepare":
            prepare(path)
        elif stage == "select":
            select(path)
        elif stage == "transfer":
            for arm in dict.fromkeys(load(path / "selection.json")["names"]):
                run(path, arm, True)
        else:
            run(path, stage, False)
