"""Two matched online searches over automatically extracted comparison sites."""

from __future__ import annotations
import sys
import ast
from pathlib import Path
from dataclasses import asdict
from statistics import mean
from math import sqrt, log
from concurrent.futures import ProcessPoolExecutor
import time
from typing import Any
from probe import ROOT, Site, discover, rewrite, instrument, batch, persist, LIMIT
from experiment_train import gpu
from induce import validate, utility
from arena import load, digest, Arena
from trial_m1 import freeze

Row = dict[str, Any]
ARMS = ("balanced", "adaptive")
FIT = (2531, 2539)
CHECK = (2617, 2621, 2633, 2647, 2657)
ROUNDS = 9


def synth(s: Site, k: int) -> str:
    a, b, *tail = s.parts
    # Every site gets the same tree grammar, starting with permutation.
    if k == 0:
        values = [b, a, *tail]
    else:
        left, right = (a, b) if k % 2 else (b, a)
        z = f"({left})"
        for _ in range((k + 1) // 2):
            z = f"({z}+({right}))"
        values = [z, left, *tail]
    return ast.unparse(ast.parse("(" + ",".join(values) + ")", mode="eval").body)


def select(
    active: list[int],
    counts: list[list[int]],
    refs: list[Row],
    history: list[Row],
    adaptive: bool,
) -> int:
    def priority(i: int) -> float:
        rewards = [float(r["gain"]) for r in history if r["site"] == i]
        if not adaptive:
            return -float(len(rewards))
        bad = mean(
            float(counts[r["task"]][i] > 0)
            * (1 + log(1 + r["evidence"]["violation_mag"]))
            for r in refs
        )
        if not rewards:
            return 1000.0 + bad
        return (
            mean(rewards)
            + sqrt(log(len(history) + 1) / (len(rewards) + 1)) * 0.3
            + bad * 0.08
        )

    return max(active, key=priority)


def prepare(out: Path) -> tuple[str, list[Site], list[list[int]], list[int]]:
    base = Arena(ROOT, "azr").pool[-1]
    sites = discover(base)
    data = load(out / "profile.json")
    if len(data) != 24:
        raise ValueError("profile")
    for t in range(4):
        pair = [
            r["evidence"]
            for r in data
            if r["mode"] == "work" and r["task"] == t and "evidence" in r
        ]
        if len(pair) != 2 or pair[0] != pair[1]:
            raise ValueError("reproducibility")
    trace = [r for r in data if r["mode"] == "work" and r["group"] == "trace"]
    if [r["task"] for r in trace] != list(range(4)):
        raise ValueError("alignment")
    counts = [r["counts"][1:] for r in trace]
    if any(len(c) != len(sites) for c in counts):
        raise ValueError("counts")
    active = sorted(
        [i for i in range(len(sites)) if any(c[i] for c in counts)],
        key=lambda i: -sum(c[i] for c in counts),
    )
    if len(active) < 2:
        raise ValueError("no choice")
    return base, sites, counts, active


def main(out: Path) -> None:
    base, sites, counts, active = prepare(out)
    plan = dict(
        files={
            n: digest(Path(__file__).with_name(n).read_bytes())
            for n in ("search.py", "probe.py")
        },
        base=digest(base.encode()),
        sites=[asdict(s) for s in sites],
        active=active,
        profile=digest((out / "profile.json").read_bytes()),
        limit=LIMIT,
        fit=FIT,
        check=CHECK,
        rounds=ROUNDS,
        arms=ARMS,
        criterion="Train diagnostic only. Each confirmation regime: adaptive paired mean over balanced and parent >1pt, minimum per-task mean delta vs parent >= -1pt and no feasibility count drop per task. Same seed paired comparisons. Shared baseline. Require actual site changes. No promotion. Stop on nonreproducibility or crash.",
        cost="Common work threshold, outer timeout 9.5s. Production clock confirmation 5s. No model/token calls. Rollback unchanged parent.",
    )
    freeze(out, "plan", plan)
    path = out / "runs.json"
    runs: list[Row] = load(path) if path.exists() else []
    start = time.monotonic()

    def measure(name: str, stage: str, code: str, seed: int) -> list[Row]:
        key = digest(code.encode())
        old = [
            r for r in runs if (r["name"], r["stage"], r["seed"]) == (name, stage, seed)
        ]
        if old:
            if len(old) != 4 or any(r["hash"] != key for r in old):
                raise ValueError("resume")
            return old
        mb = gpu()
        results = [
            dict(name=name, stage=stage, gpu=mb, **r) for r in batch(ex, seed, code)
        ]
        runs.extend(results)
        persist(path, runs)
        return results

    def train(name: str, code: str) -> list[Row]:
        return [
            r
            for seed in FIT
            for r in measure(name, "fit", instrument(code, LIMIT), seed)
        ]

    with ProcessPoolExecutor(max_workers=4) as ex:
        refs = train("parent", base)
        logs: dict[str, list[Row]] = {a: [] for a in ARMS}
        incumbent = {a: base for a in ARMS}
        best = {a: 0.0 for a in ARMS}
        edits: dict[str, dict[int, str]] = {a: {} for a in ARMS}
        for k in range(ROUNDS):
            for arm in ARMS[:: 1 if k % 2 == 0 else -1]:
                h = logs[arm]
                site = select(active, counts, refs, h, arm == "adaptive")
                neutral = select(active, counts, refs, h, False)
                count = sum(t["site"] == site for t in h)
                expr = synth(sites[site], count)
                delta = edits[arm] | {site: expr}
                code = rewrite(base, sites, delta)
                observations = train(arm + str(k), code)
                gain = mean(
                    utility(validate(a["evidence"]), validate(b["evidence"]))
                    for a, b in zip(refs, observations, strict=True)
                )
                accepted = gain > best[arm]
                h.append(
                    dict(
                        site=site,
                        neutral=neutral,
                        expr=expr,
                        gain=gain,
                        accepted=accepted,
                        parent=digest(incumbent[arm].encode()),
                        code=digest(code.encode()),
                        changes={str(i): v for i, v in delta.items()},
                    )
                )
                if accepted:
                    best[arm] = gain
                    incumbent[arm] = code
                    edits[arm] = delta
                persist(out / "paths.json", logs)
                print(
                    k,
                    arm,
                    site,
                    round(gain, 4),
                    accepted,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        winners = {"parent": base, **incumbent}
        freeze(
            out,
            "lock",
            dict(
                paths=digest((out / "paths.json").read_bytes()),
                plan=digest((out / "plan.json").read_bytes()),
                codes=winners,
            ),
        )
        for mode in ("work", "wall"):
            for j, seed in enumerate(CHECK):
                order = list(winners)
                for name in order[j % 3 :] + order[: j % 3]:
                    raw = winners[name]
                    measure(
                        name,
                        mode,
                        instrument(raw, LIMIT) if mode == "work" else raw,
                        seed,
                    )
                print(
                    mode,
                    seed,
                    len(runs),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
