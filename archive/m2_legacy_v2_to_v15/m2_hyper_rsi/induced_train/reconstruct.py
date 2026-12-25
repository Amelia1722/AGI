"""Read-only reconstruction of decisions, counterfactual masking and confirmation contrasts."""

from __future__ import annotations
from pathlib import Path
from statistics import mean
from dataclasses import asdict, replace
import sys
from typing import Any
from experiment_train import ROOT, ARMS, FIT, CHECK
from induce import (
    Candidate,
    Evidence,
    validate,
    compile_edit,
    features,
    utility,
    choose,
)
from arena import load, save, digest, Arena


def audit(out: Path) -> None:
    def sha(name: str) -> str:
        return str(digest((out / name).read_bytes()))

    rows = load(out / "runs.json")
    plan = load(out / "plan.json")
    lock = load(out / "lock.json")
    trace = load(out / "trace.json")
    if (
        lock["plan"] != sha("plan.json")
        or lock["trace"] != sha("trace.json")
        or sha("prior/fit.json") != plan["source"]
    ):
        raise ValueError("lock")
    scripts = [
        Path(__file__).with_name(n + ".py") for n in ("experiment_train", "induce")
    ]
    if plan["engine"] != [digest(p.read_bytes()) for p in scripts]:
        raise ValueError("engine")
    a = Arena(ROOT, "azr")
    cs = [Candidate(**r) for r in load(out / "library.json")]
    x = [features(c) for c in cs]
    used = sorted({r["idx"] for r in rows})
    base = a.pool[-1]
    files = {i: compile_edit(base, cs[i]) if i else base for i in used}
    for i, code in files.items():
        if digest(code.encode()) != plan["hashes"][i]:
            raise ValueError("code")
    evidence = {}
    for r in rows:
        k = r["arm"], r["phase"], r["seed"], r["task"], r["idx"]
        if k in evidence or r["code"] != plan["hashes"][r["idx"]]:
            raise ValueError("row")
        evidence[k] = validate(r["evidence"])
    if len(evidence) != 240 or len(trace) != 20:
        raise ValueError("incomplete")
    result: dict[str, Any] = {}
    for arm in ARMS:
        h: dict[int, float] = {}
        ablated: dict[str, dict[int, float]] = {k: {} for k in Evidence.__annotations__}
        actions = []
        for step, r in enumerate(z for z in trace if z["arm"] == arm):
            idx = r["idx"]
            if step != r["epoch"] or idx in h:
                raise ValueError("round")
            if h:
                pred, tree = choose(x, h, arm == "induced")
                masked = choose(x, dict.fromkeys(h, 0.0), arm == "induced")[0]
                if pred != idx or asdict(tree) != r["policy"] or masked != r["masked"]:
                    raise ValueError("decision")
                actions.append(
                    dict(
                        idx=idx,
                        masked=masked,
                        drop={
                            key: choose(x, val, arm == "induced")[0]
                            for key, val in ablated.items()
                        },
                    )
                )
            elif idx != 0:
                raise ValueError("root")
            pairs = [
                (evidence[arm, "fit", s, t, 0], evidence[arm, "fit", s, t, idx])
                for s in FIT
                for t in range(4)
            ]
            h[idx] = mean(utility(u, v) for u, v in pairs)
            if h[idx] != r["gain"]:
                raise ValueError("utility")
            for key, history in ablated.items():
                history[idx] = mean(
                    utility(u, replace(v, **{key: getattr(u, key)})) for u, v in pairs
                )
        win = max(h, key=h.__getitem__)
        if win != lock["winners"][arm]:
            raise ValueError("winner")
        data: list[dict[str, Any]] = []
        for t in range(4):
            old = [evidence[arm, "baseline", s, t, 0] for s in CHECK]
            new = [evidence[arm, "winner", s, t, win] for s in CHECK]
            diffs = [b.score - a.score for a, b in zip(old, new, strict=True)]
            data.append(
                dict(
                    task=t,
                    score=mean(b.score for b in new),
                    delta=mean(diffs),
                    pairs=diffs,
                    feasible=[sum(b.feasible for b in group) for group in (old, new)],
                    violations=[
                        mean(b.violations for b in group) for group in (old, new)
                    ],
                    severity=[
                        mean(b.violation_mag for b in group) for group in (old, new)
                    ],
                )
            )
        result[arm] = dict(
            winner=win,
            mean_gain=mean(d["delta"] for d in data),
            mean_score=mean(d["score"] for d in data),
            tasks=data,
            actions=actions,
            changed=sum(z["idx"] != z["masked"] for z in actions),
            drop_changes={
                k: sum(z["idx"] != z["drop"][k] for z in actions) for k in ablated
            },
            seconds=sum(r["elapsed"] for r in rows if r["arm"] == arm),
            fit={str(i): v for i, v in h.items()},
        )
    b = result["induced"]
    diff = b["mean_score"] - result["diverse"]["mean_score"]
    gate = (
        diff > 1
        and b["mean_gain"] > 1
        and min(z["delta"] for z in b["tasks"]) >= -1
        and all(z["feasible"][1] >= z["feasible"][0] for z in b["tasks"])
        and b["changed"] > 0
    )
    findings = dict(
        results=result,
        vs_control=diff,
        screen=gate,
        formal=False,
        unique=len(used),
        raw_hash=sha("runs.json"),
        peak_sampled_mib=max(r["gpu"] for r in rows),
        n=len(rows),
    )
    save(out / "reconstruction.json", findings)
    save(out / "executed.json", {str(i): v for i, v in files.items()})
    print(diff, gate)
    for arm, r in result.items():
        print(
            arm,
            r["winner"],
            r["changed"],
            r["drop_changes"],
            r["mean_gain"],
            r["mean_score"],
            [round(z["delta"], 3) for z in r["tasks"]],
        )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
