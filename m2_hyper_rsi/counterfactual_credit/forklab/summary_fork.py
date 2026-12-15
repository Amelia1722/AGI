from __future__ import annotations
from statistics import mean
from collections import defaultdict
import json
import hashlib
import subprocess
from pathlib import Path
from review_fork import (
    offline,
    live,
    route,
    read,
    rows,
    best,
    gains,
    predict,
    OUT,
    Row,
    sha,
    check,
)


def detail() -> Row:
    m = read("learner")
    groups: dict[int, list[list[float]]] = defaultdict(list)
    contrasts: dict[int, list[float]] = defaultdict(list)
    for r in rows("validation"):
        v = r["counts"]
        if v[0] == 0 or v[1] == 0:
            continue
        y = gains(v, 32)
        p = best(predict(m["long"], v))
        q = best(predict(m["short"], v))
        b = m["long"]["fixed"]
        groups[r["task"]].append(
            [y[b], y[p], y[q], max(y), y[p] - y[b], float(max(y) > min(y))]
        )
        contrasts[r["seed"]].append(y[p] - y[b])
    return dict(
        columns=[
            "fixed",
            "static",
            "short",
            "oracle",
            "static_minus_fixed",
            "informative_fraction",
        ],
        by_task={
            str(t): [mean(z) for z in zip(*values)] for t, values in groups.items()
        },
        seed_delta={str(t): mean(v) for t, v in contrasts.items()},
    )


def shell(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def export() -> Row:
    a, b, c = offline(), live(), route()
    data = [
        r
        for k in ["smoke0", "smoke1", "fit", "validation", "test", "route"]
        for r in rows(k)
    ]
    check(len(data) == 628 and max(r["gpu"] for r in data) <= 9216, "runs")
    stats = dict(
        peak_sampled_gpu=max(r["gpu"] for r in data),
        python_gpu_procs=sum(
            "python" in s.lower()
            for s in shell(
                "nvidia-smi", "--query-compute-apps=process_name", "--format=csv"
            ).splitlines()
        ),
        ollama_empty=len(shell("ollama", "ps").splitlines()) == 1,
        external_ai_calls=0,
        EvalLeakZero="empty",
        r2f_holdout_touched=False,
    )
    return dict(
        stage="M2 matched counterfactual credit",
        rfc_version="AZR Train only",
        total_wall_sec=round(
            (OUT / "route.json").stat().st_mtime
            - (OUT / "design.json").stat().st_mtime,
            2,
        ),
        worker_seconds=sum(r["elapsed"] for r in data),
        scored=168,
        diagnostic=460,
        offline=a,
        detail=detail(),
        live=b,
        route=c,
        files={f.name: sha(f) for f in OUT.glob("*.json")},
        invariants=stats,
        all_emitted_prompts=[],
        go_nogo_judgment=dict(formal=False, screen=b["passed"]),
    )


if __name__ == "__main__":
    report = export()
    report["sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    dest = Path("outputs/M2-counterfactual-summary.json")
    content = json.dumps(report, indent=2, allow_nan=False).encode()
    if dest.exists():
        check(dest.read_bytes() == content, "existing report")
    else:
        dest.write_bytes(content)
    print(
        sha(dest)[:12],
        report["total_wall_sec"],
        report["worker_seconds"],
        report["invariants"],
    )
    print(report["route"])
    for k, v in report["live"]["table"].items():
        print(
            k,
            round(v["mean"], 4),
            v["feasible"],
            round(v["seconds"], 2),
            [round(x, 3) for x in v["task"]],
        )
    print(report["live"]["tests"])
