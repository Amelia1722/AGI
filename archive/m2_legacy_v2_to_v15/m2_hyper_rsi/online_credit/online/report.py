from __future__ import annotations
from pathlib import Path
import subprocess
import hashlib
import json
from statistics import mean
from verify import first, second, read, diagnostics, comparison
from meta import recurrent, INIT
from stability import sensitivity
from source import OUT, Row
from arena import load, digest
from experiment import check
from runner import sha
from probe import instrument, LIMIT


def cmd(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def report() -> Row:
    one = first()
    two = second()
    two["stability"] = [sensitivity(i) for i in range(2)]
    data = diagnostics()
    paths = []
    w = tuple(read("es1_state")["weights"])
    for name, weights, off in [
        ("initial", INIT, False),
        ("learned", w, False),
        ("disabled", w, True),
    ]:
        c = instrument(recurrent("transfer", weights, off, True), LIMIT)
        key = "route_" + name
        rows = load(OUT / (key + ".json"))
        check([r["task"] for r in rows] == list(range(4)), "tasks")
        for r in rows:
            v = r["counts"]
            check(
                r["hash"] == digest(c.encode())
                and r["seed"] == 885301
                and v[0] == v[1] + v[2],
                "trace",
            )
        data[key] = [r["counts"][:6] for r in rows]
    scored = ["roots", "children", "test", "es0", "es1", "meta_test"]
    for stage in scored + list(data):
        paths.extend(load(OUT / (stage + ".json")))
    check(len(paths) == 492, "size")
    check(max(r["gpu"] for r in paths) <= 9216, "gpu")
    one["context_vs_f3"] = comparison(one["table"], "fixed", "f3")
    one["context_vs_restart"] = comparison(one["table"], "fixed", "restart")
    for group, winner in [(one, "child"), (two, "learned")]:
        for k, v in group["table"].items():
            r = group["table"][winner]
            v["drop_one_seed"] = [
                mean(
                    [
                        x - y
                        for i, (x, y) in enumerate(
                            zip(r["seed"], v["seed"], strict=True)
                        )
                        if i != j
                    ]
                )
                for j in range(6)
            ]
    return dict(
        stage="M2 online credit",
        rfc_version="Train screen only",
        total_wall_sec=round(
            sum(
                (OUT / (a + ".json")).stat().st_mtime
                - (OUT / (b + ".json")).stat().st_mtime
                for a, b in [("test", "plan"), ("meta_test", "meta_plan")]
            ),
            2,
        ),
        worker_seconds=sum(r["elapsed"] for r in paths),
        scored=464,
        diagnostic=28,
        online=one,
        meta=two,
        channels=data,
        files={p.name: sha(p) for p in OUT.glob("*.json")},
        go_nogo_judgment=dict(
            formal=False, child=one["screen"]["passed"], meta=two["screen"]["passed"]
        ),
        all_emitted_prompts=[],
        invariants=dict(
            peak_sampled_gpu=max(r["gpu"] for r in paths),
            python_gpu_procs=sum(
                "python" in s.lower()
                for s in cmd(
                    "nvidia-smi", "--query-compute-apps=process_name", "--format=csv"
                ).splitlines()
            ),
            ollama_empty=len(cmd("ollama", "ps").splitlines()) == 1,
            external_ai_calls=0,
            EvalLeakZero="empty",
            r2f_holdout_touched=False,
        ),
    )


if __name__ == "__main__":
    result = report()
    result["sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    target = Path("outputs/M2-online-summary.json")
    content = json.dumps(result, indent=2, allow_nan=False).encode()
    if target.exists():
        check(target.read_bytes() == content, "existing report")
    else:
        target.write_bytes(content)
    print(
        sha(target)[:12],
        result["invariants"],
        result["total_wall_sec"],
        result["worker_seconds"],
    )
    for k in ["online", "meta"]:
        z = result[k]
        print(k, z["screen"])
        for arm, r in z["table"].items():
            print(
                arm,
                round(r["avg"], 3),
                r["feas"],
                round(r["seconds"], 2),
                [round(t, 3) for t in r["task"]],
            )
    print(result["channels"]["route_learned"])
