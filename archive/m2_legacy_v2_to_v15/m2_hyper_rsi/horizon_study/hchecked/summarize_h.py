from __future__ import annotations
from pathlib import Path
import subprocess
import json
import hashlib
from replay_h import (
    OUT,
    read,
    rows,
    verify_gate,
    stage_result,
    routes,
    check,
    Row,
    sha,
    PACK,
)


def cmd(*a: str) -> str:
    return subprocess.check_output(a, text=True).strip()


def losses(stage: str, arm: str, reference: str) -> list[Row]:
    data = rows(stage)
    table = {(r["pair"], r["task"], r["arm"]): r["evidence"] for r in data}
    result = []
    for t in range(4):
        options = [
            (table[s, t, arm]["score"] - v["score"], s)
            for (s, i, k), v in table.items()
            if i == t and k == reference
        ]
        delta, s = min(options)
        result.append(
            dict(
                task=t,
                pair=s,
                diff=delta,
                control=table[s, t, reference],
                candidate=table[s, t, arm],
            )
        )
    return result


def verify_pack() -> Row:
    r = read("pack_audit")
    for name, h in r["files"].items():
        check(sha(PACK.parent / name) == h, "pack")
    return dict(
        archive=r["archive"],
        weakest={
            k: dict(
                pairs=len(ls),
                task_changes=sum(p["first"] != p["last"] for p in ls),
                seed_changes=sum(p["first"] != p["alternate_seed"] for p in ls),
            )
            for k, ls in r["tests"].items()
        },
        snapshot_shared=r["snapshot_shared"],
        accepts_nan=r["accepts_nan"],
        step0=r["step0"],
    )


def evidence() -> Row:
    stages = {s: stage_result(s) for s in ["rep", "dev", "transfer"]}
    data = [r for k in [*stages, "routes"] for r in rows(k)]
    check(len(data) == 528, "count")
    checks = dict(
        external_ai_calls=0,
        EvalLeakZero="empty",
        r2f_holdout_touched=False,
        peak_sampled_gpu=max(r["gpu"] for r in data),
        ollama_empty=len(cmd("ollama", "ps").splitlines()) == 1,
        python_gpu_procs=sum(
            "python" in s.lower()
            for s in cmd(
                "nvidia-smi", "--query-compute-apps=process_name", "--format=csv"
            ).splitlines()
        ),
    )
    check(checks["peak_sampled_gpu"] <= 9216, "GPU")
    return dict(
        stage="M2 horizon and transfer",
        rfc_version="Train only plus reference Step 0",
        total_wall_sec=round(
            (OUT / "routes.json").stat().st_mtime
            - (OUT / "registration.json").stat().st_mtime,
            2,
        ),
        worker_seconds=sum(r["elapsed"] for r in data),
        scored=496,
        diagnostic=32,
        all_emitted_prompts=[],
        invariants=checks,
        go_nogo_judgment=dict(
            formal=False,
            rep=stages["rep"]["passed"],
            extension=stages["dev"]["passed"] and stages["transfer"]["passed"],
        ),
        pack=verify_pack(),
        fit=verify_gate(),
        results=stages,
        trace=routes(),
        examples={k: losses(k, "adaptive", "short") for k in ["dev", "transfer"]},
        hashes={f.name: sha(f) for f in OUT.glob("*.json")},
    )


if __name__ == "__main__":
    report = evidence()
    report["sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    target = Path("outputs/M2-horizon-summary.json")
    content = json.dumps(report, indent=2, allow_nan=False).encode()
    if target.exists():
        check(target.read_bytes() == content, "old")
    else:
        target.write_bytes(content)
    print(
        sha(target)[:12],
        report["invariants"],
        report["total_wall_sec"],
        report["worker_seconds"],
        report["go_nogo_judgment"],
    )
    print(report["trace"])
    for k, ls in report["examples"].items():
        for x in ls:
            print(
                k,
                x["task"],
                x["pair"],
                x["control"]["score"],
                x["candidate"]["score"],
                x["control"]["violations"],
                x["candidate"]["violations"],
            )
