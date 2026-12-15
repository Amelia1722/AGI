from __future__ import annotations
from study import load, ROOT, MODES, TEST, Row, tasks, sources, TRAIN, Control, digest
from r3d_arena import verify_and_score
from statistics import mean
from pathlib import Path
import json, hashlib, sys


def group(prefix: str, modes: list[str], seeds: list[int]) -> Row:
    out: Row = {}
    for m in modes:
        rows = [load(f"{prefix}_{s}_{i}_{m}") for s in seeds for i in range(4)]
        scores = [r["v"]["score"] for r in rows]
        if prefix == "eval":
            for r in rows:
                u = Control(r["seed"], m, 1024, load("model"))
                assert r["steps"] == 1024 and len(r["log"]) == 16
                for j, p in enumerate(r["log"]):
                    u.count = j * 64
                    z = p["z"]
                    # Replay the sampling law directly from logged values and RNG.
                    if m == "base":
                        a = 0
                    elif m == "uniform":
                        a = u.rng.randrange(4)
                    else:
                        import math

                        ids = p["allowed"]
                        assert len(ids) == (2 if m == "cut" else 4)
                        a = u.rng.choices(
                            ids,
                            weights=[0.1 + math.exp(3 * p["values"][k]) for k in ids],
                        )[0]
                    assert a == p["a"]
        out[m] = dict(
            avg=mean(scores),
            feasible=sum(r["v"]["feasible"] for r in rows),
            by_task=[mean(scores[k::4]) for k in range(4)],
            by_seed=[mean(scores[k : k + 4]) for k in range(0, len(scores), 4)],
            sec=mean(r["t"] for r in rows),
            scores=scores,
        )
    full = out["full"]
    for m, r in out.items():
        r["wins_full"] = sum(
            a > b for a, b in zip(full["by_seed"], r["by_seed"], strict=True)
        )
        r["worst_full"] = min(
            a - b for a, b in zip(full["by_task"], r["by_task"], strict=True)
        )
        print(
            prefix,
            m,
            round(r["avg"], 3),
            r["feasible"],
            r["wins_full"],
            round(r["worst_full"], 3),
            round(r["sec"], 3),
            [round(x, 3) for x in r["by_task"]],
        )
    return out


def audit() -> Row:
    assert sources() == load("plan")["sources"]
    assert all(r["steps"] > 0 for r in load("active_check"))
    seconds = 0.0
    count = 0
    for f in ROOT.glob("*.json"):
        r = load(f.stem)
        if f.stem.split("_")[0] in ("eval", "wall", "opportunity", "fork"):
            for row in r.get("rows", [r]):
                assert verify_and_score(tasks[row["task"]], row["x"]) == row["v"]
                count += 1
                seconds += row["t"]
    assert count == 432
    model = []
    for seed in TRAIN:
        for j in (0, 4, 10):
            for i in (2, 3, 0, 1):
                b = load(f"fork_{i}_{seed}_{j}")
                assert len({r["log"][-1]["sig"] for r in b["rows"]}) == 1
                g = [r["log"][-1]["gain"] for r in b["rows"]]
                model.append(
                    dict(
                        z=b["rows"][0]["log"][-1]["z"],
                        adv=[(a - mean(g)) / (max(g) - min(g) + 0.001) for a in g],
                    )
                )
    assert model == load("model")
    main = group("eval", MODES, TEST)
    timed = group("wall", ["original", "base", "uniform", "full"], TEST[-3:])
    opp = [load(f.stem) for f in sorted(ROOT.glob("opportunity*"))]
    assert len(opp) == 24
    info = {
        k: sum(r[k] for r in opp) for k in ("positive", "hit", "cut_has", "distinct")
    }
    info.update(
        {
            k: mean(r[k] for r in opp)
            for k in ("best", "actual", "expected", "cut", "uniform")
        }
    )
    passed = all(
        main["full"]["avg"] - r["avg"] > 1
        and r["wins_full"] >= 5
        and r["worst_full"] >= -1
        and main["full"]["feasible"] >= r["feasible"]
        for k, r in main.items()
        if k != "full"
    )
    return dict(
        stage="M2 M1 retention",
        rfc_version="Train screen",
        total_wall_sec=round(seconds, 4),
        wall_definition="sum of timed solver executions including parallel overlap",
        invariants=dict(external_api_calls=0, sealed_holdout_touched=False),
        all_emitted_prompts=[],
        go_nogo_judgment=dict(screen=passed, formal=False),
        sources=sources(),
        plan=load("plan"),
        rechecked=count,
        active=load("active_check"),
        main=main,
        timed=timed,
        opportunity=info,
    )


if __name__ == "__main__":
    result = audit()
    result["sha256"] = digest(result)
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf-8") as fp:
            json.dump(result, fp, indent=2)
    print(result["sha256"])
