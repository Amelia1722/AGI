from __future__ import annotations
from pathlib import Path
import json, sys, hashlib
from statistics import mean
from study import (
    ROOT,
    Row,
    task,
    key,
    load,
    verify_and_score,
    TRAIN,
    CHECK,
    TEST,
    SHIFT,
    select,
    credit,
    BUDGET,
)


def analyse() -> Row:
    plan = load("plan")
    assert all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
        for p, h in plan["manifest"].items()
    )
    inherit = load("inherit")
    result: Row = {}
    n = 0
    first_count = 0
    seconds = 0.0
    seen: set[str] = set()
    for stage, seeds in [
        ("train", TRAIN),
        ("check", CHECK),
        ("test", TEST),
        ("shift", SHIFT),
        ("retain", list(range(4))),
    ]:
        group: dict[str, list[Row]] = {}
        for s in seeds:
            q = task(s)
            packet = load(f"{stage}_{s}")
            assert packet["digest"] == key(q) and key(q) not in seen
            seen.add(key(q))
            if stage in ("test", "shift", "retain"):
                assert packet["arms"] == inherit["arms"]
            assert set(packet["arms"]) == set(packet["data"])
            for m, r in packet["data"].items():
                n += 1
                seconds += r["wall"]
                assert r["program"] == packet["arms"][m] and r["seed"] == s + 733
                assert verify_and_score(q, r["x"]) == r["v"]
                if r["first"]:
                    first_count += 1
                    assert verify_and_score(q, r["initial"]) == r["first"]
                    assert r["first"]["feasible"] and r["v"]["feasible"]
                    assert r["v"]["cost"] <= r["first"]["cost"] + 1e-5
                    assert 0 <= r["hit"] <= r["wall"] and r["index"] <= r["steps"]
                elif m != "original":
                    assert not r["v"]["feasible"]
                group.setdefault(m, []).append(r)
        if stage in ("train", "check"):
            a, b = select(group)
            assert [a, b] == inherit["chosen"][(0 if stage == "train" else 2) :][:2]
        ref = group.get("original", group["base"])
        out: Row = {}
        for m, rows in group.items():
            ok = [r for r in rows if r["first"]]
            rescues = [
                s
                for s, r, b in zip(seeds, rows, ref, strict=True)
                if r["v"]["feasible"] and not b["v"]["feasible"]
            ]
            losses = [
                s
                for s, r, b in zip(seeds, rows, ref, strict=True)
                if not r["v"]["feasible"] and b["v"]["feasible"]
            ]
            out[m] = dict(
                count=len(rows),
                feasible=sum(r["v"]["feasible"] for r in rows),
                score=mean(r["v"]["score"] for r in rows),
                first_sec=mean(r["hit"] for r in ok) if ok else None,
                penalized_time=-credit(rows)[1] if m != "original" else None,
                after=mean(r["v"]["score"] - r["first"]["score"] for r in ok)
                if ok
                else None,
                wall=mean(r["wall"] for r in rows),
                rescues=rescues,
                losses=losses,
                acted=sum(bool(r["events"]) for r in rows),
                wins=sum(
                    r["v"]["score"] > b["v"]["score"]
                    for r, b in zip(rows, ref, strict=True)
                ),
            )
            if stage not in ("train", "check"):
                print(
                    stage,
                    m,
                    out[m]["feasible"],
                    round(out[m]["score"], 3),
                    rescues,
                    losses,
                    round(out[m]["first_sec"] or 0, 3),
                    round(out[m]["after"] or 0, 3),
                    out[m]["acted"],
                    round(out[m]["wall"], 3),
                )
        result[stage] = out
    passed = (
        all(
            result[g]["g2"][k] > result[g][m][k]
            for g in ("test", "shift")
            for k in ("feasible", "score")
            for m in ("original", "base", "score", "g1")
        )
        and not result["retain"]["g2"]["losses"]
    )
    return dict(
        stage="M2 acquisition",
        rfc_version="Train screen",
        total_wall_sec=seconds,
        wall_definition="sum of overlapping solver times",
        invariants=dict(external_api_calls=0, sealed_holdout_touched=False),
        all_emitted_prompts=[],
        go_nogo_judgment=dict(screen=passed, formal=False),
        final_checks=n,
        first_checks=first_count,
        problems=len(seen),
        plan=plan,
        inherit=inherit,
        result=result,
    )


if __name__ == "__main__":
    r = analyse()
    r["sha256"] = key(r)
    print(r["final_checks"], r["first_checks"], r["total_wall_sec"], r["sha256"])
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf-8") as f:
            json.dump(r, f, indent=2)
