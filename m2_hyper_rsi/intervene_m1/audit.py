from __future__ import annotations
from study import (
    Row,
    ROOT,
    load,
    TRAIN,
    TEST,
    SHIFT,
    task,
    digest,
    verify_and_score,
    CAP,
)
from learn import choose, fit
from pathlib import Path
from statistics import mean
import hashlib, json, sys


def score(rows: list[Row], ref: list[Row], ids: list[int]) -> Row:
    f = [bool(r["v"]["feasible"]) for r in rows]
    b = [bool(r["v"]["feasible"]) for r in ref]
    return dict(
        success=sum(f),
        score=mean(r["v"]["score"] for r in rows),
        gained=[ids[i] for i in range(len(ids)) if f[i] and not b[i]],
        lost=[ids[i] for i in range(len(ids)) if not f[i] and b[i]],
        interventions=sum(r["releases"] > 0 for r in rows),
        counts=[sum(r["a"] == a for r in rows) for a in (0, 1, 2)],
        seconds=mean(r["wall"] for r in rows),
    )


def audit() -> Row:
    plan = load("plan")
    reg = load("registration")
    assert all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == v
        for p, v in plan["sources"].items()
    )
    assert reg["source"] == hashlib.sha256(Path("learn.py").read_bytes()).hexdigest()
    model = load("model")
    assert digest(model) == digest(dict(real=fit(), shuffled=fit(True)))
    result: Row = {}
    seconds = 0.0
    total = first = 0
    seen: set[str] = set()
    passed = True
    for name, ids in [
        ("train", TRAIN),
        ("test", TEST),
        ("shift", SHIFT),
        ("wall", TEST[:24]),
        ("wall_shift", SHIFT[:24]),
        ("retain", list(range(4))),
    ]:
        fixed = name in ("train", "test", "shift")
        rs = []
        for s in ids:
            packet = load(("fork_" if fixed else "wall_") + str(s))
            q = task(s)
            assert digest(q) == packet["q"]
            group = packet["rs"]
            if fixed:
                assert packet["q"] not in seen
                seen.add(packet["q"])
                assert (
                    len(
                        {
                            digest([r["sig"], r["branch"], r["z"]])
                            for r in group.values()
                        }
                    )
                    == 1
                )
                if not group["0"]["sig"]:
                    assert len({digest(r["x"]) for r in group.values()}) == 1
            for m, r in group.items():
                total += 1
                seconds += r["wall"]
                assert verify_and_score(q, r["x"]) == r["v"]
                if r["first"]:
                    first += 1
                    v = verify_and_score(q, r["first"])
                    assert (
                        v["feasible"]
                        and r["v"]["feasible"]
                        and v["cost"] >= r["v"]["cost"] - 1e-5
                    )
                if fixed:
                    assert r["moves"] <= CAP and (r["first"] or r["moves"] == CAP)
                    if r["sig"]:
                        assert r["a"] == int(m)
                if m == "mix" and r["sig"]:
                    assert choose(r["z"], model["real"]) == r["a"]
            rs.append(group)
        out: Row = {}
        if fixed:
            keep = [g["0"] for g in rs]
            for a, label in enumerate(["keep", "once", "repeat"]):
                out[label] = score([g[str(a)] for g in rs], keep, ids)
            for method in ("linear", "local", "mix", "shuffled"):
                selected = []
                for g in rs:
                    a = 0
                    if g["0"]["sig"]:
                        a = choose(
                            g["0"]["z"],
                            model["shuffled" if method == "shuffled" else "real"],
                            "mix" if method == "shuffled" else method,
                        )
                    selected.append(g[str(a)])
                out[method] = score(selected, keep, ids)
            out["branches"] = sum(bool(r["sig"]) for r in keep)
            out["oracle"] = sum(any(r["v"]["feasible"] for r in g.values()) for g in rs)
            out["changeable"] = sum(
                len({r["v"]["feasible"] for r in g.values()}) > 1 for g in rs
            )
            if name != "train":
                passed &= all(
                    out["mix"]["success"] > out[m]["success"]
                    for m in ("keep", "once", "repeat")
                )
        else:
            for m in ("original", "keep", "repeat", "mix"):
                out[m] = score([g[m] for g in rs], [g["original"] for g in rs], ids)
            if name == "retain":
                passed &= not out["mix"]["lost"]
            else:
                passed &= all(
                    out["mix"]["success"] > out[m]["success"]
                    for m in ("original", "keep")
                )
        result[name] = out
        print(
            name,
            {m: (r["success"] if isinstance(r, dict) else r) for m, r in out.items()},
        )
        print("mix", out["mix"])
    assert total == 856
    return dict(
        stage="M2 paired intervention",
        rfc_version="Train screen",
        total_wall_sec=seconds,
        wall_definition="sum of concurrent solves",
        invariants=dict(external_api_calls=0, sealed_holdout_touched=False),
        all_emitted_prompts=[],
        go_nogo_judgment=dict(screen=passed, formal=False),
        plan=plan,
        registered=reg,
        result=result,
        checked=total,
        first=first,
        model=digest(model),
    )


if __name__ == "__main__":
    report = audit()
    report["sha256"] = digest(report)
    print(report["sha256"], report["first"], report["total_wall_sec"])
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
