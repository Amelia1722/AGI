from __future__ import annotations
from policy import (
    learn,
    trace,
    horizon,
    HS,
    TRAIN,
    SAME,
    SHIFT,
    load,
    task,
    source,

    Row,
    CAP,
)
from study import verify_and_score, digest
from pathlib import Path
from statistics import mean
from collections import Counter
import hashlib, json, sys


def paired(data: dict[str, list[int]], ids: list[int]) -> Row:
    return {
        m: dict(
            ok=sum(r),
            gained=[ids[j] for j, x in enumerate(r) if x > data["keep"][j]],
            lost=[ids[j] for j, x in enumerate(r) if x < data["keep"][j]],
        )
        for m, r in data.items()
    }


def check(q: Row, r: Row) -> None:
    assert verify_and_score(q, r["x"]) == r["v"]
    if r["first"]:
        v = verify_and_score(q, r["first"])
        assert (
            v["feasible"] and r["v"]["feasible"] and r["v"]["cost"] <= v["cost"] + 1e-5
        )


def audit() -> Row:
    assert source() == load("design")["src"]
    assert (
        load("fit")["code"]
        == hashlib.sha256(Path("policy.py").read_bytes()).hexdigest()
    )
    model = load("model")
    assert digest(model) == digest(learn())
    groups: Row = {}
    seen: set[str] = set()
    count = 0
    seconds = 0.0
    passed = True
    for name, ids in [("train", TRAIN), ("same", SAME), ("shift", SHIFT)]:
        data: dict[str, list[int]] = {
            k: []
            for k in (
                "keep",
                "once",
                "passive",
                "always32",
                "always128",
                "active",
                "blind",
                "oracle",
            )
        }
        probes: list[int] = []
        active_time = []
        early = []
        cost_lost = []
        for i in ids:
            p = load(f"pair_{i}")
            q = task(i)
            assert digest(q) == p["q"] and p["q"] not in seen
            seen.add(p["q"])
            l, r = p["l"], p["r"]
            assert (
                l["sig"] == r["sig"] and l["z"] == r["z"] and l["branch"] == r["branch"]
            )
            for item in (l, r):
                check(q, item)
                count += 1
                seconds += item["seconds"]
            data["keep"].append(int(l["v"]["feasible"]))
            data["once"].append(int(r["v"]["feasible"]))
            data["oracle"].append(max(data["keep"][-1], data["once"][-1]))
            h = horizon(model, l["z"]) if l["sig"] else 0
            for k, v in [
                ("passive", 0),
                ("always32", 32),
                ("always128", 128),
                ("active", h),
                ("blind", h),
            ]:
                t = trace(p, model, v, k == "blind")
                data[k].append(t["ok"])
                if k == "active":
                    probes.append(t["h"])
                    if t["early"]:
                        early.append(i)
                    if not t["ok"] and (l, r)[t["a"]]["v"]["feasible"]:
                        cost_lost.append(i)
                    if name != "train":
                        actual = load(f"live_{i}")
                        check(q, actual)
                        assert (
                            actual["moves"] <= CAP
                            and actual["sig"] == l["sig"]
                            and actual["h"] == t["h"]
                            and actual["v"]["feasible"] == t["ok"]
                        )
                        if actual["done"]:
                            assert (
                                actual["left"] == l["path"][: t["h"]]
                                and actual["path"] == r["path"][: t["h"]]
                            )
                            assert actual["a"] == t["a"]
                        seconds += actual["seconds"]
                        active_time.append(actual["seconds"])
                        count += 1
        metrics = paired(data, ids)
        if name != "train":
            passed &= all(
                sum(data["active"]) > sum(v)
                for k, v in data.items()
                if k not in ("active", "oracle")
            )
        groups[name] = dict(
            metrics=metrics,
            probes={str(k): v for k, v in Counter(probes).items()},
            early=early,
            cost_lost=cost_lost,
            live_seconds=sum(active_time),
        )
        print(
            name,
            {k: sum(v) for k, v in data.items()},
            Counter(probes),
            early,
            cost_lost,
        )
        print(metrics["active"], metrics["blind"])
    for name, ids in [
        ("wall", SAME[:16]),
        ("wall_shift", SHIFT[:16]),
        ("retained", list(range(4))),
    ]:
        data = {k: [] for k in ("keep", "once", "passive", "active")}
        times: dict[str, list[float]] = {k: [] for k in data}
        for i in ids:
            q = task(i)
            for k, row in load(f"wall_{i}").items():
                check(q, row)
                m = "keep" if k == "original" else k
                data[m].append(int(row["v"]["feasible"]))
                times[m].append(row["seconds"])
                seconds += row["seconds"]
                count += 1
        metrics = paired(data, ids)
        if name == "retained":
            passed &= not metrics["active"]["lost"]
        else:
            passed &= all(sum(data["active"]) > sum(data[k]) for k in ("keep", "once"))
        groups[name] = dict(
            metrics=metrics, avg_seconds={k: mean(v) for k, v in times.items()}
        )
        print(name, {k: sum(v) for k, v in data.items()}, metrics["active"])
    assert count == 888
    return dict(
        stage="M2 active experiment",
        rfc_version="Train screen",
        total_wall_sec=seconds,
        wall_definition="sum of overlapping solver times",
        invariants=dict(external_api_calls=0, sealed_holdout_touched=False),
        all_emitted_prompts=[],
        go_nogo_judgment=dict(screen=passed, formal=False),
        checked=count,
        design=load("design"),
        model=digest(model),
        oof=model["oof"],
        groups=groups,
    )


if __name__ == "__main__":
    ans = audit()
    ans["sha256"] = digest(ans)
    print(ans["sha256"], ans["total_wall_sec"])
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf-8") as f:
            json.dump(ans, f, indent=2)


