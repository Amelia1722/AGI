from __future__ import annotations
from continuous import (
    task,
    uninterrupted,
    save,
    load,
    key,
    files,
    ROOT,
    features,
    strip_for_solver,
    ProcessPoolExecutor,
    Row,
)
from select2 import pick
import random

FINAL = list(range(221000, 221080))


def register() -> Row:
    d = load("survivor")
    candidates = [
        k
        for k in ("local", "ridge", "robust", "genetic")
        if k in d["viable"] and d["screen"][k]["worst"] >= 0
    ]
    rule = (
        max(candidates, key=lambda k: d["screen"][k]["avg"]) if candidates else "parent"
    )
    return dict(
        rule=rule,
        source=files(["follow.py", "follow.json", "select2.py", "continuous.py"]),
        selection=key(d),
        ids=FINAL,
    )


def batch(i: int) -> int:
    name = f"learned_{i}"
    if (ROOT / (name + ".json")).exists():
        load(name)
        return i
    d = load("survivor")
    cfg = load("preregister")
    assert cfg["selection"] == key(d)
    rule = cfg["rule"]
    q = task(i)
    z = features(strip_for_solver(q))
    g1 = pick(d["initial"], rule, z)
    g2 = pick(d["model"], rule, z)
    arms = ["original", "learned"]
    if g1 != g2 and g1 != "parent":
        arms.append("old")
    random.Random(819 + i).shuffle(arms)
    rows: Row = {}
    for arm in arms:
        if arm == "original":
            rows[arm] = uninterrupted(q, i, "parent")
        else:
            current = d["model" if arm == "learned" else "initial"]
            rows[arm] = uninterrupted(q, i, "", lambda x: pick(current, rule, x))
    assert rows["learned"]["recipe"] == g2
    save(name, dict(i=i, order=arms, z=z, q=key(q), arms=rows, g1=g1, g2=g2))
    return i


if __name__ == "__main__":
    reg = register()
    save("preregister", reg)
    print(reg["rule"], flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for j, i in enumerate(pool.map(batch, FINAL)):
            if j % 8 == 7:
                print("follow", j + 1, flush=True)
