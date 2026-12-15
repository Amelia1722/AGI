from __future__ import annotations
from policy import load, save, trace, differences, SAME, SHIFT, reached, Row
import numpy as np


def inspect() -> Row:
    rows: Row = {}
    model = load("model")
    labels = [
        "best_end",
        "best_avg",
        "current_end",
        "current_avg",
        "peak",
        "trend",
        "stall",
        "conflicts",
        "diversity",
        "records",
    ]
    for i in SAME + SHIFT:
        p = load(f"pair_{i}")
        r = load(f"live_{i}")
        h = r["h"]
        if not h:
            continue
        assert r["done"]
        a, b = [trace(p, model, h, blind) for blind in (False, True)]
        m = model[str(h)]
        dx = differences(r["left"], r["path"])
        contrib = np.clip((np.array(dx) - m["mean"]) / m["sd"], -3.0, 3.0) * m["beta"]
        pred = float(sum(contrib) + m["base"])
        assert int(pred > 0) == r["a"]
        rows[str(i)] = dict(
            h=h,
            passive=b["a"],
            active=a["a"],
            gain=a["ok"] - b["ok"],
            available=max(reached(p[k], h) for k in ("l", "r")) - b["ok"],
            dx=dx,
            base=m["base"],
            effects=dict(zip(labels, contrib.tolist(), strict=True)),
            prediction=pred,
        )
    return rows


if __name__ == "__main__":
    rows = inspect()
    for i, r in rows.items():
        if r["gain"]:
            print(
                i,
                round(r["base"], 4),
                [
                    (k, round(v, 4))
                    for k, v in sorted(
                        r["effects"].items(),
                        key=lambda item: abs(item[1]),
                        reverse=True,
                    )[:2]
                ],
            )
    print("same best", sum(not r["dx"][0] for r in rows.values()))
    save("diagnosis", rows)
