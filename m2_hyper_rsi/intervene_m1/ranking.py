from __future__ import annotations
from learn import predict
from study import TEST, SHIFT, TRAIN, load, Row, save
from statistics import mean


def compare(ids: list[int]) -> Row:
    model = load("model")["real"]
    rows: list[Row] = []
    for i in ids:
        g = load(f"fork_{i}")["rs"]
        if not g["0"]["sig"]:
            continue
        vals = predict(g["0"]["z"], model, "mix")
        act = 1 if vals[1] >= vals[2] else 2
        good = [int(g[str(j)]["v"]["feasible"]) for j in range(3)]
        rows.append(
            dict(
                s=i,
                confidence=vals[act],
                can_save=max(good) > good[0],
                avoided=good[0] > good[act],
                delta=good[act] - good[0],
                action=act,
                pred=vals,
                success=good,
            )
        )
    rows.sort(key=lambda r: -r["confidence"])
    pos = [r["confidence"] for r in rows if r["can_save"]]
    neg = [r["confidence"] for r in rows if not r["can_save"]]
    auc = mean(float(a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return dict(
        n=len(rows),
        auc=auc,
        possible=len(pos),
        retrieved=sum(r["delta"] > 0 and r["confidence"] > 0 for r in rows),
        top10=sum(r["can_save"] for r in rows[:10]),
        right_action=sum(r["delta"] > 0 for r in rows),
        always_gain=sum(r["delta"] for r in rows),
        ranks=[i + 1 for i, r in enumerate(rows) if r["can_save"]],
        rows=rows,
    )


if __name__ == "__main__":
    result = {
        n: compare(ids)
        for n, ids in [
            ("training", TRAIN),
            ("same", TEST),
            ("changed", SHIFT),
            ("pooled", TEST + SHIFT),
        ]
    }
    for n, r in result.items():
        print(n, {k: v for k, v in r.items() if k != "rows"})
    save("ranking", result)
