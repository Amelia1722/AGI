from review_fork import rows, read

d = {(r["task"], r["pair"], r["arm"]): r["evidence"] for r in rows("test")}
for t in range(4):
    for a in ["static", "f3", "fixed"]:
        values = [
            (
                d[i, s, "online"]["score"] - e["score"],
                s,
                e["score"],
                d[i, s, "online"]["score"],
                e["violations"],
                d[i, s, "online"]["violations"],
            )
            for (i, s, n), e in d.items()
            if n == a and i == t and (i, s, "online") in d
        ]
        print(t, a, min(values))
for i, line in enumerate(read("solvers")["online"].splitlines(), 1):
    if any(
        token in line
        for token in (
            "residual[action]",
            "action = max(",
            "duration = action",
            "k = (((",
            "tabu[bi][ov]",
        )
    ):
        print(i, line.strip())
