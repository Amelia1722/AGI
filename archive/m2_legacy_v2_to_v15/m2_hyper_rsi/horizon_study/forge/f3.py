"""Synthesize local credit assignment inside the solver rather than a single global action."""

from interface import Input, Proposal, Part, compose, compact, once, first


def propose(ctx: Input) -> Proposal:
    trials = sorted(ctx.history, key=lambda r: r.score, reverse=True)
    pool = list(
        dict.fromkeys([t.proposal.part for t in trials] + [p for p, _ in ctx.library])
    )
    options = []
    for i, p in enumerate(pool):
        q = pool[(i + 1) % len(pool)]
        hybrid = Part(
            f"({p.rank} if mode == 0 else {q.rank})",
            f"({p.tenure} if mode == 0 else {q.tenure})",
        )
        raw = compose(ctx, hybrid, "online move credit")
        code = once(
            compact(raw.code),
            "        while (step & 31)",
            """        credit, uses = [0.0,0.0], [1,1]
        while (step & 31)""",
        )
        code = once(
            code,
            "            step += 1",
            """            step += 1
            mode = max(range(2),key=lambda j: credit[j]/uses[j]+(step**0.5)/uses[j]) if repair else 0""",
        )
        code = once(
            code,
            "            ov = x[bi]; apply_move",
            """            if repair:
                credit[mode] -= bdv
                uses[mode] += 1
            ov = x[bi]; apply_move""",
        )
        options.append(Proposal(code, p, raw.note))
    return first(ctx, options)
