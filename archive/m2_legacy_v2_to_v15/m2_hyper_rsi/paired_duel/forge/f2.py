"""Counterexample-driven revision. Revert to parent action on the initial repair trajectory until a stall."""

from statistics import mean
from interface import Input, Part, Proposal, compose, first


def propose(ctx: Input) -> Proposal:
    if not ctx.history:
        return compose(ctx, ctx.library[0][0], "diagnostic")
    bad = min(
        range(len(ctx.history[0].gains)),
        key=lambda i: mean(t.gains[i] for t in ctx.history),
    )
    donor = max(ctx.history, key=lambda t: t.gains[bad])
    # Use a trajectory property available at inference. No instance labels.
    proposals = []
    for p in dict.fromkeys([donor.proposal.part] + [p for p, _ in ctx.library]):
        trigger = (
            "stag > max(1, len(scan))"
            if donor.magnitudes[bad] > donor.counts[bad]
            else "stag > 0"
        )
        hybrid = Part(
            f"({p.rank} if {trigger} else {ctx.original.rank})",
            f"({p.tenure} if {trigger} else {ctx.original.tenure})",
        )
        q = compose(ctx, hybrid, "repair only after stagnation")
        proposals.append(Proposal(q.code, p, q.note))
    return first(ctx, proposals)
