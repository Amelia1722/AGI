"""Library induction: assign credit separately to reusable subtrees and recombine."""

from statistics import mean
from interface import Input, Part, Proposal, compose, first


def propose(ctx: Input) -> Proposal:
    pairs = list(ctx.library) + [(t.proposal.part, t.score) for t in ctx.history]
    ranks = list(dict.fromkeys(p.rank for p, _ in pairs))
    times = list(dict.fromkeys(p.tenure for p, _ in pairs))
    choices = [Part(r, t) for r in ranks for t in times]

    def value(p: Part) -> float:
        prior = mean(v for q, v in pairs if q.rank == p.rank) + mean(
            v for q, v in pairs if q.tenure == p.tenure
        )
        live = [
            t.score
            for t in ctx.history
            if t.proposal.part.rank == p.rank or t.proposal.part.tenure == p.tenure
        ]
        return prior + (mean(live) if live else 0.0)

    return first(
        ctx,
        [
            compose(ctx, p, "subtree credit")
            for p in sorted(choices, key=value, reverse=True)
        ],
    )
