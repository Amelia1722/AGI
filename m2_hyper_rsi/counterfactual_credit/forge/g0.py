"""Initial editor: replay the highest observed joint fragments on a new solver."""

from interface import Input, Proposal, compose, first


def propose(ctx: Input) -> Proposal:
    return first(ctx, [compose(ctx, p, "archive") for p, _ in ctx.library])
