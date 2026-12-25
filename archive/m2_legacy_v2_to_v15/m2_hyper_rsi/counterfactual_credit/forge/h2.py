"""Child of g0. Keep successful action pairs intact. Compile a cycle detector
and learn when to fall back to a second intact policy from execution failures."""

from __future__ import annotations
from statistics import mean
from g0 import propose as retrieve
from interface import Input, Part, Proposal, compact, once, compose, first


def synth(ctx: Input, primary: Part, backup: Part, period: int) -> Proposal:
    rank = f"({backup.rank} if escape else {primary.rank})"
    duration = f"({backup.tenure} if escape else {primary.tenure})"
    src = compact(compose(ctx, Part(rank, duration), "").code)
    src = once(
        src,
        "        while (step & 31)",
        """        recent, until, radius = {}, 0, 1
        while (step & 31)""",
    )
    src = once(
        src,
        "            step += 1",
        f"""            step += 1
            if repair:
                state = tuple(x)
                last = recent.get(state)
                if last is not None:
                    radius = min(n,max(radius+1, step-last))
                    until = step + radius*{period}
                recent[state] = step
                if len(recent) > 4*n: recent.clear()
            escape = step < until""",
    )
    return Proposal(src, primary, "cycle escape " + str(period))


def propose(ctx: Input) -> Proposal:
    if not ctx.history:
        return retrieve(ctx)
    # Focus on the still-unsolved observations, retaining matched rank/tenure.
    champ = max(ctx.history, key=lambda t: t.score)
    residual = [i for i, v in enumerate(champ.counts) if v > 0]
    if not residual:
        return retrieve(ctx)
    severity = mean(champ.magnitudes[i] / champ.counts[i] for i in residual)
    period = 1 + round(severity * len(ctx.history))
    ordered = sorted(
        ctx.history, key=lambda t: min(t.gains[i] for i in residual), reverse=True
    )
    parts = list(
        dict.fromkeys([t.proposal.part for t in ordered] + [p for p, _ in ctx.library])
    )
    return first(
        ctx,
        [
            synth(ctx, champ.proposal.part, p, period)
            for p in parts
            if p != champ.proposal.part
        ],
    )
