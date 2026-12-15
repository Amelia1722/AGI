"""Child of g0: synthesize an episode-level optimizer with in-trajectory rollback.
A rejected trial is still evidence for a complementary policy."""

from statistics import mean
from math import sqrt
from interface import Input, Part, Proposal, compose, once, compact, first
from g0 import propose as retrieve


def build(ctx: Input, leader: Part, donor: Part, window: int) -> Proposal:
    pair = Part(
        f"({donor.rank} if alt else {leader.rank})",
        f"({donor.tenure} if alt else {leader.tenure})",
    )
    code = compact(compose(ctx, pair, "").code)
    code = once(
        code,
        "        while (step & 31)",
        """        alt, episode, quality, pending = False, 0, [0.,0.], cur_viol
        while (step & 31)""",
    )
    code = once(
        code,
        "                if not scan: break",
        f"""                if not scan: break
                if step % {window} == 0:
                    quality[alt] = (quality[alt] + (pending-cur_viol)/(1+pending))*0.5
                    if alt and cur_viol > pending and traj_key[0] < cur_viol:
                        x[:] = traj_x; sync_state(); alt = False; pending = cur_viol
                        continue
                    episode += 1
                    alt = (episode % 4 == 1 or quality[1] > quality[0]) and stag > 0
                    pending = cur_viol""",
    )
    return Proposal(code, donor, "episode learning and rollback " + str(window))


def propose(ctx: Input) -> Proposal:
    if not ctx.history:
        return retrieve(ctx)
    # Infer a cadence from actual remaining constraint mass. Only use the current
    # archive, and discriminate by paired gains where the incumbent is weakest.
    anchor = ctx.history[0]
    failures = sorted(range(len(anchor.gains)), key=lambda i: anchor.gains[i])
    worst = failures[: max(1, len(failures) // 2)]
    unresolved = [
        c + m for c, m in zip(anchor.counts, anchor.magnitudes, strict=True) if c
    ]
    if not unresolved:
        return retrieve(ctx)
    scale = max(2, round(mean(unresolved)))
    n = len(ctx.history)
    residuals = [mean(t.gains[i] - anchor.gains[i] for i in worst) for t in ctx.history]
    horizon = max(2, round(scale * sqrt(n + max(0.0, -min(residuals)))))
    observed = sorted(zip(residuals, ctx.history), key=lambda a: -a[0])
    pool = list(
        dict.fromkeys(
            [t.proposal.part for v, t in observed if v > 0]
            + [p for p, _ in ctx.library]
        )
    )
    return first(
        ctx,
        [
            build(ctx, anchor.proposal.part, p, horizon)
            for p in pool
            if p != anchor.proposal.part
        ],
    )
