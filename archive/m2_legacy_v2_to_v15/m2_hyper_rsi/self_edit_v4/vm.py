"""Bounded straight-line programs. The same interpreter and edit operation apply at both levels."""

from __future__ import annotations
import torch
from torch import Tensor
from typing import TypeAlias

Program: TypeAlias = list[list[int]]
N = 5
F = 8
K = 12
OPS = ("add", "sub", "mul", "min", "max", "div", "avg", "gap")


def validate(code: Program) -> None:
    if len(code) != N:
        raise ValueError("length")
    for i, inst in enumerate(code):
        if len(inst) != 3 or any(type(k) is not int for k in inst):
            raise ValueError("type")
        op, a, b = inst
        if not (0 <= op < len(OPS) and 0 <= a < F + i and 0 <= b < F + i):
            raise ValueError("opcode or edge")


def active(g: Tensor) -> Tensor:
    mask = torch.zeros((len(g), N + F), device=g.device, dtype=torch.bool)
    mask[:, -1] = True
    for i in reversed(range(N)):
        linked = g[:, i, 1:]
        mask.scatter_(1, linked, mask.gather(1, linked) | mask[:, F + i : F + i + 1])
    return mask[:, F:]


def execute(g: Tensor, x: Tensor) -> Tensor:
    # [program, register, independent example]
    w = x.shape[-1]
    buf = x.expand(len(g), -1, -1)
    for i in range(N):
        op, a, b = g[:, i].unbind(1)
        left, r = buf.gather(
            1, torch.stack([a, b], 1).unsqueeze(2).expand(-1, -1, w)
        ).unbind(1)
        vals = torch.stack(
            [
                left + r,
                left - r,
                left * r,
                left.minimum(r),
                left.maximum(r),
                left / (1 + r.abs()),
                (left + r) * 0.5,
                (left - r).abs(),
            ],
            1,
        )
        z = vals.gather(1, op[:, None, None].expand(-1, -1, w)).clamp(-6.0, 6.0)
        buf = torch.cat((buf, z), 1)
    return buf[:, -1]


def initial(n: int, rng: torch.Generator, editor: bool) -> Tensor:
    # Last instruction returns noise for an editor, zero residual for a solver.
    g = torch.randint(F, (n, N, 3), device=rng.device, generator=rng)
    g[:, -1] = torch.tensor([6 if editor else 1, 0, 0], device=rng.device)
    return g


def edit(
    writer: Tensor, parent: Tensor, credit: Tensor, noise: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate parallel proposals. Writer computes the ranking program, including for its own edits."""
    n = len(parent)
    loc = (noise[:, :, :N] + active(parent)[:, None, :] * 2.0).argmax(2)
    before = parent.gather(1, loc.unsqueeze(2).expand(-1, -1, 3))
    op = (before[:, :, 0] + 1 + (noise[:, :, N] * 7).long()) % 8
    a = (noise[:, :, N + 1] * (F + loc)).long()
    b = (noise[:, :, N + 2] * (F + loc)).long()
    keep = noise[:, :, N + 3] < 0.33
    a = torch.where(keep, before[:, :, 1], a)
    b = torch.where(keep, before[:, :, 2], b)
    x = torch.stack(
        [
            noise[:, :, N + 4],
            loc / (N - 1),
            credit.gather(1, op),
            credit.gather(1, before[:, :, 0]),
            op / 7.0,
            a / (F + loc),
            b / (F + loc),
            torch.ones_like(a),
        ],
        1,
    )
    value = execute(writer, x)
    pick = (value + noise[:, :, N + 4] * 1e-6).argmax(1)
    batch = torch.arange(n, device=parent.device)
    dst = loc[batch, pick]
    new = parent.clone()
    new[batch, dst] = torch.stack([op, a, b], 2)[batch, pick]
    return new, op[batch, pick], pick


def update(credit: Tensor, op: Tensor, reward: Tensor) -> Tensor:
    return (0.85 * credit).scatter_add(
        1, op[:, None], torch.tanh(reward[:, None] / 5.0)
    )


def render(code: Program) -> str:
    validate(code)
    lines = []
    for i, (op, a, b) in enumerate(code):
        left, r = f"v{a}", f"v{b}"
        expr = [
            f"{left}+{r}",
            f"{left}-{r}",
            f"{left}*{r}",
            f"min({left},{r})",
            f"max({left},{r})",
            f"{left}/(1+abs({r}))",
            f"({left}+{r})*0.5",
            f"abs({left}-{r})",
        ][op]
        lines.append(f"    v{i + F} = max(-6.0,min(6.0,{expr}))")
    return (
        "def graph_value(v0,v1,v2,v3,v4,v5,v6,v7):\n"
        + "\n".join(lines)
        + f"\n    return v{F + N - 1}\n"
    )
