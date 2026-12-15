"""Exploratory acquisition of a shared edit radius by descendant utility on symbolic tasks."""

from __future__ import annotations
import sys
from pathlib import Path
import math
from typing import Any
import torch
from torch import Tensor
from trial import hosts, offspring, evaluate, locked
from pilot import DEV
from vm import execute
from score import Judge
from bridge import load, save, sha
from verify import compare
from statistics import mean

GRID = (0.0, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 6.0)


class Radius(Judge):
    radii: Tensor

    def score(self, g: Tensor) -> Tensor:
        z = execute(g, self.x)
        radius = self.radii.repeat_interleave(len(g) // len(self.radii))[:, None]
        z = z.clamp(-radius, radius)
        if self.d == "sym":
            p = (self.x[:, 0] * torch.exp(z)).clamp(1e-4, 1.0) * self.labels[1]
            p = p.reshape(len(g), 8, -1, 3)
            p = p / p.sum(-1, keepdim=True)
            loss = -(self.labels[0].reshape(1, 8, -1, 3) * p.clamp_min(1e-4).log()).sum(
                -1
            )
            loss = loss.clamp_max(8).mean(-1)
        else:
            m, s = self.x[:, 0], self.x[:, 1]
            scale = (s * torch.exp(z)).clamp(0.05, 10.0)
            loss = (
                (
                    0.5 * (2 * math.pi * scale.square()).log()
                    + (
                        (m - self.labels[0]).square()
                        + self.labels[1].clamp_min(0.05).square()
                    )
                    / (2 * scale.square())
                )
                .clamp_max(12.0)
                .reshape(len(g), 8, -1)
                .mean(-1)
            )
        return ((self.base - loss) * self.scale).clamp(-100.0, 100.0)


def measure(
    j: Radius, row: dict[str, Any], radii: list[float], seed: int, source: bool
) -> dict[str, Any]:
    n = seed + 100 * row["index"]
    w = torch.tensor(row["programs"], device=DEV)
    parent, noise = hosts(16, n)
    kids, _ = offspring(w, parent, noise)
    writers = kids[4:5] if source else torch.cat((kids, parent[None]))
    j.radii = torch.tensor(radii, device=DEV).repeat_interleave(len(writers))
    batch = writers.repeat(len(radii), 1, 1, 1)
    curves = []
    finals = []
    for rev in (False, True):
        c, _, _, d = evaluate(j, batch, n + 1 + int(rev), 8, rev)
        curves.append(c.mean((1, 2, 3)))
        finals.append(d.mean((1, 2, 3)))
    return {
        k: torch.stack(v).mean(0).view(len(radii), -1).tolist()
        for k, v in [("auc", curves), ("final", finals)]
    }


def run(out: Path) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.49)
    fit = load(out / "lock.json")
    if fit["hashes"] != locked():
        raise ValueError("lock")
    j = Radius(out, "sym", DEV)
    records: list[dict[str, Any]] = []
    for row in fit["rows"]:
        source = measure(j, row, list(GRID), 970000, True)
        best = max(range(len(GRID)), key=lambda i: source["auc"][i][0])
        records.append(dict(radius=GRID[best], source=source))
    path = out / "radii.json"
    save(
        path,
        dict(
            records=records,
            grid=GRID,
            criterion="maximize source self_child AUC by lineage",
            lock=sha((out / "lock.json").read_bytes()),
        ),
    )
    j = Radius(out, "causal", DEV)
    rows = [
        measure(j, r, [s["radius"], 6.0, 0.15], 980000, False)
        for r, s in zip(fit["rows"], records, strict=True)
    ]

    def series(i: int, a: int) -> list[float]:
        return [r["auc"][i][a] for r in rows]

    means = [[mean(series(i, a)) for a in range(6)] for i in range(3)]
    print([r["radius"] for r in records], means)
    save(
        out / "radius_result.json",
        dict(
            exploratory=True,
            rows=rows,
            order=["learned", "original", "manual"],
            means=means,
            vs_original=compare(series(0, 4), series(1, 4)),
            vs_random=compare(series(0, 4), series(0, 0)),
            vs_manual=compare(series(0, 4), series(2, 4)),
            radii=sha(path.read_bytes()),
        ),
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]))
