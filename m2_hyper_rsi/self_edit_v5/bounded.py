"""Exploratory paired intervention after the primary run. No re-fitting writers."""

from __future__ import annotations
from pathlib import Path
import sys
import math
import torch
from torch import Tensor
from trial import assess, locked
from score import Judge, compile_solver
from vm import execute, Program
from pilot import DEV
from bridge import load, save, sha, Train

LIMIT = 0.15


class Bounded(Judge):
    def score(self, g: Tensor) -> Tensor:
        if self.d != "causal":
            raise ValueError("target only")
        out = execute(g, self.x).clamp(-LIMIT, LIMIT)
        m, s = self.x[:, 0], self.x[:, 1]
        scale = (s * torch.exp(out)).clamp(0.05, 10.0)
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


def bounded_code(t: Train, g: Program) -> str:
    code = compile_solver(t, g)
    if t.d != "causal" or code.count("    return v12\n") != 1:
        raise ValueError("unexpected graph")
    return code.replace(
        "    return v12\n", f"    return max(-{LIMIT},min({LIMIT},v12))\n"
    )


def run(out: Path) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.49)
    data = load(out / "lock.json")
    digest = sha((out / "lock.json").read_bytes())
    if data["hashes"] != locked() or load(out / "transfer.json")["lock"] != digest:
        raise ValueError("lock")
    result = assess(Bounded(out, "causal", DEV), data["rows"], 900000)
    save(
        out / "bounded.json",
        dict(limit=LIMIT, lock=digest, rows=result, exploratory=True),
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]))
