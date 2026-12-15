"""Paired CUDA replication and factorization of editor search, on Train only."""

from pathlib import Path
from typing import Any
import sys
import torch
import experiment as e
from bridge import load, save, sha
from pilot import guard, generator
from verify import compare


def repeat(out: Path) -> None:
    lock = load(out / "lock.json")
    if load(out / "transfer.json")["lock"] != sha(
        (out / "lock.json").read_bytes()
    ) or load(out / "plan.json")["code"] != sha(e.ROOT.read_bytes()):
        raise ValueError("lock")
    torch.cuda.set_per_process_memory_fraction(0.4)
    torch.set_num_threads(2)
    scores = e.table(out, "causal").cuda()
    rows = []
    e.rng = lambda n: generator(n)
    with torch.device("cuda"):
        writers = torch.tensor(lock["writers"])
        for i in range(12):
            group = []
            for rev in (False, True):
                f = e.assess(scores, writers, 1500000 + i * 1000 + int(rev) * 100, rev)
                group.append(
                    {k: f[k] for k in ("auc", "final", "regression", "example")}
                )
            rows.append(group)
            if i % 4 == 0:
                print(i, guard(), flush=True)
    values = {
        k: torch.tensor([[f[k] for f in pair] for pair in rows]).mean(1)
        for k in ("auc", "final", "regression")
    }

    # compare writers averaged across draws, and draws averaged across writers separately.
    def compare_axis(axis: int) -> dict[str, Any]:
        x = (
            values["auc"].mean(axis).movedim(0, 1)
            if axis == 2
            else values["auc"].mean(0)
        )
        return {
            n: compare(x[0].tolist(), x[i].tolist()) for i, n in enumerate(e.NAMES) if i
        }

    means = {k: v.mean((0, 2)).tolist() for k, v in values.items()}
    print(means)
    save(
        out / "replication.json",
        dict(
            lock=sha((out / "lock.json").read_bytes()),
            rows=rows,
            means=means,
            by_draw=compare_axis(2),
            by_writer=compare_axis(0),
            gpu=guard(),
        ),
    )


if __name__ == "__main__":
    with torch.inference_mode():
        repeat(Path(sys.argv[1]))
