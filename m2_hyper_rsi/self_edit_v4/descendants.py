"""Matched parent intervention. Writers see no target scores or labels."""

from __future__ import annotations
import sys
import time
from pathlib import Path
from typing import Any
import torch
from bridge import load, save, sha
from score import Judge
from pilot import generator, run, population, guard, DEV


def evaluate_descendants(out: Path) -> None:
    source = load(out / "lineages.json")
    target = Judge(out, "causal", DEV)
    records: list[dict[str, Any]] = []
    start = time.monotonic()
    for index, row in enumerate(source["rows"]):
        writers = torch.tensor(row["programs"], device=DEV)
        parent = writers[2:]
        children = []
        proposals = []
        for writer in writers:
            c, _, slots = population(
                writer[None],
                parent,
                generator(85500 + index),
                16,
                torch.zeros((1, 8), device=DEV),
            )
            children.append(c)
            proposals.append(slots.tolist())
        candidates = torch.cat([parent, *children])
        for reverse in (False, True):
            # Keep every child, including failures. No selection on target, equal random streams.
            auc, _, scores, _ = run(
                target, candidates, 88000 + index * 2 + int(reverse), 64, reverse
            )
            curve = auc.mean((1, 2))
            final = auc[:, :, -1].mean(1)
            valid = slice(0, 4) if reverse else slice(4, 8)
            worst = (scores[:, :, valid] - target.reference[valid]).amin(2).mean(1)
            records.append(
                dict(
                    idx=index,
                    reverse=reverse,
                    proposals=proposals,
                    writer=writers.tolist(),
                    parent=parent[0].tolist(),
                    parent_auc=curve[0].item(),
                    parent_final=final[0].item(),
                    child_auc=curve[1:].view(3, 16).tolist(),
                    child_final=final[1:].view(3, 16).tolist(),
                    worst=worst[1:].view(3, 16).tolist(),
                    gpu=guard(),
                )
            )
        print(index, round(time.monotonic() - start, 1), flush=True)
    save(
        out / "descendants.json",
        dict(
            records=records,
            lineages=sha((out / "lineages.json").read_bytes()),
            seconds=time.monotonic() - start,
            scope="post hoc common self-evolved parent, matched proposals, no child selection on target, outcome for all 16 children",
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.49)
    with torch.inference_mode():
        evaluate_descendants(Path(sys.argv[1]))
