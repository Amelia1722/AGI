"""Independent paired editor lineages. Freeze on source before evaluating transfer."""

from __future__ import annotations
import sys
import time
from typing import Any, cast
from pathlib import Path
import torch
from torch import Tensor
from pilot import generator, population, run, guard, hashes, DEV
from vm import initial
from score import Judge
from bridge import save, load, sha


def train_pair(j: Judge, idx: int) -> dict[str, Any]:
    offset = 10000 + 100 * idx
    base = initial(1, generator(offset), True)
    states = base.repeat(2, 1, 1)
    credit = torch.zeros((2, 8), device=DEV)
    trace = []
    for epoch in range(5):
        choices = []
        ops = []
        writers = [base, states[1:]]
        for b in range(2):
            c, o, _ = population(
                writers[b],
                states[b : b + 1],
                generator(offset + 1 + epoch),
                32,
                credit[b : b + 1],
            )
            choices.append(torch.cat([states[b : b + 1], c]))
            ops.append(o)
        if epoch == 0 and not torch.equal(choices[0], choices[1]):
            raise ValueError("unpaired")
        curve, _, _, _ = run(j, torch.cat(choices), offset + 10 + epoch, 16)
        auc = curve.mean((1, 2)).view(2, 33)
        reward = auc[:, 1:] - auc[:, 0:1]
        credit = (
            0.85 * credit
            + torch.zeros_like(credit).scatter_add(
                1, torch.stack(ops), torch.tanh(reward)
            )
            / 32
        )
        best = auc.argmax(1)
        states = torch.stack(choices)[torch.arange(2, device=DEV), best]
        trace.append(
            dict(
                epoch=epoch,
                writers=torch.cat(writers).tolist(),
                best=best.tolist(),
                fitness=auc.tolist(),
                selected=states.tolist(),
            )
        )
    return dict(
        seed=offset,
        trace=trace,
        programs=torch.cat([base, states]).tolist(),
        gpu=guard(),
    )


def measure(j: Judge, programs: Tensor, seed: int) -> dict[str, Any]:
    n = len(programs)
    folds = []
    for swap in (False, True):
        curve, _, scores, picks = run(j, programs, seed + int(swap), 64, swap)
        blind = run(j, programs, seed + int(swap), 64, swap, True)

        def vector(t: Tensor) -> list[list[float]]:
            return cast(list[list[float]], t.reshape(n // 3, 3).tolist())

        valid = slice(0, 4) if swap else slice(4, 8)
        base = j.reference[valid]
        folds.append(
            dict(
                reverse=swap,
                auc=vector(curve.mean((1, 2))),
                final=vector(curve[:, :, -1].mean(1)),
                blind=vector(blind[0].mean((1, 2))),
                changed=vector((blind[3] != picks).float().mean((1, 2))),
                regression=vector(
                    ((scores[:, :, valid] - base) < -1.0e-3).float().mean((1, 2))
                ),
                per_world=(scores - j.reference).mean(1).reshape(-1, 3, 8).tolist(),
            )
        )
    return dict(folds=folds, gpu=guard())


def main() -> None:
    folder = Path(sys.argv[1])
    action = sys.argv[2]
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.49)
    start = time.monotonic()
    h = hashes() | {"cohort": sha(Path(__file__).read_bytes())}
    path = folder / "lineages.json"
    if action == "fit":
        if path.exists():
            raise FileExistsError(path)
        j = Judge(folder, "sym", DEV)
        rows = []
        for i in range(12):
            rows.append(train_pair(j, i))
            save(folder / "progress.json", rows)
            print(i + 1, round(time.monotonic() - start, 2), flush=True)
        programs = torch.tensor(
            [p for row in rows for p in list(row["programs"])], device=DEV
        )
        save(
            path,
            dict(
                hashes=h,
                arms=["random", "fixed", "self"],
                rows=rows,
                source=measure(j, programs, 41100),
                elapsed=time.monotonic() - start,
                primary="paired mean of two directions of causal development AUC vs fixed, random; 12 paired initializations, not independent domains",
            ),
        )
    elif action == "transfer":
        frozen = load(path)
        if h != frozen["hashes"]:
            raise ValueError("hash mismatch")
        programs = torch.tensor(
            [p for row in frozen["rows"] for p in row["programs"]], device=DEV
        )
        data = measure(Judge(folder, "causal", DEV), programs, 52100)
        save(
            folder / "cohort_transfer.json",
            dict(
                result=data,
                sha=sha(path.read_bytes()),
                elapsed=time.monotonic() - start,
            ),
        )
    else:
        raise ValueError(action)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
