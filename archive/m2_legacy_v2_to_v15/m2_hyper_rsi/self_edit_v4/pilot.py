"""Self-application pilot. No external calls, model downloads, gradient updates or sealed data."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import sys
import time
import subprocess
import torch
from torch import Tensor
from bridge import save, load, sha
from score import Judge
from vm import initial, N, K, edit, update, execute

DEV = "cuda"
STEPS = 12


def guard() -> dict[str, float]:
    total = float(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    )
    peak = torch.cuda.max_memory_allocated() / 2**20
    if total > 9216 or peak > 5632:
        raise RuntimeError("VRAM limit")
    return dict(total_mib=total, peak_allocated_mib=peak)


def generator(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def repeat(z: Tensor, m: int) -> Tensor:
    return z.unsqueeze(0).expand(m, *z.shape).flatten(0, 1)


def run(
    j: Judge,
    editors: Tensor,
    seed: int,
    samples: int,
    swap: bool = False,
    blind: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # Every editor gets the same initial programs and proposal streams.
    rng = generator(seed)
    m = len(editors)
    w = editors.repeat_interleave(samples, 0)
    g = repeat(initial(samples, rng, False), m)
    score = j.score(g)
    train = slice(4, 8) if swap else slice(0, 4)
    val = slice(0, 4) if swap else slice(4, 8)
    credit = torch.zeros((len(g), 8), device=DEV)
    curves = []
    picks = []
    for _ in range(STEPS):
        noise = repeat(torch.rand((samples, K, N + 5), device=DEV, generator=rng), m)
        trial, op, pick = edit(w, g, credit, noise)
        new = j.score(trial)
        diff = (new[:, train] - score[:, train]).mean(1)
        good = diff > 1.0e-4
        if not blind:
            credit = update(credit, op, diff)
        score = torch.where(good[:, None], new, score)
        g = torch.where(good[:, None, None], trial, g)
        curves.append((score[:, val] - j.reference[val]).mean(1).reshape(m, samples))
        picks.append(pick.reshape(m, samples))
    return (
        torch.stack(curves, -1),
        g.reshape(m, samples, N, 3),
        score.reshape(m, samples, 8),
        torch.stack(picks, -1),
    )


def population(
    writer: Tensor, base: Tensor, rng: torch.Generator, count: int, credit: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    return edit(
        writer.expand(count, -1, -1),
        base.expand(count, -1, -1),
        credit.expand(count, -1),
        torch.rand((count, K, N + 5), device=DEV, generator=rng),
    )


def evolve(
    j: Judge, start: Tensor, self_write: bool
) -> tuple[Tensor, list[dict[str, Any]]]:
    incumbent = start
    rng = generator(481)
    history = []
    credit = torch.zeros((1, 8), device=DEV)
    for epoch in range(5):
        writer = incumbent if self_write else start
        children, ops, slots = population(writer, incumbent, rng, 32, credit)
        variants = torch.cat((incumbent, children))
        curve, _, _, _ = run(j, variants, 1800 + epoch, 16)
        auc = curve.mean((1, 2))
        idx = int(auc.argmax().item())
        reward = auc[1:] - auc[0]
        credit = (
            0.85 * credit
            + torch.zeros_like(credit).scatter_add(
                1, ops[None], torch.tanh(reward[None])
            )
            / 32
        )
        history.append(
            dict(
                epoch=epoch,
                writer=writer[0].tolist(),
                parent=incumbent[0].tolist(),
                selected=idx,
                child=variants[idx].tolist(),
                fitness=auc.tolist(),
                edit_proposals=slots.tolist(),
                credit=credit.tolist(),
                gpu=guard(),
            )
        )
        incumbent = variants[idx : idx + 1].clone()
    return incumbent, history


def check(j: Judge, start: Tensor) -> dict[str, Any]:
    rng = generator(89)
    g = initial(16, rng, False)
    error = (j.score(g) - j.reference).abs().max().item()
    if error > 0.002:
        raise ValueError(f"scorer mismatch {error}")
    x = torch.rand((16, 8, 10), device=DEV, generator=rng)
    expected = execute(g.cpu(), x.cpu())
    if not torch.allclose(execute(g, x).cpu(), expected, atol=1.0e-5):
        raise ValueError("device mismatch")
    a, _, _, p = run(j, start.expand(2, -1, -1), 77, 4)
    if not torch.equal(p[0], p[1]) or not torch.equal(a[0], a[1]):
        raise ValueError("pairing")
    return dict(identity_error=error, pairing=True, gpu=guard())


def evaluate(j: Judge, parents: Tensor, seed: int) -> dict[str, Any]:
    names = ["random_editor", "fixed_outer", "self_outer"]
    results = []
    for reverse in [False, True]:
        curves, g, scores, picks = run(j, parents, seed + int(reverse), 64, reverse)
        blind = run(j, parents, seed + int(reverse), 64, reverse, True)
        stats = {}
        for i, k in enumerate(names):
            stats[k] = dict(
                mean_auc=curves[i].mean().item(),
                last=curves[i, :, -1].mean().item(),
                curve=curves[i].mean(0).tolist(),
                aucs=curves[i].mean(1).tolist(),
                per_world=(scores[i] - j.reference).mean(0).tolist(),
                mask_auc=blind[0][i].mean().item(),
                masked_choices_changed=(picks[i] != blind[3][i]).sum().item(),
                choices_vs_random=(picks[i] != picks[0]).sum().item(),
                example=g[i, 0].tolist(),
                example_scores=scores[i, 0].tolist(),
                first_path=picks[i, 0].tolist(),
            )
        results.append(dict(reverse=reverse, stats=stats))
    return dict(folds=results, gpu=guard())


def hashes() -> dict[str, str]:
    return {
        name: sha(Path(__file__).with_name(name).read_bytes())
        for name in ("vm.py", "bridge.py", "score.py", "pilot.py")
    }


def main() -> None:
    folder = Path(sys.argv[1])
    mode = sys.argv[2]
    start_time = time.monotonic()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.49)
    base = initial(1, generator(417), True)
    if mode in ("source", "smoke"):
        j = Judge(folder, "sym", DEV)
        checks = check(j, base)
        print(checks, flush=True)
        if mode == "smoke":
            return
        frozen = folder / "frozen.json"
        if frozen.exists():
            raise FileExistsError(frozen)
        meta, history = evolve(j, base, True)
        static, control = evolve(j, base, False)
        parents = torch.cat((base, static, meta))
        record = dict(
            programs=parents.tolist(),
            history=history,
            control=control,
            checks=checks,
            source=evaluate(j, parents, 3400),
            gpu=guard(),
            hashes=hashes(),
            seconds=time.monotonic() - start_time,
        )
        save(frozen, record)
        print("frozen", record["programs"], record["seconds"], flush=True)
    elif mode == "transfer":
        state = load(folder / "frozen.json")
        if hashes() != state["hashes"]:
            raise ValueError("changed after freeze")
        parents = torch.tensor(state["programs"], device=DEV)
        j = Judge(folder, "causal", DEV)
        checks = check(j, base)
        data = evaluate(j, parents, 5100)
        save(
            folder / "transfer.json",
            dict(
                checks=checks,
                transfer=data,
                seconds=time.monotonic() - start_time,
                frozen_sha=sha((folder / "frozen.json").read_bytes()),
            ),
        )
        print("transfer", checks, flush=True)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
