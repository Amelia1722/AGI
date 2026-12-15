"""Paired 2x2 editor-selection experiment. Read only the Train assets of self_edit_v4."""

from __future__ import annotations
import sys
from pathlib import Path
import time
from typing import Any
import torch
from torch import Tensor

sys.path.insert(0, "D:/AI/AGI/m2_hyper_rsi/self_edit_v4")
from vm import N, K, initial, edit, update
from pilot import STEPS, DEV, generator, guard, repeat, check, hashes
from bridge import sha, save, load, Train
from score import Judge

ARMS = ("fixed_direct", "self_direct", "fixed_child", "self_child")
EPOCHS = 5
PROPOSALS = 16
SEEDS = 12
HOSTS = 8
SAMPLES = 4


def locked() -> dict[str, str]:
    return dict(hashes()) | {"trial.py": sha(Path(__file__).read_bytes())}


def hosts(count: int, seed: int, dev: str = DEV) -> tuple[Tensor, Tensor]:
    """Half fresh, half pre-edited. Neither task identity nor scores enter the writer."""
    rng = torch.Generator(device=dev).manual_seed(seed)
    p = initial(count, rng, True)
    noise = torch.rand((count, K, N + 5), generator=rng, device=dev)
    c, _, _ = edit(p, p, torch.zeros((count, 8), device=dev), noise)
    p[count // 2 :] = c[count // 2 :]
    return p, torch.rand((count, K, N + 5), generator=rng, device=dev)


def offspring(w: Tensor, parents: Tensor, noise: Tensor) -> tuple[Tensor, Tensor]:
    m, h = len(w), len(parents)
    gen, _, pick = edit(
        w.repeat_interleave(h, 0),
        repeat(parents, m),
        torch.zeros((m * h, 8), device=w.device),
        repeat(noise, m),
    )
    return gen.view(m, h, N, 3), pick.view(m, h)


def evaluate(
    j: Judge, w: Tensor, seed: int, samples: int, reverse: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    # [arm, host, program]. Each host uses its own starts; identical streams across arms.
    m, h = w.shape[:2]
    rng = generator(seed)
    writer = w.flatten(0, 1).repeat_interleave(samples, 0)
    g = repeat(initial(h * samples, rng, False), m)
    score = j.score(g)
    fit, valid = (slice(4, 8), slice(0, 4)) if reverse else (slice(0, 4), slice(4, 8))
    credit = torch.zeros((len(g), 8), device=DEV)
    curves = []
    for _ in range(STEPS):
        noise = repeat(
            torch.rand((h * samples, K, N + 5), generator=rng, device=DEV), m
        )
        trial, op, _ = edit(writer, g, credit, noise)
        new = j.score(trial)
        delta = (new[:, fit] - score[:, fit]).mean(1)
        credit = update(credit, op, delta)
        good = delta > 1.0e-4
        g = torch.where(good[:, None, None], trial, g)
        score = torch.where(good[:, None], new, score)
        curves.append(
            (score[:, valid] - j.reference[valid]).mean(1).view(m, h, samples)
        )
    return (
        torch.stack(curves, -1),
        g.view(m, h, samples, N, 3),
        score.view(m, h, samples, 8),
        score[:, valid].sub(j.reference[valid]).view(m, h, samples, 4),
    )


def fit_line(j: Judge, index: int) -> dict[str, Any]:
    seed = 720000 + index * 1000
    base = initial(1, generator(seed), True)
    state = base.repeat(4, 1, 1)
    memory = torch.zeros((4, 8), device=DEV)
    history = []
    for e in range(EPOCHS):
        n = seed + 20 * e
        writer = torch.stack((base[0], state[1], base[0], state[3]))
        noise = repeat(
            torch.rand((PROPOSALS, K, N + 5), generator=generator(n + 1), device=DEV), 4
        )
        child, ops, picks = edit(
            writer.repeat_interleave(PROPOSALS, 0),
            state.repeat_interleave(PROPOSALS, 0),
            memory.repeat_interleave(PROPOSALS, 0),
            noise,
        )
        proposals = torch.cat((state[:, None], child.view(4, PROPOSALS, N, 3)), 1)
        if e == 0 and not torch.equal(proposals, proposals[:1].expand_as(proposals)):
            raise ValueError("unequal initialization")
        flat = proposals.flatten(0, 1)
        descendants, _ = offspring(flat, *hosts(HOSTS, n + 2))
        # Both arms pay for descendant construction. Only the scoring input changes.
        cut = 2 * (PROPOSALS + 1)
        evaluated = torch.cat(
            (flat[:cut, None].expand(-1, HOSTS, -1, -1), descendants[cut:])
        )
        scores = []
        for swap in (False, True):
            curve, _, _, _ = evaluate(j, evaluated, n + 3 + int(swap), SAMPLES, swap)
            scores.append(curve.mean((1, 2, 3)).view(4, -1))
        f = torch.stack(scores).mean(0)
        if e == 0 and (not torch.equal(f[0], f[1]) or not torch.equal(f[2], f[3])):
            raise ValueError("pairing")
        advantage = f[:, 1:] - f[:, :1]
        memory = (
            0.85 * memory
            + torch.zeros_like(memory).scatter_add(
                1, ops.view(4, -1), torch.tanh(advantage)
            )
            / PROPOSALS
        )
        best = f.argmax(1)
        new = proposals[torch.arange(4, device=DEV), best]
        history.append(
            dict(
                epoch=e,
                parents=state.tolist(),
                writers=writer.tolist(),
                fitness=f.tolist(),
                selected=best.tolist(),
                new=new.tolist(),
                picks=picks.view(4, -1).tolist(),
            )
        )
        state = new
    return dict(
        index=index,
        seed=seed,
        programs=torch.cat((base, state)).tolist(),
        trace=history,
        gpu=guard(),
    )


def assess(j: Judge, rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    results = []
    for row in rows:
        idx = row["index"]
        writers = torch.tensor(row["programs"], device=DEV)
        parent, noise = hosts(32, seed + idx * 100)
        children, picks = offspring(writers, parent, noise)
        folds = []
        for rev in (False, True):
            # Same host, matched draws. Reference includes the unmodified host itself.
            w = torch.cat((children, parent[None]))
            curve, g, _, delta = evaluate(
                j, w, seed + idx * 100 + 1 + int(rev), 16, rev
            )
            direct, _, _, _ = evaluate(
                j, writers[:, None], seed + idx * 100 + 3 + int(rev), 64, rev
            )
            folds.append(
                dict(
                    reverse=rev,
                    auc=curve.mean((1, 2, 3)).tolist(),
                    final=curve[:, :, :, -1].mean((1, 2)).tolist(),
                    direct=direct.mean((1, 2, 3)).tolist(),
                    regression=(delta < -0.001).float().mean((1, 2, 3)).tolist(),
                    worst=delta.amin(3).mean((1, 2)).tolist(),
                    per_world=delta.mean((1, 2)).tolist(),
                    host_auc=curve.mean((2, 3)).tolist(),
                    example=g[:, 0, 0].tolist(),
                )
            )
        results.append(dict(index=idx, folds=folds, chosen=picks.tolist(), gpu=guard()))
    return results


def capture(out: Path) -> None:
    if not (out / "lock.json").exists():
        raise ValueError("freeze before transfer")
    t = Train("causal")
    rows = [t.call(i, 917, t.code) for i in range(8)]
    save(out / "causal.json", rows)


def main(out: Path, action: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.49)
    lock = out / "lock.json"
    begin = time.monotonic()
    if action == "fit":
        if lock.exists():
            raise FileExistsError(lock)
        save(
            out / "plan.json",
            dict(
                arms=["random", *ARMS, "unchanged_host"],
                epochs=EPOCHS,
                lineages=SEEDS,
                proposals=PROPOSALS,
                hosts=HOSTS,
                samples=SAMPLES,
                steps=STEPS,
                hashes=locked(),
                primary="child mean AUC, both folds equally weighted, causal Train seed917. Compare self_child vs fixed_child, self_direct and random. Require improvement p<.01 each plus no increase in regression. Pair by search lineage. No formal promotion.",
                source=sha((out / "sym.json").read_bytes()),
            ),
        )
        j = Judge(out, "sym", DEV)
        smoke = check(j, initial(1, generator(71), True))
        rows = []
        for i in range(SEEDS):
            rows.append(fit_line(j, i))
            save(out / "checkpoint.json", rows)
            print(i + 1, round(time.monotonic() - begin, 1), flush=True)
        source = assess(j, rows, 850000)
        save(
            lock,
            dict(
                rows=rows,
                source=source,
                hashes=locked(),
                plan=sha((out / "plan.json").read_bytes()),
                checks=smoke,
                seconds=time.monotonic() - begin,
            ),
        )
    elif action == "transfer":
        data = load(lock)
        if data["hashes"] != locked() or data["plan"] != sha(
            (out / "plan.json").read_bytes()
        ):
            raise ValueError("lock")
        if not (out / "causal.json").exists():
            capture(out)
        if any(x["seed"] != 917 for x in load(out / "causal.json")):
            raise ValueError("seed")
        j = Judge(out, "causal", DEV)
        smoke = check(j, initial(1, generator(71), True))
        result = assess(j, data["rows"], 900000)
        save(
            out / "transfer.json",
            dict(
                rows=result,
                checks=smoke,
                lock=sha(lock.read_bytes()),
                seconds=time.monotonic() - begin,
            ),
        )
    else:
        raise ValueError(action)


if __name__ == "__main__":
    with torch.inference_mode():
        main(Path(sys.argv[1]), sys.argv[2])
