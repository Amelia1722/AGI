"""Train-only diagnostic for the existing finite update rule. No sealed data or model calls."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

import experiment as e
from bridge import ROOT, Train, load, save, sha

ARMS = ("recursive", "previous", "fixed_search", "random", "momentum", "memory_off")
SEEDS = {"sym": 307, "causal": 941}
PARENTS = 8
DRAWS = 32
EPS = 1e-4


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def capture(out: Path, domain: str) -> Tensor:
    t = Train(domain)
    path = out / f"{domain}.json"
    seed = SEEDS[domain]
    if not path.exists():
        save(path, [t.call(i, seed, t.code) for i in range(8)])
    rows = load(path)
    require(len(rows) == 8 and all(
        r["seed"] == seed and r["idx"] == i and r["code"] == sha(t.code.encode())
        for i, r in enumerate(rows)), "Train identity mismatch")
    table = e.table(out, domain)
    require(table.shape == (2401, 8) and bool(table.isfinite().all()), "Invalid score table")
    return table


def measure(scores: Tensor, trained: dict[str, Any], seed: int, reverse: bool) -> dict[str, Any]:
    fit, test = (slice(4, 8), slice(4)) if reverse else (slice(4), slice(4, 8))
    final, fixed = torch.tensor(trained["writers"])
    previous = torch.tensor(trained["trace"][-1]["p"][:e.L])
    rules = torch.stack([final, previous, fixed, torch.tensor([[1, 0, 0, 0]]).repeat(e.L, 1),
                         torch.tensor([[0, 1, 0, 0]]).repeat(e.L, 1), final])
    n = len(ARMS)
    require(rules.shape == (n, e.L, e.D), "Unbalanced arms")
    mask = torch.ones(n, e.L)
    mask[-1] = 0
    parents = torch.randint(-2, 3, (PARENTS, e.D), generator=e.rng(seed))
    sizes: list[int] = []
    propose = e.propose

    def counted(w: Tensor, p: Tensor, m: Tensor, noise: Tensor) -> Tensor:
        sizes.append(len(p))
        grouped = noise.view(n, -1, *noise.shape[1:])
        require(bool((grouped == grouped[:1]).all()), "Random streams differ")
        return propose(w, p, m, noise)

    batch = n * e.L * PARENTS
    with patch.object(e, "propose", counted):
        _, history = e.improve(scores, rules.flatten(0, 1), parents, seed + 10, fit, mask.flatten())
        require(sizes == ([batch] + [2 * batch * e.S] * e.T) * e.H, "Update budget mismatch")
        require(torch.equal(history[0], parents.repeat(n * e.L, 1)), "Unequal parents")
        sizes.clear()
        points = [e.solve(scores, state, DRAWS, seed + 90, fit, test) for state in history]
        require(sizes == [batch * DRAWS] * ((e.H + 1) * e.T), "Scoring budget mismatch")
    results: dict[str, Any] = {}
    for metric, slot in (("final", 2), ("inner_mean", 0)):
        curves = torch.stack([p[slot].reshape(n, e.L, PARENTS) for p in points])
        require(bool(curves.isfinite().all()) and bool((curves[0] == curves[0, :1]).all()),
                "Invalid initial scores")
        delta = curves - curves[:1]
        results[metric] = {
            name: dict(raw=curves[:, i].tolist(), curve=delta[:, i].mean((1, 2)).tolist(),
                       mean_gain=delta[1:, i].mean().item(),
                       retained=(delta[:, i].amin(0) >= -EPS).sum().item())
            for i, name in enumerate(ARMS)
        }
    return dict(seed=seed, reverse=reverse, parents=parents.tolist(), results=results,
                history=history.view(e.H + 1, n, e.L, PARENTS, e.D).tolist())


def run(out: Path) -> None:
    torch.set_num_threads(2)
    start = time.monotonic()
    files = [Path(__file__), e.ROOT, *(Path(e.ROOT).parent.parent / "self_edit_v4" / f
                                       for f in ("bridge.py", "score.py", "verify.py"))]
    units = e.L * PARENTS
    plan = dict(hashes={p.name: sha(p.read_bytes()) for p in files}, seeds=SEEDS,
                torch_version=str(torch.__version__), arms=ARMS, folds=[1200000, 1200100],
                stages=[e.L, e.H, e.T, e.S, PARENTS, DRAWS], epsilon=EPS,
                scope="Previously used Train only. Descriptive, no independent significance test.",
                prediction="Recursive exceeds every control on terminal gain, mean post-start gain and retention.",
                metric="solve()[2] averaged over 32 common draws and 4 evaluation worlds, both folds equally",
                table_cells_per_domain=2401 * 8, m1_calls_per_domain=8,
                per_arm_per_fold=dict(outer_proposals=units * e.H,
                    inner_proposals=units * e.H * 2 * e.S * e.T,
                    scoring_proposals=units * (e.H + 1) * DRAWS * e.T))
    out.mkdir(parents=True, exist_ok=True)
    planfile = out / "plan.json"
    if planfile.exists():
        import json
        require(load(planfile) == json.loads(json.dumps(plan)), "Plan changed")
    else:
        save(planfile, plan)
    digest = sha(planfile.read_bytes())
    report = out / "paired.json"
    require(not report.exists(), "Report exists")
    sym = capture(out, "sym")
    lock = out / "writers.json"
    if not lock.exists():
        train = e.train(sym)
        save(lock, dict(plan=digest, source=sha((out / "sym.json").read_bytes()), trained=train))
    data = load(lock)
    require(data["plan"] == digest and data["source"] == sha((out / "sym.json").read_bytes()), "Lock")
    trained = data["trained"]
    require(len(trained["trace"]) == 12 and trained["trace"][-1]["new"][:e.L] == trained["writers"][0],
            "Generation mismatch")
    changed = sum(a != b for a, b in zip(trained["trace"][-1]["p"][:e.L], trained["writers"][0], strict=True))
    print("Changed lineages", changed, flush=True)
    causal = capture(out, "causal")
    folds = [measure(causal, trained, seed, bool(i)) for i, seed in enumerate(plan["folds"])]
    summary = {}
    for name in ARMS:
        rows = [f["results"]["final"][name] for f in folds]
        summary[name] = [sum(r["curve"][-1] for r in rows) / 2,
                         sum(r["mean_gain"] for r in rows) / 2,
                         sum(r["retained"] for r in rows) / (2 * units)]
    supported = all(x > y for key in ARMS[1:] for x, y in zip(summary["recursive"], summary[key], strict=True))
    save(report, dict(plan=digest, writers=sha(lock.read_bytes()), target=sha((out / "causal.json").read_bytes()),
                      changed=changed, folds=folds, summary=summary, prediction_supported=supported,
                      wall_seconds=time.monotonic() - start))
    print(load(report)["summary"], supported, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "sandbox_outputs/m2_cpu_paired_01")
    with torch.inference_mode():
        run(parser.parse_args().out)
