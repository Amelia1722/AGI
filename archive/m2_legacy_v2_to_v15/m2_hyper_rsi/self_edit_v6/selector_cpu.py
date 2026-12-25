"""Train-only selection reliability experiment. All checkpoint and diagnostic files are separate."""
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

from paired_cpu import ROOT, e, load, require, save, sha

SOURCE = ROOT / "sandbox_outputs/m2_cpu_paired_01"
OUT = ROOT / "sandbox_outputs/m2_selector_cpu_01"
ARMS = ("self", "previous", "external", "mean", "median", "lower", "reversed")
EPS = 1e-4
L, P, S, H, T, G = 12, 8, 8, 6, 8, 12
SEEDS = [2400000, 2400100]


def table(domain: str) -> Tensor:
    expected = {"sym": "2ddd327cc873fef6de010b65818ecda252811795b792991385442416eceef842",
                "causal": "3fc57db97f269ad817cec20efb00e3175c20f99312dbea15ea101488ff8f8ee6"}
    require(sha((SOURCE / f"{domain}.json").read_bytes()) == expected[domain], "Train changed")
    x = e.table(SOURCE, domain)
    require(x.shape == (2401, 8) and bool(x.isfinite().all()), "Score table")
    return x


def judge(d: Tensor, genes: Tensor, arms: tuple[str, ...]) -> Tensor:
    """d[arm, lineage, start, paired draw]. Sort differences, never separate arm scores."""
    require(d.ndim == 4 and d.shape[:2] == (len(arms), L) and d.shape[-1] == S
            and genes.shape == (len(arms), L, 4) and bool(d.isfinite().all()), "Shape")
    ordered = d.sort(-1).values
    pairs = ordered.reshape(*d.shape[:-1], 4, 2).mean(-1)
    result = (pairs * genes.float().softmax(-1).unsqueeze(-2)).sum(-1)
    for i, key in enumerate(arms):
        if key == "mean":
            result[i] = d[i].mean(-1)
        elif key == "median":
            result[i] = ordered[i, ..., 3:5].mean(-1)
        elif key == "lower":
            result[i] = d[i].mean(-1) - d[i].std(-1, correction=1) / math.sqrt(S)
    return result


def draws(scores: Tensor, rules: Tensor, seed: int, fit: slice, test: slice) -> Tensor:
    """Preserve the draw axis of the existing solve()[0]."""
    gen = e.rng(seed)
    w = rules.repeat_interleave(S, 0)
    p = torch.zeros_like(w)
    m = p.float()
    curve = []
    for _ in range(T):
        q = e.propose(w, p, m, e.noise(S, len(rules), gen))
        delta = (scores[e.index(q), fit] - scores[e.index(p), fit]).mean(1)
        m = e.update(m, p, q, delta)
        p = torch.where((delta > EPS)[:, None], q, p)
        curve.append(scores[e.index(p), test].mean(1).view(len(rules), S))
    return torch.stack(curve).mean(0)


def check(scores: Tensor) -> None:
    rules = e.grid()[::100]
    fit, test = slice(4), slice(4, 8)
    observed = draws(scores, rules, 810, fit, test)
    torch.testing.assert_close(observed.mean(1), e.solve(scores, rules, S, 810, fit, test)[0])
    d = torch.randn((2, L, P, S), generator=e.rng(811))
    zero = torch.zeros(2, L, 4)
    torch.testing.assert_close(judge(d, zero, ("self", "mean")), d.mean(-1))
    require(not bool(judge(d * 0, zero, ("self", "mean")).any()), "Nonzero null")


def momentum(p: Tensor, m: Tensor, noise: Tensor) -> Tensor:
    w = torch.zeros_like(p)
    w[:, 1] = 1
    return e.propose(w, p, m, noise)


def improve(scores: Tensor, genes: Tensor, arms: tuple[str, ...], seed: int,
            fit: slice) -> tuple[Tensor, Tensor]:
    a = len(arms)
    gen = e.rng(seed + 1)
    p = torch.randint(-2, 3, (P, 4), generator=e.rng(seed)).repeat(a * L, 1)
    m = p.float() * 0
    history, observations = [p], []
    for t in range(H):
        q = momentum(p, m, e.noise(P, a * L, gen))
        old, new = draws(scores, torch.cat((p, q)), seed + 10 + t, fit, fit).chunk(2)
        d = (new - old).view(a, L, P, S)
        observations.append(d)
        accept = judge(d, genes, arms).flatten() > EPS
        m = e.update(m, p, q, d.mean(-1).flatten())
        p = torch.where(accept[:, None], q, p)
        history.append(p)
    states = torch.stack(history).reshape(H + 1, a, L, P, 4)
    require(bool((states[0] == states[0, 0, 0]).all()), "Unequal starts")
    return states, torch.stack(observations)


def evolve(scores: Tensor) -> dict[str, Any]:
    genes = torch.zeros(2, L, 4, dtype=torch.long)
    memory = genes.float()
    trace = []
    for generation in range(G):
        seed = 2300000 + 100 * generation
        fit, test = (slice(4), slice(4, 8)) if generation % 2 == 0 else (slice(4, 8), slice(4))
        q = momentum(genes.flatten(0, 1), memory.flatten(0, 1),
                     e.noise(L, 2, e.rng(seed + 2))).view_as(genes)
        states, _ = improve(scores, torch.cat((genes, q)), ("learned",) * 4, seed, fit)
        values = draws(scores, states[-1].reshape(-1, 4), seed + 30, fit, test).mean(-1)
        before, after = values.reshape(4, L, P).chunk(2)
        gain = after - before
        verdict = judge(gain.unsqueeze(2), genes, ("self", "mean"))[:, :, 0]
        memory = e.update(memory.flatten(0, 1), genes.flatten(0, 1), q.flatten(0, 1),
                          gain.mean(-1).flatten()).view_as(memory)
        updated = torch.where((verdict > EPS).unsqueeze(-1), q, genes)
        trace.append(dict(seed=seed, parent=genes.tolist(), mutation=q.tolist(), gain=gain.tolist(),
                          decision=verdict.tolist(), updated=updated.tolist()))
        genes = updated
    return dict(trace=trace, genes=genes.tolist())


def measure(scores: Tensor, lock: dict[str, Any], seed: int, reverse: bool) -> dict[str, Any]:
    fit, test = (slice(4, 8), slice(4)) if reverse else (slice(4), slice(4, 8))
    current, other = torch.tensor(lock["genes"])
    previous = torch.tensor(lock["trace"][-1]["parent"][0])
    zero = torch.zeros_like(current)
    genes = torch.stack((current, previous, other, zero, zero, zero, current.flip(-1)))
    states, signals = improve(scores, genes, ARMS, seed, fit)
    points = [e.solve(scores, x.reshape(-1, 4), 32, seed + 40, fit, test)[2].reshape(len(ARMS), L, P)
              for x in states]
    curve = torch.stack(points)
    require(bool(curve.isfinite().all()) and bool((curve[0] == curve[0, :1]).all()), "Scoring")
    fresh = torch.stack([draws(scores, x.reshape(-1, 4), seed + 50, fit, fit).mean(1)
                         for x in states]).view_as(curve)
    accepted = states.diff(dim=0).ne(0).any(-1)
    return dict(seed=seed, reverse=reverse, states=states.tolist(), signals=signals.tolist(),
                curve=curve.tolist(), fresh=fresh.tolist(), accepted=accepted.tolist())


def summarize(folds: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for i, name in enumerate(ARMS):
        x = torch.tensor([f["curve"] for f in folds])[:, :, i]
        delta = x - x[:, :1]
        changed = torch.tensor([f["accepted"] for f in folds])[:, :, i]
        fresh = torch.tensor([f["fresh"] for f in folds])[:, :, i].diff(dim=1)
        summary[name] = dict(final=delta[:, -1].mean().item(), average=delta[:, 1:].mean().item(),
                             retained=(delta.amin(1) >= -EPS).float().mean().item(),
                             accepted=int(changed.sum()), unchanged=int((~changed.any(1)).sum()),
                             repeated=int((fresh[changed] > EPS).sum()) if changed.any() else None,
                             by_fold=delta[:, -1].mean((1, 2)).tolist())
    return summary


def run(out: Path) -> None:
    torch.set_num_threads(2)
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), e.ROOT, Path(__file__).with_name("paired_cpu.py"),
             *(e.ROOT.parent.parent / "self_edit_v4" / n for n in ("bridge.py", "score.py", "verify.py"))]
    settings = dict(hashes={p.name: sha(p.read_bytes()) for p in files}, torch=str(torch.__version__),
                    arms=list(ARMS), folds=SEEDS, eps=EPS, train_seed=2300000,
                    shape=[L, P, S, H, T, G], table_cells_per_domain=2401 * 8,
                    hypothesis="Self strictly exceeds every control on final gain, post-start average and retention.",
                    scope="Train only; shared starts, non-independent, finite selector, no M2 decision",
                    decision="paired inner-mean delta; sorted pair means weighted by softmax; median central two; lower mean minus sample SE",
                    training_per_learned_arm=dict(mutations=L*G, proposals=G*2*L*P*H,
                        inner=G*2*L*P*(H*2*S*T+S*T)), fixed_training=0,
                    per_arm_per_fold=dict(proposals=L*P*H, inner=L*P*H*2*S*T,
                                          scoring=L*P*(H+1)*32*T, recheck=L*P*(H+1)*S*T))
    plan = out / "plan.json"
    lock = out / "selectors.json"
    report = out / "results.json"
    require(not report.exists(), "Existing result")
    if not plan.exists():
        save(plan, settings)
    require(load(plan) == settings, "Plan mismatch")
    digest = sha(plan.read_bytes())
    require((e.L, e.S, e.T, e.H) == (L, S, T, H), "Upstream budget drift")
    sym = table("sym")
    check(sym)
    propose = e.propose
    counts: Counter[int] = Counter()

    def counted(w: Tensor, p: Tensor, m: Tensor, noise: Tensor) -> Tensor:
        counts[len(p)] += 1
        require(len(p) == len(noise) == len(w) == len(m), "Batch mismatch")
        return propose(w, p, m, noise)

    if not lock.exists():
        with patch.object(e, "propose", counted):
            learned = evolve(sym)
        batch = 4 * L * P
        require(counts == Counter({2*L:G, batch:G*H, batch*2*S:G*H*T, batch*S:G*T}), "Training cost")
        save(lock, dict(plan=digest, counts=sorted(counts.items()), elapsed=time.monotonic()-start, **learned))
    learned = load(lock)
    require(learned["plan"] == digest, "Lock mismatch")
    print("Locked selectors", learned["elapsed"], flush=True)
    scores = table("causal")
    folds = []
    batch = len(ARMS)*L*P
    for i, seed in enumerate(SEEDS):
        counts.clear()
        with patch.object(e, "propose", counted):
            fold = measure(scores, learned, seed, bool(i))
        require(counts == Counter({batch:H, batch*2*S:H*T, batch*32:(H+1)*T, batch*S:(H+1)*T}), "Fold cost")
        folds.append(dict(counts=sorted(counts.items()), **fold))
        print("Measured fold", i, time.monotonic()-start, flush=True)
    summary = summarize(folds)
    supported = all(summary["self"][k] > summary[arm][k] for k in ("final", "average", "retained")
                    for arm in ARMS[1:])
    save(report, dict(plan=digest, selectors=sha(lock.read_bytes()), folds=folds, summary=summary,
                      supported=supported, elapsed=time.monotonic()-start))
    print(load(report)["summary"], supported)


if __name__ == "__main__":
    with torch.inference_mode():
        run(OUT)
