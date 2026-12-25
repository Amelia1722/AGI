"""Train-only, paired mechanism test of learned allocation of validation worlds."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

import selector_cpu as s
from selector_cpu import L, P, H, S, T, G, EPS, e, require, sha, save, load

OUT = s.ROOT / "sandbox_outputs/m2_active_cpu_01"
ARMS = ("learned", "previous", "external", "balanced", "uniform", "magnitude", "uncorrected", "full")
SEEDS = [3400000, 3400100]


def allocate(pilot: Tensor, genes: Tensor, arms: tuple[str, ...]) -> Tensor:
    x = pilot.abs()
    order = x.argsort(-1)
    ranked = genes.float().softmax(-1).unsqueeze(2).expand_as(x)
    weights = torch.zeros_like(x).scatter(-1, order, ranked)
    ties = (x.unsqueeze(-1) == x.unsqueeze(-2)).float()
    weights = (ties * weights.unsqueeze(-2)).sum(-1) / ties.sum(-1)
    for i, name in enumerate(arms):
        if name == "magnitude":
            total = x[i].sum(-1, keepdim=True)
            weights[i] = torch.where(total > 0, x[i] / torch.where(total > 0, total, 1.), .25)
        elif name in ("balanced", "full", "uniform"):
            weights[i] = .25
    prob = .125 + .5 * weights
    require(bool((prob >= .125).all()) and torch.allclose(prob.sum(-1), torch.ones_like(x[..., 0])),
            "Invalid sampling probabilities")
    return prob


def path(scores: Tensor, rules: Tensor, exclude: Tensor, seed: int,
         ledger: Counter[str]) -> tuple[Tensor, Tensor, Tensor]:
    """-1 means full-fit control. No excluded score enters search or memory."""
    n = len(rules)
    gen = e.rng(seed)
    w = rules.repeat_interleave(4, 0)
    p = torch.zeros_like(w)
    m = p.float()
    ids = exclude.reshape(-1, 1)
    mask = torch.arange(4).view(1, 4) != ids
    require(mask.shape == (4*n, 4) and scores.shape == (2401, 4), "Path shape")
    vals = []
    for _ in range(T):
        q = e.propose(w, p, m, e.noise(4, n, gen))
        delta = scores[e.index(q)] - scores[e.index(p)]
        gain = (delta * mask).sum(1) / mask.sum(1)
        m = e.update(m, p, q, gain)
        p = torch.where((gain > EPS)[:, None], q, p)
        observed = scores[e.index(p)]
        vals.append(torch.where(ids < 0, observed.mean(1, keepdim=True),
                                observed.gather(1, ids.clamp_min(0))).reshape(n, 4))
        ledger["world_reads"] += 3 * delta.numel()
        ledger["inner_proposals"] += len(q)
    ledger["draws"] += len(w)
    return torch.stack(vals).mean(0), p, m


def improve(scores: Tensor, genes: Tensor, arms: tuple[str, ...], seed: int,
            fit: slice) -> tuple[Tensor, Tensor]:
    a = len(arms)
    gen = e.rng(seed + 1)
    p = torch.randint(-2, 3, (P, 4), generator=e.rng(seed)).repeat(a * L, 1)
    m = p.float() * 0
    history, observations = [p], []
    ledger: Counter[str] = Counter()
    base = torch.arange(4).expand(a, L, P, 4).clone()
    if "full" in arms:
        base[arms.index("full")] = -1
    local = scores[:, fit]
    for t in range(H):
        q = s.momentum(p, m, e.noise(P, a * L, gen))
        ledger["proposals"] += len(q)
        rules = torch.cat((p, q))

        def paired(ids: Tensor, offset: int) -> Tensor:
            both = ids.flatten(0, 2).repeat(2, 1)
            y = path(local, rules, both, seed + offset + t, ledger)[0]
            old, new = y.chunk(2)
            return (new - old).reshape(a, L, P, 4)

        pilot = paired(base, 10)
        prob = allocate(pilot, genes, arms)
        u = torch.rand((1, 1, P, 4), generator=e.rng(seed + 60 + t))
        chosen = (u.unsqueeze(-1) >= prob.cumsum(-1).unsqueeze(-2)).sum(-1).clamp_max(3)
        for i, name in enumerate(arms):
            if name in ("balanced", "full"):
                chosen[i] = base[i]
        weight = .25 / prob.gather(-1, chosen.clamp_min(0))
        if "uncorrected" in arms:
            weight[arms.index("uncorrected")] = 1
        follow = paired(chosen, 20)
        gain = (pilot.sum(-1) + (follow * weight).sum(-1)).flatten() / S
        require(bool(gain.isfinite().all()), "Invalid estimated gain")
        observations.append(torch.stack((pilot, prob, chosen.float(), follow, weight), dim=-2))
        m = e.update(m, p, q, gain)
        p = torch.where((gain > EPS)[:, None], q, p)
        history.append(p)
    count = a * L * P * H
    require(ledger == Counter(proposals=count, draws=count*2*S, inner_proposals=count*2*S*T,
                              world_reads=count*2*S*T*12), "Acquisition budget")
    states = torch.stack(history).reshape(H+1, a, L, P, 4)
    require(bool((states[0] == states[0, 0, 0]).all()), "Unequal starts")
    return states, torch.stack(observations)


def check() -> None:
    scores = torch.randn((2401, 4), generator=e.rng(1))
    rules = e.grid()[::123]
    ids = torch.zeros((len(rules), 4), dtype=torch.long)
    a, p, m = path(scores, rules, ids, 2, Counter())
    scores[:, 0] += 5
    b, q, n = path(scores, rules, ids, 2, Counter())
    require(torch.equal(p, q) and torch.equal(m, n), "Excluded world affected policy")
    torch.testing.assert_close(b, a + 5)
    genes = torch.tensor([[[3, 0, 1, -2]]])
    zero = torch.zeros((1, 1, 1, 4))
    torch.testing.assert_close(allocate(zero, genes, ("learned",)), zero + .25)
    mixed = torch.tensor([[[[2., -2., 3., 4.]]]])
    probs = allocate(mixed, genes, ("learned",))
    require(bool((probs[..., 0] == probs[..., 1]).all()), "Rank ties")
    torch.testing.assert_close((probs * (.25 / probs) * mixed).sum(-1), mixed.mean(-1))


def run() -> None:
    torch.set_num_threads(2)
    start = monotonic()
    check()
    files = [Path(__file__), Path(s.__file__), e.ROOT, e.ROOT.with_name("paired_cpu.py"),
             *(e.ROOT.parent.parent / "self_edit_v4" / f for f in ("bridge.py", "score.py", "verify.py"))]
    plan = dict(hashes={f.name: sha(f.read_bytes()) for f in files}, arms=list(ARMS),
                shape=[L,P,H,S,T,G], seeds=SEEDS, train_seed=2300000, epsilon=EPS,
                scope="Used Train only. Shared parameters for acquisition and outer acceptance. No M2 verdict.",
                references=["10.1609/aaai.v32i1.11596", "PMLR v139 kossen21a", "arXiv:2007.01434"],
                primary="Learned strictly exceeds every control on final gain, mean gain and retention",
                secondary="Balanced strictly exceeds full on the same three metrics",
                metrics="Mean over both folds, 12 lineages and 8 starts. Hold initial mean within epsilon at every checkpoint.",
                cost_per_arm_fold=dict(proposals=L*P*H, draws=L*P*H*2*S, inner=L*P*H*2*S*T,
                                       world_reads=L*P*H*2*S*T*12, scoring=L*P*(H+1)*32*T,
                                       recheck=L*P*(H+1)*S*T),
                train_per_learned_arm=dict(mutations=L*G, proposals=2*G*L*P*H,
                                           inner=2*G*L*P*(H*2*S*T+S*T)), fixed_training=0)
    OUT.mkdir(exist_ok=True)
    planfile, lock, report = [OUT / f"{k}.json" for k in ("plan", "genes", "results")]
    require(not report.exists(), "Result exists")
    if not planfile.exists():
        save(planfile, plan)
    require(load(planfile) == plan, "Plan changed")
    digest = sha(planfile.read_bytes())
    sym = s.table("sym")
    s.check(sym)
    propose = e.propose
    counts: Counter[int] = Counter()

    def counted(w: Tensor, p: Tensor, m: Tensor, noise: Tensor) -> Tensor:
        counts[len(p)] += 1
        return propose(w, p, m, noise)

    with patch.object(e, "propose", counted), patch.object(s, "improve", improve), patch.object(s, "ARMS", ARMS):
        if not lock.exists():
            learned = s.evolve(sym)
            batch = 4*L*P
            expected = Counter({2*L:G, batch:G*H, batch*S:2*G*H*T+G*T})
            require(counts == expected, "Train counts")
            save(lock, dict(plan=digest, counts=sorted(counts.items()), elapsed=monotonic()-start, **learned))
        learned = load(lock)
        require(learned["plan"] == digest, "Training lock")
        print("Locked", learned["elapsed"], flush=True)
        current, other = torch.tensor(learned["genes"])
        previous = torch.tensor(learned["trace"][-1]["parent"][0])
        zero = torch.zeros_like(current)
        genes = torch.stack((current, previous, other, zero, zero, zero, current, zero))
        scores = s.table("causal")
        folds = []
        batch = len(ARMS)*L*P
        for i, seed in enumerate(SEEDS):
            counts.clear()
            fit, test = (slice(4, 8), slice(4)) if i else (slice(4), slice(4, 8))
            states, signals = improve(scores, genes, ARMS, seed, fit)
            curve = torch.stack([e.solve(scores, x.reshape(-1, 4), 32, seed+40, fit, test)[2]
                                 for x in states]).view(H+1, len(ARMS), L, P)
            fresh = torch.stack([s.draws(scores, x.reshape(-1, 4), seed+50, fit, fit).mean(-1)
                                 for x in states]).view_as(curve)
            require(torch.equal(curve[0], curve[0, :1].expand_as(curve[0]))
                    and bool(curve.isfinite().all() and fresh.isfinite().all()), "Scoring")
            require(counts == Counter({batch:H, batch*S:2*H*T+(H+1)*T, batch*32:(H+1)*T}), "Fold counts")
            folds.append(dict(seed=seed, counts=sorted(counts.items()), states=states.tolist(),
                              signals=signals.tolist(), curve=curve.tolist(), fresh=fresh.tolist(),
                              accepted=states.diff(dim=0).ne(0).any(-1).tolist()))
            print("Fold", i, monotonic()-start, flush=True)
        summary = s.summarize(folds)
    keys = ("final", "average", "retained")
    primary = all(summary["learned"][k] > summary[name][k] for k in keys for name in ARMS[1:])
    secondary = all(summary["balanced"][k] > summary["full"][k] for k in keys)
    changed = int((current != previous).any(-1).sum())
    save(report, dict(plan=digest, genes=sha(lock.read_bytes()), changed=changed, folds=folds,
                      summary=summary, primary=primary, secondary=secondary, elapsed=monotonic()-start))
    print(summary, primary, secondary, changed)


if __name__ == "__main__":
    with torch.inference_mode():
        run()
