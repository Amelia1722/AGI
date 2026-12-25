"""Train-only descendant evaluation with matched primitive budgets and restart controls."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

import selector_cpu as s
from selector_cpu import e, require, load, save, sha, L, P, S, T, H, G, EPS

OUT = s.ROOT / "sandbox_outputs/m2_horizon_cpu_01"
TRAIN = ("h1", "h3", "h6", "fixed_search")
ARMS = TRAIN + ("previous", "memory_off", "random", "momentum")
PERIODS = (1, 3, 6, 6)
SEEDS = (4400000, 4400100)
BASE = 4300000


def segments(scores: Tensor, editors: Tensor, starts: Tensor, periods: tuple[int, ...],
             seed: int, fit: slice, test: slice) -> tuple[Tensor, Tensor]:
    """State axes: parent/mutant, arm, lineage, start, coordinates."""
    require(editors.shape[1:] == (len(periods), L, 4) and starts.shape == (P, 4), "Axes")
    w = editors.reshape(-1, 4)
    original = starts.repeat(len(w), 1)
    state = original.clone()
    memory = state.float() * 0
    period = torch.tensor(periods).view(1, -1, 1, 1).expand(len(editors), -1, L, P).reshape(-1, 1)
    require(bool((H % period == 0).all()), "Partial interval")
    proposal_rng = e.rng(seed + 2)
    points, states = [], []
    for t in range(H):
        reset = t % period == 0
        state = torch.where(reset, original, state)
        memory = torch.where(reset, 0., memory)
        q = e.propose(w.repeat_interleave(P, 0), state, memory, e.noise(P, len(w), proposal_rng))
        old, new = e.solve(scores, torch.cat((state, q)), S, seed + 10 + t, fit, fit)[0].chunk(2)
        gain = new - old
        memory = e.update(memory, state, q, gain)
        state = torch.where((gain > EPS)[:, None], q, state)
        # This score never enters the inner updates.
        value = e.solve(scores, state, S, seed + 30 + t, fit, test)[2]
        points.append(value.reshape(*editors.shape[:-1], P))
        states.append(state.reshape(*editors.shape[:-1], P, 4))
    curve = torch.stack(points)
    require(bool(curve.isfinite().all()), "Nonfinite scores")
    return curve, torch.stack(states)


def train(scores: Tensor) -> dict[str, Any]:
    base = torch.tensor([1, 0, 0, 0]).repeat(len(TRAIN), L, 1)
    p = base.clone()
    m = torch.zeros_like(p, dtype=torch.float)
    trace = []
    for i in range(G):
        seed = BASE + 100 * i
        fit, test = (slice(4), slice(4, 8)) if not i % 2 else (slice(4, 8), slice(4))
        w = p.clone()
        w[-1] = base[-1]
        q = e.propose(w.flatten(0, 1), p.flatten(0, 1), m.flatten(0, 1),
                      e.noise(L, len(TRAIN), e.rng(seed))).reshape_as(p)
        starts = torch.randint(-2, 3, (P, 4), generator=e.rng(seed + 1))
        curve, _ = segments(scores, torch.stack((p, q)), starts, PERIODS, seed, fit, test)
        if i == 0:
            require(bool((q == q[:1]).all()) and bool((curve[0] == curve[0, :, :1]).all()),
                    "First-generation pairing")
        diff = curve[:, 1] - curve[:, 0]
        gain = diff.mean((0, 3))
        m = e.update(m.flatten(0, 1), p.flatten(0, 1), q.flatten(0, 1), gain.flatten()).view_as(m)
        new = torch.where((gain > EPS).unsqueeze(-1), q, p)
        trace.append(dict(seed=seed, starts=starts.tolist(), parent=p.tolist(), mutation=q.tolist(),
                          gain=gain.tolist(), curve=curve.tolist(), updated=new.tolist()))
        p = new
        if (i + 1) % 4 == 0:
            print("generation", i + 1, flush=True)
    return dict(trace=trace, editors=p.tolist())


def measure(scores: Tensor, trained: dict[str, Any], seed: int, reverse: bool) -> dict[str, Any]:
    fit, test = (slice(4, 8), slice(4)) if reverse else (slice(4), slice(4, 8))
    p = torch.tensor(trained["editors"])
    previous = torch.tensor(trained["trace"][-1]["parent"][2])
    controls = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]]).unsqueeze(1).repeat(1, L, 1)
    rules = torch.cat((p, torch.stack((previous, p[2])), controls))
    mask = torch.ones(len(ARMS), L)
    mask[ARMS.index("memory_off")] = 0
    starts = torch.randint(-2, 3, (P, 4), generator=e.rng(seed))
    _, history = e.improve(scores, rules.flatten(0, 1), starts, seed+10, fit, mask.flatten())
    require(torch.equal(history[0], starts.repeat(len(ARMS)*L, 1)), "Starts")
    curve = torch.stack([e.solve(scores, x, 32, seed+50, fit, test)[2] for x in history])
    curve = curve.reshape(H+1, len(ARMS), L, P)
    require(bool(curve.isfinite().all()) and bool((curve[0] == curve[0, :1]).all()), "Score mismatch")
    return dict(seed=seed, reverse=reverse, starts=starts.tolist(), curve=curve.tolist(),
                history=history.view(H+1, len(ARMS), L, P, 4).tolist())


def summarize(folds: list[dict[str, Any]]) -> dict[str, Any]:
    scores = torch.tensor([f["curve"] for f in folds], dtype=torch.float64)
    delta = scores - scores[:, :1]
    result = {}
    for i, arm in enumerate(ARMS):
        x = delta[:, :, i]
        result[arm] = dict(final=float(x[:, -1].mean()), average=float(x[:, 1:].mean()),
                           retained=int((x.amin(1) >= -EPS).sum()), n=len(folds)*L*P,
                           fold_final=x[:, -1].mean((1, 2)).tolist(), curve=x.mean((0, 2, 3)).tolist())
    return result


def run(out: Path) -> None:
    torch.set_num_threads(2)
    start = monotonic()
    require((e.L, e.S, e.T, e.H) == (L, S, T, H), "Budget changed")
    files = [Path(__file__), Path(s.__file__), e.ROOT, e.ROOT.with_name("paired_cpu.py"),
             *(e.ROOT.parent.parent / "self_edit_v4" / f for f in ("bridge.py", "score.py", "verify.py"))]
    plan = dict(code={p.name: sha(p.read_bytes()) for p in files}, torch=str(torch.__version__),
                references=["arXiv:1907.06077", "arXiv:2103.10790", "arXiv:1901.01753", "PMLR v97 metz19a"],
                source="paired_01 Train only, finite search; no independent significance or phase verdict",
                base=BASE, seeds=list(SEEDS), arms=list(ARMS), periods=list(PERIODS),
                shape=[L,P,S,T,H,G], epsilon=EPS, training="mean of six fit-disjoint post-update scores",
                primary="h6 > h1 and h3 in terminal gain, average gain across checkpoints 1..6 and retention count",
                secondary="h6 > each remaining control in all three metrics",
                retention="No score below start by more than epsilon at any checkpoint; mean over four worlds and 32 draws.",
                training_per_arm=dict(mutations=G*L, proposals=G*2*L*P*H, inner=G*2*L*P*H*2*S*T,
                                      scoring=G*2*L*P*H*S*T),
                cost_per_arm_fold=dict(proposals=L*P*H, inner=L*P*H*2*S*T, scoring=L*P*(H+1)*32*T),
                table_cells_per_domain=2401*8)
    out.mkdir(exist_ok=True)
    planfile, lock, report = (out / f"{name}.json" for name in ("plan", "editors", "results"))
    require(not report.exists(), "Result already exists")
    if not planfile.exists():
        save(planfile, plan)
    require(load(planfile) == plan, "Plan mismatch")
    digest = sha(planfile.read_bytes())
    counts: Counter[int] = Counter()
    original = e.propose

    def counted(w: Tensor, p: Tensor, m: Tensor, noise: Tensor) -> Tensor:
        counts[len(p)] += 1
        require(len(p) == len(w) == len(m) == len(noise), "Batch mismatch")
        return original(w, p, m, noise)

    with patch.object(e, "propose", counted):
        if not lock.exists():
            data = train(s.table("sym"))
            n = len(TRAIN)*L
            batch = 2*n*P
            require(counts == Counter({n:G, batch:G*H, batch*2*S:G*H*T, batch*S:G*H*T}), "Train cost")
            save(lock, dict(plan=digest, counts=sorted(counts.items()), elapsed=monotonic()-start, **data))
        trained = load(lock)
        require(trained["plan"] == digest, "Lock mismatch")
        print("Locked", trained["elapsed"], flush=True)
        scores = s.table("causal")
        folds = []
        batch = len(ARMS)*L*P
        for i, seed in enumerate(SEEDS):
            counts.clear()
            fold = measure(scores, trained, seed, bool(i))
            require(counts == Counter({batch:H, batch*2*S:H*T, batch*32:(H+1)*T}), "Evaluation cost")
            folds.append(dict(counts=sorted(counts.items()), **fold))
            print("Fold", i, monotonic()-start, flush=True)
    summary = summarize(folds)
    def wins(names: tuple[str, ...]) -> bool:
        return all(summary["h6"][key] > summary[name][key]
                   for key in ("final", "average", "retained") for name in names)
    changed = [sum(a != b for a, b in zip(old, new, strict=True)) for old, new in
               zip(trained["trace"][-1]["parent"], trained["editors"], strict=True)]
    save(report, dict(plan=digest, lock=sha(lock.read_bytes()), elapsed=monotonic()-start,
                      folds=folds, summary=summary, changed=changed,
                      primary=wins(ARMS[:2]), secondary=wins(ARMS[3:])))
    for name, metrics in summary.items():
        print(name, metrics)
    print("Changed", changed, "predictions", wins(ARMS[:2]), wins(ARMS[3:]))


if __name__ == "__main__":
    with torch.inference_mode():
        run(OUT)
