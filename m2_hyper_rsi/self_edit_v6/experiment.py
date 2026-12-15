"""Train-only finite, shared update rule for M1 residuals and the rule itself."""

from __future__ import annotations
from pathlib import Path
import sys
from typing import Any
import torch
from torch import Tensor

sys.path.insert(0, "D:/AI/AGI/m2_hyper_rsi/self_edit_v4")
from bridge import load, save, sha, Train
from score import Judge
from verify import compare

L = 12
D = 4
B = 3
T = 8
H = 6
S = 8
ROOT = Path(__file__)
NAMES = [
    "recursive",
    "fixed_search",
    "random",
    "momentum",
    "memory_off",
    "initial_host",
]


def rng(n: int) -> torch.Generator:
    return torch.Generator().manual_seed(n)


def grid() -> Tensor:
    return torch.cartesian_prod(*[torch.arange(-B, B + 1)] * D)


def index(p: Tensor) -> Tensor:
    return ((p + B) * torch.tensor([343, 49, 7, 1])).sum(-1)


def residual(p: Tensor, x: Tensor) -> Tensor:
    a, b = x[0].t()[:, :2].t()
    basis = torch.stack([torch.ones_like(a), a, b, a * b])
    return ((p.float() @ basis) / 6.0).clamp(-0.5, 0.5)


def table(out: Path, d: str) -> Tensor:
    j = Judge(out, d, "cpu")
    z = residual(grid(), j.x)
    if d == "sym":
        p = (j.x[:, 0] * z.exp()).clamp(1e-4, 1.0) * j.labels[1]
        p = p.reshape(len(z), 8, -1, 3)
        p = p / p.sum(-1, keepdim=True)
        loss = -(j.labels[0].reshape(1, 8, -1, 3) * p.clamp_min(1e-4).log()).sum(-1)
        loss = loss.clamp_max(8).mean(-1)
    else:
        m, s = j.x[:, 0], j.x[:, 1]
        v = (s * z.exp()).clamp(0.05, 10.0).square()
        loss = (
            (
                0.5 * (2 * torch.pi * v).log()
                + ((m - j.labels[0]).square() + j.labels[1].clamp_min(0.05).square())
                / (2 * v)
            )
            .clamp_max(12.0)
            .reshape(len(z), 8, -1)
            .mean(-1)
        )
    scores = ((j.base - loss) * j.scale).clamp(-100, 100) - j.reference
    if scores[len(z) // 2].abs().max() > 0.001:
        raise ValueError("identity")
    return scores


def unit(x: Tensor) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)


def propose(w: Tensor, p: Tensor, m: Tensor, n: Tensor) -> Tensor:
    # n has shape [batch,12,6], common across competing arms
    step = (n[:, :, :4] * 3).long() - 1
    step = step * (1 + (n[:, :, 4:5] * 3).long())
    options = (p[:, None] + step).clamp(-B, B)
    diff = (options - p[:, None]).float()
    u = unit(diff)
    features = torch.stack(
        [
            n[:, :, 5] * 2 - 1,
            (u * unit(m)[:, None]).sum(-1),
            diff.norm(dim=-1) / 6,
            (u * unit(p.float())[:, None]).sum(-1),
        ],
        -1,
    )
    logits = (w[:, None].float() * features).sum(-1) + n[:, :, 5] * 1.0e-5
    return options[torch.arange(len(p)), logits.argmax(1)]


def update(m: Tensor, p: Tensor, q: Tensor, gain: Tensor) -> Tensor:
    return 0.7 * m + unit((q - p).float()) * gain.sign()[:, None]


def noise(count: int, batch: int, g: torch.Generator) -> Tensor:
    return torch.rand((count, 12, 6), generator=g).repeat(batch, 1, 1)


def solve(
    scores: Tensor, w: Tensor, n: int, seed: int, fit: slice, test: slice
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r = rng(seed)
    k = len(w)
    rule = w.repeat_interleave(n, 0)
    p = torch.zeros_like(rule)
    m = p.float()
    curve = []
    for _ in range(T):
        q = propose(rule, p, m, noise(n, k, r))
        gain = (scores[index(q), fit] - scores[index(p), fit]).mean(1)
        m = update(m, p, q, gain)
        p = torch.where((gain > 1.0e-4)[:, None], q, p)
        curve.append(scores[index(p), test].mean(1).view(k, n))
    final = scores[index(p), test].view(k, n, -1)
    return (
        torch.stack(curve).mean((0, 2)),
        p.view(k, n, D),
        final.mean((1, 2)),
        (final < -0.001).float().mean((1, 2)),
    )


def improve(
    scores: Tensor, w: Tensor, parents: Tensor, seed: int, fit: slice, mask: Tensor
) -> tuple[Tensor, Tensor]:
    # Every child is measured on identical inner draws as its own parent.
    r = rng(seed)
    k = len(w)
    p = parents.repeat(k, 1)
    m = p.float() * 0
    history = [p.clone()]
    for t in range(H):
        q = propose(
            w.repeat_interleave(len(parents), 0), p, m, noise(len(parents), k, r)
        )
        result = solve(scores, torch.cat([p, q]), S, seed + t + 1, fit, fit)[0]
        a, b = result.chunk(2)
        gain = b - a
        m = update(m, p, q, gain) * mask.repeat_interleave(len(parents))[:, None]
        p = torch.where((gain > 1.0e-4)[:, None], q, p)
        history.append(p.clone())
    return p, torch.stack(history)


def train(scores: Tensor) -> dict[str, Any]:
    # Shared starting policy chooses uniformly. Frozen writer and recursive writer
    # receive the same candidate pool and the same descendant evaluation budget.
    base = torch.tensor([[1, 0, 0, 0]]).repeat(L, 1)
    p = base.repeat(2, 1)
    m = p.float() * 0
    trace = []
    for t in range(12):
        seed = 1100000 + t * 1000
        r = rng(seed)
        w = torch.cat([p[:L], base])
        q = propose(w, p, m, noise(L, 2, r))
        candidates = torch.cat([p, q])
        parents = torch.randint(-2, 3, (4, D), generator=r)
        children, _ = improve(
            scores,
            candidates,
            parents,
            seed + 20,
            slice(8),
            torch.ones(len(candidates)),
        )
        value = (
            solve(scores, children, 16, seed + 60, slice(8), slice(8))[0]
            .view(len(candidates), -1)
            .mean(1)
        )
        gain = value[len(p) :] - value[: len(p)]
        m = update(m, p, q, gain)
        new = torch.where((gain > 1.0e-4)[:, None], q, p)
        trace.append(
            dict(
                w=w.tolist(),
                p=p.tolist(),
                q=q.tolist(),
                gain=gain.tolist(),
                new=new.tolist(),
            )
        )
        p = new
    return dict(trace=trace, writers=p.view(2, L, D).tolist())


def assess(scores: Tensor, w: Tensor, seed: int, reverse: bool) -> dict[str, Any]:
    fit, test = (slice(4, 8), slice(0, 4)) if reverse else (slice(0, 4), slice(4, 8))
    parents = torch.randint(-2, 3, (8, D), generator=rng(seed))
    rules = torch.cat([w[0], w[1], torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0]]), w[0]])
    mask = torch.ones(len(rules))
    mask[-L:] = 0
    kids, history = improve(scores, rules, parents, seed + 10, fit, mask)
    allkids = torch.cat([kids, parents])
    auc, p, final, reg = solve(scores, allkids, 32, seed + 90, fit, test)

    def pack(v: Tensor) -> Tensor:
        a, b, c, d, e, f = v.view(-1, len(parents)).mean(1).split([L, L, 1, 1, L, 1])
        return torch.stack([a, b, c.expand(L), d.expand(L), e, f.expand(L)])

    return dict(
        reverse=reverse,
        auc=pack(auc).tolist(),
        final=pack(final).tolist(),
        regression=pack(reg).tolist(),
        history=history.tolist(),
        example=p[0, 0].tolist(),
        constant=float(scores[index(torch.tensor([3, 0, 0, 0])), test].mean()),
    )


def run(out: Path, stage: str) -> None:
    torch.set_num_threads(2)
    lock = out / "lock.json"
    digest = sha(ROOT.read_bytes())
    if stage == "fit":
        if lock.exists():
            raise FileExistsError(lock)
        plan = dict(
            code=digest,
            sym=sha((out / "sym.json").read_bytes()),
            arms=NAMES,
            primary="causal Train8 seed 941. Paired mean child AUC both swaps. Require recursive > each control p<.01, no greater regression, final > constant +0.5. Shared environments; exploratory only.",
        )
        save(out / "plan.json", plan)
        result = train(table(out, "sym"))
        save(lock, dict(**result, plan=sha((out / "plan.json").read_bytes())))
    elif stage == "transfer":
        data = load(lock)
        if (
            data["plan"] != sha((out / "plan.json").read_bytes())
            or load(out / "plan.json")["code"] != digest
        ):
            raise ValueError("lock")
        path = out / "causal.json"
        t = Train("causal")
        if not path.exists():
            save(path, [t.call(i, 941, t.code) for i in range(8)])
        if any(a["seed"] != 941 for a in load(path)):
            raise ValueError("seed")
        scores = table(out, "causal")
        folds = [
            assess(scores, torch.tensor(data["writers"]), 1200000 + 100 * i, bool(i))
            for i in range(2)
        ]
        means = {
            k: torch.tensor([f[k] for f in folds]).mean(0)
            for k in ("auc", "final", "regression")
        }
        contrasts = {
            name: compare(means["auc"][0].tolist(), means["auc"][i].tolist())
            for i, name in enumerate(NAMES)
            if i
        }
        constant = sum(f["constant"] for f in folds) / 2
        summary = {k: v.mean(1).tolist() for k, v in means.items()}
        ok = (
            all(
                c["delta"] > 0 and c["paired_sign_flip_p"] < 0.01
                for c in contrasts.values()
            )
            and summary["regression"][0] <= min(summary["regression"])
            and summary["final"][0] > constant
        )
        print(summary, constant, ok)
        save(
            out / "transfer.json",
            dict(
                lock=sha(lock.read_bytes()),
                folds=folds,
                summary=summary,
                contrasts=contrasts,
                constant=constant,
                passed=ok,
            ),
        )
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]), sys.argv[2])
