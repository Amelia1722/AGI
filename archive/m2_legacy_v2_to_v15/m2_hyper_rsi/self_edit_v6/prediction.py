"""Empirical edit prediction. Same 4 weights and operator for writing a writer and editing a solver policy."""

from pathlib import Path
import sys
import torch
from torch import Tensor
import experiment as e
from pilot import guard, generator
from bridge import load, save, sha
from verify import compare

ARMS = [
    "recursive",
    "fixed_search",
    "shuffled",
    "random",
    "predictor_only",
    "momentum",
    "unchanged",
]


def forecast(pop: Tensor, score: Tensor) -> Tensor:
    # Balanced additive first-order estimates, never trained on target tasks.
    codes = torch.nn.functional.one_hot(pop + 3, 7).float()
    avg = (codes * score[:, None, None]).sum(0) / codes.sum(0).clamp_min(1)
    return (avg - avg.mean(1, keepdim=True)) / score.std().clamp_min(1.0e-5)


def predict(p: Tensor, model: Tensor) -> Tensor:
    return model[torch.arange(4), p + 3].sum(-1)


def search(
    w: Tensor,
    parents: Tensor,
    land: Tensor,
    model: Tensor,
    seed: int,
    steps: int,
    self_mask: Tensor,
    shuffle: Tensor,
) -> tuple[Tensor, Tensor]:
    k = len(w)
    h = len(parents)
    rule = w.repeat_interleave(h, 0)
    p = parents.repeat(k, 1)
    m = p.float() * 0
    r = generator(seed)
    trace = [p.clone()]
    for _ in range(steps):
        n = e.noise(h, k, r)
        step = ((n[:, :, :4] * 3).long() - 1) * (1 + (n[:, :, 4:5] * 3).long())
        opts = (p[:, None] + step).clamp(-3, 3)
        diff = (opts - p[:, None]).float()
        pred = predict(opts, model) - predict(p, model)[:, None]
        pred = torch.where(shuffle.repeat_interleave(h)[:, None], pred.roll(1, 1), pred)
        x = torch.stack(
            [
                n[:, :, 5] * 2 - 1,
                (e.unit(diff) * e.unit(m)[:, None]).sum(-1),
                diff.norm(dim=-1) / 6,
                pred.tanh(),
            ],
            -1,
        )
        writer = torch.where(self_mask.repeat_interleave(h)[:, None], p, rule)
        pick = ((writer[:, None] * x).sum(-1) + 1.0e-5 * n[:, :, 5]).argmax(1)
        q = opts[torch.arange(len(p)), pick]
        gain = land[e.index(q)] - land[e.index(p)]
        m = e.update(m, p, q, gain)
        p = torch.where((gain > 1.0e-5)[:, None], q, p)
        trace.append(p.clone())
    return p, torch.stack(trace)


def apply_rules(
    w: Tensor,
    land: Tensor,
    model: Tensor,
    seed: int,
    h: int,
    shuffled: Tensor | None = None,
) -> Tensor:
    parents = torch.randint(-2, 3, (h, 4), generator=generator(seed))
    mask = torch.zeros(len(w), dtype=torch.bool)
    return search(
        w,
        parents,
        land,
        model,
        seed + 1,
        6,
        mask,
        mask if shuffled is None else shuffled,
    )[0].view(len(w), h, 4)


def landscape(
    scores: Tensor, seed: int, fit: slice, test: slice, n: int
) -> tuple[Tensor, Tensor, Tensor]:
    parts = [e.solve(scores, w, n, seed, fit, test) for w in e.grid().split(256)]
    return (
        torch.cat([x[0] for x in parts]),
        torch.cat([x[2] for x in parts]),
        torch.cat([x[3] for x in parts]),
    )


def fit(out: Path, scores: Tensor) -> None:
    allw = e.grid()
    a = landscape(scores, 1800000, slice(8), slice(8), 64)[0]
    b = landscape(scores, 1800100, slice(8), slice(8), 64)[0]
    model = forecast(allw, a)
    # Source counterfactual outcomes are memoized. Only selected trials return to the optimizer.
    children = apply_rules(allw, a, model, 1800200, 64)
    meta = b[e.index(children)].mean(1)
    subset = torch.randperm(len(allw), generator=generator(1800300))[:128]
    prior = forecast(allw[subset], meta[subset])
    base = torch.tensor([[1, 0, 0, 0]])
    policies = []
    traces = []
    for i in range(e.L):
        p, h = search(
            base.repeat(2, 1),
            base,
            meta,
            prior,
            1800400 + 100 * i,
            12,
            torch.tensor([True, False]),
            torch.tensor([False, False]),
        )
        policies.append(p)
        traces.append(h.tolist())
    save(
        out / "predict_lock.json",
        dict(
            weights=torch.stack(policies).tolist(),
            traces=traces,
            editor_model=model.tolist(),
            meta_model=prior.tolist(),
            code=sha(Path(__file__).read_bytes()),
            engine=sha(e.ROOT.read_bytes()),
            source=sha((out / "sym.json").read_bytes()),
            gpu=guard(),
        ),
    )


def evaluate(out: Path, scores: Tensor) -> None:
    data = load(out / "predict_lock.json")
    if data["code"] != sha(Path(__file__).read_bytes()) or data["engine"] != sha(
        e.ROOT.read_bytes()
    ):
        raise ValueError("lock")
    w = torch.tensor(data["weights"])
    rules = torch.cat(
        [
            w[:, 0],
            w[:, 1],
            w[:, 0],
            torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]]),
        ]
    )
    shuffled = torch.zeros(len(rules), dtype=torch.bool)
    shuffled[24:36] = True
    records = []
    examples = []
    for swap in (0, 1):
        fit, test = (slice(4, 8), slice(0, 4)) if swap else (slice(0, 4), slice(4, 8))
        seed = 1900000 + swap * 10000
        train = landscape(scores, seed, fit, fit, 64)[0]
        val = torch.stack(landscape(scores, seed + 1, fit, test, 128))
        for i in range(12):
            n = seed + 10 + 100 * i
            kids = apply_rules(
                rules, train, torch.tensor(data["editor_model"]), n, 32, shuffled
            )
            parents = torch.randint(-2, 3, (32, 4), generator=generator(n))
            kids = torch.cat([kids, parents[None]])
            result = val[:, e.index(kids)].mean(-1)
            records.append(
                torch.cat(
                    [
                        result[:, :36].view(3, 3, 12),
                        result[:, 36:, None].expand(-1, -1, 12),
                    ],
                    1,
                )
            )
            if i == 0:
                editors = kids[[0, 12, 24, 36, 37, 38, 39], 0]
                examples.append(
                    e.solve(scores, editors, 1, seed + 2, fit, test)[1][:, 0].tolist()
                )
    values = torch.stack(records)
    means = values.mean((0, 3))
    by_writer = values[:, 0].mean(0)
    contrasts = {
        name: compare(by_writer[0].tolist(), by_writer[i].tolist())
        for i, name in enumerate(ARMS)
        if i
    }
    print(w.tolist(), means.tolist(), guard())
    save(
        out / "prediction.json",
        dict(
            arms=ARMS,
            metrics=["auc", "final", "regression"],
            raw=values.tolist(),
            means=means.tolist(),
            examples=examples,
            contrasts=contrasts,
            lock=sha((out / "predict_lock.json").read_bytes()),
            gpu=guard(),
        ),
    )


def run(out: Path, stage: str) -> None:
    torch.cuda.set_per_process_memory_fraction(0.4)
    torch.set_num_threads(2)
    scores = e.table(out, "sym" if stage == "fit" else "causal").cuda()
    e.rng = lambda n: generator(n)
    with torch.device("cuda"):
        if stage == "fit":
            if (out / "predict_lock.json").exists():
                raise FileExistsError("locked")
            fit(out, scores)
        elif stage == "transfer":
            evaluate(out, scores)
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]), sys.argv[2])
