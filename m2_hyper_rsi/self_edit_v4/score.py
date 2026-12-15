from __future__ import annotations
import math
from pathlib import Path
import torch
from torch import Tensor
from bridge import Train, load, sha
from vm import execute, render, Program


class Judge:
    def __init__(self, out: Path, d: str, device: str):
        t = Train(d)
        self.d = d
        rows = load(out / (d + ".json"))
        if len(rows) != 8:
            raise ValueError("incomplete")
        inputs: list[list[float]] = []
        labels: list[list[float]] = []
        ceiling = []
        base = []
        for i, (r, w) in enumerate(zip(rows, t.worlds)):
            if (
                r["idx"] != i
                or r["code"] != sha(t.code.encode())
                or r["score"] != t.judge(w, r["pred"])["score"]
            ):
                raise ValueError("capture mismatch")
            key = "ce" if d == "sym" else "nll"
            ceiling.append(w[key + "_oracle"])
            base.append(w[key + "_trivial"])
            for y, tr in zip(r["pred"], w["ground_truth"]):
                if d == "sym":
                    for k in range(3):
                        p = y[k] if k < len(y) else 0.0
                        inputs.append(
                            [p, max(y), min(y), p - max(y), p * p, 1 - p, 0.0, 1.0]
                        )
                        labels.append(
                            [tr["p_star"][k] if k < len(y) else 0.0, float(k < len(y))]
                        )
                else:
                    m, s = y
                    inputs.append([m, s, abs(m), m * s, s * s, 1 - s, 0.0, 1.0])
                    labels.append([tr["mu_true"], tr["sigma_true"]])
        self.x = torch.tensor(inputs, device=device).T[None].contiguous()
        self.labels = torch.tensor(labels, device=device).T
        self.base = torch.tensor(base, device=device)
        self.scale = 100 / (self.base - torch.tensor(ceiling, device=device)).clamp_min(
            1e-6
        )
        self.reference = torch.tensor([r["score"] for r in rows], device=device)

    def score(self, g: Tensor) -> Tensor:
        out = execute(g, self.x)
        if self.d == "sym":
            p = (self.x[:, 0] * torch.exp(out)).clamp(1e-4, 1.0) * self.labels[1]
            p = p.reshape(len(g), 8, -1, 3)
            p = p / p.sum(-1, keepdim=True)
            loss = (
                -(self.labels[0].reshape(1, 8, -1, 3) * p.clamp_min(1e-4).log())
                .sum(-1)
                .clamp_max(8)
                .mean(-1)
            )
        else:
            m, s = self.x[:, 0], self.x[:, 1]
            # Synthesized input-dependent uncertainty correction.
            scale = (s * torch.exp(out)).clamp(0.05, 10.0)
            loss = (
                (
                    0.5 * (2 * math.pi * scale.square()).log()
                    + (
                        (m - self.labels[0]).square()
                        + self.labels[1].clamp_min(0.05).square()
                    )
                    / (2 * scale.square())
                )
                .clamp_max(12.0)
                .reshape(len(g), 8, -1)
                .mean(-1)
            )
        return ((self.base - loss) * self.scale).clamp(-100.0, 100.0)


def compile_solver(t: Train, g: Program) -> str:
    old = t.code.replace("def predict(", "def before_graph(")
    if old == t.code:
        raise ValueError("missing entry")
    prefix = (
        old
        + "\n\n"
        + render(g)
        + "\ndef predict(model_state,eval_queries):\n    import math\n    data=before_graph(model_state,eval_queries)\n"
    )
    if t.d == "sym":
        return (
            prefix
            + "    return [[p*math.exp(graph_value(p,max(y),min(y),p-max(y),p*p,1-p,0.,1.)) for p in y] for y in data]\n"
        )
    return (
        prefix
        + "    return [(m,s*math.exp(graph_value(m,s,abs(m),m*s,s*s,1-s,0.,1.))) for m,s in data]\n"
    )
