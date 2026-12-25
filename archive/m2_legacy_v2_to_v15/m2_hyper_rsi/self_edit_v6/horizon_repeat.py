"""Frozen-editor sensitivity to starts and random streams, on the same two Train folds."""
from collections import Counter
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

import horizon_cpu as h
from horizon_cpu import OUT, ARMS, H, L, P, S, T, EPS, e, load, save, sha, require


def flips(trace: list[dict[str, Any]]) -> dict[str, int]:
    first = trace[0]
    for key in ("parent", "mutation"):
        require(all(row == first[key][0] for row in first[key]), "Initial proposals differ")
    accept = torch.tensor(first["gain"]) > EPS
    curves = torch.tensor([r["curve"] for r in trace])
    diff = curves[:, :, 1, 2] - curves[:, :, 0, 2]
    early = diff[:, 0].mean(-1) > EPS
    later = torch.tensor([r["gain"][2] for r in trace]) > EPS
    require(torch.equal(later, diff.mean((1, 3)) > EPS), "Decision mismatch")
    return dict(first_h1_h6=int((accept[0] != accept[2]).sum()),
                first_h3_h6=int((accept[1] != accept[2]).sum()), first_n=L,
                early_only=int((early & ~later).sum()), later_only=int((~early & later).sum()),
                all_n=early.numel())


def run() -> None:
    start = monotonic()
    torch.set_num_threads(2)
    original = OUT / "results.json"
    require(sha(original.read_bytes()) == "095e37e33a3472deea4cb19c052cc748a4187fc1283dfb6eb7ac3c878ac39f12",
            "Original changed")
    result = load(original)
    for key, name in (("plan", "plan"), ("lock", "editors")):
        require(sha((OUT / f"{name}.json").read_bytes()) == result[key], "Original chain")
    for name, digest in load(OUT / "plan.json")["code"].items():
        p = Path(__file__).with_name(name)
        if not p.exists():
            p = e.ROOT.parent.parent / "self_edit_v4" / name
        require(sha(p.read_bytes()) == digest, "Code drift")
    trained = load(OUT / "editors.json")
    seeds = [[4500000+i*1000, 4500100+i*1000] for i in range(4)]
    plan = dict(original=sha(original.read_bytes()), code=sha(Path(__file__).read_bytes()),
                seeds=seeds, scope="Exploratory, same Train worlds and editors; exclude original",
                prediction="h3 strictly beats both h1 and h6 in all three metrics in at least three of four pairs")
    path, dest = OUT / "repeat_plan.json", OUT / "repeat.json"
    require(not dest.exists(), "Already measured")
    if not path.exists():
        save(path, plan)
    require(load(path) == plan, "Plan changed")
    digest = sha(path.read_bytes())
    scores = h.s.table("causal")
    propose = e.propose
    batch = len(ARMS)*L*P
    counts: Counter[int] = Counter()

    def counted(w: Tensor, p: Tensor, m: Tensor, noise: Tensor) -> Tensor:
        counts[len(p)] += 1
        require(len(p) == len(w) == len(m) == len(noise), "Batch mismatch")
        return propose(w, p, m, noise)

    rows = []
    with patch.object(e, "propose", counted):
        for index, pair in enumerate(seeds):
            checkpoint = OUT / f"repeat_pair_{index}.json"
            if not checkpoint.exists():
                folds = []
                for i, seed in enumerate(pair):
                    counts.clear()
                    fold = h.measure(scores, trained, seed, bool(i))
                    require(counts == Counter({batch:H, batch*2*S:H*T, batch*32:(H+1)*T}), "Budget drift")
                    folds.append(dict(counts=sorted(counts.items()), **fold))
                save(checkpoint, dict(plan=digest, folds=folds))
            data = load(checkpoint)
            require(data["plan"] == digest and [f["seed"] for f in data["folds"]] == pair, "Checkpoint")
            summary = h.summarize(data["folds"])
            win = all(summary["h3"][k] > summary[control][k] for control in ("h1", "h6")
                      for k in ("final", "average", "retained"))
            rows.append(dict(checkpoint=sha(checkpoint.read_bytes()), summary=summary, win=win))
            print(index, win, [round(summary[a]["final"], 4) for a in ARMS], monotonic()-start, flush=True)
    wins = sum(r["win"] for r in rows)
    diagnosis = flips(trained["trace"])
    save(dest, dict(plan=digest, rows=rows, wins=wins, supported=wins >= 3, flips=diagnosis,
                    elapsed=monotonic()-start))
    print(diagnosis)


if __name__ == "__main__":
    with torch.inference_mode():
        run()
