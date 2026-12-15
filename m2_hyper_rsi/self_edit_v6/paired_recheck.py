"""Re-score fixed Train trajectories without any further selection."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from paired_cpu import ARMS, DRAWS, EPS, PARENTS, ROOT, e, load, require, save, sha

SOURCE = "b314f517e9713299474b26d69348d70c1814ff79cf234b8cbdd923fa18ee0305"


def recheck(scores: Tensor, fold: dict[str, Any]) -> dict[str, Tensor]:
    seed = fold["seed"]
    fit = slice(4, 8) if fold["reverse"] else slice(0, 4)
    history = torch.tensor(fold["history"])
    require(history.shape == (e.H + 1, len(ARMS), e.L, PARENTS, e.D), "Invalid history")
    history = history.flatten(1, 3)
    changed = (history[1:] != history[:-1]).any(-1)
    gains = []
    for i in range(e.H):
        before, after = e.solve(scores, torch.cat([history[i], history[i + 1]]),
                                e.S, seed + 11 + i, fit, fit)[0].chunk(2)
        gains.append(after - before)
    selected = torch.stack(gains)
    require(torch.equal(changed, selected > EPS), "Selection replay disagrees")
    fresh = torch.stack([e.solve(scores, state, DRAWS, seed + 90, fit, fit)[0] for state in history])
    test = torch.tensor([fold["results"]["inner_mean"][name]["raw"] for name in ARMS])
    result = {
        "selected": selected.view(e.H, len(ARMS), e.L, PARENTS),
        "fit": fresh.diff(dim=0).view(e.H, len(ARMS), e.L, PARENTS),
        "test": test.transpose(0, 1).diff(dim=0),
    }
    for delta in result.values():
        require(bool(delta.isfinite().all()) and not bool(delta.flatten(1)[~changed].any()),
                "Unchanged trajectory mismatch")
    return result


def run(out: Path) -> None:
    torch.set_num_threads(2)
    report = out / "paired.json"
    require(sha(report.read_bytes()) == SOURCE, "Wrong source")
    source = load(report)
    plan = load(out / "plan.json")
    for name, key in (("causal", "target"), ("writers", "writers"), ("plan", "plan")):
        require(sha((out / f"{name}.json").read_bytes()) == source[key], "Input changed")
    for name, digest in plan["hashes"].items():
        local = Path(__file__).with_name(name)
        path = local if local.exists() else local.parent.parent / "self_edit_v4" / name
        require(sha(path.read_bytes()) == digest, "Code changed")
    dest = out / "recheck.json"
    require(not dest.exists(), "Existing results")
    control = out / "recheck_plan.json"
    settings = dict(source=SOURCE, code=sha(Path(__file__).read_bytes()), eps=EPS,
                    selected_draws=e.S, new_draws=DRAWS, metric="inner_mean",
                    groups=["neither", "fit_only", "both", "test_only"],
                    question="Do selected improvements persist on fresh fit draws and other Train worlds?")
    if not control.exists():
        save(control, settings)
    require(load(control) == settings, "Recheck plan changed")
    scores = e.table(out, "causal")
    results = [recheck(scores, fold) for fold in source["folds"]]
    deltas = {key: torch.stack([r[key] for r in results]) for key in results[0]}
    summary = {}
    for i, name in enumerate(ARMS):
        picked = deltas["selected"][:, :, i] > EPS
        a = deltas["fit"][:, :, i] > EPS
        b = deltas["test"][:, :, i] > EPS
        counts = [int((picked & mask).sum()) for mask in (~a & ~b, a & ~b, a & b, ~a & b)]
        require(sum(counts) == int(picked.sum()) > 0, "Unclassified transitions")
        means = {k: float(x[:, :, i][picked].mean()) for k, x in deltas.items()}
        summary[name] = dict(n=sum(counts), counts=counts, means=means)
        print(name, sum(counts), counts, means, flush=True)
    last = load(out / "writers.json")["trained"]["trace"][-1]
    diffs = {}
    for metric in ("inner_mean", "final"):
        values = torch.tensor([[f["results"][metric][n]["raw"][-1] for n in ARMS[:2]]
                               for f in source["folds"]])
        diffs[metric] = (values[:, 0] - values[:, 1]).mean((0, 2)).tolist()
    lines = []
    for i in range(e.L):
        changed = last["new"][i] != last["p"][i]
        require(changed == (last["gain"][i] > EPS), "Writer mismatch")
        row = dict(lineage=i, changed=changed, sym_gain=last["gain"][i],
                   causal_delta={m: v[i] for m, v in diffs.items()})
        if changed:
            print(row)
        else:
            require(all(v[i] == 0 for v in diffs.values()), "Unchanged writer drift")
        lines.append(row)
    save(dest, dict(plan=sha(control.read_bytes()), summary=summary, writers=lines,
                    deltas={k: x.tolist() for k, x in deltas.items()}))


if __name__ == "__main__":
    with torch.inference_mode():
        run(ROOT / "sandbox_outputs/m2_cpu_paired_01")
