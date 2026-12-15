"""Post-hoc Train replication at the original per-transition sample count."""
from pathlib import Path

import torch

from paired_cpu import ARMS, EPS, ROOT, e, load, require, save, sha
from paired_recheck import SOURCE


def run(out: Path) -> None:
    torch.set_num_threads(2)
    report, replay = out / "paired.json", out / "recheck.json"
    require(sha(report.read_bytes()) == SOURCE and sha(replay.read_bytes()) ==
            "54604b3606203b052516d8328db88744c74696b9c5948f15b0077eda2eb915f1", "Source")
    source = load(report)
    require(source["target"] == sha((out / "causal.json").read_bytes()), "Train capture")
    require(source["plan"] == sha((out / "plan.json").read_bytes()), "Plan")
    for name, digest in load(out / "plan.json")["hashes"].items():
        local = Path(__file__).with_name(name)
        original = local if local.exists() else local.parent.parent / "self_edit_v4" / name
        require(sha(original.read_bytes()) == digest, "Source changed")
    plan = dict(code=sha(Path(__file__).read_bytes()), source=SOURCE, replay=sha(replay.read_bytes()),
                offsets=[500, 501, 502, 503], draws=8, epsilon=EPS,
                weights="pool selected transitions across both folds by offset",
                hypothesis="exploratory: recursive fit mean below half of selected mean at every offset")
    dest = out / "draws.json"
    control = out / "draws_plan.json"
    require(not dest.exists(), "Report exists")
    if not control.exists():
        save(control, plan)
    require(plan == load(control) and e.S == plan["draws"], "Settings changed")
    scores = e.table(out, "causal")
    selected = torch.tensor(load(replay)["deltas"]["selected"])
    folds = []
    for i, f in enumerate(source["folds"]):
        fit = slice(4, 8) if f["reverse"] else slice(0, 4)
        history = torch.tensor(f["history"])
        require(torch.equal(history.diff(dim=0).ne(0).any(-1), selected[i] > EPS), "Selection changed")
        draws = []
        for offset in plan["offsets"]:
            series = torch.stack([e.solve(scores, state.flatten(0, 2), e.S, f["seed"] + offset,
                                          fit, fit)[0] for state in history])
            draws.append(series.diff(dim=0).reshape_as(selected[i]))
        folds.append(torch.stack(draws))
    deltas = torch.stack(folds, dim=1)
    require(bool(deltas.isfinite().all()) and not bool(deltas[:, selected <= EPS].any()), "Invalid control")
    summary = {}
    for i, name in enumerate(ARMS):
        mask = selected[:, :, i] > EPS
        values = deltas[:, :, :, i][:, mask]
        baseline = float(selected[:, :, i][mask].mean())
        positives = values > EPS
        means = values.mean(1)
        summary[name] = dict(n=int(mask.sum()), selected=baseline, means=means.tolist(),
                             positive=positives.sum(1).tolist(), majority=int((positives.sum(0) >= 3).sum()),
                             below_half=bool((means < baseline / 2).all()))
        print(name, summary[name])
    save(dest, dict(plan=sha(control.read_bytes()), summary=summary, deltas=deltas.tolist()))


if __name__ == "__main__":
    with torch.inference_mode():
        run(ROOT / "sandbox_outputs/m2_cpu_paired_01")
