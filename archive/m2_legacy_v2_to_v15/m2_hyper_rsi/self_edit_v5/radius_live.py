from pathlib import Path
from statistics import mean
import sys
import torch
from trial import hosts, offspring, evaluate
from pilot import DEV
from bridge import load, save, sha, Train
from radius import Radius
from paired_live import constant
from score import compile_solver
from vm import Program


def compiled(t: Train, g: Program, radius: float) -> str:
    code = compile_solver(t, g)
    if code.count("    return v12\n") != 1:
        raise ValueError("graph")
    return code.replace(
        "    return v12\n", f"    return max(-{radius},min({radius},v12))\n"
    )


def run(out: Path) -> None:
    torch.cuda.set_per_process_memory_fraction(0.49)
    frozen = load(out / "radii.json")
    if frozen["lock"] != sha((out / "lock.json").read_bytes()):
        raise ValueError("lock")
    radius = float(frozen["records"][0]["radius"])
    j = Radius(out, "causal", DEV)
    j.radii = torch.tensor([radius], device=DEV)
    w = torch.tensor(load(out / "lock.json")["rows"][0]["programs"], device=DEV)
    kids, _ = offspring(w, *hosts(16, 980000))
    t = Train("causal")
    path = out / "radius_live.json"
    rows = load(path) if path.exists() else []
    cache = {(r["idx"], r["code"]): r for r in rows}
    scores: dict[str, list[float]] = {
        k: [] for k in ("parent", "self_child", "random", "constant")
    }
    for rev in (True, False):
        _, g, _, _ = evaluate(j, kids, 980001 + int(rev), 8, rev)
        for idx in range(4) if rev else range(4, 8):
            for name, program in zip(
                scores,
                [None, g[4, 0, 0].tolist(), g[0, 0, 0].tolist(), constant(True)],
                strict=True,
            ):
                code = t.code if program is None else compiled(t, program, radius)
                key = (idx, sha(code.encode()))
                if key not in cache:
                    cache[key] = t.call(idx, 929, code)
                    rows.append(cache[key])
                    save(path, rows)
                if cache[key]["seed"] != 929:
                    raise ValueError("seed")
                scores[name].append(cache[key]["score"])
    deltas = {
        n: [a - b for a, b in zip(v, scores["parent"], strict=True)]
        for n, v in scores.items()
    }
    print({n: (mean(v), min(v)) for n, v in deltas.items()})
    save(
        out / "radius_scores.json",
        dict(
            scores=scores,
            deltas=deltas,
            means={n: mean(v) for n, v in deltas.items()},
            seed=929,
            radius=radius,
        ),
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]))
