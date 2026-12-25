from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from baseline import OUT, check
from hmodel import build
from arena import load
from experiment_train import gpu
from probe import batch, persist


def source(stage: str, arm: str) -> str:
    short = load(OUT / (stage + "_code.json"))["short"]
    return build(short, arm, load(OUT / "gate.json"), True)


if __name__ == "__main__":
    path = OUT / "routes.json"
    rows = load(path) if path.exists() else []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for stage in ["dev", "transfer"]:
            for arm in ["stale", "decay", "gate", "adaptive"]:
                if any(r["stage"] == stage and r["arm"] == arm for r in rows):
                    continue
                c = source(stage, arm)
                mb = gpu()
                check(mb <= 9216, "gpu")
                values = batch(ex, 974003, c, True)
                rows.extend(dict(stage=stage, arm=arm, gpu=mb, **r) for r in values)
                persist(path, rows)
                print(
                    stage,
                    arm,
                    [sum(col) for col in zip(*(r["counts"] for r in values))],
                    flush=True,
                )
