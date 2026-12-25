"""Unmodified-parent anchor and code equality controls, collected after editor freeze."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from runner import ROOT
from arena import load, Arena, checked, digest
from probe import batch, persist
from experiment_train import gpu


def anchors(out: Path) -> None:
    settings = load(out / "plan.json")
    choice = load(out / "selection.json")
    code = (
        checked(ROOT / "sandbox_outputs/r3e_multigen/retry1/step2.py", "2bc3d286e809")
        .decode()
        .replace("\r\n", "\n")
    )
    if digest(code.encode()) != settings["alt"]:
        raise ValueError("anchor")
    path = out / "anchors.json"
    rows = load(path) if path.exists() else []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for source, base in enumerate((Arena(ROOT, "azr").pool[-1], code)):
            for seed in settings["valid"][source]:
                if any(r["seed"] == seed for r in rows):
                    continue
                mb = gpu()
                rows.extend(dict(gpu=mb, **r) for r in batch(ex, seed, base))
                persist(path, rows)
                print(source, seed, len(rows), flush=True)
    if not choice["names"]:
        raise ValueError("empty")


if __name__ == "__main__":
    anchors(Path(sys.argv[1]))
