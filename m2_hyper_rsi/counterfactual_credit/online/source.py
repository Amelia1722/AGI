from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forge"))
from runner import sha
from arena import load
from interface import once
from probe import batch, persist
from experiment_train import gpu

OUT = HERE.parent / "online_data"
SOURCE = HERE.parent / "dueldata" / "protocol.json"
Row = dict[str, Any]


def base(parent: str) -> str:
    return str(load(SOURCE)[parent]["f3"])


def diagnostic(parent: str) -> str:
    code = base(parent)
    code = once(code, "    def run_tabu(", "    obs = [0]*10\n    def run_tabu(")
    code = once(
        code,
        "        credit, uses =",
        "        obs[int(repair)] += 1\n        credit, uses =",
    )
    code = once(
        code,
        "                credit[mode] -= bdv",
        """                obs[2+int(fast_neq)] += 1
                obs[4+mode] += 1
                obs[6+int(fast_neq)] += int(bdv != 0)
                obs[8+int(fast_neq)] += int(bdv < 0)
                credit[mode] -= bdv""",
    )
    return once(code, "    return best_x", '    raise ValueError("TRACE=" + str(obs))')


def trace(name: str, code: str, seed: int) -> None:
    with ProcessPoolExecutor(max_workers=4) as ex:
        mb = gpu()
        rows = batch(ex, seed, code, True)
        print(name, [r["counts"] for r in rows], flush=True)
        persist(OUT / (name + ".json"), [dict(gpu=mb, **r) for r in rows])


if __name__ == "__main__":
    print(sha(SOURCE), flush=True)
    for k in ["transfer", "training"]:
        trace("probe_" + k, diagnostic(k), 873701)
