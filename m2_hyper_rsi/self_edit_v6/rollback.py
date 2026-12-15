"""Post hoc rollback test. Freeze source snapshots and evaluate common target starts."""

import sys
from pathlib import Path
import torch
import experiment as e
from prediction import landscape, apply_rules
from bridge import load, save, sha
from pilot import generator, guard
from verify import compare


def run(out: Path) -> None:
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.4)
    lock = load(out / "predict_lock.json")
    if load(out / "prediction.json")["lock"] != sha(
        (out / "predict_lock.json").read_bytes()
    ):
        raise ValueError("lock")
    s = e.table(out, "causal").cuda()
    e.rng = lambda n: generator(n)
    with torch.device("cuda"):
        path = torch.tensor(lock["traces"]).permute(1, 2, 0, 3)
        model = torch.tensor(lock["editor_model"])
        results = []
        for i in range(2):
            a, b = (slice(4), slice(4, 8)) if not i else (slice(4, 8), slice(4))
            n = 2100000 + i * 1000
            train = landscape(s, n, a, a, 64)[0]
            valid = landscape(s, n + 1, a, b, 128)[0]
            for j in range(8):
                kids = apply_rules(
                    path.reshape(-1, 4), train, model, n + 10 + j * 10, 64
                )
                results.append(valid[e.index(kids)].mean(1).view(13, 2, 12))
        val = torch.stack(results).mean(0)
        means = val.mean(-1).tolist()
        changes = (path[1:] != path[:-1]).any(-1).sum((0, 2)).tolist()
        c = compare(val[-1, 0].tolist(), val[0, 0].tolist())
        f = compare(val[-1, 0].tolist(), val[-1, 1].tolist())
        print(means, changes, c["paired_sign_flip_p"], f["paired_sign_flip_p"])
        save(
            out / "rollback.json",
            dict(
                order=["recursive", "fixed_search"],
                means=means,
                changes=changes,
                against_initial=c,
                against_fixed=f,
                by_lineage=val.tolist(),
                gpu=guard(),
            ),
        )


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]))
