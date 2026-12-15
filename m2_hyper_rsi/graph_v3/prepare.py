from pathlib import Path
import sys

sys.path.insert(0, "D:/AI/AGI/m2_hyper_rsi/graph_v2")
from arena import Arena, save, load, digest
from promotion import opportunity
from typing import Any


def prepare(root: Path, previous: Path, out: Path) -> None:
    a = Arena(root, "symbolic")
    prev = load(previous)
    cache = {(r["task"], r["idx"], r["seed"]): r for r in prev}
    p = out / "bank.json"
    fresh = 0
    if p.exists():
        for r in load(p):
            cache[r["task"], r["idx"], r["seed"]] = r
    rows: list[dict[str, Any]] = []
    for t in range(8):
        s = 113 if t < 4 else 137
        for i in range(7):
            r = cache.get((t, i, s))
            if r is None:
                r = a.run(t, i, s)
                fresh += 1
            if r["code_hash"] != digest(a.pool[i].encode()):
                raise ValueError("hash")
            rows.append(r)
    save(p, rows)
    bank = tuple(
        tuple(float(r["score"]) for r in rows if r["task"] == t) for t in range(8)
    )
    bound = opportunity(bank)
    print(fresh, bound, bank)
    save(
        out / "bound.json",
        dict(previous_sha256=digest(previous.read_bytes()), diagnostic=bound, root=6),
    )


if __name__ == "__main__":
    prepare(Path("D:/AI/AGI"), Path(sys.argv[1]), Path(sys.argv[2]))
