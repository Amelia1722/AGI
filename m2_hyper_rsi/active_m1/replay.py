from policy import *


def replay(i: int) -> int:
    m = load("model")
    p = load(f"pair_{i}")
    name = f"live_{i}"

    def start(z: list[float]) -> tuple[int, int]:
        return horizon(m, z), int(value(m["passive"], z) > 0)

    r = solve(task(i), i, start, lambda h, l, t: decide(m, h, l, t))
    ref = trace(p, m, horizon(m, r["z"]) if r["sig"] else 0)
    assert r["sig"] == p["l"]["sig"] and r["h"] == ref["h"]
    assert ref["ok"] == r["v"]["feasible"], (i, r["moves"], ref)
    if r["h"]:
        if r["done"]:
            assert (
                r["left"] == p["l"]["path"][: r["h"]]
                and r["path"] == p["r"]["path"][: r["h"]]
            ), i
        if r["when"] >= 0:
            assert r["x"] == p["lr"[r["a"]]]["x"]
    else:
        assert r["x"] == p["lr"[r["a"]]]["x"]
    save(name, r)
    return i


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(
            len(
                list(
                    pool.map(
                        replay,
                        [
                            i
                            for i in SAME + SHIFT
                            if not (ROOT / f"live_{i}.json").exists()
                        ],
                    )
                )
            )
        )
