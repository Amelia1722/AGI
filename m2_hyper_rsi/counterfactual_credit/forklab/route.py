from forks import OUT, check
from arena import load
from rules import compact
from interface import once
from probe import batch, persist
from experiment_train import gpu
from concurrent.futures import ProcessPoolExecutor


def code() -> str:
    s = load(OUT / "solvers.json")["online"]
    s = once(s, "    residual = [0.0]*4", "    log = [0]*10\n    residual = [0.0]*4")
    s = once(
        s,
        "                    expected, start_best = scores[action], traj_key[0]",
        """                    raw = scores.index(max(scores))
                    log[action] += 1
                    log[4+raw] += 1
                    log[8] += int(raw != action)
                    log[9] += int(step>1)
                    expected, start_best = scores[action], traj_key[0]""",
    )
    return compact(
        once(s, "    return best_x", '    raise ValueError("TRACE=" + str(log))')
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        mb = gpu()
        check(mb <= 9216, "gpu")
        rows = [dict(gpu=mb, **r) for r in batch(ex, 921013, code(), True)]
        persist(OUT / "route.json", rows)
        print([r["counts"] for r in rows])
