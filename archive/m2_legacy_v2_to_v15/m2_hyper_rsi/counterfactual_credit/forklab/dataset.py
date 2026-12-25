from forks import OUT, HERE, collect
from runner import sha
from trial_m1 import freeze

FIT = [
    918011,
    918023,
    918037,
    918041,
    918053,
    918061,
    918071,
    918083,
    918097,
    918101,
    918113,
    918127,
]
CHECK = [919013, 919027, 919039, 919043, 919057, 919061]
TEST = [920011, 920023, 920037, 920041, 920053, 920067]
OFFSETS = [0, 32, 64, 128, 256, 512]
if __name__ == "__main__":
    freeze(
        OUT,
        "design",
        dict(
            fit=FIT,
            check=CHECK,
            test=TEST,
            offsets=OFFSETS,
            sources={k: sha(HERE / k) for k in ["forks.py", "dataset.py"]},
            rule="Train step2, validate original parent. Replay initial repair prefix. Action rank*2+tenure for 8 moves then 00 for 24. Fit ridge lambda 8 to fractional reduction in trajectory best violation at 8 and 32, features before action only. No task IDs. Primary 32-step prediction with online residual update vs frozen 32, frozen 8, fixed mean-best 32, cycle, F3, first other seed. Full solver, 5s per task, require >1 mean, min task >= -1, at least 5/6 seed wins and feasibility no lower versus each. No promotion beyond Train.",
        ),
    )
    collect("transfer", FIT, OFFSETS, "fit")
