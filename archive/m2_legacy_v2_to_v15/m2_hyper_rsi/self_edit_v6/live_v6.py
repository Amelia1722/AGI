"""Re-run preselected first descendants as real sandbox code, no model APIs."""

from pathlib import Path
import sys
from statistics import mean
from prediction import ARMS
from bridge import Train, save, load, sha


def compile_policy(t: Train, p: list[int]) -> str:
    if t.d != "causal" or len(p) != 4 or any(type(v) is not int or abs(v) > 3 for v in p):
        raise ValueError("code")
    base = t.code.replace("def predict(", "def predict_base(")
    if base == t.code:
        raise ValueError("entry")
    return (
        base
        + f"""
def predict(model_state,eval_queries):
    import math
    a,b,c,d={p!r}
    return [(m,s*math.exp(max(-0.5,min(0.5,(a+b*m+c*s+d*m*s)/6.0)))) for m,s in predict_base(model_state,eval_queries)]
"""
    )


def run(out: Path) -> None:
    t = Train("causal")
    data = load(out / "prediction.json")
    if data["lock"] != sha((out / "predict_lock.json").read_bytes()):
        raise ValueError("lock")
    path = out / "live.json"
    rows = load(path) if path.exists() else []
    cache = {(r["idx"], r["code"]): r for r in rows}
    scores: dict[str, list[float]] = {k: [] for k in [*ARMS, "constant", "parent"]}
    for i in range(8):
        for arm, p in zip(
            scores, [*data["examples"][int(i < 4)], [3, 0, 0, 0], None], strict=True
        ):
            code = compile_policy(t, p) if p is not None else t.code
            key = i, sha(code.encode())
            if key not in cache:
                cache[key] = t.call(i, 953, code)
                rows.append(cache[key])
                save(path, rows)
            if cache[key]["seed"] != 953:
                raise ValueError("seed")
            scores[arm].append(cache[key]["score"])
        print(i, len(rows), flush=True)
    diff = {
        k: [x - y for x, y in zip(v, scores["parent"], strict=True)]
        for k, v in scores.items()
    }
    means = {k: mean(v) for k, v in diff.items()}
    print(means)
    save(
        out / "live_scores.json",
        dict(scores=scores, delta=diff, means=means, seed=953, unique=len(rows)),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
