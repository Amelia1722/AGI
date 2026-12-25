from __future__ import annotations
import numpy as np
from baseline import OLD, features, predict, gains, train, check
from arena import load
from runner import sha
from interface import once
from rules import compact
from probe import ROOT
from forks import Row

STEP = ROOT / "sandbox_outputs/r3e_multigen/retry1/step1.py"


def choose(scores: list[float]) -> int:
    return max(range(4), key=lambda a: scores[a])


def learn() -> Row:
    rows = load(OLD / "fit.json")
    learner = load(OLD / "learner.json")
    check(sha(OLD / "fit.json") == learner["fit"], "fit identity")
    samples = []
    for seed in sorted({r["seed"] for r in rows}):
        rest = [r for r in rows if r["seed"] != seed]
        a, b = train(rest, 8), train(rest, 32)
        for r in rows:
            v = r["counts"]
            if r["seed"] != seed or len(v) != 24 or not v[1]:
                continue
            p, q = choose(predict(a, v)), choose(predict(b, v))
            benefits = gains(v, 32)
            samples.append(
                dict(
                    seed=seed,
                    task=r["task"],
                    offset=r["offset"],
                    x=features(v),
                    short=p,
                    long=q,
                    delta=benefits[q] - benefits[p],
                )
            )
    x = np.array([s["x"] for s in samples])
    y = np.array([s["delta"] for s in samples])
    sd = x.std(0).clip(min=0.001)
    z = (x - x.mean(0)) / sd
    w = np.linalg.solve(z.T @ z + 8 * np.eye(6), z.T @ (y - y.mean())) / sd
    return dict(
        coef=w.tolist(), intercept=float(y.mean() - x.mean(0) @ w), samples=samples
    )


def native() -> str:
    check(
        sha(STEP) == "6a6edeab53b0b543761550c6bb402914deb6801ad465d2eaac583f15af920dc9",
        "step1",
    )
    return STEP.read_text(encoding="utf8")


def transplant(short: str) -> str:
    c = native()
    c = once(
        c,
        "    def run_tabu(",
        short[short.index("    weights, bias =") : short.index("    def run_tabu(")]
        + "    def run_tabu(",
    )
    c = once(
        c,
        "        stag = fs = ifs = step = 0",
        "        stag = fs = ifs = step = 0\n        action, expected, start_best = 0, 0., 0.\n        credit, uses = [0.0,0.0], [1,1]",
    )
    logic = short[
        short.index("            mode = duration =") : short.index(
            "            if repair:\n                if cur_viol <= 1e-9 or stag"
        )
    ]
    c = once(
        c,
        "            step += 1\n            if repair:",
        "            step += 1\n" + logic + "            if repair:",
    )
    c = once(
        c,
        "(dw[v], dv[v], rng.random()) if best_viol",
        "((dv[v], dw[v], rng.random()) if mode == 0 else (dw[v]+rng.random()*0.75, dv[v], rng.random())) if best_viol",
    )
    c = once(
        c,
        "            _, bi, bv, bdc, bdv = chosen; ov = x[bi]; apply_move",
        "            _, bi, bv, bdc, bdv = chosen\n            if repair: credit[mode] -= bdv; uses[mode] += 1\n            ov = x[bi]; apply_move",
    )
    return once(
        c,
        "max(3, int(0.6 * min(cur_viol, 50))) + rng.randint(1, 9) if repair",
        "(1 + rng.randrange(1 + int(min(cur_viol, 12))) if duration == 0 else max(2, int(len(scan)**0.5)) + rng.randint(0, 3)) if repair",
    )


def build(short: str, arm: str, gate: Row, trace: bool = False) -> str:
    long = load(OLD / "learner.json")["long"]
    use_gate = arm in ("gate", "adaptive")
    online = arm in ("adaptive", "decay", "stale")
    header = f"""    long_w, long_b = {long["weights"]}, {long["bias"]}
    gate_w, gate_b = {gate["coef"]}, {gate["intercept"]}
    residual = [[0.]*4 for _ in range(2)]
    counts = [0]*9"""
    c = once(short, "    residual = [0.0]*4", header)
    c = once(
        c,
        "        action, expected, start_best = 0, 0., 0.",
        "        action, expected, start_best, horizon = 0, 0., 0., 0",
    )
    block = c[
        c.index("                if (step-1)%32 == 0:") : c.index(
            "                    v, b, total ="
        )
    ]
    update = """                if step > 1 and (step-1)%32 == (0 if horizon else 8):
                    error = (start_best-traj_key[0])/(1+start_best)-expected
                    residual[horizon][action] = 0.75*residual[horizon][action]+0.25*min(0.1,max(-0.1,error))
                if (step-1)%32 == 0:
"""
    if arm in ("adaptive", "decay"):
        update += """                    for bank in residual:
                        for j in range(4):
                            if step == 1 or bank is not residual[horizon] or j != action: bank[j] *= 0.75
"""
    c = once(c, block, update)
    a = c.index("                    scores = [bias")
    b = c.index("                    expected, start_best", a)
    mode = "int(gate_b + sum(x*y for x,y in zip(f,gate_w)) > 0)" if use_gate else "0"
    pick = (
        "max(range(4),key=lambda a: scores[a]+residual[horizon][a])"
        if online
        else "scores.index(max(scores))"
    )
    if arm == "uniform":
        pick = "chooser.randrange(4)"
    if arm == "fixed":
        pick = "1"
    body = f"""                    horizon = {mode}
                    W, B = (long_w,long_b) if horizon else (weights,bias)
                    scores = [B[a]+sum(x*y for x,y in zip(f,W[a])) for a in range(4)]
                    action = {pick}
"""
    if trace:
        body += """                    counts[horizon] += 1
                    counts[2+action] += 1
                    counts[6] += int(action!=scores.index(max(scores)))
                    alt = [bias[j]+sum(x*y for x,y in zip(f,weights[j])) for j in range(4)]
                    counts[7] += int(alt.index(max(alt))!=scores.index(max(scores)))
                    counts[8] += int(step>1)
"""
        c = once(c, "    return best_x", '    raise ValueError("TRACE=" + str(counts))')
    c = c[:a] + body + c[b:]
    if arm == "uniform":
        c = once(
            c,
            "    counts = [0]*9",
            "    counts = [0]*9\n    chooser = random.Random(int(seed)+7321)",
        )
    return compact(c)


def panel(gate: Row, transfer: bool) -> dict[str, str]:
    short = load(OLD / "solvers.json")["short"]
    if transfer:
        short = transplant(short)
    codes = {
        "short": short,
        **{
            k: build(short, k, gate)
            for k in ["stale", "decay", "gate", "adaptive", "uniform"]
        },
    }
    if transfer:
        codes.update(native=native(), fixed=build(short, "fixed", gate))
    return codes
