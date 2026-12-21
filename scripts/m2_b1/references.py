"""Fixed controls only. No search operators or candidate library."""

from __future__ import annotations

import ast
from functools import lru_cache
from statistics import fmean
from typing import Any, Callable, Iterable

from .host_r3h import ARENA, Port, Result, World
from .ir_spec import Block, BudgetLedger, Builder, IRProgram, Limits

# Only for measuring the fixed references, never for search admission.
REFERENCE_LIMITS = Limits(parts=(48, 144, 48), tree=24576)

STATE = tuple(range(10))


def _step(magnitude: float) -> Block:
    b = Builder(14)
    t, n, bounds = 10, 11, 12
    idx = b("to_var_idx", t, n)
    zero, one = b.const(0), b.const(1)
    mag = b(
        "min",
        b.const(magnitude),
        b("min", b("abs", b("vec_get", bounds, zero)), b("abs", b("vec_get", bounds, one))),
    )
    even = b("ieq", b("mod", b("idiv", t, n), b.const(2)), zero)
    val = b("if_else", even, mag, b("sub", b.const(0.0), mag))
    return b.finish(*STATE, idx, val)


def _summary(naive: bool, upper: bool) -> Block:
    b = Builder(12)
    n, log = 10, 11
    z, one, zero = b.const(0), b.const(1), b.const(0.0)
    total = b("len", log)
    obs_count = (
        total
        if naive
        else b.fold(
            log,
            z,
            lambda f, i, a: f("iadd", a, f("if_else", f("ieq", f("kind", log, i), z), one, z)),
        )
    )
    num = b("isub", total, obs_count)

    def slope(f: Builder, cell: int, mat: int) -> int:
        src, dst = f("idiv", cell, n), f("mod", cell, n)
        # Rows for each column of the cyclic design are n positions apart.
        count = f("idiv", f("isub", f("iadd", num, n), f("iadd", src, one)), n)
        start = f("iadd", obs_count, src)

        def row(g: Builder, k: int) -> int:
            return g("iadd", start, g("imul", k, n))

        sx = f.fold(count, zero, lambda g, k, a: g("add", a, g("val", log, row(g, k))))
        mx = f("safe_div", sx, f("float", count))

        def centered(g: Builder, k: int) -> int:
            return g("sub", g("val", log, row(g, k)), mx)

        def square(g: Builder, k: int, a: int) -> int:
            dx = centered(g, k)
            return g("add", a, g("mul", dx, dx))

        denom = f.fold(count, zero, square)

        def product(g: Builder, k: int, a: int) -> int:
            y = g("vec_get", g("obs", log, row(g, k)), dst)
            return g("add", a, g("mul", centered(g, k), y))

        cov = f.fold(count, zero, product)
        beta = f("safe_div", cov, denom)
        beta = f(
            "if_else",
            f("lt", f("abs", beta), f.const(0.04 if upper else 0.08)),
            zero,
            f("clip", beta, f.const(-2.5), f.const(2.5)),
        )
        beta = f("if_else", f("ieq", src, dst), f.const(1.0), beta)
        beta = f("if_else", f("lt", denom, f.const(1e-6)), zero, beta)
        return f("mat_set", mat, src, dst, beta)

    slopes = 8 if naive else b.fold(b("imul", n, n), b("mat_zeros", n, n), slope)

    def moments(f: Builder, j: int, mat: int) -> int:
        def collect(g: Builder, i: int, a: int) -> int:
            y = g("vec_get", g("obs", log, i), j)
            return g("add", a, y)

        mean = f("safe_div", f.fold(obs_count, zero, collect), f("float", obs_count))

        def variance(g: Builder, i: int, a: int) -> int:
            diff = g("sub", g("vec_get", g("obs", log, i), j), mean)
            return g("add", a, g("mul", diff, diff))

        sd = f(
            "max",
            f.const(0.25),
            f("safe_sqrt", f("safe_div", f.fold(obs_count, zero, variance), f("float", obs_count))),
        )
        base = mean
        if not naive:

            def residual(g: Builder, i: int, a: int) -> int:
                pos = g("iadd", obs_count, i)
                src = g("key", log, pos)
                y = g("vec_get", g("obs", log, pos), j)
                effect = g("mul", g("mat_get", slopes, src, j), g("val", log, pos))
                e = g("sub", y, effect)

                def plus(out: int, k: int, x: int) -> int:
                    key = g.const(k)
                    return g("vec_set", out, key, g("add", g("vec_get", a, key), x))

                out = plus(a, 0, e)
                out = plus(out, 1, g("mul", e, e))
                out = plus(out, 2, g.const(1.0))
                return g("if_else", g("ieq", src, j), a, out)

            sums = f.fold(num, f("vec_zeros", f.const(3)), residual)
            cnt = f("vec_get", sums, f.const(2))
            avg = f("safe_div", f("vec_get", sums, z), cnt)
            second = f("safe_div", f("vec_get", sums, one), cnt)
            var = f("sub", second, f("mul", avg, avg))
            if upper:
                # Shrink the residual variance toward the observational variance.
                var = f(
                    "add", f("mul", var, f.const(0.8)), f("mul", f.const(0.2), f("mul", sd, sd))
                )
            scale = f("mul", f("safe_sqrt", var), f.const(1.15))
            valid = f("lt", zero, cnt)
            base = f("if_else", valid, avg, mean)
            sd = f("if_else", valid, f("clip", scale, f.const(0.30), f.const(4.0)), sd)
        mat = f("mat_set", mat, j, z, mean)
        mat = f("mat_set", mat, j, one, base)
        return f("mat_set", mat, j, f.const(2), sd)

    stats = b.fold(n, b("mat_zeros", n, b.const(3)), moments)
    return b.finish(*STATE[:8], slopes, stats)


def _predict(naive: bool, upper: bool) -> Block:
    b = Builder(12)
    target, actions = 10, 11
    zero, one = b.const(0), b.const(1)
    mu = b("mat_get", 9, target, one)
    sigma = b("mat_get", 9, target, b.const(2))
    index = b.fold(
        actions,
        b.const(-1),
        lambda f, i, a: f("if_else", f("ieq", f("key", actions, i), target), i, a),
    )
    hit = b("not", b("ilt", index, zero))
    if not naive:

        def add(f: Builder, i: int, a: int) -> int:
            key = f("key", actions, i)
            diff = f("sub", f("val", actions, i), f("mat_get", 9, key, zero))
            return f("add", a, f("mul", f("mat_get", 8, key, target), diff))

        mu = b.fold(actions, mu, add)
        extra = b("max", b.const(0.0), b("float", b("isub", b("len", actions), one)))
        scale = b("add", b.const(1.0), b("mul", b.const(0.20 if upper else 0.15), extra))
        sigma = b("min", b.const(5.0), b("mul", sigma, scale))
    return b.finish(
        b("if_else", hit, b("val", actions, index), mu), b("if_else", hit, b.const(0.05), sigma)
    )


def build_ref_classical_ir() -> IRProgram:
    return IRProgram(_step(2.5), _summary(False, False), _predict(False, False))


def build_ref_naive_det_ir() -> IRProgram:
    return IRProgram(_step(0.0), _summary(True, False), _predict(True, False))


def build_oracle_upper_ir() -> IRProgram:
    """Local slopes with smaller excursions and more conservative uncertainty."""
    return IRProgram(_step(1.75), _summary(False, True), _predict(False, True))


@lru_cache(maxsize=2)
def _original(legacy: bool) -> tuple[Callable[..., Any], Callable[..., Any]]:
    # Extract only the two trusted reference strings, without importing their runner.
    path = ARENA.with_name("r3h_proto_v2.py")
    name = "V0_NAIVE_V2_CODE" if legacy else "V_CLASSICAL_V2_CODE"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    code = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    )
    scope: dict[str, Any] = {}
    exec(compile(code, name, "exec"), scope)
    return scope["explore"], scope["predict"]


class _Environment:
    def __init__(self, port: Port):
        self.n_vars = port.view.n_vars
        self.bounds = port.view.bounds
        self.obs_init = port.view.obs_init
        self.budget_remaining = port.view.budget
        self._call = port.intervene

    def intervene(self, action: dict[int, float]) -> list[float]:
        ((idx, val),) = action.items()
        obs = self._call(idx, val)
        self.budget_remaining -= 1
        return list(obs)


def original(world: World, seed: int, legacy: bool = False) -> Result:
    explore, predict = _original(legacy)
    port = Port(world, seed, BudgetLedger(seed=seed))
    model = explore(_Environment(port), seed)
    port.close()
    predictions = tuple(predict(model, port.queries().eval_queries))
    return port.judge(predictions, 0)


def eval_ref_naive_legacy_py(
    worlds: Iterable[World], eval_seeds: tuple[int, ...] = (0, 1, 2)
) -> float:
    return fmean(fmean(original(w, s, True).score for s in eval_seeds) for w in worlds)
