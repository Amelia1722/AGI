from __future__ import annotations
import time, random
from typing import Any
import numpy as np
from numpy.typing import NDArray

A = NDArray[Any]
Row = dict[str, Any]
clock = time.perf_counter


def binary(p: Row) -> tuple[A, A, A, A]:
    n = p["n_vars"]
    u = np.diff(np.array(p["linear_obj"]), axis=1).ravel()
    q = np.zeros((n, n))
    for i, j, op, w in p["quad_obj"]:
        if op:
            u[i] -= w
            u[j] -= w
            w *= 2
        q[i, j] += w
        q[j, i] += w
    con = p["linear_le_constraints"]
    m = np.zeros((n, len(con)))
    for j, c in enumerate(con):
        for i, w in c["terms"]:
            m[i, j] += w / c["rhs"]
    return u, q, m, np.ones(len(con))


def binary_start(p: Row, rng: np.random.Generator, end: float, pop: bool) -> list[int]:
    u, q, m, b = binary(p)
    n = len(u)
    k = 32
    z = rng.uniform(0.05, 0.95, (k, n))
    dual = np.zeros((k, len(b)))
    if len(b):
        z /= np.maximum(1.0, (z @ m).max(1, keepdims=True))
    scale = max(1.0, float(np.std(q) * np.sqrt(n)))
    if not pop:
        for t in range(80):
            if clock() > end - 0.012:
                break
            grad = u + z @ q + dual @ m.T
            z = np.clip(z - 0.28 * grad / scale, 0.0, 1.0)
            if len(b):
                dual = np.maximum(0.0, dual + scale * n * 0.24 * (z @ m - b))
                z /= np.maximum(1.0, (z @ m).max(1, keepdims=True))
    if len(b):
        burden = m.mean(1)
        rating = -(u + z @ q) / (burden + 1e-12)
        order = np.argsort(-rating * rng.uniform(0.90, 1.10, (k, n)), axis=1)
        z.fill(0)
        left = np.ones((k, len(b)))
        for col in order.T:
            ok = (m[col] <= left).all(1)
            z[np.arange(k), col] = ok
            left -= ok[:, None] * m[col]
    else:
        z = (z > 0.5).astype(float)
    g = u + z @ q
    scores = (z * (u + g)).sum(1) / 2
    best = int(scores.argmin())
    champion = z[best].copy()
    record = scores[best]
    if pop:
        free = b - z @ m
        tabu = np.zeros_like(z)
        idx = np.arange(k)
        for t in range(1800):
            if clock() >= end:
                break
            sign = 1 - 2 * z
            delta = g * sign
            if len(b):
                delta[
                    ((free[:, None, :] < m[None, :, :] - 1e-10).any(2)) & (z == 0)
                ] = np.inf
            delta[(tabu > t) & (scores[:, None] + delta >= record)] = np.inf
            a = np.argmin(delta, axis=1)
            d = sign[idx, a] * np.isfinite(delta[idx, a])
            scores += d * g[idx, a]
            free -= d[:, None] * m[a]
            z[idx, a] += d
            g += d[:, None] * q[a]
            tabu[idx, a] = t + rng.integers(4, 17, k)
            best = int(scores.argmin())
            if scores[best] < record:
                record = scores[best]
                champion = z[best].copy()
    return list(map(int, champion))


def categorical(p: Row) -> tuple[A, A, A]:
    n = p["n_vars"]
    h = np.zeros((n, n))
    for i, j in p["neq_edges"]:
        h[i, j] = h[j, i] = 1
    for group in p["alldiff_groups"]:
        h[np.ix_(group, group)] = 1
    np.fill_diagonal(h, 0)
    q = np.zeros_like(h)
    for i, j, op, w in p["quad_obj"]:
        assert op == 1
        q[i, j] += w
        q[j, i] += w
    return h, q, np.array(p["linear_obj"])


def many_start(p: Row, rng: np.random.Generator, end: float, pop: bool) -> list[int]:
    h, q, u = categorical(p)
    n, k = u.shape
    batch = 10
    eye = np.eye(k)
    r = np.arange(batch)
    x = rng.integers(k, size=(batch, n))
    if not pop:
        z = rng.random((batch, n, k))
        z /= z.sum(2, keepdims=True)
        for t in range(220):
            if clock() >= end - 0.02:
                break
            y = -((h @ z) + 0.003 * (u + q @ z)) * (1 + t / 18.0)
            y = np.exp(y - y.max(2, keepdims=True))
            z = 0.8 * z + 0.2 * y / y.sum(2, keepdims=True)
        x = z.argmax(2)
    cnt = h @ eye[x]
    idx = np.arange(n)
    tabu = np.zeros_like(cnt, dtype=np.int32)
    curr = cnt[r[:, None], idx, x]
    scores = curr.sum(1) / 2
    best = x[scores.argmin()].copy()
    record = scores.min()
    for t in range(4000):
        if clock() >= end or record <= 0:
            break
        delta = cnt - curr[:, :, None]
        delta[curr == 0] = 1e6
        delta[(tabu > t) & (scores[:, None, None] + delta >= record)] = 1e6
        delta[r[:, None], idx, x] = 1e6
        # randomized tie breaking without a full noise matrix per step
        offset = int(rng.integers(n * k))
        flat = delta.reshape(batch, -1)
        j = (np.roll(flat, -offset, axis=1).argmin(1) + offset) % (n * k)
        a, v = j // k, j % k
        old = x[r, a]
        scores += delta[r, a, v]
        tabu[r, a, old] = (
            t + np.minimum(33, (scores * 0.6).astype(int)) + rng.integers(2, 11, batch)
        )
        cnt[r, :, old] -= h[a]
        cnt[r, :, v] += h[a]
        x[r, a] = v
        curr = cnt[r[:, None], idx, x]
        b = int(scores.argmin())
        if scores[b] < record:
            record = scores[b]
            best = x[b].copy()
    return list(map(int, best))


def start(p: Row, seed: int, end: float, pop: bool) -> list[int]:
    rng = np.random.default_rng(seed)
    return (binary_start if max(p["domains"]) == 2 else many_start)(p, rng, end, pop)


def exact_blocks(p: Row, x: list[int], end: float, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    u, q, m, b = binary(p)
    z = np.array(x, dtype=float)
    n = len(z)
    patterns = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(float)
    g = u + q @ z
    while clock() < end:
        d = (1.0 - 2 * z) * g
        a = np.argpartition(d + rng.gumbel(size=n) * np.std(d) * 0.4, 9)[:10]
        if len(b):
            if z.sum() < 5:
                break
            one = np.flatnonzero(z)
            zero = np.flatnonzero(1 - z)
            if len(zero) < 5:
                break
            a = np.r_[rng.choice(one, 5, False), rng.choice(zero, 5, False)]
        dif = patterns - z[a]
        val = dif @ g[a] + 0.5 * ((dif @ q[np.ix_(a, a)]) * dif).sum(1)
        if len(b):
            val[(dif @ m[a] > b - z @ m + 1e-10).any(1)] = np.inf
        j = int(val.argmin())
        if val[j] < -1e-8:
            g += q[:, a] @ dif[j]
            z[a] = patterns[j]
    return list(map(int, z))


def exchange(p: Row, x: list[int], end: float, seed: int) -> list[int]:
    if max(p["domains"]) == 2:
        return exact_blocks(p, x, end, seed)
    h, q, u = categorical(p)
    n, k = u.shape
    z = np.array(x)
    idx = np.arange(n)
    rng = random.Random(seed)
    # Color permutations on connected components preserve all inequality factors.
    if (h * (z[:, None] == z)).any():
        return x
    adj = [set(map(int, np.flatnonzero(row))) for row in h]
    pairs = [(a, b) for a in range(k) for b in range(a)]
    for _ in range(10):
        changed = False
        rng.shuffle(pairs)
        for a, b in pairs:
            if clock() >= end:
                return list(map(int, z))
            ids = set(map(int, idx[(z == a) | (z == b)]))
            components = []
            while ids:
                stack = [ids.pop()]
                part = []
                while stack:
                    i = stack.pop()
                    part.append(i)
                    new = adj[i] & ids
                    ids -= new
                    stack.extend(new)
                components.append(part)
            for part in [sum(components, [])] + components:
                if not part:
                    continue
                t = np.array(part)
                old = z[t]
                new = a + b - old
                outside = z.copy()
                outside[t] = -1
                gain = (u[t, new] - u[t, old]).sum() + (
                    q[t]
                    * (
                        (new[:, None] == outside).astype(float)
                        - (old[:, None] == outside)
                    )
                ).sum()
                if gain < -1e-8:
                    z[t] = new
                    changed = True
        if not changed:
            break
    return list(map(int, z))
