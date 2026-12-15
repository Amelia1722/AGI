from __future__ import annotations
import random, math, json, hashlib
from typing import Any
from dataclasses import dataclass, field
from statistics import mean

Row = dict[str, Any]
ACTIONS = range(4)


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def gain(old: list[float], new: list[float]) -> float:
    cost, v = old
    c, w = new
    if v > 1e-9:
        return (v - w) / (1 + v)
    return (cost - c) / (1 + abs(cost))


def weights(z: list[float], data: list[Row]) -> list[float]:
    w = [
        math.exp(-sum((a - b) ** 2 for a, b in zip(z, r["z"], strict=True)))
        for r in data
    ]
    return [
        sum(t * r["adv"][a] for t, r in zip(w, data, strict=True)) / (1 + sum(w))
        for a in ACTIONS
    ]


class End(Exception):
    def __init__(self, x: list[int]) -> None:
        self.x = x[:]


@dataclass
class Control:
    seed: int
    mode: str
    limit: int
    data: list[Row]
    forced: int = 0
    capture: bool = False
    prefix: list[int] = field(default_factory=list)
    size: int = 64
    count: int = 0
    action: int = 0
    log: list[Row] = field(default_factory=list)
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed + 100003)

    def duration(self, d: int) -> int:
        return (d, max(1, d // 2), 2 * d, 1)[self.action]

    def observe(
        self,
        x: list[int],
        c: float,
        v: float,
        cc: float,
        vv: float,
        stall: int,
        phase: bool,
        n: int,
        state: Any,
    ) -> None:
        point = [c, v]
        if self.log:
            prev = self.log[-1]
            prev["gain"] = gain(prev["point"], point)
        if self.limit and self.count >= self.limit:
            raise End(x)
        z = [
            float(phase),
            v / (1 + v),
            math.tanh((vv - v) / (1 + v)),
            math.tanh((cc - c) / (1 + abs(c))),
            stall / (64 + stall),
            n / (n + 100),
        ]
        pred = (
            weights(z, self.data)
            if self.mode in ("learn", "full", "cut")
            else [0.0] * 4
        )
        allowed = sorted(ACTIONS, key=lambda a: -pred[a])
        if self.mode == "cut":
            allowed = allowed[:2]
        values = pred[:]
        if self.mode in ("online", "full", "cut"):
            for a in ACTIONS:
                samples = [math.tanh(30 * r["gain"]) for r in self.log if r["a"] == a]
                values[a] += sum(samples) / (3 + len(samples))
        if self.mode == "fork":
            a = (
                self.prefix[len(self.log)]
                if len(self.log) < len(self.prefix)
                else self.forced
            )
        elif self.mode == "base":
            a = 0
        elif self.mode == "uniform":
            a = self.rng.randrange(4)
        else:
            a = self.rng.choices(
                allowed, weights=[0.1 + math.exp(3 * values[i]) for i in allowed]
            )[0]
        self.action = a
        sig = (
            hashlib.sha256(repr((x, state)).encode()).hexdigest()
            if self.capture
            else ""
        )
        self.log.append(
            dict(z=z, point=point, a=a, sig=sig, allowed=allowed, values=values)
        )
