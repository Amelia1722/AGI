from __future__ import annotations

import math
from random import Random
from typing import Any, Callable

import gymnasium as gym

from scripts.m2_core.ir_spec import INPUTS, OUTPUTS, Block, BudgetLedger, Fault, InvalidCandidateFault
from scripts.m2_core.meta_policy import Term, axis, genome, lower, num, term
from scripts.m2_core.runtime import Episode, Vector

C, P = "CartPole-v1", "Pendulum-v1"
ENV_INDEX = {C: 0, P: 1}
SUPPORT_SEEDS = (100, 101, 102, 103)
CALIB_SEEDS = tuple(range(200, 216))
QUERY_SEEDS = tuple(range(1000, 1016))
SEARCH_SEEDS = (0, 1, 2)
RANDOM_ACT_SEED_BASE = 20261216
CONSTANTS = {C: (0, 1), P: (-2.0, -1.0, 0.0, 1.0, 2.0)}
REF = {C: 500.0, P: 0.0}
BOUNDS = {
    C: ((-2.4, 2.4), (-3.0, 3.0), (-0.21, 0.21), (-3.0, 3.0)),
    P: ((-1.0, 1.0), (-1.0, 1.0), (-8.0, 8.0)),
}
LIMITS = {C: 500, P: 200}


def finite(obs: Any) -> Vector:
    x = tuple(map(float, obs))
    if not all(map(math.isfinite, x)):
        raise Fault("ENV_NON_FINITE")
    return x


class Adapter:
    signature = (INPUTS, OUTPUTS)

    def __init__(self, e: str):
        self.e = e
        self.bounds = BOUNDS[e]
        self.obs_dim = len(self.bounds)
        self.max_steps = LIMITS[e]
        self.env = gym.make(e)

    def close(self) -> None:
        self.env.close()

    def project(self, raw: float) -> int | list[float]:
        if not math.isfinite(raw):
            raise InvalidCandidateFault("GENERATOR_INVALID_CANDIDATE")
        return int(raw >= 0.0) if self.e == C else [max(-2.0, min(2.0, raw))]

    def episode(
        self,
        policy: Callable[[Vector, int], float],
        seed: int,
        ledger: BudgetLedger,
        record: bool = False,
    ) -> Episode:
        x, _ = self.env.reset(seed=seed)
        ledger.actual_env_resets += 1
        obs = finite(x)
        observations: list[Vector] = []
        actions: list[float] = []
        total = 0.0
        for t in range(self.max_steps):
            a = self.project(policy(obs, t))
            if record:
                observations.append(obs)
                actions.append(float(a if isinstance(a, int) else a[0]))
            ledger.attempted_steps += 1
            raw, r, terminated, truncated, _ = self.env.step(a)
            ledger.succeeded_steps += 1
            obs = finite(raw)
            total += float(r)
            if not math.isfinite(total):
                raise Fault("ENV_NON_FINITE")
            if terminated or truncated:
                if (self.e == P or truncated) and t + 1 != self.max_steps:
                    raise Fault("PARITY_BROKEN")
                ledger.actual_episode_evals += 1
                return Episode(total, tuple(observations), tuple(actions))
        raise Fault("PARITY_BROKEN")

    def baseline(self, seed: int, action: float | None, costs: BudgetLedger) -> float:
        rng = Random(RANDOM_ACT_SEED_BASE + ENV_INDEX[self.e] * 100000 + seed)

        def control(obs: Vector, t: int) -> float:
            if self.e == C:
                return 1.0 if (rng.randrange(2) if action is None else action) else -1.0
            return rng.uniform(-2, 2) if action is None else action

        return self.episode(control, seed, costs).reward


def REF_PD_CONTROL_IR(e: str) -> Block:
    def scale(k: float, x: Term) -> Term:
        return term("mul", num(k), x)

    if e == C:
        a = term(
            "add",
            term("add", axis(3), scale(5, axis(2))),
            term("add", scale(0.55, axis(1)), scale(0.35, axis(0))),
        )
    else:
        # Damped local feedback and an energy error outside the capture region.
        c, s, w = axis(0), axis(1), axis(2)
        # At zero torque, w^2 + 2*(3*g/2)*cos(theta) is conserved.
        err = term("sub", scale(30, term("sub", num(1), c)), term("mul", w, w))
        drive = term(
            "mul",
            term("if_else", term("lt", w, num(0)), num(-1), num(1)),
            scale(2, err),
        )
        pd = term("add", scale(-14, s), scale(-3, w))
        near = term("max", scale(5, term("sub", num(1), c)), scale(0.4, term("abs", w)))
        a = term("if_else", term("lt", near, num(1)), pd, drive)
    return lower(genome(a))
