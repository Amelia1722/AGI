from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from random import Random

from scripts.m2_core.ir_spec import INPUTS, OUTPUTS, Block, BudgetLedger, Fault
from scripts.m2_core.meta_policy import axis, genome, inp, lower, num, term
from scripts.m2_core.runtime import Episode, Vector

SYMBOLIC = "SymbolicNguyen"
OSCILLATOR = "OscillatorDamping"
ENV_INDEX = {SYMBOLIC: 0, OSCILLATOR: 1}
CALIB_SEEDS = tuple(range(1000, 1016))
SUPPORT_SEEDS = tuple(range(2000, 2008))
QUERY_SEEDS = tuple(range(3000, 3016))
SEARCH_SEEDS = (0, 1, 2)
RANDOM_ACT_SEED_BASE = 20261218
CONSTANTS = {e: (-2.0, -0.5, 0.0, 1.0) for e in ENV_INDEX}
REF = {e: 0.0 for e in ENV_INDEX}
BOUNDS = {
    SYMBOLIC: ((-2.0, 2.0), (-2.0, 2.0)),
    OSCILLATOR: ((-4.0, 4.0), (-1.0, 1.0)),
}
LIMITS = {SYMBOLIC: 32, OSCILLATOR: 40}
DT = 0.35


class Adapter:
    signature = (INPUTS, OUTPUTS)
    obs_dim = 2

    def __init__(self, e: str):
        self.e = e
        self.bounds = BOUNDS[e]
        self.max_steps = LIMITS[e]

    def project(self, raw: float) -> float:
        if not isfinite(raw):
            raise Fault("ENV_NON_FINITE")
        return max(-4.0, min(4.0, raw)) if self.e == OSCILLATOR else raw

    def episode(
        self, policy: Callable[[Vector, int], float], seed: int,
        ledger: BudgetLedger, record: bool = False,
    ) -> Episode:
        rng = Random(seed)
        ledger.actual_env_resets += 1
        observations: list[Vector] = []
        actions: list[float] = []
        total = 0.0
        if self.e == OSCILLATOR:
            targets = (rng.uniform(-1, 1), rng.uniform(-1, 1))
            position = targets[0] + rng.uniform(-1.5, 1.5)
            velocity = rng.uniform(-1.5, 1.5)
        for t in range(self.max_steps):
            if self.e == SYMBOLIC:
                obs = (rng.uniform(-2, 2), rng.uniform(-2, 2))
            else:
                target = targets[t // 20]
                obs = (position - target, target)
            action = self.project(policy(obs, t))
            ledger.attempted_steps += 1
            if self.e == SYMBOLIC:
                x, y = obs
                error = action - (x**3 - 2.5 * x * y + y**2 + 0.5 * x)
                total -= min(36.0, error * error)
            else:
                total -= min(25.0, obs[0]**2 + velocity**2 + 0.02 * action**2)
                velocity += DT * (-position + action)
                position += DT * velocity
                if not isfinite(position) or not isfinite(velocity):
                    raise Fault("ENV_NON_FINITE")
            if record:
                observations.append(obs)
                actions.append(action)
            ledger.succeeded_steps += 1
        ledger.actual_episode_evals += 1
        return Episode(total, tuple(observations), tuple(actions))

    def baseline(self, seed: int, action: float | None, costs: BudgetLedger) -> float:
        rng = Random(RANDOM_ACT_SEED_BASE + ENV_INDEX[self.e] * 100000 + seed)

        def control(obs: Vector, t: int) -> float:
            return rng.uniform(-4.0, 4.0) if action is None else action

        return self.episode(control, seed, costs).reward


def REF_CONTROL_IR(env: str) -> Block:
    x, y = axis(0), axis(1)
    if env == SYMBOLIC:
        cubic = term("mul", term("mul", x, x), x)
        cross = term("mul", term("mul", num(2.5), x), y)
        poly = term("add", term("sub", cubic, cross), term("mul", y, y))
        return lower(genome(term("add", poly, term("mul", num(0.5), x))))
    if env != OSCILLATOR:
        raise ValueError(env)
    damping = term("mul", num(2.0), term("sub", x, inp(0)))
    control = term("sub", term("sub", y, term("mul", num(0.5), x)), damping)
    return lower((x, *genome(control)[1:]))
