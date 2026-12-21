from __future__ import annotations

from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, Callable, Protocol

from .ir_spec import INPUTS, OUTPUTS, Block, BudgetLedger, CostModel, Fault, execute

TRACK1_CANDIDATES = 256
BATCH_SIZE = 8
TRACK1_ROUNDS = TRACK1_CANDIDATES // BATCH_SIZE

Vector = tuple[float, ...]
State = tuple[tuple[float, ...], tuple[Vector, ...]]


def zero_state(d: int) -> State:
    return ((0.0,) * 4, ((0.0,) * d,) * 2)


@dataclass(frozen=True)
class Episode:
    reward: float
    observations: tuple[Vector, ...]
    actions: Vector


class DomainAdapter(Protocol):
    obs_dim: int
    bounds: tuple[tuple[float, float], ...]
    max_steps: int
    signature: tuple[str, str] = (INPUTS, OUTPUTS)

    def project(self, raw: float) -> Any: ...
    def episode(
        self,
        policy: Callable[[Vector, int], float],
        seed: int,
        ledger: BudgetLedger,
        record: bool = False,
    ) -> Episode: ...


@dataclass
class SearchLedger(BudgetLedger):
    evaluated_candidates: int = 0
    pruned_candidates: int = 0
    unfinished_candidates: int = 0

    def check_balance(self) -> None:
        if self.unfinished_candidates < 0 or self.synthesized_candidates != (
            self.evaluated_candidates + self.pruned_candidates + self.unfinished_candidates
        ):
            raise Fault("PARITY_BROKEN")


@dataclass
class Ledgers:
    calibration_ledger: BudgetLedger = field(default_factory=BudgetLedger)
    search_ledger: SearchLedger = field(default_factory=SearchLedger)
    wiring_audit_ledger: BudgetLedger = field(default_factory=BudgetLedger)
    oe_audit_ledger: BudgetLedger = field(default_factory=BudgetLedger)
    reference_and_causal_ledger: BudgetLedger = field(default_factory=BudgetLedger)


def evaluate(
    b: Block,
    adapter: DomainAdapter,
    seed: int,
    ledger: BudgetLedger,
    record: bool = False,
    mode: str = "NORMAL",
    donor: tuple[Vector, ...] = (),
    limit: int = 200000,
) -> Episode:
    state = zero_state(adapter.obs_dim)
    meter = CostModel(ledger, limit)

    def decide(obs: Vector, t: int) -> float:
        nonlocal state
        if mode == "ABL_OBS_ZERO_ALL" or (t and mode == "ABL_OBS_ZERO_POST0"):
            obs = (0.0,) * adapter.obs_dim
        elif t and mode == "ABL_OBS_SHUFFLE_POST0":
            obs = donor[t]
        y = execute(b, (*state[0], *state[1], obs, t), meter)
        if mode != "ABL_STATE_FREEZE":
            state = (y[:4], y[4:6])
        return y[6]

    return adapter.episode(decide, seed, ledger, record)


def parity(costs: BudgetLedger, n: int, episodes_per_candidate: int = 4) -> None:
    if type(episodes_per_candidate) is not int or episodes_per_candidate <= 0:
        raise Fault("PARITY_BROKEN")
    expected = n * episodes_per_candidate
    if (
        costs.synthesized_candidates,
        costs.invalid_candidates,
        costs.skipped_or_cached_evals,
        costs.actual_episode_evals,
        costs.actual_env_resets,
        costs.internal_probe_calls,
    ) != (n, 0, 0, expected, expected, 0) or costs.attempted_steps != costs.succeeded_steps:
        raise Fault("PARITY_BROKEN")


def donors(rows: list[Episode], q: int, length: int) -> tuple[Vector, ...]:
    seq = tuple(
        x for k in range(1, len(rows)) for x in rows[(q + k) % len(rows)].observations
    )
    if not seq:
        raise Fault("CAUSAL_AUDIT_ERROR")
    return (seq * (1 + length // len(seq)))[:length]


def differences(a: Episode, b: Episode) -> tuple[float, float]:
    return a.reward - b.reward, fmean(abs(x - y) for x, y in zip(a.actions, b.actions))
