"""Trusted world driver. IR receives immutable values, never an environment handle."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, cast

from r3h_causal.r3h_arena import simulate_scm_sample, score_predictions
from .ir_spec import (
    BudgetLedger,
    CostModel,
    Event,
    IRProgram,
    Limits,
    Log,
    ModelState,
    Vec,
    bounded_log,
    execute,
    validate_ir_program,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARENA = ROOT / "r3h_causal/r3h_arena.py"
TRAIN = ROOT / "r3h_causal/data/train8_multidim_worlds.json"
BOUNDS = (-3.0, 3.0)
World = dict[str, Any]


def load_worlds() -> list[World]:
    worlds = json.loads(TRAIN.read_text(encoding="utf-8"))["worlds"]
    if len(worlds) != 8 or len({w["world_id"] for w in worlds}) != 8:
        raise ValueError("train split")
    return worlds


def freeze(x: Any) -> Any:
    if isinstance(x, dict):
        return MappingProxyType({k: freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(map(freeze, x))
    return x


@dataclass(frozen=True, slots=True)
class Phase1View:
    n_vars: int
    bounds: tuple[float, float]
    obs_init: tuple[Vec, ...]
    prior_claim: object
    budget: int
    seed: int


@dataclass(frozen=True, slots=True)
class Phase2QueryView:
    eval_queries: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class Result:
    history: Log
    predictions: tuple[tuple[float, float], ...]
    score: float
    ir_ops: int


class InvalidRun(ValueError):
    pass


class Port:
    def __init__(self, world: World, seed: int, ledger: BudgetLedger):
        self._world = world
        self._ledger = ledger
        self._rng = random.Random(int(seed) * 10007 + sum(map(ord, world["world_id"])) * 31)
        self.view = Phase1View(
            world["n_vars"],
            BOUNDS,
            freeze(world["obs_init"]),
            freeze(world["prior_claim"]),
            world["budget"],
            seed,
        )
        self._events: list[Event] = []
        self._closed = False
        self._failed = False

    @property
    def history(self) -> Log:
        return tuple(self._events)

    def intervene(self, idx: int, val: float) -> Vec:
        self._ledger.attempted_interventions += 1
        t = len(self._events)
        if self._closed or self._failed or t >= self.view.budget:
            self._failed = True
            raise InvalidRun("PROTOCOL_VIOLATION")
        if not (
            isinstance(idx, int)
            and not isinstance(idx, bool)
            and 0 <= idx < self.view.n_vars
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
            and (isinstance(val, int) or math.isfinite(val))
        ):
            self._failed = True
            raise InvalidRun("INVALID_INTERVENTION_TARGET")
        value = float(max(BOUNDS[0], min(BOUNDS[1], val)))
        scm = self._world["scm"]
        shift = scm.get("regime_shift_step")
        obs = tuple(
            simulate_scm_sample(
                scm, {idx: value}, self._rng, use_regime_b=shift is not None and t >= shift
            )
        )
        self._events.append(Event(1, idx, value, obs))
        self._ledger.succeeded_interventions += 1
        if len(self._events) == self.view.budget:
            self._closed = True
        return obs

    def close(self) -> None:
        self._closed = True
        if self._failed or len(self._events) != self.view.budget:
            raise InvalidRun("INTERVENTION_BUDGET_MISMATCH")

    def queries(self) -> Phase2QueryView:
        if not self._closed or self._failed:
            raise InvalidRun("PROTOCOL_VIOLATION")
        return Phase2QueryView(
            freeze(
                [
                    {
                        "target": int(q["target"]),
                        "do": {int(k): float(v) for k, v in q["do"].items()},
                    }
                    for q in self._world["eval_queries"]
                ]
            )
        )

    def judge(self, predictions: tuple[tuple[float, float], ...], ops: int) -> Result:
        self.close()
        if any(not math.isfinite(x) for row in predictions for x in row):
            raise InvalidRun("nonfinite prediction")
        result = score_predictions(self._world, predictions)
        if not result["valid_format"] or not math.isfinite(result["score"]):
            raise InvalidRun("invalid prediction")
        self._ledger.actual_world_evals += 1
        return Result(self.history, predictions, result["score"], ops)


def evaluate(
    prog: IRProgram,
    world: World,
    seed: int,
    ledger: BudgetLedger | None = None,
    limits: Limits = Limits(),
) -> Result:
    validate_ir_program(prog, limits)
    ledger = ledger if ledger is not None else BudgetLedger(seed=seed)
    start = ledger.attempted_interventions, ledger.succeeded_interventions
    meter = CostModel(ledger, limits.B_ops_world)
    port = Port(world, seed, ledger)
    v = port.view
    state = ModelState((0.0,) * 4, ((),) * 4, ((),) * 2).flat()
    log = bounded_log(tuple(Event(0, -1, 0.0, row) for row in v.obs_init), ledger)
    for t in range(v.budget):
        output = execute(prog.step_body, (*state, t, v.n_vars, v.bounds, log), meter)
        state = output[:10]
        port.intervene(cast(int, output[10]), cast(float, output[11]))
        log = bounded_log(log + (port.history[-1],), ledger)
    port.close()
    if (ledger.attempted_interventions - start[0], ledger.succeeded_interventions - start[1]) != (
        v.budget,
    ) * 2:
        raise InvalidRun("INTERVENTION_BUDGET_MISMATCH")
    model = execute(prog.summarize, (*state, v.n_vars, log), meter)
    predictions = []
    for q in port.queries().eval_queries:
        actions = bounded_log(tuple(Event(2, k, val, ()) for k, val in q["do"].items()), ledger)
        mu, sigma = cast(
            tuple[float, float], execute(prog.predict_query, (*model, q["target"], actions), meter)
        )
        predictions.append((mu, max(0.05, min(50.0, sigma))))
    return port.judge(tuple(predictions), meter.used)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(data: object) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def integrity_hashes(split: object, seeds: tuple[int, ...]) -> dict[str, str]:
    sources = [*HERE.glob("*.py"), ARENA, TRAIN, ARENA.with_name("r3h_proto_v2.py")]
    return {
        **{p.name: digest(p.read_bytes()) for p in sources},
        "split": digest(canonical(split)),
        "seeds": digest(canonical(seeds)),
    }


def verify_integrity_hashes(before: Mapping[str, str], after: Mapping[str, str]) -> bool:
    if not before or before != after:
        raise InvalidRun("INTEGRITY_MISMATCH")
    return True


_FORBIDDEN = ("r3e_" + "multigen", "r3d_" + "minimal", "m2_route_" + "b_domains", "sea" + "led")


def guard_contact(event_name: str, args: tuple[object, ...]) -> None:
    if event_name in ("open", "import") and args:
        if any(word in str(args[0]).lower() for word in _FORBIDDEN):
            raise InvalidRun("forbidden runtime dependency")


def audit_b1_non_contact() -> bool:
    for path in HERE.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = [
            str(x) for n in ast.walk(tree) for _, x in ast.iter_fields(n) if isinstance(x, str)
        ]
        if any(word in text.lower() for word in _FORBIDDEN for text in [source, *names]):
            raise InvalidRun(f"forbidden dependency in {path.name}")
    return True
