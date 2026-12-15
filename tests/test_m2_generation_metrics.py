from dataclasses import replace

import pytest

from m2_hyper_rsi.m2_generation_metrics import Plan, Trace, compare
from tools.m2_train_diagnostic import diagnose


PLAN = Plan(("parent", "child"), ("0",), ("generation", "evaluation"), (1, 2), 3, 3, 2)
START = (True, False, False)
TARGET = (True, True, False)
DROP = (False, True, False)
FULL = (True, True, True)
OLD = Trace("0", "parent", "s", "seed", ("a", "b", "c"),
            (START, TARGET, DROP, TARGET), ((0, 0), (1, 2), (2, 4), (3, 6)))
NEW = replace(OLD, editor="child", outcomes=(START, TARGET, TARGET, FULL))


def test_same_endpoint_does_not_identify_speed_or_retention() -> None:
    result = compare(PLAN, ((OLD, replace(NEW, outcomes=(START, TARGET, TARGET, TARGET))),))
    assert result["gain"].ties == 1 and result["gain"].p_two_sided == 1
    assert (result["sustained_round"].before, result["sustained_round"].after) == (3, 1)
    assert (result["no_regression"].before, result["no_regression"].after) == (0, 1)


def test_unreached_is_tied() -> None:
    a = replace(OLD, outcomes=(START, TARGET, TARGET, START))
    b = replace(NEW, outcomes=(START,) * 4)
    c = compare(PLAN, ((a, b),))["sustained_round"]
    assert c.before == c.after == 4 and c.ties == 1


@pytest.mark.parametrize("n", [7, 8])
def test_exact_sign_threshold(n: int) -> None:
    plan = replace(PLAN, blocks=tuple(map(str, range(n))))
    def block(t: Trace, k: str) -> Trace:
        return replace(t, block=k, random_stream=f"rng{k}", tasks=tuple(k + x for x in t.tasks))
    result = compare(plan, tuple((block(OLD, k), block(NEW, k)) for k in plan.blocks))
    for c in result.values():
        assert c.wins == n and c.losses == 0 and c.p_two_sided == 2 / (2 ** n)
        assert (c.p_two_sided < .01) == (n == 8)


@pytest.mark.parametrize("bad", [
    replace(NEW, tasks=("b", "a", "c")), replace(NEW, solver="other"),
    replace(NEW, random_stream="other"), replace(NEW, outcomes=NEW.outcomes[:-1]),
    replace(NEW, outcomes=(DROP, TARGET, TARGET, FULL)),
    replace(NEW, outcomes=(FULL,) * 4), replace(NEW, outcomes=((False,) * 3,) * 4),
    replace(NEW, cumulative=((0, 0), (1, 3), (2, 4), (3, 6))),
    replace(NEW, cumulative=((0, 0), (1, 1), (2, 4), (3, 6))),
])
def test_bad_pair_rejected(bad: Trace) -> None:
    with pytest.raises(ValueError):
        compare(PLAN, ((OLD, bad),))


def test_missing_or_reused_block() -> None:
    plan = replace(PLAN, blocks=("0", "1"))
    with pytest.raises(ValueError):
        compare(plan, ((OLD, NEW),))
    with pytest.raises(ValueError):
        compare(plan, ((OLD, NEW), (replace(OLD, block="1"), replace(NEW, block="1"))))


def test_local_train_snapshots() -> None:
    from tools.m2_train_diagnostic import ROOT, SOURCES
    if not all((ROOT / "sandbox_outputs" / d / f"evolver_v{v}_ckpt.json").exists()
               for v, (d, _) in SOURCES.items()):
        pytest.skip("Local train snapshots unavailable")
    a, b = diagnose(8), diagnose(13)
    assert (a["gained"], a["lost"], a["retained_cost_delta"]) == (8, 1, [-282])
    assert (b["gained"], b["lost"], b["retained_cost_delta"]) == (3, 1, [2, 2])
    assert b["gain_tags"] == {"verify_invalid": 3}
    assert b["convergence"] is None and b["zero_regression_rate"] is None
