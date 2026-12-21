from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import count, islice
from pathlib import Path
from random import Random
from typing import Any, Never
from unittest.mock import patch

import pytest

from scripts.m2_b1_gym import isolation as iso
from scripts.m2_b1_gym import run_b1_v12_experiment as runner
from scripts.m2_b1_gym.adapter import Adapter, C, P
from scripts.m2_core import ir_spec as ir
from scripts.m2_core import meta_policy as mp
from scripts.m2_core import selection as sel
from scripts.m2_core import wiring_audit as wa
from scripts.m2_core.runtime import differences, donors, evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_ast() -> None:
    for root in iso.CODE:
        for path in root.glob("*.py"):
            if path.name.startswith("run_") and path.name != "run_b1_v12_experiment.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf8"))
            for n in ast.walk(tree):
                names = (
                    [a.name for a in n.names]
                    if isinstance(n, ast.Import)
                    else [n.module or ""]
                    if isinstance(n, ast.ImportFrom) and not n.level
                    else []
                )
                for name in names:
                    assert not iso.forbidden(name)
                    if root == iso.CODE[0]:
                        assert name.split(".")[0] in sys.stdlib_module_names


def clean(tmp_path: Path, body: str) -> None:
    pre = """import sys,importlib
from pathlib import Path
from scripts.m2_b1_gym.isolation import Guard,Violation
out=Path(sys.argv[1])
guard=Guard('run',out)
guard.install()
def fail(kind,exc,tb):
    print(guard.violations,repr(exc),getattr(exc,'detail',''))
    while tb:
        print(tb.tb_frame.f_code.co_filename,tb.tb_lineno)
        tb=tb.tb_next
sys.excepthook=fail
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", pre + body, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_clean_positive(tmp_path: Path) -> None:
    clean(
        tmp_path,
        """
from scripts.m2_b1_gym.adapter import Adapter,C,P
for e in (C,P):
    a=Adapter(e)
    a.env.reset(seed=100)
    a.env.step(a.project(.1))
    a.close()
guard.verify()
assert guard.violations==[]
""",
    )


def test_clean_negative(tmp_path: Path) -> None:
    clean(
        tmp_path,
        """
importlib.import_module('scripts.m2_b1_gym')
for attempt in (lambda: (out/'dummy_sealed.json').read_bytes(),lambda: (out/'bad.tmp').write_bytes(b'x'),lambda:importlib.import_module('scripts.m2_b1')):
    try:attempt()
    except Violation as exc:assert str(exc)=='ISOLATION_VIOLATION'
    else:raise AssertionError()
assert len(guard.violations)==3
""",
    )
    assert not list(tmp_path.iterdir())


def test_calib_guard(tmp_path: Path) -> None:
    clean(
        tmp_path,
        """
from scripts.m2_b1_gym import run_b1_v12_experiment as r
# run guard for preflight failure only; no output outside this test
assert r.main(guard,'0'*64,'1'*64)==1
guard.verify()
""",
    )
    assert (
        json.loads((tmp_path / iso.REP).read_bytes())["primary_error"]
        == runner.MISMATCH
    )


def test_calibration(tmp_path: Path) -> None:
    script = """from pathlib import Path
import sys
from scripts.m2_b1_gym.isolation import Guard
g=Guard('calib',Path(sys.argv[1]))
g.install()
from scripts.m2_b1_gym import run_b1_v12_experiment as r
r.main(g)
g.verify()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    doc = json.loads((tmp_path / iso.CAL).read_bytes())
    assert doc["primary_error"] == "NONE", doc
    assert doc["calibration_ledger"]["actual_episode_evals"] == 176, doc
    assert doc["headroom_status"] == "HEADROOM_CONFIRMED", doc.get("S_cal")
    assert "CALIB_REPORT_SHA256=" in result.stdout
    expected = ir.digest((tmp_path / iso.CAL).read_bytes())
    pilot_script = script.replace("Guard('calib'", "Guard('pilot'").replace(
        "r.main(g)", "r.main(g,sys.argv[2])"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", pilot_script, str(tmp_path), expected],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    pilot = json.loads((tmp_path / iso.PIL).read_bytes())
    assert pilot["primary_error"] == "NONE", pilot
    assert pilot["track1_parity"] is True and pilot["calib_report_sha256"] == expected
    assert pilot["time_gate"] in ("PASS", "PILOT_TIME_GATE_EXCEEDED")
    assert set(runner.check_caps(pilot)) == {C, P}
    assert "PILOT_REPORT_SHA256=" in result.stdout


def test_literals_and_fold() -> None:
    terms = [mp.Term("K", "S", data=v) for v in (1, True, 1.0)]
    assert len(set(terms)) == 3
    nodes = tuple(ir.Node("K", literal=v) for v in (1, True, 1.0, 1))
    b = ir._canonical_block(ir.Block(nodes, (0, 1, 2, 3), ""))
    assert b.outputs == (0, 1, 2, 0)
    body = ir.Block((ir.Node("add", (0, 1)),), (3,), "SSI")
    b = ir.Block((ir.Node("fold", (0, 1), body=body),), (2,), "VS")
    assert ir.measure_ir_structure(b)["types"] == "S"
    assert ir.execute(b, ((2.0, 3.0), 1.0), ir.CostModel()) == (6.0,)
    with pytest.raises(ir.OpsLimitExceeded):
        ir.execute(b, ((2.0, 3.0), 1.0), ir.CostModel(limit=1))
    with pytest.raises(TypeError):
        mp.redirect(mp.genome(mp.num(1)), mp.num(1), mp.integer(1))


@pytest.mark.parametrize("arm", mp.ARMS)
@pytest.mark.parametrize("e", [C, P])
def test_grammar_fuzz(arm: str, e: str) -> None:
    a = Adapter(e)
    try:
        assert runner.reachable(arm, a, ir.BudgetLedger())
        for seed in range(3):
            policy = mp.Policy(arm, a.obs_dim, seed, mp.probes(a), ir.BudgetLedger())
            hist = []
            state = mp.Decision()
            for _ in range(32):
                batch = policy.batch(state, hist)
                assert len(batch) == 8
                hist.extend(batch)
                state = policy.decide(
                    tuple(float(i) for i in range(len(hist))), state, 0.5
                )
                for g in batch:
                    b = mp.lower(g)
                    stats = ir.measure_ir_structure(b)
                    assert stats["N_uniq"] <= 48 and stats["N_tree"] <= 4096
            g = hist[0]
            for _ in range(60):
                g = mp.edit(
                    g, policy.r, a.obs_dim, arm == mp.DAG, policy.r.choice(hist)
                )
                mp.lower(g)
    finally:
        a.close()


def test_reference_ledger_and_missing_query(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise the production aggregation path on support replicas only.
    monkeypatch.setattr(runner, "QUERY_SEEDS", runner.SUPPORT_SEEDS * 4)
    raw = wa.asdict(mp.lower(mp.genome(mp.num(0.0))))
    entry = dict(ir=raw, has_candidate=True, sha256=ir.digest(ir.canonical(raw)))
    frozen = {
        runner.label(a, e, s): entry
        for a in (*runner.TRACK1, *runner.T2)
        for e in (C, P)
        for s in runner.SEARCH_SEEDS
    }
    bad = [runner.label(a, C, 0) for a in (mp.OE, runner.T2B[1])]
    for k in bad:
        frozen[k] = runner.missing("NO_COMPLETE_CANDIDATE")
    result = dict(trials={k: dict(total_ir_ops=10) for k in frozen})
    ledger = ir.BudgetLedger()
    with ExitStack() as stack:
        adapters = runner.open_envs(stack)
        traces = runner.query(
            adapters, frozen, ledger, result, {a: True for a in mp.ARMS}
        )
        assert ledger.actual_episode_evals == 176 + 46 * 16
        assert result["track2a_status"] == result["track2b_status"] == "INVALID"
        assert all(result["query"][k]["query_status"] == "NOT_RUN" for k in bad)
        runner.causal(mp.AST, adapters, frozen, traces, ledger, result)
        assert ledger.actual_episode_evals == 176 + 46 * 16 + 4 * 2 * 3 * 16
        assert ledger.actual_env_resets == ledger.actual_episode_evals
        assert result["closed_loop_status"] == "UNVERIFIED"
        assert result["state_contribution_status"] == "UNOBSERVED"


@pytest.mark.parametrize("arm", [mp.AST, mp.RANDOM])
def test_wiring_replay(arm: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stub the evaluator to check decision replay independently of control scores.
    def objective(b, a, s, costs, limit):
        costs.actual_env_resets += 1
        costs.actual_episode_evals += 1
        costs.attempted_steps += 1
        costs.succeeded_steps += 1
        return runner.Episode(
            float(int(ir.digest(ir.canonical(wa.asdict(b)))[:6], 16)), (), ()
        )

    monkeypatch.setattr(wa, "evaluate", objective)
    with ExitStack() as stack:
        adapters = runner.open_envs(stack)
        costs = ir.BudgetLedger()
        data = wa.audit(arm, adapters, runner.SUPPORT_SEEDS, runner.SEARCH_SEEDS, costs)
        assert len(data["cells"]) == (24 if arm == mp.AST else 12)
        assert data["wiring"] != "WIRING_FAIL"
        if data["wiring"] == "WIRING_PASS":
            assert len(data["by_env"]) == 2
            assert sum(len(d["checks"]) for d in data["by_env"].values()) == (
                8 if arm == mp.AST else 4
            )
        else:
            assert data["effect"] == "NOT_RUN"


def test_real_support_batch() -> None:
    with ExitStack() as stack:
        for e, a in runner.open_envs(stack).items():
            costs = ir.BudgetLedger()
            t = wa.search(mp.SA, a, runner.SUPPORT_SEEDS, 0, costs, n=16)
            assert len(t.snapshots) == 1 and costs.actual_env_resets == 64
            assert costs.attempted_steps == costs.succeeded_steps
            assert (
                costs.succeeded_steps == 64 * 200
                if e == P
                else 64 <= costs.succeeded_steps <= 64 * 500
            )
            for arm in (mp.ENUM, mp.OE):
                limited = ir.BudgetLedger()
                with pytest.raises(ir.Fault, match="NO_COMPLETE_CANDIDATE"):
                    wa.search(arm, a, runner.SUPPORT_SEEDS, 0, limited, cap=1)
                assert limited.total_ir_ops == 1


def test_effects_require_each_environment() -> None:
    def trace(values: tuple[float, ...], selected: int) -> wa.Trace:
        return wa.Trace([], values, selected, [], ir.BudgetLedger(), mp.Pruning())

    data = {
        "NORMAL": [trace((5.0, 1.0), 0)] * 3,
        "CONST": [trace((5.0, 1.0), 1)] * 3,
        "SHUFFLE": [trace((5.0, 1.0), 1)] * 3,
    }
    assert wa.effects(data, False)["passed"]
    assert not wa.effects(data, True)["passed"]


def test_quota_and_output_gate(tmp_path: Path) -> None:
    g = iso.Guard("run", tmp_path)
    h = g.save(iso.MAN, b"{}")
    with pytest.raises(iso.Violation):
        g.save(iso.MAN, b"other")
    (tmp_path / iso.MAN).write_bytes(b"changed")
    with pytest.raises(iso.Violation):
        g.confirm(iso.MAN, h)
    b = ir.Block(
        tuple(ir.Node("add", (7 + i, 7 + i)) for i in range(1, 14)),
        (0, 1, 2, 3, 4, 5, 20),
    )
    with pytest.raises(ir.Fault):
        ir.validate(ir.Block((ir.Node("S", literal=1.0), *b.nodes), b.outputs))


def test_finite_and_state_reset() -> None:
    with ExitStack() as stack:
        for e, a in runner.open_envs(stack).items():
            with pytest.raises(ir.Fault, match="GENERATOR_INVALID_CANDIDATE"):
                a.project(float("nan"))
            g = mp.genome(mp.inp(0))
            block = mp.lower((mp.term("add", mp.num(1), mp.inp(0)), *g[1:]))
            x, y = [evaluate(block, a, 100, ir.BudgetLedger(), True) for _ in range(2)]
            assert x == y
            if e == P:
                assert x.actions[:3] == (0.0, 1.0, 2.0)


def test_gate_false_and_hash_chain(tmp_path: Path) -> None:
    h1, h2 = make_reports(tmp_path)
    reg = json.loads((tmp_path / iso.CAL).read_bytes())["prereg_hash"]
    assert runner.preflight(tmp_path, reg, h1, h2) == {C: 1600, P: 1600}
    p = json.loads((tmp_path / iso.PIL).read_bytes())
    for key, value, err in [
        ("time_gate", "FAIL", runner.GATE),
        ("track1_parity", 1, runner.GATE),
        ("calib_report_sha256", "x", runner.MISMATCH),
        ("prereg_hash", "x", runner.MISMATCH),
    ]:
        payload = ir.canonical({**p, key: value})
        (tmp_path / iso.PIL).write_bytes(payload)
        with pytest.raises(ir.Fault, match=err):
            runner.preflight(tmp_path, reg, h1, ir.digest(payload))


def make_reports(
    out: Path, cap: int = 1600, real_dependencies: bool = False
) -> tuple[str, str]:
    test_guard = iso.Guard("run", out)
    if real_dependencies:
        test_guard.hashes = {
            p: ir.digest((iso.USER / p).read_bytes()) for p in iso.PINS
        }
    reg = ir.digest(ir.canonical(runner.registration(test_guard)))
    cal = ir.canonical(dict(prereg_hash=reg, headroom_status="HEADROOM_CONFIRMED"))
    (out / iso.CAL).write_bytes(cal)
    pil = ir.canonical(
        dict(
            prereg_hash=reg,
            calib_report_sha256=ir.digest(cal),
            time_gate="PASS",
            track1_parity=True,
            arms={mp.ENUM: {e: dict(ledger=dict(total_ir_ops=100)) for e in (C, P)}},
            B_ops_total_by_env={C: cap, P: 1600},
        )
    )
    (out / iso.PIL).write_bytes(pil)
    return ir.digest(cal), ir.digest(pil)


def test_1601_hash_matches(tmp_path: Path) -> None:
    h1, h2 = make_reports(tmp_path, 1601, True)
    clean(
        tmp_path,
        f"""
from scripts.m2_b1_gym import run_b1_v12_experiment as r
assert r.main(guard,'{h1}','{h2}')==1
guard.verify()
""",
    )
    doc = json.loads((tmp_path / iso.REP).read_bytes())
    assert doc["primary_error"] == "PREREQ_GATE_FAILED"
    assert doc["comparison_validity"] == "INVALID_PREREQ"
    assert doc["manifest_sha256"] is None
    assert doc["phase1"] == doc["phase2"] == doc["selection_result"] == "NOT_RUN"
    assert not (tmp_path / iso.MAN).exists()


@pytest.mark.parametrize("val", [True, 0, -1, 1600.0, None, False])
def test_cap_types(tmp_path: Path, val: object) -> None:
    make_reports(tmp_path)
    p = json.loads((tmp_path / iso.PIL).read_bytes())
    assert runner.check_caps(p) == {C: 1600, P: 1600}
    p["B_ops_total_by_env"][P] = val
    with pytest.raises(ir.Fault, match=runner.GATE):
        runner.check_caps(p)


def stats() -> dict:
    return {
        k: sel.aggregate({e: [v] * 3 for e in (C, P)}, 10, 5, True)
        for k, v in zip(mp.ARMS, (1.0, 5.0, 9.0, 9.0, 8.0, 100.0))
    }


@pytest.mark.parametrize("bad", [mp.OE, *runner.T2B])
def test_missing(bad: str) -> None:
    row, episodes = runner.assess(
        runner.missing("NO_COMPLETE_CANDIDATE"), None, 0.0, ir.BudgetLedger()
    )
    assert (
        row == dict(query_status="NOT_RUN", raw_reward=None, score=None)
        and not episodes
    )
    summary = stats()
    for arm in runner.T2:
        rows = {
            runner.label(arm, e, s): dict(score=50.0, size=3, query_status="OK")
            for e in (C, P)
            for s in range(3)
        }
        if arm == bad:
            rows[runner.label(arm, P, 2)] = row
        summary[arm] = runner.summarize(
            arm, rows, {k: dict(total_ir_ops=2) for k in rows}, True
        )
    assert summary[bad]["Q_mean"] is None and summary[bad]["Q_e"] is None
    sub = runner.track2(summary)
    name = "track2a" if bad == mp.OE else "track2b"
    assert sub[name + "_status"] == "INVALID" and sub[name + "_difference"] is None
    assert sel.select(summary) == mp.DAG


@pytest.mark.parametrize("bad", [mp.SA, mp.RANDOM, mp.DAG, mp.OE])
def test_eligibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    h1, h2 = make_reports(tmp_path)
    monkeypatch.setattr(
        runner,
        "phase_one",
        lambda *args: {
            runner.label(a, e, s): dict(sha256="ok")
            for a in mp.ARMS
            for e in (C, P)
            for s in range(3)
        },
    )
    monkeypatch.setattr(runner, "audit", lambda a, *args: dict(eligible=a != bad))
    reached = []

    def record(adapters, frozen, costs, result, eligible):
        reached.append(True)
        result["stats"] = stats()
        for a, ok in eligible.items():
            result["stats"][a]["eligible"] = ok
        return {}

    monkeypatch.setattr(runner, "query", record)
    monkeypatch.setattr(runner, "causal", lambda *args: None)
    runner.main(iso.Guard("run", tmp_path), h1, h2)
    result = json.loads((tmp_path / iso.REP).read_bytes())
    assert result["manifest_sha256"] == ir.digest((tmp_path / iso.MAN).read_bytes())
    assert result["phase1_frozen_sha256"] == ir.digest(
        (tmp_path / iso.FRO).read_bytes()
    )
    if bad in (mp.SA, mp.RANDOM):
        assert result["primary_error"] == "BASELINE_INELIGIBLE" and not reached
        assert result["phase2"] == "NOT_RUN"
    else:
        assert reached and result["winner"] == (mp.AST if bad == mp.DAG else mp.DAG)


def test_first_observation_only() -> None:
    # Store a scalar at t=0, replay it forever.
    action = mp.term(
        "if_else",
        mp.term("lt", mp.term("to_s", mp.inp(7)), mp.num(0.5)),
        mp.axis(0),
        mp.inp(0),
    )
    b = mp.lower((action, *mp.genome(action)[1:]))
    ledger = ir.BudgetLedger()
    means = {}
    for e in (C, P):
        a = Adapter(e)
        try:
            test_seeds = runner.SUPPORT_SEEDS * 4
            rows = [evaluate(b, a, s, ledger, True) for s in test_seeds]
            means[e] = {m: (1.0, 1.0) for m in sel.MODES}
            for mode in sel.MODES[3:5]:
                for q, s in enumerate(test_seeds):
                    donor = donors(rows, q, a.max_steps)
                    assert donor[0] == rows[(q + 1) % 16].observations[0]
                    alt = evaluate(b, a, s, ledger, True, mode, donor)
                    assert differences(rows[q], alt) == (0.0, 0.0)
                means[e][mode] = (0.0, 0.0)
        finally:
            a.close()
    assert sel.causal_status(means)[0] == "UNVERIFIED"


def test_selection() -> None:
    rows = stats()
    assert sel.select(rows) == mp.DAG
    rows[mp.DAG]["mean_sd"] = 1.0
    assert sel.select(rows) == mp.AST
    for arm in sel.ORDER:
        rows[arm]["eligible"] = False
    with pytest.raises(ir.Fault, match="NO_SURVIVING"):
        sel.select(rows)
    rows[mp.SA]["Q_mean"] = 3
    with pytest.raises(ir.Fault, match="WEAK_BASELINE_SCORE"):
        sel.select(rows)
    assert sel.baseline([[0.0, 2.0] * 8, [2.0, 0.0] * 8]) == 1.0
    assert sel.scale(-1.0, 0.0, 10.0) == -10.0
    with pytest.raises(ir.Fault):
        sel.scale(1, 0, 0)


def test_wiring_cells() -> None:
    assert wa.cell(0, 0) == "CELL_INCONCLUSIVE"
    assert (
        wa.aggregate_cells([dict(status=wa.cell(0, 0)), dict(status=wa.cell(1, 0))])
        == "WIRING_FAIL"
    )
    assert wa.transform((3.0, 3.0, 2.0), "SHUFFLE") == (2.0, 3.0, 3.0)
    assert mp.rank((2.0, 2.0, 0.0)) == (0, 1, 2)
    assert not wa.informative_case((1.0, 1.0), "SHUFFLE")
    assert not wa.informative_case((3.0, 2.0), "CONST")


def test_guard_inputs(tmp_path: Path) -> None:
    g = iso.Guard("pilot", tmp_path)
    g.check_path(tmp_path / iso.CAL)
    g.check_path(tmp_path / iso.PIL, True)
    for file in (iso.MAN, iso.FRO, iso.REP):
        with pytest.raises(iso.Violation):
            g.check_path(tmp_path / file)
    with pytest.raises(iso.Violation):
        g.check_path(tmp_path / "dummy_sealed.json")
    assert not iso.forbidden("scripts.m2_b1_gym")
    assert iso.forbidden("scripts.m2_b1.dummy")


def test_oe_state() -> None:
    a = Adapter(C)
    try:
        probe = mp.probes(a)
        costs = ir.BudgetLedger()
        pruning = mp.Pruning()
        g = mp.genome(mp.num(0))
        b = mp.lower(g)
        assert not pruning.prune(0, b, probe, costs)
        assert not pruning.prune(1, mp.lower((mp.num(1), *g[1:])), probe, costs)
        assert not pruning.prune(2, mp.lower((*g[:4], mp.inp(5), *g[5:])), probe, costs)
        assert pruning.audit(a, costs)["audit_probe_16_mismatch_rate"] is None
        assert pruning.prune(3, b, probe, costs)
        audit = pruning.audit(a, costs)
        assert (
            audit["indices"] == [(0, 3)]
            and audit["audit_probe_16_mismatch_rate"] == 0.0
        )
    finally:
        a.close()


INVALID = "GENERATOR_INVALID_CANDIDATE"


def counts(costs: ir.BudgetLedger) -> tuple[int, int, int, int]:
    return (
        costs.synthesized_candidates,
        costs.actual_episode_evals,
        costs.actual_env_resets,
        costs.invalid_candidates,
    )


def test_a1a_generation_failure_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes = make_reports(tmp_path)
    # Run the first feedback trial first so the aggregate is directly comparable.
    monkeypatch.setattr(runner, "TRACK1", (mp.SA,))
    batch, lower = mp.Policy.batch, mp.lower
    histories: list[list[mp.Genome]] = []
    proposals: list[mp.Genome] = []
    errors: list[type[ir.InvalidCandidateFault]] = []

    def observe(
        policy: mp.Policy, state: mp.Decision, history: list[mp.Genome]
    ) -> list[mp.Genome]:
        if state.parents:
            assert len(history) == 8 and counts(policy.ledger) == (8, 32, 32, 0)
            histories.append(history)
            policy.r.seed(1)
        return batch(policy, state, history)

    def invalid(x: mp.Term, r: Random, d: int, mate: mp.Genome | None) -> mp.Term:
        assert x.kind == "S"
        return mp.term("lt", mp.inp(0), mp.inp(1))

    def inspect(g: mp.Genome) -> ir.Block:
        proposals.append(g)
        try:
            return lower(g)
        except ir.InvalidCandidateFault as exc:
            errors.append(type(exc))
            raise

    monkeypatch.setattr(mp.Policy, "batch", observe)
    monkeypatch.setattr(mp, "fresh", lambda r, d: mp.genome(mp.num(1)))
    monkeypatch.setattr(mp, "mutate", invalid)
    monkeypatch.setattr(mp, "lower", inspect)
    assert runner.search is wa.search
    assert runner.main(iso.Guard("run", tmp_path), *hashes) == 1
    doc = json.loads((tmp_path / iso.REP).read_bytes())
    assert len(histories) == 1 and len(histories[0]) == 8
    assert len(proposals) == 1 and proposals[0][6].kind == "B"
    assert errors == [ir.InvalidCandidateFault]
    key = runner.label(mp.SA, C, 0)
    assert list(doc["trials"]) == [key]
    trial = doc["trials"][key]
    assert trial == doc["ledgers"]["search_ledger"]
    assert counts(runner.SearchLedger(**trial)) == (9, 32, 32, 1)
    assert doc["primary_error"] == INVALID
    assert doc["comparison_validity"] == "INVALID_PARITY_OR_GENERATOR"
    assert doc["phase2"] == doc["selection_result"] == "NOT_RUN"
    assert doc["phase1_frozen_sha256"] is None and "query" not in doc


@pytest.mark.parametrize(
    "bad",
    [
        mp.Term("input", "S", data=8),
        mp.Term("input", "S", data=4),
        mp.Term("input", "S", data=True),
    ],
)
def test_a1b_bad_input(monkeypatch: pytest.MonkeyPatch, bad: mp.Term) -> None:
    monkeypatch.setattr(mp, "fresh", lambda r, d: mp.genome(bad))
    costs = ir.BudgetLedger()
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        with pytest.raises(ir.InvalidCandidateFault, match=INVALID) as error:
            wa.search(mp.RANDOM, a, runner.SUPPORT_SEEDS, 0, costs, n=8)
    assert type(error.value) is ir.InvalidCandidateFault
    assert counts(costs) == (8, 0, 0, 1)


@pytest.mark.parametrize("source", ["project", "scalar"])
def test_a1c_nonfinite_after_batch(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    costs = ir.BudgetLedger()
    action = mp.term("add", mp.num(1), mp.num(2))
    monkeypatch.setattr(mp, "fresh", lambda r, d: mp.genome(action))
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        calls: list[str] = []
        project, scalar = a.project, ir.scalar

        def checked_project(raw: float) -> int | list[float]:
            calls.append("project")
            assert raw == 3.0
            return project(math.nan)

        def checked_scalar(raw: float) -> float:
            calls.append("scalar")
            return scalar(raw)

        monkeypatch.setattr(a, "project", checked_project)
        monkeypatch.setattr(ir, "scalar", checked_scalar)
        if source == "scalar":
            monkeypatch.setitem(ir.OPS, "add", ("SS", "S", lambda x, y: math.inf))
        with pytest.raises(ir.InvalidCandidateFault, match=INVALID) as error:
            wa.search(mp.RANDOM, a, runner.SUPPORT_SEEDS, 0, costs, n=8)
    assert type(error.value) is ir.InvalidCandidateFault
    assert calls == (["scalar"] if source == "scalar" else ["scalar", "project"])
    assert counts(costs) == (8, 0, 1, 1)
    assert costs.attempted_steps == 0


@pytest.mark.parametrize(
    "fault",
    [
        ir.OpsLimitExceeded(),
        ir.Fault("ENV_NON_FINITE"),
        ir.Fault("PARITY_BROKEN"),
        iso.Violation("dummy"),
    ],
)
@pytest.mark.parametrize("generation", [True, False])
def test_a1d_other_faults(
    monkeypatch: pytest.MonkeyPatch, fault: Exception, generation: bool
) -> None:
    def fail(*args: object, **kwargs: object) -> Never:
        raise fault

    if generation:
        monkeypatch.setattr(mp.Policy, "batch", fail)
    else:
        monkeypatch.setattr(wa, "evaluate", fail)
    costs = ir.BudgetLedger()
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        with pytest.raises(type(fault)) as caught:
            wa.search(mp.SA, a, runner.SUPPORT_SEEDS, 0, costs, n=8)
    assert caught.value is fault
    assert costs.invalid_candidates == 0


def chain(n: int) -> mp.Term:
    x = mp.term("abs", mp.inp(1))
    for _ in range(n):
        x = mp.term("let", x)
    return x


def test_structural_fault_before_size(monkeypatch: pytest.MonkeyPatch) -> None:
    parent = mp.lower(mp.genome(chain(47)))
    nodes = (*parent.nodes, ir.Node("let", (55,)))
    outputs = (*parent.outputs[:6], 56)
    with pytest.raises(ir.SizeLimitExceeded, match=INVALID):
        ir.validate(ir.Block(nodes, outputs))

    def forbidden(*args: object) -> Never:
        pytest.fail("size measured before structural validation")

    monkeypatch.setattr(ir, "measure_ir_structure", forbidden)
    for node in (
        ir.Node("lt", (0, 1)),
        ir.Node("add", (0, 4)),
        ir.Node("abs", (57,)),
        ir.Node("unknown"),
        ir.Node("S", literal=math.nan),
        ir.Node("S", literal=True),
        ir.Node("mul", (1,)),
    ):
        with pytest.raises(ir.InvalidCandidateFault, match=INVALID) as caught:
            ir.validate(ir.Block((*nodes, node), (*outputs[:6], 57)))
        assert type(caught.value) is ir.InvalidCandidateFault


@pytest.mark.parametrize("shared", [False, True], ids=["B-1", "B-2"])
def test_a1d_a2_dag_repair(monkeypatch: pytest.MonkeyPatch, shared: bool) -> None:
    root = chain(47)
    parent = mp.genome(root)
    if shared:
        parent = (root, *parent[1:])
    costs = ir.BudgetLedger()
    sizes: list[tuple[int, int]] = []
    errors: list[type[ir.InvalidCandidateFault]] = []
    measure, edit, lower = ir.measure_ir_structure, mp.edit, mp.lower

    def record(b: ir.Block, depth: int = 0) -> dict[str, Any]:
        stats = measure(b, depth)
        sizes.append((stats["N_uniq"], stats["N_tree"]))
        return stats

    record(lower(parent))

    def first_edit(
        g: mp.Genome, r: Random, d: int, dag: bool, mate: mp.Genome
    ) -> mp.Genome:
        assert dag and g == parent and counts(costs) == (9, 32, 32, 0)
        # Reproduce a real root-to-abs path and add(x, input 0) without stubbing RNG.
        r.seed(15931)
        states: list[tuple[object, dict[str, int]]] = []
        proposals: list[mp.Genome] = []

        def snapshot() -> tuple[object, dict[str, int]]:
            return r.getstate(), asdict(costs)

        def inspect(candidate: mp.Genome) -> ir.Block:
            states.append(snapshot())
            proposals.append(candidate)
            try:
                return lower(candidate)
            except ir.InvalidCandidateFault as exc:
                errors.append(type(exc))
                raise

        with monkeypatch.context() as patch:
            patch.setattr(ir, "measure_ir_structure", record)
            patch.setattr(mp, "lower", inspect)
            result = edit(g, r, d, dag)
        assert all(state == snapshot() for state in states)
        assert len(states) == (3 if shared else 2)
        x = mp.term("abs", mp.inp(1))
        assert proposals[0] == mp.redirect(g, x, mp.term("add", x, mp.inp(0)))
        assert proposals[1] == (*g[:6], mp.splice(root, (0,) * 47, mp.inp(1)))
        assert result == proposals[-1]
        if shared:
            assert result == (*g[:6], mp.inp(0))
        monkeypatch.setattr(mp, "edit", edit)
        return result

    monkeypatch.setattr(mp, "fresh", lambda r, d: parent)
    monkeypatch.setattr(mp, "edit", first_edit)
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        trace = wa.search(mp.DAG, a, runner.SUPPORT_SEEDS, 0, costs, n=16)
    assert len(trace.candidates) == 16 and counts(costs) == (16, 64, 64, 0)
    assert errors == [ir.SizeLimitExceeded] * (2 if shared else 1)
    assert sizes == (
        [(48, 103), (49, 107), (95, 102), (48, 55)]
        if shared
        else [(48, 55), (49, 57), (47, 54)]
    )


@pytest.mark.parametrize("op", ["lt", "gt"])
def test_c1_boolean_edit(op: str) -> None:
    a, b = mp.inp(0), mp.inp(1)
    comparison = mp.term(op, a, b)
    action = mp.term("if_else", comparison, mp.num(1), mp.num(-1))
    parent = mp.genome(action)
    seen: set[mp.Term] = set()
    for seed in range(512):
        result = mp.edit(parent, Random(seed), 4)
        if result[6].op == "if_else":
            seen.add(result[6].args[0])
    assert mp.term("gt" if op == "lt" else "lt", a, b) in seen
    assert mp.term(op, b, a) in seen
    assert any(all(c.args for c in t.args) for t in seen)


def scalar_edit(x: mp.Term, u: float, *extra: float) -> mp.Term:
    r = Random(31)
    with (
        patch.object(r, "random", side_effect=(0.0, u, *extra)) as draw,
        patch.object(r, "choice", side_effect=lambda seq: seq[0]),
    ):
        result = mp.edit(mp.genome(x), r, 4)[6]
        assert draw.call_count == 2 + len(extra)
    assert result.kind == "S"
    return result


@pytest.mark.parametrize(
    "leaf", [mp.num(3), mp.inp(2), mp.axis(0), mp.term("to_s", mp.inp(7))]
)
def test_c1_no_scalar_child(leaf: mp.Term) -> None:
    wrapped = scalar_edit(leaf, 0.3)
    assert wrapped.op == "add" and wrapped.args[0] == leaf
    if leaf.op != "S":
        assert scalar_edit(leaf, 0.1) == wrapped


def test_c1_scalar_children_and_fallback() -> None:
    a, b = mp.inp(1), mp.inp(2)
    branch = mp.term("if_else", mp.term("lt", a, b), a, b)
    for x in (branch, mp.term("add", a, b)):
        assert scalar_edit(x, 0.3) == a
    assert scalar_edit(branch, 0.1).args[0] == branch
    assert scalar_edit(mp.term("abs", a), 0.1) == mp.term("let", a)
    assert scalar_edit(mp.term("let", a), 0.1) == mp.term("abs", a)


@pytest.mark.parametrize("op", mp.BINARY)
def test_c1_binary_edit(op: str) -> None:
    a, b = mp.inp(1), mp.inp(2)
    x = mp.term(op, a, b)
    other = scalar_edit(x, 0.1, 0.49)
    assert other.op in set(mp.BINARY) - {op} and other.args == (a, b)
    assert scalar_edit(x, 0.1, 0.5) == mp.term(op, b, a)


def test_c1_active_cycles() -> None:
    g = mp.genome(mp.inp(0))
    assert mp.active_slots(g) == {0}
    assert mp.active_slots((mp.inp(1), mp.inp(0), *g[2:])) == {0, 1}
    assert mp.active_slots(mp.genome(mp.axis(0))) == set()


@pytest.mark.parametrize("value", [1e12, -1e12, -3.0, 0.0])
def test_c1_bounded_perturbations(value: float) -> None:
    expected = [value * k for k in (-1.0, 0.5, 2.0)] + [
        value + k for k in (-1.0, -0.5, 0.5, 1.0)
    ]
    for i, raw in enumerate(expected):
        r = Random(0)
        with (
            patch.object(r, "random", return_value=0.1),
            patch.object(r, "choice", side_effect=lambda seq: seq[i]),
        ):
            y = mp.mutate(mp.num(value), r, 4, None)
        assert y == mp.num(max(-1e6, min(1e6, raw)))
        assert isinstance(y.data, float) and math.isfinite(y.data)


@pytest.mark.parametrize("env", [C, P])
@pytest.mark.parametrize("seed", runner.SEARCH_SEEDS)
def test_c2_prepruning_stream(env: str, seed: int) -> None:
    with ExitStack() as stack:
        a = runner.open_envs(stack)[env]
        d = a.obs_dim
        points = mp.probes(a)
        plain = mp.Policy(mp.ENUM, d, seed, points, ir.BudgetLedger())
        oe = mp.Policy(mp.OE, d, seed, points, ir.BudgetLedger())
        stream = oe.enum
        seen: list[tuple[int, mp.Genome]] = []

        def observe() -> Iterator[tuple[int, mp.Genome]]:
            for item in stream:
                seen.append(item)
                yield item

        oe.enum = observe()
        history: list[mp.Genome] = []
        for _ in range(32):
            history.extend(oe.batch(mp.Decision(), history))
        assert len(history) == 256
        assert len(seen) == oe.ledger.synthesized_candidates
        assert seen == list(islice(plain.enum, len(seen)))
        atoms = [mp.axis((i + seed) % d) for i in range(d)] + [
            mp.num(-1),
            mp.num(1),
            mp.inp(0),
            mp.axis(0, 4),
            mp.term("to_s", mp.inp(7)),
        ]
        offset = 0
        for level in count(1):
            for i, x in enumerate(atoms):
                if offset >= len(seen):
                    return
                b = atoms[(i + level) % len(atoms)]
                c = mp.axis((i + 1 + seed) % d)
                shared = mp.term("let", mp.term("add", x, c))
                branch = seen[offset][1][6]
                assert branch.op == "if_else" and branch.args[1:] == (shared, b)
                expected = [
                    mp.genome(branch),
                    (
                        shared,
                        branch,
                        mp.inp(2),
                        mp.inp(3),
                        mp.term("vec_set", mp.inp(4), mp.integer(0), x),
                        mp.term("vec_set", mp.inp(5), mp.integer(1), c),
                        mp.term("add", branch, mp.inp(1)),
                    ),
                    mp.genome(mp.term("sub", mp.num(0), x)),
                    mp.genome(mp.term("sub", mp.num(0), shared)),
                ]
                for op in ("add", "sub", "mul", "min", "max", "safe_div"):
                    expected.extend(mp.genome(mp.term(op, t, b)) for t in (x, shared))
                chunk = seen[offset : offset + 16]
                assert chunk == list(enumerate(expected[: len(chunk)], offset))
                offset += 16
            atoms.append(mp.term("sub", atoms[level % len(atoms)], atoms[0]))


def test_perturb_collision() -> None:
    a, b = mp.num(999999.5), mp.num(999999.9)
    g = mp.genome(mp.term("add", mp.term("add", a, b), mp.term("add", a, mp.num(-999999.9))))
    with patch.object(Random, "gauss", side_effect=[1.0, 1.0, -1.0]) as draw:
        changed = mp.perturb(g, Random(0), 0.5)
    assert draw.call_count == 3
    assert [t.data for _, t in mp.paths(changed[6]) if t.op == "S"] == [1e6, 1e6, 1e6, -1e6]
    before = ir.measure_ir_structure(mp.lower(g))
    after = ir.measure_ir_structure(ir.validate(mp.lower(changed)))
    assert before["types"] == after["types"] == ir.OUTPUTS
    assert before["N_tree"] == after["N_tree"] <= 4096
    assert after["N_uniq"] < before["N_uniq"] <= 48


@pytest.mark.parametrize("has_constant", [False, True])
def test_single_elite_batch(has_constant: bool) -> None:
    p = mp.Policy(mp.SA, 3, 0, (), ir.BudgetLedger())
    parent = mp.genome(mp.num(1) if has_constant else mp.inp(0))
    with (
        patch.object(mp, "edit", return_value=mp.genome(mp.num(3))) as edit,
        patch.object(mp, "fresh") as fresh,
        patch.object(mp, "perturb", wraps=mp.perturb) as perturb,
        patch.object(p.r, "gauss", return_value=0.5),
    ):
        batch = p.batch(mp.Decision((1,), sigma=0.3), [mp.genome(mp.num(9)), parent])
    fresh.assert_not_called()
    assert edit.call_count == (4 if has_constant else 8)
    assert all(c.args[0] is parent for c in edit.call_args_list)
    assert perturb.call_count == 8
    assert all(c.args[1:] == (p.r, 0.3) for c in perturb.call_args_list)
    assert [g[6].data for g in batch] == [3.5] * 4 + [1.5 if has_constant else 3.5] * 4


def test_single_elite_strict_improvement() -> None:
    p = mp.Policy(mp.SA, 3, 0, (), ir.BudgetLedger())
    scores = (0.0, 1.0) + (0.0,) * 6
    state = p.decide(scores, mp.Decision(), 0.0)
    assert (state.parents, state.best_score) == ((1,), 1.0)
    for score in (0.99, 1.0):
        scores += (score,) * 8
        state = p.decide(scores, state, 0.0)
        assert (state.parents, state.best_score) == ((1,), 1.0)
    state = p.decide(scores + (1.5, 2.0) + (0.0,) * 6, state, 0.0)
    assert (state.parents, state.best_score) == ((25,), 2.0)


@pytest.mark.parametrize("arm", [mp.AST, mp.DAG])
@pytest.mark.parametrize("has_constant", [False, True])
def test_hybrid_batch(arm: str, has_constant: bool) -> None:
    p = mp.Policy(arm, 3, 0, (), ir.BudgetLedger())
    parent = mp.genome(mp.num(1) if has_constant else mp.inp(0))
    with (
        patch.object(mp, "edit", return_value=mp.genome(mp.num(3))) as edit,
        patch.object(mp, "fresh", return_value=mp.genome(mp.num(9))) as fresh,
        patch.object(p.r, "gauss", return_value=0.5) as draw,
    ):
        batch = p.batch(mp.Decision((0, 0), sigma=0.3), [parent])
    assert edit.call_count == (4 if has_constant else 6)
    assert fresh.call_count == 2 and draw.call_count == 6
    assert all(c.args == (0.0, 0.3) for c in draw.call_args_list)
    assert [g[6].data for g in batch] == [3.5] * 4 + [1.5 if has_constant else 3.5] * 2 + [9.0] * 2


@pytest.mark.parametrize("arm", mp.FEEDBACK)
def test_sigma_adaptation(arm: str) -> None:
    p = mp.Policy(arm, 3, 0, (), ir.BudgetLedger())
    scores = (1.0,) * 8
    first = p.decide(scores, mp.Decision(), 0.5)
    assert (first.sigma, first.best_score) == (1.0, 1.0)
    second = p.decide(scores + (2.0,) * 3 + (1.0,) * 5, first, 0.5)
    assert second.sigma == pytest.approx(math.exp(0.6 * (3 / 8 - 0.2)))
    assert second.best_score == 2.0
    assert p.decide(scores * 2, replace(first, sigma=0.02), 0.5).sigma == 0.02
    assert p.decide(scores + (2.0,) * 8, replace(first, sigma=3.0), 0.5).sigma == 3.0


def increasing_reward(
    b: ir.Block, a: Adapter, s: int, costs: ir.BudgetLedger, limit: int
) -> runner.Episode:
    costs.actual_env_resets += 1
    costs.actual_episode_evals += 1
    return runner.Episode(float(costs.actual_episode_evals), (), ())


def test_strict_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wa, "evaluate", increasing_reward)
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        ledgers = runner.Ledgers()
        search, audit = ledgers.search_ledger, ledgers.wiring_audit_ledger
        trace = wa.search(mp.AST, a, runner.SUPPORT_SEEDS, 0, search)
        assert len(trace.snapshots) == 31
        assert search.actual_episode_evals == search.actual_env_resets == 1024
        assert search.synthesized_candidates == search.evaluated_candidates == 256
        before = asdict(search)

        def inspect(t: wa.Trace) -> list[dict[str, Any]]:
            return wa.inspect_trace(mp.AST, t, a, 0, audit)

        for i, snap in enumerate(trace.snapshots, 1):
            assert list(map(mp.lower, snap.actual_next_batch)) == trace.candidates[8*i:8*i+8]
        assert wa.aggregate_cells(inspect(trace)) == "WIRING_PASS"
        assert audit.synthesized_candidates == 31 * 8 * 3
        assert audit.actual_episode_evals == audit.actual_env_resets == 0
        short = replace(trace, snapshots=trace.snapshots[:-1])
        assert wa.aggregate_cells(inspect(short)) == "WIRING_FAIL"
        bad = replace(trace.snapshots[-1], actual_next_batch=(mp.genome(mp.num(123456)),) * 8)
        assert wa.aggregate_cells(inspect(replace(trace, snapshots=[*short.snapshots, bad]))) == "WIRING_FAIL"

        def record_only(self: mp.Policy, scores: tuple[float, ...], old: mp.Decision, u: float) -> mp.Decision:
            point = trace.snapshots[len(scores) // 8 - 1]
            return point.actual if scores == point.truth else replace(point.actual, best_score=-1.0)

        monkeypatch.setattr(mp.Policy, "decide", record_only)
        rows = [row for row in inspect(trace) if row["process"] == "SEARCH_WIRING"]
        assert len(rows) == 2
        assert all(row["informative_count"] > 0 and row["diff_count"] == 0 for row in rows)
        assert asdict(search) == before


@pytest.mark.parametrize("arm", [mp.ENUM, mp.OE])
@pytest.mark.parametrize("cap", [None, 10**9])
def test_completed_candidates(arm: str, cap: int | None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wa, "evaluate", increasing_reward)
    costs = runner.SearchLedger()
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        trace = wa.search(arm, a, runner.SUPPORT_SEEDS, 0, costs, cap=cap)
    assert len(trace.candidates) == costs.evaluated_candidates == 256
    assert costs.unfinished_candidates == 0
    assert costs.synthesized_candidates == costs.evaluated_candidates + costs.pruned_candidates
    if arm == mp.ENUM:
        assert costs.pruned_candidates == costs.oe_probe_calls == 0
    else:
        assert costs.pruned_candidates == len(trace.pruning.pairs) > 0
        assert costs.oe_probe_calls == costs.synthesized_candidates * 8


@pytest.mark.parametrize("arm", [mp.ENUM, mp.OE])
def test_unfinished_candidates(arm: str) -> None:
    costs = runner.SearchLedger()
    with ExitStack() as stack:
        a = runner.open_envs(stack)[C]
        cap = 1
        if arm == mp.OE:
            # Finish the first fingerprint, then interrupt the second.
            first = next(mp.enumerate_terms(a.obs_dim, 0))
            cap += len(mp.lower(first).nodes) * len(mp.probes(a))
        with pytest.raises(ir.Fault, match="NO_COMPLETE_CANDIDATE"):
            wa.search(arm, a, runner.SUPPORT_SEEDS, 0, costs, cap=cap)
    assert costs.total_ir_ops == cap
    assert costs.evaluated_candidates == costs.pruned_candidates == 0
    assert costs.unfinished_candidates == (2 if arm == mp.OE else 8)
    assert costs.actual_env_resets == (0 if arm == mp.OE else 1)
    assert costs.oe_probe_calls == (9 if arm == mp.OE else 0)
    assert costs.synthesized_candidates == (
        costs.evaluated_candidates + costs.pruned_candidates + costs.unfinished_candidates
    )
