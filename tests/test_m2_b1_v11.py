from __future__ import annotations

import ast
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

from scripts.m2_b1_gym import isolation as iso
from scripts.m2_b1_gym import run_b1_v11_experiment as runner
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
from scripts.m2_b1_gym import run_b1_v11_experiment as r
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
from scripts.m2_b1_gym import run_b1_v11_experiment as r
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
            for _ in range(16):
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
    assert runner.preflight(tmp_path, reg, h1, h2) == {C: 800, P: 800}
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
    out: Path, cap: int = 800, real_dependencies: bool = False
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
            B_ops_total_by_env={C: cap, P: 800},
        )
    )
    (out / iso.PIL).write_bytes(pil)
    return ir.digest(cal), ir.digest(pil)


def test_801_hash_matches(tmp_path: Path) -> None:
    h1, h2 = make_reports(tmp_path, 801, True)
    clean(
        tmp_path,
        f"""
from scripts.m2_b1_gym import run_b1_v11_experiment as r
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


@pytest.mark.parametrize("val", [True, 0, -1, 800.0, None, False])
def test_cap_types(tmp_path: Path, val: object) -> None:
    make_reports(tmp_path)
    p = json.loads((tmp_path / iso.PIL).read_bytes())
    assert runner.check_caps(p) == {C: 800, P: 800}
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
        g.check_path(iso.CODE[0] / "dummy_sealed.json")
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
