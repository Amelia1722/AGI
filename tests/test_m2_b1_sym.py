from __future__ import annotations

import json
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import fmean
from typing import Any

import pytest

from scripts.m2_b1_sym import adapters as ad, isolation as iso, run_b1_sym_experiment as r
from scripts.m2_core import ir_spec as ir, meta_policy as mp, runtime, selection as sel
from scripts.m2_core import wiring_audit as wa


@pytest.mark.parametrize("name", ["CALIB_SEEDS", "SUPPORT_SEEDS", "QUERY_SEEDS", "SEARCH_SEEDS"])
def test_seed_contract(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    r.validate_seeds()
    groups = (r.CALIB_SEEDS, r.SUPPORT_SEEDS, r.QUERY_SEEDS, r.SEARCH_SEEDS)
    assert tuple(map(len, groups)) == (16, 8, 16, 3)
    assert len(set().union(*groups)) == 43
    original = getattr(r, name)
    other = r.SEARCH_SEEDS if name != "SEARCH_SEEDS" else r.SUPPORT_SEEDS
    for changed in (original[:-1], original[:-1] + original[:1], original[:-1] + other[:1]):
        monkeypatch.setattr(r, name, changed)
        with pytest.raises(ir.Fault, match="PARITY_BROKEN"):
            r.registration(iso.Guard("calib"))


def test_tracks() -> None:
    assert r.TRACK1 == (mp.RANDOM, mp.SA, mp.AST, mp.DAG, mp.ENUM) == mp.ARMS[:5]
    assert r.T2 == (mp.OE, mp.ENUM + "_2b", mp.OE + "_2b")
    assert len(set(r.TRACK1 + r.T2)) == 8
    assert (r.TRACK1_ROUNDS, r.TRACK1_CANDIDATES, r.PILOT_FACTOR) == (32, 256, 16)


def test_empty_and_invalid_parity() -> None:
    costs = runtime.SearchLedger()
    with pytest.raises(ir.Fault, match="PARITY_BROKEN"):
        wa.search(mp.RANDOM, ad.Adapter(ad.SYMBOLIC), (), 0, costs)
    assert costs == runtime.SearchLedger()
    for n in (0, -1):
        with pytest.raises(ir.Fault, match="PARITY_BROKEN"):
            runtime.parity(costs, 0, n)
    costs.synthesized_candidates = 1
    costs.actual_env_resets = costs.actual_episode_evals = 4
    runtime.parity(costs, 1)
    with pytest.raises(ir.Fault, match="PARITY_BROKEN"):
        runtime.parity(costs, 1, 8)


@pytest.mark.parametrize("arm", r.TRACK1)
@pytest.mark.parametrize("n,expected", [(16, 128), (256, 2048)])
def test_track1_budget(arm: str, n: int, expected: int) -> None:
    ledger = runtime.SearchLedger()
    a = ad.Adapter(ad.OSCILLATOR)
    trace = wa.search(arm, a, r.SUPPORT_SEEDS, 0, ledger, n)
    assert ledger.actual_episode_evals == ledger.actual_env_resets == expected
    assert ledger.synthesized_candidates == ledger.evaluated_candidates == n
    assert ledger.attempted_steps == ledger.succeeded_steps == expected * 40
    assert len(trace.snapshots) == (n // 8 - 1 if arm in mp.FEEDBACK else 0)


@pytest.mark.parametrize("env", ad.ENV_INDEX)
def test_dynamics(env: str) -> None:
    a = ad.Adapter(env)
    seed = r.CALIB_SEEDS[0]
    costs = ir.BudgetLedger()
    ep = a.episode(lambda x, t: 5.0, seed, costs, True)
    assert ep == a.episode(lambda x, t: 5.0, seed, costs, True)
    assert len(ep.actions) == len(ep.observations) == a.max_steps
    rng = Random(seed)
    if env == ad.SYMBOLIC:
        inputs = tuple((rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(32))
        assert ep.observations == inputs
        assert ep.reward == pytest.approx(-sum(
            min(36, (5 - (x**3 - 2.5*x*y + y*y + 0.5*x))**2) for x, y in inputs
        ))
    else:
        target = (rng.uniform(-1, 1), rng.uniform(-1, 1))
        p, v = target[0] + rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
        assert ep.actions == (4.0,) * 40
        loss = 0.0
        for t, (error, goal) in enumerate(ep.observations):
            assert goal == target[t // 20] and error == pytest.approx(p - goal)
            loss += min(25, error**2 + v**2 + 0.32)
            v += 0.35 * (4 - p)
            p += 0.35 * v
        assert ep.reward == pytest.approx(-loss)
    for invalid in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ir.Fault, match="ENV_NON_FINITE"):
            a.episode(lambda x, t: invalid, seed, costs)


def test_stateful_gate() -> None:
    rows = {e: {m: (1.0, None if i < 2 else 1.0) for i, m in enumerate(sel.MODES)}
            for e in ad.ENV_INDEX}
    static = rows[ad.SYMBOLIC]
    static[sel.MODES[5]] = (0.0, 0.0)
    required = (ad.OSCILLATOR,)
    assert sel.causal_status(rows) == ("VERIFIED", "UNOBSERVED")
    assert sel.causal_status(rows, required) == ("VERIFIED", "OBSERVED")
    for bad in ((), ("missing",)):
        with pytest.raises(ir.Fault, match="CAUSAL_AUDIT_ERROR"):
            sel.causal_status(rows, bad)
    for mode in sel.MODES[:5]:
        saved = static[mode]
        static[mode] = (0.0, saved[1])
        assert sel.causal_status(rows, required)[0] == "UNVERIFIED"
        static[mode] = saved
    rows[ad.OSCILLATOR][sel.MODES[5]] = (1.0, 0.0)
    assert sel.causal_status(rows, required)[1] == "UNOBSERVED"
    static[sel.MODES[5]] = (0.0, float("nan"))
    with pytest.raises(ir.Fault, match="CAUSAL_AUDIT_ERROR"):
        sel.causal_status(rows, required)


@pytest.mark.parametrize("source", [
    "import numpy as n", "from gymnasium import spaces", "from scripts.m2_b1_gym import adapter",
    "import sandbox_outputs.tmp_proto", "from ..external import x", "from .foo import REF_CONTROL_IR as f",
    "a.REF_CONTROL_IR()", "from scripts.m2_b1_sym import adapters", "import outer_proposer",
])
def test_static_boundary(source: str) -> None:
    with pytest.raises(iso.Violation):
        iso.audit_source(source, core=True)


def test_artifact_scope(tmp_path: Path) -> None:
    iso.audit_sources()
    assert iso.OUT == iso.ROOT / "sandbox_outputs/m2_b1_sym_v1"
    assert all(name.startswith("b1_sym_v1_") for name in (iso.CAL, iso.PIL, iso.MAN, iso.FRO, iso.REP))
    g = iso.Guard("pilot", tmp_path)
    g.check_path(tmp_path / iso.CAL)
    g.check_path(tmp_path / iso.PIL, True)
    for name in (iso.MAN, iso.REP, "dummy_sealed.json"):
        with pytest.raises(iso.Violation):
            g.check_path(tmp_path / name)
    with pytest.raises(iso.Violation):
        g.check_path(tmp_path / iso.CAL, True)
    g.close_inputs()
    with pytest.raises(iso.Violation):
        g.check_path(tmp_path / iso.CAL)
    g.save(iso.PIL, b"test")
    with pytest.raises(FileExistsError):
        iso.Guard("pilot", tmp_path).save(iso.PIL, b"replacement")
    assert (tmp_path / iso.PIL).read_bytes() == b"test"


def test_query_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    # Synthetic signals only. Never evaluate the reserved episodes in tests.
    seen: list[tuple[int, ...]] = []

    def refs(a: ad.Adapter, seeds: tuple[int, ...], costs: ir.BudgetLedger) -> r.Data:
        seen.append(seeds)
        return {"base": -20.0 if a.e == ad.SYMBOLIC else -40.0}

    def synthetic(block: ir.Block, a: ad.Adapter, seed: int, costs: ir.BudgetLedger,
                  record: bool) -> runtime.Episode:
        assert seed in r.QUERY_SEEDS and record
        return runtime.Episode(-10.0, (), ())

    monkeypatch.setattr(r, "references", refs)
    monkeypatch.setattr(r, "reference_score", lambda *args: {})
    monkeypatch.setattr(r, "evaluate", synthetic)
    block = asdict(mp.lower(mp.genome(mp.num(0))))
    row = dict(ir=block, sha256=ir.digest(ir.canonical(block)), has_candidate=True)
    frozen = {r.label(arm, e, s): row for arm in r.TRACK1 + r.T2
              for e in ad.ENV_INDEX for s in r.SEARCH_SEEDS}
    result: r.Data = dict(trials={k: {"total_ir_ops": 1} for k in frozen})
    with ExitStack() as stack:
        traces = r.query(r.open_envs(stack), frozen, ir.BudgetLedger(), result,
                         {arm: True for arm in mp.ARMS})
    assert seen == [r.QUERY_SEEDS] * 2
    assert len(traces) == 48
    for stats in result["stats"].values():
        assert stats["Q_e"] == {ad.SYMBOLIC: 50.0, ad.OSCILLATOR: 75.0}
        assert stats["Q_mean"] == 62.5


def test_chain(tmp_path: Path) -> None:
    script = """
import sys
from pathlib import Path
from scripts.m2_b1_sym.isolation import Guard
mode, path, *args = sys.argv[1:]
g = Guard(mode, Path(path))
g.install()
from scripts.m2_b1_sym import run_b1_sym_experiment as r
if mode == 'run':
    # Exercise the manifest/freeze chain, stop before accessing Query.
    r.phase_one = lambda *args: {}
    def stop(*args):
        raise r.Fault('BASELINE_INELIGIBLE')
    r.wiring = stop
raise SystemExit(r.main(g, *args))
"""
    def invoke(mode: str, *hashes: str, code: int = 0) -> None:
        proc = subprocess.run([sys.executable, "-B", "-c", script, mode, str(tmp_path), *hashes],
                              cwd=iso.ROOT, capture_output=True, text=True, timeout=120)
        assert proc.returncode == code, proc.stdout + proc.stderr
        assert "_REPORT_SHA256=" in proc.stdout

    invoke("calib")
    raw = (tmp_path / iso.CAL).read_bytes()
    cal, h1 = json.loads(raw), ir.digest(raw)
    assert cal["headroom_status"] == "HEADROOM_CONFIRMED"
    assert cal["calibration_ledger"]["actual_episode_evals"] == 192
    assert cal["S_cal"][ad.SYMBOLIC] == 100.0
    assert cal["S_cal"][ad.OSCILLATOR] >= 50.0
    for e, ref in cal["references"].items():
        assert len(ref["rows"]) == 5
        assert ref["base"] == max(map(fmean, ref["rows"]))
        assert cal["S_cal"][e] == sel.scale(fmean(ref["control"]["raw"]), ref["base"], 0.0)
    invoke("pilot", h1)
    raw = (tmp_path / iso.PIL).read_bytes()
    pilot, h2 = json.loads(raw), ir.digest(raw)
    assert pilot["calib_report_sha256"] == h1 and pilot["estimated_seconds"] <= 1800
    reg = cal["prereg_hash"]
    caps = r.preflight(tmp_path, reg, h1, h2)
    for e, cap in caps.items():
        assert cap == 16 * pilot["arms"][mp.ENUM][e]["ledger"]["total_ir_ops"]
        for arm in mp.ARMS:
            trial = pilot["arms"][arm][e]
            assert trial["ledger"]["actual_episode_evals"] == 128
            assert trial["query_proxy"]["actual_episode_evals"] == 16
    for args in (("bad", h1, h2), (reg, "bad", h2), (reg, h1, "bad")):
        with pytest.raises(ir.Fault, match=r.MISMATCH):
            r.preflight(tmp_path, *args)
    pilot["B_ops_total_by_env"][ad.SYMBOLIC] += 1
    with pytest.raises(ir.Fault, match=r.GATE):
        r.check_caps(pilot)
    invoke("run", h1, h2, code=1)
    man = (tmp_path / iso.MAN).read_bytes()
    frozen = (tmp_path / iso.FRO).read_bytes()
    report = json.loads((tmp_path / iso.REP).read_bytes())
    assert report["primary_error"] == "BASELINE_INELIGIBLE"
    assert report["phase2"] == "NOT_RUN"
    assert report["manifest_sha256"] == ir.digest(man) == json.loads(frozen)["manifest_sha256"]
    assert report["phase1_frozen_sha256"] == ir.digest(frozen)
    registration = json.loads(man)["registration"]
    assert ir.digest(ir.canonical(registration)) == reg
    assert registration["normalization"]["phase2"] == "base_query"
    assert registration["normalization"]["calib"] == "base_cal"
    assert registration["version"] == "b1_sym_v1"
