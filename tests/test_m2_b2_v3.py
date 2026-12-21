from __future__ import annotations

import json
from scripts.m2_core import wiring_audit as wa
from scripts.m2_b1_sym.adapters import REF_CONTROL_IR
from dataclasses import asdict
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
from scripts.m2_core import ir_spec as ir, meta_policy as mp, runtime as rt, selection
from scripts.m2_b2 import b2_selection as sel, isolation as iso, macro_search as ms
from scripts.m2_b2 import run_b2_v3_experiment as runner

SUP = tuple(range(9100,9108))
Q = tuple(range(9200,9216))
SEARCH = tuple(range(9300,9310))


@pytest.fixture
def dummy(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, group in zip(("CALIB_SEEDS","SUPPORT_SEEDS","QUERY_SEEDS","SEARCH_SEEDS"),
                           (tuple(range(9000,9016)),SUP,Q,SEARCH), strict=True):
        monkeypatch.setattr(iso, name, group)


def test_fixed_metadata() -> None:
    fixed = (iso.CALIB_SEEDS, iso.SUPPORT_SEEDS, iso.QUERY_SEEDS, iso.SEARCH_SEEDS)
    assert fixed == tuple(tuple(range(a,a+n)) for a,n in ((6000,16),(6100,8),(6200,16),(6300,10)))
    assert (iso.CANDIDATES, iso.ROUNDS, iso.BATCH, iso.PILOT_CANDIDATES, iso.PILOT_FACTOR) == (256,32,8,16,16)
    assert (ms.CANDIDATES, ms.PILOT_CANDIDATES, ms.SUPPORT_LEN, sel.SEARCH_LEN) == (256,16,8,10)
    assert runner.evaluation_counts() == (1792,3072)
    assert iso.OUT == iso.ROOT/"sandbox_outputs/m2_b2_v3"
    payload = iso.payload()
    assert payload["conditions"]["version"] == "b2_v3"
    assert len(payload["sources"]) == 13
    assert (ms.LEGACY_TRIALS, ms.LEGACY_MIN_PASS_SEEDS, ms.LEGACY_SEARCH_INFO_MIN) == (10, 7, 20)
    assert {k:v for k,v in payload["conditions"]["wiring"].items() if k.startswith("legacy_")} == dict(
        legacy_trials=10, legacy_min_pass_seeds=7, legacy_search_info_min=20)
    for i in range(4):
        for bad in ((), (9000,)*len(fixed[i]), SUP):
            groups = list(fixed)
            groups[i] = bad
            with pytest.raises(ir.Fault, match="PARITY_BROKEN"):
                iso.validate_seeds(tuple(groups))


@pytest.mark.parametrize("path", iso.FILES)
def test_source_change(path: str) -> None:
    original = Path.read_bytes
    expected = ir.digest(ir.canonical(iso.payload()))
    with patch.object(Path,"read_bytes",lambda p: original(p)+(b" " if p == iso.ROOT/path else b"")):
        assert ir.digest(ir.canonical(iso.payload())) != expected


@pytest.mark.parametrize("source", ["import external_package", "from ..other import x",
    "from scripts.m2_b1_sym.adapters import REF_CONTROL_IR", "a.REF_CONTROL_IR()", "eval('1')",
    "from scripts.unapproved import x", "__import__('x')"])
def test_ast(source: str) -> None:
    with pytest.raises(ir.Fault, match=iso.VIOLATION):
        iso.audit_source(source, "scripts/m2_b2/macro_search.py")


@pytest.mark.parametrize("arm", sel.ARMS)
@pytest.mark.parametrize("n", [16,256])
def test_trial(dummy: None, arm: str, n: int) -> None:
    a = iso.GuardedAdapter(sel.SYM, iso.Guard("run"))
    ledger = rt.SearchLedger()
    row = runner.trial(arm,a,SEARCH[0],ledger,n=n)
    initial = mp.Policy(mp.SA, a.obs_dim, SEARCH[0], (), ir.BudgetLedger()).batch(mp.Decision(),[])
    assert row["hashes"][:8] == [ms.fingerprint(mp.lower(g)) for g in initial]
    assert ledger.actual_episode_evals == ledger.actual_env_resets == n*8
    assert ledger.invalid_candidates == 0
    assert runner.unpack(row["ir"]) == ir.validate(runner.unpack(row["ir"]))
    if arm in (sel.ABL,sel.EVO):
        for counts in row["macro"].values():
            assert set(counts) == set(ms.METRICS)
            assert counts["opportunities"]+counts["empty_fallback"] == (n//8-1)*2
            assert counts["applied"]+counts["size_fallback"] == counts["opportunities"]


def test_metadata_only() -> None:
    books = []
    for op in ("abs","let"):
        g = list(mp.genome(mp.term(op, mp.inp(2))))
        g[2] = mp.term(op, mp.num(1. if op == "abs" else 3.))
        b = ms.Books()
        b.observe(sel.ABL, tuple(g), 1., Random(9301), 2)
        books.append(b)
    assert books[0] == books[1]
    assert ms.ResidualMeta._fields == ("eligible","node_count","delta")
    assert ms.StateMeta._fields == ("eligible","slot_idx","state_node_count","action_node_count","delta")
    for k in range(2,11):
        m = ms.random_motif(ms.StateMeta(True,2,k,k+2,1.),Random(9302),2)
        assert m.update and ms.size(m.update) == k and ms.size(m.action) == k+2
        assert mp.inp(2) in [x for _,x in mp.paths(m.action)]
        assert isinstance(mp.lower(mp.genome(m.action)), ir.Block)


def test_replay(dummy: None) -> None:
    a = iso.GuardedAdapter(sel.OSC, iso.Guard("run"))
    audit = ir.BudgetLedger()
    t = ms.search(sel.EVO,a,SUP,9300,rt.SearchLedger(),replay=audit,check_state=True)
    other = ms.search(sel.EVO,a,SUP,9300,rt.SearchLedger())
    assert t.snapshots == 31 and t.candidates == other.candidates
    assert audit.synthesized_candidates > 0 and not audit.actual_episode_evals
    assert t.info["SHUFFLE"] > 0
    const = ms.search(sel.EVO,a,SUP,9300,rt.SearchLedger(),condition="CONST")
    assert not const.books.registered
    assert ms.distance(set(),set()) == 0


@pytest.mark.parametrize("n,changes,status", [(19,19,"WIRING_INSUFFICIENT_INFO"),
    (20,15,"WIRING_FAIL"),(20,16,"WIRING_PASS"),(20,18,"WIRING_PASS")])
def test_info(n: int, changes: int, status: str) -> None:
    assert ms.boundary(n,changes) == status
    g = mp.genome(mp.inp(1))
    assert ms.dependent([(ms.STRUCT, ms.Child(g,None))]) == []


def test_swaps() -> None:
    parent = mp.genome(mp.inp(0))
    m = ms.Motif(mp.term("abs",mp.inp(2)), 2, mp.term("abs",mp.inp(2)))
    child = ms.graft(parent,0,m,Random(9300),1.,2)
    assert child.g[1] == mp.term("abs",mp.inp(1))
    assert ms.swap(child,parent,1.,2,ir.BudgetLedger())
    with patch.object(ms,"graft",side_effect=[child,child,ms.Child(parent,0)]) as fake:
        assert not ms.swap(child,parent,1.,2,ir.BudgetLedger())
        assert fake.call_count == 2


def test_macro_gates() -> None:
    rows = [dict(swaps={"any":True, **({"state":True} if i < 5 else {})},
                 distance={"CONST":1., "SHUFFLE":.5}, normal_size=1) for i in range(10)]
    assert ms.macro_pass(sel.EVO,rows,True)
    assert not ms.macro_pass(sel.EVO,rows[:-1],True)
    assert not ms.macro_pass(sel.EVO,rows+rows[:1],True)
    rows[4]["swaps"].pop("state")
    assert not ms.macro_pass(sel.ABL,rows,True)
    rows[0]["distance"]["SHUFFLE"] = .49
    assert not ms.macro_pass(sel.EVO,rows,False)
    rows[0]["swaps"]["any"] = False
    assert not ms.macro_pass(sel.ABL,rows,False)


def test_guards(dummy: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(iso,"OUT",tmp_path)
    for mode in ("calib","pilot","run"):
        a = iso.GuardedAdapter(sel.OSC, iso.Guard(mode))
        with pytest.raises(ir.Fault, match=iso.VIOLATION):
            a.baseline(Q[0],None,ir.BudgetLedger())
    old = iso.save(iso.CAL, {})
    with pytest.raises(ir.Fault, match=iso.VIOLATION):
        iso.save(iso.CAL, {"overwrite":True})
    assert old == ir.digest((tmp_path/iso.CAL).read_bytes())


@pytest.mark.parametrize("bad", [iso.CAL,iso.PIL,iso.FRO,iso.MAN,None])
def test_chain(dummy: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str | None) -> None:
    monkeypatch.setattr(iso,"OUT",tmp_path)
    payload = {"dummy":True}
    reg = ir.digest(ir.canonical(payload))
    c = iso.save(iso.CAL,dict(prereg_hash=reg,headroom_status="HEADROOM_CONFIRMED",primary_error="NONE"))
    iso.preflight("pilot",reg,c,None)
    p = iso.save(iso.PIL,dict(prereg_hash=reg,calib_report_sha256=c,time_gate="PASS",
                             track1_parity=True,estimated_seconds=1.,primary_error="NONE"))
    block = mp.lower(mp.genome(mp.inp(0)))
    best = {f"{arm}/{e}/{s}":ms.fingerprint(block) for arm in sel.ARMS for e in sel.ENVS for s in SEARCH}
    m = iso.save(iso.MAN,dict(prereg_hash=reg,prereg_payload=payload,best=best,wiring=dict.fromkeys(sel.ARMS,{})))
    f = iso.save(iso.FRO,dict(prereg_hash=reg,manifest_sha256=m,
                             candidates={k:dict(ir=asdict(block),sha256=v) for k,v in best.items()}))
    guard = iso.Guard("run")
    if bad:
        path = tmp_path/bad
        path.write_bytes(path.read_bytes()+b" ")
        with pytest.raises(ir.Fault,match=iso.MISMATCH):
            iso.preflight("run",reg,c,p)
            guard.unlock(m,f,reg)
        assert guard.allowed == SUP
    else:
        iso.preflight("run",reg,c,p)
        assert len(guard.unlock(m,f,reg)) == 100
        assert guard.allowed == Q


def stats() -> sel.Data:
    return {arm:sel.summarize({e:[x]*10 for e in sel.ENVS},True)
            for arm,x in zip(sel.ARMS,(5.,8.,8.,9.,11.),strict=True)}


@pytest.mark.parametrize("arm",sel.ARMS)
def test_ineligible(arm: str) -> None:
    data = stats()
    data[arm]["eligible"] = False
    with pytest.raises(ir.Fault,match="BASELINE_INELIGIBLE" if arm in sel.CONTROLS else "SYNTHESIS_ARM_INELIGIBLE"):
        sel.select(data)


def test_thresholds() -> None:
    data = stats()
    assert sel.select(data) == sel.EVO
    assert sel.paired(data)[sel.SA]["wins"] == 10
    for arm in (sel.SA,sel.STATIC,sel.ABL,sel.EVO):
        data = stats()
        if arm == sel.EVO:
            data[arm]["worst"] = 0.
        else:
            data[arm]["Q_mean"] += .01
        with pytest.raises(ir.Fault,match="NO_SURVIVING_SYNTHESIS_ARM"):
            sel.select(data)
    data = stats()
    data[sel.SA]["worst"] = 0
    with pytest.raises(ir.Fault,match="WEAK_BASELINE_SCORE"):
        sel.select(data)


def test_status() -> None:
    r = sel.initial()
    sel.fail(r,"NO_SURVIVING_SYNTHESIS_ARM")
    assert sel.overall(r) == "B2_VALID_NEGATIVE" and r["closed_loop_status"] == "NOT_RUN"
    for code in reversed(tuple(k for k in sel.B2_ERRORS if sel.ERROR_VALIDITY[k] != "VALID")):
        sel.fail(r,code)
        sel.fail(r,"NO_SURVIVING_SYNTHESIS_ARM")
        assert sel.overall(r) == "B2_INVALID" and r["primary_error"] == code
    r = dict(sel.initial(),winner=sel.EVO,selection_result="WINNER_SELECTED",comparison_validity="VALID")
    means = {e:dict.fromkeys(selection.MODES,(1.,1.)) for e in sel.ENVS}
    r.update(sel.causal(means))
    assert sel.overall(r) == "B2_PASS"
    means[sel.SYM][selection.MODES[2]] = (0.,1.)
    r.update(sel.causal(means))
    assert r["closed_loop_status"] == "VERIFIED" and sel.overall(r) == "B2_WINNER_CAUSAL_UNVERIFIED"
    means[sel.OSC][selection.MODES[5]] = (1.,0.)
    r.update(sel.causal(means))
    assert r["state_contribution_status"] == "UNOBSERVED"
    sel.fail(r,"CAUSAL_AUDIT_ERROR")
    assert sel.overall(r) == "B2_INVALID"
    assert all(r[k] == v for k,v in sel.unset("INVALID_EXECUTION").items())


def test_total() -> None:
    costs = rt.SearchLedger(synthesized_candidates=25600,evaluated_candidates=25600,
                            actual_episode_evals=204800,actual_env_resets=204800)
    runner.check_total(costs)
    costs.invalid_candidates = 1
    with pytest.raises(ir.Fault,match="PARITY_BROKEN"):
        runner.check_total(costs)


@pytest.fixture
def small(dummy: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def validate(groups: tuple[tuple[int, ...], ...]) -> None:
        assert groups == (tuple(range(9000,9016)), SUP[:2], Q, SEARCH[:2])
        values = [s for g in groups for s in g]
        assert len(set(values)) == len(values) == 36
        assert all(type(s) is int and 9000 <= s <= 9399 for s in values)

    original = wa.search

    def reduced(arm: str, adapter: rt.DomainAdapter, seeds: tuple[int,...], seed: int,
                ledger: ir.BudgetLedger, n: int = 32, condition: str = "NORMAL",
                cap: int | None = None) -> wa.Trace:
        return original(arm,adapter,seeds,seed,ledger,n=n,condition=condition,cap=cap)

    monkeypatch.setattr(iso,"OUT",tmp_path/"m2_b2_v3")
    monkeypatch.setattr(iso,"validate_seeds",validate)
    monkeypatch.setattr(iso,"SUPPORT_SEEDS",SUP[:2])
    monkeypatch.setattr(iso,"SEARCH_SEEDS",SEARCH[:2])
    monkeypatch.setattr(iso,"CANDIDATES",32)
    monkeypatch.setattr(iso,"ROUNDS",4)
    monkeypatch.setattr(iso,"PILOT_FACTOR",2)
    monkeypatch.setattr(ms,"CANDIDATES",32)
    monkeypatch.setattr(ms,"SUPPORT_LEN",2)
    monkeypatch.setattr(wa,"TRACK1_CANDIDATES",32)
    monkeypatch.setattr(wa,"TRACK1_ROUNDS",4)
    monkeypatch.setattr(wa,"search",reduced)


def test_merge() -> None:
    dst = ir.BudgetLedger()
    src = rt.SearchLedger()
    assert len(ms.BUDGET_FIELDS) == 10
    for i,key in enumerate(vars(src),1):
        setattr(src,key,i)
        if key in vars(dst):
            setattr(dst,key,2*i)
    before = asdict(dst)
    original = asdict(src)
    ms._merge_budget(dst,src)
    assert vars(dst) == {k:v+original[k] for k,v in before.items()}
    assert vars(src) == original
    assert set(vars(src))-set(vars(dst)) == {"evaluated_candidates","pruned_candidates","unfinished_candidates"}


def test_a1(small: None) -> None:
    payload = iso.payload()
    guard = iso.Guard("run")
    envs = {e:iso.GuardedAdapter(e,guard) for e in sel.ENVS}
    report = dict(sel.initial(),prereg_hash=ir.digest(ir.canonical(payload)),
                  calib_report_sha256="a"*64,pilot_report_sha256="b"*64)
    search, audit = rt.SearchLedger(), ir.BudgetLedger()
    with pytest.raises(ir.Fault,match="^BASELINE_INELIGIBLE$"):
        runner.phase_one(envs,guard,payload,report,search,audit)
    assert guard.allowed == SUP[:2] and report["phase1"] == "FROZEN"
    for name,key in ((iso.MAN,"manifest_sha256"),(iso.FRO,"phase1_frozen_sha256")):
        assert ir.digest((iso.OUT/name).read_bytes()) == report[key]
        with pytest.raises(ir.Fault,match=iso.VIOLATION):
            iso.save(name,{})
    assert set(report["wiring"]) == set(sel.ARMS)
    for arm in (sel.STATIC,sel.ABL,sel.EVO):
        w = report["wiring"][arm]
        assert w["wiring"] == "WIRING_FAIL" and w["eligible"] is False
        for e in sel.ENVS:
            env = w["by_env"][e]
            assert all(env["cells"][k]["status"] == "WIRING_INSUFFICIENT_INFO" for k in wa.CONTROLS)
            assert len(env["trials"]) == 2
            assert all(t["snapshots"] == 3 and not t["matched"] for t in env["trials"])
    assert search.synthesized_candidates == search.evaluated_candidates == 640
    assert search.actual_episode_evals == search.actual_env_resets == 1280
    assert search.invalid_candidates == 0
    assert set(vars(audit)) == set(ms.BUDGET_FIELDS)
    assert audit.synthesized_candidates > 0 and audit.total_ir_ops > 0
    assert audit.actual_env_resets == audit.actual_episode_evals > 0
    assert audit.succeeded_steps == audit.attempted_steps > 0
    assert audit.invalid_candidates == audit.skipped_or_cached_evals == 0
    assert audit.oe_probe_calls == audit.internal_probe_calls == 0


def read(name: str) -> sel.Data:
    return json.loads((iso.OUT/name).read_bytes())


def digest(name: str) -> str:
    return ir.digest((iso.OUT/name).read_bytes())


def test_a2(small: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def eligible(arm: str, envs: runner.Envs, support: tuple[int,...], seeds: tuple[int,...],
                 ledger: ir.BudgetLedger, expected: sel.Data, oscillator: str) -> sel.Data:
        for row in expected.values():
            ms._merge_budget(ledger,rt.SearchLedger(**row["ledger"]))
        return dict(eligible=True)

    monkeypatch.setattr(sel,"SEARCH_LEN",2)
    monkeypatch.setattr(ms,"audit",eligible)
    assert runner.execute("calib",None,None) == 0
    assert runner.execute("pilot",digest(iso.CAL),None) == 0
    rc = runner.execute("run",digest(iso.CAL),digest(iso.PIL))
    c,p,m,f,r = map(read,(iso.CAL,iso.PIL,iso.MAN,iso.FRO,iso.REP))
    assert (r["phase1"],r["phase2"]) == ("FROZEN","DONE")
    payload = m["prereg_payload"]
    assert all(d["prereg_hash"] == ir.digest(ir.canonical(payload)) for d in (c,p,m,f,r))
    assert p["calib_report_sha256"] == m["calib_report_sha256"] == r["calib_report_sha256"] == digest(iso.CAL)
    assert m["pilot_report_sha256"] == r["pilot_report_sha256"] == digest(iso.PIL)
    assert f["manifest_sha256"] == r["manifest_sha256"] == digest(iso.MAN)
    assert r["phase1_frozen_sha256"] == digest(iso.FRO)
    cond = payload["conditions"]
    assert cond["seeds"] == dict(calib=list(range(9000,9016)),support=list(SUP[:2]),query=list(Q),search=list(SEARCH[:2]))
    assert [cond["budget"][k] for k in ("candidates","rounds","batch","pilot","factor","support","query","search")] == [32,4,8,16,2,2,16,2]
    assert p["ledgers"]["search_ledger"]["actual_episode_evals"] == 320
    assert r["ledgers"]["wiring_audit_ledger"]["actual_episode_evals"] == 1280
    code,status = r["primary_error"],r["b2_overall_status"]
    count = r["ledgers"]["reference_and_causal_ledger"]["actual_episode_evals"]
    assert code != "RUNTIME_INTERNAL_ERROR" and r["exception"] in (None,"Fault")
    assert (rc == 0) == (status == "B2_PASS")
    if code == "NONE":
        assert r["exception"] is None and count == 768
        assert status in ("B2_PASS","B2_WINNER_CAUSAL_UNVERIFIED")
    elif code == "NO_SURVIVING_SYNTHESIS_ARM":
        assert status == "B2_VALID_NEGATIVE" and count == 512
    else:
        assert code == "WEAK_BASELINE_SCORE" and r["comparison_validity"] == "INVALID_WEAK_BASELINE"
        assert status == "B2_INVALID" and count == 512


ERRORS = {
    "ISOLATION_VIOLATION":"INVALID_ISOLATION",
    "PREREQ_MISSING_OR_HASH_MISMATCH":"INVALID_PREREQ",
    "PREREQ_GATE_FAILED":"INVALID_PREREQ",
    "ENV_NON_FINITE":"INVALID_ENV_OR_SCALE",
    "INVALID_SCALE_DENOMINATOR":"INVALID_ENV_OR_SCALE",
    "GENERATOR_INVALID_CANDIDATE":"INVALID_PARITY_OR_GENERATOR",
    "PARITY_BROKEN":"INVALID_PARITY_OR_GENERATOR",
    "RUNTIME_INTERNAL_ERROR":"INVALID_RUNTIME_ERROR",
    "BASELINE_INELIGIBLE":"INVALID_CONTROL_BASELINE",
    "WEAK_BASELINE_SCORE":"INVALID_WEAK_BASELINE",
    "SYNTHESIS_ARM_INELIGIBLE":"INVALID_SYNTHESIS_WIRING",
    "NO_SURVIVING_SYNTHESIS_ARM":"VALID",
    "CAUSAL_AUDIT_ERROR":"VALID",
}


@pytest.mark.parametrize("code",ERRORS)
def test_errors(code: str) -> None:
    assert tuple(ERRORS) == sel.B2_ERRORS
    assert sel.ERROR_PRIORITY[code] == list(ERRORS).index(code)+1
    for other in (*ERRORS,"NONE"):
        r = sel.initial()
        sel.fail(r,code)
        sel.fail(r,other)
        first = min((code,other),key=(*ERRORS,"NONE").index)
        assert r["primary_error"] == first and r["comparison_validity"] == ERRORS[first]
        negative = first == "NO_SURVIVING_SYNTHESIS_ARM"
        assert sel.overall(r) == ("B2_VALID_NEGATIVE" if negative else "B2_INVALID")
        state = "INVALID_EXECUTION" if first in ("CAUSAL_AUDIT_ERROR","RUNTIME_INTERNAL_ERROR") else "NOT_RUN"
        assert all(r[k] == v for k,v in sel.unset(state).items())


@pytest.mark.parametrize("mode,fn", [("calib","references"),("pilot","pilot"),("run","phase_one")])
def test_internal(small: None, mode: str, fn: str) -> None:
    with patch.object(iso,"preflight"), patch.object(runner,fn,side_effect=AttributeError("PARITY_BROKEN")):
        assert runner.execute(mode,None,None) != 0
    r = read({"calib":iso.CAL,"pilot":iso.PIL,"run":iso.REP}[mode])
    assert r["exception"] == "AttributeError" and r["primary_error"] == "RUNTIME_INTERNAL_ERROR"
    assert r["comparison_validity"] == "INVALID_RUNTIME_ERROR"
    assert all(r[k] == v for k,v in sel.unset("INVALID_EXECUTION").items())


@pytest.mark.parametrize("case",["pass","unverified","causal","runtime","other","query"])
def test_b(small: None, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    monkeypatch.setattr(sel,"SEARCH_LEN",2)

    def block(arm: str, e: str) -> ir.Block:
        if arm == sel.EVO:
            if case == "unverified" and e == sel.OSC:
                return mp.lower(mp.genome(mp.axis(1)))
            return REF_CONTROL_IR(e)
        if arm == sel.SA:
            return mp.lower(mp.genome(mp.axis(0 if e == sel.SYM else 1)))
        return mp.lower(mp.genome(mp.num(4.)))

    def freeze(envs: runner.Envs, guard: iso.Guard, payload: sel.Data, report: sel.Data,
               search: rt.SearchLedger, audit: ir.BudgetLedger) -> sel.Data:
        report["wiring"] = {arm:dict(eligible=True) for arm in sel.ARMS}
        rows = {}
        for arm in sel.ARMS:
            for e in sel.ENVS:
                b = block(arm,e)
                for s in iso.SEARCH_SEEDS:
                    rows[f"{arm}/{e}/{s}"] = dict(ir=asdict(b),sha256=ms.fingerprint(b))
        reg = report["prereg_hash"]
        m = iso.save(iso.MAN,dict(prereg_payload=payload,prereg_hash=reg,wiring=report["wiring"],
                                 best={k:v["sha256"] for k,v in rows.items()}))
        f = iso.save(iso.FRO,dict(manifest_sha256=m,prereg_hash=reg,candidates=rows))
        return guard.unlock(m,f,reg)

    monkeypatch.setattr(runner,"phase_one",freeze)
    faults = {"causal":ir.Fault("CAUSAL_AUDIT_ERROR"),"runtime":TypeError("CAUSAL_AUDIT_ERROR"),
              "other":ir.Fault("PARITY_BROKEN"),"query":AttributeError("query")}
    if case in faults:
        def fail(*args: object) -> None:
            raise faults[case]
        monkeypatch.setattr(runner,"references" if case == "query" else "causal",fail)
    with patch.object(iso,"preflight"):
        rc = runner.execute("run",None,None)
    r = read(iso.REP)
    assert (rc == 0) == (case == "pass"), r["primary_error"]
    if case in faults:
        expected = {"causal":"CAUSAL_AUDIT_ERROR","other":"PARITY_BROKEN"}.get(case,"RUNTIME_INTERNAL_ERROR")
        assert r["primary_error"] == expected and r["comparison_validity"] == ERRORS[expected]
        assert r["exception"] == type(faults[case]).__name__
        assert r["b2_overall_status"] == "B2_INVALID"
        if case != "other":
            assert all(r[k] == v for k,v in sel.unset("INVALID_EXECUTION").items())
        return
    assert r["primary_error"] == "NONE" and r["winner"] == sel.EVO and r["exception"] is None
    assert r["b2_overall_status"] == ("B2_PASS" if case == "pass" else "B2_WINNER_CAUSAL_UNVERIFIED")
    assert r["ledgers"]["reference_and_causal_ledger"]["actual_episode_evals"] == 768
    assert len(r["causal"]["pairs"]) == 16
    for e in sel.ENVS:
        assert set(r["causal"]["means"][e]) == set(selection.MODES)
    assert r["state_contribution_status"] == ("OBSERVED" if case == "pass" else "UNOBSERVED")


@pytest.mark.parametrize("arm", [mp.RANDOM, mp.SA])
@pytest.mark.parametrize("negative", [False, True])
def test_c(dummy: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, negative: bool) -> None:
    monkeypatch.setattr(iso, "OUT", tmp_path)
    monkeypatch.setattr(iso, "SUPPORT_SEEDS", SUP[:2])
    monkeypatch.setattr(iso, "CANDIDATES", 128)
    monkeypatch.setattr(iso, "ROUNDS", 16)
    monkeypatch.setattr(ms, "CANDIDATES", 128)
    monkeypatch.setattr(ms, "SUPPORT_LEN", 2)
    monkeypatch.setattr(wa, "TRACK1_CANDIDATES", 128)
    monkeypatch.setattr(wa, "TRACK1_ROUNDS", 16)
    guard = iso.Guard("run")
    envs = {e: iso.GuardedAdapter(e, guard) for e in sel.ENVS}
    costs = rt.SearchLedger()
    expected = {(e, seed): runner.trial(arm, adapter, seed, costs, n=128)
                for e, adapter in envs.items() for seed in iso.SEARCH_SEEDS}
    ledger = ir.BudgetLedger()
    original = wa.effects

    def measure(rows: dict[str, list[wa.Trace]], feedback: bool) -> sel.Data:
        assert all(len(ts) == 10 for ts in rows.values())
        if negative:
            rows = dict(rows, CONST=rows["NORMAL"])
        return original(rows, feedback)

    with patch.object(wa, "effects", wraps=measure) as effects:
        result = ms.audit(arm, envs, iso.SUPPORT_SEEDS, iso.SEARCH_SEEDS, ledger, expected, sel.OSC)
    assert result["wiring"] == "WIRING_PASS", result["group_summary"]
    assert effects.call_count == 2
    assert ledger.actual_episode_evals == ledger.actual_env_resets == 15360
    assert ledger.invalid_candidates == 0
    assert (ledger.synthesized_candidates == 7680 if arm == mp.RANDOM else ledger.synthesized_candidates > 7680)
    assert result["effect"] == ("EFFECT_FAIL" if negative else "EFFECT_PASS"), result["effects"]
    assert result["eligible"] is (not negative)



def legacy_cells(feedback: bool, n: int = 10) -> list[sel.Data]:
    processes = ("SEARCH_WIRING", "FINAL_WIRING") if feedback else ("FINAL_WIRING",)
    return [dict(env=e, seed=s, process=p, control=c, informative_count=3 if p == "SEARCH_WIRING" else 1,
                 diff_count=1, status="CELL_PASS")
            for e in sel.ENVS for p in processes for c in wa.CONTROLS for s in SEARCH[:n]]


@pytest.mark.parametrize("feedback", [True, False])
@pytest.mark.parametrize("passes", [9, 7, 6])
def test_legacy_threshold(feedback: bool, passes: int) -> None:
    cells = legacy_cells(feedback)
    for row in cells[passes:10]:
        row.update(informative_count=0, diff_count=0, status="CELL_INCONCLUSIVE")
    wiring, summary = ms.aggregate_legacy_cells(cells, sel.ENVS, SEARCH, feedback)
    assert wiring == ("WIRING_PASS" if passes >= 7 else "WIRING_INCONCLUSIVE")
    assert min(g["pass_count"] for g in summary.values()) == passes


@pytest.mark.parametrize("case", ["short", "low", "fail", "group", "replace", "duplicate", "missing",
                                  "extra", "registration", "long", "status"])
def test_legacy_groups(case: str) -> None:
    seeds = SEARCH[:9] if case == "short" else SEARCH
    cells = legacy_cells(True, len(seeds))
    if case == "low":
        for i, row in enumerate(cells[:10]):
            row["informative_count"] = 1 if i == 0 else 2
    elif case == "fail":
        cells[0]["status"] = "CELL_FAIL"
    elif case == "group":
        cells[0]["env"] = "outside"
    elif case == "replace":
        cells[0]["seed"] = 9399
    elif case == "duplicate":
        cells[0]["seed"] = seeds[1]
    elif case == "missing":
        cells.pop()
    elif case == "extra":
        cells.append(cells[0])
    elif case == "registration":
        seeds = (*seeds[:-1], seeds[0])
    elif case == "long":
        seeds = (*seeds, 9399)
    elif case == "status":
        cells[0]["status"] = "unknown"
    expected = "WIRING_INCONCLUSIVE" if case in ("short", "low") else "WIRING_FAIL"
    assert ms.aggregate_legacy_cells(cells, sel.ENVS, seeds, True)[0] == expected


@pytest.mark.parametrize("info,diff,status", [(True,1,"PASS"),(1,True,"PASS"),(-1,0,"INCONCLUSIVE"),
    (1,-1,"PASS"),(1,2,"PASS"),(0,0,"PASS"),(1,0,"PASS"),(1,0,"INCONCLUSIVE"),(1,1,"INCONCLUSIVE")])
def test_bad_cell(info: int, diff: int, status: str) -> None:
    cells = legacy_cells(False)
    cells[0].update(informative_count=info, diff_count=diff, status="CELL_"+status)
    assert ms.aggregate_legacy_cells(cells, sel.ENVS, SEARCH, False)[0] == "WIRING_FAIL"


@pytest.mark.parametrize("case", ["hash", "CONST", "SHUFFLE", "normal"])
def test_mismatch(small: None, case: str) -> None:
    a = iso.GuardedAdapter(sel.SYM, iso.Guard("run"))
    seed = SEARCH[0]
    arm = mp.SA if case == "normal" else mp.RANDOM
    row = runner.trial(arm, a, seed, rt.SearchLedger())
    if case == "hash":
        row["sha256"] = "bad"
    original = wa.search

    def search(arm: str, adapter: rt.DomainAdapter, seeds: tuple[int, ...], seed: int,
               ledger: ir.BudgetLedger, n: int, condition: str) -> wa.Trace:
        trace = original(arm, adapter, seeds, seed, ledger, n=n, condition=condition)
        if condition == case:
            trace.candidates.reverse()
        if case == "normal":
            trace.snapshots.clear()
        return trace

    with patch.object(wa, "search", search):
        w = ms.audit(arm, {sel.SYM:a}, SUP[:2], (seed,), ir.BudgetLedger(), {(sel.SYM,seed):row}, sel.OSC)
    assert w["wiring"] == "WIRING_FAIL" and w["effect"] == "NOT_RUN" and w["eligible"] is False
    assert w["effects"] is None and all(c["status"] == "CELL_FAIL" for c in w["cells"])
    if case == "normal":
        assert w["group_summary"] == {} and len(w["cells"]) == 1

