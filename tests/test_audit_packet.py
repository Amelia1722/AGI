from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.tools import audit_packet as ap

TARGET = "sandbox_outputs/m2_b2_v3"


SEEDS = tuple(range(9300, 9310))


def make_wiring() -> ap.Data:
    wiring: ap.Data = {}
    means = {c: dict(S_final=float(c == "NORMAL"), S_best_gen=float(c == "NORMAL"))
             for c in ap.CONDITIONS}
    for arm in (ap.RANDOM, ap.SA):
        processes = ("SEARCH_WIRING", "FINAL_WIRING") if arm == ap.SA else ("FINAL_WIRING",)
        cells = [dict(env=e, process=p, control=c, seed=s, informative_count=2 if p == "SEARCH_WIRING" else 1,
                      diff_count=1, status="CELL_PASS")
                 for e in ap.ENVS for p in processes for c in ap.CONTROLS for s in SEEDS]
        summary = {f"{e}/{p}/{c}": dict(pass_count=10, informative_total=20 if p == "SEARCH_WIRING" else 10)
                   for e in ap.ENVS for p in processes for c in ap.CONTROLS}
        metrics = ("S_final", "S_best_gen") if arm == ap.SA else ("S_final",)
        checks = {f"{m}/{c}": True for m in metrics for c in ap.CONTROLS}
        wiring[arm] = dict(cells=cells, group_summary=summary, wiring="WIRING_PASS", macro="NOT_APPLICABLE",
                           eligible=True, effect="EFFECT_PASS",
                           effects={e: dict(means=means, checks=checks, passed=True) for e in ap.ENVS})
    for arm in (ap.STATIC, ap.ABL, ap.EVO):
        trials = [dict(seed=s, matched=True, snapshots=31, swaps=dict(any=True, state=True),
                       libraries=dict(NORMAL=["a"], CONST=[], SHUFFLE=[]), normal_size=1,
                       distance=dict(CONST=1., SHUFFLE=1.)) for s in SEEDS]
        by_env = {e: dict(trials=trials, means=means, macro_pass=True, effect=True,
                          cells={c: dict(informative=20, changed=16, status="WIRING_PASS") for c in ap.CONTROLS})
                  for e in ap.ENVS}
        wiring[arm] = dict(by_env=by_env, wiring="WIRING_PASS", effect="EFFECT_PASS", eligible=True,
                           macro="NOT_APPLICABLE" if arm == ap.STATIC else dict.fromkeys(ap.ENVS, True))
    return wiring


def test_readonly_git() -> None:
    with patch.object(ap.subprocess,"run") as call:
        ap.git("status","--short")
        assert call.call_args.args[0] == ["git","--no-optional-locks","status","--short"]
        assert call.call_args.kwargs["env"]["GIT_OPTIONAL_LOCKS"] == "0"


def test_old() -> None:
    assert len(ap.OLD) == 37 and "mismatches=0" in ap.verify_old()[-1]


@pytest.mark.parametrize("target", ["sandbox_outputs/unapproved","sandbox_outputs/tmp_pytest",
    "../sandbox_outputs/m2_b2_v3","sandbox_outputs/m2_b2_v3/../m2_b2_v3",".git", "C:/outside"])
def test_unsafe(target: str) -> None:
    assert ap.main(["--target-dir",target,"--expected-official-sha256","0"*64]) == 1


def test_missing_argument() -> None:
    with pytest.raises(SystemExit) as exc:
        ap.main(["--target-dir",TARGET])
    assert exc.value.code != 0


@pytest.fixture
def packet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path,list[str]]:
    monkeypatch.setattr(ap,"ROOT",tmp_path)
    monkeypatch.setattr(ap,"git",lambda *args: "")
    old = {}
    for name in ap.OLD:
        path = tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(name.encode())
        old[name] = ap.sha(path.read_bytes())
    monkeypatch.setattr(ap,"OLD",old)
    sources = {}
    for name in ap.SOURCES:
        path = tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b"# dummy")
        sources[name] = ap.sha(path.read_bytes())
    payload = dict(sources=sources,conditions=dict(version="b2_v3", seeds=dict(search=SEEDS),
                   budget=dict(rounds=32), wiring=dict(legacy_trials=10, legacy_min_pass_seeds=7,
                                                      legacy_search_info_min=20)))
    reg = ap.sha(ap.canonical(payload))
    base = tmp_path/TARGET
    base.mkdir()

    def save(i: int, **kw: object) -> str:
        raw = ap.canonical(dict(prereg_hash=reg,**kw))
        (base/f"b2_v3_{ap.NAMES[i]}.json").write_bytes(raw)
        return ap.sha(raw)

    c = save(0,headroom_status="HEADROOM_CONFIRMED",ledgers={"calibration_ledger":{"actual_episode_evals":192}})
    p = save(1,calib_report_sha256=c,time_gate="PASS",track1_parity=True,estimated_seconds=1.)
    links = dict(calib_report_sha256=c,pilot_report_sha256=p)
    ledger = dict(synthesized_candidates=256,evaluated_candidates=256,actual_episode_evals=2048,
                  actual_env_resets=2048,invalid_candidates=0,attempted_steps=100,succeeded_steps=100,
                  skipped_or_cached_evals=0,internal_probe_calls=0,oe_probe_calls=0,
                  pruned_candidates=0,unfinished_candidates=0,total_ir_ops=100)
    trials = {str(i):ledger for i in range(100)}
    h = ap.sha(ap.canonical({}))
    m = save(2,prereg_payload=payload,best=dict.fromkeys(trials,h),wiring=make_wiring(),**links)
    f = save(3,manifest_sha256=m,candidates={k:dict(ir={},sha256=h,ledger=v) for k,v in trials.items()})
    rep = save(4,manifest_sha256=m,phase1_frozen_sha256=f,comparison_validity="VALID",
               primary_error="NO_SURVIVING_SYNTHESIS_ARM",selection_result="NO_SURVIVING_SYNTHESIS_ARM",
               winner=None,b2_overall_status="B2_VALID_NEGATIVE",trials=trials,wiring=make_wiring(),
               ledgers={"search_ledger":{k:v*100 for k,v in ledger.items()}},**links)
    return base, ["--target-dir",TARGET,"--expected-official-sha256",rep]


def test_valid(packet: tuple[Path,list[str]]) -> None:
    _, args = packet
    assert ap.main(args) == 0
    for bad in ("bad","0"*64):
        assert ap.main([*args[:-1],bad]) == 1


@pytest.mark.parametrize("field",["ledger","overall","prereg","chain"])
def test_rehashed_report(packet: tuple[Path,list[str]],field: str) -> None:
    base,args = packet
    path = base/"b2_v3_official_report.json"
    report = json.loads(path.read_bytes())
    if field == "ledger":
        report["ledgers"]["search_ledger"]["attempted_steps"] += 1
        report["ledgers"]["search_ledger"]["succeeded_steps"] += 1
    elif field == "overall":
        report["b2_overall_status"] = "B2_PASS"
    elif field == "prereg":
        report["prereg_hash"] = "0"*64
    else:
        report["manifest_sha256"] = "0"*64
    raw = ap.canonical(report)
    path.write_bytes(raw)
    assert ap.main([*args[:-1],ap.sha(raw)]) == 1


@pytest.mark.parametrize("action",["missing","change"])
def test_assets(packet: tuple[Path,list[str]], action: str) -> None:
    _,args = packet
    path = ap.ROOT/next(iter(ap.OLD))
    if action == "missing":
        path.unlink()
    else:
        path.write_bytes(b"changed")
    assert ap.main(args) == 1


@pytest.mark.parametrize("name",[*ap.SOURCES,*ap.NAMES])
def test_mutation(packet: tuple[Path,list[str]],name: str) -> None:
    base,args = packet
    path = ap.ROOT/name if name in ap.SOURCES else base/f"b2_v3_{name}.json"
    path.write_bytes(path.read_bytes()+b" ")
    assert ap.main(args) == 1


@pytest.mark.parametrize("method",["is_junction","is_symlink"])
def test_link(packet: tuple[Path,list[str]],method: str) -> None:
    base,args = packet
    with patch.object(Path,method,lambda p: p == base.parent):
        assert ap.main(args) == 1


def test_reparse(packet: tuple[Path,list[str]]) -> None:
    base,args = packet
    orig = os.lstat
    class Fake:
        st_mode = 0
        st_file_attributes = ap.stat.FILE_ATTRIBUTE_REPARSE_POINT
    with patch.object(os,"lstat",lambda p: Fake() if p == base else orig(p)):
        assert ap.main(args) == 1


def rehash(base: Path, args: list[str], wiring: ap.Data) -> int:
    manifest, frozen, report = [base/f"b2_v3_{name}.json" for name in ap.NAMES[2:]]

    def update(path: Path, **fields: object) -> str:
        doc = json.loads(path.read_bytes())
        doc.update(fields)
        raw = ap.canonical(doc)
        path.write_bytes(raw)
        return ap.sha(raw)

    mh = update(manifest, wiring=wiring)
    fh = update(frozen, manifest_sha256=mh)
    rh = update(report, wiring=wiring, manifest_sha256=mh, phase1_frozen_sha256=fh)
    return ap.main([*args[:-1], rh])


@pytest.mark.parametrize("case", ["six", "outside", "seed", "duplicate", "means", "eligible", "zero",
    "no_diff", "inconclusive", "negative", "overflow", "bool_info", "bool_diff", "final_limit",
    "search_limit", "forced", "fake_forced", "normal", "bad_normal", "summary", "missing_arm",
    "macro_status", "macro_trial", "macro_swap", "macro_means", "macro_distance", "macro_eligible"])
def test_independent(packet: tuple[Path, list[str]], case: str) -> None:
    base, args = packet
    wiring = json.loads((base/"b2_v3_official_report.json").read_bytes())["wiring"]
    w = wiring[ap.RANDOM]
    row = w["cells"][0]
    summary = w["group_summary"][f"{ap.ENVS[0]}/FINAL_WIRING/CONST"]
    if case in ("six", "eligible"):
        for cell in w["cells"][:4]:
            cell.update(status="CELL_INCONCLUSIVE", informative_count=0, diff_count=0)
        summary.update(pass_count=6, informative_total=6)
        if case == "eligible":
            w.update(wiring="WIRING_INCONCLUSIVE", effect="NOT_RUN", effects=None)
    elif case == "outside":
        row["process"] = "SEARCH_WIRING"
    elif case in ("seed", "duplicate"):
        row["seed"] = 9399 if case == "seed" else 9301
    elif case == "means":
        w["effects"][ap.ENVS[0]]["means"]["CONST"]["S_final"] = 2.
    elif case == "zero":
        row.update(informative_count=0, diff_count=0)
        summary["informative_total"] = 9
    elif case in ("no_diff", "inconclusive"):
        row["diff_count"] = 0
        if case == "inconclusive":
            row["status"] = "CELL_INCONCLUSIVE"
            summary["pass_count"] = 9
    elif case == "negative":
        row["diff_count"] = -1
    elif case == "overflow":
        row["diff_count"] = 2
    elif case in ("bool_info", "bool_diff"):
        row["diff_count" if case == "bool_diff" else "informative_count"] = True
    elif case == "final_limit":
        row["informative_count"] = 2
        summary["informative_total"] = 11
    elif case == "search_limit":
        sa = wiring[ap.SA]
        sa["cells"][0]["informative_count"] = 32
        sa["group_summary"][f"{ap.ENVS[0]}/SEARCH_WIRING/CONST"]["informative_total"] = 50
    elif case in ("forced", "fake_forced"):
        row["status"] = "CELL_FAIL"
        summary["pass_count"] = 9
        if case == "forced":
            w.update(wiring="WIRING_FAIL", effect="NOT_RUN", effects=None, eligible=False)
    elif case in ("normal", "bad_normal"):
        sa = wiring[ap.SA]
        cell = dict(sa["cells"][0], control="NORMAL", status="CELL_FAIL",
                    informative_count=int(case == "bad_normal"), diff_count=0)
        sa.update(cells=[cell], group_summary={}, wiring="WIRING_FAIL", effect="NOT_RUN",
                  effects=None, eligible=False)
    elif case == "summary":
        summary["pass_count"] = 9
    elif case == "missing_arm":
        del wiring[ap.STATIC]
    elif case == "macro_status":
        wiring[ap.STATIC]["by_env"][ap.ENVS[0]]["cells"]["CONST"]["changed"] = 15
    elif case == "macro_trial":
        wiring[ap.STATIC]["by_env"][ap.ENVS[0]]["trials"][0]["matched"] = False
    elif case == "macro_swap":
        wiring[ap.ABL]["by_env"][ap.ENVS[1]]["trials"][0]["swaps"]["state"] = False
    elif case == "macro_means":
        wiring[ap.EVO]["by_env"][ap.ENVS[1]]["means"]["NORMAL"]["S_best_gen"] = 0.
    elif case == "macro_distance":
        wiring[ap.EVO]["by_env"][ap.ENVS[1]]["trials"][0]["distance"]["CONST"] = 0.
    else:
        wiring[ap.EVO]["eligible"] = False
    assert rehash(base, args, wiring) == (0 if case in ("forced", "normal") else 1)

