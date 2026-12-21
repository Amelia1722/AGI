"""Offline read-only verification of a B-2 packet."""
from __future__ import annotations

import argparse
import hashlib
from math import isfinite
from statistics import fmean
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any

type Data = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
TARGETS = {"sandbox_outputs/m2_b2_v3"}
OLD = {
    "sandbox_outputs/m2_b1/b1b_official_report.json": "2c92b81b0a646514a7e856876d847472fc13836a4377bc991a7dfdf223c297f9",
    "sandbox_outputs/m2_b1/b1b_phase1_frozen.json": "3e0b6adfa96849d9185aa9f2170c587bebb0e8905ba2bd410b412e4a85a17b11",
    "sandbox_outputs/m2_b1_v11/b1_v11_official_report.json": "3fe7905b929783e975d5b77f976ce98e418d1b5de79861f111ca5f7678cc9c71",
    "sandbox_outputs/m2_b1_v11/b1_v11_phase1_frozen.json": "9c4946ba5ebdaaff8d5772f49766d86037c4a1ca9bcde14d4576e067dc30df72",
    "sandbox_outputs/m2_b1_v12/b1_v12_calib_report.json": "7e12a6bb4bec3d95a8fafd996c8826363e62e8422fffae7549f9251cc2986c07",
    "sandbox_outputs/m2_b1_v12/b1_v12_pilot_report.json": "106a7f15aae928eadcbcac03c4051b8aa7d95456ac7740aaa9975d4214f6c239",
    "sandbox_outputs/m2_b1_v12/b1_v12_official_report.json": "751e119df848d7ec83ca0df8eb49e9c9be9a507cbcefd796a07ee3690bbf6126",
    "sandbox_outputs/m2_b1_v13/b1_v13_calib_report.json": "10f7ad8efca015cab315845169dc4ad5db0a90c6d71399f5321aa43b0e742f63",
    "sandbox_outputs/m2_b1_v13/b1_v13_pilot_report.json": "1fbd8015bb54180974f676bf6edeaae72e6c071524a71a0718b7cee65bb2c239",
    "sandbox_outputs/m2_b1_v13/b1_v13_manifest.json": "a822ba1994e793568158991a7af263f0137d50d84abc57c690664d2a1151aff2",
    "sandbox_outputs/m2_b1_v13/b1_v13_phase1_frozen.json": "ffaf2156250bc901c9726f78b9bffd84f57b69f5127cbc3e7dfd9f0eeef43d71",
    "sandbox_outputs/m2_b1_v13/b1_v13_official_report.json": "7a19a61e28e9ff33f334fa83e5b52820763999a8f2cd14e0a67b9f26f1b88d82",
    "sandbox_outputs/m2_b1_v14/b1_v14_calib_report.json": "aff2f9006c6dbe6555d2ad48b77cb739ebf27338638c3ec82f786032bd2743b5",
    "sandbox_outputs/m2_b1_v14/b1_v14_pilot_report.json": "a419863817f927648a739b70eb6c2c83a4a9feaa8d135c588683382f1b6e8e63",
    "sandbox_outputs/m2_b1_v14/b1_v14_manifest.json": "878831a4285135204af89c1e672b2b7c9432eb78ac84f10ee79850ceb538a0b1",
    "sandbox_outputs/m2_b1_v14/b1_v14_phase1_frozen.json": "667c2009db8d7578f36cb7e3f6254bf8597c0e1f0ddce95d91d1ba0334d6b0fb",
    "sandbox_outputs/m2_b1_v14/b1_v14_official_report.json": "5bf00af1d959cce4461b28552c276184f22cba75b9d892a7358c3ceda3b17333",
    "sandbox_outputs/m2_b1_v15/b1_v15_calib_report.json": "56509c4720e0c54c194f1809e402a1155c07904a47d2ec95995133465fd590c3",
    "sandbox_outputs/m2_b1_v15/b1_v15_pilot_report.json": "57c5d816581b7afb28a0b815891593d0073beb1787de966ba346ade5d74770dd",
    "sandbox_outputs/m2_b1_v15/b1_v15_manifest.json": "39fc094a0b8e8e5db657d2992ff55d4e26fcc968418b0fa76948714a39e31d11",
    "sandbox_outputs/m2_b1_v15/b1_v15_phase1_frozen.json": "811610edafc40694b9030adebf73fb5a431c2842c8fcc25c1cd13bfb894805ee",
    "sandbox_outputs/m2_b1_v15/b1_v15_official_report.json": "311c87dc7824262f156d46acf92411d18cf6cb4ddf9a4228268ded3c0956fd01",
    "sandbox_outputs/m2_b1_sym_v1/b1_sym_v1_calib_report.json": "f4b32d1d3532d4cc672f1d3acba339f64a766f0e301922ad4311607210cce0b1",
    "sandbox_outputs/m2_b1_sym_v1/b1_sym_v1_pilot_report.json": "bb70e33b8f8ecec993046170827d4645d4a365667160318d876c8aa696855f8e",
    "sandbox_outputs/m2_b1_sym_v1/b1_sym_v1_manifest.json": "db305cf71604edbc3c0065e5591e8d1c1090d93af96b94a96d44ae35a8971931",
    "sandbox_outputs/m2_b1_sym_v1/b1_sym_v1_phase1_frozen.json": "a91a4353c42c73c4c406e26fc56456b50bdf61e1d241ea7a196764708d10f77e",
    "sandbox_outputs/m2_b1_sym_v1/b1_sym_v1_official_report.json": "000f085b68a2b470c981fe2d7e657c6081572421ba61c970904abaab0cfca3bc",
    "sandbox_outputs/m2_b2_v1/b2_v1_calib_report.json": "508f4c99e741b3bd4253f2eb69b7f8f7c1232bfa1b2348539b37a67a17c9a66d",
    "sandbox_outputs/m2_b2_v1/b2_v1_pilot_report.json": "b64983a0f55773a4030171635acf5ad2c6d9527262146400a50095064e3eedbb",
    "sandbox_outputs/m2_b2_v1/b2_v1_official_report.json": "6a39b4adf39d2c4c1a631a1c81c3254a749c6cb1fb6077ed1ac5bfea0ad6dd5c",
    "sandbox_outputs/m2_b2_v2/b2_v2_calib_report.json": "21254f4eea02bfdde448ececb6c10e51632f75ba2b80432dd9b3ece7c0181d39",
    "sandbox_outputs/m2_b2_v2/b2_v2_pilot_report.json": "4f4fb217f000b76e97b15ebedf1ae9fd6d9fd28a7da4700dc741183fc01b37fb",
    "sandbox_outputs/m2_b2_v2/b2_v2_manifest.json": "1f219393bd2c355c134e44ff3e18c51343592baf8e756fdfdefacaf63aadcd25",
    "sandbox_outputs/m2_b2_v2/b2_v2_phase1_frozen.json": "88e7042bf74b7fea00e0531b86baafb0f246d5b32a3c84eabd4bc141b8e5d3bb",
    "sandbox_outputs/m2_b2_v2/b2_v2_official_report.json": "b60a5a863c41f28afb89a259f7a15c75b7810918970aa12a8213d7986368e3ba",
    "r3h_causal/r3h_arena.py": "32bd3fae46698c4a2e9a762cccdd394b7bec2db4435dcc899a582aa220b2f0b6",
    "SPEC_NEURO_RSI.md": "fd9f031ee76143b9d2214d15198e571509925ca6e33847c427afc8c97fe3a116",
}
SOURCES = sorted(f"scripts/{pkg}/{mod}.py" for pkg, mods in {
    "m2_core": "__init__ ir_spec meta_policy runtime selection wiring_audit",
    "m2_b1_sym": "__init__ adapters",
    "m2_b2": "__init__ macro_search b2_selection isolation run_b2_v3_experiment"
}.items() for mod in mods.split())
NAMES = ("calib_report", "pilot_report", "manifest", "phase1_frozen", "official_report")


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(label)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(data: object) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def plain(p: Path) -> None:
    st = os.lstat(p)
    if (stat.S_ISLNK(st.st_mode) or getattr(st,"st_file_attributes",0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or p.is_symlink() or p.is_junction()):
        raise ValueError(f"link: {p}")


def safe(p: Path) -> Path:
    for part in (*reversed(p.parents), p):
        plain(part)
    require(p.resolve(strict=True).is_relative_to(ROOT.resolve(strict=True)), "outside root")
    return p


def target(name: str) -> Path:
    require(name.replace(chr(92), "/") in TARGETS and ".." not in Path(name).parts, "target-dir")
    base = safe(ROOT/name)
    for p in base.iterdir():
        safe(p)
        require(p.is_file(), "unexpected subdirectory")
    return base


def git(*args: str) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS":"0"}, check=True,
                          capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def verify_old() -> list[str]:
    rows = ["|Path|SHA-256|Match|", "|---|---|---|"]
    errors = 0
    for path, expected in OLD.items():
        try:
            actual = sha(safe(ROOT/path).read_bytes())
        except FileNotFoundError:
            actual = "MISSING"
        errors += int(actual != expected)
        rows.append(f"|{path}|{actual}|{actual == expected}|")
    rows.append(f"\nchecked={len(OLD)}, mismatches={errors}")
    if errors or len(OLD) != 37:
        raise ValueError("\n".join(rows))
    return rows


def overall(r: Data) -> str:
    if r["comparison_validity"] != "VALID" or r["primary_error"] == "CAUSAL_AUDIT_ERROR":
        return "B2_INVALID"
    if r["selection_result"] == "NO_SURVIVING_SYNTHESIS_ARM":
        require(r["winner"] is None and r["primary_error"] == r["selection_result"], "negative")
        return "B2_VALID_NEGATIVE"
    require(r["winner"] == "ARM_MACRO_EVO" and r["selection_result"] == "WINNER_SELECTED"
            and r["primary_error"] == "NONE", "winner")
    obs = r["obs_dependence_status_by_env"]
    state = r["state_contribution_status"]
    require(set(obs) == {"SymbolicNguyen","OscillatorDamping"} and
            all(v in ("VERIFIED","UNVERIFIED") for v in obs.values())
            and state in ("OBSERVED","UNOBSERVED") and r["closed_loop_status"] == obs["OscillatorDamping"],
            "causal statuses")
    if all(v == "VERIFIED" for v in obs.values()) and state == "OBSERVED":
        return "B2_PASS"
    return "B2_WINNER_CAUSAL_UNVERIFIED"


ENVS = ("SymbolicNguyen", "OscillatorDamping")
RANDOM, SA, STATIC, ABL, EVO = ("BASE_RANDOM_IR", "BASE_STRONG_HC_SA", "BASE_STATIC_PORTFOLIO",
                               "ABL_RANDOM_MACRO", "ARM_MACRO_EVO")
CONTROLS = ("CONST", "SHUFFLE")
CONDITIONS = ("NORMAL", *CONTROLS)


def checks(means: Data, feedback: bool) -> dict[str, bool]:
    metrics = ("S_final", "S_best_gen")
    require(set(means) == set(CONDITIONS) and all(
        set(row) == set(metrics) and all(type(v) in (int, float) and isfinite(v) for v in row.values())
        for row in means.values()), "means")
    return {f"{m}/{c}": means["NORMAL"][m] > means[c][m]
            for m in (metrics if feedback else metrics[:1]) for c in CONTROLS}


def verify_legacy(w: Data, seeds: set[int], rounds: int, feedback: bool) -> None:
    processes = ("SEARCH_WIRING", "FINAL_WIRING") if feedback else ("FINAL_WIRING",)
    groups: dict[str, dict[int, Data]] = {
        f"{e}/{p}/{c}": {} for e in ENVS for p in processes for c in CONTROLS}
    failed = stopped = False
    require(w["macro"] == "NOT_APPLICABLE" and isinstance(w["cells"], list), "legacy schema")
    for row in w["cells"]:
        e, p, c, seed = (row[k] for k in ("env", "process", "control", "seed"))
        require(not stopped and e in ENVS and p in processes and c in CONDITIONS
                and type(seed) is int and seed in seeds, "legacy cell")
        i, d, status = row["informative_count"], row["diff_count"], row["status"]
        require(type(i) is int and type(d) is int and 0 <= d <= i <= (
            1 if p == "FINAL_WIRING" else rounds - 1), "legacy counts")
        if c == "NORMAL":
            require(status == "CELL_FAIL" and i == d == 0, "normal failure")
            stopped = failed = True
            continue
        group = groups[f"{e}/{p}/{c}"]
        require(seed not in group, "duplicate seed")
        group[seed] = row
        if status == "CELL_FAIL":
            failed = True
        else:
            require((i == 0 and status == "CELL_INCONCLUSIVE") or
                    (d > 0 and status == "CELL_PASS"), "legacy status")
    summary: Data = {}
    inconclusive = False
    if not stopped:
        for key, rows in groups.items():
            require(rows.keys() == seeds, "legacy coverage")
            n = sum(x["status"] == "CELL_PASS" for x in rows.values())
            total = sum(x["informative_count"] for x in rows.values())
            summary[key] = dict(pass_count=n, informative_total=total)
            inconclusive |= n < 7 or ("/SEARCH_WIRING/" in key and total < 20)
    wiring = "WIRING_FAIL" if failed else "WIRING_INCONCLUSIVE" if inconclusive else "WIRING_PASS"
    require(w["wiring"] == wiring and canonical(w["group_summary"]) == canonical(summary), "legacy summary")
    if wiring != "WIRING_PASS":
        require(w["effect"] == "NOT_RUN" and w["effects"] is None and w["eligible"] is False, "legacy gate")
        return
    require(set(w["effects"]) == set(ENVS), "effects environments")
    ok = True
    for result in w["effects"].values():
        expected = checks(result["means"], feedback)
        passed = all(expected.values())
        require(canonical(result["checks"]) == canonical(expected) and result["passed"] is passed, "checks")
        ok &= passed
    require(w["effect"] == ("EFFECT_PASS" if ok else "EFFECT_FAIL") and w["eligible"] is ok, "legacy effect")


def verify_macro(arm: str, w: Data, seeds: set[int], rounds: int) -> None:
    require(set(w["by_env"]) == set(ENVS), "macro environments")
    wired = effective = True
    macro: dict[str, bool] = {}
    for e, data in w["by_env"].items():
        require(set(data["cells"]) == set(CONTROLS), "macro controls")
        for cell in data["cells"].values():
            i, d = cell["informative"], cell["changed"]
            require(type(i) is int and type(d) is int and 0 <= d <= i <= len(seeds)*(rounds-1), "macro counts")
            status = ("WIRING_INSUFFICIENT_INFO" if i < 20 else
                      "WIRING_PASS" if d/i >= .8 else "WIRING_FAIL")
            require(cell["status"] == status, "macro status")
            wired &= status == "WIRING_PASS"
        rows = data["trials"]
        require(len(rows) == len(seeds) and {r["seed"] for r in rows} == seeds, "macro coverage")
        distances: dict[str, list[float]] = {c: [] for c in CONTROLS}
        for row in rows:
            require(type(row["seed"]) is int and type(row["matched"]) is bool
                    and type(row["snapshots"]) is int and row["snapshots"] == rounds-1, "replay")
            wired &= row["matched"]
            require(set(row["swaps"]) <= {"any", "state"} and
                    all(type(v) is bool for v in row["swaps"].values()), "swaps")
            libs = row["libraries"]
            require(set(libs) == set(CONDITIONS) and set(row["distance"]) == set(CONTROLS)
                    and all(v == sorted(set(v)) for v in libs.values()), "libraries")
            normal = set(libs["NORMAL"])
            require(type(row["normal_size"]) is int and row["normal_size"] == len(normal), "normal size")
            for c in CONTROLS:
                other = set(libs[c])
                dist = 1 - len(normal & other)/len(normal | other) if normal or other else 0.
                require(type(row["distance"][c]) in (int, float) and row["distance"][c] == dist, "distance")
                distances[c].append(dist)
        passed = True
        if arm != STATIC:
            passed = all(r["swaps"].get("any") is True for r in rows)
            if e == "OscillatorDamping":
                states = [r["swaps"]["state"] for r in rows if "state" in r["swaps"]]
                passed &= len(states) >= 5 and all(states)
            if arm == EVO:
                passed &= all(r["normal_size"] for r in rows) and all(fmean(v) >= .5 for v in distances.values())
        ok = all(checks(data["means"], True).values())
        require(data["macro_pass"] is passed and data["effect"] is ok, "macro environment")
        macro[e] = passed
        wired &= passed
        effective &= ok
    require(canonical(w["macro"]) == canonical("NOT_APPLICABLE" if arm == STATIC else macro)
            and w["wiring"] == ("WIRING_PASS" if wired else "WIRING_FAIL")
            and w["effect"] == ("EFFECT_PASS" if effective else "EFFECT_FAIL")
            and w["eligible"] is (wired and effective), "macro result")


def verify_wiring(wiring: Data, conditions: Data) -> None:
    seeds = conditions["seeds"]["search"]
    rounds = conditions["budget"]["rounds"]
    require(len(seeds) == len(set(seeds)) == 10 and all(type(s) is int for s in seeds)
            and type(rounds) is int and rounds == 32, "search budget")
    limits = conditions["wiring"]
    require(all(type(limits[k]) is int and limits[k] == n for k, n in
                (("legacy_trials", 10), ("legacy_min_pass_seeds", 7), ("legacy_search_info_min", 20))),
            "legacy thresholds")
    require(set(wiring) == {RANDOM, SA, STATIC, ABL, EVO}, "arms")
    for arm, w in wiring.items():
        if arm in (RANDOM, SA):
            verify_legacy(w, set(seeds), rounds, arm == SA)
        else:
            verify_macro(arm, w, set(seeds), rounds)


def verify(base: Path, expected: str) -> list[str]:
    require(bool(re.fullmatch("[a-fA-F0-9]{64}", expected)), "expected-official-sha256")
    raw = [safe(base/f"b2_v3_{key}.json").read_bytes() for key in NAMES]
    hashes = list(map(sha, raw))
    require(hashes[-1] == expected.lower(), "official hash")
    docs = list(map(json.loads, raw))
    c,p,m,f,r = docs
    require(p["calib_report_sha256"] == m["calib_report_sha256"] == r["calib_report_sha256"] == hashes[0]
            and m["pilot_report_sha256"] == r["pilot_report_sha256"] == hashes[1]
            and f["manifest_sha256"] == r["manifest_sha256"] == hashes[2]
            and r["phase1_frozen_sha256"] == hashes[3], "chain")
    payload = m["prereg_payload"]
    sources = {k: sha(safe(ROOT/k).read_bytes()) for k in SOURCES}
    require(len(sources) == 13 and payload["sources"] == sources, "source mismatch")
    require(payload["conditions"]["version"] == "b2_v3", "version")
    prereg = sha(canonical(dict(sources=sources, conditions=payload["conditions"])))
    require(all(d["prereg_hash"] == prereg for d in docs), "prereg_hash")
    require(c["headroom_status"] == "HEADROOM_CONFIRMED" and p["time_gate"] == "PASS"
            and p["track1_parity"] is True and 0 <= p["estimated_seconds"] <= 1800, "prerequisites")
    require(c["ledgers"]["calibration_ledger"]["actual_episode_evals"] == 192, "calibration")
    ledger = r["ledgers"]["search_ledger"]
    require(ledger["synthesized_candidates"] == ledger["evaluated_candidates"] == 25600
            and ledger["actual_episode_evals"] == ledger["actual_env_resets"] == 204800
            and ledger["invalid_candidates"] == 0 and ledger["attempted_steps"] == ledger["succeeded_steps"],
            "search parity")
    trials = r["trials"]
    require(len(trials) == 100 and set(trials) == set(f["candidates"]) == set(m["best"]), "trials")
    for key, row in f["candidates"].items():
        require(sha(canonical(row["ir"])) == row["sha256"] == m["best"][key]
                and row["ledger"] == trials[key], "frozen candidate")
        t = trials[key]
        require(t["synthesized_candidates"] == t["evaluated_candidates"] == 256
                and t["actual_episode_evals"] == t["actual_env_resets"] == 2048
                and t["invalid_candidates"] == 0 and t["attempted_steps"] == t["succeeded_steps"], key)
    require(all(t.keys() == ledger.keys() and all(type(v) is int and v >= 0 for v in t.values())
                for t in trials.values()), "ledger fields")
    require(all(type(v) is int and sum(t[k] for t in trials.values()) == v
                for k,v in ledger.items()), "ledger sum")
    for key in ("skipped_or_cached_evals","internal_probe_calls","oe_probe_calls",
                "pruned_candidates","unfinished_candidates"):
        require(ledger[key] == 0, key)
    verify_wiring(r["wiring"], payload["conditions"])
    require(canonical(r["wiring"]) == canonical(m["wiring"]) and overall(r) == r["b2_overall_status"], "overall")
    lines = ["## Artifacts", "|Name|Bytes|SHA-256|", "|---|---:|---|"]
    lines += [f"|b2_v3_{k}.json|{len(b)}|{h}|" for k,b,h in zip(NAMES,raw,hashes,strict=True)]
    for section in ("prereg_hash","primary_error","comparison_validity","selection_result","winner",
                    "b2_overall_status","stats","paired","macro_totals","macro_trials","wiring",
                    "obs_dependence_status_by_env","closed_loop_status","state_contribution_status",
                    "causal","ledgers"):
        lines.extend(["", "## "+section, "```json", json.dumps(r.get(section), indent=2, allow_nan=False), "```"])
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--expected-official-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        base = target(args.target_dir)
        lines = ["# B-2 audit", "", *verify_old(), "", *verify(base, args.expected_official_sha256)]
        for cmd in (("status","--short"), ("diff","--stat")):
            lines.extend(["## git "+" ".join(cmd), "```", git(*cmd), "```"])
        print("\n".join(lines))
        return 0
    except (ValueError, AttributeError, OverflowError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
