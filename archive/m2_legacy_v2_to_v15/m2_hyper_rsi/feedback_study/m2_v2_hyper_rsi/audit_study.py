from __future__ import annotations
import json
from pathlib import Path
from statistics import mean
from study_io import Row, OUT, HERE, sha, key, load, require, make
from adapter_r3e import verify_and_score
from adapter_r3i import _run_genome_on_world
from feedback import witness
from contracts import AppendOnlyLedger
from experiment import learn


def inspect(r: Row) -> Row:
    packets = r["packets"]
    a = make(r["d"], r["seed"])
    index = {p["candidate_id"]: p for p in packets}
    require(len(index) == 24 and len(r["ledger"]) == 21 and r["seconds"] < 60, "limits")
    ledger = AppendOnlyLedger()
    changes = 0
    for entry, p in zip(r["ledger"], packets[3:], strict=True):
        rec = entry["record"]
        ledger.append(rec)
        require(rec["child"] == p["candidate_id"], "ledger child")
        info = p["trajectory"]["repair"]
        if info:
            parent = info["parent"]
            require(
                info["evidence"] == index[parent]["trajectory"]["cases"][info["label"]],
                "target",
            )
            require(
                info["before"] == key(r["genomes"][parent])
                and info["after"] == key(r["genomes"][rec["child"]]),
                "edit",
            )
            changes += 1
    require(ledger.snapshot() == r["ledger"], "ledger chain")
    for p in packets:
        require(
            abs(p["score_mean"] - mean(p["score_per_task"].values())) < 0.000001, "mean"
        )
        require(not p["disclosure"]["crash_count"], "crash")
    bid = r["output"]["best_candidate_id"]
    score = index[bid]["score_per_task"]
    require(
        r["best"] == max(p["score_mean"] for p in packets) == index[bid]["score_mean"],
        "best",
    )
    if r["d"] == "E":
        for i, (inst, x) in enumerate(zip(a.instances, r["solutions"], strict=True)):
            cert = witness(inst.raw, x)
            v = verify_and_score(inst.raw, x)
            require(
                cert == r["check"]["certificates"][i]
                and cert["feasible"] == v["feasible"]
                and round(v["score"], 6) == score[f"E{i + 1}"],
                "cert",
            )
    else:
        for j, w in enumerate(a.worlds):
            pred = _run_genome_on_world(r["genomes"][bid], w, seed=r["seed"] + 31 * j)
            require(abs(pred["score"] - score[f"E{j + 1}"]) < 1e-6, "replay")
    return dict(
        score=r["best"],
        tasks=score,
        seconds=r["seconds"],
        repairs=changes,
        structural=r["audit"],
        feasible=r["check"].get("feasible"),
        ops=[x["record"]["op"] for x in r["ledger"]],
    )


def main() -> Row:
    design = load("design")
    require(all(sha(HERE / p) == v for p, v in design["src"].items()), "source")
    require(
        design["plans"] == [learn(design["data"], b) for b in (False, True)], "learning"
    )
    ed = load("edits")
    require(sha(HERE.parent / "iterative.py") == ed["src"], "rewire")
    for stage in ed["rounds"]:
        for state, old in stage["old"].items():
            group = [r for r in stage["data"] if r["prev"] == state]
            if group:
                gains = {
                    o: sum(max(0.0, r["scores"][o] - r["baseline"]) for r in group)
                    for o in dict.fromkeys(
                        old
                        + ["mutate", "simplify", "crossover", "counterexample_patch"]
                    )
                }
                require(
                    sorted(gains, key=lambda k: gains[k], reverse=True)[:2]
                    == stage["new"][state],
                    "rewire",
                )
    ed["arms"].append("rotate")
    result: Row = {}
    for prefix, config in [("", design), ("next_", ed)]:
        for d in ("I", "E"):
            block: Row = {}
            for arm in config["arms"]:
                rows = [
                    inspect(load(f"{prefix}{d}_{s}_{arm}"))
                    for s in config.get("test", config.get("seeds"))
                ]
                block[arm] = dict(
                    avg=mean(r["score"] for r in rows),
                    seconds=mean(r["seconds"] for r in rows),
                    rows=rows,
                )
                print(
                    prefix + d,
                    arm,
                    round(block[arm]["avg"], 3),
                    [round(r["score"], 2) for r in rows],
                    round(block[arm]["seconds"], 2),
                    sum(
                        bool(r["structural"] and not r["structural"]["passed"])
                        for r in rows
                    ),
                )
            result[prefix + d] = block
    probes: Row = {}
    for d, pairs in load("probes").items():
        gaps = []
        for pair in pairs:
            if pair["seed"] == 0:
                a, b = pair["children"]
                for x, y in ((a, b), (b, a)):
                    k = x["label"]
                    gaps.append(round(x["scores"][k] - y["scores"][k], 6))
        probes[d] = dict(
            different=sum(
                a["hash"] != b["hash"] for a, b in (p["children"] for p in pairs)
            ),
            gaps=gaps,
        )
    print(probes)
    step = json.loads(
        (
            HERE.parent
            / "sandbox_outputs/m2_v2_hyper_rsi/fixed/step0_verification_seed0.json"
        ).read_bytes()
    )
    require(step["step0_all_passed"], "step0")
    return dict(
        stage="M2 feedback graph",
        rfc_version="Train prototype",
        invariants=dict(sealed_holdout_touched=False, external_api_calls=0),
        go_nogo_judgment=dict(formal=False, screen="NO-GO"),
        all_emitted_prompts=[],
        total_wall_sec=round(
            sum(
                row["seconds"]
                for block in result.values()
                for arm in block.values()
                for row in arm["rows"]
            ),
            4,
        ),
        wall_definition="sum of comparison trial elapsed seconds, includes parallel overlap",
        runs=result,
        probes=probes,
        step0=step,
        plans=ed["plans"],
        evaluations=dict(
            comparison=2304, initial_training=69, rewire=522, probe=18, mock=24
        ),
        files={
            str(p.relative_to(OUT.parent)): sha(p)
            for p in OUT.parent.rglob("*")
            if p.suffix in (".py", ".json")
            and not any(part.startswith(".") for part in p.parts)
        },
    )


if __name__ == "__main__":
    report = main()
    report["sha256"] = key(report)
    import sys

    if len(sys.argv) == 1:
        print("Verified", key(report))
        raise SystemExit(0)
    with Path(sys.argv[1]).open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(report, indent=2, ensure_ascii=False))
