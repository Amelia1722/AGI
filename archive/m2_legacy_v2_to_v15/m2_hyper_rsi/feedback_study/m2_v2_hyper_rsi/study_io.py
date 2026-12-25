from __future__ import annotations
import json
import hashlib
import math
from pathlib import Path
from dataclasses import replace
from typing import Any
from contracts import AppendOnlyLedger, ContractViolationError, ImmutableEnvAPI
from m2v2_runner import R3EAdapter, R3IAdapter, R3E_TRAIN4_PATH, R3I_TRAIN8_PATH
from feedback import key

Row = dict[str, Any]
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name: str, data: Any) -> None:
    path = OUT / (name + ".json")
    raw = json.dumps(
        dict(sha256=key(data), payload=data),
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=False,
    ).encode()
    if path.exists():
        require(path.read_bytes() == raw, "locked " + name)
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)


def load(name: str) -> Any:
    r = json.loads((OUT / (name + ".json")).read_bytes())
    require(key(r["payload"]) == r["sha256"], "hash " + name)
    return r["payload"]


def make(d: str, seed: int) -> Any:
    if d == "I":
        return R3IAdapter(R3I_TRAIN8_PATH, seed)
    if d == "E":
        return R3EAdapter(R3E_TRAIN4_PATH, seed)
    raise ValueError(d)


def probe() -> None:
    record = {"items": [1]}
    ledger = AppendOnlyLedger()
    ledger.append(record)
    record["items"][0] = 2
    ledger.snapshot()[0]["record"]["items"][0] = 3
    require(ledger.snapshot()[0]["record"]["items"] == [1], "ledger")
    results: Row = {}
    for d, last in [("I", "E8"), ("E", "E4")]:
        a = make(d, 0)
        env = ImmutableEnvAPI(a, 9, 120)
        pairs = []
        for pid in a.get_initial_pool():
            require(not env.verify_formal(pid)["checked"], "early proof")
            pkt = env.evaluate(pid)
            pkt.validate()
            require(not pkt.disclosure.crash_count, "crash")
            require(env.verify_formal(pid)["checked"] == (d == "E"), "witness")
            for bad in [
                replace(pkt, score_mean=math.nan),
                replace(pkt, wall_ms=math.inf),
                replace(pkt, score_mean=pkt.score_mean + 1),
                replace(pkt, trajectory={"missing": [math.nan]}),
            ]:
                try:
                    bad.validate()
                except ContractViolationError:
                    continue
                raise ValueError("invalid packet admitted")
            for seed in range(8):
                children = []
                for label in ["E1", last]:
                    cid = env.apply_operator(
                        [pid],
                        "counterexample_patch",
                        dict(seed=seed, weakest_task_id=label),
                    )
                    info = a.repairs[cid]
                    require(info["evidence"] == pkt.trajectory["cases"][label], "case")
                    row = dict(
                        case=info["evidence"], hash=key(a._genomes[cid]), label=label
                    )
                    if seed == 0:
                        child = env.evaluate(cid)
                        require(not child.disclosure.crash_count, "crash")
                        row["scores"] = child.score_per_task
                        row["parent"] = pkt.score_per_task
                    children.append(row)
                pairs.append(dict(pid=pid, seed=seed, children=children))
        diffs = sum(r["children"][0]["hash"] != r["children"][1]["hash"] for r in pairs)
        print(d, diffs, len(pairs), flush=True)
        require(diffs > 0, "dead target")
        results[d] = pairs
    save("probes", results)


if __name__ == "__main__":
    probe()
