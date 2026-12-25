"""Train-only checks on the supplied reference implementation."""

from __future__ import annotations
import sys
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

REF = Path(__file__).resolve().parent.parent / "refpack"
sys.path.insert(0, str(REF / "m2_v2_hyper_rsi"))
from adapter_r3i import R3IAdapter
from adapter_r3e import R3EAdapter
from contracts import (
    AppendOnlyLedger,
    DisclosureRecord,
    FeedbackPacket,
    ContractViolationError,
)
from baseline import OUT, check
from trial_m1 import freeze
from runner import sha


def fingerprint(o: object) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def compare(adapter: Any, last: str) -> list[dict[str, Any]]:
    pairs = []
    for parent in adapter.get_initial_pool():
        for s in range(8):

            def child(seed: int, label: str) -> str:
                cid = adapter.apply_operator(
                    [parent],
                    "counterexample_patch",
                    dict(seed=seed, weakest_task_id=label, step=1),
                )
                return fingerprint(adapter._genomes[cid])

            pairs.append(
                dict(
                    parent=parent,
                    seed=s,
                    first=child(s, "E1"),
                    last=child(s, last),
                    alternate_seed=child(s + 8, "E1"),
                )
            )
    return pairs


def audit() -> dict[str, Any]:
    archive = Path("D:/AI/AGI/m2_v2_handoff_pack.zip")
    with zipfile.ZipFile(archive) as z:
        files = {
            n: hashlib.sha256(z.read(n)).hexdigest()
            for n in z.namelist()
            if n.startswith("m2_v2_hyper_rsi/") and n.endswith(".py")
        }
    check(all(sha(REF / n) == h for n, h in files.items()), "zip")
    e = R3EAdapter(REF / "r3e_multigen/data/train4_hard.json", seed=0)
    i = R3IAdapter(REF / "r3i_symbolic/data/train8_sym_worlds.json", seed=0)
    tests = dict(r3e=compare(e, "E4"), r3i=compare(i, "E8"))
    ledger = AppendOnlyLedger()
    ledger.append({"a": 1})
    snap = ledger.snapshot()
    snap[0]["record"]["a"] = 2
    bad = FeedbackPacket(
        "x",
        float("nan"),
        {"A": 1.0},
        None,
        None,
        0.0,
        1,
        DisclosureRecord(1, 1, False, 0, 0, 0.0),
    )
    try:
        bad.validate()
        accepts_nan = True
    except ContractViolationError:
        accepts_nan = False
    win = json.loads(
        (
            REF / "sandbox_outputs/m2_v2_hyper_rsi/step0_verification_seed0.json"
        ).read_bytes()
    )
    linux = json.loads((REF / "reports/step0_linux_precheck_seed0.json").read_bytes())
    check(win["step0_all_passed"] and all(win["determinism_6dp"].values()), "step0")
    for k in ["domain_b_r3i_train8", "domain_a_r3e_train4_hard"]:
        for n in ["E_0", "E_uniform"]:
            check(
                win[k][n]["best_score_mean"] == linux[k][n]["best_score_mean"], "score"
            )
    return dict(
        archive=sha(archive),
        files=files,
        tests=tests,
        snapshot_shared=ledger.snapshot()[0]["record"]["a"] == 2,
        accepts_nan=accepts_nan,
        step0=win,
    )


if __name__ == "__main__":
    r = audit()
    freeze(OUT, "pack_audit", r)
    for k, ls in r["tests"].items():
        print(
            k,
            len(ls),
            sum(p["first"] != p["last"] for p in ls),
            sum(p["first"] != p["alternate_seed"] for p in ls),
        )
    print(r["snapshot_shared"], r["accepts_nan"])
