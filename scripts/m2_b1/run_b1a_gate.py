"""One-shot public compatibility gate. No per-world metrics are persisted."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "scripts.m2_b1"

from .host_r3h import (
    ROOT,
    audit_b1_non_contact,
    canonical,
    digest,
    evaluate,
    guard_contact,
    integrity_hashes,
    load_worlds,
    verify_integrity_hashes,
)
from .ir_spec import Limits, measure_ir_structure, validate_ir_program
from .references import (
    REFERENCE_LIMITS,
    build_oracle_upper_ir,
    build_ref_classical_ir,
    build_ref_naive_det_ir,
    eval_ref_naive_legacy_py,
    original,
)

SEEDS = (0, 1, 2)
OUT = ROOT / "sandbox_outputs/m2_b1"


def main() -> int:
    start = perf_counter()
    programs = {
        "REF_CLASSICAL_IR": build_ref_classical_ir(),
        "REF_NAIVE_DET_IR": build_ref_naive_det_ir(),
        "ORACLE_UPPER_IR": build_oracle_upper_ir(),
    }
    for prog in programs.values():
        validate_ir_program(prog, REFERENCE_LIMITS)

    def snapshot() -> dict[str, str]:
        hashes = integrity_hashes([w["world_id"] for w in load_worlds()], SEEDS)
        return hashes | {k: digest(canonical(asdict(p))) for k, p in programs.items()}

    before = snapshot()
    worlds = load_worlds()
    manifest = canonical(
        {
            "sha256": before,
            "seeds": SEEDS,
            "split": [w["world_id"] for w in worlds],
            "programs": {k: asdict(p) for k, p in programs.items()},
            "measurement_limits": asdict(REFERENCE_LIMITS),
            "provisional_limits": asdict(Limits()),
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "b1a_manifest.json"
    with path.open("xb") as handle:
        handle.write(manifest)
    audit_b1_non_contact()
    summary: dict[str, Any] = {}

    def finish(success: bool) -> int:
        verify_integrity_hashes(before, snapshot())
        if path.read_bytes() != manifest:
            raise RuntimeError("manifest modified")
        summary["integrity_verified"] = True
        summary["elapsed_seconds"] = round(perf_counter() - start, 4)
        encoded = json.dumps(summary, sort_keys=True, allow_nan=False)
        with (OUT / "b1a_summary.json").open("x", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
        print(encoded)
        return 0 if success else 1

    def fixed(name: str, compare: bool = False) -> float:
        prog = programs[name]
        stats = measure_ir_structure(prog)
        ceiling = Limits()
        fits = stats["N_tree"] <= ceiling.tree and all(
            stats[k] <= bound
            for k, bound in zip(("step_body", "summarize", "predict_query"), ceiling.parts)
        )
        scores: list[float] = []
        max_ops = 0
        max_pred = max_score = 0.0
        match = True
        for world in worlds:
            for seed in SEEDS:
                result = evaluate(prog, world, seed, limits=REFERENCE_LIMITS)
                max_ops = max(max_ops, result.ir_ops)
                scores.append(result.score)
                if compare:
                    ref = original(world, seed)
                    match &= ref.history == result.history
                    max_pred = max(
                        max_pred,
                        max(
                            abs(x - y)
                            for a, b in zip(result.predictions, ref.predictions, strict=True)
                            for x, y in zip(a, b, strict=True)
                        ),
                    )
                    max_score = max(max_score, abs(result.score - ref.score))
        if len(scores) != 24:
            raise RuntimeError("coverage")
        summary[name] = {**stats, "max_ir_ops": max_ops, "fits_provisional_limits": fits}
        if compare:
            summary.update(
                history_equal=match,
                max_prediction_error=max_pred,
                max_score_error=max_score,
                classical_reproduced=match and max_pred <= 1e-4 and max_score <= 0.05,
            )
        return fmean(scores)

    classical = fixed("REF_CLASSICAL_IR", True)
    if not summary["classical_reproduced"]:
        summary["verdict"] = "compatibility_failed"
        return finish(False)
    det = fixed("REF_NAIVE_DET_IR")
    legacy = eval_ref_naive_legacy_py(worlds, SEEDS)
    summary.update(Q_naive_det=det, Q_naive_legacy=legacy, Q_naive_floor=max(det, legacy))
    upper = fixed("ORACLE_UPPER_IR")
    summary["verdict"] = (
        "headroom_confirmed" if upper - classical >= 5.0 else "headroom_unconfirmed"
    )
    summary["search_failure"] = summary["bounded_inexpressibility"] = "not_tested"
    return finish(True)


if __name__ == "__main__":
    sys.addaudithook(guard_contact)
    raise SystemExit(main())
