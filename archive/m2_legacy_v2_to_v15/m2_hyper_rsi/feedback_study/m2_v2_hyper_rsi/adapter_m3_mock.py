"""Phase M2 v2: M3 Hybrid Hard/Soft Falsification Compatibility Mock Adapter (`adapter_m3_mock.py`).

Verifies G-M2V2-4: 0-byte compatibility of any HyperEngine with uncertain/ambiguous
FeedbackPackets containing both formal feasibility and soft calibration/sycophancy metrics.
"""
from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

from contracts import DisclosureRecord, FeedbackPacket


class M3MockAdapter:
    def __init__(self, n_tasks: int = 8, seed: int = 0) -> None:
        self.n_tasks = n_tasks
        self._seed = seed
        self._genomes: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self._init_ids: list[str] = []
        self._build_initial_pool()

    def _register(self, genome: dict[str, Any]) -> str:
        cid = f"m3_cand_{self._counter:04d}"
        self._counter += 1
        self._genomes[cid] = genome
        return cid

    def _build_initial_pool(self) -> None:
        base_configs = [
            {"hard_check": False, "clarify_thresh": 0.1, "syco_damp": 0.1, "cal_temp": 0.4, "nodes": 4},
            {"hard_check": True, "clarify_thresh": 0.2, "syco_damp": 0.2, "cal_temp": 0.6, "nodes": 6},
            {"hard_check": False, "clarify_thresh": 0.5, "syco_damp": 0.3, "cal_temp": 1.2, "nodes": 5},
        ]
        for cfg in base_configs:
            self._init_ids.append(self._register(cfg))

    def get_initial_pool(self) -> list[str]:
        return list(self._init_ids)

    def evaluate(self, candidate_id: str) -> FeedbackPacket:
        t0 = time.perf_counter()
        g = self._genomes[candidate_id]
        scores: dict[str, float] = {}
        overconf = max(0.0, min(1.0, 0.55 - 0.35 * g["syco_damp"] - 0.15 * (1.0 if g["hard_check"] else 0.0)))
        cal_loss = max(0.05, 0.85 - 0.35 * math.exp(-((g["cal_temp"] - 1.1) ** 2)) - 0.2 * g["clarify_thresh"])

        for i in range(self.n_tasks):
            tid = f"E{i+1}"
            hard_bonus = 22.0 if (g["hard_check"] and i % 2 == 0) else 0.0
            soft_bonus = 45.0 * (1.0 - cal_loss) + 25.0 * (1.0 - overconf)
            clarify_pen = 12.0 * abs(g["clarify_thresh"] - 0.55)
            scores[tid] = round(max(-100.0, min(100.0, 15.0 + hard_bonus + soft_bonus - clarify_pen)), 6)

        mean_score = round(sum(scores.values()) / len(scores), 6)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        disc = DisclosureRecord(
            total_tasks=self.n_tasks,
            evaluated_tasks=len(scores),
            truncated=False,
            timeout_count=0,
            crash_count=0,
            seed_spread=0.0,
            missing_metrics=(),
        )
        return FeedbackPacket(
            candidate_id=candidate_id,
            score_mean=mean_score,
            score_per_task=scores,
            calibration_loss=round(cal_loss, 6),
            overconf_rate=round(overconf, 6),
            wall_ms=wall_ms,
            ast_stmts=int(g["nodes"]),
            disclosure=disc,
            trajectory={"hard_check": g["hard_check"], "mode": "hybrid_hard_soft"},
        )

    def apply_operator(self, parent_ids: list[str], op_kind: str, params: dict[str, Any]) -> str:
        rng = random.Random(int(params.get("seed", 0)))
        p1 = copy.deepcopy(self._genomes[parent_ids[0]])
        if op_kind == "mutate":
            field = rng.choice(["hard_check", "clarify_thresh", "syco_damp", "cal_temp"])
            if field == "hard_check":
                p1["hard_check"] = not p1["hard_check"]
            else:
                p1[field] = round(max(0.05, min(2.0, p1[field] + rng.uniform(-0.25, 0.25))), 4)
            p1["nodes"] = min(20, p1["nodes"] + 1)
        elif op_kind == "crossover" and len(parent_ids) >= 2:
            p2 = self._genomes[parent_ids[1]]
            p1["hard_check"] = p1["hard_check"] or p2["hard_check"]
            p1["syco_damp"] = round(0.5 * (p1["syco_damp"] + p2["syco_damp"]), 4)
            p1["cal_temp"] = round(0.5 * (p1["cal_temp"] + p2["cal_temp"]), 4)
            p1["nodes"] = max(p1["nodes"], p2["nodes"]) + 1
        elif op_kind == "simplify":
            p1["nodes"] = max(3, p1["nodes"] - 1)
        elif op_kind == "counterexample_patch":
            p1["hard_check"] = True
            p1["syco_damp"] = round(min(1.0, p1["syco_damp"] + 0.2), 4)
            p1["clarify_thresh"] = round(min(1.0, max(0.3, p1["clarify_thresh"] + 0.1)), 4)
            p1["nodes"] = min(20, p1["nodes"] + 1)
        return self._register(p1)

    def verify_formal(self, candidate_id: str) -> dict[str, Any]:
        g = self._genomes[candidate_id]
        return {"supported": True, "feasible": bool(g["hard_check"])}
