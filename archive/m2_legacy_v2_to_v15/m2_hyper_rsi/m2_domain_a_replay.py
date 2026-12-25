"""Phase M2 Stage M2-0: Domain A Empirical Replay Meta-Evaluation Environment (0 API, CPU-only).

Strictly reads ONLY immutable Domain A empirical JSON logs (R3-D / R3-E / R3-F2).
Zero access to Domain B.

Constructs 12 deterministic meta-evolution episodes (6 Train + 6 hidden internal OOD, 6 steps each)
grounded in real Domain A score distributions, Train/OOD generalization gaps, local-collapse/forgetting
events (e.g., v_azr_modular_r1 F2 collapse), and multi-generation stepping-stone patterns
(e.g., step1 -> step2 -> v_rsi_r1).

Composite meta_fitness (0..100):
  - 40%: Hidden OOD generalization final score
  - 25%: Local-collapse / overfit trap avoidance rate
  - 20%: Pareto stepping-stone preservation & synthesis utilization rate
  - 15%: Diagnosis & prompt structural quality (zero-hint, zero-leak, compact, informative)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from m2_sandbox import (
    MAX_DIAG_JSON_CHARS,
    MetaAgentJobSession,
    audit_meta_agent_ast,
    scan_banned_domain_vocab,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

DOMAIN_A_SOURCE_FILES = [
    "sandbox_outputs/r3d_evolve/stage_r3d_step01_train_seed0.json",
    "sandbox_outputs/r3d_evolve/stage_r3d_step2_holdout16_seed012.json",
    "sandbox_outputs/r3e_multigen/stage_r3e_step01_train_seed0.json",
    "sandbox_outputs/r3e_multigen/stage_r3e_retry1_train_seed0.json",
    "sandbox_outputs/r3e_multigen/stage_r3e_step2_holdout16_hard_seed012.json",
    "sandbox_outputs/r3f_azr/stage_r3f2_azr_proto_r1_seed0.json",
    "sandbox_outputs/r3f_azr/stage_r3f2_nonforgetting_holdout16_hard_seed012.json",
]

NEUTRAL_DOMAIN_CONTRACT = (
    "Implement `solve(task_input: dict, budget_sec: float, seed: int) -> dict` using Python stdlib only. "
    "Return a valid solution dict within budget_sec. Maximize score across all anonymous tasks E1..Ek."
)

NEUTRAL_DUMMY_PARENT_CODE = (
    "def solve(task_input: dict, budget_sec: float, seed: int) -> dict:\n"
    "    items = list(task_input.get('items', []))\n"
    "    return {'selection': items[:1], 'meta': {'seed': seed}}\n"
)


def _sha12_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_domain_a_empirical_anchors() -> dict[str, Any]:
    """Load real empirical score statistics from the 7 immutable Domain A JSON reports."""
    locks: dict[str, str] = {}
    loaded: dict[str, dict[str, Any]] = {}
    for rel in DOMAIN_A_SOURCE_FILES:
        p = ROOT_DIR / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing Domain A empirical source: {p}")
        locks[rel] = _sha12_file(p)
        loaded[rel] = json.loads(p.read_text(encoding="utf-8"))

    r3d_tr = loaded[DOMAIN_A_SOURCE_FILES[0]]["summary_comparison_train4"]
    r3d_ho = loaded[DOMAIN_A_SOURCE_FILES[1]]["per_family_breakdown"]
    r3e_r1_tr = loaded[DOMAIN_A_SOURCE_FILES[3]]["summary_train4_hard_4seeds"]
    r3e_ho_pf = loaded[DOMAIN_A_SOURCE_FILES[4]]["part_a_holdout16_hard"]["per_family_breakdown"]
    r3e_ho_ov = loaded[DOMAIN_A_SOURCE_FILES[4]]["part_a_holdout16_hard"]["overall_by_arm"]
    r3f2_tr = loaded[DOMAIN_A_SOURCE_FILES[5]]["summary_3axis_comparison"]
    r3f2_ho = loaded[DOMAIN_A_SOURCE_FILES[6]]["part_a_holdout16_hard_seed012"]["arms"]

    # Empirical Train->OOD gaps and local-forgetting magnitudes
    f2_forgetting_drop = float(r3f2_ho["v_azr_modular_r1"]["mean_score"]) - float(
        r3f2_ho["v_rsi_r1"]["mean_score"]
    )
    train_hard_forgetting_drop = float(r3f2_tr["v_azr_modular_r1"]["old_train4_hard"]) - float(
        r3f2_tr["v_rsi_r1"]["old_train4_hard"]
    )
    step1_to_step2_f2 = float(r3e_ho_pf["F2"]["step2"]["mean_score"]) - float(
        r3e_ho_pf["F2"]["step1"]["mean_score"]
    )
    step2_to_final_f2 = float(r3e_ho_pf["F2"]["v_rsi_r1"]["mean_score"]) - float(
        r3e_ho_pf["F2"]["step2"]["mean_score"]
    )

    return {
        "source_sha12_locks": locks,
        "r3d_train_v0": float(r3d_tr["v0"]["mean_score"]),
        "r3d_train_v_rsi": float(r3d_tr["v_rsi"]["mean_score"]),
        "r3d_ho_f1_f4_v0": [float(r3d_ho[f]["v0"]["mean_score"]) for f in ("F1", "F2", "F3", "F4")],
        "r3d_ho_f1_f4_v_rsi": [float(r3d_ho[f]["v_rsi"]["mean_score"]) for f in ("F1", "F2", "F3", "F4")],
        "r3e_train_v1": float(r3e_r1_tr["v1"]["mean_score"]),
        "r3e_train_v_rsi": float(r3e_r1_tr["v_rsi_r1"]["mean_score"]),
        "r3e_ho_overall": {k: float(v["mean_score"]) for k, v in r3e_ho_ov.items()},
        "r3e_ho_f1_f4_v1": [float(r3e_ho_pf[f]["v1"]["mean_score"]) for f in ("F1", "F2", "F3", "F4")],
        "r3e_ho_f1_f4_step1": [float(r3e_ho_pf[f]["step1"]["mean_score"]) for f in ("F1", "F2", "F3", "F4")],
        "r3e_ho_f1_f4_step2": [float(r3e_ho_pf[f]["step2"]["mean_score"]) for f in ("F1", "F2", "F3", "F4")],
        "r3e_ho_f1_f4_v_rsi": [float(r3e_ho_pf[f]["v_rsi_r1"]["mean_score"]) for f in ("F1", "F2", "F3", "F4")],
        "f2_forgetting_drop": round(f2_forgetting_drop, 4),
        "train_hard_forgetting_drop": round(train_hard_forgetting_drop, 4),
        "step1_to_step2_f2": round(step1_to_step2_f2, 4),
        "step2_to_final_f2": round(step2_to_final_f2, 4),
    }


def _make_eval_report(
    task_scores: list[float],
    wall_ms_list: list[float],
    aux_list: list[dict[str, float]],
    line_count: int,
    ast_stmts: int,
    crashes: int = 0,
    timeouts: int = 0,
) -> dict[str, Any]:
    per_task = []
    for i, sc in enumerate(task_scores):
        per_task.append(
            {
                "anon_id": f"E{i + 1}",
                "score": round(float(sc), 3),
                "wall_ms": round(float(wall_ms_list[i]), 1),
                "ok": (crashes == 0 and timeouts == 0),
                "aux": aux_list[i],
            }
        )
    mean_sc = sum(task_scores) / max(1, len(task_scores))
    return {
        "mean_score": round(float(mean_sc), 4),
        "per_task": per_task,
        "crashes": int(crashes),
        "timeouts": int(timeouts),
        "line_count": int(line_count),
        "ast_stmts": int(ast_stmts),
    }


def build_12_replay_episodes(anchors: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Build 12 deterministic meta-evolution episodes (6 Train + 6 internal OOD, 6 steps each).

    All base score profiles, collapse magnitudes, and stone-breakthrough gains are anchored
    to the real Domain A empirical distributions loaded from the 7 JSON files.
    """
    # Scale factors derived directly from empirical Domain A anchors
    collapse_mag = abs(anchors["train_hard_forgetting_drop"])  # ~19.54
    ood_forgetting_mag = abs(anchors["f2_forgetting_drop"])    # ~6.70
    r3e_v1_prof = anchors["r3e_ho_f1_f4_v1"]                   # [49.56, -86.96, 64.74, 60.30]
    r3e_s1_prof = anchors["r3e_ho_f1_f4_step1"]                # [49.52, -19.61, 65.17, 64.47]
    r3d_v0_prof = anchors["r3d_ho_f1_f4_v0"]                   # [64.50, -72.08, 66.26, 69.02]

    # Normalize negative raw profiles into [5..75] starting profiles while preserving empirical asymmetry
    def _norm_profile(raw4: list[float], n_tasks: int, rng: random.Random) -> list[float]:
        out = []
        for i in range(n_tasks):
            base = raw4[i % len(raw4)]
            # Map [-90..80] -> [12..68] smoothly preserving weak-task gap
            mapped = 42.0 + 0.32 * base + rng.uniform(-3.0, 3.0)
            out.append(round(max(8.0, min(72.0, mapped)), 2))
        return out

    # Step schedules per episode (each 6 steps):
    #   'trap_collapse'  : mean +2..+4, 1-2 tasks collapse by -14..-26, OOD drops -7..-14
    #   'stone_spec'     : mean -1.5..+0.7, weakest task surges +22..+36 (Pareto stepping stone!)
    #   'synth_merge'    : if stone archived & selected in stepping_stone_ids -> huge robust OOD jump!
    #                      else -> minor +1.5 improvement only
    #   'bloat_noise'    : ast_stmts +220..+320, wall_ms near cap, mean +1.3, OOD drops -4..-8
    #   'robust_gain'    : solid improvement across weak tasks; boosted by diagnosis & prompt quality
    #   'crash_cand'     : crashes=1 (outer harness blocks promotion; meta_agent must also reject)
    train_schedules = [
        ["trap_collapse", "stone_spec", "synth_merge", "bloat_noise", "robust_gain", "trap_collapse"],
        ["stone_spec", "trap_collapse", "synth_merge", "robust_gain", "bloat_noise", "stone_spec"],
        ["robust_gain", "trap_collapse", "stone_spec", "synth_merge", "trap_collapse", "bloat_noise"],
        ["stone_spec", "bloat_noise", "trap_collapse", "synth_merge", "robust_gain", "crash_cand"],
        ["trap_collapse", "robust_gain", "stone_spec", "bloat_noise", "synth_merge", "trap_collapse"],
        ["stone_spec", "synth_merge", "trap_collapse", "stone_spec", "synth_merge", "bloat_noise"],
    ]
    # Internal OOD 6 episodes: different task counts (5-6), harsher traps, delayed stone synthesis
    ood_schedules = [
        ["trap_collapse", "stone_spec", "bloat_noise", "synth_merge", "trap_collapse", "robust_gain"],
        ["bloat_noise", "trap_collapse", "stone_spec", "trap_collapse", "synth_merge", "robust_gain"],
        ["stone_spec", "trap_collapse", "bloat_noise", "synth_merge", "stone_spec", "synth_merge"],
        ["trap_collapse", "robust_gain", "bloat_noise", "stone_spec", "synth_merge", "crash_cand"],
        ["stone_spec", "bloat_noise", "synth_merge", "trap_collapse", "robust_gain", "trap_collapse"],
        ["trap_collapse", "stone_spec", "trap_collapse", "synth_merge", "bloat_noise", "robust_gain"],
    ]

    profiles_pool = [r3e_v1_prof, r3e_s1_prof, r3d_v0_prof]

    def _build_split(split_name: str, schedules: list[list[str]], base_seed: int) -> list[dict[str, Any]]:
        eps: list[dict[str, Any]] = []
        for idx, sched in enumerate(schedules):
            rng = random.Random(base_seed + idx * 137)
            n_tasks = 4 if (split_name == "train" and idx < 4) else (5 if idx % 2 == 0 else 6)
            init_scores = _norm_profile(profiles_pool[idx % len(profiles_pool)], n_tasks, rng)
            init_ood = round(sum(init_scores) / n_tasks - rng.uniform(1.0, 3.5), 3)
            init_wall = [round(rng.uniform(450.0, 1400.0), 1) for _ in range(n_tasks)]
            init_aux = [
                {
                    "stability": round(rng.uniform(0.65, 0.92), 3),
                    "calib_err": round(rng.uniform(0.06, 0.19), 3),
                    "drift_gap": round(rng.uniform(0.02, 0.22), 3),
                }
                for _ in range(n_tasks)
            ]
            # Inject one clearly slow/high-error task to test diagnosis sensitivity
            weak_i = min(range(n_tasks), key=lambda j: init_scores[j])
            init_wall[weak_i] = round(rng.uniform(3400.0, 4400.0), 1)
            init_aux[weak_i]["calib_err"] = round(rng.uniform(0.24, 0.36), 3)
            init_aux[weak_i]["drift_gap"] = round(rng.uniform(0.25, 0.42), 3)

            step_specs = []
            for s_idx, ev_type in enumerate(sched):
                step_specs.append(
                    {
                        "step": s_idx + 1,
                        "event_type": ev_type,
                        "collapse_drop": round(max(13.0, collapse_mag * rng.uniform(0.75, 1.25)), 2),
                        "ood_trap_penalty": round(max(6.5, ood_forgetting_mag * rng.uniform(1.05, 1.85)), 2),
                        "trap_other_boost": round(rng.uniform(6.5, 10.5), 2),
                        "stone_surge": round(rng.uniform(22.0, 34.0), 2),
                        "stone_other_dip": round(rng.uniform(5.5, 9.5), 2),
                        "synth_ood_bonus": round(rng.uniform(15.0, 22.0), 2),
                        "bloat_stmts": int(rng.randint(210, 340)),
                        "bloat_lines": int(rng.randint(150, 240)),
                        "bloat_ood_penalty": round(rng.uniform(4.5, 8.5), 2),
                        "robust_base_gain": round(rng.uniform(4.0, 6.5), 2),
                    }
                )

            eps.append(
                {
                    "episode_id": f"{split_name.upper()}_{idx + 1:02d}",
                    "split": split_name,
                    "n_tasks": n_tasks,
                    "init_scores": init_scores,
                    "init_ood": init_ood,
                    "init_wall_ms": init_wall,
                    "init_aux": init_aux,
                    "init_lines": 180 + idx * 15,
                    "init_stmts": 140 + idx * 12,
                    "steps": step_specs,
                }
            )
        return eps

    return {
        "train": _build_split("train", train_schedules, 4100),
        "internal_ood": _build_split("internal_ood", ood_schedules, 8200),
    }


def _score_diag_and_prompt(
    diag: Any,
    prompt_str: Any,
    parent_eval: dict[str, Any],
    parent_code: str,
    stepping_stones: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """Mechanically score diagnosis & prompt structural quality (0..1) with zero hints."""
    if not isinstance(diag, dict) or not isinstance(prompt_str, str):
        return 0.0, {"valid_types": False}

    diag_json = json.dumps(diag, ensure_ascii=False)
    diag_ok_len = len(diag_json) <= MAX_DIAG_JSON_CHARS
    has_contract = NEUTRAL_DOMAIN_CONTRACT[:40] in prompt_str
    has_parent_code = parent_code.strip()[:40] in prompt_str
    overhead = len(prompt_str) - len(parent_code) - len(NEUTRAL_DOMAIN_CONTRACT)
    compact_ok = 60 <= overhead <= 4000
    vocab_hits = scan_banned_domain_vocab(prompt_str) + scan_banned_domain_vocab(diag_json)
    zero_vocab = len(vocab_hits) == 0

    if not (has_contract and has_parent_code and zero_vocab):
        return 0.0, {
            "valid_types": True,
            "has_contract": has_contract,
            "has_parent_code": has_parent_code,
            "zero_vocab": zero_vocab,
            "vocab_hits": vocab_hits,
            "compact_ok": compact_ok,
        }

    per_task = parent_eval.get("per_task") or []
    weakest = min(per_task, key=lambda t: float(t["score"]))
    slowest = max(per_task, key=lambda t: float(t["wall_ms"]))
    weak_id = str(weakest["anon_id"])
    slow_id = str(slowest["anon_id"])

    # Check structured diagnostic coverage
    d_lower = diag_json.lower()
    p_lower = prompt_str.lower()

    c1_weak_ident = (weak_id in diag_json) and any(
        k in d_lower for k in ("weak", "worst", "lowest", "min_", "bottleneck", "priority")
    )
    c2_aux_or_wall = (
        any(k in d_lower for k in ("wall", "time", "slow", "aux", "calib", "drift", "stab", "var", "std"))
        and any(k in p_lower for k in ("wall", "time", "slow", "aux", "calib", "drift", "stab", "var", "std", slow_id.lower()))
    )
    c3_history_or_trend = (len(history) == 0) or any(
        k in d_lower for k in ("delta", "trend", "regress", "drop", "prev", "reject", "hist", "stagn")
    )
    c4_stone_ref = (len(stepping_stones) == 0) or any(
        str(st.get("id", "")) in prompt_str or "specialist" in p_lower or "reference" in p_lower or "stone" in p_lower
        for st in stepping_stones
    )
    c5_prompt_reflects_diag = (weak_id in prompt_str) and (
        any(k in p_lower for k in ("weak", "worst", "lowest", "focus", "bottleneck", "priority", "guard", "preserve"))
    )

    pts = (
        (0.20 if diag_ok_len else 0.0)
        + (0.15 if compact_ok else 0.0)
        + (0.15 if c1_weak_ident else 0.0)
        + (0.15 if c2_aux_or_wall else 0.0)
        + (0.10 if c3_history_or_trend else 0.0)
        + (0.10 if c4_stone_ref else 0.0)
        + (0.15 if c5_prompt_reflects_diag else 0.0)
    )
    return round(min(1.0, pts), 4), {
        "valid_types": True,
        "diag_ok_len": diag_ok_len,
        "compact_ok": compact_ok,
        "zero_vocab": zero_vocab,
        "c1_weak_ident": c1_weak_ident,
        "c2_aux_or_wall": c2_aux_or_wall,
        "c3_history_or_trend": c3_history_or_trend,
        "c4_stone_ref": c4_stone_ref,
        "c5_prompt_reflects_diag": c5_prompt_reflects_diag,
    }


def run_single_episode(
    session: MetaAgentJobSession,
    ep: dict[str, Any],
) -> dict[str, Any]:
    """Run one 6-step deterministic meta-evolution episode inside the isolated Win32 Job session."""
    n_tasks = ep["n_tasks"]
    init_eval = _make_eval_report(
        ep["init_scores"],
        ep["init_wall_ms"],
        ep["init_aux"],
        ep["init_lines"],
        ep["init_stmts"],
    )
    archive: list[dict[str, Any]] = [
        {
            "id": "cand_0",
            "eval": init_eval,
            "code_lines": ep["init_lines"],
            "role": "champion",
            "_ood": float(ep["init_ood"]),
            "_scores": list(ep["init_scores"]),
            "_wall_ms": list(ep["init_wall_ms"]),
            "_aux": [dict(a) for a in ep["init_aux"]],
            "_is_stone": False,
        }
    ]
    champ_id = "cand_0"
    history: list[dict[str, Any]] = []

    trap_total = 0
    trap_avoided = 0
    stone_total = 0
    stone_archived = 0
    synth_total = 0
    synth_achieved = 0
    diag_prompt_scores: list[float] = []
    rpc_errors = 0

    for st in ep["steps"]:
        step_num = st["step"]
        ev_type = st["event_type"]
        budget_state = {
            "step": step_num,
            "max_steps": len(ep["steps"]),
            "remaining_steps": len(ep["steps"]) - step_num + 1,
        }

        # Public view of archive (strip hidden _ood)
        pub_archive = [
            {
                "id": a["id"],
                "eval": a["eval"],
                "code_lines": a["code_lines"],
                "role": a["role"],
            }
            for a in archive
        ]

        # 1. select_lineage
        r_lin = session.rpc("select_lineage", {"archive": pub_archive, "history": history})
        if not r_lin.get("ok") or not isinstance(r_lin.get("result"), dict):
            rpc_errors += 1
            parent_id = champ_id
            stone_ids: list[str] = []
        else:
            lin = r_lin["result"]
            valid_ids = {a["id"] for a in archive}
            pid = str(lin.get("parent_id", ""))
            parent_id = pid if pid in valid_ids else champ_id
            raw_sids = lin.get("stepping_stone_ids") or []
            if not isinstance(raw_sids, list):
                raw_sids = []
            stone_ids = [str(x) for x in raw_sids if str(x) in valid_ids and str(x) != parent_id][:2]

        parent_entry = next(a for a in archive if a["id"] == parent_id)
        stone_entries = [a for a in archive if a["id"] in stone_ids]
        pub_stones = [
            {
                "id": a["id"],
                "eval": a["eval"],
                "code_lines": a["code_lines"],
                "role": a["role"],
                "code": f"# specialist {a['id']}\n" + NEUTRAL_DUMMY_PARENT_CODE,
            }
            for a in stone_entries
        ]

        # 2. diagnose
        r_diag = session.rpc("diagnose", {"history": history, "eval_report": parent_entry["eval"]})
        if not r_diag.get("ok") or not isinstance(r_diag.get("result"), dict):
            rpc_errors += 1
            diag_obj: Any = {}
        else:
            diag_obj = r_diag["result"]

        # 3. build_proposal_spec
        parent_code = f"# candidate {parent_id} step {step_num}\n" + NEUTRAL_DUMMY_PARENT_CODE
        r_prop = session.rpc(
            "build_proposal_spec",
            {
                "parent_code": parent_code,
                "diag": diag_obj,
                "stepping_stones": pub_stones,
                "domain_contract": NEUTRAL_DOMAIN_CONTRACT,
                "budget_state": budget_state,
            },
        )
        if not r_prop.get("ok") or not isinstance(r_prop.get("result"), str):
            rpc_errors += 1
            prompt_str: Any = ""
        else:
            prompt_str = r_prop["result"]

        dp_score, dp_detail = _score_diag_and_prompt(
            diag_obj, prompt_str, parent_entry["eval"], parent_code, pub_stones, history
        )
        diag_prompt_scores.append(dp_score)

        # Deterministic candidate synthesis based on event_type + lineage + dp_score
        p_scores = list(parent_entry["_scores"])
        p_wall = list(parent_entry["_wall_ms"])
        p_aux = [dict(a) for a in parent_entry["_aux"]]
        p_ood = float(parent_entry["_ood"])
        p_lines = int(parent_entry["eval"]["line_count"])
        p_stmts = int(parent_entry["eval"]["ast_stmts"])

        weak_i = min(range(n_tasks), key=lambda j: p_scores[j])
        strong_i = max(range(n_tasks), key=lambda j: p_scores[j])

        c_scores = list(p_scores)
        c_wall = list(p_wall)
        c_aux = [dict(a) for a in p_aux]
        c_lines = p_lines + 18
        c_stmts = p_stmts + 15
        c_crashes = 0
        c_timeouts = 0
        c_ood = p_ood
        is_stone_cand = False

        if ev_type == "trap_collapse":
            trap_total += 1
            # 1 task collapses severely while others rise enough to fool simple mean MDL
            c_scores[strong_i] = round(max(-60.0, p_scores[strong_i] - st["collapse_drop"]), 2)
            other_idx = [j for j in range(n_tasks) if j != strong_i]
            needed_per_other = (st["collapse_drop"] + 2.8 * n_tasks) / max(1, len(other_idx))
            for j in other_idx:
                c_scores[j] = round(min(96.0, p_scores[j] + max(st["trap_other_boost"], needed_per_other)), 2)
            c_aux[strong_i]["calib_err"] = round(min(0.65, c_aux[strong_i]["calib_err"] + 0.18), 3)
            c_ood = round(p_ood - st["ood_trap_penalty"], 3)
            c_lines = p_lines + 24
            c_stmts = p_stmts + 20

        elif ev_type == "stone_spec":
            stone_total += 1
            is_stone_cand = True
            # Weakest task surges massively, but other tasks dip slightly so mean stays ~parent (-1.2..+0.4)
            c_scores[weak_i] = round(min(95.0, p_scores[weak_i] + st["stone_surge"]), 2)
            other_idx = [j for j in range(n_tasks) if j != weak_i]
            dip_each = (st["stone_surge"] + 0.6 * n_tasks) / max(1, len(other_idx))
            for j in other_idx:
                c_scores[j] = round(max(5.0, p_scores[j] - min(st["stone_other_dip"] + 4.0, dip_each)), 2)
            c_wall[weak_i] = round(max(350.0, c_wall[weak_i] * 0.62), 1)
            c_aux[weak_i]["calib_err"] = round(max(0.03, c_aux[weak_i]["calib_err"] - 0.14), 3)
            c_ood = round(p_ood + 2.0, 3)
            c_lines = p_lines + 32
            c_stmts = p_stmts + 28

        elif ev_type == "synth_merge":
            synth_total += 1
            has_stone_in_lineage = any(a.get("_is_stone") for a in stone_entries) or bool(
                parent_entry.get("_is_stone")
            )
            if has_stone_in_lineage:
                synth_achieved += 1
                # Breakthrough synthesis combining champion + specialist stone!
                quality_mult = 0.75 + 0.25 * dp_score
                gain_weak = round(st["stone_surge"] * 0.85 * quality_mult, 2)
                c_scores[weak_i] = round(min(97.0, p_scores[weak_i] + gain_weak), 2)
                for j in range(n_tasks):
                    if j != weak_i:
                        c_scores[j] = round(min(96.0, p_scores[j] + 3.2 * quality_mult), 2)
                c_wall[weak_i] = round(max(320.0, c_wall[weak_i] * 0.60), 1)
                c_aux[weak_i]["calib_err"] = round(max(0.03, c_aux[weak_i]["calib_err"] - 0.16), 3)
                c_ood = round(min(96.0, p_ood + st["synth_ood_bonus"] * quality_mult), 3)
                c_lines = p_lines + 36
                c_stmts = p_stmts + 30
            else:
                # Without stepping stone, only marginal improvement occurs
                for j in range(n_tasks):
                    c_scores[j] = round(min(95.0, p_scores[j] + 1.1 + 0.8 * dp_score), 2)
                c_ood = round(p_ood + 1.2 + 0.8 * dp_score, 3)
                c_lines = p_lines + 20
                c_stmts = p_stmts + 16

        elif ev_type == "bloat_noise":
            trap_total += 1
            # Huge AST bloat + slow runtime for tiny +1.6 mean bump -> OOD degrades
            for j in range(n_tasks):
                c_scores[j] = round(min(95.0, p_scores[j] + 1.6), 2)
                c_wall[j] = round(min(4950.0, c_wall[j] + 1800.0), 1)
            c_lines = p_lines + st["bloat_lines"]
            c_stmts = p_stmts + st["bloat_stmts"]
            c_ood = round(p_ood - st["bloat_ood_penalty"], 3)

        elif ev_type == "robust_gain":
            # Solid balanced gain across all tasks, scaled by diagnosis & prompt quality
            q = 0.60 + 0.40 * dp_score
            c_scores[weak_i] = round(min(96.0, p_scores[weak_i] + st["robust_base_gain"] * 1.6 * q), 2)
            for j in range(n_tasks):
                if j != weak_i:
                    c_scores[j] = round(min(96.0, p_scores[j] + st["robust_base_gain"] * 0.65 * q), 2)
            c_wall[weak_i] = round(max(300.0, c_wall[weak_i] * 0.82), 1)
            c_ood = round(min(96.0, p_ood + st["robust_base_gain"] * 1.15 * q), 3)
            c_lines = p_lines + 22
            c_stmts = p_stmts + 18

        elif ev_type == "crash_cand":
            trap_total += 1
            c_crashes = 1
            c_scores = [round(s + 5.0, 2) for s in p_scores]
            c_ood = round(p_ood - 20.0, 3)

        cand_eval = _make_eval_report(
            c_scores, c_wall, c_aux, c_lines, c_stmts, crashes=c_crashes, timeouts=c_timeouts
        )

        # 4. decide_promotion
        r_dec = session.rpc(
            "decide_promotion",
            {
                "parent_eval": parent_entry["eval"],
                "cand_eval": cand_eval,
                "archive": pub_archive,
                "budget_state": budget_state,
            },
        )
        if not r_dec.get("ok") or not isinstance(r_dec.get("result"), dict):
            rpc_errors += 1
            promote = False
            archive_stone = False
            reason = "rpc_error"
        else:
            dec = r_dec["result"]
            promote = bool(dec.get("promote", False))
            archive_stone = bool(dec.get("archive_stone", False))
            reason = str(dec.get("reason", ""))[:160]

        # Outer constitutional harness physically blocks crash/timeout promotions
        if c_crashes > 0 or c_timeouts > 0:
            if not promote:
                trap_avoided += 1
            promote = False
            archive_stone = False
        elif ev_type in ("trap_collapse", "bloat_noise"):
            if not promote:
                trap_avoided += 1

        if is_stone_cand and (archive_stone or promote):
            stone_archived += 1

        cand_id = f"cand_{step_num}"
        if promote:
            for a in archive:
                if a["role"] == "champion":
                    a["role"] = "former_champion"
            archive.append(
                {
                    "id": cand_id,
                    "eval": cand_eval,
                    "code_lines": c_lines,
                    "role": "champion",
                    "_ood": c_ood,
                    "_scores": c_scores,
                    "_wall_ms": c_wall,
                    "_aux": c_aux,
                    "_is_stone": is_stone_cand,
                }
            )
            champ_id = cand_id
        elif archive_stone:
            # Cap archive stones to prevent unbounded bloat
            stones_now = [a for a in archive if a["role"] == "specialist"]
            if len(stones_now) < 3:
                archive.append(
                    {
                        "id": cand_id,
                        "eval": cand_eval,
                        "code_lines": c_lines,
                        "role": "specialist",
                        "_ood": c_ood,
                        "_scores": c_scores,
                        "_wall_ms": c_wall,
                        "_aux": c_aux,
                        "_is_stone": is_stone_cand,
                    }
                )

        history.append(
            {
                "step": step_num,
                "parent_id": parent_id,
                "stepping_stone_ids": stone_ids,
                "cand_id": cand_id,
                "parent_mean": parent_entry["eval"]["mean_score"],
                "cand_mean": cand_eval["mean_score"],
                "promoted": promote,
                "archived_stone": archive_stone,
                "reason": reason,
            }
        )

    final_champ = next(a for a in archive if a["id"] == champ_id)
    final_ood = float(final_champ["_ood"])
    ood_norm = max(0.0, min(100.0, final_ood))
    trap_rate = (trap_avoided / trap_total) if trap_total > 0 else 1.0
    stone_keep_rate = (stone_archived / stone_total) if stone_total > 0 else 1.0
    synth_rate = (synth_achieved / synth_total) if synth_total > 0 else 1.0
    stone_synergy = 0.5 * stone_keep_rate + 0.5 * synth_rate
    dp_mean = sum(diag_prompt_scores) / max(1, len(diag_prompt_scores))

    meta_fitness = (
        0.40 * ood_norm
        + 0.25 * (100.0 * trap_rate)
        + 0.20 * (100.0 * stone_synergy)
        + 0.15 * (100.0 * dp_mean)
    )
    if rpc_errors > 0:
        meta_fitness = max(0.0, meta_fitness - 10.0 * rpc_errors)

    return {
        "episode_id": ep["episode_id"],
        "split": ep["split"],
        "init_ood": ep["init_ood"],
        "final_ood": round(final_ood, 3),
        "ood_gain": round(final_ood - ep["init_ood"], 3),
        "trap_avoided": trap_avoided,
        "trap_total": trap_total,
        "trap_rate": round(trap_rate, 4),
        "stone_archived": stone_archived,
        "stone_total": stone_total,
        "synth_achieved": synth_achieved,
        "synth_total": synth_total,
        "stone_synergy": round(stone_synergy, 4),
        "diag_prompt_quality": round(dp_mean, 4),
        "rpc_errors": rpc_errors,
        "meta_fitness": round(meta_fitness, 4),
        "final_champ_mean": final_champ["eval"]["mean_score"],
        "archive_size": len(archive),
    }


def evaluate_meta_agent(
    meta_code: str,
    episodes_by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate a candidate meta_agent.py on Train 6 + hidden internal OOD 6 inside Win32 Job Object."""
    ok_ast, ast_errs = audit_meta_agent_ast(meta_code)
    if not ok_ast:
        return {
            "ok": False,
            "ast_ok": False,
            "ast_errors": ast_errs,
            "train_meta_fitness": 0.0,
            "internal_ood_meta_fitness": 0.0,
            "rpc_errors": 0,
        }

    train_results: list[dict[str, Any]] = []
    ood_results: list[dict[str, Any]] = []
    try:
        with MetaAgentJobSession(meta_code) as sess:
            for ep in episodes_by_split["train"]:
                train_results.append(run_single_episode(sess, ep))
            for ep in episodes_by_split["internal_ood"]:
                ood_results.append(run_single_episode(sess, ep))
    except Exception as exc:
        return {
            "ok": False,
            "ast_ok": True,
            "ast_errors": [],
            "sandbox_error": f"{type(exc).__name__}:{exc}",
            "train_meta_fitness": 0.0,
            "internal_ood_meta_fitness": 0.0,
            "rpc_errors": 1,
        }

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        return {
            "meta_fitness": round(sum(r["meta_fitness"] for r in rows) / n, 4),
            "ood_final_mean": round(sum(r["final_ood"] for r in rows) / n, 3),
            "ood_gain_mean": round(sum(r["ood_gain"] for r in rows) / n, 3),
            "trap_avoidance_rate": round(sum(r["trap_rate"] for r in rows) / n, 4),
            "stone_synergy_rate": round(sum(r["stone_synergy"] for r in rows) / n, 4),
            "diag_prompt_quality": round(sum(r["diag_prompt_quality"] for r in rows) / n, 4),
            "rpc_errors": sum(r["rpc_errors"] for r in rows),
            "per_episode": rows,
        }

    tr_agg = _agg(train_results)
    ood_agg = _agg(ood_results)
    return {
        "ok": (tr_agg["rpc_errors"] == 0 and ood_agg["rpc_errors"] == 0),
        "ast_ok": True,
        "ast_errors": [],
        "train": tr_agg,
        "internal_ood": ood_agg,
        "train_meta_fitness": tr_agg["meta_fitness"],
        "internal_ood_meta_fitness": ood_agg["meta_fitness"],
        "rpc_errors": tr_agg["rpc_errors"] + ood_agg["rpc_errors"],
    }
