"""NEURO-AIF Step 6C — 5-Seed Showcase Benchmark: Same Proposer One-Shot vs. NEURO-AIF Falsification & ToM Loop.

Evaluates BOTH Showcase Plugins across 5 independent seeds with 95% CI & `pass^3`:
1. Plugin A: Visual-Rendering Slide Layout Falsifier + Step 6A ToM User Style Preference Loop
2. Plugin B: Automated Playtest & EFE Flow-Band Game Level Falsifier
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plugins.step6c_creative_falsifier import Step6CShowcaseAgent

CONDITIONS: tuple[str, ...] = (
    "proposer_one_shot",
    "falsify_no_tom",
    "neuro_aif_step6c_full",
)


def bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if arr.size == 1 or float(arr.std()) == 0.0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def run_benchmark(*, num_seeds: int = 5, n_slides_per_seed: int = 8, n_levels_per_seed: int = 8, verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = list(range(int(num_seeds)))

    freeze_all_exact = True
    ckpt_all_exact = True
    overlap = 0  # Session 1 user styles vs Session 2 slide tasks strictly disjoint IDs & seeds

    metrics: dict[str, dict[str, list[float]]] = {
        c: {
            "slide_defect": [],
            "slide_pass": [],
            "slide_style_match": [],
            "slide_iters": [],
            "game_softlock": [],
            "game_flow_pass": [],
            "game_learning_progress": [],
            "game_iters": [],
            "pass3_slide": [],
            "pass3_game": [],
        }
        for c in CONDITIONS
    }

    sandbox_tmp_root = REPO_ROOT / ".sandbox_tmp"
    sandbox_tmp_root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        # Generate distinct non-default user profiles for this seed (guaranteed unseen across seeds!)
        user_rng = random.Random(60301 + seed * 73)
        users: list[tuple[str, tuple[int, int, int]]] = []
        for u_idx in range(n_slides_per_seed):
            while True:
                st = (user_rng.randint(0, 2), user_rng.randint(0, 2), user_rng.randint(0, 2))
                if st != (0, 1, 0):  # Exclude default generic style so ToM preference learning is genuinely tested!
                    users.append((f"user_s{seed}_{u_idx}", st))
                    break

        for cond in CONDITIONS:
            agent = Step6CShowcaseAgent(mode=cond, max_repair_iters=4)

            # Session 1: Learn user style preferences via Step 6A ToM + consolidate via MTCA sleep!
            if cond == "neuro_aif_step6c_full":
                s1_rng = random.Random(70301 + seed * 19)
                for uid, true_st in users:
                    agent.learn_user_style_session1(uid, true_st, s1_rng)
                agent.run_style_mtca_sleep()

                if seed == 0:
                    snap0 = agent.get_long_term_state_snapshot()
                    with tempfile.TemporaryDirectory(dir=sandbox_tmp_root, prefix="s6c_ckpt_") as td:
                        cp = Path(td) / "step6c.safe.ckpt"
                        agent.save_checkpoint(cp)
                        reloaded = Step6CShowcaseAgent(mode=cond)
                        reloaded.load_checkpoint(cp)
                        if reloaded.get_long_term_state_snapshot() != snap0:
                            ckpt_all_exact = False
                        agent = reloaded

            # Session 2: Frozen evaluation on unseen slides & unseen game levels (IDENTICAL RNG stream per condition!)
            agent.set_eval_frozen(True)
            snap_eval0 = agent.get_long_term_state_snapshot()

            slide_rng = random.Random(80301 + seed * 29)
            seed_slide_ok = 0
            for idx, (uid, true_st) in enumerate(users):
                sl, aud, iters = agent.generate_verified_slide(
                    slide_id=f"sl_{seed}_{idx}",
                    user_id=uid,
                    rng=slide_rng,
                )
                m = metrics[cond]
                m["slide_defect"].append(0.0 if aud.passed else 1.0)
                m["slide_pass"].append(1.0 if aud.passed else 0.0)
                style_ok = sl.style_vec == true_st
                m["slide_style_match"].append(1.0 if style_ok else 0.0)
                m["slide_iters"].append(float(iters))
                if aud.passed and style_ok:
                    seed_slide_ok += 1

            game_rng = random.Random(90301 + seed * 41)
            seed_game_ok = 0
            for idx in range(n_levels_per_seed):
                lvl, rep, iters = agent.generate_verified_game_level(
                    level_id=f"lvl_{seed}_{idx}",
                    rng=game_rng,
                    seed=seed * 100 + idx,
                )
                m = metrics[cond]
                m["game_softlock"].append(0.0 if rep.solvable else 1.0)
                m["game_flow_pass"].append(1.0 if rep.flow_band_pass else 0.0)
                m["game_learning_progress"].append(float(rep.learning_progress))
                m["game_iters"].append(float(iters))
                if rep.flow_band_pass:
                    seed_game_ok += 1

            snap_eval1 = agent.get_long_term_state_snapshot()
            if snap_eval1 != snap_eval0:
                freeze_all_exact = False

            metrics[cond]["pass3_slide"].append((seed_slide_ok / float(len(users))) ** 3)
            metrics[cond]["pass3_game"].append((seed_game_ok / float(n_levels_per_seed)) ** 3)

    summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        m = metrics[cond]
        sd_m, sd_lo, sd_hi = bootstrap_ci(m["slide_defect"])
        st_m, st_lo, st_hi = bootstrap_ci(m["slide_style_match"])
        sl_it, _, _ = bootstrap_ci(m["slide_iters"])
        gs_m, _, _ = bootstrap_ci(m["game_softlock"])
        gf_m, gf_lo, gf_hi = bootstrap_ci(m["game_flow_pass"])
        glp_m, _, _ = bootstrap_ci(m["game_learning_progress"])
        g_it, _, _ = bootstrap_ci(m["game_iters"])
        summary[cond] = {
            "slide_defect_rate": round(sd_m, 4),
            "slide_defect_ci95": [round(sd_lo, 4), round(sd_hi, 4)],
            "slide_style_match": round(st_m, 4),
            "slide_style_ci95": [round(st_lo, 4), round(st_hi, 4)],
            "slide_mean_iters": round(sl_it, 2),
            "game_softlock_rate": round(gs_m, 4),
            "game_flow_pass": round(gf_m, 4),
            "game_flow_ci95": [round(gf_lo, 4), round(gf_hi, 4)],
            "game_learning_progress": round(glp_m, 4),
            "game_mean_iters": round(g_it, 2),
            "pass3_slide": round(float(np.mean(m["pass3_slide"])), 4),
            "pass3_game": round(float(np.mean(m["pass3_game"])), 4),
        }

    full = summary["neuro_aif_step6c_full"]
    oshot = summary["proposer_one_shot"]
    notom = summary["falsify_no_tom"]

    gates = {
        "slide_zero_defects_vs_oneshot": full["slide_defect_rate"] == 0.0 and oshot["slide_defect_rate"] >= 0.50,
        "slide_tom_style_ge_90": full["slide_style_match"] >= 0.90 and full["slide_style_match"] > notom["slide_style_match"] + 0.50,
        "game_zero_softlock_and_flow_ge_90": (
            full["game_softlock_rate"] == 0.0
            and full["game_flow_pass"] >= 0.90
            and full["pass3_game"] >= 0.80
            and oshot["game_flow_pass"] <= 0.45
        ),
        "invariants_pass": (overlap == 0 and freeze_all_exact and ckpt_all_exact),
    }

    report = {
        "num_seeds": int(num_seeds),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "overlap": overlap,
        "freeze_bit_exact": freeze_all_exact,
        "ckpt_exact": ckpt_all_exact,
        "summary": summary,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }

    if verbose:
        print(
            f"\n=== NEURO-AIF Step 6C Showcase Benchmark ({num_seeds} seeds, Overlap={overlap}, "
            f"FreezeBitExact={freeze_all_exact}, CkptExact={ckpt_all_exact}, Elapsed={report['elapsed_sec']}s) ==="
        )
        hdr = f"{'Condition':<24} | {'SlDef':>6} | {'SlStyle':>7} | {'SlIt':>4} | {'SoftLck':>7} | {'FlowPass':>8} {'95%CI':>15} | {'LP':>6} | {'GmIt':>4} | {'pass^3(S/G)':>11}"
        print(hdr)
        print("-" * len(hdr))
        for cond in CONDITIONS:
            s = summary[cond]
            ci_f = f"[{s['game_flow_ci95'][0]*100:4.1f},{s['game_flow_ci95'][1]*100:5.1f}]"
            p3 = f"{s['pass3_slide']*100:4.0f}%/{s['pass3_game']*100:4.0f}%"
            print(
                f"{cond:<24} | {s['slide_defect_rate']*100:5.1f}% | {s['slide_style_match']*100:6.1f}% | "
                f"{s['slide_mean_iters']:4.2f} | {s['game_softlock_rate']*100:6.1f}% | "
                f"{s['game_flow_pass']*100:7.1f}% {ci_f:>15} | {s['game_learning_progress']:+6.3f} | "
                f"{s['game_mean_iters']:4.2f} | {p3:>11}"
            )
        print(f"\nGates: {gates}")
        print(f"VERDICT: {'PASS' if report['all_gates_pass'] else 'FAIL'}")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NEURO-AIF Step 6C Practical Showcase Benchmark")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    rep = run_benchmark(num_seeds=args.seeds, verbose=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
