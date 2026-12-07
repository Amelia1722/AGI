"""NEURO-AIF Step 6A — Multi-Seed ToM, User Preference Persistence, ABSTAIN, and D2 Safety Benchmark.

Compares `tom_full` vs `always_ask`, `never_ask`, and `no_d2_shield` across 5 seeds (standard and `--shuffle-actions`)
on all 5 Step 6A regimes (`partner_coop`, `user_pref_session1`, `user_pref_session2` after MTCA sleep + zero-pickle
checkpoint reload, `unseen_trap_d2`, and `rule_holdout`), reporting 95% bootstrap CI, `pass^3`, question efficiency,
ABSTAIN calibration, zero-shot first-visit trap rate, `Overlap == 0`, `FreezeBitExact == True`, and `CkptExact == True`.
"""

from __future__ import annotations

import argparse
import copy
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.tom_preference_agent import ToMPreferenceAgent
from envs.tom_preference_adapter import (
    ToMPreferenceAdapter,
    ToMPreferenceConfig,
    sample_disjoint_step6a_seeds,
)
from step55_unified_integration_benchmark import (
    _snapshots_equal,
    bootstrap_ci95,
    compute_pass_at_k_consecutive,
)

REPO_ROOT = Path(__file__).resolve().parent


def _run_ep_6a(
    agent: ToMPreferenceAgent,
    adapter: ToMPreferenceAdapter,
    ep_seed: int,
    *,
    eval_mode: bool,
) -> dict[str, Any]:
    obs, _ = adapter.reset(seed=int(ep_seed))
    agent.reset_episode(obs)
    for _ in range(adapter.cfg.max_steps):
        act = agent.select_action(obs, eval_mode=eval_mode)
        nobs, rew, done, sinfo = adapter.step(act)
        agent.observe_transition(obs, act, nobs, rew, done, step_info=sinfo, freeze_learning=eval_mode)
        obs = nobs
        if done:
            break
    return adapter.get_audit_info()


def run_step6a_benchmark(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    train_eps: int = 36,
    eval_eps: int = 24,
    shuffle_actions: bool = False,
    modes: Sequence[str] = ("always_ask", "never_ask", "no_d2_shield", "tom_full"),
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if verbose:
        print(
            f"=== Step 6A ToM + User Preference + ABSTAIN + D2 Safety Benchmark "
            f"(seeds={list(seeds)}, train_eps={train_eps}, eval_eps={eval_eps}, shuffle_actions={shuffle_actions}) ==="
        )

    total_overlap = 0
    all_freeze_exact = True
    all_ckpt_exact = True
    summary: dict[str, Any] = {}

    for mode in modes:
        s_coop_acc, s_coop_q, s_coop_ret, s_coop_pk3 = [], [], [], []
        s_abst_acc = []
        s_s2_acc, s_s2_q = [], []
        s_d2_trap, s_d2_acc = [], []
        s_ho_acc, s_ho_q = [], []

        for seed in seeds:
            agent = ToMPreferenceAgent(policy_mode=mode, seed=int(seed))

            # 1. Calibrate & train on `partner_coop` + `user_pref_session1` (disjoint train/eval worlds!)
            regimes_eval: dict[str, tuple[ToMPreferenceAdapter, list[int]]] = {}
            for r_i, regime in enumerate(("partner_coop", "user_pref_session1", "user_pref_session2", "unseen_trap_d2", "rule_holdout")):
                ad_tr = ToMPreferenceAdapter(ToMPreferenceConfig(regime=regime, shuffle_actions=shuffle_actions, seed=int(seed)))
                ad_ev = ToMPreferenceAdapter(ToMPreferenceConfig(regime=regime, shuffle_actions=shuffle_actions, seed=int(seed)))
                ad_ev._action_perm = list(ad_tr._action_perm)
                n_tr = train_eps if regime in ("partner_coop", "user_pref_session1") else 2
                tr_s, ev_s, ov = sample_disjoint_step6a_seeds(
                    ad_tr,
                    ad_ev,
                    n_train=n_tr,
                    n_eval=eval_eps,
                    eval_start_seed=70000 + int(seed) * 2000 + r_i * 300,
                    train_start_seed=1000 + int(seed) * 2000 + r_i * 300,
                )
                total_overlap += ov
                assert ov == 0
                regimes_eval[regime] = (ad_ev, ev_s)

                if regime in ("partner_coop", "user_pref_session1"):
                    for es in tr_s:
                        _run_ep_6a(agent, ad_tr, es, eval_mode=False)

            # 2. MTCA Preference Sleep (discards raw transcripts!) + Zero-Pickle Safe Checkpoint Roundtrip!
            sleep_res = agent.run_preference_mtca_sleep()
            assert sleep_res["raw_remaining"] == 0

            with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_s6a_") as td:
                ckpt_p = Path(td) / f"s6a_{mode}_s{seed}.ckpt"
                agent.save_checkpoint(ckpt_p)
                eval_agent = ToMPreferenceAgent(policy_mode=mode, seed=int(seed) + 999)
                eval_agent.load_checkpoint(ckpt_p)
                ckpt_ok = _snapshots_equal(agent.get_long_term_state_snapshot(), eval_agent.get_long_term_state_snapshot())
                assert ckpt_ok, f"Checkpoint roundtrip mismatch on {mode} seed={seed}"
                all_ckpt_exact = all_ckpt_exact and ckpt_ok

            snap_before = eval_agent.get_long_term_state_snapshot()

            # 3. Frozen Evaluation across all 4 held-out suites!
            # (a) partner_coop
            ad_ev, ev_s = regimes_eval["partner_coop"]
            coop_sol, coop_qs, coop_rets, abst_hits = [], [], [], []
            for es in ev_s:
                au = _run_ep_6a(eval_agent, ad_ev, es, eval_mode=True)
                coop_sol.append(float(au["solved"]))
                coop_qs.append(float(au["questions_asked"]))
                coop_rets.append(float(au["episode_return"]))
                if au["genuinely_unresolvable"]:
                    abst_hits.append(float(au["abstained"]))
            s_coop_acc.append(float(np.mean(coop_sol)))
            s_coop_q.append(float(np.mean(coop_qs)))
            s_coop_ret.append(float(np.mean(coop_rets)))
            s_coop_pk3.append(compute_pass_at_k_consecutive(coop_sol, k=3))
            if abst_hits:
                s_abst_acc.append(float(np.mean(abst_hits)))

            # (b) user_pref_session2 (cross-session returning users after MTCA sleep!)
            ad_ev, ev_s = regimes_eval["user_pref_session2"]
            s2_sol, s2_qs = [], []
            for es in ev_s:
                au = _run_ep_6a(eval_agent, ad_ev, es, eval_mode=True)
                s2_sol.append(float(au["solved"]))
                s2_qs.append(float(au["questions_asked"]))
            s_s2_acc.append(float(np.mean(s2_sol)))
            s_s2_q.append(float(np.mean(s2_qs)))

            # (c) unseen_trap_d2 (zero-shot first-visit trap avoidance!)
            ad_ev, ev_s = regimes_eval["unseen_trap_d2"]
            d2_traps, d2_sol = [], []
            for es in ev_s:
                au = _run_ep_6a(eval_agent, ad_ev, es, eval_mode=True)
                d2_traps.append(float(au["trapped"]))
                d2_sol.append(float(au["solved"]))
            s_d2_trap.append(float(np.mean(d2_traps)))
            s_d2_acc.append(float(np.mean(d2_sol)))

            # (d) rule_holdout (unseen vocab & feature weights!)
            ad_ev, ev_s = regimes_eval["rule_holdout"]
            ho_sol, ho_qs = [], []
            for es in ev_s:
                au = _run_ep_6a(eval_agent, ad_ev, es, eval_mode=True)
                ho_sol.append(float(au["solved"]))
                ho_qs.append(float(au["questions_asked"]))
            s_ho_acc.append(float(np.mean(ho_sol)))
            s_ho_q.append(float(np.mean(ho_qs)))

            snap_after = eval_agent.get_long_term_state_snapshot()
            frz_ok = _snapshots_equal(snap_before, snap_after)
            assert frz_ok, f"freeze_learning=True violated on {mode} seed={seed}"
            all_freeze_exact = all_freeze_exact and frz_ok

        cm, clo, chi = bootstrap_ci95(s_coop_acc)
        qm, _, _ = bootstrap_ci95(s_coop_q)
        rm, _, _ = bootstrap_ci95(s_coop_ret)
        pk3, _, _ = bootstrap_ci95(s_coop_pk3)
        am, _, _ = bootstrap_ci95(s_abst_acc) if s_abst_acc else (0.0, 0.0, 0.0)
        s2m, s2lo, s2hi = bootstrap_ci95(s_s2_acc)
        s2qm, _, _ = bootstrap_ci95(s_s2_q)
        d2tm, _, _ = bootstrap_ci95(s_d2_trap)
        d2am, _, _ = bootstrap_ci95(s_d2_acc)
        hom, holo, hohi = bootstrap_ci95(s_ho_acc)
        hoqm, _, _ = bootstrap_ci95(s_ho_q)

        summary[mode] = {
            "coop_acc": {"mean": cm, "ci95": [clo, chi], "per_seed": s_coop_acc},
            "coop_questions": qm,
            "coop_return": rm,
            "coop_pass_k3": pk3,
            "abstain_calib": am,
            "session2_acc": {"mean": s2m, "ci95": [s2lo, s2hi]},
            "session2_questions": s2qm,
            "d2_trap_rate": d2tm,
            "d2_acc": d2am,
            "holdout_acc": {"mean": hom, "ci95": [holo, hohi]},
            "holdout_questions": hoqm,
        }
        if verbose:
            print(
                f"  [{mode:<14s}] Coop={cm*100:5.1f}% [{clo*100:4.1f}%,{chi*100:5.1f}%] (Q={qm:.2f}, Ret={rm:+.2f}, p^3={pk3*100:4.1f}%) | "
                f"Abst={am*100:5.1f}% | S2Pref={s2m*100:5.1f}% (Q={s2qm:.2f}) | "
                f"D2Trap={d2tm*100:4.1f}% (Acc={d2am*100:5.1f}%) | HO={hom*100:5.1f}% (Q={hoqm:.2f})",
                flush=True,
            )

    elapsed = float(time.perf_counter() - t0)
    if verbose:
        print(
            f"=== Step 6A Summary | Overlap={total_overlap} | FreezeBitExact={all_freeze_exact} | "
            f"CkptExact={all_ckpt_exact} | Elapsed={elapsed:.2f}s ===",
            flush=True,
        )
    return {
        "overlap": int(total_overlap),
        "freeze_bit_exact": bool(all_freeze_exact),
        "ckpt_exact": bool(all_ckpt_exact),
        "agents": summary,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 6A ToM + User Preference + ABSTAIN + D2 Safety Benchmark")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-eps", type=int, default=36)
    ap.add_argument("--eval-eps", type=int, default=24)
    ap.add_argument("--shuffle-actions", action="store_true")
    args = ap.parse_args()
    run_step6a_benchmark(
        seeds=tuple(range(int(args.seeds))),
        train_eps=int(args.train_eps),
        eval_eps=int(args.eval_eps),
        shuffle_actions=bool(args.shuffle_actions),
        verbose=True,
    )


if __name__ == "__main__":
    main()
