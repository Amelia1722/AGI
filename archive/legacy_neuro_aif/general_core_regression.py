"""Regression Check: Frozen `GeneralFactorCausalPlanner` on Stage 1 & Stage 2 Benchmarks."""

from __future__ import annotations

import copy
import sys
from typing import Any

import numpy as np

from neuro_aif_general_planner import GeneralFactorCausalPlanner
import neuro_aif_pure_latent as s1
import neuro_aif_stage2_multikey as s2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def eval_stage1(env_id: str, train_ep: int = 60, eval_ep: int = 16, seeds: int = 3) -> None:
    max_t = 130 if "6x6" in env_id else 240
    tr_sol, ev_sol, steps_l = [], [], []
    ov_tot, ev_tot = 0, 0
    for seed in range(seeds):
        ad_tr = s1.BlackBoxEnvAdapter(env_id=env_id, seed=seed)
        ad_ev = s1.BlackBoxEnvAdapter(env_id=env_id, seed=seed + 50)
        ag = GeneralFactorCausalPlanner(ad_tr.obs_dim, mode="general_core", seed=seed + 100)
        seen: set[tuple[Any, ...]] = set()
        t_sol = 0
        for ep in range(train_ep):
            ov = ad_tr.reset(seed=seed * 10000 + ep)
            seen.add(ad_tr.get_layout_fingerprint_for_audit())
            ag.reset_episode()
            _, u = ag.encode_latent(ov)
            for _t in range(max_t):
                a = ag.select_action(u, eval_mode=False)
                nv, r, d = ad_tr.step(a)
                u = ag.observe_transition(ov, u, a, r, nv, freeze_learning=False, done=d)
                ov = nv
                if r > 0:
                    t_sol += 1
                if d:
                    break
        ev_seeds, ov_c = s1._select_disjoint_eval_seeds(ad_ev, seen, seed, eval_ep)
        ov_tot += ov_c
        ev_tot += len(ev_seeds)
        e_sol = 0
        for es in ev_seeds:
            a_ev = copy.deepcopy(ag)
            ov = ad_ev.reset(seed=es)
            a_ev.reset_episode()
            _, u = a_ev.encode_latent(ov)
            st = max_t
            for t in range(max_t):
                a = a_ev.select_action(u, eval_mode=True)
                nv, r, d = ad_ev.step(a)
                u = a_ev.observe_transition(ov, u, a, r, nv, freeze_learning=True, done=d)
                ov = nv
                if r > 0:
                    e_sol += 1
                    st = t + 1
                if d:
                    break
            steps_l.append(st)
        tr_sol.append(t_sol / float(train_ep))
        ev_sol.append(e_sol / float(eval_ep))
    print(f"  Stage 1 {env_id:24s}  Train={np.mean(tr_sol)*100:5.1f}%  Eval={np.mean(ev_sol)*100:5.1f}%  MeanSteps={np.mean(steps_l):5.1f}  Overlap={ov_tot}/{ev_tot}")


def eval_stage2(train_ep: int = 80, eval_ep: int = 16, seeds: int = 3, shuffle_actions: bool = False) -> None:
    tr_sol, ev_sol, steps_l = [], [], []
    ov_tot, ev_tot = 0, 0
    for seed in range(seeds):
        ad_tr = s2.BlackBoxMultiKeyAdapter(seed=seed, shuffle_actions=shuffle_actions)
        ad_ev = s2.BlackBoxMultiKeyAdapter(seed=seed + 50, shuffle_actions=shuffle_actions)
        ad_ev._action_perm = ad_tr._action_perm.copy()
        ag = GeneralFactorCausalPlanner(ad_tr.obs_dim, mode="general_core", seed=seed + 100)
        seen: set[tuple[Any, ...]] = set()
        t_sol = 0
        for ep in range(train_ep):
            ov = ad_tr.reset(seed=seed * 10000 + ep)
            seen.add(ad_tr.get_layout_fingerprint_for_audit())
            ag.reset_episode()
            _, u = ag.encode_latent(ov)
            for _t in range(320):
                a = ag.select_action(u, eval_mode=False)
                nv, r, d = ad_tr.step(a)
                u = ag.observe_transition(ov, u, a, r, nv, freeze_learning=False, done=d)
                ov = nv
                if r > 0:
                    t_sol += 1
                if d:
                    break
        ev_seeds: list[int] = []
        cand = seed * 10000 + 5000
        while len(ev_seeds) < eval_ep:
            ad_ev.reset(seed=cand)
            if ad_ev.get_layout_fingerprint_for_audit() not in seen:
                ev_seeds.append(cand)
            cand += 1
        ev_tot += len(ev_seeds)
        e_sol = 0
        for es in ev_seeds:
            a_ev = copy.deepcopy(ag)
            ov = ad_ev.reset(seed=es)
            a_ev.reset_episode()
            _, u = a_ev.encode_latent(ov)
            st = 320
            for t in range(320):
                a = a_ev.select_action(u, eval_mode=True)
                nv, r, d = ad_ev.step(a)
                u = a_ev.observe_transition(ov, u, a, r, nv, freeze_learning=True, done=d)
                ov = nv
                if r > 0:
                    e_sol += 1
                    st = t + 1
                if d:
                    break
            steps_l.append(st)
        tr_sol.append(t_sol / float(train_ep))
        ev_sol.append(e_sol / float(eval_ep))
    label = "Stage 2 (shuffle=True)" if shuffle_actions else "Stage 2 (standard)"
    print(f"  {label:32s}  Train={np.mean(tr_sol)*100:5.1f}%  Eval={np.mean(ev_sol)*100:5.1f}%  MeanSteps={np.mean(steps_l):5.1f}  Overlap={ov_tot}/{ev_tot}")


if __name__ == "__main__":
    print("=== GeneralFactorCausalPlanner Regression Check (Stage 1 & Stage 2) ===")
    eval_stage1("MiniGrid-DoorKey-6x6-v0")
    eval_stage1("MiniGrid-DoorKey-8x8-v0")
    eval_stage2(shuffle_actions=False)
    eval_stage2(shuffle_actions=True)