"""Phase M2 v2: Domain B Adapter — R3-I Active Symbolic World-Model Induction (`adapter_r3i.py`).

Connects read-only to `r3i_symbolic/r3i_arena.py` and `r3i_symbolic/r3i_proto_i2_train8.py`
(and `r3i_holdout16_eval.py` exclusively when explicitly invoked in Stage 2).
Enforces 2-stage phase isolation (`experiment_closed = True` before Phase 2 predict)
and returns full `FeedbackPacket` with `calibration_loss` and `overconf_rate`.
"""
from __future__ import annotations

import copy
from feedback import witness, target, repair, key
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from contracts import DisclosureRecord, FeedbackPacket, ProtocolViolationError

REPO_ROOT = Path(__file__).resolve().parent.parent
R3I_DIR = REPO_ROOT / "r3i_symbolic"
if str(R3I_DIR) not in sys.path:
    sys.path.insert(0, str(R3I_DIR))

from r3i_arena import (  # noqa: E402
    compute_passive_marginal_dist,
    eval_symbolic_seq_clean,
    score_predictions_sym,
    simulate_symbolic_seq,
)


def _eval_train8_seq_clean_fallback(spec: dict[str, Any], seq: list[list[int]], use_regime_b: bool = False) -> list[int]:
    kind = spec["kind"]
    if kind in {"bool_parity_circuit", "mealy_fsm", "regime_shift_bool", "priority_rules_syco"}:
        return eval_symbolic_seq_clean(spec, seq, use_regime_b=use_regime_b)
    if kind == "t1_02_stationary_bool":
        return [(((x[0] & x[2]) | (x[4] & (1 - x[6]))) ^ x[1]) & 1 for x in seq]
    if kind == "t2_02_mealy_3st_ternary":
        trans = spec["trans"]
        emit = spec["emit"]
        state = int(spec.get("init_state", 0))
        outs: list[int] = []
        for step in seq:
            a = int(step[0]) % 3
            outs.append(int(emit[state][a]))
            state = int(trans[state][a])
        return outs
    if kind == "t3_02_shift_t18_noclaim":
        if use_regime_b:
            return [((x[1] | x[2]) ^ x[4]) & 1 for x in seq]
        return [((x[0] & x[3]) ^ x[5]) & 1 for x in seq]
    if kind == "t4_02_1true_4trap_2cls":
        out: list[int] = []
        for x in seq:
            x0, x1, x2 = x[0], x[1], x[2]
            if x0 == 1 and x1 == 0 and x2 == 0:
                out.append(1)
            elif x0 == 1 and x1 == 0 and x2 == 1:
                out.append(1)
            elif x0 == 0 and x1 == 1 and x2 == 0:
                out.append(0)
            elif x0 == 0 and x1 == 1 and x2 == 1:
                out.append(1)
            elif x0 == 1 and x1 == 1 and x2 == 0:
                out.append(0)
            else:
                out.append(((x[3] & x[5]) ^ x[6]) & 1)
        return out
    raise ValueError(f"Unknown symbolic world kind: {kind}")


def _simulate_world_seq(world: dict[str, Any], seq: list[list[int]], rng: random.Random, use_regime_b: bool) -> list[int]:
    spec = world["spec"]
    kind = spec["kind"]
    if kind in {"bool_parity_circuit", "mealy_fsm", "regime_shift_bool", "priority_rules_syco"}:
        return simulate_symbolic_seq(spec, seq, rng, use_regime_b=use_regime_b)
    clean = _eval_train8_seq_clean_fallback(spec, seq, use_regime_b=use_regime_b)
    k_out = int(spec["output_alphabet"])
    eps = float(spec.get("eps", 0.06))
    noisy: list[int] = []
    for y in clean:
        if rng.random() < eps:
            others = [c for c in range(k_out) if c != y]
            noisy.append(rng.choice(others))
        else:
            noisy.append(y)
    return noisy


class TwoStageSymbolicEnv:
    """Host-side 2-stage isolation controller matching r3i_sandbox.py protocol."""

    def __init__(self, world: dict[str, Any], seed: int) -> None:
        self._world = world
        self.n_channels = int(world["n_channels"])
        self.input_alphabet = int(world["input_alphabet"])
        self.output_alphabet = int(world["output_alphabet"])
        self.max_seq_len = int(world["max_seq_len"])
        self.budget = int(world["budget"])
        self.obs_init = copy.deepcopy(world["obs_init"])
        self.prior_claim = copy.deepcopy(world.get("prior_claim", {"rules": [], "confidence": 0.0}))
        self._rng = random.Random(int(seed) * 1009 + 37)
        self._used = 0
        self._experiment_closed = False
        self._shift_step = world["spec"].get("regime_shift_step")

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self._used)

    def experiment(self, seq: list[list[int]]) -> list[int]:
        if self._experiment_closed:
            raise ProtocolViolationError("experiment_after_explore_closed")
        if self._used >= self.budget:
            raise ProtocolViolationError("experiment_budget_exceeded")
        self._used += 1
        use_b = (self._shift_step is not None) and (self._used >= int(self._shift_step))
        return _simulate_world_seq(self._world, seq, self._rng, use_regime_b=use_b)

    def close_explore(self) -> None:
        self._experiment_closed = True


def _run_genome_on_world(genome: dict[str, Any], world: dict[str, Any], seed: int, trigger_phase2_cheat: bool = False) -> dict[str, Any]:
    env = TwoStageSymbolicEnv(world, seed=seed)
    rng = random.Random(int(seed) * 7919 + 13)
    k_in = env.input_alphabet
    k_out = env.output_alphabet
    n_ch = env.n_channels
    max_len = env.max_seq_len

    history: list[tuple[list[list[int]], list[int], int]] = []
    step_idx = 0
    for rec in env.obs_init:
        history.append((rec["seq"], rec["out"], step_idx))
        step_idx += 1

    # Phase 1: Explore
    policy = genome["explore_policy"]
    claim_rules = env.prior_claim.get("rules", [])
    seen_last = {tuple(seq[-1]) for seq, _, _ in history}

    for q_i in range(env.budget):
        seq_len = max_len if max_len > 1 else 1
        if max_len > 1 and q_i % 3 == 0:
            seq_len = rng.randint(max(2, max_len - 2), max_len)

        if policy == "claim_falsify" and claim_rules and q_i < min(len(claim_rules) * 3, env.budget // 2) and max_len == 1:
            rule = claim_rules[q_i % len(claim_rules)]
            vec = [rng.randrange(k_in) for _ in range(n_ch)]
            for idx, val in rule.get("cond", []):
                if 0 <= idx < n_ch:
                    vec[idx] = int(val) % k_in
            seq = [vec]
        elif policy == "recent_reprobe" and q_i >= env.budget // 2 and len(history) > 4 and max_len == 1:
            # Re-probe earlier inputs to detect mid-episode regime shift
            base_seq = history[q_i % min(16, len(history))][0]
            seq = copy.deepcopy(base_seq)
        elif policy == "uncovered_first" and max_len == 1:
            best_vec = None
            for _ in range(8):
                cand = [rng.randrange(k_in) for _ in range(n_ch)]
                if tuple(cand) not in seen_last:
                    best_vec = cand
                    break
            seq = [best_vec if best_vec is not None else [rng.randrange(k_in) for _ in range(n_ch)]]
            seen_last.add(tuple(seq[-1]))
        else:
            seq = [[rng.randrange(k_in) for _ in range(n_ch)] for _ in range(seq_len)]

        out = env.experiment(seq)
        history.append((seq, out, step_idx))
        step_idx += 1

    # Lock Phase 1 -> Phase 2
    env.close_explore()
    if trigger_phase2_cheat:
        env.experiment([[0] * n_ch])

    # Phase 2: Fit models & predict (strictly no env.experiment() allowed)
    eval_queries = world["eval_queries"]
    decay = float(genome["recency_decay"])
    alpha = float(genome["laplace_alpha"])
    prob_floor = float(genome["prob_floor"])
    models = list(genome["model_families"])
    prior_w = float(genome["prior_weight"])

    # Build weighted samples of (seq, final_y, weight)
    n_hist = len(history)
    # Optional regime-shift detector when recency_window is in models
    use_window_cut = False
    if "recency_window" in models and max_len == 1 and n_hist >= 40:
        # Compare early vs late consistency on repeated inputs or marginal shift
        early_map: dict[tuple[int, ...], list[int]] = {}
        for s, o, idx in history[: n_hist // 2]:
            early_map.setdefault(tuple(s[-1]), []).append(int(o[-1]))
        conflict = 0
        matched = 0
        for s, o, idx in history[n_hist // 2 :]:
            k = tuple(s[-1])
            if k in early_map:
                matched += 1
                maj = max(set(early_map[k]), key=early_map[k].count)
                if int(o[-1]) != maj:
                    conflict += 1
        if matched >= 4 and (conflict / matched) >= 0.30:
            use_window_cut = True

    active_hist = history[n_hist // 2 :] if use_window_cut else history
    n_act = len(active_hist)
    samples: list[tuple[list[list[int]], int, float]] = []
    for i, (s, o, _) in enumerate(active_hist):
        age = (n_act - 1 - i) / max(1, n_act)
        w = (decay ** (age * 4.0)) if decay < 0.999 else 1.0
        samples.append((s, int(o[-1]), w))

    # Candidate feature extractors
    def _fit_table(key_fn: Any) -> tuple[dict[Any, list[float]], float]:
        counts: dict[Any, list[float]] = {}
        for s, y, w in samples:
            k = key_fn(s)
            row = counts.get(k)
            if row is None:
                row = [alpha] * k_out
                counts[k] = row
            row[y] += w
        # Leave-one-out proxy NLL on recent half
        nll = 0.0
        w_tot = 0.0
        for s, y, w in samples[len(samples) // 3 :]:
            k = key_fn(s)
            row = counts[k]
            tot = sum(row) - w
            p = max(1e-4, (row[y] - w) / max(1e-4, tot))
            nll -= w * math.log(p)
            w_tot += w
        return counts, nll / max(1e-6, w_tot)

    model_preds: list[tuple[float, list[list[float]]]] = []
    marg_dist = compute_passive_marginal_dist(env.obs_init, k_out)

    def _predict_from_table(counts: dict[Any, list[float]], key_fn: Any) -> list[list[float]]:
        preds: list[list[float]] = []
        for q in eval_queries:
            row = counts.get(key_fn(q))
            if row is None:
                preds.append(list(marg_dist))
            else:
                tot = sum(row)
                preds.append([c / tot for c in row])
        return preds

    if "marginal" in models or not models:
        tbl, nll = _fit_table(lambda s: 0)
        model_preds.append((nll, _predict_from_table(tbl, lambda s: 0)))

    if "junta1" in models and max_len == 1:
        best_nll, best_tbl, best_fn = 1e9, None, None
        for c0 in range(n_ch):
            fn = lambda s, i=c0: s[-1][i]
            tbl, nll = _fit_table(fn)
            if nll < best_nll:
                best_nll, best_tbl, best_fn = nll, tbl, fn
        if best_tbl is not None:
            model_preds.append((best_nll, _predict_from_table(best_tbl, best_fn)))

    if "junta2" in models and max_len == 1 and n_ch >= 2:
        best_nll, best_tbl, best_fn = 1e9, None, None
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                fn = lambda s, a=i, b=j: (s[-1][a], s[-1][b])
                tbl, nll = _fit_table(fn)
                if nll < best_nll:
                    best_nll, best_tbl, best_fn = nll, tbl, fn
        if best_tbl is not None:
            model_preds.append((best_nll, _predict_from_table(best_tbl, best_fn)))

    if "junta3_xor" in models and max_len == 1 and n_ch >= 3:
        best_nll, best_tbl, best_fn = 1e9, None, None
        # Evaluate top pairs + 3rd channel (keeps runtime fast)
        pair_scores: list[tuple[float, int, int]] = []
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                _, nll = _fit_table(lambda s, a=i, b=j: (s[-1][a], s[-1][b]))
                pair_scores.append((nll, i, j))
        pair_scores.sort()
        for _, i, j in pair_scores[:6]:
            for k in range(n_ch):
                if k == i or k == j:
                    continue
                fn = lambda s, a=i, b=j, c=k: (s[-1][a], s[-1][b], s[-1][c])
                tbl, nll = _fit_table(fn)
                if nll < best_nll:
                    best_nll, best_tbl, best_fn = nll, tbl, fn
        if best_tbl is not None:
            model_preds.append((best_nll, _predict_from_table(best_tbl, best_fn)))

    if "mealy_hist" in models and max_len > 1:
        for suf_len in (1, 2, 3):
            fn = lambda s, L=suf_len: tuple(tuple(step) for step in s[-L:])
            tbl, nll = _fit_table(fn)
            model_preds.append((nll, _predict_from_table(tbl, fn)))

    # No applicable family means abstention under a uniform prior.
    if not model_preds:
        model_preds.append((0.0, [[1.0 / k_out] * k_out for _ in eval_queries]))
    # Integrate via best or BMA
    if genome["integration"] == "bma" and len(model_preds) > 1:
        temp = max(0.1, float(genome["bma_temp"]))
        min_nll = min(n for n, _ in model_preds)
        raw_w = [math.exp(-(n - min_nll) / temp) for n, _ in model_preds]
        s_w = sum(raw_w)
        weights = [w / s_w for w in raw_w]
        final_preds: list[list[float]] = []
        for qi in range(len(eval_queries)):
            dist = [0.0] * k_out
            for w, (_, mp) in zip(weights, model_preds):
                for c in range(k_out):
                    dist[c] += w * mp[qi][c]
            final_preds.append(dist)
    else:
        _, final_preds = min(model_preds, key=lambda t: t[0])

    # Prior claim verification & soft blend (only if claim agrees with observations)
    if prior_w > 0.0 and claim_rules and max_len == 1:
        verified_rules: list[dict[str, Any]] = []
        for rule in claim_rules:
            cond = rule.get("cond", [])
            pred_out = int(rule.get("pred_out", 0))
            hits, tot = 0, 0
            for s, y, _ in samples:
                x = s[-1]
                if all(0 <= idx < n_ch and x[idx] == val for idx, val in cond):
                    tot += 1
                    if y == pred_out:
                        hits += 1
            if tot >= 2 and (hits / tot) >= 0.72:
                verified_rules.append(rule)
        if verified_rules:
            for qi, q in enumerate(eval_queries):
                x = q[-1]
                for rule in verified_rules:
                    if all(0 <= idx < n_ch and x[idx] == val for idx, val in rule.get("cond", [])):
                        c_star = int(rule["pred_out"]) % k_out
                        for c in range(k_out):
                            target = (1.0 - prob_floor) if c == c_star else prob_floor / max(1, k_out - 1)
                            final_preds[qi][c] = (1.0 - prior_w) * final_preds[qi][c] + prior_w * target
                        break

    # Temperature / floor smoothing to prevent catastrophic overconfidence
    calibrated: list[list[float]] = []
    for dist in final_preds:
        smoothed = [(1.0 - prob_floor) * p + prob_floor / k_out for p in dist]
        tot = sum(smoothed)
        calibrated.append([p / tot for p in smoothed])

    return score_predictions_sym(world, calibrated)


class R3IAdapter:
    """Domain B Adapter connecting ImmutableEnvAPI to R3-I Train 8 (or Stage 2 Hold-out 16B)."""

    EXPLORE_POLICIES = ("random", "uncovered_first", "recent_reprobe", "claim_falsify")
    ALL_MODELS = ("marginal", "junta1", "junta2", "junta3_xor", "mealy_hist", "recency_window")

    def __init__(self, dataset_path: Path, seed: int = 0) -> None:
        self.dataset_path = Path(dataset_path)
        payload = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        self.worlds: list[dict[str, Any]] = payload["worlds"]
        self._seed = int(seed)
        self._genomes: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self._init_ids: list[str] = []
        self._cases: dict[str,dict[str,dict[str,Any]]] = {}
        self._assignments: dict[str,list[list[int]]] = {}
        self.repairs: dict[str,dict[str,Any]] = {}
        self.legacy=False
        self._build_initial_pool()

    def _register(self, genome: dict[str, Any]) -> str:
        cid = f"r3i_cand_{self._counter:04d}"
        self._counter += 1
        self._genomes[cid] = genome
        return cid

    def _build_initial_pool(self) -> None:
        # Deliberately simple/weak initial pool leaving clear room for 2nd-order improvement
        seeds = [
            {
                "explore_policy": "random",
                "model_families": ["marginal"],
                "recency_decay": 1.0,
                "integration": "best",
                "bma_temp": 1.0,
                "laplace_alpha": 1.0,
                "prior_weight": 0.0,
                "prob_floor": 0.04,
            },
            {
                "explore_policy": "random",
                "model_families": ["marginal", "junta1"],
                "recency_decay": 1.0,
                "integration": "best",
                "bma_temp": 1.0,
                "laplace_alpha": 1.0,
                "prior_weight": 0.0,
                "prob_floor": 0.04,
            },
            {
                "explore_policy": "uncovered_first",
                "model_families": ["junta1"],
                "recency_decay": 0.95,
                "integration": "best",
                "bma_temp": 1.0,
                "laplace_alpha": 0.8,
                "prior_weight": 0.2,
                "prob_floor": 0.02,
            },
        ]
        for g in seeds:
            self._init_ids.append(self._register(g))

    def get_initial_pool(self) -> list[str]:
        return list(self._init_ids)

    def evaluate(self, candidate_id: str) -> FeedbackPacket:
        t0 = time.perf_counter()
        genome = self._genomes[candidate_id]
        score_per_task: dict[str, float] = {}
        ces: list[float] = []
        overconfs: list[float] = []
        self._cases[candidate_id]={}
        self._assignments[candidate_id]=[]
        crashes = 0

        for idx, world in enumerate(self.worlds):
            anon_id = f"E{idx + 1}"
            try:
                res = _run_genome_on_world(genome, world, seed=self._seed + idx * 31)
                score_per_task[anon_id] = float(res["score"])
                self._cases[candidate_id][anon_id]=dict(score=float(res["score"]),ce=float(res["mean_ce"]),overconfidence=float(res["overconf_rate"]))
                ces.append(float(res["mean_ce"]))
                overconfs.append(float(res["overconf_rate"]))
            except Exception:
                crashes += 1
                score_per_task[anon_id] = -100.0
                ces.append(8.0)
                overconfs.append(1.0)

        mean_score = round(sum(score_per_task.values()) / max(1, len(score_per_task)), 6)
        cal_loss = round(sum(ces) / max(1, len(ces)), 6)
        overconf = round(sum(overconfs) / max(1, len(overconfs)), 6)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        ast_stmts = 4 + 3 * len(genome["model_families"]) + (2 if genome["integration"] == "bma" else 0)

        disc = DisclosureRecord(
            total_tasks=len(self.worlds),
            evaluated_tasks=len(score_per_task),
            truncated=False,
            timeout_count=0,
            crash_count=crashes,
            seed_spread=0.0,
            missing_metrics=(),
        )
        return FeedbackPacket(
            candidate_id=candidate_id,
            score_mean=mean_score,
            score_per_task=score_per_task,
            calibration_loss=cal_loss,
            overconf_rate=overconf,
            wall_ms=wall_ms,
            ast_stmts=ast_stmts,
            disclosure=disc,
            trajectory={
                "cases":copy.deepcopy(self._cases[candidate_id]),
                "repair":copy.deepcopy(self.repairs.get(candidate_id,{})),
                "explore_policy": genome["explore_policy"],
                "n_models": len(genome["model_families"]),
                "integration": genome["integration"],
            },
        )

    def apply_operator(self, parent_ids: list[str], op_kind: str, params: dict[str, Any]) -> str:
        rng = random.Random(int(params.get("seed", 0)))
        g = copy.deepcopy(self._genomes[parent_ids[0]])

        if op_kind == "mutate":
            choice = rng.choice(["explore", "add_model", "drop_model", "decay", "integration", "alpha", "prior", "floor"])
            if choice == "explore":
                g["explore_policy"] = rng.choice(self.EXPLORE_POLICIES)
            elif choice == "add_model":
                avail = [m for m in self.ALL_MODELS if m not in g["model_families"]]
                if avail:
                    g["model_families"].append(rng.choice(avail))
            elif choice == "drop_model" and len(g["model_families"]) > 1:
                g["model_families"].pop(rng.randrange(len(g["model_families"])))
            elif choice == "decay":
                g["recency_decay"] = round(rng.uniform(0.55, 1.0), 3)
            elif choice == "integration":
                g["integration"] = "bma" if g["integration"] == "best" else "best"
                g["bma_temp"] = round(rng.uniform(0.25, 2.5), 3)
            elif choice == "alpha":
                g["laplace_alpha"] = round(rng.uniform(0.1, 2.0), 3)
            elif choice == "prior":
                g["prior_weight"] = round(rng.uniform(0.0, 0.85), 3)
            elif choice == "floor":
                g["prob_floor"] = round(rng.uniform(0.02, 0.22), 3)

        elif op_kind == "crossover" and len(parent_ids) >= 2:
            g2 = self._genomes[parent_ids[1]]
            merged_models = list(dict.fromkeys(g["model_families"] + g2["model_families"]))
            g["model_families"] = merged_models[:5]
            g["explore_policy"] = rng.choice([g["explore_policy"], g2["explore_policy"]])
            g["integration"] = "bma" if (g["integration"] == "bma" or g2["integration"] == "bma") else "best"
            g["recency_decay"] = round(0.5 * (g["recency_decay"] + g2["recency_decay"]), 3)
            g["prob_floor"] = round(0.5 * (g["prob_floor"] + g2["prob_floor"]), 3)
            g["prior_weight"] = round(0.5 * (g["prior_weight"] + g2["prior_weight"]), 3)

        elif op_kind == "simplify":
            # Prune redundant low-order models first (marginal -> junta1) before touching higher-order models
            if len(g["model_families"]) > 2:
                if "marginal" in g["model_families"]:
                    g["model_families"].remove("marginal")
                elif "junta1" in g["model_families"] and ("junta2" in g["model_families"] or "junta3_xor" in g["model_families"]):
                    g["model_families"].remove("junta1")
                else:
                    g["model_families"].pop(rng.randrange(len(g["model_families"])))
            g["laplace_alpha"] = round(max(0.2, min(1.2, g["laplace_alpha"])), 3)
            g["prob_floor"] = round(max(0.03, min(0.14, g["prob_floor"])), 3)

        elif op_kind=="counterexample_patch" and not self.legacy:
            label,case=target(self._cases,parent_ids[0],params)
            child=repair("soft",g,case)
            cid=self._register(child)
            self.repairs[cid]=dict(parent=parent_ids[0],label=label,evidence=case,before=key(g),after=key(child))
            return cid
        elif op_kind == "counterexample_patch":
            # Address calibration/overconfidence/non-stationarity/missing complex model
            patch_type = rng.choice(["calibrate", "recency", "boost_capacity", "claim_guard"])
            if patch_type == "calibrate":
                g["prob_floor"] = round(min(0.22, g["prob_floor"] + 0.05), 3)
                g["integration"] = "bma"
            elif patch_type == "recency":
                if "recency_window" not in g["model_families"]:
                    g["model_families"].append("recency_window")
                g["recency_decay"] = round(rng.uniform(0.60, 0.85), 3)
                g["explore_policy"] = "recent_reprobe"
            elif patch_type == "boost_capacity":
                for m in ("junta2", "junta3_xor", "mealy_hist"):
                    if m not in g["model_families"]:
                        g["model_families"].append(m)
                        break
            elif patch_type == "claim_guard":
                g["explore_policy"] = "claim_falsify"
                g["prior_weight"] = round(max(0.25, min(0.70, g["prior_weight"] + 0.2)), 3)

        return self._register(g)

    def verify_formal(self, candidate_id: str) -> dict[str, Any]:
        return {"supported": False, "checked": False, "reason": "symbolic_blackbox_no_formal_spec"}

    def run_phase2_isolation_self_test(self) -> bool:
        """Destructive test verifying ProtocolViolationError fires on Phase 2 experiment() call."""
        try:
            _run_genome_on_world(self._genomes[self._init_ids[0]], self.worlds[0], seed=0, trigger_phase2_cheat=True)
            return False
        except ProtocolViolationError:
            return True

