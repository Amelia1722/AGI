"""Phase M2-v3 Active-Falsification Environments (Domain A: R3-H Continuous, Domain B: R3-I Discrete).

Zero synthetic mini-puzzles. Uses ONLY existing frozen repository benchmarks and immutable simulators:
1. Domain A (Outer Evolution Train): r3h_causal/data/train8_multidim_worlds.json (8 continuous Gaussian SCM worlds)
   using exact r3h_causal.r3h_arena.simulate_scm_sample & gaussian_nll_single.
2. Domain B (Official RFC_M2 Unseen OOD Transfer): r3i_symbolic/data/holdout16b_sym_worlds_sealed.json
   (16 completely unseen discrete multi-class symbolic worlds, SHA-256 verified against manifest_r3i_16b.json)
   using exact m2_1_live_domain_b_transfer.simulate_hb16_seq & cross-entropy skill score.

Strict fairness & zero-leak guarantees:
- 1st-order hypothesis pool and active query budget B are 100% identical for M_0 and M_best_v3.
- Candidate active queries are sampled strictly from public input schemas (zero peek at eval_queries).
- Sealed holdout16b_sym_worlds_sealed.json is fail-closed unless allow_sealed_eval=True.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from m2_hyper_rsi.code_evolution_domain import load_r3i_holdout16b, score_r3i_world_preds
from m2_hyper_rsi.m2_1_live_domain_b_transfer import simulate_hb16_seq
from m2_hyper_rsi.m2_v3_falsification_abi import ActiveFalsificationWorldEnv
from r3h_causal.r3h_arena import SIGMA_MAX, SIGMA_MIN, gaussian_nll_single, simulate_scm_sample

_R3H_TRAIN8_PATH = Path("r3h_causal/data/train8_multidim_worlds.json")
_R3H_TRAIN8_SHA12 = "63a869066eb4"


# ==============================================================================
# Domain A: R3-H Continuous Multidimensional Active Causal Worlds (Train 8)
# ==============================================================================

def _solve_linear(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    n = len(b_vec)
    a = [row[:] for row in a_mat]
    b = b_vec[:]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            continue
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        diag = a[col][col]
        for r in range(col + 1, n):
            fac = a[r][col] / diag
            if fac == 0.0:
                continue
            for c in range(col, n):
                a[r][c] -= fac * a[col][c]
            b[r] -= fac * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        diag = a[r][r]
        if abs(diag) < 1e-12:
            continue
        x[r] = (b[r] - sum(a[r][c] * x[c] for c in range(r + 1, n))) / diag
    return x


def _weighted_ridge(xs: list[list[float]], ys: list[float], ws: list[float], lam: float) -> list[float]:
    d = len(xs[0])
    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d
    for row, yi, wi in zip(xs, ys, ws):
        if wi <= 1e-9:
            continue
        for i in range(d):
            wri = wi * row[i]
            xty[i] += wri * yi
            for j in range(i, d):
                xtx[i][j] += wri * row[j]
    for i in range(d):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        if i > 0:
            xtx[i][i] += lam
        else:
            xtx[i][i] += 1e-6
    return _solve_linear(xtx, xty)


def _gauss_ll(y: float, mu: float, sig: float) -> float:
    s = max(0.10, min(8.0, float(sig)))
    z = (float(y) - float(mu)) / s
    return max(-12.0, -0.5 * math.log(2.0 * math.pi * s * s) - 0.5 * z * z)


class R3HActiveCausalWorldEnv(ActiveFalsificationWorldEnv):
    """Active causal intervention environment for one continuous R3-H SCM world."""

    def __init__(self, world: dict[str, Any], *, max_budget: int | None = None) -> None:
        self._world = world
        self._d = int(world["n_vars"])
        self._bounds = (float(world["bounds"][0]), float(world["bounds"][1]))
        raw_b = int(world["budget"])
        self._budget = min(raw_b, int(max_budget)) if max_budget is not None else raw_b
        self._rng = random.Random(0)
        # Timeline entries: (do_map_or_None, full_row)
        self._timeline: list[tuple[dict[int, float] | None, list[float]]] = []
        self._active_step = 0
        self._models: dict[str, dict[str, Any]] = {}
        self._cand_queries: list[dict[int, float]] = []

    def world_id(self) -> str:
        return str(self._world["world_id"])

    def task_meta(self) -> dict[str, Any]:
        return {
            "mode": "continuous",
            "n_outputs": 1,
            "n_init_obs": len(self._world["obs_init"]),
            "n_eval_queries": len(self._world["eval_queries"]),
        }

    def query_budget(self) -> int:
        return self._budget

    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed * 1009 + sum(ord(c) for c in self.world_id()))
        self._timeline = [(None, [float(v) for v in row]) for row in self._world["obs_init"]]
        self._active_step = 0
        self._models = {}
        self._cand_queries = []

    def _fit_edge_model(
        self,
        src: int,
        tgt: int,
        ws: list[float],
        kind: str,
    ) -> dict[str, Any]:
        """Fit a single continuous predictor P(X_tgt | do(X_src = v)) under hypothesis `kind`."""
        xs_raw: list[float] = []
        ys_raw: list[float] = []
        w_eff: list[float] = []
        for idx, (do_map, row) in enumerate(self._timeline):
            base_w = ws[idx] if idx < len(ws) else 1.0
            if base_w <= 1e-8:
                continue
            is_interv = do_map is not None and src in do_map
            if kind == "active_linear":
                # Upweight genuine interventional samples on src to break confounding
                wi = base_w * (4.0 if is_interv else 0.15)
            elif kind == "active_quad":
                wi = base_w * (4.0 if is_interv else 0.20)
            else:
                wi = base_w * (2.0 if is_interv else 1.0)
            xs_raw.append(float(row[src]))
            ys_raw.append(float(row[tgt]))
            w_eff.append(wi)

        if not ys_raw:
            return {"kind": "const", "mu": 0.0, "sig": 1.5}
        w_sum = sum(w_eff) or 1.0
        y_mean = sum(y * w for y, w in zip(ys_raw, w_eff)) / w_sum
        y_var = sum(w * (y - y_mean) ** 2 for y, w in zip(ys_raw, w_eff)) / w_sum
        y_std = max(0.15, math.sqrt(max(1e-6, y_var)))

        if kind == "marginal":
            return {"kind": "const", "mu": y_mean, "sig": y_std}

        if kind == "rbf_local":
            return {"kind": "rbf", "xs": xs_raw, "ys": ys_raw, "ws": w_eff, "bw": 0.85, "y_mean": y_mean, "y_std": y_std}

        if kind in ("linear_strong", "linear_med", "active_linear"):
            lam = 6.0 if kind == "linear_strong" else (0.5 if kind == "linear_med" else 0.35)
            feats = [[1.0, x] for x in xs_raw]
            coef = _weighted_ridge(feats, ys_raw, w_eff, lam)
            res_var = sum(w * (y - (coef[0] + coef[1] * x)) ** 2 for x, y, w in zip(xs_raw, ys_raw, w_eff)) / w_sum
            sig = max(0.12, math.sqrt(max(1e-6, res_var)) * (1.15 if kind == "linear_strong" else 1.05))
            return {"kind": "lin", "coef": coef, "sig": sig}

        # Quadratic / cubic polynomial basis
        deg = 3 if kind == "poly_high" else 2
        lam = 0.25 if kind == "poly_high" else (0.6 if kind == "active_quad" else 1.2)
        feats = [[1.0, x, x * x] + ([x * x * x] if deg == 3 else []) for x in xs_raw]
        coef = _weighted_ridge(feats, ys_raw, w_eff, lam)
        res_var = 0.0
        for f, y, w in zip(feats, ys_raw, w_eff):
            pred = sum(ci * fi for ci, fi in zip(coef, f))
            res_var += w * (y - pred) ** 2
        sig = max(0.12, math.sqrt(max(1e-6, res_var / w_sum)) * 1.05)
        return {"kind": "poly", "deg": deg, "coef": coef, "sig": sig}

    def _predict_edge(self, m: dict[str, Any], x_val: float) -> tuple[float, float]:
        k = m["kind"]
        if k == "const":
            return float(m["mu"]), float(m["sig"])
        if k == "lin":
            c = m["coef"]
            mu = max(-12.0, min(12.0, c[0] + c[1] * x_val))
            return mu, float(m["sig"])
        if k == "poly":
            c = m["coef"]
            f = [1.0, x_val, x_val * x_val] + ([x_val * x_val * x_val] if m["deg"] == 3 else [])
            mu = max(-12.0, min(12.0, sum(ci * fi for ci, fi in zip(c, f))))
            return mu, float(m["sig"])
        # rbf
        bw = float(m["bw"])
        num = 0.0
        den = 0.0
        for xi, yi, wi in zip(m["xs"], m["ys"], m["ws"]):
            kw = wi * math.exp(-0.5 * ((x_val - xi) / bw) ** 2)
            num += kw * yi
            den += kw
        if den < 1e-6:
            return float(m["y_mean"]), float(m["y_std"])
        mu = num / den
        # Local weighted residual std
        vnum = 0.0
        for xi, yi, wi in zip(m["xs"], m["ys"], m["ws"]):
            kw = wi * math.exp(-0.5 * ((x_val - xi) / bw) ** 2)
            vnum += kw * (yi - mu) ** 2
        sig = max(0.15, math.sqrt(max(1e-6, vnum / den)) * 1.15)
        return max(-12.0, min(12.0, mu)), sig

    def synthesize_hypotheses(self, obs_weights: list[float] | None) -> list[dict[str, Any]]:
        n_obs = len(self._timeline)
        if obs_weights is None or len(obs_weights) != n_obs:
            ws = [1.0] * n_obs
        else:
            ws = [max(0.0, float(v)) for v in obs_weights]
            if sum(ws) <= 1e-9:
                ws = [1.0] * n_obs

        # Fit 7 universal continuous structural hypotheses (100% identical for M_0 and M_best)
        specs = [
            ("h_marginal", "marginal", 1.0),
            ("h_lin_strong", "linear_strong", 2.0),
            ("h_lin_med", "linear_med", 3.0),
            ("h_active_lin", "active_linear", 3.5),
            ("h_quad_med", "quad_med", 4.5),
            ("h_active_quad", "active_quad", 5.0),
            ("h_rbf_local", "rbf_local", 5.5),
            ("h_poly_high", "poly_high", 8.5),
        ]

        # Build pairwise edge predictors for all ordered (src, tgt) where src < tgt (topological SCM)
        # To keep CPU fast, cache lazily on demand, and evaluate ll_trace on a representative subset of downstream pairs
        eval_pairs = [(i, self._d - 1) for i in range(max(0, self._d - 4), self._d - 1)]
        if self._d >= 4:
            eval_pairs.append((0, self._d // 2))
            eval_pairs.append((1, self._d - 2))

        self._models = {}
        traces: list[dict[str, Any]] = []
        for hid, kind, comp in specs:
            edge_cache: dict[tuple[int, int], dict[str, Any]] = {}
            for pair in eval_pairs:
                edge_cache[pair] = self._fit_edge_model(pair[0], pair[1], ws, kind)

            # Time-ordered per-observation mean log-likelihood trace (reveals regime shifts & misfit!)
            ll_trace: list[float] = []
            for idx, (do_map, row) in enumerate(self._timeline):
                if do_map:
                    src = next(iter(do_map.keys()))
                    tgts = [t for t in range(src + 1, self._d)][:3] or [self._d - 1]
                    lls = []
                    for t in tgts:
                        if t == src:
                            continue
                        key = (src, t)
                        if key not in edge_cache:
                            edge_cache[key] = self._fit_edge_model(src, t, ws, kind)
                        mu, sig = self._predict_edge(edge_cache[key], float(row[src]))
                        lls.append(_gauss_ll(float(row[t]), mu, sig))
                    ll_trace.append(round(sum(lls) / max(1, len(lls)), 4))
                else:
                    lls = []
                    for src, t in eval_pairs:
                        mu, sig = self._predict_edge(edge_cache[(src, t)], float(row[src]))
                        lls.append(_gauss_ll(float(row[t]), mu, sig))
                    ll_trace.append(round(sum(lls) / max(1, len(lls)), 4))

            self._models[hid] = {"kind": kind, "ws": ws, "edge_cache": edge_cache}
            traces.append({"id": hid, "complexity": comp, "ll_trace": ll_trace})
        return traces

    def _get_or_fit(self, hid: str, src: int, tgt: int) -> dict[str, Any]:
        entry = self._models[hid]
        cache = entry["edge_cache"]
        key = (src, tgt)
        if key not in cache:
            cache[key] = self._fit_edge_model(src, tgt, entry["ws"], entry["kind"])
        return cache[key]

    def sample_candidate_queries(self, n_candidates: int) -> list[dict[str, Any]]:
        lo, hi = self._bounds
        cands: list[dict[int, float]] = []
        cand_preds: list[dict[str, Any]] = []
        for q_idx in range(n_candidates):
            src = self._rng.randrange(max(1, self._d - 1))
            # Mix extreme bounds and interior values purely from public bounds
            r = self._rng.random()
            if r < 0.25:
                val = lo if self._rng.random() < 0.5 else hi
            else:
                val = round(self._rng.uniform(lo, hi), 3)
            do_map = {src: val}
            cands.append(do_map)
            tgt = self._d - 1 if src < self._d - 1 else 0
            gmap: dict[str, list[float]] = {}
            for hid in self._models:
                m = self._get_or_fit(hid, src, tgt)
                mu, sig = self._predict_edge(m, val)
                gmap[hid] = [round(mu, 4), round(sig, 4)]
            cand_preds.append({"q_idx": q_idx, "gauss_by_hyp": gmap})
        self._cand_queries = cands
        return cand_preds

    def execute_active_query(self, q_idx: int) -> None:
        do_map = self._cand_queries[q_idx]
        scm = self._world["scm"]
        shift = scm.get("regime_shift_step")
        use_b = bool(scm.get("regime_b_equations")) and (shift is not None) and (self._active_step >= int(shift))
        row = simulate_scm_sample(scm, do_map, self._rng, use_regime_b=use_b)
        self._timeline.append((dict(do_map), [float(v) for v in row]))
        self._active_step += 1

    def get_eval_predictions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for q in self._world["eval_queries"]:
            do_map = q["do"]
            tgt = int(q["target"])
            src_str, do_val_raw = next(iter(do_map.items()))
            src = int(src_str)
            do_val = float(do_val_raw)
            gmap: dict[str, list[float]] = {}
            for hid in self._models:
                m = self._get_or_fit(hid, src, tgt)
                mu, sig = self._predict_edge(m, do_val)
                gmap[hid] = [round(mu, 5), round(sig, 5)]
            out.append({"gauss_by_hyp": gmap})
        return out

    def score_final_predictions(self, preds: list[Any]) -> float:
        gts = self._world["ground_truth"]
        if len(preds) != len(gts):
            return -100.0
        nll_sum = 0.0
        for gt, pred in zip(gts, preds):
            mu_hat = float(pred[0])
            sig_hat = max(SIGMA_MIN, min(SIGMA_MAX, float(pred[1])))
            nll_sum += gaussian_nll_single(mu_hat, sig_hat, float(gt["mu_true"]), float(gt["sigma_true"]))
        mean_nll = nll_sum / float(len(gts))
        nll_ora = float(self._world["nll_oracle"])
        nll_triv = float(self._world["nll_trivial"])
        denom = max(1e-6, nll_triv - nll_ora)
        score = 100.0 * (nll_triv - mean_nll) / denom
        return max(-100.0, min(100.0, score))


def load_r3h_train8_envs(*, max_budget: int | None = 30) -> list[R3HActiveCausalWorldEnv]:
    raw_bytes = _R3H_TRAIN8_PATH.read_bytes()
    actual12 = hashlib.sha256(raw_bytes).hexdigest()[:12]
    if actual12 != _R3H_TRAIN8_SHA12:
        raise ValueError(f"SHA-12 mismatch on {_R3H_TRAIN8_PATH}: {actual12} != {_R3H_TRAIN8_SHA12}")
    data = json.loads(raw_bytes.decode("utf-8"))
    return [R3HActiveCausalWorldEnv(w, max_budget=max_budget) for w in data["worlds"]]


# ==============================================================================
# Domain B (RFC_M2 Official Unseen OOD): R3-I Active Discrete Symbolic Worlds (Holdout 16B)
# ==============================================================================

def _weighted_ig(xs: list[int], ys: list[int], ws: list[float], k_out: int) -> float:
    tot = sum(ws)
    if tot <= 1e-9:
        return 0.0
    yc = [0.0] * k_out
    by_x: dict[int, list[float]] = {}
    for xi, yi, wi in zip(xs, ys, ws):
        if wi <= 1e-9 or not (0 <= yi < k_out):
            continue
        yc[yi] += wi
        vec = by_x.setdefault(xi, [0.0] * k_out)
        vec[yi] += wi
    hy = -sum((c / tot) * math.log((c / tot) + 1e-12) for c in yc if c > 0.0)
    hc = 0.0
    for vec in by_x.values():
        m = sum(vec)
        if m <= 1e-9:
            continue
        hs = -sum((c / m) * math.log((c / m) + 1e-12) for c in vec if c > 0.0)
        hc += (m / tot) * hs
    return max(0.0, hy - hc)


def _fit_wtree(
    rows: list[list[int]],
    ys: list[int],
    ws: list[float],
    k_out: int,
    depth: int,
    min_w: float = 2.5,
) -> dict[str, Any]:
    cnt = [0.0] * k_out
    for y, wi in zip(ys, ws):
        if 0 <= y < k_out:
            cnt[y] += wi
    tot = sum(cnt)
    if depth <= 0 or tot < 2.0 * min_w or sum(1 for c in cnt if c > 1e-6) <= 1:
        return {"leaf": cnt}
    d = len(rows[0])
    best_ig, best_f = 1e-4, -1
    for i in range(d):
        g = _weighted_ig([r[i] for r in rows], ys, ws, k_out)
        if g > best_ig:
            best_ig, best_f = g, i
    if best_f < 0:
        return {"leaf": cnt}
    bk: dict[int, tuple[list[list[int]], list[int], list[float]]] = {}
    for r, y, wi in zip(rows, ys, ws):
        br, by, bw = bk.setdefault(int(r[best_f]), ([], [], []))
        br.append(r)
        by.append(y)
        bw.append(wi)
    if len(bk) < 2:
        return {"leaf": cnt}
    return {
        "feat": best_f,
        "fallback": cnt,
        "children": {v: _fit_wtree(br, by, bw, k_out, depth - 1, min_w=min_w) for v, (br, by, bw) in bk.items()},
    }


def _pred_wtree(node: dict[str, Any], x: list[int]) -> list[float]:
    while "leaf" not in node:
        f = int(node["feat"])
        v = int(x[f]) if f < len(x) else -1
        if v not in node["children"]:
            return list(node["fallback"])
        node = node["children"][v]
    return list(node["leaf"])


def _counts_to_probs(cnt: list[float], k_out: int, alpha: float) -> list[float]:
    s = sum(cnt) + alpha * k_out
    return [(cnt[c] + alpha) / s for c in range(k_out)]


class R3IActiveSymbolicWorldEnv(ActiveFalsificationWorldEnv):
    """Official RFC_M2 Domain B: Active discrete symbolic world-model induction environment."""

    def __init__(self, world: dict[str, Any], *, max_budget: int | None = None) -> None:
        self._world = world
        self._d = int(world["n_channels"])
        self._in_a = int(world["input_alphabet"])
        self._k_out = int(world["output_alphabet"])
        self._max_seq = int(world["max_seq_len"])
        raw_b = int(world["budget"])
        self._budget = min(raw_b, int(max_budget)) if max_budget is not None else raw_b
        self._rng = random.Random(0)
        self._obs: list[dict[str, Any]] = []
        self._active_step = 0
        self._hyps: dict[str, dict[str, Any]] = {}
        self._cand_seqs: list[list[list[int]]] = []

    def world_id(self) -> str:
        return str(self._world["world_id"])

    def task_meta(self) -> dict[str, Any]:
        return {
            "mode": "discrete",
            "n_outputs": self._k_out,
            "n_init_obs": len(self._world["obs_init"]),
            "n_eval_queries": len(self._world["eval_queries"]),
        }

    def query_budget(self) -> int:
        return self._budget

    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed * 1009 + sum(ord(c) for c in self.world_id()))
        self._obs = [{"seq": [list(s) for s in r["seq"]], "out": [int(v) for v in r["out"]]} for r in self._world["obs_init"]]
        self._active_step = 0
        self._hyps = {}
        self._cand_seqs = []

    def _predict_hyp(self, h: dict[str, Any], seq: list[list[int]]) -> list[float]:
        kind = h["kind"]
        k_out = self._k_out
        alpha = float(h["alpha"])
        last = seq[-1]
        if kind == "marginal":
            return _counts_to_probs(h["cnt"], k_out, alpha)
        if kind == "table_uni":
            cnt = h["tbl"].get(int(last[h["i"]]), h["fallback"])
            return _counts_to_probs(cnt, k_out, alpha)
        if kind == "table_pair":
            key = int(last[h["i"]]) * self._in_a + int(last[h["j"]])
            cnt = h["tbl"].get(key, h["fallback"])
            return _counts_to_probs(cnt, k_out, alpha)
        if kind == "table_xor2":
            key = (int(last[h["i"]]) + int(last[h["j"]])) % self._in_a if self._in_a > 2 else (int(last[h["i"]]) ^ int(last[h["j"]]))
            cnt = h["tbl"].get(key, h["fallback"])
            return _counts_to_probs(cnt, k_out, alpha)
        if kind == "table_xor3":
            a, b, c = h["i"], h["j"], h["m"]
            key = (int(last[a]) + int(last[b]) + int(last[c])) % self._in_a if self._in_a > 2 else (int(last[a]) ^ int(last[b]) ^ int(last[c]))
            cnt = h["tbl"].get(key, h["fallback"])
            return _counts_to_probs(cnt, k_out, alpha)
        if kind == "dtree":
            cnt = _pred_wtree(h["tree"], last)
            return _counts_to_probs(cnt, k_out, alpha)
        if kind == "nb_top":
            logits = list(h["prior_lp"])
            for i, tbl in h["tables"]:
                cnt = tbl.get(int(last[i]))
                if cnt is not None:
                    probs = _counts_to_probs(cnt, k_out, alpha)
                    for c in range(k_out):
                        logits[c] += math.log(max(1e-6, probs[c]))
            m = max(logits)
            ex = [math.exp(max(-30.0, v - m)) for v in logits]
            z = sum(ex) or 1.0
            return [e / z for e in ex]
        # suffix table (Mealy automata)
        L = int(h["L"])
        for cur_L in range(min(L, len(seq)), 0, -1):
            key = tuple(tuple(int(v) for v in s) for s in seq[-cur_L:])
            cnt = h["tables"].get(cur_L, {}).get(key)
            if cnt is not None and sum(cnt) > 0.5:
                return _counts_to_probs(cnt, k_out, alpha)
        return _counts_to_probs(h["fallback"], k_out, alpha)

    def _loo_ll_trace(self, h: dict[str, Any]) -> list[float]:
        """Compute time-ordered per-observation log-likelihood trace with mild LOO smoothing."""
        trace: list[float] = []
        # Fast exact evaluation of hypothesis on each chronological observation (smooth alpha prevents 0-log)
        for r in self._obs:
            p = self._predict_hyp(h, r["seq"])
            y = int(r["out"][-1])
            py = p[y] if 0 <= y < self._k_out else (1.0 / self._k_out)
            trace.append(round(math.log(max(1e-4, py)), 4))
        return trace

    def synthesize_hypotheses(self, obs_weights: list[float] | None) -> list[dict[str, Any]]:
        n_obs = len(self._obs)
        if obs_weights is None or len(obs_weights) != n_obs:
            ws = [1.0] * n_obs
        else:
            ws = [max(0.0, float(v)) for v in obs_weights]
            if sum(ws) <= 1e-9:
                ws = [1.0] * n_obs

        obs_last = [r["seq"][-1] for r in self._obs]
        obs_y = [int(r["out"][-1]) for r in self._obs]
        k_out = self._k_out
        d = self._d

        cls_cnt = [0.0] * k_out
        for y, wi in zip(obs_y, ws):
            if 0 <= y < k_out:
                cls_cnt[y] += wi

        hyps: list[tuple[str, float, dict[str, Any]]] = []
        hyps.append(("h_marginal", 1.0, {"kind": "marginal", "cnt": cls_cnt, "alpha": 0.5}))

        # Top single-channel rule + Naive Bayes over top-3 channels
        uni_ig = sorted(((_weighted_ig([r[i] for r in obs_last], obs_y, ws, k_out), i) for i in range(d)), reverse=True)
        best_i = uni_ig[0][1]
        tbl_u: dict[int, list[float]] = {}
        for r, y, wi in zip(obs_last, obs_y, ws):
            tbl_u.setdefault(int(r[best_i]), [0.0] * k_out)[y] += wi
        hyps.append(("h_uni1", 2.0, {"kind": "table_uni", "i": best_i, "tbl": tbl_u, "fallback": cls_cnt, "alpha": 0.4}))

        nb_tables = []
        for _g, idx in uni_ig[: min(3, d)]:
            t_i: dict[int, list[float]] = {}
            for r, y, wi in zip(obs_last, obs_y, ws):
                t_i.setdefault(int(r[idx]), [0.0] * k_out)[y] += wi
            nb_tables.append((idx, t_i))
        prior_p = _counts_to_probs(cls_cnt, k_out, 0.5)
        hyps.append(("h_nb3", 3.0, {"kind": "nb_top", "tables": nb_tables, "prior_lp": [math.log(max(1e-6, v)) for v in prior_p], "alpha": 0.5}))

        if d >= 2:
            # Top pairwise conjunction & 2-way XOR/mod-sum
            best_p = (-1.0, 0, 1)
            best_x = (-1.0, 0, 1)
            for i in range(d):
                for j in range(i + 1, d):
                    gp = _weighted_ig([int(r[i]) * self._in_a + int(r[j]) for r in obs_last], obs_y, ws, k_out)
                    if gp > best_p[0]:
                        best_p = (gp, i, j)
                    codes_x = [
                        (int(r[i]) + int(r[j])) % self._in_a if self._in_a > 2 else (int(r[i]) ^ int(r[j]))
                        for r in obs_last
                    ]
                    gx = _weighted_ig(codes_x, obs_y, ws, k_out)
                    if gx > best_x[0]:
                        best_x = (gx, i, j)

            tbl_p: dict[int, list[float]] = {}
            for r, y, wi in zip(obs_last, obs_y, ws):
                tbl_p.setdefault(int(r[best_p[1]]) * self._in_a + int(r[best_p[2]]), [0.0] * k_out)[y] += wi
            hyps.append(("h_pair1", 3.5, {"kind": "table_pair", "i": best_p[1], "j": best_p[2], "tbl": tbl_p, "fallback": cls_cnt, "alpha": 0.35}))

            tbl_x: dict[int, list[float]] = {}
            for r, y, wi in zip(obs_last, obs_y, ws):
                key = (int(r[best_x[1]]) + int(r[best_x[2]])) % self._in_a if self._in_a > 2 else (int(r[best_x[1]]) ^ int(r[best_x[2]]))
                tbl_x.setdefault(key, [0.0] * k_out)[y] += wi
            hyps.append(("h_xor2", 3.5, {"kind": "table_xor2", "i": best_x[1], "j": best_x[2], "tbl": tbl_x, "fallback": cls_cnt, "alpha": 0.35}))

        if d >= 3:
            # 3-way XOR / mod-sum parity circuit
            best_x3 = (-1.0, 0, 1, 2)
            for i in range(d):
                for j in range(i + 1, d):
                    for m in range(j + 1, d):
                        codes = [
                            (int(r[i]) + int(r[j]) + int(r[m])) % self._in_a
                            if self._in_a > 2
                            else (int(r[i]) ^ int(r[j]) ^ int(r[m]))
                            for r in obs_last
                        ]
                        g3 = _weighted_ig(codes, obs_y, ws, k_out)
                        if g3 > best_x3[0]:
                            best_x3 = (g3, i, j, m)
            tbl_x3: dict[int, list[float]] = {}
            for r, y, wi in zip(obs_last, obs_y, ws):
                key = (
                    (int(r[best_x3[1]]) + int(r[best_x3[2]]) + int(r[best_x3[3]])) % self._in_a
                    if self._in_a > 2
                    else (int(r[best_x3[1]]) ^ int(r[best_x3[2]]) ^ int(r[best_x3[3]]))
                )
                tbl_x3.setdefault(key, [0.0] * k_out)[y] += wi
            hyps.append(("h_xor3", 4.5, {"kind": "table_xor3", "i": best_x3[1], "j": best_x3[2], "m": best_x3[3], "tbl": tbl_x3, "fallback": cls_cnt, "alpha": 0.30}))

        # Greedy decision trees (depth 2 and depth 3, both cleanly smoothed)
        hyps.append(("h_dtree2", 4.0, {"kind": "dtree", "tree": _fit_wtree(obs_last, obs_y, ws, k_out, 2, min_w=2.0), "alpha": 0.35}))
        hyps.append(("h_dtree3", 6.0, {"kind": "dtree", "tree": _fit_wtree(obs_last, obs_y, ws, k_out, 3, min_w=1.5), "alpha": 0.25}))

        # Sequence suffix transition tables (for Mealy automata)
        if self._max_seq >= 2:
            suf_tables: dict[int, dict[Any, list[float]]] = {1: {}, 2: {}, 3: {}}
            for r, wi in zip(self._obs, ws):
                seq, outs = r["seq"], r["out"]
                for ti in range(min(len(seq), len(outs))):
                    yi = int(outs[ti])
                    for L in (1, 2, 3):
                        if ti + 1 >= L:
                            key = tuple(tuple(int(v) for v in s) for s in seq[ti - L + 1 : ti + 1])
                            suf_tables[L].setdefault(key, [0.0] * k_out)[yi] += wi
            hyps.append(("h_mealy2", 4.5, {"kind": "suffix", "L": 2, "tables": suf_tables, "fallback": cls_cnt, "alpha": 0.30}))
            hyps.append(("h_mealy3", 7.0, {"kind": "suffix", "L": 3, "tables": suf_tables, "fallback": cls_cnt, "alpha": 0.20}))

        self._hyps = {}
        traces: list[dict[str, Any]] = []
        for hid, comp, hobj in hyps:
            self._hyps[hid] = hobj
            traces.append({"id": hid, "complexity": comp, "ll_trace": self._loo_ll_trace(hobj)})
        return traces

    def sample_candidate_queries(self, n_candidates: int) -> list[dict[str, Any]]:
        seqs: list[list[list[int]]] = []
        cand_preds: list[dict[str, Any]] = []
        for q_idx in range(n_candidates):
            seq_len = self._max_seq if self._max_seq == 1 else self._rng.randint(1, self._max_seq)
            seq = [[self._rng.randrange(self._in_a) for _ in range(self._d)] for _ in range(seq_len)]
            seqs.append(seq)
            pmap = {hid: [round(v, 5) for v in self._predict_hyp(hobj, seq)] for hid, hobj in self._hyps.items()}
            cand_preds.append({"q_idx": q_idx, "probs_by_hyp": pmap})
        self._cand_seqs = seqs
        return cand_preds

    def execute_active_query(self, q_idx: int) -> None:
        seq = self._cand_seqs[q_idx]
        shift = self._world.get("shift_step")
        use_b = (shift is not None) and (self._active_step >= int(shift))
        noisy_out = simulate_hb16_seq(self._world["spec"], seq, self._rng, use_regime_b=use_b)
        self._obs.append({"seq": seq, "out": [int(v) for v in noisy_out]})
        self._active_step += 1

    def get_eval_predictions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for seq in self._world["eval_queries"]:
            pmap = {hid: [round(v, 5) for v in self._predict_hyp(hobj, seq)] for hid, hobj in self._hyps.items()}
            out.append({"probs_by_hyp": pmap})
        return out

    def score_final_predictions(self, preds: list[Any]) -> float:
        if len(preds) != len(self._world["eval_queries"]):
            return -100.0
        return score_r3i_world_preds(self._world, preds)


def load_r3i_holdout16b_active_envs(*, allow_sealed_eval: bool = False, max_budget: int | None = None) -> tuple[list[R3IActiveSymbolicWorldEnv], str]:
    worlds, sha = load_r3i_holdout16b(allow_sealed_eval=allow_sealed_eval)
    return [R3IActiveSymbolicWorldEnv(w, max_budget=max_budget) for w in worlds], sha
