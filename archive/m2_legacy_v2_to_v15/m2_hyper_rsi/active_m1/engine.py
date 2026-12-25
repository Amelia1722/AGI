"""General discrete optimization solver v1 (incremental tabu + breakout + ILS + 2-opt)."""
from __future__ import annotations

from collections import Counter, defaultdict
import random
import time


def _eval_state(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty):
    cost = 0.0
    for i, v in enumerate(x):
        cost += linear_obj[i][v]
    for i, j, op, w in quad_obj:
        if op == 0:
            cost += w * x[i] * x[j]
        elif x[i] == x[j]:
            cost += w

    viol = 0.0
    for terms, rhs, scale in lin_le:
        lhs = 0.0
        for idx, coeff in terms:
            lhs += coeff * x[idx]
        if lhs > rhs:
            viol += 1.0 + (lhs - rhs) / scale
    for i, j in neq_edges:
        if x[i] == x[j]:
            viol += 1.0
    for grp in alldiff_groups:
        dup = len(grp) - len({x[idx] for idx in grp})
        if dup > 0:
            viol += float(dup)
    return cost, viol, cost + penalty * viol


def solve(problem: dict, time_budget_sec: float, seed: int, log) -> list[int]:
    t_end = time.perf_counter() + max(0.05, float(time_budget_sec) * 0.86)
    rng = random.Random(int(seed))
    n = int(problem["n_vars"])
    if n == 0: return []
    domains, linear_obj, quad_obj = list(problem["domains"]), problem["linear_obj"], problem["quad_obj"]
    lin_le = [(c["terms"], float(c["rhs"]), max(1.0, abs(float(c["rhs"])))) for c in problem["linear_le_constraints"]]
    neq_edges, alldiff_groups = problem["neq_edges"], problem["alldiff_groups"]
    obj_span = sum(max(row) - min(row) for row in linear_obj) + sum(abs(t[3]) * ((domains[t[0]] - 1) * (domains[t[1]] - 1) if t[2] == 0 else 1) for t in quad_obj)
    penalty = max(50.0, obj_span * 0.5)
    best_x = [0] * n
    best_cost, best_viol, best_key = _eval_state(best_x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty)
    lin_cost = [list(map(float, r)) for r in linear_obj]
    qm_map, qe_map = [defaultdict(float) for _ in range(n)], [defaultdict(float) for _ in range(n)]
    for i, j, op, w in quad_obj:
        w = float(w)
        if not w: continue
        if i == j:
            for v in range(domains[i]): lin_cost[i][v] += w * v * v if op == 0 else w
        else:
            tgt = qm_map if op == 0 else qe_map
            tgt[i][j] += w; tgt[j][i] += w
    q_mul = [[(j, w) for j, w in m.items() if w] for m in qm_map]
    q_eq = [[(j, w) for j, w in m.items() if w] for m in qe_map]
    le_meta = [(rhs, scale) for _, rhs, scale in lin_le]
    le_terms, le_adj = [], [[] for _ in range(n)]
    for c, (terms, _, _) in enumerate(lin_le):
        tm = defaultdict(float)
        for idx, cf in terms: tm[idx] += float(cf)
        items = [(idx, cf) for idx, cf in tm.items() if cf]; le_terms.append(items)
        for idx, cf in items: le_adj[idx].append((c, cf))
    neq_pairs, neq_adj = [], [[] for _ in range(n)]
    for i, j in neq_edges:
        if i != j:
            e = len(neq_pairs); neq_pairs.append((i, j))
            neq_adj[i].append((j, e)); neq_adj[j].append((i, e))
    ad_items, ad_counts, alldiff_adj = [], [], [[] for _ in range(n)]
    for g, grp in enumerate(alldiff_groups):
        items = list(Counter(grp).items())
        ad_items.append(items); ad_counts.append([0] * max((domains[k] for k in grp), default=1))
        for idx, mult in items: alldiff_adj[idx].append((g, mult))
    pair_set = {(min(u, v), max(u, v)) for grp in alldiff_groups for gv in [list(dict.fromkeys(k for k in grp if domains[k] > 1))[:20]] for a, u in enumerate(gv) for v in gv[a + 1:]}
    pair_set.update((i, j) for i in range(n) if domains[i] > 1 for j, _ in q_mul[i] + q_eq[i] if i < j and domains[j] > 1)
    for terms, _, _ in lin_le:
        cv = list({k for k, _ in terms if domains[k] > 1})
        for _ in range(min(240, len(cv) * (len(cv) - 1) // 2)):
            u, v = rng.sample(cv, 2); pair_set.add((min(u, v), max(u, v)))
    pair_cands = list(pair_set)
    has_c, has_graph = bool(le_meta or neq_pairs or ad_items), bool(neq_pairs or ad_items)
    max_dom, has_q_eq = max(domains), any(q_eq)
    can_gpx = has_graph and not le_meta and len(set(domains)) == 1 and domains[0] > 2
    div_pairs = [tuple(rng.sample(range(n), 2)) for _ in range(160)] if can_gpx and n >= 2 else []
    le_lhs, conf_cnt = [0.0] * len(le_meta), [0] * n
    neq_w, le_w, ad_w = [1.0] * len(neq_pairs), [1.0] * len(le_meta), [1.0] * len(ad_items)
    mul_sum = [0.0] * n
    eq_tbl = [[0.0] * domains[i] if (domains[i] <= 64 and q_eq[i]) else None for i in range(n)]
    neq_cnt = [[0] * domains[i] if (domains[i] <= 64 and neq_adj[i]) else None for i in range(n)]
    neq_w_cnt = [[0.0] * domains[i] if (domains[i] <= 64 and neq_adj[i]) else None for i in range(n)]
    cands_tbl = {d: [[v for v in range(d) if v != ov] for ov in range(d)] for d in set(domains) if 1 < d <= 32}
    x, cur_cost, cur_viol = [0] * n, 0.0, 0.0
    avg_span, max_pen = max(1e-4, obj_span / max(1, n)), max(100.0, obj_span * 2.0)
    elite, viol_pool = [], []
    log.start(best_x,best_viol)
    def add_viol(v, cand):
        if not can_gpx: return
        sig = [cand[a] == cand[b] for a, b in div_pairs]
        min_d = max(3, len(div_pairs) // 25)
        for idx, (ev, _, esig) in enumerate(viol_pool):
            if sum(1 for a, b in zip(sig, esig) if a != b) < min_d:
                if v < ev - 1e-9:
                    viol_pool[idx] = (v, cand[:], sig); viol_pool.sort(key=lambda t: t[0])
                return
        if len(viol_pool) < 6 or v < viol_pool[-1][0] - 1e-9:
            viol_pool.append((v, cand[:], sig)); viol_pool.sort(key=lambda t: t[0])
            if len(viol_pool) > 6: viol_pool.pop()
    def gpx(p1, p2):
        k_dom = domains[0]
        c1, c2 = [set() for _ in range(k_dom)], [set() for _ in range(k_dom)]
        for i in range(n): c1[p1[i]].add(i); c2[p2[i]].add(i)
        assigned, out, turn = [False] * n, [0] * n, rng.randint(0, 1)
        ad_used = [[0] * k_dom for _ in ad_items]
        unused = list(range(k_dom))
        for step in range(k_dom):
            src = c1 if ((step + turn) & 1) == 0 else c2
            bv = max(range(k_dom), key=lambda c: (len(src[c]), rng.random()))
            nodes = list(src[bv])
            col = min(unused, key=lambda c: sum(lin_cost[u][c] for u in nodes)); unused.remove(col)
            for u in nodes:
                out[u] = col; assigned[u] = True
                c1[p1[u]].discard(u); c2[p2[u]].discard(u)
                for g, m in alldiff_adj[u]: ad_used[g][col] += m
        rem = [i for i in range(n) if not assigned[i]]
        rng.shuffle(rem)
        for u in rem:
            cf, oc = [0] * k_dom, lin_cost[u][:]
            for j, _ in neq_adj[u]:
                if assigned[j]: cf[out[j]] += 1
            for g, m in alldiff_adj[u]:
                au = ad_used[g]
                for v in range(k_dom): cf[v] += max(0, au[v] + m - 1) - max(0, au[v] - 1)
            for j, w in q_mul[u]:
                if assigned[j]:
                    wj = w * out[j]
                    for v in range(k_dom): oc[v] += wj * v
            for j, w in q_eq[u]:
                if assigned[j]: oc[out[j]] += w
            bv = min(range(k_dom), key=lambda v: (cf[v], oc[v], rng.random()))
            out[u] = bv; assigned[u] = True
            for g, m in alldiff_adj[u]: ad_used[g][bv] += m
        return out
    def check_best():
        nonlocal best_x, best_cost, best_viol, best_key
        if cur_viol < best_viol - 1e-9 or (cur_viol <= best_viol + 1e-9 and cur_cost < best_cost - 1e-9):
            tc, tv, tk = _eval_state(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty)
            if tv < best_viol or (tv == best_viol and tc < best_cost):
                best_x, best_cost, best_viol, best_key = x[:], tc, tv, tk
                log.best(best_x,best_viol)
    def sync_state():
        nonlocal cur_cost, cur_viol
        cur_cost, cur_viol, _ = _eval_state(x, linear_obj, quad_obj, lin_le, neq_edges, alldiff_groups, penalty)
        for i in range(n):
            mul_sum[i] = sum(w * x[j] for j, w in q_mul[i])
            et = eq_tbl[i]
            if et is not None:
                et[:] = [0.0] * len(et)
                for j, w in q_eq[i]:
                    vj = x[j]
                    if vj < len(et): et[vj] += w
            nc = neq_cnt[i]
            if nc is not None:
                nwc = neq_w_cnt[i]; nc[:] = [0] * len(nc); nwc[:] = [0.0] * len(nwc)
                for j, e in neq_adj[i]:
                    vj = x[j]
                    if vj < len(nc): nc[vj] += 1; nwc[vj] += neq_w[e]
        for c in range(len(le_meta)): le_lhs[c] = sum(cf * x[k] for k, cf in le_terms[c])
        conf_cnt[:] = [0] * n
        for u, v in neq_pairs:
            if x[u] == x[v]: conf_cnt[u] += 1; conf_cnt[v] += 1
        for g, cnt in enumerate(ad_counts):
            cnt[:] = [0] * len(cnt)
            for idx, mult in ad_items[g]: cnt[x[idx]] += mult
    def eval_var(i, cands=None, need_w=True):
        dom, ov = domains[i], x[i]
        if cands is None: cands = cands_tbl[dom][ov] if dom <= 32 else [v for v in rng.sample(range(dom), 25) if v != ov]
        dc, dv = [0.0] * dom, [0.0] * dom
        dw = [0.0] * dom if need_w else None
        row = lin_cost[i]
        bl, sm = row[ov], mul_sum[i]
        for v in cands: dc[v] = (row[v] - bl) + sm * (v - ov)
        et = eq_tbl[i]
        if et is not None:
            eo = et[ov]
            for v in cands: dc[v] += et[v] - eo
        elif q_eq[i]:
            eo = 0.0
            for j, w in q_eq[i]:
                vj = x[j]
                if vj == ov: eo += w
                elif vj < dom: dc[vj] += w
            if eo:
                for v in cands: dc[v] -= eo
        nc = neq_cnt[i]
        if nc is not None:
            no = nc[ov]
            if need_w:
                nwc = neq_w_cnt[i]; nwo = nwc[ov]
                for v in cands:
                    d = nc[v] - no
                    if d: dv[v] += d
                    dwv = nwc[v] - nwo
                    if dwv: dw[v] += dwv
            else:
                for v in cands:
                    d = nc[v] - no
                    if d: dv[v] += d
        elif neq_adj[i]:
            no = nwo = 0.0
            for j, e in neq_adj[i]:
                vj = x[j]
                if vj == ov:
                    no += 1.0
                    if need_w: nwo += neq_w[e]
                elif vj < dom:
                    dv[vj] += 1.0
                    if need_w: dw[vj] += neq_w[e]
            if no:
                for v in cands:
                    dv[v] -= no
                    if need_w: dw[v] -= nwo
        for g, mult in alldiff_adj[i]:
            cnt, gw = ad_counts[g], ad_w[g]
            do = max(0, cnt[ov] - mult - 1) - max(0, cnt[ov] - 1)
            for v in cands:
                d = do + max(0, cnt[v] + mult - 1) - max(0, cnt[v] - 1)
                if d:
                    dv[v] += d
                    if need_w: dw[v] += d * gw
        for c, cf in le_adj[i]:
            rhs, sc = le_meta[c]; cl, cw = le_lhs[c], le_w[c]
            vo = 1.0 + (cl - rhs) / sc if cl > rhs else 0.0
            for v in cands:
                nl = cl + cf * (v - ov)
                d = (1.0 + (nl - rhs) / sc if nl > rhs else 0.0) - vo
                if d:
                    dv[v] += d
                    if need_w: dw[v] += d * cw
        return cands, dc, dv, dw
    def apply_move(i, nv, dc, dv):
        nonlocal cur_cost, cur_viol
        ov = x[i]; cur_cost += dc; cur_viol += dv; x[i] = nv; dx = nv - ov
        for j, w in q_mul[i]: mul_sum[j] += w * dx
        for j, w in q_eq[i]:
            et = eq_tbl[j]
            if et is not None:
                if ov < len(et): et[ov] -= w
                if nv < len(et): et[nv] += w
        for j, e in neq_adj[i]:
            xj = x[j]
            if xj == ov: conf_cnt[j] -= 1; conf_cnt[i] -= 1
            elif xj == nv: conf_cnt[j] += 1; conf_cnt[i] += 1
            nc = neq_cnt[j]
            if nc is not None:
                ew = neq_w[e]; nwc = neq_w_cnt[j]
                if ov < len(nc): nc[ov] -= 1; nwc[ov] -= ew
                if nv < len(nc): nc[nv] += 1; nwc[nv] += ew
        for g, m in alldiff_adj[i]: ad_counts[g][ov] -= m; ad_counts[g][nv] += m
        for c, cf in le_adj[i]: le_lhs[c] += cf * dx
    def greedy_init(randomized=False):
        if not has_graph:
            x[:] = [rng.randrange(d) for d in domains]
            return
        assigned = [False] * n
        sat = [set() for _ in range(n)]
        deg = [len(neq_adj[i]) + sum(len(ad_items[g]) for g, _ in alldiff_adj[i]) for i in range(n)]
        ad_used = [[0] * len(cnt) for cnt in ad_counts]
        rem = list(range(n))
        while rem:
            if n <= 400:
                bi = max(range(len(rem)), key=lambda idx: (len(sat[rem[idx]]), deg[rem[idx]], rng.random() if randomized else 0.0))
                i = rem.pop(bi)
            else:
                if len(rem) == n: rem.sort(key=lambda u: (deg[u], rng.random() if randomized else 0.0))
                i = rem.pop()
            dom = domains[i]
            if dom <= 1: x[i] = 0; assigned[i] = True; continue
            vals = list(range(dom)) if dom <= 32 else rng.sample(range(dom), 25)
            cf_arr = [0] * dom
            for j, _ in neq_adj[i]:
                if assigned[j] and x[j] < dom: cf_arr[x[j]] += 1
            for g, m in alldiff_adj[i]:
                au = ad_used[g]
                for v in vals: cf_arr[v] += max(0, au[v] + m - 1) - max(0, au[v] - 1)
            row = lin_cost[i]; best_v, best_sc = vals[0], None
            for v in vals:
                sc = (cf_arr[v], rng.random(), row[v]) if randomized else (cf_arr[v], row[v], rng.random())
                if best_sc is None or sc < best_sc: best_sc, best_v = sc, v
            x[i] = best_v; assigned[i] = True
            for j, _ in neq_adj[i]:
                if not assigned[j]: sat[j].add(best_v)
            for g, m in alldiff_adj[i]:
                ad_used[g][best_v] += m
                for k, _ in ad_items[g]:
                    if not assigned[k]: sat[k].add(best_v)
    def add_elite(c, cand):
        if not elite: elite.append((c, cand[:])); return
        min_d = max(2, n // 10)
        for idx, (ec, ex) in enumerate(elite):
            if sum(1 for a, b in zip(cand, ex) if a != b) < min_d:
                if c < ec - 1e-9: elite[idx] = (c, cand[:]); elite.sort(key=lambda t: t[0])
                return
        if len(elite) < 8 or c < elite[-1][0] - 1e-9:
            elite.append((c, cand[:])); elite.sort(key=lambda t: t[0])
            if len(elite) > 8: elite.pop()
    def greedy_polish():
        order = list(range(n))
        for _ in range(4):
            imp = True
            while imp and time.perf_counter() < t_end:
                imp = False; rng.shuffle(order)
                for i in order:
                    if domains[i] <= 1 or time.perf_counter() >= t_end: continue
                    cands, dc, dv, _ = eval_var(i, None, False)
                    bv, bd, bc = x[i], 0.0, 0.0
                    for v in cands:
                        if (dv[v] < bd - 1e-9 or (dv[v] <= bd + 1e-9 and dc[v] < bc - 1e-9)) and not (cur_viol <= 1e-9 and dv[v] > 1e-9): bd, bc, bv = dv[v], dc[v], v
                    if bv != x[i]: apply_move(i, bv, bc, bd); imp = True; check_best()
            if cur_viol > 1e-9 or time.perf_counter() >= t_end: break
            p_imp = False
            if pair_cands:
                pairs = rng.sample(pair_cands, 2400) if len(pair_cands) > 2400 else pair_cands[:]; rng.shuffle(pairs)
                for i, j in pairs:
                    if time.perf_counter() >= t_end: break
                    oi, oj = x[i], x[j]
                    if domains[i] == 2 and domains[j] == 2: vi, vj = 1 - oi, 1 - oj
                    elif oi != oj and oi < domains[j] and oj < domains[i]: vi, vj = oj, oi
                    else: continue
                    _, dc1, dv1, _ = eval_var(i, [vi], False); dc1v, dv1v = dc1[vi], dv1[vi]; apply_move(i, vi, dc1v, dv1v)
                    _, dc2, dv2, _ = eval_var(j, [vj], False)
                    if cur_viol + dv2[vj] <= 1e-9 and dc1v + dc2[vj] < -1e-9: apply_move(j, vj, dc2[vj], dv2[vj]); p_imp = True; check_best()
                    else: apply_move(i, oi, -dc1v, -dv1v)
            if has_graph and not le_meta and max_dom > 2:
                for si in rng.sample(range(n), min(n, 40)):
                    if domains[si] <= 2 or time.perf_counter() >= t_end: continue
                    c1 = x[si]; c2 = (c1 + rng.randrange(1, domains[si])) % domains[si]
                    comp, in_comp, ok, idx = [si], {si}, True, 0
                    while idx < len(comp) and ok:
                        u = comp[idx]; idx += 1; tc = c2 if x[u] == c1 else c1
                        nbrs = [v for v, _ in neq_adj[u]]
                        for g, _ in alldiff_adj[u]: nbrs.extend(v for v, _ in ad_items[g])
                        for v in nbrs:
                            if x[v] == tc and v not in in_comp:
                                if domains[v] <= c1 or domains[v] <= c2: ok = False; break
                                in_comp.add(v); comp.append(v)
                    if ok and len(comp) > 1:
                        dc_k = 0.0
                        for u in comp:
                            ox = x[u]; nx = c2 if ox == c1 else c1; dx = nx - ox
                            dc_k += (lin_cost[u][nx] - lin_cost[u][ox]) + mul_sum[u] * dx + sum(w * dx * ((c1 if x[v] == c2 else c2) - x[v]) for v, w in q_mul[u] if v in in_comp and u < v) + sum(w if x[v] == nx else -w for v, w in q_eq[u] if v not in in_comp and (x[v] == nx or x[v] == ox))
                        if dc_k < -1e-9:
                            for u in comp: tc = c2 if x[u] == c1 else c1; _, dca, dva, _ = eval_var(u, [tc], False); apply_move(u, tc, dca[tc], dva[tc])
                            p_imp = True; check_best()
            if not p_imp: break

    def run_tabu(max_steps, repair=False):
        nonlocal x,best_x,cur_cost,cur_viol,best_cost,best_viol,best_key,neq_w,neq_w_cnt,neq_cnt,le_w,le_lhs,ad_counts,ad_w,conf_cnt,mul_sum,eq_tbl
        from copy import deepcopy
        def snapshot():
            return deepcopy((x,best_x,cur_cost,cur_viol,best_cost,best_viol,best_key,neq_w,neq_w_cnt,neq_cnt,le_w,le_lhs,ad_counts,ad_w,conf_cnt,mul_sum,eq_tbl,tabu,step,stag,traj_key,traj_x,opt_pen,fs,ifs,rng.getstate()))
        def restore(buf):
            nonlocal x,best_x,cur_cost,cur_viol,best_cost,best_viol,best_key,neq_w,neq_w_cnt,neq_cnt,le_w,le_lhs,ad_counts,ad_w,conf_cnt,mul_sum,eq_tbl,tabu,step,stag,traj_key,traj_x,opt_pen,fs,ifs
            x,best_x,cur_cost,cur_viol,best_cost,best_viol,best_key,neq_w,neq_w_cnt,neq_cnt,le_w,le_lhs,ad_counts,ad_w,conf_cnt,mul_sum,eq_tbl,tabu,step,stag,traj_key,traj_x,opt_pen,fs,ifs,random_state=buf
            rng.setstate(random_state)
        saved=None
        left=None
        tabu = [[0] * d for d in domains]
        opt_pen, min_pen, traj_x, traj_key = max(1e-4, avg_span * 0.6), max(1e-5, avg_span * 0.03), x[:], (cur_viol, cur_cost)
        stag = fs = ifs = step = 0
        fast_qubo = (not repair) and (not has_c) and max_dom == 2 and not has_q_eq
        fast_neq = repair and best_viol > 0.0 and not le_meta and not ad_items and max_dom <= 32
        while (step & 31) != 0 or time.perf_counter() < t_end:
            step += 1
            if repair and best_viol > 1e-9 and stag and stag % 128 == 0 and stag < max_steps and cur_viol > 1e-9:
                if log.action is None:
                    active = [v-step for row in tabu for v in row if v>step]
                    log.choose([best_viol/n, cur_viol/n, (cur_viol-best_viol)/(1+best_viol),
                         log.moves/n, len(active)/n, sum(active)/(1+len(active)),
                         sum(c>0 for c in conf_cnt)/n, max(conf_cnt,default=0),
                         sum(neq_w)/(1+len(neq_w)),sum(v!=w for v,w in zip(x,best_x))/n,
                         len(neq_pairs)/(n*n),avg_span/(1+avg_span)],
                         (x,best_x,cur_cost,cur_viol,best_cost,best_viol,tabu,step,stag,rng.getstate(),
                          traj_key,traj_x,neq_w,neq_w_cnt,neq_cnt,le_w,le_lhs,ad_counts,ad_w,conf_cnt,
                          mul_sum,eq_tbl,elite,viol_pool,opt_pen,fs,ifs))
                    if log.h:
                        saved=snapshot()
                if log.release():
                    tabu = [[0]*d for d in domains]
            if repair:
                if cur_viol <= 1e-9 or stag >= max_steps: break
                if not ad_items and not le_meta:
                    ci = [i for i in range(n) if conf_cnt[i] > 0 and domains[i] > 1]
                else:
                    ci = [i for i in range(n) if domains[i] > 1 and (conf_cnt[i] > 0 or any(ad_counts[g][x[i]] > m for g, m in alldiff_adj[i]) or any(le_lhs[c] > le_meta[c][0] for c, _ in le_adj[i]))]
                scan = rng.sample(ci, 150) if len(ci) > 150 else ci
                if not scan: break
            else:
                if stag >= max_steps or step >= max_steps * 4: break
                scan = range(n) if n <= 350 else rng.sample(range(n), 200)
            nt_k = tb_k = nt_m = tb_m = None
            nt_c = tb_c = 0
            if fast_qubo:
                for i in scan:
                    if domains[i] <= 1: continue
                    ov = x[i]; nv = 1 - ov; row = lin_cost[i]
                    dc_v = (row[nv] - row[ov]) + mul_sum[i] * (1 - 2 * ov)
                    nc = cur_cost + dc_v
                    if tabu[i][nv] <= step or nc < best_cost - 1e-9 or nc < traj_key[1] - 1e-9:
                        if nt_k is None or dc_v < nt_k: nt_k, nt_m, nt_c = dc_v, (i, nv, dc_v, 0.0), 1
                        elif dc_v == nt_k:
                            nt_c += 1
                            if rng.random() * nt_c < 1.0: nt_m = (i, nv, dc_v, 0.0)
                    else:
                        if tb_k is None or dc_v < tb_k: tb_k, tb_m, tb_c = dc_v, (i, nv, dc_v, 0.0), 1
                        elif dc_v == tb_k:
                            tb_c += 1
                            if rng.random() * tb_c < 1.0: tb_m = (i, nv, dc_v, 0.0)
            elif fast_neq:
                for i in scan:
                    dom, ov, nc, nwc = domains[i], x[i], neq_cnt[i], neq_w_cnt[i]
                    no, nwo, ti = nc[ov], nwc[ov], tabu[i]
                    for v in cands_tbl[dom][ov]:
                        dv_v, dw_v = nc[v] - no, nwc[v] - nwo
                        nv = cur_viol + dv_v
                        if ti[v] <= step or nv < best_viol - 1e-9 or nv < traj_key[0] - 1e-9:
                            if nt_k is None or dw_v < nt_k[0] or (dw_v == nt_k[0] and dv_v < nt_k[1]):
                                nt_k, nt_m, nt_c = (dw_v, dv_v), (i, v), 1
                            elif dw_v == nt_k[0] and dv_v == nt_k[1]:
                                nt_c += 1
                                if rng.random() * nt_c < 1.0: nt_m = (i, v)
                        else:
                            if tb_k is None or dw_v < tb_k[0] or (dw_v == tb_k[0] and dv_v < tb_k[1]):
                                tb_k, tb_m, tb_c = (dw_v, dv_v), (i, v), 1
                            elif dw_v == tb_k[0] and dv_v == tb_k[1]:
                                tb_c += 1
                                if rng.random() * tb_c < 1.0: tb_m = (i, v)
            else:
                for i in scan:
                    if domains[i] <= 1: continue
                    cands, dc, dv, dw = eval_var(i, None, repair)
                    ti = tabu[i]
                    for v in cands:
                        nv, nc = cur_viol + dv[v], cur_cost + dc[v]
                        asp = (nv < best_viol - 1e-9 or nv < traj_key[0] - 1e-9) if repair else ((nv <= 1e-9 and nc < best_cost - 1e-9) or (not has_c and nc < traj_key[1] - 1e-9))
                        k = ((dw[v], dv[v]) if best_viol > 0.0 else (dw[v], dv[v], dc[v])) if repair else (dc[v] + opt_pen * dv[v])
                        if ti[v] <= step or asp:
                            if nt_k is None or k < nt_k: nt_k, nt_m, nt_c = k, (i, v, dc[v], dv[v]), 1
                            elif k == nt_k:
                                nt_c += 1
                                if rng.random() * nt_c < 1.0: nt_m = (i, v, dc[v], dv[v])
                        else:
                            if tb_k is None or k < tb_k: tb_k, tb_m, tb_c = k, (i, v, dc[v], dv[v]), 1
                            elif k == tb_k:
                                tb_c += 1
                                if rng.random() * tb_c < 1.0: tb_m = (i, v, dc[v], dv[v])
            if fast_neq:
                cm = nt_m if nt_m is not None else tb_m
                if cm is None: break
                bi, bv = cm
                bdv = (nt_k if nt_m is not None else tb_k)[1]
                _, dc_a, _, _ = eval_var(bi, [bv], False)
                bdc = dc_a[bv]
            else:
                chosen = nt_m if nt_m is not None else tb_m
                if chosen is None: break
                bi, bv, bdc, bdv = chosen
            log.moves += 1
            ov = x[bi]; apply_move(bi, bv, bdc, bdv)
            tabu[bi][ov] = step + (max(3, int(0.6 * min(cur_viol, 50))) + rng.randint(1, 9) if repair else max(4, n // 15) + rng.randint(3, 10))
            if cur_viol < traj_key[0] - 1e-9: traj_x, traj_key, stag = x[:], (cur_viol, cur_cost), 0
            elif cur_viol <= traj_key[0] + 1e-9 and cur_cost < traj_key[1] - 1e-9:
                traj_x, traj_key = x[:], (cur_viol, cur_cost)
                stag = stag + 1 if (repair and best_viol > 0.0) else 0
            else: stag += 1
            if cur_viol <= 1e-9:
                check_best(); fs += 1; ifs = 0
                if has_c and not repair and fs >= 4: opt_pen, fs = max(min_pen, opt_pen * 0.8), 0
            else:
                if repair and cur_viol < best_viol - 1e-9: check_best()
                ifs += 1; fs = 0
                if not repair and ifs >= 4: opt_pen, ifs = min(max_pen, opt_pen * 1.4), 0
                if repair and stag > 0 and stag % 40 == 0:
                    for e, (u, v) in enumerate(neq_pairs):
                        if x[u] == x[v]:
                            neq_w[e] += 0.5; val = x[u]
                            if neq_w_cnt[u] is not None and val < domains[u]: neq_w_cnt[u][val] += 0.5
                            if neq_w_cnt[v] is not None and val < domains[v]: neq_w_cnt[v][val] += 0.5
                    for c, (r, _) in enumerate(le_meta):
                        if le_lhs[c] > r: le_w[c] += 0.5
                    for g, cnt in enumerate(ad_counts):
                        if any(cv > 1 for cv in cnt): ad_w[g] += 0.5
                    if neq_w and max(neq_w) > 5.0:
                        for e in range(len(neq_w)): neq_w[e] = 0.5 * (neq_w[e] + 1.0)
                        for i in range(n):
                            nwc = neq_w_cnt[i]
                            if nwc is not None:
                                nwc[:] = [0.0] * len(nwc)
                                for j, e in neq_adj[i]:
                                    vj = x[j]
                                    if vj < len(nwc): nwc[vj] += neq_w[e]
            log.limit(best_x)
            if log.collecting:
                log.note(best_viol,cur_viol,stag,conf_cnt,bi)
                if log.h and len(log.path)==log.h:
                    if log.side==0:
                        left=snapshot()
                        log.switch()
                        restore(saved)
                        step-=1
                        log.action=1
                    else:
                        if log.select()==0:
                            restore(left)
                        log.collecting=False
        if repair:
            for arr in (neq_w, le_w, ad_w): arr[:] = [1.0] * len(arr)
            if cur_viol > traj_key[0] + 1e-9: x[:] = traj_x; sync_state()
            else:
                for i in range(n):
                    if neq_w_cnt[i] is not None: neq_w_cnt[i][:] = [float(c) for c in neq_cnt[i]]
        else: x[:] = traj_x; sync_state()

    restarts = 0
    while time.perf_counter() < t_end:
        if restarts == 0:
            if not has_c or best_viol == 0.0: x = [0] * n
            else: greedy_init(False)
        elif best_viol > 0.0:
            if can_gpx and len(viol_pool) >= 2 and restarts % 2 == 1:
                _, p1, _ = viol_pool[0] if rng.random() < 0.7 else rng.choice(viol_pool)
                _, p2, _ = rng.choice(viol_pool[1:])
                x = gpx(p1, p2)
            elif restarts % 4 == 0: greedy_init(True)
            else:
                x = (best_x if (not viol_pool or rng.random() < 0.65) else rng.choice(viol_pool)[1])[:]; sync_state()
                ci = [i for i in range(n) if domains[i] > 1 and (conf_cnt[i] > 0 or any(ad_counts[g][x[i]] > m for g, m in alldiff_adj[i]) or any(le_lhs[c] > le_meta[c][0] for c, _ in le_adj[i]))]
                pool = set(ci)
                for i in ci[:12]:
                    for j, _ in neq_adj[i][:4]:
                        if domains[j] > 1: pool.add(j)
                cand_p = list(pool) if pool else [i for i in range(n) if domains[i] > 1]
                k = min(len(cand_p), max(3, min(n // 8, len(ci) + 4)))
                for idx in rng.sample(cand_p, k): x[idx] = (x[idx] + rng.randrange(1, domains[idx])) % domains[idx]
        else:
            if restarts % 6 == 0: greedy_init(True)
            elif len(elite) >= 2 and restarts % 3 == 0:
                i1 = 0 if rng.random() < 0.6 else rng.randrange(len(elite))
                i2 = (i1 + rng.randrange(1, len(elite))) % len(elite)
                e1, e2 = elite[i1][1], elite[i2][1]
                if can_gpx: x = gpx(e1, e2)
                else:
                    x = e1[:]; sync_state(); diff = [i for i in range(n) if x[i] != e2[i]]
                    d0 = len(diff); lo_d, hi_d = max(1, d0 // 4), max(2, d0 - max(1, d0 // 4)); best_p = best_pk = None
                    while len(diff) > 1 and time.perf_counter() < t_end:
                        bi, bsc, bdc, bdv = None, None, 0.0, 0.0
                        for i in (rng.sample(diff, 48) if len(diff) > 48 else diff):
                            _, dc, dv, _ = eval_var(i, [e2[i]], False); sc = dc[e2[i]] + penalty * dv[e2[i]]
                            if bsc is None or sc < bsc: bi, bsc, bdc, bdv = i, sc, dc[e2[i]], dv[e2[i]]
                        if bi is None: break
                        apply_move(bi, e2[bi], bdc, bdv); diff.remove(bi)
                        if cur_viol <= 1e-9: check_best()
                        if lo_d <= len(diff) <= hi_d and (best_pk is None or (cur_viol, cur_cost) < best_pk):
                            best_pk, best_p = (cur_viol, cur_cost), x[:]
                    if best_p is not None: x[:] = best_p
            else:
                x = (best_x if (not elite or rng.random() < 0.65) else rng.choice(elite)[1])[:]
                lo, hi = (max(2, n // 25), max(4, n // 10)) if has_graph else (max(2, n // 20), max(4, n // 5))
                for idx in rng.sample(range(n), min(n, rng.randint(lo, hi))):
                    if domains[idx] > 1: x[idx] = (x[idx] + rng.randrange(1, domains[idx])) % domains[idx]
        restarts += 1; sync_state(); check_best()
        if cur_viol > 1e-9:
            run_tabu(max(1600, 25 * n) if best_viol > 0.0 else max(160, 4 * n), True)
            if cur_viol > 1e-9:
                add_viol(cur_viol, x)
                if best_viol > 0.0 and cur_viol <= best_viol + 1e-9 and time.perf_counter() < t_end: greedy_polish()
                continue
        if time.perf_counter() < t_end: greedy_polish()
        if cur_viol <= 1e-9: add_elite(cur_cost, x)
        prev_c = cur_cost
        if time.perf_counter() < t_end: run_tabu(max(350, min(800, 3 * n)), False)
        if cur_cost < prev_c - 1e-9 and time.perf_counter() < t_end: greedy_polish()
        if cur_viol <= 1e-9: add_elite(cur_cost, x)
    return best_x
