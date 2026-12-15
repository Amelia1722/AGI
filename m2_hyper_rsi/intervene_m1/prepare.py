from pathlib import Path
import hashlib

p = Path("parent.py")
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "cb228198ccf91fb2620e4b9460b59a3c32ce8c1f46e23ffb30668cebe8e3fe63"
)
s = p.read_text(encoding="utf-8")


def insert(before: str, after: str) -> None:
    global s
    assert s.count(before) == 1
    s = s.replace(before, after)


insert("seed: int) -> list[int]:", "seed: int, log) -> list[int]:")
insert(
    "    elite, viol_pool = [], []",
    """    elite, viol_pool = [], []
    log.start(best_x,best_viol)""",
)
insert(
    "    def sync_state():",
    """                log.best(best_x,best_viol)
    def sync_state():""",
)
insert(
    "            step += 1",
    """            step += 1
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
                if log.release():
                    tabu = [[0]*d for d in domains]""",
)
insert(
    "            ov = x[bi]; apply_move(bi, bv, bdc, bdv)",
    """            log.moves += 1
            ov = x[bi]; apply_move(bi, bv, bdc, bdv)""",
)
insert(
    "        if repair:\n            for arr",
    """            log.limit(best_x)
        if repair:
            for arr""",
)
Path("engine.py").write_bytes(s.encode())
