from pathlib import Path

s = Path("template.py").read_text(encoding="utf-8")
variables = "x,best_x,cur_cost,cur_viol,best_cost,best_viol,best_key,neq_w,neq_w_cnt,neq_cnt,le_w,le_lhs,ad_counts,ad_w,conf_cnt,mul_sum,eq_tbl"
local = "tabu,step,stag,traj_key,traj_x,opt_pen,fs,ifs"
all_names = variables + "," + local
s = s.replace(
    "        tabu = [[0] * d for d in domains]",
    f"""        nonlocal {variables}
        from copy import deepcopy
        def snapshot():
            return deepcopy(({all_names},rng.getstate()))
        def restore(buf):
            nonlocal {all_names}
            {all_names},random_state=buf
            rng.setstate(random_state)
        saved=None
        left=None
        tabu = [[0] * d for d in domains]""",
    1,
)
s = s.replace(
    "                if log.release():",
    """                    if log.h:
                        saved=snapshot()
                if log.release():""",
)
s = s.replace(
    "            log.limit(best_x)",
    """            log.limit(best_x)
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
                        log.collecting=False""",
)
assert s.count("log.note") == 1
Path("engine.py").write_bytes(s.encode())
