from pathlib import Path
import ast, hashlib

source = Path("parent.py").read_bytes()
assert (
    hashlib.sha256(source).hexdigest()
    == "cb228198ccf91fb2620e4b9460b59a3c32ce8c1f46e23ffb30668cebe8e3fe63"
)
s = source.decode().replace("\r\n", "\n")


def edit(before: str, after: str) -> None:
    global s
    assert s.count(before) == 1, before
    s = s.replace(before, after)


edit("seed: int) -> list[int]:", "seed: int, tracker) -> list[int]:")
mark = "    def sync_state():"
edit(
    mark,
    """                if tv <= 1e-9:
                    tracker.record(best_x, time.perf_counter())
"""
    + mark,
)
edit(
    "    elite, viol_pool = [], []",
    """    elite, viol_pool = [], []
    if best_viol <= 1e-9:
        tracker.record(best_x, time.perf_counter())""",
)
edit(
    "            step += 1",
    """            step += 1
            if repair and best_viol > 1e-9 and stag and stag % 128 == 0:
                for operation in tracker.program:
                    tracker.events.append((step, stag, operation, best_viol))
                    if operation == "restart":
                        max_steps = stag
                    elif operation == "revert":
                        x[:] = best_x
                        sync_state()
                    elif operation == "release":
                        tabu = [[0] * d for d in domains]
                    elif operation == "scatter":
                        for j in rng.sample(range(n), max(1, n//16)):
                            x[j] = rng.randrange(domains[j])
                        sync_state()
                    if operation in ("scatter","revert"):
                        for u, row in enumerate(neq_w_cnt):
                            if row is not None:
                                row[:] = [0.0]*len(row)
                                for j, e in neq_adj[u]:
                                    if x[j] < len(row): row[x[j]] += neq_w[e]
                        check_best()
                        if best_viol <= 1e-9: break""",
)
edit(
    "            ov = x[bi]; apply_move(bi, bv, bdc, bdv)",
    """            tracker.moves += 1
            ov = x[bi]; apply_move(bi, bv, bdc, bdv)""",
)
edit(
    "            if cur_viol < traj_key[0] - 1e-9: traj_x",
    """            if repair and best_viol > 1e-9:
                if "brief" in tracker.program:
                    tabu[bi][ov] = step + max(1, (tabu[bi][ov] - step) // 2)
                if "long" in tracker.program:
                    tabu[bi][ov] = step + 2 * (tabu[bi][ov] - step)
            if cur_viol < traj_key[0] - 1e-9: traj_x""",
)
edit(
    "stag % 40 == 0",
    "stag % (8 if best_viol > 1e-9 and 'refresh' in tracker.program else 40) == 0",
)
Path("engine.py").write_bytes(s.encode())
p = Path("D:/AI/AGI/r3e_multigen/r3e_hard_arena.py").read_text(encoding="utf-8-sig")
fn = next(
    n
    for n in ast.parse(p).body
    if isinstance(n, ast.FunctionDef) and n.name == "_gen_hard_f2_coloring"
)
Path("fixture.py").write_bytes(
    (
        "from typing import Any\nimport random\nfrom r3d_arena import verify_and_score\n"
        + ast.unparse(fn)
        + "\n"
    ).encode()
)
