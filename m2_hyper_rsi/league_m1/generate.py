from pathlib import Path
import ast, hashlib

s = Path("D:/AI/AGI/r3e_multigen/r3e_hard_arena.py").read_text(encoding="utf-8-sig")
fns = [
    ast.unparse(n)
    for n in ast.parse(s).body
    if isinstance(n, ast.FunctionDef) and n.name.startswith("_gen_hard_f")
]
assert len(fns) == 4
Path("fixtures.py").write_bytes(
    (
        "from typing import Any\nimport random\nfrom r3d_arena import verify_and_score\n"
        + "\n".join(fns)
        + "\n"
    ).encode()
)
p = Path("parent.py")
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "cb228198ccf91fb2620e4b9460b59a3c32ce8c1f46e23ffb30668cebe8e3fe63"
)
s = p.read_text(encoding="utf-8")


def change(a: str, b: str) -> None:
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


change("seed: int) -> list[int]:", "seed: int, init=None, memory=False) -> list[int]:")
change(
    "    restarts = 0",
    """    restarts = 0
    persistence = [0] * n""",
)
change(
    "            if not has_c or best_viol == 0.0: x = [0] * n",
    """            if init is not None: x = init[:]
            elif not has_c or best_viol == 0.0: x = [0] * n""",
)
change(
    "            if cur_viol < traj_key[0] - 1e-9: traj_x",
    """            if memory:
                persistence[bi] += 1
                tabu[bi][ov] += min(14,persistence[bi]//3)
                if step % 128 == 0:
                    persistence[:] = [t//2 for t in persistence]
            if cur_viol < traj_key[0] - 1e-9: traj_x""",
)
change("stag % 40 == 0", "stag % (16 if memory else 40) == 0")
change(
    "            if repair:\n                if cur_viol",
    """            if memory and repair and stag and stag%128==0:
                tabu = [[0]*d for d in domains]
            if repair:
                if cur_viol""",
)
Path("variant.py").write_bytes(s.encode())
