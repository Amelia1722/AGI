from pathlib import Path
from hashlib import sha256


def build() -> None:
    source = Path("parent.py").read_bytes()
    assert (
        sha256(source).hexdigest()
        == "cb228198ccf91fb2620e4b9460b59a3c32ce8c1f46e23ffb30668cebe8e3fe63"
    )
    s = source.decode("utf-8-sig")
    anchor = "            ov = x[bi]; apply_move(bi, bv, bdc, bdv)"
    start = "            tabu[bi][ov] = step + "
    assert s.count(anchor) == s.count(start) == 1
    s = s.replace("seed: int) -> list[int]:", "seed: int, control) -> list[int]:")
    s = s.replace(
        anchor,
        """            if control.count % control.size == 0:
                control.observe(best_x, best_cost, best_viol, cur_cost, cur_viol, stag, repair, n,
                                (x,tabu,step,rng.getstate(),traj_key,neq_w,le_w,ad_w,elite,viol_pool) if control.capture else None)
            control.count += 1
"""
        + anchor,
    )
    i = s.index(start) + len(start)
    j = s.index("\n", i)
    s = s[:i] + "control.duration(" + s[i:j].rstrip() + ")" + s[j:]
    Path("instrumented.py").write_text(s, encoding="utf-8")


if __name__ == "__main__":
    build()
