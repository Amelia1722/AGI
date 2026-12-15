from __future__ import annotations
import ast
from dataclasses import dataclass
from source import base
from interface import once


@dataclass(frozen=True)
class Rule:
    context: bool = False
    delay: bool = False
    width: int = 8
    peak: bool = False
    decay: float = 0.91


ROOTS = {"recency": Rule(), "context": Rule(context=True), "delay": Rule(delay=True)}


def compact(code: str) -> str:
    """Join short adjacent assignments only if the resulting syntax tree is identical."""
    tree = ast.parse(code)
    lines = code.splitlines()
    eligible = {
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, (ast.Assign, ast.AugAssign))
        and n.lineno == n.end_lineno
        and lines[n.lineno - 1][: n.col_offset].isspace()
    }
    left = len(lines) - 550
    for i in range(len(lines) - 1, 0, -1):
        if left <= 0:
            break
        a, b = lines[i - 1], lines[i]
        if (
            i in eligible
            and i + 1 in eligible
            and len(a) + len(b) < 125
            and a[: len(a) - len(a.lstrip())] == b[: len(b) - len(b.lstrip())]
        ):
            lines[i - 1] = a + "; " + b.lstrip()
            lines.pop(i)
            left -= 1
    result = "\n".join(lines) + "\n"
    if len(lines) > 550 or ast.dump(tree) != ast.dump(ast.parse(result)):
        raise ValueError("format")
    return result


def build(parent: str, rule: Rule, disabled: bool = False, trace: bool = False) -> str:
    c = base(parent)
    init = """    bank = [[[0.0, 1.0] for _ in range(2)] for _ in range(4)]
    log = [0]*6
    def run_tabu("""
    c = once(c, "    def run_tabu(", init)
    c = once(
        c,
        "        credit, uses = [0.0,0.0], [1,1]",
        "        mode, prev, prior = 0, None, None",
    )
    c = once(
        c,
        """            if repair:
                credit[mode] -= bdv
                uses[mode] += 1
""",
        "",
    )
    key = "int(stag >= width) + 2*int(cur_viol > traj_key[0])" if rule.context else "0"
    reward = (
        "(start_best-traj_key[0])/(1+start_best)"
        if rule.peak
        else "(start_v-cur_viol)/(1+start_v)"
    )
    delayed = (
        """
                        if prior is not None:
                            prior[0] += 0.5 * gain
                            prior[1] += 0.5"""
        if rule.delay
        else ""
    )
    record = (
        """
                        log[0] += 1
                        log[1+mode] += 1
                        log[3] += int(gain>0)
                        log[4] += int(gain<0)
                        log[5] += int(group>0)
                        if len(log)<36: log.extend([group,mode,int(start_v*100),int(cur_viol*100),int(traj_key[0]*100),stag])"""
        if trace
        else ""
    )
    select = "max(range(2), key=lambda j: (0.0 if disabled else cells[j][0]/cells[j][1]) + 0.25/(cells[j][1]**0.5))"
    body = f"""            if repair:
                width, disabled = {rule.width}, {disabled}
                if (step-1) % width == 0:
                    if prev is not None:
                        gain = {reward}
                        prev[0] += gain
                        prev[1] += 1{delayed}{record}
                    group = {key}
                    cells = bank[group]
                    for pair in cells:
                        pair[0] *= {rule.decay}
                        pair[1] = 1 + (pair[1]-1)*{rule.decay}
                    mode = {select}
                    prior, prev = prev, cells[mode]
                    start_v, start_best = cur_viol, traj_key[0]"""
    c = once(
        c,
        "            mode = max(range(2),key=lambda j: credit[j]/uses[j]+(step**0.5)/uses[j]) if repair else 0",
        body,
    )
    if trace:
        c = once(c, "    return best_x", '    raise ValueError("TRACE=" + str(log))')
    return compact(c)
