"""Read-only M1 adapters. Only two explicit Train input paths plus the symbolic Train8 adapter."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import ast
import hashlib
import json
import sys
import time


def digest(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def checked(p: Path, expected: str) -> bytes:
    raw = p.read_bytes()
    if not digest(raw).startswith(expected):
        raise ValueError(f"asset changed: {p}")
    return raw


def save(p: Path, payload: object) -> None:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(sha256=digest(raw.encode()), payload=payload),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        "utf8",
    )
    tmp.replace(p)


def load(p: Path) -> Any:
    doc = json.loads(p.read_bytes())
    if (
        digest(
            json.dumps(
                doc["payload"], ensure_ascii=False, sort_keys=True, allow_nan=False
            ).encode()
        )
        != doc["sha256"]
    ):
        raise ValueError("payload checksum")
    return doc["payload"]


def mix_pool(root: Path) -> tuple[str, ...]:
    folder = root / "sandbox_outputs/r3e_multigen/retry1"
    old = checked(folder / "step2.py", "2bc3d286e809").decode().replace("\r\n", "\n")
    new = checked(folder / "v_rsi_r1.py", "cb228198ccf9").decode().replace("\r\n", "\n")

    def defs(code: str) -> dict[str, ast.FunctionDef]:
        return {
            f.name: f
            for f in ast.walk(ast.parse(code))
            if isinstance(f, ast.FunctionDef)
        }

    a, b = defs(old), defs(new)
    edits = [
        (a[k], b[k])
        for k in b
        if k in a and k != "solve" and ast.dump(a[k]) != ast.dump(b[k])
    ]
    if len(edits) != 4 or any(ast.dump(x.args) != ast.dump(y.args) for x, y in edits):
        raise ValueError("incompatible signatures")
    codes = []
    for i in range(1 << len(edits)):
        lines = new.splitlines(True)
        for j, (x, y) in reversed(list(enumerate(edits))):
            if not i & (1 << j):
                lines[y.lineno - 1 : y.end_lineno] = old.splitlines(True)[
                    x.lineno - 1 : x.end_lineno
                ]
        codes.append("".join(lines))
    if len(set(codes)) != 16 or codes[-1] != new:
        raise ValueError("pool")
    return tuple(codes)


class Arena:
    def __init__(self, root: Path, domain: str) -> None:
        self.domain = domain
        self.tasks: list[dict[str, Any]]
        self.pool: tuple[str, ...]
        if domain == "symbolic":
            folder = root / "sandbox_outputs/r3i_symbolic"
            self.pool = tuple(
                checked(folder / f, h).decode("utf8") for f, h in SYMBOLIC
            )
            self.tasks = json.loads(
                checked(
                    root / "r3i_symbolic/data/train8_sym_worlds.json", "fe6dde4ecb9b"
                )
            )["worlds"]
            sys.path.insert(0, str(root / "r3i_symbolic"))
        else:
            path, h = {
                "source": ("r3e_multigen/data/train4_hard.json", "6419151d5b0d"),
                "azr": ("r3f_azr/data/azr_curriculum4_r1.json", "923e1c6b0428"),
            }[domain]
            self.pool = mix_pool(root)
            self.tasks = json.loads(checked(root / path, h))["instances"]
            sys.path.insert(0, str(root / "r3e_multigen"))

    def run(self, t: int, i: int, seed: int) -> dict[str, Any]:
        start = time.monotonic()
        code = self.pool[i]
        if self.domain == "symbolic":
            from r3i_proto_i2_train8 import evaluate_train8_world_with_trace

            r = evaluate_train8_world_with_trace(
                code, self.tasks[t], seed=seed, time_budget_sec=5.0
            )
        else:
            from r3e_evolve_retry1 import _eval_r3e_instance

            r = _eval_r3e_instance(
                code,
                self.tasks[t],
                seed=seed,
                time_budget_sec=5.0,
                hard_timeout_sec=9.5,
            )
        if not r["ok"]:
            raise RuntimeError(str(r)[:500])
        j = r["judge"]
        return dict(
            task=t,
            idx=i,
            seed=seed,
            score=float(j["score"]),
            feasible=j.get("feasible"),
            violations=j.get("violations"),
            elapsed=time.monotonic() - start,
            wall_ms=r["wall_ms"],
            code_hash=digest(code.encode()),
        )


SYMBOLIC = (
    ("proto_i2/rsi_cand_step1.py", "d961a55fc45e"),
    ("proto_i1_mini/rsi_cand_step3.py", "09d01f4cff15"),
    ("proto_i1_mini/rsi_cand_step1.py", "7c23f07ca7a4"),
    ("proto_i2/rsi_cand_step3.py", "09f700380f43"),
    ("proto_i1_mini/rsi_cand_step2.py", "6b645013c96e"),
    ("proto_i2/rsi_cand_step2.py", "ba75c124da2c"),
    ("proto_i2/v_rsi_r1_parent.py", "7ee9fc81fb7b"),
)
