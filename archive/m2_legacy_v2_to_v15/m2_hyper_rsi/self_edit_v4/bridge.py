"""Train-only bridge. Generated programs never receive the judge or labels."""

from __future__ import annotations
import sys
import json
import hashlib
import time
from pathlib import Path
from typing import Any
from types import ModuleType

ROOT = Path("D:/AI/AGI")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def save(p: Path, obj: object) -> None:
    raw = json.dumps(obj, sort_keys=True, allow_nan=False)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"sha256": sha(raw.encode()), "payload": obj}, indent=2, allow_nan=False
        ),
        "utf8",
    )
    tmp.replace(p)


def load(p: Path) -> Any:
    j = json.loads(p.read_bytes())
    if (
        sha(json.dumps(j["payload"], sort_keys=True, allow_nan=False).encode())
        != j["sha256"]
    ):
        raise ValueError("checksum")
    return j["payload"]


def checked(name: str, h: str) -> str:
    data = (ROOT / name).read_bytes()
    if not sha(data).startswith(h):
        raise ValueError(name)
    return data.decode("utf8").replace("\r\n", "\n")


class Train:
    def __init__(self, d: str) -> None:
        self.d = d
        self.module: ModuleType
        if d == "sym":
            self.code = checked(
                "sandbox_outputs/r3i_symbolic/proto_i2/v_rsi_r1_parent.py",
                "7ee9fc81fb7b",
            )
            raw = checked("r3i_symbolic/data/train8_sym_worlds.json", "fe6dde4ecb9b")
            sys.path.insert(0, str(ROOT / "r3i_symbolic"))
            import r3i_proto_i2_train8 as sym

            self.module = sym
            self.fn = sym.evaluate_train8_world_with_trace
            self.name = "score_predictions_sym"
        elif d == "causal":
            self.code = checked(
                "sandbox_outputs/r3h_causal/proto_h1/v_rsi_h1.py", "5cc6afabfa6c"
            )
            raw = checked("r3h_causal/data/train8_multidim_worlds.json", "63a869066eb4")
            sys.path.insert(0, str(ROOT / "r3h_causal"))
            import r3h_sandbox_v2 as causal

            self.module = causal
            self.fn = causal.evaluate_agent_world_v2
            self.name = "score_predictions"
        else:
            raise ValueError(d)
        self.worlds = json.loads(raw)["worlds"]
        self.judge = getattr(self.module, self.name)

    def call(self, idx: int, seed: int, code: str) -> dict[str, Any]:
        observed = []

        def record(world: dict[str, Any], pred: Any) -> Any:
            verdict = self.judge(world, pred)
            observed.append(pred)
            return verdict

        # Single-threaded host observer delegates unchanged to the repository scorer.
        setattr(self.module, self.name, record)
        start = time.monotonic()
        try:
            r = self.fn(code, self.worlds[idx], seed=seed, time_budget_sec=5.0)
        finally:
            setattr(self.module, self.name, self.judge)
        if not r["ok"] or len(observed) != 1:
            raise RuntimeError(str(r)[:600])
        if r["judge"] != self.judge(self.worlds[idx], observed[0]):
            raise ValueError("judge mismatch")
        return dict(
            idx=idx,
            seed=seed,
            code=sha(code.encode()),
            pred=observed[0],
            score=r["judge"]["score"],
            elapsed=time.monotonic() - start,
        )


def collect(out: Path, d: str) -> None:
    if d == "causal" and not (out / "frozen.json").exists():
        raise ValueError("freeze first")
    t = Train(d)
    path = out / (d + ".json")
    rows = load(path) if path.exists() else []
    for i in range(8):
        if i < len(rows):
            if (
                rows[i]["code"] != sha(t.code.encode())
                or rows[i]["idx"] != i
                or rows[i]["seed"] != 307
            ):
                raise ValueError("resume")
            continue
        rows.append(t.call(i, 307, t.code))
        save(path, rows)
        print(d, i, rows[-1]["score"], flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2])
