from collections.abc import Iterable
from typing import TypedDict
import json
import sys
from pathlib import Path

sys.path.insert(0, "D:/AI/AGI/m2_hyper_rsi/graph_v2")
from arena import save, digest
from promotion import opportunity

root = Path("D:/AI/AGI")


class Column(TypedDict):
    path: str
    sha: str
    scores: list[float]


def source(root: Path) -> list[Column]:
    base = root / "sandbox_outputs"
    h = json.loads(
        (base / "r3h_causal/stage_r3h2_step1_train8_seed0.json").read_bytes()
    )
    classic = h["summary_5arm_comparison"]["v_classical_v2"]
    cols: list[Column] = []

    def append(name: str, values: Iterable[float]) -> None:
        cols.append(
            dict(path=name, sha=digest((root / name).read_bytes()), scores=list(values))
        )

    for x in h["arm_a_flat_best_of_3"]["trials"] + h["arm_b_neuro_rsi"]["steps"]:
        if x["eval"]["ok"]:
            rows = x["eval"]["per_world"]
            assert [r["world_id"] for r in rows] == list(classic["per_world"])
            append(x["saved_candidate_file"], [r["mean_score"] for r in rows])
    for phase in ("3", "4b"):
        ck = json.loads(
            (
                base / f"m2_hyper_rsi/stage_m2_{phase}_live_domain_c_ckpt.json"
            ).read_bytes()
        )
        for key, v in ck.items():
            if key.startswith("arm_"):
                for row in v["steps"]:
                    name = f"sandbox_outputs/m2_hyper_rsi/proto_m2_{phase}/agent_{v['arm']}_cand_step{row['step']}.py"
                    append(name, [row["cand_per_env"][f"E{i + 1}"] for i in range(8)])
    append(ck["arm_m0"]["final_path"], ck["arm_m0"]["final_train_per_env"].values())
    append(classic["path"], classic["per_world"].values())
    return cols


if __name__ == "__main__":
    cols = source(root)
    bank = tuple(zip(*(x["scores"] for x in cols)))
    print(len(cols), opportunity(bank))
    for row in bank:
        print([round(x, 1) for x in row])
    save(Path(sys.argv[1]) / "causal.json", cols)
