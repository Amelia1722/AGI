from __future__ import annotations
import json
import hashlib
import subprocess
from pathlib import Path
from collect import OUT
from arena import load


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def main() -> None:
    r = load(OUT / "report.json")
    p = load(OUT / "protocol.json")
    picks = {
        (x["seed"], x["task"]): x["arm"] for x in load(OUT / "picks.json")["picks"]
    }
    base = {(x["seed"], x["task"]): x for x in load(OUT / "anchor.json")}
    other = {(x["seed"], x["task"], x["arm"]): x for x in load(OUT / "follow.json")}
    t = r["results"]["table"]
    for k in ["learned", "fixed", "archive", "uniform", "binary", "leave_task_out"]:
        print(k, [round(v, 3) for v in t[k]["task"]])
    for task in range(4):
        a = min(
            [k for k in picks if k[1] == task],
            key=lambda k: other[*k, picks[k]]["evidence"]["score"]
            - base[k]["evidence"]["score"],
        )
        print(a, picks[a], base[a]["evidence"], other[*a, picks[a]]["evidence"])
    for name in ["f1", "h2", "f3", "first"]:
        print(name)
        for i, line in enumerate(p["transfer"][name].splitlines(), 1):
            if any(
                token in line
                for token in ["k = ((", "tabu[bi][ov]", "escape =", "credit[mode]"]
            ):
                print(i, line.strip())
    for name in ["learned", "fixed", "archive", "binary"]:
        t[name]["two_run_seconds"] = sum(
            base[k]["elapsed"] + other[*k, v]["elapsed"]
            for k, v in zip(picks, t[name]["choices"], strict=True)
        )
    r["total_wall_sec"] = round(
        (OUT / "follow.json").stat().st_mtime - (OUT / "protocol.json").stat().st_mtime,
        2,
    )
    r["invariants"].update(
        ollama_empty=len(command("ollama", "ps").splitlines()) == 1,
        python_gpu_procs=sum(
            "python" in s.lower()
            for s in command(
                "nvidia-smi", "--query-compute-apps=process_name", "--format=csv"
            ).splitlines()
        ),
    )
    r["sha256"] = hashlib.sha256(
        json.dumps(r, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    dest = Path("outputs/M2-duel-summary.json")
    content = json.dumps(r, indent=2, allow_nan=False).encode()
    if dest.exists():
        assert dest.read_bytes() == content
    else:
        dest.write_bytes(content)
    print(
        hashlib.sha256(content).hexdigest()[:12],
        r["invariants"],
        r["total_wall_sec"],
        r["worker_seconds"],
        r["results"]["first"],
    )
    print(
        {
            k: round(v["two_run_seconds"], 2)
            for k, v in t.items()
            if "two_run_seconds" in v
        }
    )


if __name__ == "__main__":
    main()
