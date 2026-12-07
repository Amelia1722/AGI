"""Safe Minimal Directory Reorganization Helper for Step 2 (`reorganize_step2.py`).

Creates `core/`, `envs/`, `audit/`, `legacy/` per `MASTER_TECHNICAL_BLUEPRINT.md`
and moves superseded pre-Step-1 scripts (`neuro_aif_general_core.py`, `clio_*.py`)
into `legacy/` WITHOUT touching any frozen Stage 1-3 baselines or active Step 1/2
files. Defaults to `--dry-run`; pass `--apply` to execute moves.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

LEGACY_CANDIDATES = (
    "neuro_aif_general_core.py",
    "clio_a1c_fixed.py",
    "clio_a1d.py",
    "clio_a2_cib.py",
    "clio_a3_mtca_sleep.py",
)

REQUIRED_DIRS = ("core", "envs", "audit", "legacy")


def main() -> None:
    ap = argparse.ArgumentParser(description="Safely reorganize AGI workspace for Step 2.")
    ap.add_argument("--apply", action="store_true", help="Actually create dirs and move legacy files.")
    args = ap.parse_args()

    root = Path.cwd()
    print(f"Workspace root: {root} (mode={'APPLY' if args.apply else 'DRY-RUN'})")

    for d in REQUIRED_DIRS:
        p = root / d
        if not p.exists():
            print(f"  [MKDIR] {p}")
            if args.apply:
                p.mkdir(parents=True, exist_ok=True)
        else:
            print(f"  [OK]    {p}")

    for fname in LEGACY_CANDIDATES:
        src = root / fname
        dst = root / "legacy" / fname
        if src.exists():
            print(f"  [MOVE]  {src.name} -> legacy/{src.name}")
            if args.apply:
                shutil.move(str(src), str(dst))
        elif dst.exists():
            print(f"  [DONE]  legacy/{src.name}")


if __name__ == "__main__":
    main()