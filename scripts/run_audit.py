"""NEURO-AIF / CLIO Audit Runner (`scripts/run_audit.py`) — thin wrapper delegating to `audit/run_all_audits.py`."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit.run_all_audits import (  # noqa: E402
    FAST_SUITES as SMOKE_SUITES,
    FROZEN_STEP1_5B_FILES,
    FULL_SUITES,
    check_frozen_git_diff,
    main,
)

__all__ = [
    "FROZEN_STEP1_5B_FILES",
    "SMOKE_SUITES",
    "FULL_SUITES",
    "check_frozen_git_diff",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
