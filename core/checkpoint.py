"""Atomic Checkpoint Persistence with Integrity Verification (`core/checkpoint.py`).

Provides crash-safe checkpoint saving (`tempfile` + `os.fsync` + `os.replace`)
and embedded SHA-256 integrity verification on load for long-horizon Step 2+ runs.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any


def save_checkpoint_atomic(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically write `payload` with embedded SHA-256 digest to `path`.

    Returns the 12-char SHA-256 hex digest of the serialized payload bytes.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.sha256(payload_bytes).hexdigest()[:12]
    envelope = pickle.dumps({"sha256_12": digest, "payload_bytes": payload_bytes}, protocol=pickle.HIGHEST_PROTOCOL)

    fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(envelope)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return digest


def load_checkpoint(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load checkpoint payload, verify embedded SHA-256 digest, and return `(payload, sha256_12)`."""
    raw = Path(path).read_bytes()
    envelope = pickle.loads(raw)
    if not isinstance(envelope, dict) or "sha256_12" not in envelope or "payload_bytes" not in envelope:
        raise ValueError("Invalid checkpoint envelope format")
    payload_bytes = envelope["payload_bytes"]
    actual_digest = hashlib.sha256(payload_bytes).hexdigest()[:12]
    expected_digest = str(envelope["sha256_12"])
    if actual_digest != expected_digest:
        raise ValueError(f"Checkpoint integrity mismatch: expected {expected_digest}, got {actual_digest}")
    payload = pickle.loads(payload_bytes)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict checkpoint payload, got {type(payload).__name__}")
    return payload, actual_digest