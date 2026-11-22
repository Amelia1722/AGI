"""NEURO-AIF Step 5.5 — Verify-Before-Deserialize Zero-Pickle Safe Checkpointing (`core/safe_checkpoint.py`).

Addresses code audit finding C4 without modifying frozen `core/checkpoint.py`:
- File format (`neuro_aif_v2`):
    1. UTF-8 JSON header line terminated by `\n`:
       `{"format":"neuro_aif_v2","version":2,"sha256":"<64-hex>","state_len":<int>,"weights_len":<int>}\n`
    2. Raw payload bytes = `state_json_bytes` (`state_len`) + `weights_npz_bytes` (`weights_len`).
- Security & Compatibility Guarantees:
    1. On load, SHA-256 is verified over the raw payload bytes **strictly BEFORE** any JSON or NumPy
       deserialization occurs. Any bit flip or truncation fails immediately.
    2. **ZERO `pickle` usage**: state is stored as pure UTF-8 JSON (immune to class-rename breakage) and
       tensor/array weights are stored in `.npz` loaded strictly with `allow_pickle=False`.
    3. Crash-safe atomic replacement (`tempfile.mkstemp` + `os.fsync` + `os.replace`).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SAFE_CKPT_FORMAT = "neuro_aif_v2"
SAFE_CKPT_VERSION = 2


def _atomic_replace_with_retry(src: str | Path, dst: str | Path, *, max_attempts: int = 6, base_delay_s: float = 0.02) -> None:
    """D4: Windows-safe `os.replace` with short exponential backoff against transient AV/indexer locks."""
    for attempt in range(int(max_attempts)):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= int(max_attempts):
                raise
            time.sleep(float(base_delay_s) * (2.0 ** attempt))


def save_safe_checkpoint(
    path: str | Path,
    state: dict[str, Any],
    weights: dict[str, np.ndarray] | None = None,
) -> str:
    """Atomically write a zero-pickle, SHA-256 verified checkpoint; returns 64-char hex digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    state_bytes = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    buf = io.BytesIO()
    arr_dict: dict[str, np.ndarray] = {}
    if weights:
        for k, v in weights.items():
            arr_dict[str(k)] = np.asarray(v)
    np.savez(buf, **arr_dict)
    weights_bytes = buf.getvalue()

    payload = state_bytes + weights_bytes
    digest = hashlib.sha256(payload).hexdigest()

    header = {
        "format": SAFE_CKPT_FORMAT,
        "version": SAFE_CKPT_VERSION,
        "sha256": digest,
        "state_len": len(state_bytes),
        "weights_len": len(weights_bytes),
    }
    header_bytes = (json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(prefix=".safe_ckpt_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header_bytes)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace_with_retry(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return digest


def load_safe_checkpoint(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray], str]:
    """Verify SHA-256 over raw payload BEFORE deserializing pure JSON state + `allow_pickle=False` weights."""
    raw = Path(path).read_bytes()
    nl_idx = raw.find(b"\n")
    if nl_idx <= 0:
        raise ValueError("Corrupt safe checkpoint: missing JSON header delimiter")

    try:
        header = json.loads(raw[:nl_idx].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt safe checkpoint header: {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError("Safe checkpoint header must be a JSON object")
    if header.get("format") != SAFE_CKPT_FORMAT or int(header.get("version", -1)) != SAFE_CKPT_VERSION:
        raise ValueError(f"Unsupported safe checkpoint format/version: {header.get('format')}/{header.get('version')}")

    expected_sha = str(header.get("sha256", ""))
    state_len = int(header.get("state_len", -1))
    weights_len = int(header.get("weights_len", -1))
    payload = raw[nl_idx + 1 :]

    if state_len < 0 or weights_len < 0 or len(payload) != state_len + weights_len:
        raise ValueError(
            f"Safe checkpoint length mismatch: expected {state_len + weights_len}, got {len(payload)}"
        )

    # STRICT VERIFY-BEFORE-DESERIALIZE: check cryptographic SHA-256 BEFORE touching JSON or NPZ!
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"Safe checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    state_obj = json.loads(payload[:state_len].decode("utf-8"))
    if not isinstance(state_obj, dict):
        raise ValueError("Safe checkpoint state payload must be a JSON object")

    weights_out: dict[str, np.ndarray] = {}
    if weights_len > 0:
        with np.load(io.BytesIO(payload[state_len:]), allow_pickle=False) as npz:
            for k in npz.files:
                weights_out[str(k)] = np.array(npz[k], copy=True)

    return state_obj, weights_out, actual_sha
