"""Safe serialization for ULLA: safetensors + JSON + SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

SCHEMA_VERSION = "ulla-ckpt-v1"
WEIGHTS_FILENAME = "weights.safetensors"
METADATA_FILENAME = "metadata.json"


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    """Compute hex SHA-256 digest of a file using streaming chunks."""
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def save_ulla_checkpoint(
    checkpoint_dir: Union[str, Path],
    tensors: Dict[str, torch.Tensor],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save tensors to safetensors and metadata + SHA-256 digest to JSON."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = out_dir / WEIGHTS_FILENAME
    meta_path = out_dir / METADATA_FILENAME

    # Clone to contiguous CPU tensors to avoid shared-storage issues in safetensors
    clean_tensors: Dict[str, torch.Tensor] = {}
    for key in sorted(tensors.keys()):
        t = tensors[key]
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for key '{key}', got {type(t).__name__}.")
        clean_tensors[key] = t.detach().cpu().contiguous().clone()

    save_file(clean_tensors, str(weights_path))
    sha256_hex = compute_file_sha256(weights_path)

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "weights_file": WEIGHTS_FILENAME,
        "weights_sha256": sha256_hex,
        "tensor_keys": sorted(clean_tensors.keys()),
        "metadata": metadata or {},
    }
    meta_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def _resolve_weights_path(ckpt_dir: Path, weights_file: Any) -> Path:
    """Resolve weights_file inside ckpt_dir while preventing path traversal."""
    if not isinstance(weights_file, str) or not weights_file.strip():
        raise ValueError("Invalid weights_file in checkpoint metadata.")
    rel = Path(weights_file)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Path traversal detected in weights_file: {weights_file!r}")
    base_resolved = ckpt_dir.resolve()
    target_resolved = (ckpt_dir / rel).resolve()
    if base_resolved != target_resolved and base_resolved not in target_resolved.parents:
        raise ValueError(f"weights_file escapes checkpoint directory: {weights_file!r}")
    return target_resolved


def verify_checkpoint_integrity(checkpoint_dir: Union[str, Path]) -> bool:
    """Verify that weights.safetensors matches the SHA-256 recorded in metadata.json."""
    ckpt_dir = Path(checkpoint_dir)
    meta_path = ckpt_dir / METADATA_FILENAME
    if not meta_path.is_file():
        return False
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    weights_file = payload.get("weights_file", WEIGHTS_FILENAME)
    expected_sha = payload.get("weights_sha256")
    try:
        weights_path = _resolve_weights_path(ckpt_dir, weights_file)
    except ValueError:
        return False
    if not expected_sha or not weights_path.is_file():
        return False
    actual_sha = compute_file_sha256(weights_path)
    return actual_sha == expected_sha


def load_ulla_checkpoint(
    checkpoint_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    verify_hash: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load safetensors weights and JSON metadata with SHA-256 integrity verification."""
    ckpt_dir = Path(checkpoint_dir)
    meta_path = ckpt_dir / METADATA_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    weights_file = payload.get("weights_file", WEIGHTS_FILENAME)
    expected_sha = payload.get("weights_sha256")
    weights_path = _resolve_weights_path(ckpt_dir, weights_file)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint weights: {weights_path}")

    if verify_hash:
        actual_sha = compute_file_sha256(weights_path)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {weights_path}: expected {expected_sha}, got {actual_sha}"
            )

    device_str = str(device)
    tensors = load_file(str(weights_path), device=device_str)
    return tensors, payload.get("metadata", {})


def save_module_checkpoint(
    checkpoint_dir: Union[str, Path],
    module: nn.Module,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save an nn.Module state_dict using safetensors + JSON + SHA-256."""
    tensors = {k: v for k, v in module.state_dict().items() if isinstance(v, torch.Tensor)}
    return save_ulla_checkpoint(checkpoint_dir, tensors, metadata=metadata)


def load_module_checkpoint(
    checkpoint_dir: Union[str, Path],
    module: nn.Module,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
    verify_hash: bool = True,
) -> Dict[str, Any]:
    """Load safetensors weights into an nn.Module after verifying SHA-256."""
    tensors, meta = load_ulla_checkpoint(checkpoint_dir, device=device, verify_hash=verify_hash)
    module.load_state_dict(tensors, strict=strict)
    return meta
