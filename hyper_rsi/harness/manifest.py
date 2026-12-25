"""SHA-256 tamper-detection manifest for hyper_rsi/harness/*.py (KC-5)."""

import hashlib
import json
from pathlib import Path
from typing import Any


class HarnessTamperedError(RuntimeError):
    """Raised when hyper_rsi/harness/*.py diverges from harness_manifest.sha256.json (KC-5)."""


_SCHEMA_VERSION = "hyper_rsi_harness_manifest_v1"
_RFC_REF = "specs/RFC_M2_TRUE_2ND_ORDER_META_RSI.md"


def _compute_manifest_digest(files_map: dict[str, str]) -> str:
    canonical = json.dumps(
        files_map,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_harness_manifest(
    repo_root: Path,
    harness_rel: str = "hyper_rsi/harness",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    harness_dir = (root / harness_rel).resolve()
    if not harness_dir.exists() or not harness_dir.is_dir():
        raise HarnessTamperedError(f"Harness directory not found: {harness_dir}")

    py_files = sorted(
        p
        for p in harness_dir.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    files_map: dict[str, str] = {}
    for p in py_files:
        rel_posix = p.relative_to(root).as_posix()
        files_map[rel_posix] = hashlib.sha256(p.read_bytes()).hexdigest()

    return {
        "schema_version": _SCHEMA_VERSION,
        "rfc_ref": _RFC_REF,
        "hash_algorithm": "sha256",
        "harness_root": Path(harness_rel).as_posix(),
        "files": files_map,
        "manifest_digest_sha256": _compute_manifest_digest(files_map),
    }


def write_harness_manifest(
    repo_root: Path,
    manifest_rel: str = "hyper_rsi/harness_manifest.sha256.json",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    manifest = build_harness_manifest(root)
    manifest_path = root / manifest_rel
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def verify_harness_manifest(
    repo_root: Path,
    manifest_rel: str = "hyper_rsi/harness_manifest.sha256.json",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    manifest_path = root / manifest_rel
    if not manifest_path.exists():
        raise HarnessTamperedError(f"Manifest file missing: {manifest_path}")

    try:
        recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HarnessTamperedError(f"Corrupted manifest JSON: {exc}") from exc

    if recorded.get("schema_version") != _SCHEMA_VERSION:
        raise HarnessTamperedError(
            f"Unsupported manifest schema_version: {recorded.get('schema_version')!r}"
        )

    recorded_files = recorded.get("files")
    if not isinstance(recorded_files, dict):
        raise HarnessTamperedError("Manifest 'files' field must be a dict")

    expected_digest = _compute_manifest_digest(recorded_files)
    if recorded.get("manifest_digest_sha256") != expected_digest:
        raise HarnessTamperedError(
            "Manifest digest mismatch: "
            f"expected {expected_digest}, got {recorded.get('manifest_digest_sha256')}"
        )

    if recorded.get("harness_root") != "hyper_rsi/harness":
        raise HarnessTamperedError(
            f"Invalid manifest harness_root: {recorded.get('harness_root')!r}"
        )
    actual = build_harness_manifest(root, harness_rel="hyper_rsi/harness")
    actual_files = actual["files"]

    recorded_keys = set(recorded_files.keys())
    actual_keys = set(actual_files.keys())
    missing = sorted(recorded_keys - actual_keys)
    extra = sorted(actual_keys - recorded_keys)
    if missing:
        raise HarnessTamperedError(f"Missing harness files: {missing}")
    if extra:
        raise HarnessTamperedError(f"Unexpected extra harness files: {extra}")

    mismatched: list[str] = []
    for rel_path in sorted(recorded_keys):
        if actual_files[rel_path] != recorded_files[rel_path]:
            mismatched.append(rel_path)
    if mismatched:
        raise HarnessTamperedError(
            f"SHA-256 mismatch in harness files: {mismatched}"
        )

    return actual
