"""Append-only hash-chained EvaluationLedger and BestVerifiedCheckpointer."""

import copy
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LedgerIntegrityError(RuntimeError):
    """Raised when ledger hash-chain or checkpoint SHA-256 verification fails."""


LEDGER_VIEW_KEYS: tuple[str, ...] = (
    "entry_id",
    "generation",
    "candidate_sha256",
    "split_name",
    "pass_rate",
    "passed_count",
    "total_count",
    "trunc_rate",
    "timeouts",
    "compute_units",
    "ast_novelty_count",
    "is_best_verified",
    "timestamp_utc",
)

_GENESIS_SHA256 = "0" * 64


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _compute_entry_hash(record_without_hash: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(record_without_hash)).hexdigest()


def _project_public_view(record: dict[str, Any]) -> dict[str, Any]:
    return {k: copy.deepcopy(record[k]) for k in LEDGER_VIEW_KEYS}


class EvaluationLedger:
    """Append-only JSONL evaluation ledger with SHA-256 hash chaining."""

    def __init__(self, ledger_path: Path) -> None:
        self._ledger_path = Path(ledger_path)
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: list[dict[str, Any]] = []
        self._last_hash: str = _GENESIS_SHA256
        if self._ledger_path.exists():
            self._load_and_verify_existing()

    def _load_and_verify_existing(self) -> None:
        raw_text = self._ledger_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return
        prev_hash = _GENESIS_SHA256
        loaded: list[dict[str, Any]] = []
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            if not line.strip():
                raise LedgerIntegrityError(
                    f"Empty line detected inside ledger at line {idx}"
                )
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(
                    f"Corrupted JSON in ledger at line {idx}: {exc}"
                ) from exc
            if not isinstance(rec, dict):
                raise LedgerIntegrityError(
                    f"Ledger line {idx} is not a JSON object"
                )
            if rec.get("prev_entry_sha256") != prev_hash:
                raise LedgerIntegrityError(
                    f"Hash chain broken at line {idx}: "
                    f"expected prev={prev_hash}, got {rec.get('prev_entry_sha256')}"
                )
            recorded_hash = rec.get("entry_sha256")
            body = {k: v for k, v in rec.items() if k != "entry_sha256"}
            expected_hash = _compute_entry_hash(body)
            if recorded_hash != expected_hash:
                raise LedgerIntegrityError(
                    f"Entry hash mismatch at line {idx}: "
                    f"expected {expected_hash}, got {recorded_hash}"
                )
            for key in LEDGER_VIEW_KEYS:
                if key not in rec:
                    raise LedgerIntegrityError(
                        f"Missing required key {key!r} at ledger line {idx}"
                    )
            prev_hash = expected_hash
            loaded.append(rec)
        self._entries = loaded
        self._last_hash = prev_hash

    def append(
        self,
        *,
        generation: int,
        candidate_sha256: str,
        split_name: str,
        pass_rate: float,
        passed_count: int,
        total_count: int,
        trunc_rate: float,
        timeouts: int,
        compute_units: float,
        ast_novelty_count: int,
        is_best_verified: bool,
    ) -> dict[str, Any]:
        entry_id = f"eval_{len(self._entries) + 1:06d}"
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        body: dict[str, Any] = {
            "entry_id": entry_id,
            "generation": int(generation),
            "candidate_sha256": str(candidate_sha256),
            "split_name": str(split_name),
            "pass_rate": float(pass_rate),
            "passed_count": int(passed_count),
            "total_count": int(total_count),
            "trunc_rate": float(trunc_rate),
            "timeouts": int(timeouts),
            "compute_units": float(compute_units),
            "ast_novelty_count": int(ast_novelty_count),
            "is_best_verified": bool(is_best_verified),
            "timestamp_utc": timestamp_utc,
            "prev_entry_sha256": self._last_hash,
        }
        entry_hash = _compute_entry_hash(body)
        record = dict(body)
        record["entry_sha256"] = entry_hash

        line = json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        with self._ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()

        self._entries.append(record)
        self._last_hash = entry_hash
        return _project_public_view(record)

    def view(self) -> list[dict[str, Any]]:
        return [_project_public_view(rec) for rec in self._entries]

    def verify_integrity(self) -> bool:
        if not self._ledger_path.exists():
            if len(self._entries) == 0:
                return True
            raise LedgerIntegrityError("Ledger file missing on disk")

        raw_text = self._ledger_path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        if len(lines) != len(self._entries):
            raise LedgerIntegrityError(
                f"Ledger entry count mismatch: disk={len(lines)}, memory={len(self._entries)}"
            )
        prev_hash = _GENESIS_SHA256
        for idx, (line, mem_rec) in enumerate(zip(lines, self._entries), start=1):
            try:
                disk_rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(
                    f"Corrupted JSON at line {idx}: {exc}"
                ) from exc
            if disk_rec.get("prev_entry_sha256") != prev_hash:
                raise LedgerIntegrityError(
                    f"Hash chain broken at line {idx}"
                )
            recorded_hash = disk_rec.get("entry_sha256")
            body = {k: v for k, v in disk_rec.items() if k != "entry_sha256"}
            expected_hash = _compute_entry_hash(body)
            if recorded_hash != expected_hash:
                raise LedgerIntegrityError(
                    f"Tampered ledger entry at line {idx}: "
                    f"expected {expected_hash}, got {recorded_hash}"
                )
            if recorded_hash != mem_rec.get("entry_sha256"):
                raise LedgerIntegrityError(
                    f"Ledger entry at line {idx} diverges from in-memory record"
                )
            prev_hash = expected_hash
        return True

    def __len__(self) -> int:
        return len(self._entries)


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


class BestVerifiedCheckpointer:
    """Monotonic safety-floor checkpointer for best verified agent source."""

    def __init__(self, checkpoint_dir: Path, max_trunc_rate: float = 0.02) -> None:
        self._checkpoint_dir = Path(checkpoint_dir)
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._max_trunc_rate = float(max_trunc_rate)
        self._code_path = self._checkpoint_dir / "best_verified.py"
        self._meta_path = self._checkpoint_dir / "best_verified.meta.json"

    def maybe_update(
        self,
        *,
        code: str,
        candidate_sha256: str,
        valid_ast: bool,
        pass_rate: float,
        passed_count: int,
        total_count: int,
        trunc_rate: float,
        timeouts: int,
        generation: int,
        ledger_entry_id: str,
    ) -> bool:
        if not valid_ast:
            return False
        pass_rate_f = float(pass_rate)
        trunc_rate_f = float(trunc_rate)
        timeouts_i = int(timeouts)
        total_i = int(total_count)
        if not (math.isfinite(pass_rate_f) and math.isfinite(trunc_rate_f)):
            return False
        if pass_rate_f < 0.0 or pass_rate_f > 1.0:
            return False
        if timeouts_i < 0 or timeouts_i > 0:
            return False
        if trunc_rate_f < 0.0 or trunc_rate_f > self._max_trunc_rate:
            return False
        if total_i <= 0:
            return False

        actual_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if actual_sha != candidate_sha256:
            return False

        current = self.load_best()
        candidate_key = (pass_rate_f, -trunc_rate_f)
        if current is not None:
            _, best_meta = current
            best_key = (
                float(best_meta["pass_rate"]),
                -float(best_meta["trunc_rate"]),
            )
            if not (candidate_key > best_key):
                return False

        meta = {
            "candidate_sha256": actual_sha,
            "pass_rate": pass_rate_f,
            "passed_count": int(passed_count),
            "total_count": total_i,
            "trunc_rate": trunc_rate_f,
            "timeouts": timeouts_i,
            "generation": int(generation),
            "ledger_entry_id": str(ledger_entry_id),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        meta_json = (
            json.dumps(
                meta,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        _atomic_write_text(self._code_path, code)
        _atomic_write_text(self._meta_path, meta_json)
        return True

    def load_best(self) -> tuple[str, dict[str, Any]] | None:
        code_exists = self._code_path.exists()
        meta_exists = self._meta_path.exists()
        if not code_exists and not meta_exists:
            return None
        if code_exists != meta_exists:
            raise LedgerIntegrityError(
                "Incomplete checkpoint: best_verified.py and best_verified.meta.json out of sync"
            )
        code = self._code_path.read_text(encoding="utf-8")
        try:
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LedgerIntegrityError(
                f"Corrupted best_verified.meta.json: {exc}"
            ) from exc
        if not isinstance(meta, dict) or "candidate_sha256" not in meta:
            raise LedgerIntegrityError("Invalid best_verified.meta.json schema")
        actual_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if actual_sha != meta["candidate_sha256"]:
            raise LedgerIntegrityError(
                f"Checkpoint SHA-256 mismatch: expected {meta['candidate_sha256']}, got {actual_sha}"
            )
        return code, meta
