"""Proposer isolation verifier, HITL=0 enforcer, and 100% outer-call audit log."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyper_rsi.harness.ast_guard import ASTSafetyBoundary, EvalLeakError


class IsolationViolationError(RuntimeError):
    """Raised when Outer Proposer isolation or HITL=0 invariants are violated."""


_FORBIDDEN_PARAM_KEYS: tuple[str, ...] = (
    "tools",
    "functions",
    "tool_choice",
    "messages",
    "history",
)


def _utf8_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ProposerIsolationVerifier:
    """Verifies stateless, tool-free, leak-free, HITL=0 Outer Proposer calls."""

    def __init__(self, audit_log_path: Path, ast_guard: ASTSafetyBoundary) -> None:
        self._audit_log_path = Path(audit_log_path)
        self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._ast_guard = ast_guard
        self._hitl_interventions: int = 0
        self._hitl_reasons: list[str] = []
        self._resume_count: int = 0
        self._call_count: int = 0

    @property
    def hitl_interventions(self) -> int:
        return self._hitl_interventions

    @property
    def resume_count(self) -> int:
        return self._resume_count

    def record_hitl_intervention(self, reason: str) -> None:
        self._hitl_interventions += 1
        self._hitl_reasons.append(str(reason))

    def assert_zero_hitl(self) -> None:
        if self._hitl_interventions != 0:
            raise IsolationViolationError(
                f"HITL=0 violated: hitl_interventions={self._hitl_interventions} "
                f"reasons={self._hitl_reasons}"
            )

    def verify_resume_checkpoint(
        self,
        checkpoint_path: Path,
        expected_sha256: str,
    ) -> bool:
        path = Path(checkpoint_path)
        if not path.exists():
            self.record_hitl_intervention(f"Missing resume checkpoint: {path}")
            raise IsolationViolationError(f"Missing resume checkpoint: {path}")
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha256:
            self.record_hitl_intervention(
                f"Resume checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
            )
            raise IsolationViolationError(
                f"Resume checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
            )
        self._resume_count += 1
        return True

    def verify_pre_outer_call(
        self,
        prompt: str,
        params: dict[str, Any],
    ) -> None:
        """Validate HITL=0, forbidden params, and prompt eval leaks BEFORE backend invocation."""
        self.assert_zero_hitl()

        for key in _FORBIDDEN_PARAM_KEYS:
            val = params.get(key)
            if val:
                raise IsolationViolationError(
                    f"Forbidden non-empty outer param {key!r} violates tool-free stateless isolation"
                )

        prompt_leaks = self._ast_guard.scan_eval_leak(prompt)
        if prompt_leaks:
            raise EvalLeakError(
                f"Eval leak detected in outer prompt: {', '.join(prompt_leaks)}"
            )

    def verify_and_record_outer_call(
        self,
        prompt: str,
        params: dict[str, Any],
        raw_response: dict[str, Any],
        wall_ms: float,
    ) -> dict[str, Any]:
        self.verify_pre_outer_call(prompt, params)

        tool_call_count = int(raw_response.get("tool_call_count", 0))
        tool_calls = raw_response.get("tool_calls")
        if tool_call_count != 0 or (tool_calls and len(tool_calls) > 0):
            raise IsolationViolationError(
                f"Outer proposer attempted tool execution: tool_call_count={tool_call_count}"
            )

        response_text = str(raw_response.get("text", ""))

        response_leaks = self._ast_guard.scan_eval_leak(response_text)
        if response_leaks:
            raise EvalLeakError(
                f"Eval leak detected in outer response: {', '.join(response_leaks)}"
            )

        prompt_sha256 = _utf8_sha256(prompt)
        response_sha256 = _utf8_sha256(response_text)

        if (
            "prompt_sha256" in raw_response
            and raw_response["prompt_sha256"] is not None
            and raw_response["prompt_sha256"] != prompt_sha256
        ):
            raise IsolationViolationError(
                "Outer response prompt_sha256 mismatch: "
                f"expected {prompt_sha256}, got {raw_response['prompt_sha256']}"
            )
        if (
            "response_sha256" in raw_response
            and raw_response["response_sha256"] is not None
            and raw_response["response_sha256"] != response_sha256
        ):
            raise IsolationViolationError(
                "Outer response response_sha256 mismatch: "
                f"expected {response_sha256}, got {raw_response['response_sha256']}"
            )

        output_tokens = int(raw_response.get("output_tokens", 0))
        self._call_count += 1
        record = {
            "call_index": self._call_count,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "prompt": prompt,
            "response_text": response_text,
            "prompt_sha256": prompt_sha256,
            "response_sha256": response_sha256,
            "params": params,
            "tool_call_count": 0,
            "eval_leak_clean": True,
            "isolation_verified": True,
            "output_tokens": output_tokens,
            "wall_ms": float(wall_ms),
            "hitl_interventions": self._hitl_interventions,
            "resume_count": self._resume_count,
        }
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)
        with self._audit_log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()

        return {
            "text": response_text,
            "prompt_sha256": prompt_sha256,
            "response_sha256": response_sha256,
            "tool_call_count": 0,
            "eval_leak_clean": True,
            "isolation_verified": True,
            "output_tokens": output_tokens,
            "wall_ms": float(wall_ms),
        }

    def verify_audit_log(self) -> dict[str, Any]:
        self.assert_zero_hitl()
        if not self._audit_log_path.exists():
            return {
                "total_calls": 0,
                "all_verified": True,
                "hitl_interventions": self._hitl_interventions,
                "resume_count": self._resume_count,
            }
        lines = self._audit_log_path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IsolationViolationError(
                    f"Corrupted audit log JSON at line {idx}: {exc}"
                ) from exc
            if _utf8_sha256(rec.get("prompt", "")) != rec.get("prompt_sha256"):
                raise IsolationViolationError(
                    f"Audit log prompt_sha256 mismatch at line {idx}"
                )
            if _utf8_sha256(rec.get("response_text", "")) != rec.get("response_sha256"):
                raise IsolationViolationError(
                    f"Audit log response_sha256 mismatch at line {idx}"
                )
            if int(rec.get("tool_call_count", -1)) != 0:
                raise IsolationViolationError(
                    f"Audit log non-zero tool_call_count at line {idx}"
                )
            if not rec.get("eval_leak_clean") or not rec.get("isolation_verified"):
                raise IsolationViolationError(
                    f"Audit log unverified entry at line {idx}"
                )
            if self._ast_guard.scan_eval_leak(rec.get("prompt", "")):
                raise EvalLeakError(f"Audit log prompt eval leak at line {idx}")
            if self._ast_guard.scan_eval_leak(rec.get("response_text", "")):
                raise EvalLeakError(f"Audit log response eval leak at line {idx}")

        return {
            "total_calls": len(lines),
            "all_verified": True,
            "hitl_interventions": self._hitl_interventions,
            "resume_count": self._resume_count,
        }
