"""Phase R3-D agy CLI Client:
- Hard model whitelist (ValueError on disallowed models such as gemini-4-neon-high)
- Physical cumulative cap MAX_TOTAL_CALLS = 16 with atomic Fail-Close ledger (corrupted JSON -> RuntimeError)
- `--output-format json --print-timeout 450s` with real token telemetry extraction
- Non-false-positive 2-strike circuit breaker + taskkill + proc.communicate() handle reclamation
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

ALLOWED_MODELS = frozenset(
    {
        "gemini-4-hydrogen-high",
        "gemini-4-neon-medium",
        "gemini-4-neon-low",
    }
)
DEFAULT_MODEL = "gemini-4-hydrogen-high"
MAX_TOTAL_CALLS = 16


class HardCapExceeded(RuntimeError):
    """Raised before spawning agy if cumulative calls >= MAX_TOTAL_CALLS."""


class CircuitBreakerOpen(RuntimeError):
    """Raised after 2 consecutive infrastructure/quota/empty failures."""


def validate_model(model: str) -> str:
    if model not in ALLOWED_MODELS:
        raise ValueError(
            f"Disallowed model {model!r}. Allowed whitelist ONLY: {sorted(ALLOWED_MODELS)}"
        )
    return model


def _extract_tokens_recursive(obj: Any) -> dict[str, int | None]:
    """Recursively locate real token counts from agy --output-format json metadata."""
    found: dict[str, int | None] = {
        "input_tokens": None,
        "output_tokens": None,
        "thinking_tokens": None,
        "total_tokens": None,
    }
    key_map = {
        "input_tokens": "input_tokens",
        "inputtokens": "input_tokens",
        "prompt_tokens": "input_tokens",
        "prompttokencount": "input_tokens",
        "input": "input_tokens",
        "output_tokens": "output_tokens",
        "outputtokens": "output_tokens",
        "completion_tokens": "output_tokens",
        "candidatestokencount": "output_tokens",
        "output": "output_tokens",
        "thinking_tokens": "thinking_tokens",
        "thinkingtokens": "thinking_tokens",
        "thoughtstokencount": "thinking_tokens",
        "thoughts": "thinking_tokens",
        "reasoning_tokens": "thinking_tokens",
        "total_tokens": "total_tokens",
        "totaltokens": "total_tokens",
        "totaltokencount": "total_tokens",
        "total": "total_tokens",
    }

    def _walk(node: Any, in_usage_ctx: bool = False) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                kl = str(k).lower().replace("-", "_")
                nxt_ctx = in_usage_ctx or any(t in kl for t in ("token", "usage", "stat", "model"))
                if isinstance(v, int) and not isinstance(v, bool):
                    mapped = key_map.get(kl)
                    if mapped and (nxt_ctx or mapped in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")):
                        if found[mapped] is None:
                            found[mapped] = int(v)
                elif isinstance(v, (dict, list)):
                    _walk(v, nxt_ctx)
        elif isinstance(node, list):
            for item in node:
                _walk(item, in_usage_ctx)

    _walk(obj, False)
    if found["total_tokens"] is None:
        parts = [v for k, v in found.items() if k != "total_tokens" and isinstance(v, int)]
        if parts:
            found["total_tokens"] = sum(parts)
    return found


def parse_agy_json_output(raw_stdout: str) -> dict[str, Any]:
    """Parse `agy --output-format json` payload into text, real token counts, model, and raw metadata."""
    s = raw_stdout.strip()
    if not s:
        return {"parsed_ok": False, "text": "", "error": "empty_stdout"}

    payload = None
    try:
        payload = json.loads(s)
    except json.JSONDecodeError:
        # Handle optional leading non-JSON log lines by parsing last JSON object
        for ln in reversed(s.splitlines()):
            ln_s = ln.strip()
            if ln_s.startswith("{") and ln_s.endswith("}"):
                try:
                    payload = json.loads(ln_s)
                    break
                except json.JSONDecodeError:
                    continue
        if payload is None:
            brace = s.find("{")
            if brace >= 0:
                try:
                    payload = json.loads(s[brace:])
                except json.JSONDecodeError:
                    payload = None

    if not isinstance(payload, dict):
        return {"parsed_ok": False, "text": "", "error": "non_json_stdout", "raw_head": s[:300]}

    # Extract assistant response text
    text = ""
    for k in ("response", "text", "content", "output", "result", "message"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            text = v
            break
    if not text and isinstance(payload.get("messages"), list):
        for msg in reversed(payload["messages"]):
            if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"].strip():
                text = msg["content"]
                break

    # Extract reported model
    model_reported = None
    for k in ("model", "model_id", "modelVersion"):
        if isinstance(payload.get(k), str):
            model_reported = payload[k]
            break
    if model_reported is None and isinstance(payload.get("stats"), dict):
        models_dict = payload["stats"].get("models")
        if isinstance(models_dict, dict) and models_dict:
            model_reported = ",".join(sorted(models_dict.keys()))

    tokens = _extract_tokens_recursive(payload)
    # Keep compact raw metadata (strip massive response text to avoid duplication)
    raw_meta = {k: v for k, v in payload.items() if k not in ("response", "text", "content", "output", "result")}
    json_error = payload.get("error") or (payload.get("status") if payload.get("status") == "error" else None)

    return {
        "parsed_ok": True,
        "text": text,
        "tokens": tokens,
        "model_reported": model_reported,
        "json_error": json_error,
        "raw_meta": raw_meta,
    }


class AgyClient:
    """Quota-locked, Fail-Close atomic ledger client for agy CLI."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        model: str = DEFAULT_MODEL,
        max_total_calls: int = MAX_TOTAL_CALLS,
        print_timeout_sec: int = 450,
    ) -> None:
        self.model = validate_model(model)
        self.ledger_path = Path(ledger_path)
        self.max_total_calls = int(max_total_calls)
        self.print_timeout_sec = int(print_timeout_sec)
        self.consecutive_failures = 0
        # Validate existing ledger immediately on init (Fail-Close!)
        self._load_ledger()

    def _load_ledger(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            return {"max_total_calls": self.max_total_calls, "calls": []}
        try:
            raw = self.ledger_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except Exception as exc:
            raise RuntimeError(f"Fail-Close: corrupted ledger JSON at {self.ledger_path}: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("calls"), list):
            raise RuntimeError(f"Fail-Close: invalid ledger schema at {self.ledger_path}")
        return data

    def _save_ledger_atomic(self, data: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    def used_calls(self) -> int:
        return len(self._load_ledger()["calls"])

    def token_totals(self) -> dict[str, int]:
        calls = self._load_ledger()["calls"]
        tot_in = sum(int((c.get("tokens") or {}).get("input_tokens") or 0) for c in calls)
        tot_out = sum(int((c.get("tokens") or {}).get("output_tokens") or 0) for c in calls)
        tot_thk = sum(int((c.get("tokens") or {}).get("thinking_tokens") or 0) for c in calls)
        tot_all = sum(int((c.get("tokens") or {}).get("total_tokens") or 0) for c in calls)
        return {
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "thinking_tokens": tot_thk,
            "total_tokens": tot_all,
        }

    def call(self, prompt: str, *, tag: str, model_override: str | None = None) -> dict[str, Any]:
        model = validate_model(model_override or self.model)
        if self.consecutive_failures >= 2:
            raise CircuitBreakerOpen("2-strike circuit breaker already open")

        ledger = self._load_ledger()
        used = len(ledger["calls"])
        if used >= self.max_total_calls:
            raise HardCapExceeded(f"Hard cap reached: {used} >= {self.max_total_calls}")

        call_idx = used + 1
        cmd = [
            "agy",
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--model",
            model,
            "--print-timeout",
            f"{self.print_timeout_sec}s",
        ]

        t0 = time.perf_counter()
        timed_out = False
        stdout = ""
        stderr = ""
        rc = -1

        with tempfile.TemporaryDirectory(prefix="r3d_agy_", ignore_cleanup_errors=True) as td:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=td,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            try:
                stdout, stderr = proc.communicate(input=prompt, timeout=self.print_timeout_sec + 35)
                rc = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                try:
                    stdout, stderr = proc.communicate(timeout=5)
                except Exception:
                    stdout, stderr = "", "timeout_after_taskkill"
                rc = -124

        elapsed_sec = round(time.perf_counter() - t0, 3)
        parsed = parse_agy_json_output(stdout)

        # Non-false-positive failure detection (checks rc, timeout, json_error, stderr ONLY — NEVER code text!)
        stderr_lower = stderr.lower()
        infra_err_in_stderr = bool(
            re.search(r"(rate.?limit|quota|exhausted|429|unauthorized|forbidden|authentication)", stderr_lower)
        )
        failed = (
            timed_out
            or (rc != 0)
            or (not parsed.get("parsed_ok"))
            or bool(parsed.get("json_error"))
            or (not str(parsed.get("text", "")).strip())
            or (infra_err_in_stderr and not str(parsed.get("text", "")).strip())
        )

        record = {
            "call_idx": call_idx,
            "tag": tag,
            "model_requested": model,
            "model_reported": parsed.get("model_reported"),
            "elapsed_sec": elapsed_sec,
            "rc": rc,
            "timed_out": timed_out,
            "failed": failed,
            "json_error": parsed.get("json_error"),
            "stderr_tail": stderr.strip()[-300:],
            "tokens": parsed.get("tokens") or {},
            "raw_meta": parsed.get("raw_meta") or {},
            "response_chars": len(parsed.get("text", "")),
        }
        ledger["calls"].append(record)
        self._save_ledger_atomic(ledger)

        if failed:
            self.consecutive_failures += 1
            if self.consecutive_failures >= 2:
                raise CircuitBreakerOpen(
                    f"2 consecutive agy failures at call #{call_idx} (tag={tag}, rc={rc}, timed_out={timed_out})"
                )
        else:
            self.consecutive_failures = 0

        return {
            **record,
            "text": parsed.get("text", ""),
            "cumulative_calls": call_idx,
            "max_total_calls": self.max_total_calls,
        }
