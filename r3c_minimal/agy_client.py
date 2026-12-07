"""Quota-guarded cleanroom `agy` CLI client (<= 130 lines, zero repo imports)."""
from __future__ import annotations

import hashlib, json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path
from typing import Any

ALLOWED_MODELS: frozenset[str] = frozenset({"gemini-4-hydrogen-high", "gemini-4-neon-medium", "gemini-4-neon-low"})
DEFAULT_MODEL: str = "gemini-4-hydrogen-high"
MAX_TOTAL_CALLS: int = 24
MAX_CONSEC_FAILS: int = 2
_FATAL_RE = re.compile(r"quota|rate[\s_-]?limit|\b429\b|resource[\s_-]?exhausted|weekly[\s_-]?limit|limit[\s_-]?reached|out of capacity|too many requests|authentication failed|unauthorized", re.I)


class HardCapExceeded(RuntimeError):
    """Raised before making any call that would exceed MAX_TOTAL_CALLS."""


class CircuitBreakerTripped(RuntimeError):
    """Raised after 2 consecutive empty/timeout/error/quota responses."""


def validate_model_id(model: str) -> str:
    m = str(model or "").strip()
    if m not in ALLOWED_MODELS:
        raise ValueError(f"Disallowed model '{m}'. Allowed whitelist ONLY: {sorted(ALLOWED_MODELS)}")
    return m


class AgyClient:
    """Strict whitelist + hard-capped (<=24 cumulative) + 2-strike circuit breaker `agy` wrapper."""

    def __init__(self, *, model: str = DEFAULT_MODEL, max_total_calls: int = MAX_TOTAL_CALLS, timeout_sec: int = 180, ledger_path: Path | None = None, reset_ledger: bool = False) -> None:
        self.model = validate_model_id(model)
        self.max_total_calls = min(int(max_total_calls), MAX_TOTAL_CALLS)
        self.timeout_sec = int(timeout_sec)
        self.ledger_path = ledger_path or (Path(__file__).resolve().parent.parent / ".sandbox_tmp" / "r3c_agy_call_ledger.json")
        self.consec_fails, self.circuit_open = 0, False
        self.records: list[dict[str, Any]] = []
        self.prompts: list[dict[str, Any]] = []
        if reset_ledger and self.ledger_path.is_file():
            self.ledger_path.unlink()
        self.cumulative_calls = self._load_ledger()

    def _load_ledger(self) -> int:
        try:
            return int(json.loads(self.ledger_path.read_text("utf-8")).get("cumulative_calls", 0)) if self.ledger_path.is_file() else 0
        except Exception:
            return 0

    def _save_ledger(self, count: int) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text(json.dumps({"cumulative_calls": int(count), "model": self.model}, indent=2), encoding="utf-8")

    def generate(self, prompt: str, *, tag: str) -> tuple[str, dict[str, Any]]:
        validate_model_id(self.model)
        if self.circuit_open:
            raise CircuitBreakerTripped("2-strike circuit breaker already open")
        self.cumulative_calls = max(self.cumulative_calls, self._load_ledger())
        if self.cumulative_calls >= self.max_total_calls:
            raise HardCapExceeded(f"MAX_TOTAL_CALLS reached: {self.cumulative_calls} >= {self.max_total_calls}")
        exe = shutil.which("agy") or shutil.which("agy.cmd")
        if not exe:
            raise RuntimeError("`agy` CLI not found in PATH")

        self.cumulative_calls += 1
        cid = self.cumulative_calls
        self._save_ledger(cid)
        sha12 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        self.prompts.append({"call_idx": cid, "tag": tag, "model": self.model, "prompt_sha12": sha12, "prompt_chars": len(prompt), "prompt_text": prompt})

        t0, raw_out, raw_err, rc, timed_out = time.perf_counter(), "", "", -1, False
        with tempfile.TemporaryDirectory(prefix="r3c_agy_", ignore_cleanup_errors=True) as td:
            cmd = [exe, "--input-format", "text", "--output-format", "text", "--disable-slash-commands", "--model", self.model, "--print-timeout", f"{self.timeout_sec}s"]
            proc = None
            try:
                proc = subprocess.Popen(cmd, cwd=td, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
                raw_out, raw_err = proc.communicate(input=prompt, timeout=self.timeout_sec + 20)
                rc = int(proc.returncode or 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                if proc is not None:
                    try:
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5) if os.name == "nt" else proc.kill()
                    except Exception:
                        pass
        elapsed = round(time.perf_counter() - t0, 2)
        text = (raw_out or "").strip()
        m_fat = _FATAL_RE.search(raw_err or "") or (_FATAL_RE.search(text[:400]) if (rc != 0 or len(text) < 300) else None)
        ok = bool(not timed_out and rc == 0 and text and not m_fat)
        err = "" if ok else (f"timeout_{self.timeout_sec}s" if timed_out else (f"fatal:{m_fat.group(0)}" if m_fat else f"rc={rc}:{(raw_err or 'empty').strip()[:160]}"))
        rec = {"call_idx": cid, "tag": tag, "model": self.model, "ok": ok, "elapsed_sec": elapsed, "prompt_chars": len(prompt), "prompt_sha12": sha12, "response_chars": len(text), "error": err}
        self.records.append(rec)
        if not ok:
            self.consec_fails += 1
            if self.consec_fails >= MAX_CONSEC_FAILS:
                self.circuit_open = True
                raise CircuitBreakerTripped(f"2-strike circuit breaker tripped on call #{cid}: {err}")
            return "", rec
        self.consec_fails = 0
        return text, rec
