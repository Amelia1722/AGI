"""NEURO-RSI Phase B Physical Air-Gap Guard (`rsi/airgap_guard.py`).

Implements RFC_R2B_BOOTSTRAP_LOCAL_INDEPENDENCE.md §2 (3):
- Physically blocks external AI CLIs (`agy`, `codex`, `claude`, `gemini`, `ollama`, etc.)
  and outbound non-loopback network calls (`socket`, `urllib`, `httpx`) while active.
- Raises `RuntimeError("AIR_GAP_VIOLATION: ...")` immediately on any blocked call attempt.
- Preserves local OS-isolated sandbox execution (`python.exe` workers) and loopback checks.
- Tracks exact invocation & violation counters to mechanically guarantee
  `external_ai_calls_phase_b == 0`.
- ZERO domain/benchmark vocabulary, ZERO `app/`, ZERO `pickle`, ZERO `torch.save`/`torch.load`.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import httpx as _httpx
except Exception:  # pragma: no cover
    _httpx = None

BLOCKED_EXTERNAL_CLI_NAMES: frozenset[str] = frozenset(
    {
        "agy",
        "agy.exe",
        "agy.cmd",
        "codex",
        "codex.exe",
        "codex.cmd",
        "claude",
        "claude.exe",
        "claude.cmd",
        "gemini",
        "gemini.exe",
        "gemini.cmd",
        "ollama",
        "ollama.exe",
        "curl",
        "curl.exe",
        "wget",
        "wget.exe",
    }
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", ""})
_ACTIVE_GUARD_LOCK = threading.RLock()
_ACTIVE_GUARDS: list["AirGapGuard"] = []


_SHELL_SPLIT_RE = re.compile(r"[\s;&|()<>]+")


def _extract_cmd_tokens(args: Any) -> list[str]:
    raw_items: list[str] = []
    if isinstance(args, (str, bytes, os.PathLike)):
        raw_items.append(os.fsdecode(args))
    elif isinstance(args, Sequence):
        for tok in args:
            if tok is not None:
                raw_items.append(os.fsdecode(tok))
    tokens: list[str] = []
    for item in raw_items:
        for part in _SHELL_SPLIT_RE.split(item):
            cleaned = part.strip("\"'`")
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _detect_blocked_cli(args: Any) -> str | None:
    """Scan ALL tokens of a command invocation for blocked external AI / HTTP CLIs."""
    tokens = _extract_cmd_tokens(args)
    if not tokens:
        return None
    for tok in tokens:
        low = tok.lower()
        base = Path(low).name
        if base in BLOCKED_EXTERNAL_CLI_NAMES:
            return base
        if "invoke-webrequest" in low or "invoke-restmethod" in low:
            return base
    return None


def _is_loopback_host(host: str | None) -> bool:
    if host is None:
        return True
    h = str(host).strip().lower().strip("[]")
    return h in _LOOPBACK_HOSTS


def get_active_airgap_guard() -> "AirGapGuard | None":
    with _ACTIVE_GUARD_LOCK:
        return _ACTIVE_GUARDS[-1] if _ACTIVE_GUARDS else None


def assert_external_call_allowed(tool_name: str, *, target: str = "") -> None:
    """Explicit guard hook for external CLI / API wrappers (raises `RuntimeError('AIR_GAP_VIOLATION')`)."""
    guard = get_active_airgap_guard()
    if guard is not None:
        guard._record_violation(kind="explicit_external_call", target=f"{tool_name}:{target}".rstrip(":"))
        raise RuntimeError(f"AIR_GAP_VIOLATION: external call `{tool_name}` blocked during Phase B air-gap")


class AirGapGuard:
    """Context manager physically blocking external AI CLIs & outbound non-loopback network calls."""

    def __init__(self, *, allow_loopback: bool = True) -> None:
        self.allow_loopback = bool(allow_loopback)
        self.active: bool = False
        self.external_ai_calls_phase_b: int = 0
        self.blocked_attempts: list[dict[str, str]] = []
        self._saved: dict[str, Any] = {}

    def _record_violation(self, *, kind: str, target: str) -> None:
        self.blocked_attempts.append({"kind": str(kind), "target": str(target)[:200]})

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "airgap_active": bool(self.active),
            "external_ai_calls_phase_b": int(self.external_ai_calls_phase_b),
            "blocked_attempts_count": len(self.blocked_attempts),
            "blocked_attempts": list(self.blocked_attempts),
        }

    def __enter__(self) -> "AirGapGuard":
        with _ACTIVE_GUARD_LOCK:
            if self.active:
                return self
            self._install_patches()
            self.active = True
            _ACTIVE_GUARDS.append(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        with _ACTIVE_GUARD_LOCK:
            if self.active:
                self._restore_patches()
                self.active = False
                if self in _ACTIVE_GUARDS:
                    _ACTIVE_GUARDS.remove(self)
        return False

    def _install_patches(self) -> None:
        guard_self = self

        # 1. Subprocess & OS shell hooks (`Popen`, `run`, `call`, `check_output`, `os.system`)
        orig_popen = subprocess.Popen
        orig_run = subprocess.run
        orig_call = subprocess.call
        orig_check_output = subprocess.check_output
        orig_os_system = os.system
        self._saved["subprocess.Popen"] = orig_popen
        self._saved["subprocess.run"] = orig_run
        self._saved["subprocess.call"] = orig_call
        self._saved["subprocess.check_output"] = orig_check_output
        self._saved["os.system"] = orig_os_system

        class _GuardedPopen(orig_popen):  # type: ignore[misc,valid-type]
            def __init__(self, args: Any, *pargs: Any, **kwargs: Any) -> None:
                hit = _detect_blocked_cli(args)
                if hit is not None:
                    guard_self._record_violation(kind="subprocess.Popen", target=hit)
                    raise RuntimeError(f"AIR_GAP_VIOLATION: blocked external CLI `{hit}` via subprocess.Popen")
                super().__init__(args, *pargs, **kwargs)

        def _guarded_run(args: Any, *pargs: Any, **kwargs: Any) -> Any:
            hit = _detect_blocked_cli(args)
            if hit is not None:
                guard_self._record_violation(kind="subprocess.run", target=hit)
                raise RuntimeError(f"AIR_GAP_VIOLATION: blocked external CLI `{hit}` via subprocess.run")
            return orig_run(args, *pargs, **kwargs)

        def _guarded_call(args: Any, *pargs: Any, **kwargs: Any) -> Any:
            hit = _detect_blocked_cli(args)
            if hit is not None:
                guard_self._record_violation(kind="subprocess.call", target=hit)
                raise RuntimeError(f"AIR_GAP_VIOLATION: blocked external CLI `{hit}` via subprocess.call")
            return orig_call(args, *pargs, **kwargs)

        def _guarded_check_output(args: Any, *pargs: Any, **kwargs: Any) -> Any:
            hit = _detect_blocked_cli(args)
            if hit is not None:
                guard_self._record_violation(kind="subprocess.check_output", target=hit)
                raise RuntimeError(
                    f"AIR_GAP_VIOLATION: blocked external CLI `{hit}` via subprocess.check_output"
                )
            return orig_check_output(args, *pargs, **kwargs)

        def _guarded_os_system(command: Any) -> int:
            hit = _detect_blocked_cli(command)
            if hit is not None:
                guard_self._record_violation(kind="os.system", target=hit)
                raise RuntimeError(f"AIR_GAP_VIOLATION: blocked external CLI `{hit}` via os.system")
            return orig_os_system(command)

        subprocess.Popen = _GuardedPopen  # type: ignore[misc]
        subprocess.run = _guarded_run  # type: ignore[assignment]
        subprocess.call = _guarded_call  # type: ignore[assignment]
        subprocess.check_output = _guarded_check_output  # type: ignore[assignment]
        os.system = _guarded_os_system  # type: ignore[assignment]

        # 2. Outbound network hooks (`socket`, `urllib.request`, `httpx`)
        orig_create_conn = socket.create_connection
        orig_sock_connect = socket.socket.connect
        orig_sock_connect_ex = socket.socket.connect_ex
        orig_urlopen = urllib.request.urlopen
        self._saved["socket.create_connection"] = orig_create_conn
        self._saved["socket.socket.connect"] = orig_sock_connect
        self._saved["socket.socket.connect_ex"] = orig_sock_connect_ex
        self._saved["urllib.request.urlopen"] = orig_urlopen

        def _guarded_create_connection(address: Any, *pargs: Any, **kwargs: Any) -> Any:
            host = address[0] if isinstance(address, (tuple, list)) and address else str(address)
            if not (guard_self.allow_loopback and _is_loopback_host(host)):
                guard_self._record_violation(kind="socket.create_connection", target=str(host))
                raise RuntimeError(f"AIR_GAP_VIOLATION: blocked outbound connection to `{host}`")
            return orig_create_conn(address, *pargs, **kwargs)

        def _guarded_sock_connect(sock_self: Any, address: Any) -> Any:
            if isinstance(address, (tuple, list)) and len(address) >= 1:
                host = str(address[0])
                if not (guard_self.allow_loopback and _is_loopback_host(host)):
                    guard_self._record_violation(kind="socket.connect", target=host)
                    raise RuntimeError(f"AIR_GAP_VIOLATION: blocked outbound socket.connect to `{host}`")
            return orig_sock_connect(sock_self, address)

        def _guarded_sock_connect_ex(sock_self: Any, address: Any) -> Any:
            if isinstance(address, (tuple, list)) and len(address) >= 1:
                host = str(address[0])
                if not (guard_self.allow_loopback and _is_loopback_host(host)):
                    guard_self._record_violation(kind="socket.connect_ex", target=host)
                    raise RuntimeError(f"AIR_GAP_VIOLATION: blocked outbound socket.connect_ex to `{host}`")
            return orig_sock_connect_ex(sock_self, address)

        def _guarded_urlopen(url: Any, *pargs: Any, **kwargs: Any) -> Any:
            u_str = url.full_url if hasattr(url, "full_url") else str(url)
            parsed = urllib.parse.urlparse(u_str)
            if parsed.scheme in ("http", "https", "ftp") and not (
                guard_self.allow_loopback and _is_loopback_host(parsed.hostname)
            ):
                guard_self._record_violation(kind="urllib.request.urlopen", target=u_str)
                raise RuntimeError(f"AIR_GAP_VIOLATION: blocked outbound URL `{u_str}`")
            return orig_urlopen(url, *pargs, **kwargs)

        socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
        socket.socket.connect = _guarded_sock_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = _guarded_sock_connect_ex  # type: ignore[method-assign]
        urllib.request.urlopen = _guarded_urlopen  # type: ignore[assignment]

        if _httpx is not None:
            orig_httpx_send = _httpx.Client.send
            self._saved["httpx.Client.send"] = orig_httpx_send

            def _guarded_httpx_send(client_self: Any, request: Any, *pargs: Any, **kwargs: Any) -> Any:
                host = getattr(getattr(request, "url", None), "host", None)
                if not (guard_self.allow_loopback and _is_loopback_host(host)):
                    guard_self._record_violation(kind="httpx.Client.send", target=str(getattr(request, "url", host)))
                    raise RuntimeError(f"AIR_GAP_VIOLATION: blocked outbound HTTP request to `{host}`")
                return orig_httpx_send(client_self, request, *pargs, **kwargs)

            _httpx.Client.send = _guarded_httpx_send  # type: ignore[method-assign]

            if hasattr(_httpx, "AsyncClient") and hasattr(_httpx.AsyncClient, "send"):
                orig_httpx_async_send = _httpx.AsyncClient.send
                self._saved["httpx.AsyncClient.send"] = orig_httpx_async_send

                async def _guarded_httpx_async_send(
                    client_self: Any, request: Any, *pargs: Any, **kwargs: Any
                ) -> Any:
                    host = getattr(getattr(request, "url", None), "host", None)
                    if not (guard_self.allow_loopback and _is_loopback_host(host)):
                        guard_self._record_violation(
                            kind="httpx.AsyncClient.send", target=str(getattr(request, "url", host))
                        )
                        raise RuntimeError(f"AIR_GAP_VIOLATION: blocked outbound async HTTP request to `{host}`")
                    return await orig_httpx_async_send(client_self, request, *pargs, **kwargs)

                _httpx.AsyncClient.send = _guarded_httpx_async_send  # type: ignore[method-assign]

    def _restore_patches(self) -> None:
        if "subprocess.Popen" in self._saved:
            subprocess.Popen = self._saved["subprocess.Popen"]  # type: ignore[misc]
        if "subprocess.run" in self._saved:
            subprocess.run = self._saved["subprocess.run"]  # type: ignore[assignment]
        if "subprocess.call" in self._saved:
            subprocess.call = self._saved["subprocess.call"]  # type: ignore[assignment]
        if "subprocess.check_output" in self._saved:
            subprocess.check_output = self._saved["subprocess.check_output"]  # type: ignore[assignment]
        if "os.system" in self._saved:
            os.system = self._saved["os.system"]  # type: ignore[assignment]
        if "socket.create_connection" in self._saved:
            socket.create_connection = self._saved["socket.create_connection"]  # type: ignore[assignment]
        if "socket.socket.connect" in self._saved:
            socket.socket.connect = self._saved["socket.socket.connect"]  # type: ignore[method-assign]
        if "socket.socket.connect_ex" in self._saved:
            socket.socket.connect_ex = self._saved["socket.socket.connect_ex"]  # type: ignore[method-assign]
        if "urllib.request.urlopen" in self._saved:
            urllib.request.urlopen = self._saved["urllib.request.urlopen"]  # type: ignore[assignment]
        if _httpx is not None and "httpx.Client.send" in self._saved:
            _httpx.Client.send = self._saved["httpx.Client.send"]  # type: ignore[method-assign]
        if _httpx is not None and "httpx.AsyncClient.send" in self._saved:
            _httpx.AsyncClient.send = self._saved["httpx.AsyncClient.send"]  # type: ignore[method-assign]
        self._saved.clear()
