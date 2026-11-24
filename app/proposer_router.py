"""Personal AGI Milestone 1 — Pluggable Multi-Backend `ProposerRouter` (Local Ollama + Official CLIs + Optional API).

Supports:
- Local Ollama (`qwen3.5:4b` fast / `qwen3.5:9b` deep / `qwen3-vl:4b-instruct` vision) via `OLLAMA_HOST`
- Official user-authenticated CLIs (`codex`, `gemini`, `agy`, optional `claude` disabled by default per user preference)
- Optional OpenAI-compatible HTTP API (only when explicitly configured via env var)
- Deterministic offline fallback (guarantees 100% reproducible audits and zero-network resilience)

Strictly respects official CLI interfaces & terms of service — zero unofficial scraping or auth bypass.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BackendStatus:
    name: str
    available: bool
    enabled: bool
    binary_or_url: str
    models: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class ProposerResponse:
    ok: bool
    text: str
    backend: str
    model: str
    elapsed_ms: float
    error: str = ""
    fallback_used: bool = False


class ProposerRouter:
    """Unified Solution-A Proposer Router coordinating System 1 local models & System 2 official CLIs/APIs."""

    def __init__(
        self,
        *,
        ollama_host: str | None = None,
        fast_model: str = "qwen3.5:4b",
        deep_model: str = "qwen3.5:9b",
        vision_model: str = "qwen3-vl:4b-instruct",
        enabled_backends: dict[str, bool] | None = None,
        custom_cli_paths: dict[str, str] | None = None,
        offline_only: bool = False,
    ) -> None:
        self.ollama_host = (ollama_host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.fast_model = str(fast_model)
        self.deep_model = str(deep_model)
        self.vision_model = str(vision_model)
        self.offline_only = bool(offline_only)
        self.custom_cli_paths: dict[str, str] = dict(custom_cli_paths or {})
        self.preferred_backend: str = "auto"

        # Default backend policy: local Ollama + codex + agy enabled when found; claude disabled by default!
        # (Gemini CLI is deprecated; Gemini Desktop GUI app is detected purely for status visibility.)
        self.enabled_backends: dict[str, bool] = {
            "ollama": True,
            "codex": True,
            "agy": True,
            "claude": False,
            "api": bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")),
        }
        if enabled_backends:
            self.enabled_backends.update({str(k): bool(v) for k, v in enabled_backends.items()})

    def _find_cli(self, name: str) -> str | None:
        custom = self.custom_cli_paths.get(name)
        if custom and Path(custom).is_file():
            return custom
        found = shutil.which(name)
        if found:
            return found
        user_home = Path.home()
        candidates = {
            "codex": [
                user_home / "AppData" / "Roaming" / "npm" / "codex.cmd",
                user_home / "AppData" / "Roaming" / "npm" / "codex.ps1",
            ],
            "agy": [
                user_home / "AppData" / "Local" / "agy" / "bin" / "agy.exe",
            ],
            "gemini_desktop": [
                user_home / "AppData" / "Local" / "Google" / "Gemini" / "Gemini.exe",
            ],
            "claude": [
                user_home / ".local" / "bin" / "claude.exe",
            ],
        }
        for c in candidates.get(name, []):
            if c.is_file():
                return str(c)
        return None

    def _probe_ollama_models(self, *, timeout_sec: float = 1.5) -> tuple[bool, list[str]]:
        if self.offline_only:
            return False, []
        try:
            req = urllib.request.Request(f"{self.ollama_host}/api/tags")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
            return True, models
        except Exception:
            return False, []

    def discover_backends(self) -> dict[str, BackendStatus]:
        out: dict[str, BackendStatus] = {}
        ol_ok, ol_models = self._probe_ollama_models()
        out["ollama"] = BackendStatus(
            name="ollama",
            available=ol_ok,
            enabled=self.enabled_backends.get("ollama", True),
            binary_or_url=self.ollama_host,
            models=ol_models,
            note=f"fast={self.fast_model}, deep={self.deep_model}, vision={self.vision_model}",
        )
        for cli_name, note in (
            ("agy", "Official Antigravity CLI (Gemini backend)"),
            ("codex", "Official OpenAI Codex CLI (subscription/login)"),
            ("claude", "Official Claude Code CLI (disabled by default)"),
        ):
            p = self._find_cli(cli_name)
            out[cli_name] = BackendStatus(
                name=cli_name,
                available=(p is not None),
                enabled=self.enabled_backends.get(cli_name, False),
                binary_or_url=p or "not_found",
                note=note,
            )
        gem_gui = self._find_cli("gemini_desktop")
        out["gemini_gui"] = BackendStatus(
            name="gemini_gui",
            available=(gem_gui is not None),
            enabled=False,
            binary_or_url=gem_gui or "not_found",
            note="Gemini Desktop GUI app (non-CLI; use agy or API for CLI automation)",
        )
        has_api = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY"))
        out["api"] = BackendStatus(
            name="api",
            available=has_api,
            enabled=self.enabled_backends.get("api", False),
            binary_or_url="env:OPENAI_API_KEY|GEMINI_API_KEY",
            note="Optional official HTTP API",
        )
        return out

    def set_backend_enabled(self, name: str, enabled: bool) -> bool:
        if name not in self.enabled_backends:
            return False
        self.enabled_backends[name] = bool(enabled)
        return True

    def _call_ollama(
        self,
        prompt: str,
        *,
        model: str,
        system: str = "",
        image_paths: list[Path] | None = None,
        timeout_sec: float = 25.0,
        num_predict: int = 256,
    ) -> ProposerResponse:
        import io
        import httpx

        t0 = time.perf_counter()
        imgs_b64: list[str] = []
        if image_paths:
            from PIL import Image

            for p in image_paths:
                pp = Path(p)
                if not pp.is_file():
                    continue
                try:
                    # Downscale large screenshots cleanly to <=480px JPEG (4x-8x faster ViT inference on local GPU!)
                    with Image.open(pp) as im:
                        rgb = im.convert("RGB")
                        if rgb.width > 480:
                            nh = max(64, int(round(rgb.height * (480.0 / rgb.width))))
                            rgb = rgb.resize((480, nh))
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=84)
                        imgs_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                except Exception:
                    imgs_b64.append(base64.b64encode(pp.read_bytes()).decode("ascii"))

        try:
            timeout = httpx.Timeout(connect=3.0, read=float(timeout_sec), write=5.0, pool=3.0)
            if imgs_b64:
                # Use `/api/chat` for multimodal vision models (`qwen3-vl`) for fast, structured responses!
                msgs: list[dict[str, Any]] = []
                if system:
                    msgs.append({"role": "system", "content": system})
                msgs.append({"role": "user", "content": prompt, "images": imgs_b64})
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": msgs,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.2, "num_predict": int(num_predict)},
                }
                r = httpx.post(f"{self.ollama_host}/api/chat", json=payload, timeout=timeout)
                r.raise_for_status()
                data = r.json()
                txt = str((data.get("message") or {}).get("content", "")).strip()
            else:
                payload = {
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.3, "num_predict": int(num_predict)},
                }
                if system:
                    payload["system"] = system
                r = httpx.post(f"{self.ollama_host}/api/generate", json=payload, timeout=timeout)
                r.raise_for_status()
                data = r.json()
                txt = str(data.get("response", "")).strip()
            return ProposerResponse(
                ok=bool(txt),
                text=txt,
                backend="ollama",
                model=model,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return ProposerResponse(
                ok=False,
                text="",
                backend="ollama",
                model=model,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=str(exc),
            )

    def _call_official_cli(self, name: str, prompt: str, *, timeout_sec: float = 30.0) -> ProposerResponse:
        t0 = time.perf_counter()
        bin_path = self._find_cli(name)
        if not bin_path:
            return ProposerResponse(ok=False, text="", backend=name, model=name, elapsed_ms=0.0, error="cli_not_found")
        if not self.enabled_backends.get(name, False):
            return ProposerResponse(ok=False, text="", backend=name, model=name, elapsed_ms=0.0, error="cli_disabled")

        # Invoke official non-interactive CLI subcommands cleanly with stdin=DEVNULL (NEVER hang on TTY prompt!)
        if name == "codex":
            if bin_path.lower().endswith(".ps1"):
                cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", bin_path, "exec", prompt]
            else:
                cmd = [bin_path, "exec", prompt]
        elif name == "claude":
            cmd = [bin_path, "-p", prompt]
        elif name == "agy":
            cmd = [bin_path, "-p", prompt]
        else:
            return ProposerResponse(ok=False, text="", backend=name, model=name, elapsed_ms=0.0, error="unsupported_cli")

        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=min(float(timeout_sec), 30.0),
                check=False,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            ok = proc.returncode == 0 and bool(out)
            return ProposerResponse(
                ok=ok,
                text=out,
                backend=name,
                model=f"{name}-cli",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error="" if ok else (err[:400] or f"rc={proc.returncode}"),
            )
        except Exception as exc:
            return ProposerResponse(
                ok=False,
                text="",
                backend=name,
                model=f"{name}-cli",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=str(exc),
            )

    def generate(
        self,
        prompt: str,
        *,
        tier: str = "fast",  # "fast" | "deep" | "vision"
        system: str = "",
        preferred_backend: str | None = None,
        image_paths: list[Path] | None = None,
    ) -> ProposerResponse:
        """Route prompt to selected backend with safe fallback to deterministic offline summary when unreachable."""
        t0 = time.perf_counter()
        choice = (preferred_backend or self.preferred_backend or "auto").lower()

        if self.offline_only or choice == "offline":
            return ProposerResponse(
                ok=True,
                text=f"[offline-deterministic] {prompt[:240]}",
                backend="deterministic_fallback",
                model="offline",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=True,
            )

        # Vision tier strictly uses local VLM (`qwen3-vl:4b-instruct`, downscaled <=480px JPEG) and NEVER falls through to text CLIs!
        if tier == "vision" or image_paths:
            if self.enabled_backends.get("ollama", True):
                res = self._call_ollama(
                    prompt,
                    model=self.vision_model,
                    system=system,
                    image_paths=image_paths,
                    timeout_sec=35.0,
                    num_predict=420,
                )
                if res.ok:
                    return res
            return ProposerResponse(
                ok=False,
                text="",
                backend="ollama",
                model=self.vision_model,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error="vision_timeout_or_unavailable",
                fallback_used=True,
            )

        # Explicit backend selection
        if choice == "ollama":
            res = self._call_ollama(prompt, model=self.fast_model, system=system)
            if res.ok:
                return res
        elif choice == "ollama9b":
            res = self._call_ollama(prompt, model=self.deep_model, system=system, timeout_sec=90.0)
            if res.ok:
                return res
        elif choice in ("codex", "gemini", "agy", "claude"):
            res = self._call_official_cli(choice, prompt)
            if res.ok:
                return res
        else:
            # Auto routing:
            # - fast tier: Ollama qwen3.5:4b (ultra-fast local System 1/2!)
            # - deep tier: Ollama qwen3.5:9b -> official enabled CLI (gemini -> codex -> agy)
            if tier == "fast":
                if self.enabled_backends.get("ollama", True):
                    res = self._call_ollama(prompt, model=self.fast_model, system=system)
                    if res.ok:
                        return res
            else:
                if self.enabled_backends.get("ollama", True):
                    res = self._call_ollama(prompt, model=self.deep_model, system=system, timeout_sec=90.0)
                    if res.ok:
                        return res
                for cli_name in ("gemini", "codex", "agy"):
                    if self.enabled_backends.get(cli_name, False) and self._find_cli(cli_name):
                        res = self._call_official_cli(cli_name, prompt)
                        if res.ok:
                            return res

        return ProposerResponse(
            ok=True,
            text=f"[local-fallback] 提案器バックエンド未接続のため決定論フォールバック応答: {prompt[:200]}",
            backend="deterministic_fallback",
            model="offline",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fallback_used=True,
        )
