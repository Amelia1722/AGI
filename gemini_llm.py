"""Gemini free-tier backend for CMN-SR: program generation plus batch evaluation.

Why this file exists
--------------------
Gemini CLI's free tiers are counted in *requests per day*, not in tokens:

  Google account (Gemini Code Assist, individual)  1000 requests / user / day
  Gemini API key, unpaid                            250 requests / day, Flash only

So the free tier is only usable for research if we (a) pack many items into one
request and (b) never lose a request to a crash or a restart. This module does
both: it keeps a per-day ledger that is charged before each request, and a
content-addressed cache that replays earlier answers without spending quota.

Interfaces
----------
GeminiProgramGenerator implements the same duck-typed surface that
`cmn_sr_v11.LLMProgramGenerator` exposes to NeSTRSolver:

    prepare(), model, model_details, generate(prompt, count, deadline, seed),
    calls, seconds, errors, response_log, unload_owned(deadline)

Select it with `CMN_LLM_BACKEND=gemini`.

Terms of service and cost
------------------------
This module only ever launches the official `gemini` binary. It never reads
OAuth credentials or talks to Gemini Code Assist endpoints directly; the Gemini
CLI documentation states that third-party access to those services is a terms
violation. Free-tier traffic may also be used to improve Google products, so
unpublished research material should go through a paid key or Vertex AI.

No paid usage: paid routes (an API key, Vertex AI) are refused unless
CMN_ALLOW_PAID=1, and PAID_ENVIRONMENT variables are stripped from the child
process so a stray key in the shell cannot silently bill a project.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FREE_TIER_DAILY_REQUESTS = 1000
SAFETY_CAP = 900  # leave headroom for interactive use of the same account
DEFAULT_BINARY = "gemini"
PROGRAM_SEPARATOR = "### PROGRAM"


def _default_command() -> list[str]:
    """Launch the CLI through node, bypassing PowerShell execution policy.

    On Windows the npm shims are `gemini.ps1` / `gemini.cmd`, and PowerShell
    refuses to run .ps1 under the default execution policy. Calling the bundle
    entry with node avoids the shim entirely.
    """
    here = Path(__file__).resolve().parent
    bundle = (
        here / ".tools" / "node_modules" / "@google" / "gemini-cli" / "bundle" / "gemini.js"
    )
    if bundle.exists():
        return [shutil.which("node") or "node", str(bundle)]
    for candidate in (
        here / ".tools" / "node_modules" / ".bin" / "gemini.cmd",
        here / ".tools" / "node_modules" / ".bin" / "gemini",
    ):
        if candidate.exists():
            return [str(candidate)]
    found = shutil.which(DEFAULT_BINARY)
    return [found] if found else [DEFAULT_BINARY]


PAID_AUTH_TYPES = {"gemini-api-key", "vertex-ai", "api_key"}
# Variables that would silently route a request to a billed project/key.
PAID_ENVIRONMENT = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI")


@dataclass
class Ledger:
    """Per-day request accounting for one Google account."""

    directory: Path
    cap: int = SAFETY_CAP

    @property
    def path(self) -> Path:
        return self.directory / f"usage-{time.strftime('%Y-%m-%d')}.json"

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"date": time.strftime("%Y-%m-%d"), "used": 0, "events": []}
        if not isinstance(data.get("events"), list):
            data["events"] = []
        return data

    def used(self) -> int:
        return int(self._read().get("used", 0))

    def remaining(self) -> int:
        return max(0, self.cap - self.used())

    def charge(self, kind: str, detail: str = "") -> None:
        data = self._read()
        data["used"] = int(data.get("used", 0)) + 1
        data["events"].append(
            {"at": time.strftime("%H:%M:%S"), "kind": kind, "detail": detail[:120]}
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temporary.replace(self.path)

    def refund(self, kind: str) -> None:
        data = self._read()
        data["used"] = max(0, int(data.get("used", 0)) - 1)
        data["events"].append({"at": time.strftime("%H:%M:%S"), "refund": kind})
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")


class QuotaExhausted(RuntimeError):
    """The daily request budget for this account is spent."""


def parse_programs(content: str) -> list[str]:
    """Recover Python sources from a Gemini response.

    Handles the JSON contract that CMN-SR prompts ask for first, then fenced
    code blocks, then an explicit `### PROGRAM` separator.
    """
    programs: list[str] = []
    start, end = content.find("{"), content.rfind("}")
    if 0 <= start < end:
        try:
            payload = json.loads(content[start : end + 1])
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            items = payload.get("programs")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("code"), str):
                        programs.append(item["code"])
                    elif isinstance(item, str):
                        programs.append(item)
    if not programs:
        fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
        programs.extend(block for block in fenced if "def " in block)
    if not programs and PROGRAM_SEPARATOR in content:
        programs.extend(
            part.strip() for part in content.split(PROGRAM_SEPARATOR) if "def " in part
        )
    return [program.strip("\n") for program in programs if program.strip()]


class GeminiProgramGenerator:
    """Free-tier Gemini as the CMN-SR v11 program generator."""

    def __init__(
        self,
        model: str | None = None,
        command: list[str] | None = None,
        context: int = 8192,
        cap: int | None = None,
        state_dir: Path | str | None = None,
        timeout: float = 240.0,
        temperature: float | None = None,
        scratch: Path | str | None = None,
        allow_paid: bool | None = None,
    ) -> None:
        self.model = model or os.environ.get("CMN_GEMINI_MODEL", "auto")
        self.command = list(command) if command else _default_command()
        self.allow_paid = (
            os.environ.get("CMN_ALLOW_PAID") == "1" if allow_paid is None else allow_paid
        )
        self.context = context
        self.timeout = timeout
        self.temperature = temperature
        state = Path(state_dir or os.environ.get("CMN_GEMINI_STATE", ".gemini_state"))
        self.ledger = Ledger(state / "budget", cap or int(os.environ.get("CMN_GEMINI_CAP", SAFETY_CAP)))
        self.cache = state / "cache"
        self.scratch = Path(scratch or state / "scratch")
        self.calls = 0
        self.seconds = 0.0
        self.errors: list[str] = []
        self.response_log: list[dict[str, object]] = []
        self.model_details: dict[str, object] = {}
        self.auth_mode = ""
        self.replayed = 0

    # ------------------------------------------------------------------ setup

    def prepare(self) -> None:
        """Fail fast on a missing binary, missing login, or an empty budget."""
        head = self.command[0]
        if not (Path(head).exists() or shutil.which(head)):
            raise RuntimeError(
                f"Gemini CLI not found ({' '.join(self.command)}). "
                "Install with: npm i --prefix .tools @google/gemini-cli"
            )
        version = subprocess.run(
            [*self.command, "--version"], capture_output=True, text=True, timeout=120
        )
        if version.returncode != 0:
            raise RuntimeError(f"gemini --version failed: {version.stderr[-600:]}")
        self.auth_mode = self._detect_auth_mode()
        if self.auth_mode in PAID_AUTH_TYPES and not self.allow_paid:
            raise RuntimeError(
                f"Refusing to run: Gemini auth type is {self.auth_mode!r}, which can bill a "
                "paid key or Google Cloud project. Use the free Google-account login "
                "(oauth-personal), or set CMN_ALLOW_PAID=1 if you really want paid usage."
            )
        self.model_details = {
            "model": self.model,
            "cli_version": version.stdout.strip(),
            "auth_mode": self.auth_mode or "unknown",
            "command": self.command,
            "paid_usage_allowed": self.allow_paid,
            "free_tier_daily_requests": FREE_TIER_DAILY_REQUESTS,
            "daily_cap": self.ledger.cap,
            "requests_used_today": self.ledger.used(),
            "requests_remaining_today": self.ledger.remaining(),
        }
        self.scratch.mkdir(parents=True, exist_ok=True)
        if self.ledger.remaining() <= 0:
            raise QuotaExhausted(
                f"Daily Gemini budget exhausted ({self.ledger.used()}/{self.ledger.cap}). "
                "Resume after the quota resets."
            )

    def _detect_auth_mode(self) -> str:
        """Classify the auth route, preferring a paid route when env vars force one."""
        if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true"):
            return "vertex-ai"
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini-api-key"
        settings = Path.home() / ".gemini" / "settings.json"
        try:
            data = json.loads(settings.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        selected = data.get("security", {}).get("auth", {}).get("selectedType")
        return str(selected or "")

    def _environment(self) -> dict[str, str]:
        """Child env with paid routes removed unless explicitly allowed."""
        environment = os.environ.copy()
        if not self.allow_paid:
            for name in PAID_ENVIRONMENT:
                environment.pop(name, None)
        return environment

    # ------------------------------------------------------------------ calls

    def _cache_key(self, kind: str, prompt: str, seed: int | None, count: int | None) -> Path:
        digest = hashlib.sha256(
            f"{kind}\x00{self.model}\x00{self.temperature}\x00{seed}\x00{count}\x00{prompt}".encode()
        ).hexdigest()
        return self.cache / f"{digest}.json"

    def _invoke(self, prompt: str, deadline: float | None, kind: str) -> str:
        """One Gemini request. Charges the ledger before sending."""
        if self.ledger.remaining() <= 0:
            raise QuotaExhausted(
                f"Daily Gemini budget exhausted ({self.ledger.cap} requests)"
            )
        command = [
            *self.command,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--approval-mode",
            "plan",
            "--skip-trust",
        ]
        if self.model and self.model != "auto":
            command += ["--model", self.model]
        budget = self.timeout
        if deadline is not None:
            budget = min(budget, max(5.0, deadline - time.perf_counter()))
        self.ledger.charge(kind, prompt[:120])
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=budget,
                cwd=str(self.scratch),  # keep tool access away from research data
                env=self._environment(),  # no paid route unless allowed
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            self.errors.append(f"Gemini timeout after {budget:.0f}s")
            self.response_log.append({"kind": kind, "error": "timeout", "seconds": budget})
            return ""
        except OSError as error:
            self.ledger.refund(kind)  # never reached the service
            self.errors.append(f"{type(error).__name__}: {error}")
            return ""
        finally:
            self.seconds += time.perf_counter() - started
        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            message = (completed.stderr or completed.stdout or "").strip()[-800:]
            self.errors.append(f"exit {completed.returncode}: {message}")
            self.response_log.append(
                {"kind": kind, "exit": completed.returncode, "seconds": elapsed,
                 "stderr_tail": message}
            )
            return ""
        response = ""
        try:
            envelope = json.loads(completed.stdout)
            response = str(envelope.get("response", ""))
            error = envelope.get("error")
            if error:
                self.errors.append(f"provider: {json.dumps(error)[:400]}")
            self.response_log.append(
                {
                    "kind": kind,
                    "seconds": elapsed,
                    "characters": len(response),
                    "tokens": (envelope.get("stats") or {}).get("total_tokens"),
                }
            )
        except ValueError:
            response = completed.stdout
            self.response_log.append(
                {"kind": kind, "seconds": elapsed, "characters": len(response),
                 "format": "raw"}
            )
        return response

    def generate(self, prompt: str, count: int, deadline: float, seed: int) -> list[str]:
        """Generate `count` candidate programs in a single free-tier request."""
        key = self._cache_key("programs", prompt, seed, count)
        if key.exists():
            try:
                cached = json.loads(key.read_text(encoding="utf-8"))
                self.replayed += 1
                self.response_log.append({"kind": "programs", "cache": True, "seed": seed})
                return list(cached.get("programs", []))[:count]
            except (OSError, ValueError):
                pass
        if deadline - time.perf_counter() <= 1.0 or self.ledger.remaining() <= 0:
            return []  # NeSTRSolver tolerates an empty candidate list
        instruction = (
            f"{prompt}\n"
            f"Return JSON only: {{\"programs\":[{{\"code\":\"...\"}}]}} with EXACTLY {count} programs. "
            f"If you cannot satisfy that, return fewer rather than prose."
        )
        self.calls += 1
        content = self._invoke(instruction, deadline, "programs")
        programs = parse_programs(content)[:count]
        if programs:
            self.cache.mkdir(parents=True, exist_ok=True)
            key.write_text(
                json.dumps({"programs": programs, "seed": seed, "count": count}),
                encoding="utf-8",
            )
        return programs

    def ask(self, prompt: str, deadline: float | None = None) -> str:
        """Single free-tier request for critique, scoring, or hypothesis work."""
        if self.ledger.remaining() <= 0:
            return ""
        return self._invoke(prompt, deadline, "ask")

    def unload_owned(self, deadline: float) -> None:
        """Nothing is loaded locally: Gemini is remote."""
        return

    # ------------------------------------------------------------------ batch

    def batch_evaluate(
        self,
        items: list[dict[str, Any]],
        rubric: str,
        per_request: int = 8,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        """Score many items with as few requests as the free tier allows."""
        verdicts: list[dict[str, Any]] = []
        for offset in range(0, len(items), per_request):
            chunk = items[offset : offset + per_request]
            prompt = (
                f"{rubric}\n\n"
                f"Score each item independently. Return JSON "
                f'{{"verdicts":[{{"id":...,"score":0-1,"failure_mode":"...","fix":"..."}}]}}.\n'
                f"Items:\n{json.dumps(chunk, ensure_ascii=False)}"
            )
            key = self._cache_key("batch", prompt, None, None)
            if key.exists():
                try:
                    cached = json.loads(key.read_text(encoding="utf-8"))
                    verdicts.extend(cached.get("verdicts", []))
                    self.replayed += 1
                    continue
                except (OSError, ValueError):
                    pass
            content = self._invoke(prompt, deadline, "batch")
            parsed = _json_object(content)
            chunk_verdicts = parsed.get("verdicts") if isinstance(parsed, dict) else None
            if not isinstance(chunk_verdicts, list):
                self.errors.append("batch response was not a verdict list")
                continue
            self.cache.mkdir(parents=True, exist_ok=True)
            key.write_text(json.dumps({"verdicts": chunk_verdicts}), encoding="utf-8")
            verdicts.extend(chunk_verdicts)
        return verdicts


def _json_object(content: str) -> Any:
    start, end = content.find("{"), content.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(content[start : end + 1])
        except ValueError:
            return None
    return None


def _main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Gemini free-tier backend for CMN-SR")
    parser.add_argument("--smoke", action="store_true", help="send one trivial request")
    parser.add_argument("--stats", action="store_true", help="show today's usage only")
    parser.add_argument("--ask", default="", help="one free-form request")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="allow API-key / Vertex routing (off by default: free tier only)",
    )
    args = parser.parse_args(argv)

    generator = GeminiProgramGenerator(model=args.model, allow_paid=args.allow_paid)
    if args.stats:
        print(json.dumps(generator.ledger._read(), indent=1, ensure_ascii=False)[:2000])
        return 0
    generator.prepare()
    print(json.dumps(generator.model_details, indent=1, ensure_ascii=False))
    if args.smoke:
        answer = generator.ask("Reply with exactly: READY", deadline=time.perf_counter() + 120)
        print(f"--- smoke response ---\n{answer.strip()[:500]}")
        print("--- usage after:", generator.ledger.used(), "/", generator.ledger.cap)
    if args.ask:
        print(generator.ask(args.ask, deadline=time.perf_counter() + 300))
    for error in generator.errors:
        print(f"error: {error}", file=sys.stderr)
    return 0 if not generator.errors else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
