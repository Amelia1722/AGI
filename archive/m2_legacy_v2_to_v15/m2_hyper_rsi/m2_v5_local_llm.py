"""VRAM-Guarded Local Ollama HTTP Client for Phase M2-v5 1st-Order Free Python Generation.

Strictly enforces `.ai/SPEC.md` hardware constraints:
- NVIDIA GeForce RTX 3080 peak VRAM cap <= 5,632 MiB checked via `nvidia-smi` before and after
  calls (`VRAMCapExceededError` raised immediately on violation).
- Pure Python stdlib (`urllib.request`, `subprocess`, `json`) — zero external dependencies.
- Reproducible `seed`, `temperature`, `num_predict`, and optional `num_gpu` layer cap.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

VRAM_CAP_MIB = 5632


class VRAMCapExceededError(RuntimeError):
    """Raised when GPU VRAM usage exceeds `.ai/SPEC.md` 5,632 MiB safety cap."""


def query_gpu_vram_mib() -> int | None:
    """Return current GPU memory used in MiB via nvidia-smi, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first = (proc.stdout or "").strip().splitlines()[0].strip()
        return int(first)
    except Exception:
        return None


class LocalOllamaProposer:
    """Reproducible, VRAM-guarded local Ollama proposer for 1st-order Python program synthesis."""

    def __init__(
        self,
        model: str = "qwen3.5:4b",
        *,
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        temperature: float = 0.2,
        num_predict: int = 320,
        num_ctx: int = 2048,
        num_gpu: int | None = 22,
        timeout_sec: float = 120.0,
        vram_cap_mib: int = VRAM_CAP_MIB,
        think: bool = False,
        keep_alive: str = "15m",
        stop: list[str] | tuple[str, ...] | None = None,
        cache_enabled: bool = False,
        cache_path: str | Path | None = None,
        vram_check_interval: int = 1,
    ) -> None:
        self.model = str(model)
        self.endpoint = str(endpoint)
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.num_gpu = num_gpu
        self.timeout_sec = float(timeout_sec)
        self.vram_cap_mib = int(vram_cap_mib)
        self.think = bool(think)
        self.keep_alive = str(keep_alive)
        self.stop: list[str] | None = [str(s) for s in stop] if stop else None
        self.cache_enabled: bool = bool(cache_enabled or cache_path is not None)
        self.cache_path: Path | None = Path(cache_path) if cache_path is not None else None
        self.vram_check_interval: int = max(1, int(vram_check_interval))
        self.peak_vram_mib: int = 0
        self.total_calls: int = 0
        self.cache_hits: int = 0
        self.live_calls: int = 0
        self.total_eval_tokens: int = 0
        self.total_eval_duration_ns: int = 0
        self._cache: dict[str, str] = {}
        if self.cache_path is not None and self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = {str(k): str(v) for k, v in loaded.items()}
            except Exception:
                self._cache = {}

    def _make_cache_key(self, clean_prompt: str, seed: int, temp: float) -> str:
        key_obj = {
            "model": self.model,
            "temperature": float(temp),
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "num_gpu": self.num_gpu,
            "think": self.think,
            "stop": list(self.stop) if self.stop else None,
            "seed": int(seed),
            "prompt": clean_prompt,
        }
        raw = json.dumps(key_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(self.cache_path))

    def _check_vram(self, phase: str) -> None:
        used = query_gpu_vram_mib()
        if used is not None:
            if used > self.peak_vram_mib:
                self.peak_vram_mib = used
            if used > self.vram_cap_mib:
                raise VRAMCapExceededError(
                    f"GPU VRAM cap exceeded ({phase}): {used} MiB > {self.vram_cap_mib} MiB"
                )

    def __call__(self, prompt: str, step_idx: int, seed: int, *, temperature_override: float | None = None) -> str:
        _ = step_idx
        eff_temp = self.temperature if temperature_override is None else float(temperature_override)
        clean_prompt = str(prompt).encode("utf-8", errors="ignore").decode("utf-8")
        if len(clean_prompt) > 8500:
            clean_prompt = clean_prompt[:8500]

        cache_key = ""
        if self.cache_enabled:
            cache_key = self._make_cache_key(clean_prompt, seed, eff_temp)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.total_calls += 1
                self.cache_hits += 1
                return cached

        should_check_vram = (self.live_calls == 0) or (self.live_calls % self.vram_check_interval == 0)
        if should_check_vram:
            self._check_vram("pre_call")
        options: dict[str, Any] = {
            "temperature": eff_temp,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "seed": int(seed),
        }
        if self.num_gpu is not None:
            options["num_gpu"] = int(self.num_gpu)
        if self.stop:
            options["stop"] = list(self.stop)

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": clean_prompt,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        body: dict[str, Any] = {}
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                err_txt = ""
                try:
                    err_txt = exc.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    pass
                if attempt == 0 and len(clean_prompt) > 4000:
                    clean_prompt = clean_prompt[:4000]
                    payload["prompt"] = clean_prompt
                    req = urllib.request.Request(
                        self.endpoint,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    continue
                if attempt == 1:
                    body = {"response": f"# http_error:{exc.code}:{err_txt}"}
        self.total_calls += 1
        self.live_calls += 1
        self.total_eval_tokens += int(body.get("eval_count") or 0)
        self.total_eval_duration_ns += int(body.get("eval_duration") or 0)
        if should_check_vram:
            self._check_vram("post_call")
        resp_text = str(body.get("response", ""))
        if self.stop and body.get("done_reason") == "stop" and resp_text.count("```") == 1:
            resp_text = resp_text.rstrip() + "\n```"
        if self.cache_enabled and cache_key and not resp_text.startswith("# http_error:"):
            self._cache[cache_key] = resp_text
            self._save_cache()
        return resp_text
