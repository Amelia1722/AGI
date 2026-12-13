"""VRAM-Guarded Local Ollama HTTP Client for Phase M2-v5 1st-Order Free Python Generation.

Strictly enforces `.ai/SPEC.md` hardware constraints:
- NVIDIA GeForce RTX 3080 peak VRAM cap <= 5,632 MiB checked via `nvidia-smi` before and after
  calls (`VRAMCapExceededError` raised immediately on violation).
- Pure Python stdlib (`urllib.request`, `subprocess`, `json`) — zero external dependencies.
- Reproducible `seed`, `temperature`, `num_predict`, and optional `num_gpu` layer cap.
"""
from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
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
        self.peak_vram_mib: int = 0
        self.total_calls: int = 0

    def _check_vram(self, phase: str) -> None:
        used = query_gpu_vram_mib()
        if used is not None:
            if used > self.peak_vram_mib:
                self.peak_vram_mib = used
            if used > self.vram_cap_mib:
                raise VRAMCapExceededError(
                    f"GPU VRAM cap exceeded ({phase}): {used} MiB > {self.vram_cap_mib} MiB"
                )

    def __call__(self, prompt: str, step_idx: int, seed: int) -> str:
        _ = step_idx
        self._check_vram("pre_call")
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "seed": int(seed),
        }
        if self.num_gpu is not None:
            options["num_gpu"] = int(self.num_gpu)

        clean_prompt = str(prompt).encode("utf-8", errors="ignore").decode("utf-8")
        if len(clean_prompt) > 8500:
            clean_prompt = clean_prompt[:8500]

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
        self._check_vram("post_call")
        return str(body.get("response", ""))
