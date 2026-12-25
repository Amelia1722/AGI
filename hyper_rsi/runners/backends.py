"""LLM and Outer Proposer backends (cleanroom: zero static torch/pickle imports)."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from hyper_rsi.runners.common import query_nvidia_smi_snapshot, wait_for_gpu_settle


def _utf8_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fence_python(code: str) -> str:
    stripped = code.strip()
    if "```" in stripped:
        return stripped
    return f"```python\n{stripped}\n```"


class MockLLMBackend:
    """Deterministic CPU-only mock LLM backend implementing LLMBackendProtocol."""

    def __init__(
        self,
        *,
        task_solutions: dict[str, str] | None = None,
        default_code: str = "",
        pass_indices: set[int] | None = None,
        trunc_indices: set[int] | None = None,
        output_tokens: int = 64,
        prompt_tokens: int = 128,
        wall_ms: float = 5.0,
        cache_hit: bool = False,
    ) -> None:
        self._task_solutions: dict[str, str] = dict(task_solutions or {})
        self._default_code: str = str(default_code)
        self._pass_indices: set[int] | None = (
            set(pass_indices) if pass_indices is not None else None
        )
        self._trunc_indices: set[int] | None = (
            set(trunc_indices) if trunc_indices is not None else None
        )
        self._output_tokens: int = int(output_tokens)
        self._prompt_tokens: int = int(prompt_tokens)
        self._wall_ms: float = float(wall_ms)
        self._cache_hit: bool = bool(cache_hit)
        self._call_count: int = 0
        self.peak_process_allocated_mib: float = 0.0
        self.peak_gpu_total_mib: float = 0.0
        self.rpc_errors: int = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        call_idx = self._call_count
        self._call_count += 1

        matched_code: str | None = None
        for key, sol in self._task_solutions.items():
            if key and key in prompt:
                matched_code = sol
                break

        should_pass = self._pass_indices is None or (call_idx in self._pass_indices)
        if should_pass:
            code = matched_code if matched_code is not None else self._default_code
        else:
            code = "class Solution:\n    pass\n"

        truncated = bool(
            self._trunc_indices is not None and (call_idx in self._trunc_indices)
        )
        finish_reason = "length" if truncated else "stop"
        text = _fence_python(code) if code else ""

        return {
            "text": text,
            "finish_reason": finish_reason,
            "truncated": truncated,
            "prompt_tokens": self._prompt_tokens,
            "output_tokens": self._output_tokens,
            "wall_ms": self._wall_ms,
            "cache_hit": self._cache_hit,
        }

    def close(self) -> None:
        return None


class MockOuterBackend:
    """Deterministic CPU-only mock Outer Proposer backend implementing OuterBackendProtocol."""

    def __init__(
        self,
        responses: list[dict[str, Any]]
        | Callable[[str, dict[str, Any], int], dict[str, Any]],
    ) -> None:
        self._responses = responses
        self._call_count: int = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        call_idx = self._call_count
        self._call_count += 1

        if callable(self._responses):
            raw = dict(self._responses(prompt, params, call_idx))
        else:
            if call_idx < len(self._responses):
                raw = dict(self._responses[call_idx])
            elif self._responses:
                raw = dict(self._responses[-1])
            else:
                raw = {"text": "", "output_tokens": 0, "wall_ms": 1.0}

        text = str(raw.get("text", ""))
        raw.setdefault("tool_call_count", 0)
        raw.setdefault("tool_calls", [])
        raw.setdefault("output_tokens", max(0, len(text.split())))
        raw.setdefault("wall_ms", 5.0)
        if raw.get("prompt_sha256") is None:
            raw["prompt_sha256"] = _utf8_sha256(prompt)
        if raw.get("response_sha256") is None:
            raw["response_sha256"] = _utf8_sha256(text)
        return raw

    def close(self) -> None:
        return None


_HF_NF4_WORKER_SCRIPT: str = r'''
import gc
import json
import sys
import time

def _main():
    init_line = sys.stdin.readline()
    if not init_line:
        return
    cfg = json.loads(init_line)
    model_id = cfg["model_id"]
    default_max_new_tokens = int(cfg.get("max_new_tokens", 1024))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        use_safetensors=True,
        trust_remote_code=False,
    )
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "shutdown":
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break
        prompt = str(req.get("prompt", ""))
        params = req.get("params") or {}
        max_new = int(params.get("max_new_tokens", default_max_new_tokens))
        temp = float(params.get("temperature", 0.0))

        t0 = time.perf_counter()
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = prompt
        inputs = tokenizer([rendered], return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs = {
            "max_new_tokens": max_new,
            "do_sample": temp > 0.0,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temp > 0.0:
            gen_kwargs["temperature"] = temp

        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0][prompt_tokens:]
        output_tokens = int(new_ids.shape[-1])
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        truncated = bool(output_tokens >= max_new)
        finish_reason = "length" if truncated else "stop"
        wall_ms = (time.perf_counter() - t0) * 1000.0
        peak_mib = 0.0
        peak_reserved_mib = 0.0
        gpu_total_used_mib = 0.0
        if torch.cuda.is_available():
            peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            peak_reserved_mib = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
            free_b, total_b = torch.cuda.mem_get_info()
            gpu_total_used_mib = float((total_b - free_b) / (1024.0 * 1024.0))
        del inputs, out_ids, new_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        resp = {
            "text": text,
            "finish_reason": finish_reason,
            "truncated": truncated,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "wall_ms": wall_ms,
            "cache_hit": False,
            "peak_process_allocated_mib": peak_mib,
            "peak_process_reserved_mib": peak_reserved_mib,
            "gpu_total_used_mib": gpu_total_used_mib,
        }
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    _main()
'''


class HFNF4SubprocessLLMBackend:
    """Isolated child-process 4-bit NF4 HuggingFace backend (zero static torch import)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        max_new_tokens: int = 1024,
        vram_profile: str = "nf4_frozen",
    ) -> None:
        self._model_id = str(model_id)
        self._max_new_tokens = int(max_new_tokens)
        self._vram_profile = str(vram_profile)
        self._proc: subprocess.Popen[str] | None = None
        self._pre_spawn_gpu_mib: float | None = None
        self.subprocess_vram_deltas_mib: list[float] = []
        self.last_post_close_gpu_snapshot: dict[str, Any] | None = None
        self.peak_process_allocated_mib: float = 0.0
        self.peak_process_reserved_mib: float = 0.0
        self.peak_gpu_total_mib: float = 0.0
        self.rpc_errors: int = 0

    @property
    def vram_delta_median_mib(self) -> float:
        if not self.subprocess_vram_deltas_mib:
            return 0.0
        return float(statistics.median(self.subprocess_vram_deltas_mib))

    @property
    def vram_delta_abs_median_mib(self) -> float:
        if not self.subprocess_vram_deltas_mib:
            return 0.0
        return float(statistics.median(abs(d) for d in self.subprocess_vram_deltas_mib))

    def _sample_resident_gpu_total(self, worker_reported_mib: float = 0.0) -> None:
        smi = query_nvidia_smi_snapshot()
        smi_used = float(smi.get("gpu_total_used_mib", 0.0))
        self.peak_gpu_total_mib = max(
            self.peak_gpu_total_mib,
            float(worker_reported_mib),
            smi_used,
            self.peak_process_reserved_mib,
            self.peak_process_allocated_mib,
        )

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        pre_snap = query_nvidia_smi_snapshot()
        self._pre_spawn_gpu_mib = float(pre_snap["gpu_total_used_mib"])
        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [sys.executable, "-B", "-X", "utf8", "-c", _HF_NF4_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        init_payload = {
            "model_id": self._model_id,
            "max_new_tokens": self._max_new_tokens,
            "vram_profile": self._vram_profile,
        }
        self._proc.stdin.write(json.dumps(init_payload) + "\n")
        self._proc.stdin.flush()
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            self.rpc_errors += 1
            stderr_txt = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"HF NF4 worker failed to start: {stderr_txt[-500:]}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            self.rpc_errors += 1
            self.close()
            raise RuntimeError(f"HF NF4 worker unexpected init response: {ready}")
        self._sample_resident_gpu_total()

    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req = {"prompt": str(prompt), "params": dict(params or {})}
        try:
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
            if not resp_line:
                self.rpc_errors += 1
                raise RuntimeError("HF NF4 worker closed stdout unexpectedly")
            resp = json.loads(resp_line)
        except Exception:
            self.rpc_errors += 1
            raise

        peak_mib = float(resp.get("peak_process_allocated_mib", 0.0))
        if peak_mib > self.peak_process_allocated_mib:
            self.peak_process_allocated_mib = peak_mib
        peak_res_mib = float(resp.get("peak_process_reserved_mib", 0.0))
        if peak_res_mib > self.peak_process_reserved_mib:
            self.peak_process_reserved_mib = peak_res_mib
        self._sample_resident_gpu_total(float(resp.get("gpu_total_used_mib", 0.0)))
        return {
            "text": str(resp.get("text", "")),
            "finish_reason": str(resp.get("finish_reason", "stop")),
            "truncated": bool(resp.get("truncated", False)),
            "prompt_tokens": int(resp.get("prompt_tokens", 0)),
            "output_tokens": int(resp.get("output_tokens", 0)),
            "wall_ms": float(resp.get("wall_ms", 0.0)),
            "cache_hit": bool(resp.get("cache_hit", False)),
            "peak_process_allocated_mib": peak_mib,
            "peak_gpu_total_mib": self.peak_gpu_total_mib,
        }

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        pre_mib = self._pre_spawn_gpu_mib
        self._pre_spawn_gpu_mib = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=10.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
        post_snap = wait_for_gpu_settle()
        self.last_post_close_gpu_snapshot = post_snap
        if pre_mib is not None:
            post_mib = float(post_snap.get("gpu_total_used_mib", 0.0))
            self.subprocess_vram_deltas_mib.append(post_mib - float(pre_mib))


_FORBIDDEN_OUTER_PARAM_KEYS: tuple[str, ...] = (
    "tools",
    "functions",
    "tool_choice",
    "messages",
    "history",
)


class HTTPStatelessOuterBackend:
    """Pure stdlib stateless tool-free HTTP Outer Proposer client."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        api_key_env: str = "OPENAI_API_KEY",
        model: str = "gpt-4o-mini",
        timeout_s: float = 120.0,
    ) -> None:
        self._endpoint_url = str(endpoint_url)
        self._api_key_env = str(api_key_env)
        self._model = str(model)
        self._timeout_s = float(timeout_s)

    def generate(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        eff_params = dict(params or {})
        for forbidden in _FORBIDDEN_OUTER_PARAM_KEYS:
            if eff_params.get(forbidden):
                raise ValueError(
                    f"Forbidden param {forbidden!r} in stateless HTTPStatelessOuterBackend"
                )

        body: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "temperature": float(eff_params.get("temperature", 0.2)),
        }
        if "max_tokens" in eff_params:
            body["max_tokens"] = int(eff_params["max_tokens"])

        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self._api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            self._endpoint_url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw_bytes = resp.read()
        except urllib.error.URLError as exc:
            raise RuntimeError(f"HTTP outer request failed: {exc}") from exc
        wall_ms = (time.perf_counter() - t0) * 1000.0

        data = json.loads(raw_bytes.decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("HTTP outer response contained no choices")
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        func_call = msg.get("function_call")
        if tool_calls or func_call:
            raise RuntimeError(
                "HTTP outer response violated tool-free isolation (tool_calls present)"
            )
        text = str(msg.get("content") or "")
        usage = data.get("usage") or {}
        output_tokens = int(usage.get("completion_tokens", len(text.split())))

        return {
            "text": text,
            "prompt_sha256": _utf8_sha256(str(prompt)),
            "response_sha256": _utf8_sha256(text),
            "tool_call_count": 0,
            "tool_calls": [],
            "output_tokens": output_tokens,
            "wall_ms": float(wall_ms),
        }

    def close(self) -> None:
        return None
