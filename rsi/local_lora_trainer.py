"""NEURO-RSI Phase R1-SOAR / R2 Layer 4 — Pure-PyTorch Fixed-Base Offline LoRA Trainer (`rsi/local_lora_trainer.py`).

Implements self-contained bf16 and optional NF4 4-bit (`bitsandbytes`) LoRA fine-tuning on RTX 3080
(10 GB VRAM) using `torch` + `transformers` + `safetensors` (ZERO `peft`, ZERO `pickle`):
- `PureTorchLoRALinear`: wraps frozen base `nn.Linear` (including 4-bit `uint8` quantized linear layers)
  with trainable low-rank adapters `A`, `B` and `lora_scale` (`set_lora_scale(model, 0.0)` disables LoRA
  with 0 MiB extra VRAM for exact reference policy `pi_ref` evaluation).
- **Fixed-Base Principle (SPEC §1 Prohibition #2)**: EVERY distillation run starts fresh from the
  immutable frozen base model (double-wrapping is explicitly forbidden).
- **Zero-`pickle` Persistence**: adapter weights are stored/loaded strictly via
  `safetensors.torch.save_file` / `load_file` with SHA-256 verification in `adapter_config.json`.
  `pickle`, `torch.save`, and `torch.load` are NEVER used.
- **Exclusive GPU VRAM Hygiene (SPEC §3.1)**: explicitly unloads all Ollama models (`ollama ps == 0 MB`)
  before loading PyTorch weights, enables gradient checkpointing + Chunked CE + gradient accumulation to keep
  Peak Process VRAM `<= 5.5 GB`, and cleanly releases CUDA memory on exit.

ZERO `app/` imports, ZERO `pickle`, ZERO `torch.save`/`torch.load`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import httpx
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DEFAULT_SYSTEM_PROMPT: str = (
    "You are a precise Python algorithm engineer. "
    "Respond ONLY with valid, self-contained Python code inside a single ```python ... ``` fenced code block."
)

REASONED_SOLVER_SYSTEM_PROMPT: str = (
    "You are a mathematical algorithm synthesis engine. "
    "First write a concise 3-6 line analysis computing finite differences, invariants, or recurrences from the examples. "
    "Then output exactly one ```python ... ``` code block defining `def solve(x):` (reusing `concept_lib` helpers when provided). "
    "Stop immediately after the closing ```."
)


def _decode_preserving_think(tokenizer: Any, tok_ids: Any) -> str:
    """Decode generated tokens while preserving `<think>` / `</think>` tags and stripping chat/EOS/PAD tokens."""
    txt = tokenizer.decode(tok_ids, skip_special_tokens=False)
    for tok in (
        getattr(tokenizer, "eos_token", None),
        getattr(tokenizer, "pad_token", None),
        getattr(tokenizer, "bos_token", None),
        "<|im_end|>",
        "<|im_start|>",
        "<|endoftext|>",
    ):
        if isinstance(tok, str) and tok and tok not in ("<think>", "</think>"):
            txt = txt.replace(tok, "")
    return txt


def _has_closed_code_fence(
    text: str,
    *,
    require_solve: bool = True,
    require_after_think: bool = False,
) -> bool:
    """Return True iff `text` contains a complete closed markdown fence (optionally strictly after `</think>`)."""
    target = text
    if require_after_think:
        if "</think>" not in target:
            return False
        target = target.split("</think>")[-1]
    idx = target.find("```")
    while idx != -1:
        nl = target.find("\n", idx + 3)
        if nl == -1:
            return False
        close = target.find("```", nl + 1)
        if close == -1:
            return False
        body = target[nl + 1 : close]
        if (not require_solve and body.strip()) or ("def solve" in body):
            return True
        idx = target.find("```", close + 3)
    return False


def _has_closed_solve_fence(text: str) -> bool:
    """Return True iff `text` contains a complete closed markdown fence defining `def solve`."""
    return _has_closed_code_fence(text, require_solve=True, require_after_think=False)


def _make_closed_fence_stopping_criteria(
    tokenizer: Any,
    prompt_len: int,
    eos_token_id: int | None,
    *,
    check_every: int = 12,
    require_after_think: bool = False,
    require_solve: bool = True,
) -> Any:
    """Create a low-sync Transformers StoppingCriteria checking every `check_every` tokens via one batched CPU copy."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    stride = max(1, int(check_every))
    think_close_id: int | None = None
    if require_after_think and hasattr(tokenizer, "encode"):
        try:
            enc_tc = tokenizer.encode("</think>", add_special_tokens=False)
            if isinstance(enc_tc, list) and len(enc_tc) == 1:
                think_close_id = int(enc_tc[0])
        except Exception:
            think_close_id = None

    class _ClosedFenceCriteria(StoppingCriteria):
        def __init__(self) -> None:
            self._done: list[bool] | None = None
            self.sync_calls: int = 0

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            bs = int(input_ids.shape[0])
            if self._done is None or len(self._done) != bs:
                self._done = [False] * bs
            gen_len = int(input_ids.shape[1]) - prompt_len
            if gen_len <= 0 or (gen_len % stride) != 0:
                return False
            self.sync_calls += 1
            # Single batched GPU->CPU transfer every `stride` tokens (zero per-token `.item()` stalls)
            rows_cpu = input_ids[:, prompt_len:].detach().cpu().tolist()
            eos_int = int(eos_token_id) if eos_token_id is not None else None
            for row, tok_list in enumerate(rows_cpu):
                if self._done[row]:
                    continue
                if eos_int is not None and eos_int in tok_list:
                    self._done[row] = True
                    continue
                if require_after_think and think_close_id is not None:
                    if think_close_id not in tok_list:
                        continue
                    tc_pos = tok_list.index(think_close_id)
                    tail_txt = tokenizer.decode(tok_list[tc_pos + 1 :], skip_special_tokens=True)
                    if _has_closed_code_fence(tail_txt, require_solve=require_solve, require_after_think=False):
                        self._done[row] = True
                    continue
                if require_after_think:
                    txt = _decode_preserving_think(tokenizer, tok_list)
                else:
                    txt = tokenizer.decode(tok_list, skip_special_tokens=True)
                if _has_closed_code_fence(
                    txt,
                    require_solve=require_solve,
                    require_after_think=require_after_think,
                ):
                    self._done[row] = True
            return all(self._done)

    return StoppingCriteriaList([_ClosedFenceCriteria()])


try:
    from transformers import LogitsProcessor as _HFLogitsProcessor
except Exception:  # pragma: no cover - fallback when transformers unavailable
    class _HFLogitsProcessor:  # type: ignore[no-redef]
        pass


class ThinkingBudgetLogitsProcessor(_HFLogitsProcessor):
    """Per-row on-device Thinking Budget Forcing LogitsProcessor (RFC_R2D v1.1 §2.4).

    Tracks each batch row's `</think>` closure purely on-device (ZERO per-step `.item()` CUDA sync).
    Rows that already emitted `think_close_token_id` naturally are never modified.
    Unclosed rows reaching `gen_steps >= max_thinking_tokens` are forced to emit `think_close_token_id`
    (and optionally `newline_token_id` on the next step, <= 2 steps total), then return to normal sampling.
    """

    def __init__(
        self,
        prompt_len: int,
        max_thinking_tokens: int,
        think_close_token_id: int,
        newline_token_id: int | None = None,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.max_thinking_tokens = max(1, int(max_thinking_tokens))
        self.think_close_token_id = int(think_close_token_id)
        self.newline_token_id = int(newline_token_id) if newline_token_id is not None else None
        self._closed: torch.Tensor | None = None
        self._force_stage: torch.Tensor | None = None
        self._forced_any: torch.Tensor | None = None

    @property
    def forced_count(self) -> int:
        """Number of batch rows where forced `</think>` injection fired (call once AFTER generate)."""
        if self._forced_any is None:
            return 0
        return int(self._forced_any.sum().item())

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bs = int(input_ids.shape[0])
        gen_steps = int(input_ids.shape[1]) - self.prompt_len
        if self._closed is None or int(self._closed.shape[0]) != bs or self._closed.device != scores.device:
            self._closed = torch.zeros(bs, dtype=torch.bool, device=scores.device)
            self._force_stage = torch.zeros(bs, dtype=torch.long, device=scores.device)
            self._forced_any = torch.zeros(bs, dtype=torch.bool, device=scores.device)

        assert self._force_stage is not None and self._forced_any is not None

        if gen_steps > 0:
            last_tok = input_ids[:, -1].to(scores.device)
            self._closed = self._closed | (last_tok == self.think_close_token_id)

        # Before thinking budget is reached, or after <=2-step forcing window completes, never modify scores
        if gen_steps < self.max_thinking_tokens or gen_steps >= self.max_thinking_tokens + 2:
            return scores

        need_nl = (
            (self._force_stage == 1)
            if self.newline_token_id is not None
            else torch.zeros(bs, dtype=torch.bool, device=scores.device)
        )
        need_close = (~self._closed) & (self._force_stage == 0)

        out = scores
        if self.newline_token_id is not None:
            nl_row = torch.full_like(out, float("-inf"))
            nl_row[:, self.newline_token_id] = 0.0
            out = torch.where(need_nl.unsqueeze(1), nl_row, out)
            self._force_stage = torch.where(need_nl, torch.full_like(self._force_stage, 2), self._force_stage)

        close_row = torch.full_like(out, float("-inf"))
        close_row[:, self.think_close_token_id] = 0.0
        out = torch.where(need_close.unsqueeze(1), close_row, out)

        self._closed = self._closed | need_close
        self._forced_any = self._forced_any | need_close
        next_stage = 1 if self.newline_token_id is not None else 2
        self._force_stage = torch.where(
            need_close, torch.full_like(self._force_stage, next_stage), self._force_stage
        )
        return out


def _make_thinking_budget_logits_processor(
    tokenizer: Any,
    prompt_len: int,
    max_thinking_tokens: int,
) -> tuple[Any, ThinkingBudgetLogitsProcessor | None]:
    """Build a `LogitsProcessorList` wrapping `ThinkingBudgetLogitsProcessor` when tokenizer has `</think>` ID."""
    from transformers import LogitsProcessorList

    think_close_id: int | None = None
    newline_id: int | None = None
    if hasattr(tokenizer, "encode"):
        try:
            enc_tc = tokenizer.encode("</think>", add_special_tokens=False)
            if isinstance(enc_tc, list) and len(enc_tc) == 1:
                think_close_id = int(enc_tc[0])
        except Exception:
            think_close_id = None
        try:
            enc_nl = tokenizer.encode("\n", add_special_tokens=False)
            if isinstance(enc_nl, list) and len(enc_nl) >= 1:
                newline_id = int(enc_nl[-1])
        except Exception:
            newline_id = None
    if think_close_id is None:
        return None, None
    proc = ThinkingBudgetLogitsProcessor(
        prompt_len=prompt_len,
        max_thinking_tokens=max_thinking_tokens,
        think_close_token_id=think_close_id,
        newline_token_id=newline_id,
    )
    return LogitsProcessorList([proc]), proc


def format_chat_prompt(
    tokenizer: Any,
    user_prompt: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    enable_thinking: bool | None = None,
) -> tuple[str, bool]:
    """Apply the tokenizer's native chat template when available (with optional hybrid `enable_thinking` toggle).

    Returns `(formatted_prompt_text, used_chat_template)`.
    """
    chat_tmpl = getattr(tokenizer, "chat_template", None)
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if chat_tmpl and callable(apply_fn):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if enable_thinking is not None:
            try:
                rendered = apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(enable_thinking),
                )
                if isinstance(rendered, str) and rendered:
                    return rendered, True
            except TypeError:
                pass
            except Exception:
                pass
        try:
            rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True)
            if isinstance(rendered, str) and rendered:
                return rendered, True
        except Exception:
            pass
    return user_prompt, False


def compute_effective_steps(
    num_examples: int,
    steps: int,
    grad_accum: int,
    max_epochs: float | None = 2.0,
) -> tuple[int, float]:
    """Cap effective optimizer steps to `max_epochs` so small replay sets never overfit (P0-B)."""
    n = max(1, int(num_examples))
    accum = max(1, int(grad_accum))
    req = max(1, int(steps))
    if max_epochs is not None and float(max_epochs) > 0.0:
        cap = max(4, int(math.ceil(n * float(max_epochs) / float(accum))))
        eff = min(req, cap)
    else:
        eff = req
    eff = max(1, eff)
    approx_epochs = round((eff * accum) / float(n), 3)
    return eff, approx_epochs


# ==============================================================================
# 1. Exclusive GPU VRAM & Ollama Unload Hygiene
# ==============================================================================


def read_nvidia_smi_vram_mb() -> float:
    """Query current GPU total used memory in MiB via `nvidia-smi` (-1.0 if unavailable)."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            return float(p.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return -1.0


def unload_all_ollama_models(host: str | None = None) -> dict[str, Any]:
    """Unload ALL currently loaded Ollama models (`keep_alive=0`) so PyTorch has exclusive GPU VRAM."""
    base = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    unloaded: list[str] = []
    try:
        r = httpx.get(f"{base}/api/ps", timeout=5.0)
        if r.status_code != 200:
            return {"ollama_reachable": False, "unloaded_models": [], "ollama_ps_vram_mb": -1.0}
        models = r.json().get("models", [])
        for m in models:
            mname = str(m.get("name") or m.get("model") or "").strip()
            if not mname:
                continue
            try:
                httpx.post(
                    f"{base}/api/generate",
                    json={"model": mname, "prompt": "", "keep_alive": 0, "stream": False},
                    timeout=15.0,
                )
                unloaded.append(mname)
            except Exception:
                pass
        if unloaded:
            time.sleep(0.4)
        r2 = httpx.get(f"{base}/api/ps", timeout=5.0)
        after_mb = 0.0
        if r2.status_code == 200:
            after_models = r2.json().get("models", [])
            after_mb = round(sum(float(m.get("size_vram", 0)) for m in after_models) / (1024.0 * 1024.0), 1)
        return {"ollama_reachable": True, "unloaded_models": unloaded, "ollama_ps_vram_mb": after_mb}
    except Exception:
        return {"ollama_reachable": False, "unloaded_models": [], "ollama_ps_vram_mb": -1.0}


def release_torch_cuda_memory() -> None:
    """Deterministically release Python GC & PyTorch CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


# ==============================================================================
# 2. Pure-PyTorch LoRA Linear Layer & Fixed-Base Injector
# ==============================================================================


class PureTorchLoRALinear(nn.Module):
    """Frozen base `nn.Linear` (fp/bf16 or 4-bit uint8) wrapped with pure-PyTorch trainable `A` and `B`."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"PureTorchLoRALinear requires nn.Linear, got {type(base_layer).__name__}")
        if rank <= 0:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")

        self.base_layer = base_layer
        if getattr(self.base_layer.weight, "requires_grad", False):
            self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None and getattr(self.base_layer.bias, "requires_grad", False):
            self.base_layer.bias.requires_grad_(False)

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.lora_scale: float = 1.0
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        w_dtype = base_layer.weight.dtype
        device = base_layer.weight.device
        if w_dtype.is_floating_point:
            lora_dtype = w_dtype
        elif device.type == "cuda" and torch.cuda.is_bf16_supported():
            lora_dtype = torch.bfloat16
        else:
            lora_dtype = torch.float32

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=lora_dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=lora_dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        # Non-persistent eval inference cache (excluded from state_dict & safetensors)
        self._eval_b_scaled: torch.Tensor | None = None
        self._eval_b_scale: float | None = None
        self._eval_b_version: int = -1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.lora_scale == 0.0:
            return base_out
        if not self.training:
            scale_f = self.scaling * float(self.lora_scale)
            b_ver = int(self.lora_B._version)
            b_scaled = self._eval_b_scaled
            if (
                b_scaled is None
                or self._eval_b_scale != scale_f
                or self._eval_b_version != b_ver
                or b_scaled.device != self.lora_B.device
                or b_scaled.dtype != self.lora_A.dtype
            ):
                b_scaled = (self.lora_B.detach() * scale_f).to(self.lora_A.dtype)
                self._eval_b_scaled = b_scaled
                self._eval_b_scale = scale_f
                self._eval_b_version = b_ver
            x_in = x if x.dtype == self.lora_A.dtype else x.to(self.lora_A.dtype)
            lora_out = F.linear(F.linear(x_in, self.lora_A), b_scaled)
            if lora_out.dtype != base_out.dtype:
                lora_out = lora_out.to(base_out.dtype)
            if not torch.is_grad_enabled() and base_out._base is None:
                return base_out.add_(lora_out)
            return base_out + lora_out
        if self._eval_b_scaled is not None:
            self._eval_b_scaled = None
            self._eval_b_scale = None
            self._eval_b_version = -1
        x_d = self.dropout(x)
        if x_d.dtype != self.lora_A.dtype:
            x_d = x_d.to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_d, self.lora_A), self.lora_B) * (self.scaling * float(self.lora_scale))
        if lora_out.dtype != base_out.dtype:
            lora_out = lora_out.to(base_out.dtype)
        return base_out + lora_out


def set_lora_scale(model: nn.Module, scale: float) -> int:
    """Set `lora_scale` on all `PureTorchLoRALinear` modules (0.0 yields exact base output at 0 MiB extra VRAM)."""
    count = 0
    val = float(scale)
    for mod in model.modules():
        if isinstance(mod, PureTorchLoRALinear):
            mod.lora_scale = val
            count += 1
    return count


def inject_lora_adapters(
    model: nn.Module,
    *,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> dict[str, Any]:
    """Freeze a clean base model and wrap matching `nn.Linear` projections with fresh `PureTorchLoRALinear`.

    Enforces the Fixed-Base Principle: raises `RuntimeError` if any `PureTorchLoRALinear` is already
    present (preventing unbounded sequential LoRA stacking/overwriting).
    """
    for name, mod in model.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            raise RuntimeError(
                f"Fixed-base violation: module `{name}` already contains PureTorchLoRALinear; "
                "re-initialize from frozen base model before training."
            )

    # Freeze all floating-point base weights (safely skip non-floating-point quantized Params4bit)
    for p in model.parameters():
        if p.requires_grad:
            p.requires_grad_(False)

    target_set = set(target_modules)
    replaced: list[str] = []

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for child_name, child_mod in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child_mod, nn.Linear) and child_name in target_set:
                wrapped = PureTorchLoRALinear(child_mod, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, child_name, wrapped)
                replaced.append(full_name)
            else:
                _recurse(child_mod, full_name)

    _recurse(model, "")
    if not replaced:
        raise ValueError(f"No nn.Linear modules matched target_modules={sorted(target_set)}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "replaced_modules": replaced,
        "num_lora_layers": len(replaced),
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_ratio": round(trainable / max(1, total), 6),
        "rank": int(rank),
        "alpha": float(alpha),
        "target_modules": list(target_modules),
    }


# ==============================================================================
# 3. Zero-`pickle` `safetensors` Adapter Save / Load + SHA-256 Verification
# ==============================================================================


def save_lora_adapter_safetensors(
    model: nn.Module,
    output_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save ONLY LoRA adapter weights via `safetensors.torch.save_file` + JSON SHA-256 manifest (ZERO pickle)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "adapter_weights.safetensors"
    config_path = out_dir / "adapter_config.json"

    tensors: dict[str, torch.Tensor] = {}
    layer_names: list[str] = []
    ranks: set[int] = set()
    alphas: set[float] = set()
    target_leaf_names: set[str] = set()

    for name, mod in model.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            tensors[f"{name}.lora_A"] = mod.lora_A.detach().contiguous().cpu()
            tensors[f"{name}.lora_B"] = mod.lora_B.detach().contiguous().cpu()
            layer_names.append(name)
            ranks.add(mod.rank)
            alphas.add(mod.alpha)
            target_leaf_names.add(name.split(".")[-1])

    if not tensors:
        raise RuntimeError("No PureTorchLoRALinear adapters found in model to save")

    safetensors_save_file(tensors, str(weights_path))
    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    cfg = {
        "format": "pure_torch_lora_safetensors_v1",
        "zero_pickle": True,
        "weights_file": weights_path.name,
        "weights_sha256": sha256,
        "rank": sorted(ranks)[0] if len(ranks) == 1 else sorted(ranks),
        "alpha": sorted(alphas)[0] if len(alphas) == 1 else sorted(alphas),
        "target_modules": sorted(target_leaf_names),
        "layer_names": layer_names,
        "num_tensors": len(tensors),
        "metadata": dict(metadata or {}),
    }
    config_path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    return cfg


def load_lora_adapter_safetensors(
    model: nn.Module,
    adapter_dir: str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 and load `safetensors` LoRA weights into a base or already-wrapped model (ZERO pickle)."""
    ad_dir = Path(adapter_dir)
    config_path = ad_dir / "adapter_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    weights_path = ad_dir / str(cfg.get("weights_file", "adapter_weights.safetensors"))

    actual_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    expected_sha = str(cfg.get("weights_sha256", ""))
    if expected_sha and expected_sha != actual_sha:
        raise ValueError(
            f"LoRA adapter SHA-256 mismatch: expected={expected_sha[:16]} actual={actual_sha[:16]}"
        )

    has_lora = any(isinstance(m, PureTorchLoRALinear) for m in model.modules())
    if not has_lora:
        rank = int(cfg["rank"]) if isinstance(cfg["rank"], int) else int(cfg["rank"][0])
        alpha = float(cfg["alpha"]) if isinstance(cfg["alpha"], (int, float)) else float(cfg["alpha"][0])
        inject_lora_adapters(
            model,
            target_modules=tuple(cfg.get("target_modules") or DEFAULT_LORA_TARGET_MODULES),
            rank=rank,
            alpha=alpha,
        )

    loaded = safetensors_load_file(str(weights_path))
    loaded_layers = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, PureTorchLoRALinear):
                k_a = f"{name}.lora_A"
                k_b = f"{name}.lora_B"
                if k_a not in loaded or k_b not in loaded:
                    raise KeyError(f"Missing LoRA tensors for layer `{name}` in {weights_path}")
                mod.lora_A.copy_(loaded[k_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(loaded[k_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                loaded_layers += 1

    return {
        "loaded_layers": loaded_layers,
        "weights_sha256": actual_sha,
        "config": cfg,
    }


# ==============================================================================
# 4. Deterministic Small-Module Trainer (Unit Tests) & Real CausalLM Offline Trainer
# ==============================================================================


def train_lora_steps_on_module(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    steps: int = 2,
    lr: float = 1e-2,
) -> list[float]:
    """Run deterministic MSE LoRA training steps on any small `nn.Module` (for fast unit verification)."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found in module")
    opt = torch.optim.AdamW(trainable, lr=float(lr))
    losses: list[float] = []
    model.train()
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        out = model(inputs)
        loss = F.mse_loss(out, targets)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
    model.eval()
    return losses


def _encode_sft_pair(
    tokenizer: Any,
    prompt: str,
    completion: str,
    *,
    max_seq_len: int,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    enable_thinking: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `(prompt, completion)` using unified `format_chat_prompt` with prompt tokens masked to `-100`."""
    rendered_prompt, used_chat = format_chat_prompt(
        tokenizer,
        prompt,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
    )
    p_ids = tokenizer.encode(rendered_prompt, add_special_tokens=(not used_chat))
    c_ids = tokenizer.encode(completion, add_special_tokens=False)
    eos = tokenizer.eos_token_id
    if eos is not None and (not c_ids or c_ids[-1] != eos):
        c_ids = c_ids + [int(eos)]

    # Truncate prompt from left if needed so completion tokens are always preserved
    max_p = max(32, int(max_seq_len) - min(len(c_ids), int(max_seq_len) // 2))
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    ids = (p_ids + c_ids)[: int(max_seq_len)]
    labels = ([-100] * len(p_ids) + c_ids)[: int(max_seq_len)]
    if all(v == -100 for v in labels) and len(ids) > 1:
        labels[-1] = ids[-1]
    return (
        torch.tensor([ids], dtype=torch.long),
        torch.tensor([labels], dtype=torch.long),
    )


def _compute_chunked_causal_lm_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_tokens: int = 64,
) -> torch.Tensor:
    """Compute exact Causal LM cross-entropy ONLY over supervised tokens in small chunks.

    Avoids materializing `[B, L, vocab_size]` float32 logits (saves >1 GB VRAM on Qwen2.5's 151,936 vocab).
    """
    if not (hasattr(model, "model") and hasattr(model, "lm_head")):
        return model(input_ids=input_ids, labels=labels).loss

    backbone_out = model.model(input_ids=input_ids, use_cache=False)
    hidden = backbone_out.last_hidden_state
    shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    valid_indices = torch.nonzero(shift_labels.ne(-100), as_tuple=False).squeeze(-1)
    if valid_indices.numel() == 0:
        return hidden.sum() * 0.0

    sup_hidden = shift_hidden.index_select(0, valid_indices)
    sup_labels = shift_labels.index_select(0, valid_indices)
    total_tokens = int(sup_labels.numel())
    lm_head = model.lm_head

    def _chunk_ce(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
        w_dt = getattr(getattr(lm_head, "weight", None), "dtype", None)
        if w_dt is not None and w_dt.is_floating_point and h_c.dtype != w_dt:
            h_c = h_c.to(w_dt)
        return F.cross_entropy(lm_head(h_c).float(), y_c, reduction="sum")

    loss_sum: torch.Tensor | None = None
    step_sz = max(1, int(chunk_tokens))
    for start in range(0, total_tokens, step_sz):
        end = min(start + step_sz, total_tokens)
        h_chunk = sup_hidden[start:end]
        y_chunk = sup_labels[start:end]
        if h_chunk.requires_grad:
            c_loss = torch.utils.checkpoint.checkpoint(_chunk_ce, h_chunk, y_chunk, use_reentrant=False)
        else:
            c_loss = _chunk_ce(h_chunk, y_chunk)
        loss_sum = c_loss if loss_sum is None else (loss_sum + c_loss)
    assert loss_sum is not None
    return loss_sum / float(total_tokens)


def _load_causal_lm_model(
    model_name: str,
    *,
    use_cuda: bool,
    device: torch.device,
    dtype: torch.dtype,
    quantize_4bit: bool = False,
) -> nn.Module:
    """Load local CausalLM either in native bf16/fp32 or NF4 double-quantized 4-bit on GPU 0."""
    from transformers import AutoModelForCausalLM

    if quantize_4bit:
        if not use_cuda:
            raise RuntimeError("quantize_4bit=True requires CUDA GPU")
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            dtype=compute_dtype,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        torch.cuda.empty_cache()
        return model

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.to(device)
    return model


def train_lora_offline_from_base(
    model_name: str,
    sft_pairs: Sequence[dict[str, str]],
    output_dir: str | Path,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 8e-5,
    weight_decay: float = 0.01,
    steps: int = 24,
    grad_accum: int = 4,
    max_epochs: float = 2.0,
    max_seq_len: int = 512,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    seed: int = 0,
    verify_roundtrip: bool = True,
    sample_prompt: str | None = None,
    max_new_tokens: int = 96,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    quantize_4bit: bool = False,
    use_paged_adamw_8bit: bool = False,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Run fixed-base bf16 or NF4 4-bit Pure-PyTorch LoRA offline training with Chat Template parity & epoch cap."""
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    # 1. Explicit Ollama unload before touching CUDA VRAM
    ollama_info = unload_all_ollama_models()
    release_torch_cuda_memory()
    vram_baseline_mb = read_nvidia_smi_vram_mb()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    encoded = [
        _encode_sft_pair(
            tokenizer,
            p["prompt"],
            p["completion"],
            max_seq_len=max_seq_len,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
        )
        for p in sft_pairs
    ]
    if not encoded:
        raise ValueError("sft_pairs must be non-empty")

    model = _load_causal_lm_model(
        model_name,
        use_cuda=use_cuda,
        device=device,
        dtype=dtype,
        quantize_4bit=bool(quantize_4bit),
    )

    # Capture unwrapped frozen-base reference logits BEFORE LoRA injection to verify `set_lora_scale(0.0)`
    base_unwrapped_logits: torch.Tensor | None = None
    probe_ids_cpu = encoded[0][0][:, :32].clone()
    if verify_roundtrip:
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = False
        with torch.no_grad():
            base_unwrapped_logits = model(input_ids=probe_ids_cpu.to(device)).logits.detach().float().cpu()
        if use_cuda:
            torch.cuda.empty_cache()

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False

    inject_info = inject_lora_adapters(
        model,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=0.0,
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    accum = max(1, int(grad_accum))
    effective_steps, approx_epochs = compute_effective_steps(len(encoded), int(steps), accum, max_epochs)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_name = "AdamW"
    optimizer: torch.optim.Optimizer
    if use_paged_adamw_8bit and use_cuda:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            if hasattr(bnb.optim, "PagedAdamW8bit"):
                optimizer = bnb.optim.PagedAdamW8bit(
                    trainable_params, lr=float(lr), weight_decay=float(weight_decay)
                )
                optimizer_name = "PagedAdamW8bit"
            else:
                optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
        except Exception:
            optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))

    step_losses: list[float] = []
    step_grad_norms: list[float] = []
    peak_smi_mb = read_nvidia_smi_vram_mb()

    # Deterministic per-pass ordering so capped epochs cover diverse pairs evenly
    order_rng = torch.Generator().manual_seed(int(seed) + 17)
    order: list[int] = torch.randperm(len(encoded), generator=order_rng).tolist()

    model.train()
    cursor = 0
    for step_idx in range(effective_steps):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(accum):
            if cursor >= len(order):
                order = torch.randperm(len(encoded), generator=order_rng).tolist()
                cursor = 0
            inp_ids, lbls = encoded[order[cursor]]
            cursor += 1
            inp_ids = inp_ids.to(device)
            lbls = lbls.to(device)
            loss = _compute_chunked_causal_lm_loss(model, inp_ids, lbls, chunk_tokens=64) / float(accum)
            loss.backward()
            accum_loss += float(loss.detach().cpu().item())
            del inp_ids, lbls, loss
        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        optimizer.step()
        step_losses.append(round(accum_loss, 6))
        step_grad_norms.append(round(gn, 6))
        if use_cuda:
            torch.cuda.empty_cache()
        if (step_idx + 1) % 10 == 0 or step_idx == 0 or (step_idx + 1) == effective_steps:
            cur_smi = read_nvidia_smi_vram_mb()
            if cur_smi > peak_smi_mb:
                peak_smi_mb = cur_smi
            cur_alloc = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 1) if use_cuda else 0.0
            print(
                f"      [LoRA] step {step_idx + 1}/{effective_steps} loss={accum_loss:.4f} grad_norm={gn:.4f} "
                f"alloc={cur_alloc} MiB gpu_smi={cur_smi} MiB elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        time.sleep(0.05)

    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )

    # 2. Save adapter strictly via safetensors (ZERO pickle)
    save_cfg = save_lora_adapter_safetensors(
        model,
        output_dir,
        metadata={
            "base_model": model_name,
            "quantize_4bit": bool(quantize_4bit),
            "requested_steps": int(steps),
            "effective_steps": int(effective_steps),
            "max_epochs": float(max_epochs),
            "approx_epochs": float(approx_epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_accum": accum,
            "num_examples": len(encoded),
            "optimizer_name": optimizer_name,
            "step_losses": step_losses,
            "step_grad_norms": step_grad_norms,
        },
    )

    # 3. Exact roundtrip + zero-VRAM `lora_scale=0.0` reference-policy verification
    roundtrip_exact = False
    roundtrip_max_abs_diff = -1.0
    lora_scale_zero_exact = False
    lora_scale_zero_max_abs_diff = -1.0
    lora_scale_zero_extra_vram_mb = 0.0
    lora_scale_zero_layers = 0
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if verify_roundtrip:
        probe_ids = probe_ids_cpu.to(device)
        with torch.no_grad():
            logits_before = model(input_ids=probe_ids).logits.detach().float().cpu()
            for mod in model.modules():
                if isinstance(mod, PureTorchLoRALinear):
                    mod.lora_A.zero_()
                    mod.lora_B.zero_()
        load_lora_adapter_safetensors(model, output_dir)
        with torch.no_grad():
            logits_after = model(input_ids=probe_ids).logits.detach().float().cpu()
        diff = float((logits_before - logits_after).abs().max().item())
        roundtrip_max_abs_diff = diff
        roundtrip_exact = diff == 0.0

        # Verify `set_lora_scale(model, 0.0)` reproduces unwrapped 4-bit/bf16 base logits with 0 MiB extra VRAM
        if base_unwrapped_logits is not None:
            vram_before_scale0 = torch.cuda.memory_allocated() if use_cuda else 0
            lora_scale_zero_layers = set_lora_scale(model, 0.0)
            with torch.no_grad():
                ref_logits = model(input_ids=probe_ids).logits.detach().float().cpu()
            vram_after_scale0 = torch.cuda.memory_allocated() if use_cuda else 0
            set_lora_scale(model, 1.0)
            lora_scale_zero_max_abs_diff = float((ref_logits - base_unwrapped_logits).abs().max().item())
            lora_scale_zero_exact = lora_scale_zero_max_abs_diff <= 1e-4
            lora_scale_zero_extra_vram_mb = round(
                max(0.0, (vram_after_scale0 - vram_before_scale0) / (1024.0 * 1024.0)), 4
            )

    if hasattr(model, "config"):
        model.config.use_cache = True

    # 4. Single sample inference check after reload (using unified Chat Template)
    generated_text = ""
    if sample_prompt:
        rendered_sample, used_chat = format_chat_prompt(tokenizer, sample_prompt, system_prompt=system_prompt)
        with torch.no_grad():
            gen_in = tokenizer(
                rendered_sample, return_tensors="pt", add_special_tokens=(not used_chat)
            ).to(device)
            gen_ids = model.generate(
                **gen_in,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[0, gen_in["input_ids"].shape[1] :]
            generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    cur_smi = read_nvidia_smi_vram_mb()
    if cur_smi > peak_smi_mb:
        peak_smi_mb = cur_smi

    # 5. Cleanly release all GPU memory
    del optimizer
    del trainable_params
    del model
    release_torch_cuda_memory()
    vram_after_cleanup_mb = read_nvidia_smi_vram_mb()

    elapsed_sec = round(time.perf_counter() - t0, 2)
    return {
        "model_name": model_name,
        "quantize_4bit": bool(quantize_4bit),
        "device": str(device),
        "dtype": "nf4_4bit_bf16_compute" if quantize_4bit else str(dtype),
        "zero_pickle": True,
        "chat_template_applied": bool(getattr(tokenizer, "chat_template", None)),
        "ollama_unload": ollama_info,
        "lora_info": {
            "num_lora_layers": inject_info["num_lora_layers"],
            "trainable_params": inject_info["trainable_params"],
            "total_params": inject_info["total_params"],
            "trainable_ratio": inject_info["trainable_ratio"],
            "rank": rank,
            "alpha": alpha,
        },
        "training": {
            "steps": int(effective_steps),
            "requested_steps": int(steps),
            "effective_steps": int(effective_steps),
            "max_epochs": float(max_epochs),
            "approx_epochs": float(approx_epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_accum": accum,
            "max_seq_len": int(max_seq_len),
            "num_examples": len(encoded),
            "optimizer_name": optimizer_name,
            "step_losses": step_losses,
            "step_grad_norms": step_grad_norms,
        },
        "vram_mb": {
            "baseline_nvidia_smi_mb": vram_baseline_mb,
            "peak_torch_allocated_mb": peak_alloc_mb,
            "peak_torch_reserved_mb": peak_reserved_mb,
            "peak_nvidia_smi_mb": peak_smi_mb,
            "after_cleanup_nvidia_smi_mb": vram_after_cleanup_mb,
            "within_5_5gb_process_budget": peak_alloc_mb <= 5632.0,
            "within_9_0gb_total_budget": (peak_smi_mb <= 9216.0) if peak_smi_mb >= 0 else True,
        },
        "safetensors_adapter": {
            "dir": str(Path(output_dir).resolve()),
            "weights_sha256": save_cfg["weights_sha256"],
            "num_tensors": save_cfg["num_tensors"],
            "roundtrip_exact": roundtrip_exact,
            "roundtrip_max_abs_diff": roundtrip_max_abs_diff,
        },
        "lora_scale_zero_verification": {
            "layers_toggled": lora_scale_zero_layers,
            "max_logit_diff": lora_scale_zero_max_abs_diff,
            "exact": lora_scale_zero_exact,
            "extra_vram_mb": lora_scale_zero_extra_vram_mb,
        },
        "sample_generation": {
            "prompt_excerpt": (sample_prompt or "")[:200],
            "output_excerpt": generated_text[:400],
            "non_empty": bool(generated_text.strip()),
        },
        "elapsed_sec": elapsed_sec,
    }


# ==============================================================================
# 5. Subprocess GPU Isolation Wrappers (Full CUDA Context Reclamation per Stage)
# ==============================================================================


def _run_batched_generation_on_loaded_model(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    device: torch.device,
    use_cuda: bool,
    temperatures: Sequence[float] | None = None,
    max_new_tokens: int = 320,
    batch_size: int = 4,
    seed: int = 0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    stop_on_closed_fence: bool = False,
    require_after_think: bool = False,
    stop_on_any_closed_fence: bool = False,
    max_thinking_tokens: int | None = None,
    enable_thinking: bool | None = None,
    max_input_tokens: int = 2048,
) -> dict[str, Any]:
    """Execute batched left-padded generation on an already-loaded model + tokenizer."""
    torch.manual_seed(int(seed))
    if use_cuda:
        torch.cuda.manual_seed_all(int(seed))

    temps = list(temperatures) if temperatures is not None else [0.0] * len(prompts)
    if len(temps) != len(prompts):
        temps = [float(temps[0]) if temps else 0.0] * len(prompts)

    outputs: list[str] = [""] * len(prompts)
    output_token_counts: list[int] = [0] * len(prompts)
    forced_think_close_count: int = 0
    groups: dict[float, list[int]] = {}
    for idx, t_val in enumerate(temps):
        key = 0.0 if float(t_val) <= 0.05 else round(float(t_val), 2)
        groups.setdefault(key, []).append(idx)

    peak_smi_mb = read_nvidia_smi_vram_mb()
    bs = max(1, int(batch_size))
    rendered_pairs = [
        format_chat_prompt(
            tokenizer,
            p,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
        )
        for p in prompts
    ]
    rendered_prompts = [rp for rp, _ in rendered_pairs]
    used_chat_any = any(uc for _, uc in rendered_pairs)
    preserve_think = bool(require_after_think or enable_thinking is True)
    t_gen_start = time.perf_counter()

    with torch.inference_mode():
        for temp_key, indices in groups.items():
            for start in range(0, len(indices), bs):
                chunk_idx = indices[start : start + bs]
                chunk_prompts = [rendered_prompts[i] for i in chunk_idx]
                enc = tokenizer(
                    chunk_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=int(max_input_tokens),
                    add_special_tokens=(not used_chat_any),
                ).to(device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": int(max_new_tokens),
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                }
                if temp_key <= 0.05:
                    gen_kwargs["do_sample"] = False
                else:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = float(temp_key)
                    gen_kwargs["top_p"] = 0.95
                if use_cuda and int(max_new_tokens) >= 512:
                    gen_kwargs["cache_implementation"] = "static"
                budget_proc: ThinkingBudgetLogitsProcessor | None = None
                if max_thinking_tokens is not None and int(max_thinking_tokens) > 0:
                    lp_list, budget_proc = _make_thinking_budget_logits_processor(
                        tokenizer,
                        int(enc["input_ids"].shape[1]),
                        int(max_thinking_tokens),
                    )
                    if lp_list is not None:
                        gen_kwargs["logits_processor"] = lp_list
                if stop_on_closed_fence or stop_on_any_closed_fence:
                    gen_kwargs["stopping_criteria"] = _make_closed_fence_stopping_criteria(
                        tokenizer,
                        int(enc["input_ids"].shape[1]),
                        tokenizer.eos_token_id,
                        check_every=(24 if require_after_think else 12),
                        require_after_think=bool(require_after_think),
                        require_solve=(not bool(stop_on_any_closed_fence)),
                    )

                t_b = time.perf_counter()
                try:
                    gen_ids = model.generate(**enc, **gen_kwargs)
                except (TypeError, ValueError):
                    gen_kwargs.pop("cache_implementation", None)
                    gen_ids = model.generate(**enc, **gen_kwargs)
                if budget_proc is not None:
                    forced_think_close_count += int(budget_proc.forced_count)
                in_len = int(enc["input_ids"].shape[1])
                pad_id = tokenizer.pad_token_id
                eos_id = tokenizer.eos_token_id
                batch_toks = 0
                for row_i, orig_i in enumerate(chunk_idx):
                    new_toks = gen_ids[row_i, in_len:]
                    tok_list = new_toks.tolist()
                    if eos_id is not None and eos_id in tok_list:
                        n_gen = tok_list.index(eos_id) + 1
                    elif pad_id is not None:
                        n_gen = sum(1 for tid in tok_list if tid != pad_id)
                    else:
                        n_gen = len(tok_list)
                    output_token_counts[orig_i] = int(n_gen)
                    batch_toks += int(n_gen)
                    if preserve_think:
                        outputs[orig_i] = _decode_preserving_think(tokenizer, new_toks)
                    else:
                        outputs[orig_i] = tokenizer.decode(new_toks, skip_special_tokens=True)

                del enc, gen_ids
                if use_cuda:
                    torch.cuda.empty_cache()
                cur_smi = read_nvidia_smi_vram_mb()
                if cur_smi > peak_smi_mb:
                    peak_smi_mb = cur_smi
                if len(prompts) >= 2:
                    b_num = (start // bs) + 1
                    b_tot = max(1, math.ceil(len(indices) / float(bs)))
                    b_sec = max(1e-3, time.perf_counter() - t_b)
                    print(
                        f"      [Gen] batch {b_num}/{b_tot} (n={len(chunk_idx)}) | toks={batch_toks} | "
                        f"tok/s={round(batch_toks / b_sec, 1)} | think={enable_thinking} | "
                        f"forced_close={forced_think_close_count} | gpu_smi={cur_smi} MiB | "
                        f"elapsed={round(time.perf_counter() - t_gen_start, 1)}s",
                        flush=True,
                    )
                time.sleep(0.03)

    gen_elapsed_sec = round(max(1e-4, time.perf_counter() - t_gen_start), 2)
    total_gen_tokens = int(sum(output_token_counts))
    tokens_per_sec = round(total_gen_tokens / max(1e-4, gen_elapsed_sec), 2)
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )
    return {
        "outputs": outputs,
        "output_token_counts": output_token_counts,
        "total_generated_tokens": total_gen_tokens,
        "forced_think_close_count": int(forced_think_close_count),
        "generation_elapsed_sec": gen_elapsed_sec,
        "tokens_per_sec": tokens_per_sec,
        "peak_torch_allocated_mb": peak_alloc_mb,
        "peak_nvidia_smi_mb": peak_smi_mb,
        "enable_thinking": enable_thinking,
    }


class HybridLocalModelSession:
    """Single-load local CausalLM inference session supporting hybrid `enable_thinking=False/True` switching (RFC_R2E §2.1)."""

    def __init__(
        self,
        model_name: str,
        *,
        adapter_dir: str | Path | None = None,
        quantize_4bit: bool = True,
    ) -> None:
        self.model_name = str(model_name)
        self.adapter_dir = str(adapter_dir) if adapter_dir else None
        self.quantize_4bit = bool(quantize_4bit)
        self.tokenizer: Any = None
        self.model: nn.Module | None = None
        self.adapter_sha256: str = ""
        self.use_cuda: bool = False
        self.device: torch.device = torch.device("cpu")
        self.vram_baseline_mb: float = -1.0
        self.ollama_info: dict[str, Any] = {}

    def __enter__(self) -> "HybridLocalModelSession":
        from transformers import AutoTokenizer

        self.ollama_info = unload_all_ollama_models()
        release_torch_cuda_memory()
        self.vram_baseline_mb = read_nvidia_smi_vram_mb()

        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        dtype = torch.bfloat16 if (self.use_cuda and torch.cuda.is_bf16_supported()) else torch.float32
        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats()

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = _load_causal_lm_model(
            self.model_name,
            use_cuda=self.use_cuda,
            device=self.device,
            dtype=dtype,
            quantize_4bit=self.quantize_4bit,
        )
        if self.adapter_dir:
            linfo = load_lora_adapter_safetensors(self.model, self.adapter_dir)
            self.adapter_sha256 = str(linfo.get("weights_sha256", ""))
        self.model.eval()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = True
        return self

    def generate(
        self,
        prompts: Sequence[str],
        *,
        temperatures: Sequence[float] | None = None,
        max_new_tokens: int = 512,
        batch_size: int = 4,
        seed: int = 0,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        stop_on_closed_fence: bool = False,
        require_after_think: bool = False,
        stop_on_any_closed_fence: bool = False,
        max_thinking_tokens: int | None = None,
        enable_thinking: bool | None = None,
        max_input_tokens: int = 2048,
    ) -> dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("HybridLocalModelSession must be entered as a context manager before calling generate()")
        t0 = time.perf_counter()
        if not prompts:
            cur_smi = read_nvidia_smi_vram_mb()
            return {
                "ok": True,
                "model_name": self.model_name,
                "adapter_dir": self.adapter_dir,
                "adapter_sha256": self.adapter_sha256,
                "num_prompts": 0,
                "outputs": [],
                "output_token_counts": [],
                "total_generated_tokens": 0,
                "forced_think_close_count": 0,
                "generation_elapsed_sec": 0.0,
                "tokens_per_sec": 0.0,
                "enable_thinking": enable_thinking,
                "vram_mb": {
                    "baseline_nvidia_smi_mb": cur_smi,
                    "peak_torch_allocated_mb": 0.0,
                    "peak_nvidia_smi_mb": cur_smi,
                    "after_cleanup_nvidia_smi_mb": cur_smi,
                },
                "elapsed_sec": 0.0,
            }
        call_base_smi = read_nvidia_smi_vram_mb()
        res = _run_batched_generation_on_loaded_model(
            self.model,
            self.tokenizer,
            prompts,
            device=self.device,
            use_cuda=self.use_cuda,
            temperatures=temperatures,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            seed=seed,
            system_prompt=system_prompt,
            stop_on_closed_fence=stop_on_closed_fence,
            require_after_think=require_after_think,
            stop_on_any_closed_fence=stop_on_any_closed_fence,
            max_thinking_tokens=max_thinking_tokens,
            enable_thinking=enable_thinking,
            max_input_tokens=max_input_tokens,
        )
        after_smi = read_nvidia_smi_vram_mb()
        return {
            "ok": True,
            "model_name": self.model_name,
            "adapter_dir": self.adapter_dir,
            "adapter_sha256": self.adapter_sha256,
            "num_prompts": len(prompts),
            "outputs": res["outputs"],
            "output_token_counts": res["output_token_counts"],
            "total_generated_tokens": res["total_generated_tokens"],
            "forced_think_close_count": res["forced_think_close_count"],
            "generation_elapsed_sec": res["generation_elapsed_sec"],
            "tokens_per_sec": res["tokens_per_sec"],
            "enable_thinking": enable_thinking,
            "vram_mb": {
                "baseline_nvidia_smi_mb": call_base_smi,
                "peak_torch_allocated_mb": res["peak_torch_allocated_mb"],
                "peak_nvidia_smi_mb": res["peak_nvidia_smi_mb"],
                "after_cleanup_nvidia_smi_mb": after_smi,
            },
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    def close(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self.tokenizer = None
        release_torch_cuda_memory()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False


def generate_batch_with_local_model(
    model_name: str,
    prompts: Sequence[str],
    *,
    adapter_dir: str | Path | None = None,
    lora_scale: float = 1.0,
    temperatures: Sequence[float] | None = None,
    max_new_tokens: int = 320,
    batch_size: int = 4,
    seed: int = 0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    quantize_4bit: bool = False,
    stop_on_closed_fence: bool = False,
    require_after_think: bool = False,
    stop_on_any_closed_fence: bool = False,
    max_thinking_tokens: int | None = None,
    enable_thinking: bool | None = None,
    max_input_tokens: int = 2048,
) -> dict[str, Any]:
    """Run local CausalLM (bf16 or NF4 4-bit + optional zero-pickle `safetensors` LoRA) batch generation."""
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    ollama_info = unload_all_ollama_models()
    release_torch_cuda_memory()
    vram_baseline_mb = read_nvidia_smi_vram_mb()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = _load_causal_lm_model(
        model_name,
        use_cuda=use_cuda,
        device=device,
        dtype=dtype,
        quantize_4bit=bool(quantize_4bit),
    )

    adapter_loaded_sha = ""
    lora_layers_scaled = 0
    if adapter_dir is not None and str(adapter_dir).strip():
        linfo = load_lora_adapter_safetensors(model, adapter_dir)
        adapter_loaded_sha = str(linfo.get("weights_sha256", ""))
        lora_layers_scaled = set_lora_scale(model, float(lora_scale))

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    res = _run_batched_generation_on_loaded_model(
        model,
        tokenizer,
        prompts,
        device=device,
        use_cuda=use_cuda,
        temperatures=temperatures,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        seed=seed,
        system_prompt=system_prompt,
        stop_on_closed_fence=stop_on_closed_fence,
        require_after_think=require_after_think,
        stop_on_any_closed_fence=stop_on_any_closed_fence,
        max_thinking_tokens=max_thinking_tokens,
        enable_thinking=enable_thinking,
        max_input_tokens=max_input_tokens,
    )

    del model
    release_torch_cuda_memory()
    after_mb = read_nvidia_smi_vram_mb()

    return {
        "ok": True,
        "model_name": model_name,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_sha256": adapter_loaded_sha,
        "lora_scale": float(lora_scale),
        "lora_layers_scaled": int(lora_layers_scaled),
        "num_prompts": len(prompts),
        "outputs": res["outputs"],
        "output_token_counts": res["output_token_counts"],
        "total_generated_tokens": res["total_generated_tokens"],
        "forced_think_close_count": res["forced_think_close_count"],
        "generation_elapsed_sec": res["generation_elapsed_sec"],
        "tokens_per_sec": res["tokens_per_sec"],
        "enable_thinking": enable_thinking,
        "ollama_unload": ollama_info,
        "vram_mb": {
            "baseline_nvidia_smi_mb": vram_baseline_mb,
            "peak_torch_allocated_mb": res["peak_torch_allocated_mb"],
            "peak_nvidia_smi_mb": res["peak_nvidia_smi_mb"],
            "after_cleanup_nvidia_smi_mb": after_mb,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _repo_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def train_lora_in_subprocess(
    model_name: str,
    sft_pairs: Sequence[dict[str, str]],
    output_dir: str | Path,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 8e-5,
    weight_decay: float = 0.01,
    steps: int = 24,
    grad_accum: int = 4,
    max_epochs: float = 2.0,
    max_seq_len: int = 512,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    seed: int = 0,
    verify_roundtrip: bool = True,
    sample_prompt: str | None = None,
    timeout_sec: float = 900.0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    quantize_4bit: bool = False,
    use_paged_adamw_8bit: bool = False,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Execute offline fixed-base LoRA training inside an isolated Python subprocess so OS reclaims 100% CUDA VRAM."""
    import sys
    import tempfile

    root = _repo_root_dir()
    sandbox_base = root / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    parent_baseline_smi = read_nvidia_smi_vram_mb()

    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_lora_train_") as td:
        td_p = Path(td)
        payload_path = td_p / "train_payload.json"
        result_path = td_p / "train_result.json"
        payload = {
            "model_name": model_name,
            "sft_pairs": list(sft_pairs),
            "output_dir": str(Path(output_dir).resolve()),
            "rank": int(rank),
            "alpha": float(alpha),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "steps": int(steps),
            "grad_accum": int(grad_accum),
            "max_epochs": float(max_epochs),
            "max_seq_len": int(max_seq_len),
            "target_modules": list(target_modules),
            "seed": int(seed),
            "verify_roundtrip": bool(verify_roundtrip),
            "sample_prompt": sample_prompt,
            "system_prompt": str(system_prompt),
            "quantize_4bit": bool(quantize_4bit),
            "use_paged_adamw_8bit": bool(use_paged_adamw_8bit),
            "enable_thinking": enable_thinking,
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        sub_env = dict(os.environ)
        sub_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        run_kwargs: dict[str, Any] = {
            "cwd": str(root),
            "env": sub_env,
            "stdout": None,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": float(timeout_sec),
        }
        if sys.platform == "win32":
            run_kwargs["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                "rsi.local_lora_trainer",
                "--mode",
                "train",
                "--payload",
                str(payload_path),
                "--out",
                str(result_path),
            ],
            **run_kwargs,
        )
        if proc.returncode != 0 or not result_path.is_file():
            raise RuntimeError(
                f"train_lora_in_subprocess failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '')[-500:]}"
            )
        report = json.loads(result_path.read_text(encoding="utf-8"))

    time.sleep(0.3)
    after_exit_smi = read_nvidia_smi_vram_mb()
    report.setdefault("vram_mb", {})
    report["vram_mb"]["parent_baseline_nvidia_smi_mb"] = parent_baseline_smi
    report["vram_mb"]["after_subprocess_exit_nvidia_smi_mb"] = after_exit_smi
    report["subprocess_isolated"] = True
    return report


def generate_with_local_model_in_subprocess(
    model_name: str,
    prompts: Sequence[str],
    *,
    adapter_dir: str | Path | None = None,
    lora_scale: float = 1.0,
    temperatures: Sequence[float] | None = None,
    max_new_tokens: int = 320,
    batch_size: int = 4,
    seed: int = 0,
    timeout_sec: float = 900.0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    quantize_4bit: bool = False,
    stop_on_closed_fence: bool = False,
    require_after_think: bool = False,
    stop_on_any_closed_fence: bool = False,
    max_thinking_tokens: int | None = None,
    enable_thinking: bool | None = None,
    max_input_tokens: int = 2048,
) -> dict[str, Any]:
    """Execute local model batch generation inside an isolated Python subprocess so OS reclaims 100% CUDA VRAM."""
    import sys
    import tempfile

    if not prompts:
        return {
            "ok": True,
            "model_name": model_name,
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "num_prompts": 0,
            "outputs": [],
            "vram_mb": {
                "parent_baseline_nvidia_smi_mb": read_nvidia_smi_vram_mb(),
                "peak_torch_allocated_mb": 0.0,
                "peak_nvidia_smi_mb": read_nvidia_smi_vram_mb(),
                "after_subprocess_exit_nvidia_smi_mb": read_nvidia_smi_vram_mb(),
            },
            "subprocess_isolated": True,
            "elapsed_sec": 0.0,
        }

    root = _repo_root_dir()
    sandbox_base = root / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    parent_baseline_smi = read_nvidia_smi_vram_mb()

    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_lora_gen_") as td:
        td_p = Path(td)
        payload_path = td_p / "gen_payload.json"
        result_path = td_p / "gen_result.json"
        payload = {
            "model_name": model_name,
            "prompts": list(prompts),
            "adapter_dir": str(Path(adapter_dir).resolve()) if adapter_dir else None,
            "lora_scale": float(lora_scale),
            "temperatures": list(temperatures) if temperatures is not None else None,
            "max_new_tokens": int(max_new_tokens),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "system_prompt": str(system_prompt),
            "quantize_4bit": bool(quantize_4bit),
            "stop_on_closed_fence": bool(stop_on_closed_fence),
            "require_after_think": bool(require_after_think),
            "stop_on_any_closed_fence": bool(stop_on_any_closed_fence),
            "max_thinking_tokens": int(max_thinking_tokens) if max_thinking_tokens is not None else None,
            "enable_thinking": enable_thinking,
            "max_input_tokens": int(max_input_tokens),
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        sub_env = dict(os.environ)
        sub_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        run_kwargs: dict[str, Any] = {
            "cwd": str(root),
            "env": sub_env,
            "stdout": None,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": float(timeout_sec),
        }
        if sys.platform == "win32":
            run_kwargs["creationflags"] = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                "rsi.local_lora_trainer",
                "--mode",
                "generate",
                "--payload",
                str(payload_path),
                "--out",
                str(result_path),
            ],
            **run_kwargs,
        )
        if proc.returncode != 0 or not result_path.is_file():
            raise RuntimeError(
                f"generate_with_local_model_in_subprocess failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '')[-500:]}"
            )
        report = json.loads(result_path.read_text(encoding="utf-8"))

    time.sleep(0.3)
    after_exit_smi = read_nvidia_smi_vram_mb()
    report.setdefault("vram_mb", {})
    report["vram_mb"]["parent_baseline_nvidia_smi_mb"] = parent_baseline_smi
    report["vram_mb"]["after_subprocess_exit_nvidia_smi_mb"] = after_exit_smi
    report["subprocess_isolated"] = True
    return report


def _subprocess_cli_main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Subprocess GPU-isolated worker for Pure-PyTorch LoRA")
    ap.add_argument("--mode", choices=["train", "generate"], required=True)
    ap.add_argument("--payload", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    if args.mode == "train":
        res = train_lora_offline_from_base(
            model_name=payload["model_name"],
            sft_pairs=payload["sft_pairs"],
            output_dir=payload["output_dir"],
            rank=int(payload.get("rank", 8)),
            alpha=float(payload.get("alpha", 16.0)),
            lr=float(payload.get("lr", 8e-5)),
            weight_decay=float(payload.get("weight_decay", 0.01)),
            steps=int(payload.get("steps", 24)),
            grad_accum=int(payload.get("grad_accum", 4)),
            max_epochs=float(payload.get("max_epochs", 2.0)),
            max_seq_len=int(payload.get("max_seq_len", 512)),
            target_modules=tuple(payload.get("target_modules") or DEFAULT_LORA_TARGET_MODULES),
            seed=int(payload.get("seed", 0)),
            verify_roundtrip=bool(payload.get("verify_roundtrip", True)),
            sample_prompt=payload.get("sample_prompt"),
            system_prompt=str(payload.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
            quantize_4bit=bool(payload.get("quantize_4bit", False)),
            use_paged_adamw_8bit=bool(payload.get("use_paged_adamw_8bit", False)),
            enable_thinking=payload.get("enable_thinking"),
        )
    else:
        res = generate_batch_with_local_model(
            model_name=payload["model_name"],
            prompts=payload["prompts"],
            adapter_dir=payload.get("adapter_dir"),
            lora_scale=float(payload.get("lora_scale", 1.0)),
            temperatures=payload.get("temperatures"),
            max_new_tokens=int(payload.get("max_new_tokens", 320)),
            batch_size=int(payload.get("batch_size", 4)),
            seed=int(payload.get("seed", 0)),
            system_prompt=str(payload.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
            quantize_4bit=bool(payload.get("quantize_4bit", False)),
            stop_on_closed_fence=bool(payload.get("stop_on_closed_fence", False)),
            require_after_think=bool(payload.get("require_after_think", False)),
            stop_on_any_closed_fence=bool(payload.get("stop_on_any_closed_fence", False)),
            max_thinking_tokens=payload.get("max_thinking_tokens"),
            enable_thinking=payload.get("enable_thinking"),
            max_input_tokens=int(payload.get("max_input_tokens", 2048)),
        )

    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _subprocess_cli_main()
