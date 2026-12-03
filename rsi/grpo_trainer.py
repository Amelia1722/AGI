"""NEURO-RSI Phase R2 — Fixed-Base 4-bit NF4 LUFFY Mixed-Policy GRPO + SOAR Trainer (`rsi/grpo_trainer.py`).

Implements RFC_R2_1_LOCAL_COEVOLUTION.md §1–§2 strictly locally (ZERO external AI, ZERO `pickle`,
ZERO `torch.save`/`torch.load`, ZERO `app/`, ZERO domain-specific vocabulary):
- Strict binary verification reward (`1.0` / `0.05` / `0.0`, NO partial-match continuous reward).
- DAPO Dynamic Sampling: excludes zero-variance groups (`std_r < 1e-6`).
- On-policy PPO clipped surrogate (`grpo_epochs = 2`, `eps = 0.2`).
- LUFFY (NeurIPS 2025) off-policy regularized policy shaping (`p / (sg(p) + gamma) * clip(A, 0, 2)`,
  `gamma = 0.1`) for verified local off-policy solutions (preventing entropy collapse).
- Zero-extra-VRAM Schulman non-negative KL penalty (`exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0`,
  `beta_kl = 0.04`) computed on the SAME model via `set_lora_scale(model, 0.0)`.
- Auxiliary SFT loss (`lambda_sft = 0.25`) over SOAR replay + generic syntax anchor pairs using
  Chunked Cross-Entropy.
- Fixed-Base Principle: EVERY subprocess loads the immutable frozen base model fresh, wraps with a
  single `PureTorchLoRALinear` layer (never double-wrapped), saves `safetensors` + SHA-256, and
  verifies exact roundtrip (`max_abs_diff == 0.0`) and `set_lora_scale(model, 0.0)` parity.
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsi.local_lora_trainer import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_SYSTEM_PROMPT,
    PureTorchLoRALinear,
    _compute_chunked_causal_lm_loss,
    _encode_sft_pair,
    _load_causal_lm_model,
    inject_lora_adapters,
    load_lora_adapter_safetensors,
    read_nvidia_smi_vram_mb,
    release_torch_cuda_memory,
    save_lora_adapter_safetensors,
    set_lora_scale,
    unload_all_ollama_models,
)

# ==============================================================================
# 1. Strict Binary Reward & DAPO Group Normalization
# ==============================================================================


def compute_binary_reward(
    *,
    ast_valid: bool,
    has_solve_entrypoint: bool,
    train_all_passed: bool,
    timed_out: bool = False,
) -> float:
    """RFC §2.1 strict binary verification reward (1.0 / 0.05 / 0.0; ZERO partial-match continuous reward)."""
    if timed_out or not ast_valid:
        return 0.0
    if train_all_passed and has_solve_entrypoint:
        return 1.0
    if has_solve_entrypoint:
        return 0.05
    return 0.0


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    std_eps: float = 1e-6,
    norm_eps: float = 1e-8,
) -> tuple[bool, list[float], float, float]:
    """Compute group-normalized advantages with DAPO Dynamic Sampling zero-variance filtering.

    Returns `(is_active, advantages, mean_r, std_r)`.
    Groups with `std_r < std_eps` (all win or all fail) are marked inactive and excluded from GRPO.
    """
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n < 2:
        mean_r = vals[0] if vals else 0.0
        return False, [0.0] * n, mean_r, 0.0
    mean_r = sum(vals) / float(n)
    var_r = sum((r - mean_r) ** 2 for r in vals) / float(n)
    std_r = math.sqrt(max(0.0, var_r))
    if std_r < float(std_eps):
        return False, [0.0] * n, mean_r, std_r
    advs = [(r - mean_r) / (std_r + float(norm_eps)) for r in vals]
    return True, advs, mean_r, std_r


# ==============================================================================
# 2. Chunked Exact Per-Token Log-Probabilities & LUFFY Mixed-Policy Loss
# ==============================================================================


def compute_completion_token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_tokens: int = 64,
) -> torch.Tensor:
    """Compute exact per-token log-probabilities ONLY over completion tokens (`labels != -100`) in chunks.

    Avoids materializing `[B, L, vocab_size]` float32 logits on 151k-vocab models while remaining
    100% compatible with both CausalLM backbones (`.model` + `.lm_head`) and toy `nn.Module` models.
    """
    if not (hasattr(model, "model") and hasattr(model, "lm_head")):
        out = model(input_ids=input_ids)
        logits = out.logits if hasattr(out, "logits") else out
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_labels = labels[:, 1:].reshape(-1)
        valid_idx = torch.nonzero(shift_labels.ne(-100), as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return logits.sum().reshape(1) * 0.0
        sel_logits = shift_logits.index_select(0, valid_idx).float()
        sel_labels = shift_labels.index_select(0, valid_idx)
        log_probs = F.log_softmax(sel_logits, dim=-1)
        return log_probs.gather(-1, sel_labels.unsqueeze(-1)).squeeze(-1)

    backbone_out = model.model(input_ids=input_ids, use_cache=False)
    hidden = backbone_out.last_hidden_state
    shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    valid_idx = torch.nonzero(shift_labels.ne(-100), as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return hidden.sum().reshape(1) * 0.0

    sup_hidden = shift_hidden.index_select(0, valid_idx)
    sup_labels = shift_labels.index_select(0, valid_idx)
    total_tokens = int(sup_labels.numel())
    lm_head = model.lm_head

    def _chunk_logp(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
        w_dt = getattr(getattr(lm_head, "weight", None), "dtype", None)
        if w_dt is not None and w_dt.is_floating_point and h_c.dtype != w_dt:
            h_c = h_c.to(w_dt)
        logits_c = lm_head(h_c).float()
        lp_c = F.log_softmax(logits_c, dim=-1)
        return lp_c.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

    pieces: list[torch.Tensor] = []
    step_sz = max(1, int(chunk_tokens))
    for start in range(0, total_tokens, step_sz):
        end = min(start + step_sz, total_tokens)
        h_chunk = sup_hidden[start:end]
        y_chunk = sup_labels[start:end]
        if h_chunk.requires_grad:
            lp_chunk = torch.utils.checkpoint.checkpoint(_chunk_logp, h_chunk, y_chunk, use_reentrant=False)
        else:
            lp_chunk = _chunk_logp(h_chunk, y_chunk)
        pieces.append(lp_chunk)
    return torch.cat(pieces, dim=0)


def schulman_nonnegative_kl(logp_ref: torch.Tensor, logp_pi: torch.Tensor) -> torch.Tensor:
    """Schulman k3 unbiased non-negative KL estimator: `exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0`."""
    diff = torch.clamp(logp_ref.float() - logp_pi.float(), min=-20.0, max=20.0)
    kl = torch.exp(diff) - diff - 1.0
    return torch.clamp(kl, min=0.0)


def compute_luffy_grpo_trajectory_loss(
    logp_pi: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    *,
    advantage: float,
    is_off_policy: bool = False,
    eps: float = 0.2,
    luffy_gamma: float = 0.1,
    beta_kl: float = 0.04,
) -> tuple[torch.Tensor, float, float]:
    """Compute per-trajectory LUFFY mixed-policy GRPO objective + Schulman non-negative KL penalty.

    Returns `(loss_tensor, mean_kl_float, mean_surrogate_float)`.
    """
    lp = logp_pi.float()
    lp_ref = logp_ref.detach().float()
    kl_tok = schulman_nonnegative_kl(lp_ref, lp)
    mean_kl = float(kl_tok.detach().mean().item()) if kl_tok.numel() > 0 else 0.0

    if is_off_policy:
        adv_pos = max(0.0, min(2.0, float(advantage)))
        p_tok = torch.exp(torch.clamp(lp, min=-20.0, max=0.0))
        denom = p_tok.detach() + float(luffy_gamma)
        j_tok = (p_tok / denom) * adv_pos
    else:
        lp_old = logp_old.detach().float()
        ratio = torch.exp(torch.clamp(lp - lp_old, min=-10.0, max=10.0))
        adv_f = float(advantage)
        surr1 = ratio * adv_f
        surr2 = torch.clamp(ratio, 1.0 - float(eps), 1.0 + float(eps)) * adv_f
        j_tok = torch.minimum(surr1, surr2)

    obj_tok = j_tok - float(beta_kl) * kl_tok
    loss = -obj_tok.mean()
    mean_j = float(j_tok.detach().mean().item()) if j_tok.numel() > 0 else 0.0
    return loss, mean_kl, mean_j


# ==============================================================================
# 3. CPU-Testable Toy-Model GRPO Trainer (Offline Deterministic Unit Verification)
# ==============================================================================


@dataclass
class GRPOGroupSpec:
    """Single prompt group with on-policy rollouts and optional verified local off-policy trajectory."""

    task_id: str
    prompt: str
    completions: list[str]
    rewards: list[float]
    is_off_policy: list[bool] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        flags = list(self.is_off_policy) if len(self.is_off_policy) == len(self.completions) else [False] * len(self.completions)
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "completions": list(self.completions),
            "rewards": [float(r) for r in self.rewards],
            "is_off_policy": [bool(f) for f in flags],
        }


def train_grpo_on_toy_model(
    model: nn.Module,
    groups: Sequence[dict[str, Any]],
    *,
    sft_encoded: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    grpo_epochs: int = 2,
    lr: float = 1e-2,
    eps: float = 0.2,
    luffy_gamma: float = 0.1,
    beta_kl: float = 0.04,
    lambda_sft: float = 0.25,
    allow_off_policy: bool = True,
    kl_ref_mode: str = "base",
) -> dict[str, Any]:
    """Run exact LUFFY mixed-policy GRPO + Schulman KL on any small token `nn.Module` (for CPU unit tests).

    Each group dict contains `{"input_ids": [Tensor], "labels": [Tensor], "rewards": [float], "is_off_policy": [bool]}`.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found in toy model")

    # Filter active groups via DAPO Dynamic Sampling
    active_items: list[dict[str, Any]] = []
    active_groups = 0
    skipped_zero_var = 0
    off_policy_used = 0

    for g in groups:
        inps = list(g["input_ids"])
        lbls = list(g["labels"])
        rews = list(g["rewards"])
        offs = list(g.get("is_off_policy") or [False] * len(rews))
        if not allow_off_policy:
            keep = [i for i, is_off in enumerate(offs) if not is_off]
            inps = [inps[i] for i in keep]
            lbls = [lbls[i] for i in keep]
            rews = [rews[i] for i in keep]
            offs = [offs[i] for i in keep]
        is_act, advs, _, _ = compute_group_advantages(rews)
        if not is_act:
            skipped_zero_var += 1
            continue
        active_groups += 1
        for inp, lbl, adv, is_off in zip(inps, lbls, advs, offs):
            if is_off:
                off_policy_used += 1
            active_items.append(
                {
                    "input_ids": inp,
                    "labels": lbl,
                    "advantage": float(adv),
                    "is_off_policy": bool(is_off),
                }
            )

    # Precompute reference and old-policy log-probs (0 MiB extra VRAM)
    model.eval()
    with torch.no_grad():
        if str(kl_ref_mode) == "init_adapter":
            set_lora_scale(model, 1.0)
            for item in active_items:
                lp_init = compute_completion_token_logprobs(model, item["input_ids"], item["labels"]).detach()
                item["logp_old"] = lp_init
                item["logp_ref"] = lp_init
        else:
            set_lora_scale(model, 0.0)
            for item in active_items:
                item["logp_ref"] = compute_completion_token_logprobs(model, item["input_ids"], item["labels"]).detach()
            set_lora_scale(model, 1.0)
            for item in active_items:
                item["logp_old"] = compute_completion_token_logprobs(model, item["input_ids"], item["labels"]).detach()

    opt = torch.optim.AdamW(trainable, lr=float(lr))
    epoch_losses: list[float] = []
    epoch_kls: list[float] = []
    epoch_grad_norms: list[float] = []

    model.train()
    for _ in range(max(1, int(grpo_epochs))):
        opt.zero_grad(set_to_none=True)
        total_loss: torch.Tensor | None = None
        kls: list[float] = []

        if active_items:
            inv_n = 1.0 / float(len(active_items))
            for item in active_items:
                lp = compute_completion_token_logprobs(model, item["input_ids"], item["labels"])
                l_i, kl_i, _ = compute_luffy_grpo_trajectory_loss(
                    lp,
                    item["logp_old"],
                    item["logp_ref"],
                    advantage=item["advantage"],
                    is_off_policy=item["is_off_policy"],
                    eps=eps,
                    luffy_gamma=luffy_gamma,
                    beta_kl=beta_kl,
                )
                kls.append(kl_i)
                term = l_i * inv_n
                total_loss = term if total_loss is None else (total_loss + term)

        if sft_encoded and float(lambda_sft) > 0.0:
            inv_s = float(lambda_sft) / float(len(sft_encoded))
            for s_inp, s_lbl in sft_encoded:
                out = model(input_ids=s_inp)
                logits = out.logits if hasattr(out, "logits") else out
                ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), s_lbl[:, 1:].reshape(-1), ignore_index=-100)
                term = ce * inv_s
                total_loss = term if total_loss is None else (total_loss + term)

        if total_loss is None:
            break
        total_loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        epoch_losses.append(round(float(total_loss.detach().item()), 6))
        epoch_kls.append(round(sum(kls) / max(1, len(kls)), 6))
        epoch_grad_norms.append(round(gn, 6))

    model.eval()
    return {
        "active_groups": active_groups,
        "skipped_zero_var_groups": skipped_zero_var,
        "off_policy_trajectories": off_policy_used,
        "kl_ref_mode": str(kl_ref_mode),
        "epoch_losses": epoch_losses,
        "epoch_kls": epoch_kls,
        "mean_kl_vs_ref": round(sum(epoch_kls) / max(1, len(epoch_kls)), 6) if epoch_kls else 0.0,
        "epoch_grad_norms": epoch_grad_norms,
    }


# ==============================================================================
# 4. Real 4-bit NF4 Fixed-Base LUFFY GRPO + SOAR Trainer (Isolated Subprocess)
# ==============================================================================


def _repo_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _snapshot_lora_weights_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            snap[f"{name}.lora_A"] = mod.lora_A.detach().float().cpu().clone()
            snap[f"{name}.lora_B"] = mod.lora_B.detach().float().cpu().clone()
    return snap


def _max_abs_lora_weight_delta(model: nn.Module, before: dict[str, torch.Tensor]) -> float:
    max_d = 0.0
    for name, mod in model.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            for suffix, param in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
                key = f"{name}.{suffix}"
                if key in before:
                    d = float((param.detach().float().cpu() - before[key]).abs().max().item())
                    if d > max_d:
                        max_d = d
    return round(max_d, 8)


def train_grpo_offline_from_base(
    model_name: str,
    groups: Sequence[dict[str, Any]],
    sft_pairs: Sequence[dict[str, str]],
    output_dir: str | Path,
    *,
    init_adapter_dir: str | Path | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    grpo_epochs: int = 2,
    eps: float = 0.2,
    luffy_gamma: float = 0.1,
    beta_kl: float = 0.04,
    lambda_sft: float = 0.25,
    grad_accum: int = 4,
    grad_clip_norm: float = 1.0,
    max_seq_len: int = 1024,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    seed: int = 0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    quantize_4bit: bool = True,
    allow_off_policy: bool = True,
    verify_roundtrip: bool = True,
    use_paged_adamw_8bit: bool = False,
    kl_ref_mode: str = "base",
) -> dict[str, Any]:
    """Fixed-base 4-bit NF4 / bf16 LUFFY mixed-policy GRPO + SOAR auxiliary SFT trainer.

    Always loads immutable frozen base `theta_0` fresh, wraps once with `PureTorchLoRALinear`,
    optionally warm-starts from `init_adapter_dir` (`Delta_theta_{t-1}`), uses `set_lora_scale(model, 0.0)`
    for zero-VRAM Schulman KL against `theta_0`, and saves `safetensors` + SHA-256 + exact roundtrip check.
    """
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
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 1. Encode & DAPO-filter GRPO groups
    active_trajs: list[dict[str, Any]] = []
    active_group_count = 0
    skipped_zero_var_count = 0
    off_policy_injected_count = 0
    on_policy_count = 0

    for g in groups:
        prompt = str(g["prompt"])
        comps = list(g.get("completions") or [])
        rews = [float(r) for r in (g.get("rewards") or [])]
        offs = list(g.get("is_off_policy") or [False] * len(comps))
        if len(offs) != len(comps):
            offs = [False] * len(comps)

        if not allow_off_policy:
            keep = [i for i, f in enumerate(offs) if not f]
            comps = [comps[i] for i in keep]
            rews = [rews[i] for i in keep]
            offs = [offs[i] for i in keep]

        is_act, advs, _, _ = compute_group_advantages(rews)
        if not is_act:
            skipped_zero_var_count += 1
            continue

        active_group_count += 1
        for comp, adv, is_off in zip(comps, advs, offs):
            inp_ids, lbls = _encode_sft_pair(
                tokenizer,
                prompt,
                str(comp),
                max_seq_len=max_seq_len,
                system_prompt=system_prompt,
            )
            if is_off:
                off_policy_injected_count += 1
            else:
                on_policy_count += 1
            active_trajs.append(
                {
                    "task_id": str(g.get("task_id", "")),
                    "input_ids": inp_ids,
                    "labels": lbls,
                    "advantage": float(adv),
                    "is_off_policy": bool(is_off),
                }
            )

    encoded_sft: list[tuple[torch.Tensor, torch.Tensor]] = [
        _encode_sft_pair(
            tokenizer,
            str(p["prompt"]),
            str(p["completion"]),
            max_seq_len=max_seq_len,
            system_prompt=system_prompt,
        )
        for p in sft_pairs
        if str(p.get("prompt", "")).strip() and str(p.get("completion", "")).strip()
    ]

    # 2. Load frozen base model & capture unwrapped reference logits before single LoRA wrap
    model = _load_causal_lm_model(
        model_name,
        use_cuda=use_cuda,
        device=device,
        dtype=dtype,
        quantize_4bit=bool(quantize_4bit),
    )

    probe_ids_cpu: torch.Tensor | None = None
    if active_trajs:
        probe_ids_cpu = active_trajs[0]["input_ids"][:, :32].clone()
    elif encoded_sft:
        probe_ids_cpu = encoded_sft[0][0][:, :32].clone()

    base_unwrapped_logits: torch.Tensor | None = None
    if verify_roundtrip and probe_ids_cpu is not None:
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
    if init_adapter_dir is not None and str(init_adapter_dir).strip():
        load_lora_adapter_safetensors(model, init_adapter_dir)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    weights_before = _snapshot_lora_weights_cpu(model)

    # 3. Precompute `log_pi_ref` (base `lora_scale=0.0` or Cold-Start `init_adapter` `scale=1.0`, 0 MiB extra VRAM) and `log_pi_old`
    effective_kl_ref_mode = (
        "init_adapter"
        if (str(kl_ref_mode) == "init_adapter" and init_adapter_dir is not None and str(init_adapter_dir).strip())
        else "base"
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    if active_trajs:
        with torch.no_grad():
            if effective_kl_ref_mode == "init_adapter":
                set_lora_scale(model, 1.0)
                for tr in active_trajs:
                    lp_init = compute_completion_token_logprobs(
                        model, tr["input_ids"].to(device), tr["labels"].to(device), chunk_tokens=64
                    )
                    lp_cpu = lp_init.detach().float().cpu()
                    tr["logp_ref"] = lp_cpu
                    tr["logp_old"] = lp_cpu
                    del lp_init
                if use_cuda:
                    torch.cuda.empty_cache()
            else:
                set_lora_scale(model, 0.0)
                for tr in active_trajs:
                    lp_ref = compute_completion_token_logprobs(
                        model, tr["input_ids"].to(device), tr["labels"].to(device), chunk_tokens=64
                    )
                    tr["logp_ref"] = lp_ref.detach().float().cpu()
                    del lp_ref
                if use_cuda:
                    torch.cuda.empty_cache()

                set_lora_scale(model, 1.0)
                for tr in active_trajs:
                    if tr["is_off_policy"]:
                        tr["logp_old"] = tr["logp_ref"]
                    else:
                        lp_old = compute_completion_token_logprobs(
                            model, tr["input_ids"].to(device), tr["labels"].to(device), chunk_tokens=64
                        )
                        tr["logp_old"] = lp_old.detach().float().cpu()
                        del lp_old
                if use_cuda:
                    torch.cuda.empty_cache()

    # 4. Run `grpo_epochs` of LUFFY mixed-policy GRPO + auxiliary SFT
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
    accum = max(1, int(grad_accum))

    step_losses: list[float] = []
    step_grpo_losses: list[float] = []
    step_sft_losses: list[float] = []
    step_kls: list[float] = []
    step_grad_norms: list[float] = []
    peak_smi_mb = read_nvidia_smi_vram_mb()

    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False

    order_rng = torch.Generator().manual_seed(int(seed) + 31)
    sft_cursor = 0
    sft_order: list[int] = (
        torch.randperm(len(encoded_sft), generator=order_rng).tolist() if encoded_sft else []
    )
    opt_steps = 0

    for ep in range(max(1, int(grpo_epochs))):
        traj_order: list[int] = (
            torch.randperm(len(active_trajs), generator=order_rng).tolist() if active_trajs else []
        )
        # If no active GRPO groups exist (e.g., all zero variance), still run 1 pass over SFT anchors
        num_chunks = max(1, math.ceil(len(traj_order) / float(accum))) if traj_order else (
            max(1, min(4, math.ceil(len(encoded_sft) / float(accum)))) if (encoded_sft and ep == 0) else 0
        )

        for chunk_i in range(num_chunks):
            optimizer.zero_grad(set_to_none=True)
            grpo_chunk = traj_order[chunk_i * accum : (chunk_i + 1) * accum]
            accum_grpo_loss = 0.0
            accum_sft_loss = 0.0
            chunk_kls: list[float] = []
            did_backward = False

            if grpo_chunk:
                inv_g = 1.0 / float(len(grpo_chunk))
                for t_idx in grpo_chunk:
                    tr = active_trajs[t_idx]
                    inp_ids = tr["input_ids"].to(device)
                    lbls = tr["labels"].to(device)
                    lp_pi = compute_completion_token_logprobs(model, inp_ids, lbls, chunk_tokens=64)
                    l_g, kl_v, _ = compute_luffy_grpo_trajectory_loss(
                        lp_pi,
                        tr["logp_old"].to(device),
                        tr["logp_ref"].to(device),
                        advantage=tr["advantage"],
                        is_off_policy=tr["is_off_policy"],
                        eps=eps,
                        luffy_gamma=luffy_gamma,
                        beta_kl=beta_kl,
                    )
                    scaled_lg = l_g * inv_g
                    scaled_lg.backward()
                    did_backward = True
                    accum_grpo_loss += float(scaled_lg.detach().cpu().item())
                    chunk_kls.append(kl_v)
                    del inp_ids, lbls, lp_pi, l_g, scaled_lg

            # Interleave 1–2 auxiliary SFT examples (SOAR + syntax anchors) weighted by `lambda_sft`
            if encoded_sft and float(lambda_sft) > 0.0:
                n_sft_step = min(len(encoded_sft), 2 if grpo_chunk else accum)
                inv_s = float(lambda_sft) / float(n_sft_step)
                for _ in range(n_sft_step):
                    if sft_cursor >= len(sft_order):
                        sft_order = torch.randperm(len(encoded_sft), generator=order_rng).tolist()
                        sft_cursor = 0
                    s_inp, s_lbl = encoded_sft[sft_order[sft_cursor]]
                    sft_cursor += 1
                    s_inp = s_inp.to(device)
                    s_lbl = s_lbl.to(device)
                    ce = _compute_chunked_causal_lm_loss(model, s_inp, s_lbl, chunk_tokens=64)
                    scaled_sft = ce * inv_s
                    scaled_sft.backward()
                    did_backward = True
                    accum_sft_loss += float(scaled_sft.detach().cpu().item())
                    del s_inp, s_lbl, ce, scaled_sft

            if not did_backward:
                continue

            gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(grad_clip_norm)))
            optimizer.step()
            opt_steps += 1
            tot_l = accum_grpo_loss + accum_sft_loss
            mean_kl_c = sum(chunk_kls) / max(1, len(chunk_kls)) if chunk_kls else 0.0
            step_losses.append(round(tot_l, 6))
            step_grpo_losses.append(round(accum_grpo_loss, 6))
            step_sft_losses.append(round(accum_sft_loss, 6))
            step_kls.append(round(mean_kl_c, 6))
            step_grad_norms.append(round(gn, 6))

            if use_cuda:
                torch.cuda.empty_cache()
            if opt_steps == 1 or opt_steps % 4 == 0:
                cur_smi = read_nvidia_smi_vram_mb()
                if cur_smi > peak_smi_mb:
                    peak_smi_mb = cur_smi
            time.sleep(0.03)

    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )
    max_weight_delta = _max_abs_lora_weight_delta(model, weights_before)

    # 5. Save `safetensors` adapter (ZERO pickle) + exact roundtrip & `lora_scale=0.0` verification
    save_cfg = save_lora_adapter_safetensors(
        model,
        output_dir,
        metadata={
            "base_model": model_name,
            "trainer": "luffy_mixed_policy_grpo_soar_v1",
            "quantize_4bit": bool(quantize_4bit),
            "allow_off_policy": bool(allow_off_policy),
            "active_groups": active_group_count,
            "skipped_zero_var_groups": skipped_zero_var_count,
            "off_policy_injected": off_policy_injected_count,
            "on_policy_trajs": on_policy_count,
            "sft_pairs_count": len(encoded_sft),
            "optimizer_name": optimizer_name,
            "opt_steps": opt_steps,
            "grpo_epochs": int(grpo_epochs),
            "eps": float(eps),
            "luffy_gamma": float(luffy_gamma),
            "beta_kl": float(beta_kl),
            "lambda_sft": float(lambda_sft),
            "lr": float(lr),
            "max_abs_weight_delta": max_weight_delta,
        },
    )

    roundtrip_exact = False
    roundtrip_max_abs_diff = -1.0
    lora_scale_zero_exact = False
    lora_scale_zero_max_abs_diff = -1.0
    lora_scale_zero_extra_vram_mb = 0.0
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    if verify_roundtrip and probe_ids_cpu is not None:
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

        if base_unwrapped_logits is not None:
            v_b = torch.cuda.memory_allocated() if use_cuda else 0
            set_lora_scale(model, 0.0)
            with torch.no_grad():
                ref_logits = model(input_ids=probe_ids).logits.detach().float().cpu()
            v_a = torch.cuda.memory_allocated() if use_cuda else 0
            set_lora_scale(model, 1.0)
            lora_scale_zero_max_abs_diff = float((ref_logits - base_unwrapped_logits).abs().max().item())
            lora_scale_zero_exact = lora_scale_zero_max_abs_diff <= 1e-4
            lora_scale_zero_extra_vram_mb = round(max(0.0, (v_a - v_b) / (1024.0 * 1024.0)), 4)

    cur_smi = read_nvidia_smi_vram_mb()
    if cur_smi > peak_smi_mb:
        peak_smi_mb = cur_smi

    del optimizer, trainable_params, model
    release_torch_cuda_memory()
    gc.collect()
    after_cleanup_mb = read_nvidia_smi_vram_mb()

    elapsed_sec = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "model_name": model_name,
        "quantize_4bit": bool(quantize_4bit),
        "allow_off_policy": bool(allow_off_policy),
        "zero_pickle": True,
        "ollama_unload": ollama_info,
        "lora_info": {
            "num_lora_layers": inject_info["num_lora_layers"],
            "trainable_params": inject_info["trainable_params"],
            "rank": int(rank),
            "alpha": float(alpha),
            "max_abs_weight_delta": max_weight_delta,
        },
        "grpo_stats": {
            "total_input_groups": len(groups),
            "active_groups": active_group_count,
            "skipped_zero_var_groups": skipped_zero_var_count,
            "on_policy_trajectories": on_policy_count,
            "off_policy_injected": off_policy_injected_count,
            "sft_pairs_count": len(encoded_sft),
            "optimizer_name": optimizer_name,
            "opt_steps": opt_steps,
            "loss_start": step_losses[0] if step_losses else 0.0,
            "loss_end": step_losses[-1] if step_losses else 0.0,
            "kl_ref_mode": effective_kl_ref_mode,
            "mean_kl": round(sum(step_kls) / max(1, len(step_kls)), 6) if step_kls else 0.0,
            "mean_kl_vs_ref": round(sum(step_kls) / max(1, len(step_kls)), 6) if step_kls else 0.0,
            "max_kl": round(max(step_kls), 6) if step_kls else 0.0,
            "step_losses": step_losses,
            "step_grpo_losses": step_grpo_losses,
            "step_sft_losses": step_sft_losses,
            "step_kls": step_kls,
            "step_grad_norms": step_grad_norms,
        },
        "safetensors_adapter": {
            "dir": str(Path(output_dir).resolve()),
            "weights_sha256": save_cfg["weights_sha256"],
            "num_tensors": save_cfg["num_tensors"],
            "roundtrip_exact": roundtrip_exact,
            "roundtrip_max_abs_diff": roundtrip_max_abs_diff,
        },
        "lora_scale_zero_verification": {
            "exact": lora_scale_zero_exact,
            "max_logit_diff": lora_scale_zero_max_abs_diff,
            "extra_vram_mb": lora_scale_zero_extra_vram_mb,
        },
        "vram_mb": {
            "baseline_nvidia_smi_mb": vram_baseline_mb,
            "peak_torch_allocated_mb": peak_alloc_mb,
            "peak_torch_reserved_mb": peak_reserved_mb,
            "peak_nvidia_smi_mb": peak_smi_mb,
            "after_cleanup_nvidia_smi_mb": after_cleanup_mb,
            "within_5_5gb_process_budget": peak_alloc_mb <= 5632.0,
            "within_9_0gb_total_budget": (peak_smi_mb <= 9216.0) if peak_smi_mb >= 0 else True,
        },
        "elapsed_sec": elapsed_sec,
    }


def train_grpo_in_subprocess(
    model_name: str,
    groups: Sequence[dict[str, Any]],
    sft_pairs: Sequence[dict[str, str]],
    output_dir: str | Path,
    *,
    init_adapter_dir: str | Path | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    grpo_epochs: int = 2,
    eps: float = 0.2,
    luffy_gamma: float = 0.1,
    beta_kl: float = 0.04,
    lambda_sft: float = 0.25,
    grad_accum: int = 4,
    grad_clip_norm: float = 1.0,
    max_seq_len: int = 1024,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
    seed: int = 0,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    quantize_4bit: bool = True,
    allow_off_policy: bool = True,
    verify_roundtrip: bool = True,
    use_paged_adamw_8bit: bool = False,
    kl_ref_mode: str = "base",
    timeout_sec: float = 1800.0,
) -> dict[str, Any]:
    """Execute LUFFY mixed-policy GRPO + SOAR training inside an isolated Python subprocess (100% CUDA reclamation)."""
    root = _repo_root_dir()
    sandbox_base = root / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    parent_baseline_smi = read_nvidia_smi_vram_mb()

    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix="rsi_grpo_train_") as td:
        td_p = Path(td)
        payload_path = td_p / "grpo_payload.json"
        result_path = td_p / "grpo_result.json"
        payload = {
            "model_name": model_name,
            "groups": list(groups),
            "sft_pairs": list(sft_pairs),
            "output_dir": str(Path(output_dir).resolve()),
            "init_adapter_dir": str(Path(init_adapter_dir).resolve()) if init_adapter_dir else None,
            "rank": int(rank),
            "alpha": float(alpha),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grpo_epochs": int(grpo_epochs),
            "eps": float(eps),
            "luffy_gamma": float(luffy_gamma),
            "beta_kl": float(beta_kl),
            "lambda_sft": float(lambda_sft),
            "grad_accum": int(grad_accum),
            "grad_clip_norm": float(grad_clip_norm),
            "max_seq_len": int(max_seq_len),
            "target_modules": list(target_modules),
            "seed": int(seed),
            "system_prompt": str(system_prompt),
            "quantize_4bit": bool(quantize_4bit),
            "allow_off_policy": bool(allow_off_policy),
            "verify_roundtrip": bool(verify_roundtrip),
            "use_paged_adamw_8bit": bool(use_paged_adamw_8bit),
            "kl_ref_mode": str(kl_ref_mode),
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        sub_env = dict(os.environ)
        sub_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        creation_flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                "rsi.grpo_trainer",
                "--payload",
                str(payload_path),
                "--out",
                str(result_path),
            ],
            cwd=str(root),
            env=sub_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_sec),
            creationflags=creation_flags,
        )
        if proc.returncode != 0 or not result_path.is_file():
            raise RuntimeError(
                f"train_grpo_in_subprocess failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '')[-700:]}"
            )
        report = json.loads(result_path.read_text(encoding="utf-8"))

    time.sleep(0.3)
    after_exit_smi = read_nvidia_smi_vram_mb()
    report.setdefault("vram_mb", {})
    report["vram_mb"]["parent_baseline_nvidia_smi_mb"] = parent_baseline_smi
    report["vram_mb"]["after_subprocess_exit_nvidia_smi_mb"] = after_exit_smi
    report["subprocess_isolated"] = True
    return report


def _cli_main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Subprocess GPU-isolated worker for LUFFY Mixed-Policy GRPO + SOAR")
    ap.add_argument("--payload", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    p = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    res = train_grpo_offline_from_base(
        model_name=p["model_name"],
        groups=p["groups"],
        sft_pairs=p["sft_pairs"],
        output_dir=p["output_dir"],
        init_adapter_dir=p.get("init_adapter_dir"),
        rank=int(p.get("rank", 8)),
        alpha=float(p.get("alpha", 16.0)),
        lr=float(p.get("lr", 5e-5)),
        weight_decay=float(p.get("weight_decay", 0.01)),
        grpo_epochs=int(p.get("grpo_epochs", 2)),
        eps=float(p.get("eps", 0.2)),
        luffy_gamma=float(p.get("luffy_gamma", 0.1)),
        beta_kl=float(p.get("beta_kl", 0.04)),
        lambda_sft=float(p.get("lambda_sft", 0.25)),
        grad_accum=int(p.get("grad_accum", 4)),
        grad_clip_norm=float(p.get("grad_clip_norm", 1.0)),
        max_seq_len=int(p.get("max_seq_len", 1024)),
        target_modules=tuple(p.get("target_modules") or DEFAULT_LORA_TARGET_MODULES),
        seed=int(p.get("seed", 0)),
        system_prompt=str(p.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
        quantize_4bit=bool(p.get("quantize_4bit", True)),
        allow_off_policy=bool(p.get("allow_off_policy", True)),
        verify_roundtrip=bool(p.get("verify_roundtrip", True)),
        use_paged_adamw_8bit=bool(p.get("use_paged_adamw_8bit", False)),
        kl_ref_mode=str(p.get("kl_ref_mode", "base")),
    )
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _cli_main()
