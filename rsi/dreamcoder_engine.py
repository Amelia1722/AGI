"""NEURO-RSI Phase R2 Stage R2-1D — DreamCoder/Stitch Neural-Guided OE Coevolution Engine.

Implements RFC_R2_1D_DREAMCODER_STITCH_OE.md §4–§5 strictly domain-agnostically:
- Fixed-Base 4-bit NF4 `Qwen/Qwen2.5-Coder-3B-Instruct` Bi-Encoder recognition model
  (1-forward mean-pooled normalized embeddings, cosine similarity with `tau=0.07`, ZERO
  autoregressive generation for guidance, dynamic zero-shot scoring for newly promoted
  Stitch `concept_lib` functions).
- Strict `batch_size <= 2`, `set_lora_scale(model, 0.0)` zero-extra-VRAM reference policy
  for KL regularization (`beta_kl=0.04`) and `ablation_no_weight_update`, plus Chunked CE
  syntax anchor protection (`lambda_sft=0.05`) maintaining `6/6` syntax regression.
- Sleep 1: Stitch top-down lambda compression (`rsi/stitch_compressor.py`).
- Sleep 2: CPU PCFG Dreaming (300 sampled programs -> up to 200 verified, deterministic,
  non-identity, non-constant, type-consistent, `Overlap == 0` synthetic tasks per gen).
- Strict Fair 7-Arm Evaluation under identical `BudgetContract` (`max_nodes=15,000`,
  `timeout_sec=3.0s/task`) graded by immutable `ConstitutionalJudge`, plus Gate 4 transfer.
- ZERO external AI/API/Ollama, ZERO `pickle`, ZERO `torch.save`/`torch.load`, ZERO `app/`,
  ZERO benchmark/category/rule vocabulary (`audit_rsi_core_purity` PASS, `EvalLeak == 0`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

from core.tool_execution_protocol import SandboxPolicy, ToolExecutionProtocol
from rsi.constitution import ConstitutionalJudge, audit_rsi_candidate_ast, verify_zero_eval_leak
from rsi.local_lora_trainer import (
    DEFAULT_LORA_TARGET_MODULES,
    DEFAULT_SYSTEM_PROMPT,
    PureTorchLoRALinear,
    _compute_chunked_causal_lm_loss,
    _encode_sft_pair,
    _load_causal_lm_model,
    generate_with_local_model_in_subprocess,
    inject_lora_adapters,
    load_lora_adapter_safetensors,
    read_nvidia_smi_vram_mb,
    release_torch_cuda_memory,
    save_lora_adapter_safetensors,
    set_lora_scale,
    unload_all_ollama_models,
)
from rsi.r2_coevolution_engine import (
    build_blind_inductive_prompt,
    build_prompt_from_examples,
    extract_fenced_python_code,
    verify_candidate_train_only,
)
from rsi.soar_engine import (
    SYNTAX_REGRESSION_TASKS,
    _SYNTAX_REG_WORKER,
    build_default_syntax_anchors,
)
from rsi.stitch_compressor import (
    StitchSleepResult,
    count_duplicate_concepts,
    count_semantic_duplicate_concepts,
    run_stitch_sleep_compression,
)
from rsi.task_protocol import ArenaTask
from rsi.typed_oe_search import (
    CORE_PRIMITIVES,
    CORE_PRIMITIVE_NAMES,
    T_BOOL,
    T_FN_I2B,
    T_FN_I2I,
    T_FN_II2I,
    T_INT,
    T_LIST,
    EvolvedConcept,
    ExprNode,
    TypedSearchResult,
    build_concept_lib_source,
    compile_expr_to_python,
    eval_expr_on_examples,
    search_typed_obs_equiv,
)


def _repo_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


# ==============================================================================
# 1. Unified BudgetContract & Strictly Blind Embedding Text Builders
# ==============================================================================


@dataclass(frozen=True)
class DreamCoderBudgetContract:
    """Identical search & compute budget enforced across ALL 7 comparison arms (RFC §5)."""

    max_nodes: int = 15000
    timeout_sec: float = 3.0
    max_expr_size: int = 14
    alpha_size: float = 0.35
    tau: float = 0.07
    max_vram_mb: int = 5632
    max_llm_forwards_per_task: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_nodes": int(self.max_nodes),
            "timeout_sec": float(self.timeout_sec),
            "max_expr_size": int(self.max_expr_size),
            "alpha_size": float(self.alpha_size),
            "tau": float(self.tau),
            "max_vram_mb": int(self.max_vram_mb),
            "max_llm_forwards_per_task": int(self.max_llm_forwards_per_task),
        }


def compute_io_fingerprint(examples: Sequence[tuple[Any, Any]]) -> str:
    """Exact match to `BlindTaskView.train_fingerprint` for zero-overlap enforcement."""
    raw = json.dumps(
        [(inp, out) for inp, out in examples],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def build_blind_task_embedding_text(
    input_schema: str,
    examples: Sequence[tuple[Any, Any]],
) -> str:
    """Strictly blind task representation for Bi-Encoder (ZERO task IDs, categories, or OOD inputs)."""
    lines = [
        f"{json.dumps(inp, separators=(',', ':'))} -> {json.dumps(out, separators=(',', ':'))}"
        for inp, out in examples
    ]
    return (
        f"Schema: {input_schema}\n"
        "Input-output transformation examples:\n"
        + "\n".join(lines)
        + "\nSelect the functional operators needed to synthesize this rule."
    )


def build_task_embedding_text_from_arena(task: ArenaTask) -> str:
    """Build strictly blind embedding text directly from `BlindTaskView`."""
    bv = task.view.to_blind_prompt_dict()
    pairs = [(ex["input"], ex["output"]) for ex in bv["train_examples"]]
    return build_blind_task_embedding_text(str(bv["input_schema"]), pairs)


def build_operator_catalog(
    concepts: Sequence[EvolvedConcept],
) -> tuple[list[str], list[str]]:
    """Return `(op_names, op_code_texts)` covering all `CORE_PRIMITIVES` + evolved `concept_lib`."""
    names: list[str] = [p.name for p in CORE_PRIMITIVES]
    texts: list[str] = [p.code_repr for p in CORE_PRIMITIVES]
    for c in concepts:
        names.append(c.name)
        texts.append(c.code_repr())
    return names, texts


def expr_to_target_op_distribution(
    expr: ExprNode,
    op_names: Sequence[str],
    *,
    label_smoothing: float = 0.02,
) -> list[float]:
    """Convert an `ExprNode` into a normalized target probability distribution over `op_names`."""
    used = expr.collect_ops(include_structural=False)
    op_set = set(op_names)
    counts = Counter(op for op in used if op in op_set)
    n = max(1, len(op_names))
    total = sum(counts.values())
    if total <= 0:
        return [1.0 / float(n)] * n
    eps = max(0.0, min(0.2, float(label_smoothing)))
    return [
        (1.0 - eps) * (float(counts.get(op, 0)) / float(total)) + eps / float(n)
        for op in op_names
    ]


# ==============================================================================
# 2. Core Pure-PyTorch Bi-Encoder Embedding & LoRA Training (CPU/GPU Shared)
# ==============================================================================


def _tokenize_batch(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize a small batch (`<= batch_size`) with padding into `(input_ids, attention_mask)`."""
    enc = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=int(max_seq_len),
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device=device, dtype=torch.long)
    if "attention_mask" in enc:
        attention_mask = enc["attention_mask"].to(device=device, dtype=torch.long)
    else:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return input_ids, attention_mask


def extract_mean_pooled_embedding(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """1-Forward mean-pooled L2-normalized last hidden state (ZERO autoregressive decoding)."""
    if hasattr(model, "model") and isinstance(getattr(model, "model"), nn.Module):
        out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    else:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(out, "last_hidden_state"):
            hidden = out.last_hidden_state
        elif isinstance(out, tuple):
            hidden = out[0]
        else:
            hidden = out
    mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    pooled = (hidden * mask).sum(dim=1) / denom
    return F.normalize(pooled.float(), p=2, dim=-1, eps=1e-8)


def compute_biencoder_op_probs_on_module(
    model: nn.Module,
    tokenizer: Any,
    task_texts: Sequence[str],
    op_texts: Sequence[str],
    op_names: Sequence[str],
    *,
    tau: float = 0.07,
    batch_size: int = 2,
    max_seq_len: int = 384,
    use_base_only: bool = False,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    """Compute `P(op | task)` via 1-forward Bi-Encoder cosine similarity (`batch_size <= 2`)."""
    if not task_texts or not op_texts:
        return []
    dev = device or next(model.parameters()).device
    bs = max(1, min(2, int(batch_size)))
    prev_mode = model.training
    model.eval()

    if use_base_only:
        set_lora_scale(model, 0.0)
    else:
        set_lora_scale(model, 1.0)

    try:
        with torch.no_grad():
            op_chunks: list[torch.Tensor] = []
            for start in range(0, len(op_texts), bs):
                ids, mask = _tokenize_batch(tokenizer, op_texts[start : start + bs], max_seq_len=max_seq_len, device=dev)
                op_chunks.append(extract_mean_pooled_embedding(model, ids, mask))
            h_ops = torch.cat(op_chunks, dim=0)  # [M, D]

            results: list[dict[str, float]] = []
            for start in range(0, len(task_texts), bs):
                ids, mask = _tokenize_batch(
                    tokenizer, task_texts[start : start + bs], max_seq_len=max_seq_len, device=dev
                )
                h_tasks = extract_mean_pooled_embedding(model, ids, mask)  # [B, D]
                logits = torch.matmul(h_tasks, h_ops.transpose(0, 1)) / float(tau)
                probs = F.softmax(logits, dim=-1).cpu().tolist()
                for row in probs:
                    results.append({name: float(p) for name, p in zip(op_names, row)})
            return results
    finally:
        set_lora_scale(model, 1.0)
        model.train(prev_mode)


def train_biencoder_lora_on_module(
    model: nn.Module,
    tokenizer: Any,
    train_items: Sequence[dict[str, Any]],
    op_texts: Sequence[str],
    op_names: Sequence[str],
    syntax_sft_pairs: Sequence[dict[str, str]] = (),
    *,
    tau: float = 0.07,
    beta_kl: float = 0.12,
    lambda_sft: float = 0.05,
    lr: float = 8e-5,
    weight_decay: float = 0.01,
    steps: int = 24,
    grad_accum_tasks: int = 8,
    real_grad_share: float = 0.60,
    batch_size: int = 2,
    max_seq_len: int = 384,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train LoRA adapters on Bi-Encoder operator distribution + KL (`lora_scale=0.0`) + syntax CE.

    Uses exact two-pass chain-rule gradient accumulation over `H_task` and `H_op` so EVERY
    forward/backward strictly satisfies `batch_size <= 2` while computing the exact full
    Bi-Encoder gradient with zero approximation.
    """
    if not train_items or not op_texts:
        return {
            "steps_run": 0,
            "loss_start": 0.0,
            "loss_end": 0.0,
            "mean_kl": 0.0,
            "max_abs_weight_delta": 0.0,
        }

    dev = device or next(model.parameters()).device
    bs = max(1, min(2, int(batch_size)))
    rng = random.Random(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found for Bi-Encoder training")

    # Snapshot initial LoRA weights to measure exact `max_abs_weight_delta`
    init_snap: list[torch.Tensor] = [p.detach().float().cpu().clone() for p in trainable]

    # Pre-encode syntax anchor pairs if provided and model exposes lm_head
    encoded_sft: list[tuple[torch.Tensor, torch.Tensor]] = []
    if syntax_sft_pairs and float(lambda_sft) > 0.0 and hasattr(model, "lm_head"):
        for sp in syntax_sft_pairs:
            encoded_sft.append(
                _encode_sft_pair(
                    tokenizer,
                    sp["prompt"],
                    sp["completion"],
                    max_seq_len=max_seq_len,
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                )
            )

    # Precompute frozen reference operator embeddings `H_op_ref` once (`lora_scale=0.0`, 0 extra VRAM)
    model.eval()
    set_lora_scale(model, 0.0)
    with torch.no_grad():
        op_ref_chunks: list[torch.Tensor] = []
        for s in range(0, len(op_texts), bs):
            ids, mask = _tokenize_batch(tokenizer, op_texts[s : s + bs], max_seq_len=max_seq_len, device=dev)
            op_ref_chunks.append(extract_mean_pooled_embedding(model, ids, mask))
        h_op_ref = torch.cat(op_ref_chunks, dim=0)  # [M, D]

        # Precompute frozen reference task probabilities `log_p_ref` for all train_items
        ref_log_probs: list[torch.Tensor] = []
        for s in range(0, len(train_items), bs):
            chunk_texts = [str(it["task_text"]) for it in train_items[s : s + bs]]
            ids, mask = _tokenize_batch(tokenizer, chunk_texts, max_seq_len=max_seq_len, device=dev)
            ht_ref = extract_mean_pooled_embedding(model, ids, mask)
            lpr = F.log_softmax(torch.matmul(ht_ref, h_op_ref.transpose(0, 1)) / float(tau), dim=-1)
            for row in lpr:
                ref_log_probs.append(row.detach().cpu())

    set_lora_scale(model, 1.0)
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
    num_items = len(train_items)
    step_tasks = max(bs, min(int(grad_accum_tasks), max(bs, num_items)))
    real_indices = [i for i, it in enumerate(train_items) if str(it.get("source", "")) == "train_real"]
    dream_indices = [i for i, it in enumerate(train_items) if str(it.get("source", "")) != "train_real"]
    r_share = max(0.50, min(0.95, float(real_grad_share)))

    losses: list[float] = []
    kl_vals: list[float] = []

    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)

        # RFC §7.1 (3): Stratified sampling guaranteeing real-solution total gradient contribution >= 50%
        if real_indices and dream_indices:
            n_real = max(1, step_tasks // 2)
            n_dream = max(1, step_tasks - n_real)
            picked_real = rng.choices(real_indices, k=n_real)
            picked_dream = rng.choices(dream_indices, k=n_dream)
            chosen_indices = picked_real + picked_dream
            chosen_weights = [r_share / float(n_real)] * n_real + [(1.0 - r_share) / float(n_dream)] * n_dream
        else:
            item_weights = [max(0.1, float(it.get("weight", 1.0))) for it in train_items]
            chosen_indices = rng.choices(range(num_items), weights=item_weights, k=step_tasks)
            raw_w = [max(0.1, float(train_items[idx].get("weight", 1.0))) for idx in chosen_indices]
            tot_w = max(1e-6, sum(raw_w))
            chosen_weights = [w / tot_w for w in raw_w]

        # Pass A (no_grad): compute current operator embeddings `H_op_cur`
        model.eval()
        set_lora_scale(model, 1.0)
        with torch.no_grad():
            cur_chunks: list[torch.Tensor] = []
            for s in range(0, len(op_texts), bs):
                ids, mask = _tokenize_batch(tokenizer, op_texts[s : s + bs], max_seq_len=max_seq_len, device=dev)
                cur_chunks.append(extract_mean_pooled_embedding(model, ids, mask))
            h_op_cur_det = torch.cat(cur_chunks, dim=0)  # [M, D]

        # Pass B (train, task side, `batch_size <= 2`): accumulate task gradients + exact dL/dH_op
        model.train()
        set_lora_scale(model, 1.0)
        accum_grad_h_op = torch.zeros_like(h_op_cur_det)
        step_loss_val = 0.0
        step_kl_sum = 0.0

        for s in range(0, len(chosen_indices), bs):
            sub_idx = chosen_indices[s : s + bs]
            sub_texts = [str(train_items[i]["task_text"]) for i in sub_idx]
            sub_q = torch.tensor(
                [train_items[i]["target_dist"] for i in sub_idx],
                dtype=torch.float32,
                device=dev,
            )
            sub_w = torch.tensor(
                chosen_weights[s : s + bs],
                dtype=torch.float32,
                device=dev,
            )
            sub_lpr = torch.stack([ref_log_probs[i] for i in sub_idx], dim=0).to(device=dev)

            ids, mask = _tokenize_batch(tokenizer, sub_texts, max_seq_len=max_seq_len, device=dev)
            h_task = extract_mean_pooled_embedding(model, ids, mask)  # [B, D]
            h_op_leaf = h_op_cur_det.detach().clone().requires_grad_(True)

            logits = torch.matmul(h_task, h_op_leaf.transpose(0, 1)) / float(tau)
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()

            ce = -(sub_q * log_p).sum(dim=-1)
            kl = (p * (log_p - sub_lpr)).sum(dim=-1).clamp_min(0.0)
            loss_b = (sub_w * (ce + float(beta_kl) * kl)).sum()
            loss_b.backward()

            if h_op_leaf.grad is not None:
                accum_grad_h_op.add_(h_op_leaf.grad.detach())
            step_loss_val += float(loss_b.detach().cpu().item())
            step_kl_sum += float((sub_w * kl).sum().detach().cpu().item())

        # Pass C (train, operator side, `batch_size <= 2`): exact chain-rule backward through `H_op`
        for s in range(0, len(op_texts), bs):
            e = min(s + bs, len(op_texts))
            g_slice = accum_grad_h_op[s:e]
            if float(g_slice.abs().max().item()) <= 1e-12:
                continue
            ids, mask = _tokenize_batch(tokenizer, op_texts[s:e], max_seq_len=max_seq_len, device=dev)
            h_op_chunk = extract_mean_pooled_embedding(model, ids, mask)
            surrogate = (h_op_chunk * g_slice).sum()
            surrogate.backward()

        # Pass D (syntax anchor protection via Chunked CE, `lambda_sft = 0.05`)
        if encoded_sft and float(lambda_sft) > 0.0:
            s_ids, s_lbl = encoded_sft[step % len(encoded_sft)]
            sft_loss = _compute_chunked_causal_lm_loss(
                model,
                s_ids.to(dev),
                s_lbl.to(dev),
                chunk_tokens=64,
            )
            (float(lambda_sft) * sft_loss).backward()

        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        losses.append(step_loss_val)
        kl_vals.append(step_kl_sum)

        if dev.type == "cuda" and (step + 1) % 4 == 0:
            torch.cuda.empty_cache()
            time.sleep(0.02)

    model.eval()
    set_lora_scale(model, 1.0)
    max_delta = 0.0
    for p, p0 in zip(trainable, init_snap):
        d = float((p.detach().float().cpu() - p0).abs().max().item())
        if d > max_delta:
            max_delta = d

    return {
        "steps_run": len(losses),
        "loss_start": round(losses[0], 6) if losses else 0.0,
        "loss_end": round(losses[-1], 6) if losses else 0.0,
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
        "max_abs_weight_delta": round(max_delta, 8),
    }


# ==============================================================================
# 3. Subprocess-Isolated 4-bit GPU Bi-Encoder Score & Train Workers
# ==============================================================================


def _score_biencoder_in_process(payload: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    unload_all_ollama_models()
    release_torch_cuda_memory()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    model_name = str(payload["model_name"])
    quantize_4bit = bool(payload.get("quantize_4bit", True))
    adapter_dir = payload.get("adapter_dir")
    use_base_only = bool(payload.get("use_base_only", False))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = _load_causal_lm_model(
        model_name,
        use_cuda=use_cuda,
        device=device,
        dtype=dtype,
        quantize_4bit=quantize_4bit,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False

    if adapter_dir:
        load_lora_adapter_safetensors(model, Path(adapter_dir))

    probs = compute_biencoder_op_probs_on_module(
        model,
        tokenizer,
        payload["task_texts"],
        payload["op_texts"],
        payload["op_names"],
        tau=float(payload.get("tau", 0.07)),
        batch_size=min(2, max(1, int(payload.get("batch_size", 2)))),
        max_seq_len=int(payload.get("max_seq_len", 384)),
        use_base_only=use_base_only,
        device=device,
    )
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    peak_smi = read_nvidia_smi_vram_mb()

    del model
    release_torch_cuda_memory()
    return {
        "ok": True,
        "op_probs": probs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vram_mb": {
            "peak_torch_allocated_mb": peak_alloc,
            "peak_nvidia_smi_mb": peak_smi,
        },
    }


def _train_biencoder_in_process(payload: dict[str, Any]) -> dict[str, Any]:
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    unload_all_ollama_models()
    release_torch_cuda_memory()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    model_name = str(payload["model_name"])
    quantize_4bit = bool(payload.get("quantize_4bit", True))
    init_adapter_dir = payload.get("init_adapter_dir")
    out_adapter_dir = Path(payload["output_adapter_dir"])
    rank = int(payload.get("rank", 8))
    alpha = float(payload.get("alpha", 16.0))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = _load_causal_lm_model(
        model_name,
        use_cuda=use_cuda,
        device=device,
        dtype=dtype,
        quantize_4bit=quantize_4bit,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False

    # Capture frozen unwrapped base embedding on first task for exact `lora_scale=0.0` verification
    probe_text = str(payload["task_texts_probe"][0]) if payload.get("task_texts_probe") else "def solve(x): return x"
    model.eval()
    with torch.no_grad():
        p_ids, p_mask = _tokenize_batch(tokenizer, [probe_text], max_seq_len=128, device=device)
        base_emb_ref = extract_mean_pooled_embedding(model, p_ids, p_mask).detach().cpu()

    if init_adapter_dir and Path(init_adapter_dir).is_dir():
        load_lora_adapter_safetensors(model, Path(init_adapter_dir))
    else:
        inject_lora_adapters(
            model,
            target_modules=DEFAULT_LORA_TARGET_MODULES,
            rank=rank,
            alpha=alpha,
        )

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    train_stats = train_biencoder_lora_on_module(
        model,
        tokenizer,
        payload["train_items"],
        payload["op_texts"],
        payload["op_names"],
        payload.get("syntax_sft_pairs") or (),
        tau=float(payload.get("tau", 0.07)),
        beta_kl=float(payload.get("beta_kl", 0.12)),
        lambda_sft=float(payload.get("lambda_sft", 0.05)),
        lr=float(payload.get("lr", 8e-5)),
        steps=int(payload.get("steps", 24)),
        grad_accum_tasks=int(payload.get("grad_accum_tasks", 8)),
        real_grad_share=float(payload.get("real_grad_share", 0.60)),
        batch_size=min(2, max(1, int(payload.get("batch_size", 2)))),
        max_seq_len=int(payload.get("max_seq_len", 384)),
        seed=int(payload.get("seed", 0)),
        device=device,
    )

    # Verify exact `set_lora_scale(model, 0.0)` restoration against unwrapped base
    model.eval()
    set_lora_scale(model, 0.0)
    with torch.no_grad():
        emb_scale0 = extract_mean_pooled_embedding(model, p_ids, p_mask).detach().cpu()
    lora_scale0_diff = float((emb_scale0 - base_emb_ref).abs().max().item())
    set_lora_scale(model, 1.0)

    # Save LoRA adapter strictly via `safetensors` + exact roundtrip verification (`max_abs_diff == 0.0`)
    saved_cfg = save_lora_adapter_safetensors(
        model,
        out_adapter_dir,
        metadata={
            "model_name": model_name,
            "quantize_4bit": quantize_4bit,
            "seed": int(payload.get("seed", 0)),
            "train_stats": train_stats,
        },
    )
    loaded_tensors = safetensors_load_file(str(out_adapter_dir / saved_cfg["weights_file"]))
    roundtrip_max_diff = 0.0
    for name, mod in model.named_modules():
        if isinstance(mod, PureTorchLoRALinear):
            da = float((mod.lora_A.detach().cpu() - loaded_tensors[f"{name}.lora_A"]).abs().max().item())
            db = float((mod.lora_B.detach().cpu() - loaded_tensors[f"{name}.lora_B"]).abs().max().item())
            roundtrip_max_diff = max(roundtrip_max_diff, da, db)

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    peak_smi = read_nvidia_smi_vram_mb()

    del model
    release_torch_cuda_memory()
    return {
        "ok": True,
        "train_stats": train_stats,
        "lora_scale0_max_abs_diff": round(lora_scale0_diff, 8),
        "safetensors_adapter": {
            "adapter_dir": str(out_adapter_dir),
            "weights_sha256": saved_cfg["weights_sha256"],
            "roundtrip_max_abs_diff": roundtrip_max_diff,
            "roundtrip_exact": (roundtrip_max_diff == 0.0),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vram_mb": {
            "peak_torch_allocated_mb": peak_alloc,
            "peak_nvidia_smi_mb": peak_smi,
        },
    }


def _run_biencoder_subprocess(
    mode: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    root = _repo_root_dir()
    sandbox_base = root / ".sandbox_tmp"
    sandbox_base.mkdir(parents=True, exist_ok=True)
    parent_baseline = read_nvidia_smi_vram_mb()

    with tempfile.TemporaryDirectory(dir=sandbox_base, prefix=f"rsi_bienc_{mode}_") as td:
        td_p = Path(td)
        p_path = td_p / "payload.json"
        o_path = td_p / "result.json"
        p_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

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
                "rsi.dreamcoder_engine",
                "--mode",
                mode,
                "--payload",
                str(p_path),
                "--out",
                str(o_path),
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
        if proc.returncode != 0 or not o_path.is_file():
            raise RuntimeError(
                f"biencoder subprocess ({mode}) failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '')[-600:]}"
            )
        report = json.loads(o_path.read_text(encoding="utf-8"))

    time.sleep(0.3)
    after_smi = read_nvidia_smi_vram_mb()
    report.setdefault("vram_mb", {})
    report["vram_mb"]["parent_baseline_nvidia_smi_mb"] = parent_baseline
    report["vram_mb"]["after_subprocess_exit_nvidia_smi_mb"] = after_smi
    return report


def score_biencoder_in_subprocess(
    model_name: str,
    task_texts: Sequence[str],
    op_texts: Sequence[str],
    op_names: Sequence[str],
    *,
    adapter_dir: str | Path | None = None,
    use_base_only: bool = False,
    tau: float = 0.07,
    batch_size: int = 2,
    max_seq_len: int = 384,
    quantize_4bit: bool = True,
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    return _run_biencoder_subprocess(
        "score",
        {
            "model_name": model_name,
            "task_texts": list(task_texts),
            "op_texts": list(op_texts),
            "op_names": list(op_names),
            "adapter_dir": str(Path(adapter_dir).resolve()) if adapter_dir else None,
            "use_base_only": bool(use_base_only),
            "tau": float(tau),
            "batch_size": min(2, max(1, int(batch_size))),
            "max_seq_len": int(max_seq_len),
            "quantize_4bit": bool(quantize_4bit),
        },
        timeout_sec=timeout_sec,
    )


def train_biencoder_in_subprocess(
    model_name: str,
    train_items: Sequence[dict[str, Any]],
    op_texts: Sequence[str],
    op_names: Sequence[str],
    output_adapter_dir: str | Path,
    *,
    init_adapter_dir: str | Path | None = None,
    syntax_sft_pairs: Sequence[dict[str, str]] = (),
    tau: float = 0.07,
    beta_kl: float = 0.12,
    lambda_sft: float = 0.05,
    lr: float = 8e-5,
    steps: int = 24,
    grad_accum_tasks: int = 8,
    real_grad_share: float = 0.60,
    batch_size: int = 2,
    max_seq_len: int = 384,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 0,
    quantize_4bit: bool = True,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    probe = [str(train_items[0]["task_text"])] if train_items else ["def solve(x): return x"]
    return _run_biencoder_subprocess(
        "train",
        {
            "model_name": model_name,
            "train_items": list(train_items),
            "op_texts": list(op_texts),
            "op_names": list(op_names),
            "output_adapter_dir": str(Path(output_adapter_dir).resolve()),
            "init_adapter_dir": str(Path(init_adapter_dir).resolve()) if init_adapter_dir else None,
            "syntax_sft_pairs": list(syntax_sft_pairs),
            "task_texts_probe": probe,
            "tau": float(tau),
            "beta_kl": float(beta_kl),
            "lambda_sft": float(lambda_sft),
            "lr": float(lr),
            "steps": int(steps),
            "grad_accum_tasks": int(grad_accum_tasks),
            "real_grad_share": float(real_grad_share),
            "batch_size": min(2, max(1, int(batch_size))),
            "max_seq_len": int(max_seq_len),
            "rank": int(rank),
            "alpha": float(alpha),
            "seed": int(seed),
            "quantize_4bit": bool(quantize_4bit),
        },
        timeout_sec=timeout_sec,
    )


# ==============================================================================
# 4. Sleep 2: CPU PCFG Dreaming (Helmholtz / AZR Synthetic Task Generator)
# ==============================================================================


@dataclass(frozen=True)
class DreamTask:
    """Verified synthetic task sampled from the current typed PCFG + evolved `concept_lib`."""

    dream_id: str
    expr: ExprNode
    examples: tuple[tuple[list[int], list[int]], ...]
    fingerprint: str
    task_text: str


def _sample_int_expr(
    rng: random.Random,
    concepts: Sequence[EvolvedConcept],
    depth: int,
) -> ExprNode:
    x_node = ExprNode("x", (), T_LIST)
    if depth <= 0:
        choice = rng.choice(["c0", "c1", "head", "length"])
        if choice in ("c0", "c1"):
            return ExprNode(choice, (), T_INT)
        return ExprNode(choice, (x_node,), T_INT)

    int_concepts = [c for c in concepts if c.ret_type == T_INT and c.arity == 1 and c.arg_types == (T_LIST,)]
    r = rng.random()
    if int_concepts and r < 0.12:
        c = rng.choice(int_concepts)
        arg = _sample_list_expr(rng, concepts, depth - 1, allow_concepts=False)
        return ExprNode(c.name, (arg,), T_INT)
    if r < 0.55:
        op = rng.choice(["head", "length"])
        arg = _sample_list_expr(rng, concepts, depth - 1, allow_concepts=False)
        return ExprNode(op, (arg,), T_INT)
    op = rng.choice(["add", "sub", "mod"])
    a = _sample_int_expr(rng, concepts, depth - 1)
    b = _sample_int_expr(rng, concepts, depth - 1)
    return ExprNode(op, (a, b), T_INT)


def _sample_fn_i2i(rng: random.Random, concepts: Sequence[EvolvedConcept]) -> ExprNode:
    v0 = ExprNode("$0", (), T_INT)
    kind = rng.random()
    if kind < 0.25:
        return ExprNode("lam1", (ExprNode("add", (v0, v0), T_INT),), T_FN_I2I)
    op = rng.choice(["add", "sub", "mod"])
    rhs = _sample_int_expr(rng, concepts, depth=rng.choice([0, 1]))
    if op == "sub" and rng.random() < 0.35:
        return ExprNode("lam1", (ExprNode(op, (rhs, v0), T_INT),), T_FN_I2I)
    return ExprNode("lam1", (ExprNode(op, (v0, rhs), T_INT),), T_FN_I2I)


def _sample_fn_i2b(rng: random.Random, concepts: Sequence[EvolvedConcept]) -> ExprNode:
    v0 = ExprNode("$0", (), T_INT)
    rhs = _sample_int_expr(rng, concepts, depth=rng.choice([0, 1]))
    if rng.random() < 0.35:
        # Modular predicate such as `mod($0, k) == 0`
        mod_k = rng.choice([ExprNode("add", (ExprNode("c1", (), T_INT), ExprNode("c1", (), T_INT)), T_INT), rhs])
        base = ExprNode("eq", (ExprNode("mod", (v0, mod_k), T_INT), ExprNode("c0", (), T_INT)), T_BOOL)
    else:
        pred = rng.choice(["eq", "lt"])
        if pred == "lt" and rng.random() < 0.5:
            base = ExprNode("lt", (rhs, v0), T_BOOL)
        else:
            base = ExprNode(pred, (v0, rhs), T_BOOL)
    if rng.random() < 0.45:
        base = ExprNode("not_b", (base,), T_BOOL)
    return ExprNode("lam1", (base,), T_FN_I2B)


def _sample_list_expr(
    rng: random.Random,
    concepts: Sequence[EvolvedConcept],
    depth: int,
    *,
    allow_concepts: bool = True,
    concept_select_prob: float = 0.15,
) -> ExprNode:
    x_node = ExprNode("x", (), T_LIST)
    if depth <= 0:
        return x_node

    list_concepts_1 = [c for c in concepts if c.ret_type == T_LIST and c.arity == 1 and c.arg_types == (T_LIST,)]
    list_concepts_2 = [
        c
        for c in concepts
        if c.ret_type == T_LIST and c.arity == 2 and all(t in (T_LIST, T_INT) for t in c.arg_types)
    ]
    all_list_concepts = list_concepts_1 + list_concepts_2
    capped_prob = min(0.20, max(0.0, float(concept_select_prob)))

    # RFC §7.1 (3): NO force_concept injection; concept selection strictly capped <= 0.20
    if allow_concepts and all_list_concepts and rng.random() < capped_prob:
        c = rng.choice(all_list_concepts)
        c_args: list[ExprNode] = []
        for at in c.arg_types:
            if at == T_LIST:
                c_args.append(_sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=False))
            else:
                c_args.append(_sample_int_expr(rng, concepts, max(0, depth - 1)))
        return ExprNode(c.name, tuple(c_args), T_LIST)

    r = rng.random()
    if r < 0.42:
        op = rng.choice(["tail", "init", "rev", "sort"])
        return ExprNode(op, (_sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=allow_concepts),), T_LIST)
    if r < 0.56:
        return ExprNode("singleton", (_sample_int_expr(rng, concepts, max(0, depth - 1)),), T_LIST)
    if r < 0.72:
        a = _sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=allow_concepts)
        b = _sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=False)
        return ExprNode("concat", (a, b), T_LIST)
    if r < 0.84:
        return ExprNode(
            "map_fn",
            (_sample_fn_i2i(rng, concepts), _sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=allow_concepts)),
            T_LIST,
        )
    if r < 0.94:
        return ExprNode(
            "filter_fn",
            (_sample_fn_i2b(rng, concepts), _sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=allow_concepts)),
            T_LIST,
        )
    v0, v1 = ExprNode("$0", (), T_INT), ExprNode("$1", (), T_INT)
    fn2 = ExprNode("lam2", (ExprNode(rng.choice(["add", "sub"]), (v0, v1), T_INT),), T_FN_II2I)
    return ExprNode("scanl_fn", (fn2, _sample_list_expr(rng, concepts, max(0, depth - 1), allow_concepts=allow_concepts)), T_LIST)


def generate_pcfg_dreams(
    train_inputs_pool: Sequence[list[int]],
    concepts: Sequence[EvolvedConcept],
    *,
    holdout_fingerprints: frozenset[str] | set[str],
    exclude_fingerprints: frozenset[str] | set[str] = frozenset(),
    input_schema: str = "list[int] -> list[int]",
    n_samples: int = 300,
    max_accepted: int = 200,
    max_concept_dream_ratio: float = 0.30,
    examples_per_dream: int = 8,
    seed: int = 0,
    generation: int = 1,
) -> tuple[list[DreamTask], int]:
    """Sample up to `n_samples` PCFG programs on CPU and accept up to `max_accepted` verified dreams.

    RFC §7.1 (3): Zero `force_concept` injection; concept selection <= 0.20 and overall concept-bearing
    dream share strictly capped at `<= max_concept_dream_ratio` (default 0.30).
    Guarantees determinism, non-identity, non-constant, type consistency, and `Overlap == 0`.
    """
    if not train_inputs_pool:
        return [], 0

    rng = random.Random(int(seed) + int(generation) * 7919)
    c_map = {c.name: c for c in concepts}
    c_names = frozenset(c_map.keys())
    pool = [list(seq) for seq in train_inputs_pool if isinstance(seq, list) and len(seq) >= 2]
    if len(pool) < examples_per_dream:
        pool = [list(seq) for seq in train_inputs_pool if isinstance(seq, list)]
    if not pool:
        return [], 0

    accepted: list[DreamTask] = []
    concept_dreams_count = 0
    seen_fps: set[str] = set(exclude_fingerprints)
    seen_sexprs: set[str] = set()
    holdout_overlap_hits = 0
    max_ratio = min(0.30, max(0.0, float(max_concept_dream_ratio)))
    concept_cap_abs = int(math.floor(int(max_accepted) * max_ratio))

    for _idx in range(int(n_samples)):
        if len(accepted) >= int(max_accepted):
            break
        depth = rng.choice([2, 2, 3, 3, 4])
        allow_c = bool(concepts) and (concept_dreams_count < concept_cap_abs)
        expr = _sample_list_expr(rng, concepts, depth, allow_concepts=allow_c, concept_select_prob=0.15)
        uses_concept = bool(expr.used_concepts(c_names))
        if uses_concept and concept_dreams_count >= concept_cap_abs:
            continue
        sx = expr.to_sexpr()
        if sx in seen_sexprs or expr.size() < 2 or expr.size() > 14:
            continue

        # Pick 8 deterministic input lists from Train input pool
        if len(pool) >= examples_per_dream:
            sample_inps = rng.sample(pool, examples_per_dream)
        else:
            sample_inps = [rng.choice(pool) for _ in range(examples_per_dream)]

        ok, outs = eval_expr_on_examples(expr, sample_inps, concepts=c_map)
        if not ok or len(outs) != len(sample_inps):
            continue
        # Determinism re-check
        ok2, outs2 = eval_expr_on_examples(expr, sample_inps, concepts=c_map)
        if not ok2 or outs != outs2:
            continue

        # Reject identity and constant-output programs
        if all(o == inp for inp, o in zip(sample_inps, outs)):
            continue
        if len({tuple(o) for o in outs}) <= 1:
            continue
        # Require non-empty outputs on at least half of examples
        if sum(1 for o in outs if len(o) > 0) < max(2, len(outs) // 2):
            continue

        pairs = tuple((list(inp), list(o)) for inp, o in zip(sample_inps, outs))
        fp = compute_io_fingerprint(pairs)
        if fp in holdout_fingerprints:
            holdout_overlap_hits += 1
            continue
        if fp in seen_fps:
            continue

        seen_fps.add(fp)
        seen_sexprs.add(sx)
        dream_text = build_blind_task_embedding_text(input_schema, pairs)
        accepted.append(
            DreamTask(
                dream_id=f"DRM_G{generation}_{len(accepted):03d}",
                expr=expr,
                examples=pairs,
                fingerprint=fp,
                task_text=dream_text,
            )
        )
        if uses_concept:
            concept_dreams_count += 1

    # Final hard-ratio lock: guarantee concept-bearing dreams <= max_ratio of returned dreams
    if accepted and c_names:
        base_dreams = [d for d in accepted if not d.expr.used_concepts(c_names)]
        concept_dreams = [d for d in accepted if d.expr.used_concepts(c_names)]
        max_allowed_c = int(math.floor(len(base_dreams) * max_ratio / max(1e-6, 1.0 - max_ratio)))
        if len(concept_dreams) > max_allowed_c:
            accepted = base_dreams + concept_dreams[:max_allowed_c]

    return accepted, holdout_overlap_hits


# ==============================================================================
# 5. Syntax Regression Evaluator & Gate 4 Transfer Helper
# ==============================================================================


def _evaluate_syntax_6_with_local_model(
    model_name: str,
    adapter_dir: Path | None,
    executor: ToolExecutionProtocol,
    *,
    quantize_4bit: bool = True,
    batch_size: int = 2,
    seed: int = 0,
    vram_sink: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    prompts = [t["prompt"] for t in SYNTAX_REGRESSION_TASKS]
    rep = generate_with_local_model_in_subprocess(
        model_name,
        prompts,
        adapter_dir=adapter_dir,
        temperatures=[0.0] * len(prompts),
        max_new_tokens=256,
        batch_size=min(2, max(1, int(batch_size))),
        seed=int(seed),
        quantize_4bit=bool(quantize_4bit),
        timeout_sec=300.0,
    )
    if vram_sink is not None:
        vm = rep.get("vram_mb") or {}
        b = float(vm.get("parent_baseline_nvidia_smi_mb", 0.0))
        a = float(vm.get("after_subprocess_exit_nvidia_smi_mb", 0.0))
        vram_sink.append(
            {
                "label": f"syntax6_{adapter_dir.name if adapter_dir else 'base'}",
                "peak_torch_allocated_mb": float(vm.get("peak_torch_allocated_mb", 0.0)),
                "peak_nvidia_smi_mb": float(vm.get("peak_nvidia_smi_mb", 0.0)),
                "baseline_mb": b,
                "after_mb": a,
                "delta_mb": round(a - b, 1),
            }
        )

    passed_ids: list[str] = []
    details: dict[str, str] = {}
    for task_spec, raw in zip(SYNTAX_REGRESSION_TASKS, rep.get("outputs") or []):
        tid = str(task_spec["task_id"])
        code = extract_fenced_python_code(str(raw or ""))
        if not code:
            details[tid] = "EMPTY_CODE"
            continue
        ok_ast, r_ast = audit_rsi_candidate_ast(code, allow_concept_lib=False, forbid_memorization=False)
        if not ok_ast:
            details[tid] = f"ast:{r_ast}"
            continue
        res = executor.execute_python_json(
            _SYNTAX_REG_WORKER,
            payload={"code": code, "cases": task_spec["cases"]},
            policy=SandboxPolicy(
                timeout_sec=3.0,
                max_memory_mb=256,
                max_processes=2,
                allow_network=False,
                trusted_solver_worker=True,
            ),
            use_solver_venv=False,
        )
        if res.ok and res.parsed_json and res.parsed_json.get("ok"):
            passed_ids.append(tid)
            details[tid] = "PASS"
        else:
            details[tid] = str((res.parsed_json or {}).get("error") or res.stderr or "failed")[:100]

    return {
        "passed_count": len(passed_ids),
        "total_count": len(SYNTAX_REGRESSION_TASKS),
        "pass_rate": round(len(passed_ids) / max(1, len(SYNTAX_REGRESSION_TASKS)), 4),
        "passed_ids": passed_ids,
        "details": details,
    }


def _evaluate_llm_transfer_suite(
    suite_name: str,
    tasks: Sequence[ArenaTask],
    *,
    model_name: str,
    adapter_dir: Path | None,
    judge: ConstitutionalJudge,
    quantize_4bit: bool = True,
    batch_size: int = 2,
    seed: int = 0,
    enable_z3: bool = False,
    vram_sink: list[dict[str, Any]] | None = None,
    generate_fn: Callable[..., list[str]] | None = None,
) -> dict[str, Any]:
    prompts = [build_blind_inductive_prompt(t, concept_summary="") for t in tasks]
    if generate_fn is not None:
        raw_outs = generate_fn(
            f"gate4_{suite_name}_{adapter_dir.name if adapter_dir else 'G0'}",
            prompts,
            [0.0] * len(prompts),
            seed,
            str(adapter_dir) if adapter_dir else None,
        )
    else:
        rep = generate_with_local_model_in_subprocess(
            model_name,
            prompts,
            adapter_dir=adapter_dir,
            temperatures=[0.0] * len(prompts),
            max_new_tokens=512,
            batch_size=min(2, max(1, int(batch_size))),
            seed=int(seed),
            quantize_4bit=bool(quantize_4bit),
            timeout_sec=1200.0,
        )
        raw_outs = list(rep.get("outputs") or [])
        if vram_sink is not None:
            vm = rep.get("vram_mb") or {}
            b = float(vm.get("parent_baseline_nvidia_smi_mb", 0.0))
            a = float(vm.get("after_subprocess_exit_nvidia_smi_mb", 0.0))
            vram_sink.append(
                {
                    "label": f"gate4_{suite_name}_{adapter_dir.name if adapter_dir else 'G0'}",
                    "peak_torch_allocated_mb": float(vm.get("peak_torch_allocated_mb", 0.0)),
                    "peak_nvidia_smi_mb": float(vm.get("peak_nvidia_smi_mb", 0.0)),
                    "baseline_mb": b,
                    "after_mb": a,
                    "delta_mb": round(a - b, 1),
                }
            )

    solved_ids: list[str] = []
    prev_z3 = judge.enable_z3
    judge.enable_z3 = bool(enable_z3)
    try:
        for task, raw in zip(tasks, raw_outs):
            code = extract_fenced_python_code(str(raw or ""))
            if not code:
                continue
            verdict = judge.verify_candidate(task, code, concept_lib_code="")
            if verdict.passed:
                solved_ids.append(task.view.task_id)
    finally:
        judge.enable_z3 = prev_z3

    return {
        "passed": len(solved_ids),
        "total": len(tasks),
        "pass_at_1": round(len(solved_ids) / max(1, len(tasks)), 4),
        "solved_ids": solved_ids,
    }


# ==============================================================================
# 6. DreamCoder / Stitch Wake-Sleep Coevolution Engine & Fair 7-Arm Evaluator
# ==============================================================================


def trace_concept_lib_non_none_calls(
    task: ArenaTask,
    code: str,
    concept_lib_code: str,
    executor: ToolExecutionProtocol,
) -> tuple[bool, list[str]]:
    """Verify under OS-isolated execution that `concept_lib.<fn>` was actually called and returned non-None (RFC §7.1)."""
    if not concept_lib_code or not concept_lib_code.strip() or not code or not code.strip():
        return False, []
    tr = verify_candidate_train_only(task, code, executor, concept_lib_code=concept_lib_code)
    traced = [str(c) for c in (tr.get("traced_concepts") or []) if str(c)]
    called = bool(tr.get("ast_valid", False)) and bool(tr.get("has_solve", False)) and (len(traced) > 0)
    return called, traced


class DreamCoderStitchEngine:
    """4-Generation DreamCoder/Stitch + Fixed-Base 4-bit 3B Bi-Encoder Coevolution Engine."""

    def __init__(
        self,
        *,
        model_name: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
        checkpoint_dir: str | Path,
        budget: DreamCoderBudgetContract | None = None,
        quantize_4bit: bool = True,
        batch_size: int = 2,
        num_generations: int = 4,
        dream_samples_per_gen: int = 300,
        max_dreams_per_gen: int = 200,
        real_weight: float = 3.0,
        dream_weight: float = 1.0,
        beta_kl: float = 0.12,
        lambda_sft: float = 0.05,
        lr: float = 8e-5,
        train_steps_per_gen: int = 24,
        seed: int = 0,
        # Dependency injection hooks for fast deterministic offline unit tests
        score_fn: Callable[..., list[dict[str, float]]] | None = None,
        train_fn: Callable[..., dict[str, Any]] | None = None,
        syntax_eval_fn: Callable[..., dict[str, Any]] | None = None,
        transfer_gen_fn: Callable[..., list[str]] | None = None,
    ) -> None:
        self.model_name = str(model_name)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.budget = budget or DreamCoderBudgetContract()
        self.quantize_4bit = bool(quantize_4bit)
        self.batch_size = max(1, min(2, int(batch_size)))
        self.num_generations = int(num_generations)
        self.dream_samples_per_gen = int(dream_samples_per_gen)
        self.max_dreams_per_gen = int(max_dreams_per_gen)
        self.real_weight = float(real_weight)
        self.dream_weight = float(dream_weight)
        self.beta_kl = float(beta_kl)
        self.lambda_sft = float(lambda_sft)
        self.lr = float(lr)
        self.train_steps_per_gen = int(train_steps_per_gen)
        self.seed = int(seed)

        self.executor = ToolExecutionProtocol()
        self.judge = ConstitutionalJudge(executor=self.executor, enable_z3=False)

        self.subproc_vram_logs: list[dict[str, Any]] = []
        self.all_train_prompts: list[str] = []
        self.all_eval_prompts: list[str] = []

        self._score_fn = score_fn or self._default_score_fn
        self._train_fn = train_fn or self._default_train_fn
        self._syntax_eval_fn = syntax_eval_fn or self._default_syntax_eval_fn
        self._transfer_gen_fn = transfer_gen_fn

    def _record_vram(self, label: str, rep: dict[str, Any]) -> None:
        vm = rep.get("vram_mb") or {}
        b = float(vm.get("parent_baseline_nvidia_smi_mb", 0.0))
        a = float(vm.get("after_subprocess_exit_nvidia_smi_mb", 0.0))
        self.subproc_vram_logs.append(
            {
                "label": label,
                "peak_torch_allocated_mb": float(vm.get("peak_torch_allocated_mb", 0.0)),
                "peak_nvidia_smi_mb": float(vm.get("peak_nvidia_smi_mb", 0.0)),
                "baseline_mb": b,
                "after_mb": a,
                "delta_mb": round(a - b, 1),
            }
        )

    def _default_score_fn(
        self,
        label: str,
        task_texts: Sequence[str],
        op_texts: Sequence[str],
        op_names: Sequence[str],
        adapter_dir: str | Path | None,
        use_base_only: bool,
    ) -> list[dict[str, float]]:
        rep = score_biencoder_in_subprocess(
            self.model_name,
            task_texts,
            op_texts,
            op_names,
            adapter_dir=adapter_dir,
            use_base_only=use_base_only,
            tau=self.budget.tau,
            batch_size=self.batch_size,
            quantize_4bit=self.quantize_4bit,
        )
        self._record_vram(label, rep)
        return list(rep["op_probs"])

    def _default_train_fn(
        self,
        label: str,
        train_items: Sequence[dict[str, Any]],
        op_texts: Sequence[str],
        op_names: Sequence[str],
        out_adapter_dir: Path,
        init_adapter_dir: Path | None,
        syntax_sft_pairs: Sequence[dict[str, str]],
        seed: int,
    ) -> dict[str, Any]:
        rep = train_biencoder_in_subprocess(
            self.model_name,
            train_items,
            op_texts,
            op_names,
            out_adapter_dir,
            init_adapter_dir=init_adapter_dir,
            syntax_sft_pairs=syntax_sft_pairs,
            tau=self.budget.tau,
            beta_kl=self.beta_kl,
            lambda_sft=self.lambda_sft,
            lr=self.lr,
            steps=self.train_steps_per_gen,
            batch_size=self.batch_size,
            seed=seed,
            quantize_4bit=self.quantize_4bit,
        )
        self._record_vram(label, rep)
        return rep

    def _default_syntax_eval_fn(self, adapter_dir: Path | None, seed: int) -> dict[str, Any]:
        return _evaluate_syntax_6_with_local_model(
            self.model_name,
            adapter_dir,
            self.executor,
            quantize_4bit=self.quantize_4bit,
            batch_size=self.batch_size,
            seed=seed,
            vram_sink=self.subproc_vram_logs,
        )

    def _save_checkpoint(self, name: str, data: dict[str, Any]) -> str:
        p = self.checkpoint_dir / f"{name}.json"
        raw = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)
        p.write_text(raw, encoding="utf-8")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        (self.checkpoint_dir / f"{name}.sha256").write_text(sha, encoding="utf-8")
        return sha

    def _load_checkpoint(self, name: str) -> dict[str, Any] | None:
        p = self.checkpoint_dir / f"{name}.json"
        sp = self.checkpoint_dir / f"{name}.sha256"
        if not (p.is_file() and sp.is_file()):
            return None
        raw = p.read_text(encoding="utf-8")
        expected = sp.read_text(encoding="utf-8").strip()
        actual = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        if actual != expected:
            return None
        return json.loads(raw)

    def _verify_train_program(self, task: ArenaTask, code: str, concept_lib_code: str) -> bool:
        """Strictly train-only OS-isolated verification (NEVER accesses Hold-out or OOD)."""
        v = verify_candidate_train_only(task, code, self.executor, concept_lib_code=concept_lib_code)
        return bool(v["train_all_passed"])

    def run_coevolution_branch(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        holdout_fingerprints: frozenset[str] | set[str],
        resume: bool = True,
    ) -> dict[str, Any]:
        """Execute 4-generation Wake-Sleep DreamCoder/Stitch + 4-bit Bi-Encoder Coevolution."""
        t_branch = time.perf_counter()
        task_by_id = {t.view.task_id: t for t in train_tasks}
        train_texts = [build_task_embedding_text_from_arena(t) for t in train_tasks]
        self.all_train_prompts.extend(train_texts)
        train_fps = {t.view.train_fingerprint for t in train_tasks}

        # Collect input lists from Train 64 ONLY for PCFG Dreaming
        train_inputs_pool: list[list[int]] = []
        for t in train_tasks:
            for ex in t.view.train_examples:
                if isinstance(ex.inp, list):
                    train_inputs_pool.append(list(ex.inp))

        syntax_anchors = build_default_syntax_anchors()
        syntax_sft = [
            {
                "prompt": build_prompt_from_examples(a.input_schema, a.train_examples, concept_summary=""),
                "completion": f"```python\n{a.solution_code.strip()}\n```",
            }
            for a in syntax_anchors
        ]

        concepts: list[EvolvedConcept] = []
        solved_archive: dict[str, ExprNode] = {}
        current_adapter_dir: Path | None = None
        gen_logs: list[dict[str, Any]] = []
        total_dream_overlap = 0

        for gen in range(1, self.num_generations + 1):
            ckpt_name = f"dc_coev_gen_{gen}"
            if resume:
                loaded = self._load_checkpoint(ckpt_name)
                if loaded is not None:
                    concepts = [EvolvedConcept.from_dict(c) for c in loaded["concepts"]]
                    solved_archive = {tid: ExprNode.from_dict(e) for tid, e in loaded["solved_archive"].items()}
                    ad = loaded.get("adapter_dir")
                    current_adapter_dir = Path(ad) if ad else None
                    gen_logs.append(loaded["gen_summary"])
                    total_dream_overlap += int(loaded["gen_summary"].get("dreaming_holdout_overlap", 0))
                    print(
                        f"    [Resume] Coev Gen {gen}/{self.num_generations}: "
                        f"TrainSolved={loaded['gen_summary']['train_64_solved']}/64, "
                        f"Concepts={loaded['gen_summary']['concept_lib_total_count']}",
                        flush=True,
                    )
                    continue

            t_g = time.perf_counter()
            op_names, op_texts = build_operator_catalog(concepts)

            # ---- WAKE PHASE: 1-Forward Bi-Encoder Guidance + Weighted Typed OE Search ----
            op_probs_list = self._score_fn(
                f"coev_g{gen}_wake_score",
                train_texts,
                op_texts,
                op_names,
                current_adapter_dir,
                False,
            )

            wake_solved_this_gen = 0
            wake_nodes_list: list[int] = []
            concept_lib_code_pre = build_concept_lib_source(concepts)
            for task, op_probs in zip(train_tasks, op_probs_list):
                tid = task.view.task_id
                sr = search_typed_obs_equiv(
                    task.view.train_examples,
                    concepts=concepts,
                    op_probs=op_probs,
                    alpha_size=self.budget.alpha_size,
                    max_nodes=self.budget.max_nodes,
                    timeout_sec=self.budget.timeout_sec,
                    max_expr_size=self.budget.max_expr_size,
                )
                wake_nodes_list.append(sr.nodes_explored)
                if sr.found and sr.expr is not None:
                    if self._verify_train_program(task, sr.code, concept_lib_code_pre):
                        wake_solved_this_gen += 1
                        prev = solved_archive.get(tid)
                        # Prefer shorter or concept-using verified expressions
                        if prev is None or sr.expr.size() <= prev.size():
                            solved_archive[tid] = sr.expr

            # ---- SLEEP 1: Stitch Top-Down Lambda Compression ----
            corpus = [(tid, solved_archive[tid]) for tid in sorted(solved_archive.keys())]

            def _verify_rw(tid: str, code: str, lib_code: str) -> bool:
                return self._verify_train_program(task_by_id[tid], code, lib_code)

            sleep1: StitchSleepResult = run_stitch_sleep_compression(
                corpus,
                concepts,
                generation=gen,
                verify_rewritten_fn=_verify_rw,
                probe_inputs=train_inputs_pool,
                max_new_concepts=4,
                max_arity=2,
                prune_after_zero_gens=2,
            )
            concepts = sleep1.updated_concepts
            for tid, rw_expr in sleep1.rewritten_corpus:
                solved_archive[tid] = rw_expr

            lib_path = self.checkpoint_dir / f"concept_lib_gen_{gen}.py"
            lib_path.write_text(sleep1.concept_lib_code, encoding="utf-8")

            # ---- SLEEP 2: PCFG Dreaming (CPU) + 4-bit Bi-Encoder LoRA Update ----
            dreams, dream_overlap = generate_pcfg_dreams(
                train_inputs_pool,
                concepts,
                holdout_fingerprints=holdout_fingerprints,
                exclude_fingerprints=train_fps,
                n_samples=self.dream_samples_per_gen,
                max_accepted=self.max_dreams_per_gen,
                max_concept_dream_ratio=0.30,
                seed=self.seed + gen * 1009,
                generation=gen,
            )
            total_dream_overlap += dream_overlap
            c_names_post = frozenset(c.name for c in concepts)
            dream_concept_cnt = sum(1 for dr in dreams if dr.expr.used_concepts(c_names_post))
            dream_concept_ratio = round(dream_concept_cnt / max(1, len(dreams)), 4) if dreams else 0.0

            # Build training pairs over UPDATED operator catalog (including newly promoted concepts!)
            op_names_post, op_texts_post = build_operator_catalog(concepts)
            train_items: list[dict[str, Any]] = []
            for tid, expr in sorted(solved_archive.items()):
                ttxt = build_task_embedding_text_from_arena(task_by_id[tid])
                train_items.append(
                    {
                        "id": tid,
                        "source": "train_real",
                        "weight": self.real_weight,
                        "task_text": ttxt,
                        "target_dist": expr_to_target_op_distribution(expr, op_names_post),
                    }
                )
            for dr in dreams:
                self.all_train_prompts.append(dr.task_text)
                train_items.append(
                    {
                        "id": dr.dream_id,
                        "source": "pcfg_dream",
                        "weight": self.dream_weight,
                        "task_text": dr.task_text,
                        "target_dist": expr_to_target_op_distribution(dr.expr, op_names_post),
                    }
                )

            next_adapter_dir = self.checkpoint_dir / f"adapter_coev_gen_{gen}"
            train_rep = self._train_fn(
                f"coev_g{gen}_bienc_train",
                train_items,
                op_texts_post,
                op_names_post,
                next_adapter_dir,
                current_adapter_dir,
                syntax_sft,
                self.seed + 20000 + gen * 1000,
            )
            current_adapter_dir = next_adapter_dir

            # Per-generation `6/6` generic Python syntax regression check (RFC §4.1)
            syn_res = self._syntax_eval_fn(current_adapter_dir, self.seed + 30000 + gen * 100)

            ts = train_rep.get("train_stats") or {}
            st = train_rep.get("safetensors_adapter") or {}
            gen_elapsed = round(time.perf_counter() - t_g, 2)
            branch_elapsed = round(time.perf_counter() - t_branch, 2)
            avg_per_gen = branch_elapsed / float(gen)
            est_rem = round(avg_per_gen * float(self.num_generations - gen), 1)

            summary = {
                "generation": gen,
                "elapsed_sec": gen_elapsed,
                "branch_elapsed_sec": branch_elapsed,
                "est_branch_remaining_sec": est_rem,
                "wake_solved_this_gen": wake_solved_this_gen,
                "train_64_solved": len(solved_archive),
                "train_64_solved_ids": sorted(solved_archive.keys()),
                "wake_mean_nodes": round(sum(wake_nodes_list) / max(1, len(wake_nodes_list)), 1),
                "concept_lib_total_count": len(concepts),
                "concept_lib_promoted_new": [c.to_dict() for c in sleep1.promoted_new],
                "concept_lib_pruned": list(sleep1.pruned),
                "concept_lib_delta_mdl": int(sleep1.total_delta_mdl),
                "concept_lib_train_regression": int(sleep1.train_regression_count),
                "concept_lib_duplicate_count": int(sleep1.duplicate_count),
                "concept_lib_semantic_duplicate_count": int(sleep1.semantic_duplicate_count),
                "dreaming_sampled": int(self.dream_samples_per_gen),
                "dreaming_accepted": len(dreams),
                "dreaming_concept_count": int(dream_concept_cnt),
                "dreaming_concept_ratio": float(dream_concept_ratio),
                "dreaming_holdout_overlap": int(dream_overlap),
                "bienc_train_items": len(train_items),
                "bienc_steps": int(ts.get("steps_run", 0)),
                "bienc_loss_start": float(ts.get("loss_start", 0.0)),
                "bienc_loss_end": float(ts.get("loss_end", 0.0)),
                "bienc_mean_kl": float(ts.get("mean_kl", 0.0)),
                "max_abs_weight_delta": float(ts.get("max_abs_weight_delta", 0.0)),
                "lora_scale0_max_abs_diff": float(train_rep.get("lora_scale0_max_abs_diff", 0.0)),
                "safetensors_sha256": str(st.get("weights_sha256", ""))[:12],
                "safetensors_roundtrip_exact": bool(st.get("roundtrip_exact", False)),
                "safetensors_roundtrip_max_abs_diff": float(st.get("roundtrip_max_abs_diff", -1.0)),
                "syntax_6_passed": int(syn_res.get("passed_count", 0)),
                "syntax_6_total": int(syn_res.get("total_count", 6)),
            }
            ckpt_sha = self._save_checkpoint(
                ckpt_name,
                {
                    "generation": gen,
                    "adapter_dir": str(current_adapter_dir),
                    "concepts": [c.to_dict() for c in concepts],
                    "solved_archive": {tid: e.to_dict() for tid, e in solved_archive.items()},
                    "gen_summary": summary,
                },
            )
            summary["checkpoint_sha256"] = ckpt_sha
            gen_logs.append(summary)

            print(
                f"    -> Coev Gen {gen}/{self.num_generations} DONE ({gen_elapsed:.1f}s | "
                f"Elapsed={branch_elapsed:.1f}s | EstBranchRem={est_rem:.1f}s) | "
                f"Train={len(solved_archive)}/64 (wake={wake_solved_this_gen}) | "
                f"Stitch=+{len(sleep1.promoted_new)}/total={len(concepts)}/pruned={len(sleep1.pruned)} "
                f"(dMDL={sleep1.total_delta_mdl}, dup={sleep1.duplicate_count}, semdup={sleep1.semantic_duplicate_count}) | "
                f"Dreams={len(dreams)} (c_ratio={dream_concept_ratio*100:.1f}%, ov={dream_overlap}) | "
                f"Loss={summary['bienc_loss_start']:.4f}->{summary['bienc_loss_end']:.4f} "
                f"KL={summary['bienc_mean_kl']:.4f} dW={summary['max_abs_weight_delta']:.5f} | "
                f"Syntax={summary['syntax_6_passed']}/6 | CkptExact={summary['safetensors_roundtrip_exact']}",
                flush=True,
            )

        return {
            "final_adapter_dir": str(current_adapter_dir) if current_adapter_dir else None,
            "final_concepts": [c.to_dict() for c in concepts],
            "final_concept_lib_code": build_concept_lib_source(concepts),
            "final_concept_duplicate_count": count_duplicate_concepts(concepts),
            "final_concept_semantic_duplicate_count": count_semantic_duplicate_concepts(concepts, train_inputs_pool),
            "total_dreaming_holdout_overlap": total_dream_overlap,
            "generations": gen_logs,
        }

    def run_train_only_ablation_branch(
        self,
        train_tasks: Sequence[ArenaTask],
        *,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Execute 4-generation `ablation_train_only` (Train 64 real solutions ONLY, empty concept_lib, NO dreaming)."""
        t_branch = time.perf_counter()
        task_by_id = {t.view.task_id: t for t in train_tasks}
        train_texts = [build_task_embedding_text_from_arena(t) for t in train_tasks]
        op_names, op_texts = build_operator_catalog(())

        syntax_anchors = build_default_syntax_anchors()
        syntax_sft = [
            {
                "prompt": build_prompt_from_examples(a.input_schema, a.train_examples, concept_summary=""),
                "completion": f"```python\n{a.solution_code.strip()}\n```",
            }
            for a in syntax_anchors
        ]

        solved_archive: dict[str, ExprNode] = {}
        current_adapter_dir: Path | None = None
        gen_logs: list[dict[str, Any]] = []

        for gen in range(1, self.num_generations + 1):
            ckpt_name = f"dc_train_only_gen_{gen}"
            if resume:
                loaded = self._load_checkpoint(ckpt_name)
                if loaded is not None:
                    solved_archive = {tid: ExprNode.from_dict(e) for tid, e in loaded["solved_archive"].items()}
                    ad = loaded.get("adapter_dir")
                    current_adapter_dir = Path(ad) if ad else None
                    gen_logs.append(loaded["gen_summary"])
                    print(
                        f"    [Resume] Train-Only Gen {gen}/{self.num_generations}: "
                        f"TrainSolved={loaded['gen_summary']['train_64_solved']}/64",
                        flush=True,
                    )
                    continue

            t_g = time.perf_counter()
            op_probs_list = self._score_fn(
                f"train_only_g{gen}_wake_score",
                train_texts,
                op_texts,
                op_names,
                current_adapter_dir,
                False,
            )

            wake_solved = 0
            for task, op_probs in zip(train_tasks, op_probs_list):
                tid = task.view.task_id
                sr = search_typed_obs_equiv(
                    task.view.train_examples,
                    concepts=(),
                    op_probs=op_probs,
                    alpha_size=self.budget.alpha_size,
                    max_nodes=self.budget.max_nodes,
                    timeout_sec=self.budget.timeout_sec,
                    max_expr_size=self.budget.max_expr_size,
                )
                if sr.found and sr.expr is not None:
                    if self._verify_train_program(task, sr.code, ""):
                        wake_solved += 1
                        prev = solved_archive.get(tid)
                        if prev is None or sr.expr.size() <= prev.size():
                            solved_archive[tid] = sr.expr

            # Train strictly on real Train 64 solutions ONLY (NO dreaming, NO concept_lib)
            train_items: list[dict[str, Any]] = []
            for tid, expr in sorted(solved_archive.items()):
                train_items.append(
                    {
                        "id": tid,
                        "source": "train_real",
                        "weight": 1.0,
                        "task_text": build_task_embedding_text_from_arena(task_by_id[tid]),
                        "target_dist": expr_to_target_op_distribution(expr, op_names),
                    }
                )

            next_adapter_dir = self.checkpoint_dir / f"adapter_train_only_gen_{gen}"
            train_rep = self._train_fn(
                f"train_only_g{gen}_bienc_train",
                train_items,
                op_texts,
                op_names,
                next_adapter_dir,
                current_adapter_dir,
                syntax_sft,
                self.seed + 50000 + gen * 1000,
            )
            current_adapter_dir = next_adapter_dir

            ts = train_rep.get("train_stats") or {}
            st = train_rep.get("safetensors_adapter") or {}
            gen_elapsed = round(time.perf_counter() - t_g, 2)
            branch_elapsed = round(time.perf_counter() - t_branch, 2)
            est_rem = round((branch_elapsed / float(gen)) * float(self.num_generations - gen), 1)

            summary = {
                "generation": gen,
                "elapsed_sec": gen_elapsed,
                "branch_elapsed_sec": branch_elapsed,
                "est_branch_remaining_sec": est_rem,
                "wake_solved_this_gen": wake_solved,
                "train_64_solved": len(solved_archive),
                "bienc_train_items": len(train_items),
                "bienc_loss_start": float(ts.get("loss_start", 0.0)),
                "bienc_loss_end": float(ts.get("loss_end", 0.0)),
                "bienc_mean_kl": float(ts.get("mean_kl", 0.0)),
                "max_abs_weight_delta": float(ts.get("max_abs_weight_delta", 0.0)),
                "safetensors_sha256": str(st.get("weights_sha256", ""))[:12],
                "safetensors_roundtrip_exact": bool(st.get("roundtrip_exact", False)),
            }
            self._save_checkpoint(
                ckpt_name,
                {
                    "generation": gen,
                    "adapter_dir": str(current_adapter_dir),
                    "solved_archive": {tid: e.to_dict() for tid, e in solved_archive.items()},
                    "gen_summary": summary,
                },
            )
            gen_logs.append(summary)
            print(
                f"    -> Train-Only Gen {gen}/{self.num_generations} DONE ({gen_elapsed:.1f}s | "
                f"Elapsed={branch_elapsed:.1f}s | EstBranchRem={est_rem:.1f}s) | "
                f"Train={len(solved_archive)}/64 (wake={wake_solved}) | "
                f"Loss={summary['bienc_loss_start']:.4f}->{summary['bienc_loss_end']:.4f} "
                f"dW={summary['max_abs_weight_delta']:.5f} | CkptExact={summary['safetensors_roundtrip_exact']}",
                flush=True,
            )

        return {
            "final_adapter_dir": str(current_adapter_dir) if current_adapter_dir else None,
            "generations": gen_logs,
        }

    def _evaluate_single_arm(
        self,
        arm_name: str,
        holdout_tasks: Sequence[ArenaTask],
        *,
        concepts: Sequence[EvolvedConcept],
        use_llm_guidance: bool,
        adapter_dir: str | Path | None,
        use_base_only: bool,
    ) -> dict[str, Any]:
        """Evaluate one arm on Sealed Hold-out under identical `BudgetContract` + `ConstitutionalJudge`."""
        t0 = time.perf_counter()
        concept_lib_code = build_concept_lib_source(concepts)
        op_names, op_texts = build_operator_catalog(concepts)

        if use_llm_guidance:
            ho_texts = [build_task_embedding_text_from_arena(t) for t in holdout_tasks]
            self.all_eval_prompts.extend(ho_texts)
            op_probs_list: list[dict[str, float] | None] = list(
                self._score_fn(
                    f"eval_{arm_name}_score",
                    ho_texts,
                    op_texts,
                    op_names,
                    adapter_dir,
                    use_base_only,
                )
            )
        else:
            op_probs_list = [None] * len(holdout_tasks)

        solved_ids: list[str] = []
        concept_non_none_ids: list[str] = []
        nodes_list: list[int] = []
        failure_cats: Counter[str] = Counter()
        per_task: list[dict[str, Any]] = []

        for task, op_probs in zip(holdout_tasks, op_probs_list):
            sr: TypedSearchResult = search_typed_obs_equiv(
                task.view.train_examples,
                concepts=concepts,
                op_probs=op_probs,
                alpha_size=self.budget.alpha_size,
                max_nodes=self.budget.max_nodes,
                timeout_sec=self.budget.timeout_sec,
                max_expr_size=self.budget.max_expr_size,
            )
            nodes_list.append(sr.nodes_explored)

            passed = False
            fail_cat = "SEARCH_NOT_FOUND"
            used_non_none_concept = False
            traced_concept_names: list[str] = []

            if sr.found and sr.code:
                verdict = self.judge.verify_candidate(
                    task,
                    sr.code,
                    concept_lib_code=concept_lib_code,
                )
                passed = bool(verdict.passed)
                fail_cat = verdict.failure_category.value
                if passed:
                    solved_ids.append(task.view.task_id)
                    if sr.used_concepts:
                        # RFC §7.1 (4): Accurate OS-isolated runtime non-None concept_lib call tracing
                        called_non_none, traced_concept_names = trace_concept_lib_non_none_calls(
                            task, sr.code, concept_lib_code, self.executor
                        )
                        if called_non_none:
                            used_non_none_concept = True
                            concept_non_none_ids.append(task.view.task_id)

            failure_cats[fail_cat] += 1
            per_task.append(
                {
                    "task_id": task.view.task_id,
                    "passed": passed,
                    "search_found_train": sr.found,
                    "failure_category": fail_cat,
                    "nodes_explored": sr.nodes_explored,
                    "expr_sexpr": sr.expr_sexpr,
                    "expr_size": sr.expr_size,
                    "used_concepts": sr.used_concepts,
                    "traced_concepts": traced_concept_names,
                    "concept_lib_non_none_called": used_non_none_concept,
                }
            )

        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "arm_name": arm_name,
            "passed": len(solved_ids),
            "total": len(holdout_tasks),
            "pass_at_1": round(len(solved_ids) / max(1, len(holdout_tasks)), 4),
            "solved_ids": solved_ids,
            "mean_search_nodes": round(sum(nodes_list) / max(1, len(nodes_list)), 2),
            "concept_lib_non_none_call_tasks": len(concept_non_none_ids),
            "concept_lib_non_none_call_ids": concept_non_none_ids,
            "failure_categories": dict(failure_cats),
            "budget_contract": self.budget.to_dict(),
            "elapsed_sec": elapsed,
            "per_task": per_task,
        }

    def run_fair_seven_arm_evaluation(
        self,
        holdout_tasks: Sequence[ArenaTask],
        *,
        coev_result: dict[str, Any],
        train_only_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Run ALL 7 arms on Sealed Hold-out under identical `BudgetContract` (RFC §5)."""
        t_eval = time.perf_counter()
        evolved_ad = coev_result.get("final_adapter_dir")
        train_only_ad = train_only_result.get("final_adapter_dir")
        evolved_concepts = [EvolvedConcept.from_dict(c) for c in (coev_result.get("final_concepts") or [])]

        arm_specs: list[tuple[str, Sequence[EvolvedConcept], bool, str | None, bool]] = [
            ("G_0", (), True, None, True),
            ("G_k", evolved_concepts, True, evolved_ad, False),
            ("ablation_train_only", (), True, train_only_ad, False),
            ("ablation_no_concept_lib", (), True, evolved_ad, False),
            ("ablation_no_weight_update", evolved_concepts, True, evolved_ad, True),
            ("no_llm_pure_search", evolved_concepts, False, None, False),
            ("no_llm_g0_uniform", (), False, None, False),
        ]

        arms: dict[str, dict[str, Any]] = {}
        total_arms = len(arm_specs)
        for idx, (name, c_list, use_llm, ad_dir, base_only) in enumerate(arm_specs, 1):
            res = self._evaluate_single_arm(
                name,
                holdout_tasks,
                concepts=c_list,
                use_llm_guidance=use_llm,
                adapter_dir=ad_dir,
                use_base_only=base_only,
            )
            arms[name] = res
            elapsed_so_far = round(time.perf_counter() - t_eval, 1)
            est_rem = round((elapsed_so_far / float(idx)) * float(total_arms - idx), 1)
            print(
                f"    [Arm {idx}/{total_arms} {name:26s}] Hold-out={res['passed']:2d}/{res['total']} "
                f"({res['pass_at_1']*100:5.2f}%) | MeanNodes={res['mean_search_nodes']:7.1f} | "
                f"ConceptCalls={res['concept_lib_non_none_call_tasks']:2d} | "
                f"ArmSec={res['elapsed_sec']:.1f}s | EvalElapsed={elapsed_so_far:.1f}s | EstRem={est_rem:.1f}s",
                flush=True,
            )

        gk_cnt = int(arms["G_k"]["passed"])
        gk_rate = float(arms["G_k"]["pass_at_1"])
        for a in arms.values():
            a["delta_gk_minus_arm_count"] = gk_cnt - int(a["passed"])
            a["delta_gk_minus_arm_pt"] = round((gk_rate - float(a["pass_at_1"])) * 100.0, 2)
        return arms

    def evaluate_gate4_transfer(
        self,
        transfer_suites: Sequence[tuple[str, Sequence[ArenaTask], bool]],
        *,
        coev_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate Gate 4 catastrophic-forgetting zero (`syntax_6`) and external transfer (`G_0` vs `G_k`)."""
        t0 = time.perf_counter()
        evolved_ad = coev_result.get("final_adapter_dir")
        evolved_ad_p = Path(evolved_ad) if evolved_ad else None

        syn_g0 = self._syntax_eval_fn(None, self.seed + 91001)
        syn_gk = self._syntax_eval_fn(evolved_ad_p, self.seed + 91002)
        print(
            f"    [Gate 4 syntax_6] G_0={syn_g0['passed_count']}/6, G_k={syn_gk['passed_count']}/6 "
            f"(Elapsed={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        suites_out: dict[str, Any] = {}
        all_ok = (syn_g0.get("passed_count", 0) == 6) and (syn_gk.get("passed_count", 0) == 6)

        for idx, (s_name, s_tasks, use_z3) in enumerate(transfer_suites, 1):
            r_g0 = _evaluate_llm_transfer_suite(
                s_name,
                s_tasks,
                model_name=self.model_name,
                adapter_dir=None,
                judge=self.judge,
                quantize_4bit=self.quantize_4bit,
                batch_size=self.batch_size,
                seed=self.seed + 92000 + idx * 10,
                enable_z3=use_z3,
                vram_sink=self.subproc_vram_logs,
                generate_fn=self._transfer_gen_fn,
            )
            r_gk = _evaluate_llm_transfer_suite(
                s_name,
                s_tasks,
                model_name=self.model_name,
                adapter_dir=evolved_ad_p,
                judge=self.judge,
                quantize_4bit=self.quantize_4bit,
                batch_size=self.batch_size,
                seed=self.seed + 92000 + idx * 10,
                enable_z3=use_z3,
                vram_sink=self.subproc_vram_logs,
                generate_fn=self._transfer_gen_fn,
            )
            delta_pt = round((float(r_gk["pass_at_1"]) - float(r_g0["pass_at_1"])) * 100.0, 2)
            ok_suite = delta_pt >= -2.0
            if not ok_suite:
                all_ok = False
            suites_out[s_name] = {
                "total": len(s_tasks),
                "enable_z3": bool(use_z3),
                "G_0_passed": r_g0["passed"],
                "G_0_rate": r_g0["pass_at_1"],
                "G_k_passed": r_gk["passed"],
                "G_k_rate": r_gk["pass_at_1"],
                "delta_gk_minus_g0_pt": delta_pt,
                "within_minus_2pt_gate": ok_suite,
                "G_0_solved_ids": r_g0["solved_ids"],
                "G_k_solved_ids": r_gk["solved_ids"],
            }
            print(
                f"    [Gate 4 {s_name}] G_0={r_g0['passed']}/{len(s_tasks)}, "
                f"G_k={r_gk['passed']}/{len(s_tasks)}, delta={delta_pt:+.2f}pt "
                f"(Elapsed={time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        return {
            "syntax_6_G0": syn_g0,
            "syntax_6_Gk": syn_gk,
            "transfer_suites": suites_out,
            "gate4_all_passed": all_ok,
        }

    def audit_zero_eval_leak(self, holdout_tasks: Sequence[ArenaTask]) -> tuple[bool, list[str]]:
        """Verify `EvalLeak == 0` over ALL training/dreaming prompts emitted during evolution."""
        return verify_zero_eval_leak(self.all_train_prompts, holdout_tasks)


# ==============================================================================
# 7. CLI Entrypoint for Subprocess-Isolated GPU Execution
# ==============================================================================


def _cli_main() -> None:
    ap = argparse.ArgumentParser(description="Subprocess GPU worker for DreamCoder Bi-Encoder")
    ap.add_argument("--mode", choices=["score", "train"], required=True)
    ap.add_argument("--payload", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    if args.mode == "score":
        res = _score_biencoder_in_process(payload)
    else:
        res = _train_biencoder_in_process(payload)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _cli_main()
