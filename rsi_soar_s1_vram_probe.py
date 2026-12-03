"""NEURO-RSI Phase R1-SOAR Stage S1 — Real-GPU 2-Step Pure-PyTorch LoRA VRAM Probe (`rsi_soar_s1_vram_probe.py`).

Validates on local RTX 3080 (10 GB VRAM) with ZERO `pickle` / ZERO `torch.save` / ZERO Hold-out access:
1. Explicit Ollama unload (`ollama ps == 0.0 MB`) prior to PyTorch GPU loading.
2. Fixed-base `bf16` Pure-PyTorch LoRA (`PureTorchLoRALinear`, `gradient_checkpointing`) 2-step offline
   training over 8 verified Tier 0 / SOAR-style `(prompt, completion)` pairs (`EvalLeak == 0`).
3. Peak process VRAM (`torch.cuda.max_memory_allocated <= 5.5 GB`) and total GPU VRAM (`nvidia-smi <= 9.0 GB`).
4. Zero-`pickle` `safetensors` adapter save + SHA-256 verified reload with exact logit match (`max_abs_diff == 0.0`).
5. Single post-reload inference generation + clean GPU memory release.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rsi.azr_task_proposer import propose_azr_tasks_from_programs
from rsi.constitution import verify_zero_eval_leak
from rsi.local_lora_trainer import train_lora_offline_from_base
from rsi.math_algo_arena import MathAlgoArena
from rsi.soar_hindsight import SOARReplayArchive, SOARTrajectory


def _build_stage_s1_verified_sft_pairs() -> tuple[list[dict[str, str]], list[str]]:
    """Construct 8 strictly blind, OS-verified training pairs (Tier 0 / AZR + Python syntax anchors; EvalLeak == 0)."""
    seed_programs = [
        "def rule(x):\n    return 3 * x + 2\n",
        "def rule(x):\n    return x * x - 2 * x + 1\n",
        "def rule(x):\n    return sum(x) + len(x)\n",
        "def rule(x):\n    return sum((i + 1) * v for i, v in enumerate(x))\n",
        "def rule(x):\n    return max(x) - min(x) if x else 0\n",
        "def rule(x):\n    return (x[0] * 2 + x[1]) if len(x) >= 2 else 0\n",
    ]
    tasks = propose_azr_tasks_from_programs(seed_programs, max_tasks=6, include_ast_mutations=False)

    archive = SOARReplayArchive()
    for t, src in zip(tasks, seed_programs):
        sol = src.replace("def rule(", "def solve(", 1)
        archive.add(
            SOARTrajectory.create(
                kind="verified_success",
                task_id=t.view.task_id,
                input_schema=t.view.input_schema,
                train_examples=[(e.inp, e.out) for e in t.view.train_examples],
                solution_code=sol,
                source_generation=0,
            )
        )

    # Add 2 general Python syntax anchor trajectories (domain-agnostic)
    anchors = [
        (
            "ANCHOR_01",
            "int -> int",
            [(-2, 4), (-1, 1), (0, 0), (1, 1), (2, 4), (3, 9)],
            "def solve(x):\n    return x * x\n",
        ),
        (
            "ANCHOR_02",
            "list[int] -> int",
            [([1, 2], 3), ([3, 4, 5], 12), ([0], 0), ([-1, 5, 2], 6)],
            "def solve(x):\n    return sum(x)\n",
        ),
    ]
    for tid, schema, exs, code in anchors:
        archive.add(
            SOARTrajectory.create(
                kind="syntax_anchor",
                task_id=tid,
                input_schema=schema,
                train_examples=exs,
                solution_code=code,
                source_generation=0,
            )
        )

    all_trajs = [archive.records[tid] for tid in archive.insertion_order][:8]
    pairs = SOARReplayArchive.format_sft_examples(all_trajs)
    prompts = [p["prompt"] for p in pairs]
    return pairs, prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="NEURO-RSI Phase R1-SOAR Stage S1 LoRA VRAM Probe")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="sandbox_outputs/rsi_soar/s1_vram_probe_adapter",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="sandbox_outputs/rsi_soar/s1_vram_probe.json",
    )
    args = parser.parse_args()

    sft_pairs, prompt_logs = _build_stage_s1_verified_sft_pairs()

    # Gate 0 EvalLeak audit against sealed Hold-out split (read-only audit verification only)
    split = MathAlgoArena().build_split(seed=int(args.seed))
    eval_leak_ok, eval_leaks = verify_zero_eval_leak(prompt_logs, split.holdout_tasks)
    if not eval_leak_ok:
        raise RuntimeError(f"EvalLeak detected in S1 probe prompts: {eval_leaks}")

    sample_prompt = (
        "Synthesize a general pure Python function `solve(x)` matching all blind input/output examples.\n"
        "Schema: int -> int\n"
        'Examples: [{"input":-2,"output":-3},{"input":0,"output":1},{"input":2,"output":5},{"input":4,"output":9}]\n'
        "```python\n"
    )

    report = train_lora_offline_from_base(
        model_name=args.model,
        sft_pairs=sft_pairs,
        output_dir=REPO_ROOT / args.adapter_dir,
        rank=int(args.rank),
        alpha=float(args.alpha),
        lr=float(args.lr),
        steps=int(args.steps),
        grad_accum=int(args.grad_accum),
        max_seq_len=int(args.max_seq_len),
        seed=int(args.seed),
        verify_roundtrip=True,
        sample_prompt=sample_prompt,
        max_new_tokens=64,
    )
    report["phase"] = "R1_SOAR_Stage_S1_VRAM_Probe"
    report["gate0_eval_leak_zero"] = bool(eval_leak_ok)
    report["gate0_eval_leaks"] = list(eval_leaks)
    report["sft_pair_count"] = len(sft_pairs)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[S1 VRAM Probe] model={report['model_name']} | "
        f"peak_torch_mb={report['vram_mb']['peak_torch_allocated_mb']} | "
        f"peak_smi_mb={report['vram_mb']['peak_nvidia_smi_mb']} | "
        f"after_mb={report['vram_mb']['after_cleanup_nvidia_smi_mb']} | "
        f"losses={report['training']['step_losses']} | "
        f"roundtrip_exact={report['safetensors_adapter']['roundtrip_exact']} | "
        f"elapsed={report['elapsed_sec']}s | out={out_path}"
    )


if __name__ == "__main__":
    main()
