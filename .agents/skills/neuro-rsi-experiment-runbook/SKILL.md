---
name: neuro-rsi-experiment-runbook
description: >-
  Use this skill when implementing or running NEURO-RSI local RTX 3080
  experiments, micro-smokes, evolutionary runners, zero-byte transfer runs, or
  low-frequency Outer Loop scripts in D:\AI\AGI.
---

# NEURO-RSI Experiment Implementation & Safety Runbook

Follow this runbook before writing or executing any experiment script in `D:\AI\AGI`.

## 1. Hard Boundaries (Never Violate)
- NEVER modify the 39 frozen Step 1–5B files (`git diff v0.5-step5-pass == 0`), `rsi/constitution.py`, `rsi/task_protocol.py`, `rsi/math_algo_arena.py`, frozen manifests, past output JSONs, or `app/`.
- NEVER touch `data/r2f_compositional_spec/` Sealed Hold-out 24 (`r2f_holdout_touched = False`).
- NEVER use `pickle`, `torch.save`, or `torch.load`. Persist weights in `safetensors` and state/logs in SHA-256 verified JSON only.
- NEVER place domain-specific vocabularies, task IDs, or hardcoded algorithm solutions inside `rsi/` or inside `search_genome` / `solver_genome`.

## 2. RTX 3080 (10 GB VRAM) & Offline Hygiene
- Run local LLM generation (`Qwen/Qwen2.5-Coder-7B-Instruct` 4-bit NF4) inside an isolated subprocess with `AirGapGuard` ON and `HF_HUB_OFFLINE=1` (`external_ai_calls == 0` for all Inner Loop / local transfer runs).
- Do NOT use Ollama. Verify `ollama ps == 0.0 MiB` before and after runs.
- Enforce `Peak GPU Total <= 9,216 MiB` and verify `python_gpu_procs == 0` after worker exit.
- Avoid `;` inside `python -c` or compound shell chains (`;`, `&&`); run standalone Python scripts (`python -B -X utf8 <script>.py`).

## 3. Pre-Run Fail-Fast Micro-Smoke (GEMINI.md Rules 5 & 11)
Before any run >= 30 minutes, run a 5–10 minute micro-smoke (Train / visible only) and auto-abort if ANY condition trips:
1. Output truncation: `p95 >= max_new_tokens`.
2. Throughput collapse: `< 10.0 tok/s` (or >= 30% slowdown vs baseline `G_0`).
3. VRAM limit breach: `Peak GPU Total > 9,216 MiB`.
4. Zero feasible candidates (`0/4`) on the initial smoke task.

## 4. Scientific Fairness, Zero-Hint, & Cost Lock
- **Time Estimates (Rule 6)**: Output per-stage time estimates and total expected runtime before starting, and emit elapsed/remaining updates at stage boundaries.
- **Equal Compute Budget (Rule 13)**: Match total candidate generation budget `N`, `max_new_tokens`, timeouts, and `eval_visible` caps fairly across all arms; record wall-clock time and `eval_visible` counts transparently.
- **Zero-Boost Hook Assert**: For priority-function hooks, assert at startup that the default classical priority function yields `abs(gain_pct) < 1e-6` (`0.000000%`) on both visible and hidden sets.
- **Zero-Hint Meta-Modifier Constitution**: Never inject task-specific algorithm names, formulas, hidden OOD scores, or overfitting hints into Meta-Modifier / Outer Loop prompts.
- **External API Hard Lock**: When an Outer Loop is authorized, enforce a strict code-level call cap (`<= 4` to `8` calls total) and an immediate circuit breaker after 2 consecutive empty/error/quota responses.
- **100% Prompt Persistence**: Persist ALL emitted prompts (including checkpoint-resumed runs) inside the output JSON and run `EvalLeakZero` mechanical verification across 100% of prompts.

## 5. Mandatory Stop & Visual Anatomy (Rule 10)
- Always stop at the active RFC's stop gate and submit to independent audit before moving to the next step.
- Include in the report: artifact SHA-256 (first 12 hex chars), quantitative comparison table, adopted code excerpts, direct visual anatomy of >= 3 failed/low-scoring candidates with exact exception lines, prompt audit counts, and VRAM/GPU hygiene metrics.
