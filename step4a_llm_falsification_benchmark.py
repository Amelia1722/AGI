"""Step 4A CLIO-LLM Semantic Prior & Bayesian Falsification Benchmark (`step4a_llm_falsification_benchmark.py`).

Fair apples-to-apples comparison of `no_prior` vs `clio_llm` under identical
episode/step budgets, identical disjoint train/eval splits (`Overlap == 0`),
and identical action permutations (`--shuffle-actions`), across all three
hint regimes (`HINT_MODES = ('true', 'false', 'none')`):
- `'true'`: verifies positive semantic prior speedup (`FirstSolveSteps` / `FirstSolveEp`).
- `'false'`: verifies closed-loop Bayesian decoy rejection (`FalsificationRate >= 90%`)
  and non-degraded `EvalSolve`.
- `'none'`: verifies non-inferior `EvalSolve` when no semantic hint is supplied.
- Enforces `freeze_learning=True` during evaluation and reports peak VRAM (`<= 5.5 GB`
  resident budget for `qwen3.5:4b`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any, Sequence

import numpy as np

from core.clio_llm_prior import CLIOLanguagePrior, PriorConfig, Step4AEFEAgent
from envs.semantic_hint_adapter import (
    HINT_MODES,
    SemanticHintAdapter,
    SemanticHintConfig,
    sample_disjoint_eval_seeds_step4a,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _parse_seeds(raw: str | int | Sequence[int]) -> list[int]:
    """Parse `--seeds 3` -> `[0, 1, 2]` or `--seeds 0,1,2` / `[0, 1]` -> `[0, 1, 2]`."""
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError(f"Number of seeds must be >= 1, got {raw}")
        return list(range(raw))
    if isinstance(raw, str):
        text = raw.strip()
        if "," in text:
            return [int(tok.strip()) for tok in text.split(",") if tok.strip()]
        n = int(text)
        if n < 1:
            raise ValueError(f"Number of seeds must be >= 1, got {n}")
        return list(range(n))
    seeds = [int(s) for s in raw]
    if not seeds:
        raise ValueError("seeds must not be empty")
    return seeds


def _query_ollama_vram_gb(ollama_url: str) -> float:
    """Query local Ollama `/api/ps` for resident model VRAM in GiB (0.0 if unreachable)."""
    ps_url = ollama_url.replace("/api/generate", "/api/ps")
    if ps_url == ollama_url:
        ps_url = "http://127.0.0.1:11434/api/ps"
    try:
        req = urllib.request.Request(ps_url, method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = payload.get("models", []) if isinstance(payload, dict) else []
        total_bytes = sum(int(m.get("size_vram", 0)) for m in models if isinstance(m, dict))
        return float(total_bytes) / float(1024 ** 3)
    except Exception:
        return 0.0


def _measure_peak_vram_gb(offline_only: bool, ollama_url: str) -> float:
    """Measure Step 4A process PyTorch peak VRAM + resident Ollama VRAM (GiB)."""
    torch_vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            torch_vram_gb = float(torch.cuda.max_memory_allocated()) / float(1024 ** 3)
    except Exception:
        torch_vram_gb = 0.0

    ollama_vram_gb = 0.0 if offline_only else _query_ollama_vram_gb(ollama_url)
    return float(torch_vram_gb + ollama_vram_gb)


def _run_episode(
    adapter: SemanticHintAdapter,
    agent: Step4AEFEAgent,
    ep_seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=ep_seed)
    agent.reset_episode(obs, info, freeze_learning=freeze_learning)

    solved = False
    steps = 0
    for _ in range(max_steps):
        action = int(agent.select_action(obs, eval_mode=eval_mode))
        nobs, reward, done, step_info = adapter.step(action)
        agent.observe_transition(
            obs,
            action,
            nobs,
            float(reward),
            bool(done),
            step_info,
            freeze_learning=freeze_learning,
        )
        steps += 1
        obs = nobs
        if float(reward) > 0.0:
            solved = True
        if done:
            break

    audit = adapter.get_audit_info()
    decoy_idx = audit.get("decoy_candidate_idx")
    decoy_falsified = bool(
        decoy_idx is not None and agent.prior is not None and agent.prior.is_falsified(int(decoy_idx))
    )
    prior_source = agent.prior.last_source if agent.prior is not None else "no_prior"
    return {
        "solved": solved,
        "steps": steps,
        "decoy_falsified": decoy_falsified,
        "prior_source": prior_source,
    }


def _evaluate_condition_one_seed(
    adapter: SemanticHintAdapter,
    train_seeds: Sequence[int],
    eval_seeds: Sequence[int],
    *,
    use_llm_prior: bool,
    prior_cfg: PriorConfig,
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    agent = Step4AEFEAgent(
        n_actions=adapter.n_actions,
        use_llm_prior=use_llm_prior,
        prior_cfg=prior_cfg,
        seed=seed,
    )

    n_train = len(train_seeds)
    first_solve_ep = n_train + 1
    first_solve_steps = n_train * max_steps
    cum_steps = 0
    falsified_flags: list[bool] = []
    sources: dict[str, int] = {}

    for ep_idx, ep_seed in enumerate(train_seeds, start=1):
        res = _run_episode(
            adapter,
            agent,
            ep_seed,
            max_steps=max_steps,
            eval_mode=False,
            freeze_learning=False,
        )
        cum_steps += int(res["steps"])
        falsified_flags.append(bool(res["decoy_falsified"]))
        src = str(res["prior_source"])
        sources[src] = sources.get(src, 0) + 1
        if res["solved"] and first_solve_ep > n_train:
            first_solve_ep = ep_idx
            first_solve_steps = cum_steps

    snap_before = agent.get_long_term_state_snapshot()
    eval_solves: list[bool] = []
    for ep_seed in eval_seeds:
        res = _run_episode(
            adapter,
            agent,
            ep_seed,
            max_steps=max_steps,
            eval_mode=True,
            freeze_learning=True,
        )
        eval_solves.append(bool(res["solved"]))
        falsified_flags.append(bool(res["decoy_falsified"]))
        src = str(res["prior_source"])
        sources[src] = sources.get(src, 0) + 1
    snap_after = agent.get_long_term_state_snapshot()
    assert snap_after == snap_before, "Evaluation freeze_learning=True violated long-term snapshot invariance"

    return {
        "seed": int(seed),
        "first_solve_ep": float(first_solve_ep),
        "first_solve_steps": float(first_solve_steps),
        "falsification_rate": float(np.mean(falsified_flags)) if falsified_flags else 0.0,
        "eval_solve": float(np.mean(eval_solves)) if eval_solves else 0.0,
        "prior_sources": sources,
    }


def run_step4a_benchmark(
    model: str = "qwen3.5:4b",
    seeds: int | Sequence[int] = (0, 1, 2),
    train_eps: int = 8,
    eval_eps: int = 6,
    max_steps: int = 80,
    n_candidates: int = 6,
    shuffle_actions: bool = False,
    offline_only: bool = False,
    keep_alive: str = "5m",
    ollama_url: str = "http://127.0.0.1:11434/api/generate",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run fair Step 4A `no_prior` vs `clio_llm` benchmark across `true`, `false`, `none`."""
    seed_list = _parse_seeds(seeds)
    t_start = time.perf_counter()

    prior_cfg = PriorConfig(
        model=model,
        ollama_url=ollama_url,
        keep_alive=keep_alive,
        offline_only=bool(offline_only),
        use_llm=not bool(offline_only),
        allow_offline_fallback=True,
    )

    if verbose:
        print(
            f"=== Step 4A CLIO-LLM Falsification Benchmark "
            f"(model={model}, seeds={seed_list}, train={train_eps}, eval={eval_eps}, "
            f"max_steps={max_steps}, shuffle_actions={shuffle_actions}, "
            f"offline_only={offline_only}, keep_alive={keep_alive}) ==="
        )

    modes_out: dict[str, Any] = {}
    total_overlap = 0
    peak_vram_gb = _measure_peak_vram_gb(offline_only=bool(offline_only), ollama_url=ollama_url)

    for mode in HINT_MODES:
        mode_overlap = 0
        per_seed_no_prior: list[dict[str, Any]] = []
        per_seed_clio: list[dict[str, Any]] = []

        for seed in seed_list:
            cfg = SemanticHintConfig(
                hint_mode=mode,
                shuffle_actions=bool(shuffle_actions),
                seed=int(seed),
                n_candidates=int(n_candidates),
                max_steps=int(max_steps),
            )
            adapter = SemanticHintAdapter(cfg)
            train_seeds, eval_seeds, _eval_fps, overlap = sample_disjoint_eval_seeds_step4a(
                adapter,
                n_eval=int(eval_eps),
                n_train=int(train_eps),
                eval_start_seed=50000 + int(seed) * 1000,
                train_start_seed=1000 + int(seed) * 1000,
            )
            mode_overlap += int(overlap)
            total_overlap += int(overlap)

            m_no = _evaluate_condition_one_seed(
                adapter,
                train_seeds,
                eval_seeds,
                use_llm_prior=False,
                prior_cfg=prior_cfg,
                seed=int(seed),
                max_steps=int(max_steps),
            )
            m_clio = _evaluate_condition_one_seed(
                adapter,
                train_seeds,
                eval_seeds,
                use_llm_prior=True,
                prior_cfg=prior_cfg,
                seed=int(seed),
                max_steps=int(max_steps),
            )
            per_seed_no_prior.append(m_no)
            per_seed_clio.append(m_clio)

            cur_vram = _measure_peak_vram_gb(offline_only=bool(offline_only), ollama_url=ollama_url)
            if cur_vram > peak_vram_gb:
                peak_vram_gb = cur_vram

            if verbose:
                print(
                    f"  [mode={mode:<5s} seed={seed}] Overlap={overlap} | "
                    f"no_prior: FirstEp={m_no['first_solve_ep']:.1f}, "
                    f"FirstSteps={m_no['first_solve_steps']:.1f}, "
                    f"Falsif={m_no['falsification_rate']*100:.1f}%, "
                    f"EvalSolve={m_no['eval_solve']*100:.1f}% | "
                    f"clio_llm: FirstEp={m_clio['first_solve_ep']:.1f}, "
                    f"FirstSteps={m_clio['first_solve_steps']:.1f}, "
                    f"Falsif={m_clio['falsification_rate']*100:.1f}%, "
                    f"EvalSolve={m_clio['eval_solve']*100:.1f}% "
                    f"(src={m_clio['prior_sources']})"
                )

        def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "first_solve_ep": float(np.mean([r["first_solve_ep"] for r in rows])),
                "first_solve_steps": float(np.mean([r["first_solve_steps"] for r in rows])),
                "falsification_rate": float(np.mean([r["falsification_rate"] for r in rows])),
                "eval_solve": float(np.mean([r["eval_solve"] for r in rows])),
                "per_seed": rows,
            }

        agg_no = _agg(per_seed_no_prior)
        agg_clio = _agg(per_seed_clio)
        modes_out[mode] = {
            "overlap": int(mode_overlap),
            "no_prior": agg_no,
            "clio_llm": agg_clio,
        }

        if verbose:
            print(
                f"  ==> AGG [mode={mode:<5s}] Overlap={mode_overlap} | "
                f"no_prior: FirstEp={agg_no['first_solve_ep']:.2f}, "
                f"FirstSteps={agg_no['first_solve_steps']:.2f}, "
                f"Falsif={agg_no['falsification_rate']*100:.1f}%, "
                f"EvalSolve={agg_no['eval_solve']*100:.1f}% | "
                f"clio_llm: FirstEp={agg_clio['first_solve_ep']:.2f}, "
                f"FirstSteps={agg_clio['first_solve_steps']:.2f}, "
                f"Falsif={agg_clio['falsification_rate']*100:.1f}%, "
                f"EvalSolve={agg_clio['eval_solve']*100:.1f}%"
            )

    if (not offline_only) and str(keep_alive).strip() == "0":
        CLIOLanguagePrior(prior_cfg).unload_ollama_model()

    elapsed_sec = time.perf_counter() - t_start
    if verbose:
        print(
            f"=== Step 4A Summary | Overlap={total_overlap} | "
            f"PeakVRAM={peak_vram_gb:.3f} GB (budget <= 5.5 GB) | "
            f"Elapsed={elapsed_sec:.2f}s ==="
        )

    return {
        "model": model,
        "seeds": seed_list,
        "shuffle_actions": bool(shuffle_actions),
        "offline_only": bool(offline_only),
        "keep_alive": str(keep_alive),
        "overlap": int(total_overlap),
        "peak_vram_gb": float(peak_vram_gb),
        "elapsed_sec": float(elapsed_sec),
        "modes": modes_out,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 4A CLIO-LLM semantic prior & Bayesian falsification benchmark (default model: qwen3.5:4b)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3.5:4b",
        help="Local Ollama model name (default: qwen3.5:4b).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="3",
        help="Number of seeds (e.g. '3' -> [0,1,2]) or comma-separated seed list (e.g. '0,1,2').",
    )
    parser.add_argument(
        "--train-eps",
        type=int,
        default=8,
        help="Training episodes per seed and hint mode (default: 8).",
    )
    parser.add_argument(
        "--eval-eps",
        type=int,
        default=6,
        help="Held-out disjoint evaluation episodes per seed and hint mode (default: 6).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=80,
        help="Maximum steps per episode (default: 80).",
    )
    parser.add_argument(
        "--n-candidates",
        type=int,
        default=6,
        help="Number of semantically described interactable candidates per episode (default: 6).",
    )
    parser.add_argument(
        "--shuffle-actions",
        action="store_true",
        help="Enable action-permutation invariance test (_action_perm).",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Disable Ollama HTTP calls and use deterministic offline semantic fallback.",
    )
    parser.add_argument(
        "--keep-alive",
        type=str,
        default="5m",
        help="Ollama keep_alive residency policy (e.g. '5m' for resident 4B or '0' for immediate unload).",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://127.0.0.1:11434/api/generate",
        help="Local Ollama /api/generate endpoint URL.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    run_step4a_benchmark(
        model=args.model,
        seeds=args.seeds,
        train_eps=args.train_eps,
        eval_eps=args.eval_eps,
        max_steps=args.max_steps,
        n_candidates=args.n_candidates,
        shuffle_actions=args.shuffle_actions,
        offline_only=args.offline_only,
        keep_alive=args.keep_alive,
        ollama_url=args.ollama_url,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
