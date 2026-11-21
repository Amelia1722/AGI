"""Audit-Proof Invariant Tests for Step 4A CLIO-LLM Semantic Prior & Bayesian Falsification."""

from __future__ import annotations

import io
import json
import math
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_STEP4_PATH = REPO_ROOT / "SPEC_STEP4.md"
BENCHMARK_PATH = REPO_ROOT / "step4a_llm_falsification_benchmark.py"

FORBIDDEN_ORACLE_KEYS = frozenset(
    {
        "true_candidate_idx",
        "decoy_candidate_idx",
        "target_candidate_idx",
        "goal_candidate_idx",
        "correct_candidate",
        "correct_candidate_idx",
        "oracle",
        "ground_truth",
        "true_action",
        "optimal_action",
        "action_perm",
        "_action_perm",
        "layout_fp",
        "layout_fingerprint",
        "solution",
    }
)


def _assert_no_oracle_leak(info: Any, path: str = "info") -> None:
    """Recursively verify that public env info contains zero oracle or audit-only keys."""
    if isinstance(info, dict):
        for k, v in info.items():
            key_l = str(k).lower()
            assert key_l not in FORBIDDEN_ORACLE_KEYS, f"Oracle key leaked at {path}.{k}"
            assert "oracle" not in key_l and "ground_truth" not in key_l, f"Oracle key leaked at {path}.{k}"
            _assert_no_oracle_leak(v, path=f"{path}.{k}")
    elif isinstance(info, (list, tuple)):
        for idx, item in enumerate(info):
            _assert_no_oracle_leak(item, path=f"{path}[{idx}]")


def _assert_no_raw_action_leak_in_text(text: str) -> None:
    lowered = text.lower()
    assert "action_id" not in lowered
    assert "raw_action" not in lowered
    assert re.search(r"\baction\s*[=:]?\s*\d+\b", lowered) is None


class _FakeHTTPResponse:
    """Deterministic in-memory HTTP response stub for mocked Ollama endpoints."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def _run_agent_episode(
    adapter: Any,
    agent: Any,
    seed: int,
    max_steps: int,
    *,
    eval_mode: bool,
    freeze_learning: bool,
) -> dict[str, Any]:
    obs, info = adapter.reset(seed=seed)
    agent.reset_episode(obs, info, freeze_learning=freeze_learning)

    solved = False
    steps = 0
    for _ in range(max_steps):
        action = int(agent.select_action(obs, eval_mode=eval_mode))
        assert 0 <= action < adapter.n_actions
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
    return {
        "solved": solved,
        "steps": steps,
        "decoy_falsified": decoy_falsified,
        "audit": audit,
    }


def _evaluate_agent_on_mode(
    hint_mode: str,
    *,
    use_llm_prior: bool,
    shuffle_actions: bool,
    seed: int,
    n_train: int,
    n_eval: int,
    max_steps: int,
) -> tuple[dict[str, float], Any, Any]:
    from core.clio_llm_prior import PriorConfig, Step4AEFEAgent
    from envs.semantic_hint_adapter import (
        SemanticHintAdapter,
        SemanticHintConfig,
        sample_disjoint_eval_seeds_step4a,
    )

    cfg = SemanticHintConfig(
        hint_mode=hint_mode,
        shuffle_actions=shuffle_actions,
        seed=seed,
        max_steps=max_steps,
    )
    adapter = SemanticHintAdapter(cfg)
    train_seeds, eval_seeds, _eval_fps, overlap = sample_disjoint_eval_seeds_step4a(
        adapter,
        n_eval=n_eval,
        n_train=n_train,
    )
    assert overlap == 0

    prior_cfg = PriorConfig(model="qwen3.5:4b", offline_only=True, keep_alive="0")
    agent = Step4AEFEAgent(
        n_actions=adapter.n_actions,
        use_llm_prior=use_llm_prior,
        prior_cfg=prior_cfg,
        seed=seed,
    )

    first_solve_ep = n_train + 1
    first_solve_steps = n_train * max_steps
    cum_steps = 0
    falsified_flags: list[bool] = []

    for ep_idx, ep_seed in enumerate(train_seeds, start=1):
        res = _run_agent_episode(
            adapter,
            agent,
            ep_seed,
            max_steps=max_steps,
            eval_mode=False,
            freeze_learning=False,
        )
        cum_steps += res["steps"]
        falsified_flags.append(res["decoy_falsified"])
        if res["solved"] and first_solve_ep > n_train:
            first_solve_ep = ep_idx
            first_solve_steps = cum_steps

    snap_before_eval = agent.get_long_term_state_snapshot()
    eval_solves: list[bool] = []
    for ep_seed in eval_seeds:
        res = _run_agent_episode(
            adapter,
            agent,
            ep_seed,
            max_steps=max_steps,
            eval_mode=True,
            freeze_learning=True,
        )
        eval_solves.append(res["solved"])
        falsified_flags.append(res["decoy_falsified"])
    snap_after_eval = agent.get_long_term_state_snapshot()
    assert snap_after_eval == snap_before_eval, "freeze_learning=True must preserve long-term state identically"

    metrics = {
        "first_solve_ep": float(first_solve_ep),
        "first_solve_steps": float(first_solve_steps),
        "eval_solve": float(np.mean(eval_solves)),
        "falsification_rate": float(np.mean(falsified_flags)),
        "overlap": float(overlap),
    }
    return metrics, agent, snap_before_eval


def test_spec_step4_documentation_complete() -> None:
    """Verify SPEC_STEP4.md exists and documents all required Step 4A interfaces and invariants."""
    assert SPEC_STEP4_PATH.is_file(), "SPEC_STEP4.md must exist at workspace root"
    text = SPEC_STEP4_PATH.read_text(encoding="utf-8")
    assert len(text.strip()) > 200

    required_tokens = [
        "envs/semantic_hint_adapter.py",
        "core/clio_llm_prior.py",
        "step4a_llm_falsification_benchmark.py",
        "qwen3.5:4b",
        "alpha_0",
        "beta_0",
        "n_succ",
        "n_fail",
        "keep_alive",
        "5.5",
        "7.5",
        "get_audit_info",
        "get_layout_fingerprint_for_audit",
    ]
    for token in required_tokens:
        assert token in text, f"SPEC_STEP4.md missing required specification token: {token}"

    text_l = text.lower()
    assert "offline" in text_l
    assert "no-cheat" in text_l or "no cheat" in text_l
    assert "json" in text_l
    assert "beta" in text_l


def test_parse_llm_prior_json_resilience_and_soft_bounds() -> None:
    """Verify parse_llm_prior_json never raises, clamps to soft Beta bounds, and never emits raw actions."""
    from core.clio_llm_prior import CandidatePrior, PriorConfig, parse_llm_prior_json

    cfg = PriorConfig()
    assert cfg.model == "qwen3.5:4b"

    malformed_inputs = [
        "",
        "   \n\t  ",
        "{not valid json",
        "[]",
        "{}",
        '{"candidates": "not-a-list"}',
        '{"candidates": [null, 123, "oops", {}]}',
        '{"candidates": [{"candidate_id": -1, "alpha_0": 2.0, "beta_0": 1.0}]}',
        '{"candidates": [{"candidate_id": 99, "alpha_0": 2.0, "beta_0": 1.0}]}',
        '{"candidates": [{"candidate_id": "bad", "alpha_0": "NaN", "beta_0": "Inf"}]}',
        '{"candidates": [{"candidate_id": 0, "alpha_0": -5.0, "beta_0": 0.0}]}',
        '{"candidates": [{"candidate_id": 1, "alpha_0": 1e9, "beta_0": 1e309}]}',
    ]
    n_candidates = 4
    for raw in malformed_inputs:
        parsed = parse_llm_prior_json(raw, n_candidates=n_candidates, cfg=cfg)
        assert isinstance(parsed, dict)
        for cid, cp in parsed.items():
            assert isinstance(cid, int) and 0 <= cid < n_candidates
            assert isinstance(cp, CandidatePrior)
            assert math.isfinite(cp.alpha_0) and math.isfinite(cp.beta_0)
            assert 0.1 <= cp.alpha_0 <= 6.0
            assert 0.1 <= cp.beta_0 <= 6.0
            assert not hasattr(cp, "action_id")
            assert not hasattr(cp, "raw_action")

    fenced_payload = (
        "Here is my hypothesis:\n"
        "```json\n"
        '{"candidates": ['
        '{"candidate_id": 0, "alpha_0": 999999.0, "beta_0": -4.0, "action_id": 2, "raw_action": 5},'
        '{"candidate_id": 1, "alpha_0": 2.6, "beta_0": 0.8},'
        '{"candidate_id": 2, "alpha_0": "NaN", "beta_0": 1.0},'
        '{"candidate_id": 42, "alpha_0": 2.5, "beta_0": 0.5}'
        "]}\n"
        "```\n"
    )
    parsed = parse_llm_prior_json(fenced_payload, n_candidates=n_candidates, cfg=cfg)
    assert 42 not in parsed
    assert 0 in parsed and 1 in parsed
    assert 0.1 <= parsed[0].alpha_0 <= 6.0
    assert 0.1 <= parsed[0].beta_0 <= 6.0
    assert parsed[1].alpha_0 > parsed[1].beta_0
    assert parsed[1].posterior_mean > 0.5
    for cp in parsed.values():
        assert not hasattr(cp, "action_id")
        assert not hasattr(cp, "raw_action")
        assert not hasattr(cp, "action")


def test_clio_language_prior_bayesian_falsification_and_ollama_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact Beta-Bernoulli posterior, 1-2 trial decoy rejection, Ollama mock, and unload_ollama_model."""
    from core.clio_llm_prior import CLIOLanguagePrior, PriorConfig

    descriptions = [
        "blue crystal lever on north pedestal",
        "red iron valve beside east wall",
        "green brass switch near south gate",
        "yellow glass dial at west alcove",
    ]
    decoy_hint = "Manual states: activate the blue crystal lever on the north pedestal."

    prior = CLIOLanguagePrior(PriorConfig(model="qwen3.5:4b", offline_only=True, keep_alive="0"))
    priors = prior.propose_priors(decoy_hint, descriptions)
    assert set(priors.keys()) == {0, 1, 2, 3}
    assert priors[0].alpha_0 > priors[0].beta_0
    assert prior.get_posterior_mean(0) > prior.get_posterior_mean(1)
    assert prior.score_candidate_efe(0) > prior.score_candidate_efe(1)
    assert prior.is_falsified(0) is False

    a0, b0 = priors[0].alpha_0, priors[0].beta_0
    prior.update(0, success=False)
    assert prior.get_posterior_mean(0) == pytest.approx((a0 + 0.0) / (a0 + b0 + 1.0), abs=1e-9)

    if not prior.is_falsified(0):
        prior.update(0, success=False)
        assert prior.get_posterior_mean(0) == pytest.approx((a0 + 0.0) / (a0 + b0 + 2.0), abs=1e-9)

    assert prior.is_falsified(0) is True, "Boosted decoy must be falsified within 1-2 failed trials"
    assert prior.score_candidate_efe(0) < prior.score_candidate_efe(1), (
        "Falsified decoy EFE score must drop below neutral/untested candidate"
    )

    a2, b2 = priors[2].alpha_0, priors[2].beta_0
    prior.update(2, success=True)
    assert prior.get_posterior_mean(2) == pytest.approx((a2 + 1.0) / (a2 + b2 + 1.0), abs=1e-9)
    assert prior.is_falsified(2) is False

    # Mocked Ollama structured JSON endpoint (zero real network I/O)
    captured_requests: list[dict[str, Any]] = []

    def _fake_urlopen_ok(req: Any, timeout: float = 5.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
        captured_requests.append(body)
        if body.get("keep_alive") == 0:
            return _FakeHTTPResponse({"done": True})
        return _FakeHTTPResponse(
            {
                "response": json.dumps(
                    {
                        "candidates": [
                            {"candidate_id": 2, "alpha_0": 2.8, "beta_0": 0.7, "action_id": 3},
                            {"candidate_id": 0, "alpha_0": 1.0, "beta_0": 1.0},
                        ]
                    }
                )
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen_ok)
    online_prior = CLIOLanguagePrior(PriorConfig(model="qwen3.5:4b", offline_only=False, keep_alive="5m"))
    online_priors = online_prior.propose_priors("Test hint for green brass switch", descriptions)
    assert online_priors[2].alpha_0 > online_priors[0].alpha_0
    assert not hasattr(online_priors[2], "action_id")

    unloaded = online_prior.unload_ollama_model()
    assert unloaded is True
    assert any(r.get("keep_alive") == 0 and r.get("model") == "qwen3.5:4b" for r in captured_requests)

    # Mocked offline/unreachable Ollama endpoint must fall back and unload gracefully
    def _fake_urlopen_fail(req: Any, timeout: float = 5.0) -> Any:
        raise urllib.error.URLError("offline test stub")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen_fail)
    fallback_priors = online_prior.propose_priors(decoy_hint, descriptions)
    assert set(fallback_priors.keys()) == {0, 1, 2, 3}
    assert fallback_priors[0].alpha_0 > fallback_priors[1].alpha_0
    assert online_prior.unload_ollama_model() is False


def test_semantic_hint_adapter_no_cheat_audit_and_zero_overlap() -> None:
    """Verify HINT_MODES, strict No-Cheat isolation, audit metadata, and Overlap == 0."""
    from envs.semantic_hint_adapter import (
        HINT_MODES,
        SemanticHintAdapter,
        SemanticHintConfig,
        sample_disjoint_eval_seeds_step4a,
    )

    assert HINT_MODES == ("true", "false", "none")

    for mode in HINT_MODES:
        adapter = SemanticHintAdapter(SemanticHintConfig(hint_mode=mode, seed=7))
        obs, info = adapter.reset(seed=101)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == adapter.obs_shape
        assert np.all(np.isfinite(obs))

        assert isinstance(info, dict)
        assert "hint_text" in info and isinstance(info["hint_text"], str)
        assert "candidate_descriptions" in info
        descs = info["candidate_descriptions"]
        assert isinstance(descs, (list, tuple)) and len(descs) >= 3
        assert all(isinstance(d, str) and len(d.strip()) > 0 for d in descs)

        if mode == "none":
            assert info["hint_text"].strip() == ""
        else:
            assert len(info["hint_text"].strip()) > 0

        _assert_no_oracle_leak(info, path=f"reset[{mode}]")
        _assert_no_raw_action_leak_in_text(info["hint_text"])
        for d in descs:
            _assert_no_raw_action_leak_in_text(d)

        nobs, rew, done, step_info = adapter.step(0)
        assert isinstance(nobs, np.ndarray) and nobs.shape == adapter.obs_shape
        assert isinstance(rew, (int, float)) and math.isfinite(float(rew))
        assert isinstance(done, bool)
        _assert_no_oracle_leak(step_info, path=f"step[{mode}]")

        audit = adapter.get_audit_info()
        assert isinstance(audit, dict)
        assert audit.get("hint_mode") == mode
        true_idx = audit.get("true_candidate_idx")
        assert isinstance(true_idx, int) and 0 <= true_idx < len(descs)
        if mode == "false":
            decoy_idx = audit.get("decoy_candidate_idx")
            assert isinstance(decoy_idx, int) and 0 <= decoy_idx < len(descs)
            assert decoy_idx != true_idx

        fp1 = adapter.get_layout_fingerprint_for_audit()
        assert isinstance(fp1, str) and len(fp1) == 64 and re.fullmatch(r"[0-9a-f]{64}", fp1) is not None
        adapter.reset(seed=101)
        fp2 = adapter.get_layout_fingerprint_for_audit()
        assert fp1 == fp2

    split_adapter = SemanticHintAdapter(SemanticHintConfig(hint_mode="true", seed=0))
    train_seeds, eval_seeds, eval_fps, overlap = sample_disjoint_eval_seeds_step4a(
        split_adapter,
        n_eval=10,
        n_train=20,
    )
    assert overlap == 0
    assert len(train_seeds) == 20
    assert len(eval_seeds) == 10
    assert len(eval_fps) == 10

    re_eval_fps = set()
    for s in eval_seeds:
        split_adapter.reset(seed=s)
        re_eval_fps.add(split_adapter.get_layout_fingerprint_for_audit())
    re_train_fps = set()
    for s in train_seeds:
        split_adapter.reset(seed=s)
        re_train_fps.add(split_adapter.get_layout_fingerprint_for_audit())
    assert len(re_eval_fps & re_train_fps) == 0


def test_semantic_hint_adapter_action_permutation_invariance() -> None:
    """Verify shuffle_actions=True permutes raw action IDs without leaking semantics into obs or hints."""
    from envs.semantic_hint_adapter import SemanticHintAdapter, SemanticHintConfig

    unshuffled = SemanticHintAdapter(SemanticHintConfig(hint_mode="true", shuffle_actions=False, seed=0))
    assert list(unshuffled._action_perm) == list(range(unshuffled.n_actions))

    shuffled = None
    for s in range(10):
        cand = SemanticHintAdapter(SemanticHintConfig(hint_mode="true", shuffle_actions=True, seed=s))
        if list(cand._action_perm) != list(range(cand.n_actions)):
            shuffled = cand
            break
    assert shuffled is not None, "shuffle_actions=True must produce a non-identity _action_perm"
    assert sorted(shuffled._action_perm) == list(range(shuffled.n_actions))

    inv_perm = [0] * shuffled.n_actions
    for agent_a, raw_a in enumerate(shuffled._action_perm):
        inv_perm[raw_a] = agent_a

    obs_u, info_u = unshuffled.reset(seed=42)
    obs_s, info_s = shuffled.reset(seed=42)
    assert np.array_equal(obs_u, obs_s)
    assert info_u == info_s

    rng = np.random.default_rng(123)
    for _ in range(15):
        raw_a = int(rng.integers(0, unshuffled.n_actions))
        shuf_a = inv_perm[raw_a]
        nobs_u, rew_u, done_u, sinfo_u = unshuffled.step(raw_a)
        nobs_s, rew_s, done_s, sinfo_s = shuffled.step(shuf_a)
        assert np.array_equal(nobs_u, nobs_s)
        assert rew_u == pytest.approx(rew_s)
        assert done_u == done_s
        assert sinfo_u == sinfo_s
        if done_u:
            break


@pytest.mark.parametrize("shuffle_actions", [False, True])
def test_step4a_agent_prior_gain_falsification_non_degradation_and_freeze(shuffle_actions: bool) -> None:
    """Verify true-hint speedup, >=90% false-hint decoy rejection, non-inferior EvalSolve, and eval freeze."""
    from core.clio_llm_prior import PriorConfig, Step4AEFEAgent

    n_train = 8
    n_eval = 6
    max_steps = 80

    # 1. 'true' hint: positive semantic prior gain (faster FirstSolveSteps or FirstSolveEp)
    no_prior_true, _, _ = _evaluate_agent_on_mode(
        "true",
        use_llm_prior=False,
        shuffle_actions=shuffle_actions,
        seed=0,
        n_train=n_train,
        n_eval=n_eval,
        max_steps=max_steps,
    )
    clio_true, clio_agent, trained_snapshot = _evaluate_agent_on_mode(
        "true",
        use_llm_prior=True,
        shuffle_actions=shuffle_actions,
        seed=0,
        n_train=n_train,
        n_eval=n_eval,
        max_steps=max_steps,
    )
    assert (
        clio_true["first_solve_steps"] < no_prior_true["first_solve_steps"]
        or clio_true["first_solve_ep"] < no_prior_true["first_solve_ep"]
    ), f"Expected clio_llm speedup under 'true' hints: clio={clio_true} vs no_prior={no_prior_true}"
    assert clio_true["eval_solve"] >= no_prior_true["eval_solve"]

    fresh_agent = Step4AEFEAgent(
        n_actions=clio_agent.n_actions,
        use_llm_prior=True,
        prior_cfg=PriorConfig(model="qwen3.5:4b", offline_only=True, keep_alive="0"),
        seed=0,
    )
    assert trained_snapshot != fresh_agent.get_long_term_state_snapshot(), (
        "get_long_term_state_snapshot() must capture real learned long-term state"
    )

    # 2. 'false' hint: >=90% decoy falsification rate & non-degraded EvalSolve
    no_prior_false, _, _ = _evaluate_agent_on_mode(
        "false",
        use_llm_prior=False,
        shuffle_actions=shuffle_actions,
        seed=1,
        n_train=n_train,
        n_eval=n_eval,
        max_steps=max_steps,
    )
    clio_false, _, _ = _evaluate_agent_on_mode(
        "false",
        use_llm_prior=True,
        shuffle_actions=shuffle_actions,
        seed=1,
        n_train=n_train,
        n_eval=n_eval,
        max_steps=max_steps,
    )
    assert clio_false["falsification_rate"] >= 0.90, (
        f"Decoy falsification rate below 90%: {clio_false['falsification_rate']:.3f}"
    )
    assert clio_false["eval_solve"] >= no_prior_false["eval_solve"], (
        f"False hints degraded EvalSolve: clio={clio_false['eval_solve']} vs no_prior={no_prior_false['eval_solve']}"
    )

    # 3. 'none' hint: non-inferior EvalSolve
    no_prior_none, _, _ = _evaluate_agent_on_mode(
        "none",
        use_llm_prior=False,
        shuffle_actions=shuffle_actions,
        seed=2,
        n_train=n_train,
        n_eval=n_eval,
        max_steps=max_steps,
    )
    clio_none, _, _ = _evaluate_agent_on_mode(
        "none",
        use_llm_prior=True,
        shuffle_actions=shuffle_actions,
        seed=2,
        n_train=n_train,
        n_eval=n_eval,
        max_steps=max_steps,
    )
    assert clio_none["eval_solve"] >= no_prior_none["eval_solve"], (
        f"None hints degraded EvalSolve: clio={clio_none['eval_solve']} vs no_prior={no_prior_none['eval_solve']}"
    )


def test_step4a_benchmark_smoke_and_cli_flags() -> None:
    """Smoke-test run_step4a_benchmark (offline_only=True) and verify CLI flags and VRAM budget."""
    from step4a_llm_falsification_benchmark import run_step4a_benchmark

    help_proc = subprocess.run(
        [sys.executable, "-B", str(BENCHMARK_PATH), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = help_proc.stdout + help_proc.stderr
    for flag in ("--model", "--seeds", "--shuffle-actions", "--offline-only", "--keep-alive"):
        assert flag in help_text, f"Missing CLI flag {flag} in step4a_llm_falsification_benchmark.py"
    assert "qwen3.5:4b" in help_text

    res = run_step4a_benchmark(
        model="qwen3.5:4b",
        seeds=[0, 1],
        train_eps=6,
        eval_eps=4,
        max_steps=80,
        shuffle_actions=False,
        offline_only=True,
        keep_alive="0",
    )
    assert res["overlap"] == 0
    assert 0.0 <= float(res["peak_vram_gb"]) <= 5.5
    modes = res["modes"]
    assert set(modes.keys()) == {"true", "false", "none"}

    for mode in ("true", "false", "none"):
        assert modes[mode]["overlap"] == 0
        for cond in ("no_prior", "clio_llm"):
            m = modes[mode][cond]
            for key in ("first_solve_ep", "first_solve_steps", "falsification_rate", "eval_solve"):
                assert key in m and math.isfinite(float(m[key]))

    assert modes["false"]["clio_llm"]["falsification_rate"] >= 0.90
    assert (
        modes["true"]["clio_llm"]["first_solve_steps"] < modes["true"]["no_prior"]["first_solve_steps"]
        or modes["true"]["clio_llm"]["first_solve_ep"] < modes["true"]["no_prior"]["first_solve_ep"]
    )
    assert modes["false"]["clio_llm"]["eval_solve"] >= modes["false"]["no_prior"]["eval_solve"]
    assert modes["none"]["clio_llm"]["eval_solve"] >= modes["none"]["no_prior"]["eval_solve"]

    res_shuf = run_step4a_benchmark(
        model="qwen3.5:4b",
        seeds=[0],
        train_eps=6,
        eval_eps=4,
        max_steps=80,
        shuffle_actions=True,
        offline_only=True,
        keep_alive="0",
    )
    assert res_shuf["overlap"] == 0
    assert 0.0 <= float(res_shuf["peak_vram_gb"]) <= 5.5
    assert res_shuf["modes"]["false"]["clio_llm"]["falsification_rate"] >= 0.90
