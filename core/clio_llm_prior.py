"""Step 4A CLIO-LLM Semantic Prior, Beta-Bernoulli Falsification, and Causal EFE Agent (`core/clio_llm_prior.py`).

Implements:
1. `PriorConfig` (default `model='qwen3.5:4b'`, soft Beta prior bounds `alpha_0 in [0.5, 2.5]`,
   `beta_0 in [1.0, 2.5]`, `keep_alive` management, offline fallback toggle).
2. `CandidatePrior` storing bounded Beta-Bernoulli state `(alpha_0, beta_0, n_succ, n_fail)`
   with exact posterior mean `(alpha_0 + n_succ) / (alpha_0 + beta_0 + n_succ + n_fail)`
   and variance (zero raw action ID attributes).
3. `parse_llm_prior_json(raw_text, n_candidates, cfg)` with strict malformed-JSON resilience,
   code-fence extraction, soft-bound clamping, and action-ID stripping.
4. `CLIOLanguagePrior` supporting local Ollama structured JSON generation (`qwen3.5:4b`),
   explicit `unload_ollama_model()` (`keep_alive=0`), deterministic offline IDF-weighted
   semantic fallback, Beta-Bernoulli closed-loop falsification within 1-2 failed trials,
   and single-objective EFE candidate scoring (`w_prag * mean + w_epi * std`).
5. `Step4AEFEAgent` integrating `FactorBelief` / `OperatorSchema` from
   `neuro_aif_general_planner.py`, pure black-box action-operator induction (zero hardcoded
   action IDs, full `--shuffle-actions` invariance), single-objective EFE navigation and
   hypothesis testing, and strict `freeze_learning=True` long-term state preservation.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Final, Sequence

import numpy as np

from neuro_aif_general_planner import FactorBelief, OperatorSchema

OLLAMA_PRIOR_JSON_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "alpha_0": {"type": "number"},
                    "beta_0": {"type": "number"},
                },
                "required": ["candidate_id", "alpha_0", "beta_0"],
            },
        }
    },
    "required": ["candidates"],
}

_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the",
        "a",
        "an",
        "at",
        "on",
        "in",
        "by",
        "near",
        "beside",
        "to",
        "of",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "with",
        "from",
        "this",
        "that",
        "it",
        "into",
        "through",
        "manual",
        "states",
        "note",
        "field",
        "maintenance",
        "log",
        "technical",
        "bulletin",
        "operator",
        "briefing",
        "archive",
        "entry",
        "activate",
        "engage",
        "trigger",
        "inspect",
        "unlock",
        "chamber",
        "seal",
        "responds",
        "power",
        "routes",
        "complete",
        "calibration",
        "primary",
        "interlock",
        "tied",
        "use",
        "try",
        "check",
    }
)


@dataclass
class PriorConfig:
    """Configuration for bounded CLIO-LLM Beta-Bernoulli semantic priors."""

    model: str = "qwen3.5:4b"
    ollama_url: str = "http://127.0.0.1:11434/api/generate"
    timeout_sec: float = 20.0
    keep_alive: str | int = "5m"
    offline_only: bool = False
    use_llm: bool = True
    allow_offline_fallback: bool = True
    base_alpha: float = 1.0
    base_beta: float = 1.0
    alpha_min: float = 0.5
    alpha_max: float = 2.5
    beta_min: float = 1.0
    beta_max: float = 2.5
    offline_boost_alpha: float = 1.8
    reject_posterior_threshold: float = 0.48
    pragmatic_weight: float = 1.0
    epistemic_weight: float = 0.25

    def __post_init__(self) -> None:
        self.alpha_min = float(max(0.1, min(self.alpha_min, 6.0)))
        self.alpha_max = float(max(self.alpha_min, min(self.alpha_max, 6.0)))
        self.beta_min = float(max(0.1, min(self.beta_min, 6.0)))
        self.beta_max = float(max(self.beta_min, min(self.beta_max, 6.0)))
        self.base_alpha = float(min(max(self.base_alpha, self.alpha_min), self.alpha_max))
        self.base_beta = float(min(max(self.base_beta, self.beta_min), self.beta_max))
        self.offline_boost_alpha = float(min(max(self.offline_boost_alpha, self.alpha_min), self.alpha_max))


@dataclass
class CandidatePrior:
    """Soft Beta(alpha_0, beta_0) prior and physical trial counts for one candidate.

    Never stores raw action IDs; operates purely at the semantic hypothesis level.
    """

    candidate_id: int
    alpha_0: float = 1.0
    beta_0: float = 1.0
    n_succ: int = 0
    n_fail: int = 0
    prior_boosted: bool = False
    falsified: bool = False

    @property
    def posterior_mean(self) -> float:
        denom = self.alpha_0 + self.beta_0 + float(self.n_succ) + float(self.n_fail)
        return float((self.alpha_0 + float(self.n_succ)) / max(denom, 1e-12))

    @property
    def posterior_var(self) -> float:
        a = self.alpha_0 + float(self.n_succ)
        b = self.beta_0 + float(self.n_fail)
        s = a + b
        return float((a * b) / max(s * s * (s + 1.0), 1e-12))

    @property
    def posterior_std(self) -> float:
        return float(math.sqrt(max(0.0, self.posterior_var)))


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Safely extract a JSON object from raw LLM output (plain or markdown-fenced)."""
    if not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None

    # 1. Direct parse
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # 2. Markdown code fence extraction (```json ... ``` or ``` ... ```)
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", stripped, flags=re.IGNORECASE):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue

    # 3. Outermost {...} slice fallback
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(stripped[first : last + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

    return None


def _coerce_finite_float(value: Any) -> float | None:
    """Return finite float or None (rejects bool, NaN, Inf, non-numeric)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        try:
            fval = float(value.strip())
            return fval if math.isfinite(fval) else None
        except Exception:
            return None
    return None


def parse_llm_prior_json(
    raw_text: str,
    n_candidates: int,
    cfg: PriorConfig | None = None,
) -> dict[int, CandidatePrior]:
    """Parse structured LLM JSON into bounded `CandidatePrior` entries without raising.

    - Ignores malformed JSON, out-of-range `candidate_id`, non-finite values, and
      any forbidden action-ID keys (`action_id`, `raw_action`, `action`).
    - Clamps all valid `(alpha_0, beta_0)` into soft Beta bounds `[alpha_min, alpha_max]`
      and `[beta_min, beta_max]` (strictly within `[0.1, 6.0]`).
    """
    if cfg is None:
        cfg = PriorConfig()
    if int(n_candidates) <= 0:
        return {}

    try:
        obj = _extract_json_object(raw_text)
        if not isinstance(obj, dict):
            return {}
        items = obj.get("candidates")
        if not isinstance(items, list):
            return {}

        parsed: dict[int, CandidatePrior] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_cid = item.get("candidate_id")
            if isinstance(raw_cid, bool) or not isinstance(raw_cid, int):
                continue
            if not (0 <= raw_cid < int(n_candidates)):
                continue

            a_val = _coerce_finite_float(item.get("alpha_0"))
            b_val = _coerce_finite_float(item.get("beta_0"))
            if a_val is None or b_val is None:
                continue

            a_clamped = float(min(max(a_val, cfg.alpha_min), cfg.alpha_max))
            b_clamped = float(min(max(b_val, cfg.beta_min), cfg.beta_max))
            parsed[raw_cid] = CandidatePrior(
                candidate_id=raw_cid,
                alpha_0=a_clamped,
                beta_0=b_clamped,
                n_succ=0,
                n_fail=0,
                prior_boosted=(a_clamped > b_clamped),
                falsified=False,
            )
        return parsed
    except Exception:
        return {}


def _tokenize_semantic(text: str) -> list[str]:
    """Extract lowercase alphanumeric semantic content tokens."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered if filtered else tokens


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


class CLIOLanguagePrior:
    """CLIO-LLM bounded Beta-Bernoulli semantic prior proposer and Bayesian falsifier."""

    def __init__(self, cfg: PriorConfig | None = None) -> None:
        self.cfg: PriorConfig = cfg if cfg is not None else PriorConfig()
        self.priors: dict[int, CandidatePrior] = {}
        self.last_source: str = "none"
        self.last_latency_ms: float = 0.0

    def _neutral_efe_score(self) -> float:
        a = self.cfg.base_alpha
        b = self.cfg.base_beta
        s = a + b
        mean = a / s
        std = math.sqrt((a * b) / (s * s * (s + 1.0)))
        return float(self.cfg.pragmatic_weight * mean + self.cfg.epistemic_weight * std)

    def _make_neutral_priors(self, n_candidates: int) -> dict[int, CandidatePrior]:
        return {
            cid: CandidatePrior(
                candidate_id=cid,
                alpha_0=self.cfg.base_alpha,
                beta_0=self.cfg.base_beta,
                n_succ=0,
                n_fail=0,
                prior_boosted=False,
                falsified=False,
            )
            for cid in range(n_candidates)
        }

    def _build_ollama_prompt(self, hint_text: str, candidate_descriptions: Sequence[str]) -> str:
        lines = [
            "You are a Bayesian semantic prior proposer.",
            "Do NOT output action IDs or movement commands.",
            "Output ONLY JSON matching: {\"candidates\": [{\"candidate_id\": int, \"alpha_0\": float, \"beta_0\": float}]}.",
            f"Use soft Beta bounds: alpha_0 in [{self.cfg.base_alpha:.1f}, {min(2.2, self.cfg.alpha_max):.1f}], "
            f"beta_0 = {self.cfg.base_beta:.1f}.",
            "Give higher alpha_0 (e.g. 2.0) ONLY to candidates semantically matching the hint; "
            "keep all other candidates neutral (alpha_0=1.0, beta_0=1.0).",
            "",
            f"Hint: {hint_text}",
            "Candidates:",
        ]
        for idx, desc in enumerate(candidate_descriptions):
            lines.append(f"  {idx}: {desc}")
        return "\n".join(lines)

    def _query_ollama(
        self,
        hint_text: str,
        candidate_descriptions: Sequence[str],
    ) -> dict[int, CandidatePrior]:
        prompt = self._build_ollama_prompt(hint_text, candidate_descriptions)
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "prompt": prompt,
            "format": OLLAMA_PRIOR_JSON_SCHEMA,
            "stream": False,
            "keep_alive": str(self.cfg.keep_alive),
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 256},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.cfg.ollama_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.timeout_sec)) as resp:
                raw_bytes = resp.read()
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            decoded = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            response_text = decoded.get("response", "") if isinstance(decoded, dict) else ""
            return parse_llm_prior_json(
                str(response_text),
                n_candidates=len(candidate_descriptions),
                cfg=self.cfg,
            )
        except Exception:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            return {}

    def _propose_offline_semantic_priors(
        self,
        hint_text: str,
        candidate_descriptions: Sequence[str],
    ) -> dict[int, CandidatePrior]:
        """Deterministic IDF-weighted token & bigram overlap fallback (zero network I/O)."""
        n = len(candidate_descriptions)
        priors = self._make_neutral_priors(n)
        if n == 0 or not hint_text.strip():
            return priors

        hint_tokens = _tokenize_semantic(hint_text)
        hint_tok_set = set(hint_tokens)
        hint_bi = _bigrams(hint_tokens)
        hint_lower = hint_text.lower()

        desc_tokens_list = [_tokenize_semantic(d) for d in candidate_descriptions]
        df: dict[str, int] = {}
        for toks in desc_tokens_list:
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1

        scores = np.zeros(n, dtype=np.float64)
        for i, (desc, toks) in enumerate(zip(candidate_descriptions, desc_tokens_list)):
            tok_set = set(toks)
            if not tok_set:
                continue
            total_w = sum(math.log((1.0 + n) / (1.0 + df.get(t, 0))) + 1.0 for t in tok_set)
            matched_w = sum(
                math.log((1.0 + n) / (1.0 + df.get(t, 0))) + 1.0 for t in (tok_set & hint_tok_set)
            )
            uni_score = matched_w / max(total_w, 1e-9)

            bi_set = _bigrams(toks)
            bi_score = (len(bi_set & hint_bi) / max(1, len(bi_set))) if bi_set else 0.0
            exact_bonus = 0.5 if desc.strip().lower() in hint_lower else 0.0
            scores[i] = uni_score + 0.5 * bi_score + exact_bonus

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        second_score = float(np.max(np.delete(scores, best_idx))) if n > 1 else 0.0

        if best_score > 0.0 and best_score > second_score + 1e-6:
            boost_a = float(min(max(self.cfg.offline_boost_alpha, self.cfg.alpha_min), self.cfg.alpha_max))
            boost_b = float(self.cfg.base_beta)
            priors[best_idx] = CandidatePrior(
                candidate_id=best_idx,
                alpha_0=boost_a,
                beta_0=boost_b,
                n_succ=0,
                n_fail=0,
                prior_boosted=(boost_a > boost_b),
                falsified=False,
            )
        return priors

    def propose_priors(
        self,
        hint_text: str,
        candidate_descriptions: Sequence[str],
        mode: str = "clio_llm",
    ) -> dict[int, CandidatePrior]:
        """Propose bounded soft Beta(alpha_0, beta_0) priors for all candidates."""
        n = len(candidate_descriptions)
        priors = self._make_neutral_priors(n)
        if n == 0 or mode != "clio_llm" or not isinstance(hint_text, str) or not hint_text.strip():
            self.priors = priors
            self.last_source = "neutral"
            return self.priors

        if not self.cfg.offline_only and self.cfg.use_llm:
            parsed = self._query_ollama(hint_text, candidate_descriptions)
            if parsed:
                for cid, cp in parsed.items():
                    priors[cid] = cp
                self.priors = priors
                self.last_source = "ollama"
                return self.priors
            if self.cfg.allow_offline_fallback:
                self.priors = self._propose_offline_semantic_priors(hint_text, candidate_descriptions)
                self.last_source = "offline_fallback"
                return self.priors
            self.priors = priors
            self.last_source = "neutral"
            return self.priors

        self.priors = self._propose_offline_semantic_priors(hint_text, candidate_descriptions)
        self.last_source = "offline_fallback"
        return self.priors

    def update(self, candidate_id: int, success: bool) -> CandidatePrior:
        """Bayesian Beta-Bernoulli update from one physical trial outcome."""
        cid = int(candidate_id)
        if cid not in self.priors:
            self.priors[cid] = CandidatePrior(
                candidate_id=cid,
                alpha_0=self.cfg.base_alpha,
                beta_0=self.cfg.base_beta,
            )
        cp = self.priors[cid]
        if success:
            cp.n_succ += 1
        else:
            cp.n_fail += 1

        neutral_efe = self._neutral_efe_score()
        cur_efe = self.score_candidate_efe(cid)
        cp.falsified = bool(
            cp.n_fail >= 1
            and (
                cp.posterior_mean < self.cfg.reject_posterior_threshold
                or (cp.n_succ == 0 and cur_efe < neutral_efe)
            )
        )
        return cp

    def update_from_trial(
        self,
        candidate_id: int,
        succeeded: bool,
        freeze_learning: bool = False,
    ) -> CandidatePrior:
        """Update candidate posterior from a physical trial unless `freeze_learning=True`."""
        cid = int(candidate_id)
        if freeze_learning:
            if cid not in self.priors:
                self.priors[cid] = CandidatePrior(
                    candidate_id=cid,
                    alpha_0=self.cfg.base_alpha,
                    beta_0=self.cfg.base_beta,
                )
            return self.priors[cid]
        return self.update(cid, success=bool(succeeded))

    def get_posterior_mean(self, candidate_id: int) -> float:
        return self.priors[int(candidate_id)].posterior_mean

    def get_posterior_var(self, candidate_id: int) -> float:
        return self.priors[int(candidate_id)].posterior_var

    def is_falsified(self, candidate_id: int) -> bool:
        cid = int(candidate_id)
        if cid not in self.priors:
            return False
        return bool(self.priors[cid].falsified)

    def score_candidate_efe(self, candidate_id: int) -> float:
        """Single-objective EFE utility: `w_prag * E[p] + w_epi * Std[p]`."""
        cp = self.priors[int(candidate_id)]
        return float(
            self.cfg.pragmatic_weight * cp.posterior_mean
            + self.cfg.epistemic_weight * cp.posterior_std
        )

    def score_candidates_efe(self) -> dict[int, float]:
        return {cid: self.score_candidate_efe(cid) for cid in self.priors}

    def unload_ollama_model(self, model: str | None = None) -> bool:
        """Explicitly unload the Ollama model from VRAM via `keep_alive=0`."""
        target_model = model if model is not None else self.cfg.model
        payload = {
            "model": target_model,
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.cfg.ollama_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(float(self.cfg.timeout_sec), 5.0)) as resp:
                resp.read()
            return True
        except Exception:
            return False


class Step4AEFEAgent:
    """Black-box causal EFE agent with CLIO-LLM semantic prior injection and eval freeze.

    - Learns action-to-displacement and physical activation `OperatorSchema` mechanics
      strictly from black-box transitions (zero hardcoded action IDs; full permutation invariance).
    - Computes single-objective EFE over candidates:
      `U(c) = score_candidate_efe(c) - step_cost * dist(pos, station_c)`.
    - Preserves all long-term learned state identically when `freeze_learning=True`.
    """

    def __init__(
        self,
        n_actions: int,
        use_llm_prior: bool = True,
        prior_cfg: PriorConfig | None = None,
        seed: int = 0,
        step_cost: float = 0.008,
    ) -> None:
        self.n_actions: int = int(n_actions)
        self.use_llm_prior: bool = bool(use_llm_prior)
        self.prior_cfg: PriorConfig = prior_cfg if prior_cfg is not None else PriorConfig()
        self.seed: int = int(seed)
        self.step_cost: float = float(step_cost)
        self.rng: np.random.Generator = np.random.default_rng(self.seed)

        # Public prior attribute (None when use_llm_prior=False; neutral internal belief still used)
        self.prior: CLIOLanguagePrior | None = (
            CLIOLanguagePrior(self.prior_cfg) if self.use_llm_prior else None
        )
        self._neutral_prior: CLIOLanguagePrior = CLIOLanguagePrior(
            PriorConfig(
                model=self.prior_cfg.model,
                offline_only=True,
                use_llm=False,
                base_alpha=self.prior_cfg.base_alpha,
                base_beta=self.prior_cfg.base_beta,
                reject_posterior_threshold=self.prior_cfg.reject_posterior_threshold,
                pragmatic_weight=self.prior_cfg.pragmatic_weight,
                epistemic_weight=self.prior_cfg.epistemic_weight,
            )
        )

        # Long-term learned operator & dynamics state (strictly frozen when freeze_learning=True)
        self.total_train_transitions: int = 0
        self.action_trials: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self.move_counts: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self.move_delta_sum: np.ndarray = np.zeros((self.n_actions, 2), dtype=np.float64)
        self.activate_counts: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self.station_noop_counts: np.ndarray = np.zeros(self.n_actions, dtype=np.int64)
        self.exo_var_sum: np.ndarray = np.zeros(self.n_actions, dtype=np.float64)
        self.operator_schemas: dict[int, OperatorSchema] = {}

        # Episodic working memory (reset each episode; never part of long-term snapshot)
        self._ep_n_candidates: int = 0
        self._ep_frozen: bool = False
        self._ep_station_noops: set[int] = set()
        self._ep_working_mem: list[int] = []
        self._last_belief: FactorBelief | None = None

    def _active_prior(self) -> CLIOLanguagePrior:
        return self.prior if self.prior is not None else self._neutral_prior

    def _infer_n_candidates(self, obs: np.ndarray | None, info: dict[str, Any] | None) -> int:
        if info is not None and isinstance(info.get("candidate_descriptions"), (list, tuple)):
            return len(info["candidate_descriptions"])
        if obs is not None and obs.ndim == 1 and obs.shape[0] >= 8:
            return (int(obs.shape[0]) - 4) // 4
        return max(0, self._ep_n_candidates)

    def _encode_factor_belief(self, obs: np.ndarray) -> FactorBelief:
        """Encode black-box observation into unified `FactorBelief` contract."""
        n_cand = max(1, (int(obs.shape[0]) - 4) // 4)
        gx = int(round(float(obs[0]) * 8.0))
        gy = int(round(float(obs[1]) * 8.0))
        c_at = self._candidate_at_pos(obs)
        factors = [gx, gy, -1 if c_at is None else int(c_at)]
        for k in range(n_cand):
            fail_bucket = int(round(float(obs[4 + 4 * k]) * 5.0))
            unlk_flag = 1 if float(obs[5 + 4 * k]) > 0.5 else 0
            factors.append(fail_bucket * 2 + unlk_flag)
        discrete = np.array(factors, dtype=np.int32)
        conf = np.ones(discrete.shape[0], dtype=np.float32)
        wm = tuple(self._ep_working_mem[-8:])
        return FactorBelief(discrete_factors=discrete, factor_conf=conf, working_mem=wm)

    def _station_positions(self, obs: np.ndarray) -> list[tuple[float, float]]:
        n_cand = (int(obs.shape[0]) - 4) // 4
        return [(float(obs[2 + 4 * k]), float(obs[3 + 4 * k])) for k in range(n_cand)]

    def _candidate_at_pos(self, obs: np.ndarray) -> int | None:
        px, py = float(obs[0]), float(obs[1])
        for k, (sx, sy) in enumerate(self._station_positions(obs)):
            if abs(px - sx) < 1e-4 and abs(py - sy) < 1e-4:
                return k
        return None

    def _learned_step_unit(self) -> float:
        mags: list[float] = []
        for a in range(self.n_actions):
            cnt = int(self.move_counts[a])
            if cnt > 0:
                dx = float(self.move_delta_sum[a, 0]) / cnt
                dy = float(self.move_delta_sum[a, 1]) / cnt
                mag = abs(dx) + abs(dy)
                if mag > 1e-4:
                    mags.append(mag)
        if not mags:
            return 0.125
        return float(np.median(mags))

    def _learned_move_vectors(self) -> dict[int, tuple[float, float]]:
        vecs: dict[int, tuple[float, float]] = {}
        for a in range(self.n_actions):
            cnt = int(self.move_counts[a])
            if cnt > 0:
                vecs[a] = (
                    float(self.move_delta_sum[a, 0]) / cnt,
                    float(self.move_delta_sum[a, 1]) / cnt,
                )
        return vecs

    def reset_episode(
        self,
        obs: np.ndarray | None = None,
        info: dict[str, Any] | None = None,
        *,
        public_info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        """Reset episodic working memory and initialize episode semantic priors."""
        merged_info = info if info is not None else public_info
        self._ep_frozen = bool(freeze_learning)
        self._ep_station_noops = set()
        self._ep_working_mem = []
        self._ep_n_candidates = self._infer_n_candidates(obs, merged_info)

        descs: list[str] = []
        hint_text = ""
        if merged_info is not None:
            raw_descs = merged_info.get("candidate_descriptions")
            if isinstance(raw_descs, (list, tuple)):
                descs = [str(d) for d in raw_descs]
            raw_hint = merged_info.get("hint_text")
            if isinstance(raw_hint, str):
                hint_text = raw_hint

        if not descs and self._ep_n_candidates > 0:
            descs = [f"candidate {i}" for i in range(self._ep_n_candidates)]

        if self.prior is not None:
            self.prior.propose_priors(hint_text, descs, mode="clio_llm")
        else:
            self._neutral_prior.propose_priors("", descs, mode="no_prior")

        if obs is not None:
            self._last_belief = self._encode_factor_belief(obs)

    def select_action(
        self,
        obs: np.ndarray,
        eval_mode: bool = False,
        freeze_learning: bool = False,
    ) -> int:
        """Select action via single-objective EFE over learned black-box operators."""
        is_eval = bool(eval_mode or freeze_learning or self._ep_frozen)
        self._last_belief = self._encode_factor_belief(obs)

        # Phase 1: Pure epistemic action-operator discovery when untried actions remain (train only)
        if not is_eval:
            for a in range(self.n_actions):
                if int(self.action_trials[a]) == 0:
                    return a

        stations = self._station_positions(obs)
        n_cand = len(stations)
        if n_cand == 0:
            return 0

        active_prior = self._active_prior()
        if len(active_prior.priors) != n_cand:
            active_prior.propose_priors("", [f"candidate {i}" for i in range(n_cand)], mode="no_prior")

        px, py = float(obs[0]), float(obs[1])
        step_unit = self._learned_step_unit()

        # Single-objective EFE candidate selection: pragmatic + epistemic - travel step cost
        best_cid = 0
        best_efe = -1e18
        for cid, (sx, sy) in enumerate(stations):
            dist_steps = (abs(px - sx) + abs(py - sy)) / max(step_unit, 1e-4)
            efe_val = active_prior.score_candidate_efe(cid) - self.step_cost * dist_steps
            if efe_val > best_efe + 1e-12:
                best_efe = efe_val
                best_cid = cid

        tx, ty = stations[best_cid]
        dist_target = abs(px - tx) + abs(py - ty)

        # Standing on target candidate station -> execute or discover physical activation operator
        if dist_target < 1e-4:
            if int(np.max(self.activate_counts)) > 0:
                return int(np.argmax(self.activate_counts))

            # Filter out learned movement actions and confirmed station no-ops; rank by lowest CIB exo variance
            non_move_cands = [
                a
                for a in range(self.n_actions)
                if int(self.move_counts[a]) == 0
                and int(self.station_noop_counts[a]) == 0
                and a not in self._ep_station_noops
            ]
            if not non_move_cands:
                non_move_cands = [a for a in range(self.n_actions) if int(self.move_counts[a]) == 0]
            if non_move_cands:
                non_move_cands.sort(
                    key=lambda a: (
                        float(self.exo_var_sum[a]) / max(1, int(self.action_trials[a])),
                        a,
                    )
                )
                return int(non_move_cands[0])
            return 0

        # Navigate toward target candidate using learned displacement operators
        move_vecs = self._learned_move_vectors()
        if move_vecs:
            best_act = None
            best_next_dist = dist_target
            for a, (dx, dy) in sorted(move_vecs.items()):
                nx = min(1.0, max(0.0, px + dx))
                ny = min(1.0, max(0.0, py + dy))
                ndist = abs(nx - tx) + abs(ny - ty)
                if ndist < best_next_dist - 1e-6:
                    best_next_dist = ndist
                    best_act = a
            if best_act is not None:
                return int(best_act)

        # Defensive fallback if called without prior training
        return int(best_cid % self.n_actions)

    def _update_operator_schema(
        self,
        action: int,
        kind: str,
        dx: float,
        dy: float,
        succeeded: bool,
    ) -> None:
        if action not in self.operator_schemas:
            self.operator_schemas[action] = OperatorSchema(
                action_id=action,
                preconditions={},
                relational_conds=[],
                effects={},
            )
        sc = self.operator_schemas[action]
        if kind == "move":
            sc.effects[0] = int(round(dx * 8.0))
            sc.effects[1] = int(round(dy * 8.0))
            sc.succ_count += 1
        elif kind == "activate":
            sc.preconditions.setdefault(2, set()).add(1)
            sc.effects[2] = 1
            sc.succ_count += 1
        else:
            sc.fail_count += 1

        total = sc.succ_count + sc.fail_count
        if total > 0:
            p = sc.succ_count / float(total)
            z = 1.96
            se = math.sqrt(max(0.0, p * (1.0 - p)) / float(total))
            sc.delta_p_lcb = max(0.0, p - z * se)

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        reward: float,
        done: bool,
        step_info: dict[str, Any] | None = None,
        freeze_learning: bool = False,
    ) -> None:
        """Update episodic Bayesian beliefs (always) and long-term operators (unless frozen)."""
        _ = done, step_info
        act = int(action)
        dx = float(next_obs[0] - obs[0])
        dy = float(next_obs[1] - obs[1])
        moved = abs(dx) > 1e-4 or abs(dy) > 1e-4
        c_at = self._candidate_at_pos(obs)

        activated_succ = False
        activated_fail = False
        if c_at is not None:
            fail_idx = 4 + 4 * c_at
            unlk_idx = 5 + 4 * c_at
            activated_succ = float(reward) > 0.0 or float(next_obs[unlk_idx]) > float(obs[unlk_idx]) + 1e-4
            activated_fail = (not activated_succ) and (
                float(next_obs[fail_idx]) > float(obs[fail_idx]) + 1e-4
            )
        elif float(reward) > 0.0:
            activated_succ = True

        activated = activated_succ or activated_fail

        # 1. Episodic Bayesian belief update (closed-loop inference within current episode)
        if activated and c_at is not None:
            self._active_prior().update(c_at, success=activated_succ)
            event_id = (c_at * 2) + (1 if activated_succ else 0)
            self._ep_working_mem.append(event_id)
            if len(self._ep_working_mem) > 8:
                self._ep_working_mem = self._ep_working_mem[-8:]
        elif (not moved) and (not activated) and c_at is not None:
            self._ep_station_noops.add(act)

        self._last_belief = self._encode_factor_belief(next_obs)

        # 2. Long-term operator schema & dynamics learning (strictly skipped when freeze_learning=True)
        if freeze_learning or self._ep_frozen:
            return

        self.total_train_transitions += 1
        self.action_trials[act] += 1
        exo_diff = float(next_obs[-1] - obs[-1])
        self.exo_var_sum[act] += exo_diff * exo_diff

        if moved:
            self.move_counts[act] += 1
            self.move_delta_sum[act, 0] += dx
            self.move_delta_sum[act, 1] += dy
            self._update_operator_schema(act, "move", dx, dy, succeeded=True)
        elif activated:
            self.activate_counts[act] += 1
            self._update_operator_schema(act, "activate", 0.0, 0.0, succeeded=True)
        elif c_at is not None:
            self.station_noop_counts[act] += 1
            self._update_operator_schema(act, "noop", 0.0, 0.0, succeeded=False)

    def get_long_term_state_snapshot(self) -> dict[str, Any]:
        """Return an immutable snapshot of all long-term learned agent state."""
        return {
            "total_train_transitions": int(self.total_train_transitions),
            "action_trials": tuple(int(v) for v in self.action_trials),
            "move_counts": tuple(int(v) for v in self.move_counts),
            "move_delta_sum": tuple(
                (round(float(self.move_delta_sum[a, 0]), 8), round(float(self.move_delta_sum[a, 1]), 8))
                for a in range(self.n_actions)
            ),
            "activate_counts": tuple(int(v) for v in self.activate_counts),
            "station_noop_counts": tuple(int(v) for v in self.station_noop_counts),
            "exo_var_sum": tuple(round(float(v), 8) for v in self.exo_var_sum),
            "operator_schemas": tuple(
                (
                    aid,
                    tuple(sorted((k, tuple(sorted(v))) for k, v in sc.preconditions.items())),
                    tuple(sorted(sc.effects.items())),
                    int(sc.succ_count),
                    int(sc.fail_count),
                    round(float(sc.delta_p_lcb), 6),
                )
                for aid, sc in sorted(self.operator_schemas.items())
            ),
        }
