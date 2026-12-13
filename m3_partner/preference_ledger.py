"""Phase M3 Preference & Aesthetic Ledger (SPEC_NEURO_RSI.md §0.5 & §6.2).

Implements strict commit-reveal prospective preference prediction:
- Every preference prediction MUST be hash-frozen (SHA-256) BEFORE the user's actual choice
  is revealed (`commit_prediction` -> `reveal_choice`), supporting multiple concurrent pending
  commits.
- Revealed records form an unbroken sequential SHA-256 hash chain (`prev_hash` included inside
  every `reveal_payload` and verified end-to-end by `verify_chain()`).
- Evaluates strictly proper scoring rules (Log-Loss Skill Score vs uniform, Brier Skill Score)
  and Expected Calibration Error (ECE) exclusively on prospective frozen commits.
- Strictly separates user aesthetic/value goal model (p_goal) from factual truth (p_fact),
  and physically forbids updating/promoting from verbal agreement ("sounds good" / flattery).
- Supports online non-stationary preference regime-shift detection via prequential log-loss
  spike detection with adaptive stale-weight decay.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


class LedgerIntegrityError(RuntimeError):
    """Raised on commit-reveal violation, hash-chain tampering, or post-hoc scoring attempts."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_probs(raw: list[float], eps_floor: float = 1e-4) -> list[float]:
    if not raw or len(raw) < 2:
        raise ValueError("Probability distribution must have at least 2 options")
    clipped = []
    for v in raw:
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"Invalid probability value: {v!r}")
        clipped.append(max(eps_floor, fv))
    s = sum(clipped)
    return [v / s for v in clipped]


def log_loss(probs: list[float], chosen_idx: int) -> float:
    p = max(1e-6, min(1.0, float(probs[chosen_idx])))
    return -math.log(p)


def brier_score(probs: list[float], chosen_idx: int) -> float:
    return sum((float(p) - (1.0 if i == chosen_idx else 0.0)) ** 2 for i, p in enumerate(probs))


class PreferenceLedger:
    """Hash-chained commit-reveal prospective user preference & aesthetic value model."""

    def __init__(
        self,
        feature_names: list[str] | None = None,
        *,
        l2_reg: float = 0.16,
        learning_rate: float = 0.85,
        recency_decay: float = 0.96,
        calibration_eps: float = 0.02,
        enable_shift_detector: bool = True,
        ledger_path: str | Path | None = None,
    ) -> None:
        self.feature_names = list(
            feature_names
            or [
                "simplicity",
                "modularity",
                "strict_safety",
                "performance",
                "conciseness",
                "exploratory_novelty",
            ]
        )
        self.dim = len(self.feature_names)
        self.l2_reg = float(l2_reg)
        self.learning_rate = float(learning_rate)
        self.recency_decay = float(recency_decay)
        self.calibration_eps = float(calibration_eps)
        self.enable_shift_detector = bool(enable_shift_detector)
        self.ledger_path = Path(ledger_path) if ledger_path else None

        self.weights: list[float] = [0.0] * self.dim
        self.pending_commits: dict[str, dict[str, Any]] = {}
        self.records: list[dict[str, Any]] = []
        self.chain_head: str = "GENESIS"
        self.regime_shift_events: list[int] = []
        self._obs_since_shift: int = 0
        self._last_shift_idx: int = -10
        self._obs_history: list[tuple[list[list[float]], int]] = []
        self._obs_weights: list[float] = []

        if self.ledger_path is not None and self.ledger_path.exists():
            self.load(self.ledger_path)

    def _option_vector(self, feat_dict: dict[str, float]) -> list[float]:
        return [max(-2.0, min(2.0, float(feat_dict.get(name, 0.0)))) for name in self.feature_names]

    def predict_option_probs(self, option_features: list[dict[str, float]]) -> list[float]:
        """Compute well-calibrated prospective choice probabilities over K candidate options."""
        k = len(option_features)
        if k < 2:
            raise ValueError("Need at least 2 options to predict preference distribution")
        vecs = [self._option_vector(f) for f in option_features]
        logits = [sum(w * x for w, x in zip(self.weights, v)) for v in vecs]
        # Effective observation count resets after a detected regime shift for crisp calibration
        n_eff = self._obs_since_shift
        temp = 0.85 + 0.55 / float(n_eff + 2)
        scaled = [z / temp for z in logits]
        m = max(scaled)
        ex = [math.exp(max(-30.0, z - m)) for z in scaled]
        z_sum = sum(ex) or 1.0
        eps = max(self.calibration_eps, min(0.12, self.calibration_eps + 0.14 / float(n_eff + 2)))
        raw = [(1.0 - eps) * (e / z_sum) + eps / float(k) for e in ex]
        return _normalize_probs(raw)

    def commit_prediction(
        self,
        task_id: str,
        option_features: list[dict[str, float]],
        *,
        override_probs: list[float] | None = None,
    ) -> dict[str, Any]:
        """Freeze prospective prediction with SHA-256 hash BEFORE observing user choice.

        Supports multiple concurrent pending commits: `commit_chain_anchor` records the
        chain head at prediction time while `reveal_choice` links each revealed record
        sequentially onto the live chain head via `prev_hash`.
        """
        tid = str(task_id)
        if tid in self.pending_commits:
            raise LedgerIntegrityError(f"Duplicate pending commit for task_id={tid!r}")
        if any(r["task_id"] == tid for r in self.records):
            raise LedgerIntegrityError(f"Task {tid!r} was already revealed and scored")

        probs = (
            _normalize_probs(override_probs)
            if override_probs is not None
            else self.predict_option_probs(option_features)
        )
        if len(probs) != len(option_features):
            raise ValueError("override_probs length must match option_features length")

        payload = {
            "task_id": tid,
            "commit_chain_anchor": self.chain_head,
            "n_options": len(option_features),
            "predicted_probs": [round(p, 6) for p in probs],
            "option_vectors": [self._option_vector(f) for f in option_features],
        }
        commit_hash = _sha256_text(_canonical_json(payload))
        entry = dict(payload, commit_hash=commit_hash)
        self.pending_commits[tid] = entry
        return dict(entry)

    def _detect_preference_shift(self, latest_ll: float, k: int) -> bool:
        """Detect non-stationary user preference shift via prequential log-loss surprise."""
        if not self.enable_shift_detector:
            return False
        n = len(self.records)
        if n < 5 or (n - self._last_shift_idx) < 4:
            return False
        ll_unif = math.log(float(k))
        # Immediate severe surprise: model was confident and got strongly contradicted
        prev_losses = [float(r["log_loss"]) for r in self.records[max(0, self._last_shift_idx + 1) : -1]]
        if len(prev_losses) < 3:
            return False
        mu_prev = sum(prev_losses) / float(len(prev_losses))
        # Trigger if latest prequential loss jumps far above uniform AND far above prior regime mean
        if latest_ll > ll_unif * 1.35 and (latest_ll - mu_prev) >= 0.85:
            return True
        # Or sustained 2-step elevation above uniform log-loss
        if len(self.records) >= 2:
            last2 = [float(self.records[-2]["log_loss"]), float(self.records[-1]["log_loss"])]
            if min(last2) > ll_unif * 1.05 and (sum(last2) / 2.0 - mu_prev) >= 0.60:
                return True
        return False

    def _online_update(
        self,
        option_vectors: list[list[float]],
        chosen_idx: int,
        latest_ll: float,
    ) -> None:
        """Strictly post-reveal weighted L2-regularized multinomial logistic MLE refit.

        - Without shift detection (`enable_shift_detector=False`, strong stationary baseline):
          minimizes exact empirical negative log-likelihood + 0.5*l2*||w||^2 over ALL past
          revealed choices with equal observation weights (recency_decay=1.0).
        - With shift detection (`enable_shift_detector=True`, Phase M3 Partner):
          detects abrupt prequential log-loss surprise and downweights stale pre-shift
          observations so the posterior adapts rapidly to the new user value regime.
        """
        k = len(option_vectors)
        shifted = self._detect_preference_shift(latest_ll, k)
        if shifted:
            # Downweight pre-shift observations cleanly while retaining mild prior regularization
            self._obs_weights = [0.05 * ow for ow in self._obs_weights]
            self.regime_shift_events.append(len(self.records) - 1)
            self._last_shift_idx = len(self.records) - 1
            self._obs_since_shift = 0
        elif self.recency_decay < 1.0:
            self._obs_weights = [self.recency_decay * ow for ow in self._obs_weights]

        self._obs_history.append((option_vectors, int(chosen_idx)))
        self._obs_weights.append(1.0)

        # Deterministic batch gradient descent to convergence on convex L2-regularized logistic NLL
        w = [0.0] * self.dim
        tot_w = sum(self._obs_weights) or 1.0
        reg_scale = self.l2_reg * max(1.0, 0.25 * tot_w)
        step = 0.35 / max(1.0, tot_w)
        for _ in range(40):
            grad = [reg_scale * wj for wj in w]
            for (vecs, y_idx), ow in zip(self._obs_history, self._obs_weights):
                logits = [sum(wj * x for wj, x in zip(w, v)) for v in vecs]
                m = max(logits)
                ex = [math.exp(max(-30.0, z - m)) for z in logits]
                z_sum = sum(ex) or 1.0
                probs = [e / z_sum for e in ex]
                for j in range(self.dim):
                    exp_x = sum(probs[i] * vecs[i][j] for i in range(len(vecs)))
                    grad[j] += ow * (exp_x - vecs[y_idx][j])
            w = [max(-3.5, min(3.5, wj - step * gj)) for wj, gj in zip(w, grad)]
        self.weights = w
        self._obs_since_shift += 1

    def reveal_choice(
        self,
        task_id: str,
        chosen_idx: int,
        *,
        update_model: bool = True,
        verbal_agreement_only: bool = False,
    ) -> dict[str, Any]:
        """Verify frozen commit hash, score prospectively, append to SHA-256 chain, and update p_goal."""
        if verbal_agreement_only:
            raise LedgerIntegrityError(
                "SPEC §6.2 violation: verbal agreement alone cannot be used to score or update preference ledger"
            )
        tid = str(task_id)
        if tid not in self.pending_commits:
            raise LedgerIntegrityError(
                f"No hash-frozen prospective commit found for task_id={tid!r}; post-hoc scoring forbidden"
            )

        commit = self.pending_commits.pop(tid)
        check_payload = {
            "task_id": commit["task_id"],
            "commit_chain_anchor": commit["commit_chain_anchor"],
            "n_options": commit["n_options"],
            "predicted_probs": commit["predicted_probs"],
            "option_vectors": commit["option_vectors"],
        }
        expected_hash = _sha256_text(_canonical_json(check_payload))
        if expected_hash != commit["commit_hash"]:
            raise LedgerIntegrityError(f"Commit payload tampering detected on task_id={tid!r}")

        k = int(commit["n_options"])
        if not isinstance(chosen_idx, int) or isinstance(chosen_idx, bool) or not (0 <= chosen_idx < k):
            raise ValueError(f"chosen_idx={chosen_idx!r} out of range [0, {k - 1}]")

        probs = [float(p) for p in commit["predicted_probs"]]
        ll = log_loss(probs, chosen_idx)
        ll_unif = math.log(float(k))
        ll_skill = 100.0 * (ll_unif - ll) / max(1e-6, ll_unif)
        br = brier_score(probs, chosen_idx)
        br_unif = float(k - 1) / float(k)
        br_skill = 100.0 * (br_unif - br) / max(1e-6, br_unif)
        max_p = max(probs)
        tied_top = [i for i, p in enumerate(probs) if p >= max_p - 1e-12]
        top1_hit = round(1.0 / float(len(tied_top)), 6) if chosen_idx in tied_top else 0.0

        reveal_payload = {
            "prev_hash": self.chain_head,
            "task_id": tid,
            "commit_hash": commit["commit_hash"],
            "commit_chain_anchor": commit["commit_chain_anchor"],
            "chosen_idx": chosen_idx,
            "predicted_probs": probs,
            "log_loss": round(ll, 6),
            "log_loss_skill": round(ll_skill, 4),
            "brier_score": round(br, 6),
            "brier_skill": round(br_skill, 4),
            "top1_hit": top1_hit,
        }
        record_hash = _sha256_text(_canonical_json(reveal_payload))
        record = dict(reveal_payload, record_hash=record_hash)
        self.records.append(record)
        self.chain_head = record_hash

        if update_model:
            self._online_update(commit["option_vectors"], chosen_idx, ll)

        if self.ledger_path is not None:
            self.save(self.ledger_path)
        return dict(record)

    def verify_chain(self) -> bool:
        """Independently verify unbroken sequential SHA-256 hash chain over all revealed records."""
        head = "GENESIS"
        for rec in self.records:
            if rec.get("prev_hash") != head:
                return False
            payload = {
                "prev_hash": rec["prev_hash"],
                "task_id": rec["task_id"],
                "commit_hash": rec["commit_hash"],
                "commit_chain_anchor": rec["commit_chain_anchor"],
                "chosen_idx": rec["chosen_idx"],
                "predicted_probs": rec["predicted_probs"],
                "log_loss": rec["log_loss"],
                "log_loss_skill": rec["log_loss_skill"],
                "brier_score": rec["brier_score"],
                "brier_skill": rec["brier_skill"],
                "top1_hit": rec["top1_hit"],
            }
            if _sha256_text(_canonical_json(payload)) != rec["record_hash"]:
                return False
            head = rec["record_hash"]
        return head == self.chain_head

    def summary_metrics(self) -> dict[str, Any]:
        if not self.records:
            return {
                "n_revealed": 0,
                "mean_log_loss": 0.0,
                "mean_log_loss_skill": 0.0,
                "mean_brier_skill": 0.0,
                "top1_accuracy": 0.0,
                "ece": 0.0,
                "regime_shifts_detected": 0,
                "chain_valid": self.verify_chain(),
            }
        n = len(self.records)
        mean_ll = sum(float(r["log_loss"]) for r in self.records) / n
        mean_lls = sum(float(r["log_loss_skill"]) for r in self.records) / n
        mean_bs = sum(float(r["brier_skill"]) for r in self.records) / n
        acc = sum(float(r["top1_hit"]) for r in self.records) / n

        bins: list[list[tuple[float, float]]] = [[] for _ in range(5)]
        for r in self.records:
            probs = [float(p) for p in r["predicted_probs"]]
            conf = max(probs)
            b_idx = min(4, int(conf * 5.0))
            bins[b_idx].append((conf, float(r["top1_hit"])))
        ece = 0.0
        for b in bins:
            if b:
                avg_c = sum(x[0] for x in b) / len(b)
                avg_a = sum(x[1] for x in b) / len(b)
                ece += (len(b) / float(n)) * abs(avg_c - avg_a)

        return {
            "n_revealed": n,
            "mean_log_loss": round(mean_ll, 4),
            "mean_log_loss_skill": round(mean_lls, 4),
            "mean_brier_skill": round(mean_bs, 4),
            "top1_accuracy": round(100.0 * acc, 2),
            "ece": round(ece, 4),
            "regime_shifts_detected": len(self.regime_shift_events),
            "chain_valid": self.verify_chain(),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "feature_names": self.feature_names,
            "weights": [round(w, 6) for w in self.weights],
            "chain_head": self.chain_head,
            "regime_shift_events": list(self.regime_shift_events),
            "obs_since_shift": self._obs_since_shift,
            "last_shift_idx": self._last_shift_idx,
            "obs_history": [[vecs, idx] for vecs, idx in self._obs_history],
            "obs_weights": [round(w, 6) for w in self._obs_weights],
            "records": self.records,
            "summary": self.summary_metrics(),
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(p))

    def load(self, path: str | Path) -> None:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        self.feature_names = list(data.get("feature_names") or self.feature_names)
        self.dim = len(self.feature_names)
        self.weights = [float(w) for w in (data.get("weights") or [0.0] * self.dim)]
        self.chain_head = str(data.get("chain_head", "GENESIS"))
        self.regime_shift_events = [int(x) for x in (data.get("regime_shift_events") or [])]
        self._obs_since_shift = int(data.get("obs_since_shift", len(data.get("records") or [])))
        self._last_shift_idx = int(data.get("last_shift_idx", -10))
        self._obs_history = [(list(item[0]), int(item[1])) for item in (data.get("obs_history") or [])]
        self._obs_weights = [float(w) for w in (data.get("obs_weights") or [1.0] * len(self._obs_history))]
        self.records = list(data.get("records") or [])
        if not self.verify_chain():
            raise LedgerIntegrityError(f"Corrupted or tampered preference ledger chain: {p}")
