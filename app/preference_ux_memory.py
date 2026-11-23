"""Personal AGI Milestone 1 — Dual Preference Memory (Design + UX/Game-Feel ToM x Market Trend) & D3 Skill Sleep.

Directly addresses subjective/uncertain improvement factors (design aesthetics, control feel, pacing, challenge)
using Step 6A's `Depth1ParticleBeliefFilter` + Step 6B's `VerifiedSkillStructuralRAG` + zero-pickle `safe_checkpoint.py`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.safe_checkpoint import load_safe_checkpoint, save_safe_checkpoint
from core.tom_preference_agent import Depth1ParticleBeliefFilter
from core.tool_synthesis_agent import VerifiedSkillStructuralRAG

DESIGN_AXES: tuple[tuple[str, tuple[str, str, str]], ...] = (
    ("theme", ("light", "dark", "warm")),
    ("density", ("minimal", "balanced", "detailed")),
    ("visual_style", ("clean_grid", "editorial", "rich_visual")),
)

UX_AXES: tuple[tuple[str, tuple[str, str, str]], ...] = (
    ("control_feel", ("snappy_crisp", "balanced", "weighted_inertia")),
    ("pacing", ("fast_arcade", "tactical_steady", "exploratory")),
    ("challenge", ("breezy_flow", "balanced_skill", "hardcore")),
)


@dataclass
class ABQuestion:
    domain: str  # "design" | "ux"
    dim: int
    axis_name: str
    val_a: int
    label_a: str
    val_b: int
    label_b: str
    entropy_bits: float


class DualPreferenceUXMemory:
    """Maintains persistent personal Design & UX/Game-Feel beliefs (p_user), Trend blend (p_trend), and D3 Skill Bank."""

    def __init__(self, *, trend_alpha: float = 0.25, max_skills: int = 32) -> None:
        self.trend_alpha = float(np.clip(trend_alpha, 0.0, 1.0))
        self.design_filter = Depth1ParticleBeliefFilter(n_features=3, n_values=3, rationality_beta=4.5, obs_eps=0.04)
        self.ux_filter = Depth1ParticleBeliefFilter(n_features=3, n_values=3, rationality_beta=4.5, obs_eps=0.04)
        self.trend_priors: dict[str, dict[int, float]] = {}  # axis_name -> {val_idx: weight}
        self.skill_rag = VerifiedSkillStructuralRAG(max_bank_size=max_skills)
        self.raw_feedback_logs: list[dict[str, Any]] = []
        self.sleep_cycles: int = 0

    def _axis_marginal(self, flt: Depth1ParticleBeliefFilter, dim: int) -> np.ndarray:
        marg = np.zeros(3, dtype=np.float64)
        for v in range(3):
            marg[v] = float(np.sum(flt.weights[flt.particles[:, dim] == v]))
        s = float(np.sum(marg))
        return marg / s if s > 0 else np.full(3, 1.0 / 3.0)

    def _marginal_entropy(self, p: np.ndarray) -> float:
        q = np.clip(p, 1e-12, 1.0)
        return float(-np.sum(q * np.log2(q)))

    def ingest_trend_signals(self, trend_signals: dict[str, float]) -> None:
        """Update market/public trend distribution p_trend from web/local provenance search."""
        for key, weight in trend_signals.items():
            if "=" not in key:
                continue
            axis, val_s = key.split("=", 1)
            try:
                val = int(val_s)
            except ValueError:
                continue
            bucket = self.trend_priors.setdefault(axis, {})
            bucket[val] = round(bucket.get(val, 0.0) + float(weight), 4)

    def get_blended_profile(self, domain: str) -> dict[str, str]:
        """Compute p_goal = (1 - alpha) * p_user + alpha * p_trend per axis and return winning labels."""
        flt = self.design_filter if domain == "design" else self.ux_filter
        axes = DESIGN_AXES if domain == "design" else UX_AXES
        out: dict[str, str] = {}
        for d, (axis_name, labels) in enumerate(axes):
            p_user = self._axis_marginal(flt, d)
            t_dict = self.trend_priors.get(axis_name, {})
            if t_dict and sum(t_dict.values()) > 0:
                p_trend = np.array([t_dict.get(v, 0.0) for v in range(3)], dtype=np.float64)
                p_trend /= float(np.sum(p_trend))
                p_blend = (1.0 - self.trend_alpha) * p_user + self.trend_alpha * p_trend
            else:
                p_blend = p_user
            best_v = int(np.argmax(p_blend))
            out[axis_name] = labels[best_v]
        return out

    def get_slide_style_tuple(self) -> tuple[int, int, int]:
        """Map blended design profile directly to Step 6C `(theme, density, layout)` tuple."""
        prof = self.get_blended_profile("design")
        t_idx = DESIGN_AXES[0][1].index(prof["theme"])
        d_idx = DESIGN_AXES[1][1].index(prof["density"])
        l_idx = DESIGN_AXES[2][1].index(prof["visual_style"])
        return (int(t_idx), int(d_idx), int(l_idx))

    def propose_most_informative_ab(self, domain: str | None = None) -> ABQuestion:
        """EFE VoI Selection: pick the single uncertain design/UX axis with highest posterior entropy."""
        candidates: list[ABQuestion] = []
        domains = (domain,) if domain in ("design", "ux") else ("design", "ux")
        for dom in domains:
            flt = self.design_filter if dom == "design" else self.ux_filter
            axes = DESIGN_AXES if dom == "design" else UX_AXES
            for d, (axis_name, labels) in enumerate(axes):
                p = self._axis_marginal(flt, d)
                ent = self._marginal_entropy(p)
                top2 = np.argsort(p)[::-1][:2]
                va, vb = int(top2[0]), int(top2[1])
                candidates.append(
                    ABQuestion(
                        domain=dom,
                        dim=d,
                        axis_name=axis_name,
                        val_a=va,
                        label_a=labels[va],
                        val_b=vb,
                        label_b=labels[vb],
                        entropy_bits=round(ent, 4),
                    )
                )
        candidates.sort(key=lambda q: -q.entropy_bits)
        return candidates[0]

    def record_ab_choice(self, q: ABQuestion, chosen: str) -> None:
        """Bayesian Step 6A ToM update from a single user A/B preference pick ('a' or 'b')."""
        flt = self.design_filter if q.domain == "design" else self.ux_filter
        opt_a = np.zeros(3, dtype=np.int32)
        opt_b = np.zeros(3, dtype=np.int32)
        # Keep non-queried dims identical so likelihood isolates axis `q.dim` cleanly
        opt_a[q.dim] = q.val_a
        opt_b[q.dim] = q.val_b
        chosen_idx = 0 if chosen.lower().startswith("a") else 1
        flt.update_from_choice(np.stack([opt_a, opt_b], axis=0), chosen_idx=chosen_idx)
        self.raw_feedback_logs.append(
            {"domain": q.domain, "axis": q.axis_name, "chosen_val": q.val_a if chosen_idx == 0 else q.val_b}
        )

    def run_mtca_sleep(self) -> dict[str, Any]:
        """Consolidate preferences & D3 verified skill bank, discarding raw episodic feedback logs."""
        fb_cleared = len(self.raw_feedback_logs)
        self.raw_feedback_logs.clear()
        sk_rep = self.skill_rag.run_step6b_mtca_sleep()
        self.sleep_cycles += 1
        return {
            "sleep_cycles": self.sleep_cycles,
            "feedback_logs_cleared": fb_cleared,
            "skills_before": sk_rep.before_count,
            "skills_after": sk_rep.after_count,
            "dedup_merged": sk_rep.dedup_merged,
            "pruned": sk_rep.pruned_count,
            "design_entropy": round(self.design_filter.entropy(), 3),
            "ux_entropy": round(self.ux_filter.entropy(), 3),
        }

    def snapshot_hash(self) -> str:
        payload = {
            "trend_alpha": self.trend_alpha,
            "design_w": [round(float(x), 6) for x in self.design_filter.weights],
            "ux_w": [round(float(x), 6) for x in self.ux_filter.weights],
            "trend_priors": self.trend_priors,
            "skill_rag": self.skill_rag.to_dict(),
            "sleep_cycles": self.sleep_cycles,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def save_checkpoint(self, path: str | Path) -> str:
        state = {
            "trend_alpha": self.trend_alpha,
            "design_weights": [float(x) for x in self.design_filter.weights],
            "ux_weights": [float(x) for x in self.ux_filter.weights],
            "trend_priors": self.trend_priors,
            "skill_rag": self.skill_rag.to_dict(),
            "sleep_cycles": self.sleep_cycles,
        }
        return save_safe_checkpoint(path, state, weights=None)

    def load_checkpoint(self, path: str | Path) -> str:
        state, _, digest = load_safe_checkpoint(path)
        self.trend_alpha = float(state["trend_alpha"])
        self.design_filter.reset(np.asarray(state["design_weights"], dtype=np.float64))
        self.ux_filter.reset(np.asarray(state["ux_weights"], dtype=np.float64))
        self.trend_priors = {
            str(k): {int(vk): float(vv) for vk, vv in v.items()}
            for k, v in state.get("trend_priors", {}).items()
        }
        self.skill_rag = VerifiedSkillStructuralRAG.from_dict(state["skill_rag"])
        self.sleep_cycles = int(state.get("sleep_cycles", 0))
        return digest
