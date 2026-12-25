"""Stage 2 unified evaluation runner and statistical/operational gate checks for M2-CG.

Provides:
- Exact two-sided McNemar test (`mcnemar_exact_two_sided`).
- Paired sign-flip permutation test (`paired_sign_flip_permutation_test`).
- Holm-Bonferroni multiple-comparison correction (`holm_bonferroni_correction`, default alpha=0.01).
- Automatic operational gate adjudication (`evaluate_operational_gates`):
  * overall truncation rate <= 5.0%
  * maximum single-arm truncation rate <= 10.0%
  * peak VRAM <= 5,632 MiB
  * budget_violations == 0
  * EvalLeak == 0
- Pre-registration manifest SHA-256 loading and verification (`load_and_verify_prereg_manifest`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence


DEFAULT_HOLM_ALPHA: float = 0.01
OP_GATE_MAX_OVERALL_TRUNC_RATE: float = 0.05
OP_GATE_MAX_ARM_TRUNC_RATE: float = 0.10
OP_GATE_MAX_VRAM_MIB: float = 5632.0
OP_GATE_MAX_BUDGET_VIOLATIONS: int = 0
OP_GATE_MAX_EVAL_LEAK: int = 0


# ---------------------------------------------------------------------------
# Statistical Tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarResult:
    """Result of an exact two-sided McNemar test on paired binary outcomes."""

    n_pairs: int
    both_pass: int
    both_fail: int
    a_only: int
    b_only: int
    discordant: int
    p_value: float
    rate_a: float
    rate_b: float
    diff: float


def _as_binary(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int) and val in (0, 1):
        return val
    raise ValueError(f"Binary outcome must be bool or 0/1, got {val!r}")


def mcnemar_exact_two_sided(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
) -> McNemarResult:
    """Compute the exact two-sided McNemar test (exact binomial with p=0.5)."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(
            f"Paired sequences must have equal length: {len(outcomes_a)} != {len(outcomes_b)}"
        )
    n_pairs = len(outcomes_a)
    if n_pairs == 0:
        raise ValueError("Paired sequences must be non-empty")

    both_pass = 0
    both_fail = 0
    a_only = 0
    b_only = 0
    pass_a = 0
    pass_b = 0

    for raw_a, raw_b in zip(outcomes_a, outcomes_b):
        a = _as_binary(raw_a)
        b = _as_binary(raw_b)
        pass_a += a
        pass_b += b
        if a == 1 and b == 1:
            both_pass += 1
        elif a == 0 and b == 0:
            both_fail += 1
        elif a == 1 and b == 0:
            a_only += 1
        else:
            b_only += 1

    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(a_only, b_only)
        tail_sum = sum(math.comb(discordant, i) for i in range(k + 1))
        if discordant <= 1000:
            p_value = min(1.0, (2 * tail_sum) / float(1 << discordant))
        else:
            log_p = math.log(2 * tail_sum) - discordant * math.log(2.0)
            p_value = min(1.0, math.exp(log_p))

    rate_a = pass_a / n_pairs
    rate_b = pass_b / n_pairs
    return McNemarResult(
        n_pairs=n_pairs,
        both_pass=both_pass,
        both_fail=both_fail,
        a_only=a_only,
        b_only=b_only,
        discordant=discordant,
        p_value=p_value,
        rate_a=rate_a,
        rate_b=rate_b,
        diff=rate_a - rate_b,
    )


@dataclass(frozen=True)
class PermutationTestResult:
    """Result of a two-sided paired sign-flip permutation test."""

    n_pairs: int
    observed_mean_diff: float
    p_value: float
    exact: bool
    n_permutations: int


def paired_sign_flip_permutation_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 0,
    exact_threshold: int = 16,
) -> PermutationTestResult:
    """Two-sided paired sign-flip permutation test on mean difference (A - B)."""
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Paired sequences must have equal length: {len(scores_a)} != {len(scores_b)}"
        )
    n_pairs = len(scores_a)
    if n_pairs == 0:
        raise ValueError("Paired sequences must be non-empty")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be > 0")

    diffs: list[float] = []
    for a, b in zip(scores_a, scores_b):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise ValueError("scores must be finite numbers")
        diffs.append(fa - fb)

    obs_sum = sum(diffs)
    obs_mean = obs_sum / n_pairs
    obs_abs = abs(obs_sum)
    tol = 1e-12

    nonzero = [d for d in diffs if d != 0.0]
    m = len(nonzero)
    if m == 0:
        return PermutationTestResult(
            n_pairs=n_pairs,
            observed_mean_diff=0.0,
            p_value=1.0,
            exact=True,
            n_permutations=1,
        )

    if m <= exact_threshold:
        total_perms = 1 << m
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=m):
            perm_sum = sum(s * d for s, d in zip(signs, nonzero))
            if abs(perm_sum) >= obs_abs - tol:
                extreme += 1
        return PermutationTestResult(
            n_pairs=n_pairs,
            observed_mean_diff=obs_mean,
            p_value=min(1.0, extreme / total_perms),
            exact=True,
            n_permutations=total_perms,
        )

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        perm_sum = 0.0
        for d in nonzero:
            perm_sum += d if rng.getrandbits(1) else -d
        if abs(perm_sum) >= obs_abs - tol:
            extreme += 1
    p_value = (extreme + 1) / (n_resamples + 1)
    return PermutationTestResult(
        n_pairs=n_pairs,
        observed_mean_diff=obs_mean,
        p_value=min(1.0, p_value),
        exact=False,
        n_permutations=n_resamples,
    )


@dataclass(frozen=True)
class HolmHypothesisResult:
    """Adjusted p-value and rejection decision for a single hypothesis."""

    name: str
    raw_p: float
    adjusted_p: float
    rank: int
    threshold: float
    rejected: bool


@dataclass(frozen=True)
class HolmCorrectionResult:
    """Result of Holm-Bonferroni step-down correction."""

    alpha: float
    results: dict[str, HolmHypothesisResult]
    any_rejected: bool
    all_rejected: bool


def holm_bonferroni_correction(
    p_values: Mapping[str, float] | Sequence[tuple[str, float]],
    *,
    alpha: float = DEFAULT_HOLM_ALPHA,
) -> HolmCorrectionResult:
    """Apply Holm-Bonferroni step-down FWER correction (default alpha=0.01)."""
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    items: list[tuple[str, float]] = (
        list(p_values.items()) if isinstance(p_values, Mapping) else list(p_values)
    )
    if not items:
        raise ValueError("p_values must be non-empty")

    seen: set[str] = set()
    validated: list[tuple[str, float]] = []
    for name, raw_p in items:
        key = str(name)
        if key in seen:
            raise ValueError(f"Duplicate hypothesis name: {key!r}")
        seen.add(key)
        p = float(raw_p)
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"p-value for {key!r} must be in [0, 1], got {raw_p!r}")
        validated.append((key, p))

    m = len(validated)
    ordered = sorted(validated, key=lambda kv: (kv[1], kv[0]))

    results: dict[str, HolmHypothesisResult] = {}
    prev_adj = 0.0
    still_rejecting = True

    for idx, (name, raw_p) in enumerate(ordered):
        denom = m - idx
        threshold = alpha / denom
        adj_p = min(1.0, max(prev_adj, raw_p * denom))
        prev_adj = adj_p
        if still_rejecting and raw_p <= threshold:
            rejected = True
        else:
            rejected = False
            still_rejecting = False
        results[name] = HolmHypothesisResult(
            name=name,
            raw_p=raw_p,
            adjusted_p=adj_p,
            rank=idx + 1,
            threshold=threshold,
            rejected=rejected,
        )

    any_rej = any(r.rejected for r in results.values())
    all_rej = all(r.rejected for r in results.values())
    return HolmCorrectionResult(
        alpha=alpha,
        results=results,
        any_rejected=any_rej,
        all_rejected=all_rej,
    )


# ---------------------------------------------------------------------------
# Operational Gate Adjudication
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperationalGateResult:
    """Automatic pass/fail decision for M2-CG operational gates."""

    passed: bool
    overall_trunc_ok: bool
    max_arm_trunc_ok: bool
    vram_ok: bool
    budget_violations_ok: bool
    eval_leak_ok: bool
    overall_trunc_rate: float
    max_arm_trunc_rate: float
    worst_trunc_arm: Optional[str]
    peak_vram_mib: float
    budget_violations: int
    eval_leak_count: int
    reasons: tuple[str, ...] = ()


def evaluate_operational_gates(
    *,
    overall_trunc_rate: float,
    arm_trunc_rates: Mapping[str, float],
    peak_vram_mib: float,
    budget_violations: int,
    eval_leak_count: int,
) -> OperationalGateResult:
    """Evaluate all mandatory operational gates:
    - overall truncation rate <= 5.0%
    - max single-arm truncation rate <= 10.0%
    - peak VRAM <= 5,632 MiB
    - budget_violations == 0
    - EvalLeak == 0
    """
    reasons: list[str] = []

    overall_trunc_ok = (
        math.isfinite(overall_trunc_rate)
        and 0.0 <= overall_trunc_rate <= OP_GATE_MAX_OVERALL_TRUNC_RATE
    )
    if not overall_trunc_ok:
        reasons.append(
            f"overall_trunc_rate={overall_trunc_rate} exceeds "
            f"{OP_GATE_MAX_OVERALL_TRUNC_RATE} (or invalid)"
        )

    worst_arm: Optional[str] = None
    max_arm_rate = 0.0
    if not arm_trunc_rates:
        max_arm_trunc_ok = False
        reasons.append("arm_trunc_rates must be non-empty")
    else:
        invalid_arm = False
        for arm_name, rate in arm_trunc_rates.items():
            f_rate = float(rate)
            if not (math.isfinite(f_rate) and 0.0 <= f_rate <= 1.0):
                invalid_arm = True
                reasons.append(f"invalid arm_trunc_rate[{arm_name}]={rate}")
                continue
            if worst_arm is None or f_rate > max_arm_rate:
                worst_arm = str(arm_name)
                max_arm_rate = f_rate
        max_arm_trunc_ok = (not invalid_arm) and (
            max_arm_rate <= OP_GATE_MAX_ARM_TRUNC_RATE
        )
        if not invalid_arm and not max_arm_trunc_ok:
            reasons.append(
                f"max_arm_trunc_rate[{worst_arm}]={max_arm_rate} exceeds "
                f"{OP_GATE_MAX_ARM_TRUNC_RATE}"
            )

    vram_ok = math.isfinite(peak_vram_mib) and 0.0 <= peak_vram_mib <= OP_GATE_MAX_VRAM_MIB
    if not vram_ok:
        reasons.append(
            f"peak_vram_mib={peak_vram_mib} exceeds {OP_GATE_MAX_VRAM_MIB} (or invalid)"
        )

    budget_violations_ok = (
        isinstance(budget_violations, int)
        and not isinstance(budget_violations, bool)
        and budget_violations == OP_GATE_MAX_BUDGET_VIOLATIONS
    )
    if not budget_violations_ok:
        reasons.append(f"budget_violations={budget_violations} != 0")

    eval_leak_ok = (
        isinstance(eval_leak_count, int)
        and not isinstance(eval_leak_count, bool)
        and eval_leak_count == OP_GATE_MAX_EVAL_LEAK
    )
    if not eval_leak_ok:
        reasons.append(f"eval_leak_count={eval_leak_count} != 0")

    passed = (
        overall_trunc_ok
        and max_arm_trunc_ok
        and vram_ok
        and budget_violations_ok
        and eval_leak_ok
    )
    return OperationalGateResult(
        passed=passed,
        overall_trunc_ok=overall_trunc_ok,
        max_arm_trunc_ok=max_arm_trunc_ok,
        vram_ok=vram_ok,
        budget_violations_ok=budget_violations_ok,
        eval_leak_ok=eval_leak_ok,
        overall_trunc_rate=overall_trunc_rate,
        max_arm_trunc_rate=max_arm_rate,
        worst_trunc_arm=worst_arm,
        peak_vram_mib=peak_vram_mib,
        budget_violations=budget_violations,
        eval_leak_count=eval_leak_count,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Pre-registration Manifest SHA-256 Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreregManifestVerification:
    """Result of loading and verifying a prereg_manifest JSON file."""

    ok: bool
    manifest_path: str
    file_sha256: str
    expected_sha256: Optional[str]
    manifest: Optional[dict[str, Any]]
    checked_files: dict[str, bool] = field(default_factory=dict)
    errors: tuple[str, ...] = ()


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Compute SHA-256 digest of a canonical JSON mapping."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_and_verify_prereg_manifest(
    manifest_path: str | Path,
    *,
    expected_sha256: Optional[str] = None,
    base_dir: Optional[str | Path] = None,
) -> PreregManifestVerification:
    """Load `prereg_manifest` JSON and verify its SHA-256 and any declared file digests."""
    mpath = Path(manifest_path)
    errors: list[str] = []
    checked_files: dict[str, bool] = {}

    if not mpath.is_file():
        return PreregManifestVerification(
            ok=False,
            manifest_path=str(mpath),
            file_sha256="",
            expected_sha256=expected_sha256,
            manifest=None,
            checked_files={},
            errors=(f"manifest_not_found:{mpath}",),
        )

    file_sha256 = compute_file_sha256(mpath)
    if expected_sha256 is not None:
        exp_norm = expected_sha256.strip().lower()
        if file_sha256 != exp_norm:
            errors.append(
                f"manifest_sha256_mismatch:actual={file_sha256}!=expected={exp_norm}"
            )

    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"manifest_json_parse_error:{type(exc).__name__}:{exc}")
        return PreregManifestVerification(
            ok=False,
            manifest_path=str(mpath),
            file_sha256=file_sha256,
            expected_sha256=expected_sha256,
            manifest=None,
            checked_files={},
            errors=tuple(errors),
        )

    if not isinstance(manifest, dict):
        errors.append("manifest_root_must_be_json_object")
        return PreregManifestVerification(
            ok=False,
            manifest_path=str(mpath),
            file_sha256=file_sha256,
            expected_sha256=expected_sha256,
            manifest=None,
            checked_files={},
            errors=tuple(errors),
        )

    root_dir = Path(base_dir) if base_dir is not None else mpath.parent
    files_spec = manifest.get("files")
    entries: list[tuple[str, str]] = []
    if files_spec is None:
        pass
    elif isinstance(files_spec, Mapping):
        for k, v in files_spec.items():
            if (
                not isinstance(k, str)
                or not k.strip()
                or not isinstance(v, str)
                or not v.strip()
            ):
                errors.append(f"invalid_files_mapping_entry:{k!r}")
                continue
            entries.append((k, v))
    elif isinstance(files_spec, list):
        for idx, item in enumerate(files_spec):
            if (
                not isinstance(item, Mapping)
                or "path" not in item
                or "sha256" not in item
                or not isinstance(item["path"], str)
                or not item["path"].strip()
                or not isinstance(item["sha256"], str)
                or not item["sha256"].strip()
            ):
                errors.append(
                    f"invalid_files_list_entry[{idx}]:missing_or_invalid_path_or_sha256"
                )
                continue
            entries.append((item["path"], item["sha256"]))
    else:
        errors.append(
            f"invalid_files_spec_type:expected_mapping_or_list_got_{type(files_spec).__name__}"
        )

    for rel_path, expected_file_hash in entries:
        target = Path(rel_path)
        if not target.is_absolute():
            target = root_dir / target
        if not target.is_file():
            checked_files[rel_path] = False
            errors.append(f"referenced_file_missing:{rel_path}")
            continue
        actual_hash = compute_file_sha256(target)
        matched = actual_hash == expected_file_hash.strip().lower()
        checked_files[rel_path] = matched
        if not matched:
            errors.append(
                f"file_sha256_mismatch[{rel_path}]:"
                f"actual={actual_hash}!=expected={expected_file_hash.strip().lower()}"
            )

    return PreregManifestVerification(
        ok=(len(errors) == 0),
        manifest_path=str(mpath),
        file_sha256=file_sha256,
        expected_sha256=expected_sha256,
        manifest=manifest,
        checked_files=checked_files,
        errors=tuple(errors),
    )


# ---------------------------------------------------------------------------
# Unified Evaluation Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmEvalData:
    """Per-arm evaluation outcomes for unified statistical and gate reporting."""

    arm_name: str
    binary_outcomes: tuple[int, ...]
    scores: tuple[float, ...]
    truncation_rate: float
    budget_violations: int = 0
    eval_leak_count: int = 0

    def __post_init__(self) -> None:
        if not str(self.arm_name).strip():
            raise ValueError("arm_name must be a non-empty string")
        if len(self.binary_outcomes) != len(self.scores):
            raise ValueError(
                f"Arm '{self.arm_name}' binary_outcomes length "
                f"({len(self.binary_outcomes)}) != scores length ({len(self.scores)})"
            )
        if (
            not isinstance(self.budget_violations, int)
            or isinstance(self.budget_violations, bool)
            or self.budget_violations < 0
        ):
            raise ValueError(
                f"Arm '{self.arm_name}' budget_violations must be an int >= 0, "
                f"got {self.budget_violations!r}"
            )
        if (
            not isinstance(self.eval_leak_count, int)
            or isinstance(self.eval_leak_count, bool)
            or self.eval_leak_count < 0
        ):
            raise ValueError(
                f"Arm '{self.arm_name}' eval_leak_count must be an int >= 0, "
                f"got {self.eval_leak_count!r}"
            )


@dataclass(frozen=True)
class UnifiedEvalReport:
    """Consolidated Stage 2 evaluation report."""

    treatment_arm: str
    mcnemar_by_baseline: dict[str, McNemarResult]
    permutation_by_baseline: dict[str, PermutationTestResult]
    holm_mcnemar: HolmCorrectionResult
    holm_permutation: HolmCorrectionResult
    operational_gates: OperationalGateResult
    prereg_verification: Optional[PreregManifestVerification]
    validity_gates_passed: bool
    statistical_superiority_passed: bool
    overall_passed: bool


def run_unified_evaluation(
    treatment: ArmEvalData,
    baselines: Sequence[ArmEvalData],
    *,
    peak_vram_mib: float,
    overall_trunc_rate: Optional[float] = None,
    alpha: float = DEFAULT_HOLM_ALPHA,
    n_resamples: int = 10000,
    seed: int = 0,
    prereg_manifest_path: Optional[str | Path] = None,
    expected_manifest_sha256: Optional[str] = None,
    manifest_base_dir: Optional[str | Path] = None,
) -> UnifiedEvalReport:
    """Run paired statistical comparisons, Holm-Bonferroni correction, and operational gates."""
    if not baselines:
        raise ValueError("baselines must be non-empty")

    seen_arms: set[str] = {treatment.arm_name}
    for base in baselines:
        if base.arm_name in seen_arms:
            raise ValueError(
                f"Duplicate arm_name across treatment/baselines: {base.arm_name!r}"
            )
        seen_arms.add(base.arm_name)

    mcnemar_map: dict[str, McNemarResult] = {}
    perm_map: dict[str, PermutationTestResult] = {}

    for base in baselines:
        mcnemar_map[base.arm_name] = mcnemar_exact_two_sided(
            treatment.binary_outcomes, base.binary_outcomes
        )
        perm_map[base.arm_name] = paired_sign_flip_permutation_test(
            treatment.scores,
            base.scores,
            n_resamples=n_resamples,
            seed=seed,
        )

    holm_mcnemar = holm_bonferroni_correction(
        {name: res.p_value for name, res in mcnemar_map.items()},
        alpha=alpha,
    )
    holm_perm = holm_bonferroni_correction(
        {name: res.p_value for name, res in perm_map.items()},
        alpha=alpha,
    )

    all_arms = [treatment, *baselines]
    arm_trunc_rates = {arm.arm_name: arm.truncation_rate for arm in all_arms}
    computed_overall_trunc = (
        overall_trunc_rate
        if overall_trunc_rate is not None
        else sum(arm.truncation_rate for arm in all_arms) / len(all_arms)
    )
    total_budget_violations = sum(arm.budget_violations for arm in all_arms)
    total_eval_leaks = sum(arm.eval_leak_count for arm in all_arms)

    op_gates = evaluate_operational_gates(
        overall_trunc_rate=computed_overall_trunc,
        arm_trunc_rates=arm_trunc_rates,
        peak_vram_mib=peak_vram_mib,
        budget_violations=total_budget_violations,
        eval_leak_count=total_eval_leaks,
    )

    prereg_ver: Optional[PreregManifestVerification] = None
    if prereg_manifest_path is not None:
        prereg_ver = load_and_verify_prereg_manifest(
            prereg_manifest_path,
            expected_sha256=expected_manifest_sha256,
            base_dir=manifest_base_dir,
        )

    prereg_ok = True if prereg_ver is None else prereg_ver.ok
    validity_gates_passed = op_gates.passed and prereg_ok
    mcnemar_superior = all(
        mcnemar_map[name].rate_a > mcnemar_map[name].rate_b
        and holm_mcnemar.results[name].rejected
        for name in mcnemar_map
    )
    permutation_superior = all(
        perm_map[name].observed_mean_diff > 0.0
        and holm_perm.results[name].rejected
        for name in perm_map
    )
    statistical_superiority_passed = mcnemar_superior and permutation_superior
    overall_passed = validity_gates_passed and statistical_superiority_passed

    return UnifiedEvalReport(
        treatment_arm=treatment.arm_name,
        mcnemar_by_baseline=mcnemar_map,
        permutation_by_baseline=perm_map,
        holm_mcnemar=holm_mcnemar,
        holm_permutation=holm_perm,
        operational_gates=op_gates,
        prereg_verification=prereg_ver,
        validity_gates_passed=validity_gates_passed,
        statistical_superiority_passed=statistical_superiority_passed,
        overall_passed=overall_passed,
    )
