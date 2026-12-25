"""Unit and integration tests for Gate U-2 independent paired A/B evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ulla.m2_sidecar import MAX_INPUT_DIM, TARGET_STEP_LATENCY_MS
from ulla.run_gate_u2_ab import (
    DEFAULT_OUT_DIR,
    DEFAULT_SEEDS,
    PRIOR_GATE_SEEDS,
    SCHEMA_VERSION,
    GateU2Config,
    NonLearningBaseline,
    aggregate_gate_u2_results,
    main,
    run_gate_u2_ab,
    run_single_seed_ab,
)


def _assert_finite_tree(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float detected: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite_tree(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_finite_tree(item)


class TestGateU2IsolationAndGuards:
    def test_default_seeds_and_out_dir_isolated(self) -> None:
        cfg = GateU2Config()
        assert cfg.seeds == (142, 143, 144)
        assert cfg.seeds == DEFAULT_SEEDS
        assert set(cfg.seeds).isdisjoint(PRIOR_GATE_SEEDS)
        assert cfg.out_dir == DEFAULT_OUT_DIR
        assert "ulla_gate_u2" in cfg.out_dir.as_posix()
        assert "sandbox_outputs" in cfg.out_dir.as_posix()

    @pytest.mark.parametrize("bad_seeds", [(42, 143, 144), (142, 43, 144), (44,)])
    def test_rejects_overlap_with_prior_gate_seeds(self, bad_seeds: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="overlap with prior Gate U-0/U-1 seeds"):
            GateU2Config(seeds=bad_seeds)

    def test_rejects_duplicate_and_empty_seeds(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            GateU2Config(seeds=())
        with pytest.raises(ValueError, match="unique"):
            GateU2Config(seeds=(142, 142, 143))

    def test_rejects_input_dim_above_64(self) -> None:
        with pytest.raises(ValueError, match="d_in"):
            GateU2Config(d_in=MAX_INPUT_DIM + 1)
        cfg = GateU2Config(d_in=MAX_INPUT_DIM)
        assert cfg.d_in == MAX_INPUT_DIM

    def test_rejects_invalid_config_values(self) -> None:
        with pytest.raises(ValueError, match="Unsupported mode"):
            GateU2Config(mode="invalid")
        with pytest.raises(ValueError, match="d_out >= 2"):
            GateU2Config(mode="classification", d_out=1)
        with pytest.raises(ValueError, match="non_regression_margin"):
            GateU2Config(non_regression_margin=-0.01)


class TestGateU2ExecutionAndSchema:
    def test_single_seed_classification_cpu_latency_and_improvement(self) -> None:
        cfg = GateU2Config(
            seeds=(142,),
            mode="classification",
            d_in=16,
            d_hidden=64,
            num_samples=240,
            epochs=3,
            eval_split=0.25,
            cpu_threads=1,
        )
        res = run_single_seed_ab(cfg, 142)

        assert res["schema_version"] == SCHEMA_VERSION
        assert res["seed"] == 142
        assert res["mode"] == "classification"
        assert res["metric_name"] == "accuracy"
        assert res["d_in"] <= MAX_INPUT_DIM
        assert res["vram_mib"] == 0.0
        assert res["cuda_initialized"] is False
        assert res["device"] == "cpu"
        assert res["nan_inf_count"] == 0
        assert res["nan_inf_zero"] is True
        assert res["zero_prompt_intervention"] is True
        assert res["public_signals_only"] is True
        assert isinstance(res["schema_name"], str) and res["schema_name"]

        assert res["ulla"]["mean_ms"] < TARGET_STEP_LATENCY_MS
        assert res["ulla"]["p95_ms"] < TARGET_STEP_LATENCY_MS
        assert res["delta"] == pytest.approx(res["ulla"]["score"] - res["baseline"]["score"])
        assert res["checks"]["cpu_only"] is True
        assert res["checks"]["input_dim_le_64"] is True
        assert res["checks"]["latency_under_5ms"] is True
        assert res["checks"]["nan_inf_zero"] is True
        assert res["checks"]["non_regression"] is True
        assert res["checks"]["improved"] is True
        _assert_finite_tree(res)

    @pytest.mark.parametrize("mode", ["regression", "ranking"])
    def test_single_seed_other_modes_non_regression(self, mode: str) -> None:
        cfg = GateU2Config(
            seeds=(143,),
            mode=mode,
            d_in=12,
            d_hidden=32,
            num_samples=160,
            epochs=2,
            eval_split=0.25,
            cpu_threads=1,
        )
        res = run_single_seed_ab(cfg, 143)
        assert res["vram_mib"] == 0.0
        assert res["cuda_initialized"] is False
        assert res["nan_inf_zero"] is True
        assert res["zero_prompt_intervention"] is True
        assert res["public_signals_only"] is True
        assert res["checks"]["latency_under_5ms"] is True
        assert res["checks"]["non_regression"] is True
        _assert_finite_tree(res)

    def test_multi_seed_runner_writes_valid_json_schema(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "ulla_gate_u2_test"
        cfg = GateU2Config(
            seeds=(142, 143, 144),
            out_dir=out_dir,
            mode="classification",
            d_in=16,
            d_hidden=64,
            num_samples=160,
            epochs=2,
            eval_split=0.25,
            cpu_threads=1,
        )
        summary = run_gate_u2_ab(cfg)

        summary_path = out_dir / "summary.json"
        assert summary_path.is_file()
        loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert loaded_summary == summary
        _assert_finite_tree(loaded_summary)

        required_top = {
            "schema_version",
            "gate",
            "config",
            "metric_name",
            "higher_is_better",
            "num_seeds",
            "seeds",
            "aggregate",
            "checks",
            "gate_u2_pass",
            "per_seed",
        }
        assert required_top.issubset(loaded_summary.keys())
        assert loaded_summary["gate"] == "U-2"
        assert loaded_summary["num_seeds"] == 3
        assert loaded_summary["seeds"] == [142, 143, 144]
        assert loaded_summary["gate_u2_pass"] is True

        agg = loaded_summary["aggregate"]
        required_agg = {
            "mean_baseline",
            "mean_ulla",
            "mean_delta",
            "std_delta",
            "se_delta",
            "t_stat",
            "ci95_low",
            "ci95_high",
            "significant_improvement",
            "mean_latency_ms",
            "max_mean_latency_ms",
            "max_p95_latency_ms",
            "vram_mib",
            "cuda_initialized",
            "total_nan_inf",
            "nan_inf_zero",
        }
        assert required_agg.issubset(agg.keys())
        assert agg["vram_mib"] == 0.0
        assert agg["cuda_initialized"] is False
        assert agg["nan_inf_zero"] is True
        assert agg["total_nan_inf"] == 0
        assert agg["max_mean_latency_ms"] < TARGET_STEP_LATENCY_MS
        assert agg["max_p95_latency_ms"] < TARGET_STEP_LATENCY_MS
        assert agg["mean_delta"] == pytest.approx(agg["mean_ulla"] - agg["mean_baseline"])
        assert loaded_summary["checks"]["cpu_only"] is True
        assert loaded_summary["checks"]["zero_prompt_intervention"] is True
        assert loaded_summary["checks"]["public_signals_only"] is True
        assert loaded_summary["checks"]["seed_isolation"] is True
        assert loaded_summary["checks"]["non_regression"] is True

        for seed in (142, 143, 144):
            seed_path = out_dir / f"seed_{seed}.json"
            assert seed_path.is_file()
            seed_data = json.loads(seed_path.read_text(encoding="utf-8"))
            _assert_finite_tree(seed_data)
            assert {
                "schema_version",
                "seed",
                "mode",
                "metric_name",
                "baseline",
                "ulla",
                "delta",
                "vram_mib",
                "cuda_initialized",
                "device",
                "nan_inf_count",
                "nan_inf_zero",
                "zero_prompt_intervention",
                "public_signals_only",
                "checks",
            }.issubset(seed_data.keys())
            assert seed_data["seed"] == seed
            assert seed_data["vram_mib"] == 0.0
            assert seed_data["nan_inf_zero"] is True

    def test_cli_main_entrypoint(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out_dir = tmp_path / "cli_out"
        rc = main(
            [
                "--seeds",
                "142",
                "143",
                "--out-dir",
                str(out_dir),
                "--samples",
                "120",
                "--epochs",
                "2",
                "--d-in",
                "8",
                "--d-hidden",
                "32",
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["gate_u2_pass"] is True
        assert (out_dir / "summary.json").is_file()
        assert (out_dir / "seed_142.json").is_file()
        assert (out_dir / "seed_143.json").is_file()


class TestGateU2AggregationAndBaseline:
    def test_aggregate_detects_regression_failure(self) -> None:
        cfg = GateU2Config(seeds=(142, 143), non_regression_margin=0.01)
        fake_results = [
            {
                "metric_name": "accuracy",
                "seed": 142,
                "baseline": {"score": 0.60},
                "ulla": {"score": 0.50, "mean_ms": 0.5, "p95_ms": 1.0},
                "delta": -0.10,
                "vram_mib": 0.0,
                "cuda_initialized": False,
                "nan_inf_count": 0,
                "nan_inf_zero": True,
                "checks": {"non_regression": False},
            },
            {
                "metric_name": "accuracy",
                "seed": 143,
                "baseline": {"score": 0.60},
                "ulla": {"score": 0.62, "mean_ms": 0.5, "p95_ms": 1.0},
                "delta": 0.02,
                "vram_mib": 0.0,
                "cuda_initialized": False,
                "nan_inf_count": 0,
                "nan_inf_zero": True,
                "checks": {"non_regression": True},
            },
        ]
        summary = aggregate_gate_u2_results(cfg, fake_results)
        assert summary["checks"]["non_regression"] is False
        assert summary["gate_u2_pass"] is False

    def test_baseline_empty_eval_is_safe(self) -> None:
        baseline = NonLearningBaseline(mode="classification", d_out=4, window=8)
        res = baseline.evaluate([])
        assert res["score"] == 0.0
        assert res["nan_inf_count"] == 0
