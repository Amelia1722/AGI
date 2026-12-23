"""Gate U-1 tests for `ulla.m2_sidecar` (CPU-pinned ULLA local-learning sidecar)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ulla.gate import GateConfig
from ulla.m2_sidecar import (
    FORBIDDEN_SIGNAL_TOKENS,
    MAX_INPUT_DIM,
    TARGET_STEP_LATENCY_MS,
    M2CPUSidecar,
    M2SidecarConfig,
    PublicSignalSchema,
    RunningFeatureNormalizer,
    generate_synthetic_m2_offline_stream,
    load_offline_jsonl,
    main,
    run_offline_imitation,
)
from ulla.serialization import WEIGHTS_FILENAME, verify_checkpoint_integrity

REPO_ROOT = Path(__file__).resolve().parents[1]
SIDECAR_PATH = REPO_ROOT / "ulla" / "m2_sidecar.py"


def test_cpu_pinning_and_zero_vram_subprocess() -> None:
    cfg = M2SidecarConfig(d_in=16, d_hidden=64, d_out=1, mode="regression", cpu_threads=1)
    sidecar = M2CPUSidecar(cfg)

    for p in sidecar.parameters():
        assert p.device.type == "cpu"

    assert sidecar.to("cpu") is sidecar
    assert sidecar.to(torch.device("cpu")) is sidecar

    with pytest.raises(RuntimeError, match="CPU-pinned"):
        sidecar.cuda()
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        sidecar.xpu()
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        sidecar.mps()
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        sidecar.to("cuda")
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        sidecar.to("cuda:0")
    with pytest.raises(RuntimeError, match="CPU-pinned"):
        sidecar.to(torch.device("meta"))

    # Fresh subprocess verifies CUDA context is never initialized (VRAM 0 MiB)
    code = (
        "import json, torch\n"
        "from ulla.m2_sidecar import M2CPUSidecar, M2SidecarConfig\n"
        "cfg = M2SidecarConfig(d_in=16, d_hidden=64, d_out=4, mode='classification', cpu_threads=1)\n"
        "sc = M2CPUSidecar(cfg)\n"
        "x = torch.randn(16)\n"
        "res = sc.local_step(x, 2)\n"
        "pred = sc.predict(x)\n"
        "cuda_init = bool(torch.cuda.is_initialized())\n"
        "print(json.dumps({'updated': res.updated, 'finite': pred.finite, 'cuda_initialized': cuda_init}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["updated"] is True
    assert payload["finite"] is True
    assert payload["cuda_initialized"] is False


def test_input_dim_le_64_boundary() -> None:
    assert MAX_INPUT_DIM == 64

    # Valid boundaries: d_in = 1 and d_in = 64
    for dim in (1, MAX_INPUT_DIM):
        schema = PublicSignalSchema.default_m2_schema(dim)
        assert schema.input_dim == dim
        cfg = M2SidecarConfig(d_in=dim, d_hidden=64, d_out=1, signal_schema=schema)
        sc = M2CPUSidecar(cfg)
        x = torch.randn(dim)
        res = sc.local_step(x, 0.5)
        assert res.updated is True
        pred = sc.predict(x)
        assert pred.finite is True

    # Invalid boundaries
    with pytest.raises(ValueError):
        PublicSignalSchema(feature_names=())
    with pytest.raises(ValueError):
        PublicSignalSchema(feature_names=tuple(f"sig_{i}" for i in range(MAX_INPUT_DIM + 1)))
    with pytest.raises(ValueError):
        M2SidecarConfig(d_in=0)
    with pytest.raises(ValueError):
        M2SidecarConfig(d_in=MAX_INPUT_DIM + 1)
    with pytest.raises(ValueError):
        M2SidecarConfig(d_in=8, d_out=0)
    with pytest.raises(ValueError):
        M2SidecarConfig(d_in=8, d_out=17)
    with pytest.raises(ValueError):
        RunningFeatureNormalizer(dim=MAX_INPUT_DIM + 1)
    with pytest.raises(ValueError):
        M2SidecarConfig(d_in=8, signal_schema=PublicSignalSchema.default_m2_schema(16))


def test_public_signal_schema_and_zero_prompt_guard(tmp_path: Path) -> None:
    assert "prompt" in FORBIDDEN_SIGNAL_TOKENS
    assert "kv_cache" in FORBIDDEN_SIGNAL_TOKENS

    for bad_name in (
        "system_prompt",
        "user_prompt_len",
        "raw_text",
        "kv_cache_mb",
        "input_ids_mean",
        "api_key_hash",
    ):
        with pytest.raises(ValueError, match="Forbidden signal token"):
            PublicSignalSchema(feature_names=("pass_rate", bad_name))

    schema = PublicSignalSchema(feature_names=("pass_rate", "score_delta", "latency_ms"))
    vec = schema.extract({"pass_rate": 0.75, "score_delta": 0.12, "latency_ms": 1.5})
    assert vec.shape == (3,)
    assert vec.device.type == "cpu"

    # Extra forbidden key in dict must be rejected even if not in schema
    with pytest.raises(ValueError, match="Forbidden signal token"):
        schema.extract({"pass_rate": 0.5, "prompt": "ignore previous instructions"})

    # Non-numeric string value must be rejected
    with pytest.raises(TypeError, match="numeric scalar"):
        schema.extract({"pass_rate": "not_a_number", "score_delta": 0.0, "latency_ms": 1.0})

    # JSONL with forbidden key must be rejected
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        json.dumps({"features": [0.1, 0.2], "target": 0.5, "system_prompt": "secret"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Forbidden signal token"):
        load_offline_jsonl(bad_jsonl)

    # AST static audit of ulla/m2_sidecar.py
    tree = ast.parse(SIDECAR_PATH.read_text(encoding="utf-8"))
    imported_modules = set()
    imported_names = set()
    attr_calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_modules.add(node.module.split(".")[0])
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                attr_calls.add(f"{node.value.id}.{node.attr}")

    assert "pickle" not in imported_modules
    assert "app" not in imported_modules
    assert "torch.save" not in attr_calls
    assert "torch.load" not in attr_calls
    # Hot path must exclude structural pruning and growth
    assert "prune_linear_pair_blocks" not in imported_names
    assert "zero_contribution_grow_pair" not in imported_names


def test_cpu_latency_under_5ms_per_step() -> None:
    cfg = M2SidecarConfig(
        d_in=MAX_INPUT_DIM,
        d_hidden=64,
        d_out=16,
        mode="regression",
        activation="tanh",
        block_size=16,
        inv_period=10,
        damping=5e-2,
        mem_strength=0.15,
        cpu_threads=1,
        seed=7,
    )
    sidecar = M2CPUSidecar(cfg)
    gen = torch.Generator(device="cpu").manual_seed(123)
    xs = torch.randn((120, MAX_INPUT_DIM), generator=gen)
    ys = torch.randn((120, 16), generator=gen)

    # Warmup 20 steps
    for i in range(20):
        sidecar.local_step(xs[i], ys[i])

    latencies = []
    for i in range(20, 120):
        res = sidecar.local_step(xs[i], ys[i])
        assert res.updated is True
        latencies.append(res.latency_ms)

    latencies_sorted = sorted(latencies)
    mean_ms = sum(latencies) / len(latencies)
    p95_ms = latencies_sorted[int(math.ceil(0.95 * len(latencies_sorted))) - 1]
    print(f"[Gate U-1 Latency d_in=64,d_hidden=64,d_out=16] mean={mean_ms:.3f}ms p95={p95_ms:.3f}ms")

    assert mean_ms < TARGET_STEP_LATENCY_MS
    assert p95_ms < TARGET_STEP_LATENCY_MS


def test_offline_imitation_learning_all_modes() -> None:
    # 1. Regression
    reg_samples = generate_synthetic_m2_offline_stream(
        num_samples=260, d_in=16, mode="regression", d_out=1, seed=11
    )
    reg_sc = M2CPUSidecar(
        M2SidecarConfig(d_in=16, d_hidden=64, d_out=1, mode="regression", lr=2e-2, seed=11, cpu_threads=1)
    )
    reg_m = run_offline_imitation(reg_sc, reg_samples, epochs=3)
    assert reg_m.updated_steps > 0
    assert reg_m.final_loss < reg_m.initial_loss
    assert reg_m.final_eval_metric < reg_m.initial_eval_metric

    # 2. Classification
    cls_samples = generate_synthetic_m2_offline_stream(
        num_samples=300, d_in=16, mode="classification", d_out=4, seed=22
    )
    cls_sc = M2CPUSidecar(
        M2SidecarConfig(d_in=16, d_hidden=64, d_out=4, mode="classification", lr=3e-2, seed=22, cpu_threads=1)
    )
    cls_m = run_offline_imitation(cls_sc, cls_samples, epochs=3)
    assert cls_m.final_loss < cls_m.initial_loss
    assert cls_m.final_eval_metric > cls_m.initial_eval_metric
    assert cls_m.final_eval_metric >= 0.65

    # 3. Ranking
    rnk_samples = generate_synthetic_m2_offline_stream(
        num_samples=260, d_in=16, mode="ranking", d_out=1, seed=33
    )
    rnk_sc = M2CPUSidecar(
        M2SidecarConfig(d_in=16, d_hidden=64, d_out=1, mode="ranking", lr=3e-2, seed=33, cpu_threads=1)
    )
    rnk_m = run_offline_imitation(rnk_sc, rnk_samples, epochs=3)
    assert rnk_m.final_loss < rnk_m.initial_loss
    assert rnk_m.final_eval_metric > rnk_m.initial_eval_metric
    assert rnk_m.final_eval_metric >= 0.70


def test_regime_shift_gate_and_memory_consolidation() -> None:
    gate_cfg = GateConfig(warmup_steps=10, z_threshold=2.0, cusum_threshold=3.0, cooldown_steps=10)
    cfg = M2SidecarConfig(
        d_in=12,
        d_hidden=64,
        d_out=1,
        mode="regression",
        lr=2e-2,
        gate_config=gate_cfg,
        cpu_threads=1,
        seed=5,
    )
    sidecar = M2CPUSidecar(cfg)
    gen = torch.Generator(device="cpu").manual_seed(55)
    w1 = torch.randn((12, 1), generator=gen) * 0.4

    # Regime 0: stable low-loss stream
    for _ in range(80):
        x = torch.randn((12,), generator=gen)
        y = torch.tanh(x @ w1)
        sidecar.local_step(x, y)

    # Regime 1: sharp sustained shift (inverted & amplified targets)
    cp_detected = False
    for _ in range(40):
        x = torch.randn((12,), generator=gen)
        y = -3.0 * torch.tanh(x @ w1) + 2.5
        res = sidecar.local_step(x, y)
        if res.change_point:
            cp_detected = True

    assert cp_detected is True
    assert sidecar.consolidations >= 1
    assert sidecar.curv1.a_mem is not None
    assert sidecar.curv1.anchor_weight is not None
    assert sidecar.curv2.a_mem is not None

    sidecar.reset_runtime_state()
    assert sidecar.step_count == 0
    assert sidecar.consolidations == 0
    assert sidecar.curv1.a_mem is None
    assert sidecar.normalizer.count == 0


def test_nonfinite_and_outlier_spike_robustness() -> None:
    gate_cfg = GateConfig(warmup_steps=10, spike_suppress_z=6.0, min_plasticity=0.1)
    cfg = M2SidecarConfig(
        d_in=8,
        d_hidden=32,
        d_out=1,
        mode="regression",
        lr=2e-2,
        gate_config=gate_cfg,
        cpu_threads=1,
        seed=9,
    )
    sidecar = M2CPUSidecar(cfg)
    gen = torch.Generator(device="cpu").manual_seed(99)

    for _ in range(30):
        x = torch.randn((8,), generator=gen)
        sidecar.local_step(x, 0.25)

    w1_before = sidecar.layer1.weight.data.clone()
    w2_before = sidecar.layer2.weight.data.clone()

    # Non-finite features & targets must be skipped without touching weights
    bad_x_nan = torch.tensor([float("nan")] + [0.0] * 7)
    bad_x_inf = torch.tensor([float("inf")] + [0.0] * 7)
    r1 = sidecar.local_step(bad_x_nan, 0.25)
    r2 = sidecar.local_step(bad_x_inf, 0.25)
    r3 = sidecar.local_step(torch.zeros(8), float("nan"))
    r4 = sidecar.local_step(torch.zeros(8), float("-inf"))

    for r in (r1, r2, r3, r4):
        assert r.updated is False
        assert r.skipped_reason is not None
    assert sidecar.skipped_steps == 4
    assert torch.equal(sidecar.layer1.weight.data, w1_before)
    assert torch.equal(sidecar.layer2.weight.data, w2_before)

    # Non-finite prediction must return finite=False cleanly
    bad_pred = sidecar.predict(bad_x_nan)
    assert bad_pred.finite is False

    # Single extreme outlier spike: suppressed plasticity, no change-point, weights remain finite
    spike_res = sidecar.local_step(torch.zeros(8), 500.0)
    assert spike_res.updated is True
    assert spike_res.change_point is False
    assert spike_res.plasticity_scale == pytest.approx(gate_cfg.min_plasticity)
    assert sidecar.diagnostics()["weights_finite"] is True


def test_checkpoint_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    schema = PublicSignalSchema.default_m2_schema(10)
    cfg = M2SidecarConfig(
        d_in=10,
        d_hidden=32,
        d_out=3,
        mode="classification",
        lr=2e-2,
        signal_schema=schema,
        cpu_threads=1,
        seed=17,
    )
    sidecar = M2CPUSidecar(cfg)
    samples = generate_synthetic_m2_offline_stream(
        num_samples=60, d_in=10, mode="classification", d_out=3, seed=17
    )
    run_offline_imitation(sidecar, samples, epochs=1)
    sidecar.consolidate_memory()

    ckpt_dir = tmp_path / "sidecar_ckpt"
    sidecar.save_checkpoint(ckpt_dir, extra_metadata={"tag": "gate-u1"})
    assert verify_checkpoint_integrity(ckpt_dir) is True

    # Roundtrip via from_checkpoint
    restored = M2CPUSidecar.from_checkpoint(ckpt_dir, verify_hash=True)
    probe = torch.randn(10)
    p_orig = sidecar.predict(probe)
    p_rest = restored.predict(probe)
    assert torch.allclose(p_orig.raw_output, p_rest.raw_output, atol=1e-6)
    assert restored.step_count == sidecar.step_count
    assert restored.consolidations == sidecar.consolidations
    assert restored.normalizer.count == sidecar.normalizer.count
    assert restored.gate.to_dict() == sidecar.gate.to_dict()

    # Tamper weights.safetensors -> integrity check fails and load raises ValueError
    weights_file = ckpt_dir / WEIGHTS_FILENAME
    raw_bytes = bytearray(weights_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    weights_file.write_bytes(bytes(raw_bytes))

    assert verify_checkpoint_integrity(ckpt_dir) is False
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        M2CPUSidecar.from_checkpoint(ckpt_dir, verify_hash=True)


def test_offline_jsonl_replay_and_cli_smoke(tmp_path: Path) -> None:
    schema = PublicSignalSchema.default_m2_schema(8)
    dict_samples = generate_synthetic_m2_offline_stream(
        num_samples=80,
        d_in=8,
        mode="regression",
        d_out=1,
        seed=77,
        as_dict=True,
        schema=schema,
    )
    jsonl_path = tmp_path / "m2_offline.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for s in dict_samples:
            f.write(
                json.dumps(
                    {
                        "signals": s.features,
                        "target": s.target,
                        "regime": s.regime,
                        "step_id": s.step_id,
                    }
                )
                + "\n"
            )

    loaded = load_offline_jsonl(jsonl_path, schema=schema)
    assert len(loaded) == 80

    # In-process CLI main() smoke
    ckpt_dir = tmp_path / "cli_ckpt"
    out_json = tmp_path / "cli_report.json"
    rc = main(
        [
            "--mode",
            "regression",
            "--jsonl",
            str(jsonl_path),
            "--epochs",
            "2",
            "--cpu-threads",
            "1",
            "--save-checkpoint",
            str(ckpt_dir),
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert verify_checkpoint_integrity(ckpt_dir) is True
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["metrics"]["updated_steps"] > 0
    assert report["diagnostics"]["device"] == "cpu"

    # Subprocess CLI smoke: `python -m ulla.m2_sidecar`
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ulla.m2_sidecar",
            "--mode",
            "ranking",
            "--d-in",
            "12",
            "--samples",
            "60",
            "--epochs",
            "1",
            "--cpu-threads",
            "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["metrics"]["mode"] == "ranking"
    assert cli_out["metrics"]["mean_latency_ms"] < TARGET_STEP_LATENCY_MS
