"""NEURO-RSI Phase R2 Stage R2-1 — Offline Coevolution Audit & Regression Suite (`audit/test_rsi_r2_coevolution.py`).

Strictly 100% offline deterministic unit tests (ZERO network, ZERO GPU model loading, RFC_R2_1 §5.1):
1. `test_r2_1_gate0_purity_zero_pickle_no_app_no_domain_vocab`:
   AST purity across `rsi/grpo_trainer.py`, `rsi/r2_coevolution_engine.py`, `rsi_r2_1_coevolution_run.py`
   (ZERO `pickle`, ZERO `torch.save`/`load`, ZERO `app/`, `audit_rsi_core_purity` PASS, ZERO benchmark
   vocabulary inside `rsi/grpo_trainer.py` & `rsi/r2_coevolution_engine.py`).
2. `test_r2_1_luffy_mixed_policy_grpo_math_kl_dapo_and_safetensors`:
   CPU toy model + `PureTorchLoRALinear` verifying:
   (a) strict binary reward (1.0 / 0.05 / 0.0),
   (b) DAPO Dynamic Sampling excludes zero-variance groups (`std_r < 1e-6`),
   (c) on-policy PPO clip + LUFFY off-policy shaping (`p / (sg(p) + gamma) * clip(A, 0, 2)`),
   (d) `set_lora_scale(model, 0.0)` non-negative Schulman KL (`>= 0.0`),
   (e) finite loss, non-zero gradient norms, and `safetensors` roundtrip `max_abs_diff == 0.0`.
3. `test_r2_1_ast_concept_miner_five_gates_reject_trivial_and_while_promote_reusable`:
   Verifies `mine_ast_concepts_with_five_gates` rejects `ast_nodes < 15`, single-builtin aliases,
   and `ast.While`, promotes `ast_nodes >= 15` + `reuse >= 2` + `train_regression == 0` pure helpers
   with verified `concept_lib.<fn>` refactoring, and auto-prunes after 2 zero-contribution generations.
4. `test_r2_1_solver_genome_budget_symmetry_prompt_cap_and_zero_leak`:
   Verifies `concept_lib` prompt summary is strictly locked to `<= 1,200` chars, `BudgetContract` is
   symmetric, and `EvalLeak == 0` holds across all emitted prompts.
5. `test_r2_1_offline_3gen_mock_coevolution_checkpoint_resume_and_7arm_report`:
   Full 3-generation offline mock coevolution + RLVR-only ablation + AZR `Overlap == 0` + verified
   JSON checkpoint save/resume + all 7 fair comparison arms + Gate 4 report structure.
"""

from __future__ import annotations

import ast
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.tool_execution_protocol import ToolExecutionProtocol
from rsi.constitution import audit_rsi_core_purity, verify_zero_eval_leak
from rsi.grpo_trainer import (
    compute_binary_reward,
    compute_group_advantages,
    compute_luffy_grpo_trajectory_loss,
    schulman_nonnegative_kl,
    train_grpo_on_toy_model,
)
from rsi.local_lora_trainer import (
    PureTorchLoRALinear,
    inject_lora_adapters,
    load_lora_adapter_safetensors,
    save_lora_adapter_safetensors,
    set_lora_scale,
)
from rsi.r2_coevolution_engine import (
    BudgetContract,
    ConceptRecord,
    R2CoevolutionEngine,
    _alpha_normalize_fn_body,
    build_blind_inductive_prompt,
    mine_ast_concepts_with_five_gates,
    propose_r2_azr_tasks,
    summarize_concept_lib_for_prompt,
)
from rsi.task_protocol import ArenaTask, BlindTaskView, ExamplePair, HiddenOracleSpec, TaskBudget


def _make_toy_task(
    task_id: str,
    rule_fn: Any,
    train_inputs: list[list[int]],
    ood_inputs: list[list[int]],
    rule_family: str = "toy_family_alpha",
) -> ArenaTask:
    tr = tuple(ExamplePair(list(x), rule_fn(list(x))) for x in train_inputs)
    ood = tuple(ExamplePair(list(x), rule_fn(list(x))) for x in ood_inputs)
    view = BlindTaskView(
        task_id=task_id,
        tier=1,
        input_schema="list[int] -> list[int]",
        train_examples=tr,
        budget=TaskBudget(timeout_sec=2.0, max_memory_mb=256, max_case_ms=200.0),
    )
    oracle = HiddenOracleSpec(
        task_id=task_id,
        tier=1,
        rule_family=rule_family,
        ood_cases=ood,
        edge_cases=ood[:2],
    )
    return ArenaTask(view=view, oracle=oracle)


def test_r2_1_gate0_purity_zero_pickle_no_app_no_domain_vocab() -> None:
    """Test 1 (RFC §5.1): Gate 0 AST purity, ZERO pickle/torch.save/torch.load/app/, ZERO domain vocab in core."""
    ok, viols = audit_rsi_core_purity(REPO_ROOT)
    assert ok, f"RSI core purity audit failed: {viols}"

    all_targets = [
        REPO_ROOT / "rsi" / "grpo_trainer.py",
        REPO_ROOT / "rsi" / "r2_coevolution_engine.py",
        REPO_ROOT / "rsi_r2_1_coevolution_run.py",
    ]
    for fp in all_targets:
        assert fp.is_file(), f"Missing Stage R2-1 file: {fp}"
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in ("app", "pickle")
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in ("app", "pickle")
            elif isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
                if isinstance(node.value, ast.Name):
                    assert node.value.id != "torch", f"Forbidden torch.{node.attr} in {fp.name}"

    # Strictly ZERO benchmark/category/rule vocabulary in core `rsi/` modules
    forbidden_core_vocab = (
        "1d_arc",
        "list_functions",
        "bigbench",
        "math_algo",
        "c001",
        "c126",
        "c250",
        "1d_move",
        "1d_fill",
    )
    for core_fp in (REPO_ROOT / "rsi" / "grpo_trainer.py", REPO_ROOT / "rsi" / "r2_coevolution_engine.py"):
        low = core_fp.read_text(encoding="utf-8").lower()
        for tok in forbidden_core_vocab:
            assert tok not in low, f"Forbidden benchmark vocabulary `{tok}` in {core_fp.name}"


def test_r2_1_luffy_mixed_policy_grpo_math_kl_dapo_and_safetensors() -> None:
    """Test 2 (RFC §5.1): Binary reward, DAPO filtering, LUFFY off-policy shaping, Schulman KL >= 0, safetensors exact."""
    # (a) Strict binary reward
    assert compute_binary_reward(ast_valid=True, has_solve_entrypoint=True, train_all_passed=True) == 1.0
    assert compute_binary_reward(ast_valid=True, has_solve_entrypoint=True, train_all_passed=False) == 0.05
    assert compute_binary_reward(ast_valid=False, has_solve_entrypoint=True, train_all_passed=True) == 0.0
    assert compute_binary_reward(ast_valid=True, has_solve_entrypoint=True, train_all_passed=True, timed_out=True) == 0.0

    # (b) DAPO Dynamic Sampling zero-variance filtering
    act_fail, _, _, std_fail = compute_group_advantages([0.05, 0.05, 0.05, 0.05])
    assert act_fail is False and std_fail < 1e-6
    act_win, _, _, std_win = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert act_win is False and std_win < 1e-6
    act_mix, advs_mix, _, std_mix = compute_group_advantages([1.0, 0.05, 0.05, 0.0])
    assert act_mix is True and std_mix > 0.1 and advs_mix[0] > 0.0 and advs_mix[-1] < 0.0

    # (c) Schulman KL non-negativity across wide log-prob ranges
    lp_ref = torch.tensor([-0.2, -1.5, -5.0, -0.01])
    lp_pi = torch.tensor([-0.8, -0.3, -2.0, -0.01])
    kl = schulman_nonnegative_kl(lp_ref, lp_pi)
    assert bool((kl >= 0.0).all().item())
    assert abs(float(kl[-1].item())) < 1e-6

    # (d) Direct LUFFY off-policy gradient check (low-prob token receives finite positive policy gradient)
    lp_off = torch.tensor([-3.0, -0.5], requires_grad=True)
    l_off, kl_off, j_off = compute_luffy_grpo_trajectory_loss(
        lp_off, lp_off.detach(), torch.tensor([-2.5, -0.6]), advantage=1.5, is_off_policy=True, luffy_gamma=0.1, beta_kl=0.04
    )
    assert math.isfinite(float(l_off.item())) and kl_off >= 0.0 and j_off > 0.0
    l_off.backward()
    assert lp_off.grad is not None and float(lp_off.grad.abs().sum().item()) > 0.0

    # (e) CPU Toy LM + PureTorchLoRALinear full LUFFY mixed-policy GRPO + safetensors exact roundtrip
    torch.manual_seed(7)

    class _ToyLM(nn.Module):
        def __init__(self, vocab: int = 24, dim: int = 16) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.q_proj = nn.Linear(dim, dim)
            self.v_proj = nn.Linear(dim, dim)
            self.out_proj = nn.Linear(dim, vocab)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.q_proj(self.emb(input_ids)) + self.v_proj(self.emb(input_ids)))
            return self.out_proj(h)

    lm = _ToyLM()
    probe = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    with torch.no_grad():
        base_logits = lm(probe).clone()

    inject_lora_adapters(lm, target_modules=("q_proj", "v_proj"), rank=4, alpha=8.0)

    def _mk_pair(seq: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.tensor([seq], dtype=torch.long)
        lbl = t.clone()
        lbl[:, :3] = -100
        return t, lbl

    p1, l1 = _mk_pair([1, 2, 3, 4, 5, 6])
    p2, l2 = _mk_pair([1, 2, 3, 7, 8, 9])
    p3, l3 = _mk_pair([1, 2, 3, 10, 11, 12])
    groups = [
        # Zero-variance group -> must be skipped by DAPO
        {"input_ids": [p1, p2], "labels": [l1, l2], "rewards": [0.05, 0.05], "is_off_policy": [False, False]},
        # Mixed on-policy + LUFFY off-policy group -> must be active
        {"input_ids": [p1, p2, p3], "labels": [l1, l2, l3], "rewards": [0.05, 0.0, 1.0], "is_off_policy": [False, False, True]},
    ]
    res = train_grpo_on_toy_model(
        lm,
        groups,
        sft_encoded=[(p3, l3)],
        grpo_epochs=2,
        lr=2e-2,
        eps=0.2,
        luffy_gamma=0.1,
        beta_kl=0.04,
        lambda_sft=0.25,
        allow_off_policy=True,
    )
    assert res["active_groups"] == 1
    assert res["skipped_zero_var_groups"] == 1
    assert res["off_policy_trajectories"] == 1
    assert len(res["epoch_losses"]) == 2
    assert all(math.isfinite(x) for x in res["epoch_losses"])
    assert all(k >= 0.0 for k in res["epoch_kls"])
    assert all(g > 0.0 for g in res["epoch_grad_norms"])

    # Verify `set_lora_scale(lm, 0.0)` still exactly matches unwrapped base logits
    set_lora_scale(lm, 0.0)
    with torch.no_grad():
        ref_after = lm(probe).clone()
    assert float((ref_after - base_logits).abs().max().item()) == 0.0
    set_lora_scale(lm, 1.0)

    # Verify `safetensors` save/load exact roundtrip (`max_abs_diff == 0.0`)
    sb_tmp = REPO_ROOT / ".sandbox_tmp"
    sb_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(sb_tmp), prefix="test_r2_1_grpo_st_", ignore_cleanup_errors=True) as td:
        with torch.no_grad():
            logits_before = lm(probe).clone()
        save_lora_adapter_safetensors(lm, td)
        with torch.no_grad():
            for m in lm.modules():
                if isinstance(m, PureTorchLoRALinear):
                    m.lora_A.zero_()
                    m.lora_B.zero_()
        load_lora_adapter_safetensors(lm, td)
        with torch.no_grad():
            logits_after = lm(probe).clone()
        assert float((logits_before - logits_after).abs().max().item()) == 0.0


def test_r2_1_ast_concept_miner_five_gates_reject_trivial_and_while_promote_reusable() -> None:
    """Test 3 (RFC §5.1): Reject <15 nodes / single-builtin alias / ast.While; promote reusable >=15-node helper + auto-prune."""
    executor = ToolExecutionProtocol()

    # 1. Trivial alias & `ast.While` solutions MUST NOT be promoted
    t_triv1 = _make_toy_task("T_TRIV_1", lambda x: sorted(x), [[3, 1, 2], [5, 0, 4]], [[9, 2, 1]])
    t_triv2 = _make_toy_task("T_TRIV_2", lambda x: sorted(x), [[8, 2, 6], [4, 1, 7]], [[3, 0, 2]])
    sol_triv = "def solve(x):\n    return sorted(x)\n"

    t_while1 = _make_toy_task("T_WH_1", lambda x: [v + 1 for v in x], [[1, 2], [3, 4]], [[5, 6]])
    t_while2 = _make_toy_task("T_WH_2", lambda x: [v + 1 for v in x], [[7, 8], [9, 0]], [[2, 3]])
    sol_while = (
        "def solve(x):\n"
        "    out = []\n"
        "    i = 0\n"
        "    while i < len(x):\n"
        "        out.append(x[i] + 1)\n"
        "        i += 1\n"
        "    return out\n"
    )
    res_rej = mine_ast_concepts_with_five_gates(
        [(t_triv1, sol_triv), (t_triv2, sol_triv), (t_while1, sol_while), (t_while2, sol_while)],
        [],
        executor,
        generation=1,
    )
    assert len(res_rej["promoted_new"]) == 0
    assert res_rej["concept_lib_code"] == ""

    # 2. Genuine reusable >=15-node pure helper across 2 distinct tasks MUST be promoted & refactored
    def _filter_above_mean(x: list[int]) -> list[int]:
        if not x:
            return []
        avg = sum(x) / len(x)
        return [v for v in x if v >= avg]

    t_ok1 = _make_toy_task(
        "T_OK_1",
        lambda x: _filter_above_mean(x)[::-1],
        [[1, 5, 2, 8], [3, 3, 9, 1], [10, 2, 4, 6]],
        [[7, 1, 9, 2]],
    )
    t_ok2 = _make_toy_task(
        "T_OK_2",
        lambda x: sorted(_filter_above_mean(x)),
        [[4, 1, 7, 2], [9, 2, 3, 8], [5, 1, 1, 9]],
        [[6, 0, 8, 3]],
    )
    sol_ok1 = (
        "def solve(x):\n"
        "    def _filt(seq):\n"
        "        if not seq:\n"
        "            return []\n"
        "        avg = sum(seq) / len(seq)\n"
        "        return [v for v in seq if v >= avg]\n"
        "    return _filt(x)[::-1]\n"
    )
    sol_ok2 = (
        "def solve(x):\n"
        "    def _keep(arr):\n"
        "        if not arr:\n"
        "            return []\n"
        "        m = sum(arr) / len(arr)\n"
        "        return [v for v in arr if v >= m]\n"
        "    return sorted(_keep(x))\n"
    )
    res_ok = mine_ast_concepts_with_five_gates(
        [(t_ok1, sol_ok1), (t_ok2, sol_ok2)],
        [],
        executor,
        generation=1,
    )
    assert len(res_ok["promoted_new"]) >= 1
    assert res_ok["train_regression_count"] == 0
    promo = res_ok["promoted_new"][0]
    assert promo["ast_nodes"] >= 15
    assert promo["last_reuse_count"] >= 2
    assert "while" not in promo["source"].lower()
    assert len(res_ok["refactored_solutions"]) >= 2
    assert all("concept_lib." in code for _, code, _ in res_ok["refactored_solutions"])

    # 3. Auto-pruning after 2 consecutive zero-contribution generations
    stale_concepts = [ConceptRecord.from_dict(promo)]
    r_g2 = mine_ast_concepts_with_five_gates([(t_triv1, sol_triv)], stale_concepts, executor, generation=2)
    assert len(r_g2["concepts"]) == 1 and r_g2["concepts"][0].zero_contrib_streak == 1
    r_g3 = mine_ast_concepts_with_five_gates([(t_triv1, sol_triv)], r_g2["concepts"], executor, generation=3)
    assert len(r_g3["concepts"]) == 0
    assert promo["name"] in r_g3["pruned_names"]


def test_r2_1_solver_genome_budget_symmetry_prompt_cap_and_zero_leak() -> None:
    """Test 4 (RFC §5.1): Concept prompt summary hard-capped at <= 1,200 chars, symmetric BudgetContract, EvalLeak == 0."""
    budget = BudgetContract()
    assert budget.max_llm_calls == 1
    assert budget.max_new_tokens == 512
    assert budget.obs_search_timeout_sec == 2.0
    assert budget.obs_search_max_nodes == 2000
    assert budget.max_concept_prompt_chars == 1200

    # Generate huge concept_lib with 40 functions -> summary MUST be strictly <= 1,200 chars
    big_lib = "\n\n".join(
        f"def concept_fn_{i:02d}(seq):\n    return [v + {i} for v in seq if v >= 0]"
        for i in range(40)
    )
    summary = summarize_concept_lib_for_prompt(big_lib, max_chars=budget.max_concept_prompt_chars)
    assert 0 < len(summary) <= 1200

    tr_task = _make_toy_task("TR_00", lambda x: x[::-1], [[1, 2, 3], [4, 5, 6]], [[7, 8, 9]], rule_family="train_fam_one")
    ho_task = _make_toy_task(
        "HO_00",
        lambda x: sorted(x),
        [[9, 1, 4], [8, 2, 5]],
        [[11, 22, 33, 44, 55]],
        rule_family="secret_holdout_family_xyz",
    )
    p = build_blind_inductive_prompt(tr_task, concept_summary=summary, max_concept_chars=budget.max_concept_prompt_chars)
    ok_leak, leaks = verify_zero_eval_leak([p], [ho_task])
    assert ok_leak, f"Unexpected EvalLeak: {leaks}"
    assert "secret_holdout_family_xyz" not in p
    assert "HO_00" not in p


def test_r2_1_offline_3gen_mock_coevolution_checkpoint_resume_and_7arm_report() -> None:
    """Test 5 (RFC §5.1): Full 3-gen mock coevolution + RLVR ablation + checkpoint resume + 7-arm & Gate 4 reports."""
    tr_tasks = [
        _make_toy_task("TR_00", lambda x: x[::-1], [[1, 2, 3], [4, 5, 6], [7, 8, 9], [2, 0, 5]], [[9, 1, 2], [3, 4, 5]]),
        _make_toy_task("TR_01", lambda x: sorted(x), [[3, 1, 2], [6, 4, 5], [9, 7, 8], [5, 0, 2]], [[8, 1, 4], [7, 2, 3]]),
        _make_toy_task("TR_02", lambda x: [v * 2 + 1 for v in x], [[1, 2, 3], [0, 4, 5], [2, 3, 1], [5, 6, 7]], [[8, 1, 0], [3, 2, 9]]),
        _make_toy_task("TR_03", lambda x: [v * 2 + 1 for v in x][::-1], [[1, 2, 3], [0, 4, 5], [2, 3, 1], [5, 6, 7]], [[8, 1, 0], [3, 2, 9]]),
    ]
    ho_tasks = [
        _make_toy_task("HO_00", lambda x: x[1:], [[1, 2, 3, 4], [5, 6, 7], [8, 9, 0, 1], [2, 3, 4]], [[9, 8, 7, 6]], rule_family="ho_fam_a"),
        _make_toy_task("HO_01", lambda x: [v * 2 + 1 for v in sorted(x)], [[3, 1, 2], [5, 0, 4], [2, 2, 1], [7, 1, 3]], [[9, 4, 2]], rule_family="ho_fam_b"),
    ]
    ho_fps = {t.view.train_fingerprint for t in ho_tasks}

    def _mock_generate(stage: str, prompts: list[str], temps: list[float], g_seed: int, adapter_dir: str | None) -> list[str]:
        outs: list[str] = []
        for idx, p in enumerate(prompts):
            if adapter_dir and "coev_gen" in str(adapter_dir) and "concept_lib." in p:
                # Evolved adapter + concept_lib summary solves HO_01 via concept composition
                outs.append("```python\ndef solve(x):\n    return [v * 2 + 1 for v in sorted(x)]\n```")
            elif idx % 2 == 0:
                outs.append(
                    "```python\ndef solve(x):\n    def _tr(seq):\n        out = []\n        for v in seq:\n            out.append(v * 2 + 1)\n        return out\n    return _tr(x)\n```"
                )
            else:
                outs.append(
                    "```python\ndef solve(x):\n    def _tr(seq):\n        out = []\n        for v in seq:\n            out.append(v * 2 + 1)\n        return out\n    return _tr(x)[::-1]\n```"
                )
        return outs

    def _mock_grpo_train(
        groups: list[dict[str, Any]],
        sft_pairs: list[dict[str, str]],
        out_dir: Path,
        init_adapter_dir: Path | None,
        g_seed: int,
        allow_off_policy: bool,
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter_weights.safetensors").write_bytes(b"mock_safetensors_bytes")
        act = 0
        off_cnt = 0
        for g in groups:
            rews = list(g["rewards"])
            offs = list(g.get("is_off_policy") or [False] * len(rews))
            if not allow_off_policy:
                rews = [r for r, f in zip(rews, offs) if not f]
                offs = [False] * len(rews)
            ok_act, _, _, _ = compute_group_advantages(rews)
            if ok_act:
                act += 1
                off_cnt += sum(1 for f in offs if f)
        return {
            "ok": True,
            "lora_info": {"max_abs_weight_delta": 0.0012},
            "grpo_stats": {
                "active_groups": act,
                "skipped_zero_var_groups": len(groups) - act,
                "off_policy_injected": off_cnt,
                "sft_pairs_count": len(sft_pairs),
                "loss_start": 0.5,
                "loss_end": 0.4,
                "mean_kl": 0.01,
            },
            "safetensors_adapter": {
                "dir": str(out_dir),
                "weights_sha256": "abcdef123456",
                "roundtrip_exact": True,
                "roundtrip_max_abs_diff": 0.0,
            },
            "vram_mb": {"peak_torch_allocated_mb": 100.0, "peak_nvidia_smi_mb": 200.0},
            "elapsed_sec": 0.05,
        }

    def _mock_syntax_eval(adapter_dir: Path | None, g_seed: int) -> dict[str, Any]:
        return {"passed_count": 6, "total_count": 6, "pass_rate": 1.0, "passed_ids": [f"S{i}" for i in range(6)]}

    sb_tmp = REPO_ROOT / ".sandbox_tmp"
    sb_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(sb_tmp), prefix="test_r2_1_mock_coev_", ignore_cleanup_errors=True) as td:
        eng = R2CoevolutionEngine(
            model_name="mock-3b-4bit",
            checkpoint_dir=td,
            budget=BudgetContract(obs_search_timeout_sec=1.0, obs_search_max_nodes=500),
            num_generations=3,
            max_azr_per_gen=4,
            seed=0,
            generate_fn=_mock_generate,
            grpo_train_fn=_mock_grpo_train,
            syntax_eval_fn=_mock_syntax_eval,
        )
        coev = eng.run_coevolution_branch(tr_tasks, holdout_fingerprints=ho_fps, resume=False)
        assert len(coev["generations"]) == 3
        assert coev["total_azr_overlap"] == 0
        assert len(coev["final_concepts"]) >= 1

        # Verify checkpoint resume loads all 3 generations cleanly without rerunning
        eng_resume = R2CoevolutionEngine(
            model_name="mock-3b-4bit",
            checkpoint_dir=td,
            budget=BudgetContract(obs_search_timeout_sec=1.0, obs_search_max_nodes=500),
            num_generations=3,
            max_azr_per_gen=4,
            seed=0,
            generate_fn=_mock_generate,
            grpo_train_fn=_mock_grpo_train,
            syntax_eval_fn=_mock_syntax_eval,
        )
        coev_resumed = eng_resume.run_coevolution_branch(tr_tasks, holdout_fingerprints=ho_fps, resume=True)
        assert len(coev_resumed["generations"]) == 3
        assert coev_resumed["final_concept_lib_code"] == coev["final_concept_lib_code"]

        rlvr = eng.run_rlvr_train_only_ablation_branch(tr_tasks, resume=False)
        assert len(rlvr["generations"]) == 3
        assert all(g["off_policy_injected"] == 0 for g in rlvr["generations"])

        arms = eng.run_fair_seven_arm_evaluation(ho_tasks, coev_result=coev, rlvr_only_result=rlvr)
        expected_arms = {
            "G_0",
            "G_0_hybrid",
            "G_k",
            "ablation_rlvr_train_only",
            "ablation_no_concept_lib",
            "ablation_no_weight_update",
            "no_llm_pure_search",
        }
        assert set(arms.keys()) == expected_arms
        assert arms["G_k"]["passed"] >= arms["G_0"]["passed"]

        g4 = eng.evaluate_gate4_transfer([("mock_ext", ho_tasks[:1], False)], coev_result=coev)
        assert g4["gate4_all_passed"] is True
        assert g4["syntax_6_Gk"]["passed_count"] == 6

        leak_ok, leaks = eng.audit_zero_eval_leak(ho_tasks)
        assert leak_ok, f"EvalLeak detected in mock coevolution: {leaks}"


def test_r2_1v2_ast_concept_miner_zero_duplicate_body_promotion() -> None:
    """Test 6 (RFC v2.0 §5.1): Identical body appearing in both helper and expr buckets promotes STRICTLY ONCE."""
    executor = ToolExecutionProtocol()
    t1 = _make_toy_task("T_DUP_1", lambda x: x[1:][:-1], [[1, 2, 3, 4], [5, 6, 7, 8], [9, 0, 1, 2]], [[3, 4, 5, 6]])
    t2 = _make_toy_task("T_DUP_2", lambda x: x[1:][:-1], [[2, 3, 4, 5, 6], [7, 8, 9, 0], [1, 3, 5, 7]], [[8, 9, 1, 2]])
    sol = "def solve(x):\n    return x[1:][:-1]\n"

    res = mine_ast_concepts_with_five_gates([(t1, sol), (t2, sol)], [], executor, generation=1)
    assert len(res["promoted_new"]) == 1, f"Expected exactly 1 promoted concept (0 duplicates), got {len(res['promoted_new'])}"
    assert len(res["concepts"]) == 1

    # Verify second generation does NOT re-promote the same body
    res2 = mine_ast_concepts_with_five_gates([(t1, sol), (t2, sol)], res["concepts"], executor, generation=2)
    assert len(res2["promoted_new"]) == 0
    assert len(res2["concepts"]) == 1


def test_r2_1v2_anti_unification_and_nontrivial_azr_frontier_filter() -> None:
    """Test 7 (RFC v2.0 §5.1): Generic Anti-Unification extracts 2-arg pure concept + AZR drops obs-equiv-trivial tasks."""
    import random
    from rsi.obs_equiv_search import search_program_obs_equiv

    executor = ToolExecutionProtocol()

    # 1. Anti-Unification: two >=15-node solutions differing ONLY in an integer constant (3 vs 5)
    t_au1 = _make_toy_task(
        "T_AU_1",
        lambda x: [v for v in x if v > 3 and v % 2 == 0],
        [[1, 2, 4, 6, 7], [3, 4, 5, 8], [0, 2, 6, 9, 10], [4, 6, 8]],
        [[2, 4, 8, 12]],
    )
    t_au2 = _make_toy_task(
        "T_AU_2",
        lambda x: [v for v in x if v > 5 and v % 2 == 0],
        [[1, 4, 6, 8, 9], [2, 5, 6, 10], [0, 4, 8, 12], [6, 7, 8]],
        [[4, 6, 10, 14]],
    )
    sol1 = "def solve(x):\n    return [v for v in x if v > 3 and v % 2 == 0]\n"
    sol2 = "def solve(x):\n    return [v for v in x if v > 5 and v % 2 == 0]\n"

    res_au = mine_ast_concepts_with_five_gates([(t_au1, sol1), (t_au2, sol2)], [], executor, generation=1)
    assert len(res_au["promoted_new"]) == 1, f"Expected Anti-Unification promotion, got {res_au['rejected_candidates']}"
    promo = res_au["promoted_new"][0]
    assert promo["ast_nodes"] >= 15
    assert promo["last_reuse_count"] == 2
    assert "(_p0, _p1)" in promo["source"]
    assert res_au["train_regression_count"] == 0

    # 2. Non-trivial AZR frontier filter: drops trivial `sorted(x)` solvable by 12-basis obs_equiv_search, keeps non-trivial
    rng = random.Random(12345)
    azr_trivial = propose_r2_azr_tasks(
        ["def solve(x):\n    return sorted(x)\n"],
        [t_au1, t_au2],
        executor,
        holdout_fingerprints=set(),
        rng=rng,
        max_tasks=6,
        generation=1,
        filter_obs_equiv_trivial=True,
    )
    assert len(azr_trivial) == 0, "Trivial `sorted(x)` task should be filtered out by obs_equiv_search frontier filter"

    azr_nontriv = propose_r2_azr_tasks(
        [sol1, "def solve(x):\n    return [v * 2 + 1 for v in x]\n"],
        [t_au1, t_au2],
        executor,
        holdout_fingerprints=set(),
        rng=rng,
        max_tasks=4,
        generation=1,
        llm_priority_programs=[sol1, "def solve(x):\n    return [v * 2 + 1 for v in x]\n"],
        filter_obs_equiv_trivial=True,
    )
    assert len(azr_nontriv) >= 1
    for t_az in azr_nontriv:
        sr = search_program_obs_equiv(t_az.view.train_examples, concept_lib_code="", max_depth=2, max_nodes=2000, timeout_sec=0.5)
        assert sr.found is False, f"AZR task {t_az.view.task_id} was trivially solved by minimal 12-basis search"


def test_r2_1v2_prompt_clean_and_zero_failed_hindsight_sft() -> None:
    """Test 8 (RFC v2.0 §5.1): All LLM prompts contain 0 chars of `concept_lib` summary & 0 failed-hindsight SFT pairs."""
    tr_tasks = [
        _make_toy_task("TR_C0", lambda x: x[::-1], [[1, 2, 3], [4, 5, 6], [7, 8, 9], [2, 0, 5]], [[9, 1, 2]]),
        _make_toy_task("TR_C1", lambda x: [v * 2 + 1 for v in x], [[1, 2, 3], [0, 4, 5], [2, 3, 1], [5, 6, 7]], [[8, 1, 0]]),
        _make_toy_task("TR_C2", lambda x: [v * 2 + 1 for v in x][::-1], [[1, 2, 3], [0, 4, 5], [2, 3, 1], [5, 6, 7]], [[8, 1, 0]]),
    ]
    ho_tasks = [
        _make_toy_task("HO_C0", lambda x: [v * 2 + 1 for v in sorted(x)], [[3, 1, 2], [5, 0, 4], [2, 2, 1], [7, 1, 3]], [[9, 4, 2]]),
    ]
    observed_prompts: list[str] = []
    observed_sft_counts: list[int] = []
    observed_rollout_task_counts: list[int] = []

    def _mock_gen(stage: str, prompts: list[str], temps: list[float], g_seed: int, adapter_dir: str | None) -> list[str]:
        observed_prompts.extend(prompts)
        if "coev_g" in stage and "rollouts" in stage:
            observed_rollout_task_counts.append(len(prompts) // 4)
        outs: list[str] = []
        for idx, _ in enumerate(prompts):
            if idx % 2 == 0:
                outs.append(
                    "```python\ndef solve(x):\n    def _tr(seq):\n        out = []\n        for v in seq:\n            out.append(v * 2 + 1)\n        return out\n    return _tr(x)\n```"
                )
            else:
                outs.append(
                    "```python\ndef solve(x):\n    def _tr(seq):\n        out = []\n        for v in seq:\n            out.append(v * 2 + 1)\n        return out\n    return _tr(x)[::-1]\n```"
                )
        return outs

    def _mock_train(
        groups: list[dict[str, Any]],
        sft_pairs: list[dict[str, str]],
        out_dir: Path,
        init_adapter_dir: Path | None,
        g_seed: int,
        allow_off_policy: bool,
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter_weights.safetensors").write_bytes(b"mock_v2")
        observed_sft_counts.append(len(sft_pairs))
        return {
            "ok": True,
            "lora_info": {"max_abs_weight_delta": 0.001},
            "grpo_stats": {
                "active_groups": 1,
                "skipped_zero_var_groups": max(0, len(groups) - 1),
                "off_policy_injected": 0,
                "sft_pairs_count": len(sft_pairs),
                "loss_start": 0.4,
                "loss_end": 0.3,
                "mean_kl": 0.01,
            },
            "safetensors_adapter": {
                "dir": str(out_dir),
                "weights_sha256": "112233445566",
                "roundtrip_exact": True,
                "roundtrip_max_abs_diff": 0.0,
            },
            "vram_mb": {"peak_torch_allocated_mb": 100.0, "peak_nvidia_smi_mb": 200.0},
            "elapsed_sec": 0.02,
        }

    def _mock_syn(adapter_dir: Path | None, g_seed: int) -> dict[str, Any]:
        return {"passed_count": 6, "total_count": 6, "pass_rate": 1.0, "passed_ids": [f"S{i}" for i in range(6)]}

    sb_tmp = REPO_ROOT / ".sandbox_tmp"
    sb_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(sb_tmp), prefix="test_r2_1v2_clean_", ignore_cleanup_errors=True) as td:
        eng = R2CoevolutionEngine(
            model_name="mock-3b-4bit",
            checkpoint_dir=td,
            batch_size=2,
            num_generations=2,
            max_azr_per_gen=4,
            lambda_sft=0.05,
            inject_concept_summary_in_prompt=False,
            use_soar_hindsight_sft=False,
            seed=0,
            generate_fn=_mock_gen,
            grpo_train_fn=_mock_train,
            syntax_eval_fn=_mock_syn,
        )
        coev = eng.run_coevolution_branch(tr_tasks, holdout_fingerprints={t.view.train_fingerprint for t in ho_tasks}, resume=False)
        rlvr = eng.run_rlvr_train_only_ablation_branch(tr_tasks, resume=False)
        arms = eng.run_fair_seven_arm_evaluation(ho_tasks, coev_result=coev, rlvr_only_result=rlvr)

        # 1. ZERO `concept_lib` prose injected into ANY LLM prompt across training OR 7-arm eval
        assert len(observed_prompts) > 0
        for p in observed_prompts:
            assert "Available reusable helpers" not in p
            assert "concept_lib." not in p
        for g in coev["generations"]:
            assert g["concept_lib_summary_chars"] == 0
            assert g["soar_new_hindsight_count"] == 0
            assert g["soar_hindsight_sft_pairs_mixed"] == 0
        for arm_id, arm_rep in arms.items():
            assert arm_rep["concept_summary_chars"] == 0, f"Arm {arm_id} injected concept summary into prompt"

        # 2. Auxiliary SFT batch contains STRICTLY the 6 syntax anchors (0 failed hindsight pairs)
        assert all(cnt == 6 for cnt in observed_sft_counts), f"Expected strictly 6 syntax anchors, got {observed_sft_counts}"

        # 3. Full Train tasks (including Step-1 solved TR_C0) included in every coev generation rollout
        assert all(n_t >= len(tr_tasks) for n_t in observed_rollout_task_counts)

        # 4. Concept library STILL works inside obs_equiv_search (`G_k` solves HO_C0 via promoted concept!)
        assert len(coev["final_concepts"]) >= 1
        assert arms["G_k"]["passed"] == 1
        assert arms["G_k"]["concept_lib_non_none_call_tasks"] == 1
