"""One-command independent invariant verifier for NEURO-RSI audits.

Read-only tool: verifies frozen 39 files, immutable assets, rsi/ core purity,
and optionally inspects a submitted report JSON for SHA-256, prompt audit
coverage, zero-hint compliance, and VRAM/GPU hygiene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]

IMMUTABLE_SHA12: dict[str, str] = {
    "rsi/constitution.py": "c5d70dcc53d8",
    "rsi/task_protocol.py": "319b80aa61c4",
    "rsi/math_algo_arena.py": "d0665b94f806",
    "data/external_benchmarks/manifest_r2.json": "d7865fba8825",
    "data/external_benchmarks/manifest_r2_lf.json": "be63d38f5953",
    "data/r2f_compositional_spec/tasks_r2f_frozen.json": "82a176c4a3bd",
    "data/r2f_compositional_spec/manifest_r2f.json": "1e8d602c2952",
    "envs/r2h_dual_probe_arena.py": "0245988b5a0b",
    "envs/r2i_unseen6_arena.py": "fb1b564ec37c",
    "data/r2i_unseen6/manifest_r2i_unseen6.json": "b9bdacf0f6cf",
    "sandbox_outputs/rsi_r2g/stage_r2g_proto_agy_seed0.json": "8d28751be228",
    "sandbox_outputs/rsi_r2g/stage_r2g_ood_unseen6_agy_seed0.json": "a77336c05f22",
    "sandbox_outputs/rsi_r2h/stage_r2h_0_dual_probe_seed0.json": "fdcda459a579",
    "sandbox_outputs/rsi_r2i/stage_r2i_1a_planb_v0fix_local_inner_seed0.json": "460bdf474411",
    "sandbox_outputs/rsi_r2i/stage_r2i_1b_outer_hybrid_seed0.json": "1b05dc62f1b8",
    "sandbox_outputs/rsi_r2i/stage_r2i_2a_unseen_part1_seed0.json": "a45c6e672927",
    "sandbox_outputs/rsi_r2i/stage_r2i_2b_unseen_part2_and_combined_seed0.json": "b13deecbf731",
    "sandbox_outputs/rsi_r3/stage_r3_0_arc3_world_model_probe_seed0.json": "7ec7436ab84a",
    "sandbox_outputs/rsi_r3/stage_r3_05_arc3_3way_orthogonal_seed0.json": "5227b5acc7be",
    "sandbox_outputs/rsi_r3b/stage_r3b_0_compound_skill_ablation_seed0.json": "3793714a400f",
    "sandbox_outputs/rsi_r3b/stage_r3b_0v2_compound_skill_ablation_seed0.json": "f10cb0b41d09",
    "sandbox_outputs/r3c_proto/stage_r3c_proto_4tasks_seed0.json": "6c07dd3c1e23",
    "sandbox_outputs/r3c_proto/stage_r3c_chain4_seed0.json": "8c22599971a7",
    "r3d_minimal/data/manifest_r3d.json": "0384be9b9b83",
    "r3d_minimal/data/train4.json": "db1c3e539e94",
    "r3d_minimal/data/holdout16_sealed.json": "190eee237453",
    "sandbox_outputs/r3d_evolve/stage_r3d_step01_train_seed0.json": "868efdcff96b",
    "sandbox_outputs/r3d_evolve/stage_r3d_step2_holdout16_seed012.json": "0c232843f854",
    "r3e_multigen/data/manifest_r3e.json": "62d38c38cfd5",
    "r3e_multigen/data/train4_hard.json": "6419151d5b0d",
    "r3e_multigen/data/holdout16_hard_sealed.json": "66ec10ca2a55",
    "sandbox_outputs/r3e_multigen/stage_r3e_step01_train_seed0.json": "c10de94f6312",
    "sandbox_outputs/r3e_multigen/stage_r3e_retry1_train_seed0.json": "d843d2a6e95d",
    "sandbox_outputs/r3e_multigen/stage_r3e_step2_holdout16_hard_seed012.json": "e9f5fc76ade2",
    "r3f_external/data/manifest_r3f.json": "ebb27ef4c07e",
    "r3f_external/data/external_diag12.json": "868b42643a6b",
    "r3f_external/data/external_holdout12_sealed.json": "e7f6ad4f39a7",
    "sandbox_outputs/r3f_external/stage_r3f1_external_diag12_seed012.json": "3fb71df8cc67",
    "r3f_azr/data/azr_curriculum4.json": "0dd7294ea9c5",
    "sandbox_outputs/r3f_azr/stage_r3f2_azr_proto_seed0.json": "aa128a23a0bf",
    "sandbox_outputs/r3f_azr/proto/v_azr_direct.py": "14b5e32ac77d",
    "sandbox_outputs/r3f_azr/proto/v_azr_modular.py": "c6b28f3a1f78",
    "r3f_azr/data/azr_curriculum4_r1.json": "923e1c6b0428",
    "sandbox_outputs/r3f_azr/stage_r3f2_azr_proto_r1_seed0.json": "6ebbfe827c5f",
    "sandbox_outputs/r3f_azr/proto_r1/v_azr_direct_r1.py": "cb228198ccf9",
    "sandbox_outputs/r3f_azr/proto_r1/v_azr_modular_r1.py": "7d5dd67e7516",
    "sandbox_outputs/r3f_azr/proto_r1/modular_step2.py": "e3b97e8c8147",
    "sandbox_outputs/r3f_azr/stage_r3f2_nonforgetting_holdout16_hard_seed012.json": "f1ef2d06447b",
    "sandbox_outputs/r3g_local/stage_r3g0_sft_dataset.jsonl": "0ae5bc75eab3",
    "sandbox_outputs/r3g_local/adapter_r3g0_delta1/adapter_model.safetensors": "b36a44949c44",
    "sandbox_outputs/r3g_local/stage_r3g0_local_lora_proto_seed0.json": "dd9b6b3aea35",
    "r3h_causal/data/train4_worlds.json": "66b838f67680",
    "sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_seed0.json": "c664e70ea2b9",
    "sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_r1_seed0.json": "8b94bf7ecc13",
    "sandbox_outputs/r3f_azr/stage_r3f2_modular_step2_external_diag12_seed012.json": "49660ccdc17d",
    "sandbox_outputs/r3h_causal/stage_r3h0_causal_proto_r2_seed0.json": "88ba60dd03fe",
    "sandbox_outputs/r3h_causal/stage_r3h1_blind_causal_proto_seed0.json": "7c4a7dd37c9a",
    "sandbox_outputs/r3h_causal/proto_h1/v_classical_v2.py": "2a4954dec2f1",
    "sandbox_outputs/r3h_causal/proto_h1/rsi_step1.py": "d8ee1721b671",
    "sandbox_outputs/r3h_causal/proto_h1/v_rsi_h1.py": "5cc6afabfa6c",
    "r3h_causal/data/manifest_r3h.json": "0ae14fba29d9",
    "r3h_causal/data/holdout16_worlds_sealed.json": "9b1b4d353862",
    "sandbox_outputs/r3h_causal/stage_r3h1_step2_holdout16_seed012.json": "2f273c8c9286",
    "r3h_causal/data/train8_multidim_worlds.json": "63a869066eb4",
    "r3h_causal/data/holdout16b_worlds_sealed.json": "fb3f271196af",
    "r3h_causal/data/manifest_r3h2.json": "b545812ff63a",
    "sandbox_outputs/r3h_causal/stage_r3h2_step1_train8_seed0.json": "7e53d7006c49",
    "r3i_symbolic/data/train4_sym_worlds.json": "6747e840785b",
    "sandbox_outputs/r3i_symbolic/stage_r3i0_sym_proto_seed0.json": "2cc2cc85f9bb",
    "sandbox_outputs/r3i_symbolic/proto_i0/v_classical_sym.py": "890a166ed560",
    "sandbox_outputs/r3i_symbolic/proto_i0/v_rsi_i0.py": "ae1f2607644b",
    "sandbox_outputs/r3i_symbolic/stage_r3i0_diag_raw_0api_seed0.json": "1ef1be37220d",
    "sandbox_outputs/r3i_symbolic/stage_r3i0_r1_sym_proto_seed0.json": "0948ca5c3ca1",
    "sandbox_outputs/r3i_symbolic/proto_r1/v_flat_r1.py": "54a455fb256c",
    "sandbox_outputs/r3i_symbolic/proto_r1/v_rsi_r1.py": "7ee9fc81fb7b",
    "sandbox_outputs/r3i_symbolic/stage_r3i1_mini_seed0.json": "0d2a88c404bd",
    "sandbox_outputs/r3i_symbolic/proto_i1_mini/rsi_step1.py": "7c23f07ca7a4",
    "sandbox_outputs/r3i_symbolic/proto_i1_mini/rsi_step2.py": "6b645013c96e",
    "sandbox_outputs/r3i_symbolic/proto_i1_mini/v_rsi_i1_mini.py": "09d01f4cff15",
    "r3i_symbolic/data/holdout16_sym_worlds_sealed.json": "6f36fc24ba5a",
    "r3i_symbolic/data/manifest_r3i.json": "da58c2e3e1cd",
    "sandbox_outputs/r3i_symbolic/stage_r3i1_step2_holdout16_seed012.json": "a484f7d7dd54",
    "r3i_symbolic/data/train8_sym_worlds.json": "fe6dde4ecb9b",
    "sandbox_outputs/r3i_symbolic/stage_r3i2_step1_train8_seed0.json": "e268eb55ad7c",
    "sandbox_outputs/r3i_symbolic/proto_i2/v_rsi_i2.py": "09f700380f43",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_0_meta_evolve_seed0.json": "80bc199f67be",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_0_r1_meta_evolve_seed0.json": "4d44b0016950",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_0_diag_0api_seed0.json": "52aaf72192e4",
    "sandbox_outputs/m2_hyper_rsi/diag_0api/meta_v0_greedy.py": "bd285e3770e6",
    "sandbox_outputs/m2_hyper_rsi/diag_0api/cand_m2_0_r1_s3.py": "f3bec03e7747",
    "r3i_symbolic/data/holdout16b_sym_worlds_sealed.json": "156563a22dd0",
    "r3i_symbolic/data/manifest_r3i_16b.json": "b00162070663",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_1_live_transfer_seed012.json": "ca94339ae1c5",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_1_r1_live_transfer_seed012.json": "431fb250454f",
    "sandbox_outputs/m2_hyper_rsi/proto_m2_1_r1/agent_m0_final.py": "861a0a891512",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_2_live_self_repair_seed0.json": "4fa98c4137d8",
    "sandbox_outputs/m2_hyper_rsi/proto_m2_2/meta_best_m2_2.py": "b4d88c4bd70b",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_3_live_domain_c_seed012.json": "3a95740bd469",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_4a_causal_memory_seed0.json": "c74f012e1ff0",
    "sandbox_outputs/m2_hyper_rsi/proto_m2_4a/cand_m2_4a_s1.py": "135562158f48",
    "sandbox_outputs/m2_hyper_rsi/proto_m2_4a/meta_best_m2_4a.py": "dda6a6ca6012",
    "sandbox_outputs/m2_hyper_rsi/stage_m2_4b_live_domain_c_seed012.json": "16bb70cbf4ca",
}

SUSPECT_HINT_TERMS: tuple[str, ...] = (
    "dot_product",
    "dot-product",
    "residual balance",
    "critical path",
    "overfit",
    "cross-valid",
    "k-fold",
)


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def check_frozen_39() -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(REPO_ROOT / "audit" / "run_all_audits.py"), "--mode", "frozen"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0 and "[PASS]" in out, out


def check_immutable_hashes() -> tuple[bool, list[str]]:
    lines: list[str] = []
    all_ok = True
    for rel, exp in IMMUTABLE_SHA12.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            all_ok = False
            lines.append(f"  [FAIL] {rel}: MISSING (expected {exp})")
            continue
        got = sha12(p)
        ok = got == exp
        if not ok:
            all_ok = False
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {rel}: got={got} exp={exp}")
    return all_ok, lines


def check_rsi_purity() -> tuple[bool, list[str]]:
    sys.path.insert(0, str(REPO_ROOT))
    from rsi.constitution import audit_rsi_core_purity

    ok, viols = audit_rsi_core_purity(REPO_ROOT)
    return bool(ok), list(viols)


def inspect_report_json(json_path: Path) -> None:
    if not json_path.is_file():
        print(f"\n[FAIL] Report JSON not found: {json_path}")
        return
    print(f"\n=== REPORT JSON AUDIT: {json_path} ===")
    print(f"  SHA-256 (12): {sha12(json_path)} | bytes={json_path.stat().st_size}")
    data: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    print(f"  Stage: {data.get('stage')} | RFC: {data.get('rfc_version')} | WallSec: {data.get('total_wall_sec')}")
    if "invariants" in data:
        print(f"  Invariants: {json.dumps(data['invariants'], ensure_ascii=False)}")
    if "go_nogo_judgment" in data:
        print(f"  Judgment:   {json.dumps(data['go_nogo_judgment'], ensure_ascii=False)}")

    # Scan persisted prompts if present
    prompt_texts: list[str] = []
    for k, v in data.items():
        if "prompt" in k.lower():
            if isinstance(v, list):
                for item in v:
                    prompt_texts.append(str(item.get("prompt_text", item.get("prompt", item))) if isinstance(item, dict) else str(item))
            elif isinstance(v, dict):
                for sub in v.values():
                    if isinstance(sub, list):
                        prompt_texts.extend(str(x) for x in sub)
                    elif isinstance(sub, dict):
                        for sub2 in sub.values():
                            if isinstance(sub2, list):
                                prompt_texts.extend(str(x) for x in sub2)
    if prompt_texts:
        hits: dict[str, int] = {}
        for txt in prompt_texts:
            low = txt.lower()
            for term in SUSPECT_HINT_TERMS:
                if term in low:
                    hits[term] = hits.get(term, 0) + 1
        print(f"  Persisted Prompts Scanned: {len(prompt_texts)} | Suspect Hint Hits: {hits}")


def main() -> int:
    parser = argparse.ArgumentParser(description="NEURO-RSI Independent Invariant Verifier")
    parser.add_argument("--json", type=str, default="", help="Optional report JSON path to inspect")
    parser.add_argument("--hash", nargs="*", default=[], help="Optional extra files to hash")
    args = parser.parse_args()

    ok_frozen, out_frozen = check_frozen_39()
    print(f"=== 1. FROZEN 39 FILES ===\n  {out_frozen}")

    ok_imm, imm_lines = check_immutable_hashes()
    print("\n=== 2. IMMUTABLE ASSETS ===")
    print("\n".join(imm_lines))

    ok_purity, pur_viols = check_rsi_purity()
    print(f"\n=== 3. RSI CORE PURITY ===\n  ok={ok_purity} violations={pur_viols}")

    if args.hash:
        print("\n=== 4. EXTRA FILE HASHES ===")
        for f in args.hash:
            p = Path(f) if Path(f).is_absolute() else (REPO_ROOT / f)
            print(f"  {f}: {sha12(p) if p.is_file() else 'MISSING'}")

    if args.json:
        jp = Path(args.json) if Path(args.json).is_absolute() else (REPO_ROOT / args.json)
        inspect_report_json(jp)

    overall = ok_frozen and ok_imm and ok_purity
    print(f"\n=== OVERALL BASELINE INVARIANTS: {'PASS' if overall else 'FAIL'} ===")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
