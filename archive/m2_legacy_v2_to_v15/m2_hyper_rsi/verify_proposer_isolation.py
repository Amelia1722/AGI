"""Phase M2-v13: Mechanical Outer Proposer Physical Isolation Verifier (Lock #1).

Parses the subagent's Antigravity `transcript_full.jsonl` (or `transcript.jsonl`) directly
and mechanically asserts ALL 4 physical isolation invariants before any candidate is accepted:
  1. `tool_call_count == 0` (zero read_file / run_command / search / send_message calls).
  2. `sha256(subagent_initial_prompt) == sha256(outer_prompt_step_t.txt)` (zero parent hint injection).
  3. `sha256(extracted_code_from_reply) == sha256(cand_step_t.py)` (zero parent manual edits).
  4. `audit_meta_agent_code(cand_step_t.py)` == PASS (zero AST violations, zero comment/string contamination).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from m2_hyper_rsi.m2_pure_host import audit_meta_agent_code


def _norm_text(s: str) -> str:
    return str(s or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _sha256_text(s: str) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()


def extract_python_module_from_text(raw: str) -> str:
    """Deterministically extract outermost Python module fence (safe when code contains embedded ``` literals)."""
    txt = _norm_text(raw)
    lines = txt.splitlines()
    start_idx: int | None = None
    for i, ln in enumerate(lines):
        if re.match(r"^```(?:python|py)?\s*$", ln.strip(), flags=re.IGNORECASE):
            start_idx = i + 1
            break
    if start_idx is not None:
        end_idx: int | None = None
        for j in range(len(lines) - 1, start_idx - 1, -1):
            if re.match(r"^```\s*$", lines[j].strip()):
                end_idx = j
                break
        body = lines[start_idx:end_idx] if end_idx is not None else lines[start_idx:]
        return _norm_text("\n".join(body)) + "\n"
    return txt + "\n"


def extract_initial_prompt_from_record(rec: dict[str, Any]) -> str:
    """Extract raw prompt sent to subagent from Antigravity SYSTEM_MESSAGE or plain USER record."""
    content = str(rec.get("content") or rec.get("text") or "")
    # Antigravity subagent delivery envelope:
    # <SYSTEM_MESSAGE>\n[Message] timestamp=... sender=... priority=... content=<PROMPT>\n</SYSTEM_MESSAGE>
    m = re.search(
        r"<SYSTEM_MESSAGE>\s*\[Message\][^\n]*?\bcontent=(.*?)\s*</SYSTEM_MESSAGE>",
        content,
        flags=re.DOTALL,
    )
    if m:
        return m.group(1)
    return content


def _resolve_full_transcript_path(transcript_path: Path) -> Path:
    """Prefer `transcript_full.jsonl` next to `transcript.jsonl` to avoid truncation mismatches."""
    if transcript_path.name == "transcript.jsonl":
        full_p = transcript_path.with_name("transcript_full.jsonl")
        if full_p.exists():
            return full_p
    return transcript_path


def _collect_tool_calls_in_record(rec: dict[str, Any]) -> list[str]:
    names: list[str] = []
    tc = rec.get("tool_calls")
    if isinstance(tc, list):
        for item in tc:
            if isinstance(item, dict):
                names.append(str(item.get("name") or item.get("tool") or "unknown_tool"))
            else:
                names.append(str(item))
    if str(rec.get("role", "")).lower() == "tool" or str(rec.get("type", "")).upper() in (
        "TOOL_CALL",
        "TOOL_RESULT",
        "FUNCTION_CALL",
        "FUNCTION_RESPONSE",
    ):
        names.append(str(rec.get("name") or rec.get("type") or "tool_event"))
    parts = rec.get("parts")
    if isinstance(parts, list):
        for p in parts:
            if isinstance(p, dict) and ("functionCall" in p or "tool_use" in p):
                fc = p.get("functionCall") or p.get("tool_use") or {}
                names.append(str(fc.get("name") if isinstance(fc, dict) else "tool_part"))
    return names


def _extract_assistant_reply(records: list[dict[str, Any]]) -> str:
    """Extract final assistant textual response from Antigravity or generic JSONL transcript."""
    replies: list[str] = []
    for rec in records:
        src = str(rec.get("source", "")).upper()
        role = str(rec.get("role", "")).lower()
        rtype = str(rec.get("type", "")).upper()
        if src == "MODEL" and rtype == "PLANNER_RESPONSE":
            for key in ("response", "content", "text", "output"):
                val = rec.get(key)
                if isinstance(val, str) and val.strip():
                    replies.append(val)
                    break
        elif role == "assistant":
            val = rec.get("content") or rec.get("text")
            if isinstance(val, str) and val.strip():
                replies.append(val)
    return replies[-1] if replies else ""


def verify_proposer_transcript(
    transcript_path: str | Path,
    outer_prompt_path: str | Path,
    *,
    candidate_code_path: str | Path | None = None,
    write_extracted_to: str | Path | None = None,
) -> dict[str, Any]:
    """Mechanically verify all 4 physical isolation invariants for one Outer evolution step."""
    t_path = _resolve_full_transcript_path(Path(transcript_path))
    p_path = Path(outer_prompt_path)
    errors: list[str] = []

    if not t_path.exists():
        return {"ok": False, "errors": [f"missing_transcript:{t_path}"], "tool_call_count": -1}
    if not p_path.exists():
        return {"ok": False, "errors": [f"missing_outer_prompt:{p_path}"], "tool_call_count": -1}

    records: list[dict[str, Any]] = []
    for idx, line in enumerate(t_path.read_text(encoding="utf-8").splitlines()):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
        except Exception as exc:
            errors.append(f"transcript_json_error_line_{idx + 1}:{exc}")

    if not records:
        return {"ok": False, "errors": errors + ["empty_transcript"], "tool_call_count": -1}

    # Check 1: Zero tool calls across the entire subagent conversation
    all_tool_names: list[str] = []
    for rec in records:
        all_tool_names.extend(_collect_tool_calls_in_record(rec))
    tool_call_count = len(all_tool_names)
    if tool_call_count != 0:
        errors.append(f"nonzero_tool_calls:{tool_call_count}:{all_tool_names[:8]}")

    # Check 2: Exactly ONE initial prompt record (prevents 2nd-turn hint injection) + SHA-256 byte-for-byte match
    input_records: list[dict[str, Any]] = []
    for rec in records:
        if (
            str(rec.get("type", "")).upper() == "SYSTEM_MESSAGE"
            or str(rec.get("source", "")).upper() in ("SYSTEM", "USER")
            or str(rec.get("role", "")).lower() == "user"
        ):
            input_records.append(rec)
    if len(input_records) == 0:
        errors.append("missing_initial_prompt_record")
        subagent_prompt = ""
    elif len(input_records) > 1:
        errors.append(f"multiple_input_messages_detected:{len(input_records)}")
        subagent_prompt = extract_initial_prompt_from_record(input_records[0])
    else:
        subagent_prompt = extract_initial_prompt_from_record(input_records[0])

    expected_prompt = p_path.read_text(encoding="utf-8")
    exp_prompt_sha = _sha256_text(expected_prompt)
    got_prompt_sha = _sha256_text(subagent_prompt)
    if exp_prompt_sha != got_prompt_sha:
        errors.append(f"prompt_sha256_mismatch:expected={exp_prompt_sha[:12]},got={got_prompt_sha[:12]}")

    # Check 3: Assistant reply code extraction & zero parent edits
    reply_text = _extract_assistant_reply(records)
    if not reply_text.strip():
        errors.append("missing_assistant_reply")
        extracted_code = ""
    else:
        extracted_code = extract_python_module_from_text(reply_text)
    extracted_sha = _sha256_text(extracted_code)

    if write_extracted_to is not None and extracted_code.strip():
        out_p = Path(write_extracted_to)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(extracted_code, encoding="utf-8")

    cand_sha = ""
    if candidate_code_path is not None:
        c_path = Path(candidate_code_path)
        if not c_path.exists():
            errors.append(f"missing_candidate_file:{c_path}")
        else:
            cand_text = c_path.read_text(encoding="utf-8")
            cand_sha = _sha256_text(cand_text)
            if cand_sha != extracted_sha:
                errors.append(f"candidate_parent_edit_detected:extracted={extracted_sha[:12]},file={cand_sha[:12]}")
    else:
        cand_sha = extracted_sha

    # Check 4: Constitutional AST & comment/string contamination audit
    ast_ok, ast_errs = audit_meta_agent_code(extracted_code)
    if not ast_ok:
        errors.extend(f"ast_contamination:{e}" for e in ast_errs)

    return {
        "ok": len(errors) == 0,
        "transcript_path": str(t_path),
        "outer_prompt_path": str(p_path),
        "tool_call_count": tool_call_count,
        "tool_names": all_tool_names[:16],
        "expected_prompt_sha256": exp_prompt_sha,
        "transcript_prompt_sha256": got_prompt_sha,
        "prompt_match": exp_prompt_sha == got_prompt_sha,
        "extracted_code_sha256": extracted_sha,
        "candidate_file_sha256": cand_sha,
        "candidate_match": cand_sha == extracted_sha,
        "ast_audit_ok": ast_ok,
        "ast_errors": ast_errs,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Outer Proposer physical context isolation from transcript JSONL.")
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--outer-prompt", required=True)
    ap.add_argument("--candidate", default="")
    ap.add_argument("--write-extracted", default="")
    args = ap.parse_args()

    res = verify_proposer_transcript(
        args.transcript,
        args.outer_prompt,
        candidate_code_path=args.candidate or None,
        write_extracted_to=args.write_extracted or None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
