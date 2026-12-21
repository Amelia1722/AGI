"""Offline v8 acceptance cases. No dataset, local server or GPU access."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator, Callable
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from m2_hyper_rsi import run_m2_v14_sealed_confirm as r
from scripts.tools import audit_m2_v14_packet as audit

J = dict[str, Any]


@pytest.fixture
def tmp_path(tmp_path: Path) -> Iterator[Path]:
    """Keep mock packets outside protected outputs even with a local --basetemp."""
    if not tmp_path.absolute().is_relative_to(audit.ROOT / "sandbox_outputs"):
        yield tmp_path
        return
    # Keep the auditor's production boundary intact for positive and negative cases.
    with TemporaryDirectory(dir=audit.ROOT, prefix=".pytest-v14-") as folder:
        yield Path(folder)


class Crash(Exception):
    pass


class FakeSession:
    def __init__(self, code: str):
        self.n = 0

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def rpc(self, method: str, args: J, timeout_sec: float) -> J:
        res: J = {"state": args.get("state", {})}
        if method == "init_episode":
            self.n += 1
            res = {"init": self.n}
        if method == "select_next_action":
            res.update(action="solve", parent_idx=0, explore=True)
        if method == "select_helpers":
            res["helper_ids"] = [args["task_view"]["available_helpers"][0]["id"]]
        if method == "on_task_finished":
            res.update(
                selected_idx=len(args["archive"]) - 1,
                extracted_helpers=[
                    {
                        "name": "inc",
                        "signature": "inc(x)",
                        "code": "def inc(x):\n    return x + 1\n",
                    }
                ],
            )
        return {"ok": True, "result": res}


class Mock:
    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()
        self.crash = 0

    def send(self, body: J) -> J:
        self.calls["LLM"] += 1
        return {
            "prompt_eval_count": len(body["prompt"]),
            "eval_count": 15,
            "done": True,
            "done_reason": "stop",
            "response": "def f(x):\n    return x\n",
        }

    def public(self, code: str, t: J, h: str, timeout_sec: float) -> J:
        self.calls["PUBLIC_EVAL"] += 1
        ok = not t["task_id"].endswith("-1")
        return {
            "ok": True,
            "ast_ok": True,
            "ast_errors": [],
            "ast_stats": {},
            "passed": int(ok),
            "total": 1,
            "pass_rate": 100.0 if ok else 0.0,
            "crashes": 0,
            "timeout": False,
            "error": "",
            "traces": [{"ok": ok, "assert_src": "assert f(1)==1"}],
        }

    def hidden(self, code: str, t: J, h: str, timeout_sec: float) -> J:
        self.calls["HIDDEN"] += 1
        return {"passed_all": True, "error": "", "timeout": False}


def dummy(blocks: int = 2) -> dict[str, list[J]]:
    return {
        d: [
            {
                "task_id": f"{d}-{i}",
                "public_asserts": ["assert f(1)==1"],
                "spec_prompt": f"Test {i}",
                "entry_point": "f",
                "difficulty": "Medium" if i < k else "Hard",
            }
            for i in range((blocks if d == "domain_b" else 2) * k)
        ]
        for d, k in r.SIZES.items()
    }


def data_for(pre: J) -> dict[str, list[J]]:
    return dummy(len(pre["layout"]["domain_b"]) // 3)


def setup(out: Path, blocks: int = 2) -> J:
    out.mkdir(parents=True, exist_ok=True)
    blob = out / "mock.gguf"
    blob.write_bytes(b"GGUF-metadata-payload")
    r.publish(out / "mock_tasks.json", dummy(blocks))
    pre = dict(
        r.POLICY,
        mock_tasks_sha256=r.filehash(out / "mock_tasks.json"),
        test_only=True,
        m_best_v12_sha256=r.sha("dummy"),
        gguf_blob_sha256=r.blob_hash(blob, mock=True),
        layout=r.layout(dummy(blocks)),
        past_ledger_audit={"hits": 0},
        tokenizer_parity_pregate=r.parity(len, Mock().send),
    )
    pre["prereg_hash"] = r.digest(pre)
    r.publish(out / r.PREREG, pre)
    return pre


@contextlib.contextmanager
def mock_session(out: Path, d: str, peak: int = 123, gpu: int = 0) -> Iterator[None]:
    log = r.SessionLog(out, d)
    log.record("start", 100, gpu)
    try:
        log.record("sample", peak, 0)
        yield
    finally:
        log.record("end", 100, 0, True)


def execute(
    out: Path,
    pre: J,
    m: Mock,
    d: str = "domain_b",
    resume: bool = False,
    stage: str = "",
    gen: int = -1,
    session: type[FakeSession] = FakeSession,
    count: Callable[[str], int] = len,
) -> J:
    def hook(where: str, g: int) -> None:
        if stage == where and g == gen:
            raise Crash

    with mock_session(out, d):
        report = r.run_domain(
            out,
            d,
            data_for(pre)[d],
            pre,
            r.StrictV14OllamaProposer(count, m.send),
            "dummy",
            resume,
            hook,
            session=session,
            public=m.public,
            hidden=m.hidden,
        )
    report.update(
        r.POLICY,
        **r.session_health(out, d),
        tokenizer_parity_pregate=pre["tokenizer_parity_pregate"],
    )
    return report


def finish(out: Path, pre: J, b: J) -> J:
    reports = {"domain_b": b, "domain_c": execute(out, pre, Mock(), "domain_c")}
    for d, body in reports.items():
        r.publish(out / r.REPORT[d], body)
    result = r.summarize(out, pre, data_for(pre), len)
    r.publish(out / r.SUMMARY, result)
    return result


def verify(out: Path) -> int:
    return audit.main(
        [
            "--summary",
            str(out / r.SUMMARY),
            "--prereg",
            str(out / r.PREREG),
            "--expected-summary-sha256",
            r.filehash(out / r.SUMMARY),
            "--mock-tokenizer-mode",
            "--skip-git-check",
            "--mock-tasks",
            str(out / "mock_tasks.json"),
        ]
    )


def wal(out: Path, b: int = 0) -> Path:
    return out / f"wal/domain_b/block_{b:02d}_wal.jsonl"


def records(out: Path, b: int = 0) -> list[J]:
    return [r.parse(line) for line in wal(out, b).read_bytes().splitlines()]


def rewrite(out: Path, rows: list[J], b: int = 0, *, bind: bool = True) -> None:
    prev = r.ZERO
    for i, rec in enumerate(rows, 1):
        rec.update(seq=i, prev_record_sha256=prev)
        rec.pop("record_sha256", None)
        prev = r.digest(rec)
        rec["record_sha256"] = prev
    wal(out, b).write_bytes(b"".join(r.wire(t) + b"\n" for t in rows))
    if bind:
        refresh_head(out, b)


def refresh_head(out: Path, b: int) -> None:
    path = wal(out, b)
    hp = path.parent / "wal_head.json"
    head = r.read(hp)
    lines = records(out, b)
    head["blocks"][str(b)] = dict(
        file=path.name,
        seq=len(lines),
        byte_len=path.stat().st_size,
        prefix_sha256=r.filehash(path),
        tail_record_sha256=lines[-1]["record_sha256"],
    )
    hp.write_bytes(r.wire(head))


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("packet")
    pre = setup(root)
    finish(root, pre, execute(root, pre, Mock()))
    return root


@pytest.fixture
def packet(tmp_path: Path, baseline: Path) -> tuple[J, J, J]:
    shutil.copytree(baseline, tmp_path, dirs_exist_ok=True)
    return (
        r.read(tmp_path / r.PREREG),
        r.read(tmp_path / r.REPORT["domain_b"]),
        r.read(tmp_path / r.SUMMARY),
    )


@pytest.mark.parametrize("n", [0, 1, 6, 10, 14, 25, 39])
def test_signflip(n: int) -> None:
    values = ([1, 2, -3, 3, -1] * 8)[:n]
    result = r.exact_paired_signflip_int_p(values)
    assert result == audit.signflip(values)
    if n <= 14:
        num = sum(
            abs(sum(a * b for a, b in zip(values, s))) >= abs(sum(values))
            for s in product((-1, 1), repeat=n)
        )
        assert result == {
            "exact_p_numerator": num,
            "exact_p_denominator": 2**n,
            "exact_p": num / 2**n,
        }
    assert r.exact_paired_signflip_int_p([0, 0, 0])["exact_p"] == 1


@pytest.mark.parametrize(
    "gen,phase",
    list(product([1, 2, 3], ["task", "partial"])) + [(4, "cache"), (6, "partial")],
)
def test_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gen: int, phase: str
) -> None:
    pre = setup(tmp_path)
    m = Mock()
    old = r.Journal.append

    def interrupt(self: r.Journal, op: str, p: J) -> None:
        old(self, op, p)
        if (
            phase == "task"
            and op == "HIDDEN_COMPLETE"
            and m.calls["HIDDEN"] == (gen - 1) * 3 + 1
        ):
            raise Crash

    with monkeypatch.context() as ctx:
        ctx.setattr(r.Journal, "append", interrupt)
        with pytest.raises(Crash):
            execute(tmp_path, pre, m, stage=phase, gen=gen)
    assert r.read(tmp_path / "domain_b.commit.json")["committed_gen"] == gen - 1
    body = execute(tmp_path, pre, m, resume=True)
    chain = body["committed_artifacts"]["committed_gen_chain"]
    assert chain == [
        g for g in range(9 + int(phase != "task")) if phase == "task" or g != gen
    ]
    if phase != "task":
        assert (tmp_path / "uncommitted_orphans").is_dir()
    arms = body["arms"]
    calls = Counter(
        rec["op"].removesuffix("_COMPLETE")
        for b in range(2)
        for rec in records(tmp_path, b)
        if rec["op"].endswith("_COMPLETE")
    )
    assert calls == m.calls
    assert calls["HIDDEN"] == 24
    assert calls["PUBLIC_EVAL"] == sum(
        t["total_public_eval_invocations"] for t in arms.values()
    )
    assert (
        calls["LLM"]
        == sum(t["total_live_calls"] for t in arms.values())
        == sum(
            len(r.read(f)["entries"])
            for f in [
                tmp_path / "caches/domain_b" / ref["file"]
                for ref in body["committed_artifacts"]["block_cache_files"].values()
            ]
        )
    )
    assert calls["LLM"] < calls["PUBLIC_EVAL"]
    assert arms["0110"]["per_task"][1]["injected_helpers_sha256"] != r.sha("")
    assert arms["0110"]["per_task"][3]["injected_helpers_sha256"] == r.sha("")
    finish(tmp_path, pre, body)
    assert verify(tmp_path) == 0


@pytest.mark.parametrize("op", ["LLM", "PUBLIC_EVAL", "HIDDEN"])
def test_ambiguous(tmp_path: Path, op: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pre = setup(tmp_path)
    m = Mock()
    old = r.Journal.append

    def interrupt(self: r.Journal, event: str, p: J) -> None:
        old(self, event, p)
        if event == op + "_INTENT":
            raise Crash

    monkeypatch.setattr(r.Journal, "append", interrupt)
    with pytest.raises(Crash):
        execute(tmp_path, pre, m)
    before = m.calls.copy()
    with pytest.raises(ValueError, match="AMBIGUOUS_IN_FLIGHT"):
        execute(tmp_path, pre, m, resume=True)
    assert before == m.calls


@pytest.fixture(scope="module")
def interrupted(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("interrupted")
    pre = setup(root)
    with pytest.raises(Crash):
        execute(root, pre, Mock(), stage="partial", gen=2)
    return root


@pytest.mark.parametrize(
    "fault",
    [
        "torn",
        "chain",
        "prefix",
        "prior",
        "later",
        "closed",
        "future",
        "missing",
        "bad_json",
        "partial",
        "cache",
        "lost_cache",
        "prereg",
        "duplicate",
    ],
)
def test_resume_refusal(tmp_path: Path, fault: str, interrupted: Path) -> None:
    m = Mock()
    if fault == "closed":
        pre = setup(tmp_path)
        with pytest.raises(Crash):
            execute(tmp_path, pre, m, stage="partial", gen=5)
    else:
        shutil.copytree(interrupted, tmp_path, dirs_exist_ok=True)
        pre = r.read(tmp_path / r.PREREG)
    before = m.calls.copy()
    f = tmp_path / "domain_b.commit.json"
    state = r.read(f)
    w = wal(tmp_path)
    if fault == "torn":
        w.write_bytes(w.read_bytes() + b"{")
    if fault == "closed":
        rows = records(tmp_path)
        rewrite(tmp_path, rows + r.parse(r.wire(rows[-2:])))
    if fault == "prefix":
        rows = records(tmp_path)
        rows[0]["payload"]["input_sha256"] = r.ZERO
        rewrite(tmp_path, rows)
    if fault == "chain":
        rows = records(tmp_path)
        rows[-1]["prev_record_sha256"] = r.ZERO
        w.write_bytes(b"".join(r.wire(x) + b"\n" for x in rows))
        refresh_head(tmp_path, 0)
    if fault in ("prior", "later", "duplicate"):
        rows = records(tmp_path)
        if fault == "duplicate":
            rows.extend(r.parse(r.wire(rows[-2:])))
        else:
            rows[-1]["payload"]["arm"] = "0000" if fault == "prior" else "0010"
        rewrite(tmp_path, rows)
    if fault == "future":
        wal(tmp_path, 1).write_bytes(b"")
    if fault == "missing":
        f.unlink()
    if fault == "bad_json":
        f.write_bytes(b"{")
    if fault == "partial":
        (tmp_path / state["partial_file"]).write_bytes(b"{}")
    if fault in ("cache", "lost_cache"):
        p = tmp_path / "caches/domain_b" / state["block_cache_files"]["0"]["file"]
        if fault == "cache":
            p.write_bytes(b"{}")
        else:
            p.unlink()
    if fault == "prereg":
        pre["prereg_hash"] = r.ZERO
    reasons = {
        "torn": "WAL_HEAD_MISMATCH",
        "closed": "closed WAL",
        "prefix": "WAL prefix",
        "chain": "WAL chain",
        "prior": "unexpected WAL arm",
        "later": "unexpected WAL arm",
        "duplicate": "duplicate intent",
        "future": "WAL_HEAD_MISMATCH",
        "missing": "domain_b.commit",
        "bad_json": "Expecting property name",
        "partial": "domain_b.partial",
        "cache": "block_00_cache",
        "lost_cache": "block_00_cache",
        "prereg": "COMMIT_IDENTITY_MISMATCH",
    }
    with pytest.raises((OSError, ValueError), match=reasons[fault]):
        execute(tmp_path, pre, m, resume=True)
    assert m.calls == before


@pytest.mark.parametrize(
    "status", ["AST_REJECTED", "OK_PARTIAL", "TIMEOUT", "SUBPROC_ERROR", "JSON_ERROR"]
)
def test_attempt(status: str) -> None:
    ev = Mock().public("", {"task_id": "x"}, "", 2.0)
    ev.update(
        total=2,
        ast_ok=status != "AST_REJECTED",
        error={"JSON_ERROR": "json_error:bad", "SUBPROC_ERROR": "subproc_rc=1"}.get(
            status, ""
        ),
        timeout=status == "TIMEOUT",
    )
    if status != "OK_PARTIAL":
        ev.update(traces=[], passed=0, pass_rate=0.0)
    else:
        ev["pass_rate"] = 50.0
    a = r.public_record(
        {"attempt_idx": 0, "code_sha256": "c", "injected_helpers_sha256": "h"},
        ev,
        ["assert f(1)==1", "assert f(2)==2"],
    )
    assert a["term_status"] == status
    for to in (True, False):
        h = {
            "evaluated_code_sha256": "c",
            "injected_helpers_sha256": "h",
            "timeout": to,
            "passed_all": not to,
            "error": "timeout" if to else "",
        }
        x = r.task_metrics([a] * 8, 0, h)
        assert (
            x["measured_assert_evals"] == 8 * len(ev["traces"])
            and x["reserved_assert_units"] == 16
        )
        assert x["hidden_timeout"] == to and x["selected_public_timeout"] == (
            status == "TIMEOUT"
        )
        assert x["eval_pass_rate"] == (0 if to else 100)


def test_rpc_budget(tmp_path: Path) -> None:
    class Broken(FakeSession):
        def rpc(self, method: str, args: J, timeout_sec: float) -> J:
            if method == "init_episode" and self.n:
                return {"ok": False}
            return super().rpc(method, args, timeout_sec)

    pre = setup(tmp_path)
    b = execute(tmp_path, pre, Mock(), session=Broken)
    assert b["arms"]["0000"]["per_task"][1]["rpc_errors"] == 1
    assert b["arms"]["0000"]["total_rpc_errors"] and not b["healthy"]
    c = execute(tmp_path, pre, Mock(), "domain_c")
    for d, body in zip(r.SIZES, (b, c)):
        r.publish(tmp_path / r.REPORT[d], body)
    assert not r.summarize(tmp_path, pre, dummy(), len)["gates"]["G-V14-2"]
    assert c["healthy"] and not c["exact_equal_realized_consumption_across_arms"]
    c["arms"]["0110"]["total_llm_queries"] += 1
    a = r.analysis(c["arms"], 4)
    assert not a["healthy"] and not a["exact_equal_realized_consumption_across_arms"]


def test_empty_public_assertions() -> None:
    ev = Mock().public("", {"task_id": "x"}, "", 2.0)
    ev.update(total=0, passed=0, pass_rate=0.0, traces=[])
    assert not r.public_record({"attempt_idx": 0}, ev, [])["passed_all_public"]
    ev["pass_rate"] = 100.0
    with pytest.raises(ValueError, match="PUBLIC_PASS_RATE"):
        r.public_record({"attempt_idx": 0}, ev, [])


def test_tokens(tmp_path: Path) -> None:
    def flags(n: int, p: int | None, e: int | None) -> J:
        return r.classify_token_anomalies(n, p, e, 32768, 768)

    assert flags(32001, None, None)["generation_reserve_exceeded"]
    assert (
        flags(32872, 32768, 10)["actual_input_truncated"]
        and not flags(32872, 32768, 10)["input_token_count_mismatch"]
    )
    assert (
        flags(100, 99, 10)["input_token_count_mismatch"]
        and flags(32000, 32000, 769)["context_total_exceeded"]
    )
    with pytest.raises(ValueError, match="TOKENIZER_PARITY"):
        r.parity(lambda s: len(s) + int("π" in s), Mock().send)
    for n, case in enumerate(("reserve", "mismatch", "total", "http", "predict")):
        root = tmp_path / str(n)
        r.publish(root / "wal_head.json", r.empty_head("domain_b", "hash"))
        j = r.Journal(root / "block_00_wal.jsonl", "domain_b", 0, "hash", None, "0000")
        calls = []

        def send(body: J, case: str = case, calls: list[J] = calls) -> J:
            calls.append(body)
            if case == "http":
                raise TimeoutError
            return dict(
                Mock().send(body),
                prompt_eval_count={"mismatch": 99, "predict": 100}.get(case, 32000),
                eval_count=768 if case == "mismatch" else 769,
            )

        p = r.StrictV14OllamaProposer(
            lambda s, case=case: {
                "reserve": 32001,
                "mismatch": 100,
                "predict": 100,
            }.get(case, 32000),
            send,
        )
        before = j.head_path.read_bytes()
        with pytest.raises(
            (ValueError, TimeoutError),
            match="EVAL_COUNT_OUT_OF_RANGE" if case in ("total", "predict") else None,
        ):
            p.ask(j, "0000", "x", 0, "x", 1, 0.0)
        if case == "reserve":
            assert not calls and j.seq == 0 and not j.path.exists()
            assert j.head_path.read_bytes() == before
            assert p.errors == Counter(generation_reserve_exceeded=1)
        else:
            assert len(calls) == 1 and j.seq == 2
            assert (
                r.parse(j.path.read_bytes().splitlines()[-1])["op"] == "ANOMALY_EVENT"
            )
        assert sum(p.errors.values()) == 1


def sync_archive(rows: list[J], p: J) -> None:
    ev = p["raw_ev_snapshot"]
    for x in rows:
        event = x["payload"]
        if x["op"] != "RPC_EVENT" or (event["arm"], event["task_id"]) != (
            p["arm"],
            p["task_id"],
        ):
            continue
        args = event["rpc_input"]
        if len(args.get("archive", [])) > p["attempt_idx"]:
            args["archive"][p["attempt_idx"]].update(
                public_passed=ev["passed"],
                public_pass_rate=ev["pass_rate"],
                traces=ev["traces"],
                error=ev["error"],
                timeout=ev["timeout"],
            )
            event["input_sha256"] = r.digest(args)


def save_packet(out: Path, report: J, summary: J) -> None:
    """Rebind every container while preserving the deliberately inconsistent evidence."""
    pre = r.read(out / r.PREREG)
    pre.pop("prereg_hash")
    h = pre["prereg_hash"] = r.digest(pre)
    (out / r.PREREG).write_bytes(r.wire(pre))
    summary["prereg_hash"] = h
    for domain, name in r.REPORT.items():
        path = out / name
        body = report if domain == "domain_b" else r.read(path)
        state = body["committed_artifacts"]
        part_path = out / state["partial_file"]
        part = r.read(part_path)
        body["prereg_hash"] = state["prereg_hash"] = part["prereg_hash"] = h
        hp = out / state["wal_head_file"]
        head = r.read(hp)
        head["prereg_hash"] = h
        for s, ref in state["block_wal_files"].items():
            w = hp.parent / ref["file"]
            prev = r.ZERO
            lines = []
            for i, raw in enumerate(w.read_bytes().splitlines(), 1):
                obj = r.parse(raw)
                obj.pop("record_sha256")
                obj.update(seq=i, prev_record_sha256=prev, prereg_hash=h)
                prev = obj["record_sha256"] = r.digest(obj)
                lines.append(r.wire(obj) + b"\n")
            w.write_bytes(b"".join(lines))
            ref.update(
                committed_seq=len(lines),
                committed_byte_len=w.stat().st_size,
                committed_prefix_sha256=r.filehash(w),
                committed_tail_record_sha256=prev,
            )
            head["blocks"][s] = dict(
                file=w.name,
                seq=len(lines),
                byte_len=w.stat().st_size,
                prefix_sha256=r.filehash(w),
                tail_record_sha256=prev,
            )
            cache = state["block_cache_files"][s]
            cp = out / "caches" / domain / cache["file"]
            data = r.read(cp)
            data["prereg_hash"] = h
            cp.write_bytes(r.wire(data))
            cache["sha256"] = r.filehash(cp)
        hp.write_bytes(r.wire(head))
        state["wal_head_sha256"] = r.filehash(hp)
        for key in ("block_wal_files", "block_cache_files", "wal_head_sha256"):
            part[key] = state[key]
        for u in part["units"]:
            k = r.SIZES[domain]
            start = u["block_id"] * k
            u["rows"] = body["arms"][u["arm"]]["per_task"][start : start + k]
        part_path.write_bytes(r.wire(part))
        state["partial_sha256"] = r.filehash(part_path)
        (out / f"{domain}.commit.json").write_bytes(r.wire(state))
        path.write_bytes(r.wire(body))
        summary["reports"][domain] = r.filehash(path)
    (out / r.SUMMARY).write_bytes(r.wire(summary))


def rejected(out: Path, capsys: pytest.CaptureFixture[str], reason: str) -> None:
    capsys.readouterr()
    assert verify(out) == 1
    err = capsys.readouterr().err
    assert reason in err, err


@pytest.mark.parametrize(
    "fault",
    [
        "increase",
        "stop",
        "short",
        "code",
        "score",
        "both",
        "rpc",
        "selected",
        "hit0",
        "hit2",
        "cross",
        "stats",
        "layer",
        "assumption",
        "budget",
        "tle",
        "tamper",
        "orphan",
        "exposure",
        "ledger",
        "helper",
    ],
)
def test_packet_negative(
    tmp_path: Path,
    fault: str,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
) -> None:
    pre, b, summary = packet
    arm = b["arms"]["0000"]
    t = arm["per_task"][0]
    if fault == "increase":
        t["measured_assert_evals"] += 1
    if fault in ("stop", "short"):
        rows = records(tmp_path)
        task = arm["per_task"][int(fault == "stop")]
        p = next(
            x["payload"]
            for x in rows
            if x["op"] == "PUBLIC_EVAL_COMPLETE"
            and x["payload"]["task_id"] == task["task_id"]
        )
        ev = p["raw_ev_snapshot"]
        success = fault == "stop"
        ev.update(passed=int(success), pass_rate=100.0 if success else 0.0)
        ev["traces"][0]["ok"] = success
        a = p["attempt_record"]
        a.update(public_passed=int(success), passed_all_public=success)
        task["attempts"][0] = a
        sync_archive(rows, p)
        rewrite(tmp_path, rows)
    if fault == "code":
        t["hidden_eval"]["evaluated_code_sha256"] = r.ZERO
    if fault == "score":
        t["eval_pass_rate"] = 0.0
    if fault == "both":
        t["hidden_eval"]["timeout"] = True
        rows = records(tmp_path)
        next(x["payload"] for x in rows if x["op"] == "HIDDEN_COMPLETE")[
            "hidden_eval"
        ] = t["hidden_eval"]
        rewrite(tmp_path, rows)
    if fault == "rpc":
        t["rpc_errors"] = 1
    if fault == "selected":
        t["selected_public_timeout"] = True
    if fault == "hit0":
        t["llm_call_ledger"][0]["cache_hit"] = True
    if fault == "hit2":
        b["arms"]["0110"]["per_task"][0]["llm_call_ledger"][0]["cache_hit"] = False
    if fault == "cross":
        t["llm_call_ledger"][0]["cache_key"] = arm["per_task"][3]["llm_call_ledger"][0][
            "cache_key"
        ]
    if fault == "stats":
        b["comparisons"]["0000"]["exact_p"] = 0.001
    if fault == "layer":
        summary["official_m2_spec_0_5_achieved"] = True
    if fault == "assumption":
        del summary["statistical_assumptions"]
    if fault == "budget":
        arm["total_reserved_assert_units"] += 1
    if fault == "tle":
        arm["total_hidden_timeouts"] = 1
    if fault == "helper":
        t["injected_helpers_sha256"] = r.ZERO
    if fault in ("tamper", "orphan"):
        p = (
            tmp_path
            / "caches/domain_b"
            / b["committed_artifacts"]["block_cache_files"]["0"]["file"]
        )
        obj = r.read(p)
        if fault == "tamper":
            next(iter(obj["entries"].values()))["response_text"] = "wrong"
        else:
            obj["entries"]["bad"] = {}
        p.write_bytes(r.wire(obj))
    if fault == "exposure":
        del summary["past_inference_non_exposure_status"]
    if fault == "ledger":
        pre["past_ledger_audit"]["hits"] = 1
        (tmp_path / r.PREREG).write_bytes(r.wire(pre))
    save_packet(tmp_path, b, summary)
    rejected(
        tmp_path,
        capsys,
        {
            "increase": "measured_assert_evals",
            "stop": "late stop:",
            "short": "early stop:",
            "code": "evaluated_code_sha256",
            "score": "eval_pass_rate",
            "both": "hidden_eval task",
            "rpc": "rpc_errors",
            "selected": "selected_public_timeout",
            "hit0": "cache_hit",
            "hit2": "cache_hit",
            "cross": "BLOCK_CACHE_MISS",
            "stats": "exact_p",
            "layer": "official_m2_spec_0_5_achieved",
            "assumption": "statistical_assumptions",
            "budget": "total_reserved_assert_units",
            "tle": "total_hidden_timeouts",
            "tamper": "response_sha256",
            "orphan": "cache.WAL",
            "exposure": "past_inference_non_exposure_status",
            "ledger": "mock.fixture",
            "helper": "unexpected helpers",
        }[fault],
    )


@pytest.mark.parametrize(
    "op,mutation",
    [
        (op, m)
        for op in ("LLM", "PUBLIC_EVAL", "HIDDEN")
        for m in ("duplicate", "loss", "edit")
    ],
)
def test_wal_audit(
    tmp_path: Path,
    op: str,
    mutation: str,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, b, summary = packet
    rows = records(tmp_path)
    i = next(i for i, x in enumerate(rows) if x["op"] == op + "_INTENT")
    if mutation == "duplicate":
        rows[i:i] = r.parse(r.wire(rows[i : i + 2]))
    elif mutation == "loss":
        del rows[i : i + 2]
    else:
        rows[i + 1]["payload"][
            {"LLM": "entry", "PUBLIC_EVAL": "attempt_record", "HIDDEN": "hidden_eval"}[
                op
            ]
        ]["bad"] = True
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(
        tmp_path,
        capsys,
        {
            "duplicate": f"duplicate {op}",
            "loss": {
                "LLM": "cache.WAL",
                "HIDDEN": "MISSING_HIDDEN",
                "PUBLIC_EVAL": "MISSING_PUBLIC_EVAL",
            }[op],
            "edit": {
                "LLM": "entry",
                "HIDDEN": "hidden_eval",
                "PUBLIC_EVAL": "attempt_record",
            }[op],
        }[mutation],
    )


@pytest.mark.parametrize(
    "case", ["recount", "reserve", "total", "prompt", "temperature", "predict"]
)
def test_bad_token_numbers(
    tmp_path: Path,
    case: str,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, b, summary = packet
    rows = records(tmp_path)
    rec = next(x for x in rows if x["op"] == "LLM_COMPLETE")["payload"]["entry"]
    old = rec["key"]
    size = {"recount": 100, "reserve": 32001, "total": 32000}.get(
        case, len(rec["rendered_prompt"])
    )
    prompt = r.chat("x" * (size - len(r.chat(""))))
    if case == "temperature":
        prompt = rec["rendered_prompt"]
        rec["temperature"] = 0.55
    prefix, suffix = r.chat("{}").split("{}")
    rec.update(
        rendered_prompt=prompt,
        raw_prompt_sha256=r.sha(prompt[len(prefix) : -len(suffix)]),
        rendered_prompt_sha256=r.sha(prompt),
        pre_truncation_input_tokens=size,
        prompt_eval_count=size,
        eval_count=769 if case in ("total", "predict") else 1,
    )
    if case == "recount":
        rec["prompt_eval_count"] += 1
    meta = {k: rec[k] for k in ("prereg_hash", "domain", "block_id")}
    new = r.digest(
        [meta, rec["task_id"], r.payload(prompt, rec["seed"], rec["temperature"], 768)]
    )
    rec["key"] = rec["cache_key"] = new
    ref = b["committed_artifacts"]["block_cache_files"]["0"]
    cp = tmp_path / "caches/domain_b" / ref["file"]
    cache = r.read(cp)
    del cache["entries"][old]
    cache["entries"][new] = rec
    cp.write_bytes(r.wire(cache))
    for x in rows:
        p = x["payload"]
        if p.get("cache_key") == old:
            p["cache_key"] = new
            if x["op"].startswith("LLM"):
                p.update(
                    temperature=rec["temperature"],
                    rendered_prompt_sha256=r.sha(prompt),
                    pre_truncation_input_tokens=size,
                )
            if "attempt_record" in p:
                p["attempt_record"]["cache_key"] = new
    for body in b["arms"].values():
        for task in body["per_task"]:
            for a, log in zip(task["attempts"], task["llm_call_ledger"], strict=True):
                if a["cache_key"] == old:
                    a["cache_key"] = new
                    log.update(
                        {k: v for k, v in rec.items() if k in log and k != "arm"}
                    )
        body["llm_call_ledger"] = [
            x for t in body["per_task"] for x in t["llm_call_ledger"]
        ]
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(
        tmp_path,
        capsys,
        {
            "temperature": "EXPECTED_TEMPERATURE",
            "prompt": "EXPECTED_PROMPT",
            "total": "EVAL_COUNT_OUT_OF_RANGE",
            "predict": "EVAL_COUNT_OUT_OF_RANGE",
        }.get(case, "tokens: key="),
    )


@pytest.mark.parametrize("module", [r, audit])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_patch_pin(module: Any, index: int) -> None:
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=r.ROOT
        )

    module.dirty_snapshot(git)
    with pytest.raises(ValueError, match="DIRTY_HASH_MISMATCH"):
        module.dirty_snapshot(
            lambda *args: (
                git(*args) + (b"x" if args[-1] == module.DIRTY[index] else b"")
            )
        )


@pytest.mark.parametrize(
    "fault",
    [
        "lost",
        "cut",
        "extra",
        "missing_head",
        "response_sha256",
        "prompt_eval_count",
        "eval_count",
        "generation_reserve_exceeded",
        "rpc_input",
    ],
)
def test_recovery_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    pre = setup(tmp_path)
    m = Mock()
    original = r.Journal.append

    def interrupt(j: r.Journal, op: str, p: J) -> None:
        original(j, op, p)
        if op == "LLM_COMPLETE":
            raise Crash

    with monkeypatch.context() as ctx:
        ctx.setattr(r.Journal, "append", interrupt)
        with pytest.raises(Crash):
            execute(tmp_path, pre, m)
    rows = records(tmp_path)
    path = wal(tmp_path)
    reason = "WAL_TRUNCATED_OR_MISSING"
    if fault == "lost":
        path.unlink()
    elif fault == "cut":
        rewrite(tmp_path, rows[:1], bind=False)
    elif fault == "extra":
        rewrite(tmp_path, rows + r.parse(r.wire(rows[:1])), bind=False)
        assert path.read_bytes().startswith(b"".join(r.wire(x) + b"\n" for x in rows))
        reason = "duplicate RPC"
    elif fault == "missing_head":
        (path.parent / "wal_head.json").unlink()
        reason = "WAL_HEAD_MISMATCH"
    else:
        if fault == "rpc_input":
            rows[0]["payload"]["input_sha256"] = r.ZERO
            reason = "RPC_INPUT_MISMATCH"
        else:
            rows[-1]["payload"]["entry"][fault] = {
                "response_sha256": r.ZERO,
                "prompt_eval_count": 1,
                "eval_count": 769,
                "generation_reserve_exceeded": True,
            }[fault]
            reason = (
                "EVAL_COUNT_OUT_OF_RANGE"
                if fault == "eval_count"
                else "INVALID_CACHED_LLM_ENTRY"
            )
        rewrite(tmp_path, rows)
    with pytest.raises(ValueError, match=reason):
        execute(tmp_path, pre, m, resume=True)
    assert m.calls == Counter(LLM=1)


def test_failure_replay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    class Broken(FakeSession):
        def rpc(self, method: str, args: J, timeout_sec: float) -> J:
            return dict(ok=False, error="failed before crash")

    pre = setup(tmp_path)
    m = Mock()
    with pytest.raises(ValueError, match="generation_reserve_exceeded"):
        execute(tmp_path, pre, m, session=Broken, count=lambda _: 32001)
    assert not m.calls
    assert [x["op"] for x in records(tmp_path)] == ["RPC_EVENT"]
    b = execute(tmp_path, pre, m, resume=True)
    for body in (b, b["arms"]["0000"]):
        assert body["total_rpc_errors"] == 1
        assert body["total_generation_reserve_exceeded"] == 0
    assert (
        b["arms"]["0000"]["per_task"][0]["rpc_trace"][0]["error"]
        == "failed before crash"
    )
    summary = finish(tmp_path, pre, b)
    assert not summary["gates"]["G-V14-2"]
    assert verify(tmp_path) == 0
    b["arms"]["0000"]["total_generation_reserve_exceeded"] = 1
    save_packet(tmp_path, b, summary)
    rejected(tmp_path, capsys, "total_generation_reserve_exceeded")


@pytest.mark.parametrize("kind", ["LLM", "PUBLIC_EVAL", "HIDDEN"])
@pytest.mark.parametrize("mutation", ["missing", "mismatch"])
def test_pair_inputs(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    kind: str,
    mutation: str,
) -> None:
    _, b, summary = packet
    rows = records(tmp_path)
    intent = next(x["payload"] for x in rows if x["op"] == kind + "_INTENT")
    field = {
        "LLM": "seed",
        "PUBLIC_EVAL": "code_sha256",
        "HIDDEN": "evaluated_code_sha256",
    }[kind]
    if mutation == "missing":
        del intent[field]
    else:
        intent[field] = r.ZERO
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(
        tmp_path,
        capsys,
        "INTENT_FIELDS" if mutation == "missing" else "COMPLETE_INPUT_MISMATCH",
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "unknown",
        "duplicate",
        "traces",
        "bad_ok",
        "head",
        "trace",
        "registry",
    ],
)
def test_event_integrity(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    mutation: str,
) -> None:
    _, b, summary = packet
    rows = records(tmp_path)
    reason = "RPC_SEQUENCE"
    if mutation == "missing":
        rows.remove(
            next(x for x in rows if x["payload"].get("rpc_name") == "select_helpers")
        )
    elif mutation == "unknown":
        rows[0]["payload"]["rpc_name"] = "unknown"
        reason = "UNKNOWN_RPC_NAME"
    elif mutation == "duplicate":
        i = next(
            i
            for i, x in enumerate(rows)
            if x["payload"].get("rpc_name") == "on_task_finished"
        )
        rows.insert(i, r.parse(r.wire(rows[i])))
    elif mutation in ("traces", "bad_ok"):
        ev = next(
            x["payload"]["raw_ev_snapshot"]
            for x in rows
            if x["op"] == "PUBLIC_EVAL_COMPLETE"
        )
        ev["traces"][0]["ok"] = False if mutation == "traces" else 1
        reason = (
            "PUBLIC_PASSED_TRACES_MISMATCH"
            if mutation == "traces"
            else "PUBLIC_TRACE_INVALID"
        )
    elif mutation == "trace":
        b["arms"]["0000"]["per_task"][0]["rpc_trace"][0]["ok"] = False
        reason = "RPC_TRACE"
    elif mutation == "registry":
        b["arms"]["0110"]["per_task"][1]["helper_registry_size_before"] = 0
        reason = "REGISTRY_TRANSITION"
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    if mutation == "head":
        wal(tmp_path).write_bytes(
            wal(tmp_path).read_bytes().splitlines(keepends=True)[0]
        )
        reason = "WAL_HEAD_MISMATCH"
    rejected(tmp_path, capsys, reason)


@pytest.mark.parametrize("case", ["live", "measured", "unknown"])
def test_realized(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    _, b, summary = packet
    arms = r.parse(r.wire(b["arms"]))
    for arm in arms.values():
        arm["total_live_calls"] = 12
    assert r.analysis(arms, 3)["exact_equal_realized_consumption_across_arms"]
    key = {
        "live": "live_calls",
        "measured": "measured_assert_evals",
        "unknown": "unknown_assert_eval_runs",
    }[case]
    arms["0110"]["total_" + key] += 1
    assert not r.analysis(arms, 3)["exact_equal_realized_consumption_across_arms"]
    if case != "live":
        # Generate genuine historical snapshots with a short public evaluation.
        class IncompletePublic(Mock):
            seen = 0

            def public(self, code: str, t: J, h: str, timeout_sec: float) -> J:
                ev = super().public(code, t, h, timeout_sec)
                if t["task_id"] == "domain_b-1":
                    self.seen += 1
                    if self.seen == 8:
                        ev.update(
                            traces=[],
                            error="json_error:bad" if case == "unknown" else "",
                        )
                return ev

        tmp_path = tmp_path / "realized"
        pre = setup(tmp_path, 1)
        b = execute(tmp_path, pre, IncompletePublic())
        summary = finish(tmp_path, pre, b)
        task = b["arms"]["0000"]["per_task"][1]
        assert task["measured_assert_evals"] == 7
        assert task["unknown_assert_eval_runs"] == int(case == "unknown")
        assert task["partial_assert_eval_runs"] == int(case == "measured")
        assert verify(tmp_path) == 0
    assert not b["exact_equal_realized_consumption_across_arms"]
    b["exact_equal_realized_consumption_across_arms"] = True
    save_packet(tmp_path, b, summary)
    rejected(tmp_path, capsys, "REALIZED_CONSUMPTION_MISMATCH")


def test_cli_strict(tmp_path: Path, packet: tuple[J, J, J]) -> None:
    pre, _, _ = packet
    assert verify(tmp_path) == 0
    assert (
        audit.main(
            [
                "--summary",
                str(tmp_path / r.SUMMARY),
                "--prereg",
                str(tmp_path / r.PREREG),
                "--expected-summary-sha256",
                r.filehash(tmp_path / r.SUMMARY),
            ]
        )
        == 1
    )
    with pytest.raises(OSError):
        r.publish(tmp_path / r.SUMMARY, {})
    with pytest.raises(ValueError):
        execute(tmp_path, pre, Mock())


def test_mock_boundary_and_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "sandbox_outputs" / "fixture"
    pre = setup(out)
    report = execute(out, pre, Mock())
    summary = finish(out, pre, report)
    with monkeypatch.context() as ctx:
        ctx.setattr(audit, "ROOT", tmp_path)
        assert verify(out) == 1
        error = capsys.readouterr().err
        assert "mock.output_path" in error and str(out) in error
    assert verify(out) == 0
    report["arms"]["0000"]["per_task"][0]["measured_assert_evals"] = 7
    save_packet(out, report, summary)
    assert verify(out) == 1
    error = capsys.readouterr().err
    assert "measured_assert_evals" in error
    assert "expected=1 actual=7" in error


@pytest.mark.parametrize("kind", ["LLM", "PUBLIC_EVAL", "HIDDEN"])
@pytest.mark.parametrize("fault", ["missing", "extra", "different"])
def test_resume_pair(tmp_path: Path, interrupted: Path, kind: str, fault: str) -> None:
    shutil.copytree(interrupted, tmp_path, dirs_exist_ok=True)
    pre = r.read(tmp_path / r.PREREG)
    rows = records(tmp_path)
    intent = next(
        x["payload"]
        for x in rows
        if x["op"] == kind + "_INTENT" and x["payload"]["arm"] == "0110"
    )
    field = "seed" if kind == "LLM" else "timeout_sec"
    if fault == "missing":
        del intent[field]
    elif fault == "extra":
        intent["extra"] = 1
    else:
        intent[field] = 999
    rewrite(tmp_path, rows)
    m = Mock()
    with pytest.raises(
        ValueError,
        match="COMPLETE_INPUT_MISMATCH" if fault == "different" else "INTENT_FIELDS",
    ):
        execute(tmp_path, pre, m, resume=True)
    assert not m.calls


@pytest.mark.parametrize(
    "field",
    [
        "attempts",
        "hidden_eval",
        "rpc_trace",
        "rpc_calls",
        "rpc_errors",
        "anomaly_events",
    ],
)
def test_committed_replay(tmp_path: Path, interrupted: Path, field: str) -> None:
    shutil.copytree(interrupted, tmp_path, dirs_exist_ok=True)
    ptr = tmp_path / "domain_b.commit.json"
    state = r.read(ptr)
    path = tmp_path / state["partial_file"]
    part = r.read(path)
    row = part["units"][0]["rows"][0]
    if field == "attempts":
        row[field][0]["public_passed"] = 0
    elif field == "hidden_eval":
        row[field]["passed_all"] = False
    elif field == "rpc_trace":
        row[field][0]["ok"] = False
    elif field == "anomaly_events":
        row[field].append({"kind": "http_errors"})
    else:
        row[field] += 1
    path.write_bytes(r.wire(part))
    state["partial_sha256"] = r.filehash(path)
    ptr.write_bytes(r.wire(state))
    mock = Mock()
    with pytest.raises(ValueError, match="COMMITTED_UNIT_MISMATCH"):
        execute(tmp_path, r.read(tmp_path / r.PREREG), mock, resume=True)
    assert not mock.calls


@pytest.mark.parametrize("mode", ["resume", "summarize"])
@pytest.mark.parametrize("fault", ["report", "wal", "cache", "graph", "incomplete"])
def test_complete_domain_recheck(
    tmp_path: Path, packet: tuple[J, J, J], mode: str, fault: str
) -> None:
    pre, b, summary = packet
    reason = "REPORT_MISMATCH"
    if fault == "wal":
        rows = records(tmp_path)
        rows[0]["payload"]["input_sha256"] = r.ZERO
        rewrite(tmp_path, rows)
        reason = "RPC_INPUT_MISMATCH"
    if fault == "report":
        b["arms"]["0000"]["total_public_eval_invocations"] += 1
    if fault == "cache":
        ref = b["committed_artifacts"]["block_cache_files"]["0"]
        cp = tmp_path / "caches/domain_b" / ref["file"]
        cache = r.read(cp)
        next(iter(cache["entries"].values()))["response_text"] = "tampered"
        cp.write_bytes(r.wire(cache))
        reason = "cache mismatch"
    if fault == "graph":
        b["m_best_v12_sha256"] = r.ZERO
        reason = "GRAPH_HASH_MISMATCH"
    if fault == "incomplete":
        b["arms"]["0000"]["per_task"].pop()
        reason = "COMMITTED_UNIT_MISMATCH"
    save_packet(tmp_path, b, summary)
    (tmp_path / r.SUMMARY).unlink()
    with pytest.raises(ValueError, match=reason):
        if mode == "resume":
            r.verify_existing(tmp_path, pre, dummy(), len)
        else:
            r.summarize(tmp_path, pre, dummy(), len)
    assert not (tmp_path / r.SUMMARY).exists()


@pytest.mark.parametrize(
    "fault", ["rpc_hash", "selection", "hidden_first", "attempt_order", "task_order"]
)
def test_causal_order(
    tmp_path: Path,
    packet: tuple[J, J, J],
    fault: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, b, summary = packet
    rows = records(tmp_path)
    reason = "WAL_CAUSAL_ORDER"
    if fault == "rpc_hash":
        rows[0]["payload"]["input_sha256"] = r.ZERO
        reason = "RPC_INPUT_MISMATCH"
    elif fault == "selection":
        finish = next(
            x["payload"]
            for x in rows
            if x["payload"].get("rpc_name") == "on_task_finished"
            and x["payload"]["task_id"] == "domain_b-1"
        )
        finish["result"]["selected_idx"] = 0
        reason = "RPC_SELECTION_MISMATCH"
    elif fault == "hidden_first":
        i = next(i for i, x in enumerate(rows) if x["op"] == "HIDDEN_INTENT")
        rows.insert(i + 1, rows.pop(i - 1))
    elif fault == "attempt_order":
        i = next(
            i
            for i, x in enumerate(rows)
            if x["op"] == "LLM_INTENT" and x["payload"]["task_id"] == "domain_b-1"
        )
        rows[i : i + 8] = rows[i + 4 : i + 8] + rows[i : i + 4]
    else:
        ends = [i + 1 for i, x in enumerate(rows) if x["op"] == "HIDDEN_COMPLETE"]
        rows[: ends[1]] = rows[ends[0] : ends[1]] + rows[: ends[0]]
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(tmp_path, capsys, reason)


def test_mock_blob_integrity(
    tmp_path: Path, packet: tuple[J, J, J], capsys: pytest.CaptureFixture[str]
) -> None:
    pre, _, _ = packet
    path = tmp_path / "mock.gguf"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="GGUF_BLOB_MISMATCH"):
        r.summarize(tmp_path, pre, dummy(), len)
    rejected(tmp_path, capsys, "GGUF_BLOB_MISMATCH")


def test_public_tle_separation(tmp_path: Path) -> None:
    class FirstTimeout(Mock):
        def public(self, code: str, t: J, h: str, timeout_sec: float) -> J:
            ev = super().public(code, t, h, timeout_sec)
            if self.calls["PUBLIC_EVAL"] == 1:
                ev.update(
                    timeout=True, traces=[], passed=0, pass_rate=0.0, error="timeout"
                )
            return ev

    class InvalidIndex(FakeSession):
        def rpc(self, method: str, args: J, timeout_sec: float) -> J:
            response = super().rpc(method, args, timeout_sec)
            if method == "on_task_finished":
                response["result"]["selected_idx"] = 999
            return response

    pre = setup(tmp_path)
    b = execute(tmp_path, pre, FirstTimeout(), session=InvalidIndex)
    task = b["arms"]["0000"]["per_task"][0]
    assert task["selected_attempt_idx"] == 1
    assert (
        task["any_attempt_public_timeout"] is True
        and task["selected_public_timeout"] is False
    )
    finish(tmp_path, pre, b)
    assert verify(tmp_path) == 0


@contextlib.contextmanager
def interrupt_wal_fsync(
    monkeypatch: pytest.MonkeyPatch, op: str, arm: str = "0000"
) -> Iterator[None]:
    """Stop inside append immediately after the physical WAL flush."""
    append = r.Journal.append
    fsync = r.os.fsync

    def crash(fd: int) -> None:
        fsync(fd)
        raise Crash

    def inject(j: r.Journal, event: str, payload: J) -> None:
        if event == op and payload["arm"] == arm:
            with monkeypatch.context() as ctx:
                ctx.setattr(r.os, "fsync", crash)
                append(j, event, payload)
        else:
            append(j, event, payload)

    with monkeypatch.context() as ctx:
        ctx.setattr(r.Journal, "append", inject)
        with pytest.raises(Crash):
            yield


@pytest.mark.parametrize(
    "op", ["LLM_COMPLETE", "PUBLIC_EVAL_COMPLETE", "HIDDEN_COMPLETE", "RPC_EVENT"]
)
def test_wal_fsync_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    pre = setup(tmp_path, 1)
    m = Mock()
    rpc_calls: list[str] = []

    class CountingSession(FakeSession):
        def rpc(self, method: str, args: J, timeout_sec: float) -> J:
            rpc_calls.append(method)
            return super().rpc(method, args, timeout_sec)

    arm = "0000" if op == "RPC_EVENT" else "0110"
    with interrupt_wal_fsync(monkeypatch, op, arm):
        execute(tmp_path, pre, m, session=CountingSession)
    path = wal(tmp_path)
    before = path.read_bytes()
    rows = records(tmp_path)
    assert rows[-1]["op"] == op and rows[-1]["payload"]["arm"] == arm
    hp = path.parent / "wal_head.json"
    old = r.read(hp)
    if op == "RPC_EVENT":
        assert old["blocks"] == {} and len(rows) == 1
    else:
        assert old["blocks"]["0"]["seq"] == len(rows) - 1
        assert rows[-2]["op"] == op.replace("COMPLETE", "INTENT")
    temps = {"wal_head.json.tmp": b"{", "wal_head.json.123.tmp": b"forged"}
    for name, data in temps.items():
        (hp.parent / name).write_bytes(data)
    writes: list[J] = []
    publish = r.publish

    def observe(p: Path, obj: J, replace: bool = False) -> None:
        if p == hp and not writes:
            assert replace and path.read_bytes() == before
            writes.append(obj["blocks"]["0"].copy())
        publish(p, obj, replace)

    with monkeypatch.context() as ctx:
        ctx.setattr(r, "publish", observe)
        b = execute(tmp_path, pre, m, resume=True, session=CountingSession)
    assert writes == [
        {
            "file": path.name,
            "seq": len(rows),
            "byte_len": len(before),
            "prefix_sha256": r.sha(before),
            "tail_record_sha256": rows[-1]["record_sha256"],
        }
    ]
    assert path.read_bytes().startswith(before)
    for name, data in temps.items():
        assert not (hp.parent / name).exists()
        assert [
            p.read_bytes()
            for p in (tmp_path / "uncommitted_orphans/domain_b").glob("*_" + name)
        ] == [data]
    final = records(tmp_path)
    assert m.calls == Counter(
        x["op"].removesuffix("_COMPLETE")
        for x in final
        if x["op"].endswith("_COMPLETE")
    )
    assert rpc_calls == [
        x["payload"]["rpc_name"] for x in final if x["op"] == "RPC_EVENT"
    ]
    finish(tmp_path, pre, b)
    assert verify(tmp_path) == 0


@pytest.mark.parametrize(
    "op,fault,reason",
    [
        ("LLM_INTENT", "pending", "AMBIGUOUS_IN_FLIGHT_LLM_CALL"),
        ("PUBLIC_EVAL_INTENT", "pending", "AMBIGUOUS_IN_FLIGHT_PUBLIC_EVAL"),
        ("HIDDEN_INTENT", "pending", "AMBIGUOUS_IN_FLIGHT_HIDDEN_EVAL"),
        ("LLM_COMPLETE", "torn", "WAL_HEAD_MISMATCH"),
        ("PUBLIC_EVAL_COMPLETE", "json", "Expecting"),
        ("HIDDEN_COMPLETE", "chain", "WAL chain"),
        ("LLM_COMPLETE", "entry", "INVALID_CACHED_LLM_ENTRY"),
        ("PUBLIC_EVAL_COMPLETE", "rate", "PUBLIC_PASS_RATE"),
        ("PUBLIC_EVAL_COMPLETE", "assert_src", "PUBLIC_ASSERT_SRC"),
        ("HIDDEN_COMPLETE", "bool", "HIDDEN_BOOL_INVALID"),
        ("HIDDEN_COMPLETE", "pass_error", "HIDDEN_PASS_WITH_ERROR"),
        ("HIDDEN_COMPLETE", "error_type", "HIDDEN_ERROR_INVALID"),
        ("HIDDEN_COMPLETE", "pass_timeout", "HIDDEN_PASS_TIMEOUT"),
        ("RPC_EVENT", "rpc", "RPC_INPUT_MISMATCH"),
        ("RPC_EVENT", "order", "RPC replay diverged"),
        ("LLM_COMPLETE", "arm", "unexpected WAL arm"),
        ("HIDDEN_COMPLETE", "prefix", "WAL_HEAD_MISMATCH"),
        ("LLM_COMPLETE", "head", "WAL_HEAD_MISMATCH"),
        ("PUBLIC_EVAL_COMPLETE", "missing", "COMPLETE_INPUT_MISMATCH"),
    ],
)
def test_wal_fsync_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, fault: str, reason: str
) -> None:
    pre = setup(tmp_path, 1)
    m = Mock()
    with interrupt_wal_fsync(monkeypatch, op):
        execute(tmp_path, pre, m)
    path = wal(tmp_path)
    hp = path.parent / "wal_head.json"
    rows = records(tmp_path)
    assert rows[-1]["op"] == op
    assert r.read(hp)["blocks"].get("0", {}).get("seq", 0) == len(rows) - 1
    p = rows[-1]["payload"]
    if fault == "torn":
        path.write_bytes(path.read_bytes()[:-1])
    elif fault == "json":
        path.write_bytes(
            b"".join(path.read_bytes().splitlines(keepends=True)[:-1]) + b"{\n"
        )
    elif fault == "head":
        (hp.parent / "wal_head.json.tmp").write_bytes(hp.read_bytes())
        hp.write_bytes(b"{")
    elif fault == "chain":
        rows[-1]["prev_record_sha256"] = r.ZERO
        rows[-1].pop("record_sha256")
        rows[-1]["record_sha256"] = r.digest(rows[-1])
        path.write_bytes(b"".join(r.wire(row) + b"\n" for row in rows))
    elif fault != "pending":
        if fault == "entry":
            p["entry"]["response_sha256"] = r.ZERO
        elif fault == "rate":
            p["raw_ev_snapshot"]["pass_rate"] = 12.5
        elif fault == "assert_src":
            p["raw_ev_snapshot"]["traces"][0]["assert_src"] = "assert False"
        elif fault == "bool":
            p["hidden_eval"]["timeout"] = 0
        elif fault == "pass_error":
            p["hidden_eval"].update(
                passed_all=True, timeout=False, error="AssertionError: failed"
            )
        elif fault == "error_type":
            p["hidden_eval"]["error"] = None
        elif fault == "pass_timeout":
            p["hidden_eval"]["timeout"] = True
        elif fault == "rpc":
            p["input_sha256"] = r.ZERO
        elif fault == "order":
            p["rpc_idx"] = 1
        elif fault == "arm":
            p["arm"] = "0010"
        elif fault == "prefix":
            rows[0]["payload"]["input_sha256"] = r.ZERO
        elif fault == "missing":
            p.pop("code_sha256")
        rewrite(tmp_path, rows, bind=False)
    original = hp.read_bytes(), path.read_bytes(), m.calls.copy()
    with pytest.raises(ValueError, match=reason):
        execute(tmp_path, pre, m, resume=True)
    assert (hp.read_bytes(), path.read_bytes(), m.calls) == original


@pytest.mark.parametrize("module", [r, audit])
def test_untracked_baseline(module: Any) -> None:
    def git(*args: str) -> bytes:
        assert args == ("ls-files", "--others", "--exclude-standard", "--", "*.py")
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=r.ROOT
        )

    assert module.verify_sources(git) == sorted(r.PREEXISTING_UNTRACKED_PY_FILES)
    with pytest.raises(ValueError, match="UNTRACKED_PY_MISMATCH.*helper_extra.py"):
        module.verify_sources(lambda *args: git(*args) + b"helper_extra.py\n")


@pytest.mark.parametrize("reason", ["PUBLIC_PASS_RATE", "PUBLIC_ASSERT_SRC"])
def test_rebound_public_snapshot(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    reason: str,
) -> None:
    pre, b, summary = packet
    rows = records(tmp_path)
    payload = next(x["payload"] for x in rows if x["op"] == "PUBLIC_EVAL_COMPLETE")
    ev = payload["raw_ev_snapshot"]
    if reason == "PUBLIC_PASS_RATE":
        ev["pass_rate"] = 87.5
    else:
        ev["traces"][0]["assert_src"] = "assert True"
    sync_archive(rows, payload)
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(tmp_path, capsys, reason)
    with pytest.raises(ValueError, match=reason):
        r.summarize(tmp_path, pre, dummy(), len)
    (tmp_path / r.REPORT["domain_b"]).unlink()
    m = Mock()
    with pytest.raises(ValueError, match=reason):
        execute(tmp_path, pre, m, resume=True)
    assert not m.calls


def test_forged_reserve_event(
    tmp_path: Path, packet: tuple[J, J, J], capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        r.WAL_ANOMALY_KINDS
        == audit.WAL_ANOMALY_KINDS
        == {
            "http_errors",
            "actual_input_truncations",
            "input_token_count_mismatches",
            "context_total_exceeded",
        }
    )
    pre, b, summary = packet
    rows = records(tmp_path)
    i = next(i for i, x in enumerate(rows) if x["op"] == "LLM_INTENT")
    intent = rows[i]["payload"]
    event = {
        **rows[i],
        "op": "ANOMALY_EVENT",
        "payload": {
            **{k: intent[k] for k in ("arm", "task_id", "llm_step")},
            "kind": "generation_reserve_exceeded",
            "detail": "32001",
        },
    }
    rows.insert(i, event)
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    reason = "DISALLOWED_ANOMALY_EVENT_KIND"
    rejected(tmp_path, capsys, reason)
    with pytest.raises(ValueError, match=reason):
        r.summarize(tmp_path, pre, dummy(), len)
    (tmp_path / r.REPORT["domain_b"]).unlink()
    m = Mock()
    with pytest.raises(ValueError, match=reason):
        execute(tmp_path, pre, m, resume=True)
    assert not m.calls


@pytest.mark.parametrize(
    "fault",
    ["root", "middle", "units", "wal", "cache_missing", "cache_changed", "relinked"],
)
def test_generation_history(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    fault: str,
) -> None:
    pre, b, summary = packet
    path = tmp_path / "domain_b.partial.gen0001.json"
    part = r.read(path)
    reason = "GEN_SNAPSHOT_MISMATCH"
    if fault in ("root", "middle"):
        (
            tmp_path / "domain_b.partial.gen0000.json" if fault == "root" else path
        ).unlink()
        reason = "GEN_MISSING_OR_EXTRA"
    elif fault.startswith("cache"):
        cp = tmp_path / "caches/domain_b" / part["block_cache_files"]["0"]["file"]
        if fault == "cache_missing":
            cp.unlink()
        else:
            cp.write_bytes(b"{}")
        reason = "GEN_CACHE_MISMATCH"
    else:
        if fault == "units":
            part["completed_units"][0][1] = "0110"
        else:
            part["block_wal_files"]["0"]["committed_prefix_sha256"] = r.ZERO
        path.write_bytes(r.wire(part))
        if fault == "relinked":
            state = b["committed_artifacts"]
            for g in state["committed_gen_chain"][2:]:
                parent = r.filehash(path)
                path = tmp_path / f"domain_b.partial.gen{g:04d}.json"
                item = r.read(path)
                item["parent_sha256"] = parent
                path.write_bytes(r.wire(item))
            state.update(parent_sha256=parent, partial_sha256=r.filehash(path))
            (tmp_path / "domain_b.commit.json").write_bytes(r.wire(state))
            report = tmp_path / r.REPORT["domain_b"]
            report.write_bytes(r.wire(b))
            summary["reports"]["domain_b"] = r.filehash(report)
            (tmp_path / r.SUMMARY).write_bytes(r.wire(summary))
    rejected(tmp_path, capsys, reason)
    with pytest.raises(ValueError, match=reason):
        r.summarize(tmp_path, pre, dummy(), len)
    with pytest.raises(ValueError, match=reason):
        r.verify_existing(tmp_path, pre, dummy(), len)
    (tmp_path / r.REPORT["domain_b"]).unlink()
    m = Mock()
    with pytest.raises(ValueError, match=reason):
        execute(tmp_path, pre, m, resume=True)
    assert not m.calls


@pytest.mark.parametrize(
    "fault",
    ["initial", "broken", "sequence", "identity", "chain", "prefix", "cap", "gpu"],
)
def test_vram_fsync_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    pre = setup(tmp_path)
    d = "domain_b"
    log = r.SessionLog(tmp_path, d)
    hp = log.path.with_suffix(".head.json")
    if fault != "initial":
        log.record("start", 123, 0)
    before = hp.read_bytes()

    def interrupt(path: Path, obj: J, replace: bool = False) -> None:
        assert path == hp
        raise Crash

    with monkeypatch.context() as ctx:
        ctx.setattr(r, "publish", interrupt)
        with pytest.raises(Crash):
            log.record(
                "start" if fault == "initial" else "sample",
                9951 if fault == "cap" else 400,
                int(fault == "gpu"),
            )
    data = log.path.read_bytes()
    assert hp.read_bytes() == before and len(data) > r.read(hp)["byte_len"]
    if fault == "initial":
        resumed = r.SessionLog(tmp_path, d, resume=True)
        assert r.read(hp)["prefix_sha256"] == r.sha(data)
        resumed.record("start", 300, 0)
        resumed.record("sample", 500, 0)
        resumed.record("end", 100, 0, True)
        health = r.session_health(tmp_path, d)
        assert health["vram_sessions"][1]["status"] == "RECOVERED_AFTER_CRASH"
        assert health["vram_sessions"][0]["prereg_hash"] == pre["prereg_hash"]
        audit.inspect_device(tmp_path, d, health)
        return
    if fault == "broken":
        log.path.write_bytes(data[:-1])
    elif fault == "prefix":
        log.path.write_bytes(data.replace(b'"vram_mib":123', b'"vram_mib":124'))
    elif fault in ("sequence", "identity", "chain"):
        lines = data.splitlines()
        last = r.parse(lines[-1])
        last[{"sequence": "seq", "identity": "prereg_hash", "chain": "prev"}[fault]] = (
            9 if fault == "sequence" else r.ZERO
        )
        log.path.write_bytes(lines[0] + b"\n" + r.wire(last) + b"\n")
    reason = {
        "broken": "VRAM_TRUNCATED",
        "prefix": "VRAM_HEAD",
        "cap": "VRAM_CAP",
        "gpu": "GPU_PROCESS",
    }.get(fault, "VRAM_CHAIN")
    with pytest.raises(ValueError, match=reason):
        r.SessionLog(tmp_path, d, resume=True)
    assert hp.read_bytes() == before


@pytest.mark.parametrize("peak,gpu", [(9500, 0), (9980, 0), (9500, 1)])
def test_open_session_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peak: int, gpu: int
) -> None:
    pre = setup(tmp_path, 1)
    d = "domain_b"
    m = Mock()
    log = r.SessionLog(tmp_path, d)
    log.record("start", 100, gpu)
    with monkeypatch.context() as crash:

        def stop_before_head(path: Path, obj: J, replace: bool = False) -> None:
            assert path == log.path.with_suffix(".head.json") and obj["seq"] == 2
            raise Crash

        crash.setattr(r, "publish", stop_before_head)
        with pytest.raises(Crash):
            log.record("sample", peak, 0)
    assert r.read(log.path.with_suffix(".head.json"))["seq"] == 1
    run = r.run_domain
    append = r.Journal.append

    def interrupt(j: r.Journal, op: str, p: J) -> None:
        append(j, op, p)
        if op == "HIDDEN_COMPLETE":
            raise Crash

    # No session context manager or end record on this path.
    with monkeypatch.context() as ctx:
        ctx.setattr(r.Journal, "append", interrupt)
        with pytest.raises(Crash):
            run(
                tmp_path,
                d,
                data_for(pre)[d],
                pre,
                r.StrictV14OllamaProposer(len, m.send),
                "dummy",
                session=FakeSession,
                public=m.public,
                hidden=m.hidden,
            )
    original = log.path.read_bytes()
    assert r.parse(original.splitlines()[-1])["status"] == "OPEN"
    assert records(tmp_path)[-1]["op"] == "HIDDEN_COMPLETE"
    with pytest.raises(ValueError, match="VRAM_INCOMPLETE"):
        r.session_health(tmp_path, d)

    def preflight(dev: r.Device, *args: Any) -> tuple[J, dict[str, list[J]]]:
        dev.sample()
        return pre, data_for(pre)

    def offline(
        out: Path,
        domain: str,
        tasks: list[J],
        frozen: J,
        prop: r.StrictV14OllamaProposer,
        best: str,
        resume: bool,
    ) -> J:
        assert resume and domain == d
        return run(
            out,
            domain,
            tasks,
            frozen,
            prop,
            "dummy",
            resume,
            session=FakeSession,
            public=m.public,
            hidden=m.hidden,
        )

    argv = [
        "--mode",
        "run-domain",
        "--domain",
        d,
        "--resume",
        "--out-dir",
        str(tmp_path),
    ]
    with monkeypatch.context() as ctx:
        ctx.setattr(r, "provenance", dict)
        ctx.setattr(r, "blob_hash", lambda path: pre["gguf_blob_sha256"])
        ctx.setattr(r, "tokenizer", lambda path: (len, {}))
        ctx.setattr(
            r,
            "post",
            lambda method, body: (
                {"modelfile": r.GGUF.name} if method == "show" else m.send(body)
            ),
        )
        ctx.setattr(r, "live_preflight", preflight)
        ctx.setattr(r, "run_domain", offline)
        ctx.setattr(r.Device, "release", lambda self: None)
        ctx.setattr(r, "query_gpu_vram_mib", lambda: 7000)
        ctx.setattr(r, "python_gpu_count", lambda: 0)
        if peak > 9950 or gpu:
            reason = "VRAM_CAP" if peak > 9950 else "GPU_PROCESS"
            with pytest.raises(ValueError, match=reason):
                r.main(argv)
            assert log.path.read_bytes() == original
            with pytest.raises(ValueError, match=reason):
                audit.inspect_device(tmp_path, d, {})
            return
        for mem, procs in [(9951, 0), (200, 1)]:
            with monkeypatch.context() as dirty:
                dirty.setattr(r, "query_gpu_vram_mib", lambda mem=mem: mem)
                dirty.setattr(r, "python_gpu_count", lambda procs=procs: procs)
                with pytest.raises(ValueError, match="VRAM_START_UNSAFE"):
                    r.main(argv)
                assert log.path.read_bytes() == original
        assert r.main(argv) == 0
    assert log.path.read_bytes().startswith(original)
    b = r.read(tmp_path / r.REPORT[d])
    assert b["peak_vram_mib"] == peak
    assert b["vram_sessions"][2]["status"] == "RECOVERED_AFTER_CRASH"
    assert b["vram_sessions"][-1]["status"] == "CLOSED"
    assert m.calls == Counter(
        x["op"][:-9] for x in records(tmp_path) if x["op"].endswith("_COMPLETE")
    )
    c = execute(tmp_path, pre, Mock(), "domain_c")
    r.publish(tmp_path / r.REPORT["domain_c"], c)
    summary = r.summarize(tmp_path, pre, data_for(pre), len)
    assert summary["gates"]["G-V14-1"]
    r.publish(tmp_path / r.SUMMARY, summary)
    assert verify(tmp_path) == 0


@pytest.mark.parametrize("end_gpu", [None, 1])
def test_invalid_last_session(tmp_path: Path, end_gpu: int | None) -> None:
    d = "domain_b"
    setup(tmp_path)
    log = r.SessionLog(tmp_path, d)
    log.record("start", 100, 0)
    log.record("sample", 9000, 0)
    if end_gpu is not None:
        log.record("end", 100, end_gpu, True)
        assert r.session_health(tmp_path, d)["python_gpu_after"] == 1
    else:
        with pytest.raises(ValueError, match="VRAM_INCOMPLETE"):
            r.session_health(tmp_path, d)
    with pytest.raises(
        ValueError, match="VRAM_INCOMPLETE" if end_gpu is None else "GPU_PROCESS"
    ):
        audit.inspect_device(tmp_path, d, {})


def test_transfer_health(
    tmp_path: Path, packet: tuple[J, J, J], capsys: pytest.CaptureFixture[str]
) -> None:
    pre, _, _ = packet
    # Reuse B; generate C in a fresh mock directory with recorded failures.
    out = tmp_path / "unhealthy"

    class Failed(FakeSession):
        def rpc(self, method: str, args: J, timeout_sec: float) -> J:
            if method == "on_task_finished":
                return dict(ok=False, error="failed selection")
            return super().rpc(method, args, timeout_sec)

    shutil.copytree(
        tmp_path,
        out,
        ignore=shutil.ignore_patterns(
            "unhealthy", "domain_c*", "*mbppplus*", r.SUMMARY
        ),
    )
    c = execute(out, pre, Mock(), "domain_c", session=Failed)
    r.publish(out / r.REPORT["domain_c"], c)
    summary = r.summarize(out, pre, dummy(), len)
    assert (
        c["comparisons"]["0000"]["delta_eval_acc_pt"] == 0
        and not summary["gates"]["G-V14-4"]
    )
    r.publish(out / r.SUMMARY, summary)
    assert verify(out) == 0
    summary["gates"]["G-V14-4"] = True
    (out / r.SUMMARY).write_bytes(r.wire(summary))
    rejected(out, capsys, "G-V14-4")
    original = r.read(tmp_path / r.REPORT["domain_c"])
    assert r.transfer_gate(pre, original)
    for fault in ("graph", "incomplete", "delta"):
        broken = r.parse(r.wire(original))
        if fault == "graph":
            broken["m_best_v12_sha256"] = r.ZERO
        elif fault == "incomplete":
            broken["arms"]["0110"]["per_task"].pop()
        else:
            broken["comparisons"]["0000"]["delta_eval_acc_pt"] = -3
        assert not r.transfer_gate(pre, broken)


@pytest.mark.parametrize("fault", ["task", "step", "kind", "position"])
def test_resume_anomaly_order(tmp_path: Path, interrupted: Path, fault: str) -> None:
    shutil.copytree(interrupted, tmp_path, dirs_exist_ok=True)
    rows = records(tmp_path)
    i = next(i for i, x in enumerate(rows) if x["payload"]["arm"] == "0110")
    event = r.parse(r.wire(rows[i]))
    event.update(
        op="ANOMALY_EVENT",
        payload=dict(
            arm="0110",
            task_id="domain_b-1" if fault == "task" else "domain_b-0",
            llm_step=int(fault == "step"),
            kind="http_errors" if fault == "kind" else "generation_reserve_exceeded",
            detail="test",
        ),
    )
    rows.insert(i if fault == "position" else i + 1, event)
    rewrite(tmp_path, rows)
    m = Mock()
    reason = "ANOMALY_ORDER" if fault == "kind" else "DISALLOWED_ANOMALY_EVENT_KIND"
    with pytest.raises(ValueError, match=reason):
        execute(tmp_path, r.read(tmp_path / r.PREREG), m, resume=True)
    assert not m.calls


@pytest.mark.parametrize(
    "error,reason",
    [
        ("AssertionError: failed", "HIDDEN_PASS_WITH_ERROR"),
        (" ", "HIDDEN_PASS_WITH_ERROR"),
        (None, "HIDDEN_ERROR_INVALID"),
    ],
)
def test_hidden_pass_rebound_packet(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    error: str | None,
    reason: str,
) -> None:
    pre, report, summary = packet
    d = "domain_b"
    # Only the final unit changes, so every ancestor and parent hash remains valid.
    state = report["committed_artifacts"]
    block, arm = state["completed_units"][-1]
    rows = records(tmp_path, block)
    last = rows[-1]
    assert last["op"] == "HIDDEN_COMPLETE" and last["payload"]["arm"] == arm
    hidden = last["payload"]["hidden_eval"]
    task = report["arms"][arm]["per_task"][-1]
    assert task["hidden_eval"] == hidden
    assert (
        hidden["passed_all"] is True
        and hidden["timeout"] is False
        and hidden["error"] == ""
    )
    hidden["error"] = error
    task["hidden_eval"] = hidden
    # Scores, budgets and timeouts are unchanged. Rebuild all affected containers.
    rewrite(tmp_path, rows, block)
    save_packet(tmp_path, report, summary)
    ptr = r.read(tmp_path / f"{d}.commit.json")
    part = r.checked(tmp_path / ptr["partial_file"], ptr["partial_sha256"])
    audit.inspect_generations(
        tmp_path,
        d,
        pre["prereg_hash"],
        ptr,
        part,
        audit.unit_order(pre["layout"][d], audit.SIZES[d]),
    )
    rejected(tmp_path, capsys, reason)
    with pytest.raises(ValueError, match=reason):
        r.summarize(tmp_path, pre, dummy(), len)
    with pytest.raises(ValueError, match=reason):
        r.task_metrics(task["attempts"], task["selected_attempt_idx"], hidden)


@pytest.mark.parametrize(
    "field,value", [("passed_all", 2), ("passed_all", 1), ("timeout", 0)]
)
def test_invalid_hidden_type(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: int,
) -> None:
    pre, b, summary = packet
    rows = records(tmp_path)
    hidden = next(
        x["payload"]["hidden_eval"] for x in rows if x["op"] == "HIDDEN_COMPLETE"
    )
    hidden[field] = value
    b["arms"]["0000"]["per_task"][0]["hidden_eval"] = hidden
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(tmp_path, capsys, "HIDDEN_BOOL_INVALID")
    with pytest.raises(ValueError, match="HIDDEN_BOOL_INVALID"):
        r.summarize(tmp_path, pre, dummy(), len)
    (tmp_path / r.REPORT["domain_b"]).unlink()
    m = Mock()
    with pytest.raises(ValueError, match="HIDDEN_BOOL_INVALID"):
        execute(tmp_path, pre, m, resume=True)
    assert not m.calls


@pytest.mark.parametrize(
    "fault",
    [
        "entry_point",
        "public_asserts",
        "available_helpers",
        "explore",
        "parent_idx",
        "helper_ids",
    ],
)
def test_rpc_reconstruction(
    tmp_path: Path,
    packet: tuple[J, J, J],
    fault: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, b, summary = packet
    rows = records(tmp_path)
    events = [
        x["payload"]
        for x in rows
        if x["op"] == "RPC_EVENT"
        and x["payload"]["arm"] == "0110"
        and x["payload"]["task_id"] == "domain_b-1"
    ]
    reason = "RPC_TASK_VIEW"
    if fault in ("explore", "parent_idx"):
        action = next(e for e in events if e["rpc_name"] == "select_next_action")
        action["result"][fault] = False if fault == "explore" else None
        reason = "EXPECTED_TEMPERATURE" if fault == "explore" else "EXPECTED_PROMPT"
    elif fault == "helper_ids":
        next(e for e in events if e["rpc_name"] == "select_helpers")["result"][
            "helper_ids"
        ] = []
        reason = "INJECTED_HELPERS"
    else:
        for event in events:
            args = event["rpc_input"]
            view = args["task_view"]
            if fault == "entry_point":
                view["entry_point"] = "forged"
            elif fault == "public_asserts":
                view["public_asserts"] = ["assert False"]
            else:
                view["available_helpers"][0]["signature"] = "forged(x)"
            event["input_sha256"] = r.digest(args)
    rewrite(tmp_path, rows)
    save_packet(tmp_path, b, summary)
    rejected(tmp_path, capsys, reason)


def test_device_initial_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = r.Device(tmp_path, [])
    readings = iter([400, 9450, 300])
    monkeypatch.setattr(r, "query_gpu_vram_mib", lambda: next(readings))
    monkeypatch.setattr(r, "python_gpu_count", lambda: 0)
    monkeypatch.setattr(r.Device, "release", lambda self: None)
    dev.sample("start")
    dev.sample()
    pre = setup(tmp_path)
    dev.bind(tmp_path, list(r.SIZES))
    dev.close()
    for domain in r.SIZES:
        report = r.session_health(tmp_path, domain)
        assert report["peak_vram_mib"] == 9450
        assert all(
            row["prereg_hash"] == pre["prereg_hash"] for row in report["vram_sessions"]
        )
        audit.inspect_device(tmp_path, domain, report)


@pytest.mark.parametrize("peak", [9500, 9980])
def test_device_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peak: int
) -> None:
    setup(tmp_path)
    readings = iter([500, peak, 300, 500, 7000, 300])
    monkeypatch.setattr(r, "query_gpu_vram_mib", lambda: next(readings))
    monkeypatch.setattr(r, "python_gpu_count", lambda: 0)
    monkeypatch.setattr(r.Device, "release", lambda self: None)
    dev = r.Device(tmp_path, ["domain_b"])
    dev.sample("start")
    try:
        if peak > 9950:
            with pytest.raises(r.VRAMCapExceededError):
                dev.sample()
        else:
            dev.sample()
    finally:
        dev.close()
    path = tmp_path / "vram_sessions/domain_b.jsonl"
    first = path.read_bytes()
    dev = r.Device(tmp_path, ["domain_b"])
    dev.sample("start")
    dev.sample()
    dev.close()
    assert path.read_bytes().startswith(first)
    assert r.session_health(tmp_path, "domain_b")["peak_vram_mib"] == peak
    path.write_bytes(first)
    with pytest.raises(ValueError, match="VRAM_HEAD"):
        r.Device(tmp_path, ["domain_b"])


@pytest.mark.parametrize("peak,gpu", [(9500, 0), (9980, 0), (9500, 1)])
def test_session_history(
    tmp_path: Path,
    packet: tuple[J, J, J],
    capsys: pytest.CaptureFixture[str],
    peak: int,
    gpu: int,
) -> None:
    pre, b, _ = packet
    with mock_session(tmp_path, "domain_b", peak, gpu):
        pass
    with mock_session(tmp_path, "domain_b", 7000):
        pass
    b.update(r.session_health(tmp_path, "domain_b"))
    assert b["peak_vram_mib"] == peak
    (tmp_path / r.REPORT["domain_b"]).write_bytes(r.wire(b))
    summary = r.summarize(tmp_path, pre, dummy(), len)
    (tmp_path / r.SUMMARY).write_bytes(r.wire(summary))
    assert summary["gates"]["G-V14-1"] is (not gpu and peak <= 9950)
    if peak > 9950:
        rejected(tmp_path, capsys, "VRAM_CAP")
    elif gpu:
        rejected(tmp_path, capsys, "python_gpu_before")
    else:
        assert verify(tmp_path) == 0
        b["peak_vram_mib"] = 7000
        save_packet(tmp_path, b, summary)
        rejected(tmp_path, capsys, "peak_vram_mib")
        with pytest.raises(ValueError, match="VRAM_REPORT_MISMATCH"):
            r.summarize(tmp_path, pre, dummy(), len)


@pytest.mark.parametrize("fault", ["wal", "cache", "clean"])
def test_main_resume_boundary(
    tmp_path: Path, packet: tuple[J, J, J], monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    pre, b, summary = packet
    if fault == "wal":
        rows = records(tmp_path)
        rows[0]["payload"]["input_sha256"] = r.ZERO
        rewrite(tmp_path, rows)
    if fault == "cache":
        path = (
            tmp_path
            / "caches/domain_b"
            / b["committed_artifacts"]["block_cache_files"]["0"]["file"]
        )
        cache = r.read(path)
        next(iter(cache["entries"].values()))["response_text"] = "bad"
        path.write_bytes(r.wire(cache))
    save_packet(tmp_path, b, summary)
    (tmp_path / r.SUMMARY).unlink()
    (tmp_path / r.REPORT["domain_c"]).unlink()

    class OfflineDevice:
        def __init__(self, out: Path, active: list[str], *, resume: bool) -> None:
            assert resume and active == ["domain_c"]

        def sample(self, phase: str) -> None:
            assert phase == "start"

        def send(self, body: J) -> J:
            raise AssertionError("unexpected HTTP")

        def close(self) -> None:
            pass

    monkeypatch.setattr(r, "Device", OfflineDevice)
    monkeypatch.setattr(r, "provenance", lambda: {})
    monkeypatch.setattr(r, "blob_hash", lambda path: pre["gguf_blob_sha256"])
    monkeypatch.setattr(r, "tokenizer", lambda path: (len, {}))
    monkeypatch.setattr(r, "post", lambda method, body: dict(modelfile=r.GGUF.name))
    monkeypatch.setattr(r, "live_preflight", lambda *args: (pre, dummy()))
    original = r.run_domain
    calls = []

    def observe(out: Path, d: str, *args: Any, **kwargs: Any) -> J:
        calls.append(d)
        if d == "domain_c":
            raise Crash
        return original(out, d, *args, **kwargs)

    monkeypatch.setattr(r, "run_domain", observe)
    argv = ["--mode", "run-all", "--resume", "--out-dir", str(tmp_path)]
    if fault == "clean":
        with pytest.raises(Crash):
            r.main(argv)
        assert calls == ["domain_b", "domain_c"]
    else:
        with pytest.raises(
            ValueError,
            match="RPC_INPUT_MISMATCH" if fault == "wal" else "cache mismatch",
        ):
            r.main(argv)
        assert calls == ["domain_b"]
    assert not (tmp_path / r.SUMMARY).exists()


def test_positive_confirmation_is_not_official(tmp_path: Path) -> None:
    # Fixed synthetic outcomes in block-major arm order, before any metric is computed.
    class Wins(Mock):
        def hidden(self, code: str, t: J, h: str, timeout_sec: float) -> J:
            arm = r.ARMS[(self.calls["HIDDEN"] // 3) % 4]
            self.calls["HIDDEN"] += 1
            return dict(
                passed_all=arm == "0110",
                timeout=False,
                error="" if arm == "0110" else "mock failure",
            )

    pre = setup(tmp_path, 8)
    b = execute(tmp_path, pre, Wins())
    summary = finish(tmp_path, pre, b)
    assert summary["m2_v14_confirmation_pass"] is True
    assert summary["official_m2_spec_0_5_achieved"] is False
    assert summary["official_m2_status"] == "OFFICIAL_M2_NOT_MET"
    assert verify(tmp_path) == 0


def test_legacy_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    past = tmp_path / "sandbox_outputs"
    old = [{"task_id": f"old_{i}"} for i in range(60)]
    train = [{"task_id": f"train_{i}"} for i in range(24)]
    r.publish(
        tmp_path / "data/external_benchmarks/m2_v10_algo/leetcode_train_mh.json", train
    )
    opened = r.sha(r.json.dumps(sorted(r.ids(old))))
    for v in range(10, 14):
        d = past / f"m2_v{v}_evolve" if v != 13 else past / "m2_v13_pure"
        n = 24 if v == 13 else 20
        metrics = {"per_task": train[:n]}
        r.publish(
            d / f"evolver_v{v}_ckpt.json",
            {
                "cache_stage1_path": "cache_stage1_v13",
                "difficulty": "medium",
                "n_train_tasks": n,
                "m0_metrics": metrics,
                "best_metrics": metrics,
            },
        )
        if v == 13:
            continue
        r.publish(
            d / "experiment_prereg.json",
            {"difficulty": "medium", "benchmark": "LeetCodeDataset"},
        )
        tag = f"m2_v{v}_factorial16"
        r.publish(
            past / tag / (tag + "_official_report.json"),
            {
                "sealed_benchmark": "leetcode_mh",
                "n_sealed_tasks": 60,
                "arms": {f"{i:04b}": {"per_task": old} for i in range(16)},
            },
        )
    smoke = past / "m2_v13_smoke"
    smoke.mkdir()
    for i in range(45):
        (smoke / f"{i}.txt").write_text("safe", encoding="utf8")
    for module in (r, audit):
        monkeypatch.setattr(module, "OPENED", opened)
        assert module.history(tmp_path, {"future_1"})["hits"] == 0
        with pytest.raises(ValueError, match="old IDs"):
            module.history(tmp_path, {"old_0"})
    (smoke / "0.txt").write_text("future_1", encoding="utf8")
    for module in (r, audit):
        with pytest.raises(ValueError, match="past hit"):
            module.history(tmp_path, {"future_1"})


@pytest.mark.parametrize("kind", ["LLM", "PUBLIC_EVAL", "HIDDEN"])
def test_resume_between_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    pre = setup(tmp_path)
    m = Mock()
    original = r.Journal.append

    def after(self: r.Journal, event: str, p: J) -> None:
        original(self, event, p)
        if event == kind + "_COMPLETE" and p["arm"] == "0110":
            raise Crash

    with monkeypatch.context() as ctx:
        ctx.setattr(r.Journal, "append", after)
        with pytest.raises(Crash):
            execute(tmp_path, pre, m)
    b = execute(tmp_path, pre, m, resume=True)
    assert m.calls == Counter(
        rec["op"][:-9]
        for block in (0, 1)
        for rec in records(tmp_path, block)
        if rec["op"].endswith("_COMPLETE")
    )
    finish(tmp_path, pre, b)
    assert verify(tmp_path) == 0
