from __future__ import annotations

import ast
import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path

from scripts.m2_core.ir_spec import BudgetLedger, Fault, canonical, digest
from scripts.m2_core.runtime import Episode, Vector
from scripts.m2_b1_sym.adapters import Adapter, REF
from . import b2_selection as sel
from .b2_selection import Data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "sandbox_outputs/m2_b2_v3"
CAL, PIL, MAN, FRO, REP = tuple("b2_v3_"+s+".json" for s in
    ("calib_report", "pilot_report", "manifest", "phase1_frozen", "official_report"))
CALIB_SEEDS = tuple(range(6000, 6016))
SUPPORT_SEEDS = tuple(range(6100, 6108))
QUERY_SEEDS = tuple(range(6200, 6216))
SEARCH_SEEDS = tuple(range(6300, 6310))
CANDIDATES = 256
ROUNDS = 32
BATCH = 8
PILOT_CANDIDATES = 16
PILOT_FACTOR = 16
FILES = sorted(f"scripts/{pkg}/{mod}.py" for pkg, mods in {
    "m2_core": "__init__ ir_spec meta_policy runtime selection wiring_audit",
    "m2_b1_sym": "__init__ adapters",
    "m2_b2": "__init__ macro_search b2_selection isolation run_b2_v3_experiment"
}.items() for mod in mods.split())
MODULES = {p[:-3].replace("/", ".").removesuffix(".__init__") for p in FILES}
VIOLATION, MISMATCH, GATE = "ISOLATION_VIOLATION", "PREREQ_MISSING_OR_HASH_MISMATCH", "PREREQ_GATE_FAILED"


def validate_seeds(groups: tuple[tuple[int, ...], ...]) -> None:
    values = [s for group in groups for s in group]
    if (tuple(map(len, groups)) != (16,8,16,10) or len(set(values)) != 50
            or any(type(x) is not int or x in (0,1,2,100) or 10 <= x <= 39 or 1000 <= x <= 3015
                   or 4000 <= x <= 4309 or 5000 <= x <= 5309 or 7000 <= x <= 7515 or 9000 <= x <= 9399 for x in values)
            or groups != tuple(tuple(range(a,a+n)) for a,n in ((6000,16),(6100,8),(6200,16),(6300,10)))):
        raise Fault("PARITY_BROKEN")


def audit_source(source: str, path: str) -> None:
    macro = path.endswith("macro_search.py")
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [x.name for x in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1:
                raise Fault(VIOLATION)
            pkg = path.rsplit("/",1)[0].replace("/", ".")
            base = (pkg+"." if node.level else "")+(node.module or "")
            if base.rstrip(".") in ("scripts.m2_core","scripts.m2_b1_sym","scripts.m2_b2"):
                names = [base.rstrip(".")+"."+x.name for x in node.names]
            else:
                names = [base]
        for name in names:
            if name not in MODULES and name.split(".")[0] not in sys.stdlib_module_names:
                raise Fault(VIOLATION)
            if macro and name.startswith(("scripts.m2_b1_sym", "scripts.m2_b2.run_", "scripts.m2_b2.isolation")):
                raise Fault(VIOLATION)
        if isinstance(node, ast.Name) and node.id in {"exec","eval","__import__"}:
            raise Fault(VIOLATION)
        if isinstance(node, ast.Attribute) and node.attr == "import_module":
            raise Fault(VIOLATION)
        if macro and "REF_CONTROL_IR" in (getattr(node,"id",None), getattr(node,"attr",None),
                                          getattr(node,"name",None), getattr(node,"value",None)):
            raise Fault(VIOLATION)


def payload() -> Data:
    groups = (CALIB_SEEDS, SUPPORT_SEEDS, QUERY_SEEDS, SEARCH_SEEDS)
    validate_seeds(groups)
    sources: dict[str,str] = {}
    for path in FILES:
        raw = (ROOT/path).read_bytes()
        audit_source(raw.decode("utf-8-sig"), path)
        sources[path] = digest(raw)
    return dict(sources=sources, conditions=dict(
        version="b2_v3", envs=sel.ENVS, REF=REF, arms=sel.ARMS,
        seeds=dict(zip(("calib","support","query","search"), groups, strict=True)),
        budget=dict(candidates=CANDIDATES, rounds=ROUNDS, batch=BATCH, pilot=PILOT_CANDIDATES, factor=PILOT_FACTOR,
                    support=len(SUPPORT_SEEDS), query=len(QUERY_SEEDS), search=len(SEARCH_SEEDS), pilot_seconds=1800, headroom=50),
        macro=dict(cap=4, residual=(2,10), state=(2,10), action=(2,12), coefficient=(-.25,.25),
                   perturb=.5, sigma=(.02,3.), success=.2, rate=.6, random_size_tolerance=1),
        wiring=dict(width=4, info=20, change=.8, jaccard=.5, swap=1., trials=20, state_trials=5,
                    legacy_trials=10, legacy_min_pass_seeds=7, legacy_search_info_min=20),
        selection=dict(worst_gt=0, margins=sel.MARGINS, strong_margin=3),
        B2_ERRORS=sel.ERROR_VALIDITY, priority=sel.ERROR_PRIORITY,
        overall=sel.OVERALL, rules=dict(invalid="invalid comparison or causal error",
        negative="no survivor", passed="winner + both observations + closed loop + state",
        unverified="winner with incomplete evidence"), modes=sel.MODES))


def safe(path: Path) -> None:
    for p in (*reversed(path.parents), path):
        try:
            st = p.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or getattr(st,"st_file_attributes",0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise Fault(VIOLATION)


def save(name: str, data: Data) -> str:
    if name not in (CAL,PIL,MAN,FRO,REP):
        raise Fault(VIOLATION)
    path = OUT/name
    safe(path)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = canonical(data)
    try:
        with path.open("xb") as f:
            f.write(raw)
    except FileExistsError as exc:
        raise Fault(VIOLATION) from exc
    return digest(raw)


def checked(name: str, expected: str | None, prereg: str) -> Data:
    if name not in (CAL,PIL,MAN,FRO,REP):
        raise Fault(VIOLATION)
    safe(OUT/name)
    try:
        raw = (OUT/name).read_bytes()
        if digest(raw) != expected:
            raise Fault(MISMATCH)
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("prereg_hash") != prereg:
            raise Fault(MISMATCH)
        return data
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise Fault(MISMATCH) from exc


def preflight(mode: str, prereg: str, cal: str | None, pilot: str | None) -> None:
    c = checked(CAL, cal, prereg)
    if c.get("headroom_status") != "HEADROOM_CONFIRMED" or c.get("primary_error") != "NONE":
        raise Fault(GATE)
    if mode == "run":
        p = checked(PIL, pilot, prereg)
        if p.get("calib_report_sha256") != cal:
            raise Fault(MISMATCH)
        if (p.get("time_gate") != "PASS" or p.get("track1_parity") is not True
                or p.get("primary_error") != "NONE" or not 0 <= p.get("estimated_seconds", 1801) <= 1800):
            raise Fault(GATE)


class Guard:
    def __init__(self, mode: str):
        if mode not in ("calib","pilot","run"):
            raise Fault(VIOLATION)
        self.mode = mode
        self.allowed = CALIB_SEEDS if mode == "calib" else SUPPORT_SEEDS

    def check(self, seed: int) -> None:
        if type(seed) is not int or seed not in self.allowed:
            raise Fault(VIOLATION)

    def unlock(self, manifest: str, frozen: str, prereg: str) -> Data:
        if self.mode != "run" or self.allowed != SUPPORT_SEEDS:
            raise Fault(VIOLATION)
        m = checked(MAN, manifest, prereg)
        f = checked(FRO, frozen, prereg)
        keys = {f"{arm}/{e}/{s}" for arm in sel.ARMS for e in sel.ENVS for s in SEARCH_SEEDS}
        if (f.get("manifest_sha256") != manifest or digest(canonical(m.get("prereg_payload"))) != prereg
                or set(f.get("candidates", {})) != keys or set(m.get("wiring", {})) != set(sel.ARMS)):
            raise Fault(MISMATCH)
        for key, row in f["candidates"].items():
            if digest(canonical(row["ir"])) != row["sha256"] or m["best"][key] != row["sha256"]:
                raise Fault(MISMATCH)
        self.allowed = QUERY_SEEDS
        return f["candidates"]


class GuardedAdapter(Adapter):
    def __init__(self, e: str, guard: Guard):
        super().__init__(e)
        self.guard = guard

    def episode(self, policy: Callable[[Vector,int],float], seed: int, ledger: BudgetLedger,
                record: bool = False) -> Episode:
        self.guard.check(seed)
        return super().episode(policy, seed, ledger, record)

    def baseline(self, seed: int, action: float | None, costs: BudgetLedger) -> float:
        self.guard.check(seed)
        return super().baseline(seed, action, costs)
