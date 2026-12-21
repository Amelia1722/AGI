from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from math import exp
from random import Random
from statistics import fmean
from typing import NamedTuple

from scripts.m2_core import ir_spec as ir, meta_policy as mp, runtime as rt, wiring_audit as wa
from .b2_selection import ABL, EVO, STATIC, Data

CANDIDATES = 256
PILOT_CANDIDATES = 16
SUPPORT_LEN = 8
LEGACY_TRIALS = 10
LEGACY_MIN_PASS_SEEDS = 7
LEGACY_SEARCH_INFO_MIN = 20
BUDGET_FIELDS = tuple(ir.BudgetLedger().__dict__.keys())


def _merge_budget(dst: ir.BudgetLedger, src: ir.BudgetLedger) -> None:
    for key in BUDGET_FIELDS:
        setattr(dst, key, getattr(dst, key) + getattr(src, key))


LOCAL, STRUCT, RES, STATE = "LOCAL_TUNE", "STRUCT_EXPLORE", "RESIDUAL_GRAFT", "COADAPT_STATE_GRAFT"
MACROS = (RES, STATE)
METRICS = ("registered", "empty_rounds", "opportunities", "empty_fallback", "size_fallback", "applied", "success")
type Library = dict[Motif, float]
type Libraries = dict[str, Library]


class ResidualMeta(NamedTuple):
    eligible: bool
    node_count: int
    delta: float


class StateMeta(NamedTuple):
    eligible: bool
    slot_idx: int
    state_node_count: int
    action_node_count: int
    delta: float


@dataclass(frozen=True)
class Motif:
    action: mp.Term
    slot: int = -1
    update: mp.Term | None = None


def fingerprint(obj: Motif | ir.Block) -> str:
    return ir.digest(ir.canonical(asdict(obj)))


def size(t: mp.Term) -> int:
    return sum(1 for _ in mp.paths(t))


def random_tree(n: int, r: Random, d: int, slot: int = -1) -> mp.Term:
    if n == 1:
        if slot >= 0:
            return mp.inp(slot)
        return mp.inp(r.randrange(4)) if r.random() < .5 else mp.num(r.uniform(-3, 3))
    if n == 3 and slot < 0 and r.random() < .5:
        return mp.axis(r.randrange(d))
    if n == 2 or r.random() < .2:
        return mp.term(r.choice(("abs", "let")), random_tree(n-1, r, d, slot))
    k = r.randrange(1, n-1)
    args = [random_tree(k, r, d, slot), random_tree(n-1-k, r, d)]
    r.shuffle(args)
    return mp.term(r.choice(("add","sub","mul","safe_div","max","min")), *args)


def random_motif(meta: ResidualMeta | StateMeta, r: Random, d: int) -> Motif:
    if not meta.eligible:
        raise ValueError("ineligible")
    if isinstance(meta, ResidualMeta):
        return Motif(random_tree(meta.node_count, r, d))
    return Motif(random_tree(meta.action_node_count, r, d, meta.slot_idx), meta.slot_idx,
                 random_tree(meta.state_node_count, r, d))


@dataclass
class Books:
    libs: Libraries = field(default_factory=lambda: {k: {} for k in MACROS})
    registered: set[str] = field(default_factory=set)
    counts: dict[str, Counter[str]] = field(default_factory=lambda: {
        k: Counter(dict.fromkeys(METRICS, 0)) for k in MACROS})

    def keep(self, key: str, m: Motif, delta: float) -> None:
        lib = self.libs[key]
        if m in lib:
            lib[m] = max(lib[m], delta)
            return
        if len(lib) == 4:
            weak = min(lib, key=lib.__getitem__)
            if lib[weak] >= delta:
                return
            del lib[weak]
        lib[m] = delta
        self.registered.add(fingerprint(m))
        self.counts[key]["registered"] += 1

    def observe(self, arm: str, g: mp.Genome, delta: float, rng: Random, d: int) -> None:
        if arm == STATIC or delta <= 0:
            return
        # Only this common eligibility scanner sees the source genome.
        for _, t in mp.paths(g[6]):
            if t.kind != "S":
                continue
            nodes = [x for _, x in mp.paths(t)]
            n = len(nodes)
            if not 2 <= n <= 12:
                continue
            if n <= 10:
                m = random_motif(ResidualMeta(True, n, delta), rng, d) if arm == ABL else Motif(t)
                self.keep(RES, m, delta)
            for i in range(4):
                if mp.inp(i) not in nodes or g[i] == mp.inp(i):
                    continue
                k = size(g[i])
                if 2 <= k <= 10:
                    data = StateMeta(True, i, k, n, delta)
                    pair = random_motif(data, rng, d) if arm == ABL else Motif(t, i, g[i])
                    self.keep(STATE, pair, delta)


def free_slot(g: mp.Genome, r: Random) -> int:
    refs = {x for _, x in mp.paths(g[6])}
    for i in range(4):
        if g[i] == mp.inp(i) and mp.inp(i) not in refs:
            return i
    return r.randrange(4)


def seed_state(p: mp.Genome, r: Random, d: int) -> mp.Genome:
    k = free_slot(p, r)
    out = list(p)
    t = mp.edit(p, r, d)[6]
    out[k] = t if t != mp.inp(k) else mp.grow(r, d, 1)
    out[6] = mp.term("add", p[6], mp.inp(k))
    try:
        mp.lower(tuple(out))
    except ir.SizeLimitExceeded:
        out = list(mp.genome(mp.term("add", mp.inp(k), mp.inp(k))))
        out[k] = mp.grow(r, d, 1)
    return tuple(out)


@dataclass(frozen=True)
class Child:
    g: mp.Genome
    parent: int | None
    tune: bool = False
    motif: Motif | None = None
    before: object = None
    fallback: str = ""


def graft(p: mp.Genome, j: int, m: Motif, r: Random, sigma: float, d: int) -> Child:
    before = r.getstate()
    out = list(p)
    t = m.action
    if m.update is not None:
        k = free_slot(p, r)
        out[k], t = mp.redirect((m.update, t), mp.inp(m.slot), mp.inp(k))
    out[6] = mp.term("add", p[6], mp.term("mul", mp.num(r.choice((-.25, .25))), t))
    tune = r.random() < .5
    g = mp.perturb(tuple(out), r, sigma) if tune else tuple(out)
    try:
        mp.lower(g)
    except ir.SizeLimitExceeded:
        if m.update is None:
            return Child(mp.perturb(p, r, sigma), j, True, fallback="size")
        small = (*g[:6], g[6].args[1].args[1])
        try:
            mp.lower(small)
            return Child(small, j, tune, fallback="size")
        except ir.SizeLimitExceeded:
            return Child(seed_state(p, r, d), j, fallback="size")
    return Child(g, j, tune, m, before)


def batch(arm: str, history: list[mp.Genome], signal: wa.Scores, libs: Libraries,
          r: Random, sigma: float, d: int, ledger: ir.BudgetLedger) -> list[tuple[str, Child]]:
    order = mp.rank(signal)
    families = (LOCAL, STRUCT)*4 if arm == STATIC else (LOCAL, STRUCT, RES, STATE)*2

    def explore(empty: str = "") -> Child:
        op = r.randrange(3)
        if op == 2:
            return Child(mp.fresh(r, d), None, fallback=empty)
        match r.randrange(3):
            case 0:
                j = r.choice(order[:4])
            case 1:
                j = r.choice(list({history[i]: i for i in reversed(order[:32])}.values()))
            case _:
                j = min(r.sample(order, 4), key=order.index)
        mate = history[r.choice(order[:8])] if op else None
        return Child(mp.edit(history[j], r, d, mate=mate), j, fallback=empty)

    def one(f: str) -> Child:
        ledger.synthesized_candidates += 1
        if isinstance(ledger, rt.SearchLedger):
            ledger.unfinished_candidates += 1
        if f == STRUCT:
            return explore()
        if f == RES and not libs[f]:
            return explore("empty")
        j = order[0] if r.random() < .5 else r.choice(order[:4])
        p = history[j]
        if f == LOCAL:
            if mp.scalar_constants(p):
                return Child(mp.perturb(p, r, sigma), j, True)
            return Child(mp.edit(p, r, d), j)
        if not libs[f]:
            return Child(seed_state(p, r, d), j, fallback="empty")
        return graft(p, j, r.choice(list(libs[f])), r, sigma, d)

    return [(f, one(f)) for f in families]


def dependent(rows: list[tuple[str, Child]]) -> list[tuple[int, str]]:
    return [(c.parent, fingerprint(mp.lower(c.g))) for _, c in rows if c.parent is not None]


def swap(c: Child, parent: mp.Genome, sigma: float, d: int, costs: ir.BudgetLedger) -> bool:
    m = c.motif
    if m is None or c.parent is None:
        return False
    # A type- and size-preserving distinct unary chain, independent of later slots.
    t = mp.inp(m.slot if m.update is not None else 0)
    for _ in range(size(m.action)-1):
        t = mp.term("abs", t)
    if t == m.action:
        t = mp.term("let", t.args[0])
    probe = Motif(t, m.slot, m.update)
    if fingerprint(probe) == fingerprint(m):
        return False
    r = Random("replay")
    hashes: list[str] = []
    for motif in (m, probe):
        r.setstate(c.before)
        costs.synthesized_candidates += 1
        alt = graft(parent, c.parent, motif, r, sigma, d)
        if alt.fallback:
            return False
        hashes.append(fingerprint(mp.lower(alt.g)))
    return hashes[0] == fingerprint(mp.lower(c.g)) and hashes[0] != hashes[1]


@dataclass
class Trace:
    candidates: list[ir.Block]
    truth: wa.Scores
    selected: int
    books: Books
    snapshots: int
    info: Counter[str]
    changed: Counter[str]
    swaps: dict[str, bool]

    @property
    def best(self) -> ir.Block:
        return self.candidates[self.selected]


def search(arm: str, a: rt.DomainAdapter, seeds: tuple[int, ...], seed: int,
           costs: rt.SearchLedger, n: int | None = None, condition: str = "NORMAL",
           replay: ir.BudgetLedger | None = None, check_state: bool = False) -> Trace:
    if n is None:
        n = CANDIDATES
    if arm not in (STATIC, ABL, EVO) or n not in (PILOT_CANDIDATES, CANDIDATES) or len(seeds) != SUPPORT_LEN:
        raise ir.Fault("PARITY_BROKEN")
    d = a.obs_dim
    r, mr = Random(seed), Random(f"macro:{seed}")
    history: list[mp.Genome] = []
    blocks: list[ir.Block] = []
    truth: list[float] = []
    books = Books()
    info: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    swaps: dict[str, bool] = {}
    sigma = 1.
    snapshots = 0
    for step in range(n//8):
        if step == 0:
            costs.synthesized_candidates += 8
            costs.unfinished_candidates += 8
            rows = [("INIT", Child(mp.fresh(r, d), None)) for _ in range(8)]
        else:
            signal = wa.transform(tuple(truth), condition)
            before = r.getstate()
            snapshots += 1
            rows = batch(arm, history, signal, books.libs, r, sigma, d, costs)
            if arm != STATIC:
                for key in MACROS:
                    books.counts[key]["empty_rounds"] += int(not books.libs[key])
            if replay is not None:
                for ctrl in wa.CONTROLS:
                    if wa.informative_case(signal, ctrl, 4):
                        info[ctrl] += 1
                        alt_rng = Random(seed)
                        alt_rng.setstate(before)
                        other = batch(arm, history, wa.transform(signal, ctrl), books.libs,
                                      alt_rng, sigma, d, replay)
                        changed[ctrl] += int(dependent(other) != dependent(rows))
                for key, child in rows:
                    if child.motif is None or child.parent is None:
                        continue
                    targets = [k for k in ("any", "state") if k not in swaps and
                               (k == "any" or (check_state and key == STATE))]
                    if targets:
                        ok = swap(child, history[child.parent], sigma, d, replay)
                        swaps.update(dict.fromkeys(targets, ok))
        for _, c in rows:
            try:
                b = mp.lower(c.g)
                score = fmean(rt.evaluate(b, a, s, costs).reward for s in seeds)
            except ir.InvalidCandidateFault:
                costs.invalid_candidates += 1
                raise
            costs.evaluated_candidates += 1
            costs.unfinished_candidates -= 1
            history.append(c.g)
            truth.append(score)
            blocks.append(b)
        if step:
            # Only the transformed feedback can drive extraction and adaptation.
            scores = wa.transform(tuple(truth), condition)
            tuned: list[bool] = []
            for i, (key, c) in enumerate(rows):
                delta = scores[i-8]-scores[c.parent] if c.parent is not None else 0.
                if c.tune:
                    tuned.append(delta > 0)
                if key in MACROS:
                    counts = books.counts[key]
                    counts["opportunities"] += int(c.fallback != "empty")
                    counts[c.fallback+"_fallback" if c.fallback else "applied"] += 1
                    counts["success"] += int(not c.fallback and delta > 0)
                books.observe(arm, c.g, delta, mr, d)
            if tuned:
                sigma = min(3., max(.02, sigma*exp(.6*(fmean(tuned)-.2))))
    costs.check_balance()
    rt.parity(costs, n, len(seeds))
    if costs.evaluated_candidates != n:
        raise ir.Fault("PARITY_BROKEN")
    return Trace(blocks, tuple(truth), mp.rank(wa.transform(tuple(truth), condition))[0],
                 books, snapshots, info, changed, swaps)


def boundary(n: int, diff: int) -> str:
    if n < 20:
        return "WIRING_INSUFFICIENT_INFO"
    return "WIRING_PASS" if diff/n >= .80 else "WIRING_FAIL"


def distance(a: set[str], b: set[str]) -> float:
    return 1-len(a & b)/len(a | b) if a or b else 0.


def macro_pass(arm: str, rows: list[Data], oscillator: bool) -> bool:
    if arm == STATIC:
        return True
    if len(rows) != 10 or not all(row["swaps"].get("any") is True for row in rows):
        return False
    if oscillator:
        states = [row["swaps"]["state"] for row in rows if "state" in row["swaps"]]
        if len(states) < 5 or not all(states):
            return False
    return arm != EVO or (all(row["normal_size"] for row in rows) and
                           all(fmean(row["distance"][k] for row in rows) >= .5 for k in wa.CONTROLS))


def aggregate_legacy_cells(cells: list[Data], envs: tuple[str, ...], search_seeds: tuple[int, ...],
                           feedback: bool) -> tuple[str, dict[str, Data]]:
    processes = ("SEARCH_WIRING", "FINAL_WIRING") if feedback else ("FINAL_WIRING",)
    groups: dict[tuple[str, str, str], list[Data]] = {
        (e, p, c): [] for e in envs for p in processes for c in wa.CONTROLS}
    registered = set(search_seeds)
    failed = len(registered) != len(search_seeds) or len(search_seeds) > LEGACY_TRIALS
    inconclusive = len(search_seeds) < LEGACY_TRIALS
    for row in cells:
        key = row.get("env"), row.get("process"), row.get("control")
        info, diff = row.get("informative_count"), row.get("diff_count")
        if (key not in groups or type(row.get("seed")) is not int or row["seed"] not in registered
                or type(info) is not int or type(diff) is not int or not 0 <= diff <= info):
            return "WIRING_FAIL", {}
        failed |= row.get("status") != ("CELL_PASS" if diff else "CELL_INCONCLUSIVE") or (info > 0 and diff == 0)
        groups[key].append(row)
    summary: dict[str, Data] = {}
    for (e, process, control), rows in groups.items():
        failed |= len(rows) != len(search_seeds) or {r["seed"] for r in rows} != registered
        passed = sum(r.get("status") == "CELL_PASS" for r in rows)
        total = sum(r["informative_count"] for r in rows)
        summary[f"{e}/{process}/{control}"] = dict(pass_count=passed, informative_total=total)
        inconclusive |= passed < LEGACY_MIN_PASS_SEEDS or (
            process == "SEARCH_WIRING" and total < LEGACY_SEARCH_INFO_MIN)
    return ("WIRING_FAIL" if failed else "WIRING_INCONCLUSIVE" if inconclusive else "WIRING_PASS"), summary


def audit(arm: str, adapters: dict[str, rt.DomainAdapter], support: tuple[int, ...],
          seeds: tuple[int, ...], ledger: ir.BudgetLedger, expected: dict[tuple[str, int], Data],
          oscillator: str) -> Data:
    if arm in (mp.RANDOM, mp.SA):
        feedback = arm in wa.FEEDBACK
        data: dict[str, dict[str, list[wa.Trace]]] = {}
        cells: list[Data] = []

        def replay_legacy(a: rt.DomainAdapter, seed: int, condition: str) -> wa.Trace:
            costs = ir.BudgetLedger()
            try:
                return wa.search(arm, a, support, seed, costs, n=CANDIDATES, condition=condition)
            finally:
                _merge_budget(ledger, costs)

        for e, a in adapters.items():
            data[e] = {k: [] for k in ("NORMAL", *wa.CONTROLS)}
            for seed in seeds:
                for k in ("NORMAL",) if feedback else ("NORMAL", *wa.CONTROLS):
                    data[e][k].append(replay_legacy(a, seed, k))
                trace = data[e]["NORMAL"][-1]
                mismatch = fingerprint(trace.best) != expected[e, seed]["sha256"]
                if not feedback:
                    mismatch |= any(trace.candidates != data[e][c][-1].candidates for c in wa.CONTROLS)
                for row in wa.inspect_trace(arm, trace, a, seed, ledger):
                    cell = dict(row, env=e, seed=seed)
                    if mismatch:
                        cell["status"] = "CELL_FAIL"
                    cells.append(cell)
                    if cell["control"] == "NORMAL" and cell["status"] == "CELL_FAIL":
                        return dict(wiring="WIRING_FAIL", cells=cells, group_summary={}, effect="NOT_RUN",
                                    effects=None, eligible=False, macro="NOT_APPLICABLE")
        wiring, summary = aggregate_legacy_cells(cells, tuple(adapters), seeds, feedback)
        result: Data = dict(wiring=wiring, cells=cells, group_summary=summary, effect="NOT_RUN",
                            effects=None, eligible=False, macro="NOT_APPLICABLE")
        if wiring == "WIRING_PASS":
            if feedback:
                for e, a in adapters.items():
                    for c in wa.CONTROLS:
                        for seed in seeds:
                            data[e][c].append(replay_legacy(a, seed, c))
            results = {e: wa.effects(rows, feedback) for e, rows in data.items()}
            ok = all(r["passed"] for r in results.values())
            result.update(effects=results, eligible=ok, effect="EFFECT_PASS" if ok else "EFFECT_FAIL")
        return result
    by_env: Data = {}
    wired = effective = True
    for e, a in adapters.items():
        rows: list[Data] = []
        info: Counter[str] = Counter()
        diff: Counter[str] = Counter()
        measures: dict[str, list[tuple[float, float]]] = {k: [] for k in ("NORMAL", *wa.CONTROLS)}
        for seed in seeds:
            traces: dict[str, Trace] = {}
            for k in measures:
                costs = rt.SearchLedger()
                try:
                    t = search(arm, a, support, seed, costs, n=CANDIDATES, condition=k,
                               replay=ledger if k == "NORMAL" else None, check_state=e == oscillator)
                finally:
                    _merge_budget(ledger, costs)
                traces[k] = t
                measures[k].append((max(t.truth), t.truth[t.selected]))
            normal = traces["NORMAL"]
            exp_row = expected[e, seed]
            match = (normal.snapshots == 31 and fingerprint(normal.best) == exp_row["sha256"]
                     and list(map(fingerprint, normal.candidates)) == exp_row["hashes"])
            wired &= match
            info.update(normal.info)
            diff.update(normal.changed)
            sets = {k: t.books.registered for k,t in traces.items()}
            rows.append(dict(seed=seed, matched=match, snapshots=normal.snapshots, swaps=normal.swaps,
                             normal_size=len(sets["NORMAL"]), libraries={k: sorted(v) for k,v in sets.items()},
                             distance={k: distance(sets["NORMAL"], sets[k]) for k in wa.CONTROLS}))
        cells = {k: dict(informative=info[k], changed=diff[k], status=boundary(info[k], diff[k]))
                 for k in wa.CONTROLS}
        passed = macro_pass(arm, rows, e == oscillator)
        wired &= passed and all(x["status"] == "WIRING_PASS" for x in cells.values())
        means = {k: dict(S_best_gen=fmean(x for x,y in v), S_final=fmean(y for x,y in v))
                 for k,v in measures.items()}
        ok = all(means["NORMAL"][m] > means[k][m] for m in means["NORMAL"] for k in wa.CONTROLS)
        effective &= ok
        by_env[e] = dict(cells=cells, trials=rows, means=means, effect=ok, macro_pass=passed)
    return dict(wiring="WIRING_PASS" if wired else "WIRING_FAIL",
                effect="EFFECT_PASS" if effective else "EFFECT_FAIL", eligible=wired and effective,
                macro="NOT_APPLICABLE" if arm == STATIC else {e: v["macro_pass"] for e,v in by_env.items()},
                by_env=by_env)
