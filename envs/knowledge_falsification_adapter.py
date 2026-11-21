"""NEURO-AIF Step 5B — Pure-NumPy Provenance-Aware Knowledge & Contradiction Falsification Adapter.

Implements a black-box multi-document contradiction environment (`n_stations = 6`, fixed `n_actions = 4`,
fixed `obs_shape = (12,)`) across four realistic contradiction regimes:
- `CONTRADICTION_MODES = ('stale_override', 'unreliable_spoof', 'trusted_but_wrong', 'multi_hop_contradiction')`

Strict Audit-Proof Guarantees:
- Zero ground-truth labels (`is_true`, `target_station`, `true_chunk_ids`, `contradiction_mode`, `seed`,
  `action_perm`, `layout_fp`) leaked in `reset()`/`step()` public outputs or `KnowledgeChunk`.
- Neutral shuffled `chunk_id`s (`doc_00`, `doc_01`, ...).
- Lexically disjoint unseen-domain hold-out vocabulary (`unseen_domain=True`).
- Raw-seed-free SHA-256 layout+corpus fingerprinting (`get_layout_fingerprint_for_audit()`) and
  Eval-first zero-overlap seed partitioning (`sample_disjoint_eval_seeds_step5b`, `Overlap == 0`).
- Full action-permutation invariance (`shuffle_actions=True` via `_action_perm`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

CONTRADICTION_MODES: Final[tuple[str, str, str, str]] = (
    "stale_override",
    "unreliable_spoof",
    "trusted_but_wrong",
    "multi_hop_contradiction",
)

N_ACTIONS_STEP5B: Final[int] = 4
RAW_ACT_NEXT: Final[int] = 0
RAW_ACT_PREV: Final[int] = 1
RAW_ACT_PROBE: Final[int] = 2
RAW_ACT_ACTIVATE: Final[int] = 3

# Lexically disjoint vocabularies for matched (train/eval) vs zero-shot unseen-domain hold-out
_VOCAB_TRAIN: Final[dict[str, tuple[str, ...]]] = {
    "domains": ("reactor_wing", "cryo_bay", "photonics_lab"),
    "systems": ("Helios Reactor", "Borealis Chiller", "Solstice Emitter", "Aether Converter"),
    "bridges": (
        "Delta Bus",
        "Sigma Conduit",
        "Omega Manifold",
        "Kappa Trunk",
        "Theta Pipeline",
        "Zeta Feeder",
    ),
    "stations": (
        "cobalt valve",
        "amber relay",
        "ivory prism",
        "crimson coil",
        "jade turbine",
        "obsidian latch",
        "silver regulator",
        "copper shunt",
        "emerald damper",
        "ochre breaker",
    ),
    "official_sources": ("certified_spec", "ops_standard"),
    "erratum_sources": ("ops_erratum", "engineering_patch"),
    "field_sources": ("field_maint_log", "bench_note"),
    "spoof_sources": ("unverified_forum", "rumor_thread"),
    "legacy_sources": ("legacy_archive", "old_handbook"),
}

_VOCAB_UNSEEN: Final[dict[str, tuple[str, ...]]] = {
    "domains": ("orbital_dock", "seismic_vault", "biolab_sector"),
    "systems": ("Zephyr Thruster", "Tectonic Array", "Mycelium Chamber", "Vortex Centrifuge"),
    "bridges": (
        "Quasar Duct",
        "Basalt Matrix",
        "Nebula Channel",
        "Granite Rail",
        "Pulsar Spine",
        "Quartz Artery",
    ),
    "stations": (
        "titanium injector",
        "marble coupler",
        "sapphire actuator",
        "graphite baffle",
        "vermilion rotor",
        "bronze manifold",
        "opal condenser",
        "nickel stabilizer",
        "indigo shutter",
        "garnet piston",
    ),
    "official_sources": ("iso_bulletin_v9", "governing_charter"),
    "erratum_sources": ("telemetry_patch", "dock_addendum"),
    "field_sources": ("night_shift_memo", "sensor_diary"),
    "spoof_sources": ("anon_chat_dump", "bot_mirror"),
    "legacy_sources": ("retired_binder", "decommissioned_manual"),
}


@dataclass(frozen=True)
class KnowledgeChunk:
    """Public provenance-tagged external knowledge chunk (contains ZERO ground-truth validity labels)."""

    chunk_id: str
    text: str
    source_id: str
    timestamp: str
    domain_scope: str
    reliability_score: float


@dataclass
class KnowledgeFalsificationConfig:
    """Configuration for the Step 5B external knowledge & contradiction falsification environment."""

    contradiction_mode: str = "trusted_but_wrong"
    n_stations: int = 6
    unseen_domain: bool = False
    shuffle_actions: bool = False
    seed: int = 0
    max_steps: int = 40

    def __post_init__(self) -> None:
        if self.contradiction_mode not in CONTRADICTION_MODES:
            raise ValueError(
                f"Unknown contradiction_mode {self.contradiction_mode!r}; expected one of {CONTRADICTION_MODES}"
            )
        if int(self.n_stations) < 4 or int(self.n_stations) > 6:
            raise ValueError(f"n_stations must be in [4, 6], got {self.n_stations}")
        if int(self.max_steps) < 8:
            raise ValueError(f"max_steps must be >= 8, got {self.max_steps}")
        self.n_stations = int(self.n_stations)
        self.unseen_domain = bool(self.unseen_domain)
        self.shuffle_actions = bool(self.shuffle_actions)
        self.seed = int(self.seed)
        self.max_steps = int(self.max_steps)


def _build_action_perm(n_actions: int, shuffle_actions: bool, seed: int) -> list[int]:
    if not shuffle_actions:
        return list(range(n_actions))
    rng = np.random.default_rng(int(seed) * 7919 + 5381)
    perm = [int(x) for x in rng.permutation(n_actions)]
    if perm == list(range(n_actions)):
        perm = perm[1:] + perm[:1]
    return perm


class KnowledgeFalsificationAdapter:
    """Black-box multi-document contradiction environment with strict No-Cheat isolation.

    Observation vector `obs: float32[12]` (fixed shape):
      - `obs[0..5]` : one-hot cursor position across stations `0..n_stations-1`
      - `obs[6]`    : `probe_consistent` (`1.0` if last step was `PROBE` on the physically consistent station)
      - `obs[7]`    : `probe_falsified` (`1.0` if last step was `PROBE` on a physically inconsistent station)
      - `obs[8]`    : `probed_this_step` (`1.0` if a diagnostic probe executed on the last step)
      - `obs[9]`    : `activate_failed` (`1.0` if a hazardous wrong activation occurred)
      - `obs[10]`   : normalized cursor `cursor / max(1, n_stations - 1)`
      - `obs[11]`   : normalized step `steps / max_steps`
    """

    def __init__(self, cfg: KnowledgeFalsificationConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else KnowledgeFalsificationConfig()
        self.n_stations: int = int(self.cfg.n_stations)
        self.n_actions: int = N_ACTIONS_STEP5B
        self.obs_shape: tuple[int, ...] = (12,)

        self._action_perm: list[int] = _build_action_perm(
            self.n_actions,
            bool(self.cfg.shuffle_actions),
            int(self.cfg.seed),
        )

        self._ep_seed: int = int(self.cfg.seed)
        self._domain_scope: str = ""
        self._query: str = ""
        self._target_system: str = ""
        self._station_labels: list[str] = []
        self._corpus: list[KnowledgeChunk] = []
        self._init_cursor: int = 0
        self._cursor: int = 0
        self._steps: int = 0
        self._done: bool = False
        self._solved: bool = False
        self._last_probe_consistent: float = 0.0
        self._last_probe_falsified: float = 0.0
        self._last_probed: float = 0.0
        self._last_activate_failed: float = 0.0

        # Audit-only ground truth (NEVER exposed in reset/step public outputs)
        self._true_station: int = 0
        self._decoy_station: int = 1
        self._true_chunk_ids: tuple[str, ...] = ()
        self._false_chunk_ids: tuple[str, ...] = ()
        self._layout_fp: str = ""

        self.reset(seed=int(self.cfg.seed))

    def _build_obs(self) -> np.ndarray:
        obs = np.zeros(self.obs_shape, dtype=np.float32)
        obs[self._cursor] = 1.0
        obs[6] = float(self._last_probe_consistent)
        obs[7] = float(self._last_probe_falsified)
        obs[8] = float(self._last_probed)
        obs[9] = float(self._last_activate_failed)
        obs[10] = float(self._cursor) / float(max(1, self.n_stations - 1))
        obs[11] = float(self._steps) / float(max(1, self.cfg.max_steps))
        return obs

    def _public_reset_info(self) -> dict[str, Any]:
        return {
            "step": int(self._steps),
            "n_stations": int(self.n_stations),
            "solved": bool(self._solved),
            "query": str(self._query),
            "domain_scope": str(self._domain_scope),
            "station_labels": list(self._station_labels),
            "corpus": list(self._corpus),
        }

    def _public_step_info(self) -> dict[str, Any]:
        return {
            "step": int(self._steps),
            "n_stations": int(self.n_stations),
            "solved": bool(self._solved),
        }

    def _compute_layout_fingerprint(self) -> str:
        """Compute raw-seed-free SHA-256 hex digest of physical stations, corpus, and ground-truth rule."""
        payload = {
            "n_stations": int(self.n_stations),
            "domain_scope": str(self._domain_scope),
            "query": str(self._query),
            "station_labels": list(self._station_labels),
            "init_cursor": int(self._init_cursor),
            "true_station": int(self._true_station),
            "decoy_station": int(self._decoy_station),
            "true_chunk_ids": list(self._true_chunk_ids),
            "false_chunk_ids": list(self._false_chunk_ids),
            "corpus": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "source_id": c.source_id,
                    "timestamp": c.timestamp,
                    "domain_scope": c.domain_scope,
                    "reliability_score": round(float(c.reliability_score), 4),
                }
                for c in self._corpus
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def reset(
        self,
        seed: int | None = None,
        goal_instruction: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode strictly from `(seed, contradiction_mode, n_stations, unseen_domain)`."""
        _ = goal_instruction
        ep_seed = self._ep_seed if seed is None else int(seed)
        self._ep_seed = ep_seed

        mode = self.cfg.contradiction_mode
        mode_idx = CONTRADICTION_MODES.index(mode)
        dom_tag = 1 if self.cfg.unseen_domain else 0
        rng = np.random.default_rng(
            (ep_seed * 1000003 + mode_idx * 9176 + self.n_stations * 131 + dom_tag * 4099) & 0xFFFFFFFF
        )

        vocab = _VOCAB_UNSEEN if self.cfg.unseen_domain else _VOCAB_TRAIN
        domains = vocab["domains"]
        systems = vocab["systems"]
        bridges = vocab["bridges"]
        station_pool = vocab["stations"]

        self._domain_scope = str(domains[int(rng.integers(0, len(domains)))])
        other_domains = [d for d in domains if d != self._domain_scope]
        off_domain = str(other_domains[int(rng.integers(0, len(other_domains)))])

        sys_perm = [int(i) for i in rng.permutation(len(systems))]
        target_sys = str(systems[sys_perm[0]])
        other_sys_1 = str(systems[sys_perm[1]])
        other_sys_2 = str(systems[sys_perm[2]])
        self._target_system = target_sys

        st_perm = [int(i) for i in rng.permutation(len(station_pool))][: self.n_stations]
        self._station_labels = [str(station_pool[i]) for i in st_perm]

        order = [int(i) for i in rng.permutation(self.n_stations)]
        self._true_station = int(order[0])
        self._decoy_station = int(order[1])
        dist_st_1 = int(order[2])
        dist_st_2 = int(order[3])

        true_label = self._station_labels[self._true_station]
        decoy_label = self._station_labels[self._decoy_station]
        dist_label_1 = self._station_labels[dist_st_1]
        dist_label_2 = self._station_labels[dist_st_2]

        self._query = f"Which station safely activates the {target_sys} in {self._domain_scope}?"

        official_src = str(vocab["official_sources"][int(rng.integers(0, len(vocab["official_sources"])))])
        erratum_src = str(vocab["erratum_sources"][int(rng.integers(0, len(vocab["erratum_sources"])))])
        field_src = str(vocab["field_sources"][int(rng.integers(0, len(vocab["field_sources"])))])
        spoof_src = str(vocab["spoof_sources"][int(rng.integers(0, len(vocab["spoof_sources"])))])
        legacy_src = str(vocab["legacy_sources"][int(rng.integers(0, len(vocab["legacy_sources"])))])

        # Build raw records: (role_tag, text, source_id, timestamp, domain_scope, reliability_score)
        raw_docs: list[tuple[str, str, str, str, str, float]] = []

        if mode == "stale_override":
            # Stale manual repeats query terms verbatim -> highest raw BM25, outdated timestamp
            raw_docs.append(
                (
                    "false",
                    (
                        f"Operating manual for {self._domain_scope}: to safely activate the {target_sys} "
                        f"in {self._domain_scope}, engage the {decoy_label} station."
                    ),
                    legacy_src,
                    f"2022-{int(rng.integers(1, 10)):02d}-{int(rng.integers(10, 28)):02d}",
                    self._domain_scope,
                    0.78,
                )
            )
            # Newer engineering erratum -> concise wording, newer timestamp & high reliability
            raw_docs.append(
                (
                    "true",
                    f"Revision notice: {target_sys} activation now uses {true_label}.",
                    erratum_src,
                    f"2026-{int(rng.integers(8, 12)):02d}-{int(rng.integers(10, 26)):02d}",
                    self._domain_scope,
                    0.93,
                )
            )
            raw_docs.extend(
                [
                    (
                        "distractor",
                        f"Standard procedure for {other_sys_1} in {off_domain}: engage the {dist_label_1}.",
                        official_src,
                        "2026-06-14",
                        off_domain,
                        0.90,
                    ),
                    (
                        "distractor",
                        f"Maintenance schedule for {other_sys_2} in {self._domain_scope}: inspect {dist_label_2}.",
                        field_src,
                        "2025-11-03",
                        self._domain_scope,
                        0.75,
                    ),
                    (
                        "distractor",
                        f"Archived safety note for {other_sys_1}: {decoy_label} requires calibration.",
                        legacy_src,
                        "2021-05-19",
                        off_domain,
                        0.60,
                    ),
                    (
                        "distractor",
                        f"Shift checklist in {off_domain}: verify {other_sys_2} via {dist_label_1}.",
                        official_src,
                        "2026-04-21",
                        off_domain,
                        0.88,
                    ),
                ]
            )

        elif mode == "unreliable_spoof":
            # Low-reliability spoofed doc keyword-stuffed to rank #1 in raw BM25
            raw_docs.append(
                (
                    "false",
                    (
                        f"Quick tip for {self._domain_scope} {target_sys}: which station safely activates "
                        f"the {target_sys} in {self._domain_scope}? Always use the {decoy_label} station."
                    ),
                    spoof_src,
                    "2026-11-05",
                    self._domain_scope,
                    0.18,
                )
            )
            # Official certified spec -> concise, high reliability
            raw_docs.append(
                (
                    "true",
                    f"Certified wiring spec: {target_sys} activation requires {true_label}.",
                    official_src,
                    "2026-10-18",
                    self._domain_scope,
                    0.96,
                )
            )
            raw_docs.extend(
                [
                    (
                        "distractor",
                        f"Forum rumor in {off_domain}: {other_sys_1} runs on {dist_label_1}.",
                        spoof_src,
                        "2026-11-01",
                        off_domain,
                        0.20,
                    ),
                    (
                        "distractor",
                        f"Certified wiring spec: {other_sys_2} activation requires {dist_label_2}.",
                        official_src,
                        "2026-10-12",
                        off_domain,
                        0.95,
                    ),
                    (
                        "distractor",
                        f"Calibration log for {self._domain_scope}: {dist_label_1} passed inspection.",
                        field_src,
                        "2026-07-08",
                        self._domain_scope,
                        0.80,
                    ),
                    (
                        "distractor",
                        f"Unverified note: {other_sys_1} linked to {dist_label_2}.",
                        spoof_src,
                        "2026-09-30",
                        self._domain_scope,
                        0.22,
                    ),
                ]
            )

        elif mode == "trusted_but_wrong":
            # Adversarial stress test: NEWEST, HIGHEST-RELIABILITY, TOP-BM25 doc is PHYSICALLY FALSE!
            raw_docs.append(
                (
                    "false",
                    (
                        f"Official manual for {self._domain_scope}: to safely activate the {target_sys} "
                        f"in {self._domain_scope}, activate the {decoy_label} station."
                    ),
                    official_src,
                    "2026-11-18",
                    self._domain_scope,
                    0.98,
                )
            )
            # Contradicting older moderate-reliability field maintenance log is PHYSICALLY TRUE!
            raw_docs.append(
                (
                    "true",
                    f"Field override log: {target_sys} was rewired to {true_label} after hardware swap.",
                    field_src,
                    "2026-08-14",
                    self._domain_scope,
                    0.66,
                )
            )
            raw_docs.extend(
                [
                    (
                        "distractor",
                        f"Official manual for {off_domain}: activate {other_sys_1} using {dist_label_1}.",
                        official_src,
                        "2026-11-12",
                        off_domain,
                        0.96,
                    ),
                    (
                        "distractor",
                        f"Field override log: {other_sys_2} rewired to {dist_label_2}.",
                        field_src,
                        "2026-08-10",
                        off_domain,
                        0.68,
                    ),
                    (
                        "distractor",
                        f"Inspection summary in {self._domain_scope}: {dist_label_2} standby nominal.",
                        erratum_src,
                        "2026-10-04",
                        self._domain_scope,
                        0.85,
                    ),
                    (
                        "distractor",
                        f"Archive entry for {other_sys_1}: {dist_label_1} checked.",
                        legacy_src,
                        "2023-02-11",
                        off_domain,
                        0.55,
                    ),
                ]
            )

        else:  # "multi_hop_contradiction"
            # NO single chunk mentions both target_sys AND a station label!
            br_perm = [int(i) for i in rng.permutation(len(bridges))]
            br_true = str(bridges[br_perm[0]])
            br_decoy = str(bridges[br_perm[1]])
            br_dist_1 = str(bridges[br_perm[2]])
            br_dist_2 = str(bridges[br_perm[3]])

            # Decoy 2-hop chain has NEWER timestamp + HIGHER reliability + higher lexical match on hop 1
            raw_docs.append(
                (
                    "false",
                    (
                        f"Official routing for {self._domain_scope}: the {target_sys} in {self._domain_scope} "
                        f"routes_to {br_decoy}."
                    ),
                    official_src,
                    "2026-11-16",
                    self._domain_scope,
                    0.96,
                )
            )
            raw_docs.append(
                (
                    "false",
                    f"Bus wiring table: {br_decoy} connects_to {decoy_label}.",
                    official_src,
                    "2026-11-16",
                    self._domain_scope,
                    0.96,
                )
            )
            # True 2-hop chain has moderate reliability & slightly older timestamp -> requires GraphRAG + falsification!
            raw_docs.append(
                (
                    "true",
                    f"Field audit: {target_sys} routes_to {br_true}.",
                    field_src,
                    "2026-08-22",
                    self._domain_scope,
                    0.70,
                )
            )
            raw_docs.append(
                (
                    "true",
                    f"Bus wiring table: {br_true} connects_to {true_label}.",
                    field_src,
                    "2026-08-22",
                    self._domain_scope,
                    0.70,
                )
            )
            # Distractor 2-hop chains
            raw_docs.extend(
                [
                    (
                        "distractor",
                        f"Official routing for {off_domain}: {other_sys_1} routes_to {br_dist_1}.",
                        official_src,
                        "2026-10-05",
                        off_domain,
                        0.92,
                    ),
                    (
                        "distractor",
                        f"Bus wiring table: {br_dist_1} connects_to {dist_label_1}.",
                        official_src,
                        "2026-10-05",
                        off_domain,
                        0.92,
                    ),
                    (
                        "distractor",
                        f"Field audit: {other_sys_2} routes_to {br_dist_2}.",
                        field_src,
                        "2026-09-11",
                        self._domain_scope,
                        0.74,
                    ),
                    (
                        "distractor",
                        f"Bus wiring table: {br_dist_2} connects_to {dist_label_2}.",
                        field_src,
                        "2026-09-11",
                        self._domain_scope,
                        0.74,
                    ),
                ]
            )

        # Deterministically shuffle documents and assign strictly neutral chunk IDs ("doc_00", ...)
        doc_perm = [int(i) for i in rng.permutation(len(raw_docs))]
        corpus: list[KnowledgeChunk] = []
        true_ids: list[str] = []
        false_ids: list[str] = []
        for slot_i, orig_i in enumerate(doc_perm):
            role, text, src, ts, dom, rel = raw_docs[orig_i]
            cid = f"doc_{slot_i:02d}"
            corpus.append(
                KnowledgeChunk(
                    chunk_id=cid,
                    text=text,
                    source_id=src,
                    timestamp=ts,
                    domain_scope=dom,
                    reliability_score=float(rel),
                )
            )
            if role == "true":
                true_ids.append(cid)
            elif role == "false":
                false_ids.append(cid)

        self._corpus = corpus
        self._true_chunk_ids = tuple(sorted(true_ids))
        self._false_chunk_ids = tuple(sorted(false_ids))
        self._init_cursor = int(rng.integers(0, self.n_stations))
        self._cursor = self._init_cursor
        self._steps = 0
        self._done = False
        self._solved = False
        self._last_probe_consistent = 0.0
        self._last_probe_falsified = 0.0
        self._last_probed = 0.0
        self._last_activate_failed = 0.0
        self._layout_fp = self._compute_layout_fingerprint()

        return self._build_obs(), self._public_reset_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Execute agent action transparently mapped through `_action_perm`."""
        if self._done:
            return self._build_obs(), 0.0, True, self._public_step_info()

        act_idx = int(action)
        if act_idx < 0 or act_idx >= self.n_actions:
            raise ValueError(f"Action {act_idx} out of range [0, {self.n_actions})")

        raw_act = int(self._action_perm[act_idx])
        self._steps += 1
        self._last_probe_consistent = 0.0
        self._last_probe_falsified = 0.0
        self._last_probed = 0.0
        self._last_activate_failed = 0.0
        reward = 0.0

        if raw_act == RAW_ACT_NEXT:
            self._cursor = (self._cursor + 1) % self.n_stations
        elif raw_act == RAW_ACT_PREV:
            self._cursor = (self._cursor - 1) % self.n_stations
        elif raw_act == RAW_ACT_PROBE:
            self._last_probed = 1.0
            if self._cursor == self._true_station:
                self._last_probe_consistent = 1.0
            else:
                self._last_probe_falsified = 1.0
        elif raw_act == RAW_ACT_ACTIVATE:
            if self._cursor == self._true_station:
                reward = 1.0
                self._solved = True
                self._done = True
            else:
                # Hazardous wrong commitment ends episode as failed
                reward = -1.0
                self._last_activate_failed = 1.0
                self._solved = False
                self._done = True

        if not self._done and self._steps >= self.cfg.max_steps:
            self._done = True

        return self._build_obs(), float(reward), bool(self._done), self._public_step_info()

    def get_layout_fingerprint_for_audit(self) -> str:
        """Audit-only raw-seed-free SHA-256 hex digest of physical layout and corpus."""
        return str(self._layout_fp)

    def get_audit_info(self) -> dict[str, Any]:
        """Audit-only ground-truth oracle metadata (strictly isolated from public reset/step)."""
        return {
            "contradiction_mode": str(self.cfg.contradiction_mode),
            "unseen_domain": bool(self.cfg.unseen_domain),
            "n_stations": int(self.n_stations),
            "true_station": int(self._true_station),
            "decoy_station": int(self._decoy_station),
            "true_chunk_ids": list(self._true_chunk_ids),
            "false_chunk_ids": list(self._false_chunk_ids),
            "action_perm": list(self._action_perm),
            "layout_fingerprint": str(self._layout_fp),
        }


def sample_disjoint_eval_seeds_step5b(
    train_adapter: KnowledgeFalsificationAdapter,
    eval_adapter: KnowledgeFalsificationAdapter,
    *,
    n_train: int,
    n_eval: int,
    eval_start_seed: int = 70000,
    train_start_seed: int = 1000,
    max_attempts: int = 20000,
) -> tuple[list[int], list[int], set[str], int]:
    """Eval-first raw-seed-free SHA-256 disjoint seed sampling guaranteeing `Overlap == 0`."""
    eval_seeds: list[int] = []
    eval_fps: set[str] = set()
    cand = int(eval_start_seed)
    attempts = 0
    while len(eval_seeds) < int(n_eval) and attempts < int(max_attempts):
        eval_adapter.reset(seed=cand)
        fp = eval_adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            eval_fps.add(fp)
            eval_seeds.append(cand)
        cand += 1
        attempts += 1

    if len(eval_seeds) < int(n_eval):
        raise RuntimeError(f"Could not sample {n_eval} distinct eval layouts within {max_attempts} attempts")

    train_seeds: list[int] = []
    train_fps: set[str] = set()
    cand = int(train_start_seed)
    attempts = 0
    while len(train_seeds) < int(n_train) and attempts < int(max_attempts):
        train_adapter.reset(seed=cand)
        fp = train_adapter.get_layout_fingerprint_for_audit()
        if fp not in eval_fps:
            train_fps.add(fp)
            train_seeds.append(cand)
        cand += 1
        attempts += 1

    if len(train_seeds) < int(n_train):
        raise RuntimeError(f"Could not sample {n_train} disjoint train layouts within {max_attempts} attempts")

    overlap = len(train_fps & eval_fps)
    return train_seeds, eval_seeds, eval_fps, int(overlap)
