"""Qualified Arena views, a stable model projection and observable provenance."""
from dataclasses import dataclass, replace
from enum import IntEnum
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import struct
import time
from typing import TYPE_CHECKING

import rmuc_arena
from rmuc_arena import sdk

from .engine import DT, ScopedView, _finite

if TYPE_CHECKING:
    from .session import Snapshot


def load_arena_backend(name):
    directory = Path(rmuc_arena.__file__).resolve().parents[1] / "sentry_decision_ws/src/sentry_arena/backend"
    spec = spec_from_file_location(f"_sentry_rl_arena_{name}", directory / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_mapping = load_arena_backend("mapping")
FIELD_FRAME = "rmuc_2027_field"
PROFILE = Path(__file__).with_name("config") / "observation.json"
SCHEMA = json.loads(PROFILE.read_text(encoding="utf-8"))
SCHEMA_SHA256 = hashlib.sha256(PROFILE.read_bytes()).hexdigest()
OBSERVATION_VERSION = SCHEMA["schema_version"]
NORMALIZATION = SCHEMA["normalization"]
SLOTS = (1, 3, 4, 7)
RFID_IDS = tuple(i for i in range(1, 42) if i not in (12, 13, 14, 32))
RESULTS = {"draw": 0, "red": 1, "blue": 2}
COLLECTIONS = {
    "robots": ("robot_id", SLOTS),
    "structures": ("structure_id", (1, 2, 3, 4)),
    "teams": ("team_id", (1, 2)),
    "areas": ("area_id", (1, 2, 3, 4)),
    "mechanisms": ("mechanism_id", tuple(range(1, 13))),
    "rfid": ("point_id", RFID_IDS),
}


class Status(IntEnum):
    UNKNOWN = 0
    VALID = 1
    INVALID = 2
    STALE = 3
    UNAVAILABLE = 4


class EnemyObservationProvider:
    """V1 capability query for the reserved, disabled observation source."""

    @staticmethod
    def availability() -> Status:
        return Status.UNAVAILABLE


@dataclass(frozen=True)
class Definition:
    key: str
    template: str
    field_type: str
    unit: str
    model: bool
    group: int | None
    nominal_hz: float | None
    ttl_s: float | None
    missing: Status
    entity: int | None
    axis: str | None


def _definitions():
    definitions = []
    for field in SCHEMA["fields"]:
        if not field["raw"]:
            continue
        template = field["key"]
        collection = template.split("[]")[0] if "[]" in template else None
        entities = COLLECTIONS[collection][1] if collection else (None,)
        for entity in entities:
            is_position = field["type"] == "PositionFact"
            group = field["group"]
            if is_position:
                group = 7 if entity == 7 else 8
            for axis in ("x", "y") if is_position else (None,):
                key = template.replace("[]", f"[{entity}]")
                if axis is not None:
                    key += f".{axis}"
                definitions.append(Definition(
                    "data." + key, template, field["type"], field["unit"], field["model"],
                    group, field["hz"], field["ttl_s"], Status[field["missing"]], entity, axis,
                ))
    return tuple(definitions)


DEFINITIONS = _definitions()
FIELD_ORDER = tuple(field.key for field in DEFINITIONS if field.model)


@dataclass(frozen=True)
class Fact:
    key: str
    value: bool | int | float | None
    status: Status
    unit: str
    source: str
    origin: str
    clock_domain: str
    protocol_command: int
    sample_tick: int | None
    sampled_ns: int | None
    received_ns: int | None
    nominal_hz: float | None
    ttl_s: float | None
    frame: str | None = None
    entity_id: int | None = None


@dataclass(frozen=True)
class RawObservation:
    snapshot: "Snapshot"
    facts: tuple[Fact, ...]


@dataclass(frozen=True)
class ModelObservation:
    snapshot: "Snapshot"
    facts: tuple[Fact, ...]
    version: str
    schema_hash: str
    projection_hash: str

    @property
    def valid_mask(self):
        return tuple(fact.status == Status.VALID for fact in self.facts)


@dataclass(frozen=True)
class EncodedObservation:
    values: tuple[float, ...]
    status: tuple[int, ...]
    valid_mask: tuple[bool, ...]


@dataclass(frozen=True)
class DisplaySnapshot:
    model: ModelObservation
    action_mask: tuple[bool, ...]
    action_revision: str

    @property
    def field_order(self):
        return FIELD_ORDER


@dataclass(frozen=True)
class ExternalBool:
    """Input from an explicitly selected independent fixture observer."""
    session_id: str
    source: str
    value: bool
    sampled_ns: int


def _own_rows(rows: object, team: str, *, scoped: bool = False) -> list[dict] | None:
    """Filter IDs while retaining the shared mapping's invalid-roster semantics."""
    if not isinstance(rows, list):
        return None
    ids = {f"{team}-{slot}": slot for slot in SLOTS}
    selected = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            return None
        ident = row["id"]
        if ident not in ids:
            continue
        if scoped and (row.get("team") != team or type(row.get("slot")) is not int
                       or row["slot"] != ids[ident]):
            return None
        selected.append(row)
    return selected


def _authorized_view(data: dict, team: str) -> dict:
    """Remove fields outside the existing own-team and referee mappings."""
    referee = data["referee"]
    positions = referee.get("positions")
    if isinstance(positions, dict):
        positions = {
            name: {key: row[key] for key in ("controller", "control") if key in row}
            if isinstance(row, dict) else row
            for name, row in positions.items() if name in _mapping.AREAS
        }
    runes = data.get("runes", {})
    own_rune = runes.get(team) if isinstance(runes, dict) else None
    return {
        **{key: data[key] for key in ("team", "season", "api_version", "arena", "remaining", "time") if key in data},
        "robots": _own_rows(data.get("robots", []), team, scoped=True),
        "referee": {
            **{key: referee[key] for key in ("status", "bases", "outposts", "control", "economy") if key in referee},
            **({"positions": positions} if "positions" in referee else {}),
            "robots": _own_rows(referee.get("robots", []), team),
        },
        "runes": {team: own_rune if isinstance(own_rune, dict) else {}},
    }


def _value(values, field, team):
    template = field.template
    if field.entity is not None:
        collection, item = template.split("[].", 1)
        identity = field.entity + (100 if collection == "robots" and team == "blue" else 0)
        key = COLLECTIONS[collection][0]
        match = [row for row in values.get(collection, []) if row.get(key) == identity]
        value = match[0].get(item) if len(match) == 1 else None
        if field.axis is not None and isinstance(value, dict):
            if value.get("frame_id") != FIELD_FRAME:
                return "invalid"
            value = value.get(field.axis)
        return value
    if "." in template:
        parent, item = template.split(".", 1)
        return values.get(parent, {}).get(item)
    return values.get(template)


def _typed(value, field):
    if value is None:
        return field.missing, None
    if value == "unavailable":
        return Status.UNAVAILABLE, None
    kind = field.field_type
    if kind == "BoolFact" and type(value) is bool:
        return Status.VALID, value
    if kind in ("FloatFact", "PositionFact") and _finite(value) and abs(value) <= 3.402823466e38:
        return Status.VALID, struct.unpack("=f", struct.pack("=f", value))[0]
    limits = {"UInt16Fact": (0, 65535), "UInt64Fact": (0, 2**64 - 1),
              "Int16Fact": (-32768, 32767), "EnumFact": (0, 255)}
    if type(value) is int and kind in limits and limits[kind][0] <= value <= limits[kind][1]:
        return Status.VALID, value
    return Status.INVALID, None


def _fact(field, team, view=None, value=None, *, missing=None):
    status, normalized = _typed(value, field)
    entity = field.entity
    if entity is not None and field.template.startswith("robots[]") and team == "blue":
        entity += 100
    ttl = .3 if view is not None and field.group in (5, 6) else field.ttl_s
    return Fact(
        field.key, normalized, status if missing is None else missing, field.unit,
        "arena" if view is not None else "none", "arena" if view is not None else "unknown",
        "simulation_tick" if field.group != 9 else "host_monotonic", 0,
        view.frame.tick if view is not None else None,
        view.acquired_ns if view is not None else None, view.received_ns if view is not None else None,
        _mapping.RATES.get(field.group, field.nominal_hz) if view is not None else field.nominal_hz, ttl,
        FIELD_FRAME if field.axis is not None else None, entity,
    )


def _age_sim(fact, tick):
    if (
        fact.status == Status.VALID and fact.sample_tick is not None
        and fact.ttl_s is not None and (tick - fact.sample_tick) * DT > fact.ttl_s + 1e-9
    ):
        return replace(fact, status=Status.STALE)
    return fact


SIMULATION_FIXTURE = "arena_test_bool_v1"


class ObservationProvider:
    def __init__(self, *, external_source: str | None = None):
        self.external_source = external_source
        self._external = None
        self._invalid_fixture = False
        self._sampler = _mapping.Sampler(rules=sdk.RULES_2027)
        self._raw = {}
        self._model = {}
        self._buckets = {}
        self._last_frame = None
        self._scope: tuple[str, str, str, int] | None = None
        self._last_acquired_ns = None
        self._last_host_ns = 0
        self._last_raw: RawObservation | None = None

    def ingest_is_firing(self, sample: ExternalBool, *, now_ns: int | None = None) -> None:
        now = time.monotonic_ns() if now_ns is None else now_ns
        if type(now) is not int or now < self._last_host_ns:
            raise ValueError("external receipt clock went backwards")
        if not isinstance(sample, ExternalBool) or (
            not self.external_source or sample.source != self.external_source
            or self._scope is None or sample.session_id != self._scope[1]
            or type(sample.value) is not bool or type(sample.sampled_ns) is not int
            or not 0 < sample.sampled_ns <= now
            or (self._external is not None and sample.sampled_ns <= self._external[0].sampled_ns)
        ):
            if self.external_source == SIMULATION_FIXTURE:
                self._invalid_fixture = True
            raise ValueError("external sample source, session, value or clock is invalid")
        self._invalid_fixture = False
        self._external = (sample, now)
        self._last_host_ns = now

    def _firing(self, field, team, now_ns):
        if self._invalid_fixture or self._external is None:
            state = Status.INVALID if self._invalid_fixture else Status.UNKNOWN if self.external_source else Status.UNAVAILABLE
            fact = _fact(field, team, missing=state)
            return replace(fact, source=self.external_source, origin="independent_observer") if self.external_source else fact
        sample, received_ns = self._external
        status = Status.VALID if now_ns - sample.sampled_ns <= 300_000_000 else Status.STALE
        return replace(
            _fact(field, team, value=sample.value, missing=status),
            source=self.external_source, origin="independent_observer",
            sampled_ns=sample.sampled_ns, received_ns=received_ns,
        )

    def fixture_clock(self):
        if self.external_source != SIMULATION_FIXTURE:
            return {}
        sample = self._external[0] if self._external and not self._invalid_fixture else None
        return {"fixture_evaluated_ns": self._last_host_ns,
                "fixture_age_ns": self._last_host_ns - sample.sampled_ns if sample else None}

    def capture(self, view: ScopedView, snapshot: "Snapshot", *, now_ns: int | None = None) -> RawObservation:
        now = time.monotonic_ns() if now_ns is None else now_ns
        if not isinstance(view, ScopedView) or not isinstance(view.data, dict):
            raise ValueError("capture requires a scoped native view")
        referee = view.data.get("referee")
        if (
            not isinstance(view.team, str) or view.team not in _mapping.TEAM
            or type(view.slot) is not int or view.slot != 7
            or type(view.frame.tick) is not int or view.frame.tick < 0 or not _finite(view.frame.sim_seconds)
            or view.frame.status not in ("ready", "running", "finished")
            or (view.team, view.slot, view.frame.tick, view.frame.sim_seconds,
                view.acquired_ns, view.received_ns)
            != (snapshot.team, snapshot.slot, snapshot.tick, snapshot.sim_seconds,
                snapshot.acquired_ns, snapshot.received_ns)
            or view.data.get("team") != view.team or view.data.get("controlled_ids") != [str(view.slot)]
            or view.data.get("api_version") != 3 or view.data.get("season") != "2027"
            or type(view.data.get("tick")) is not int or view.data["tick"] != view.frame.tick
            or not _finite(view.data.get("time")) or abs(view.data["time"] - view.frame.sim_seconds) > 1e-6
            or not isinstance(referee, dict) or referee.get("status") != view.frame.status
            or not isinstance(view.data.get("arena"), dict)
            or type(view.acquired_ns) is not int or type(view.received_ns) is not int
            or type(now) is not int or not 0 < view.acquired_ns <= view.received_ns <= now
            or now < self._last_host_ns
        ):
            raise ValueError("view and capture snapshot disagree")
        scope = (snapshot.episode_id, snapshot.session_id, view.team, view.slot)
        if self._scope is not None and self._scope != scope:
            raise ValueError("observation provider cannot cross episodes or controlled scopes")
        changed = view.frame != self._last_frame
        if changed:
            if self._last_frame is not None and (
                self._last_frame.status == "finished" or view.frame.tick < self._last_frame.tick
                or (view.frame.tick == self._last_frame.tick and view.frame.status != "finished")
                or view.acquired_ns <= self._last_acquired_ns
            ):
                raise ValueError("native view is out of order")
            self._capture_native(view)
            self._last_frame = view.frame
            self._last_acquired_ns = view.acquired_ns
        self._scope = scope
        self._last_host_ns = now
        self._last_raw = RawObservation(snapshot, tuple(
            self._firing(field, view.team, now) if field.group == 9 else
            _age_sim(self._raw.get(field.key) or _fact(field, view.team), snapshot.tick)
            for field in DEFINITIONS
        ))
        return self._last_raw

    def _capture_native(self, view):
        permitted = _authorized_view(view.data, view.team)
        mask, values = self._sampler.update(permitted)
        if not mask and view.frame.status == "finished":
            mask = 1
            values = _mapping.fields(permitted, 0, sdk.RULES_2027)
        # The referee result is a terminal-only fact.
        if view.frame.status == "finished" and view.frame.reason != "stopped":
            winner = view.data.get("referee", {}).get("winner")
            if isinstance(winner, str) and winner in RESULTS:
                mask |= 1 << 10
                values["winner"] = RESULTS[winner]
        for field in DEFINITIONS:
            if field.group is None or field.group == 9 or not mask & (1 << field.group):
                continue
            sample = _fact(field, view.team, view, _value(values, field, view.team))
            self._raw[field.key] = sample
            if not field.model:
                continue
            hz = field.nominal_hz
            bucket = int(view.frame.sim_seconds * hz + 1e-8) if hz else view.frame.tick
            stage_edge = field.group == 0 and (
                self._last_frame is None or self._last_frame.status != view.frame.status
            )
            # A bad sample withdraws the published value immediately. Restoration
            # still follows the protocol-rate bucket for this observation.
            if bucket != self._buckets.get(field.key) or stage_edge or sample.status != Status.VALID:
                self._model[field.key] = replace(sample, ttl_s=field.ttl_s, nominal_hz=hz)
                self._buckets[field.key] = bucket

    def project(self, raw: RawObservation) -> ModelObservation:
        if self._last_raw is None or raw is not self._last_raw:
            raise ValueError("projection requires the current authorized capture")
        states = {fact.key: fact for fact in raw.facts}
        facts = []
        for field in DEFINITIONS:
            if not field.model:
                continue
            actual = states[field.key]
            projected = self._model.get(field.key)
            if projected is None or field.group == 9:
                facts.append(actual)
            elif actual.status != Status.VALID:
                # A more recent upstream invalidation cannot resurrect the previous bucket.
                facts.append(replace(projected, status=actual.status))
            else:
                facts.append(_age_sim(projected, raw.snapshot.tick))
        export = [(fact.key, fact.entity_id, int(fact.status),
                   fact.value if fact.status == Status.VALID else None) for fact in facts]
        digest = hashlib.sha256(json.dumps(export, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
        return ModelObservation(raw.snapshot, tuple(facts), OBSERVATION_VERSION, SCHEMA_SHA256, digest)


def encode_slots(samples) -> EncodedObservation:
    """Encode ordered model slots identically for live and archived samples."""
    values, statuses, mask = [], [], []
    for value, status in samples:
        if type(status) not in (Status, int):
            raise ValueError("invalid status in a model slot")
        status = Status(status)
        valid = status == Status.VALID
        number = 0.0
        if valid:
            if type(value) not in (bool, int, float) or not -3.4028234663852886e38 <= value <= 3.4028234663852886e38:
                raise ValueError("invalid numeric value in a VALID model slot")
            number = float(value)
        values.append(number)
        statuses.append(int(status))
        mask.append(valid)
    return EncodedObservation(tuple(values), tuple(statuses), tuple(mask))


def encode(model: ModelObservation) -> EncodedObservation:
    if (not isinstance(model, ModelObservation) or model.schema_hash != SCHEMA_SHA256
            or tuple(fact.key for fact in model.facts) != FIELD_ORDER):
        raise ValueError("expected the current ordered Model Observation")
    return encode_slots((fact.value, fact.status) for fact in model.facts)


def present(model, action_mask, action_revision):
    return DisplaySnapshot(model, tuple(action_mask), action_revision)
