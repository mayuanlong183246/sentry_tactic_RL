"""Display-only projection of a native Arena spectator frame.

This module has no control surface. The comparison accepts an already-built
ModelObservation and never enters the observation, decision or training path.
"""
from collections import deque
from dataclasses import dataclass
import math
from typing import Mapping

from .engine import DT
from .observation import FIELD_FRAME, SLOTS, ModelObservation, Status, load_arena_backend


_mapping = load_arena_backend("mapping")
_TEAMS = ("red", "blue")
_PHASE = {"ready": 0, "running": 4, "finished": 5}
_POSTURE = {"attack": 1, "defense": 2, "move": 3}
SOURCE = "DIAGNOSTIC / ARENA GROUND TRUTH"
Point = tuple[float, float]
Scalar = int | float | bool | None


def _number(value: object) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _boolean(value: object) -> bool | None:
    return value if type(value) is bool else None


def _position(row: dict, arena: dict) -> Point | None:
    pose = _mapping.field_position(row, arena)
    return (pose["x"], pose["y"]) if isinstance(pose, dict) else None


@dataclass(frozen=True)
class DiagnosticRobot:
    entity_id: int
    team: str
    slot: int
    position: Point | None
    yaw_rad: float | None
    hp: float | None
    max_hp: float | None
    alive: bool | None
    activity: str
    posture: str | None
    buffer_energy_j: float | None


@dataclass(frozen=True)
class DiagnosticStructure:
    structure_id: int
    team: str
    kind: str
    position: Point | None
    hp: float | None
    max_hp: float | None
    controller: str | None
    control: str | None
    contested: bool | None


@dataclass(frozen=True)
class DiagnosticTeam:
    team: str
    control_degree: float | None
    gold: float | None
    fortress_allowance: float | None
    rune_mode: str | None
    rune_status: str | None


@dataclass(frozen=True)
class DiagnosticZone:
    zone_id: str
    owner: str | None
    contested: bool | None
    progress: float | None
    occupants: tuple[str, ...]


@dataclass(frozen=True)
class DiagnosticEvent:
    event_id: str
    kind: str
    tick: int
    sim_seconds: float
    team: str | None
    robot: str | None
    subject: str | None
    reason: str | None


@dataclass(frozen=True)
class DiagnosticFrame:
    tick: int
    sim_seconds: float
    phase: str
    remaining_seconds: float
    duration_seconds: float
    winner: str | None
    reason: str | None
    robots: tuple[DiagnosticRobot, ...]
    structures: tuple[DiagnosticStructure, ...]
    teams: tuple[DiagnosticTeam, ...]
    zones: tuple[DiagnosticZone, ...]
    events: tuple[DiagnosticEvent, ...]
    source: str = SOURCE
    frame_id: str = FIELD_FRAME


def _robot(row: dict, arena: dict) -> DiagnosticRobot:
    team, slot = row.get("team"), row.get("slot")
    if (
        team not in _TEAMS or type(slot) is not int or not 1 <= slot <= 7
        or row.get("id") != f"{team}-{slot}"
    ):
        raise ValueError("invalid native robot identity")
    alive, powered = _boolean(row.get("alive")), _boolean(row.get("powered"))
    vx, vy = _number(row.get("vx")), _number(row.get("vy"))
    if alive is False:
        activity = "DOWN"
    elif alive is None or vx is None or vy is None:
        activity = "UNKNOWN"
    elif powered is False:
        activity = "UNPOWERED"
    else:
        activity = "MOVING" if math.hypot(vx, vy) > 0.03 else "STATIONARY"
    heading = _number(row.get("heading"))
    yaw = math.remainder(heading + math.pi, math.tau) if heading is not None else None
    return DiagnosticRobot(
        (100 if team == "blue" else 0) + slot, team, slot, _position(row, arena), yaw,
        _number(row.get("hp")), _number(row.get("max_hp")), alive, activity,
        _text(row.get("posture")), _number(row.get("buffer_energy_j")),
    )


def _structures(frame: dict, arena: dict) -> tuple[DiagnosticStructure, ...]:
    structures = []
    positions = frame.get("positions", {})
    for ident, name in enumerate(_mapping.AREAS, 1):
        team, kind = name.split("_")
        row = frame.get(f"{kind}s", {}).get(team, {})
        control = positions.get(name, {})
        active = control.get("active")
        structures.append(DiagnosticStructure(
            ident, team, kind, _position(row, arena), _number(row.get("hp")),
            _number(row.get("max_hp")), _text(control.get("controller")), _text(control.get("control")),
            (len(active) > 1) if isinstance(active, list) else None,
        ))
    return tuple(structures)


def _team(frame: dict, team: str) -> DiagnosticTeam:
    values = frame.get("teams", {}).get(team, {})
    rune = frame.get("runes", {}).get(team, {})
    return DiagnosticTeam(team, _number(values.get("control")), _number(values.get("resources")),
                          _number(values.get("fortress_ammo")), _text(rune.get("mode")), _text(rune.get("status")))


def _event(row: dict, frame_tick: int, frame_seconds: float) -> DiagnosticEvent:
    identified = _text(row.get("id"))
    kind = _text(row.get("type"))
    if identified is None or kind is None:
        raise ValueError("invalid native event identity")
    tick, seconds = row.get("tick"), _number(row.get("time"))
    return DiagnosticEvent(identified, kind, tick if type(tick) is int else frame_tick,
                           seconds if seconds is not None else frame_seconds,
                           _text(row.get("team")), _text(row.get("robot")),
                           _text(row.get("position")) or _text(row.get("target_team")),
                           _text(row.get("reason")) or _text(row.get("message")))


def project_diagnostic(frame: dict) -> DiagnosticFrame:
    """Create an immutable spectator snapshot from one cached native frame."""
    arena = frame.get("arena", {})
    tick, phase = frame.get("tick"), frame.get("status")
    seconds, remaining, duration = (_number(frame.get(name)) for name in ("time", "remaining", "duration"))
    if (
        frame.get("api_version") != 3 or frame.get("season") != "2027"
        or (arena.get("name"), arena.get("width"), arena.get("height"))
        != ("rmuc2027", _mapping.FIELD_WIDTH_M, _mapping.FIELD_HEIGHT_M)
        or type(tick) is not int or tick < 0 or phase not in _PHASE
        or seconds is None or remaining is None or duration is None
        or not math.isclose(seconds, tick * DT, abs_tol=1e-7)
        or not math.isclose(remaining, max(0, duration - seconds), abs_tol=1e-7)
    ):
        raise ValueError("native spectator frame has incompatible season, map or clock")
    robots = tuple(sorted((_robot(row, arena) for row in frame["robots"]), key=lambda row: row.entity_id))
    if len({robot.entity_id for robot in robots}) != len(robots):
        raise ValueError("duplicate native robot identity")
    return DiagnosticFrame(
        tick, seconds, phase, remaining, duration, _text(frame.get("winner")), _text(frame.get("reason")),
        robots, _structures(frame, arena), tuple(_team(frame, team) for team in _TEAMS),
        tuple(DiagnosticZone(name, _text(row.get("owner")), _boolean(row.get("contested")),
                             _number(row.get("progress")), tuple(row.get("occupants", ())))
              for name, row in sorted(frame.get("zones", {}).items())),
        tuple(_event(row, tick, seconds) for row in frame.get("events", ())),
    )


@dataclass(frozen=True)
class ComparisonRow:
    key: str
    label: str
    diagnostic: Scalar
    observed: Scalar
    status: Status
    result: str
    sample_tick: int | None


def _comparable(frame: DiagnosticFrame, team: str) -> dict[str, tuple[str, Scalar, Scalar]]:
    """Return label, display value and normalized referee value by authorized key."""
    view = {
        "data.phase": ("比赛阶段", _PHASE[frame.phase], _PHASE[frame.phase]),
        "data.stage_remaining_s": ("剩余秒数", frame.remaining_seconds,
                                   _mapping.uint(frame.remaining_seconds, rounding="up")),
    }
    for robot in frame.robots:
        if robot.team != team or robot.slot not in SLOTS:
            continue
        view[f"data.robots[{robot.slot}].hp"] = (f"己方 {robot.slot} HP", robot.hp, _mapping.uint(robot.hp))
        x, y = robot.position or (None, None)
        for axis, value in (("x", x), ("y", y)):
            view[f"data.robots[{robot.slot}].position.{axis}"] = (f"己方 {robot.slot} {axis.upper()}", value, value)
        if robot.slot == 7:
            for key, label, value in (("self_hp", "哨兵 HP", robot.hp), ("self_max_hp", "哨兵 HP 上限", robot.max_hp),
                                      ("buffer_energy_j", "缓冲能量", robot.buffer_energy_j)):
                view[f"data.{key}"] = (label, value, _mapping.uint(value))
            posture = _POSTURE.get(robot.posture)
            view["data.sentry.posture"] = ("哨兵姿态", posture, posture)
    for building in frame.structures:
        ident = building.structure_id
        label = f"{'红方' if building.team == 'red' else '蓝方'}{'基地' if building.kind == 'base' else '前哨'}"
        view[f"data.structures[{ident}].hp"] = (f"{label} HP", building.hp, _mapping.uint(building.hp))
        level = {"full": 0, "temporary": 1}.get(building.control)
        relative = (level if building.controller == team else 2) if building.controller in _TEAMS and level is not None else None
        view[f"data.areas[{ident}].control"] = (f"{label} 阵地", relative, relative)
    for ident, state in enumerate(frame.teams, 1):
        label = "红方" if state.team == "red" else "蓝方"
        view[f"data.teams[{ident}].control_degree"] = (
            f"{label}控制度", state.control_degree, _mapping.control_degree(state.control_degree),
        )
        if state.team == team:
            view["data.gold"] = ("金币", state.gold, _mapping.uint(state.gold))
            view["data.fortress_allowance"] = ("堡垒弹量额度", state.fortress_allowance, _mapping.uint(state.fortress_allowance))
    return view


def compare_observation(frame: DiagnosticFrame, model: ModelObservation, *,
                        history: Mapping[int, DiagnosticFrame] | None = None) -> tuple[ComparisonRow, ...]:
    """Compare only authorized values against native samples at the fact's tick.

    Optional history must be scoped to the active episode by the display owner.
    Missing reference samples are reported distinctly from stale observations.
    """
    snapshot = model.snapshot
    if frame.tick != snapshot.tick or not math.isclose(frame.sim_seconds, snapshot.sim_seconds, abs_tol=1e-7):
        raise ValueError("spectator and authorized observation are not from the same tick")
    samples = {frame.tick: _comparable(frame, snapshot.team)}
    facts = {fact.key: fact for fact in model.facts}
    own_entities = {f"robots[{robot.slot}]": robot.entity_id
                    for robot in frame.robots if robot.team == snapshot.team}
    rows = []
    for key, (label, current_value, _) in samples[frame.tick].items():
        fact = facts.get(key)
        if fact is None:
            continue
        if fact.status != Status.VALID:
            rows.append(ComparisonRow(key, label, current_value, None, fact.status, fact.status.name, fact.sample_tick))
            continue
        sample = fact.sample_tick
        entity = own_entities.get(key.split(".", 2)[1])
        if ((entity is not None and fact.entity_id != entity)
                or (".position." in key and fact.frame != FIELD_FRAME)):
            rows.append(ComparisonRow(key, label, current_value, None, Status.INVALID, "INVALID", sample))
            continue
        if history is not None and sample is not None and sample not in samples:
            historical = history.get(sample)
            if historical is not None and historical.tick == sample:
                samples[sample] = _comparable(historical, snapshot.team)
        if sample not in samples:
            reference, result = None, "NO_SAMPLE_AT_TICK"
        else:
            _, reference, expected = samples[sample].get(key, (label, None, None))
            if expected is None or expected == "invalid":
                result = "NO_SOURCE"
            else:
                matched = (math.isclose(expected, fact.value, abs_tol=2e-6)
                           if isinstance(expected, float) and type(fact.value) in (int, float) else expected == fact.value)
                result = "MATCH" if matched else "MISMATCH"
        rows.append(ComparisonRow(key, label, reference, fact.value, fact.status, result, sample))

    opponent = next((robot for robot in frame.robots if robot.team != snapshot.team and robot.slot == 7), None)
    if opponent is not None:
        x = opponent.position[0] if opponent.position else None
        rows.append(ComparisonRow("enemy_sentry.x", "对方哨兵 X", x, None, Status.UNAVAILABLE, "NOT_AUTHORIZED", None))
        rows.append(ComparisonRow("enemy_sentry.hp", "对方哨兵 HP", opponent.hp, None,
                                  Status.UNAVAILABLE, "NOT_AUTHORIZED", None))
    firing = facts.get("data.is_firing")
    if firing is not None:
        rows.append(ComparisonRow(firing.key, "is_firing", None,
                                  firing.value if firing.status == Status.VALID else None,
                                  firing.status, "NO_SOURCE", firing.sample_tick))
    return tuple(rows)


@dataclass(frozen=True)
class DiagnosticTrail:
    entity_id: int
    team: str
    segments: tuple[tuple[Point, ...], ...]


class TrajectoryBuffer:
    """Bounded recent spectator samples. Drops edges across respawns and missing frames."""

    def __init__(self, max_points: int = 180, max_gap_ticks: int = 4):
        if max_points < 2 or max_gap_ticks < 1:
            raise ValueError("invalid trajectory history dimensions")
        self.max_points = max_points
        self.max_gap_ticks = max_gap_ticks
        self._paths: dict[tuple[int, str], deque[Point | None]] = {}
        self._last_tick: int | None = None

    def update(self, frame: DiagnosticFrame) -> tuple[DiagnosticTrail, ...]:
        if self._last_tick is not None and frame.tick < self._last_tick:
            self._paths.clear()
            self._last_tick = None
        if self._last_tick != frame.tick:
            gap = self._last_tick is not None and frame.tick - self._last_tick > self.max_gap_ticks
            respawned = {event.robot for event in frame.events if event.kind == "respawn"}
            active = set()
            for robot in frame.robots:
                key = (robot.entity_id, robot.team)
                if robot.position is None or robot.alive is not True:
                    continue
                active.add(key)
                path = self._paths.setdefault(key, deque(maxlen=self.max_points))
                if path and path[-1] is not None and (gap or f"{robot.team}-{robot.slot}" in respawned):
                    path.append(None)
                if not path or path[-1] != robot.position:
                    path.append(robot.position)
            for key, path in self._paths.items():
                if key not in active and path and path[-1] is not None:
                    path.append(None)
            self._last_tick = frame.tick
        return tuple(DiagnosticTrail(entity, team, self._segments(path))
                     for (entity, team), path in self._paths.items())

    @staticmethod
    def _segments(path: deque[Point | None]) -> tuple[tuple[Point, ...], ...]:
        segments, vertices = [], []
        for point in (*path, None):
            if point is not None:
                vertices.append(point)
            else:
                if len(vertices) > 1:
                    segments.append(tuple(vertices))
                vertices.clear()
        return tuple(segments)
