"""Presentation of the live viewer's authorized observation fields."""
from dataclasses import dataclass
from math import isfinite

from .engine import DT
from .live_match import PRESENTATION_RAW_KEYS
from .observation import FIELD_FRAME, FIELD_ORDER, Fact, ModelObservation, SLOTS, Status


_MODEL_KEYS = frozenset(FIELD_ORDER)
# These IDs are shared by the structure and area channels in Arena mapping.py.
_STRUCTURES = (
    (1, "红方基地", "red", "base"),
    (2, "蓝方基地", "blue", "base"),
    (3, "红方前哨", "red", "outpost"),
    (4, "蓝方前哨", "blue", "outpost"),
)
_CONTROL = {0: "己方完全控制", 1: "己方临时控制", 2: "对方控制"}
_POSTURES = {1: "进攻", 2: "防御", 3: "移动"}
_MECHANISM = {0: "空闲", 1: "生效", 2: "启动中"}


@dataclass(frozen=True)
class RobotDisplay:
    slot: int
    entity_id: int
    team: str
    position: tuple[float, float] | None
    position_text: str
    position_status: Status
    hp_text: str


@dataclass(frozen=True)
class StructureDisplay:
    structure_id: int
    name: str
    team: str
    kind: str
    hp: str
    hp_max: str
    control: str


def _model_key(key: str) -> str:
    return key if key.startswith("data.") else "data." + key


def _sample_time(fact: Fact) -> str:
    if fact.clock_domain == "simulation_tick" and fact.sample_tick is not None:
        return f"t={fact.sample_tick * DT:.2f} s"
    if fact.clock_domain == "host_monotonic" and fact.sampled_ns is not None:
        return f"单调 {fact.sampled_ns / 1e9:.3f} s"
    return "UNKNOWN"


def _text(fact: Fact | None, units: bool, labels: dict[int, str] | None = None) -> str:
    if fact is None:
        return Status.UNAVAILABLE.name
    if fact.status == Status.STALE:
        return f"STALE（末次采样 {_sample_time(fact)}）"
    if fact.status != Status.VALID:
        return fact.status.name
    value = fact.value
    if labels is not None:
        return labels.get(value, Status.INVALID.name)
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is float and isfinite(value):
        shown = f"{value:.2f}"
    elif type(value) is int:
        shown = str(value)
    else:
        return Status.INVALID.name
    return f"{shown} {fact.unit}" if units and fact.unit else shown


class LiveFields:
    def __init__(self, model: ModelObservation, *, telemetry: tuple[Fact, ...] = ()):
        if not isinstance(model, ModelObservation):
            raise TypeError("live viewer requires a ModelObservation")
        self.model = model
        self._facts = {fact.key: fact for fact in model.facts if fact.key in _MODEL_KEYS}
        self._telemetry = {fact.key: fact for fact in telemetry if fact.key in PRESENTATION_RAW_KEYS}

    def text(self, key: str, *, units: bool = True) -> str:
        """Render one field from the allowlisted Model Observation slots."""
        return _text(self._facts.get(_model_key(key)), units)

    def telemetry_text(self, key: str) -> str:
        """Render one Raw field from the worker's scoped, read-only grant."""
        return _text(self._telemetry.get(_model_key(key)), True)

    def model_fields(self) -> tuple[str, tuple[str, ...]]:
        """List the complete fixed-order model plane with per-field provenance."""
        rows = []
        for key in FIELD_ORDER:
            fact = self._facts.get(key)
            if fact is None:
                rows.append(f"{key}  ·  UNAVAILABLE")
                continue
            value = _text(fact, True)
            if fact.status == Status.VALID:
                value = f"VALID {value}"
            rows.append(f"{key}  ·  {value}  ·  来源 {fact.source}  ·  {_sample_time(fact)}")
        return f"Model Observation 全字段（{len(FIELD_ORDER)}）", tuple(rows)

    def top_time(self) -> str:
        snapshot = self.model.snapshot
        return f"t={snapshot.sim_seconds:.2f} s · tick {snapshot.tick} · 裁判剩余 {self.text('stage_remaining_s')}"

    def timing_line(self) -> str:
        snapshot = self.model.snapshot
        return (f"采集 {snapshot.acquired_ns / 1e9:.3f} s · 接收 {snapshot.received_ns / 1e9:.3f} s"
                "（宿主单调时钟）")

    def robots(self) -> tuple[RobotDisplay, ...]:
        team = self.model.snapshot.team
        rows = []
        for slot in SLOTS:
            entity_id = slot + (100 if team == "blue" else 0)
            key = f"data.robots[{slot}].position"
            x, y = (self._facts.get(f"{key}.{axis}") for axis in ("x", "y"))
            position = None
            shown = f"x {_text(x, True)} · y {_text(y, True)}"
            if x is None or y is None:
                status = Status.UNAVAILABLE
            elif x.entity_id != entity_id or y.entity_id != entity_id:
                status, shown = Status.INVALID, "INVALID（实体身份不一致）"
            elif x.status == y.status == Status.VALID:
                if (x.frame == y.frame == FIELD_FRAME and x.clock_domain == y.clock_domain == "simulation_tick"
                        and x.sample_tick is not None and x.sample_tick == y.sample_tick
                        and x.sampled_ns is not None and x.sampled_ns == y.sampled_ns
                        and all(type(fact.value) in (float, int) and isfinite(fact.value) for fact in (x, y))):
                    status, position = Status.VALID, (float(x.value), float(y.value))
                else:
                    status, shown = Status.INVALID, "INVALID（坐标系或采样不一致）"
            else:
                status = next(state for state in (Status.INVALID, Status.STALE, Status.UNKNOWN, Status.UNAVAILABLE)
                              if state in (x.status, y.status))
            hp = self.text("self_hp") if slot == 7 else self.text(f"robots[{slot}].hp")
            rows.append(RobotDisplay(slot, entity_id, team, position, shown, status, hp))
        return tuple(rows)

    def structures(self) -> tuple[StructureDisplay, ...]:
        return tuple(StructureDisplay(
            ident, name, team, kind, self.text(f"structures[{ident}].hp"), Status.UNAVAILABLE.name,
            _text(self._facts.get(f"data.areas[{ident}].control"), False, _CONTROL),
        ) for ident, name, team, kind in _STRUCTURES)

    def summary_lines(self) -> tuple[str, str]:
        own = self.model.snapshot.team
        structures = self.structures()
        buildings = [row for row in structures if row.team == own]
        buildings.extend(row for row in reversed(structures) if row.team != own)
        return (
            "  ·  ".join(f"{row.name} {row.hp}" for row in buildings),
            f"累计控制度　红方 {self.text('teams[1].control_degree', units=False)}  ·  "
            f"蓝方 {self.text('teams[2].control_degree', units=False)}",
        )

    def panel(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        robots = self.robots()
        sentry = robots[-1]
        posture = _text(self._facts.get("data.sentry.posture"), False, _POSTURES)
        return (
            ("哨兵自身", (
                f"HP {sentry.hp_text} / {self.text('self_max_hp')}  ·  {sentry.position_text}",
                f"车体 yaw UNAVAILABLE  ·  姿态 {posture}  ·  强化 {self.text('sentry.posture_enhanced')}",
                f"姿态余量  进攻 {self.text('sentry.attack_remaining_s')}  ·  "
                f"防御 {self.text('sentry.defence_remaining_s')}  ·  移动 {self.text('sentry.move_remaining_s')}",
                f"强化余量  进攻 {self.text('sentry.enhanced_attack_remaining_s')}  ·  "
                f"防御 {self.text('sentry.enhanced_defence_remaining_s')}  ·  "
                f"移动 {self.text('sentry.enhanced_move_remaining_s')}",
                f"缓冲能量 {self.text('buffer_energy_j')}  ·  金币 {self.text('gold')}",
                f"回血 {self.text('buffs.recovery_percent')}  ·  防御增益 {self.text('buffs.defence_percent')}",
                f"冷却增益 {self.text('buffs.cooling_per_second')}  ·  is_firing {self.text('is_firing')}",
            )),
            ("Raw 裁判字段 · 只读", (
                f"热量 {self.telemetry_text('heat')}  ·  上限 {self.telemetry_text('heat_limit')}",
                f"17 mm 弹量 {self.telemetry_text('allowance_17mm')}  ·  42 mm {self.telemetry_text('allowance_42mm')}",
                f"模块朝向 yaw {self.telemetry_text('self_module_yaw_deg')}",
            )),
            (f"队友位置 · {FIELD_FRAME}", tuple(
                f"{row.slot} 号（ID {row.entity_id}） {row.position_status.name}  ·  {row.position_text}  ·  HP {row.hp_text}"
                for row in robots if row.slot != 7
            )),
            ("建筑和场地", tuple(
                f"{row.name}  {row.hp}  ·  上限 {row.hp_max}  ·  {row.control}" for row in self.structures()
            ) + (
                f"小能量机关 {_text(self._facts.get('data.mechanisms[2].state'), False, _MECHANISM)}  ·  "
                f"大能量机关 {_text(self._facts.get('data.mechanisms[3].state'), False, _MECHANISM)}",
            )),
            ("观测时间", (self.timing_line(),
                "源更新时间（仿真）  " + "  ·  ".join(
                    f"{name} {_sample_time(self._facts[key]) if key in self._facts else 'UNKNOWN'}"
                    for name, key in (("位置", "data.robots[7].position.x"),
                                      ("建筑", "data.structures[1].hp"), ("资源", "data.gold"))
                ),
            )),
        )
