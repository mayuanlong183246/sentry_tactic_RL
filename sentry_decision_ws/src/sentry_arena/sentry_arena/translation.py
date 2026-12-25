"""Explicit allowlist from the private process transport to the public typed input."""
from sentry_interfaces.msg import (
    BattlefieldState, BattlefieldUpdate, Sample, RobotState, StructureState,
    TeamState, AreaState, MechanismState,
)

SCALARS = ("game_type", "phase", "stage_remaining_s", "winner", "self_hp", "self_max_hp",
           "heat_limit", "cooling_per_second", "heat", "buffer_energy_j", "allowance_17mm", "gold", "fortress_allowance", "enemy_dart_hit_time_s", "enemy_dart_hit_target",
           "effective_cooling_per_second", "effective_chassis_power_limit_w", "incoming_damage_multiplier", "heat_locked")
COLLECTIONS = {
    "robots": (RobotState, "robot_id", ("hp", "position")),
    "structures": (StructureState, "structure_id", ("hp", "operational_status")),
    "teams": (TeamState, "team_id", ("control_degree",)),
    "areas": (AreaState, "area_id", ("control", "controller_team", "control_level",
                                     "red_active", "blue_active", "transition_progress_s")),
    "mechanisms": (MechanismState, "mechanism_id", ("state",)),
}


def put(field, value):
    if value is None:
        return
    field.sample.source = Sample.ARENA
    field.sample.origin = Sample.ORIGIN_ARENA
    field.sample.status = {"invalid": Sample.INVALID, "unavailable": Sample.UNAVAILABLE}.get(
        value if isinstance(value, str) else "", Sample.VALID)
    if field.sample.status == Sample.VALID:
        field.value = value


def put_position(field, value):
    if value is None:
        return
    field.sample.source = Sample.ARENA
    field.sample.origin = Sample.ORIGIN_ARENA
    if (not isinstance(value, dict) or value.get("frame_id") != "rmuc_2027_field"
            or not all(type(value.get(axis)) in (int, float) for axis in ("x", "y"))
            or not 0 <= value["x"] <= 28 or not 0 <= value["y"] <= 15):
        field.sample.status = Sample.INVALID
        return
    field.frame_id = value["frame_id"]
    field.x, field.y = float(value["x"]), float(value["y"])
    field.sample.status = Sample.VALID


def update(message):
    out = BattlefieldUpdate()
    out.kind = message["kind"]
    out.sequence = message["sequence"]
    out.mask = message["mask"]
    out.sample_seconds = float(message["seconds"])
    out.arena_monotonic_ns = message.get("arena_monotonic_ns", 0)
    out.arena_request_monotonic_ns = message.get("request_monotonic_ns", 0)
    out.schema_version = BattlefieldState.VERSION
    out.session_id = message["session"]
    out.lifecycle = message["lifecycle"]
    # Historical recorded inputs predate side selection and were always red.
    out.own_team, out.self_robot_id = {"red": (1, 7), "blue": (2, 107)}[message.get("own_team", "red")]
    out.source = Sample.ARENA
    values = message["values"]
    for name in SCALARS:
        put(getattr(out.values, name), values.get(name))
    for name in ("posture", "posture_enhanced", "attack_remaining_s", "defence_remaining_s", "move_remaining_s",
                 "enhanced_attack_remaining_s", "enhanced_defence_remaining_s", "enhanced_move_remaining_s"):
        put(getattr(out.values.sentry, name), values.get("sentry", {}).get(name))
    for name, (cls, id_name, fields) in COLLECTIONS.items():
        dest = getattr(out.values, name)
        for item in values.get(name, []):
            row = cls()
            setattr(row, id_name, item[id_name])
            for key in fields:
                setter = put_position if key == "position" else put
                setter(getattr(row, key), item.get(key))
            dest.append(row)
    return out
