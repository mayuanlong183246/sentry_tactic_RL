"""Map the robot-7 observation to the audited ROS input allowlist."""
import math
import re
import struct

SLOTS = (1, 3, 4, 7)
AREAS = ("red_base", "blue_base", "red_outpost", "blue_outpost")
RATES = {0: 1, 1: 3, 2: 10, 3: 10, 4: 10, 5: 10, 6: 10, 7: 1, 8: 1}
TEAM = {"red": 1, "blue": 2}
FIELD_WIDTH_M = 28
FIELD_HEIGHT_M = 15


def sample_value(row, key, default=None):
    """Keep absent fields distinct from explicit nulls or malformed parent objects."""
    if row is None:
        return None
    if not isinstance(row, dict):
        return "invalid"
    value = row.get(key, default)
    return "invalid" if key in row and value is None else value


def uint(value, *, rounding="nearest"):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 65535:
        return "invalid"
    return math.ceil(value) if rounding == "up" else math.floor(value + 0.5)


def exact_uint16(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 65535 or int(value) != value:
        return "invalid"
    return int(value)


def control_degree(value):
    """Project integer projection of the Arena running accumulator."""
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 65535:
        return "invalid"
    return math.floor(value)


def field_position(robot, arena):
    """Convert an observed rigid-body origin from MiniMap axes to project axes."""
    if (arena.get("name"), arena.get("width"), arena.get("height")) != (
        "rmuc2027", FIELD_WIDTH_M, FIELD_HEIGHT_M
    ):
        return None
    x, y = sample_value(robot, "x"), sample_value(robot, "y")
    if x is None or y is None:
        return None
    if (type(x) not in (int, float) or type(y) not in (int, float)
            or not 0 <= x <= FIELD_WIDTH_M or not 0 <= y <= FIELD_HEIGHT_M):
        return "invalid"
    return {"frame_id": "rmuc_2027_field", "x": FIELD_WIDTH_M - x, "y": FIELD_HEIGHT_M - y}


def enum(value, choices):
    if value is None:
        return None
    return choices.get(value, "invalid") if isinstance(value, str) else "invalid"


def boolean(value):
    return value if value is None or type(value) is bool else "invalid"


def number(value, low=0., high=1e9):
    if value is None:
        return None
    return float(value) if type(value) in (int, float) and math.isfinite(value) and low <= value <= high else "invalid"


def structure_snapshot(obs, referee):
    # In 2027, damage_structure_2027 treats raw HP <= 0 as destroyed and
    # set_position restores positive HP on rebuild. ever_destroyed is historical.
    recognized = type(obs.get("api_version")) is int and obs["api_version"] == 3 and obs.get("season") == "2027"
    rows = []
    for kind in ("bases", "outposts"):
        structures = sample_value(referee, kind)
        for color in TEAM:
            raw_hp = sample_value(sample_value(structures, color), "hp")
            if not recognized:
                status = "unavailable"
            elif raw_hp is None:
                status = None
            elif type(raw_hp) not in (int, float) or not 0 <= raw_hp < math.inf:
                status = "invalid"
            else:
                status = 1 if raw_hp <= 0.0 else 0
            rows.append({"structure_id": len(rows) + 1, "hp": uint(raw_hp), "operational_status": status})
    return rows


def roster(rows):
    """An observation list is a complete collection. Never choose between duplicates."""
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not isinstance(r.get("id"), str) for r in rows):
        return {}, True
    ids = [r["id"] for r in rows]
    for row in rows:
        match = re.fullmatch(r"(red|blue)-([1-7])", row["id"])
        if (not match or ("team" in row and row["team"] != match[1])
                or ("slot" in row and row["slot"] != int(match[2]))):
            return {}, True
    return ({}, True) if len(ids) != len(set(ids)) else ({r["id"]: r for r in rows}, False)


def posture_fields(obs, own, rules):
    posture = enum(sample_value(own, "posture"), {"attack": 1, "defense": 2, "move": 3})
    # These four optional Robot fields explicitly use #[serde(default)] in lib.rs.
    # Interpret omissions only for a recognized complete current-engine Robot.
    complete = (obs.get("api_version") == 3 and obs.get("season") == "2027"
                and own.get("team") == obs["team"] and own.get("slot") == 7
                and own.get("role") == "sentry" and all(k in own for k in (
                    "hp", "max_hp", "heat", "max_heat", "cooling_rate", "cooling_multiplier",
                    "cooling_bonus", "power_limit", "alive", "defense_buff", "vulnerability",
                    "overheated", "heat_permanent_lock")))
    complete = (complete and type(obs.get("api_version")) is int
                and all(number(own.get(k)) not in (None, "invalid") for k in (
                    "hp", "max_hp", "heat", "max_heat", "cooling_rate", "cooling_multiplier",
                    "cooling_bonus", "power_limit", "defense_buff", "vulnerability"))
                and all(type(own.get(k)) is bool for k in ("alive", "overheated", "heat_permanent_lock")))
    enhanced = boolean(sample_value(own, "posture_enhanced", False if complete else None))
    sentry = {"posture": posture, "posture_enhanced": enhanced}
    config = (rules or {}).get("sentry", {}).get("posture", {})
    for key, budget_key, names in (
        ("posture_time", "decay_after_s", ("attack_remaining_s", "defence_remaining_s", "move_remaining_s")),
        ("posture_enhanced_time", "enhanced_budget_s", ("enhanced_attack_remaining_s", "enhanced_defence_remaining_s", "enhanced_move_remaining_s")),
    ):
        times = own.get(key, [0., 0., 0.] if complete else None)
        budget = number(config.get(budget_key), high=255)
        bad = (key in own or times is not None) and (not isinstance(times, list) or len(times) != 3
                                                    or any(number(t) in (None, "invalid") for t in times))
        for i, name in enumerate(names):
            sentry[name] = ("invalid" if bad or budget == "invalid" else None
                            if times is None or budget is None else uint(max(0., budget-times[i]), rounding="up"))
    base, multiplier, bonus = [number(sample_value(own, k)) for k in ("cooling_rate", "cooling_multiplier", "cooling_bonus")]
    cooling = None
    if "invalid" in (base, multiplier, bonus):
        cooling = "invalid"
    elif all(v is not None for v in (base, multiplier, bonus)):
        cooling = max(base*multiplier, base+bonus)
        if posture in (2, 3):
            # Current Arena defense/move reductions are identical for all effect
            # states. Read public rules, not a duplicated numeric constant.
            ratios = [config.get(own["posture"], {}).get(s, {}).get("cooling_ratio")
                      for s in ("normal", "decayed", "enhanced")]
            cooling = (cooling*ratios[0] if all(number(r, high=1) not in (None, "invalid") for r in ratios)
                       and len(set(ratios)) == 1 else None)
        elif posture != 1:
            cooling = "invalid" if posture == "invalid" else None
    defense, vulnerability = [number(sample_value(own, k), high=1) for k in ("defense_buff", "vulnerability")]
    incoming = ("invalid" if "invalid" in (defense, vulnerability) else None
                if None in (defense, vulnerability) else 1.-defense+vulnerability)
    alive = boolean(sample_value(own, "alive"))
    power = "unavailable" if alive is False else number(sample_value(own, "power_limit"), high=200) if alive is True else alive
    return {"sentry": sentry, "effective_cooling_per_second": cooling,
            "effective_chassis_power_limit_w": power, "incoming_damage_multiplier": incoming}


def mechanism_states(observation, team):
    # observed_runes publishes the own team's mode/status without a visibility condition.
    # start_rune prevents a second mode from activating while the first is in progress.
    rune = observation.get("runes", {}).get(team, {})
    mode, status = rune.get("mode"), rune.get("status")
    if mode is None or status is None:
        small = large = None
    elif mode not in ("small", "large") or status not in ("idle", "active", "activating"):
        small = large = "invalid"
    else:
        state = {"idle": 0, "active": 1, "activating": 2}[status]
        small, large = (state, 0) if mode == "small" else (0, state)
    return [{"mechanism_id": i, "state": {2: small, 3: large}.get(i, "unavailable")}
            for i in range(1, 14)]


def active_teams(active):
    if active is None:
        return None, None
    if (not isinstance(active, list) or len(active) > len(TEAM)
            or any(not isinstance(name, str) or name not in TEAM for name in active)
            or len(set(active)) != len(active)):
        return "invalid", "invalid"
    return "red" in active, "blue" in active


def transition_progress(value, threshold):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        return "invalid"
    if threshold is None:
        return None
    if type(threshold) not in (int, float) or not 0 < threshold < math.inf or value >= threshold:
        return "invalid"
    # FloatFact travels as float32. A sample that rounds to the threshold cannot
    # represent the observed, still-in-progress state on the ROS wire.
    if struct.unpack("f", struct.pack("f", value))[0] >= threshold:
        return "invalid"
    return float(value)


def area_snapshot(positions, own_team, threshold):
    rows = []
    for area_id, key in enumerate(AREAS, 1):
        area = sample_value(positions, key)
        controller = enum(sample_value(area, "controller"), TEAM)
        level = enum(sample_value(area, "control"), {"full": 0, "temporary": 1})
        if "invalid" in (controller, level):
            relative = "invalid"
        elif controller is None or level is None:
            relative = None
        else:
            relative = level if controller == TEAM[own_team] else 2
        red_active, blue_active = active_teams(sample_value(area, "active"))
        rows.append({
            "area_id": area_id, "control": relative, "controller_team": controller,
            "control_level": level, "red_active": red_active, "blue_active": blue_active,
            "transition_progress_s": transition_progress(sample_value(area, "progress"), threshold),
        })
    return rows


def fields(obs, group, rules=None):
    team = obs["team"]
    referee = obs.get("referee", {})
    observed, duplicate = roster(obs.get("robots", []))
    own = observed.get(f"{team}-7", {})
    if group == 0:
        running = referee.get("status") == "running"
        return {"game_type": 1 if obs.get("season") == "2027" else None,
                "phase": enum(sample_value(referee, "status"), {"ready": 0, "running": 4, "finished": 5}),
                "stage_remaining_s": uint(sample_value(obs, "remaining"), rounding="up") if running else None}
    if group == 1:
        health, bad = roster(referee.get("robots", []))
        control = referee.get("control", {}) if referee.get("status") == "running" else {}
        return {"robots": [{"robot_id": slot + (100 if team == "blue" else 0),
                            "hp": "invalid" if bad else uint(sample_value(health.get(f"{team}-{slot}", {}), "hp")),
                            "position": None} for slot in SLOTS],
                "structures": structure_snapshot(obs, referee),
                "teams": [{"team_id": i, "control_degree": control_degree(sample_value(control, color))}
                          for color, i in TEAM.items()]}
    if group == 2:
        # Arena's power value is a limit, but wire units/scaling are unconfirmed.
        values = {key: uint(sample_value(own, source)) for key, source in
                  (("self_hp", "hp"), ("self_max_hp", "max_hp"), ("heat_limit", "max_heat"))}
        # apply_performance_2027 sets the base rate; posture and other buffs are separate.
        values["cooling_per_second"] = exact_uint16(sample_value(own, "cooling_rate"))
        return {k: "invalid" if duplicate else v for k, v in values.items()}
    if group == 3:
        locks = [boolean(sample_value(own, k)) for k in ("overheated", "heat_permanent_lock")]
        locked = "invalid" if "invalid" in locks else None if None in locks else any(locks)
        return {k: "invalid" if duplicate else v for k, v in {
            "heat": uint(sample_value(own, "heat")), "buffer_energy_j": uint(sample_value(own, "buffer_energy_j")), "heat_locked": locked}.items()}
    if group == 4:
        economy = referee.get("economy", {})
        return {"allowance_17mm": "invalid" if duplicate else uint(sample_value(own, "ammo")), "gold": uint(sample_value(economy, "resources")),
                "fortress_allowance": uint(sample_value(economy, "fortress_ammo"))}
    if group == 5:
        values = posture_fields(obs, own, rules)
        if duplicate:
            values["sentry"] = {k: "invalid" for k in values["sentry"]}
            values.update({k: "invalid" for k in values if k != "sentry"})
        return values
    if group == 6:
        threshold = sample_value(sample_value(rules, "control"), "capture_s")
        positions = sample_value(sample_value(obs, "referee"), "positions")
        return {"areas": area_snapshot(positions, team, threshold),
                "mechanisms": mechanism_states(obs, team),
                "enemy_dart_hit_time_s": "unavailable", "enemy_dart_hit_target": "unavailable"}
    if group in (7, 8):
        slots = (7,) if group == 7 else (1, 3, 4)
        arena = obs.get("arena", {})
        return {"positions": [{"robot_id": slot + (100 if team == "blue" else 0),
                               "position": "invalid" if duplicate else field_position(observed.get(f"{team}-{slot}", {}), arena)}
                              for slot in slots]}
    raise ValueError("unknown sampling group")


class Sampler:
    """Schedule groups in match seconds; never invent unavailable samples."""
    def __init__(self, rules=None):
        self.periods = {}
        self.rules = rules
        self.last_time = -1.
        self.last_phase = None
        self.force = False

    def resume(self):
        self.force = True

    def update(self, observation):
        t = observation["time"]
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError("invalid observation time")
        if t <= self.last_time:
            return 0, {}
        self.last_time = t
        phase = observation.get("referee", {}).get("status")
        mask, values = 0, {}
        for group, hz in RATES.items():
            period = math.floor(t * hz + 1e-8)
            if self.force or (group == 0 and phase != self.last_phase) or self.periods.get(group, -1) < period:
                self.periods[group] = period
                mask |= 1 << group
                new = fields(observation, group, self.rules)
                positions = new.pop("positions", [])
                values.update(new)
                if positions:
                    robots = {r["robot_id"]: r for r in values.get("robots", [])}
                    for r in positions:
                        robots.setdefault(r["robot_id"], {}).update(r)
                    values["robots"] = list(robots.values())
        self.force = False
        self.last_phase = phase
        return mask, values
