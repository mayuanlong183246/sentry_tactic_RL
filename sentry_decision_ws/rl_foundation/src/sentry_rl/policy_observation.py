"""Owner-approved Arena V1 policy observation and causal history."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from .observation import Status as S, FIELD_ORDER, SCHEMA_SHA256, FIELD_FRAME, DEFINITIONS

CONFIG = json.loads(Path(__file__).with_name("config").joinpath("policy_v1.json").read_text())
VERSION = CONFIG["version"]
SELF = tuple(tuple(v) if isinstance(v, list) else v for v in CONFIG["self_fields"])
SELF_NAMES = ("self_x", "self_y", "self_hp_ratio", "buffer_energy_j", "posture_enhanced",
              "attack_remaining_s", "defence_remaining_s", "move_remaining_s",
              "enhanced_attack_remaining_s", "enhanced_defence_remaining_s", "enhanced_move_remaining_s",
              "RESERVED_11", "RESERVED_12", "RESERVED_13")
DEFS = {f.key: f for f in DEFINITIONS}
if (len(SELF) != 14 or SELF[11:] != (None,)*3 or any(not f for f in SELF[:11])
        or SELF[2] != ("data.self_hp", "data.self_max_hp")
        or any(k not in FIELD_ORDER for k in SELF[:11] if isinstance(k, str))):
    raise ValueError("incompatible self observation contract")
RESULTS = ("SUCCEEDED", "REJECTED", "FAILED", "TIMED_OUT", "CANCELLED")
CATEGORIES = {30: (0, 4, 5), 31: (1, 2, 3), **{i: (0, 1, 2) for i in range(32, 36)}, 67: RESULTS}
NUMERIC = tuple(i for i in range(68) if i not in CATEGORIES)
WINDOWS = (5, 15, 30)
HISTORY = ("own_control", "enemy_control", "own_base_hp", "own_outpost_hp",
           "enemy_base_hp", "enemy_outpost_hp", "self_hp", "heat", "allowance_17mm")
NAMES = SELF_NAMES + tuple(
    f"robots[{slot}].{key}" for slot in (1, 3, 4) for key in ("hp", "position.x", "position.y")
) + ("stage_remaining_s", *HISTORY[:6], "phase", "sentry.posture",
     "own_base", "enemy_base", "own_outpost", "enemy_outpost") + tuple(
    f"delta_{sec}s.{key}" for sec in WINDOWS for key in HISTORY
) + ("elapsed_s", "since_switch_s", "switches_30s", "failures", "last_result", "is_firing")
assert len(NAMES) == 69 and len(NUMERIC) == 61
HASH = sha256(json.dumps([VERSION, SCHEMA_SHA256, SELF, NAMES, CATEGORIES, CONFIG["normalization"]]).encode()).hexdigest()


def keys(team):
    if team not in ("red", "blue"):
        raise ValueError("unknown team")
    a = 1 if team == "red" else 2
    b = 3-a
    return SELF + tuple("data."+k for k in NAMES[14:23]) + (
        "data.stage_remaining_s", f"data.teams[{a}].control_degree", f"data.teams[{b}].control_degree",
        *(f"data.structures[{i}].hp" for i in (a, a+2, b, b+2)), "data.phase", "data.sentry.posture",
        *(f"data.areas[{i}].control" for i in (a, b, a+2, b+2)))


def delta(now, then):
    if now[1] != S.VALID:
        return None, now[1]
    if then[1] != S.VALID:
        return None, then[1]
    return now[0]-then[0], S.VALID


def memory(events, tick):
    target = active = last = None
    switches, failures = [], 0
    previous = -1
    for e in events:
        t, state, action = e["tick"], e["state"], e["action_id"]
        if not previous <= t <= tick:
            raise ValueError("out of order feedback")
        previous = t
        if state == "ACCEPTED":
            if target != action:
                if target is not None:
                    switches.append(t)
                failures = 0
            target, active = action, t
        elif state in RESULTS:
            last = state
            if state != "REJECTED":
                active = None
            if target == action:
                if state in ("FAILED", "TIMED_OUT", "REJECTED"):
                    failures += 1
                elif state == "SUCCEEDED":
                    failures = 0
    values = (None if active is None else (tick-active)/20,
              None if not switches else (tick-switches[-1])/20, sum(t > tick-600 for t in switches),
              failures if target else None, last)
    return [(v, S.UNKNOWN if v is None else S.VALID) for v in values]


@dataclass(frozen=True)
class PolicyObservation:
    values: tuple
    status: tuple
    action_mask: tuple

    def resource_decreased(self):
        index = NAMES.index("delta_5s.allowance_17mm")
        return self.status[index] == S.VALID and self.values[index] < 0

    def arrays(self):
        import numpy as np
        status = np.asarray(self.status, dtype=np.uint8)
        valid = status == S.VALID
        continuous = np.array([self.values[i] if valid[i] else 0 for i in NUMERIC], dtype=np.float32)
        discrete = np.array([valid[i] and self.values[i] == v for i, group in CATEGORIES.items()
                             for v in group] + [valid[68] and self.values[68] is True], dtype=np.float32)
        if not np.isfinite(continuous).all():
            raise ValueError("non-finite input")
        return dict(continuous=continuous, discrete=discrete, status=status, valid=valid,
                    status_onehot=np.eye(5, dtype=np.float32)[status],
                    action_mask=np.asarray(self.action_mask, dtype=np.bool_))

    def torch(self):
        import torch
        return {key: torch.from_numpy(x) for key, x in self.arrays().items()}

    def digest(self):
        return sha256(b"".join(x.tobytes() for x in self.arrays().values())).hexdigest()


def self_rows(snapshot, fields):
    """Signed C0..C13, also usable without constructing a legacy feature vector."""
    scope = tuple(snapshot[k] for k in ("episode_id", "session_id", "team", "slot"))
    tick = snapshot["tick"]

    def own(key):
        if key is None:
            return None, S.UNAVAILABLE
        if isinstance(key, tuple):
            hp, maximum = map(own, key)
            for part in (hp, maximum):
                if part[1] != S.VALID:
                    return part
            if maximum[0] <= 0 or hp[0] > maximum[0]:
                return None, S.INVALID
            return hp[0]/maximum[0], S.VALID
        f = fields[key]
        state = S(f["status"])
        if state != S.VALID:
            return None, state
        spec = DEFS[key]
        t, v = f["sample_tick"], f["value"]
        if (type(t) is not int or not 0 <= t <= tick or f["source"] != "arena"
                or f["origin"] != "arena" or f["clock_domain"] != "simulation_tick"
                or f["unit"] != spec.unit or f["ttl_s"] != spec.ttl_s
                or not 0 < f["sampled_ns"] <= f["received_ns"] <= snapshot["received_ns"]):
            return None, S.INVALID
        if spec.ttl_s is not None and (tick-t)/20 > spec.ttl_s + 1e-9:
            return None, S.STALE
        if spec.axis is not None:
            if (f["entity_id"] != (7 if scope[2]=="red" else 107) or f["frame"] != FIELD_FRAME
                    or type(v) not in (int,float) or not 0 <= v <= (28 if spec.axis=="x" else 15)):
                return None, S.INVALID
        elif spec.field_type == "BoolFact":
            if type(v) is not bool:
                return None, S.INVALID
        else:
            limit = 15 if key.startswith("data.sentry.enhanced_") else 180 if key.endswith("_remaining_s") else 65535
            if type(v) is not int or not 0 <= v <= limit:
                return None, S.INVALID
        return v, S.VALID

    if scope[3] != 7:
        raise ValueError("invalid slot")
    rows = [own(k) for k in SELF]
    a, b = (fields[k] for k in SELF[:2])
    if (rows[0][1] == rows[1][1] == S.VALID
            and (a["sample_tick"], a["sampled_ns"]) != (b["sample_tick"], b["sampled_ns"])):
        rows[:2] = [(None, S.INVALID)]*2
    return rows


def independent_flag(fields):
    flag = fields["data.is_firing"]
    state = S(flag["status"])
    if state == S.VALID and (type(flag["value"]) is not bool or flag["origin"] != "independent_observer"
                             or flag["clock_domain"] != "host_monotonic" or flag["ttl_s"] != .3):
        state = S.INVALID
    return flag["value"] if state == S.VALID else None, state


class FeatureAdapter:
    def __init__(self):
        self.scope = None
        self.history = {}

    def encode(self, snapshot, facts, raw, feedback, mask):
        scope = tuple(snapshot[k] for k in ("episode_id", "session_id", "team", "slot"))
        tick = snapshot["tick"]
        if self.scope not in (None, scope) or tick < max(self.history, default=0):
            raise ValueError("new encoder required on reset or rewind")
        if len(mask) != 12 or any(type(v) is not bool for v in mask):
            raise ValueError("invalid mask")
        if tuple(f["key"] for f in facts) != FIELD_ORDER:
            raise ValueError("wrong model field order")
        self.scope = scope
        fields = {f["key"]: f for f in facts}
        # The two explicitly requested deltas are the only raw-only inputs.
        # Neither their absolute values nor any other raw field enters State.
        for f in raw:
            if f["key"] in ("data.heat", "data.allowance_17mm"):
                fields[f["key"]] = f

        def read(key):
            if key not in fields:
                return None, S.UNAVAILABLE
            f = fields[key]
            if f["sample_tick"] is not None and f["sample_tick"] > tick:
                raise ValueError("future sample")
            status = S(f["status"])
            if status != S.VALID:
                return None, status
            if f["sample_tick"] is None or not math.isfinite(f["value"]):
                raise ValueError("invalid sample")
            return f["value"], status

        rows = self_rows(snapshot, fields) + [read(k) for k in keys(scope[2])[14:]]
        current = rows[24:30] + [read("data."+k) for k in HISTORY[-3:]]
        if tick in self.history and self.history[tick] != current:
            raise ValueError("conflicting samples at one tick")
        self.history[tick] = current
        for window in WINDOWS:
            old = self.history.get(tick-window*20)
            rows.extend([(None, S.UNKNOWN)]*9 if old is None else map(delta, current, old))
        self.history = {t: v for t, v in self.history.items() if t >= tick-600}
        if any((e["episode_id"], e["session_id"]) != scope[:2] for e in feedback):
            raise ValueError("foreign feedback")
        rows.extend(memory(feedback, tick))
        rows.append(independent_flag(fields))
        for i, vocab in CATEGORIES.items():
            if rows[i][1] == S.VALID and rows[i][0] not in vocab:
                rows[i] = None, S.INVALID
        return PolicyObservation(tuple(v for v, _ in rows), tuple(int(s) for _, s in rows), tuple(mask))
