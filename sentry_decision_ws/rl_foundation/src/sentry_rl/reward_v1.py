"""Team reward ledger. Only scoped referee fields, never spectator frames."""
from hashlib import sha256
import json
import math

from .observation import Status as S
from .policy_observation import CONFIG

SPEC = CONFIG["reward"]
TABLE = SPEC["q_transitions"]
PHI = (1., .5, -1.)
EXPECTED = {f"{i}->{j}": .5*(PHI[j]-PHI[i]) for i in range(3) for j in range(3) if i != j}
if SPEC != dict(enabled=True, control_coefficient=1., hp_coefficient=.5, hp_unit=1000,
                switch_penalty=-.5, q_transitions={"own": EXPECTED, "enemy": EXPECTED}):
    raise ValueError("reward configuration differs from the signed V1.0 table")
VERSION = "reward-v1.0"
RULE_HASH = sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()


def number(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def capture(view):
    ref = view.data["referee"]
    own, tick = view.team, view.frame.tick
    enemy = "blue" if own == "red" else "red"
    result = dict(team=own, tick=tick, rebuilds=[])
    status = {}

    def add(key, v, valid):
        status[key] = int(S.UNKNOWN if v is None else S.VALID if valid else S.INVALID)
        result[key] = v if valid else None

    control = ref.get("control", {}).get(own)
    add("control", control, number(control))
    for side, team in (("own", own), ("enemy", enemy)):
        hp = ref.get("outposts", {}).get(team, {}).get("hp")
        add(side+"_hp", hp, number(hp))
        area = ref.get("positions", {}).get(team+"_outpost", {})
        owner, level = area.get("controller"), area.get("control")
        valid = owner in (own, enemy) and level in ("full", "temporary")
        code = (0 if level == "full" else 1) if owner == own else 2
        add(side+"_q", None if None in (owner, level) else code, valid)
    status["events"] = int(S.VALID if isinstance(ref.get("events"), list) else S.UNAVAILABLE)
    for e in ref.get("events") or ():
        # after_step_2027 publishes events before incrementing the frame tick.
        if e.get("tick") != tick - 1 or e.get("type") != "outpost_rebuilt":
            continue
        result["rebuilds"].append([e["id"], e["position"], e["hp"]])
    result["status"] = status
    return result


def switch_evidence(row, feedback, previous, facts, order, policy=None):
    """Only the acceptance following a confirmed cancellation counts as a replacement."""
    old, new = row["prior_command"], row["command_id"]
    begin, end = row["feedback_range"]
    key = row["decision_id"]
    evidence = dict(decision_id=key, prior_command=old, command_id=new, count=0)

    def exempt(reason):
        return dict(evidence, reason=reason)

    if old is None:
        return exempt("no_unfinished_task")
    if old == new:
        return exempt("same_command")
    if new is None:
        return exempt("no_replacement")
    window = feedback[begin:end]
    accepted = [e for e in window if e["command_id"] == new and e["decision_id"] == key
                and e["state"] == "ACCEPTED"]
    if not accepted:
        return exempt("not_accepted")
    if len(accepted) != 1:
        raise ValueError("duplicate replacement")
    old_events = [e for e in feedback[:begin] if e["command_id"] == old]
    if not old_events:
        raise ValueError("unlinked prior command")
    task = old_events[-1]
    if task["state"] in ("SUCCEEDED","FAILED","REJECTED","CANCELLED","TIMED_OUT"):
        return exempt("prior_terminal")
    if task["action_id"] == accepted[0]["action_id"]:
        return exempt("same_target")
    cancelled = [e for e in window if e["command_id"] == old and e["state"] == "CANCELLED"]
    if (len(cancelled) != 1 or cancelled[0]["tick"] > accepted[0]["tick"] or not any(
            e["command_id"] == old and e["state"] == "CANCEL_REQUESTED" for e in window)):
        raise ValueError("unconfirmed switch")
    if not row["action_mask"][order.index(task["action_id"])]:
        return exempt("target_invalid")
    if row["takeover"] or row["truncated"]:
        return exempt("operator_interruption")
    if previous:
        started = next(e["tick"] for e in old_events if e["state"] == "ACCEPTED")
        if (any(c["tick"] > started for c in previous["reward"]["changes"]) or
                any(f["rebuilds"] and f["tick"] > started for f in previous["referee"][1:])):
            return exempt("outpost_change")
    if row["selected"] in ("R01","R02"):
        valid = {f["key"]: f["value"] for f in facts if f["status"] == S.VALID}
        hp, maximum = valid.get("data.self_hp"), valid.get("data.self_max_hp")
        if hp is not None and maximum is not None and 0 < hp < maximum:
            return exempt("recovery_needed")
        if row["selected"] == "R01" and policy is not None:
            # Use only the already authorized, retrospective resource delta.
            if policy.resource_decreased():
                return exempt("recent_resource_decrease")
    return dict(evidence, count=1, reason="voluntary_active_task_replacement")


def settle(frames, decision_id, switch=None):
    """Calculate one contiguous (start, end] interval, without mutating a running score."""
    if len(frames) < 2 or not isinstance(decision_id, str) or not decision_id:
        raise ValueError("missing decision interval")
    team = frames[0]["team"]
    opposite = {"red": "blue", "blue": "red"}[team]
    errors, seen = set(), set()
    parts = dict(control_delta=0., own_outpost_transition=0., enemy_outpost_transition=0.,
                 own_outpost_damage=0., enemy_outpost_damage=0.)
    changes = []
    for i, f in enumerate(frames):
        if type(f["tick"]) is not int or f["team"] != team or f["tick"] != frames[0]["tick"]+i:
            raise ValueError("non-contiguous referee stream")
        for key in ("control", "own_hp", "enemy_hp", "own_q", "enemy_q", "events"):
            status = S(f["status"][key])
            if status != S.VALID:
                errors.add(key+"."+status.name)
            elif key != "events" and (not number(f[key]) or (key.endswith("_q") and (type(f[key]) is not int or f[key] not in (0, 1, 2)))):
                raise ValueError("invalid referee value")
        if not i:
            continue
        old = frames[i-1]
        rebuilt = {"own": 0., "enemy": 0.}
        for identity, position, hp in f["rebuilds"]:
            side = {team+"_outpost": "own", opposite+"_outpost": "enemy"}[position]
            if (not isinstance(identity, str) or not identity.startswith(str(f["tick"]-1)+":")
                    or identity in seen or not number(hp) or hp == 0):
                raise ValueError("invalid rebuild")
            seen.add(identity)
            rebuilt[side] += hp

        def valid(key):
            return f["status"][key] == old["status"][key] == S.VALID

        if not valid("control"):
            parts["control_delta"] = None
        elif f["control"] < old["control"]:
            errors.add("control_decreased")
            parts["control_delta"] = None
        elif parts["control_delta"] is not None:
            parts["control_delta"] += f["control"]-old["control"]
        for side in rebuilt:
            hp, q, key = side+"_hp", side+"_q", side+"_outpost_damage"
            if not valid(hp) or not valid("events"):
                parts[key] = None
            elif parts[key] is not None:
                damage = old[hp]+rebuilt[side]-f[hp]
                if damage < 0:
                    errors.add("unexplained_hp_increase_"+side)
                    parts[key] = None
                else:
                    parts[key] += damage
            q_part = side+"_outpost_transition"
            if not valid(q):
                parts[q_part] = None
            elif f[q] != old[q]:
                edge = f"{old[q]}->{f[q]}"
                weight = TABLE[side][edge]
                if parts[q_part] is not None:
                    parts[q_part] += weight
                changes.append(dict(decision_id=decision_id, tick=f["tick"], sim_s=f["tick"]/20,
                                    side=side, edge=edge, weight=weight))
    if switch is None:
        switch = dict(decision_id=decision_id, count=0, reason="no_task_interval")
    if switch["decision_id"] != decision_id or type(switch["count"]) is not int or switch["count"] not in (0, 1):
        raise ValueError("invalid switch evidence")
    parts["unjustified_switch_penalty"] = SPEC["switch_penalty"]*switch["count"]
    own, enemy = parts["own_outpost_damage"], parts["enemy_outpost_damage"]
    parts["hp_reward"] = None if None in (own, enemy) else SPEC["hp_coefficient"]*(enemy-own)/SPEC["hp_unit"]
    total = None if errors else math.fsum((SPEC["control_coefficient"]*parts["control_delta"],
        parts["own_outpost_transition"], parts["enemy_outpost_transition"], parts["hp_reward"],
        parts["unjustified_switch_penalty"]))
    parts["total_reward"] = total
    return dict(version=VERSION, enabled=True, components=parts, value=total,
                switch=switch, changes=changes, errors=sorted(errors))
