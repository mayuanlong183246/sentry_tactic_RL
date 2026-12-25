"""Sim-only Arena policy for the selected team's native slot 7."""
import json
import math
import threading
import time

from arena_navigation import (PORTAL_POSITION_TOLERANCE_M, stop_action, track_goal, track_tunnel,
                              tunnel_roof, tunnel_settled)
from motion import controlled_sentry


SLOT = "7"
COMMAND_LEASE_NS = 650_000_000
EXECUTION_TIMEOUT_NS = 45_000_000_000
EXECUTION_TIMEOUT_SECONDS = 35.0
CROSS_TUNNEL = 4
RETRACT, EXPAND = 1, 2


class ArenaExecutionAdapter:
    """Keep the latest matched M3 command and goal on the private Arena link."""

    def __init__(self):
        self.lock = threading.Lock()
        self.session = None
        self.connected = True
        self.suspended = False
        self.command = self.goal = None
        self.action_since = 0

    def begin(self, session):
        with self.lock:
            if self.session == session:
                return
            self.session = session
            self.suspended = False
            self.command = self.goal = None
            self.action_since = 0

    def read(self, stream):
        try:
            for line in stream:
                self.ingest(json.loads(line))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"Arena execution link failed: {exc}", flush=True)
        finally:
            with self.lock:
                self.connected = False

    def ingest(self, item):
        with self.lock:
            if item["session"] != self.session or not self.connected:
                return
            if item.get("pause") is True:
                self.suspended = True
                return
            stamp, action, received = item["stamp"], item["action"], item["received"]
            if (type(stamp) is not int or stamp <= 0 or type(action) is not int or action not in range(5)
                    or item.get("mechanism", 0) not in (0, RETRACT, EXPAND)
                    or type(received) is not int or not 0 <= time.monotonic_ns() - received <= COMMAND_LEASE_NS):
                return
            if "goal" not in item:
                if self.command and stamp <= self.command["stamp"]:
                    return
                if not self.command or self.command["action"] != action:
                    self.action_since = stamp
                    self.goal = None
                self.command = item
                self.suspended = False
            elif (self.command and action and self.command["action"] == action
                  and self.action_since <= stamp <= self.command["stamp"]
                  and (not self.goal or stamp > self.goal["stamp"])):
                self.goal = item

    def observation(self, timing):
        with self.lock:
            return {"session": self.session, "connected": self.connected,
                    "command": self.command if not self.suspended else None, "goal": self.goal,
                    "sampled": timing["generated_monotonic_ns"]}


def _arena_goal(field):
    if (not isinstance(field, (tuple, list)) or len(field) != 3
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in field)):
        return None
    x, y, yaw = field
    if not (0 <= x <= 28 and 0 <= y <= 15 and -math.pi <= yaw <= math.pi):
        return None
    return 28 - x, 15 - y, math.remainder(yaw + math.pi, 2 * math.pi)


def safe_stop(robot):
    action = stop_action()
    if (robot and robot.get("transform_allowed") is True
            and type(robot.get("transform_progress")) in (int, float)
            and robot["transform_progress"] > 1e-6):
        action["transform"] = True
    return action


def _crossing(robot, arena, command, goal, target, state):
    stopped = safe_stop(robot)
    desired = command.get("mechanism", 0)
    if robot.get("transform_allowed") is not True:
        return "folding_unsupported", stopped
    valid = track_goal(robot, arena, target, position_tolerance=PORTAL_POSITION_TOLERANCE_M)
    if valid[0] in ("invalid_pose", "robot_unavailable"):
        return valid[0], stopped
    paired = goal.get("mechanism", 0)
    if desired == 0:
        if paired != 0:
            return "awaiting_entry", stopped
        if robot["transform_progress"] > 1e-6:
            return "entry_not_expanded", stopped
        state["entry"] = target
        return valid
    if desired == RETRACT and paired == 0:
        if not tunnel_settled(robot, target, tolerance=.12):
            return "retract_interlock", stopped
        return "retracting", {**stopped, "transform": True}
    if paired != RETRACT:
        return "awaiting_exit", stopped
    roof = tunnel_roof(arena, state.get("entry"), target)
    if roof is None:
        return "invalid_tunnel_pair", stopped
    state["tunnel_roof"] = roof
    if desired == EXPAND:
        if not tunnel_settled(robot, target, tolerance=.12):
            return "expand_interlock", stopped
        return "expanding", {**stopped, "transform": False}
    if robot["transform_progress"] < 1 - 1e-6:
        return "retracting", {**stopped, "transform": True}
    status, action = track_tunnel(robot, state["entry"], target)
    return status, {**action, "transform": True}


def _decide(observation, robot, execution, state, seconds, now):
    command, goal = execution["command"], execution["goal"]
    stopped = safe_stop(robot)
    if not execution["connected"]:
        return "link_closed", stopped
    if not command:
        return "no_goal", stopped
    if not 0 <= now - command["received"] <= COMMAND_LEASE_NS:
        return "command_expired", stopped
    if command["action"] == 0:
        return "no_action", stopped
    if not goal:
        return "no_goal", stopped
    if not 0 <= now - execution["sampled"] <= COMMAND_LEASE_NS:
        return "stale_pose", stopped
    if goal["session"] != execution["session"] or goal["action"] != command["action"]:
        return "invalid_session", stopped
    if state["terminal"] and command["action"] != CROSS_TUNNEL:
        return state["terminal"], stopped
    if (now - goal["received"] > EXECUTION_TIMEOUT_NS
            or seconds - state["first_seconds"] > EXECUTION_TIMEOUT_SECONDS):
        return "goal_timeout", stopped
    target = _arena_goal(goal["goal"])
    if target is None:
        return goal.get("error") or "invalid_goal", stopped
    if robot is None:
        return "invalid_pose", stopped
    if command["action"] == CROSS_TUNNEL:
        return _crossing(robot, observation["arena"], command, goal, target, state)
    if "transform" in stopped:
        return "folded_outside_crossing", stopped
    return track_goal(robot, observation["arena"], target)


def act(observation, state, audit_path):
    """Called by Arena's real worker.py and returns its native action tuple."""
    execution = observation["sentry_execution"]
    team, seconds, tick = observation["team"], observation["time"], observation["tick"]
    if team not in ("red", "blue") or observation["controlled_ids"] != [SLOT]:
        raise ValueError("Arena execution policy was assigned an unexpected robot scope")
    goal = execution["goal"]
    robot = controlled_sentry(observation)
    command = execution["command"]
    mechanism = command.get("mechanism", 0) if command else None
    identity = [execution["session"], goal["stamp"] if goal else None]
    previous = state
    if not state or identity != state["identity"]:
        state = {"identity": identity, "first_seconds": seconds, "status": None, "terminal": None}
        if previous and previous["identity"][0] == identity[0] and goal and goal["action"] == CROSS_TUNNEL:
            state["entry"] = previous.get("entry")
    status, action = _decide(observation, robot, execution, state, seconds, time.monotonic_ns())
    progress = robot.get("transform_progress") if robot else None
    if status in ("arrived", "path_unavailable", "invalid_frame", "invalid_goal", "goal_timeout"):
        state["terminal"] = status
    if (not previous or identity != previous["identity"] or status != previous["status"]
            or progress != previous.get("progress") or mechanism != previous.get("mechanism")):
        with open(audit_path, "a", encoding="utf-8") as trace:
            trace.write(json.dumps({"session": execution["session"], "team": team, "slot": SLOT,
                                    "tick": tick, "seconds": seconds, "status": status,
                                    "goal_stamp": identity[1], "goal_field": goal["goal"] if goal else None,
                                    "m3_action": goal["action"] if goal else None,
                                    "mechanism_command": mechanism, "transform_progress": progress,
                                    "tunnel_roof": state.get("tunnel_roof"),
                                    "native_action": action}, allow_nan=False) + "\n")
    return {SLOT: action}, {**state, "status": status, "progress": progress, "mechanism": mechanism}
