"""Allowlist the controlled sentry's motion from the Arena policy observation."""

from math import pi
from sys import float_info

from mapping import field_position, roster


SENTRY_IDS = {"red": 7, "blue": 107}


def controlled_sentry(observation):
    team = observation.get("team")
    if (team not in SENTRY_IDS or observation.get("season") != "2027"
            or observation.get("api_version") != 3 or observation.get("controlled_ids") != ["7"]):
        return None
    robots, invalid = roster(observation.get("robots"))
    robot = robots.get(f"{team}-7")
    if (invalid or robot is None or robot.get("team") != team or robot.get("slot") != 7
            or robot.get("role") != "sentry"):
        return None
    return robot


def observe_motion(observation):
    team = observation.get("team")
    tick = observation.get("tick")
    robot = controlled_sentry(observation)
    arena = observation.get("arena")
    if (robot is None or type(tick) is not int or tick < 0 or not isinstance(arena, dict)
            or not isinstance(field_position(robot, arena), dict)):
        return None

    motion = {key: robot.get(key) for key in ("x", "y", "z", "heading", "vx", "vy", "vz")}
    angular = robot.get("angular_velocity")
    if not isinstance(angular, list) or len(angular) != 3:
        return None
    if not all(type(value) in (int, float) and -float_info.max <= value <= float_info.max
               for value in (*motion.values(), *angular)) or abs(motion["heading"]) > pi:
        return None
    return {**motion, "angular_velocity": angular, "tick": tick, "robot_id": SENTRY_IDS[team]}


def observe_mechanism(observation):
    robot = controlled_sentry(observation)
    if robot is None:
        return None
    supported, progress = robot.get("transform_allowed"), robot.get("transform_progress")
    if type(supported) is not bool or type(progress) not in (int, float) or not 0 <= progress <= 1:
        return None
    return {"robot_id": SENTRY_IDS[observation["team"]], "transform_allowed": supported,
            "transform_progress": progress, "alive": robot.get("alive") is True,
            "model": robot.get("model_slot")}
