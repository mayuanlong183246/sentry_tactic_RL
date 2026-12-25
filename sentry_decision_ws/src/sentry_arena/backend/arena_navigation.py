"""Track one RMUC 2027 Arena pose through native chassis actions."""

import math
from sys import float_info

try:
    from rmuc_arena import sdk
except ModuleNotFoundError as error:
    if error.name != "rmuc_arena":
        raise
    # Arena stages the same SDK beside a trusted-local strategy worker.
    import sdk


POSITION_TOLERANCE_M = 0.15
YAW_TOLERANCE_RAD = 0.10
STOP_LINEAR_MPS = 0.07
STOP_ANGULAR_RAD_S = 0.10
PORTAL_POSITION_TOLERANCE_M = 0.05


def stop_action():
    return {"move": [0.0, 0.0], "brake": True}


def _finite(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _inside_field(point, arena, radius=0.0):
    x, y = point
    return radius <= x <= arena["width"] - radius and radius <= y <= arena["height"] - radius


def track_goal(robot, arena, goal, *, position_tolerance=POSITION_TOLERANCE_M):
    """Return (status, slot action) for a goal in Arena metres and radians.

    Scope, session identity and goal age are checked by the caller. The public
    SDK supplies the obstacle-aware course and scales motion near its waypoint.
    """
    if (not isinstance(arena, dict) or not arena.get("layout_revision")
            or (arena.get("name"), arena.get("width"), arena.get("height")) != ("rmuc2027", 28, 15)):
        return "path_unavailable", stop_action()
    if (not isinstance(robot, dict) or robot.get("role") != "sentry"
            or robot.get("team") not in ("red", "blue")
            or not all(_finite(robot.get(key)) for key in (
                "x", "y", "heading", "vx", "vy", "radius", "speed_reference_mps"))):
        return "invalid_pose", stop_action()
    start = (robot["x"], robot["y"])
    spin = robot.get("angular_velocity")
    transform = robot.get("transform_progress", 0.0)
    if (not _inside_field(start, arena) or not 0 < robot["radius"] < 1
            or robot["speed_reference_mps"] <= 0 or abs(robot["heading"]) > math.pi
            or not _finite(transform) or not 0 <= transform <= 1
            or not isinstance(spin, (list, tuple)) or len(spin) != 3 or not all(map(_finite, spin))):
        return "invalid_pose", stop_action()
    if (robot.get("alive") is not True or robot.get("powered") is not True
            or robot.get("deployed") is not False or robot.get("tipped") is not False):
        return "robot_unavailable", stop_action()
    if not isinstance(goal, (list, tuple)) or len(goal) != 3 or not all(map(_finite, goal)):
        return "path_unavailable", stop_action()
    destination, yaw = tuple(goal[:2]), math.remainder(goal[2], math.tau)
    if not _inside_field(destination, arena, robot["radius"]):
        return "path_unavailable", stop_action()

    # The general-purpose strategy helper allows a goal inside an inflated
    # obstacle, for example when approaching a game fixture. A navigation pose
    # is an arrival position, so its endpoint must have map clearance.
    _, _, clear, in_obstacle = sdk._prepare_chapter4(arena, robot["team"], transform >= .99)
    if in_obstacle(destination):
        return "path_unavailable", stop_action()

    if math.dist(start, destination) <= position_tolerance:
        yaw_error = math.remainder(yaw - robot["heading"], math.tau)
        if (abs(yaw_error) <= YAW_TOLERANCE_RAD
                and math.hypot(robot["vx"], robot["vy"]) <= STOP_LINEAR_MPS
                and abs(spin[2]) <= STOP_ANGULAR_RAD_S):
            return "arrived", stop_action()
        return "aligning", {**stop_action(), "heading": yaw}

    if (position_tolerance == PORTAL_POSITION_TOLERANCE_M and math.dist(start, destination) <= .60
            and clear(start, destination, in_obstacle(start, True))):
        # The folding-practice chassis can translate on mecanum wheels with fixed yaw.
        # Holding the surveyed heading on the short, collision-checked final approach
        # avoids flipping the hull when correcting a small overshoot at an apron.
        move = [max(-.25, min(.25, (b - a) * 1.6)) for a, b in zip(start, destination)]
        return "tracking", sdk.action(move, heading=yaw, brake=True)

    move = sdk.navigate(robot, destination, arena)
    if not any(move):
        return "path_unavailable", stop_action()
    # SDK actions preserve an explicit heading when backing off a road bump.
    return "tracking", sdk.action(move, brake=True)


def tunnel_roof(arena, entry, exit):
    """Match a pair of surveyed opposing aprons to its native low roof."""
    if entry is None or exit is None:
        return None
    dx, dy = exit[0] - entry[0], exit[1] - entry[1]
    axis = int(abs(dy) > abs(dx))
    cross = 1 - axis
    heading = math.atan2(dy, dx)
    if (abs(exit[cross] - entry[cross]) > .015
            or abs(math.remainder(entry[2] - heading, math.tau)) > .035
            or abs(math.remainder(exit[2] - heading, math.tau)) > .035):
        return None
    origin, destination = sorted((entry[axis], exit[axis]))
    matched = []
    for wall in arena["obstacles"]:
        if not wall["id"].endswith("_tunnel_roof"):
            continue
        center = (wall["x"] + wall["w"] / 2, wall["y"] + wall["h"] / 2)
        angle = wall.get("rotation", 0)
        c, s = abs(math.cos(angle)), abs(math.sin(angle))
        half = ((c * wall["w"] + s * wall["h"]) / 2, (s * wall["w"] + c * wall["h"]) / 2)
        if (abs(entry[cross] - center[cross]) <= .12
                and origin <= center[axis] - half[axis] - .35
                and destination >= center[axis] + half[axis] + .35):
            matched.append(wall["id"])
    return matched[0] if len(matched) == 1 else None


def tunnel_settled(robot, goal, tolerance=PORTAL_POSITION_TOLERANCE_M):
    return (math.dist((robot["x"], robot["y"]), goal[:2]) <= tolerance
            and abs(math.remainder(goal[2] - robot["heading"], math.tau)) <= YAW_TOLERANCE_RAD
            and math.hypot(robot["vx"], robot["vy"]) <= STOP_LINEAR_MPS
            and abs(robot["angular_velocity"][2]) <= STOP_ANGULAR_RAD_S)


def track_tunnel(robot, entry, exit):
    """Follow a previously matched physical opening while holding chassis heading."""
    if tunnel_settled(robot, exit):
        return "tunnel_arrived", stop_action()
    yaw = exit[2]
    axis = int(abs(exit[1] - entry[1]) > abs(exit[0] - entry[0]))
    cross = 1 - axis
    position = robot["x"], robot["y"]
    lateral = exit[cross] - position[cross]
    if abs(lateral) > .19:
        return "tunnel_off_centerline", stop_action()
    if abs(math.remainder(yaw - robot["heading"], math.tau)) > .16:
        return "tunnel_aligning", {**stop_action(), "heading": yaw}
    # Correction stays perpendicular to the verified axis. The tracker never reroutes a crossing.
    error = [exit[0] - position[0], exit[1] - position[1]]
    limit = [.16, .16]
    limit[axis] = .43
    move = [max(-maximum, min(maximum, delta * 1.45)) for delta, maximum in zip(error, limit)]
    if math.dist(position, exit[:2]) < PORTAL_POSITION_TOLERANCE_M:
        move = [0.0, 0.0]
    return "tunnel_tracking", sdk.action(move, heading=yaw, brake=True)
