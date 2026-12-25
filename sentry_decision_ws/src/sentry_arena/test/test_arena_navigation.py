import math
from pathlib import Path
import sys

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE / "backend"), str(PACKAGE.parents[2])]
from arena_navigation import sdk, stop_action, track_goal


def sentry_at_spawn(arena, team):
    x, y = arena["spawn_points"][team]["7"]
    return {
        "x": x, "y": y, "heading": 0.0 if team == "red" else math.pi,
        "team": team, "role": "sentry", "chassis_type": "omni",
        "vx": 0.0, "vy": 0.0, "angular_velocity": [0.0, 0.0, 0.0],
        "alive": True, "powered": True, "deployed": False, "tipped": False,
        "radius": 0.39, "speed_reference_mps": 3.9,
    }


@pytest.mark.parametrize("team, point, sign", [
    ("red", (4.4, 5.0), 1),
    ("blue", (23.6, 10.0), -1),
])
def test_public_waypoint_translation_slows_before_arrival(team, point, sign):
    arena = sdk.ARENAS_BY_SEASON["2027"]
    assert list(point) in arena["navigation"]["nodes"]
    sentry = sentry_at_spawn(arena, team)
    goal = (*point, 0.0)
    far_status, far = track_goal(sentry, arena, goal)
    near_status, near = track_goal({**sentry, "x": point[0] - sign * .5, "y": point[1]}, arena, goal)
    assert far_status == near_status == "tracking"
    assert far["move"][0] * sign > 0
    assert far["move"][1] * sign < 0
    assert 0 < math.hypot(*near["move"]) < math.hypot(*far["move"]) <= 1


def test_position_alone_does_not_count_as_arrival():
    arena = sdk.ARENAS_BY_SEASON["2027"]
    sentry = {**sentry_at_spawn(arena, "red"), "x": 4.4, "y": 5.0}
    goal = (4.4, 5.0, math.pi)
    assert track_goal(sentry, arena, goal) == ("aligning", {**stop_action(), "heading": math.pi})

    sentry.update(heading=-math.pi + .04, angular_velocity=[0.0, 0.0, .5])
    assert track_goal(sentry, arena, goal)[0] == "aligning"
    sentry.update(vx=-.5, angular_velocity=[0.0, 0.0, .05])
    assert track_goal(sentry, arena, goal)[0] == "aligning"
    sentry["vx"] = -.05
    assert track_goal(sentry, arena, goal) == ("arrived", stop_action())


def test_native_route_detours_around_the_red_base():
    arena = sdk.ARENAS_BY_SEASON["2027"]
    sentry = sentry_at_spawn(arena, "red")
    destination = (3.9, 10.2)
    assert list(destination) in arena["navigation"]["nodes"]
    _, _, clear, _ = sdk._prepare_chapter4(arena, "red", False)
    assert not clear((sentry["x"], sentry["y"]), destination)
    status, action = track_goal(sentry, arena, (*destination, 0))
    assert status == "tracking"
    # Taking the clear route east is nearly perpendicular to the blocked line.
    assert action["move"][0] > .9
    assert abs(action["move"][1]) < .1


def test_no_complete_route_returns_a_braking_action():
    original = sdk.ARENAS_BY_SEASON["2027"]
    arena = {**original, "layout_revision": "test-arena-separated-corridors",
             "obstacles": [*original["obstacles"], {"x": 2.7, "y": 0, "w": .5, "h": 15}]}
    sentry = sentry_at_spawn(arena, "red")
    assert track_goal(sentry, arena, (4.4, 5.0, 0.0)) == ("path_unavailable", stop_action())


def test_wall_endpoint_invalid_motion_and_disabled_robot_brake():
    arena = sdk.ARENAS_BY_SEASON["2027"]
    sentry = sentry_at_spawn(arena, "red")
    goal = (4.4, 5.0, 0.0)
    obstacle = (*arena["outposts"]["blue"], 0.0)
    assert track_goal(sentry, arena, obstacle) == ("path_unavailable", stop_action())
    assert track_goal(sentry, arena, (0.1, 5.0, 0.0)) == ("path_unavailable", stop_action())
    assert track_goal(sentry, arena, (4.4, 5.0, 10 ** 500)) == ("path_unavailable", stop_action())
    assert track_goal({**sentry, "vx": float("nan")}, arena, goal) == ("invalid_pose", stop_action())
    assert track_goal({**sentry, "transform_progress": "unknown"}, arena, goal) == ("invalid_pose", stop_action())
    assert track_goal({**sentry, "powered": False}, arena, goal) == ("robot_unavailable", stop_action())
