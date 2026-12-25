from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from sentry_arena import odometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import match as native_match
from motion import observe_motion


def observation(team):
    enemy = "blue" if team == "red" else "red"
    robot = {
        "id": f"{team}-7", "team": team, "slot": 7, "role": "sentry",
        "x": 3.5, "y": 12.25, "z": 0.4, "heading": math.pi / 2,
        "vx": 2.0, "vy": -0.5, "vz": 0.125, "angular_velocity": [-0.25, 1.5, -2.0],
    }
    return {
        "team": team, "season": "2027", "api_version": 3, "controlled_ids": ["7"], "tick": 42,
        "robots": [robot], "enemies": [{**robot, "id": f"{enemy}-7", "team": enemy, "x": 21.0}],
        "arena": {"name": "rmuc2027", "width": 28, "height": 15},
    }


@pytest.mark.parametrize(("team", "robot_id"), [("red", 7), ("blue", 107)])
def test_observation_pose_and_twist_in_ros_frames(team, robot_id):
    motion = observe_motion(observation(team))
    assert motion["robot_id"] == robot_id and motion["tick"] == 42
    assert motion["x"] == 3.5

    message = odometry.odometry_message(motion, 12_345_678_901)
    assert message.header.frame_id == "rmuc_2027_field"
    assert message.child_frame_id == f"arena_robot_{robot_id}/base_link"
    assert (message.header.stamp.sec, message.header.stamp.nanosec) == (12, 345_678_901)
    pose = message.pose.pose
    assert (pose.position.x, pose.position.y, pose.position.z) == (24.5, 2.75, 0.4)
    q = pose.orientation
    assert (q.x, q.y, q.z, q.w) == pytest.approx((0, 0, -math.sqrt(.5), math.sqrt(.5)))
    twist = message.twist.twist
    assert (twist.linear.x, twist.linear.y, twist.linear.z) == pytest.approx((-.5, -2, .125))
    assert (twist.angular.x, twist.angular.y, twist.angular.z) == pytest.approx((1.5, .25, -2))


@pytest.mark.parametrize(("heading", "expected_yaw"), [(-math.pi, 0), (0, -math.pi),
                         (math.pi, 0), (-math.pi / 2, math.pi / 2)])
def test_yaw_wrap(heading, expected_yaw):
    motion = observe_motion(observation("red"))
    motion["heading"] = heading
    q = odometry.odometry_message(motion, 1).pose.pose.orientation
    assert 2 * math.atan2(q.z, q.w) == pytest.approx(expected_yaw)
    assert q.z ** 2 + q.w ** 2 == pytest.approx(1)


def test_only_valid_controlled_sentry_motion_is_mapped():
    obs = observation("blue")
    assert observe_motion({**obs, "robots": []}) is None
    assert observe_motion({**obs, "controlled_ids": ["1", "7"]}) is None
    assert observe_motion({**obs, "team": "red"}) is None
    assert observe_motion({**obs, "robots": obs["robots"] * 2}) is None
    assert observe_motion({**obs, "arena": {**obs["arena"], "width": 29}}) is None
    for field, value in (("x", 28.1), ("y", -1.), ("z", None), ("vx", math.nan),
                         ("vy", True), ("heading", 7.), ("angular_velocity", [0, 0]),
                         ("angular_velocity", [0, 0, math.inf]), ("slot", 4)):
        altered = deepcopy(obs)
        altered["robots"][0][field] = value
        assert observe_motion(altered) is None


def test_only_current_session_ordered_and_fresh_acquisitions_are_published(monkeypatch):
    steady_ns = 2_000_000_000
    ros_ns = 1_700_000_000_000_000_000
    monkeypatch.setattr(odometry.time, "monotonic_ns", lambda: steady_ns)
    outputs = []
    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=ros_ns), ros_time_is_active=False)
    node = SimpleNamespace(create_publisher=lambda *_: SimpleNamespace(publish=outputs.append),
                           get_clock=lambda: clock)
    publisher = odometry.ArenaOdometryPublisher(node)

    start = {"kind": 0, "lifecycle": 1, "session": "red-one", "own_team": "red"}
    data = {**start, "kind": 1, "motion": observe_motion(observation("red")),
            "arena_monotonic_ns": steady_ns - 125_000_000}
    publisher.consume(data)
    publisher.consume(start)
    for change in ({"session": "late-session"}, {"kind": 2}, {"lifecycle": 2}, {"motion": None},
                   {"arena_monotonic_ns": 0}, {"arena_monotonic_ns": steady_ns + 1},
                   {"arena_monotonic_ns": steady_ns - 500_000_001}):
        publisher.consume({**data, **change})
    assert not outputs
    publisher.consume(data)
    publisher.consume(data)
    publisher.consume({**data, "motion": {**data["motion"], "tick": 43}})
    assert len(outputs) == 1
    stamp = outputs[0].header.stamp
    assert stamp.sec * 1_000_000_000 + stamp.nanosec == ros_ns - 125_000_000

    publisher.consume({**start, "kind": 3, "lifecycle": 3})
    publisher.consume(data)
    assert len(outputs) == 1
    second = {**start, "session": "blue-two", "own_team": "blue"}
    publisher.consume(second)
    publisher.consume(data)
    new_motion = {**observe_motion(observation("blue")), "tick": 0}
    blue_data = {**data, **second, "kind": 1, "motion": new_motion,
                 "arena_monotonic_ns": steady_ns - 100_000_000}
    publisher.consume({**blue_data, "motion": {**new_motion, "robot_id": 7}})
    clock.ros_time_is_active = True
    publisher.consume(blue_data)
    assert len(outputs) == 1
    clock.ros_time_is_active = False
    publisher.consume(blue_data)
    assert [packet.child_frame_id for packet in outputs] == ["arena_robot_7/base_link", "arena_robot_107/base_link"]


def test_valid_stamp_boundary_keeps_exact_acquisition_age():
    age = odometry.MAX_AGE_NS
    assert odometry.observation_stamp_ns(1, 1 + age, 100_000_000_000) == 100_000_000_000 - age
    assert odometry.observation_stamp_ns(1, 2 + age, 100_000_000_000) is None
    assert odometry.observation_stamp_ns(None, 1, 1) is None


def test_transport_never_stamps_motion_at_emission_instead_of_acquisition(tmp_path, monkeypatch):
    stream = StringIO()
    monkeypatch.setattr(native_match, "WIRE", stream)
    wire = native_match.Wire(tmp_path, "red")
    motion = observe_motion(observation("red"))
    wire.emit(1, 1, motion=motion)
    wire.emit(1, 1, motion=motion, timing={"request_monotonic_ns": 123, "generated_monotonic_ns": 456})
    unstamped, stamped = map(json.loads, stream.getvalue().splitlines())
    assert "motion" not in unstamped
    assert stamped["motion"] == motion and stamped["arena_monotonic_ns"] == 456
