import math
from pathlib import Path
import sys
import time

from geometry_msgs.msg import PoseStamped

from sentry_arena.goal_bridge import GoalBridge, field_goal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from execution_policy import ArenaExecutionAdapter, act, COMMAND_LEASE_NS, safe_stop, stop_action


def bridge():
    result = GoalBridge()
    result.reset("session", 100)
    result.running = True
    return result


def test_pairs_both_dds_orders_and_rejects_old_session():
    b = bridge()
    pose = (5, 6, 0)
    assert b.command("old", 110, 1, 111, 4) == []
    assert b.pose(110, pose, None, 111, 4) == []
    assert b.command("session", 110, 1, 111, 5)[-1]["goal"] == pose
    assert "goal" not in b.command("session", 120, 1, 121, 8)[0]
    assert "goal" not in b.command("session", 125, 1, 126, 9)[0]
    assert b.pose(120, pose, None, 130, 10)[0]["goal"] == pose
    assert not b.pose(120, pose, None, 130, 10)


def test_stale_future_inactive_and_previous_action_packets_cannot_supply_goal():
    b = bridge()
    pose = (5, 6, 0)
    assert not b.command("session", 99, 1, 110, 2)
    assert not b.command("session", 110, 1, 109, 2)
    assert not b.command("session", 110, 1, 2_000_000_000, 2)
    assert b.command("session", 120, 1, 130, 2)
    assert b.command("session", 125, 2, 130, 2)
    assert not b.pose(120, pose, None, 130, 2)
    b.running = False
    assert not b.pose(125, pose, None, 130, 2)
    b.reset("next", 140)
    b.running = True
    assert not b.pose(125, pose, None, 150, 2)
    assert not b.command("session", 144, 2, 150, 2)


def test_planar_goal_frame_quaternion_and_position():
    goal = PoseStamped()
    assert field_goal(goal) == (None, "invalid_frame")
    goal.header.frame_id = "rmuc_2027_field"
    goal.pose.orientation.w = 0.0
    assert field_goal(goal) == (None, "invalid_goal")
    goal.pose.position.x, goal.pose.position.y = 4.0, 6.0
    goal.pose.orientation.w = goal.pose.orientation.z = math.sqrt(0.5)
    assert field_goal(goal)[0][:2] == (4.0, 6.0)
    assert math.isclose(field_goal(goal)[0][2], math.pi / 2)
    goal.pose.position.y = float("nan")
    assert field_goal(goal) == (None, "invalid_goal")


def test_backend_rejects_unassociated_wrong_session_and_clears_on_action_change():
    a = ArenaExecutionAdapter()
    a.begin("actual")
    now = time.monotonic_ns()
    intent = {"session": "actual", "stamp": 1, "received": now, "action": 1}
    goal = {**intent, "goal": (3, 4, 0), "error": None}
    a.ingest(goal)
    assert a.goal is None
    a.ingest({**intent, "session": "other"})
    assert a.command is None
    a.ingest(intent)
    a.ingest(goal)
    assert a.goal == goal
    a.begin("actual")
    assert a.goal == goal
    a.ingest({**intent, "stamp": 2, "action": 2})
    a.ingest(goal)
    assert a.goal is None
    a.begin("next")
    assert a.command is None and a.goal is None


def test_pause_suspends_native_lease_and_resumes_on_m3_moving_command():
    b, a = bridge(), ArenaExecutionAdapter()
    a.begin("session")
    steady = time.monotonic_ns()
    assert not b.pose(110, (4, 5, 0), None, 111, steady)
    for packet in b.command("session", 110, 1, 111, steady):
        a.ingest(packet)
    goal = a.goal
    assert goal is not None
    for packet in b.pause():
        a.ingest(packet)
    timing = {"generated_monotonic_ns": steady}
    assert a.observation(timing)["command"] is None
    b.resume(122)
    assert not b.command("session", 121, 1, 123, steady)
    assert not b.command("session", 124, 0, 125, steady)
    assert a.observation(timing)["command"] is None
    for packet in b.command("session", 126, 1, 127, steady):
        a.ingest(packet)
    assert a.observation(timing)["command"]["action"] == 1
    assert a.goal is goal


def test_paired_mechanism_survives_a_later_heartbeat():
    b = bridge()
    assert b.command("session", 110, 4, 111, 10, 1)[0]["mechanism"] == 1
    assert b.command("session", 115, 4, 116, 11, 2)[0]["mechanism"] == 2
    exit_goal = b.pose(110, (5, 6, 0), None, 117, 12)[0]
    assert exit_goal["mechanism"] == 1
    assert b.command("session", 120, 3, 121, 13, 1)[0]["mechanism"] == 0


def test_uncommanded_brake_preserves_native_fold():
    assert safe_stop({"transform_allowed": True, "transform_progress": .7}) == {
        **stop_action(), "transform": True}
    assert safe_stop({"transform_allowed": True, "transform_progress": 0}) == stop_action()
    assert safe_stop({"transform_allowed": False, "transform_progress": .75}) == stop_action()


def test_worker_stops_for_no_goal_expired_link_invalid_and_goal_timeout(tmp_path):
    current = time.monotonic_ns()
    command = {"session": "actual", "stamp": 1, "received": current, "action": 1}
    goal = {**command, "goal": (3, 4, 0), "error": None}
    base = {"session": "actual", "connected": True, "command": command, "goal": goal, "sampled": current}
    observation = {"controlled_ids": ["7"], "team": "red", "time": 1.0, "tick": 20, "robots": []}
    trace = tmp_path / "execution.jsonl"
    for change, expected in (
        ({"goal": None}, "no_goal"),
        ({"connected": False}, "link_closed"),
        ({"command": {**command, "received": current - COMMAND_LEASE_NS}}, "command_expired"),
        ({"sampled": current - COMMAND_LEASE_NS}, "stale_pose"),
        ({"goal": {**goal, "goal": None, "error": "invalid_frame"}}, "invalid_frame"),
        ({"goal": {**goal, "session": "other"}}, "invalid_session"),
        ({}, "invalid_pose"),
    ):
        native, state = act({**observation, "sentry_execution": {**base, **change}}, None, trace)
        assert native == {"7": stop_action()} and state["status"] == expected
    native, state = act({**observation, "time": 40, "sentry_execution": base}, state, trace)
    assert native == {"7": stop_action()} and state["status"] == "goal_timeout"
