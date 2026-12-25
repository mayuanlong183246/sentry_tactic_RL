"""Readiness and completion checks for the installable, one-match Launch."""
from collections import Counter
import json
from pathlib import Path
import time

from sentry_interfaces.msg import BattlefieldState, M3Command

from sentry_arena.goal_bridge import stamp_ns


class SingleMatch:
    def __init__(self, node, telemetry, custom=True):
        self.node = node
        self.custom = custom
        self.telemetry = Path(telemetry) if telemetry else None
        self.start_deadline = time.monotonic() + 60
        self.end_deadline = None
        self.terminal_state = None
        self.safe_command = None
        self.telemetry_offset = 0
        self.telemetry_state = self.telemetry_safe = False

    def ready(self):
        expected = {"sentry_state", "sentry_arena"}
        if self.custom:
            expected.update(("strategic_planner_node", "m3_planner_node"))
        if self.telemetry:
            expected.add("arena_v3_telemetry")
        names = Counter(name for name, namespace in self.node.get_node_names_and_namespaces() if namespace == "/")
        if duplicate := sorted(name for name in expected if names[name] > 1):
            raise RuntimeError(f"Duplicate nodes in this ROS domain: {', '.join(duplicate)}. Use a separate ROS_DOMAIN_ID.")
        published = self.node.get_publishers_info_by_topic
        subscribed = self.node.get_subscriptions_info_by_topic
        endpoints = [(subscribed, "/sentry/input", "sentry_state")]
        if self.custom:
            endpoints.extend([(subscribed, "/sentry/battlefield_state", "strategic_planner_node"),
                     (subscribed, "/sentry/battlefield_state", "m3_planner_node"),
                     (published, "/sentry/strategic_target", "strategic_planner_node"),
                     (published, "/sentry/m3_command", "m3_planner_node")])
        if self.telemetry:
            topics = ("/sentry/battlefield_state", "/sentry/m3_command") if self.custom else ("/sentry/battlefield_state",)
            endpoints.extend((subscribed, topic, "arena_v3_telemetry")
                             for topic in topics)
        return expected <= names.keys() and all(
            any(info.node_name == name and info.node_namespace == "/" for info in inspect(topic))
            for inspect, topic, name in endpoints)

    def state(self, state):
        if state.lifecycle in (BattlefieldState.FINISHED, BattlefieldState.STOPPED):
            self.terminal_state = state

    def command(self, command):
        if (command.action, command.posture, command.mechanism_command) == (M3Command.NONE, M3Command.MOVE, M3Command.HOLD):
            self.safe_command = command
        else:
            self.safe_command = None

    def recorded(self, session):
        if not self.telemetry:
            return True
        if not self.telemetry.exists():
            return False
        with self.telemetry.open("rb") as stream:
            stream.seek(self.telemetry_offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.telemetry_offset += len(line)
                row = json.loads(line)
                if row.get("event") != "ROS_MESSAGE" or row.get("session_id") != session:
                    continue
                if row.get("topic") == "/sentry/battlefield_state":
                    self.telemetry_state = row["message"]["lifecycle"] in (3, 4)
                if row.get("topic") == "/sentry/m3_command" and self.telemetry_state:
                    command = row["message"]
                    self.telemetry_safe = (command["action"], command["posture"], command["mechanism_command"]) == (0, 0, 0)
        return self.telemetry_state and (not self.custom or self.telemetry_safe)

    def complete(self, last, match):
        if not self.end_deadline:
            self.end_deadline = time.monotonic() + 60
        state, command = self.terminal_state, self.safe_command
        session = last["session"]
        replay = next((path for path in (match / "replay.json", match / "arena/replays" / f"{session}.json")
                       if path.is_file()), None)
        try:
            data = json.loads((match / "result.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            data = None
        safe = state and command and command.session_id == session and stamp_ns(command.header.stamp) >= stamp_ns(state.header.stamp)
        if (data and replay and state and state.session_id == session
                and (not self.custom or safe) and self.recorded(session)):
            run = match.parent.parent
            result = {"status": "finished", "session_id": session, "team": last["own_team"],
                      "result": str((match / "result.json").relative_to(run)), "replay": str(replay.relative_to(run)),
                      "lifecycle": state.lifecycle, **{key: data[key] for key in ("time", "reason", "winner", "policy_errors")}}
            temporary = run / "summary.json.tmp"
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(run / "summary.json")
            self.node.get_logger().info(f"Arena session {session} completed at {data['time']} simulation seconds. Replay: {replay}")
            return True
        if time.monotonic() >= self.end_deadline:
            raise RuntimeError("Arena ended without a saved result, replay, terminal state or M3 safe output")
        return False
