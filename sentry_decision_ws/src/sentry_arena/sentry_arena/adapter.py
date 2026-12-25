"""Launch the Arena process and translate its allowlisted stream into typed input."""
import json
import hashlib
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sentry_interfaces.msg import AreaState, BattlefieldState, BattlefieldUpdate, M3Command
from std_srvs.srv import Trigger


from sentry_arena.folding_catalog import validate_folding_practice
from sentry_arena.goal_bridge import GoalBridge, field_goal, stamp_ns
from sentry_arena.mechanism import ArenaMechanismPublisher
from sentry_arena.odometry import ArenaOdometryPublisher
from sentry_arena.single_match import SingleMatch
# C++ owns the BattlefieldState cache.
from sentry_arena.translation import update


class Adapter(Node):
    def __init__(self):
        super().__init__("sentry_arena")
        for key, default in {
            "arena_root": ".", "map": "rmuc2027", "seed": 42, "duration": 420, "visualize": True,
            "port": 8765, "output_dir": "", "own_team": "red",
            "red_strategy": "",
            "blue_strategy": "",
            "realtime": False,
            "folding_practice_root": "",
            "single_match": False, "launch_telemetry_path": "",
            "desktop_snapshot_path": "",
        }.items():
            self.declare_parameter(key, default)
        self.declare_parameter("execution_mode", "native", ParameterDescriptor(read_only=True))

        self.publisher = self.create_publisher(BattlefieldUpdate, "/sentry/input",
                                               QoSProfile(depth=64, reliability=ReliabilityPolicy.RELIABLE))
        self.odometry = ArenaOdometryPublisher(self)
        self.service = self.create_service(Trigger, "/sentry/restart", self.restart)
        self.stop_service = self.create_service(Trigger, "/sentry/stop", self.stop_match)
        self.timer = self.create_timer(.02, self.poll)
        self.incoming = queue.Queue(maxsize=64)
        self.process = self.reader = self.last = None
        self.pending = True
        self.stopping = False
        self.terminal = False
        self.stop_reader = threading.Event()
        self.goal_bridge = GoalBridge()
        self.single = SingleMatch(self, self.param("launch_telemetry_path"),
                                  self.param("execution_mode") == "m3") if self.param("single_match") else None
        self.match_output = None
        self.completed = False
        self.mechanism = None
        if self.param("execution_mode") == "m3":
            self.mechanism = ArenaMechanismPublisher(self)
            live = QoSProfile(depth=16, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
            self.navigation_subscription = self.create_subscription(
                PoseStamped, "/sentry/navigation_goal", self.navigation_received, live)
            self.command_subscription = self.create_subscription(
                M3Command, "/sentry/m3_command", self.command_received, live)
        self.state_subscription = self.create_subscription(
            BattlefieldState, "/sentry/battlefield_state", self.state_received,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def state_received(self, state):
        if self.last and state.session_id == self.last["session"] and self.single:
            if state.lifecycle == BattlefieldState.FAILED:
                raise RuntimeError("StateBuilder entered FAILED during this Arena match")
            self.single.state(state)
        if (self.last and state.session_id == self.last["session"]
                and state.lifecycle == BattlefieldState.FAILED and not self.terminal):
            self.get_logger().error("StateBuilder lost the primary stream; closing this match")
            self.terminal = True
            self.close_process()

    def param(self, key):
        return self.get_parameter(key).value

    def send_execution(self, packets):
        stream = self.process.stdin if self.process else None
        if stream is None or stream.closed:
            return
        for packet in packets:
            data = (json.dumps(packet, allow_nan=False, separators=(",", ":")) + "\n").encode()
            try:
                if os.write(stream.fileno(), data) != len(data):
                    raise OSError("short execution write")
            except OSError as exc:
                stream.close()
                self.goal_bridge.reset()
                self.get_logger().error(f"Arena execution link closed; stopping slot 7: {exc}")
                return

    def navigation_received(self, goal):
        pose, error = field_goal(goal)
        self.send_execution(self.goal_bridge.pose(stamp_ns(goal.header.stamp), pose, error,
                                                  self.get_clock().now().nanoseconds, time.monotonic_ns()))

    def command_received(self, command):
        if self.single and self.last and command.session_id == self.last["session"]:
            self.single.command(command)
        self.send_execution(self.goal_bridge.command(command.session_id, stamp_ns(command.header.stamp),
                                                     command.action, self.get_clock().now().nanoseconds,
                                                     time.monotonic_ns(), command.mechanism_command))

    def spawn(self):
        root = Path(self.param("arena_root")).resolve()
        vis = self.param("visualize")
        python = root / ".venv/bin/python" if vis else Path(sys.executable)
        if not (root / "rmuc_arena/runner.py").is_file() or not python.is_file():
            raise ValueError("arena_root or required Arena Python interpreter is missing")
        geometry = Path(get_package_share_directory("sentry_interfaces")) / "config/rmuc_2027_field.json"
        expected = json.loads(geometry.read_text())["source_sha256"]
        rules_bytes = (root / "config/rules.json").read_bytes()
        if hashlib.sha256(rules_bytes).hexdigest() != expected:
            raise ValueError("Arena public configuration differs from shared field geometry; regenerate and rebuild interfaces")
        capture_s = json.loads(rules_bytes)["rulebook_2027"]["control"].get("capture_s")
        if capture_s != AreaState.ARENA_TRANSITION_THRESHOLD_S:
            raise ValueError("Arena capture_s differs from AreaState.ARENA_TRANSITION_THRESHOLD_S")
        if not 1 <= self.param("duration") <= 420 or not 1 <= self.param("port") <= 65535:
            raise ValueError("duration must be 1..420 and port must be 1..65535")
        own_team = self.param("own_team")
        if own_team not in ("red", "blue"):
            raise ValueError("own_team must be red or blue")
        execution_mode = self.param("execution_mode")
        if execution_mode not in ("native", "m3"):
            raise ValueError("execution_mode must be native or m3")
        runtime_root = root
        environment = None
        practice = self.param("folding_practice_root")
        if practice:
            if execution_mode != "m3":
                raise ValueError("Folding practice catalog requires execution_mode=m3")
            runtime_root = Path(practice).resolve()
            binary = validate_folding_practice(root, runtime_root)
            environment = {**os.environ, "RMUC_RESOURCE_ROOT": str(runtime_root), "RMUC_SIM_BINARY": str(binary)}
            self.get_logger().info(f"Using distinct folding practice catalog: {runtime_root}")
        default_parent = root / "sentry_decision_ws/artifacts"
        if execution_mode == "m3":
            default_parent /= "arena_execution_adapter"
        parent = Path(self.param("output_dir") or default_parent).resolve()
        output = parent / uuid.uuid4().hex
        self.match_output = output
        script = Path(get_package_share_directory("sentry_arena")) / "backend/match.py"
        command = [str(python), "-u", str(script), "--arena-root", str(runtime_root), "--output", str(output)]
        for key in ("map", "seed", "duration", "port"):
            command += [f"--{key}", str(self.param(key))]
        for team in ("red", "blue"):
            mode = "distributed" if team == own_team else "team"
            default = f"examples/claude_opus55_xhigh_2027_{mode}"
            requested = Path(self.param(f"{team}_strategy") or default)
            command += [f"--{team}", str(root / requested)]
        command += ["--own-team", own_team]
        command += ["--execution-mode", execution_mode]
        if vis:
            command.append("--visualize")
        if snapshot := self.param("desktop_snapshot_path"):
            command += ["--desktop-snapshot", str(Path(snapshot).expanduser().resolve())]
        if self.param("realtime"):
            command.append("--realtime")
        if practice:
            command.append("--folding-practice")
        self.last = None
        self.terminal = False
        self.stop_reader.clear()
        self.process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                                        stdin=subprocess.PIPE if execution_mode == "m3" else subprocess.DEVNULL,
                                        text=True, bufsize=1, start_new_session=True, env=environment)
        if self.process.stdin:
            os.set_blocking(self.process.stdin.fileno(), False)
        self.reader = threading.Thread(target=self.read, args=(self.process,), daemon=True)
        self.reader.start()
        self.get_logger().info(f"Arena match artifacts: {output}")

    def read(self, process):
        with process.stdout as stream:
            for line in stream:
                while not self.stop_reader.is_set():
                    try:
                        self.incoming.put(line, timeout=.1)
                        break
                    except queue.Full:
                        continue

    def close_process(self):
        self.odometry.reset()
        if self.mechanism:
            self.mechanism.reset()
        self.stop_reader.set()
        self.goal_bridge.reset()
        if self.process and self.process.stdin:
            self.process.stdin.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        if self.reader:
            self.reader.join()
        self.process = self.reader = None
        while not self.incoming.empty():
            self.incoming.get_nowait()

    def close(self):
        self.close_process()

    def stop_match(self, _, response):
        if (self.pending or self.terminal or self.stopping or self.last is None
                or self.process is None or self.process.poll() is not None
                or self.last["kind"] == BattlefieldUpdate.BEGIN):
            response.message = "No active Arena match to stop"
            return response
        try:
            self.process.send_signal(signal.SIGUSR1)
        except ProcessLookupError:
            response.message = "Arena process has exited"
            return response
        self.stopping = True
        response.success = True
        response.message = "Stop requested"
        return response

    def restart(self, _, response):
        if self.single:
            response.message = "This Launch owns a single match. Start a new Launch for another session."
        elif self.pending or not self.terminal:
            response.success = False
            response.message = "A match is still starting or running"
        else:
            self.pending = True
            response.success = True
            response.message = "Starting a new match"
        return response

    def fail(self):
        if not self.terminal:
            if self.last is None:
                self.last = {"kind": BattlefieldUpdate.BEGIN, "sequence": 0, "seconds": 0.,
                             "session": "failed-" + uuid.uuid4().hex, "lifecycle": BattlefieldState.RUNNING,
                             "own_team": "blue" if self.param("own_team") == "blue" else "red",
                             "mask": 0, "values": {}, "arena_monotonic_ns": time.monotonic_ns()}
                self.publisher.publish(update(self.last))
            terminal = {**self.last, "kind": BattlefieldUpdate.END, "sequence": self.last["sequence"] + 1,
                        "lifecycle": BattlefieldState.FAILED, "mask": 0, "values": {},
                        "arena_monotonic_ns": time.monotonic_ns(), "request_monotonic_ns": 0}
            self.publisher.publish(update(terminal))
        self.terminal = True

    def poll(self):
        if self.single and self.last is None and time.monotonic() >= self.single.start_deadline:
            raise RuntimeError("Arena startup timed out while waiting for DDS nodes or the native session")
        if self.pending and self.publisher.get_subscription_count() and (not self.single or self.single.ready()):
            self.pending = False
            self.stopping = False
            self.close_process()
            self.last = None
            self.terminal = False
            try:
                self.spawn()
            except (OSError, ValueError) as exc:
                self.get_logger().error(str(exc))
                self.fail()
                if self.single:
                    raise RuntimeError(f"Could not start Arena: {exc}") from exc
            return
        for _ in range(64):
            try:
                line = self.incoming.get_nowait()
            except queue.Empty:
                break
            try:
                message = json.loads(line)
                if message["own_team"] != self.param("own_team"):
                    raise ValueError("Arena transport team mismatches configured own_team")
                if message["kind"] == BattlefieldUpdate.BEGIN:
                    self.goal_bridge.reset(message["session"], self.get_clock().now().nanoseconds)
                if message["lifecycle"] == BattlefieldState.PAUSED and self.goal_bridge.running:
                    self.send_execution(self.goal_bridge.pause())
                if message["lifecycle"] == BattlefieldState.RUNNING and not self.goal_bridge.running:
                    self.goal_bridge.resume(self.get_clock().now().nanoseconds)
                if message["kind"] == BattlefieldUpdate.END:
                    self.goal_bridge.reset()
                self.publisher.publish(update(message))
                self.odometry.consume(message)
                if self.mechanism:
                    self.mechanism.consume(message)
                self.last = message
                self.terminal = message["kind"] == BattlefieldUpdate.END
            except (ValueError, KeyError, TypeError, AssertionError) as exc:
                self.get_logger().error(f"Invalid Arena transport: {exc}")
                self.fail()
                self.close_process()
                if self.single:
                    raise RuntimeError(f"Invalid Arena transport: {exc}") from exc
                return
        if self.process and self.process.poll() is not None and not self.reader.is_alive() and self.incoming.empty():
            if self.single and self.process.returncode:
                raise RuntimeError(f"Native Arena process failed with exit code {self.process.returncode}")
            if not self.terminal:
                self.get_logger().error(f"Arena exited unexpectedly ({self.process.returncode})")
                self.fail()
                if self.single:
                    raise RuntimeError("Native Arena exited before sending the terminal state")
            self.close_process()
        if self.single and self.terminal:
            if self.last["lifecycle"] == BattlefieldState.FAILED:
                raise RuntimeError("Arena reported FAILED")
            self.completed = self.single.complete(self.last, self.match_output)


def main():
    rclpy.init()
    node = Adapter()
    try:
        if node.single:
            while rclpy.ok() and not node.completed:
                rclpy.spin_once(node)
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # ros2 launch may forward a second SIGINT during cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
