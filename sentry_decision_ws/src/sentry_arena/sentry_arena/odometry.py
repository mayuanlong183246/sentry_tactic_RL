"""Publish the Arena sentry's observed rigid-body motion in ROS frames."""

from math import cos, pi, sin, tau
import time

from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sentry_interfaces.msg import BattlefieldState, BattlefieldUpdate


FIELD_FRAME = "rmuc_2027_field"
SENTRY_IDS = {"red": 7, "blue": 107}
NANOSECONDS = 1_000_000_000
MAX_AGE_NS = NANOSECONDS // 2  # M3's Odometry TTL.


def observation_stamp_ns(acquisition_ns, steady_ns, ros_ns):
    """Use the observation's age to express its host-monotonic stamp in ROS time."""
    if type(acquisition_ns) is not int or acquisition_ns <= 0:
        return None
    age_ns = steady_ns - acquisition_ns
    stamp_ns = ros_ns - age_ns
    if 0 <= age_ns <= MAX_AGE_NS and 0 < stamp_ns < (1 << 31) * NANOSECONDS:
        return stamp_ns
    return None


def odometry_message(motion, stamp_ns):
    x, y, z, heading, vx, vy, vz = (float(motion[key]) for key in ("x", "y", "z", "heading", "vx", "vy", "vz"))
    wx, wy, wz = map(float, motion["angular_velocity"])
    yaw = (heading + tau) % tau - pi
    c, s = cos(yaw), sin(yaw)

    message = Odometry()
    message.header.frame_id = FIELD_FRAME
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp_ns, NANOSECONDS)
    message.child_frame_id = f"arena_robot_{motion['robot_id']}/base_link"
    pose = message.pose.pose
    pose.position.x, pose.position.y, pose.position.z = 28.0 - x, 15.0 - y, z
    pose.orientation.z, pose.orientation.w = sin(yaw / 2), cos(yaw / 2)

    # Arena velocities are world vectors. Rotate into the field frame with
    # Rz(pi), then into the yaw-aligned child frame with Rz(-yaw).
    twist = message.twist.twist
    twist.linear.x, twist.linear.y, twist.linear.z = -c * vx - s * vy, s * vx - c * vy, vz
    twist.angular.x, twist.angular.y, twist.angular.z = -c * wx - s * wy, s * wx - c * wy, wz
    return message


class ArenaOdometryPublisher:
    def __init__(self, node):
        self.publisher = node.create_publisher(Odometry, "/sentry/odometry", qos_profile_sensor_data)
        self.clock = node.get_clock()
        self.reset()

    def reset(self):
        self.session = None
        self.robot_id = None
        self.last_tick = -1
        self.last_acquisition_ns = 0
        self.last_stamp_ns = 0

    def consume(self, message):
        kind = message["kind"]
        if kind == BattlefieldUpdate.BEGIN:
            self.reset()
            self.session = message["session"]
            self.robot_id = SENTRY_IDS.get(message["own_team"])
            return
        if not self.session or message["session"] != self.session:
            return
        if kind == BattlefieldUpdate.END:
            self.reset()
            return
        if (kind != BattlefieldUpdate.DATA or message["lifecycle"] != BattlefieldState.RUNNING
                or self.robot_id is None or self.robot_id != SENTRY_IDS.get(message["own_team"])
                or self.clock.ros_time_is_active):
            return

        motion = message.get("motion")
        if not isinstance(motion, dict) or motion.get("robot_id") != self.robot_id:
            return
        acquisition_ns = message.get("arena_monotonic_ns")
        ros_ns = self.clock.now().nanoseconds
        stamp_ns = observation_stamp_ns(acquisition_ns, time.monotonic_ns(), ros_ns)
        tick = motion.get("tick")
        if (stamp_ns is None or acquisition_ns <= self.last_acquisition_ns
                or stamp_ns <= self.last_stamp_ns or type(tick) is not int or tick <= self.last_tick):
            return
        self.publisher.publish(odometry_message(motion, stamp_ns))
        self.last_tick = tick
        self.last_acquisition_ns = acquisition_ns
        self.last_stamp_ns = stamp_ns
