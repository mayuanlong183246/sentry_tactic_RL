"""Publish simulation feedback sourced from the native transform progress."""
import time

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sentry_interfaces.msg import BattlefieldState, BattlefieldUpdate, MechanismFeedback

from sentry_arena.odometry import FIELD_FRAME, NANOSECONDS, SENTRY_IDS, observation_stamp_ns


def feedback_state(row):
    progress = row.get("transform_progress")
    if row.get("transform_allowed") is not True or row.get("alive") is not True:
        return MechanismFeedback.UNKNOWN
    if type(progress) not in (int, float) or not 0 <= progress <= 1:
        return MechanismFeedback.UNKNOWN
    if progress <= 1e-6:
        return MechanismFeedback.EXPANDED
    if progress >= 1 - 1e-6:
        return MechanismFeedback.RETRACTED
    return MechanismFeedback.MOVING


class ArenaMechanismPublisher:
    def __init__(self, node):
        self.clock = node.get_clock()
        self.publisher = node.create_publisher(
            MechanismFeedback, "/sentry/mechanism_state",
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))
        self.reset()

    def reset(self):
        self.session = None
        self.acquisition = 0

    def consume(self, message):
        kind = message["kind"]
        if kind == BattlefieldUpdate.BEGIN:
            self.reset()
            self.session = message["session"]
        if not self.session or message["session"] != self.session:
            return
        if kind == BattlefieldUpdate.END:
            self.reset()
        if (kind != BattlefieldUpdate.DATA or message["lifecycle"] != BattlefieldState.RUNNING
                or self.clock.ros_time_is_active):
            return
        reading = message.get("mechanism")
        if not isinstance(reading, dict) or reading.get("robot_id") != SENTRY_IDS.get(message["own_team"]):
            return
        acquired = message.get("arena_monotonic_ns")
        stamp = observation_stamp_ns(acquired, time.monotonic_ns(), self.clock.now().nanoseconds)
        if stamp is None or acquired <= self.acquisition:
            return
        feedback = MechanismFeedback(session_id=self.session, state=feedback_state(reading))
        feedback.header.frame_id = FIELD_FRAME
        feedback.header.stamp.sec, feedback.header.stamp.nanosec = divmod(stamp, NANOSECONDS)
        self.publisher.publish(feedback)
        self.acquisition = acquired
