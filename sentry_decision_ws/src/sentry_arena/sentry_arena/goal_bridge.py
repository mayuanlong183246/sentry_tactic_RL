"""Associate the sessionless M3 navigation pose with its same-stamp command."""
import math


NEW_GOAL_AGE_NS = 1_000_000_000
MOVING_ACTIONS = (1, 2, 3, 4)  # M3Command ATTACK_OUTPOST through CROSS_TUNNEL.


def stamp_ns(stamp):
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        return 0
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def field_goal(message):
    if message.header.frame_id != "rmuc_2027_field":
        return None, "invalid_frame"
    p, q = message.pose.position, message.pose.orientation
    if (not all(math.isfinite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
            or not 0 <= p.x <= 28 or not 0 <= p.y <= 15 or abs(p.z) > 1e-6
            or abs(q.x) > 1e-6 or abs(q.y) > 1e-6
            or abs(q.z * q.z + q.w * q.w - 1) > 1e-3):
        return None, "invalid_goal"
    return (p.x, p.y, math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z)), None


class GoalBridge:
    def __init__(self):
        self.reset()

    def reset(self, session=None, began=0):
        self.session, self.began = session, began
        self.running = False
        self.resuming = False
        self.action, self.action_since, self.latest = 0, 0, 0
        self.commands, self.poses = {}, {}

    def pause(self):
        self.running = False
        self.resuming = True
        self.commands.clear()
        self.poses.clear()
        return [{"session": self.session, "pause": True}]

    def resume(self, stamp):
        self.running = True
        if self.resuming:
            self.latest = max(self.latest, stamp)

    def _fresh(self, stamp, now):
        return self.running and stamp >= self.began and 0 < stamp <= now <= stamp + NEW_GOAL_AGE_NS

    def _expire(self, now):
        cutoff = now - NEW_GOAL_AGE_NS
        self.commands = {stamp: a for stamp, a in self.commands.items() if stamp >= cutoff}
        self.poses = {stamp: p for stamp, p in self.poses.items() if stamp >= cutoff}

    def command(self, session, stamp, action, now, steady, mechanism=0):
        if session != self.session or not self._fresh(stamp, now) or stamp <= self.latest:
            return []
        self._expire(now)
        if action not in MOVING_ACTIONS:
            action = 0
        if action != 4 or mechanism not in (1, 2):
            mechanism = 0
        if self.resuming:
            # An in-flight M3 tick may still see PAUSED after Arena resumes.
            # It cannot arm the worker or discard the deduplicated active goal.
            if not action:
                return []
            self.resuming = False
        if action != self.action:
            self.action, self.action_since = action, stamp
        self.latest = stamp
        output = [{"session": session, "stamp": stamp, "action": action, "received": steady,
                   "mechanism": mechanism}]
        if action:
            self.commands[stamp] = (action, mechanism)
            if stamp in self.poses:
                pose, error = self.poses.pop(stamp)
                output.extend(self._goal(stamp, pose, error, steady))
        return output

    def pose(self, stamp, pose, error, now, steady):
        if not self._fresh(stamp, now) or stamp < self.action_since:
            return []
        self._expire(now)
        if stamp not in self.commands:
            if stamp > self.latest:
                self.poses[stamp] = (pose, error)
            return []
        return self._goal(stamp, pose, error, steady)

    def _goal(self, stamp, pose, error, steady):
        action, mechanism = self.commands.pop(stamp)
        if stamp < self.action_since or self.action != action:
            return []
        return [{"session": self.session, "stamp": stamp, "action": action,
                 "received": steady, "goal": pose, "error": error, "mechanism": mechanism}]
