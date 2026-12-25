"""Simulator semantic navigation, posture and stationary mechanism ports."""
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
import time

from rmuc_arena.engine import POLICY_INTERVAL, arena_map

from .engine import MotionControl, ScopedView, _finite
from .observation import FIELD_FRAME, Status, load_arena_backend


_navigation = load_arena_backend("arena_navigation")
VERBS = {
    "navigation": {"navigate", "hold", "stop", "continue"},
    "posture": {"move", "defense"},
    "mechanism": {"expand", "retract", "hold"},
}
SETTLED_TICKS = 2
FIXTURE_SCOPE = "isolated_motion_fixture"
BATTLE_VALIDATION_SCOPE = "isolated_battle_observation_validation"
ACTION_POINTS_SCOPE = "arena_action_points_v1"


def _in_validation_area(team, x, y):
    # Mirror the blue side into the red-side native coordinate convention.
    local_x, local_y = (x, y) if team == "red" else (28 - x, 15 - y)
    return .50 <= local_x <= 6.0 and 4.50 <= local_y <= 7.20


class PortRejection(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    key: str
    red_offset: tuple[float, float]
    blue_offset: tuple[float, float]


@dataclass(frozen=True)
class FieldTarget:
    key: str
    red: tuple[float, float]
    blue: tuple[float, float]
    red_yaw: float | None = None
    blue_yaw: float | None = None


@dataclass(frozen=True)
class ResolvedPoint:
    action_id: str
    semantic_name: str
    target_key: str
    team: str
    x: float
    y: float
    yaw_rad: float | None
    coordinate_frame: str
    config_version: int


@dataclass(frozen=True)
class Action:
    action_id: str
    semantic_name: str
    port: str
    verb: str
    target_key: str | None = None
    max_ticks: int = 60
    enabled: bool = True


@dataclass(frozen=True)
class ActionRegistry:
    version: str
    revision: str
    actions: tuple[Action, ...]
    targets: tuple[Target | FieldTarget, ...]
    scope: str = FIXTURE_SCOPE
    config_version: int | None = None

    @classmethod
    def empty(cls):
        return cls("unconfigured", "unconfigured", (), ())

    @classmethod
    def load(cls, path, *, scope=None):
        payload = Path(path).read_bytes()
        config = json.loads(payload)
        if not isinstance(config, dict):
            raise ValueError('action registry root must be a JSON object')
        if 'schema_version' in config and scope in (None, ACTION_POINTS_SCOPE):
            from .action_points import CONTRACT, check_document, decode
            config = decode(payload)
            check_document(config, active=True)
            actions, targets = [], []
            for action_id, item in CONTRACT['actions'].items():
                fixed = item['target_type'] == 'fixed_point'
                actions.append(Action(action_id, item['semantic_name'], 'navigation', 'navigate',
                                      item['target_key'], enabled=fixed))
                if fixed:
                    red, blue = (config['points'][action_id][team] for team in ('red', 'blue'))
                    targets.append(FieldTarget(item['target_key'], (red['x'], red['y']), (blue['x'], blue['y']),
                                               red['yaw_rad'], blue['yaw_rad']))
            return cls(config['registry_version'], hashlib.sha256(payload).hexdigest(), tuple(actions),
                       tuple(targets), ACTION_POINTS_SCOPE, config['config_version'])
        if scope is None:
            scope = FIXTURE_SCOPE
        if (
            scope not in (FIXTURE_SCOPE, BATTLE_VALIDATION_SCOPE) or config.get("scope") != scope
            or config.get("map") != "rmuc2027" or config.get("frame_id") != FIELD_FRAME
            or not isinstance(config.get("version"), str) or not config["version"]
        ):
            raise ValueError(f"expected a versioned rmuc2027 profile for {scope}")
        if scope == BATTLE_VALIDATION_SCOPE and config.get("layout_revision") != arena_map("rmuc2027")["layout_revision"]:
            raise ValueError("validation checkpoint layout does not match Arena")
        targets = []
        for key, definition in config.get("targets", {}).items():
            points = tuple(tuple(definition[side]) for side in ("red", "blue"))
            if not key or not all(len(point) == 2 and all(map(_finite, point)) for point in points):
                raise ValueError("invalid motion target")
            if scope == BATTLE_VALIDATION_SCOPE:
                if not all(_in_validation_area(team, 28 - x, 15 - y)
                           for team, (x, y) in zip(("red", "blue"), points)):
                    raise ValueError("validation target is outside the own-side area")
                targets.append(FieldTarget(key, *points))
            elif all(math.hypot(*point) <= 1 for point in points):
                targets.append(Target(key, *points))
            else:
                raise ValueError("fixture offsets must stay within one metre of the episode anchor")
        actions = tuple(Action(**entry) for entry in config["actions"])
        ids = {action.action_id for action in actions}
        if not actions or len(ids) != len(actions):
            raise ValueError("fixture action IDs must be unique and nonempty")
        keys = {goal.key for goal in targets}
        for action in actions:
            if (
                not isinstance(action.action_id, str) or not action.action_id
                or not isinstance(action.semantic_name, str) or not action.semantic_name
                or action.verb not in VERBS.get(action.port, ())
                or not (type(action.max_ticks) is int and 2 <= action.max_ticks <= 400)
                or type(action.enabled) is not bool
                or (action.verb == "navigate" and action.target_key not in keys)
                or (action.verb != "navigate" and action.target_key is not None)
            ):
                raise ValueError(f"invalid fixture action {action.action_id}")
        revision = hashlib.sha256(payload).hexdigest()
        return cls(config["version"], revision, actions, tuple(targets), scope)

    def resolve(self, action_id, config_revision):
        if config_revision != self.revision:
            raise PortRejection("stale_action_registry")
        if not self.actions:
            raise PortRejection("action_registry_unconfigured")
        action = next((item for item in self.actions if item.action_id == action_id), None)
        if action is None:
            raise PortRejection("unknown_action")
        if not action.enabled:
            if self.scope == ACTION_POINTS_SCOPE and action.action_id == 'M04':
                raise PortRejection('dynamic_target_provider_unavailable')
            raise PortRejection("action_disabled")
        return action

    def resolve_target(self, action_id, team, config_version):
        if self.scope != ACTION_POINTS_SCOPE:
            raise PortRejection('active_action_points_required')
        if type(config_version) is not int or config_version != self.config_version:
            raise PortRejection('stale_config_version')
        if team not in ('red', 'blue'):
            raise PortRejection('unknown_team')
        action = self.resolve(action_id, self.revision)
        target = self.target(action.target_key)
        coords = target.red if team == 'red' else target.blue
        yaw = target.red_yaw if team == 'red' else target.blue_yaw
        return ResolvedPoint(action_id, action.semantic_name, target.key, team, *coords, yaw, FIELD_FRAME, config_version)

    def target(self, key):
        goal = next((item for item in self.targets if item.key == key), None)
        if goal is None:
            raise PortRejection("unknown_target_key")
        return goal


@dataclass(frozen=True)
class Capability:
    port: str
    backend: str
    readable: bool
    writable: bool
    cancel_supported: bool
    native_ack: bool
    reason: str
    simulation_only: bool = True


@dataclass(frozen=True)
class Reading:
    view: ScopedView
    own: object

    @classmethod
    def from_view(cls, view: ScopedView) -> "Reading":
        rows = view.data.get("robots")
        if (
            view.data.get("team") != view.team
            or view.data.get("controlled_ids") != [str(view.slot)]
            or view.data.get("tick") != view.frame.tick
            or not isinstance(rows, list)
        ):
            raise PortRejection("invalid_scoped_measurement")
        robots = [row for row in rows
                  if isinstance(row, dict) and row.get("id") == f"{view.team}-{view.slot}"]
        if len(robots) != 1 or robots[0].get("team") != view.team or robots[0].get("slot") != view.slot:
            raise PortRejection("missing_own_motion_measurement")
        return cls(view, MappingProxyType(robots[0]))

    @property
    def scope(self) -> tuple[str, int]:
        return self.view.team, self.view.slot

    @property
    def settled(self):
        r = self.own
        spin = r.get("angular_velocity")
        return (
            _finite(r.get("vx")) and _finite(r.get("vy"))
            and isinstance(spin, (list, tuple)) and len(spin) == 3 and _finite(spin[2])
            and math.hypot(r["vx"], r["vy"]) <= _navigation.STOP_LINEAR_MPS
            and abs(spin[2]) <= _navigation.STOP_ANGULAR_RAD_S
        )

    @property
    def tick(self):
        return self.view.frame.tick

    @property
    def progress(self):
        value = self.own.get("transform_progress")
        return value if _finite(value) and 0 <= value <= 1 else None

    def brake(self):
        preserve_fold = self.own.get("transform_allowed") is True and self.progress is not None and self.progress > 1e-6
        return MotionControl(transform=True if preserve_fold else None)


@dataclass(frozen=True)
class Handle:
    action: Action
    submitted_tick: int
    acquired_ns: int
    anchor: tuple[float, float]
    scope: tuple[str, int]
    goal: tuple[float, float, float] | None = None
    initial: str | float | None = None
    profile: str = FIXTURE_SCOPE


@dataclass(frozen=True)
class PortResult:
    state: str
    reason: str
    control: MotionControl
    evidence: tuple[tuple[str, object], ...] = ()


def _ready(reading, anchor, profile=FIXTURE_SCOPE):
    r = reading.own
    if not all(_finite(r.get(key)) for key in ("x", "y", "heading")):
        raise PortRejection("invalid_fixture_pose")
    if profile == BATTLE_VALIDATION_SCOPE:
        if not _in_validation_area(reading.view.team, r["x"], r["y"]):
            raise PortRejection("outside_validation_area")
    elif profile == ACTION_POINTS_SCOPE:
        if not 0 <= r["x"] <= 28 or not 0 <= r["y"] <= 15:
            raise PortRejection("invalid_field_pose")
    elif math.dist((r["x"], r["y"]), anchor) > 1.35:
        raise PortRejection("outside_motion_fixture")
    if r.get("alive") is not True or r.get("powered") is not True or r.get("tipped") is not False:
        raise PortRejection("robot_unavailable")


def _new_sample(handle, reading):
    return reading.tick > handle.submitted_tick and reading.view.acquired_ns > handle.acquired_ns


def _poll_ready(handle: Handle, reading: Reading) -> None:
    if reading.scope != handle.scope:
        raise PortRejection("measurement_scope_mismatch")
    _ready(reading, handle.anchor, handle.profile)


def _stop_poll(handle, reading, consecutive, reason):
    terminal = _new_sample(handle, reading) and reading.settled and consecutive >= SETTLED_TICKS
    return PortResult("SUCCEEDED" if terminal else "ACTIVE", reason, reading.brake(),
                      (("stop_confirmed", terminal),))


class NavigationPort:
    def __init__(self, profile=FIXTURE_SCOPE, *, arena_points=False):
        self.profile = profile
        self.arena_points = arena_points

    def capabilities(self, _reading):
        if self.profile == ACTION_POINTS_SCOPE:
            if self.arena_points:
                return Capability("navigation", "native_match", True, True, True, False, "arena_position_only")
            return Capability('navigation', 'native_match', True, False, False, False, 'configuration_only')
        reason = "own_side_validation_area" if self.profile == BATTLE_VALIDATION_SCOPE else "isolated_spawn_fixture"
        return Capability("navigation", "native_match", True, True, True, False, reason)

    def submit_goal(self, action, target, reading, anchor):
        if self.profile == ACTION_POINTS_SCOPE and not self.arena_points:
            raise PortRejection('configuration_only')
        if action.port != "navigation" or action.verb not in VERBS["navigation"]:
            raise PortRejection("unsupported_navigation_request")
        _ready(reading, anchor, self.profile)
        if action.verb == "continue":
            raise PortRejection("continue_requires_existing_task")
        goal = None
        if action.verb == "navigate":
            if reading.progress is None or reading.progress > 1e-6:
                raise PortRejection("navigation_requires_expanded_fixture")
            team = reading.view.team
            if self.profile == BATTLE_VALIDATION_SCOPE and isinstance(target, FieldTarget):
                x, y = target.red if team == "red" else target.blue
                goal = (28 - x, 15 - y, reading.own["heading"])
                if not _in_validation_area(team, *goal[:2]):
                    raise PortRejection("outside_validation_area")
            elif self.profile == ACTION_POINTS_SCOPE and isinstance(target, ResolvedPoint):
                if (target.team != team or target.action_id != action.action_id
                        or target.coordinate_frame != FIELD_FRAME or action.target_key != target.target_key):
                    raise PortRejection("target_identity_mismatch")
                yaw = (reading.own["heading"] if target.yaw_rad is None
                       else math.remainder(target.yaw_rad + math.pi, math.tau))
                goal = (28 - target.x, 15 - target.y, yaw)
            elif self.profile == FIXTURE_SCOPE and isinstance(target, Target):
                offset = target.red_offset if team == "red" else target.blue_offset
                # The project field axes reverse the native minimap axes.
                goal = (anchor[0] - offset[0], anchor[1] - offset[1], reading.own["heading"])
            else:
                raise PortRejection("unknown_target_key")
            status, _ = self._track(reading, goal)
            if status not in ("arrived", "tracking", "aligning"):
                raise PortRejection(status)
        return Handle(action, reading.tick, reading.view.acquired_ns, anchor, reading.scope, goal, profile=self.profile)

    @staticmethod
    def _track(reading, goal):
        return _navigation.track_goal(dict(reading.own), reading.view.data["arena"], goal)

    def submit(self, action, reading, anchor, target=None):
        return self.submit_goal(action, target, reading, anchor)

    def poll(self, handle, reading, consecutive=0):
        _poll_ready(handle, reading)
        if handle.goal is None:
            reason = "validation_stationary" if handle.profile == BATTLE_VALIDATION_SCOPE else "fixture_stop"
            return _stop_poll(handle, reading, consecutive, reason)
        if reading.progress is None or reading.progress > 1e-6:
            return PortResult("FAILED", "navigation_requires_expanded_fixture", reading.brake())
        status, action = self._track(reading, handle.goal)
        if (status == "tracking" and handle.profile == ACTION_POINTS_SCOPE
                and handle.action.action_id in ("R01", "R02")):
            # The SDK 0.30 m waypoint skip can oscillate at the narrow supply entrance.
            # Refine intermediate corners only. Keep its visibility and endpoint tests.
            from rmuc_arena import sdk
            arena = reading.view.data["arena"]
            robot = dict(reading.own)
            graph = sdk._prepare_chapter4(arena, reading.view.team, False)
            nodes, _, clear, inside = graph
            start, goal = (robot["x"], robot["y"]), handle.goal[:2]
            near = inside(start, True)
            if not clear(start, goal, near, True):
                index = sdk._route(graph, start, goal, near, (), True,
                                   reached=_navigation.PORTAL_POSITION_TOLERANCE_M)
                if index is not None:
                    action = sdk.action(sdk._square_to_bumps(robot, nodes[index], arena), brake=True)
        if status not in ("arrived", "tracking", "aligning"):
            return PortResult("FAILED", status, reading.brake())
        if status == "arrived":
            if _new_sample(handle, reading) and consecutive >= SETTLED_TICKS:
                return PortResult("SUCCEEDED", "measured_arrival", reading.brake(),
                                  (("pose", (reading.own["x"], reading.own["y"], reading.own["heading"])),
                                   ("stop_confirmed", True)))
            return PortResult("ACTIVE", "awaiting_confirmed_stop", reading.brake())
        movement = MotionControl(
            move=tuple(action["move"]), brake=True, heading=action.get("heading"),
        )
        return PortResult("ACTIVE", status, movement)

    def cancel(self, _handle):
        return True


class SemanticActionPort:
    def __init__(self, registry, navigation):
        self.registry = registry
        self.navigation = navigation

    def resolve(self, action_id, config_revision):
        return self.registry.resolve(action_id, config_revision)

    def resolve_target(self, action_id, team, config_version):
        return self.registry.resolve_target(action_id, team, config_version)

    def submit(self, action, reading, anchor):
        if self.registry.scope == ACTION_POINTS_SCOPE:
            target = self.resolve_target(action.action_id, reading.view.team, self.registry.config_version)
        else:
            target = self.registry.target(action.target_key) if action.target_key else None
        return self.navigation.submit_goal(action, target, reading, anchor)


class PosturePort:
    def capabilities(self, _reading):
        return Capability("posture", "native_match", True, True, False, False, "move_and_defense_only")

    def read_state(self, reading):
        value = reading.own.get("posture")
        return value if value in ("move", "defense", "attack") else None

    def set_posture(self, action, reading, anchor):
        if action.port != "posture" or action.verb not in VERBS["posture"]:
            raise PortRejection("posture_write_disabled")
        _ready(reading, anchor)
        state = self.read_state(reading)
        if state is None:
            raise PortRejection("posture_measurement_missing")
        return Handle(action, reading.tick, reading.view.acquired_ns, anchor, reading.scope, initial=state)

    def submit(self, action, reading, anchor):
        return self.set_posture(action, reading, anchor)

    def poll(self, handle, reading, consecutive=0):
        _poll_ready(handle, reading)
        state = self.read_state(reading)
        target = handle.action.verb
        if state == target and _new_sample(handle, reading):
            reason = "already_satisfied" if handle.initial == target else "measured_posture_change"
            return PortResult("SUCCEEDED", reason, reading.brake(), (("posture", state),))
        control = reading.brake()
        # The native rules consume posture requests on strategy-tick boundaries.
        send_tick = handle.submitted_tick + (-handle.submitted_tick % POLICY_INTERVAL)
        if reading.tick == send_tick and handle.initial != target:
            control = MotionControl(posture=target, transform=control.transform)
        return PortResult("ACTIVE", "awaiting_fresh_posture", control)

    def cancel(self, _handle):
        return False


class MechanismPort:
    def capabilities(self, reading):
        supported = reading.own.get("transform_allowed") is True and reading.own.get("model_slot") == 2773
        return Capability("mechanism", "native_match", reading.progress is not None,
                          supported, False, False, "stationary_practice_only" if supported else "unsupported_model")

    def read_state(self, reading):
        return reading.progress

    def request_mechanism(self, action, reading, anchor):
        if action.port != "mechanism" or action.verb not in VERBS["mechanism"]:
            raise PortRejection("unsupported_mechanism_request")
        if not self.capabilities(reading).writable:
            raise PortRejection("unsupported_model")
        _ready(reading, anchor)
        if not reading.settled or reading.progress is None:
            raise PortRejection("mechanism_interlock")
        if action.verb == "hold" and 1e-6 < reading.progress < 1 - 1e-6:
            raise PortRejection("hold_requires_measured_endpoint")
        return Handle(action, reading.tick, reading.view.acquired_ns, anchor, reading.scope, initial=reading.progress)

    def submit(self, action, reading, anchor):
        return self.request_mechanism(action, reading, anchor)

    def poll(self, handle, reading, consecutive=0):
        _poll_ready(handle, reading)
        progress = self.read_state(reading)
        if not reading.settled or progress is None or not self.capabilities(reading).writable:
            return PortResult("FAILED", "mechanism_interlock", reading.brake())
        target = {"retract": 1.0, "expand": 0.0, "hold": handle.initial}[handle.action.verb]
        reached = abs(progress - target) <= 1e-6 and _new_sample(handle, reading)
        reason = "measured_mechanism_hold" if handle.action.verb == "hold" else "measured_mechanism_endpoint"
        if reached:
            return PortResult("SUCCEEDED", reason, reading.brake(), (("transform_progress", progress),))
        return PortResult("ACTIVE", "awaiting_mechanism_endpoint", MotionControl(transform=target >= .99))

    def cancel(self, _handle):
        return False


TERMINAL = frozenset({"SUCCEEDED", "REJECTED", "FAILED", "TIMED_OUT", "CANCELLED"})


@dataclass(frozen=True)
class Intent:
    session_id: str
    observation_id: str
    decision_id: str
    action_id: str
    command_id: str
    action_revision: str
    label_source: str = "scripted"


@dataclass(frozen=True)
class Feedback:
    episode_id: str
    session_id: str
    observation_id: str
    decision_id: str
    action_id: str
    command_id: str
    port: str
    backend: str
    event_seq: int
    state: str
    reason: str
    ack_source: str
    tick: int
    measured_at: int | None
    received_at: int
    clock_domain: str
    evidence_ref: tuple[tuple[str, object], ...] = ()


@dataclass
class _Task:
    intent: Intent
    action: Action | None = None
    handle: Handle | None = None
    state: str = "REQUESTED"
    sent: bool = False
    cancelled_at: int | None = None
    settled_ticks: int = 0


class ExecutionManager:
    """Correlate locally accepted commands with new scoped measurements."""
    def __init__(self, registry, snapshot, initial_view, *, backend: str = "native_match",
                 arena_points=False):
        if arena_points and (registry.scope != ACTION_POINTS_SCOPE or backend not in ("native_match", "native_battle")):
            raise ValueError("point navigation requires a native Arena and an active point registry")
        if registry.scope == BATTLE_VALIDATION_SCOPE and backend not in ("native_match", "native_battle"):
            raise ValueError("the validation course requires a local native Arena backend")
        self.registry = registry
        self.episode_id = snapshot.episode_id
        self.session_id = snapshot.session_id
        self.backend = backend
        self.ports = {"navigation": NavigationPort(registry.scope, arena_points=arena_points), "posture": PosturePort(), "mechanism": MechanismPort()}
        self.semantic = SemanticActionPort(registry, self.ports["navigation"])
        initial = Reading.from_view(initial_view)
        self.anchor = (initial.own["x"], initial.own["y"])
        self.scope = initial.scope
        self._capabilities = {
            name: replace(port.capabilities(initial), backend=backend) for name, port in self.ports.items()
        }
        self._tasks = {}
        self._continuations = {}
        self._active = None
        self._last_measurement = (initial.tick, initial.view.acquired_ns)
        self._arrival: tuple[str, tuple[float, float, float]] | None = None
        self.events = []
        self.diagnostics = []

    @property
    def active_id(self):
        return self._active.intent.command_id if self._active else None

    def capabilities(self):
        return tuple(self._capabilities.values())

    def action_masks(self, model, running=True):
        has_pose = self._valid_model_pose(model)
        return tuple(
            running and has_pose and action.enabled and self._capabilities[action.port].writable
            and (action.verb == "continue") == (self._active is not None)
            for action in self.registry.actions
        )

    @staticmethod
    def _valid_model_pose(model):
        keys = ("data.robots[7].position.x", "data.robots[7].position.y")
        coords = {fact.key: fact for fact in model.facts if fact.key in keys}
        x, y = (coords.get(key) for key in keys)
        if x is None or y is None:
            return False
        ident = 7 if model.snapshot.team == "red" else 107
        return (x.sample_tick is not None and x.sample_tick == y.sample_tick
                and x.sampled_ns is not None and x.sampled_ns == y.sampled_ns
                and all(fact.status == Status.VALID and _finite(fact.value)
                        and fact.entity_id == ident and fact.frame == FIELD_FRAME for fact in (x, y)))

    def _emit(self, task, state, reason, *, tick, reading=None, ack="none", evidence=()):
        if task.state in TERMINAL:
            return self.feedback(task.intent.command_id)
        task.state = state
        intent = task.intent
        event = Feedback(
            self.episode_id, self.session_id, intent.observation_id, intent.decision_id,
            intent.action_id, intent.command_id, task.action.port if task.action else "unresolved",
            self.backend, len(self.events) + 1, state, reason, ack, tick,
            reading.view.acquired_ns if reading is not None else None,
            reading.view.received_ns if reading is not None else time.monotonic_ns(),
            "host_monotonic_ns", evidence,
        )
        self.events.append(event)
        if state in TERMINAL and self._active is task:
            self._active = None
        return event

    def feedback(self, command_id):
        return next((event for event in reversed(self.events) if event.command_id == command_id), None)

    def _require_current_view(self, view: ScopedView) -> None:
        if (view.team, view.slot) != self.scope or (view.frame.tick, view.acquired_ns) != self._last_measurement:
            raise PortRejection("stale_execution_measurement")

    def submit(self, intent, model, view):
        if (
            not isinstance(intent, Intent) or intent.session_id != self.session_id
            or model.snapshot.session_id != self.session_id or model.snapshot.episode_id != self.episode_id
            or not all(isinstance(item, str) and item for item in (intent.command_id, intent.decision_id))
        ):
            raise PortRejection("intent_session_or_identity_mismatch")
        if (model.snapshot.team, model.snapshot.slot, model.snapshot.tick) != (view.team, view.slot, view.frame.tick):
            raise PortRejection("model_execution_measurement_mismatch")
        self._require_current_view(view)
        previous = self._tasks.get(intent.command_id)
        if previous is not None:
            if previous.intent != intent:
                self.diagnostics.append(("command_id_conflict", intent.command_id))
                raise PortRejection("command_id_conflict")
            return self.feedback(intent.command_id)
        continuation = self._continuations.get(intent.command_id)
        if continuation is not None:
            original, active_id = continuation
            if original != intent:
                raise PortRejection("command_id_conflict")
            return self.feedback(active_id)
        task = _Task(intent)
        try:
            if intent.observation_id != model.snapshot.observation_id:
                raise PortRejection("stale_observation")
            action = self.semantic.resolve(intent.action_id, intent.action_revision)
            if self.registry.scope == ACTION_POINTS_SCOPE:
                # The 60 tick short-fixture timeout is not a business rule for map goals.
                from rmuc_arena.engine import DT, MATCH_DURATION
                action = replace(action, max_ticks=round(MATCH_DURATION / DT))
            task.action = action
            if action.verb == "continue":
                if self._active is None:
                    raise PortRejection("continue_requires_existing_task")
                if not self._valid_model_pose(model):
                    raise PortRejection("observation_pose_unavailable")
                self._continuations[intent.command_id] = (intent, self.active_id)
                return self.feedback(self.active_id)
            if self._active is not None:
                raise PortRejection("task_busy")
            if not self._valid_model_pose(model):
                raise PortRejection("observation_pose_unavailable")
            reading = Reading.from_view(view)
            if action.port == "navigation":
                task.handle = self.semantic.submit(action, reading, self.anchor)
            else:
                task.handle = self.ports[action.port].submit(action, reading, self.anchor)
        except PortRejection as error:
            self._tasks[intent.command_id] = task
            self._emit(task, "REQUESTED", "intent_received", tick=view.frame.tick)
            return self._emit(task, "REJECTED", str(error), tick=view.frame.tick, ack="local_scheduler")
        self._tasks[intent.command_id] = task
        self._active = task
        self._emit(task, "REQUESTED", "intent_received", tick=view.frame.tick)
        return self._emit(task, "ACCEPTED", "local_admission", tick=view.frame.tick, ack="local_scheduler")

    def cancel(self, command_id, view):
        if not self._active or self.active_id != command_id:
            raise PortRejection("command_not_active_in_session")
        self._require_current_view(view)
        task = self._active
        if task.cancelled_at is not None:
            return self.feedback(command_id)
        if not self.ports[task.action.port].cancel(task.handle):
            self.diagnostics.append(("cancel_unsupported", command_id, view.frame.tick))
            raise PortRejection("cancel_unsupported")
        task.cancelled_at = view.frame.tick
        task.settled_ticks = 0
        return self._emit(task, "CANCEL_REQUESTED", "local_brake_queued", tick=view.frame.tick, ack="local_scheduler")

    def control_for(self, view):
        self._require_current_view(view)
        reading = Reading.from_view(view)
        task = self._active
        if task is None or task.cancelled_at is not None:
            return reading.brake()
        try:
            result = self.ports[task.action.port].poll(task.handle, reading, task.settled_ticks)
        except PortRejection as error:
            self._emit(task, "FAILED", str(error), tick=reading.tick, reading=reading)
            return reading.brake()
        if result.state == "FAILED":
            self._emit(task, "FAILED", result.reason, tick=reading.tick, reading=reading)
        return result.control

    def _record_displacement(self, reading: Reading) -> None:
        if self._arrival is None:
            return
        command_id, goal = self._arrival
        position = reading.own.get("x"), reading.own.get("y")
        if all(map(_finite, position)) and math.dist(position, goal[:2]) > _navigation.POSITION_TOLERANCE_M:
            self.diagnostics.append(("post_arrival_displacement", command_id, reading.tick, goal, position))
            self._arrival = None

    def measured(self, session_id, view, control):
        last_tick, last_ns = self._last_measurement
        if (
            session_id != self.session_id or (view.team, view.slot) != self.scope
            or view.frame.tick <= last_tick or view.acquired_ns <= last_ns
            or view.acquired_ns > view.received_ns
        ):
            self.diagnostics.append(("ignored_measurement", session_id, view.frame.tick))
            return
        task = self._active
        try:
            reading = Reading.from_view(view)
        except PortRejection as error:
            self.diagnostics.append(("invalid_measurement", session_id, view.frame.tick, str(error)))
            if task is not None:
                task.settled_ticks = 0
            return
        if reading.tick != last_tick + 1:
            self.diagnostics.append(("measurement_gap", session_id, last_tick, reading.tick))
            if task is not None:
                task.settled_ticks = 0
        self._last_measurement = reading.tick, view.acquired_ns
        self._record_displacement(reading)
        if task is None:
            return
        task.settled_ticks = task.settled_ticks + 1 if reading.settled else 0
        if task.cancelled_at is not None:
            try:
                _poll_ready(task.handle, reading)
            except PortRejection as error:
                self._emit(task, "FAILED", str(error), tick=reading.tick, reading=reading,
                           ack="scoped_measurement", evidence=(("stop_confirmed", False),))
                return
            elapsed = reading.tick - task.cancelled_at
            if task.settled_ticks >= SETTLED_TICKS and 0 < elapsed <= 40:
                self._emit(task, "CANCELLED", "measured_stationary_after_cancel",
                           tick=reading.tick, reading=reading, ack="scoped_measurement",
                           evidence=(("stop_confirmed", True),))
            elif elapsed >= 40:
                self._emit(task, "TIMED_OUT", "cancel_stationary_unconfirmed", tick=reading.tick,
                           reading=reading, evidence=(("stop_confirmed", False),))
            return
        sent = task.action.port != "posture" or control.posture is not None
        if not task.sent and sent:
            task.sent = True
            transport_ack = "native_transport" if self.backend.startswith("native_") else "fixture_transport"
            self._emit(task, "SENT", "step_returned", tick=reading.tick, ack=transport_ack)
        elapsed = reading.tick - task.handle.submitted_tick
        if elapsed > task.action.max_ticks:
            self._emit(task, "TIMED_OUT", "fresh_completion_not_observed", tick=reading.tick, reading=reading)
            return
        try:
            result = self.ports[task.action.port].poll(task.handle, reading, task.settled_ticks)
        except PortRejection as error:
            result = PortResult("FAILED", str(error), reading.brake())
        if task.handle.goal is not None:
            if result.reason == "measured_arrival":
                self._arrival = (task.intent.command_id, task.handle.goal)
            elif result.reason != "awaiting_confirmed_stop":
                task.settled_ticks = 0
        if result.state in TERMINAL:
            self._emit(task, result.state, result.reason, tick=reading.tick, reading=reading,
                       ack="scoped_measurement", evidence=result.evidence)
        elif elapsed >= task.action.max_ticks:
            self._emit(task, "TIMED_OUT", "fresh_completion_not_observed", tick=reading.tick, reading=reading)
        elif task.sent and task.state != "ACTIVE":
            self._emit(task, "ACTIVE", result.reason, tick=reading.tick, reading=reading,
                       ack="scoped_measurement")

    def end(self, tick, reason):
        if self._active is not None:
            self._emit(self._active, "FAILED", reason, tick=tick)
