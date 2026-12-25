"""A neutral, observation-driven motion course for local Arena validation."""
from collections.abc import Iterable
from dataclasses import dataclass
import math
from pathlib import Path

from .engine import _finite
from .execution import ActionRegistry, BATTLE_VALIDATION_SCOPE, Feedback, TERMINAL
from .observation import ModelObservation, Status


PROFILE = Path(__file__).parent / "config" / "battle_validation.json"
COURSE = ("validation_course_a", "validation_course_b", "validation_course_c")
HOLD = "validation_hold"
POSTURE = "validation_defense"
OWN_X = "data.robots[7].position.x"
OWN_Y = "data.robots[7].position.y"


def load_validation_registry() -> ActionRegistry:
    return ActionRegistry.load(PROFILE, scope=BATTLE_VALIDATION_SCOPE)


@dataclass(frozen=True)
class ValidationDecision:
    reason: str
    action_id: str | None = None
    cancel_command_id: str | None = None


class ValidationPolicy:
    """Uses only the authorized Model Observation, mask, and its command feedback."""

    mode = "VALIDATION_POLICY"

    def __init__(self, registry: ActionRegistry) -> None:
        self._actions = tuple(action.action_id for action in registry.actions)
        if registry.scope != BATTLE_VALIDATION_SCOPE or not set((*COURSE, HOLD, POSTURE)) <= set(self._actions):
            raise ValueError("the validation policy requires its own-side course profile")
        self._checkpoints = tuple(registry.target(registry.resolve(action, registry.revision).target_key)
                                  for action in COURSE)
        self._session_id: str | None = None
        self._active: Feedback | None = None
        self._last_event_seq = 0
        self._next_index = 0
        self._next_tick = 0
        self._last_choice_tick = -1
        self._cancel_pending: str | None = None
        self._posture_requested = False
        self._hold_reason: str | None = None
        self._base_hp: int | float | None = None
        self._initial_remaining: int | float | None = None
        self._measured_arrival = False

    def observe_feedback(self, items: Iterable[Feedback]) -> None:
        for item in items:
            if (item.session_id != self._session_id or item.event_seq <= self._last_event_seq
                    or item.action_id not in (*COURSE, HOLD, POSTURE)):
                continue
            self._last_event_seq = item.event_seq
            if item.state in TERMINAL:
                self._active = None
                self._cancel_pending = None
                self._measured_arrival = (item.action_id in COURSE and item.state == "SUCCEEDED"
                                          and item.reason == "measured_arrival")
                # Allow a new observation after settling, and avoid retrying a
                # rejected request at the same native tick.
                self._next_tick = item.tick + (8 if item.state == "SUCCEEDED" else 20)
            else:
                self._active = item

    def _pressure(self, team: str, values: dict) -> str | None:
        if not {OWN_X, OWN_Y} <= values.keys():
            return "own_pose_unavailable"
        hp, max_hp = values.get("data.self_hp"), values.get("data.self_max_hp")
        energy = values.get("data.buffer_energy_j")
        remaining = values.get("data.stage_remaining_s")
        if self._initial_remaining is None and remaining is not None:
            self._initial_remaining = remaining
        team_id = 1 if team == "red" else 2
        base_hp = values.get(f"data.structures[{team_id}].hp")
        if self._base_hp is None and base_hp is not None and base_hp > 0:
            self._base_hp = base_hp
        if hp is not None and max_hp and hp < max_hp * .30:
            return "hold_low_observed_self_hp"
        if energy is not None and energy < 8:
            return "hold_low_observed_buffer"
        if base_hp is not None and self._base_hp and base_hp < self._base_hp * .65:
            return "hold_observed_own_base_hp_drop"
        if remaining is not None and self._initial_remaining and self._initial_remaining > 30 and remaining <= 8:
            return "hold_observed_referee_countdown"
        return None

    def _next_checkpoint(self, team: str, position: tuple[float, float]) -> tuple[int, str]:
        if self._measured_arrival:
            for index, target in enumerate(self._checkpoints):
                checkpoint = target.red if team == "red" else target.blue
                if math.dist(position, checkpoint) <= .30:
                    return (index + 1) % len(COURSE), f"advance_after_observed_{target.key}"
        return self._next_index, "advance_observed_course"

    def select(self, model: ModelObservation, *, action_mask: tuple[bool, ...]) -> ValidationDecision | None:
        if not isinstance(model, ModelObservation) or len(action_mask) != len(self._actions):
            raise ValueError("expected the authorized model and matching action mask")
        snapshot = model.snapshot
        if self._session_id is None:
            self._session_id = snapshot.session_id
        if snapshot.session_id != self._session_id:
            raise ValueError("create a fresh validation policy for each Episode")
        if snapshot.phase != "RUNNING" or snapshot.tick == self._last_choice_tick:
            return None
        values = {fact.key: fact.value for fact in model.facts if fact.status == Status.VALID and _finite(fact.value)}
        pressure = self._pressure(snapshot.team, values)
        if self._active is not None:
            if pressure and self._active.action_id in COURSE and self._cancel_pending != self._active.command_id:
                self._cancel_pending = self._active.command_id
                self._last_choice_tick = snapshot.tick
                return ValidationDecision(pressure, cancel_command_id=self._active.command_id)
            return None
        if snapshot.tick < self._next_tick:
            return None
        available = {name for name, allow in zip(self._actions, action_mask) if allow}
        if pressure:
            if HOLD not in available or self._hold_reason == pressure:
                return None
            action, reason = HOLD, pressure
            self._hold_reason = pressure
        else:
            self._hold_reason = None
            if not self._posture_requested and POSTURE in available:
                action, reason = POSTURE, "validation_posture_measurement"
                self._posture_requested = True
            else:
                index, reason = self._next_checkpoint(snapshot.team, (values[OWN_X], values[OWN_Y]))
                action = COURSE[index]
                if action not in available:
                    return None
                self._next_index = (index + 1) % len(COURSE)
                self._measured_arrival = False
        self._last_choice_tick = snapshot.tick
        return ValidationDecision(reason, action_id=action)
