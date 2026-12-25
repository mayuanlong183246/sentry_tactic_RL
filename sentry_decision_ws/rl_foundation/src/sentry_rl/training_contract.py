"""Data collected at a decision boundary, independent of any learning algorithm."""
from dataclasses import dataclass
import math
from typing import Callable

from .observation import ModelObservation


POLICY_SOURCE = "policy_rollout"
REWARD_SOURCE = "authorized_transition"


def finite_scalar(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class PolicySample:
    policy_version: str
    log_prob: float
    value_estimate: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy_version, str) or not self.policy_version.strip():
            raise ValueError("policy version is required")
        if not finite_scalar(self.log_prob) or self.log_prob > 0:
            raise ValueError("discrete log probability must be finite and nonpositive")
        if self.value_estimate is not None and not finite_scalar(self.value_estimate):
            raise ValueError("value estimate must be finite")


@dataclass(frozen=True)
class RewardInput:
    before: ModelObservation
    after: ModelObservation
    selected_action: str | None
    applied_action: str | None
    command_id: str | None
    action_mask: tuple[bool, ...]
    # State, reason, source and tick from this step only. Port measurements
    # and all spectator/diagnostic payloads stay in the recorder's diagnostic plane.
    feedback: tuple[tuple[str, str, str, int], ...]
    ticks: int
    duration_s: float
    terminated: bool
    truncated: bool
    reason: str | None


@dataclass(frozen=True)
class RewardSignal:
    value: float
    version: str
    components: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not finite_scalar(self.value) or not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("a reward requires a finite value and a version")
        if not isinstance(self.components, tuple):
            raise ValueError("reward components must be an immutable sequence")
        names = set()
        for component in self.components:
            if not isinstance(component, tuple) or len(component) != 2:
                raise ValueError("a reward component must be a name and a value")
            name, value = component
            if not isinstance(name, str) or not name.strip() or name in names or not finite_scalar(value):
                raise ValueError("reward components need unique names and finite values")
            names.add(name)


RewardEvaluator = Callable[[RewardInput], RewardSignal]
