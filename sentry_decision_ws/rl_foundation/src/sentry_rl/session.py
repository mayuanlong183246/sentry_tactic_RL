"""Single owner for a sequence of isolated Arena episodes."""
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
import threading
import time
from uuid import uuid4

from .engine import DT, EngineAdapter, EngineError, MotionControl, RunConfig
from .execution import ActionRegistry, ExecutionManager, Feedback, Intent, PortRejection, TERMINAL
from .observation import (
    FIELD_ORDER, NORMALIZATION, OBSERVATION_VERSION, SCHEMA_SHA256, DisplaySnapshot,
    ModelObservation, ObservationProvider, present,
)
from .recording import EpisodeRecorder
from .training_contract import POLICY_SOURCE, REWARD_SOURCE, PolicySample, RewardEvaluator, RewardInput, RewardSignal


class SessionError(RuntimeError):
    pass


class Phase(str, Enum):
    NEW = "NEW"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    ENDED = "ENDED"
    BROKEN = "BROKEN"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class Snapshot:
    episode_id: str
    session_id: str
    observation_id: str
    tick: int
    sim_seconds: float
    team: str
    slot: int
    phase: Phase
    acquired_ns: int
    received_ns: int


@dataclass(frozen=True)
class StepResult:
    observation: ModelObservation
    ticks: int
    feedback: tuple[Feedback, ...]
    command_id: str | None
    terminated: bool
    truncated: bool
    reason: str | None
    reward: float | None = None
    reward_version: str | None = None
    reward_source: str | None = None
    reward_components: tuple[tuple[str, float], ...] = ()


class EpisodeSession:
    arena_points = False

    def _contract(self):
        return {}

    def __init__(self, config: RunConfig, output_dir: Path, *, engine_factory=EngineAdapter.open,
                 external_source=None, action_registry=None, reward_evaluator: RewardEvaluator | None = None):
        self.config = config
        self.output_dir = Path(output_dir)
        self._owner = threading.get_ident()
        self._engine_factory = engine_factory
        self._external_source = external_source
        self._reward_evaluator = reward_evaluator
        self.registry = action_registry if action_registry is not None else ActionRegistry.empty()
        self._engine = None
        self._view = None
        self._snapshot = None
        self._observations = None
        self._execution = None
        self._recorder = None
        self._feedback_cursor = self._diagnostic_cursor = 0
        self._recorded = set()
        self._model = self._raw = None
        self._episode_path = None
        self.episode_id = None
        self.session_id = None
        self.phase = Phase.NEW
        self.initial_frame = None
        self.reset_advance_ticks = 0
        self._stop_reason = None
        self.last_failure = None

    @property
    def episode_path(self):
        return self._episode_path

    @property
    def owned_pid(self):
        return self._engine.pid if self._engine else None

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise SessionError("episode operations belong to the opening thread")

    def _mark_broken(self, error):
        self.phase = Phase.BROKEN
        if self._execution is not None and self._snapshot is not None:
            self._execution.end(self._snapshot.tick, "native_stream_failed")
        self._view = None
        self._snapshot = None
        self._model = self._raw = None
        self.last_failure = str(error)
        if self._recorder is not None:
            try:
                self._flush_feedback()
                self._recorder.append("fault", {"message": str(error)})
            except (OSError, ValueError):
                pass
        if self._engine is not None:
            try:
                self._engine.close()
            except (EngineError, OSError) as cleanup:
                self.last_failure += f" (cleanup: {cleanup})"

    def _io(self, operation):
        try:
            return operation()
        except BaseException as error:
            self._mark_broken(error)
            raise

    def _record(self, kind, payload):
        if self._recorder is not None:
            return self._io(lambda: self._recorder.append(kind, payload))

    def _record_diagnostic(self, kind: str, payload: dict) -> None:
        self._check_owner()
        if self._recorder is not None:
            self._io(lambda: self._recorder.append_diagnostic(kind, payload))

    def _flush_feedback(self):
        if self._recorder is None or self._execution is None:
            return
        for item in self._execution.events[self._feedback_cursor:]:
            self._recorder.append("feedback", asdict(item))
            self._feedback_cursor += 1
        for item in self._execution.diagnostics[self._diagnostic_cursor:]:
            self._recorder.append_diagnostic("execution_diagnostic", {"details": item})
            self._diagnostic_cursor += 1

    def _record_snapshot(self, model):
        ref = model.snapshot.observation_id
        if ref in self._recorded:
            return
        payload = {
            **asdict(model.snapshot), "projection_hash": model.projection_hash, **self._observations.fixture_clock(),
            "raw_facts": self._raw.facts, "model_facts": model.facts, "valid_mask": model.valid_mask,
        }
        self._record("observation", payload)
        self._recorded.add(ref)

    def reset(self, seed=None, *, start=True):
        self._check_owner()
        config = self.config if seed is None else replace(self.config, seed=seed)
        self.close()
        self._view = self._snapshot = self.initial_frame = None
        self._observations = ObservationProvider(external_source=self._external_source)
        self._execution = None
        self._recorded.clear()
        self._feedback_cursor = self._diagnostic_cursor = 0
        self.reset_advance_ticks = 0
        self._stop_reason = None
        self.last_failure = None
        self.session_id = uuid4().hex
        self.episode_id = uuid4().hex
        self._episode_path = self.output_dir / self.episode_id
        self._io(lambda: self._episode_path.mkdir(parents=True, exist_ok=False))
        self._engine = self._io(lambda: self._engine_factory(config))
        self.initial_frame = self._engine.frame
        self._recorder = EpisodeRecorder(self._episode_path)
        manifest = {
            "episode_id": self.episode_id, "session_id": self.session_id,
            "run": asdict(config), "backend": self._engine.backend, "native_pid": self._engine.pid,
            "binary_path": self._engine.binary_path, "binary_sha256": self._engine.binary_sha256,
            "rules_hash": self._engine.rules_hash, "initial_tick": self.initial_frame.tick,
            "time_domains": {"simulation": "tick_0.05_s", "host": "monotonic_ns",
                             "device": None, "ros": None},
            "schema": OBSERVATION_VERSION, "schema_hash": SCHEMA_SHA256, "field_order": FIELD_ORDER,
            "normalization": NORMALIZATION, "action_revision": self.registry.revision,
            "action_scope": self.registry.scope,
            "action_order": [item.action_id for item in self.registry.actions],
            "mask_version": "fixture-action-mask-v1",
            "external_source": self._external_source, **self._contract(),
        }
        self._io(lambda: self._recorder.begin(manifest))
        self._refresh()
        self._execution = self._io(lambda: ExecutionManager(
            self.registry, self._snapshot, self._view, backend=self._engine.backend, arena_points=self.arena_points,
        ))
        self._record_snapshot(self._model)
        if start:
            self.start()
            self.reset_advance_ticks = 1
        self._record("reset", {"pre_advance_ticks": self.reset_advance_ticks, "tick": self._snapshot.tick})
        return self.observe()

    def _refresh(self):
        view = self._io(self._engine.read_view)
        self.phase = {"ready": Phase.READY, "running": Phase.RUNNING, "finished": Phase.ENDED}[view.frame.status]
        self._view = view
        self._snapshot = Snapshot(
            episode_id=self.episode_id, session_id=self.session_id, observation_id=uuid4().hex,
            tick=view.frame.tick, sim_seconds=view.frame.sim_seconds, team=view.team, slot=view.slot,
            phase=self.phase, acquired_ns=view.acquired_ns, received_ns=view.received_ns,
        )
        self._io(self._project)
        return self._model

    def _project(self):
        self._raw = self._observations.capture(self._view, self._snapshot)
        self._model = self._observations.project(self._raw)

    def observe(self):
        self._check_owner()
        if self._snapshot is None:
            raise SessionError(f"episode has no current observation ({self.phase.value})")
        if self._external_source is not None:
            previous = self._model
            self._project()
            if self._model.facts != previous.facts:
                self._snapshot = replace(self._snapshot, observation_id=uuid4().hex)
                self._project()
            else:
                self._model = previous
        return self._model

    def require_current(self, session_id, observation_id):
        snapshot = self.observe().snapshot
        if (session_id, observation_id) != (snapshot.session_id, snapshot.observation_id):
            raise SessionError("selection refers to an old episode or observation")
        return snapshot

    def ingest_is_firing(self, sample):
        """Accept an independent, explicitly configured observation fixture."""
        self._check_owner()
        if self.phase not in (Phase.RUNNING, Phase.PAUSED):
            raise SessionError("external observation requires an active episode")
        self._observations.ingest_is_firing(sample)
        model = self.observe()
        self._record_snapshot(model)
        return model

    def start(self):
        self._check_owner()
        if self.phase != Phase.READY:
            raise SessionError("start requires a ready episode")
        model = self._advance()
        self._record_snapshot(model)
        return model

    def _advance(self, control=MotionControl()):
        self._check_owner()
        if self.phase not in (Phase.READY, Phase.RUNNING):
            raise SessionError(f"cannot advance an episode in {self.phase.value}")
        command_id = self._execution.active_id if self._execution else None
        self._io(lambda: self._engine.advance(control))
        self._io(lambda: self._recorder.append_diagnostic(
            "native_control", {"tick": self._engine.frame.tick, "command_id": command_id,
                               "control": control.encode()}
        ))
        model = self._refresh()
        if self._execution is not None:
            self._io(lambda: self._execution.measured(self.session_id, self._view, control))
            if self.phase == Phase.ENDED:
                self._execution.end(model.snapshot.tick, "episode_ended")
                self._record_snapshot(model)
            self._io(self._flush_feedback)
        return model

    def capabilities(self):
        self.observe()
        return self._execution.capabilities()

    def action_masks(self):
        model = self.observe()
        return self._execution.action_masks(model, running=self.phase in (Phase.RUNNING, Phase.PAUSED))

    def present(self):
        model = self.observe()
        self._record_snapshot(model)
        mask = self._execution.action_masks(model, running=self.phase in (Phase.RUNNING, Phase.PAUSED))
        return present(model, mask, self.registry.revision)

    def make_intent(self, action_id, *, label_source="scripted"):
        display = self.present()
        return Intent(self.session_id, display.model.snapshot.observation_id, uuid4().hex,
                      action_id, uuid4().hex, display.action_revision, label_source)

    def step(self, intent=None, *, ticks=2, truncate_after=False, smoke_reward=False,
             policy_sample: PolicySample | None = None):
        self._check_owner()
        if type(ticks) is not int or not 1 <= ticks <= 20:
            raise ValueError("a decision step may advance 1 to 20 ticks")
        if self.phase != Phase.RUNNING:
            raise SessionError(f"step requires a running episode, current phase is {self.phase.value}")
        step_started_at = time.monotonic_ns()
        manager = self._execution
        first = self.observe()
        self._record_snapshot(first)
        mask = manager.action_masks(first)
        policy_payload = None
        if policy_sample is not None:
            if (not isinstance(policy_sample, PolicySample) or not isinstance(intent, Intent)
                    or intent.label_source != POLICY_SOURCE
                    or (intent.session_id, intent.observation_id, intent.action_revision)
                    != (self.session_id, first.snapshot.observation_id, self.registry.revision)):
                raise ValueError("policy metadata must bind to the current rollout intent")
            allowed = (entry.action_id for entry, enabled in zip(self.registry.actions, mask) if enabled)
            if intent.action_id not in allowed:
                raise ValueError("policy metadata requires an admitted action mask entry")
            policy_payload = {**asdict(policy_sample), "decision_id": intent.decision_id,
                              "observation_id": intent.observation_id, "command_id": intent.command_id,
                              "action_id": intent.action_id, "action_revision": intent.action_revision,
                              "projection_hash": first.projection_hash}
        if intent is not None:
            if not isinstance(intent, Intent):
                raise TypeError("step expects a fixture Intent")
            self._record("intent", {"intent": intent, "observed": first.snapshot.observation_id,
                                    "action_mask": mask, "submitted_at": time.monotonic_ns()})
        if policy_payload is not None:
            self._record("policy_decision", policy_payload)
        event_cursor = len(manager.events)
        try:
            accepted = manager.submit(intent, first, self._view) if intent is not None else None
        except PortRejection as error:
            self._record("intent_rejected", {"decision_id": intent.decision_id, "reason": str(error)})
            raise
        self._io(self._flush_feedback)
        command_id = accepted.command_id if accepted is not None else manager.active_id
        if accepted is not None and accepted.state in TERMINAL:
            return StepResult(first, 0, tuple(manager.events[event_cursor:]), command_id, False, False, accepted.reason)
        for _ in range(ticks):
            control = self._io(lambda: manager.control_for(self._view))
            self._advance(control)
            if self.phase == Phase.ENDED:
                break
        if truncate_after and self.phase == Phase.RUNNING:
            self.stop(reason="step_limit")
        after = self.observe()
        self._record_snapshot(after)
        reason = self._view.frame.reason if self.phase == Phase.ENDED else None
        result = StepResult(
            after, after.snapshot.tick - first.snapshot.tick, tuple(manager.events[event_cursor:]),
            command_id, self.phase == Phase.ENDED and reason != "stopped",
            self.phase == Phase.ENDED and reason == "stopped", self._stop_reason or reason,
        )
        applied = manager.feedback(command_id) if command_id else None
        applied_action = applied.action_id if applied is not None else None
        if self._reward_evaluator is not None:
            context = RewardInput(
                first, after, intent.action_id if intent else None, applied_action, command_id, mask,
                tuple((event.state, event.reason, event.ack_source, event.tick) for event in result.feedback),
                result.ticks, result.ticks * DT, result.terminated, result.truncated, result.reason,
            )
            result = self._io(lambda: self._with_reward(result, self._reward_evaluator(context)))
        elif smoke_reward:
            result = replace(result, reward=0.0, reward_source="fixture_constant", reward_version="smoke_zero_v1")
        self._record("transition", {
            "before": first.snapshot.observation_id, "after": after.snapshot.observation_id,
            "decision_id": intent.decision_id if intent else None,
            "selected_action": intent.action_id if intent else None, "command_id": command_id,
            "applied_action": applied_action,
            "ticks": result.ticks, "terminated": result.terminated, "truncated": result.truncated,
            "reason": result.reason, "action_mask": mask, "reward": result.reward,
            "wall_elapsed_ns": time.monotonic_ns() - step_started_at,
            "reward_source": result.reward_source,
            "reward_version": result.reward_version,
            "reward_components": result.reward_components,
        })
        return result

    @staticmethod
    def _with_reward(result: StepResult, reward: RewardSignal) -> StepResult:
        if not isinstance(reward, RewardSignal):
            raise ValueError("reward evaluator must return a RewardSignal")
        return replace(result, reward=float(reward.value), reward_source=REWARD_SOURCE,
                       reward_version=reward.version, reward_components=reward.components)

    def cancel(self, command_id):
        self._check_owner()
        if self.phase not in (Phase.RUNNING, Phase.PAUSED):
            raise SessionError("cancel requires an active episode")
        try:
            return self._execution.cancel(command_id, self._view)
        finally:
            self._io(self._flush_feedback)

    def pause(self):
        self._check_owner()
        if self.phase != Phase.RUNNING:
            raise SessionError("pause requires a running episode")
        self.phase = Phase.PAUSED
        stamp = time.monotonic_ns()
        self._record("pause", {"tick": self._snapshot.tick, "monotonic_ns": stamp})
        return stamp

    def resume(self):
        self._check_owner()
        if self.phase != Phase.PAUSED:
            raise SessionError("resume requires a paused episode")
        self.phase = Phase.RUNNING
        stamp = time.monotonic_ns()
        self._record("resume", {"tick": self._snapshot.tick, "monotonic_ns": stamp})
        return stamp

    def stop(self, *, reason="stopped"):
        self._check_owner()
        if self.phase == Phase.ENDED:
            return self.observe()
        if self.phase not in (Phase.READY, Phase.RUNNING, Phase.PAUSED):
            raise SessionError(f"cannot stop an episode in {self.phase.value}")
        self._io(self._engine.finish)
        self._stop_reason = reason
        model = self._refresh()
        self._execution.end(model.snapshot.tick, "episode_stopped")
        self._record_snapshot(model)
        self._io(self._flush_feedback)
        self._record("stop", {"tick": model.snapshot.tick, "reason": reason})
        return model

    def close(self):
        self._check_owner()
        failure = None
        if self._engine is not None and self.phase in (Phase.READY, Phase.RUNNING, Phase.PAUSED):
            try:
                self.stop()
            except BaseException as error:
                failure = error
        outcome = {
            "phase": self.phase.value, "error": self.last_failure,
            "tick": self._snapshot.tick if self._snapshot else None,
            "reason": self._stop_reason or (self._view.frame.reason if self._view else None),
            "owned_pid": self.owned_pid,
        }
        if self._engine is not None:
            try:
                self._engine.close()
            except BaseException as error:
                failure = error
                self.last_failure = str(error)
                outcome["cleanup_failure"] = str(error)
            outcome["reaped"] = self._engine.reaped
            if self._engine.reaped:
                self._engine = None
        if self._recorder is not None:
            try:
                self._recorder.finish(outcome, complete=self.phase == Phase.ENDED and failure is None)
            except (OSError, ValueError) as error:
                failure = failure or error
            finally:
                self._recorder = None
        self._view = self._snapshot = None
        self._model = self._raw = None
        self._execution = None
        self.phase = Phase.BROKEN if failure else Phase.CLOSED
        if failure is not None:
            raise failure

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class DisplayRef:
    display_id: str
    display: DisplaySnapshot
    presented_at: int


@dataclass(frozen=True)
class Selection:
    selection_id: str
    display_id: str
    session_id: str
    observation_id: str
    projection_hash: str
    action_revision: str
    action_mask: tuple[bool, ...]
    action_id: str
    selected_at: int
    label_source: str


@dataclass(frozen=True)
class Submission:
    accepted: bool
    reason: str
    result: StepResult | None = None


class DemonstrationAPI:
    """The future UI drives these calls on the session's owning thread."""
    def __init__(self, session, *, label_source="scripted", max_wait_s=None):
        if label_source not in ("scripted", "human"):
            raise ValueError("expected scripted or human label source")
        if max_wait_s is not None and (
            type(max_wait_s) not in (int, float) or not 0 < max_wait_s < float("inf")
        ):
            raise ValueError("the optional wall-clock display deadline must be positive")
        self.session = session
        self.label_source = label_source
        self.max_wait_s = max_wait_s
        self._session_id = None
        self._displays = {}
        self._selections = {}
        self._receipts = {}

    def _sync(self):
        self.session._check_owner()
        if self._session_id != self.session.session_id:
            self._session_id = self.session.session_id
            self._displays.clear()
            self._selections.clear()
            self._receipts.clear()

    def present(self):
        self._sync()
        if self.session.phase == Phase.RUNNING:
            self.session.pause()
        if self.session.phase != Phase.PAUSED:
            raise SessionError("demonstrations require an active paused episode")
        display = self.session.present()
        ref = DisplayRef(uuid4().hex, display, time.monotonic_ns())
        self._displays[ref.display_id] = ref
        self.session._record("display", {
            "display_id": ref.display_id, "observation_id": display.model.snapshot.observation_id,
            "projection_hash": display.model.projection_hash, "action_revision": display.action_revision,
            "action_mask": display.action_mask, "presented_at": ref.presented_at,
            "label_source": self.label_source,
        })
        return ref

    def select(self, display_ref, action_id, *, replaces=None):
        self._sync()
        if self._displays.get(display_ref.display_id) != display_ref:
            self.session._record("selection_rejected", {"display_id": display_ref.display_id,
                                                          "action_id": action_id, "reason": "unknown_display"})
            raise SessionError("unknown demonstration display")
        if replaces is not None:
            self.cancel_selection(replaces, reason="replaced")
        display = display_ref.display
        selection = Selection(
            uuid4().hex, display_ref.display_id, display.model.snapshot.session_id,
            display.model.snapshot.observation_id, display.model.projection_hash, display.action_revision,
            display.action_mask, action_id, time.monotonic_ns(), self.label_source,
        )
        self._selections[selection.selection_id] = selection
        self.session._record("selection", {**asdict(selection), "replaces": replaces})
        return selection

    def _reject(self, selection, reason):
        self.session._record("submission_rejected", {
            "selection_id": selection.selection_id, "display_id": selection.display_id,
            "observation_id": selection.observation_id, "action_id": selection.action_id,
            "reason": reason, "monotonic_ns": time.monotonic_ns(),
        })
        return Submission(False, reason)

    def submit(self, selection):
        self._sync()
        if self._selections.get(selection.selection_id) != selection:
            return self._reject(selection, "unknown_selection")
        if selection.selection_id in self._receipts:
            return self._receipts[selection.selection_id]
        display = self._displays[selection.display_id]
        submitted = time.monotonic_ns()
        if self.session.phase != Phase.PAUSED:
            result = self._reject(selection, "stale_display")
            self._receipts[selection.selection_id] = result
            return result
        current = self.session.present()
        id_now = current.model.snapshot.observation_id
        if (
            selection.session_id != self.session.session_id
            or selection.observation_id != id_now or selection.projection_hash != current.model.projection_hash
            or selection.action_revision != current.action_revision or selection.action_mask != current.action_mask
            or (self.max_wait_s is not None and submitted - display.presented_at > self.max_wait_s * 1e9)
        ):
            result = self._reject(selection, "stale_display")
            self._receipts[selection.selection_id] = result
            return result
        keys = [action.action_id for action in self.session.registry.actions]
        if selection.action_id not in keys or not selection.action_mask[keys.index(selection.action_id)]:
            result = self._reject(selection, "action_not_in_display_mask")
            self._receipts[selection.selection_id] = result
            return result
        intent = Intent(
            selection.session_id, selection.observation_id, selection.selection_id, selection.action_id,
            uuid4().hex, selection.action_revision, selection.label_source,
        )
        self.session._record("submission", {
            "selection_id": selection.selection_id, "display_id": selection.display_id,
            "observation_id": selection.observation_id, "command_id": intent.command_id,
            "selected_at": selection.selected_at, "submitted_at": submitted,
            "wall_wait_ns": submitted - display.presented_at, "start_tick": current.model.snapshot.tick,
        })
        resumed_at = self.session.resume()
        outcome = self.session.step(intent)
        result = Submission(bool(outcome.ticks), outcome.reason or "submitted", outcome)
        self._receipts[selection.selection_id] = result
        self.session._record("submission_result", {
            "selection_id": selection.selection_id, "command_id": outcome.command_id,
            "accepted": result.accepted, "reason": result.reason, "resumed_at": resumed_at,
            "actual_end_tick": outcome.observation.snapshot.tick,
        })
        return result

    def cancel_selection(self, selection_id, *, reason="cancelled_before_submit"):
        self._sync()
        if selection_id not in self._selections or selection_id in self._receipts:
            raise SessionError("selection is no longer pending")
        self._receipts[selection_id] = Submission(False, reason)
        self.session._record("selection_cancelled", {
            "selection_id": selection_id, "reason": reason, "monotonic_ns": time.monotonic_ns(),
        })

    def cancel_command(self, command_id):
        return self.session.cancel(command_id)
