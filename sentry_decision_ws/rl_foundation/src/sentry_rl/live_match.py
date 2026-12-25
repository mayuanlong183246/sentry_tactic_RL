"""Paced native Match ownership for the read-only observation window."""
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
import time

from .engine import CleanupError, DT, RunConfig
from .execution import Action, ActionRegistry, Feedback
from .observation import Fact, ModelObservation, Status
from .session import EpisodeSession, Phase


PRESENTATION_RAW_KEYS = frozenset({
    "data.heat", "data.heat_limit", "data.allowance_17mm", "data.allowance_42mm",
    "data.self_module_yaw_deg",
})
EVENT_TEXT = {
    "REQUESTED": "动作提交",
    "ACCEPTED": "命令接纳",
    "ACTIVE": "开始执行",
    "CANCEL_REQUESTED": "申请取消",
    "SUCCEEDED": "执行完成",
    "REJECTED": "执行拒绝",
    "FAILED": "执行失败",
    "TIMED_OUT": "执行超时",
    "CANCELLED": "执行取消",
}
INTERRUPTS = frozenset({"REJECTED", "FAILED", "TIMED_OUT", "CANCELLED"})
ACTIVE_PHASES = (Phase.READY, Phase.RUNNING, Phase.PAUSED)


@dataclass(frozen=True)
class LiveEvent:
    sequence: int
    sim_seconds: float
    message: str


@dataclass(frozen=True)
class LiveState:
    revision: int = 0
    phase: Phase = Phase.NEW
    model: ModelObservation | None = None
    telemetry: tuple[Fact, ...] = ()
    task: str | None = None
    target_key: str | None = None
    decision_reason: str | None = None
    interrupt_reason: str | None = None
    execution_state: str | None = None
    events: tuple[LiveEvent, ...] = ()
    episode_path: Path | None = None
    owned_pid: int | None = None
    error: str | None = None
    end_reason: str | None = None


class LiveMatch:
    """The worker alone advances the Session. Readers take immutable latest snapshots."""

    state_type = LiveState

    def __init__(self, config: RunConfig, output_dir: Path, *, action_registry: ActionRegistry | None = None,
                 fixture_motion: bool = False, autostart: bool = True, initial_state: LiveState | None = None) -> None:
        self._config = config
        self._output_dir = Path(output_dir)
        self._registry = action_registry if action_registry is not None else ActionRegistry.empty()
        self._fixture: tuple[Action, Action] | None = None
        if fixture_motion:
            move = self._registry.resolve("fixture_move", self._registry.revision)
            hold = self._registry.resolve("fixture_hold", self._registry.revision)
            if (move.port, move.verb, hold.port, hold.verb) != ("navigation", "navigate", "navigation", "hold"):
                raise ValueError("expected the existing isolated motion and hold actions")
            self._fixture = move, hold
        self._latest = self.state_type() if initial_state is None else initial_state
        self._lock = Lock()
        self._commands: Queue[str] = Queue(maxsize=16)
        self._closing = Event()
        self._session: EpisodeSession | None = None
        self._next_tick_at = 0.0
        self._events: deque[LiveEvent] = deque(self._latest.events, maxlen=100)
        self._sequence = self._events[-1].sequence if self._events else 0
        self._feedback_sequence = 0
        self._seen_values: dict[str, int | float | bool] = {}
        if autostart:
            self._commands.put_nowait("start")
        self._worker = Thread(target=self._run, name="arena-observation-owner")
        self._worker.start()

    def snapshot(self) -> LiveState:
        with self._lock:
            return self._latest

    @property
    def alive(self) -> bool:
        return self._worker.is_alive()

    def _enqueue(self, command: str) -> bool:
        if self._closing.is_set() or not self.alive:
            return False
        try:
            self._commands.put_nowait(command)
        except Full:
            return False
        return True

    def start(self) -> bool:
        return self._enqueue("start")

    def pause(self) -> bool:
        return self._enqueue("pause")

    def resume(self) -> bool:
        return self._enqueue("resume")

    def end(self) -> bool:
        return self._enqueue("end")

    def restart(self) -> bool:
        return self._enqueue("restart")

    def request_close(self) -> None:
        self._closing.set()
        try:
            self._commands.put_nowait("exit")
        except Full:
            pass  # A pending command will wake the owner to observe the exit event.

    def close(self, timeout: float | None = None) -> None:
        self.request_close()
        if timeout is None:
            timeout = 4 * self._config.timeout_s + 2 * self._config.cleanup_s
        self._worker.join(timeout)
        if self.alive:
            raise TimeoutError("Arena observation worker is still closing its owned match")
        snapshot = self.snapshot()
        if snapshot.owned_pid is not None:
            raise CleanupError(f"native PID {snapshot.owned_pid} was not reaped: {snapshot.error}")

    def _publish(self, **changes: object) -> None:
        with self._lock:
            self._latest = replace(self._latest, revision=self._latest.revision + 1,
                                   events=tuple(self._events), **changes)

    def _event(self, seconds: float, message: str) -> None:
        self._sequence += 1
        self._events.append(LiveEvent(self._sequence, seconds, message))

    def _sim_time(self) -> float:
        return self._latest.model.snapshot.sim_seconds if self._latest.model is not None else 0.0

    def _telemetry(self, model: ModelObservation) -> tuple[Fact, ...]:
        # EpisodeSession currently exposes only the model publicly. The window has
        # a read-only view of a small authorized Raw allowlist from the same capture.
        raw = self._session._raw
        if raw is None or raw.snapshot != model.snapshot:
            return ()
        return tuple(fact for fact in raw.facts if fact.key in PRESENTATION_RAW_KEYS)

    def _close_session(self) -> None:
        if self._session is None:
            return
        try:
            self._session.close()
        finally:
            if self._session.owned_pid is None:
                self._session = None

    def _begin(self) -> None:
        self._close_session()
        self._feedback_sequence = 0
        self._seen_values.clear()
        self._publish(phase=Phase.NEW, model=None, telemetry=(), task=None, target_key=None,
                      decision_reason=None, interrupt_reason=None, execution_state=None,
                      episode_path=None, owned_pid=None, error=None, end_reason=None)
        self._session = EpisodeSession(self._config, self._output_dir, action_registry=self._registry)
        model = self._session.reset()
        self._event(model.snapshot.sim_seconds, f"真实 Episode 开始 · {model.snapshot.episode_id[:8]}")
        self._observe_events(model)
        self._publish(phase=self._session.phase, model=model, telemetry=self._telemetry(model),
                      episode_path=self._session.episode_path, owned_pid=self._session.owned_pid)
        self._next_tick_at = time.monotonic() + DT

    def _observe_events(self, model: ModelObservation) -> None:
        seconds = model.snapshot.sim_seconds
        for fact in model.facts:
            if fact.key not in ("data.sentry.posture", "data.mechanisms[1].state"):
                continue
            if fact.status != Status.VALID:
                self._seen_values.pop(fact.key, None)
                continue
            previous = self._seen_values.get(fact.key)
            if previous is not None and previous != fact.value:
                if fact.key == "data.sentry.posture":
                    self._event(seconds, f"姿态切换 · {previous} → {fact.value}")
                elif fact.value in (0, 1):
                    self._event(seconds, "己方补给区增益开始" if fact.value == 1 else "己方补给区增益结束")
            self._seen_values[fact.key] = fact.value

    def _feedback(self, items: tuple[Feedback, ...] | list[Feedback]) -> dict[str, str]:
        changes = {}
        for feedback in items:
            if feedback.event_seq <= self._feedback_sequence:
                continue
            self._feedback_sequence = feedback.event_seq
            changes["execution_state"] = feedback.state
            if feedback.state in INTERRUPTS:
                changes["interrupt_reason"] = feedback.reason
            if feedback.state in EVENT_TEXT:
                self._event(feedback.tick * DT, f"{EVENT_TEXT[feedback.state]} · {feedback.action_id} · {feedback.reason}")
        return changes

    def _selection(self) -> tuple[Action | None, str | None]:
        if self._fixture is None:
            return None, None
        state = self._latest
        move, hold = self._fixture
        if state.task is None and state.model.snapshot.tick >= 5:
            return move, "viewer_fixture_motion_enabled"
        if state.task == move.action_id and state.execution_state == "SUCCEEDED":
            return hold, "measured_arrival_then_hold"
        return None, None

    def _tick(self) -> None:
        self._next_tick_at = time.monotonic() + DT
        action, reason = self._selection()
        intent = None
        changes = {}
        if action is not None:
            intent = self._session.make_intent(action.action_id)
            changes.update(task=action.action_id, target_key=action.target_key, decision_reason=reason,
                           interrupt_reason=None)
            self._event(self._sim_time(), f"任务 · {action.action_id} · 原因 {reason}")
        result = self._session.step(intent, ticks=1)
        changes.update(self._feedback(result.feedback))
        self._observe_events(result.observation)
        self._publish(phase=self._session.phase, model=result.observation,
                      telemetry=self._telemetry(result.observation), **changes)
        if self._session.phase == Phase.ENDED:
            self._finish(result.reason or "finished")

    def _finish(self, reason: str, *, interrupted: bool = False) -> None:
        if self._session.phase in ACTIVE_PHASES:
            final = self._session.stop(reason=reason)
            # stop() records terminal command feedback without a StepResult.
            changes = self._feedback(self._session._execution.events)
            self._observe_events(final)
            self._publish(phase=Phase.ENDED, model=final, telemetry=self._telemetry(final), **changes)
        self._event(self._sim_time(), f"Episode 结束 · {reason}")
        self._close_session()
        changes = {"owned_pid": None, "end_reason": reason}
        if interrupted:
            changes["interrupt_reason"] = reason
        self._publish(**changes)

    def _handle(self, command: str) -> None:
        phase = self._latest.phase
        if command == "restart":
            if phase in ACTIVE_PHASES:
                self._finish("operator_restart", interrupted=True)
            self._begin()
        elif command == "start" and phase not in ACTIVE_PHASES:
            self._begin()
        elif command == "end" and phase in ACTIVE_PHASES:
            self._finish("operator_stop", interrupted=True)
        elif command == "pause" and phase == Phase.RUNNING:
            self._session.pause()
            self._event(self._sim_time(), "比赛暂停 · 物理推进已停止")
            self._publish(phase=Phase.PAUSED)
        elif command == "resume" and phase == Phase.PAUSED:
            self._session.resume()
            self._next_tick_at = time.monotonic() + DT
            self._event(self._sim_time(), "比赛继续")
            self._publish(phase=Phase.RUNNING)

    def _failed(self, error: Exception) -> None:
        path = self._session.episode_path if self._session is not None else self._latest.episode_path
        detail = str(error)
        try:
            self._close_session()
        except Exception as cleanup:
            detail += f" · 清理异常 {cleanup}"
        pid = self._session.owned_pid if self._session is not None else None
        self._event(self._sim_time(), f"Episode 故障 · {detail}")
        self._publish(phase=Phase.BROKEN, episode_path=path, owned_pid=pid, error=detail,
                      interrupt_reason="native_match_error", end_reason="native_match_error")

    def _run(self) -> None:
        try:
            while not self._closing.is_set():
                timeout = None
                if self._latest.phase in (Phase.READY, Phase.RUNNING):
                    timeout = max(0.0, self._next_tick_at - time.monotonic())
                try:
                    command = self._commands.get(timeout=timeout)
                except Empty:
                    command = "tick"
                if self._closing.is_set():
                    break
                try:
                    if command == "tick":
                        self._tick()
                    else:
                        self._handle(command)
                except Exception as error:
                    self._failed(error)
        finally:
            try:
                if self._latest.phase in ACTIVE_PHASES:
                    self._finish("window_closed", interrupted=True)
                else:
                    self._close_session()
            except Exception as error:
                self._failed(error)
            else:
                self._publish(phase=Phase.CLOSED, owned_pid=None)
