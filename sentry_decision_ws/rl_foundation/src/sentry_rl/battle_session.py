"""One real local Arena Battle, with an isolated spectator channel."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

from .battle_backend import BattleEngineAdapter, DEFAULT_SUBMISSION, WorkerStatus
from .battle_diagnostics import (
    ComparisonRow, DiagnosticEvent, DiagnosticFrame, TrajectoryBuffer, compare_observation, project_diagnostic,
)
from .battle_policy import ValidationPolicy, load_validation_registry
from .engine import DT, RunConfig
from .execution import PortRejection
from .live_match import ACTIVE_PHASES, LiveMatch, LiveState
from .observation import ModelObservation
from .session import EpisodeSession, Phase


ARENA_EVENT_LABELS = {
    "control_changed": "阵地控制变化", "outpost_destroyed": "前哨摧毁", "outpost_rebuilt": "前哨重建",
    "base_armor_opened": "基地装甲开启", "destroy": "机器人被摧毁", "respawn": "机器人复活",
    "posture": "姿态变化", "ammo_delivered": "弹药送达", "assembly_start": "装配开始",
    "assembly_success": "装配完成", "assembly_failed": "装配失败", "policy_error": "策略进程异常",
}


def arena_event_message(event: DiagnosticEvent) -> str | None:
    label = ARENA_EVENT_LABELS.get(event.kind)
    if label is None:
        return None
    subject = event.subject or event.robot or event.team
    return f"Arena · {label}" + (f" · {subject}" if subject else "")


@dataclass(frozen=True)
class BattleState(LiveState):
    control_mode: str = "VALIDATION_POLICY"
    recorded: bool = False
    battle_id: str | None = None
    wall_seconds: float = 0.0
    speed: float = 0.0
    diagnostic: DiagnosticFrame | None = None
    comparison: tuple[ComparisonRow, ...] = ()
    trails: tuple = ()
    workers: tuple[WorkerStatus, ...] = ()
    replay_path: Path | None = None


class BattleSession(LiveMatch):
    """Paces a single EpisodeSession using the native Battle engine adapter."""

    state_type = BattleState

    def __init__(self, config: RunConfig, output_dir: Path, *, red: Path = DEFAULT_SUBMISSION,
                 blue: Path = DEFAULT_SUBMISSION, autostart: bool = True, review: BattleState | None = None) -> None:
        self._red = Path(red)
        self._blue = Path(blue)
        self._backend: BattleEngineAdapter | None = None
        self._policy: ValidationPolicy | None = None
        self._started_at: float | None = None
        self._trail_buffer = TrajectoryBuffer()
        self._history: OrderedDict[int, DiagnosticFrame] = OrderedDict()
        self._diagnostic_records = 0
        self._last_diagnostic_key = None
        self._mechanism_probed = False
        self._native_events: set[str] = set()
        super().__init__(config, output_dir, action_registry=load_validation_registry(),
                         autostart=autostart and review is None, initial_state=review)

    def _open_backend(self, config: RunConfig) -> BattleEngineAdapter:
        self._backend = BattleEngineAdapter(config, red=self._red, blue=self._blue)
        return self._backend

    def _begin(self) -> None:
        self._close_session()
        self._backend = None
        self._feedback_sequence = 0
        self._seen_values.clear()
        self._history.clear()
        self._trail_buffer = TrajectoryBuffer()
        self._last_diagnostic_key = None
        self._diagnostic_records = 0
        self._started_at = None
        self._mechanism_probed = False
        self._native_events.clear()
        self._policy = ValidationPolicy(self._registry)
        self._publish(phase=Phase.NEW, model=None, telemetry=(), task=None, target_key=None,
                      decision_reason=None, interrupt_reason=None, execution_state=None,
                      episode_path=None, owned_pid=None, error=None, end_reason=None, battle_id=None,
                      diagnostic=None, comparison=(), trails=(), workers=(), replay_path=None, recorded=False,
                      wall_seconds=0.0, speed=0.0)
        self._session = EpisodeSession(self._config, self._output_dir, action_registry=self._registry,
                                       engine_factory=self._open_backend)
        model = self._session.reset(start=False)
        self._started_at = time.monotonic()
        self._event(0.0, f"Battle 就绪 · {self._backend.battle_id[:8]} · 两个本地策略 Worker")
        self._session._record("battle_identity", {
            "battle_id": self._backend.battle_id, "policy": self._latest.control_mode,
            "controlled_team": self._config.team, "controlled_slot": self._config.slot,
            "workers": [asdict(worker) for worker in self._backend.worker_status()],
        })
        self._session._record_diagnostic("battle_capabilities", {
            "ports": [asdict(port) for port in self._session.capabilities()],
        })
        self._update(model, battle_id=self._backend.battle_id, episode_path=self._session.episode_path,
                     owned_pid=self._session.owned_pid)
        self._next_tick_at = time.monotonic() + DT

    def _update(self, model: ModelObservation, **changes: object) -> None:
        diagnostic = project_diagnostic(self._backend.diagnostic_frame())
        if diagnostic.tick != model.snapshot.tick:
            raise RuntimeError("spectator and authorized observation ticks disagree")
        self._history[diagnostic.tick] = diagnostic
        while len(self._history) > 80:
            self._history.popitem(last=False)
        comparison = compare_observation(diagnostic, model, history=self._history)
        workers = self._backend.worker_status()
        for event in diagnostic.events:
            message = arena_event_message(event)
            if message is not None and event.event_id not in self._native_events:
                self._native_events.add(event.event_id)
                self._event(event.sim_seconds, message)
        key = (diagnostic.tick, diagnostic.phase)
        if key != self._last_diagnostic_key:
            payload = {
                "battle_id": self._backend.battle_id, "diagnostic": diagnostic,
                "comparison": comparison,
            }
            if diagnostic.tick % 20 == 0 or diagnostic.phase == "finished":
                payload["workers"] = workers
            self._session._record_diagnostic("arena_ground_truth", payload)
            self._last_diagnostic_key = key
            self._diagnostic_records += 1
        wall = time.monotonic() - self._started_at
        self._publish(phase=self._session.phase, model=model, telemetry=self._telemetry(model),
                      diagnostic=diagnostic, comparison=comparison, trails=self._trail_buffer.update(diagnostic),
                      workers=workers, wall_seconds=wall,
                      speed=model.snapshot.sim_seconds / wall if wall else 0.0, **changes)

    def _tick(self) -> None:
        self._next_tick_at = time.monotonic() + DT
        if self._session.phase == Phase.READY:
            model = self._session.start()
            self._event(model.snapshot.sim_seconds, "比赛开始 · 原生计时")
            self._observe_events(model)
            self._update(model)
            return

        model = self._session.observe()
        if not self._mechanism_probed:
            self._mechanism_probed = True
            self._probe_stock_mechanism()
        decision = self._policy.select(model, action_mask=self._session.action_masks())
        changes = {}
        intent = None
        if decision is not None:
            if decision.cancel_command_id:
                try:
                    feedback = (self._session.cancel(decision.cancel_command_id),)
                except PortRejection as error:
                    changes["interrupt_reason"] = str(error)
                    self._event(self._sim_time(), f"取消拒绝 · {error}")
                else:
                    self._policy.observe_feedback(feedback)
                    changes.update(self._feedback(feedback))
                changes["decision_reason"] = decision.reason
                self._session._record("validation_cancel", {
                    "command_id": decision.cancel_command_id, "observation_id": model.snapshot.observation_id,
                    "reason": decision.reason,
                })
            if decision.action_id:
                intent = self._session.make_intent(decision.action_id, label_source="validation_policy")
                action = self._registry.resolve(decision.action_id, intent.action_revision)
                changes.update(task=action.action_id, target_key=action.target_key,
                               decision_reason=decision.reason, interrupt_reason=None)
                self._session._record("validation_selection", {
                    "decision_id": intent.decision_id, "command_id": intent.command_id,
                    "observation_id": intent.observation_id, "action_id": action.action_id,
                    "target_key": action.target_key, "reason": decision.reason,
                })
                self._event(self._sim_time(), f"任务 · {action.action_id} · 原因 {decision.reason}")

        result = self._session.step(intent, ticks=1)
        self._policy.observe_feedback(result.feedback)
        changes.update(self._feedback(result.feedback))
        if not result.ticks:
            # A rejected intent does not advance the existing EpisodeSession.
            result = self._session.step(ticks=1)
            self._policy.observe_feedback(result.feedback)
            changes.update(self._feedback(result.feedback))
        self._observe_events(result.observation)
        self._update(result.observation, **changes)
        if self._session.phase == Phase.ENDED:
            self._finish(result.reason or "finished")

    def _probe_stock_mechanism(self) -> None:
        capability = next(port for port in self._session.capabilities() if port.port == "mechanism")
        if capability.writable:
            return
        probe = self._session.make_intent("validation_mechanism_hold", label_source="capability_probe")
        result = self._session.step(probe, ticks=1)
        self._feedback(result.feedback)
        if result.ticks or not result.feedback or result.feedback[-1].state != "REJECTED":
            raise RuntimeError("unsupported mechanism submitted by the capability probe")

    def _finish(self, reason: str, *, interrupted: bool = False) -> None:
        if self._session.phase in ACTIVE_PHASES:
            model = self._session.stop(reason=reason)
            self._update(model, **self._feedback(self._session._execution.events))
        self._event(self._sim_time(), f"Battle 终局 · {reason}")
        directory = self._session.episode_path
        replay = directory / "battle-replay.json"
        temporary = replay.with_suffix(".json.partial")
        self._backend.save_replay(temporary)
        temporary.replace(replay)
        result = self._backend.result()
        outcome = {"battle_id": self._backend.battle_id, "episode_id": self._session.episode_id,
                   "result": result, "diagnostic_records": self._diagnostic_records,
                   "workers": [asdict(worker) for worker in self._backend.worker_status()],
                   "terminal_tick": self._session.observe().snapshot.tick, "interrupted": interrupted,
                   "wall_seconds": self._latest.wall_seconds, "normal_completion": not interrupted}
        self._close_session()
        workers = self._backend.worker_status()
        outcome["resources_reaped"] = self._backend.reaped and not any(worker.alive for worker in workers)
        with (directory / "battle-summary.json").open("x", encoding="utf-8") as stream:
            json.dump(outcome, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        changes = {"owned_pid": None, "end_reason": reason, "replay_path": replay, "workers": workers}
        if interrupted:
            changes["interrupt_reason"] = reason
        self._publish(**changes)
