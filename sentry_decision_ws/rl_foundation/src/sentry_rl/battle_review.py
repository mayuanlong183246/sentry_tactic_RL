"""Read the recorded terminal view without opening another engine."""
from itertools import islice
import json
from pathlib import Path

from .battle_backend import WorkerStatus
from .battle_diagnostics import (
    ComparisonRow, DiagnosticEvent, DiagnosticFrame, DiagnosticRobot, DiagnosticStructure,
    DiagnosticTeam, DiagnosticZone, TrajectoryBuffer,
)
from .battle_session import BattleState, arena_event_message
from .engine import DT
from .live_match import EVENT_TEXT, PRESENTATION_RAW_KEYS, LiveEvent
from .observation import Fact, ModelObservation, SCHEMA_SHA256, Status
from .session import Phase, Snapshot


def _reverse_lines(path: Path):
    """Read the tail in bounded blocks so long games open quickly."""
    with path.open("rb") as stream:
        stream.seek(0, 2)
        offset = stream.tell()
        remainder = b""
        while offset:
            start = max(0, offset - 256 * 1024)
            stream.seek(start)
            parts = (stream.read(offset - start) + remainder).split(b"\n")
            remainder = parts[0]
            yield from (line for line in reversed(parts[1:]) if line)
            offset = start
        if remainder:
            yield remainder


def _recent(path: Path, *kinds: str):
    markers = tuple(f'"kind":"{kind}"'.encode() for kind in kinds)
    for line in _reverse_lines(path):
        if any(marker in line for marker in markers):
            row = json.loads(line)
            if row["kind"] in kinds:
                yield row["payload"]


def _frame(row: dict) -> DiagnosticFrame:
    types = {"robots": DiagnosticRobot, "structures": DiagnosticStructure, "teams": DiagnosticTeam,
             "zones": DiagnosticZone, "events": DiagnosticEvent}
    return DiagnosticFrame(**{key: tuple(types[key](**entry) for entry in value) if key in types else value
                             for key, value in row.items()})


def _fact(row: dict) -> Fact:
    return Fact(**{**row, "status": Status(row["status"])})


def load_terminal_review(directory: Path) -> BattleState:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    battle = json.loads((directory / "battle-summary.json").read_text(encoding="utf-8"))
    if (manifest["backend"] != "native_battle" or manifest["schema_hash"] != SCHEMA_SHA256
            or not summary["complete"] or not battle["resources_reaped"]):
        raise ValueError("review requires a completed compatible Battle episode")

    events = directory / "events.jsonl"
    last = next(_recent(events, "observation"), None)
    history = list(islice(_recent(directory / "diagnostic.jsonl", "arena_ground_truth"), 180))
    if last is None or not history:
        raise ValueError("missing terminal observation or spectator record")
    observation = Snapshot(**{
        key: Phase(last[key]) if key == "phase" else last[key] for key in Snapshot.__dataclass_fields__
    })
    model = ModelObservation(observation, tuple(_fact(row) for row in last["model_facts"]),
                             manifest["schema"], manifest["schema_hash"], last["projection_hash"])
    trajectory = TrajectoryBuffer()
    native_events: dict[str, tuple[float, str]] = {}
    for sample in reversed(history):
        diagnostic = _frame(sample["diagnostic"])
        trails = trajectory.update(diagnostic)
        for event in diagnostic.events:
            message = arena_event_message(event)
            if message is not None:
                native_events.setdefault(event.event_id, (event.sim_seconds, message))
    if (observation.episode_id != manifest["episode_id"] or observation.phase != Phase.ENDED
            or diagnostic.phase != "finished" or diagnostic.tick != observation.tick
            or diagnostic.tick != summary["outcome"]["tick"]
            or diagnostic.winner != battle["result"]["winner"]
            or history[0]["battle_id"] != battle["battle_id"]):
        raise ValueError("terminal spectator record does not match the authorized episode")

    selection = next(_recent(events, "validation_selection"), {})
    recent_feedback = list(islice(_recent(events, "feedback"), 32))
    latest_feedback = next((row for row in recent_feedback
                            if row["command_id"] == selection.get("command_id")), {})
    timeline = list(native_events.values())
    for item in reversed(recent_feedback):
        label = EVENT_TEXT.get(item["state"])
        if label is not None:
            timeline.append((item["tick"] * DT, f"{label} · {item['action_id']} · {item['reason']}"))
    timeline.append((diagnostic.sim_seconds, f"Battle 终局 · {diagnostic.reason}"))
    timeline.sort(key=lambda item: item[0])
    workers = tuple(WorkerStatus(**{**worker, "slots": tuple(worker["slots"]), "alive": False})
                    for worker in battle["workers"])
    return BattleState(
        phase=Phase.ENDED, model=model, recorded=True,
        telemetry=tuple(_fact(row) for row in last["raw_facts"] if row["key"] in PRESENTATION_RAW_KEYS),
        task=selection.get("action_id"), target_key=selection.get("target_key"), decision_reason=selection.get("reason"),
        execution_state=latest_feedback.get("state"), episode_path=directory, end_reason=diagnostic.reason,
        events=tuple(LiveEvent(seq, seconds, message) for seq, (seconds, message) in enumerate(timeline[-60:], 1)),
        battle_id=battle["battle_id"], wall_seconds=battle["wall_seconds"],
        speed=diagnostic.sim_seconds / battle["wall_seconds"], diagnostic=diagnostic, trails=trails,
        comparison=tuple(ComparisonRow(**{**row, "status": Status(row["status"])}) for row in history[0]["comparison"]),
        workers=workers, replay_path=directory / "battle-replay.json",
    )
