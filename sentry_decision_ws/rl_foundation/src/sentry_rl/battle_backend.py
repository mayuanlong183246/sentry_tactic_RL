"""Single-owner bridge from EpisodeSession to an isolated native Arena Battle."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
from types import MethodType
from uuid import uuid4

from rmuc_arena.engine import Match, binary_path
from rmuc_arena.paths import ROOT
from rmuc_arena.runner import Battle
from rmuc_arena.submissions import load_submission, manifest_season

from .engine import CleanupError, EngineAdapter, EngineError, MotionControl, ProtocolError, RunConfig, _DeadlineMatch


DEFAULT_SUBMISSION = Path(__file__).resolve().parents[4] / "examples" / "claude_opus55_xhigh_2027_team"


@dataclass(frozen=True)
class WorkerStatus:
    team: str
    slots: tuple[int, ...]
    pid: int
    calls: int
    errors: int
    disabled: bool
    alive: bool
    submission: str
    version: str
    digest: str


class _OwnedBattle(Battle):
    """Reuse Arena scheduling and record precisely the commands sent to physics."""

    def __init__(self, config: RunConfig, red: Path, blue: Path, battle_id: str, *, decks=None):
        self.scope = config.team, str(config.slot)
        self.cleanup_s = config.cleanup_s
        self.motion = None
        try:
            for submission in (red, blue):
                manifest, _ = load_submission(submission)
                if manifest["mode"] != "team" or manifest_season(manifest) != "2027":
                    raise ValueError("live Battle requires two 2027 team submissions")
            super().__init__(red, blue, seed=config.seed, duration=config.duration, map_name=config.map_name,
                             sandbox="trusted-local", deadline=time.monotonic() + 30, decks=decks,
                             free_team_strategies={"red": red, "blue": blue} if decks is not None else None)
            if len(self.policies) != 2 or {(team, slots is None) for team, slots, _ in self.policies} != {
                ("red", True), ("blue", True),
            }:
                raise ValueError("live Battle requires one team worker per side")
            self.deadline = None
            for team, _, policy in self.policies:
                policy.deadline = None
                if team == config.team:
                    policy.decide = self._without_owned_slot(policy.decide)

            self.match.cleanup_s = config.cleanup_s
            self.match._request = MethodType(_DeadlineMatch._request, self.match)
            self.match._read_line = MethodType(_DeadlineMatch._read_line, self.match)
            self.match.step = self._step_engine
            self.metadata.update(battle_id=battle_id, foundation_control={"team": config.team, "slot": config.slot})
        except BaseException:
            self.close()
            raise

    def _without_owned_slot(self, decide):
        slot = self.scope[1]

        def filtered(observation):
            actions, error = decide(observation)
            # Remove team-worker output before Battle routes messages or holds actions.
            return {key: action for key, action in actions.items() if key != slot}, error

        return filtered

    def advance_owned(self, control: dict) -> dict:
        self.motion = control
        try:
            return self.step()
        finally:
            self.motion = None

    def _step_engine(self, commands: dict) -> dict:
        if self.motion is None:
            raise EngineError("Battle physics requires one explicit owned-slot input")
        team, slot = self.scope
        applied = {**commands, team: {**commands[team], slot: self.motion}}
        communication = self.actions[-1].get("communication")
        self.actions[-1] = {**applied, "communication": communication} if communication else applied
        return Match.step(self.match, applied)

    @property
    def reaped(self) -> bool:
        match = getattr(self, "match", None)
        return (match is None or match.process.poll() is not None) and all(
            policy.process.poll() is not None for _, _, policy in getattr(self, "policies", ())
        )

    def close(self, deadline: float | None = None) -> None:
        if getattr(self, "closed", False) and self.reaped:
            return
        self.closed = True
        end = deadline if deadline is not None else time.monotonic() + self.cleanup_s
        failures = []

        def clean(operation):
            try:
                operation()
            except (OSError, RuntimeError, ValueError) as error:
                failures.append(str(error))

        if hasattr(self, "match"):
            clean(lambda: _DeadlineMatch.close(self.match, end))
        if hasattr(self, "pool"):
            clean(lambda: self.pool.shutdown(wait=True, cancel_futures=True))
        for _, _, policy in getattr(self, "policies", ()):
            clean(policy.close)
        if hasattr(self, "frames"):
            clean(self.frames.file.close)
        if not self.reaped or failures:
            raise CleanupError("Battle cleanup failed: " + (", ".join(failures) or "owned process still running"))


class BattleEngineAdapter(EngineAdapter):
    """Controlled slot receives an ordinary scoped view of the one engine."""

    backend = "native_battle"

    def __init__(self, config: RunConfig, red: Path = DEFAULT_SUBMISSION, blue: Path = DEFAULT_SUBMISSION, *, decks=None):
        self.config = config
        self._owner = threading.get_ident()
        self._closed = self._broken = False
        self._rules_hash = hashlib.sha256((ROOT / "config" / "rules.json").read_bytes()).hexdigest()
        binary = Path(binary_path()).resolve()
        self.binary_path = str(binary)
        self.binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
        self.battle_id = uuid4().hex
        self._battle = _OwnedBattle(config, Path(red), Path(blue), self.battle_id, decks=decks)
        self._match = self._battle.match
        self.pid = self._match.process.pid
        self._result = None
        try:
            raw = self._match._frame
            if (
                raw.get("arena", {}).get("name") != config.map_name
                or raw.get("seed") != config.seed
                or raw.get("duration") != config.duration
                or raw.get("rules_hash") != self._rules_hash
                or str(raw.get("season")) != "2027"
            ):
                raise ProtocolError("native Battle initialization disagrees with run configuration")
            self.frame = self._clock(raw)
            if self.frame.tick != 0 or self.frame.status != "ready":
                raise ProtocolError("native Battle did not start at ready tick zero")
            self._rules_view = raw["rulebook_rules"]
        except BaseException:
            self.close()
            raise

    @property
    def reaped(self) -> bool:
        return self._battle.reaped

    def advance(self, control: MotionControl = MotionControl()):
        self._check_owner()
        if type(control) is not MotionControl:
            raise TypeError("advance requires a simulator MotionControl")
        if self.frame.status == "finished":
            raise EngineError("an ended Battle cannot advance")
        motion = control.encode()

        def advance():
            frame = self._clock(self._battle.advance_owned(motion))
            if frame.tick != self.frame.tick + 1 or frame.status == "ready":
                raise ProtocolError("Battle did not produce exactly one new tick")
            self.frame = frame
            return frame

        return self._transaction(advance)

    def finish(self):
        self._check_owner()
        if self.frame.status == "finished":
            return self.frame

        def finish():
            self._match.finish(None, "stopped")
            frame = self._clock(self._match._frame)
            if frame.tick != self.frame.tick or frame.status != "finished" or frame.reason != "stopped":
                raise ProtocolError("invalid native Battle stop acknowledgment")
            self._battle.frames[-1] = self._match.snapshot()
            self.frame = frame
            return frame

        return self._transaction(finish)

    def diagnostic_frame(self) -> dict:
        self._check_owner()
        frame = self._match.snapshot()
        frame["events"] = deepcopy(self._battle.frames.events[-1])
        return frame

    def worker_status(self) -> tuple[WorkerStatus, ...]:
        self._check_owner()
        metadata = self._battle.metadata
        roster = metadata["roster"]
        statuses = []
        for team, _, policy in self._battle.policies:
            slots = roster[team] if isinstance(roster, dict) else roster
            writable_slots = tuple(slot for slot in slots if (team, slot) != (self.config.team, self.config.slot))
            statuses.append(WorkerStatus(
                team, writable_slots, policy.process.pid, policy.calls, policy.errors,
                policy.disabled, policy.process.poll() is None, metadata["teams"][team]["name"],
                metadata["teams"][team]["version"], policy.digest,
            ))
        return tuple(statuses)

    def result(self) -> dict:
        self._check_owner()
        if self.frame.status != "finished":
            raise EngineError("Battle result requires a terminal frame")
        if self._result is None:
            self._result = self._transaction(self._battle.result)
            self._battle._digest_cache = self._result["digest"]
        return deepcopy(self._result)

    def save_replay(self, path: Path) -> None:
        self._check_owner()
        self.result()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".battle-replay-", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            self._battle.save(temporary)
            os.link(temporary, path)
        finally:
            temporary.unlink()

    def close(self, deadline: float | None = None) -> None:
        self._check_owner()
        self._closed = True
        self._battle.close(deadline)
