"""RMUC 2027 native simulation only. No changes to Arena module globals."""
from collections import deque
from dataclasses import replace
from functools import partial
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from math import hypot
from pathlib import Path
from queue import Queue
from subprocess import PIPE, Popen
from sys import executable
from threading import Thread
from time import monotonic, monotonic_ns
from types import FunctionType, SimpleNamespace
from uuid import uuid4

from rmuc_arena import runner
from rmuc_arena.engine import binary_path
from sentry_rl.battle_backend import BattleEngineAdapter, _OwnedBattle, DEFAULT_SUBMISSION
from sentry_rl.decision import DecisionSession, ExecutionManager, PERIOD, Phase, po
from sentry_rl.engine import RunConfig, ScopedView, _decode, _DeadlineMatch
from sentry_rl.execution import Reading, SETTLED_TICKS
from sentry_rl.observation import ObservationProvider

ROOT = Path(__file__).resolve().parent
POINTS = ROOT / "config/action_points_armed_v1.json"
STOCK = ROOT.parent / "simulation/target/release/rmuc-sim"


class _TailFrameLog:
    def __init__(self, initial):
        self.static = {k: initial[k] for k in runner.STATIC_FRAME_KEYS if k in initial}
        self.first, self.file = initial, BytesIO()
        self.append(initial)

    def append(self, frame, raw=None):
        self.last, self.events = frame, [frame["events"]]

    def __getitem__(self, index):
        if index not in (0, -1):
            raise IndexError(index)
        return self.first if index == 0 else self.last

    def __setitem__(self, index, frame):
        if index != -1:
            raise IndexError(index)
        self.append(frame)


class _LocalPolicy(runner.Policy):
    """Run the trusted bundled strategy in place, retaining Arena's policy protocol."""
    def __init__(self, path, seed, sandbox, timeout, *, expected_digest, deadline, stop_event):
        self.digest = sha256(path.read_bytes()).hexdigest()
        if sandbox != "trusted-local" or self.digest != expected_digest:
            raise ValueError("expected an unchanged trusted local strategy")
        self.sandbox, self.timeout, self.deadline, self.stop_event = sandbox, timeout, deadline, stop_event
        self.disabled = self.dynamic_messages = False
        self.lines, self.logs, self.pending_response = Queue(2), deque(maxlen=32), None
        self.calls = self.errors = self.consecutive_timeouts = 0
        self.temp = SimpleNamespace(cleanup=lambda: None)  # No staging directory to release.
        worker = Path(runner.__file__).with_name("worker.py")
        spec = find_spec("orjson")
        entry = ["-c", f"""import sys, types, json, gc
gc.set_threshold(50000)
sys.path[:0] = [{str(worker.parent)!r}, {str(Path(spec.origin).parent.parent)!r}]
import worker, orjson
worker.json = types.SimpleNamespace(loads=orjson.loads, dumps=json.dumps)
worker.main()"""] if spec else [worker]
        self.process = Popen([executable, "-IB", *entry, path.resolve(), str(seed)], cwd=worker.parent,
                             env={"LANG": "C.UTF-8"}, stdin=PIPE, stdout=PIPE, stderr=PIPE, start_new_session=True)
        self.until = monotonic() + runner.STARTUP_LIMIT[sandbox]
        try:
            for read in (self._read_output, self._read_errors):
                Thread(target=read, daemon=True).start()
        except BaseException:
            self.close()
            raise


def _bind(fn, **factories):
    # The upstream constructors hard-code two factories. Bind them per call, never process-wide.
    return FunctionType(fn.__code__, fn.__globals__ | factories, fn.__name__, fn.__defaults__, fn.__closure__)


class _Startup(runner.Battle):
    def __init__(self, *args, **kwargs):
        init = runner.Battle.__init__
        if not self.record_replay:
            init = _bind(init, FrameLog=_TailFrameLog)
        init(self, *args, timeout=2.0, policy_factory=_LocalPolicy, **kwargs)
        for _, _, p in self.policies:  # Wait for both handshakes after launching both workers.
            if p.lines.get(timeout=max(0, p.until-monotonic())).strip() != b'{"ready":true}':
                raise RuntimeError(f"worker startup failed: {list(p.logs)}")
        if not self.record_replay:
            self.actions = deque(maxlen=2)


class ArmedBattle(_OwnedBattle, _Startup):
    def __init__(self, *args, record_replay=False, **kwargs):
        self.record_replay = record_replay
        self.shots, self.postures = 0, set()
        super().__init__(*args, **kwargs)

    def _without_owned_slot(self, decide):
        return decide

    def _step_engine(self, commands):
        team, slot = self.scope
        peer = commands[team].get(slot, {})
        merged = {k: v for k, v in peer.items() if k not in ("move", "brake", "heading", "yaw_rate")}
        merged.update({k: self.motion[k] for k in ("move", "brake", "heading") if k in self.motion})
        r = next(r for r in self.match.robots if r["id"] == f"{team}-{slot}")
        now, speed = self.match.time, hypot(*merged["move"])
        if now >= (r.get("posture_ready_at") or 0.0):
            if (speed <= .05 and (peer.get("fire") or peer.get("aim") is not None)
                    and r["hp"] >= .5*r["max_hp"] and peer.get("posture") != "defense" and r["posture"] != "attack"):
                merged["posture"] = "attack"
            elif speed > .35 and not peer.get("fire") and peer.get("posture", r["posture"]) == "attack":
                merged.update(posture="move", posture_enhanced=False)
        self.motion = merged
        frame = super()._step_engine(commands)
        self.postures.add(next(bot["posture"] for bot in frame["robots"] if bot["id"] == r["id"]))
        self.shots += sum(e["type"] == "shot" and e["tick"] == frame["tick"]-1 and e["robot"] == r["id"]
                          for e in frame["events"])
        return frame


class ArmedBattleEngineAdapter(BattleEngineAdapter):
    def __init__(self, config, red=DEFAULT_SUBMISSION, blue=DEFAULT_SUBMISSION, *, record_replay=False):
        if not binary_path().samefile(STOCK):
            raise RuntimeError(f"Expected the original Arena release binary at {STOCK}")
        factory = partial(ArmedBattle, record_replay=record_replay)
        _bind(BattleEngineAdapter.__init__, _OwnedBattle=factory)(self, config, red, blue, decks=None)
        if not record_replay and find_spec("orjson"):
            import orjson
            decode = _bind(_decode, json=SimpleNamespace(loads=lambda line, **kw: orjson.loads(line)))
            self._match._request = partial(_bind(_DeadlineMatch._request, _decode=decode), self._match)
            self.read_view = partial(_bind(BattleEngineAdapter.read_view, _decode=decode), self)

    def worker_status(self):
        roster = self._battle.metadata["roster"]
        return tuple(replace(w, slots=tuple(roster[w.team])) for w in super().worker_status())

    def save_replay(self, path):
        if not self._battle.record_replay:
            raise RuntimeError("replay disabled")
        super().save_replay(path)


class _NullRecorder:
    def append(self, *args, **kwargs):
        pass
    append_diagnostic = finish = append


def _reuse_poll(poll):
    # measured() and control_for() both poll the same navigation handle on the same tick.
    key = result = None
    def once(handle, reading, consecutive=0):
        nonlocal key, result
        current = handle, reading.tick, reading.view.acquired_ns, consecutive
        if key != current:
            key, result = current, poll(handle, reading, consecutive)
        return result
    return once


class FastDecisionSession(DecisionSession):
    def __init__(self, config=None, output_dir=ROOT / "runs", *, duration=60, record_disk=False, points=POINTS, fast=True):
        self.record_disk, self.fast, self._until = record_disk, fast and not record_disk, 0
        super().__init__(config or RunConfig(duration=duration), output_dir, source="rule_policy", points=points,
                         engine_factory=partial(ArmedBattleEngineAdapter, record_replay=record_disk))

    def _cycle(self, action, meta, pump):
        # Preserve the aligned sampler tick (100, 200, ...) just before each decision.
        if self.fast and pump is None:
            self._until = self._engine.frame.tick + PERIOD - 1
        try:
            return super()._cycle(action, meta, pump)
        finally:
            self._until = 0

    def _refresh(self):
        f = self._engine.frame
        if f.tick >= self._until or f.status != "running":
            return super()._refresh()
        snap, team, slot = self._engine._battle.frames[-1], self.config.team, self.config.slot
        ref = {k: snap[k] for k in ("outposts", "positions", "events")}
        ref["control"] = {t: snap["teams"][t]["control"] for t in ("red", "blue")}
        data = dict(team=team, tick=f.tick, controlled_ids=[str(slot)], arena=self._static_arena,
                    robots=[r for r in snap["robots"] if r["team"] == team], referee=ref)
        now = monotonic_ns()
        self.phase, self._view = Phase.RUNNING, ScopedView(f, team, slot, now, now, data)
        task = self._execution._active
        if task and task.cancelled_at is not None:
            # A stop acknowledgement, timeout or failure can trigger present() before the next tick.
            r = Reading.from_view(self._view).own
            if (task.settled_ticks + 1 >= SETTLED_TICKS or f.tick-task.cancelled_at >= 40
                    or not r["alive"] or not r["powered"] or r["tipped"]):
                return super()._refresh()

    def reset(self, seed=None):
        if self.record_disk:
            return super().reset(seed)
        self._check_owner()
        config = self.config if seed is None else replace(self.config, seed=seed)
        self.close()
        self.session_id, self.episode_id = uuid4().hex, uuid4().hex
        self._observations, self.encoder = ObservationProvider(), po.FeatureAdapter()
        self._injected, self.busy = set(), False
        self._recorded.clear()
        self._feedback_cursor = self._diagnostic_cursor = self.count = 0
        self.last = self.last_failure = self._stop_reason = None
        self._recorder = _NullRecorder()
        self._engine = self._io(lambda: self._engine_factory(config))
        self.initial_frame = self._engine.frame
        self._refresh()
        self._static_arena = self._view.data["arena"]
        self._execution = self._io(lambda: ExecutionManager(self.registry, self._snapshot, self._view,
                                    backend=self._engine.backend, arena_points=True))
        nav = self._execution.ports["navigation"]
        nav.poll = _reuse_poll(nav.poll)
        self.start()
        self.reset_advance_ticks = 1
        return self.policy()
