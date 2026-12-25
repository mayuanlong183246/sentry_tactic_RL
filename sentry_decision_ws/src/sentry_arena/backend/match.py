"""One owned Arena match. Stdout is reserved for the private whitelist stream."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

from mapping import Sampler
from motion import controlled_sentry, observe_mechanism, observe_motion

WIRE = sys.stdout


def write_desktop_frame(path, match_id, frame):
    """Replace the local spectator snapshot without exposing it to the ROS input stream."""
    fields = ("season", "api_version", "rules_hash", "time", "remaining", "status", "tick", "positions",
              "winner", "reason")
    robot_fields = ("id", "team", "slot", "alive", "x", "y", "heading", "vx", "vy", "role", "model_slot",
                    "transform_progress", "hp", "max_hp")
    structure_fields = ("x", "y", "hp", "max_hp", "ever_destroyed", "shield_hp", "rebuild")
    snapshot = {key: frame[key] for key in fields}
    snapshot["robots"] = [{key: robot[key] for key in robot_fields if key in robot} for robot in frame["robots"]]
    for packed, robot in zip(snapshot["robots"], frame["robots"]):
        if "drones" in robot:
            packed["drones"] = [{key: unit[key] for key in ("id", "state", "x", "y", "vx", "vy")}
                                for unit in robot["drones"]]
    for kind in ("bases", "outposts"):
        snapshot[kind] = {team: {key: structure[key] for key in structure_fields if key in structure}
                          for team, structure in frame[kind].items()}
    snapshot["teams"] = {team: {"control": data["control"]} for team, data in frame["teams"].items()}
    row = {"match_id": match_id, "frame": snapshot, "paused": False}
    pending = path.with_name(f".{path.name}.tmp")
    pending.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pending.replace(path)


def prepare(root, output, red, blue, own_team, execution=False, folding_practice=False):
    from rmuc_arena.submissions import load_submission, save_submission, manifest_season
    from rmuc_arena.seasons import default_lineup

    def source(value):
        path = Path(value)
        return path if path.is_absolute() else root / path

    red_manifest, red_entries = load_submission(source(red))
    blue_manifest, blue_entries = load_submission(source(blue))
    submissions = {"red": (red_manifest, red_entries), "blue": (blue_manifest, blue_entries)}
    for team, (manifest, _) in submissions.items():
        modes = ("squad", "distributed") if team == own_team else ("team", "squad", "distributed")
        if manifest_season(manifest) != "2027" or manifest["mode"] not in modes:
            raise ValueError(f"Expected 2027 {team} submission in one of {modes}")
    output.mkdir(parents=True, exist_ok=False)
    for team, (manifest, entries) in submissions.items():
        mode = "distributed" if team == own_team else manifest["mode"]
        if execution and team == own_team:
            stub = output / "arena_execution_strategy.py"
            backend = Path(__file__).resolve().parent
            stub.write_text(
                "import sys\n"
                f"sys.path[0:0] = {[str(backend), str(root)]!r}\n"
                "from execution_policy import act as execute\n"
                "def act(observation, state):\n"
                f"    return execute(observation, state, {str(output / 'execution.jsonl')!r})\n",
                encoding="utf-8")
            entries = {**entries, "7": stub}
        lineup = default_lineup("2027") if folding_practice and mode == "team" else manifest.get("team_lineup")
        save_submission(output / team, mode, entries, season="2027", team_lineup=lineup)


class Wire:
    def __init__(self, output, own_team, rules=None):
        self.output = output
        self.own_team = own_team
        self.lock = threading.Lock()
        self.session = None
        self.seq = 0
        self.seconds = 0.
        self.sampler = Sampler(rules)
        self.paused = False
        self.last_observation_bucket = -1
        self.structure_events = {}

    def emit(self, kind, lifecycle, *, mask=0, values=None, timing=None, motion=None, mechanism=None):
        emitted = time.monotonic_ns()
        item = {"kind": kind, "lifecycle": lifecycle, "session": self.session,
                "sequence": self.seq, "seconds": self.seconds, "mask": mask,
                "own_team": self.own_team, "values": values or {},
                "arena_monotonic_ns": timing["generated_monotonic_ns"] if timing else emitted,
                "request_monotonic_ns": timing["request_monotonic_ns"] if timing else 0,
                "emitted_monotonic_ns": emitted}
        if motion is not None and timing:
            item["motion"] = motion
        if mechanism is not None and timing:
            item["mechanism"] = mechanism
        line = json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"
        WIRE.write(line)
        # Diagnostic input trace, not a Python world state.
        with (self.output / "updates.jsonl").open("a") as trace:
            trace.write(line)
        WIRE.flush()
        self.seq += 1

    def start(self, session):
        with self.lock:
            if self.session is None:
                self.session = session
                self.emit(0, 1)

    def observe(self, observation, timing):
        if (observation.get("season") != "2027" or observation.get("controlled_ids") != ["7"]
                or observation.get("team") != self.own_team):
            raise RuntimeError("unexpected observation scope")
        with self.lock:
            if self.paused:
                self.sampler.resume()
                self.paused = False
            if not self.sampler.periods:
                (self.output / "robot7_observation.json").write_text(json.dumps(observation))
            self.seconds = observation["time"]
            bucket = int(self.seconds // 5)
            if bucket > self.last_observation_bucket:
                with (self.output / "robot7_audit_samples.jsonl").open("a") as trace:
                    trace.write(json.dumps(observation, separators=(",", ":")) + "\n")
                self.last_observation_bucket = bucket
            mask, values = self.sampler.update(observation)
            referee = observation.get("referee", {})
            # The engine retains these events for four ticks, shorter than the HEALTH sampling period.
            for event in referee.get("events", []):
                if event["type"] in ("outpost_destroyed", "outpost_rebuilt"):
                    self.structure_events[event["id"]] = event
            if "structures" in values:
                raw_structures = {}
                for kind in ("bases", "outposts"):
                    rows = referee.get(kind)
                    if not isinstance(rows, dict):
                        raw_structures[kind] = rows
                        continue
                    raw_structures[kind] = {
                        color: {key: row[key] for key in ("hp", "ever_destroyed", "owner") if key in row}
                        if isinstance(row, dict) else row
                        for color, row in rows.items()
                    }
                sample = {"session": self.session, "sequence": self.seq, "seconds": self.seconds,
                          "tick": observation["tick"], "team": observation["team"],
                          "generated_monotonic_ns": timing["generated_monotonic_ns"],
                          "structures": raw_structures, "events": list(self.structure_events.values())}
                with (self.output / "structure_audit_samples.jsonl").open("a") as trace:
                    trace.write(json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n")
                self.structure_events.clear()
            if mask:
                self.emit(1, 1, mask=mask, values=values, timing=timing,
                          motion=observe_motion(observation), mechanism=observe_mechanism(observation))

    def heartbeat(self, paused=False):
        with self.lock:
            if self.session is not None:
                if self.paused and not paused:
                    self.sampler.resume()
                self.paused = paused
                self.emit(2, 2 if paused else 1)

    def finish(self, lifecycle, winner=None, seconds=None):
        with self.lock:
            if seconds is not None:
                self.seconds = max(self.seconds, seconds)
            # Rust check_winner_2027 uses None for ties, only after normal finish.
            winners = {None: 0, "draw": 0, "red": 1, "blue": 2}
            value = {"winner": winners[winner]} if lifecycle == 3 and winner in winners else {}
            self.emit(3, lifecycle, mask=1 << 10 if value else 0, values=value)


def run(args):
    from rmuc_arena.runner import Battle, DT, EncodedObservation, Policy
    from rmuc_arena.sdk import RULES_2027

    wire = Wire(args.output, args.own_team, RULES_2027)
    execution = None
    if args.execution_mode == "m3":
        from execution_policy import ArenaExecutionAdapter, safe_stop

        execution = ArenaExecutionAdapter()
        threading.Thread(target=execution.read, args=(sys.stdin,), daemon=True).start()

    class ExecutionPolicy:
        # The runner keeps requesting observations after the worker fails so the
        # selected robot receives an explicit stop and odometry keeps flowing.
        disabled = False

        def __init__(self, worker):
            self.worker = worker

        def __getattr__(self, name):
            return getattr(self.worker, name)

        def decide(self, observation):
            if self.worker.disabled:
                return {"7": safe_stop(controlled_sentry(json.loads(observation.payload)))}, None
            actions, error = self.worker.decide(observation)
            if set(actions) != {"7"}:
                return {"7": safe_stop(controlled_sentry(json.loads(observation.payload)))}, error or "Arena execution worker omitted slot 7"
            return actions, error

    stop = threading.Event()
    stop_match = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGUSR1, lambda *_: stop_match.set())

    class ObservedBattle(Battle):
        capture_observation_timing = True

        def __init__(self, *battle_args, **kwargs):
            if execution:
                sentry_path = (args.output / args.own_team / "robot_7.py").resolve()

                def make_policy(path, *policy_args, **policy_options):
                    worker = Policy(path, *policy_args, **policy_options)
                    return ExecutionPolicy(worker) if path.resolve() == sentry_path else worker

                kwargs["policy_factory"] = make_policy
            super().__init__(*battle_args, **kwargs)
            self.metadata["sentry_execution"] = {"mode": args.execution_mode, "team": args.own_team,
                                                  "slot": 7 if execution else None,
                                                  "robot_id": (7 if args.own_team == "red" else 107) if execution else None}
            if args.folding_practice:
                self.metadata["sentry_execution"]["folding_practice"] = json.loads(
                    (args.arena_root / "folding_practice.json").read_text())
                self.metadata["test_match"] = True
            if execution:
                self.metadata["agents"][args.own_team]["7"]["strategy"] = "ArenaExecutionAdapter"

        def start_stream(self):
            session = self.metadata["match_id"]
            if execution:
                execution.begin(session)
            wire.start(session)

        def step(self):
            frame = super().step()
            if args.desktop_snapshot and (frame["tick"] % 2 == 0 or frame["status"] == "finished"):
                write_desktop_frame(args.desktop_snapshot, self.metadata["match_id"], frame)
            return frame

        def encoded_observations(self, policies):
            rows = super().encoded_observations(policies)
            for index, ((team, slots, _), row) in enumerate(zip(policies, rows)):
                if team == args.own_team and slots == [7]:
                    if wire.session is None:
                        self.start_stream()
                    observed = json.loads(row.payload)
                    wire.observe(observed, row.timing)
                    if execution:
                        observed["sentry_execution"] = execution.observation(row.timing)
                        payload = json.dumps(observed, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                        rows[index] = EncodedObservation(payload, row.controlled_ids, row.has_messages, row.timing)
            return rows

    prepare(args.arena_root, args.output, args.red, args.blue, args.own_team, bool(execution), args.folding_practice)
    if not args.visualize:
        signal.signal(signal.SIGTERM, lambda *_: stop_match.set())
        signal.signal(signal.SIGINT, lambda *_: stop_match.set())
        with ObservedBattle(args.output / "red", args.output / "blue", args.seed, args.duration,
                            args.map, "trusted-local", stop_event=stop_match) as battle:
            battle.metadata["match_id"] = uuid.uuid4().hex[:16]
            battle.start_stream()
            if args.desktop_snapshot:
                write_desktop_frame(args.desktop_snapshot, battle.metadata["match_id"], battle.frames[0])
            if args.realtime:
                started = time.monotonic()
                while battle.match.status != "finished":
                    battle.step()
                    stop_match.wait(max(0, started + battle.match.tick * DT - time.monotonic()))
            else:
                battle.run()
            result = battle.result()
            wire.finish(4 if result["reason"] == "stopped" else 3,
                        result["winner"], result["time"])
            battle.save(args.output / "replay.json")
            (args.output / "result.json").write_text(json.dumps(result, indent=2))
        return
    from rmuc_arena.server import create_app
    from fastapi import APIRouter, HTTPException
    import socket
    import uvicorn

    if not (args.arena_root / "frontend/dist/index.html").is_file():
        raise RuntimeError("Arena frontend missing: run npm run build in the Arena root")
    app = create_app("trusted-local", args.output, args.output / "arena",
                     test_mode=True, workspace_registry=args.output / "workspaces.json",
                     battle_factory=ObservedBattle)
    arena = app.state.arena

    router = APIRouter()

    @router.post("/api/start")
    def require_launch():
        raise HTTPException(409, "Use /sentry/restart to start the next tracked match")

    app.router.routes[0:0] = router.routes

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        # Uvicorn runs off the main thread; this driver owns signals and cleanup.
        web = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        web.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not web.is_alive() or time.monotonic() >= deadline or stop.wait(.03):
                    raise RuntimeError("Arena Web service did not start")
            print(f"3D: http://127.0.0.1:{args.port}/?view=arena", file=sys.stderr, flush=True)
            identity = arena.start({"red": "red", "blue": "blue", "map": args.map,
                                    "seed": args.seed, "duration": args.duration, "battle_settings": {}})
            if execution:
                execution.begin(identity)
            wire.start(identity)
            finished = False
            stopping = False
            while True:
                if not web.is_alive():
                    raise RuntimeError("Arena Web service exited")
                if stop.is_set() and finished:
                    break
                if (stop.is_set() or stop_match.is_set()) and not stopping and not finished:
                    arena.control({"command": "stop"})
                    stopping = True
                with arena.lock:
                    busy, paused, error, battle = arena.busy, arena.paused, arena.error, arena.battle
                    # Same lock as the stepping thread. A PAUSED heartbeat cannot
                    # race a later pre-pause observation into the stream.
                    if not finished and busy and not error:
                        wire.heartbeat(paused)
                if not finished:
                    if error:
                        raise RuntimeError(error)
                    if not busy:
                        result = battle.result()
                        (args.output / "result.json").write_text(json.dumps(result, indent=2))
                        wire.finish(4 if result["reason"] == "stopped" else 3, result["winner"], result["time"])
                        finished = True
                time.sleep(.25)
        finally:
            if arena.busy:
                arena.control({"command": "stop"})
                arena.thread.join(timeout=5)
            server.should_exit = True
            web.join(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arena-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map", default="rmuc2027", choices=["rmuc2027"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=int, default=420)
    parser.add_argument("--own-team", choices=("red", "blue"), default="red")
    parser.add_argument("--red", required=True)
    parser.add_argument("--blue", required=True)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--desktop-snapshot", type=Path, help="Local file for the desktop spectator's latest frame")
    parser.add_argument("--realtime", action="store_true", help="Pace headless physics at 20 Hz")
    parser.add_argument("--execution-mode", choices=("native", "m3"), default="native")
    parser.add_argument("--folding-practice", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.desktop_snapshot and args.visualize:
        parser.error("--desktop-snapshot and --visualize cannot be combined")
    sys.path.insert(0, str(args.arena_root))
    with redirect_stdout(sys.stderr):
        run(args)
