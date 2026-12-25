"""Run and inspect a short, isolated native Match."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

from .engine import EngineAdapter, MotionControl, RunConfig
from .execution import ActionRegistry, Reading
from .observation import SCHEMA_SHA256, ObservationProvider
from .recording import EpisodeRecorder, data_views, model_contract
from .session import DemonstrationAPI, EpisodeSession, Phase, Snapshot


def run(args):
    registry = ActionRegistry.load(args.registry) if args.registry else ActionRegistry.empty()
    if args.action:
        registry.resolve(args.action, registry.revision)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = RunConfig(seed=args.seed, duration=args.duration, team=args.team)
    with EpisodeSession(settings, args.output, action_registry=registry) as session:
        observation = session.reset()
        episode = session.episode_path
        caps = [asdict(item) for item in session.capabilities()]
        demo = DemonstrationAPI(session) if args.scripted else None
        if args.action:
            if demo:
                submitted = demo.submit(demo.select(demo.present(), args.action))
                if not submitted.accepted:
                    raise RuntimeError(f"fixture selection was rejected: {submitted.reason}")
            else:
                first_step = session.step(session.make_intent(args.action))
                if not first_step.ticks:
                    raise RuntimeError(f"fixture selection was rejected: {first_step.reason}")
        while session.phase == Phase.RUNNING:
            session.step()
    recorded = EpisodeRecorder.validate(episode)
    if not recorded.complete:
        raise RuntimeError(f"episode evidence is incomplete: {recorded.problems}")
    views = data_views(recorded)
    report = {
        "episode_dir": str(episode.resolve()), "backend": recorded.manifest["backend"],
        "start_tick": observation.snapshot.tick, "outcome": recorded.summary["outcome"],
        "native_binary": recorded.manifest["binary_path"], "binary_sha256": recorded.manifest["binary_sha256"],
        "capabilities": caps, "dataset_gaps": views.missing,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def verify_native(recorded):
    """Replay the typed fixture inputs against the same real native binary."""
    manifest = recorded.manifest
    if (
        not recorded.complete or manifest["backend"] != "native_match"
        or manifest.get("external_source") is not None or manifest["schema_hash"] != SCHEMA_SHA256
    ):
        raise ValueError("native replay requires complete evidence and the recorded observation profile")
    expected = {
        (row["payload"]["tick"], row["payload"]["phase"]): row["payload"]["projection_hash"]
        for row in recorded.rows if row["kind"] == "observation"
    }
    controls = [row["payload"] for row in recorded.diagnostics if row["kind"] == "native_control"]
    engine = EngineAdapter.open(RunConfig(**manifest["run"]))
    checked = set()
    provider = ObservationProvider()

    def compare(view, phase):
        tick = view.frame.tick
        key = (tick, phase.value)
        snapshot = Snapshot(
            manifest["episode_id"], manifest["session_id"], f"replay-{tick}-{phase.value}", tick,
            view.frame.sim_seconds, view.team, view.slot, phase, view.acquired_ns, view.received_ns,
        )
        model = provider.project(provider.capture(view, snapshot))
        if key in expected:
            if model.projection_hash != expected[key]:
                raise ValueError(f"projection differs at native tick {tick}, phase {phase.value}")
            checked.add(key)

    try:
        if engine.rules_hash != manifest["rules_hash"] or engine.binary_sha256 != manifest["binary_sha256"]:
            raise ValueError("use the rules and native binary from the manifest")
        current = engine.read_view()
        initial = Reading.from_view(current)
        anchor = (initial.own["x"], initial.own["y"])
        compare(current, Phase.READY)
        for item in controls:
            control = dict(item["control"])
            control["move"] = tuple(control["move"])
            reading = Reading.from_view(current)
            if any(control["move"]) and math.dist((reading.own["x"], reading.own["y"]), anchor) > 1.35:
                raise ValueError("replay input left the isolated fixture")
            frame = engine.advance(MotionControl(**control))
            if frame.tick != item["tick"]:
                raise ValueError("native control trace has a tick gap")
            current = engine.read_view()
            compare(current, Phase.ENDED if frame.status == "finished" else Phase.RUNNING)
        if engine.frame.status != "finished" and (engine.frame.tick, Phase.ENDED.value) in expected:
            engine.finish()
            compare(engine.read_view(), Phase.ENDED)
        if checked != expected.keys() or engine.frame.status != "finished":
            raise ValueError("native replay is missing a recorded decision boundary or terminal frame")
    finally:
        engine.close()
    return {"verified_native_ticks": engine.frame.tick, "matched_projections": len(checked), "reaped": engine.reaped}


def inspect(args):
    recorded = EpisodeRecorder.validate(args.episode)
    if not recorded.complete:
        print(json.dumps({"complete": False, "problems": recorded.problems,
                          "outcome": recorded.summary.get("outcome")}, indent=2))
        return 1
    views = data_views(recorded)
    replay = verify_native(recorded) if args.verify_native else None
    print(json.dumps({
        "complete": True, "outcome": recorded.summary["outcome"], "contract": model_contract(recorded.manifest),
        "rows": {"bc": len(views.bc), "dagger": len(views.dagger), "ppo": len(views.ppo)},
        "missing": views.missing,
        "native_replay": replay,
    }, ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="verb", required=True)
    native = commands.add_parser("run")
    native.add_argument("--output", type=Path, required=True)
    native.add_argument("--registry", type=Path)
    native.add_argument("--action")
    native.add_argument("--team", choices=("red", "blue"), default="red")
    native.add_argument("--seed", type=int, default=42)
    native.add_argument("--duration", type=float, default=3)
    native.add_argument("--scripted", action="store_true")
    analysis = commands.add_parser("inspect")
    analysis.add_argument("episode", type=Path)
    analysis.add_argument("--verify-native", action="store_true")
    args = parser.parse_args()
    if args.verb == "inspect":
        return inspect(args)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
